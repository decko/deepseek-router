"""OpenAI-compatible deterministic router for Hermes Agent.

Hermes calls this service as a normal ``chat_completions`` provider. On every
request the router checks the DeepSeek schedule (UTC, Chinese public holidays
included) and forwards the call to exactly one upstream:

  off-peak  -> DeepSeek platform  (model ``deepseek-flash``)
  peak      -> OpenCode Go       (model ``deepseek-v4.1-flash``)

There is no automatic failover: upstream HTTP errors are passed through
unchanged and connection errors return 502/504 with an OpenAI-style error so
Hermes surfaces them. The decision is deterministic for the request's clock.
"""

from __future__ import annotations

import copy
import hmac
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Mapping

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import __version__
from .schedule import (
    DEFAULT_HOLIDAYS_PATH,
    Status,
    as_utc,
    build_holidays,
    get_status,
    load_holidays_file,
)

LOGGER = logging.getLogger("deepseek_router")

OFFPEAK = "offpeak"
PEAK = "peak"

HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-encoding",
    "content-length",
})

# DeepSeek V4 accepts low..max; Hermes' wider ladder is clamped like its own
# provider profiles do.
EFFORT_MAP = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "max",
    "max": "max",
    "ultra": "max",
}
DISABLED_EFFORTS = frozenset({"none", "false", "disabled", "off"})

ATTRIBUTION_HEADERS = {
    "HTTP-Referer": "https://hermes-agent.nousresearch.com",
    "X-Title": "Hermes Agent",
    "User-Agent": "hermes-agent",
}


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 9137
    model_alias: str = "deepseek-auto"
    offpeak_base_url: str = "https://api.deepseek.com/v1"
    offpeak_model: str = "deepseek-flash"
    offpeak_key_env: str = "DEEPSEEK_API_KEY"
    peak_base_url: str = "https://opencode.ai/zen/go/v1"
    peak_model: str = "deepseek-v4.1-flash"
    peak_key_env: str = "OPENCODE_GO_API_KEY"
    token_env: str = "DEEPSEEK_ROUTER_TOKEN"
    holidays_path: Path = DEFAULT_HOLIDAYS_PATH
    extra_holidays: str = ""
    connect_timeout: float = 15.0
    read_timeout: float = 600.0
    fake_now: datetime | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        import os

        source = os.environ if env is None else env

        def value(name: str, default: str) -> str:
            raw = source.get(name)
            return default if raw is None or not str(raw).strip() else str(raw).strip()

        fake_raw = value("DEEPSEEK_ROUTER_FAKE_NOW", "")
        fake_now = None
        if fake_raw:
            fake_now = as_utc(datetime.fromisoformat(fake_raw.replace("Z", "+00:00")))
        return cls(
            host=value("DEEPSEEK_ROUTER_HOST", "127.0.0.1"),
            port=int(value("DEEPSEEK_ROUTER_PORT", "9137")),
            model_alias=value("DEEPSEEK_ROUTER_MODEL_ALIAS", "deepseek-auto"),
            offpeak_base_url=value("DEEPSEEK_ROUTER_OFFPEAK_BASE_URL", "https://api.deepseek.com/v1"),
            offpeak_model=value("DEEPSEEK_ROUTER_OFFPEAK_MODEL", "deepseek-flash"),
            offpeak_key_env=value("DEEPSEEK_ROUTER_OFFPEAK_KEY_ENV", "DEEPSEEK_API_KEY"),
            peak_base_url=value("DEEPSEEK_ROUTER_PEAK_BASE_URL", "https://opencode.ai/zen/go/v1"),
            peak_model=value("DEEPSEEK_ROUTER_PEAK_MODEL", "deepseek-v4.1-flash"),
            peak_key_env=value("DEEPSEEK_ROUTER_PEAK_KEY_ENV", "OPENCODE_GO_API_KEY"),
            token_env=value("DEEPSEEK_ROUTER_TOKEN_ENV", "DEEPSEEK_ROUTER_TOKEN"),
            holidays_path=Path(value("DEEPSEEK_ROUTER_HOLIDAYS", str(DEFAULT_HOLIDAYS_PATH))),
            extra_holidays=value("DEEPSEEK_ROUTER_EXTRA_HOLIDAYS", ""),
            connect_timeout=float(value("DEEPSEEK_ROUTER_CONNECT_TIMEOUT", "15")),
            read_timeout=float(value("DEEPSEEK_ROUTER_READ_TIMEOUT", "600")),
            fake_now=fake_now,
        )

    def with_overrides(self, **changes: Any) -> "Settings":
        return replace(self, **changes)


@dataclass(frozen=True)
class Target:
    side: str
    label: str
    base_url: str
    model: str
    key_env: str


def target_for(side: str, settings: Settings) -> Target:
    if side == PEAK:
        return Target(side, "OpenCode Go", settings.peak_base_url, settings.peak_model, settings.peak_key_env)
    return Target(side, "DeepSeek", settings.offpeak_base_url, settings.offpeak_model, settings.offpeak_key_env)


def side_for(status: Status) -> str:
    return PEAK if status.is_peak else OFFPEAK


def _iso_z(value: datetime | None) -> str | None:
    if value is None:
        return None
    return as_utc(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalise_effort(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text:
        return None
    if text in DISABLED_EFFORTS:
        return "none"
    return EFFORT_MAP.get(text, text)


def adapt_payload(body: Mapping[str, Any], target: Target) -> dict[str, Any]:
    """Rewrite the Hermes request for one upstream.

    Hermes talks to the router as a generic custom provider, so it sends
    top-level ``reasoning_effort`` (no ``thinking`` toggle) and may include
    ``reasoning`` / ``reasoning_details`` message keys. DeepSeek and OpenCode Go
    have their own expectations; mirror Hermes' own provider profiles here.
    """
    out: dict[str, Any] = copy.deepcopy(dict(body))
    out["model"] = target.model

    effort = _normalise_effort(out.get("reasoning_effort"))
    if target.side == OFFPEAK:
        if effort == "none":
            out["thinking"] = {"type": "disabled"}
            out.pop("reasoning_effort", None)
            thinking_disabled = True
        elif effort in {"low", "medium", "high", "max"}:
            out["thinking"] = {"type": "enabled"}
            out["reasoning_effort"] = effort
            thinking_disabled = False
        else:
            # Absent/unknown effort: DeepSeek's own default is thinking on; make
            # it explicit like Hermes' DeepSeek profile does.
            out["thinking"] = {"type": "enabled"}
            out.pop("reasoning_effort", None)
            thinking_disabled = False

        response_format = out.get("response_format")
        if isinstance(response_format, dict) and response_format.get("type") == "json_schema":
            # DeepSeek's native API implements only json_object/json_schema is a
            # guaranteed 400 (Hermes' deepseek profile flags it unsupported).
            out["response_format"] = {"type": "json_object"}
    else:
        if effort == "none":
            out["thinking"] = {"type": "disabled"}
            out.pop("reasoning_effort", None)
            thinking_disabled = True
        elif effort in {"low", "medium", "high", "max"}:
            out.pop("thinking", None)
            out["reasoning_effort"] = effort
            thinking_disabled = False
        else:
            out["thinking"] = {"type": "enabled"}
            out.pop("reasoning_effort", None)
            thinking_disabled = False

    messages = out.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            message.pop("reasoning", None)
            message.pop("reasoning_details", None)
            if thinking_disabled:
                message.pop("reasoning_content", None)
            elif (message.get("role") == "assistant"
                  and message.get("tool_calls")
                  and not message.get("reasoning_content")):
                # DeepSeek V4/Kimi thinking modes reject a replayed tool-call
                # turn without non-empty reasoning_content; Hermes does the same
                # pad, repeated here because the upstream is hidden behind this
                # custom-provider alias.
                message["reasoning_content"] = " "
    return out


def _error(
    status_code: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
    side: str | None = None,
) -> JSONResponse:
    headers = {"x-deepseek-router-route": side or "none"}
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": error_type, "code": code}},
        headers=headers,
    )


def _authorized(request: Request, token: str) -> bool:
    header = request.headers.get("authorization", "")
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer" or not value.strip():
        return False
    return hmac.compare_digest(value.strip(), token)


def _upstream_headers(
    target: Target,
    env: Mapping[str, str],
    incoming: Mapping[str, str],
    *,
    session: str | None,
    stream: bool,
) -> dict[str, str] | None:
    key = str(env.get(target.key_env) or "").strip()
    if not key:
        return None
    accept = incoming.get("accept") or ("text/event-stream" if stream else "application/json")
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": accept,
        "Accept-Encoding": "identity",
        "User-Agent": incoming.get("user-agent") or f"deepseek-router/{__version__}",
    }
    if target.side == PEAK:
        if not session:
            session = f"oneshot-{uuid.uuid4().hex[:16]}"
        headers["x-opencode-session"] = session
        headers.update(ATTRIBUTION_HEADERS)
    return headers


def _response_headers(upstream: httpx.Response, side: str) -> dict[str, str]:
    headers = {
        key: value
        for key, value in upstream.headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS
    }
    headers["x-deepseek-router-route"] = side
    return headers


def create_app(
    settings: Settings | None = None,
    *,
    env: Mapping[str, str] | None = None,
    now_fn: Callable[[], datetime] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    import os

    settings = settings or Settings.from_env(env)
    runtime_env: dict[str, str] = dict(os.environ if env is None else env)
    token = str(runtime_env.get(settings.token_env) or "").strip()
    if not token:
        raise ValueError(f"{settings.token_env} is not set; refusing to start without a router token")

    holidays, holiday_meta = load_holidays_file(settings.holidays_path, settings.extra_holidays)

    def clock() -> datetime:
        if now_fn is not None:
            return as_utc(now_fn())
        if settings.fake_now is not None:
            return as_utc(settings.fake_now)
        return datetime.now(timezone.utc)

    counts = {OFFPEAK: 0, PEAK: 0}
    errors = {OFFPEAK: 0, PEAK: 0}

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        timeout = httpx.Timeout(
            connect=settings.connect_timeout,
            read=settings.read_timeout,
            write=30.0,
            pool=30.0,
        )
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            application.state.client = client
            yield

    application = FastAPI(
        title="DeepSeek Router",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.env = runtime_env
    application.state.token = token
    application.state.holidays = holidays
    application.state.holiday_meta = holiday_meta
    application.state.now_fn = clock
    application.state.counts = counts
    application.state.errors = errors

    @application.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"ok": True, "service": "deepseek-router", "version": __version__}

    @application.get("/status")
    async def status() -> dict[str, Any]:
        now = clock()
        current = get_status(now, holidays)
        side = side_for(current)
        target = target_for(side, settings)
        years = sorted({key[:4] for key in holidays})
        return {
            "service": "deepseek-router",
            "version": __version__,
            "now_utc": _iso_z(now),
            "side": side,
            "is_peak": current.is_peak,
            "reason": current.reason,
            "holiday": current.holiday,
            "model_alias": settings.model_alias,
            "upstream_model": target.model,
            "upstream": target.base_url,
            "since_utc": _iso_z(current.since),
            "until_utc": _iso_z(current.until),
            "next_is_peak": current.next_is_peak,
            "next_side": PEAK if current.next_is_peak else OFFPEAK,
            "remaining_seconds": int(current.remaining_seconds),
            "holiday_calendar_years": years,
            "holiday_calendar_updated": holiday_meta.get("updated"),
            "requests": dict(counts),
            "errors": dict(errors),
        }

    @application.get("/v1/models")
    async def models(request: Request) -> Any:
        if not _authorized(request, token):
            return _error(401, "Invalid or missing router token", error_type="authentication_error", code="invalid_api_key")
        return {
            "object": "list",
            "data": [{
                "id": settings.model_alias,
                "object": "model",
                "created": 0,
                "owned_by": "deepseek-router",
            }],
        }

    @application.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        if not _authorized(request, token):
            return _error(401, "Invalid or missing router token", error_type="authentication_error", code="invalid_api_key")

        try:
            body = await request.json()
        except Exception:
            return _error(400, "Request body must be valid JSON")
        if not isinstance(body, dict):
            return _error(400, "Request body must be a JSON object")

        now = clock()
        current = get_status(now, holidays)
        side = side_for(current)
        target = target_for(side, settings)
        counts[side] += 1

        incoming_session = request.headers.get("x-opencode-session") or None
        session = incoming_session or (f"oneshot-{uuid.uuid4().hex[:16]}" if side == PEAK else None)
        adapted = adapt_payload(body, target)
        is_stream = bool(adapted.get("stream"))

        headers = _upstream_headers(
            target,
            runtime_env,
            request.headers,
            session=session,
            stream=is_stream,
        )
        if headers is None:
            errors[side] += 1
            LOGGER.error("route=%s reason=%s configuration error: %s is not set",
                         side, current.reason, target.key_env)
            return _error(
                503,
                f"DeepSeek router: {target.key_env} is not set",
                error_type="configuration_error",
                code="missing_upstream_key",
                side=side,
            )

        url = target.base_url.rstrip("/") + "/chat/completions"
        payload = json.dumps(adapted, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        requested_model = str(body.get("model") or "")
        client: httpx.AsyncClient = application.state.client
        upstream_request = client.build_request("POST", url, headers=headers, content=payload)
        started = time.monotonic()

        try:
            upstream = await client.send(upstream_request, stream=is_stream)
        except httpx.TimeoutException as exc:
            errors[side] += 1
            LOGGER.warning("route=%s reason=%s requested_model=%s upstream=%s timeout=%s elapsed_ms=%.0f",
                           side, current.reason, requested_model, target.model, type(exc).__name__,
                           (time.monotonic() - started) * 1000)
            return _error(
                504,
                f"DeepSeek router: upstream {target.label} timed out ({type(exc).__name__})",
                error_type="upstream_timeout",
                code="upstream_timeout",
                side=side,
            )
        except httpx.RequestError as exc:
            errors[side] += 1
            LOGGER.warning("route=%s reason=%s requested_model=%s upstream=%s error=%s: %s elapsed_ms=%.0f",
                           side, current.reason, requested_model, target.model, type(exc).__name__,
                           str(exc)[:200], (time.monotonic() - started) * 1000)
            return _error(
                502,
                f"DeepSeek router: upstream {target.label} request failed: {type(exc).__name__}",
                error_type="upstream_error",
                code="upstream_unreachable",
                side=side,
            )

        latency_ms = (time.monotonic() - started) * 1000
        if upstream.status_code >= 400:
            errors[side] += 1
        LOGGER.info(
            "route=%s reason=%s holiday=%r requested_model=%s upstream_model=%s stream=%s status=%d "
            "session=%s latency_ms=%.0f",
            side,
            current.reason,
            current.holiday,
            requested_model,
            target.model,
            is_stream,
            upstream.status_code,
            "yes" if incoming_session else "generated" if side == PEAK else "no",
            latency_ms,
        )
        out_headers = _response_headers(upstream, side)

        if upstream.status_code >= 400:
            try:
                content = await upstream.aread()
            finally:
                await upstream.aclose()
            return Response(content=content, status_code=upstream.status_code, headers=out_headers)

        if is_stream:
            async def stream_body() -> AsyncIterator[bytes]:
                try:
                    async for chunk in upstream.aiter_bytes():
                        yield chunk
                except Exception as exc:  # mid-stream failure: surface to Hermes
                    errors[side] += 1
                    LOGGER.warning(
                        "route=%s upstream_model=%s stream_error=%s: %s",
                        side, target.model, type(exc).__name__, str(exc)[:200],
                    )
                    raise
                finally:
                    await upstream.aclose()

            return StreamingResponse(
                stream_body(),
                status_code=upstream.status_code,
                headers=out_headers,
            )

        try:
            content = await upstream.aread()
        except httpx.RequestError as exc:
            errors[side] += 1
            LOGGER.warning("route=%s upstream_model=%s read_error=%s: %s",
                           side, target.model, type(exc).__name__, str(exc)[:200])
            return _error(
                502,
                f"DeepSeek router: upstream {target.label} response failed: {type(exc).__name__}",
                error_type="upstream_error",
                code="upstream_read_failed",
                side=side,
            )
        finally:
            await upstream.aclose()
        return Response(content=content, status_code=upstream.status_code, headers=out_headers)

    @application.api_route("/v1/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def unsupported(rest: str) -> Any:
        return _error(
            404,
            f"DeepSeek router only implements /v1/chat/completions and /v1/models (got /v1/{rest})",
            error_type="invalid_request_error",
            code="unsupported_endpoint",
        )

    return application
