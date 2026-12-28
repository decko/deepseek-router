"""OpenAI-compatible deterministic router for Hermes Agent.

Hermes calls this service as a normal ``chat_completions`` provider. On every
request the router checks the DeepSeek schedule (UTC, Chinese public holidays
included) and forwards the call to exactly one upstream side's provider pool:

  off-peak  -> DeepSeek platform  (model ``deepseek-flash``)
  peak      -> OpenCode Go       (model ``deepseek-v4.1-flash``)

Each side can have ordered fallback providers. A failed provider is put into an
exponential-backoff cooldown (honoring Retry-After when present) so blocked or
rate-limited providers are skipped rather than retried on every request. If
every provider fails, the last upstream error is returned so Hermes surfaces it.
"""

from __future__ import annotations

import copy
import hmac
import json
import logging
import math
import random
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Mapping
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import __version__
from .schedule import (
    DEFAULT_HOLIDAYS_PATH,
    Status,
    as_utc,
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

# Request errors that another provider would also reject; do not fail over or
# put the provider into cooldown for these.
NON_RETRYABLE_HTTP_STATUSES = frozenset({400, 413, 415, 422})

ATTRIBUTION_HEADERS = {
    "HTTP-Referer": "https://hermes-agent.nousresearch.com",
    "X-Title": "Hermes Agent",
    "User-Agent": "hermes-agent",
}


@dataclass(frozen=True)
class ProviderSpec:
    """Configuration for one fallback provider on a side."""

    name: str
    base_url: str
    model: str
    key_env: str


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 9137
    model_alias: str = "deepseek-auto"
    offpeak_name: str = "deepseek-platform"
    offpeak_base_url: str = "https://api.deepseek.com/v1"
    offpeak_model: str = "deepseek-flash"
    offpeak_key_env: str = "DEEPSEEK_API_KEY"
    peak_name: str = "opencode-go"
    peak_base_url: str = "https://opencode.ai/zen/go/v1"
    peak_model: str = "deepseek-v4.1-flash"
    peak_key_env: str = "OPENCODE_GO_API_KEY"
    offpeak_fallbacks: tuple[ProviderSpec, ...] = ()
    peak_fallbacks: tuple[ProviderSpec, ...] = ()
    token_env: str = "DEEPSEEK_ROUTER_TOKEN"
    holidays_path: Path = DEFAULT_HOLIDAYS_PATH
    extra_holidays: str = ""
    connect_timeout: float = 15.0
    read_timeout: float = 600.0
    backoff_base_seconds: float = 60.0
    backoff_factor: float = 2.0
    backoff_max_seconds: float = 1800.0
    backoff_jitter: float = 0.2
    fake_now: datetime | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        import os

        source = os.environ if env is None else env

        def value(name: str, default: str) -> str:
            raw = source.get(name)
            return default if raw is None or not str(raw).strip() else str(raw).strip()

        def number(name: str, default: str) -> float:
            raw = value(name, default)
            try:
                return float(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be a number, got {raw!r}") from exc

        def fallbacks(prefix: str) -> tuple[ProviderSpec, ...]:
            items: list[ProviderSpec] = []
            index = 1
            while True:
                base_raw = source.get(f"{prefix}_FALLBACK_{index}_BASE_URL")
                if base_raw is None or not str(base_raw).strip():
                    break
                base = str(base_raw).strip()

                def f(field: str, default: str = "") -> str:
                    raw = source.get(f"{prefix}_FALLBACK_{index}_{field}")
                    return default if raw is None or not str(raw).strip() else str(raw).strip()

                model = f("MODEL")
                key_env = f("KEY_ENV")
                if not model or not key_env:
                    raise ValueError(
                        f"{prefix}_FALLBACK_{index}_BASE_URL is set but MODEL and KEY_ENV are required"
                    )
                items.append(ProviderSpec(
                    name=f("NAME", f"fallback-{index}"),
                    base_url=base,
                    model=model,
                    key_env=key_env,
                ))
                index += 1
            return tuple(items)

        backoff_base = number("DEEPSEEK_ROUTER_BACKOFF_BASE_SECONDS", "60")
        backoff_factor = number("DEEPSEEK_ROUTER_BACKOFF_FACTOR", "2")
        backoff_max = number("DEEPSEEK_ROUTER_BACKOFF_MAX_SECONDS", "1800")
        backoff_jitter = number("DEEPSEEK_ROUTER_BACKOFF_JITTER", "0.2")
        if backoff_base <= 0:
            raise ValueError("DEEPSEEK_ROUTER_BACKOFF_BASE_SECONDS must be > 0")
        if backoff_factor < 1:
            raise ValueError("DEEPSEEK_ROUTER_BACKOFF_FACTOR must be >= 1")
        if backoff_max < backoff_base:
            raise ValueError("DEEPSEEK_ROUTER_BACKOFF_MAX_SECONDS must be >= BASE_SECONDS")
        if not 0.0 <= backoff_jitter <= 0.5:
            raise ValueError("DEEPSEEK_ROUTER_BACKOFF_JITTER must be between 0 and 0.5")

        fake_raw = value("DEEPSEEK_ROUTER_FAKE_NOW", "")
        fake_now = None
        if fake_raw:
            fake_now = as_utc(datetime.fromisoformat(fake_raw.replace("Z", "+00:00")))
        return cls(
            host=value("DEEPSEEK_ROUTER_HOST", "127.0.0.1"),
            port=int(value("DEEPSEEK_ROUTER_PORT", "9137")),
            model_alias=value("DEEPSEEK_ROUTER_MODEL_ALIAS", "deepseek-auto"),
            offpeak_name=value("DEEPSEEK_ROUTER_OFFPEAK_NAME", "deepseek-platform"),
            offpeak_base_url=value("DEEPSEEK_ROUTER_OFFPEAK_BASE_URL", "https://api.deepseek.com/v1"),
            offpeak_model=value("DEEPSEEK_ROUTER_OFFPEAK_MODEL", "deepseek-flash"),
            offpeak_key_env=value("DEEPSEEK_ROUTER_OFFPEAK_KEY_ENV", "DEEPSEEK_API_KEY"),
            peak_name=value("DEEPSEEK_ROUTER_PEAK_NAME", "opencode-go"),
            peak_base_url=value("DEEPSEEK_ROUTER_PEAK_BASE_URL", "https://opencode.ai/zen/go/v1"),
            peak_model=value("DEEPSEEK_ROUTER_PEAK_MODEL", "deepseek-v4.1-flash"),
            peak_key_env=value("DEEPSEEK_ROUTER_PEAK_KEY_ENV", "OPENCODE_GO_API_KEY"),
            offpeak_fallbacks=fallbacks("DEEPSEEK_ROUTER_OFFPEAK"),
            peak_fallbacks=fallbacks("DEEPSEEK_ROUTER_PEAK"),
            token_env=value("DEEPSEEK_ROUTER_TOKEN_ENV", "DEEPSEEK_ROUTER_TOKEN"),
            holidays_path=Path(value("DEEPSEEK_ROUTER_HOLIDAYS", str(DEFAULT_HOLIDAYS_PATH))),
            extra_holidays=value("DEEPSEEK_ROUTER_EXTRA_HOLIDAYS", ""),
            connect_timeout=number("DEEPSEEK_ROUTER_CONNECT_TIMEOUT", "15"),
            read_timeout=number("DEEPSEEK_ROUTER_READ_TIMEOUT", "600"),
            backoff_base_seconds=backoff_base,
            backoff_factor=backoff_factor,
            backoff_max_seconds=backoff_max,
            backoff_jitter=backoff_jitter,
            fake_now=fake_now,
        )

    def with_overrides(self, **changes: Any) -> "Settings":
        return replace(self, **changes)


@dataclass(frozen=True)
class Target:
    side: str
    name: str
    label: str
    base_url: str
    model: str
    key_env: str

    @property
    def opencode_session(self) -> bool:
        host = (urlparse(self.base_url).hostname or "").lower()
        return host == "opencode.ai" or host.endswith(".opencode.ai")


def providers_for(side: str, settings: Settings) -> list[Target]:
    if side == PEAK:
        primary = Target(
            side=PEAK,
            name=settings.peak_name,
            label="OpenCode Go" if settings.peak_name == "opencode-go" else settings.peak_name,
            base_url=settings.peak_base_url,
            model=settings.peak_model,
            key_env=settings.peak_key_env,
        )
        fallbacks = [
            Target(
                side=PEAK,
                name=spec.name,
                label=spec.name,
                base_url=spec.base_url,
                model=spec.model,
                key_env=spec.key_env,
            )
            for spec in settings.peak_fallbacks
        ]
    else:
        primary = Target(
            side=OFFPEAK,
            name=settings.offpeak_name,
            label="DeepSeek" if settings.offpeak_name == "deepseek-platform" else settings.offpeak_name,
            base_url=settings.offpeak_base_url,
            model=settings.offpeak_model,
            key_env=settings.offpeak_key_env,
        )
        fallbacks = [
            Target(
                side=OFFPEAK,
                name=spec.name,
                label=spec.name,
                base_url=spec.base_url,
                model=spec.model,
                key_env=spec.key_env,
            )
            for spec in settings.offpeak_fallbacks
        ]
    return [primary, *fallbacks]


def target_for(side: str, settings: Settings) -> Target:
    return providers_for(side, settings)[0]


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
            out["thinking"] = {"type": "enabled"}
            out.pop("reasoning_effort", None)
            thinking_disabled = False

        response_format = out.get("response_format")
        if isinstance(response_format, dict) and response_format.get("type") == "json_schema":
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
                message["reasoning_content"] = " "
    return out


def _error(
    status_code: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
    side: str | None = None,
    extra_headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    headers = {"x-deepseek-router-route": side or "none"}
    if extra_headers:
        headers.update(extra_headers)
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
    if target.opencode_session:
        if not session:
            session = f"oneshot-{uuid.uuid4().hex[:16]}"
        headers["x-opencode-session"] = session
        headers.update(ATTRIBUTION_HEADERS)
    return headers


def _response_headers(upstream: httpx.Response, side: str, provider_name: str) -> dict[str, str]:
    headers = {
        key: value
        for key, value in upstream.headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS
    }
    headers["x-deepseek-router-route"] = side
    headers["x-deepseek-router-provider"] = provider_name
    return headers


def _retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(str(raw).strip()))
    except ValueError:
        return None


@dataclass
class ProviderRuntime:
    target: Target
    failures: int = 0
    errors: int = 0
    successes: int = 0
    cooldown_until: float = 0.0
    last_error: str | None = None
    last_status: int | None = None


def create_app(
    settings: Settings | None = None,
    *,
    env: Mapping[str, str] | None = None,
    now_fn: Callable[[], datetime] | None = None,
    monotonic_fn: Callable[[], float] | None = None,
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

    monotonic = monotonic_fn or time.monotonic
    counts = {OFFPEAK: 0, PEAK: 0}
    errors = {OFFPEAK: 0, PEAK: 0}
    pools: dict[str, list[ProviderRuntime]] = {
        side: [ProviderRuntime(target) for target in providers_for(side, settings)]
        for side in (OFFPEAK, PEAK)
    }

    def record_failure(
        rt: ProviderRuntime,
        *,
        status: int | None = None,
        message: str = "",
        retry_after: float | None = None,
    ) -> float:
        rt.failures += 1
        rt.errors += 1
        rt.last_status = status
        rt.last_error = message[:500]
        exponent = min(rt.failures - 1, 60)
        try:
            base_delay = settings.backoff_base_seconds * (settings.backoff_factor ** exponent)
        except OverflowError:
            base_delay = settings.backoff_max_seconds
        delay = min(max(base_delay, retry_after or 0.0), settings.backoff_max_seconds)
        if settings.backoff_jitter:
            delay *= 1.0 + random.uniform(-settings.backoff_jitter, settings.backoff_jitter)
            delay = max(0.0, min(delay, settings.backoff_max_seconds))
        rt.cooldown_until = monotonic() + delay
        return delay

    def record_success(rt: ProviderRuntime, *, status: int = 200) -> None:
        rt.successes += 1
        rt.failures = 0
        rt.cooldown_until = 0.0
        rt.last_error = None
        rt.last_status = status

    def provider_status(rt: ProviderRuntime, now_m: float) -> dict[str, Any]:
        remaining = max(0.0, rt.cooldown_until - now_m)
        return {
            "name": rt.target.name,
            "model": rt.target.model,
            "base_url": rt.target.base_url,
            "opencode_session": rt.target.opencode_session,
            "ready": remaining <= 0.0,
            "failures": rt.failures,
            "cooldown_remaining_seconds": int(math.ceil(remaining)) if remaining > 0 else 0,
            "successes": rt.successes,
            "errors": rt.errors,
            "last_status": rt.last_status,
            "last_error": rt.last_error,
        }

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
    application.state.pools = pools

    @application.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"ok": True, "service": "deepseek-router", "version": __version__}

    @application.get("/status")
    async def status() -> dict[str, Any]:
        now = clock()
        current = get_status(now, holidays)
        side = side_for(current)
        target = pools[side][0].target
        now_m = monotonic()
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
            "provider": target.name,
            "since_utc": _iso_z(current.since),
            "until_utc": _iso_z(current.until),
            "next_is_peak": current.next_is_peak,
            "next_side": PEAK if current.next_is_peak else OFFPEAK,
            "remaining_seconds": int(current.remaining_seconds),
            "holiday_calendar_years": years,
            "holiday_calendar_updated": holiday_meta.get("updated"),
            "requests": dict(counts),
            "errors": dict(errors),
            "provider_pools": {
                pool_side: [provider_status(rt, now_m) for rt in pools[pool_side]]
                for pool_side in (OFFPEAK, PEAK)
            },
            "backoff": {
                "base_seconds": settings.backoff_base_seconds,
                "factor": settings.backoff_factor,
                "max_seconds": settings.backoff_max_seconds,
                "jitter": settings.backoff_jitter,
            },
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
        counts[side] += 1
        pool = pools[side]
        requested_model = str(body.get("model") or "")
        incoming_session = request.headers.get("x-opencode-session") or None
        session = incoming_session or (
            f"oneshot-{uuid.uuid4().hex[:16]}"
            if any(rt.target.opencode_session for rt in pool)
            else None
        )

        now_m = monotonic()
        ready = [rt for rt in pool if rt.cooldown_until <= now_m]
        if not ready:
            errors[side] += 1
            wait = min(max(0.0, rt.cooldown_until - now_m) for rt in pool)
            retry_after = max(1, int(math.ceil(wait)))
            LOGGER.warning(
                "route=%s all providers cooling down; retry_in=%ds providers=%s",
                side, retry_after,
                ",".join(f"{rt.target.name}({provider_status(rt, now_m)['cooldown_remaining_seconds']}s)" for rt in pool),
            )
            return _error(
                503,
                f"DeepSeek router: all {side} providers are cooling down; retry in {retry_after}s",
                error_type="provider_unavailable",
                code="all_providers_cooling_down",
                side=side,
                extra_headers={"Retry-After": str(retry_after)},
            )

        client: httpx.AsyncClient = application.state.client
        last_failure: dict[str, Any] | None = None

        for attempt_index, rt in enumerate(ready, start=1):
            target = rt.target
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
                message = f"DeepSeek router: {target.key_env} is not set"
                delay = record_failure(rt, status=None, message=message)
                LOGGER.error(
                    "route=%s provider=%s attempt=%d configuration error: %s is not set delay=%.1fs",
                    side, target.name, attempt_index, target.key_env, delay,
                )
                last_failure = {
                    "kind": "json",
                    "status": 503,
                    "error_type": "configuration_error",
                    "code": "missing_upstream_key",
                    "message": message,
                    "provider": target.name,
                }
                continue

            url = target.base_url.rstrip("/") + "/chat/completions"
            payload = json.dumps(adapted, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            upstream_request = client.build_request("POST", url, headers=headers, content=payload)
            started = time.monotonic()

            try:
                upstream = await client.send(upstream_request, stream=is_stream)
            except httpx.TimeoutException as exc:
                message = f"DeepSeek router: upstream {target.label} timed out ({type(exc).__name__})"
                delay = record_failure(rt, status=None, message=f"{type(exc).__name__}: {str(exc)[:200]}")
                LOGGER.warning(
                    "route=%s provider=%s attempt=%d requested_model=%s upstream=%s timeout=%s "
                    "delay=%.1fs elapsed_ms=%.0f",
                    side, target.name, attempt_index, requested_model, target.model,
                    type(exc).__name__, delay, (time.monotonic() - started) * 1000,
                )
                last_failure = {
                    "kind": "json",
                    "status": 504,
                    "error_type": "upstream_timeout",
                    "code": "upstream_timeout",
                    "message": message,
                    "provider": target.name,
                }
                continue
            except httpx.RequestError as exc:
                message = f"DeepSeek router: upstream {target.label} request failed: {type(exc).__name__}"
                delay = record_failure(rt, status=None, message=f"{type(exc).__name__}: {str(exc)[:200]}")
                LOGGER.warning(
                    "route=%s provider=%s attempt=%d requested_model=%s upstream=%s error=%s: %s "
                    "delay=%.1fs elapsed_ms=%.0f",
                    side, target.name, attempt_index, requested_model, target.model,
                    type(exc).__name__, str(exc)[:200], delay, (time.monotonic() - started) * 1000,
                )
                last_failure = {
                    "kind": "json",
                    "status": 502,
                    "error_type": "upstream_error",
                    "code": "upstream_unreachable",
                    "message": message,
                    "provider": target.name,
                }
                continue

            latency_ms = (time.monotonic() - started) * 1000
            out_headers = _response_headers(upstream, side, target.name)

            if upstream.status_code >= 400:
                try:
                    content = await upstream.aread()
                except httpx.RequestError as exc:
                    await upstream.aclose()
                    message = f"DeepSeek router: upstream {target.label} response failed: {type(exc).__name__}"
                    delay = record_failure(rt, status=None, message=f"{type(exc).__name__}: {str(exc)[:200]}")
                    LOGGER.warning(
                        "route=%s provider=%s attempt=%d read_error=%s: %s delay=%.1fs",
                        side, target.name, attempt_index, type(exc).__name__, str(exc)[:200], delay,
                    )
                    last_failure = {
                        "kind": "json",
                        "status": 502,
                        "error_type": "upstream_error",
                        "code": "upstream_read_failed",
                        "message": message,
                        "provider": target.name,
                    }
                    continue
                await upstream.aclose()
                preview = content[:300].decode("utf-8", "replace")
                if upstream.status_code in NON_RETRYABLE_HTTP_STATUSES:
                    rt.errors += 1
                    rt.last_status = upstream.status_code
                    rt.last_error = f"HTTP {upstream.status_code}: {preview}"
                    errors[side] += 1
                    LOGGER.warning(
                        "route=%s provider=%s attempt=%d requested_model=%s upstream_model=%s "
                        "status=%d non_retryable latency_ms=%.0f",
                        side, target.name, attempt_index, requested_model, target.model,
                        upstream.status_code, latency_ms,
                    )
                    return Response(content=content, status_code=upstream.status_code, headers=out_headers)

                retry_after = _retry_after_seconds(upstream.headers)
                delay = record_failure(
                    rt,
                    status=upstream.status_code,
                    message=f"HTTP {upstream.status_code}: {preview}",
                    retry_after=retry_after,
                )
                LOGGER.warning(
                    "route=%s provider=%s attempt=%d requested_model=%s upstream_model=%s "
                    "status=%d retry_after=%s delay=%.1fs latency_ms=%.0f body=%s",
                    side, target.name, attempt_index, requested_model, target.model,
                    upstream.status_code, retry_after, delay, latency_ms, preview.replace("\n", " ")[:200],
                )
                last_failure = {
                    "kind": "http",
                    "status": upstream.status_code,
                    "content": content,
                    "headers": out_headers,
                    "provider": target.name,
                }
                continue

            record_success(rt, status=upstream.status_code)
            LOGGER.info(
                "route=%s reason=%s holiday=%r provider=%s attempts=%d requested_model=%s "
                "upstream_model=%s stream=%s status=%d latency_ms=%.0f",
                side, current.reason, current.holiday, target.name, attempt_index,
                requested_model, target.model, is_stream, upstream.status_code, latency_ms,
            )

            if is_stream:
                async def stream_body(
                    upstream=upstream,
                    rt=rt,
                    target=target,
                ) -> AsyncIterator[bytes]:
                    try:
                        async for chunk in upstream.aiter_bytes():
                            yield chunk
                    except Exception as exc:
                        rt.errors += 1
                        rt.last_error = f"stream error: {type(exc).__name__}: {str(exc)[:200]}"
                        LOGGER.warning(
                            "route=%s provider=%s upstream_model=%s stream_error=%s: %s",
                            side, target.name, target.model, type(exc).__name__, str(exc)[:200],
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
                await upstream.aclose()
                message = f"DeepSeek router: upstream {target.label} response failed: {type(exc).__name__}"
                delay = record_failure(rt, status=None, message=f"{type(exc).__name__}: {str(exc)[:200]}")
                LOGGER.warning(
                    "route=%s provider=%s attempt=%d read_error=%s: %s delay=%.1fs",
                    side, target.name, attempt_index, type(exc).__name__, str(exc)[:200], delay,
                )
                last_failure = {
                    "kind": "json",
                    "status": 502,
                    "error_type": "upstream_error",
                    "code": "upstream_read_failed",
                    "message": message,
                    "provider": target.name,
                }
                continue
            await upstream.aclose()
            return Response(content=content, status_code=upstream.status_code, headers=out_headers)

        errors[side] += 1
        LOGGER.warning(
            "route=%s all %d provider attempt(s) failed last_provider=%s",
            side, len(ready), last_failure.get("provider") if last_failure else None,
        )
        if last_failure is None:
            return _error(
                502,
                "DeepSeek router: no upstream provider available",
                error_type="upstream_error",
                code="no_provider",
                side=side,
            )
        if last_failure["kind"] == "http":
            return Response(
                content=last_failure["content"],
                status_code=last_failure["status"],
                headers=last_failure["headers"],
            )
        return _error(
            last_failure["status"],
            last_failure["message"],
            error_type=last_failure["error_type"],
            code=last_failure["code"],
            side=side,
        )

    @application.api_route("/v1/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def unsupported(rest: str) -> Any:
        return _error(
            404,
            f"DeepSeek router only implements /v1/chat/completions and /v1/models (got /v1/{rest})",
            error_type="invalid_request_error",
            code="unsupported_endpoint",
        )

    return application
