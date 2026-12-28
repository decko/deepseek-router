"""OpenAI-compatible deterministic router for Hermes Agent.

Hermes calls this service as a normal ``chat_completions`` provider. On every
request the router checks the DeepSeek schedule (UTC, Chinese public holidays
included) and forwards the call to the selected side's ordered provider pool:

  off-peak  -> DeepSeek platform  (model ``deepseek-flash``)
  peak      -> OpenCode Go       (model ``deepseek-v4.1-flash``)

Each side can have ordered fallback providers. A failed provider is put into an
exponential-backoff cooldown (honoring Retry-After when present) so blocked or
rate-limited providers are skipped rather than retried on every request. If
every provider fails, the last upstream error is returned so Hermes surfaces it.
"""

from __future__ import annotations

import asyncio
import copy
import hmac
import json
import logging
import math
import random
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Mapping
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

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
    "set-cookie",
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
MAX_JSON_DEPTH = 128

ATTRIBUTION_HEADERS = {
    "HTTP-Referer": "https://hermes-agent.nousresearch.com",
    "X-Title": "Hermes Agent",
    "User-Agent": "hermes-agent",
}


class _NoCookieJar(httpx.Cookies):
    """Do not retain or replay upstream cookies between requests."""

    def extract_cookies(self, response: httpx.Response) -> None:  # pragma: no cover - httpx API
        return None


class _ClientDisconnected(Exception):
    pass


class _ResponseTooLarge(Exception):
    pass


class _RequestProblem(Exception):
    def __init__(self, status: int, message: str, code: str):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code


def _log_safe(value: Any, limit: int = 200) -> str:
    """Render untrusted text safely for one-line journal logs."""
    parts: list[str] = []
    for char in str(value):
        if char == "\\":
            parts.append("\\\\")
        elif char == "\n":
            parts.append("\\n")
        elif char == "\r":
            parts.append("\\r")
        elif char == "\t":
            parts.append("\\t")
        elif char.isprintable():
            parts.append(char)
        else:
            parts.append(f"\\x{ord(char):02x}")
    return "".join(parts)[:limit]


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
    max_body_size_bytes: int = 32 * 1024 * 1024
    max_response_bytes: int = 64 * 1024 * 1024
    max_error_body_bytes: int = 1024 * 1024
    shutdown_timeout: float = 10.0
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost")
    fake_now: datetime | None = None

    def __post_init__(self) -> None:
        if not 1 <= int(self.port) <= 65535:
            raise ValueError("port must be between 1 and 65535")
        for field_name in (
            "connect_timeout",
            "read_timeout",
            "backoff_base_seconds",
            "backoff_factor",
            "backoff_max_seconds",
            "backoff_jitter",
            "shutdown_timeout",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{field_name} must be a finite number")
        if self.connect_timeout <= 0 or self.read_timeout <= 0 or self.shutdown_timeout < 0:
            raise ValueError("timeouts must be positive")
        if self.backoff_base_seconds <= 0:
            raise ValueError("backoff_base_seconds must be > 0")
        if self.backoff_factor < 1:
            raise ValueError("backoff_factor must be >= 1")
        if self.backoff_max_seconds < self.backoff_base_seconds:
            raise ValueError("backoff_max_seconds must be >= backoff_base_seconds")
        if not 0.0 <= self.backoff_jitter <= 0.5:
            raise ValueError("backoff_jitter must be between 0 and 0.5")
        for field_name in ("max_body_size_bytes", "max_response_bytes", "max_error_body_bytes"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
        if not self.allowed_hosts or any(not h.strip() for h in self.allowed_hosts):
            raise ValueError("allowed_hosts must contain at least one host")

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
                parsed = float(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be a number, got {raw!r}") from exc
            if not math.isfinite(parsed):
                raise ValueError(f"{name} must be a finite number, got {raw!r}")
            return parsed

        def integer(name: str, default: str) -> int:
            raw = value(name, default)
            try:
                return int(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer, got {raw!r}") from exc

        def fallbacks(prefix: str) -> tuple[ProviderSpec, ...]:
            indices: set[int] = set()
            for key in source:
                head = f"{prefix}_FALLBACK_"
                if not key.startswith(head):
                    continue
                match = re.match(r"^(\d+)_", key[len(head):])
                if match:
                    indices.add(int(match.group(1)))
            if not indices:
                return ()
            if min(indices) < 1:
                raise ValueError(f"{prefix}_FALLBACK numbering starts at 1")
            expected = set(range(1, max(indices) + 1))
            missing = sorted(expected - indices)
            if missing:
                raise ValueError(f"{prefix}_FALLBACK_{missing[0]}_* is missing (numbering must be contiguous)")
            items: list[ProviderSpec] = []
            for index in sorted(indices):
                def f(field: str, default: str = "", idx: int = index) -> str:
                    raw = source.get(f"{prefix}_FALLBACK_{idx}_{field}")
                    return default if raw is None or not str(raw).strip() else str(raw).strip()

                base = f("BASE_URL")
                model = f("MODEL")
                key_env = f("KEY_ENV")
                if not base:
                    raise ValueError(f"{prefix}_FALLBACK_{index}_BASE_URL is required")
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
            return tuple(items)

        fake_raw = value("DEEPSEEK_ROUTER_FAKE_NOW", "")
        fake_now = None
        if fake_raw:
            fake_now = as_utc(datetime.fromisoformat(fake_raw.replace("Z", "+00:00")))
        allowed_hosts = tuple(
            host.strip() for host in value("DEEPSEEK_ROUTER_ALLOWED_HOSTS", "127.0.0.1,localhost").split(",")
            if host.strip()
        )
        return cls(
            host=value("DEEPSEEK_ROUTER_HOST", "127.0.0.1"),
            port=integer("DEEPSEEK_ROUTER_PORT", "9137"),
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
            backoff_base_seconds=number("DEEPSEEK_ROUTER_BACKOFF_BASE_SECONDS", "60"),
            backoff_factor=number("DEEPSEEK_ROUTER_BACKOFF_FACTOR", "2"),
            backoff_max_seconds=number("DEEPSEEK_ROUTER_BACKOFF_MAX_SECONDS", "1800"),
            backoff_jitter=number("DEEPSEEK_ROUTER_BACKOFF_JITTER", "0.2"),
            max_body_size_bytes=integer("DEEPSEEK_ROUTER_MAX_BODY_BYTES", str(32 * 1024 * 1024)),
            max_response_bytes=integer("DEEPSEEK_ROUTER_MAX_RESPONSE_BYTES", str(64 * 1024 * 1024)),
            max_error_body_bytes=integer("DEEPSEEK_ROUTER_MAX_ERROR_BODY_BYTES", str(1024 * 1024)),
            shutdown_timeout=number("DEEPSEEK_ROUTER_SHUTDOWN_TIMEOUT", "10"),
            allowed_hosts=allowed_hosts,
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
        # Peak providers accept top-level reasoning_effort for low..max. For
        # none/absent/unrecognized values, use the thinking toggle like the
        # DeepSeek/Kimi-compatible peak profiles; unrecognized values are
        # dropped rather than forwarded.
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


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _validate_json_value(value: Any, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise ValueError(f"JSON nesting exceeds {MAX_JSON_DEPTH} levels")
    if isinstance(value, str):
        if any(0xD800 <= ord(char) <= 0xDFFF for char in value):
            raise ValueError("strings must not contain lone surrogates")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("numbers must be finite")
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("object keys must be strings")
            _validate_json_value(key, depth + 1)
            _validate_json_value(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _validate_json_value(item, depth + 1)


def _parse_request_body(raw: bytes) -> dict[str, Any]:
    if len(raw) == 0:
        raise _RequestProblem(400, "Request body must be a JSON object", "invalid_json")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _RequestProblem(400, "Request body must be valid UTF-8", "invalid_encoding") from exc
    try:
        body = json.loads(text, parse_constant=_reject_json_constant)
    except RecursionError as exc:
        raise _RequestProblem(400, "Request body JSON nesting is too deep", "invalid_json") from exc
    except ValueError as exc:
        raise _RequestProblem(400, "Request body must be valid JSON", "invalid_json") from exc
    if not isinstance(body, dict):
        raise _RequestProblem(400, "Request body must be a JSON object", "invalid_json")
    try:
        _validate_json_value(body)
        if "stream" in body and not isinstance(body["stream"], bool):
            raise ValueError("'stream' must be a boolean")
    except ValueError as exc:
        raise _RequestProblem(400, f"Invalid request body: {exc}", "invalid_request") from exc
    return body


def _serialize_payload(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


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
    try:
        candidate = value.strip().encode("utf-8")
        expected = token.encode("utf-8")
    except UnicodeError:
        return False
    return hmac.compare_digest(candidate, expected)


def _safe_session(value: str | None) -> str | None:
    if not value or len(value) > 200:
        return None
    if all(0x20 <= ord(char) <= 0x7E for char in value):
        return value
    return None


def _upstream_headers(
    target: Target,
    env: Mapping[str, str],
    *,
    session: str | None,
    stream: bool,
) -> dict[str, str] | None:
    key = str(env.get(target.key_env) or "").strip()
    if not key:
        return None
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
        "Accept-Encoding": "identity",
        "User-Agent": f"deepseek-router/{__version__}",
    }
    if target.opencode_session:
        safe = _safe_session(session) or f"oneshot-{uuid.uuid4().hex[:16]}"
        headers["x-opencode-session"] = safe
        headers.update(ATTRIBUTION_HEADERS)
    return headers


def _response_headers(upstream: httpx.Response, side: str, provider_name: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, value in upstream.headers.multi_items():
        lower = key.lower()
        if lower in HOP_BY_HOP_HEADERS:
            continue
        if lower == "www-authenticate" and lower in headers:
            # Repeated challenges cannot be comma-merged; keep the first one.
            continue
        headers[lower] = value if lower not in headers else f"{headers[lower]}, {value}"
    headers["x-deepseek-router-route"] = side
    headers["x-deepseek-router-provider"] = provider_name
    return headers


def _parse_retry_after(headers: Mapping[str, str]) -> tuple[float | None, str | None]:
    raw = headers.get("retry-after")
    if not raw:
        return None, None
    raw_log = _log_safe(raw, 100)
    text = str(raw).strip()
    try:
        parsed = float(text)
        if math.isfinite(parsed):
            return max(0.0, parsed), raw_log
        return None, raw_log
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(text)
        if when is None:
            return None, raw_log
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds()), raw_log
    except (TypeError, ValueError, OverflowError):
        return None, raw_log


def _retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    return _parse_retry_after(headers)[0]


async def _read_limited(upstream: httpx.Response, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async for chunk in upstream.aiter_bytes():
        total += len(chunk)
        if total > limit:
            raise _ResponseTooLarge()
        chunks.append(chunk)
    return b"".join(chunks)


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
    holiday_year_list = sorted({int(key[:4]) for key in holidays})
    calendar_warning = None
    if not holiday_year_list:
        calendar_warning = "bundled holiday calendar is empty; update data/holidays.json or set DEEPSEEK_ROUTER_EXTRA_HOLIDAYS"
    elif datetime.now(timezone.utc).year > max(holiday_year_list):
        calendar_warning = (
            f"bundled holiday calendar ends in {max(holiday_year_list)}; "
            "update data/holidays.json or set DEEPSEEK_ROUTER_EXTRA_HOLIDAYS"
        )
    if calendar_warning:
        LOGGER.warning("%s", calendar_warning)
    if settings.fake_now is not None:
        LOGGER.warning(
            "DEEPSEEK_ROUTER_FAKE_NOW is set to %s; the schedule clock is pinned (testing only)",
            _iso_z(settings.fake_now),
        )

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
        now_m = monotonic()
        rt.errors += 1
        rt.last_status = status
        rt.last_error = _log_safe(message, 300)
        if rt.cooldown_until > now_m:
            # Concurrent request already put this provider into cooldown; do
            # not multiply the backoff for one incident.
            return max(0.0, rt.cooldown_until - now_m)
        rt.failures += 1
        exponent = min(rt.failures - 1, 60)
        try:
            base_delay = settings.backoff_base_seconds * (settings.backoff_factor ** exponent)
        except OverflowError:
            base_delay = settings.backoff_max_seconds
        delay = min(base_delay, settings.backoff_max_seconds)
        floor = 0.0
        if retry_after is not None:
            floor = min(max(retry_after, 0.0), settings.backoff_max_seconds)
            delay = max(delay, floor)
        if settings.backoff_jitter:
            delay *= 1.0 + random.uniform(-settings.backoff_jitter, settings.backoff_jitter)
        delay = min(max(max(delay, floor), 0.0), settings.backoff_max_seconds)
        rt.cooldown_until = now_m + delay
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
        async with httpx.AsyncClient(
            timeout=timeout,
            transport=transport,
        ) as client:
            # Discard upstream cookies: no shared jar across sessions or providers.
            client._cookies = _NoCookieJar()
            application.state.client = client
            yield

    application = FastAPI(
        title="DeepSeek Router",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
        max_body_size=settings.max_body_size_bytes,
    )
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))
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
    async def status(request: Request) -> Any:
        if not _authorized(request, token):
            return _error(401, "Invalid or missing router token", error_type="authentication_error", code="invalid_api_key")
        now = clock()
        current = get_status(now, holidays)
        side = side_for(current)
        target = pools[side][0].target
        now_m = monotonic()
        years = [str(year) for year in holiday_year_list]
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
            "holiday_calendar_warning": calendar_warning,
            "fake_now": _iso_z(settings.fake_now),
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
            "limits": {
                "max_body_size_bytes": settings.max_body_size_bytes,
                "max_response_bytes": settings.max_response_bytes,
                "max_error_body_bytes": settings.max_error_body_bytes,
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

        content_length = request.headers.get("content-length")
        if content_length:
            try:
                declared_length = int(content_length)
            except ValueError:
                return _error(400, "Invalid Content-Length header", code="invalid_content_length")
            if declared_length > settings.max_body_size_bytes:
                return _error(
                    413,
                    f"Request body exceeds {settings.max_body_size_bytes} bytes",
                    code="body_too_large",
                )

        try:
            raw = await request.body()
            if len(raw) > settings.max_body_size_bytes:
                return _error(
                    413,
                    f"Request body exceeds {settings.max_body_size_bytes} bytes",
                    code="body_too_large",
                )
            body = await asyncio.to_thread(_parse_request_body, raw)
        except _RequestProblem as exc:
            return _error(exc.status, exc.message, code=exc.code)
        except Exception:
            LOGGER.exception("request body parse failed unexpectedly")
            return _error(500, "DeepSeek router: internal request error", error_type="server_error", code="internal_error")
        if len(raw) > settings.max_body_size_bytes:
            return _error(413, f"Request body exceeds {settings.max_body_size_bytes} bytes", code="body_too_large")

        now = clock()
        current = get_status(now, holidays)
        side = side_for(current)
        counts[side] += 1
        pool = pools[side]
        requested_model_log = _log_safe(body.get("model") or "")
        incoming_session = request.headers.get("x-opencode-session") or None
        session = _safe_session(incoming_session) or (
            f"oneshot-{uuid.uuid4().hex[:16]}"
            if any(rt.target.opencode_session for rt in pool)
            else None
        )

        try:
            base_adapted = adapt_payload(body, pool[0].target)
            is_stream = bool(base_adapted.get("stream"))
            payload_by_id: dict[int, bytes] = {}
            for rt in pool:
                payload_obj = dict(base_adapted)
                payload_obj["model"] = rt.target.model
                payload_by_id[id(rt)] = await asyncio.to_thread(_serialize_payload, payload_obj)
        except (ValueError, TypeError, UnicodeError) as exc:
            LOGGER.warning("route=%s request payload rejected: %s", side, _log_safe(exc))
            return _error(400, "Request could not be prepared for upstream", code="invalid_request", side=side)
        except Exception:
            LOGGER.exception("route=%s payload preparation failed", side)
            return _error(500, "DeepSeek router: internal request error", error_type="server_error", code="internal_error", side=side)

        if await request.is_disconnected():
            LOGGER.info("route=%s client disconnected before provider selection", side)
            return Response(status_code=499)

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
        attempt_number = 0

        async def send_with_disconnect(req: httpx.Request) -> httpx.Response:
            task = asyncio.create_task(client.send(req, stream=is_stream))
            try:
                while not task.done():
                    done, _ = await asyncio.wait({task}, timeout=0.25)
                    if done:
                        break
                    if await request.is_disconnected():
                        task.cancel()
                        try:
                            await task
                        except BaseException:
                            pass
                        raise _ClientDisconnected()
                return task.result()
            except BaseException:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except BaseException:
                        pass
                raise

        for rt in ready:
            if rt.cooldown_until > monotonic():
                continue
            if await request.is_disconnected():
                LOGGER.info("route=%s client disconnected before provider attempt", side)
                return Response(status_code=499)
            attempt_number += 1
            target = rt.target
            headers = _upstream_headers(
                target,
                runtime_env,
                session=session,
                stream=is_stream,
            )
            if headers is None:
                message = f"DeepSeek router: {target.key_env} is not set"
                rt.errors += 1
                rt.last_status = None
                rt.last_error = _log_safe(message, 300)
                LOGGER.error(
                    "route=%s provider=%s attempt=%d configuration error: %s is not set",
                    side, target.name, attempt_number, target.key_env,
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

            try:
                url = target.base_url.rstrip("/") + "/chat/completions"
                upstream_request = client.build_request(
                    "POST",
                    url,
                    headers=headers,
                    content=payload_by_id[id(rt)],
                )
            except (ValueError, TypeError, UnicodeError, httpx.InvalidURL) as exc:
                LOGGER.warning(
                    "route=%s provider=%s attempt=%d request build rejected: %s",
                    side, target.name, attempt_number, _log_safe(f"{type(exc).__name__}: {exc}"),
                )
                return _error(400, "Request could not be prepared for upstream", code="invalid_request", side=side)
            except Exception:
                LOGGER.exception("route=%s provider=%s request build failed", side, target.name)
                return _error(500, "DeepSeek router: internal request error", error_type="server_error", code="internal_error", side=side)

            started = time.monotonic()
            try:
                upstream = await send_with_disconnect(upstream_request)
            except _ClientDisconnected:
                LOGGER.info("route=%s provider=%s attempt=%d client disconnected", side, target.name, attempt_number)
                return Response(status_code=499)
            except httpx.TimeoutException as exc:
                message = f"DeepSeek router: upstream {target.label} timed out ({type(exc).__name__})"
                delay = record_failure(rt, status=None, message=f"{type(exc).__name__}: {exc}")
                LOGGER.warning(
                    "route=%s provider=%s attempt=%d requested_model=%s upstream=%s timeout=%s "
                    "delay=%.1fs elapsed_ms=%.0f",
                    side, target.name, attempt_number, requested_model_log, target.model,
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
                delay = record_failure(rt, status=None, message=f"{type(exc).__name__}: {exc}")
                LOGGER.warning(
                    "route=%s provider=%s attempt=%d requested_model=%s upstream=%s error=%s: %s "
                    "delay=%.1fs elapsed_ms=%.0f",
                    side, target.name, attempt_number, requested_model_log, target.model,
                    type(exc).__name__, _log_safe(exc), delay, (time.monotonic() - started) * 1000,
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

            if 300 <= upstream.status_code < 400:
                try:
                    await _read_limited(upstream, min(settings.max_error_body_bytes, 64 * 1024))
                except (httpx.RequestError, _ResponseTooLarge):
                    pass
                await upstream.aclose()
                message = f"DeepSeek router: upstream {target.label} returned HTTP {upstream.status_code} redirect"
                delay = record_failure(rt, status=upstream.status_code, message=f"HTTP {upstream.status_code} redirect")
                LOGGER.warning(
                    "route=%s provider=%s attempt=%d requested_model=%s upstream_model=%s "
                    "status=%d redirect_delay=%.1fs",
                    side, target.name, attempt_number, requested_model_log, target.model,
                    upstream.status_code, delay,
                )
                last_failure = {
                    "kind": "json",
                    "status": 502,
                    "error_type": "upstream_error",
                    "code": "upstream_redirect",
                    "message": message,
                    "provider": target.name,
                }
                continue

            if upstream.status_code >= 400:
                try:
                    content = await _read_limited(upstream, settings.max_error_body_bytes)
                except _ResponseTooLarge:
                    await upstream.aclose()
                    message = f"DeepSeek router: upstream {target.label} error response too large"
                    delay = record_failure(rt, status=upstream.status_code, message=f"HTTP {upstream.status_code} error response too large")
                    LOGGER.warning(
                        "route=%s provider=%s attempt=%d status=%d error_response_too_large delay=%.1fs",
                        side, target.name, attempt_number, upstream.status_code, delay,
                    )
                    last_failure = {
                        "kind": "json",
                        "status": 502,
                        "error_type": "upstream_error",
                        "code": "upstream_response_too_large",
                        "message": message,
                        "provider": target.name,
                    }
                    continue
                except httpx.RequestError as exc:
                    await upstream.aclose()
                    message = f"DeepSeek router: upstream {target.label} response failed: {type(exc).__name__}"
                    delay = record_failure(rt, status=None, message=f"{type(exc).__name__}: {exc}")
                    LOGGER.warning(
                        "route=%s provider=%s attempt=%d read_error=%s: %s delay=%.1fs",
                        side, target.name, attempt_number, type(exc).__name__, _log_safe(exc), delay,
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
                if upstream.status_code in NON_RETRYABLE_HTTP_STATUSES:
                    rt.errors += 1
                    rt.last_status = upstream.status_code
                    rt.last_error = f"HTTP {upstream.status_code}"
                    errors[side] += 1
                    LOGGER.warning(
                        "route=%s provider=%s attempt=%d requested_model=%s upstream_model=%s "
                        "status=%d non_retryable latency_ms=%.0f",
                        side, target.name, attempt_number, requested_model_log, target.model,
                        upstream.status_code, latency_ms,
                    )
                    return Response(content=content, status_code=upstream.status_code, headers=out_headers)

                retry_after, retry_after_raw = _parse_retry_after(upstream.headers)
                delay = record_failure(
                    rt,
                    status=upstream.status_code,
                    message=f"HTTP {upstream.status_code}",
                    retry_after=retry_after,
                )
                LOGGER.warning(
                    "route=%s provider=%s attempt=%d requested_model=%s upstream_model=%s "
                    "status=%d retry_after=%s delay=%.1fs latency_ms=%.0f",
                    side, target.name, attempt_number, requested_model_log, target.model,
                    upstream.status_code, retry_after_raw, delay, latency_ms,
                )
                last_failure = {
                    "kind": "http",
                    "status": upstream.status_code,
                    "content": content,
                    "headers": out_headers,
                    "provider": target.name,
                }
                continue

            LOGGER.info(
                "route=%s reason=%s holiday=%r provider=%s attempts=%d requested_model=%s "
                "upstream_model=%s stream=%s status=%d latency_ms=%.0f",
                side, current.reason, current.holiday, target.name, attempt_number,
                requested_model_log, target.model, is_stream, upstream.status_code, latency_ms,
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
                        record_failure(rt, status=None, message=f"stream error: {type(exc).__name__}: {exc}")
                        LOGGER.warning(
                            "route=%s provider=%s upstream_model=%s stream_error=%s: %s",
                            side, target.name, target.model, type(exc).__name__, _log_safe(exc),
                        )
                        raise
                    else:
                        record_success(rt, status=upstream.status_code)
                    finally:
                        await upstream.aclose()

                return StreamingResponse(
                    stream_body(),
                    status_code=upstream.status_code,
                    headers=out_headers,
                )

            try:
                content = await _read_limited(upstream, settings.max_response_bytes)
            except _ResponseTooLarge:
                await upstream.aclose()
                message = f"DeepSeek router: upstream {target.label} response exceeds {settings.max_response_bytes} bytes"
                delay = record_failure(rt, status=upstream.status_code, message="response too large")
                LOGGER.warning(
                    "route=%s provider=%s attempt=%d status=%d response_too_large delay=%.1fs",
                    side, target.name, attempt_number, upstream.status_code, delay,
                )
                last_failure = {
                    "kind": "json",
                    "status": 502,
                    "error_type": "upstream_error",
                    "code": "upstream_response_too_large",
                    "message": message,
                    "provider": target.name,
                }
                continue
            except httpx.RequestError as exc:
                await upstream.aclose()
                message = f"DeepSeek router: upstream {target.label} response failed: {type(exc).__name__}"
                delay = record_failure(rt, status=None, message=f"{type(exc).__name__}: {exc}")
                LOGGER.warning(
                    "route=%s provider=%s attempt=%d read_error=%s: %s delay=%.1fs",
                    side, target.name, attempt_number, type(exc).__name__, _log_safe(exc), delay,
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
            record_success(rt, status=upstream.status_code)
            return Response(content=content, status_code=upstream.status_code, headers=out_headers)

        if attempt_number == 0:
            errors[side] += 1
            now_m2 = monotonic()
            wait = min(max(0.0, rt.cooldown_until - now_m2) for rt in pool)
            retry_after = max(1, int(math.ceil(wait)))
            return _error(
                503,
                f"DeepSeek router: all {side} providers are cooling down; retry in {retry_after}s",
                error_type="provider_unavailable",
                code="all_providers_cooling_down",
                side=side,
                extra_headers={"Retry-After": str(retry_after)},
            )

        errors[side] += 1
        LOGGER.warning(
            "route=%s all %d provider attempt(s) failed last_provider=%s",
            side, attempt_number, last_failure.get("provider") if last_failure else None,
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
