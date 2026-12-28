"""Regression tests for the 2026-12-28 audit findings."""

from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from typing import Any, Callable

import httpx
from fastapi.testclient import TestClient
from starlette.requests import Request

from deepseek_router.env import ensure_router_token, parse_env_file
from deepseek_router.router import (
    PEAK,
    Settings,
    Target,
    _authorized,
    _upstream_headers,
    create_app,
)
from deepseek_router.schedule import as_utc, build_holidays, get_status

HOLIDAYS = Path(__file__).resolve().parent.parent / "data" / "holidays.json"
AUTH = {"Authorization": "Bearer router-secret"}
PEAK_NOW = "2026-12-24T02:30:00Z"
OFFPEAK_NOW = "2026-12-23T13:36:00Z"
BASE_ENV = {
    "DEEPSEEK_ROUTER_TOKEN": "router-secret",
    "DEEPSEEK_API_KEY": "ds-key",
    "OPENCODE_GO_API_KEY": "go-key",
    "AI_GATEWAY_API_KEY": "gw-key",
}
POOL_ENV = {
    "DEEPSEEK_ROUTER_PEAK_FALLBACK_1_BASE_URL": "https://ai-gateway.vercel.sh/v1",
    "DEEPSEEK_ROUTER_PEAK_FALLBACK_1_MODEL": "deepseek/deepseek-v4.1-flash",
    "DEEPSEEK_ROUTER_PEAK_FALLBACK_1_KEY_ENV": "AI_GATEWAY_API_KEY",
    "DEEPSEEK_ROUTER_PEAK_FALLBACK_1_NAME": "vercel-ai-gateway",
}
OFFPEAK_POOL_ENV = {
    "DEEPSEEK_ROUTER_OFFPEAK_FALLBACK_1_BASE_URL": "https://ai-gateway.vercel.sh/v1",
    "DEEPSEEK_ROUTER_OFFPEAK_FALLBACK_1_MODEL": "deepseek/deepseek-v4.1-flash",
    "DEEPSEEK_ROUTER_OFFPEAK_FALLBACK_1_KEY_ENV": "AI_GATEWAY_API_KEY",
    "DEEPSEEK_ROUTER_OFFPEAK_FALLBACK_1_NAME": "vercel-ai-gateway",
}


def dt(text: str) -> datetime:
    return as_utc(datetime.fromisoformat(text.replace("Z", "+00:00")))


def ok_response(content: str = "ok") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": "test-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def error_response(status_code: int, message: str, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        status_code,
        json={"error": {"message": message, "type": "upstream_error"}},
        headers=headers,
    )


def request_body(**overrides: Any) -> dict[str, Any]:
    body = {
        "model": "deepseek-auto",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "high",
        "stream": False,
    }
    body.update(overrides)
    return body


class FailingStream(httpx.AsyncByteStream):
    def __init__(self, chunk: bytes = b'data: {"choices":[{"delta":{"content":"par"}}]}\n\n'):
        self.chunk = chunk

    async def __aiter__(self):
        yield self.chunk
        raise httpx.ReadError("mid-stream failure")


class Upstream:
    def __init__(self, handler: Callable[[httpx.Request], httpx.Response]):
        self.handler = handler
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.bodies.append(json.loads(request.content))
        return self.handler(request)

    @property
    def hosts(self) -> list[str]:
        return [request.url.host for request in self.requests]


def make_client(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    now: str = PEAK_NOW,
    extra_env: dict[str, str] | None = None,
    env_remove: tuple[str, ...] = (),
    settings_overrides: dict[str, Any] | None = None,
    monotonic: Callable[[], float] | None = None,
    raise_server_exceptions: bool = True,
    include_pool: bool = True,
) -> TestClient:
    env = {**BASE_ENV, **POOL_ENV, **(extra_env or {})} if include_pool else {**BASE_ENV, **(extra_env or {})}
    for key in env_remove:
        env.pop(key, None)
    overrides: dict[str, Any] = {"holidays_path": HOLIDAYS, "backoff_jitter": 0.0}
    overrides.update(settings_overrides or {})
    settings = Settings.from_env(env).with_overrides(**overrides)
    app = create_app(
        settings,
        env=env,
        now_fn=lambda: dt(now),
        monotonic_fn=monotonic,
        transport=httpx.MockTransport(handler),
    )
    return TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=raise_server_exceptions)


def peak_pool(client: TestClient) -> list[dict[str, Any]]:
    return client.get("/status", headers=AUTH).json()["provider_pools"]["peak"]


def offpeak_pool(client: TestClient) -> list[dict[str, Any]]:
    return client.get("/status", headers=AUTH).json()["provider_pools"]["offpeak"]


class AuditFixesTest(unittest.TestCase):
    # H1 -------------------------------------------------------------------
    def test_midstream_failure_cools_provider_and_does_not_reset_backoff(self):
        now = [1000.0]
        calls = [0]

        def handler(request: httpx.Request) -> httpx.Response:
            calls[0] += 1
            if calls[0] == 1:
                return error_response(429, "rate limited")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=FailingStream(),
            )

        with make_client(
            handler,
            monotonic=lambda: now[0],
            include_pool=False,
            settings_overrides={
                "backoff_base_seconds": 60.0,
                "backoff_factor": 2.0,
                "backoff_max_seconds": 1800.0,
            },
        ) as client:
            first = client.post("/v1/chat/completions", headers=AUTH, json=request_body(stream=False))
            self.assertEqual(first.status_code, 429)
            pool = peak_pool(client)
            self.assertEqual(pool[0]["failures"], 1)

            now[0] += 60.0
            with self.assertRaises(Exception):
                client.post("/v1/chat/completions", headers=AUTH, json=request_body(stream=True))
            pool = peak_pool(client)
            # Failure streak preserved and escalated to 2; the streaming 200
            # header must not have reset it.
            self.assertEqual(pool[0]["failures"], 2)
            self.assertEqual(pool[0]["cooldown_remaining_seconds"], 120)

    def test_streaming_success_records_success_on_completion(self):
        sse = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

        with make_client(handler) as client:
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body(stream=True))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, sse)
            pool = peak_pool(client)
            self.assertEqual(pool[0]["successes"], 1)
            self.assertEqual(pool[0]["failures"], 0)

    # M1 -------------------------------------------------------------------
    def test_request_body_limit_returns_413_without_calling_upstream(self):
        upstream = Upstream(lambda request: ok_response())
        with make_client(upstream, settings_overrides={"max_body_size_bytes": 200}) as client:
            response = client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json=request_body(messages=[{"role": "user", "content": "x" * 500}]),
            )
            self.assertEqual(response.status_code, 413)
            self.assertEqual(upstream.requests, [])

    def test_response_size_limit_is_enforced(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"x" * 500, headers={"content-type": "application/json"})

        with make_client(handler, settings_overrides={"max_response_bytes": 100}) as client:
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 502)
            self.assertEqual(response.json()["error"]["code"], "upstream_response_too_large")
            self.assertEqual(peak_pool(client)[0]["failures"], 1)

    # M2 -------------------------------------------------------------------
    def test_auth_handles_non_ascii_and_wrong_scheme(self):
        def request_with(value: bytes) -> Request:
            scope = {
                "type": "http",
                "method": "GET",
                "path": "/v1/models",
                "headers": [(b"authorization", value)],
                "query_string": b"",
                "scheme": "http",
                "server": ("127.0.0.1", 9137),
                "client": ("127.0.0.1", 1),
                "root_path": "",
                "http_version": "1.1",
            }
            return Request(scope)

        self.assertTrue(_authorized(request_with(b"Bearer router-secret"), "router-secret"))
        self.assertFalse(_authorized(request_with(b"Bearer \x80"), "router-secret"))
        self.assertFalse(_authorized(request_with(b"Basic router-secret"), "router-secret"))
        self.assertFalse(_authorized(request_with(b"Bearer Bearer router-secret"), "router-secret"))

        with make_client(lambda request: ok_response()) as client:
            for header in ("Basic router-secret", "Bearer Router-secret", "Bearer "):
                response = client.get("/v1/models", headers={"Authorization": header})
                self.assertEqual(response.status_code, 401)

    # M3 -------------------------------------------------------------------
    def test_status_requires_token_and_host_header_is_checked(self):
        with make_client(lambda request: ok_response()) as client:
            self.assertEqual(client.get("/status").status_code, 401)
            self.assertEqual(client.get("/status", headers=AUTH).status_code, 200)
            self.assertEqual(
                client.get("/status", headers={**AUTH, "Host": "evil.example"}).status_code,
                400,
            )
            self.assertEqual(
                client.get("/healthz", headers={"Host": "evil.example"}).status_code,
                400,
            )

    def test_upstream_error_body_not_exposed_in_status_or_logs(self):
        secret = "SECRET_UPSTREAM_ECHO"

        def handler(request: httpx.Request) -> httpx.Response:
            return error_response(429, f"rate limited {secret}")

        with make_client(handler) as client:
            with self.assertLogs("deepseek_router", level="WARNING") as logs:
                response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 429)
            self.assertNotIn(secret, "\n".join(logs.output))
            status = client.get("/status", headers=AUTH)
            self.assertNotIn(secret, status.text)
            self.assertEqual(status.json()["provider_pools"]["peak"][0]["last_error"], "HTTP 429")

    def test_upstream_error_logs_do_not_include_body(self):
        secret = "PROMPT_SECRET_123"
        with make_client(lambda request: error_response(401, f"bad key {secret}")) as client:
            with self.assertLogs("deepseek_router", level="WARNING") as logs:
                client.post(
                    "/v1/chat/completions",
                    headers=AUTH,
                    json=request_body(messages=[{"role": "user", "content": secret}]),
                )
            self.assertNotIn(secret, "\n".join(logs.output))

    # M4 / L4 / L16 / L20 ------------------------------------------------
    def test_invalid_json_shapes_are_rejected_with_structured_400(self):
        handler = Upstream(lambda request: ok_response())
        with make_client(handler) as client:
            cases = [
                (b"not json", 400, "invalid_json"),
                (b"[]", 400, "invalid_json"),
                (b"\xff", 400, "invalid_encoding"),
                (b'{"model":"deepseek-auto","messages":[],"temperature":NaN,"stream":false}', 400, "invalid_json"),
                (b'{"model":"deepseek-auto","messages":[],"temperature":1e999,"stream":false}', 400, "invalid_request"),
                (b'{"model":"deepseek-auto","messages":[],"stream":"false"}', 400, "invalid_request"),
                (b'{"model":"deepseek-auto","messages":[{"role":"user","content":"\\ud800"}],"stream":false}', 400, "invalid_request"),
                (b'{"model":"deepseek-auto","messages":' + b"[" * 200 + b"]" * 200 + b',"stream":false}', 400, "invalid_request"),
            ]
            for raw, status_code, code in cases:
                with self.subTest(raw=raw[:60]):
                    response = client.post(
                        "/v1/chat/completions",
                        headers={**AUTH, "Content-Type": "application/json"},
                        content=raw,
                    )
                    self.assertEqual(response.status_code, status_code, response.text)
                    self.assertEqual(response.json()["error"]["code"], code)
            self.assertEqual(handler.requests, [])

    def test_non_ascii_session_header_is_replaced_with_ascii(self):
        target = Target(
            side=PEAK,
            name="opencode-go",
            label="OpenCode Go",
            base_url="https://opencode.ai/zen/go/v1",
            model="deepseek-v4.1-flash",
            key_env="OPENCODE_GO_API_KEY",
        )
        headers = _upstream_headers(
            target,
            {"OPENCODE_GO_API_KEY": "go-key"},
            session="bad\u0080session",
            stream=False,
        )
        self.assertIsNotNone(headers)
        assert headers is not None
        self.assertTrue(headers["x-opencode-session"].isascii())
        self.assertTrue(headers["x-opencode-session"].startswith("oneshot-"))

    # M5 -------------------------------------------------------------------
    def test_retry_after_jitter_never_undercuts_requested_delay(self):
        now = [1000.0]

        def handler(request: httpx.Request) -> httpx.Response:
            return error_response(429, "limit", {"Retry-After": "120"})

        with make_client(
            handler,
            monotonic=lambda: now[0],
            settings_overrides={
                "backoff_base_seconds": 10.0,
                "backoff_factor": 2.0,
                "backoff_max_seconds": 1000.0,
                "backoff_jitter": 0.4,
            },
        ) as client:
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 429)
            remaining = peak_pool(client)[0]["cooldown_remaining_seconds"]
            self.assertGreaterEqual(remaining, 120)
            self.assertLessEqual(remaining, 168)

    def test_retry_after_http_date_is_parsed(self):
        future = datetime.now(timezone.utc) + timedelta(seconds=120)
        header = format_datetime(future, usegmt=True)
        now = [1000.0]

        def handler(request: httpx.Request) -> httpx.Response:
            return error_response(429, "limit", {"Retry-After": header})

        with make_client(handler, monotonic=lambda: now[0]) as client:
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 429)
            remaining = peak_pool(client)[0]["cooldown_remaining_seconds"]
            self.assertGreaterEqual(remaining, 110)
            self.assertLessEqual(remaining, 122)

    # M6 / M7 / M10 / L1 / L3 / L5 / L6 / L7 / L10 / L12 / L15 / L23 -----
    def test_offpeak_failover_and_streaming_failover(self):
        def offpeak_handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "api.deepseek.com":
                return error_response(500, "primary down")
            return ok_response("fallback")

        upstream = Upstream(offpeak_handler)
        with make_client(upstream, now=OFFPEAK_NOW, extra_env={**OFFPEAK_POOL_ENV, **{
            k: v for k, v in POOL_ENV.items() if k.startswith("DEEPSEEK_ROUTER_OFFPEAK")
        }}) as client:
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.headers["x-deepseek-router-provider"], "vercel-ai-gateway")
            self.assertEqual(upstream.hosts, ["api.deepseek.com", "ai-gateway.vercel.sh"])

        sse = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'

        def streaming_handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "opencode.ai":
                return error_response(429, "blocked")
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

        upstream = Upstream(streaming_handler)
        with make_client(upstream) as client:
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body(stream=True))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, sse)
            self.assertEqual(response.headers["x-deepseek-router-provider"], "vercel-ai-gateway")
            self.assertEqual(upstream.hosts, ["opencode.ai", "ai-gateway.vercel.sh"])
            pool = peak_pool(client)
            self.assertEqual(pool[0]["failures"], 1)
            self.assertEqual(pool[1]["successes"], 1)

    def test_non_retryable_statuses_do_not_fail_over(self):
        for status_code in (400, 413, 415, 422):
            with self.subTest(status=status_code):
                def handler(request: httpx.Request, code=status_code) -> httpx.Response:
                    if request.url.host == "opencode.ai":
                        return error_response(code, "request rejected")
                    return ok_response()

                upstream = Upstream(handler)
                with make_client(upstream) as client:
                    response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
                    self.assertEqual(response.status_code, status_code)
                    self.assertEqual(upstream.hosts, ["opencode.ai"])
                    pool = peak_pool(client)
                    self.assertEqual(pool[0]["failures"], 0)
                    self.assertEqual(pool[0]["errors"], 1)

    def test_missing_key_does_not_start_cooldown(self):
        def never(request: httpx.Request) -> httpx.Response:
            raise AssertionError("upstream must not be called without a key")

        upstream = Upstream(never)
        with make_client(upstream, env_remove=("OPENCODE_GO_API_KEY",), include_pool=False) as client:
            # Remove pool fallback so only the missing-key primary remains.
            first = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            second = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(first.status_code, 503)
            self.assertEqual(second.status_code, 503)
            self.assertEqual(first.json()["error"]["code"], "missing_upstream_key")
            self.assertEqual(second.json()["error"]["code"], "missing_upstream_key")
            pool = peak_pool(client)
            self.assertEqual(pool[0]["failures"], 0)
            self.assertEqual(pool[0]["cooldown_remaining_seconds"], 0)
            self.assertEqual(upstream.requests, [])

    def test_extra_holidays_wiring(self):
        upstream = Upstream(lambda request: ok_response())
        with make_client(upstream, extra_env={"DEEPSEEK_ROUTER_EXTRA_HOLIDAYS": "2026-12-24"}) as client:
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["x-deepseek-router-route"], "offpeak")
            self.assertEqual(upstream.hosts, ["api.deepseek.com"])

    def test_peak_unrecognized_reasoning_effort_is_documented_and_dropped(self):
        upstream = Upstream(lambda request: ok_response())
        with make_client(upstream) as client:
            response = client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json=request_body(reasoning_effort="bogus"),
            )
            self.assertEqual(response.status_code, 200)
            body = upstream.bodies[0]
            self.assertEqual(body.get("thinking"), {"type": "enabled"})
            self.assertNotIn("reasoning_effort", body)

    def test_settings_reject_non_finite_backoff(self):
        with self.assertRaises(ValueError):
            Settings(backoff_base_seconds=float("nan"))
        with self.assertRaises(ValueError):
            Settings.from_env({**BASE_ENV, "DEEPSEEK_ROUTER_BACKOFF_FACTOR": "nan"})

    def test_redirect_is_not_treated_as_success(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "opencode.ai":
                return httpx.Response(302, headers={"Location": "https://evil.example/"}, content=b"")
            return ok_response("fallback")

        upstream = Upstream(handler)
        with make_client(upstream) as client:
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["x-deepseek-router-provider"], "vercel-ai-gateway")
            self.assertNotIn("location", response.headers)
            self.assertEqual(peak_pool(client)[0]["last_error"], "HTTP 302 redirect")

    def test_cookie_isolation_and_duplicate_response_headers(self):
        upstream = Upstream(lambda request: httpx.Response(
            200,
            headers=[
                ("content-type", "application/json"),
                ("set-cookie", "a=1"),
                ("set-cookie", "b=2"),
                ("x-dup", "one"),
                ("x-dup", "two"),
                ("www-authenticate", "Basic a"),
                ("www-authenticate", "Bearer b"),
            ],
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        ))
        with make_client(upstream) as client:
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("set-cookie", response.headers)
            self.assertEqual(response.headers.get("x-dup"), "one, two")
            self.assertEqual(response.headers.get("www-authenticate"), "Basic a")
            client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(len(upstream.requests), 2)
            for request in upstream.requests:
                self.assertNotIn("cookie", request.headers)

    def test_fallback_numbering_gap_is_rejected(self):
        env = {
            **BASE_ENV,
            "DEEPSEEK_ROUTER_PEAK_FALLBACK_1_BASE_URL": "https://a.example/v1",
            "DEEPSEEK_ROUTER_PEAK_FALLBACK_1_MODEL": "m",
            "DEEPSEEK_ROUTER_PEAK_FALLBACK_1_KEY_ENV": "K",
            "DEEPSEEK_ROUTER_PEAK_FALLBACK_3_BASE_URL": "https://c.example/v1",
            "DEEPSEEK_ROUTER_PEAK_FALLBACK_3_MODEL": "m",
            "DEEPSEEK_ROUTER_PEAK_FALLBACK_3_KEY_ENV": "K",
        }
        with self.assertRaises(ValueError):
            Settings.from_env(env)

    def test_schedule_does_not_raise_for_long_extra_holiday_span(self):
        holidays = build_holidays([], "2026-01-01..2030-12-31")
        status = get_status(datetime(2026, 12, 15, 12, tzinfo=timezone.utc), holidays)
        self.assertIsNone(status.until)
        self.assertEqual(status.reason, "no-upcoming-peak")
        self.assertFalse(status.is_peak)
        self.assertFalse(status.next_is_peak)

    # M8 / L2 --------------------------------------------------------------
    def test_env_parser_and_token_ensure(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(
                "# comment\n"
                " export  DEEPSEEK_ROUTER_TOKEN =  old-value  \n"
                "DEEPSEEK_ROUTER_TOKEN=second-value\n"
                "OTHER=value\n",
                encoding="utf-8",
            )
            parsed = parse_env_file(path)
            self.assertEqual(parsed["DEEPSEEK_ROUTER_TOKEN"], "old-value")
            self.assertEqual(parsed["OTHER"], "value")

            # An empty effective token is replaced with one unambiguous line.
            path.write_text("export DEEPSEEK_ROUTER_TOKEN=\nOTHER=ok\n", encoding="utf-8")
            os.chmod(path, 0o600)
            created, token = ensure_router_token(path)
            self.assertTrue(created)
            self.assertTrue(token)
            self.assertEqual(oct(path.stat().st_mode & 0o777), "0o600")
            self.assertEqual(parse_env_file(path)["DEEPSEEK_ROUTER_TOKEN"], token)
            self.assertEqual(path.read_text().count("DEEPSEEK_ROUTER_TOKEN="), 1)
            created2, token2 = ensure_router_token(path)
            self.assertFalse(created2)
            self.assertEqual(token2, token)


if __name__ == "__main__":
    unittest.main()
