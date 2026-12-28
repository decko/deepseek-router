"""Provider pool, failover, cooldown and exponential-backoff tests."""

from __future__ import annotations

import json
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import httpx
from fastapi.testclient import TestClient

from deepseek_router.router import Settings, create_app
from deepseek_router.schedule import as_utc

HOLIDAYS = Path(__file__).resolve().parent.parent / "data" / "holidays.json"
AUTH = {"Authorization": "Bearer router-secret"}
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
PEAK_NOW = "2026-12-24T02:30:00Z"


def dt(text: str) -> datetime:
    return as_utc(datetime.fromisoformat(text.replace("Z", "+00:00")))


def ok_response(model: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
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
    upstream: Upstream,
    *,
    now: str = PEAK_NOW,
    extra_env: dict[str, str] | None = None,
    monotonic: Callable[[], float] | None = None,
) -> TestClient:
    env = {**BASE_ENV, **POOL_ENV, **(extra_env or {})}
    settings = Settings.from_env(env).with_overrides(
        holidays_path=HOLIDAYS,
        backoff_jitter=0.0,
    )
    app = create_app(
        settings,
        env=env,
        now_fn=lambda: dt(now),
        monotonic_fn=monotonic,
        transport=httpx.MockTransport(upstream),
    )
    return TestClient(app, base_url="http://127.0.0.1")


def request_body(**overrides: Any) -> dict[str, Any]:
    body = {
        "model": "deepseek-auto",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "high",
        "stream": False,
    }
    body.update(overrides)
    return body


def peak_pool(client: TestClient) -> list[dict[str, Any]]:
    return client.get("/status", headers=AUTH).json()["provider_pools"]["peak"]


class ProviderPoolTest(unittest.TestCase):
    def test_peak_pool_fails_over_to_vercel_and_cools_down_opencode(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "opencode.ai":
                return error_response(403, "opencode blocked")
            return ok_response("deepseek/deepseek-v4.1-flash")

        upstream = Upstream(handler)
        with make_client(upstream) as client:
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.headers["x-deepseek-router-route"], "peak")
            self.assertEqual(response.headers["x-deepseek-router-provider"], "vercel-ai-gateway")
            self.assertEqual(response.json()["model"], "deepseek/deepseek-v4.1-flash")
            self.assertEqual(upstream.hosts, ["opencode.ai", "ai-gateway.vercel.sh"])
            self.assertEqual(upstream.requests[0].headers["authorization"], "Bearer go-key")
            self.assertIn("x-opencode-session", upstream.requests[0].headers)
            self.assertIn("http-referer", upstream.requests[0].headers)
            self.assertEqual(upstream.requests[1].headers["authorization"], "Bearer gw-key")
            self.assertNotIn("x-opencode-session", upstream.requests[1].headers)
            self.assertNotIn("http-referer", upstream.requests[1].headers)
            self.assertEqual(upstream.bodies[0]["model"], "deepseek-v4.1-flash")
            self.assertEqual(upstream.bodies[1]["model"], "deepseek/deepseek-v4.1-flash")

            status = client.get("/status", headers=AUTH).json()
            self.assertEqual(status["requests"]["peak"], 1)
            self.assertEqual(status["errors"]["peak"], 0)
            pool = status["provider_pools"]["peak"]
            self.assertEqual([p["name"] for p in pool], ["opencode-go", "vercel-ai-gateway"])
            self.assertEqual(pool[0]["failures"], 1)
            self.assertEqual(pool[0]["errors"], 1)
            self.assertEqual(pool[0]["last_status"], 403)
            self.assertGreater(pool[0]["cooldown_remaining_seconds"], 0)
            self.assertFalse(pool[0]["ready"])
            self.assertEqual(pool[1]["failures"], 0)
            self.assertEqual(pool[1]["successes"], 1)
            self.assertTrue(pool[1]["ready"])

            # The next request skips the cooling-down OpenCode provider.
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 200)
            self.assertEqual(upstream.hosts, ["opencode.ai", "ai-gateway.vercel.sh", "ai-gateway.vercel.sh"])
            pool = peak_pool(client)
            self.assertEqual(pool[0]["failures"], 1)
            self.assertEqual(pool[1]["successes"], 2)

    def test_backoff_doubles_then_succeeds_and_resets(self):
        now = [1000.0]
        fail_primary = [True]

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "opencode.ai":
                if fail_primary[0]:
                    return error_response(429, "rate limited")
                return ok_response("deepseek-v4.1-flash")
            return ok_response("deepseek/deepseek-v4.1-flash")

        upstream = Upstream(handler)
        with make_client(
            upstream,
            monotonic=lambda: now[0],
            extra_env={
                "DEEPSEEK_ROUTER_BACKOFF_BASE_SECONDS": "60",
                "DEEPSEEK_ROUTER_BACKOFF_FACTOR": "2",
                "DEEPSEEK_ROUTER_BACKOFF_MAX_SECONDS": "1800",
            },
        ) as client:
            # Failure 1 -> 60s cooldown
            self.assertEqual(client.post("/v1/chat/completions", headers=AUTH, json=request_body()).status_code, 200)
            pool = peak_pool(client)
            self.assertEqual(pool[0]["failures"], 1)
            self.assertEqual(pool[0]["cooldown_remaining_seconds"], 60)

            # Before expiry: skipped
            now[0] = 1059.0
            self.assertEqual(client.post("/v1/chat/completions", headers=AUTH, json=request_body()).status_code, 200)
            self.assertEqual(upstream.hosts, ["opencode.ai", "ai-gateway.vercel.sh", "ai-gateway.vercel.sh"])
            pool = peak_pool(client)
            self.assertEqual(pool[0]["failures"], 1)
            self.assertEqual(pool[0]["cooldown_remaining_seconds"], 1)

            # At expiry: probe again, fails -> 120s cooldown
            now[0] = 1060.0
            self.assertEqual(client.post("/v1/chat/completions", headers=AUTH, json=request_body()).status_code, 200)
            self.assertEqual(upstream.hosts[-2:], ["opencode.ai", "ai-gateway.vercel.sh"])
            pool = peak_pool(client)
            self.assertEqual(pool[0]["failures"], 2)
            self.assertEqual(pool[0]["cooldown_remaining_seconds"], 120)

            # At expiry: fails -> 240s cooldown
            now[0] = 1180.0
            self.assertEqual(client.post("/v1/chat/completions", headers=AUTH, json=request_body()).status_code, 200)
            pool = peak_pool(client)
            self.assertEqual(pool[0]["failures"], 3)
            self.assertEqual(pool[0]["cooldown_remaining_seconds"], 240)

            # Provider recovers; next probe succeeds and resets backoff.
            fail_primary[0] = False
            now[0] = 1420.0
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["x-deepseek-router-provider"], "opencode-go")
            self.assertEqual(upstream.hosts[-1], "opencode.ai")
            pool = peak_pool(client)
            self.assertEqual(pool[0]["failures"], 0)
            self.assertEqual(pool[0]["cooldown_remaining_seconds"], 0)
            self.assertTrue(pool[0]["ready"])
            self.assertIsNone(pool[0]["last_error"])
            self.assertGreaterEqual(pool[0]["successes"], 1)

    def test_backoff_honors_retry_after_and_caps(self):
        now = [2000.0]

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "opencode.ai":
                return error_response(429, "rate limited", {"Retry-After": "45"})
            return ok_response("deepseek/deepseek-v4.1-flash")

        upstream = Upstream(handler)
        with make_client(
            upstream,
            monotonic=lambda: now[0],
            extra_env={
                "DEEPSEEK_ROUTER_BACKOFF_BASE_SECONDS": "10",
                "DEEPSEEK_ROUTER_BACKOFF_FACTOR": "10",
                "DEEPSEEK_ROUTER_BACKOFF_MAX_SECONDS": "120",
            },
        ) as client:
            # Retry-After 45 is larger than base 10 -> 45s cooldown
            self.assertEqual(client.post("/v1/chat/completions", headers=AUTH, json=request_body()).status_code, 200)
            self.assertEqual(peak_pool(client)[0]["cooldown_remaining_seconds"], 45)

            # Next failure would be 100s (10 * 10)
            now[0] += 45
            self.assertEqual(client.post("/v1/chat/completions", headers=AUTH, json=request_body()).status_code, 200)
            self.assertEqual(peak_pool(client)[0]["cooldown_remaining_seconds"], 100)

            # Third failure would exceed max 120 -> capped at 120
            now[0] += 100
            self.assertEqual(client.post("/v1/chat/completions", headers=AUTH, json=request_body()).status_code, 200)
            self.assertEqual(peak_pool(client)[0]["cooldown_remaining_seconds"], 120)

    def test_non_retryable_400_does_not_try_fallback(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "opencode.ai":
                return error_response(400, "bad request")
            return ok_response("deepseek/deepseek-v4.1-flash")

        upstream = Upstream(handler)
        with make_client(upstream) as client:
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["error"]["message"], "bad request")
            self.assertEqual(response.headers["x-deepseek-router-provider"], "opencode-go")
            self.assertEqual(upstream.hosts, ["opencode.ai"])
            status = client.get("/status", headers=AUTH).json()
            self.assertEqual(status["errors"]["peak"], 1)
            pool = status["provider_pools"]["peak"]
            self.assertEqual(pool[0]["failures"], 0)
            self.assertEqual(pool[0]["cooldown_remaining_seconds"], 0)
            self.assertTrue(pool[0]["ready"])
            self.assertEqual(pool[1]["errors"], 0)

    def test_all_providers_fail_returns_last_upstream_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "opencode.ai":
                return error_response(403, "opencode blocked")
            return error_response(503, "vercel down")

        upstream = Upstream(handler)
        with make_client(upstream, monotonic=lambda: 5000.0) as client:
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["error"]["message"], "vercel down")
            self.assertEqual(response.headers["x-deepseek-router-provider"], "vercel-ai-gateway")
            self.assertEqual(upstream.hosts, ["opencode.ai", "ai-gateway.vercel.sh"])
            status = client.get("/status", headers=AUTH).json()
            self.assertEqual(status["errors"]["peak"], 1)
            pool = status["provider_pools"]["peak"]
            self.assertEqual([p["failures"] for p in pool], [1, 1])
            self.assertEqual([p["last_status"] for p in pool], [403, 503])

    def test_connect_timeout_falls_back(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "opencode.ai":
                raise httpx.ConnectTimeout("connect timed out")
            return ok_response("deepseek/deepseek-v4.1-flash")

        upstream = Upstream(handler)
        with make_client(upstream, monotonic=lambda: 6000.0) as client:
            response = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.headers["x-deepseek-router-provider"], "vercel-ai-gateway")
            self.assertEqual(upstream.hosts, ["opencode.ai", "ai-gateway.vercel.sh"])
            pool = client.get("/status", headers=AUTH).json()["provider_pools"]["peak"]
            self.assertEqual(pool[0]["failures"], 1)
            self.assertIn("ConnectTimeout", pool[0]["last_error"])

    def test_all_providers_cooling_down_returns_503(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return error_response(429, "rate limited")

        upstream = Upstream(handler)
        with make_client(upstream, monotonic=lambda: 7000.0) as client:
            first = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(first.status_code, 429)
            self.assertEqual(upstream.hosts, ["opencode.ai", "ai-gateway.vercel.sh"])

            second = client.post("/v1/chat/completions", headers=AUTH, json=request_body())
            self.assertEqual(second.status_code, 503)
            self.assertEqual(second.json()["error"]["code"], "all_providers_cooling_down")
            self.assertEqual(second.headers["retry-after"], "60")
            self.assertEqual(second.headers["x-deepseek-router-route"], "peak")
            self.assertEqual(len(upstream.requests), 2)
            status = client.get("/status", headers=AUTH).json()
            self.assertEqual(status["requests"]["peak"], 2)
            self.assertEqual(status["errors"]["peak"], 2)
            self.assertTrue(all(not p["ready"] for p in status["provider_pools"]["peak"]))


if __name__ == "__main__":
    unittest.main()
