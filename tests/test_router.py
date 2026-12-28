"""HTTP-level router tests using a mocked upstream transport (no live calls)."""

from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
from fastapi.testclient import TestClient

from deepseek_router.router import Settings, create_app
from deepseek_router.schedule import as_utc

HOLIDAYS = Path(__file__).resolve().parent.parent / "data" / "holidays.json"
BASE_ENV = {
    "DEEPSEEK_ROUTER_TOKEN": "router-secret",
    "DEEPSEEK_API_KEY": "ds-key",
    "OPENCODE_GO_API_KEY": "go-key",
}
AUTH = {"Authorization": "Bearer router-secret"}


def dt(text: str) -> datetime:
    return as_utc(datetime.fromisoformat(text.replace("Z", "+00:00")))


class Recorder:
    def __init__(
        self,
        *,
        response_factory: Callable[[httpx.Request, dict[str, Any]], httpx.Response] | None = None,
        error: Exception | None = None,
    ):
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict[str, Any]] = []
        self.response_factory = response_factory
        self.error = error

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        self.bodies.append(body)
        if self.error is not None:
            raise self.error
        if self.response_factory is not None:
            return self.response_factory(request, body)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": body.get("model"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )


def assistant_with_tools() -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "reasoning": "private-summary",
        "reasoning_details": [{"type": "vendor.native_assistant"}],
        "reasoning_content": "thought",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "f", "arguments": "{}"},
        }],
    }


class RouterTest(unittest.TestCase):
    def client_for(
        self,
        now: str,
        recorder: Recorder,
        *,
        env: dict[str, str] | None = None,
    ) -> TestClient:
        settings = Settings(holidays_path=HOLIDAYS)
        app = create_app(
            settings,
            env=BASE_ENV if env is None else env,
            now_fn=lambda: dt(now),
            transport=httpx.MockTransport(recorder),
        )
        return TestClient(app, base_url="http://127.0.0.1")

    def test_auth_and_models(self):
        recorder = Recorder()
        with self.client_for("2026-12-23T13:36:00Z", recorder) as client:
            response = client.post("/v1/chat/completions", json={"model": "deepseek-auto", "messages": []})
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.json()["error"]["code"], "invalid_api_key")
            self.assertEqual(recorder.requests, [])

            response = client.post(
                "/v1/chat/completions",
                json={"model": "deepseek-auto", "messages": []},
                headers={"Authorization": "Bearer wrong"},
            )
            self.assertEqual(response.status_code, 401)
            self.assertEqual(recorder.requests, [])

            self.assertEqual(client.get("/v1/models").status_code, 401)
            response = client.get("/v1/models", headers=AUTH)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["data"][0]["id"], "deepseek-auto")

    def test_offpeak_routes_to_deepseek_platform(self):
        recorder = Recorder()
        with self.client_for("2026-12-23T13:36:00Z", recorder) as client:
            response = client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json={
                    "model": "deepseek-auto",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        assistant_with_tools(),
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "g", "arguments": "{}"},
                            }],
                        },
                        {"role": "tool", "tool_call_id": "call_1", "content": "tool result"},
                    ],
                    "reasoning_effort": "high",
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "x", "schema": {"type": "object"}},
                    },
                    "stream": False,
                },
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.headers["x-deepseek-router-route"], "offpeak")
            self.assertEqual(len(recorder.requests), 1)
            request = recorder.requests[0]
            self.assertEqual(str(request.url), "https://api.deepseek.com/v1/chat/completions")
            self.assertEqual(request.headers["authorization"], "Bearer ds-key")
            self.assertNotIn("x-opencode-session", request.headers)
            self.assertEqual(request.headers["accept-encoding"], "identity")

            body = recorder.bodies[0]
            self.assertEqual(body["model"], "deepseek-flash")
            self.assertEqual(body["thinking"], {"type": "enabled"})
            self.assertEqual(body["reasoning_effort"], "high")
            self.assertEqual(body["response_format"], {"type": "json_object"})

            first, second, tool = body["messages"][1], body["messages"][2], body["messages"][3]
            self.assertEqual(first["reasoning_content"], "thought")
            self.assertNotIn("reasoning", first)
            self.assertNotIn("reasoning_details", first)
            # Missing reasoning_content on a replayed tool-call turn gets the
            # same single-space pad Hermes uses for DeepSeek thinking mode.
            self.assertEqual(second["reasoning_content"], " ")
            self.assertEqual(tool["role"], "tool")

            status = client.get("/status", headers=AUTH).json()
            self.assertEqual(status["requests"]["offpeak"], 1)
            self.assertEqual(status["errors"]["offpeak"], 0)

    def test_peak_routes_to_opencode_go(self):
        recorder = Recorder()
        headers = dict(AUTH, **{"x-opencode-session": "conversation-123"})
        with self.client_for("2026-12-24T02:30:00Z", recorder) as client:
            response = client.post(
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": "deepseek-auto",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        assistant_with_tools(),
                        {"role": "tool", "tool_call_id": "call_1", "content": "tool result"},
                    ],
                    "reasoning_effort": "high",
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "x", "schema": {"type": "object"}},
                    },
                    "stream": False,
                },
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.headers["x-deepseek-router-route"], "peak")
            self.assertEqual(len(recorder.requests), 1)
            request = recorder.requests[0]
            self.assertEqual(str(request.url), "https://opencode.ai/zen/go/v1/chat/completions")
            self.assertEqual(request.headers["authorization"], "Bearer go-key")
            self.assertEqual(request.headers["x-opencode-session"], "conversation-123")
            self.assertEqual(request.headers["HTTP-Referer"], "https://hermes-agent.nousresearch.com")
            self.assertEqual(request.headers["X-Title"], "Hermes Agent")

            body = recorder.bodies[0]
            self.assertEqual(body["model"], "deepseek-v4.1-flash")
            self.assertEqual(body["reasoning_effort"], "high")
            self.assertNotIn("thinking", body)
            # OpenCode Go keeps json_schema; message sanitisation still applies.
            self.assertEqual(body["response_format"]["type"], "json_schema")
            self.assertEqual(body["messages"][1]["reasoning_content"], "thought")
            self.assertNotIn("reasoning", body["messages"][1])
            self.assertNotIn("reasoning_details", body["messages"][1])

    def test_peak_generates_session_header_when_absent(self):
        recorder = Recorder()
        with self.client_for("2026-12-24T02:30:00Z", recorder) as client:
            response = client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json={"model": "deepseek-auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(response.status_code, 200, response.text)
            session = recorder.requests[0].headers.get("x-opencode-session")
            self.assertTrue(session.startswith("oneshot-"), session)
            self.assertEqual(len(session), len("oneshot-") + 16)

    def test_schedule_boundaries(self):
        cases = [
            ("2026-12-24T00:59:59Z", "https://api.deepseek.com/v1/chat/completions", "deepseek-flash", "offpeak"),
            ("2026-12-24T01:00:00Z", "https://opencode.ai/zen/go/v1/chat/completions", "deepseek-v4.1-flash", "peak"),
            ("2026-12-24T03:59:59Z", "https://opencode.ai/zen/go/v1/chat/completions", "deepseek-v4.1-flash", "peak"),
            ("2026-12-24T04:00:00Z", "https://api.deepseek.com/v1/chat/completions", "deepseek-flash", "offpeak"),
            ("2026-12-24T06:00:00Z", "https://opencode.ai/zen/go/v1/chat/completions", "deepseek-v4.1-flash", "peak"),
            ("2026-12-24T10:00:00Z", "https://api.deepseek.com/v1/chat/completions", "deepseek-flash", "offpeak"),
            ("2026-12-26T02:00:00Z", "https://api.deepseek.com/v1/chat/completions", "deepseek-flash", "offpeak"),
            ("2027-01-01T08:00:00Z", "https://api.deepseek.com/v1/chat/completions", "deepseek-flash", "offpeak"),
            ("2027-02-05T02:00:00Z", "https://api.deepseek.com/v1/chat/completions", "deepseek-flash", "offpeak"),
            ("2027-02-15T01:00:00Z", "https://opencode.ai/zen/go/v1/chat/completions", "deepseek-v4.1-flash", "peak"),
        ]
        for now, url, model, side in cases:
            with self.subTest(now=now):
                recorder = Recorder()
                with self.client_for(now, recorder) as client:
                    response = client.post(
                        "/v1/chat/completions",
                        headers=AUTH,
                        json={"model": "deepseek-auto", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(str(recorder.requests[0].url), url)
                    self.assertEqual(recorder.bodies[0]["model"], model)
                    self.assertEqual(response.headers["x-deepseek-router-route"], side)

    def test_reasoning_effort_adaptation(self):
        cases = [
            # now, incoming effort, expected effort, expected thinking, reasoning_content kept
            ("2026-12-23T13:36:00Z", "none", None, {"type": "disabled"}, False),
            ("2026-12-23T13:36:00Z", "xhigh", "max", {"type": "enabled"}, True),
            ("2026-12-23T13:36:00Z", None, None, {"type": "enabled"}, True),
            ("2026-12-24T02:30:00Z", "none", None, {"type": "disabled"}, False),
            ("2026-12-24T02:30:00Z", "xhigh", "max", None, True),
            ("2026-12-24T02:30:00Z", None, None, {"type": "enabled"}, True),
        ]
        for now, effort, expected_effort, expected_thinking, keep in cases:
            with self.subTest(now=now, effort=effort):
                recorder = Recorder()
                payload: dict[str, Any] = {
                    "model": "deepseek-auto",
                    "messages": [{"role": "user", "content": "hi"}, assistant_with_tools()],
                }
                if effort is not None:
                    payload["reasoning_effort"] = effort
                with self.client_for(now, recorder) as client:
                    response = client.post("/v1/chat/completions", headers=AUTH, json=payload)
                    self.assertEqual(response.status_code, 200, response.text)
                    body = recorder.bodies[0]
                    self.assertEqual(body.get("reasoning_effort"), expected_effort)
                    self.assertEqual(body.get("thinking"), expected_thinking)
                    message = body["messages"][1]
                    if keep:
                        self.assertEqual(message.get("reasoning_content"), "thought")
                    else:
                        self.assertNotIn("reasoning_content", message)

    def test_upstream_http_errors_pass_through_without_fallback(self):
        error_body = {"error": {"message": "rate limited", "type": "rate_limit_error"}}

        def respond(request, body):
            return httpx.Response(429, json=error_body)

        recorder = Recorder(response_factory=respond)
        with self.client_for("2026-12-23T13:36:00Z", recorder) as client:
            response = client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json={"model": "deepseek-auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.json(), error_body)
            self.assertEqual(response.headers["x-deepseek-router-route"], "offpeak")
            self.assertEqual(len(recorder.requests), 1)  # no silent failover
            status = client.get("/status", headers=AUTH).json()
            self.assertEqual(status["errors"]["offpeak"], 1)
            self.assertEqual(status["requests"]["offpeak"], 1)

        recorder = Recorder(response_factory=lambda r, b: httpx.Response(500, text="upstream exploded"))
        with self.client_for("2026-12-23T13:36:00Z", recorder) as client:
            response = client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json={"model": "deepseek-auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(response.status_code, 500)
            self.assertEqual(response.text, "upstream exploded")

    def test_streaming_request_error_is_passed_through(self):
        recorder = Recorder(response_factory=lambda r, b: httpx.Response(
            400, json={"error": {"message": "bad request", "type": "invalid_request_error"}},
        ))
        with self.client_for("2026-12-24T02:30:00Z", recorder) as client:
            response = client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json={"model": "deepseek-auto", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.headers["content-type"], "application/json")
            self.assertEqual(response.json()["error"]["type"], "invalid_request_error")

    def test_network_error_returns_502_without_fallback(self):
        recorder = Recorder(error=httpx.ConnectError("connection refused"))
        with self.client_for("2026-12-23T13:36:00Z", recorder) as client:
            response = client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json={"model": "deepseek-auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(response.status_code, 502)
            error = response.json()["error"]
            self.assertEqual(error["type"], "upstream_error")
            self.assertIn("DeepSeek", error["message"])
            self.assertEqual(response.headers["x-deepseek-router-route"], "offpeak")
            self.assertEqual(len(recorder.requests), 1)

    def test_timeout_returns_504(self):
        recorder = Recorder(error=httpx.ReadTimeout("slow upstream"))
        with self.client_for("2026-12-24T02:30:00Z", recorder) as client:
            response = client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json={"model": "deepseek-auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(response.status_code, 504)
            error = response.json()["error"]
            self.assertEqual(error["type"], "upstream_timeout")
            self.assertIn("OpenCode Go", error["message"])
            self.assertEqual(response.headers["x-deepseek-router-route"], "peak")
            self.assertEqual(len(recorder.requests), 1)

    def test_missing_upstream_key_returns_503(self):
        recorder = Recorder()
        env = dict(BASE_ENV)
        env.pop("OPENCODE_GO_API_KEY")
        with self.client_for("2026-12-24T02:30:00Z", recorder, env=env) as client:
            response = client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json={"model": "deepseek-auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(response.status_code, 503)
            error = response.json()["error"]
            self.assertEqual(error["code"], "missing_upstream_key")
            self.assertIn("OPENCODE_GO_API_KEY", error["message"])
            self.assertEqual(recorder.requests, [])

    def test_missing_router_token_refuses_startup(self):
        env = dict(BASE_ENV)
        env.pop("DEEPSEEK_ROUTER_TOKEN")
        with self.assertRaises(ValueError):
            create_app(Settings(holidays_path=HOLIDAYS), env=env)

    def test_streaming_success(self):
        sse = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
        recorder = Recorder(response_factory=lambda r, b: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse,
        ))
        with self.client_for("2026-12-23T13:36:00Z", recorder) as client:
            response = client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json={"model": "deepseek-auto", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "text/event-stream")
            self.assertEqual(response.headers["x-deepseek-router-route"], "offpeak")
            self.assertEqual(response.content, sse)
            self.assertTrue(recorder.bodies[0]["stream"])

    def test_status_reports_route_and_next_switch(self):
        recorder = Recorder()
        with self.client_for("2026-12-23T13:36:00Z", recorder) as client:
            status = client.get("/status", headers=AUTH).json()
            self.assertEqual(status["side"], "offpeak")
            self.assertEqual(status["upstream_model"], "deepseek-flash")
            self.assertEqual(status["until_utc"], "2026-12-24T01:00:00Z")
            self.assertEqual(status["next_side"], "peak")
            self.assertEqual(status["remaining_seconds"], 41040)
            self.assertEqual(status["holiday_calendar_updated"], "2026-11-05")
            self.assertEqual(status["holiday_calendar_years"], ["2026", "2027"])
            self.assertEqual(client.get("/healthz").json()["ok"], True)

        with self.client_for("2026-12-24T02:30:00Z", recorder) as client:
            status = client.get("/status", headers=AUTH).json()
            self.assertEqual(status["side"], "peak")
            self.assertEqual(status["upstream_model"], "deepseek-v4.1-flash")
            self.assertEqual(status["until_utc"], "2026-12-24T04:00:00Z")
            self.assertEqual(status["next_side"], "offpeak")
            self.assertEqual(status["remaining_seconds"], 5400)

    def test_unsupported_endpoint_is_clear(self):
        recorder = Recorder()
        with self.client_for("2026-12-23T13:36:00Z", recorder) as client:
            response = client.post("/v1/responses", headers=AUTH, json={"model": "deepseek-auto"})
            self.assertEqual(response.status_code, 404)
            self.assertEqual(response.json()["error"]["code"], "unsupported_endpoint")
            self.assertEqual(recorder.requests, [])


if __name__ == "__main__":
    unittest.main()
