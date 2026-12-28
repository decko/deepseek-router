# DeepSeek Router for Hermes Agent

A small, deterministic, OpenAI-compatible local router for Hermes Agent. For
each request it checks the DeepSeek peak/off-peak schedule (UTC, Chinese
holidays included) and forwards to the selected side's ordered provider pool:

| Window | Primary upstream | Model |
|---|---|---|
| **Off-peak** | `https://api.deepseek.com/v1` (DeepSeek platform) | `deepseek-flash` |
| **Peak** | `https://opencode.ai/zen/go/v1` (OpenCode Go) | `deepseek-v4.1-flash` |

- Peak: 01:00–04:00 and 06:00–10:00 UTC, Monday–Friday, excluding Chinese
  public holidays. Everything else is off-peak, including weekends and Chinese
  holidays in full. This mirrors the `deepseek-hours` GNOME extension and uses
  the same `data/holidays.json` (2026–2027 schedules, updated 2026-11-05).
- Decision is made per request from the UTC clock; in-flight requests never
  switch upstream, and the next request switches at the boundary.
- Each side can have fallback providers. Retryable failures (connection/read
  errors, timeouts, and HTTP errors other than 400/413/415/422) move to the next
  provider; failed providers enter an exponential-backoff cooldown (honoring
  `Retry-After`) and are skipped until their cooldown expires. If every provider
  fails, the last upstream error is returned unchanged or as 502/504 so Hermes
  surfaces it; if a key is missing, 503 names the env var.

## Hermes configuration (default profile)

Apply with `hermes config set` (never hand-edit `config.yaml`):

```sh
hermes config set providers.deepseek-router.api http://127.0.0.1:9137/v1
hermes config set providers.deepseek-router.key_env DEEPSEEK_ROUTER_TOKEN
hermes config set providers.deepseek-router.transport chat_completions
hermes config set providers.deepseek-router.default_model deepseek-auto
hermes config set providers.deepseek-router.discover_models false
hermes config set providers.deepseek-router.session_affinity_header x-opencode-session
hermes config set providers.deepseek-router.models '{"deepseek-auto": {"context_length": 1000000}}'

hermes config set model.provider deepseek-router
hermes config set model.default deepseek-auto
hermes config set model.base_url http://127.0.0.1:9137/v1
hermes config set model.api_mode chat_completions
hermes config set model.reasoning_echo true
```

`session_affinity_header: x-opencode-session` makes Hermes send a stable
conversation id to the router; the router forwards it to OpenCode Go (which
requires `x-opencode-session`) and strips it for DeepSeek. `model.reasoning_echo`
tells Hermes to replay DeepSeek/Kimi reasoning content through the proxy.

Restart the gateway/dashboard after changing config or `.env` so they pick up
the new model settings and the token:

```sh
systemctl --user restart hermes-gateway.service hermes-dashboard.service
```

## Install

```sh
./install.sh
```

This creates `.venv` if needed, ensures `DEEPSEEK_ROUTER_TOKEN` exists in
`~/.hermes/.env` (generating one if absent, never printing it), installs
`~/.config/systemd/user/deepseek-router.service`, enables/starts it, and waits
for `/healthz`. Useful commands:

```sh
./install.sh --uninstall
systemctl --user status deepseek-router.service
journalctl --user -u deepseek-router.service -f
curl -s http://127.0.0.1:9137/status | python3 -m json.tool
./.venv/bin/python -m unittest discover -s tests -v
```

The service reads keys from `~/.hermes/.env` at startup (`--env-file`):
`DEEPSEEK_API_KEY`, `OPENCODE_GO_API_KEY`, plus any configured fallback key
such as `AI_GATEWAY_API_KEY`, and `DEEPSEEK_ROUTER_TOKEN`.

### Provider pools and failover

Keep the existing `DEEPSEEK_ROUTER_<SIDE>_BASE_URL`, `_MODEL`, `_KEY_ENV` (and
optional `_NAME`) as the primary provider, then add numbered fallbacks:

```sh
DEEPSEEK_ROUTER_PEAK_FALLBACK_1_BASE_URL=https://ai-gateway.vercel.sh/v1
DEEPSEEK_ROUTER_PEAK_FALLBACK_1_MODEL=deepseek/deepseek-v4.1-flash
DEEPSEEK_ROUTER_PEAK_FALLBACK_1_KEY_ENV=AI_GATEWAY_API_KEY
DEEPSEEK_ROUTER_PEAK_FALLBACK_1_NAME=vercel-ai-gateway
```

The same `DEEPSEEK_ROUTER_OFFPEAK_FALLBACK_<n>_*` pattern works off-peak.
Requests try ready providers in configured order. A retryable failure puts that
provider into exponential-backoff cooldown and the request fails over to the
next ready provider; cooldown starts at `BASE_SECONDS`, multiplies by `FACTOR`
per consecutive failure, caps at `MAX_SECONDS`, and is cleared by a successful
request. Defaults: base 60s, factor 2, max 1800s (30m), jitter 0.2. Override
with `DEEPSEEK_ROUTER_BACKOFF_BASE_SECONDS`, `_FACTOR`, `_MAX_SECONDS`,
`_JITTER`. A provider's `Retry-After` header is honored (capped at `MAX_SECONDS`).
If all providers are cooling down the router returns 503
`all_providers_cooling_down` with `Retry-After`. Streaming failover happens
before SSE starts; a mid-stream failure cannot be replayed transparently.

`/status` includes `provider_pools` with each provider's failures, remaining
cooldown, successes, errors, last status and last error, plus the backoff
settings.

## Endpoints

Base URL: `http://127.0.0.1:9137`

- `POST /v1/chat/completions` — authenticated proxy (Bearer
  `DEEPSEEK_ROUTER_TOKEN`). Streaming SSE and non-streaming responses are
  passed through. Model is rewritten per upstream; `deepseek-auto` is the
  alias Hermes is configured with.
- `GET /v1/models` — authenticated; lists `deepseek-auto`.
- `GET /status` — current side, upstream/model, next switch, holiday calendar,
  request/error counters. No secrets; localhost only.
- `GET /healthz` — liveness.
- Other `/v1/*` paths return a clear 404 (only chat completions/models are
  implemented; Hermes uses `chat_completions` for this model).

Response headers include `x-deepseek-router-route: offpeak|peak` and
`x-deepseek-router-provider: <name>` for observability. Router logs one line per
request with route, reason, provider, attempts, requested/upstream model, stream
flag, status and latency; failed attempts log provider, status/error and
cooldown delay — never keys, prompts, or message bodies.

### Compatibility adaptations

Hermes talks to the router as a generic custom provider, so the router mirrors
Hermes' own DeepSeek / OpenCode Go profiles at the boundary:

- Reasoning effort: Hermes' `reasoning_effort` is clamped to DeepSeek's
  `low/medium/high/max` (`xhigh`/`ultra`→`max`, `minimal`→`low`); `none` maps to
  `thinking: {type: disabled}`. DeepSeek gets an explicit `thinking` toggle;
  OpenCode Go gets top-level `reasoning_effort` (no `thinking`) like Hermes'
  OpenCode profile.
- Messages: `reasoning` and `reasoning_details` are stripped for both upstreams
  (only `reasoning_content` is replayed); replayed assistant tool-call messages
  without `reasoning_content` get the same single-space pad Hermes uses for
  DeepSeek thinking mode; when thinking is disabled `reasoning_content` is
  dropped.
- DeepSeek `response_format: {type: json_schema}` is downgraded to
  `json_object` (native DeepSeek returns 400 for `json_schema`).
- OpenCode-hosted requests get attribution headers (`HTTP-Referer`, `X-Title`,
  `User-Agent`) and an `x-opencode-session` header (forwarded from Hermes, or
  generated as `oneshot-<16hex>` for sessionless calls); other providers get
  generic headers.
- Hop-by-hop and content-encoding headers are filtered; upstream responses use
  `Accept-Encoding: identity` and decoded bytes are forwarded.

## Schedule data updates

`data/holidays.json` is a copy of the GNOME extension's calendar. The State
Council publishes next year's schedule around November; update both files and
bump `updated`. `DEEPSEEK_ROUTER_EXTRA_HOLIDAYS` accepts comma/space-separated
dates or inclusive `YYYY-MM-DD..YYYY-MM-DD` ranges for ad-hoc dates. After 2027
`/status` still reports the calendar years; add dates or update the JSON.

## Layout

- `deepseek_router/schedule.py` — schedule logic + holiday JSON loader.
- `deepseek_router/router.py` — FastAPI app, auth, adaptation, proxying.
- `deepseek_router/__main__.py` — CLI/entrypoint (`--env-file`, `--port`,
  `--now` test override).
- `tests/test_schedule.py` — boundary/status tests mirroring the extension.
- `tests/test_router.py` — mocked-upstream HTTP tests (routing, adaptation,
  streaming, errors, auth).
- `tests/test_pool.py` — provider fallback, cooldown/backoff, Retry-After and
  all-providers-failed tests.
- `deepseek-router.service` — systemd user unit template.
