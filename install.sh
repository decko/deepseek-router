#!/usr/bin/env bash
# Install / uninstall the DeepSeek router systemd user service.
#
#   ./install.sh              create .venv if needed, install/enable service
#   ./install.sh --uninstall  stop/disable service and remove the unit
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT="$UNIT_DIR/deepseek-router.service"
ENV_FILE="${HERMES_HOME:-$HOME/.hermes}/.env"

usage() {
    cat <<EOF
usage: ./install.sh [--uninstall]

Installs the DeepSeek router as the systemd user unit:
  $UNIT
Runs from $ROOT with keys loaded from:
  $ENV_FILE
Status endpoint (requires DEEPSEEK_ROUTER_TOKEN):
  curl -s -H "Authorization: Bearer \$DEEPSEEK_ROUTER_TOKEN" http://127.0.0.1:9137/status
EOF
}

uninstall() {
    local rc=0
    if [[ -f "$UNIT" ]]; then
        if command -v systemctl >/dev/null 2>&1; then
            if ! systemctl --user disable --now deepseek-router.service; then
                echo "error: failed to disable deepseek-router.service" >&2
                rc=1
            fi
        fi
        if ! rm -f "$UNIT"; then
            echo "error: failed to remove $UNIT" >&2
            rc=1
        fi
        if command -v systemctl >/dev/null 2>&1; then
            if ! systemctl --user daemon-reload; then
                echo "error: systemctl --user daemon-reload failed" >&2
                rc=1
            fi
        fi
    else
        echo "deepseek-router.service unit not present at $UNIT"
    fi
    echo "Removed deepseek-router.service (router token and Hermes config left untouched)."
    return "$rc"
}

case "${1:-}" in
    --uninstall) uninstall; exit $? ;;
    --help|-h) usage; exit 0 ;;
    "") ;;
    *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
esac

# Python environment
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    command -v uv >/dev/null || { echo "error: uv not found; create $ROOT/.venv with Python 3.14 and install requirements.txt" >&2; exit 1; }
    uv venv "$ROOT/.venv" --python 3.14
    uv pip install --python "$ROOT/.venv/bin/python" -r "$ROOT/requirements.txt"
fi

if ! "$ROOT/.venv/bin/python" -c "import fastapi, uvicorn, httpx" >/dev/null 2>&1; then
    echo "error: $ROOT/.venv is missing dependencies; run: uv pip install --python $ROOT/.venv/bin/python -r $ROOT/requirements.txt" >&2
    exit 1
fi

# Ensure the token with the same parser the service uses (no value printed).
if ! "$ROOT/.venv/bin/python" - "$ROOT" "$ENV_FILE" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from deepseek_router.env import ensure_router_token
created, _ = ensure_router_token(Path(sys.argv[2]))
print(f"generated DEEPSEEK_ROUTER_TOKEN in {sys.argv[2]}" if created else f"router token already present in {sys.argv[2]}")
PY
then
    echo "error: failed to prepare DEEPSEEK_ROUTER_TOKEN in $ENV_FILE" >&2
    exit 1
fi

# Derive the port from the service's env file, not the invoking shell.
PORT="$("$ROOT/.venv/bin/python" - "$ROOT" "$ENV_FILE" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from deepseek_router.env import parse_env_file
print(parse_env_file(Path(sys.argv[2])).get("DEEPSEEK_ROUTER_PORT", "9137"))
PY
)" || PORT="9137"
if [[ ! "$PORT" =~ ^[0-9]+$ ]]; then
    echo "error: invalid DEEPSEEK_ROUTER_PORT in $ENV_FILE" >&2
    exit 1
fi

mkdir -p "$UNIT_DIR"
"$ROOT/.venv/bin/python" - "$ROOT/deepseek-router.service" "$UNIT" "$ROOT" "$ENV_FILE" <<'PY'
import sys
from pathlib import Path
template = Path(sys.argv[1]).read_text(encoding="utf-8")
root = str(Path(sys.argv[3]))
env_file = str(Path(sys.argv[4]))

def quote(value: str) -> str:
    if any(char.isspace() or char in '"\\' for char in value):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return value

rendered = (
    template.replace("__ROOT_Q__", quote(root))
    .replace("__PYTHON_Q__", quote(str(Path(root) / ".venv/bin/python")))
    .replace("__ENV_FILE_Q__", quote(env_file))
)
Path(sys.argv[2]).write_text(rendered, encoding="utf-8")
PY
systemctl --user daemon-reload
systemctl --user enable --now deepseek-router.service
systemctl --user restart deepseek-router.service

# Verify the right service answers on the configured port and accepts the
# effective token. Read the token inside Python; never put it on argv.
if ! "$ROOT/.venv/bin/python" - "$ROOT" "$ENV_FILE" "$PORT" <<'PY'
import json
import sys
import time
import urllib.request
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from deepseek_router.env import parse_env_file
env = parse_env_file(Path(sys.argv[2]))
token = env.get("DEEPSEEK_ROUTER_TOKEN", "")
port = sys.argv[3]
base = f"http://127.0.0.1:{port}"
deadline = time.time() + 10
last = ""
while time.time() < deadline:
    try:
        with urllib.request.urlopen(base + "/healthz", timeout=1) as response:
            data = json.load(response)
            if data.get("service") == "deepseek-router" and data.get("ok") is True:
                break
    except Exception as exc:
        last = str(exc)
    time.sleep(0.25)
else:
    print(f"health probe failed: {last}", file=sys.stderr)
    sys.exit(1)
try:
    request = urllib.request.Request(base + "/v1/models", headers={"Authorization": "Bearer " + token})
    with urllib.request.urlopen(request, timeout=5) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
except Exception as exc:
    print(f"authenticated probe failed: {exc}", file=sys.stderr)
    sys.exit(1)
PY
then
    echo "service installed but readiness/authenticated probe failed on 127.0.0.1:$PORT" >&2
    systemctl --user status deepseek-router.service --no-pager >&2 || true
    journalctl --user -u deepseek-router.service -n 30 --no-pager >&2 || true
    exit 1
fi

echo "Installed and started deepseek-router.service"
echo "  unit:    $UNIT"
echo "  repo:    $ROOT"
echo "  status:  curl -s -H \"Authorization: Bearer \$DEEPSEEK_ROUTER_TOKEN\" http://127.0.0.1:$PORT/status"
echo "  logs:    journalctl --user -u deepseek-router.service -f"
