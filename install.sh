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
PORT="${DEEPSEEK_ROUTER_PORT:-9137}"

usage() {
    cat <<EOF
usage: ./install.sh [--uninstall]

Installs the DeepSeek router as the systemd user unit:
  $UNIT
Runs from $ROOT with keys loaded from:
  $ENV_FILE
Status endpoint: http://127.0.0.1:$PORT/status
EOF
}

if [[ "${1:-}" == "--uninstall" ]]; then
    systemctl --user disable --now deepseek-router.service 2>/dev/null || true
    rm -f "$UNIT"
    systemctl --user daemon-reload 2>/dev/null || true
    echo "Removed deepseek-router.service (router token and Hermes config left untouched)."
    exit 0
fi
[[ "${1:-}" == "--help" || "${1:-}" == "-h" ]] && { usage; exit 0; }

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

# Router auth token in the Hermes env file (no value printed)
HERMES_ENV_FILE="$ENV_FILE" python3 - <<'PY'
import os, re, secrets
from pathlib import Path
p = Path(os.environ["HERMES_ENV_FILE"])
text = p.read_text() if p.exists() else ""
if re.search(r"^DEEPSEEK_ROUTER_TOKEN=", text, re.M):
    print(f"router token already present in {p}")
else:
    token = secrets.token_urlsafe(32)
    if text and not text.endswith("\n"):
        text += "\n"
    text += f"DEEPSEEK_ROUTER_TOKEN={token}\n"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    os.chmod(tmp, 0o600)
    tmp.replace(p)
    print(f"generated DEEPSEEK_ROUTER_TOKEN in {p}")
PY

mkdir -p "$UNIT_DIR"
sed -e "s|__ROOT__|$ROOT|g" -e "s|__ENV_FILE__|$ENV_FILE|g" "$ROOT/deepseek-router.service" >"$UNIT"
systemctl --user daemon-reload
systemctl --user enable --now deepseek-router.service
systemctl --user restart deepseek-router.service

ready=0
for _ in $(seq 1 40); do
    if curl -fsS --max-time 1 "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 0.25
done
if [[ "$ready" != 1 ]]; then
    echo "service installed but /healthz did not answer on 127.0.0.1:$PORT" >&2
    systemctl --user status deepseek-router.service --no-pager >&2 || true
    journalctl --user -u deepseek-router.service -n 30 --no-pager >&2 || true
    exit 1
fi

echo "Installed and started deepseek-router.service"
echo "  unit:    $UNIT"
echo "  repo:    $ROOT"
echo "  status:  curl -s http://127.0.0.1:$PORT/status"
echo "  logs:    journalctl --user -u deepseek-router.service -f"
