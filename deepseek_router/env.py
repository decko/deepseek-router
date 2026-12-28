"""Shared ``.env`` parser used by the service and the installer.

Kept stdlib-only so ``install.sh`` can invoke it before/without importing the
FastAPI app. Semantics match ``Settings.from_env``: first occurrence wins,
``export`` prefixes and surrounding whitespace/quotes are stripped.
"""

from __future__ import annotations

import os
from pathlib import Path


def parse_env_file(path: str | Path) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        return {}
    values: dict[str, str] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if text.startswith("export "):
            text = text[7:].strip()
        if "=" not in text:
            continue
        key, value = text.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key and key not in values:
            values[key] = value
    return values


def load_env_file(path: str | Path) -> None:
    for key, value in parse_env_file(path).items():
        os.environ.setdefault(key, value)


def ensure_router_token(path: str | Path) -> tuple[bool, str]:
    """Ensure a non-empty DEEPSEEK_ROUTER_TOKEN is the effective line in *path*.

    Removes any existing empty/export/whitespace variants so the service
    parser cannot pick an older empty token, and writes the file atomically with
    mode 0600 from creation (no world-readable temporary window).
    Returns ``(created, token)``; callers must never print the token.
    """
    import secrets

    p = Path(path)
    existing = parse_env_file(p)
    token = existing.get("DEEPSEEK_ROUTER_TOKEN", "").strip()
    if token:
        return False, token

    original_lines = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
    kept: list[str] = []
    for line in original_lines:
        probe = line.strip()
        if probe.startswith("export "):
            probe = probe[7:].strip()
        if "=" in probe and probe.split("=", 1)[0].strip() == "DEEPSEEK_ROUTER_TOKEN":
            continue
        kept.append(line)
    new_token = secrets.token_urlsafe(32)
    if kept and kept[-1].strip() != "":
        kept.append("")
    kept.append(f"DEEPSEEK_ROUTER_TOKEN={new_token}")

    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    try:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write("\n".join(kept) + "\n")
        finally:
            pass
        os.chmod(tmp, 0o600)
        tmp.replace(p)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
    return True, new_token
