"""CLI entry point: python -m deepseek_router [--env-file FILE] [--now ISO]."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import uvicorn

from .router import Settings, create_app


def load_env_file(path: str | Path) -> None:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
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
        if key:
            os.environ.setdefault(key, value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepSeek peak/off-peak router for Hermes Agent")
    parser.add_argument("--env-file", help="load KEY=VALUE lines (e.g. ~/.hermes/.env) before reading env")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--now", help="override current UTC time (ISO timestamp; for testing only)")
    parser.add_argument("--holidays", help="path to holidays.json")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    if args.env_file:
        load_env_file(args.env_file)

    settings = Settings.from_env()
    overrides: dict[str, object] = {}
    if args.host is not None:
        overrides["host"] = args.host
    if args.port is not None:
        overrides["port"] = args.port
    if args.holidays is not None:
        overrides["holidays_path"] = Path(args.holidays)
    if args.now is not None:
        from datetime import datetime

        from .schedule import as_utc

        overrides["fake_now"] = as_utc(datetime.fromisoformat(args.now.replace("Z", "+00:00")))
    if overrides:
        settings = settings.with_overrides(**overrides)

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    try:
        app = create_app(settings)
    except Exception as exc:
        logging.getLogger("deepseek_router").error("startup failed: %s", exc)
        return 2

    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        access_log=False,
        log_level=str(args.log_level).lower(),
        timeout_keep_alive=30,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
