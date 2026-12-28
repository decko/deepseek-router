"""DeepSeek API peak/off-peak schedule.

Python mirror of the GNOME extension's ``lib/schedule.js``. DeepSeek bills
model usage at half price outside peak hours:

  Peak: 01:00–04:00 and 06:00–10:00 UTC, Monday–Friday, excluding Chinese
  public holidays. All other hours are off-peak, including weekends and
  Chinese public holidays in full.

The router uses this module per request; tests pin the boundary cases.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

DAY = timedelta(days=1)
PEAK_WINDOWS_UTC = ((1, 4), (6, 10))
DEFAULT_HOLIDAYS_PATH = Path(__file__).resolve().parent.parent / "data" / "holidays.json"


def as_utc(value: datetime) -> datetime:
    """Normalise a datetime to an aware UTC datetime (naive input is UTC)."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def iso_date_utc(value: datetime) -> str:
    value = as_utc(value)
    return f"{value.year:04d}-{value.month:02d}-{value.day:02d}"


def iso_date_china(value: datetime) -> str:
    """Calendar day in Beijing (UTC+08:00, no DST) for a timestamp."""
    value = as_utc(value) + timedelta(hours=8)
    return f"{value.year:04d}-{value.month:02d}-{value.day:02d}"


def parse_iso_date(text: str) -> datetime:
    raw = str(text).strip()
    try:
        parsed = date.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f'invalid date "{text}" (expected YYYY-MM-DD)') from exc
    return datetime(parsed.year, parsed.month, parsed.day, tzinfo=timezone.utc)


def build_holidays(entries: Iterable[Any] = (), extra_text: str = "") -> dict[str, str]:
    """Return ``YYYY-MM-DD -> holiday name`` for bundled entries plus extras.

    Bundled entries are ``{"name", "from", "to"?}`` dicts (or bare date/range
    strings). ``extra_text`` accepts dates or inclusive ``from..to`` ranges
    separated by commas, semicolons or whitespace.
    """
    days: dict[str, str] = {}

    def add_span(name: str, from_text: str, to_text: str | None = None) -> None:
        start = parse_iso_date(from_text)
        end = parse_iso_date(to_text) if to_text else start
        if end < start:
            raise ValueError(f"holiday range {from_text}..{to_text or from_text} ends before it starts")
        cursor = start
        while cursor <= end:
            days[cursor.strftime("%Y-%m-%d")] = name
            cursor += DAY

    for entry in entries:
        if isinstance(entry, str):
            parts = entry.split("..", 1)
            add_span("Chinese public holiday", parts[0], parts[1].strip() if len(parts) > 1 else None)
        elif isinstance(entry, Mapping):
            add_span(str(entry.get("name") or "Chinese public holiday"), str(entry["from"]),
                     str(entry["to"]) if entry.get("to") else None)
        else:
            raise ValueError(f"invalid holiday entry {entry!r}")

    for token in re.split(r"[\s,;]+", str(extra_text or "")):
        token = token.strip()
        if not token:
            continue
        parts = token.split("..", 1)
        add_span("Custom holiday", parts[0], parts[1].strip() if len(parts) > 1 else None)

    return days


def load_holidays_file(
    path: str | Path = DEFAULT_HOLIDAYS_PATH,
    extra_text: str = "",
) -> tuple[dict[str, str], dict[str, Any]]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: cannot load holiday calendar: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("holidays"), list):
        raise ValueError(f"{path}: expected an object with a 'holidays' list")
    return build_holidays(payload["holidays"], extra_text), payload


def holiday_years(holidays: Mapping[str, str]) -> tuple[int, int] | None:
    if not holidays:
        return None
    years = [int(key[:4]) for key in holidays]
    return min(years), max(years)


def is_weekend_utc(value: datetime) -> bool:
    # Monday=0 … Sunday=6
    return as_utc(value).weekday() >= 5


def is_peak_day(utc_day: datetime, holidays: Mapping[str, str]) -> bool:
    if is_weekend_utc(utc_day):
        return False
    return iso_date_utc(utc_day) not in holidays


def collect_windows(
    now: datetime,
    holidays: Mapping[str, str],
    *,
    back_days: int = 20,
    forward_days: int = 30,
) -> list[tuple[datetime, datetime]]:
    now = as_utc(now)
    today = datetime(now.year, now.month, now.day, tzinfo=timezone.utc)
    windows: list[tuple[datetime, datetime]] = []
    for offset in range(-back_days, forward_days + 1):
        day = today + timedelta(days=offset)
        if not is_peak_day(day, holidays):
            continue
        for start_hour, end_hour in PEAK_WINDOWS_UTC:
            start = day + timedelta(hours=start_hour)
            end = day + timedelta(hours=end_hour)
            windows.append((start, end))
    return windows


@dataclass(frozen=True)
class Status:
    is_peak: bool
    since: datetime | None
    until: datetime | None
    next_is_peak: bool
    remaining_seconds: float
    reason: str
    holiday: str | None

    @property
    def remaining_ms(self) -> int:
        return int(self.remaining_seconds * 1000)


def _off_peak_reason(now: datetime, holidays: Mapping[str, str]) -> tuple[str, str | None]:
    holiday = holidays.get(iso_date_china(now))
    if holiday:
        return "holiday", holiday
    if is_weekend_utc(now):
        return "weekend", None
    return "between-windows", None


def get_status(now: datetime, holidays: Mapping[str, str]) -> Status:
    now = as_utc(now)
    windows = collect_windows(now, holidays)

    for start, end in windows:
        if start <= now < end:
            return Status(
                is_peak=True,
                since=start,
                until=end,
                next_is_peak=False,
                remaining_seconds=(end - now).total_seconds(),
                reason="peak-window",
                holiday=None,
            )

    upcoming = next(((start, end) for start, end in windows if start > now), None)
    if upcoming is None:
        # A long extra-holiday span can cover the 30-day display window; look
        # further before giving up rather than turning /status and chat into 500s.
        windows = collect_windows(now, holidays, forward_days=400)
        upcoming = next(((start, end) for start, end in windows if start > now), None)

    previous_end = None
    for _start, end in windows:
        if end <= now:
            previous_end = end
        else:
            break

    reason, holiday = _off_peak_reason(now, holidays)
    if upcoming is None:
        return Status(
            is_peak=False,
            since=previous_end,
            until=None,
            next_is_peak=False,
            remaining_seconds=0.0,
            reason="no-upcoming-peak",
            holiday=holiday,
        )
    return Status(
        is_peak=False,
        since=previous_end,
        until=upcoming[0],
        next_is_peak=True,
        remaining_seconds=(upcoming[0] - now).total_seconds(),
        reason=reason,
        holiday=holiday,
    )
