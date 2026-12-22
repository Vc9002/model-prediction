"""Shared helpers for the NBA data inventory (read-only).

Sealed-test rule: any game tipping at or after SEALED_UTC is reported as a row COUNT only.
Callers must route sealed rows through count_sealed() and never into coverage or value stats.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path("E:/MP")
RUNTIME = Path("E:/model-prediction-runtime")
OUT_DIR = ROOT / "outputs/nba/overhaul_261221/inventory"
PARTS_DIR = Path(
    "C:/Users/Vince/AppData/Local/Temp/claude/3c4e37e4a6ec2934/ada9907a-ad46-4234-8854-3b4cc4961bc7/scratchpad/inv_parts"
)
SCRIPT_DIR = ROOT / "scripts/nba_research/overhaul_261221/inventory"

SEALED_UTC = datetime(2026, 12, 4, tzinfo=UTC)
ET = ZoneInfo("America/New_York")


def parse_utc(text):
    """Parse '2026-11-20T01:00Z', '...T01:00:00Z', '...+00:00'. Returns aware UTC datetime or None."""
    if not text or not isinstance(text, str):
        return None
    s = text.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def season_of_date(d: date) -> str:
    """Season label = year the season starts; July-September belong to the previous season."""
    y = d.year if d.month >= 10 else d.year - 1
    return f"{y}-{str(y + 1)[2:]}"


def season_of_tip(dt_utc: datetime) -> str:
    return season_of_date(dt_utc.astimezone(ET).date())


def season_of_iso_date(text: str) -> str | None:
    try:
        return season_of_date(date.fromisoformat(text[:10]))
    except (TypeError, ValueError):
        return None


def is_sealed(dt_utc) -> bool:
    return dt_utc is not None and dt_utc >= SEALED_UTC


def is_blank(v) -> bool:
    return v is None or (isinstance(v, str) and v.strip() in ("", "nan", "None", "null"))


def to_float(v):
    if is_blank(v):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def write_part(name: str, obj) -> None:
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    (PARTS_DIR / f"{name}.json").write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")


def read_part(name: str):
    return json.loads((PARTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


class SealedCounter:
    """Per-season counter that keeps unsealed rows for coverage and sealed rows as a count only."""

    def __init__(self):
        self.unsealed = {}
        self.sealed_rows = {}

    def add(self, season: str, sealed: bool, key: str = "rows", n: int = 1):
        bucket = self.sealed_rows if sealed else self.unsealed
        bucket.setdefault(season, {})
        bucket[season][key] = bucket[season].get(key, 0) + n

    def dump(self):
        return {"unsealed": self.unsealed, "sealed_rows": self.sealed_rows}
