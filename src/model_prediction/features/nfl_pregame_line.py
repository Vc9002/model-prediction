"""The NFL point spread as a model input: home favouritism in points (positive means the home side is favoured).

A fit reads the closing line from the nflverse schedule in the newest verified efficiency snapshot; serving
reads the stored ESPN consensus observed at or before the decision. They are the same quantity: on 43 games
from 2026-11-12 the stored line equalled the schedule's in 40 at kickoff and in 33 six hours earlier, and was
never more than 2 points away a day earlier. Serving never reads the schedule: its line carries no capture
time, so it could not be placed before a decision.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

from ..data_sources.espn_nfl_odds import consensus_known_at
from ..domain import parse_utc

HOME_FAVOURITISM_FEATURE = "home_favouritism_points"
# The daily job stores the consensus on every run just before it forecasts, so the age normally is minutes.
# The limit bites when a run's capture failed or a run captures nothing (the CLI forecast): daytime runs are
# 90 minutes apart, the overnight gaps 3.5 and 6.5 hours, so an overnight line is refused.
MAX_LINE_AGE = timedelta(hours=3)
NO_CALL_PREFIX = "NO_CALL_NFL_SPREAD"
NO_CALL_MISSING = f"{NO_CALL_PREFIX}_MISSING"
NO_CALL_STALE = f"{NO_CALL_PREFIX}_STALE"


def pregame_home_favouritism(
    data_root: str | Path, event_id: str, event_start: datetime, observed_at: datetime
) -> float:
    """The favouritism in the latest consensus stored at or before ``observed_at``.

    Raises ``ValueError`` with a NO_CALL code when there is no line or it is too old. A missing line is never
    zero: zero is a real statement that the game is a pick'em.
    """
    record = consensus_known_at(data_root, event_id, event_start.isoformat(), observed_at)
    if record is None:
        raise ValueError(f"{NO_CALL_MISSING}: no stored consensus for event {event_id}")
    age = observed_at - parse_utc(str(record["observed_at_utc"]))
    if age > MAX_LINE_AGE:
        raise ValueError(f"{NO_CALL_STALE}: latest consensus for event {event_id} is {age} old")
    home_line = record.get("spread_home_line")
    if home_line is None or not math.isfinite(float(home_line)):
        raise ValueError(f"{NO_CALL_MISSING}: latest consensus for event {event_id} has no spread")
    return -float(home_line)  # the sportsbook's home line is negative when the home side is favoured


def closing_home_favouritism(data_root: str | Path) -> dict[str, float]:
    """ESPN event id -> closing favouritism from the newest verified nflverse schedule; empty without one.

    Training only (``validation.build_walk_forward_rows``).
    """
    import polars as pl  # lazy: ~0.3 s, and only this training path reads parquet

    root = Path(data_root) / "processed" / "nfl" / "efficiency_snapshots"
    for folder in sorted((p.parent for p in root.glob("*/manifest.json")), reverse=True):
        try:
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            digest = manifest["sha256"]["schedule.parquet"]
            if hashlib.sha256((folder / "schedule.parquet").read_bytes()).hexdigest() != digest:
                continue
            schedule = pl.read_parquet(folder / "schedule.parquet", columns=["espn", "spread_line"])
        except (OSError, ValueError, KeyError, TypeError, pl.exceptions.PolarsError):
            continue
        return {
            str(espn): float(line)
            for espn, line in schedule.iter_rows()
            if espn is not None and line is not None and math.isfinite(float(line))
        }
    return {}


__all__ = [
    "HOME_FAVOURITISM_FEATURE",
    "MAX_LINE_AGE",
    "NO_CALL_MISSING",
    "NO_CALL_PREFIX",
    "NO_CALL_STALE",
    "closing_home_favouritism",
    "pregame_home_favouritism",
]
