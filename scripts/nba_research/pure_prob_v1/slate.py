"""Input rows of one NBA slate for nba-pure-v1. Rows only: no forecast, line or score.

``python slate.py --date YYYY-MM-DD``

Each game is rebuilt as it stood at tip minus 60 minutes: ratings, rest and form use earlier days only,
and injury reports are selected by their own publish time, the rule ``inputs.build_history`` fits on. When
our capture fetched the report is recorded (``report_fetched_utc``) and selects nothing. ``forecast_slate.py``
forecasts from these rows; ``grade_slate.py`` reads lines and scores after that.

Writes ``rows.csv`` and ``manifest.json`` (its SHA-256) under
``<runtime>/research/nba_pure_v1/slates/<date>/``. Touches no ledger, config or schedule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from model_prediction.features.nba_player_ratings import DECISION_LEAD, GameBox, parse_utc
from scripts.nba_research.pure_prob_v1 import inputs

_logger = logging.getLogger(__name__)

OUT = inputs.RUNTIME / "research" / "nba_pure_v1" / "slates"
# Scores are unknown by construction and never written.
ROW_COLUMNS = tuple(c for c in inputs.ALLOWED if c not in ("home_score", "away_score"))
BOX_LOOKBACK_DAYS = 4


# ------------------------------------------------------------------ capture times, recorded only


def fetched_times(date_et: str, store: Path | None = None) -> dict[datetime, datetime]:
    """Publish time -> first fetch of the live reports filed around ``date_et``."""
    store = inputs.LIVE_REPORTS if store is None else store
    fetched: dict[datetime, datetime] = {}
    for back in (2, 1, 0):  # a game date's reports are filed from the day before
        for report in inputs._jsonl(store / inputs._shift(date_et, -back) / "reports.jsonl"):
            published, at = report.get("published_at_utc"), report.get("fetched_at_utc")
            if published and at and not report.get("parse_error"):
                key, first = parse_utc(published), parse_utc(at)
                fetched[key] = min(first, fetched.get(key, first))
    return fetched


# ------------------------------------------------------------------ rows


def build_rows(
    date_et: str,
    as_of_utc: datetime,
    *,
    games: Sequence[GameBox] | None = None,
    schedule: Sequence[GameBox] | None = None,
    neutral: Mapping[str, bool] | None = None,
    reports: inputs.Reports | None = None,
) -> pd.DataFrame:
    """``inputs.build_slate`` without the score columns (attrs kept)."""
    frame = inputs.build_slate(
        date_et, as_of_utc, games=games, schedule=schedule, neutral=neutral, reports=reports
    )
    rows = frame[list(ROW_COLUMNS)].copy()
    rows.attrs = dict(frame.attrs)
    return rows


def missing_boxes(
    date_et: str,
    games: Sequence[GameBox],
    finished: Callable[[str], Sequence[GameBox]] | None = None,
) -> dict[str, list[str]]:
    """team_id -> games of the last few days that happened but have no local box.

    ``finished`` lists one ET date's games (ESPN's schedule by default; only identities are read).
    """
    finished = finished or (lambda day: inputs.espn_schedule(day)[0])
    boxed = {g.event_id for g in games if g.players is not None}
    missing: dict[str, list[str]] = {}
    for back in range(1, BOX_LOOKBACK_DAYS + 1):
        day = inputs._shift(date_et, -back)
        for game in finished(day):
            if game.event_id not in boxed:
                for team in (game.home_id, game.away_id):
                    missing.setdefault(team, []).append(f"{day}:{game.event_id}")
    return missing


def notes(rows: pd.DataFrame, missing: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    """Plain reasons per game why it gets no pick; empty where nothing is missing or stale."""
    why = rows.attrs.get("why", {})
    out: dict[str, list[str]] = {}
    for row in rows.itertuples():
        reasons = []
        if not row.injury_known:
            reasons.append(f"no timely injury report ({why.get(row.event_id, {}).get('injury')})")
        if not math.isfinite(row.S_home + row.S_away + row.U_home + row.U_away):
            reasons.append(f"no player strengths ({why.get(row.event_id, {}).get('strengths')})")
        stale = [*missing.get(row.home_id, []), *missing.get(row.away_id, [])]
        if stale:
            reasons.append("box score missing for " + ", ".join(stale))
        out[row.event_id] = reasons
    return out


def input_ages(row: Any, results_through: str | None) -> str:
    """How old each input is at the decision time."""
    report = "none"
    if pd.notna(row.report_published_utc):
        age = row.tip_utc - DECISION_LEAD - row.report_published_utc
        report = f"{age.total_seconds() / 3600:.1f}h"
    boxes = "none"
    if results_through:
        boxes = f"{(pd.Timestamp(row.date_et) - pd.Timestamp(results_through)).days}d"
    return f"report {report}, results {boxes}"


# ------------------------------------------------------------------ output


def run(date_et: str, *, out: Path = OUT) -> Path:
    started = datetime.now(UTC)
    # The game list is the schedule's, never the finished games': one still being played has no result yet.
    schedule, neutral = inputs.espn_schedule(date_et)
    if not schedule:
        raise SystemExit(f"no NBA games on {date_et}")
    rows = build_rows(date_et, started, schedule=schedule, neutral=neutral)
    if sorted(rows["event_id"]) != sorted(g.event_id for g in schedule):
        raise RuntimeError("a scheduled game has no row")
    games = inputs.load_games(inputs._shift(date_et, -1))
    why = notes(rows, missing_boxes(date_et, games))
    through = rows.attrs.get("results_through")
    fetched = fetched_times(date_et)
    table = rows.assign(
        report_fetched_utc=pd.to_datetime(
            [fetched.get(t) if pd.notna(t) else None for t in rows["report_published_utc"]], utc=True
        ),
        input_age=[input_ages(row, through) for row in rows.itertuples()],
        note=["; ".join(why[e]) for e in rows["event_id"]],
    )
    folder = out / date_et
    blob = table.to_csv(index=False, lineterminator="\n").encode()
    inputs._write_atomic(folder / "rows.csv", blob)
    manifest = {
        "date_et": date_et,
        "started_utc": started.isoformat(),
        "written_utc": datetime.now(UTC).isoformat(),
        "results_through": through,
        "files": {"rows.csv": hashlib.sha256(blob).hexdigest()},
    }
    inputs._write_atomic(folder / "manifest.json", json.dumps(manifest, indent=1).encode())
    shown = ["event_id", "away_team", "home_team", "injury_known", "input_age", "note"]
    print(table[shown].to_string(index=False))
    return folder


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", required=True, help="ET date, YYYY-MM-DD")
    _logger.info("wrote %s", run(parser.parse_args().date))


if __name__ == "__main__":
    main()
