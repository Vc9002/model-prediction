"""How many completed Division I college basketball games have a stored pre-tip prediction.

Counts only (ROADMAP NCAAB-1, target at least 98%). It reads which games finished, never a score, a margin
or a prediction, so running it is not a read of any pre-registered test.

    python scripts/ncaab_all_games_coverage.py [--from YYYY-MM-DD] [--to YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections.abc import Iterable
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from model_prediction.config import ledger_path, load_config
from model_prediction.domain import EASTERN, parse_utc
from model_prediction.features.base import FeatureStore, GameRecord
from model_prediction.models.ncaab_spread_v6 import ncaab_spread_v6_model
from model_prediction.ncaab_all_games import LINE_PRICED, TABLE, store_path
from model_prediction.runtime_paths import RuntimePaths

TARGET = 0.98


def _select(path: Path, columns: str) -> list[tuple]:
    """Every stored row's ``columns``; empty when the file or the table is not there yet."""
    if not path.is_file():
        return []
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)) as connection:
        # research.db is a shared file: it can exist before this table does.
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (TABLE,)).fetchone():
            return []
        return connection.execute(f"SELECT {columns} FROM {TABLE}").fetchall()


def stored_pregame(path: Path) -> dict[str, bool]:
    """event id -> whether its prediction of record (the last row before tip) carried a priced line."""
    rows = _select(path, "event_id, observed_at_utc, event_start_utc, line_status")
    last: dict[str, tuple] = {}
    for event_id, observed, start, line_status in rows:
        seen = parse_utc(observed)
        if seen < parse_utc(start) and (event_id not in last or seen > last[event_id][0]):
            last[event_id] = (seen, line_status == LINE_PRICED)
    return {event_id: priced for event_id, (_, priced) in last.items()}


def coverage(
    finals: Iterable[GameRecord], stored: dict[str, bool], d1_teams: Iterable[str], first: str, last: str
) -> list[tuple[str, int, int, int]]:
    """(ET date, completed D1 games, with a stored prediction, with a priced line) per date."""
    d1 = set(d1_teams)
    days: dict[str, list[int]] = {}
    for game in finals:
        if game.home_team not in d1 or game.away_team not in d1:
            continue
        day = game.start.astimezone(EASTERN).date().isoformat()
        if not first <= day <= last:
            continue
        counts = days.setdefault(day, [0, 0, 0])
        counts[0] += 1
        counts[1] += game.event_id in stored
        counts[2] += stored.get(game.event_id, False)
    return [(day, *counts) for day, counts in sorted(days.items())]


def default_first(stored_dates: Iterable[str]) -> str:
    """The day after the first stored one: capture starts mid-day and earlier games are not backfilled."""
    return (date.fromisoformat(min(stored_dates)) + timedelta(days=1)).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--from", dest="first", help="first ET date (default: the day after the first stored)"
    )
    parser.add_argument("--to", dest="last", default="9999-12-31", help="last ET date")
    args = parser.parse_args()

    RuntimePaths.resolve(require_external_runtime=True)
    data_root = Path(ledger_path(load_config())).parent
    path = store_path(data_root)
    dates = [row[0] for row in _select(path, "game_date")]
    if not dates:
        print(f"nothing stored yet at {path}")
        return 1
    first = args.first or default_first(dates)
    rows = coverage(
        FeatureStore(data_root).load_games("ncaab"),
        stored_pregame(path),
        ncaab_spread_v6_model().team_priors,
        first,
        args.last,
    )
    print(f"store: {path}")
    print(f"{'date':<12}{'finished':>9}{'stored':>8}{'with line':>11}{'share':>8}")
    for day, finished, stored, priced in rows:
        print(f"{day:<12}{finished:>9}{stored:>8}{priced:>11}{stored / finished:>8.1%}")
    finished = sum(r[1] for r in rows)
    stored = sum(r[2] for r in rows)
    if not finished:
        print(f"no completed Division I games from {first} to {args.last}")
        return 0
    share = stored / finished
    print(f"{'total':<12}{finished:>9}{stored:>8}{sum(r[3] for r in rows):>11}{share:>8.1%}")
    print(f"target {TARGET:.0%}: {'met' if share >= TARGET else 'NOT met'}")
    return 0 if share >= TARGET else 1


if __name__ == "__main__":
    sys.exit(main())
