"""Tune shrinkage on the TRAIN window, then walk the point-in-time feature rows.

Splits reuse ``model_prediction.validation.chronological_split`` (complete-date 60/20/20).
Tier A = every settled game with a stored box from 2018-10-01 to the day before the NBA
registry holdout (2026-02-23). The registry holdout is never read.

Run:  python scripts/research/nba_shooting_swings/make_features.py
Writes features.jsonl, tune.json, split.json under the runtime research dir.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import LOCK_DATE, OUT, load_tables, tune, walk

from model_prediction.validation import chronological_split

TIER_A_START = "2018-10-01"


@dataclass
class DateRow:
    date: str


def main() -> None:
    games, teams, players = load_tables()
    a_games = [g for g in games if TIER_A_START <= g["date"] < LOCK_DATE]
    rows = [DateRow(g["date"]) for g in a_games]
    _tr, va, ho, meta = chronological_split(rows)  # type: ignore[arg-type]
    val_start, hold_start = va[0].date, ho[0].date
    print("tier A split", meta)
    (OUT / "split_tierA.json").write_text(
        json.dumps({"meta": meta, "val_start": val_start, "hold_start": hold_start})
    )
    params = tune(games, teams, val_start)
    (OUT / "tune.json").write_text(json.dumps(params, indent=1))
    print({k: v for k, v in params.items() if k != "grid"})
    feats = walk(games, teams, players, params)
    with open(OUT / "features.jsonl", "w", encoding="utf-8") as h:
        h.writelines(json.dumps(r) + "\n" for r in feats)
    print("feature rows", len(feats))


if __name__ == "__main__":
    main()
