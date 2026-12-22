"""One idea against v1 on the same games: the pass rule of NEXT_VERSION_IDEAS.md, fixed before any result.

  python -m scripts.nba_research.pure_prob_v2.compare --v1 <v1 rows> --new <idea rows> --idea 1|2|3|4 [--listed-brier <json>]

Both files hold one row per game in the format of v1's choose_rows_*.csv.gz; other columns are ignored.
The command takes only the frozen winner's v1 rows (by hash), and both files must hold every game.
Idea 1 also needs --listed-brier: its run's play or no-play Brier on listed players, per season.
A PASS makes a candidate only; unread games have to confirm it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.nba_research.pure_prob_v1 import evaluate, fit, inputs, shot_form

COLUMNS = (
    "event_id", "date_et", "season", "log_pmf", "margin_point", "total_point", "p_home", "margin", "total",
)  # fmt: skip
NUMBERS = COLUMNS[2:]
COVER = "total_in80%"  # idea 4 only
MIN_LOG_LIKELIHOOD_GAIN = 0.0005
MAX_WORSE = {"margin_mae": 0.01, "total_mae": 0.01, "brier": 0.0002}
MIN_SEASONS_UP = 2
COVER_RANGE = (0.78, 0.82)
GAMES_PER_SEASON = {2023: 1320, 2024: 1319, 2025: 1321}
V1_ROWS_SHA256 = "af656b2371d4e48428dec2dbe0cca0c8141dba4921a30cf9be01c3793fedc26b"  # choose_rows_C4.csv.gz
IDEAS = (1, 2, 3, 4)


def check(rows: pd.DataFrame, name: str, idea: int) -> pd.DataFrame:
    """The rows sorted by game, or ValueError."""
    needed = [*COLUMNS, *([COVER] if idea == 4 else [])]
    if missing := [c for c in needed if c not in rows.columns]:
        raise ValueError(f"{name}: missing columns {missing}")
    rows = rows[needed].copy()
    rows["event_id"] = rows["event_id"].astype(str)
    rows["date_et"] = rows["date_et"].astype(str)
    if rows["event_id"].duplicated().any():
        raise ValueError(f"{name}: a game appears twice")
    if (rows["date_et"] > fit.LAST_DATE).any():
        raise ValueError(f"{name}: a game after {fit.LAST_DATE}")
    if set(rows["season"]) != set(fit.CHOOSE_SEASONS):
        raise ValueError(f"{name}: seasons must be exactly {fit.CHOOSE_SEASONS}")
    games = {int(k): int(v) for k, v in rows["season"].value_counts().items()}
    if games != (needed_games := {s: GAMES_PER_SEASON[s] for s in fit.CHOOSE_SEASONS}):
        raise ValueError(f"{name}: games by season must be {needed_games}, not {games}")
    if idea == 4 and not rows[COVER].isin([True, False]).all():
        raise ValueError(f"{name}: {COVER} must be true or false in every row")
    if not np.isfinite(rows[list(NUMBERS)].to_numpy(dtype=float)).all():
        raise ValueError(f"{name}: a number is missing or not finite")
    return rows.sort_values("event_id", ignore_index=True)


def listed_bar(listed_brier: Any) -> dict[str, Any]:
    """Idea 1's bar, or ValueError if any season or value is missing, not a finite number, or has no players."""
    seasons = [str(s) for s in fit.CHOOSE_SEASONS]
    if not isinstance(listed_brier, dict) or set(listed_brier) != set(seasons):
        raise ValueError(f"idea 1 needs the listed Brier for seasons {seasons} and no others")
    for season in seasons:
        entry = listed_brier[season]
        values = [entry.get(k) for k in ("n", "v1", "new")] if isinstance(entry, dict) else [None]
        if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
            raise ValueError(f"listed Brier {season}: n, v1 and new must all be finite numbers")
        if values[0] <= 0:
            raise ValueError(f"listed Brier {season}: no listed players")
    return {
        "name": "Brier on listed players is lower than v1 in every season",
        **{season: listed_brier[season] for season in seasons},
        "passed": all(listed_brier[s]["new"] < listed_brier[s]["v1"] for s in seasons),
    }


def extra_bar(new: pd.DataFrame, v1: pd.DataFrame, idea: int) -> dict[str, Any]:
    """The bar of idea 2, 3 or 4, over the three folds together."""
    if idea == 2:
        gap = float((new["total"] - new["total_point"]).abs().mean())
        gap -= float((v1["total"] - v1["total_point"]).abs().mean())
        return {"name": "total MAE does not rise", "new_minus_v1": gap, "passed": gap <= 0}
    if idea == 3:
        ours, theirs = (abs(float((t["margin_point"] - t["margin"]).mean())) for t in (new, v1))
        return {"name": "absolute home-margin bias falls", "new": ours, "v1": theirs, "passed": ours < theirs}
    # Both halves are cut on v1's expected margin, so the new model cannot move games between them.
    size = v1["margin_point"].abs()
    low = size <= size.median()
    shares = {
        half: float(new.loc[at, COVER].astype(float).mean()) for half, at in (("low", low), ("high", ~low))
    }
    inside = all(COVER_RANGE[0] <= s <= COVER_RANGE[1] for s in shares.values())
    return {"name": "80% total interval covers 78-82% in each half", **shares, "passed": inside}


def compare(new: pd.DataFrame, v1: pd.DataFrame, idea: int, listed_brier: Any = None) -> dict[str, Any]:
    if idea not in IDEAS:
        raise ValueError(f"no pass rule for idea {idea}")
    listed = listed_bar(listed_brier) if idea == 1 else None
    new, v1 = check(new, "new", idea), check(v1, "v1", idea)
    if len(new) != len(v1) or (new["event_id"] != v1["event_id"]).any():
        raise ValueError("the two files hold different games")
    for name in ("date_et", "season", "margin", "total"):
        if (new[name] != v1[name]).any():
            raise ValueError(f"the two files disagree on {name}")
    difference = evaluate.difference(new, v1)
    gain = difference["log_likelihood"]
    a, b = evaluate.losses(new), evaluate.losses(v1)
    seasons = (a["log_likelihood"] - b["log_likelihood"]).groupby(new["season"]).mean()
    bar = listed or extra_bar(new, v1, idea)
    checks = {
        "log_likelihood_gain": gain["difference"] >= MIN_LOG_LIKELIHOOD_GAIN,
        "lower_bound_above_zero": gain["low"] > 0,
        "seasons_up": int((seasons > 0).sum()) >= MIN_SEASONS_UP,
        **{f"{k}_not_worse": difference[k]["difference"] <= limit for k, limit in MAX_WORSE.items()},
        "extra_bar": bar["passed"],
    }
    checks = {k: bool(v) for k, v in checks.items()}
    return {
        "idea": idea,
        "verdict": "PASS (candidate only)" if all(checks.values()) else "not adopted",
        "checks": checks,
        "games": len(new),
        "difference": difference,
        "log_likelihood_gain_by_season": {str(k): float(v) for k, v in seasons.items()},
        "extra_bar": bar,
    }


def refuse_paths(v1: Path, out: Path | None) -> str | None:
    """Why the command will not take these paths, or None."""
    if hashlib.sha256(v1.read_bytes()).hexdigest() != V1_ROWS_SHA256:
        return f"{v1} is not the frozen winner's choose_rows_C4.csv.gz"
    folders = (fit.HERE, fit.OUT, shot_form.OUT, inputs.CACHE.parent)
    if out and any(out.resolve().is_relative_to(f.resolve()) for f in folders):
        return f"{out} is inside a v1 folder"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--idea", type=int, choices=IDEAS, required=True)
    parser.add_argument("--listed-brier", type=Path, help="idea 1 only: its listed_brier_idea1.json")
    parser.add_argument("--out", type=Path, help="also write the result here as JSON")
    args = parser.parse_args()
    if (args.idea == 1) != (args.listed_brier is not None):
        parser.error("--listed-brier goes with --idea 1, and only with it")
    listed = json.loads(args.listed_brier.read_text(encoding="utf-8")) if args.listed_brier else None
    if reason := refuse_paths(args.v1, args.out):
        parser.error(reason)
    new, v1 = (pd.read_csv(p, dtype={"event_id": str}) for p in (args.new, args.v1))
    result = compare(new, v1, args.idea, listed)
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
