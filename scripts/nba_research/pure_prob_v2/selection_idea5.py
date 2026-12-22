"""Idea 5's selection losses at every K, and proof that K reaches the filter. Made after the verdict.

  python -m scripts.nba_research.pure_prob_v2.selection_idea5 <spare folder for cache copies>

For information only: nothing here changes idea 5's verdict. Every fold reads only the seasons before its
target, as `returning.choose_k` did, so no fold's target season is forecast or graded with K above 0.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.nba_research.pure_prob_v1 import fit, inputs
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v2 import common, home, returning

OUT_NAME = f"selection_idea{returning.IDEA}.json"
TIE = 1e-9  # the run's own tie rule
TOP = returning.GRID[-1]


def fold_facts(
    name: str,
    settings: dict[str, float],
    d: pd.DataFrame,
    frame: pd.DataFrame,
    table: pd.DataFrame,
    target: int,
    columns: tuple[str, ...],
) -> dict[str, Any]:
    """The losses `choose_k` compared for `target`, and what K = 8 did to the same seasons."""
    before = (frame["season"] < target).to_numpy()
    frame, d = frame[before], d[before]
    system = fit._system(name, columns)
    common.guard()
    mean, variance = returning.filter_returning(system, settings, d, frame, table, returning.GRID)
    loss = home._loss(system, settings, d, frame, mean, variance, 0.0)

    best, chosen = np.inf, 0.0
    for k, value in zip(returning.GRID, loss, strict=True):
        if value < best - TIE:
            best, chosen = float(value), k
    other = 1 + int(np.argmin(loss[1:]))

    season = frame["season"].to_numpy(dtype=int)
    usable = d["usable"].to_numpy(dtype=bool)
    share = table.loc[frame["event_id"].astype(str), returning.SHARE_COLUMNS].to_numpy(dtype=float)
    given = (share > 0) & usable[:, None]  # the sides whose variance the filter raises
    games = given.any(axis=1)
    moves = {}
    for j, market in enumerate(system.markets):
        moved = np.abs(mean[-1, games, j] - mean[0, games, j])
        wider = variance[-1, games, j] - variance[0, games, j]
        moves[market] = {
            "mean_abs_move_points": float(moved.mean()),
            "p95_abs_move_points": float(np.quantile(moved, 0.95)),
            "max_abs_move_points": float(moved.max()),
            "mean_added_forecast_variance_points2": float(wider.mean()),
            "games_with_more_variance": int((wider > 0).sum()),
        }
    return {
        "seasons_read": sorted({int(s) for s in season if s >= fit.FIRST_SCORED}),
        "games_scored": int((usable & (season >= fit.FIRST_SCORED)).sum()),
        "loss": {str(k): float(v) for k, v in zip(returning.GRID, loss, strict=True)},
        "loss_minus_off": {str(k): float(v - loss[0]) for k, v in zip(returning.GRID, loss, strict=True)},
        "chosen_K": chosen,
        "best_other_K": returning.GRID[other],
        "best_other_minus_off": float(loss[other] - loss[0]),
        "tied_with_off": [
            k for k, v in zip(returning.GRID[1:], loss[1:], strict=True) if abs(v - loss[0]) <= TIE
        ],
        "team_games_given_variance": int(given.sum()),
        "team_games_given_variance_in_scored_seasons": int(given[season >= fit.FIRST_SCORED].sum()),
        "games_given_variance": int(games.sum()),
        "mean_share_given": float(share[given].mean()),
        f"moves_at_K{TOP:g}": moves,
    }


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        raise SystemExit("give one spare folder for the cache copies")
    out = common.OUT / OUT_NAME
    if out.exists():
        raise SystemExit(f"{out} exists")
    ran = json.loads((common.OUT / f"chosen_idea{returning.IDEA}.json").read_text(encoding="utf-8"))
    code = Path(returning.__file__)
    if _sha(code) != ran["sha256"][code.name]:
        raise SystemExit(f"{code.name} is not the file that made the run")
    sys.dont_write_bytecode = True
    # A cache folder of its own: another idea's run may be using the shared copies.
    with common.writes_only_under(Path(args[0]), common.OUT):
        locked = common.load_locked()
        games = inputs.load_games(fit.LAST_DATE)
        if any(g.date > fit.LAST_DATE for g in games):
            raise ValueError("box scores reach into the comparison window")
        known = locked.frame[locked.frame["season"] <= max(fit.CHOOSE_SEASONS)]
        table, counts = returning.shares(known, games, inputs.injury_reports())
        folds = {}
        for target in fit.CHOOSE_SEASONS:
            run = ran["chosen"][str(target)]
            if counts != run["shares"]:
                raise ValueError(f"the shares are not the run's: {counts} against {run['shares']}")
            folds[str(target)] = {
                name: fold_facts(
                    name,
                    locked.settings[target][name],
                    locked.d,
                    locked.frame,
                    table,
                    target,
                    locked.columns,
                )
                for name in md.system_names(locked.candidate)
            }
            for name, facts in folds[str(target)].items():
                if facts["chosen_K"] != run["K"][name]:
                    raise ValueError(f"{target} {name}: chose {facts['chosen_K']}, the run {run['K'][name]}")
        record = {
            "note": "Made after idea 5's verdict. For information only; it changes no choice or verdict.",
            "loss": "summed one-day-ahead Gaussian negative log likelihood of margin and total; lower is better",
            "shares": counts,
            "folds": folds,
            "sha256": {
                code.name: _sha(code),
                Path(__file__).name: _sha(Path(__file__)),
                "RULES_V2_RETURNING.md": _sha(common.OUT / "RULES_V2_RETURNING.md"),
            },
        }
        text = json.dumps(record, indent=1)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
