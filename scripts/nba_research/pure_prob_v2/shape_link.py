"""Idea 4: the widths and the total's mean may move with the size of the expected margin.

  python -m scripts.nba_research.pure_prob_v2.shape_link

Only the shape is refitted; centres are v1's. The pre-game margin centre is the only new fact. `width` adds
|centre| / 10 as a fifth width fact (v1's `fit_shape` takes any number), `tilt` adds tilt * |centre| / 10
points to the total's centre. Off is v1's `_finish` result itself (RULES_V2.md).
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import fit
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v1.shape import ScoreDistribution, Shape, fit_shape
from scripts.nba_research.pure_prob_v2 import common

SCALE = 10.0  # points of margin per unit of the new fact; fixed, not read from the rows
WIDTH = (False, True)
TILT = (0.0, -0.75, 0.75, -1.5, 1.5)  # points of total per SCALE points of expected margin; off first
OFF = (False, 0.0)


def linked(centres: md.Centres, facts: np.ndarray, width: bool, tilt: float) -> tuple[md.Centres, np.ndarray]:
    """Centres and width facts as this knob pair sees them."""
    size = np.abs(centres.mean[:, 0]) / SCALE
    mean = centres.mean.copy()
    mean[:, 1] += tilt * size
    return md.Centres(mean, centres.variance), np.column_stack([facts, size]) if width else facts


def distribution(
    shape: Shape, centres: md.Centres, facts: np.ndarray, knobs: tuple[bool, float], rows: np.ndarray
) -> ScoreDistribution:
    c, f = linked(centres, facts, *knobs)
    return fit._distribution(shape, c, f, rows)


def fold(
    candidate: str,
    target: int,
    parts: dict[str, dict[str, Any]],
    frame: pd.DataFrame,
    d: pd.DataFrame,
    columns: tuple[str, ...],
    off: bool = False,
) -> tuple[dict[str, Any], tuple[bool, float]]:
    """v1's fold, then the knob pair by v1's width trial: fit before the last past season, score on it."""
    job = common.fold_job(candidate, target, parts, frame, d, columns)
    base = fit._finish(job)
    if off:
        return base, OFF
    _, _, _, y, season, usable, facts, _ = job
    centres = base["centres"]
    per_game = base["width_trial"]["per_game"] > base["width_trial"]["constant"]
    past = usable & (season >= fit.FIRST_SCORED) & (season < target)
    before, last = past & (season < target - 1), past & (season == target - 1)

    def shape_on(rows: np.ndarray, knobs: tuple[bool, float]) -> Shape:
        c, f = linked(centres, facts, *knobs)
        active = [per_game] * facts.shape[1] + [True] * knobs[0]
        return fit_shape(
            y[rows, 0], y[rows, 1], c.mean[rows, 0], c.mean[rows, 1], c.variance[rows, 0],
            c.variance[rows, 1], f[rows], active,
        )  # fmt: skip

    best, chosen = base["width_trial"]["per_game" if per_game else "constant"], OFF
    for knobs in [(w, t) for w in WIDTH for t in TILT]:
        if knobs == OFF:
            continue
        common.guard()
        trial = distribution(shape_on(before, knobs), centres, facts, knobs, last)
        value = float(trial.log_pmf(y[last, 0], y[last, 1]).mean())
        if value > best:
            best, chosen = value, knobs
    if chosen == OFF:
        return base, OFF
    return base | {"shape": shape_on(past, chosen)}, chosen


def _locked_fold(locked: common.Locked, target: int, off: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    keep = (locked.frame["season"] <= target).to_numpy()
    frame, d = locked.frame[keep], locked.d[keep]
    parts = {
        name: common.walk(name, locked.settings[target][name], frame, d, locked.columns)
        for name in md.system_names(locked.candidate)
    }
    out, knobs = fold(locked.candidate, target, parts, frame, d, locked.columns, off)
    facts = d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    centres, linked_facts = linked(out["centres"], facts, *knobs)
    rows = common.game_rows(frame, out | {"centres": centres}, linked_facts, target)
    return rows, {"width": knobs[0], "tilt": knobs[1]}


def main() -> None:
    sys.dont_write_bytecode = True
    with common.writes_only_under(common.CACHE_DIR, common.OUT):
        common.run_idea(4, _locked_fold)


if __name__ == "__main__":
    main()
