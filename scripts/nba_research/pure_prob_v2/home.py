"""Idea 3: home advantage may move within a season, and 2020-21 (restricted crowds) gets its own step.

  python -m scripts.nba_research.pure_prob_v2.home

Both knobs are grid points over v1's tuned settings (RULES_V2.md), and (0, 0) is v1 bit for bit. v1's filter
is not copied: it is driven one ET date at a time, and the home term's variance is raised between calls.
C1_margin already lets home advantage drift (v1's own q_level), so it gets the step only.
"""

from __future__ import annotations

import sys
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import fit
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v2 import common

Q_HOME = (0.0, 0.01, 0.02, 0.05, 0.1)  # points (per 100 possessions in C2/C4) per root day
STEP = (0.0, 0.5, 1.0, 1.5, 2.0)  # how much smaller home advantage is in 2020-21
CROWDLESS = ("2020-12-01", "2021-07-31")  # ET dates of the 2020-21 season


def grid(name: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """(drift, step) values a filter is searched over; the first of each is off."""
    terms = [t[0] for t in fit._system(name, md.FORM_MEASURES).terms]
    if "home_court" not in terms:
        return (0.0,), (0.0,)
    return ((0.0,) if name == "C1_margin" else Q_HOME), STEP


def _rows(system: ce.System, d: pd.DataFrame, frame: pd.DataFrame, step: float) -> ce.Rows:
    rows = ce.build_rows(system, d, frame, {})
    if step and "home_court" in [t[0] for t in system.terms]:
        days = frame["date_et"].astype(str)
        flagged = ((days >= CROWDLESS[0]) & (days <= CROWDLESS[1])).to_numpy()
        scale = d["pace"].to_numpy(dtype=float) if system.per_possession else 1.0
        shift = step * flagged * d["home_court"].to_numpy(dtype=float) * scale
        rows.offset[:, system.markets.index("margin")] -= shift
    return rows


def filter_home(
    system: ce.System,
    settings: dict[str, float],
    d: pd.DataFrame,
    frame: pd.DataFrame,
    drifts: tuple[float, ...],
    step: float,
) -> tuple[np.ndarray, np.ndarray]:
    """v1's `run_filter` with one setting per drift value; means and variances (drifts, games, markets)."""
    rows = _rows(system, d, frame, step)
    usable, scores = d["usable"].to_numpy(), ce.score_matrix(system, frame)
    q = np.array(drifts, dtype=float)
    stacked = [settings] * len(q)
    names = [t[0] for t in system.terms]
    slot = names.index("home_court") if "home_court" in names else None
    state = ce.first_state(system, stacked)
    mean = np.full((len(q), len(frame), len(system.markets)), np.nan)
    variance = mean.copy()
    days = frame["date_et"].astype(str).to_numpy()
    for block in ce.date_blocks(frame):
        if not usable[block].any():
            continue
        # A new season adds nothing here: the step and the next games move the level.
        within = state.day is not None and int(frame["season"].iat[block[0]]) == state.season
        if within and slot is not None and q.any():
            elapsed = date.fromisoformat(days[block[0]]).toordinal() - state.day
            state.p[:, slot, slot] += q**2 * elapsed
        day_rows = ce.Rows(rows.index[block], rows.value[block], rows.offset[block], rows.noise_scale[block])
        mean[:, block], variance[:, block], state = ce.run_filter(
            system, stacked, day_rows, frame.iloc[block], usable[block], scores[block], state
        )
    return mean, variance


def _loss(
    system: ce.System,
    settings: dict[str, float],
    d: pd.DataFrame,
    frame: pd.DataFrame,
    mean: np.ndarray,
    variance: np.ndarray,
    step: float,
) -> np.ndarray:
    """`ce.tune`'s objective without its pull toward the start: one value per drift."""
    rows = _rows(system, d, frame, step)
    scores = ce.score_matrix(system, frame)
    season = frame["season"].to_numpy(dtype=int)
    counted = d["usable"].to_numpy() & (season >= fit.FIRST_SCORED) & np.isfinite(scores).all(axis=1)
    value = np.zeros(len(mean))
    for j, market in enumerate(system.markets):
        spread = variance[:, counted, j] + settings[f"r_{market}"] ** 2 * rows.noise_scale[counted] ** 2
        error = scores[counted, j] - mean[:, counted, j]
        value += 0.5 * (np.log(2 * np.pi * spread) + error**2 / spread).sum(axis=1)
    return value


def choose_knobs(
    name: str,
    settings: dict[str, float],
    d: pd.DataFrame,
    frame: pd.DataFrame,
    target: int,
    columns: tuple[str, ...],
) -> tuple[float, float]:
    """(drift, step) with the best one-day-ahead likelihood on seasons before `target`; ties go to off."""
    before = (frame["season"] < target).to_numpy()
    frame, d = frame[before], d[before]
    system = fit._system(name, columns)
    drifts, steps = grid(name)
    best, chosen = np.inf, (0.0, 0.0)
    for step in steps:
        common.guard()
        mean, variance = filter_home(system, settings, d, frame, drifts, step)
        for q, value in zip(drifts, _loss(system, settings, d, frame, mean, variance, step), strict=True):
            if value < best - 1e-9:
                best, chosen = float(value), (q, step)
    return chosen


def fold(
    candidate: str,
    target: int,
    settings: dict[str, dict[str, float]],
    frame: pd.DataFrame,
    d: pd.DataFrame,
    columns: tuple[str, ...],
    off: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """v1's `_finish` on the centres with each filter's chosen knobs. Returns it and the knobs."""
    keep = (frame["season"] <= target).to_numpy()
    frame, d = frame[keep], d[keep]
    parts, chosen = {}, {}
    for name in md.system_names(candidate):
        q, step = (0.0, 0.0) if off else choose_knobs(name, settings[name], d, frame, target, columns)
        mean, variance = filter_home(fit._system(name, columns), settings[name], d, frame, (q,), step)
        parts[name] = {"settings": settings[name], "mean": mean[0], "variance": variance[0]}
        chosen[name] = {"q_home": q, "step": step}
    return fit._finish(common.fold_job(candidate, target, parts, frame, d, columns)), chosen


def _locked_fold(locked: common.Locked, target: int, off: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    out, chosen = fold(
        locked.candidate, target, locked.settings[target], locked.frame, locked.d, locked.columns, off
    )
    keep = (locked.frame["season"] <= target).to_numpy()
    facts = locked.d[keep][list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    return common.game_rows(locked.frame[keep], out, facts, target), chosen


def main() -> None:
    sys.dont_write_bytecode = True
    with common.writes_only_under(common.CACHE_DIR, common.OUT):
        common.run_idea(3, _locked_fold)


if __name__ == "__main__":
    main()
