"""Accuracy metrics by subset, behind the sealed-season guard (quick 261128-64i).

Every public entry point calls ``guard_seasons`` first: a row of season 2025 or 2026 raises SealedError unless a valid
UnlockToken (issued by nf_compare's pin guard after the addendum is committed) is passed. The guard looks at the
``season`` key only, so it fires before any outcome value is read.

Row keys: season, event_id, game_class, min_gp, week, postseason, lined, margin, total (actuals, home perspective),
proj_margin, proj_total (None allowed), p_home.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from nf_common import guard_seasons

EARLY_MAX_GP = 3  # early: min games played by either team this season < 3
LATE_MIN_GP = 6  # late FBS-FBS: both teams have played at least 6 games this season
_EPS = 1e-6

SUBSETS: dict[str, Callable[[Mapping[str, Any]], bool]] = {
    "all": lambda r: True,
    "FBS-FBS": lambda r: r["game_class"] == "FBS-FBS",
    "FBS-FCS": lambda r: r["game_class"] == "FBS-FCS",
    "early": lambda r: r["min_gp"] < EARLY_MAX_GP,
    "late_FBS-FBS": lambda r: r["game_class"] == "FBS-FBS" and r["min_gp"] >= LATE_MIN_GP,
    "postseason": lambda r: bool(r["postseason"]),
    "season_2020": lambda r: r["season"] == 2020,
    "lined": lambda r: bool(r["lined"]),
}
SUBSET_DEFINITIONS = {
    "all": "every evaluation-universe game (at least one FBS team)",
    "FBS-FBS": "game_class FBS-FBS",
    "FBS-FCS": "game_class FBS-FCS",
    "early": f"min games played by either team this season < {EARLY_MAX_GP}",
    "late_FBS-FBS": f"FBS-FBS and both teams have played >= {LATE_MIN_GP} games this season",
    "postseason": "season_type post-season, else ET date in Jan or on/after Dec 15 (heuristic)",
    "season_2020": "season 2020 (COVID) flag",
    "lined": "event has an ESPN consensus close (benchmark only, never a feature)",
}


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1.0 - p))


def calibration_slope(p: np.ndarray, y: np.ndarray) -> float | None:
    """Slope of a logistic regression of the outcome on logit(p) (Newton, intercept + slope)."""
    if len(p) < 10 or y.min() == y.max():
        return None
    x = _logit(np.clip(p, _EPS, 1 - _EPS))
    design = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    for _ in range(50):
        mu = 1.0 / (1.0 + np.exp(-design @ beta))
        w = np.clip(mu * (1.0 - mu), 1e-9, None)
        grad = design.T @ (y - mu)
        hess = design.T @ (design * w[:, None])
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return None
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[1]) if np.isfinite(beta[1]) else None


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float | None:
    """ECE over equal-count bins of the sorted probabilities."""
    n = len(p)
    if n < bins:
        return None
    order = np.argsort(p, kind="stable")
    total = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            total += len(chunk) / n * abs(float(p[chunk].mean()) - float(y[chunk].mean()))
    return total


def _metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    out: dict[str, Any] = {"n": n}
    if n == 0:
        return out
    margin = np.array([r["margin"] for r in rows], dtype=float)
    pm = np.array([r["proj_margin"] for r in rows], dtype=float)
    err = margin - pm
    out["margin_mae"] = float(np.abs(err).mean())
    out["margin_bias"] = float(err.mean())
    with_total = [r for r in rows if r.get("proj_total") is not None]
    out["n_total"] = len(with_total)
    if with_total:
        terr = np.array([r["total"] - r["proj_total"] for r in with_total], dtype=float)
        out["total_mae"] = float(np.abs(terr).mean())
        out["total_bias"] = float(terr.mean())
    decided = [r for r in rows if r["margin"] != 0]
    p = np.clip(np.array([r["p_home"] for r in decided], dtype=float), _EPS, 1 - _EPS)
    y = np.array([1.0 if r["margin"] > 0 else 0.0 for r in decided])
    if len(decided):
        out["winner_pct"] = float(((p > 0.5) == (y == 1.0)).mean())
        out["brier"] = float(((p - y) ** 2).mean())
        out["log_loss"] = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
        out["calibration_slope"] = calibration_slope(p, y)
        out["ece"] = expected_calibration_error(p, y)
    return out


def score_rows(
    rows: Sequence[Mapping[str, Any]], *, token: object | None = None, subsets: Sequence[str] | None = None
) -> dict[str, Any]:
    """Metrics per subset. Sealed-season rows are refused first (before any outcome is read)."""
    guard_seasons([r.get("season") for r in rows], token)
    names = list(SUBSETS) if subsets is None else list(subsets)
    return {name: _metrics([r for r in rows if SUBSETS[name](r)]) for name in names}


def finite_or_none(v: float | None) -> float | None:
    return None if v is None or not math.isfinite(v) else v
