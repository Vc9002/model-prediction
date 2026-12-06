"""Pure functions of the NCAAB-3 re-judge (pin ``outputs/ncaab/candidates_261204/PIN.md``). No file access.

Every delta is candidate minus comparator on identical games, so negative is better (winner rate excepted).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

N_BOOT = 4000
SEED = 17
P_CLIP = 1e-6
Z_POWER = 1.959964 + 0.841621  # 95% two-sided interval, 80% power
SHRUNK_EFFECT = 0.75  # the windows were read before, so the measured effect is discounted for planning
LEVELS = {"ci95": (0.025, 0.975), "ci98": (0.05 / 6, 1 - 0.05 / 6)}  # ci98 = Bonferroni over 3 candidates
DELTA_KEYS = ("mae", "rmse", "logloss", "brier", "winner_rate")


def _per_game(margin: np.ndarray, mu: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    y = (margin > 0).astype(float)
    q = np.clip(p, P_CLIP, 1 - P_CLIP)
    return {
        "abs": np.abs(margin - mu),
        "sq": (margin - mu) ** 2,
        "logloss": -(y * np.log(q) + (1 - y) * np.log(1 - q)),
        "brier": (p - y) ** 2,
        "winner_rate": ((p > 0.5) == (y > 0.5)).astype(float),
    }


def _stats(sums: np.ndarray, n: np.ndarray) -> dict[str, np.ndarray]:
    """``sums`` columns follow abs, sq, logloss, brier, winner_rate."""
    return {
        "mae": sums[..., 0] / n,
        "rmse": np.sqrt(sums[..., 1] / n),
        "logloss": sums[..., 2] / n,
        "brier": sums[..., 3] / n,
        "winner_rate": sums[..., 4] / n,
    }


def calibration_slope(p: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[float, float]:
    """Intercept and slope of a logistic fit of the outcome on logit(p); 0 and 1 is calibrated."""
    q = np.clip(p, P_CLIP, 1 - P_CLIP)
    x = np.column_stack([np.ones(len(q)), np.log(q / (1 - q))])
    beta = np.array([0.0, 1.0])
    for _ in range(iters):
        f = 1.0 / (1.0 + np.exp(-(x @ beta)))
        hess = (x * (f * (1 - f))[:, None]).T @ x
        step = np.linalg.solve(hess, x.T @ (y - f))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[0]), float(beta[1])


def level(margin: np.ndarray, mu: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """One arm's own accuracy on a set of games."""
    g = _per_game(margin, mu, p)
    y = (margin > 0).astype(float)
    icpt, slope = calibration_slope(p, y)
    return {
        "mae": float(g["abs"].mean()),
        "rmse": float(math.sqrt(g["sq"].mean())),
        "bias_actual_minus_pred": float((margin - mu).mean()),
        "logloss": float(g["logloss"].mean()),
        "brier": float(g["brier"].mean()),
        "winner_rate": float(g["winner_rate"].mean()),
        "mean_p_home": float(p.mean()),
        "home_win_rate": float(y.mean()),
        "calibration_intercept": icpt,
        "calibration_slope": slope,
    }


def paired(
    dates: np.ndarray,
    margin: np.ndarray,
    mu_base: np.ndarray,
    mu_cand: np.ndarray,
    p_base: np.ndarray,
    p_cand: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Paired deltas with intervals from resampling whole dates (the same draws for both arms)."""
    arrays = [np.asarray(a, float) for a in (margin, mu_base, mu_cand, p_base, p_cand)]
    if not len(arrays[0]) or any(np.isnan(a).any() for a in arrays):
        raise ValueError("paired() needs at least one game and no missing value")
    margin, mu_base, mu_cand, p_base, p_cand = arrays
    base, cand = _per_game(margin, mu_base, p_base), _per_game(margin, mu_cand, p_cand)
    _, idx = np.unique(np.asarray(dates), return_inverse=True)
    n_dates = int(idx.max()) + 1

    def by_date(g: dict[str, np.ndarray]) -> np.ndarray:
        cols = ("abs", "sq", "logloss", "brier", "winner_rate")
        return np.column_stack([np.bincount(idx, weights=g[c], minlength=n_dates) for c in cols])

    sb, sc = by_date(base), by_date(cand)
    count = np.bincount(idx, minlength=n_dates).astype(float)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_dates, np.full(n_dates, 1.0 / n_dates), size=n_boot).astype(float)
    n_draw = weights @ count
    draw_b, draw_c = _stats(weights @ sb, n_draw), _stats(weights @ sc, n_draw)
    total = np.asarray(float(count.sum()))
    point_b, point_c = _stats(sb.sum(axis=0), total), _stats(sc.sum(axis=0), total)
    out: dict[str, Any] = {"n": len(margin), "n_dates": n_dates}
    for key in DELTA_KEYS:
        samples = draw_c[key] - draw_b[key]
        entry: dict[str, Any] = {
            "delta": float(point_c[key] - point_b[key]),
            "se": float(samples.std(ddof=1)),
        }
        for name, (lo, hi) in LEVELS.items():
            entry[name] = [float(np.quantile(samples, lo)), float(np.quantile(samples, hi))]
        out[key] = entry
    return out


def window_checks(pooled: dict[str, Any], seasons: dict[int, dict[str, Any]]) -> dict[str, bool]:
    """The pinned conditions on one primary window."""
    return {
        "margin": pooled["rmse"]["ci98"][1] < 0 and pooled["mae"]["delta"] < 0,
        "winner": pooled["logloss"]["ci98"][1] < 0 and pooled["brier"]["delta"] < 0,
        "every_season": bool(seasons) and all(s["rmse"]["delta"] < 0 for s in seasons.values()),
        "margin_points": pooled["rmse"]["delta"] < 0 and pooled["mae"]["delta"] < 0,
    }


def verdict(checks: list[dict[str, bool]]) -> str:
    if not checks:
        raise ValueError("a verdict needs at least one primary window")
    if all(c["margin"] and c["winner"] and c["every_season"] for c in checks):
        return "SUPPORTED_PROVISIONAL"
    if all(c["margin_points"] for c in checks):
        return "PARTLY_SUPPORTED"
    return "NOT_SUPPORTED"


def games_needed(n: int, se: float, effect: float) -> int | None:
    """Games for 80% power of a 95% two-sided interval below 0 at SHRUNK_EFFECT of the measured delta.

    ``se`` is the date-bootstrap standard error on ``n`` games, assumed to shrink as 1/sqrt(games).
    """
    if effect >= 0 or se <= 0 or n <= 0:
        return None
    target_se = SHRUNK_EFFECT * -effect / Z_POWER
    return math.ceil(n * (se / target_se) ** 2)


def power(n_target: int, n: int, se: float, effect: float) -> float:
    """Chance a 95% two-sided interval on ``n_target`` games lies below 0 at SHRUNK_EFFECT of ``effect``."""
    if effect >= 0 or se <= 0 or n <= 0 or n_target <= 0:
        return 0.0
    z = SHRUNK_EFFECT * -effect / (se * math.sqrt(n / n_target)) - 1.959964
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def frozen_adjustment(x: np.ndarray, frozen: dict[str, Any]) -> np.ndarray:
    """J1's margin adjustment from serialised constants only; a null input gives z = 0."""
    z = (np.asarray(x, float) - np.asarray(frozen["mu"], float)) / np.asarray(frozen["sd"], float)
    return frozen["ymean"] + np.where(np.isnan(z), 0.0, z) @ np.asarray(frozen["beta"], float)
