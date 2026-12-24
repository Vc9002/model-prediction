"""Errors, date-clustered intervals, secondary measures and `rule_chance` (plan 8 and 12 step 6)."""

from __future__ import annotations

from datetime import date
from math import sqrt
from statistics import NormalDist

import numpy as np
from scipy.stats import multivariate_normal

from .forecast import Forecast

TALLY = 12
Z = NormalDist().inv_cdf(1 - 0.05 / TALLY / 2)
BOOT_SEED = 20261223
BOOT_DRAWS = 100_000
BOOT_CHUNK = 5_000
PASS_PERCENTILES = (0.2083, 99.7917)  # the 99.58% interval
WEEK_PERCENTILES = (2.5, 97.5)
MARKETS = ("margin", "total", "moneyline")
MINIMUM = {"margin": 0.010, "total": 0.010, "moneyline": 0.0010}
ML_LOW, ML_HIGH = 0.01, 0.99


def log_loss(win: np.ndarray, home_won: np.ndarray) -> np.ndarray:
    p = np.clip(win, ML_LOW, ML_HIGH)
    return -np.where(home_won, np.log(p), np.log(1.0 - p))


def errors(forecasts: list[Forecast], results: dict[int, tuple], win_field: str) -> dict[str, np.ndarray]:
    """Per-game errors in the order of `forecasts`; `win_field` picks the moneyline form."""
    home = np.array([results[f.pk][0] for f in forecasts], dtype=float)
    away = np.array([results[f.pk][1] for f in forecasts], dtype=float)
    margin = np.array([f.margin for f in forecasts]) - (home - away)
    total = np.array([f.total for f in forecasts]) - (home + away)
    win = np.array([getattr(f, win_field) for f in forecasts])
    return {
        "margin": np.abs(margin),
        "margin_squared": margin**2,
        "total": np.abs(total),
        "moneyline": log_loss(win, home > away),
    }


def _by_cluster(values: np.ndarray, labels: list) -> tuple[np.ndarray, np.ndarray]:
    """(sum of values, number of games) per cluster, clusters in sorted order."""
    index = {label: i for i, label in enumerate(sorted(set(labels)))}
    where = np.array([index[label] for label in labels])
    return (
        np.bincount(where, weights=values, minlength=len(index)),
        np.bincount(where, minlength=len(index)).astype(float),
    )


def interval(
    gain: np.ndarray,
    labels: list,
    percentiles: tuple[float, float],
    draws: int = BOOT_DRAWS,
    seed: int = BOOT_SEED,
) -> tuple[float, float]:
    """Resample whole clusters; each draw's value is summed gain over games drawn."""
    sums, counts = _by_cluster(gain, labels)
    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    for start in range(0, draws, BOOT_CHUNK):
        size = min(BOOT_CHUNK, draws - start)
        picked = rng.integers(0, len(sums), size=(size, len(sums)))
        values[start : start + size] = sums[picked].sum(1) / counts[picked].sum(1)
    low, high = np.percentile(values, percentiles)
    return float(low), float(high)


def week_of(day: date) -> tuple[int, int]:
    year, week, _ = day.isocalendar()
    return year, week


def judge(new: dict, base: dict, days: list[date], draws: int = BOOT_DRAWS) -> dict:
    """The pass rule for the three markets on the same games (plan 9)."""
    out = {}
    for market in MARKETS:
        gain = base[market] - new[market]
        low, high = interval(gain, days, PASS_PERCENTILES, draws)
        week_low, week_high = interval(gain, [week_of(d) for d in days], WEEK_PERCENTILES, draws)
        mean = float(gain.mean())
        passed = low > 0 and mean >= MINIMUM[market]
        entry = {
            "games": len(gain),
            "new": float(new[market].mean()),
            "comparison": float(base[market].mean()),
            "gain": mean,
            "interval_99_58": [low, high],
            "week_interval_95": [week_low, week_high],
        }
        if market == "margin":
            squared = float((base["margin_squared"] - new["margin_squared"]).mean())
            entry["squared_error_gain"] = squared
            passed = passed and squared > 0
        entry["passes"] = bool(passed)
        entry["fragile"] = bool(passed and week_low <= 0)
        out[market] = entry
    return out


def _calibration(win: np.ndarray, won: np.ndarray) -> dict:
    """Slope and intercept of outcome on forecast log-odds, and ten equal groups."""
    p = np.clip(win, ML_LOW, ML_HIGH)
    x = np.column_stack((np.ones_like(p), np.log(p / (1 - p))))
    beta = np.array([0.0, 1.0])
    for _ in range(50):
        fitted = 1.0 / (1.0 + np.exp(-(x @ beta)))
        hessian = x.T @ (x * (fitted * (1 - fitted))[:, None])
        step = np.linalg.solve(hessian, x.T @ (won - fitted))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    order = np.argsort(win, kind="stable")
    groups = [
        {"games": len(g), "forecast": float(win[g].mean()), "happened": float(won[g].mean())}
        for g in np.array_split(order, 10)
        if len(g)
    ]
    return {"intercept": float(beta[0]), "slope": float(beta[1]), "groups": groups}


def describe(forecasts: list[Forecast], results: dict[int, tuple], win_field: str) -> dict:
    """Secondary measures of one model on one set of games."""
    home = np.array([results[f.pk][0] for f in forecasts], dtype=float)
    away = np.array([results[f.pk][1] for f in forecasts], dtype=float)
    won = (home > away).astype(float)
    margin = np.array([f.margin for f in forecasts])
    total = np.array([f.total for f in forecasts])
    win = np.array([getattr(f, win_field) for f in forecasts])
    own = errors(forecasts, results, win_field)
    return {
        "games": len(forecasts),
        "margin_mae": float(own["margin"].mean()),
        "margin_squared_error": float(own["margin_squared"].mean()),
        "margin_bias": float((margin - (home - away)).mean()),
        "total_mae": float(own["total"].mean()),
        "total_squared_error": float(((total - (home + away)) ** 2).mean()),
        "total_bias": float((total - (home + away)).mean()),
        "log_loss": float(own["moneyline"].mean()),
        "brier": float(((win - won) ** 2).mean()),
        "winner_correct": float(((win > 0.5) == (won > 0.5)).mean()),
        "calibration": _calibration(win, won),
    }


def rescaled_margin_mae(new: list[Forecast], base: list[Forecast], results: dict[int, tuple]) -> float:
    """Margin MAE of the new model after giving it the comparison's average and spread."""
    ours = np.array([f.margin for f in new])
    theirs = np.array([f.margin for f in base])
    scale = theirs.std() / ours.std() if ours.std() > 0 else 0.0
    moved = theirs.mean() + (ours - ours.mean()) * scale
    truth = np.array([results[f.pk][0] - results[f.pk][1] for f in new], dtype=float)
    return float(np.abs(moved - truth).mean())


def both_above(z_x: float, z_y: float, r: float) -> float:
    r = min(max(r, -0.999999), 0.999999)
    return float(multivariate_normal([0.0, 0.0], [[1.0, r], [r, 1.0]]).cdf([-z_x, -z_y]))


def rule_chance(
    gain: np.ndarray, squared: np.ndarray | None, days: list, n_test: int, minimum: float
) -> float:
    """Estimated chance that this market passes the rule on `n_test` games (plan 12 step 6)."""
    n = len(gain)

    def parts(x: np.ndarray) -> tuple[float, np.ndarray]:
        sums, _ = _by_cluster(x - x.mean(), days)
        return float(x.mean()), sums

    g, s = parts(gain)
    se = sqrt(float((s**2).sum())) / sqrt(n * n_test)
    need = max(Z * se, minimum)
    if squared is None:
        return 1.0 - NormalDist().cdf((need - g) / se)
    y, t = parts(squared)
    se_y = sqrt(float((t**2).sum())) / sqrt(n * n_test)
    r = float((s * t).sum()) / sqrt(float((s**2).sum()) * float((t**2).sum()))
    return both_above((need - g) / se, -y / se_y, r)
