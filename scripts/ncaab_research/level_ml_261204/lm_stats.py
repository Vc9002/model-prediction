"""Scores, paired date-block bootstrap intervals and a small logistic fit shared by both studies."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from typing import Any

import numpy as np

BOOT_B = 5000
BOOT_SEED = 20261204
BLOCK_DAYS = 7


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1.0 - p))


def expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def log_loss_rows(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def fit_logistic(design: np.ndarray, y: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Unpenalised maximum likelihood by damped Newton steps."""
    beta = np.asarray(start, float).copy()

    def nll(b: np.ndarray) -> float:
        eta = design @ b
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    current = nll(beta)
    for _ in range(100):
        p = expit(design @ beta)
        grad = design.T @ (p - y)
        hess = (design * (p * (1.0 - p))[:, None]).T @ design
        step = np.linalg.solve(hess + 1e-9 * np.eye(len(beta)), grad)
        scale = 1.0
        while scale > 1e-6:
            trial = nll(beta - scale * step)
            if trial <= current:
                break
            scale /= 2.0
        if scale <= 1e-6:
            return beta
        beta = beta - scale * step
        if current - trial < 1e-10:
            return beta
        current = trial
    raise RuntimeError("logistic fit did not converge")


def block_keys(days: Sequence[str], block_days: int) -> np.ndarray:
    ordinals = np.array([date.fromisoformat(d).toordinal() for d in days])
    return ordinals // block_days


def bootstrap(
    clusters: np.ndarray,
    columns: dict[str, np.ndarray],
    statistic: Callable[[dict[str, np.ndarray]], np.ndarray],
    *,
    b: int = BOOT_B,
    seed: int = BOOT_SEED,
) -> dict[str, float]:
    """Percentile 95% interval of ``statistic`` of per-column sums, resampling whole clusters."""
    _, index = np.unique(clusters, return_inverse=True)
    d = int(index.max()) + 1
    sums = {k: np.bincount(index, weights=v, minlength=d) for k, v in columns.items()}
    point = float(statistic({k: np.array([v.sum()]) for k, v in sums.items()})[0])
    draws = np.random.default_rng(seed).multinomial(d, np.full(d, 1.0 / d), size=b).astype(float)
    samples = statistic({k: draws @ v for k, v in sums.items()})
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"diff": point, "lo": float(lo), "hi": float(hi), "clusters": d}


def paired_mean(days: Sequence[str], arm: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    """mean(arm) - mean(ref) per row, with date and 7-day-block intervals."""
    columns = {"d": np.asarray(arm, float) - np.asarray(ref, float), "n": np.ones(len(days))}

    def stat(s: dict[str, np.ndarray]) -> np.ndarray:
        return s["d"] / s["n"]

    out: dict[str, Any] = bootstrap(block_keys(days, 1), columns, stat)
    out["week_blocks"] = bootstrap(block_keys(days, BLOCK_DAYS), columns, stat)
    out["n"] = len(days)
    return out


def paired_abs_bias(days: Sequence[str], arm_err: np.ndarray, ref_err: np.ndarray) -> dict[str, Any]:
    """|mean error of arm| - |mean error of ref|."""
    columns = {"a": np.asarray(arm_err, float), "r": np.asarray(ref_err, float), "n": np.ones(len(days))}

    def stat(s: dict[str, np.ndarray]) -> np.ndarray:
        return np.abs(s["a"] / s["n"]) - np.abs(s["r"] / s["n"])

    out: dict[str, Any] = bootstrap(block_keys(days, 1), columns, stat)
    out["week_blocks"] = bootstrap(block_keys(days, BLOCK_DAYS), columns, stat)
    out["n"] = len(days)
    return out


def point_metrics(mean: np.ndarray, y: np.ndarray) -> dict[str, float]:
    err = mean - y
    return {
        "n": len(y),
        "mae": float(np.abs(err).mean()),
        "bias": float(err.mean()),
        "rmse": float(np.sqrt(np.mean(err**2))),
    }


def reliability(p: np.ndarray, y: np.ndarray, edges: Sequence[float]) -> list[dict[str, float]]:
    index = np.clip(np.searchsorted(np.asarray(edges), p, side="right") - 1, 0, len(edges) - 2)
    out = []
    for i in range(len(edges) - 1):
        m = index == i
        if m.any():
            out.append(
                {
                    "lo": float(edges[i]),
                    "hi": float(edges[i + 1]),
                    "n": int(m.sum()),
                    "mean_p": float(p[m].mean()),
                    "observed": float(y[m].mean()),
                }
            )
    return out


DECILES = tuple(i / 10 for i in range(11))


def probability_metrics(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    bins = reliability(p, y, DECILES)
    design = np.column_stack([np.ones(len(p)), logit(p)])
    intercept, slope = fit_logistic(design, y, np.array([0.0, 1.0]))
    return {
        "n": len(y),
        "log_loss": float(log_loss_rows(p, y).mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "mean_p": float(p.mean()),
        "observed": float(y.mean()),
        "calibration_in_large": float(p.mean() - y.mean()),
        "slope": float(slope),
        "intercept": float(intercept),
        "ece10": float(sum(b["n"] * abs(b["mean_p"] - b["observed"]) for b in bins) / len(y)),
        "reliability": bins,
    }
