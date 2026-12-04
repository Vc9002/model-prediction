"""Pure functions for the NCAAF champion comparison (NCAAF-3) and the games-played stack (NCAAF-4).

Research only. Nothing here opens a file. See ``outputs/ncaaf/champions_261204/PIN.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np

# Sealed test A7: no NCAAF game kicking off at or after this instant may be loaded.
CUTOFF = datetime(2026, 11, 15, 6, 28, 59, tzinfo=UTC)
N_BOOT = 10_000
SEED = 261204
MIN_CLUSTERS = 6
GP_BUCKETS = ((0, 2), (3, 5), (6, 10_000))


def parse_utc(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).replace("Z", "+00:00")
    try:
        out = datetime.fromisoformat(text)
    except ValueError:
        return None
    # A naive or date-only value cannot be placed against the cutoff instant.
    if out.tzinfo is None or "T" not in text.upper().replace(" ", "T"):
        return None
    return out


def allowed(kickoff: Any) -> bool:
    """True only for a game whose kickoff timestamp is known and strictly before the A7 cutoff."""
    k = parse_utc(kickoff)
    return k is not None and k < CUTOFF


def season_week(week: int, kickoff: str) -> int:
    """The replay codes a few December/January games as week 1; they are postseason, never early season."""
    return 99 if week <= 4 and kickoff[5:7] in ("12", "01") else int(week)


def orient(source_home: str, target_home: str, target_away: str, mu: float, p: float) -> tuple[float, float]:
    """Express a home-margin and home-win probability in the target orientation; unknown teams raise."""
    if source_home == target_home:
        return mu, p
    if source_home == target_away:
        return -mu, 1.0 - p
    raise ValueError(f"home id {source_home} is neither {target_home} nor {target_away}")


def game_losses(mu: np.ndarray, tot: np.ndarray, p: np.ndarray, ym: np.ndarray, yt: np.ndarray) -> dict:
    """Per-game losses. Bias terms are predicted minus actual. A tied game has no winner term (NaN)."""
    q = np.clip(p, 1e-12, 1.0 - 1e-12)
    won = np.where(ym > 0, 1.0, np.where(ym < 0, 0.0, np.nan))
    pick = np.where(p > 0.5, 1.0, np.where(p < 0.5, 0.0, 0.5))
    return {
        "margin_mae": np.abs(mu - ym),
        "margin_bias": mu - ym,
        "total_mae": np.abs(tot - yt),
        "total_bias": tot - yt,
        "winner": np.where(np.isnan(won), np.nan, 1.0 - np.abs(pick - won)),
        "brier": (p - won) ** 2,
        "log_loss": np.where(np.isnan(won), np.nan, -np.where(won == 1.0, np.log(q), np.log(1.0 - q))),
    }


def mean(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else float("nan")


def cluster_boot(d: np.ndarray, clusters: Sequence[str], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Percentile bootstrap of the game-weighted mean of ``d``, resampling whole clusters."""
    d = np.asarray(d, float)
    keep = np.isfinite(d)
    d = d[keep]
    lab = np.asarray(clusters)[keep]
    uniq, inv = np.unique(lab, return_inverse=True)
    k = len(uniq)
    out: dict[str, Any] = {"n": int(d.size), "clusters": int(k), "estimate": mean(d)}
    if k < 2:
        out.update(lo=None, hi=None, p=None, usable=False)
        return out
    sums = np.bincount(inv, weights=d, minlength=k)
    counts = np.bincount(inv, minlength=k).astype(float)
    draw = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    stat = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    lo, hi = np.quantile(stat, [0.025, 0.975])
    tail = min((np.sum(stat <= 0) + 1) / (n_boot + 1), (np.sum(stat >= 0) + 1) / (n_boot + 1))
    out.update(lo=float(lo), hi=float(hi), p=float(min(1.0, 2.0 * tail)), usable=k >= MIN_CLUSTERS)
    return out


def holm(pvals: Sequence[float]) -> list[float]:
    order = np.argsort(pvals)
    out = [0.0] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        out[i] = running
    return out


def verdict(estimate: float, p: float, season_estimates: Sequence[float], alpha: float = 0.05) -> str:
    """``d`` is loss(A) minus loss(B): negative favours A."""
    if p < alpha and all(s < 0 for s in season_estimates) and estimate < 0:
        return "A more accurate"
    if p < alpha and all(s > 0 for s in season_estimates) and estimate > 0:
        return "B more accurate"
    return "not established"


def gp_bucket(min_gp: float) -> int:
    for i, (lo, hi) in enumerate(GP_BUCKETS):
        if lo <= min_gp <= hi:
            return i
    raise ValueError(f"min games played {min_gp} outside every bucket")


def fit_weights(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS with intercept: y ~ 1 + x."""
    design = np.column_stack([np.ones(len(y)), x])
    return np.linalg.lstsq(design, y, rcond=None)[0]


def walk_forward_stack(
    x: np.ndarray,
    y: np.ndarray,
    season: np.ndarray,
    bucket: np.ndarray,
    scored: Sequence[int],
    *,
    by_bucket: bool,
    min_train: int = 50,
) -> tuple[np.ndarray, dict]:
    """Predict each scored season from weights fitted on strictly earlier seasons in the arrays."""
    pred = np.full(len(y), np.nan)
    weights: dict[str, list[float]] = {}
    for s in scored:
        train = season < s
        groups = sorted(set(bucket.tolist())) if by_bucket else [None]
        for g in groups:
            tr = train if g is None else train & (bucket == g)
            te = (season == s) if g is None else (season == s) & (bucket == g)
            if tr.sum() < min_train:
                raise ValueError(f"season {s} bucket {g}: only {int(tr.sum())} training games")
            w = fit_weights(x[tr], y[tr])
            pred[te] = np.column_stack([np.ones(int(te.sum())), x[te]]) @ w
            weights[f"{s}|{'all' if g is None else g}"] = [round(float(v), 4) for v in w] + [int(tr.sum())]
    return pred, weights
