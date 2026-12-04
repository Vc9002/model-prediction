"""NCAAB-6: raw ncaab-moneyline-v7m home probability against a map fitted on earlier seasons, all D1 games."""

from __future__ import annotations

from typing import Any

import lm_stats as st
import numpy as np
from lm_data import assert_unsealed
from scipy.special import stdtr

# Order is the tie-break order (fewest free parameters first).
MAPS = ("raw", "slope", "slope_home", "platt", "isotonic")
SELECT_SEASONS = (2023, 2024, 2025)
FINAL_SEASON = 2026
DEV_FIRST = 2023
TIE_BAND = 0.0001  # log loss
ISO_CLIP = (0.001, 0.999)
GAMES_BUCKETS = ((0, 1), (1, 3), (3, 8), (8, 1000))
FAVOURITE_EDGES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
# Reference arm added by PIN amendment 1: not a selectable map, so it never enters ``MAPS``.
SYMMETRIC = "symmetric"


def arrays(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        k: np.array([r[k] for r in rows]) for k in ("day", "season", "neutral", "games_played_min", "p", "y")
    }


def symmetric_probability(mu: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """P(margin > 0.5) / (P(margin > 0.5) + P(margin < -0.5)) under t(8): the impossible tie is split
    between both sides. The raw rule is the numerator alone, so the away side gets all of the tie mass."""
    mu, scale = np.asarray(mu, float), np.asarray(scale, float)
    home = 1.0 - stdtr(8.0, (0.5 - mu) / scale)
    away = stdtr(8.0, (-0.5 - mu) / scale)
    return np.clip(home / (home + away), 0.0001, 0.9999)


def _symmetric_arm(rows: list[dict[str, Any]]) -> np.ndarray:
    return symmetric_probability([r["mu"] for r in rows], [r["scale"] for r in rows])


def _design(name: str, p: np.ndarray, neutral: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = st.logit(p)
    home = 1.0 - neutral.astype(float)
    if name == "slope":
        return x[:, None], np.array([1.0])
    if name == "slope_home":
        return np.column_stack([home, x]), np.array([0.0, 1.0])
    if name == "platt":
        return np.column_stack([np.ones(len(p)), x]), np.array([0.0, 1.0])
    raise ValueError(f"unknown map {name!r}")


def fit_map(name: str, p: np.ndarray, y: np.ndarray, neutral: np.ndarray) -> Any:
    if name == "raw":
        return None
    if name == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
    design, start = _design(name, p, neutral)
    return st.fit_logistic(design, y.astype(float), start)


def apply_map(name: str, fitted: Any, p: np.ndarray, neutral: np.ndarray) -> np.ndarray:
    if name == "raw":
        return p.copy()
    if name == "isotonic":
        return np.clip(fitted.predict(p), *ISO_CLIP)
    design, _ = _design(name, p, neutral)
    return st.expit(design @ fitted)


def walk_forward(
    a: dict[str, np.ndarray], name: str, seasons: tuple[int, ...], *, first_fit_season: int = 0
) -> tuple[np.ndarray, dict[str, Any]]:
    """Mapped probabilities for ``seasons`` (NaN elsewhere); each season's map sees earlier seasons only."""
    out = np.full(len(a["p"]), np.nan)
    fits: dict[str, Any] = {}
    for season in seasons:
        train = (a["season"] < season) & (a["season"] >= first_fit_season)
        test = a["season"] == season
        if not train.any():
            raise ValueError(f"no earlier season to fit {name} for {season}")
        fitted = fit_map(name, a["p"][train], a["y"][train], a["neutral"][train])
        out[test] = apply_map(name, fitted, a["p"][test], a["neutral"][test])
        fits[str(season)] = {
            "train_rows": int(train.sum()),
            "train_seasons": sorted({int(s) for s in a["season"][train]}),
            "params": None if name in ("raw", "isotonic") else [float(v) for v in fitted],
        }
    return out, fits


def metrics(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    out = st.probability_metrics(p, y)
    favourite = np.maximum(p, 1.0 - p)
    won = np.where(p >= 0.5, y, 1.0 - y)
    out["winner_correct"] = float(won.mean())
    out["favourite_reliability"] = st.reliability(favourite, won, FAVOURITE_EDGES)
    return out


def score_window(
    a: dict[str, np.ndarray], probs: dict[str, np.ndarray], window: np.ndarray
) -> dict[str, Any]:
    """Metrics per arm; paired differences of every arm against raw and against the symmetric reference."""
    for day, season in zip(a["day"][window], a["season"][window], strict=True):
        assert_unsealed(str(day), int(season))
    y = a["y"][window].astype(float)
    days = a["day"][window]
    out: dict[str, Any] = {"arms": {}, "pairs": {}}
    for name, p in probs.items():
        out["arms"][name] = metrics(p[window], y)
    for ref in ("raw", SYMMETRIC):
        if ref not in probs:
            continue
        q = probs[ref][window]
        for name, full in probs.items():
            if name == ref or (ref == SYMMETRIC and name == "raw"):
                continue
            p = full[window]
            out["pairs"][f"{name} - {ref}"] = {
                "log_loss": st.paired_mean(days, st.log_loss_rows(p, y), st.log_loss_rows(q, y)),
                "brier": st.paired_mean(days, (p - y) ** 2, (q - y) ** 2),
            }
    return out


def choose_map(loss: dict[str, float]) -> str:
    best = min(loss[name] for name in MAPS)
    return next(name for name in MAPS if loss[name] <= best + TIE_BAND)


def select(rows: list[dict[str, Any]]) -> dict[str, Any]:
    a = arrays(rows)
    if a["season"].max() > max(SELECT_SEASONS):
        raise ValueError("selection rows must stop at season 2025")
    probs, fits = {}, {}
    for name in MAPS:
        probs[name], fits[name] = walk_forward(a, name, SELECT_SEASONS)
    probs[SYMMETRIC] = _symmetric_arm(rows)
    pooled = score_window(a, probs, np.isin(a["season"], SELECT_SEASONS))
    losses = {n: pooled["arms"][n]["log_loss"] for n in MAPS}
    selected = choose_map(losses)
    candidate = (
        selected if selected != "raw" else min((n for n in MAPS if n != "raw"), key=losses.__getitem__)
    )
    return {
        "selected": selected,
        "read_map": candidate,
        "selection_window": pooled,
        "per_season": {str(s): score_window(a, probs, a["season"] == s) for s in SELECT_SEASONS},
        "fits": fits,
    }


def final(rows: list[dict[str, Any]], read_map: str) -> dict[str, Any]:
    a = arrays(rows)
    season = (FINAL_SEASON,)
    probs = {name: walk_forward(a, name, season)[0] for name in ("raw", read_map)}
    dev_name = f"{read_map}_fit_2023_on"
    probs[dev_name] = walk_forward(a, read_map, season, first_fit_season=DEV_FIRST)[0]
    probs[SYMMETRIC] = _symmetric_arm(rows)
    full = a["season"] == FINAL_SEASON
    out: dict[str, Any] = {
        "read_map": read_map,
        "season_2025_26": score_window(a, probs, full),
        "fit": walk_forward(a, read_map, season)[1],
        "fit_2023_on": walk_forward(a, read_map, season, first_fit_season=DEV_FIRST)[1],
    }
    games = a["games_played_min"]
    out["by_games_played"] = {
        f"{lo}-{hi - 1}": score_window(a, probs, full & (games >= lo) & (games < hi))
        for lo, hi in GAMES_BUCKETS
    }
    out["by_venue"] = {
        label: score_window(a, probs, full & (a["neutral"] == flag))
        for label, flag in (("home_site", False), ("neutral_site", True))
    }
    return out
