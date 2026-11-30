"""Shared paths, metrics and resampling for the NBA moneyline accuracy study (research only).

Nothing here writes to config, ledgers or serving state. Accuracy is judged on the model's own
home-win probability over every settled game in a window: winner-correct rate, Brier, log loss
and reliability. No market price enters any metric.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path("E:/model-prediction-runtime/research/nba_moneyline_accuracy")
SWINGS = Path("E:/model-prediction-runtime/research/nba_shooting_swings")
ARTIFACT = REPO / "config/models/nba-elo-trend-lr-v5.json"

# v5's own recorded boundaries (docs/NBA_LR_V5_REFIT_2026-11-12.md): coefficients fit through
# TRAIN_END, threshold chosen through VALIDATION_END, locked holdout after. Reusing them keeps
# every candidate on exactly the information v5 had.
TRAIN_END = "2025-06-22"
VALIDATION_END = "2026-02-22"

EPS = 1e-6
BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 261129


def logit(p: float) -> float:
    q = min(max(p, EPS), 1 - EPS)
    return math.log(q / (1 - q))


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def v5_probability(row: dict[str, Any], artifact: dict[str, Any] | None = None) -> float:
    model = (artifact or json.loads(ARTIFACT.read_text(encoding="utf-8")))["market_models"]["moneyline"]
    z = float(model["intercept"]) + sum(
        float(c) * float(row[name])
        for c, name in zip(model["coefficients"], model["feature_names"], strict=True)
    )
    return sigmoid(z)


def window_of(date: str) -> str:
    if date <= TRAIN_END:
        return "train"
    if date <= VALIDATION_END:
        return "validation"
    return "holdout"


def nba_season(date: str) -> str:
    """Season label by start year: games from July onward belong to the season starting that year."""
    year, month = int(date[:4]), int(date[5:7])
    start = year if month >= 7 else year - 1
    return f"{start}-{str(start + 1)[2:]}"


def metrics(p: Sequence[float], y: Sequence[int]) -> dict[str, float]:
    pa = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    ya = np.asarray(y, dtype=float)
    if len(ya) == 0:
        return {"n": 0}
    return {
        "n": len(ya),
        "home_win_rate": float(ya.mean()),
        "mean_p": float(pa.mean()),
        "winner_correct": float(((pa >= 0.5) == (ya == 1)).mean()),
        "brier": float(((pa - ya) ** 2).mean()),
        "log_loss": float(-(ya * np.log(pa) + (1 - ya) * np.log(1 - pa)).mean()),
    }


def calibration_line(p: Sequence[float], y: Sequence[int]) -> dict[str, float]:
    """Logistic slope and intercept of the outcome on logit(p). Slope > 1 means under-confident."""
    from sklearn.linear_model import LogisticRegression

    x = np.array([[logit(v)] for v in p])
    ya = np.asarray(y)
    if len(set(ya.tolist())) < 2:
        return {"slope": float("nan"), "intercept": float("nan")}
    fit = LogisticRegression(C=1e6, max_iter=1000).fit(x, ya)
    return {"slope": float(fit.coef_[0][0]), "intercept": float(fit.intercept_[0])}


def reliability(p: Sequence[float], y: Sequence[int], buckets: int = 10) -> list[dict[str, float]]:
    """Fixed-width buckets on the home-win probability."""
    groups: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for prob, outcome in zip(p, y, strict=True):
        groups[min(buckets - 1, int(prob * buckets))].append((prob, outcome))
    table = []
    for index in range(buckets):
        members = groups.get(index, [])
        row: dict[str, float] = {"lower": index / buckets, "upper": (index + 1) / buckets, "n": len(members)}
        if members:
            row["mean_p"] = float(np.mean([m[0] for m in members]))
            row["home_win_rate"] = float(np.mean([m[1] for m in members]))
            row["gap"] = row["home_win_rate"] - row["mean_p"]
        table.append(row)
    return table


def favorite_reliability(p: Sequence[float], y: Sequence[int], buckets: int = 5) -> list[dict[str, float]]:
    """Reliability on the model's favoured side (probability folded to >= 50%), 10-point bands."""
    folded = [
        (max(prob, 1 - prob), int((prob >= 0.5) == (outcome == 1)))
        for prob, outcome in zip(p, y, strict=True)
    ]
    table = []
    for index in range(buckets):
        lower = 0.5 + index * 0.1
        upper = lower + 0.1
        members = [m for m in folded if lower <= m[0] < upper or (index == buckets - 1 and m[0] >= upper)]
        row: dict[str, float] = {"lower": lower, "upper": upper, "n": len(members)}
        if members:
            row["mean_p"] = float(np.mean([m[0] for m in members]))
            row["hit_rate"] = float(np.mean([m[1] for m in members]))
            row["gap"] = row["hit_rate"] - row["mean_p"]
        table.append(row)
    return table


def ece(p: Sequence[float], y: Sequence[int], buckets: int = 10) -> float:
    total = len(y)
    return float(sum(row["n"] / total * abs(row["gap"]) for row in reliability(p, y, buckets) if row["n"]))


def paired_block_bootstrap(
    dates: Sequence[str],
    y: Sequence[int],
    candidate: Sequence[float],
    reference: Sequence[float],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    alphas: Sequence[float] = (0.05,),
) -> dict[str, Any]:
    """Candidate minus reference for Brier, log loss and winner-correct, resampling whole game dates.

    Games on one date share a slate and news, so dates (not games) are the resampling unit.
    """
    ya = np.asarray(y, dtype=float)
    pc = np.clip(np.asarray(candidate, dtype=float), EPS, 1 - EPS)
    pr = np.clip(np.asarray(reference, dtype=float), EPS, 1 - EPS)
    per_game = {
        "brier": (pc - ya) ** 2 - (pr - ya) ** 2,
        "log_loss": -(ya * np.log(pc) + (1 - ya) * np.log(1 - pc))
        + (ya * np.log(pr) + (1 - ya) * np.log(1 - pr)),
        "winner_correct": ((pc >= 0.5) == (ya == 1)).astype(float) - ((pr >= 0.5) == (ya == 1)).astype(float),
    }
    unique = sorted(set(dates))
    index_of = {d: i for i, d in enumerate(unique)}
    block = np.array([index_of[d] for d in dates])
    counts = np.bincount(block, minlength=len(unique)).astype(float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(unique), size=(draws, len(unique)))
    weights = np.zeros((draws, len(unique)))
    for draw in range(draws):
        weights[draw] = np.bincount(picks[draw], minlength=len(unique))
    denominators = weights @ counts
    out: dict[str, Any] = {"n": len(ya), "dates": len(unique)}
    for name, values in per_game.items():
        sums = np.bincount(block, weights=values, minlength=len(unique))
        samples = (weights @ sums) / denominators
        entry: dict[str, Any] = {"delta": float(values.mean()), "se": float(samples.std(ddof=1))}
        for alpha in alphas:
            lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
            entry[f"ci{round((1 - alpha) * 1000) / 10:g}"] = [float(lo), float(hi)]
        out[name] = entry
    return out
