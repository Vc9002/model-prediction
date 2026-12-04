"""Pure functions of the NBA postseason and availability study (pin: ``outputs/nba/playoffs_261204/PIN.md``)."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, ndtr

CUTOFF = "2026-07-01"
LINE_SIGMA = 12.475780760081138  # NBA-2's frozen line-to-winner width
DRAWS = 4000
SEED = 261204
EPS = 1e-6
POSTSEASON_TYPES = ("post-season", "play-in-season")


def clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def logit(p: np.ndarray) -> np.ndarray:
    q = clip(p)
    return np.log(q / (1 - q))


def log_loss_each(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    q = clip(p)
    return -(y * np.log(q) + (1 - y) * np.log(1 - q))


def line_probability(mean: np.ndarray, width: np.ndarray | float = 1.0) -> np.ndarray:
    """Home-win probability from an expected home margin; ``width`` multiplies the frozen sigma."""
    return clip(ndtr(np.asarray(mean, dtype=float) / (LINE_SIGMA * np.asarray(width, dtype=float))))


def fit_slope(p: np.ndarray, y: np.ndarray) -> float:
    """Likelihood slope ``b`` of ``expit(b logit p)``; no intercept, so 50% stays 50%."""
    z = logit(p)
    result = minimize_scalar(
        lambda b: float(log_loss_each(expit(b * z), y).mean()), bounds=(0.1, 4.0), method="bounded"
    )
    return float(result.x)


def apply_slope(p: np.ndarray, slope: float) -> np.ndarray:
    return clip(expit(slope * logit(p)))


def calibration_slope(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(slope, intercept) of an unpenalised logistic regression of the outcome on logit(p)."""
    z = logit(p)
    result = minimize(
        lambda t: float(log_loss_each(expit(t[0] * z + t[1]), y).mean()), np.array([1.0, 0.0]), method="BFGS"
    )
    return float(result.x[0]), float(result.x[1])


def width_ratio(residual: np.ndarray, season: np.ndarray, post: np.ndarray, before: int) -> float:
    """Postseason RMS of (margin minus line) over the same season's regular RMS, pooled over every
    season earlier than ``before``."""
    scaled: list[np.ndarray] = []
    for past in sorted({int(s) for s in season if s < before}):
        own = season == past
        regular, playoff = own & ~post, own & post
        if regular.sum() == 0 or playoff.sum() == 0:
            continue
        scaled.append(residual[playoff] / np.sqrt(np.mean(residual[regular] ** 2)))
    if not scaled:
        raise ValueError(f"no postseason before {before}")
    return float(np.sqrt(np.mean(np.concatenate(scaled) ** 2)))


# --------------------------------------------------------------------------- resampling
def _blocks(clusters: Sequence[str]) -> tuple[np.ndarray, int]:
    unique, inverse = np.unique(np.asarray(clusters), return_inverse=True)
    return inverse, len(unique)


def resampled(
    clusters: Sequence[str], columns: Sequence[np.ndarray], draws: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Per column, the mean in each draw when whole clusters are resampled (same draws for all)."""
    block, n = _blocks(clusters)
    counts = np.bincount(block, minlength=n).astype(float)
    picks = rng.integers(0, n, size=(draws, n))
    weights = np.stack([np.bincount(row, minlength=n) for row in picks]).astype(float)
    denominator = weights @ counts
    return [(weights @ np.bincount(block, weights=c, minlength=n)) / denominator for c in columns]


def interval(samples: np.ndarray, alpha: float = 0.05) -> list[float]:
    return [float(v) for v in np.quantile(samples, [alpha / 2, 1 - alpha / 2])]


def paired(
    candidate: np.ndarray,
    reference: np.ndarray,
    y: np.ndarray,
    clusters: Sequence[str],
    alphas: Sequence[float] = (0.05,),
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Candidate minus reference for Brier, log loss and winner-correct; negative Brier is better."""
    pc, pr, ya = clip(candidate), clip(reference), np.asarray(y, dtype=float)
    columns = {
        "brier": (pc - ya) ** 2 - (pr - ya) ** 2,
        "log_loss": log_loss_each(pc, ya) - log_loss_each(pr, ya),
        "winner": ((pc >= 0.5) == (ya == 1)).astype(float) - ((pr >= 0.5) == (ya == 1)).astype(float),
    }
    samples = resampled(clusters, list(columns.values()), draws, np.random.default_rng(seed))
    out: dict[str, Any] = {"n": len(ya), "clusters": len(set(clusters))}
    for (name, values), drawn in zip(columns.items(), samples, strict=True):
        out[name] = {"delta": float(values.mean())}
        for alpha in alphas:
            out[name][f"ci{100 * (1 - alpha):.2f}"] = interval(drawn, alpha)
    return out


def game_columns(p: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    q, ya = clip(p), np.asarray(y, dtype=float)
    return {
        "winner": ((q >= 0.5) == (ya == 1)).astype(float),
        "brier": (q - ya) ** 2,
        "log_loss": log_loss_each(q, ya),
        "mean_favourite": np.maximum(q, 1 - q),
        "excess_brier": (q - ya) ** 2 - q * (1 - q),
        "home_bias": ya - q,
    }


def group_difference(
    first: Mapping[str, np.ndarray],
    first_dates: Sequence[str],
    second: Mapping[str, np.ndarray],
    second_dates: Sequence[str],
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Mean of ``second`` minus mean of ``first`` per column, each group's dates resampled on its own."""
    rng = np.random.default_rng(seed)
    a = resampled(first_dates, list(first.values()), draws, rng)
    b = resampled(second_dates, [second[k] for k in first], draws, rng)
    return {
        name: {
            "delta": float(second[name].mean() - first[name].mean()),
            "ci95": interval(db - da),
        }
        for name, da, db in zip(first, a, b, strict=True)
    }


def rms_ratio(
    first: np.ndarray,
    first_dates: Sequence[str],
    second: np.ndarray,
    second_dates: Sequence[str],
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict[str, Any]:
    """RMS of ``second`` over RMS of ``first``, each group's dates resampled on its own."""
    rng = np.random.default_rng(seed)
    (a,) = resampled(first_dates, [first**2], draws, rng)
    (b,) = resampled(second_dates, [second**2], draws, rng)
    return {
        "ratio": float(np.sqrt(np.mean(second**2) / np.mean(first**2))),
        "ci95": interval(np.sqrt(b / a)),
    }


def supported(development: Mapping[str, Any], checks: Sequence[Mapping[str, Any]], alpha_key: str) -> bool:
    """The pinned rule: both development intervals below zero and both point differences below zero
    on every check window."""
    metrics = ("brier", "log_loss")
    if not all(development[m][alpha_key][1] < 0 for m in metrics):
        return False
    return all(check[m]["delta"] < 0 for check in checks for m in metrics)


# --------------------------------------------------------------------------- injury index
def injury_index(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The aggregation of ``scripts/nba_v10/player_build_data.py injuries`` over already-filtered
    parsed report rows (that command reads every month, later seasons included, so it is not run)."""
    reports: dict[str, dict[str, set[tuple[str, str]]]] = defaultdict(lambda: defaultdict(set))
    content: dict[tuple[str, str, str], list[list[str]] | None] = {}
    names: dict[str, str] = {}
    for r in rows:
        if not r.get("team_tricode") or not r.get("away_tricode"):
            continue
        day, observed = r["game_date"], r["observed_at_utc"]
        names[r["team_tricode"]] = r["team"]
        reports[day][observed].add((r["away_tricode"], r["home_tricode"]))
        key = (day, observed, r["team"])
        if key not in content:
            content[key] = []
        players = content[key]
        if r["status"] == "NOT YET SUBMITTED":
            content[key] = None
        elif players is not None:
            players.append([r["player_name"], r["status"]])
    teams: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    for (day, observed, team), players in sorted(content.items()):
        entry = None if players is None else sorted(players)
        history = teams[day][team]
        if history and history[-1][1] == entry:
            continue
        history.append([observed, entry])
    return [
        {
            "game_date": day,
            "reports": [
                [observed, sorted(f"{names.get(a, a)}@{names.get(h, h)}" for a, h in matchups)]
                for observed, matchups in sorted(reports[day].items())
            ],
            "teams": {team: history for team, history in teams[day].items()},
        }
        for day in sorted(reports)
    ]


def read_jsonl(path: Any, keep: Any = None) -> list[dict[str, Any]]:
    """Rows of a (possibly gzipped) JSONL file that pass ``keep``; rejected rows are discarded."""
    opener = gzip.open if str(path).endswith(".gz") else open
    out = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if keep is None or keep(row):
                out.append(row)
    return out
