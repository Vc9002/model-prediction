"""Pure logic for the NBA anchor-line moneyline study (roadmap NBA-2). Research only.

P(home wins) is read off the anchor point-spread line. The anchor construction (a devigged
spread price turned into a home-margin mean) and the point-in-time capture selection are the
served ``nba-anchor-v10`` code; this module only adds the margin-to-win conversion, its fits and
the pinned choice rule. No file is read here and this module imports no sibling script, so a test
can load it under any name.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm

from model_prediction.domain import parse_utc
from model_prediction.models.nba_anchor_v10 import AnchorQuote, CapturedAnchorSource
from model_prediction.nba_v10_forward import anchor_mean

# Sealed tests: the injury-side cohort starts at tips from 2026-12-04T00:00Z (19:00 ET on 12-03),
# so the cut is on the tip itself, which is stricter than "no game dated after 12-03 ET".
CUTOFF_TIP_UTC = datetime(2026, 12, 4, tzinfo=UTC)
LAST_ET_DATE = "2026-12-03"

EPS = 1e-6
LEAD_MINUTES = (1440, 720, 360, 180, 60, 10, 0)
DECISION_LEAD = 60
PHASES = ("early", "mid", "late", "playoffs")
MIN_PHASE_FIT_GAMES = 100

FORMS = ("normal", "normal_shift", "logistic", "phase_sigma")
MEANS = ("anchor", "raw")
BASELINE = "anchor/normal"
CANDIDATES = tuple(f"{mean}/{form}" for mean in MEANS for form in FORMS)
# A richer variant replaces the one-parameter baseline only if it clears both of these on validation.
MIN_LOG_LOSS_GAIN = 0.001


def in_scope(date_et: str, tip: datetime) -> bool:
    return date_et <= LAST_ET_DATE and tip < CUTOFF_TIP_UTC


def phase_of(date_et: str, season_type: str) -> str:
    if season_type in ("post-season", "play-in-season"):
        return "playoffs"
    month = int(date_et[5:7])
    if month >= 10:
        return "early"
    if month <= 2:
        return "mid"
    return "late"  # March onward, including the 2020 restart and the 2021 spring schedule


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def movement_quotes(
    event_id: str, movements: Sequence[Mapping[str, Any]], anchor_sigma: float
) -> tuple[list[AnchorQuote], dict[str, float], dict[str, int]]:
    """teamrankings spread history as anchor quotes, fail closed per entry.

    ``line`` is away-signed in the archive (away gets +line), which is the anchor's home-margin
    line: positive means the home side is favoured by that much. Only the corrected
    ``line_date_utc`` is a time; an entry without one is never used. Returns (quotes whose line is
    the anchor mean, {observed_at: raw quoted line}, reject counts).
    """
    quotes: list[AnchorQuote] = []
    raw: dict[str, float] = {}
    rejected = {"no_stamp": 0, "no_line": 0, "no_price_pair": 0}
    for item in movements:
        stamp = item.get("line_date_utc")
        if not stamp:
            rejected["no_stamp"] += 1
            continue
        line = _finite(item.get("line"))
        if line is None or abs(line) > 40.0:
            rejected["no_line"] += 1
            continue
        home, away = _finite(item.get("home_implied")), _finite(item.get("away_implied"))
        if home is None or away is None or not 0.0 < home < 1.0 or not 0.0 < away < 1.0:
            rejected["no_price_pair"] += 1
            continue
        mean = anchor_mean(line, away / (home + away), anchor_sigma)
        quotes.append(AnchorQuote(event_id, "spread", mean, "teamrankings_movement", stamp, False))
        raw[stamp] = line
    return quotes, raw, rejected


def line_at(
    quotes: Sequence[AnchorQuote],
    event_id: str,
    tip: datetime,
    lead_minutes: int,
    max_age: timedelta | None = None,
) -> AnchorQuote | None:
    """The latest quote observed at or before ``tip - lead``; at lead 0 strictly before the tip."""
    decision = tip - timedelta(minutes=lead_minutes)
    if lead_minutes == 0:
        decision = tip - timedelta(seconds=1)
    source = CapturedAnchorSource({(event_id, "spread"): list(quotes)}, max_age=max_age)
    quote = source.anchor(event_id, "spread", decision)
    if quote is not None and parse_utc(quote.observed_at_utc or "") > decision:
        raise AssertionError(f"{event_id}: quote after decision time")
    return quote


# --------------------------------------------------------------------------- margin to win
def clip(p: np.ndarray) -> np.ndarray:
    return np.clip(p, EPS, 1.0 - EPS)


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    q = clip(p)
    return float(-(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)).mean())


def logit_array(p: np.ndarray) -> np.ndarray:
    q = clip(np.asarray(p, dtype=float))
    return np.log(q / (1.0 - q))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def normal_probability(mean: np.ndarray, sigma: float, shift: float = 0.0) -> np.ndarray:
    return clip(norm.cdf((np.asarray(mean, dtype=float) + shift) / sigma))


def fit_sigma(mean: np.ndarray, y: np.ndarray) -> float:
    result = minimize_scalar(
        lambda s: log_loss(normal_probability(mean, s), y), bounds=(5.0, 40.0), method="bounded"
    )
    return float(result.x)


def fit_logistic(features: np.ndarray, y: np.ndarray) -> list[float]:
    """Unpenalised logistic regression, intercept first."""
    design = np.column_stack([np.ones(len(y)), features])
    result = minimize(
        lambda w: log_loss(_sigmoid(design @ w), y),
        np.zeros(design.shape[1]),
        jac=lambda w: design.T @ (_sigmoid(design @ w) - y) / len(y),
        method="BFGS",
        options={"gtol": 1e-9},
    )
    return [float(v) for v in result.x]


def logistic_probability(features: np.ndarray, weights: Sequence[float]) -> np.ndarray:
    design = np.column_stack([np.ones(len(features)), features])
    return clip(_sigmoid(design @ np.asarray(weights)))


def fit_form(form: str, mean: np.ndarray, y: np.ndarray, phases: Sequence[str]) -> dict[str, Any]:
    if len(y) == 0:
        raise ValueError("cannot fit on an empty training set")
    if form == "normal":
        return {"form": form, "sigma": fit_sigma(mean, y)}
    if form == "normal_shift":
        result = minimize(
            lambda w: log_loss(normal_probability(mean, w[0], w[1]), y),
            np.array([fit_sigma(mean, y), 0.0]),
            method="Nelder-Mead",
            bounds=[(5.0, 40.0), (-10.0, 10.0)],
            options={"xatol": 1e-7, "fatol": 1e-12, "maxiter": 2000},
        )
        return {"form": form, "sigma": float(result.x[0]), "shift": float(result.x[1])}
    if form == "logistic":
        return {"form": form, "weights": fit_logistic(np.asarray(mean).reshape(-1, 1), y)}
    if form == "phase_sigma":
        labels = np.asarray(phases)
        overall = fit_sigma(mean, y)
        sigmas = {}
        for phase in PHASES:
            mask = labels == phase
            sigmas[phase] = fit_sigma(mean[mask], y[mask]) if mask.sum() >= MIN_PHASE_FIT_GAMES else overall
        return {"form": form, "sigma": overall, "phase_sigmas": sigmas}
    raise ValueError(f"unknown form {form!r}")


def apply_form(params: Mapping[str, Any], mean: np.ndarray, phases: Sequence[str]) -> np.ndarray:
    form = params["form"]
    if form == "normal":
        return normal_probability(mean, params["sigma"])
    if form == "normal_shift":
        return normal_probability(mean, params["sigma"], params["shift"])
    if form == "logistic":
        return logistic_probability(np.asarray(mean).reshape(-1, 1), params["weights"])
    if form == "phase_sigma":
        sigmas = np.array([params["phase_sigmas"][p] for p in phases])
        return clip(norm.cdf(np.asarray(mean, dtype=float) / sigmas))
    raise ValueError(f"unknown form {form!r}")


def combo_features(p_line: np.ndarray, p_v5: np.ndarray) -> np.ndarray:
    return np.column_stack([logit_array(p_line), logit_array(p_v5)])


def choose_candidate(results: Mapping[str, Mapping[str, float]]) -> str:
    """The pinned rule: keep the one-parameter anchor baseline unless a richer variant lowers
    validation log loss by at least ``MIN_LOG_LOSS_GAIN`` with a paired 95% interval below zero.
    ``results[name]`` carries ``delta`` (variant minus baseline log loss) and ``upper`` (95%)."""
    passing = [
        (entry["delta"], name)
        for name, entry in results.items()
        if name != BASELINE and entry["delta"] <= -MIN_LOG_LOSS_GAIN and entry["upper"] < 0.0
    ]
    return min(passing)[1] if passing else BASELINE
