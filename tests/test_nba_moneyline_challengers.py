"""Regression tests for the two NBA moneyline shadow challengers (quick 261129-mfu).

Challenger A (nba-elo-logit-v11) serves a logistic regression on the log-odds of a re-tuned Elo;
challenger B (nba-elo-topband-v5.1) is v5's own model with a top-band log-odds stretch. Neither is a
champion; both log Flat-only shadow rows. These tests pin the shared pieces that must stay in literal
sync between research, training rows and serving.
"""

from __future__ import annotations

import json
import math
import random
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import pytest

from model_prediction.features.base import GameRecord
from model_prediction.features.elo_ratings import (
    ELO_LOGIT_PROBABILITY_FEATURE,
    build_elo,
    elo_logit,
)
from model_prediction.models.learned_market import (
    TOP_BAND_LOGIT_STRETCH_METHOD,
    LearnedMarketArtifact,
    artifact_hash,
    top_band_logit_stretch,
)

REPO = Path(__file__).resolve().parents[1]
V5_PATH = REPO / "config" / "models" / "nba-elo-trend-lr-v5.json"


def _logit(p: float) -> float:
    q = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(q / (1 - q))


def _games(sport: str = "NBA", seed: int = 3) -> list[GameRecord]:
    """Two seasons separated by an offseason gap, so regression and K both matter."""
    rng = random.Random(seed)
    teams = [f"team-{i}" for i in range(8)]
    start = datetime(2024, 1, 2, 23, 0, tzinfo=UTC)
    rows: list[GameRecord] = []
    for index in range(160):
        if index == 80:
            start += timedelta(days=160)
        start += timedelta(hours=20)
        home, away = rng.sample(teams, 2)
        home_score = rng.randint(85, 130)
        away_score = home_score + rng.choice([-17, -9, -3, 2, 6, 14])
        rows.append(
            GameRecord(
                event_id=str(index),
                event_start_utc=start.isoformat().replace("+00:00", "Z"),
                league=sport,
                away_team=away,
                home_team=home,
                away_score=away_score,
                home_score=home_score,
            )
        )
    return rows


# ---------------------------------------------------------------- B: the transform


def test_stretch_is_identity_below_threshold_bit_for_bit() -> None:
    for p in (0.5, 0.55, 0.61, 0.699999, 0.31, 0.4, 0.300001):
        assert top_band_logit_stretch(p, 0.70, 1.8) == p


def test_stretch_is_continuous_at_threshold() -> None:
    below = top_band_logit_stretch(0.70 - 1e-9, 0.70, 2.5)
    above = top_band_logit_stretch(0.70 + 1e-9, 0.70, 2.5)
    assert abs(above - below) < 1e-7


def test_stretch_is_monotone_and_symmetric() -> None:
    grid = [i / 200 for i in range(1, 200)]
    values = [top_band_logit_stretch(p, 0.74, 1.6) for p in grid]
    assert all(b >= a for a, b in pairwise(values))
    for p in grid:
        assert top_band_logit_stretch(1 - p, 0.74, 1.6) == pytest.approx(
            1 - top_band_logit_stretch(p, 0.74, 1.6)
        )


def test_stretch_of_one_is_the_identity_and_above_one_moves_the_favourite_out() -> None:
    for p in (0.5, 0.72, 0.81, 0.93, 0.1):
        assert top_band_logit_stretch(p, 0.70, 1.0) == pytest.approx(p, abs=1e-12)
    assert top_band_logit_stretch(0.85, 0.70, 1.5) > 0.85
    assert top_band_logit_stretch(0.15, 0.70, 1.5) < 0.15
    assert top_band_logit_stretch(0.85, 0.70, 0.6) < 0.85


def test_stretch_rejects_bad_parameters() -> None:
    for threshold in (0.5, 0.4, 1.0, 1.2):
        with pytest.raises(ValueError):
            top_band_logit_stretch(0.8, threshold, 1.5)
    for stretch in (0.0, -1.0):
        with pytest.raises(ValueError):
            top_band_logit_stretch(0.8, 0.7, stretch)


# ---------------------------------------------------------------- B: the artifact branch


def _v5_payload() -> dict:
    return json.loads(V5_PATH.read_text(encoding="utf-8"))


def _with_calibration(calibration: dict | None) -> LearnedMarketArtifact:
    payload = _v5_payload()
    if calibration is not None:
        payload["market_models"]["moneyline"]["calibration"] = calibration
    payload["artifact_hash"] = artifact_hash(payload)
    return LearnedMarketArtifact(payload)


def test_artifact_applies_top_band_stretch_to_the_raw_logistic_probability() -> None:
    plain = _with_calibration(None)
    stretched = _with_calibration(
        {"method": TOP_BAND_LOGIT_STRETCH_METHOD, "threshold": 0.72, "stretch": 1.7}
    )
    for elo_p in (0.35, 0.5, 0.62, 0.8, 0.9, 0.97):
        features = {"elo_probability": elo_p, "trend_gap": 0.1, "defensive_trend_gap": -0.2}
        raw = plain.probability("moneyline", features)
        assert stretched.probability("moneyline", features) == top_band_logit_stretch(raw, 0.72, 1.7)


def test_artifact_without_calibration_is_unchanged_on_a_feature_grid() -> None:
    model = _v5_payload()["market_models"]["moneyline"]
    artifact = LearnedMarketArtifact.load(V5_PATH)
    for elo_p in [i / 20 for i in range(1, 20)]:
        for trend in (-1.0, 0.0, 2.0):
            for defence in (-0.5, 0.0, 0.7):
                features = {"elo_probability": elo_p, "trend_gap": trend, "defensive_trend_gap": defence}
                z = model["intercept"] + sum(
                    c * features[n]
                    for c, n in zip(model["coefficients"], model["feature_names"], strict=True)
                )
                expected = min(0.999999, max(0.000001, 1.0 / (1.0 + math.exp(-z))))
                assert artifact.probability("moneyline", features) == pytest.approx(expected, abs=1e-15)


def test_artifact_rejects_bad_top_band_parameters_and_unknown_methods() -> None:
    features = {"elo_probability": 0.8, "trend_gap": 0.0, "defensive_trend_gap": 0.0}
    for bad in (
        {"method": TOP_BAND_LOGIT_STRETCH_METHOD, "threshold": 0.5, "stretch": 1.2},
        {"method": TOP_BAND_LOGIT_STRETCH_METHOD, "threshold": 1.0, "stretch": 1.2},
        {"method": TOP_BAND_LOGIT_STRETCH_METHOD, "threshold": 0.7, "stretch": 0.0},
        {"method": "no_such_method"},
    ):
        with pytest.raises(ValueError):
            _with_calibration(bad).probability("moneyline", features)


def test_existing_temperature_and_identity_paths_are_unchanged() -> None:
    features = {"elo_probability": 0.8, "trend_gap": 0.3, "defensive_trend_gap": -0.1}
    plain = _with_calibration(None).probability("moneyline", features)
    assert _with_calibration({"method": "identity"}).probability("moneyline", features) == plain
    hot = _with_calibration({"method": "temperature", "temperature": 2.0}).probability("moneyline", features)
    assert hot == pytest.approx(1.0 / (1.0 + math.exp(-_logit(plain) / 2.0)), abs=1e-12)


# ---------------------------------------------------------------- A: Elo K and the log-odds feature


@pytest.mark.parametrize("sport", ["nba", "wnba", "generic-sport"])
def test_build_elo_k_none_is_bit_identical_to_the_default(sport: str) -> None:
    games = _games(sport.upper())
    default = build_elo(games, sport)
    explicit_none = build_elo(games, sport, k=None)
    assert default.ratings == explicit_none.ratings
    assert default.k == explicit_none.k


def test_build_elo_k_override_changes_ratings_and_default_k_matches() -> None:
    games = _games()
    default = build_elo(games, "nba")
    assert default.k == 20.0
    same = build_elo(games, "nba", k=20.0)
    assert same.ratings == default.ratings
    tuned = build_elo(games, "nba", k=12.0)
    assert tuned.k == 12.0
    assert tuned.ratings != default.ratings


def test_elo_logit_matches_the_research_logit_including_the_extremes() -> None:
    assert ELO_LOGIT_PROBABILITY_FEATURE == "elo_logit_probability"
    for p in (0.0, 1e-9, 1e-6, 0.01, 0.3, 0.5, 0.64, 0.99, 1 - 1e-6, 1.0):
        assert elo_logit(p) == _logit(p)
