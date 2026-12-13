"""The tournament's fallback when no method passes the slope check (ncaab-spread-v7, 2026-12-03)."""

from __future__ import annotations

import numpy as np
import pytest

from model_prediction import calibration
from model_prediction.calibration import run_calibration_tournament
from model_prediction.calibration_pipeline import evaluate_calibration_for_group


def _uninformative(n: int = 600) -> tuple[list[float], list[int]]:
    """Overstated probabilities with no relation to results: every method fails the slope check."""
    rng = np.random.default_rng(3)
    probabilities = rng.uniform(0.50, 0.85, n)
    outcomes = (rng.random(n) < 0.47).astype(int)
    return probabilities.tolist(), outcomes.tolist()


def test_fallback_stays_identity_unless_asked():
    probabilities, outcomes = _uninformative()
    default = run_calibration_tournament(probabilities, outcomes, "m")
    assert default["champion_method"] == "identity"
    asked = run_calibration_tournament(probabilities, outcomes, "m", best_oof_when_none_valid=True)
    scorecard = asked["scorecard"]
    assert asked["champion_method"] != "identity"
    assert asked["champion_method"] == min(scorecard, key=lambda m: scorecard[m]["oof_log_loss"])
    assert asked["champion_calibrator"].transform(0.80) < 0.65


def test_fallback_never_picks_a_method_whose_slope_is_undefined(monkeypatch):
    probabilities, outcomes = _uninformative()
    real = calibration.calibration_metrics

    def only_identity_has_a_slope(preds, ys, *args, **kwargs):
        metrics = real(preds, ys, *args, **kwargs)
        if list(preds) == probabilities:
            return metrics
        return {**metrics, "calibration_slope": None, "expected_calibration_error": 0.2}

    monkeypatch.setattr(calibration, "calibration_metrics", only_identity_has_a_slope)
    result = run_calibration_tournament(probabilities, outcomes, "m", best_oof_when_none_valid=True)
    assert result["champion_method"] == "identity"


@pytest.mark.parametrize(
    ("sport", "market", "model", "shrinks"),
    [
        ("ncaab", "spread", "ncaab-spread-v7", True),
        ("NCAAB", "spread", "ncaab-spread-v7", True),
        ("ncaab", "total", "ncaab-total-v6", False),
        ("ncaab", "moneyline", "ncaab-spread-v7", False),
        ("ncaab", "spread", "ncaab-spread-v6", False),
        ("nba", "total", "nba-anchor-v10", False),
    ],
)
def test_only_the_approved_group_takes_the_new_fallback(sport, market, model, shrinks):
    probabilities, outcomes = _uninformative()
    record = evaluate_calibration_for_group(sport, market, model, "flat", probabilities, outcomes)
    assert record is not None
    assert (record.champion_calibrator_method != "identity") is shrinks


def test_default_mode_never_crowns_candidate_worse_than_identity_oof_log_loss(monkeypatch):
    probabilities, outcomes = _uninformative(n=120)
    real = calibration.calibration_metrics

    def identity_fails_intercept_beta_worse(preds, ys, *args, **kwargs):
        metrics = real(preds, ys, *args, **kwargs)
        if list(preds) == probabilities:
            return {
                **metrics,
                "calibration_slope": 0.96,
                "calibration_intercept": -0.55,
                "expected_calibration_error": 0.09,
                "log_loss": 0.56,
            }
        return {
            **metrics,
            "calibration_slope": 0.72,
            "calibration_intercept": -0.07,
            "expected_calibration_error": 0.12,
            "log_loss": 0.57,
        }

    monkeypatch.setattr(calibration, "calibration_metrics", identity_fails_intercept_beta_worse)
    result = run_calibration_tournament(probabilities, outcomes, "m")
    assert result["champion_method"] == "identity"
