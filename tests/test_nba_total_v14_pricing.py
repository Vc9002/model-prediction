"""nba-total-v14 decision rule and classifier guards."""

from __future__ import annotations

import math
from statistics import NormalDist

import pytest

from model_prediction.models.nba_total_v14 import price_v14_total_decision, score_v14_cls_over

SIGMA = 18.27


def _decide(**overrides):
    args = {
        "contract_line": 220.5,
        "anchor_line": 222.0,
        "anchor_source": "espn_consensus_devig",
        "sigma": SIGMA,
        "logit_weight": 0.2,
        "live_override_drift": 0.02,
        "fallback_override_drift": 1e-6,
        "p_cls_over": 0.5,
        "pm_drift": 0.0,
        "model_mean": 222.0,
    }
    args.update(overrides)
    return price_v14_total_decision(**args)


def test_blend_is_80_percent_anchor_and_20_percent_classifier():
    out = _decide(p_cls_over=0.40)
    p_anchor_over = 1.0 - NormalDist().cdf((220.5 - 222.0) / SIGMA)
    assert out["side"] == "over"
    assert math.isclose(out["p_over"], 0.8 * p_anchor_over + 0.2 * 0.40)
    assert math.isclose(out["probability"], out["p_over"])
    assert out["pm_drift_triggered"] is False


def test_live_consensus_needs_a_two_percent_drift_to_override():
    below = _decide(pm_drift=-0.0199)
    assert below["pm_drift_triggered"] is False and below["side"] == "over"
    at = _decide(pm_drift=-0.02)
    assert at["pm_drift_triggered"] is True and at["side"] == "under"
    assert math.isclose(at["probability"], 1.0 - (0.5 - 0.02))


def test_polymarket_mid_anchor_follows_any_nonzero_drift_and_the_probability_is_clamped():
    out = _decide(anchor_source="polymarket_mid", pm_drift=0.0001)
    assert out["pm_drift_triggered"] is True and out["side"] == "over"
    huge = _decide(anchor_source="polymarket_mid", pm_drift=-0.9)
    assert huge["side"] == "under" and math.isclose(huge["p_over"], 0.01)


def test_an_exact_coin_flip_goes_to_the_model_mean_side():
    flat = _decide(contract_line=222.0, anchor_line=222.0, p_cls_over=0.5, model_mean=221.0)
    assert flat["side"] == "under"
    flat = _decide(contract_line=222.0, anchor_line=222.0, p_cls_over=0.5, model_mean=223.0)
    assert flat["side"] == "over"


def _engine_art(coef: float = 0.1):
    return {
        "classifier": {
            "feature_names": ["a", "b"],
            "scaler_mean": [0.0, 0.0],
            "scaler_scale": [1.0, 1.0],
            "coef": [coef, 0.0],
            "intercept": 0.0,
        }
    }


def test_classifier_scores_a_logistic_probability():
    assert math.isclose(score_v14_cls_over(_engine_art(), {"a": 0.0}, {"b": 0.0}), 0.5)
    assert score_v14_cls_over(_engine_art(1.0), {"a": 2.0}, {"b": 0.0}) > 0.8


def test_a_non_finite_feature_raises_instead_of_a_confident_over():
    # min(50.0, nan) is 50.0, which would have produced p_cls_over = 1.0.
    with pytest.raises(ValueError):
        score_v14_cls_over(_engine_art(), {"a": float("nan")}, {"b": 0.0})
    with pytest.raises(ValueError):
        score_v14_cls_over(_engine_art(), {"a": 0.0}, {"b": float("inf")})
