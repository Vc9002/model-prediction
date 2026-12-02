"""Synthetic tests for the ncaab-total-v6.1 shadow correction (quick 261202-3t9)."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from model_prediction.models.ncaab_total_v6 import _normal_cdf
from model_prediction.models.ncaab_total_v6_1 import (
    DEFAULT_BUCKET_EDGES,
    TotalCorrectionParams,
    bucket_index,
    correct_total,
    credibility,
)

K = 4.0


def _v6_probs(line: float, mean: float, sd: float) -> tuple[float, float, float]:
    """v6's own formula, written out independently of the module under test."""
    if float(line).is_integer():
        over = 1.0 - _normal_cdf(line + 0.5, mean, sd)
        under = _normal_cdf(line - 0.5, mean, sd)
    else:
        over = 1.0 - _normal_cdf(line, mean, sd)
        under = 1.0 - over
    return over, under, max(0.0, 1.0 - over - under)


@pytest.mark.parametrize("line", [145.5, 146.0, 150.5, 151.0])
@pytest.mark.parametrize("sample", [0, 3, 4, 9, 25])
def test_identity_reproduces_v6_formula(line: float, sample: int) -> None:
    params = TotalCorrectionParams.identity(K)
    mean, sd = 147.3, 17.4
    out = correct_total(mean, sd, sample, line, params)
    over, under, push = _v6_probs(line, mean, sd)
    assert out.mean == pytest.approx(mean, abs=1e-12)
    assert out.density_sd == pytest.approx(sd, rel=1e-12)
    assert out.ou_sd == pytest.approx(sd, rel=1e-12)
    assert out.p_over == pytest.approx(max(0.0001, min(0.9999, over)), abs=1e-12)
    assert out.p_under == pytest.approx(max(0.0001, min(0.9999, under)), abs=1e-12)
    assert out.p_push == pytest.approx(push, abs=1e-12)


def test_push_mass_only_on_integer_lines_and_probabilities_sum_to_one() -> None:
    params = TotalCorrectionParams.identity(K)
    half = correct_total(150.0, 17.0, 6, 150.5, params)
    whole = correct_total(150.0, 17.0, 6, 150.0, params)
    assert half.p_push == pytest.approx(0.0, abs=1e-12)
    assert whole.p_push > 0.01
    for out in (half, whole):
        assert out.p_over + out.p_under + out.p_push == pytest.approx(1.0, abs=1e-9)


def test_none_line_is_a_coin_flip_like_v6() -> None:
    out = correct_total(150.0, 17.0, 6, None, TotalCorrectionParams.identity(K))
    assert out.p_over == pytest.approx(0.5)
    assert out.p_under == pytest.approx(0.5)
    assert out.p_push == pytest.approx(0.0, abs=1e-12)


def test_level_acts_through_z() -> None:
    params = TotalCorrectionParams.identity(K).with_scalars(a=2.0)
    assert correct_total(150.0, 17.0, 0, 150.5, params).mean == pytest.approx(150.0)
    z4 = 4 / (4 + K)
    assert correct_total(150.0, 17.0, 4, 150.5, params).mean == pytest.approx(150.0 + z4 * 2.0)
    assert z4 == pytest.approx(0.5)


def test_level_is_per_bucket() -> None:
    params = TotalCorrectionParams(
        credibility_constant=K,
        bucket_edges=DEFAULT_BUCKET_EDGES,
        a=(1.0, 2.0, 3.0, 4.0),
        k=(1.0,) * 4,
        w=(0.4,) * 4,
    )
    for sample, expect_a in ((4, 1.0), (5, 2.0), (9, 2.0), (10, 3.0), (19, 3.0), (20, 4.0)):
        z, _ = credibility(sample, K)
        assert correct_total(100.0, 15.0, sample, 150.5, params).mean == pytest.approx(100.0 + z * expect_a)


def test_density_inversion_returns_s_at_identity() -> None:
    for sample in (0, 2, 7, 15, 40):
        _, drag = credibility(sample, K)
        sd = 16.5 * math.sqrt(0.97) * (1.0 + 0.40 * drag)
        out = correct_total(150.0, sd, sample, 150.5, TotalCorrectionParams.identity(K))
        assert out.density_sd == pytest.approx(sd, rel=1e-12)


def test_density_scale_and_widening_move_the_sd() -> None:
    _, drag = credibility(4, K)
    sd = 17.0
    base = sd / (1.0 + 0.40 * drag)
    out = correct_total(150.0, sd, 4, 150.5, TotalCorrectionParams.identity(K).with_scalars(k=0.9, w=0.0))
    assert out.density_sd == pytest.approx(base * 0.9)
    assert out.ou_sd == out.density_sd


def test_ou_scale_uses_v6_sd_not_the_density_sd() -> None:
    params = replace(TotalCorrectionParams.identity(K).with_scalars(k=0.8), k_ou=3.0)
    out = correct_total(155.0, 17.0, 6, 150.5, params)
    assert out.ou_sd == pytest.approx(51.0)
    assert out.density_sd != pytest.approx(out.ou_sd)
    # a wider over-under scale pulls the stated probability toward one half
    tight = correct_total(155.0, 17.0, 6, 150.5, TotalCorrectionParams.identity(K))
    assert 0.5 < out.p_over < tight.p_over


def test_bucket_edges_at_4_5_9_10_19_20() -> None:
    e = DEFAULT_BUCKET_EDGES
    assert [bucket_index(s, e) for s in (0, 4, 5, 9, 10, 19, 20, 33)] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_params_validate_shape_and_round_trip() -> None:
    with pytest.raises(ValueError):
        TotalCorrectionParams(credibility_constant=K, bucket_edges=(5, 10), a=(0.0,), k=(1.0,), w=(0.4,))
    params = TotalCorrectionParams.identity(K).with_scalars(a=1.5, k=0.95)
    assert TotalCorrectionParams.from_dict(params.to_dict()) == params
