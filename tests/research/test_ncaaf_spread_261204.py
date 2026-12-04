"""Pure functions of the NCAAF-5 / NCAAF-6 study (scripts/ncaaf_research/spread_261204/study.py)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "ncaaf_research" / "spread_261204" / "study.py"
_SPEC = importlib.util.spec_from_file_location("ncaaf_spread_261204_study", _PATH)
study = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(study)


def _calibrated(n: int = 40_000, true_scale: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    q = rng.uniform(0.05, 0.95, n)
    y = (rng.uniform(size=n) < study.logit_shrink(q, true_scale)).astype(float)
    return q, y


def test_shrinks_leave_identity_and_half_fixed() -> None:
    q = np.array([0.2, 0.5, 0.9])
    assert study.logit_shrink(q, 1.0) == pytest.approx(q)
    assert study.width_scale(q, 1.0) == pytest.approx(q)
    assert study.logit_shrink(q, 0.0) == pytest.approx([0.5, 0.5, 0.5])
    wider = study.width_scale(q, 2.0)
    assert wider[1] == pytest.approx(0.5)
    assert 0.2 < wider[0] < 0.5 < wider[2] < 0.9


def test_fit_logit_slope_recovers_the_generating_slope() -> None:
    q, y = _calibrated()
    s = study.fit_logit_slope(q, y)
    assert s == pytest.approx(0.4, abs=0.03)
    intercept, slope = study.calibration_line(q, y)
    assert slope == pytest.approx(0.4, abs=0.03)
    assert intercept == pytest.approx(0.0, abs=0.05)
    assert study.fit_width_cover(q, y) > 1.5


def test_calibration_line_has_no_slope_for_a_flat_probability() -> None:
    assert all(math.isnan(v) for v in study.calibration_line(np.full(20, 0.5), np.arange(20) % 2))


def test_width_resid_is_one_when_the_served_sd_is_right() -> None:
    rng = np.random.default_rng(2)
    mu = rng.normal(0, 10, 50_000)
    actual = mu + rng.normal(0, 17, mu.size)
    assert study.fit_width_resid(actual, mu, np.full(mu.size, 17.0)) == pytest.approx(1.0, abs=0.02)


def test_cluster_and_early_labels_keep_bowls_out_of_week_one() -> None:
    assert study.cluster_label(2025, 1, "2025-12-27") == "2025-post"
    assert study.cluster_label(2025, 15, "2026-01-02") == "2025-post"
    assert study.cluster_label(2025, 3, "2025-09-13") == "2025-w03"
    assert not study.is_early(1, "2025-12-27")
    assert study.is_early(4, "2020-10-03")
    assert not study.is_early(5, "2025-09-30")


def test_interval_resamples_whole_clusters() -> None:
    labels = np.repeat(np.arange(4), 50)
    diff = np.where(labels < 2, -1.0, 1.0)
    out = study.interval(diff, labels, 0.05 / 3, resamples=4000)
    assert out["diff"] == pytest.approx(0.0)
    # with only four clusters of identical values the interval must reach the all-one-sign draws
    assert out["ci95"][0] <= -0.5 and out["ci95"][1] >= 0.5
    assert out["ci_bonf"][0] <= out["ci95"][0] and out["ci_bonf"][1] >= out["ci95"][1]


def _losses(upper: float, diff: float = -0.01) -> dict:
    return {m: {"ci_bonf": [-0.02, upper], "diff": diff} for m in ("brier", "log_loss")}


def test_cover_verdict_separates_informative_from_calibration_only() -> None:
    forward = {"vs_raw": _losses(0.1)}
    assert study.cover_verdict({"vs_raw": _losses(-0.001), "vs_half": _losses(0.001)}, forward) == (
        "supported, calibration only"
    )
    assert study.cover_verdict({"vs_raw": _losses(-0.001), "vs_half": _losses(-0.001)}, forward) == (
        "supported, informative"
    )
    assert study.cover_verdict({"vs_raw": _losses(0.001), "vs_half": _losses(-0.001)}, forward) == (
        "not supported"
    )
    assert (
        study.cover_verdict(
            {"vs_raw": _losses(-0.001), "vs_half": _losses(-0.001)}, {"vs_raw": _losses(0.1, 0.01)}
        )
        == "not supported"
    )


def test_stretch_designs_recover_their_own_shape() -> None:
    rng = np.random.default_rng(3)
    mu = rng.normal(0, 14, 500)
    games = rng.integers(0, 12, 500)
    fcs = rng.uniform(size=500) < 0.2
    y = 1.0 + (1.0 + 0.4 * np.maximum(0, 4 - games) / 4) * mu
    assert study.ols(study.design("games", mu, games, fcs), y) == pytest.approx([1.0, 1.0, 0.4])
    y = np.where(fcs, 6.0 + 0.9 * mu, -0.5 + 1.1 * mu)
    assert study.ols(study.design("class", mu, games, fcs), y) == pytest.approx([-0.5, 6.0, 1.1, 0.9])
    y = mu + 0.3 * np.sign(mu) * np.maximum(np.abs(mu) - 14, 0)
    assert study.ols(study.design("hinge", mu, games, fcs), y) == pytest.approx([0.0, 1.0, 0.3], abs=1e-9)


def test_decompose_is_additive_and_finds_a_pure_bias() -> None:
    rng = np.random.default_rng(4)
    mu = rng.normal(0, 12, 4000)
    actual = mu + 8.0 + rng.normal(0, 5, mu.size)
    d = study.decompose(actual, mu)
    assert d["g_bias"] + d["g_slope"] + d["r_scatter"] == pytest.approx(d["mae"])
    assert d["g_bias"] > 3.0
    assert abs(d["g_slope"]) < 0.1


def test_cause_call_follows_the_pinned_rule() -> None:
    assert study.cause_call(0.1, 1.0, True) == "ruled out"
    assert study.cause_call(0.5, 1.0, True) == "cause"
    assert study.cause_call(0.5, 1.0, False) == "inconclusive"
    assert study.cause_call(0.5, 1.0, None) == "cause"
    assert study.cause_call(0.5, -1.0, True).startswith("not called")


def test_reweighted_mae_uses_the_target_mix() -> None:
    ref_err = np.array([10.0, 10.0, 20.0, 20.0])
    ref_cells = np.array(["a", "a", "b", "b"])
    value, covered = study.reweighted_mae(ref_err, ref_cells, np.array(["a", "b", "b", "b", "zzz"]))
    assert value == pytest.approx(17.5)
    assert covered == pytest.approx(0.8)
