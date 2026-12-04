"""Pure functions of the NCAAF champion comparison (scripts/ncaaf_research/champions_261204)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "ncaaf_research" / "champions_261204" / "lib.py"
_SPEC = importlib.util.spec_from_file_location("champions_lib_261204", _PATH)
lib = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lib)


def test_cutoff_is_applied_to_the_kickoff_instant() -> None:
    assert lib.allowed("2026-11-15T06:28:58Z")
    assert not lib.allowed("2026-11-15T06:28:59Z")
    assert not lib.allowed("2026-11-21T17:00:00+00:00")
    # A late 11-14 Eastern game after the instant is out even though its Eastern date is earlier.
    assert not lib.allowed("2026-11-15T07:00:00Z")
    # Date-only, naive and missing values cannot be placed, so they fail closed.
    assert not lib.allowed("2026-11-01")
    assert not lib.allowed("2026-11-01T12:00:00")
    assert not lib.allowed(None)


def test_orientation_flips_margin_and_probability() -> None:
    assert lib.orient("a", "a", "b", 3.0, 0.6) == (3.0, 0.6)
    assert lib.orient("b", "a", "b", 3.0, 0.6) == (-3.0, pytest.approx(0.4))
    with pytest.raises(ValueError):
        lib.orient("c", "a", "b", 3.0, 0.6)


def test_losses_bias_sign_and_ties() -> None:
    out = lib.game_losses(
        np.array([7.0, -3.0]),
        np.array([50.0, 40.0]),
        np.array([0.8, 0.4]),
        np.array([3.0, 0.0]),
        np.array([55, 40]),
    )
    assert out["margin_bias"].tolist() == [4.0, -3.0]  # predicted minus actual
    assert out["total_mae"].tolist() == [5.0, 0.0]
    assert out["winner"][0] == 1.0 and np.isnan(out["winner"][1])
    assert out["brier"][0] == pytest.approx(0.04) and np.isnan(out["log_loss"][1])


def test_cluster_boot_is_game_weighted_and_flags_few_clusters() -> None:
    out = lib.cluster_boot(np.array([1.0, 1.0, 1.0, 5.0]), ["a", "a", "a", "b"], n_boot=500)
    assert out["estimate"] == 2.0 and out["clusters"] == 2 and not out["usable"]
    assert (out["lo"], out["hi"]) == (1.0, 5.0)
    one = lib.cluster_boot(np.array([1.0, 2.0]), ["a", "a"], n_boot=100)
    assert one["lo"] is None and one["p"] is None


def test_holm_and_verdict_need_both_seasons() -> None:
    assert lib.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert lib.verdict(-0.5, 0.01, [-0.4, -0.6]) == "A more accurate"
    assert lib.verdict(0.5, 0.01, [0.4, 0.6]) == "B more accurate"
    assert lib.verdict(-0.5, 0.01, [0.1, -0.9]) == "not established"
    assert lib.verdict(-0.5, 0.2, [-0.4, -0.6]) == "not established"


def test_buckets_and_postseason_weeks() -> None:
    assert [lib.gp_bucket(g) for g in (0, 2, 3, 5, 6, 14)] == [0, 0, 1, 1, 2, 2]
    assert lib.season_week(1, "2025-12-20T17:00:00Z") == 99
    assert lib.season_week(1, "2025-08-30T17:00:00Z") == 1
    assert lib.season_week(15, "2025-12-20T17:00:00Z") == 15


def test_walk_forward_weights_use_only_earlier_seasons() -> None:
    rng = np.random.default_rng(0)
    season = np.repeat([2023, 2024, 2025], 100)
    x = rng.normal(size=(300, 2))
    y = x @ np.array([0.7, 0.3]) + rng.normal(scale=0.1, size=300)
    bucket = np.zeros(300, int)
    pred, _ = lib.walk_forward_stack(x, y, season, bucket, (2024, 2025), by_bucket=False)
    assert np.isnan(pred[season == 2023]).all()
    changed = y.copy()
    changed[season == 2025] += 100.0
    again, _ = lib.walk_forward_stack(x, changed, season, bucket, (2024, 2025), by_bucket=False)
    np.testing.assert_allclose(pred[season >= 2024], again[season >= 2024])
    with pytest.raises(ValueError):
        lib.walk_forward_stack(x, y, season, bucket, (2023,), by_bucket=True)
