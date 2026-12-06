"""Pure functions of the NBA-3 distribution study (``scripts/nba_research/dist_261204``)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

HERE = Path(__file__).resolve().parents[2] / "scripts/nba_research/dist_261204"
sys.path.insert(0, str(HERE))

import core
import study


def _normal(line: np.ndarray, sd: float) -> tuple[np.ndarray, np.ndarray]:
    grid = core.integer_grid(line)
    return grid, core.mass_from_cdf(grid, line, np.full(len(line), sd), ndtr)


def test_mass_sums_to_one_and_scores_match_normal_closed_forms() -> None:
    line, y = np.array([3.5, -7.0]), np.array([12.0, -9.0])
    sd = 13.8
    grid, mass = _normal(line, sd)
    assert np.allclose(mass.sum(axis=1), 1.0)
    z = (y - line) / sd
    density = np.exp(-0.5 * z**2) / (sd * np.sqrt(2 * np.pi))
    assert core.log_loss(grid, mass, y) == pytest.approx(-np.log(density), abs=1e-3)
    closed = sd * (z * (2 * ndtr(z) - 1) + 2 * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi))
    assert core.crps(grid, mass, y) == pytest.approx(closed, abs=0.01)
    assert core.distribution_mean(grid, mass) == pytest.approx(line, abs=1e-6)


def test_threshold_brier_drops_pushes_and_is_a_coin_flip_at_the_line() -> None:
    line = np.array([4.0, 4.0, 4.5])
    grid, mass = _normal(line, 12.0)
    score = core.threshold_brier(grid, mass, np.array([4.0, 10.0, 1.0]), line)
    assert np.isnan(score[0])
    assert score[1:] == pytest.approx([0.25, 0.25], abs=1e-6)


def test_central_coverage_is_unbiased_for_integer_outcomes() -> None:
    rng = np.random.default_rng(0)
    line = np.full(20000, 2.5)
    y = np.rint(line + rng.normal(0.0, 4.0, len(line)))
    grid, mass = _normal(line, 4.0)
    for level in (0.5, 0.8):
        assert core.central_coverage(grid, mass, y, level).mean() == pytest.approx(level, abs=0.01)


def test_remove_zero_moves_the_mass() -> None:
    line = np.array([1.5])
    grid, mass = _normal(line, 10.0)
    out = core.remove_zero(grid, mass)
    assert out[grid == 0].sum() == 0.0
    assert out.sum() == pytest.approx(1.0)


def test_earlier_date_sums_use_strictly_earlier_dates() -> None:
    dates = np.array(["2025-01-02", "2025-01-01", "2025-01-02", "2025-01-03"])
    total, count = core.earlier_date_sums(dates, np.array([5.0, 1.0, 7.0, 100.0]))
    assert total.tolist() == [1.0, 0.0, 1.0, 13.0]
    assert count.tolist() == [1.0, 0.0, 1.0, 3.0]


def test_parameter_fits_recover_known_values() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 0.05, 200000)
    z = rng.normal(0.0, 1.0, len(x)) * np.exp(0.8 * x)
    a, g = core.fit_total_line_width(z, x)
    assert a == pytest.approx(0.0, abs=0.01)
    assert g == pytest.approx(0.8, abs=0.1)
    df, scale = core.fit_student_t(rng.standard_t(6.0, 100000))
    assert df == pytest.approx(6.0, rel=0.15)
    assert scale == pytest.approx(1.0, abs=0.02)


def test_empirical_cdf_keeps_the_variance() -> None:
    z = np.random.default_rng(2).standard_t(8.0, 20000)
    cdf = core.empirical_cdf(z)
    u = np.linspace(-9, 9, 3601)
    mass = np.diff(cdf(u))
    middle = (u[1:] + u[:-1]) / 2
    mean = np.sum(middle * mass) / mass.sum()
    assert mean == pytest.approx(0.0, abs=0.01)
    assert np.sum((middle - mean) ** 2 * mass) / mass.sum() == pytest.approx(z.var(), rel=0.01)


def test_date_bootstrap_resamples_dates_and_ignores_nan() -> None:
    dates = np.repeat(np.arange(50).astype(str), 4)
    values = np.ones(200)
    values[0] = np.nan
    out = core.date_bootstrap(values, dates, draws=200)
    assert (out["mean"], out["lo95"], out["hi95"], out["n"], out["dates"]) == (1.0, 1.0, 1.0, 199, 50)


def test_verdict_needs_both_windows() -> None:
    good, flat = {"hi95": -0.001}, {"hi95": 0.001}
    assert core.verdict(flat, good, -1.0, -1.0) == "not supported"
    assert core.verdict(good, flat, -1.0, -1.0) == "development only"
    assert core.verdict(good, good, -1.0, 0.1) == "development only"
    assert core.verdict(good, good, -1.0, -1.0) == "supported"


def test_dry_run_refuses_a_relative_path_to_the_results_folder(monkeypatch) -> None:
    def no_load(**kwargs):
        raise AssertionError("the guard let a dry run reach the data")

    monkeypatch.setattr(study, "load_games", no_load)
    monkeypatch.setattr(study, "lower_priority", lambda: None)
    root = Path(study.__file__).resolve().parents[3]
    monkeypatch.chdir(root)
    relative = study.OUT.resolve().relative_to(root).as_posix()
    monkeypatch.setattr(sys, "argv", ["study.py", "final", "--dry-run", "--out", relative])
    with pytest.raises(SystemExit, match="outside the results folder"):
        study.main()


def test_stamped_entry_never_reads_past_the_decision_time() -> None:
    def item(stamp: str, line: float) -> dict:
        return {"line_date_utc": stamp, "line": line, "home_implied": 0.52, "away_implied": 0.52}

    moves = [item("2022-01-01T20:00Z", 3.0), item("2022-01-01T23:00Z", 4.0), item("2022-01-01T23:01Z", 9.0)]
    line, mean, age = study.stamped_entry(moves, "margin", "2022-01-02T00:00Z", 13.792)
    assert (line, mean, age) == (4.0, pytest.approx(4.0), 0.0)
    assert study.stamped_entry(moves[2:], "margin", "2022-01-02T00:00Z", 13.792) is None


def test_fit_ignores_the_scored_season_and_later_ones() -> None:
    rng = np.random.default_rng(3)
    seasons = np.repeat(np.arange(2010, 2016), 300)
    table = {
        "season": seasons,
        "line": np.zeros(len(seasons)),
        "y": rng.normal(0.0, 12.0, len(seasons)),
        "total_line": rng.normal(210.0, 8.0, len(seasons)),
        "phase": np.tile(np.array(["early", "mid", "late", "post"]), len(seasons) // 4),
        "post": np.tile(np.array([False, False, False, True]), len(seasons) // 4),
    }
    before = study.fit(table, 2014)
    table["y"] = np.where(seasons >= 2014, table["y"] * 5 + 40, table["y"])
    after = study.fit(table, 2014)
    assert before["latest_season_used"] == 2013
    for key in ("s3", "tbar3", "phase", "total_line", "post_shift", "post_width", "student_t"):
        assert after[key] == before[key]
