"""The joint margin and total table: read-offs, inversion and the shape fit, on made-up games."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from scripts.nba_research.overhaul_261221.fit_shape import Pooled, fit, fit_overtime, load_shapes
from scripts.nba_research.overhaul_261221.joint import (
    JointShape,
    JointTable,
    MarginShape,
    OvertimeCurve,
    TotalShape,
    shape_from_dict,
    shape_to_dict,
    total_chance_closed,
    widen,
)

LOG_G = (-0.35, -0.1, -0.05, -0.1, 0.1, 0.15, 0.2, 0.12, 0.1, 0.08, 0.02, 0.0, -0.02, 0.0, -0.03)
CURVE = OvertimeCurve(-1.6, -0.2, -0.002)
W1 = JointShape("W1", MarginShape(12.5, 12.5), TotalShape(17.5, 17.5), None)
W2 = JointShape("W2", MarginShape(10.0, 17.0, 0.25, LOG_G), TotalShape(17.0, 21.0, 22.0), CURVE)
SHARP = JointShape("W2", MarginShape(7.0, 9.0, 0.5, LOG_G), TotalShape(12.0, 14.0, 30.0), CURVE)
SHAPES = [W1, W2, SHARP]

CENTRES = [(0.0, 222.0), (0.3, 205.5), (-4.5, 230.25), (15.0, 180.0), (-15.0, 245.0)]
MARGIN_X = [-15.5, -7.0, -0.5, -0.25, 0.0, 0.25, 0.5, 3.0, 5.25, 6.5, 14.75, 85.0, -85.0]
TOTAL_X = [-30.0, -12.5, -0.25, 0.0, 0.75, 6.0, 12.5]  # offsets from the total centre


def _by_hand(values: np.ndarray, mass: np.ndarray, x: float) -> float:
    """P(X > x | no push) on the half-point grid, joined linearly, straight from a list of outcomes."""

    def at(point: float) -> float:
        push = mass[values == point].sum()
        return mass[values > point].sum() / (1 - push)

    low = np.floor(2 * x) / 2
    share = 2 * x - 2 * low
    return float((1 - share) * at(low) + share * at(low + 0.5))


@pytest.mark.parametrize("shape", SHAPES)
def test_table_sums_to_one_without_ties_or_wrong_parity(shape: JointShape) -> None:
    margins, totals, matrix = JointTable(shape).table(-3.3, 221.7)
    assert matrix.sum() == pytest.approx(1.0, abs=1e-12)
    assert 0 not in margins and len(margins) == 160
    assert totals[0] == 90 and totals[-1] == 420
    wrong = (totals[None, :] - margins[:, None]) % 2 != 0
    assert np.all(matrix[wrong] == 0)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(("a", "c"), CENTRES)
def test_read_offs_equal_the_sum_over_the_table(shape: JointShape, a: float, c: float) -> None:
    table = JointTable(shape)
    margins, totals, matrix = table.table(a, c)
    p_margin, p_total = matrix.sum(axis=1), matrix.sum(axis=0)
    assert float(table.p_home(a)) == pytest.approx(p_margin[margins > 0].sum(), abs=1e-9)
    xs = np.array(MARGIN_X)
    expected = [_by_hand(margins, p_margin, x) for x in xs]
    assert np.allclose(table.p_margin_over(a, xs), expected, atol=1e-9)
    xs = c + np.array(TOTAL_X)
    expected = [_by_hand(totals, p_total, x) for x in xs]
    assert np.allclose(table.p_total_over(c, a, xs), expected, atol=1e-8)
    for margin, total in ((1, 221), (-6, 210), (30, 250)):
        cell = matrix[np.flatnonzero(margins == margin)[0], total - 90]
        assert float(table.log_pmf(a, c, margin, total)) == pytest.approx(np.log(cell), abs=1e-7)
        assert float(table.log_pmf_margin(a, margin)) == pytest.approx(
            np.log(p_margin[margins == margin][0]), abs=1e-9
        )
    for x, total_side in ((float(table.margin_fair(a)), False), (float(table.total_fair(c, a)), True)):
        values, mass = (totals, p_total) if total_side else (margins, p_margin)
        assert _by_hand(values, mass, x) == pytest.approx(0.5, abs=1e-8)


def test_impossible_scores_have_no_chance() -> None:
    table = JointTable(W2)
    got = table.log_pmf(2.0, 220.0, [0, 3, 3, 81, 1.5], [220, 220, 500, 221, 221])
    assert np.all(np.isneginf(got))


@pytest.mark.parametrize("shape", SHAPES)
def test_inversion_round_trips(shape: JointShape) -> None:
    table = JointTable(shape)
    x = np.array([-18.0, -9.5, -1.0, -0.75, -0.5, 0.0, 0.25, 0.5, 0.75, 2.5, 7.0, 11.25, 21.5])
    for p in (0.15, 0.5, 0.62, 0.85):
        a = table.margin_centre(x, p)
        back = table.p_margin_over(a, x)
        flat = (np.abs(x) <= 0.5) & (p == 0.5)
        assert np.all(a[flat] == 0)
        assert np.allclose(back, p, atol=1e-6)
        total_x = 222 + x
        c = table.total_centre(total_x, p, a)
        assert np.allclose(table.p_total_over(c, a, total_x), p, atol=1e-6)


def test_inversion_at_an_even_chance_matches_the_fair_line() -> None:
    table = JointTable(W2)
    x = np.array([-12.5, -3.0, 1.5, 6.0, 9.25])
    assert np.allclose(table.margin_fair(table.margin_centre(x)), x, atol=1e-6)
    a = table.margin_centre(x)
    c = table.total_centre(220 + x, 0.5, a)
    assert np.allclose(table.total_fair(c, a), 220 + x, atol=1e-6)
    assert float(table.margin_fair(0.0)) == 0.0


def test_unreachable_targets_are_nan() -> None:
    table = JointTable(W1)
    assert np.isnan(table.margin_centre(79.5, 0.99))
    assert np.isnan(table.total_centre(500.0, 0.5, 0.0))


def test_normal_shape_reproduces_the_normal_distribution() -> None:
    table = JointTable(W1)
    x = np.array([-12.5, -4.5, 2.5, 9.5, 20.5])
    a, sigma = 3.0, W1.margin.sigma
    p_tie = np.exp(-0.5 * (a / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    above = ndtr((a - x) / sigma)
    expected = (above - np.where(x < 0, p_tie, 0.0)) / (1 - p_tie)
    assert np.allclose(table.p_margin_over(a, x), expected, atol=2e-4)
    # Totals lose nothing to ties; parity makes the lattice coarser.
    got = table.p_total_over(221.0, a, 221.0 + x)
    assert np.allclose(got, ndtr(-x / W1.total.sigma), atol=2e-3)


@pytest.mark.parametrize("shape", SHAPES)
def test_symmetry_consistency_and_monotonicity(shape: JointShape) -> None:
    table = JointTable(shape)
    a = np.array([0.0, 0.7, 4.0, 15.0])
    assert np.allclose(table.p_home(a) + table.p_home(-a), 1.0, atol=1e-12)
    assert np.array_equal(table.p_home(a), table.p_margin_over(a, 0.0))
    xs = np.arange(-30, 30.01, 0.25)
    assert np.all(np.diff(table.p_margin_over(3.0, xs)) <= 1e-12)
    assert np.all(np.diff(table.p_total_over(221.0, 3.0, 221.0 + xs)) <= 1e-12)
    centres = np.arange(-20, 20.01, 0.25)
    assert np.all(np.diff(table.p_margin_over(centres, 2.5)) > 0)
    assert np.all(np.diff(table.p_total_over(221.0 + centres, 3.0, 221.0)) > 0)


def test_nan_in_gives_nan_out() -> None:
    table = JointTable(W2)
    a = np.array([np.nan, 2.0])
    pairs = [
        table.margin_centre(a, 0.5),
        table.margin_centre(2.0, a / 4),
        table.margin_fair(a),
        table.p_home(a),
        table.p_margin_over(a, 1.5),
        table.total_centre(220.0, 0.5, a),
        table.total_fair(220.0, a),
        table.p_total_over(220.0, a, 221.5),
        table.log_pmf(a, 220.0, 2, 220),
        table.log_pmf_margin(a, 2),
    ]
    for value in pairs:
        assert np.isnan(value[0]) and np.isfinite(value[1])
    assert np.isnan(table.margin_centre(np.array([np.nan]), 0.5)).all()


@pytest.mark.parametrize("shape", SHAPES)
def test_closed_form_matches_the_exact_sum(shape: JointShape) -> None:
    table = JointTable(shape)
    a = np.array([0.0, 1.5, -9.0, 15.0, 3.0, -2.0])
    c = np.array([222.0, 205.3, 231.0, 182.0, 219.5, 250.0])
    x = c + np.array([-30.0, -0.25, 0.0, 0.75, 11.5, 28.0])
    total = shape.total
    closed = total_chance_closed(x, c, table._weights(a), total.sigma, total.sigma_ot, total.ot_shift)
    assert np.allclose(closed, table.p_total_over(c, a, x), atol=1e-5)


def test_widen_and_dict_round_trip() -> None:
    wider = widen(W2, 3.0, 4.0)
    assert wider.margin.sigma == pytest.approx(np.hypot(10.0, 3.0))
    assert wider.margin.sigma_wide == pytest.approx(np.hypot(17.0, 3.0))
    assert wider.total.sigma == pytest.approx(np.hypot(17.0, 4.0))
    assert wider.total.sigma_ot == pytest.approx(np.hypot(21.0, 4.0))
    for shape in SHAPES:
        assert shape_from_dict(shape_to_dict(shape)) == shape


def test_load_shapes_reads_the_stored_form(tmp_path: Path) -> None:
    path = tmp_path / "shapes.json"
    path.write_text(json.dumps({"shapes": {"W2": {"final": shape_to_dict(W2)}}}), encoding="utf-8")
    assert load_shapes("W2", path) == {"final": W2}


def _simulate(shape: JointShape, seasons: range, per_season: int, seed: int) -> pd.DataFrame:
    """Games whose closing lines are the table's own fair lines at the true centres."""
    rng = np.random.default_rng(seed)
    table = JointTable(shape)
    n = per_season * len(seasons)
    a = np.round(rng.normal(2.5, 6.0, n))
    c = np.round(rng.normal(215.0, 10.0, n))
    close_margin, close_total = table.margin_fair(a), table.total_fair(c, a)
    margins, totals, _ = table.table(0.0, 215.0)
    margin, total, n_ot = np.zeros(n), np.zeros(n), np.zeros(n)
    for value in np.unique(a):
        rows = np.flatnonzero(a == value)
        chance = np.exp(table.log_pmf_margin(value, margins))
        margin[rows] = rng.choice(margins, size=len(rows), p=chance / chance.sum())
    curve = shape.overtime
    k = np.abs(margin)
    logit = curve.alpha + curve.beta * k + curve.gamma * k**2
    n_ot[:] = rng.random(n) < 1 / (1 + np.exp(-logit))
    for i in range(n):
        centre = c[i] + n_ot[i] * shape.total.ot_shift
        width = shape.total.sigma_ot if n_ot[i] else shape.total.sigma
        points = totals[totals % 2 == margin[i] % 2]
        weight = np.exp(-0.5 * ((points - centre) / width) ** 2)
        total[i] = rng.choice(points, p=weight / weight.sum())
    return pd.DataFrame(
        {
            "season": np.repeat(list(seasons), per_season),
            "margin": margin.astype(int),
            "total": total.astype(int),
            "close_margin": close_margin,
            "close_total": close_total,
            "n_ot": n_ot,
        }
    )


@pytest.fixture(scope="module")
def simulated() -> pd.DataFrame:
    return _simulate(W2, range(2015, 2021), 2000, seed=11)


def test_fit_recovers_known_parameters(simulated: pd.DataFrame) -> None:
    shape = fit(simulated, 2021, "W2", None, None)
    assert shape.total.sigma == pytest.approx(17.0, abs=0.4)
    assert shape.total.ot_shift == pytest.approx(22.0, abs=2.0)
    assert shape.total.sigma_ot == pytest.approx(21.0, abs=2.0)
    truth, got = JointTable(W2), JointTable(shape)
    # The wide share and ratio trade off against each other, so compare what they produce.
    for x in (-10.5, 0.0, 4.5, 16.5):
        assert float(got.p_margin_over(3.0, x)) == pytest.approx(float(truth.p_margin_over(3.0, x)), abs=0.01)
    for margin in (1, 7):
        assert float(got.log_pmf_margin(3.0, margin)) == pytest.approx(
            float(truth.log_pmf_margin(3.0, margin)), abs=0.12
        )
    curve = fit_overtime(simulated)
    for k in (1, 6, 12):
        true_p = 1 / (1 + np.exp(1.6 + 0.2 * k + 0.002 * k**2))
        got_p = 1 / (1 + np.exp(-(curve.alpha + curve.beta * k + curve.gamma * k**2)))
        assert got_p == pytest.approx(true_p, abs=0.02)
    assert curve.gamma <= 0


def test_fit_w1_recovers_a_normal_width() -> None:
    normal = JointShape("W1", MarginShape(12.5, 12.5), TotalShape(17.5, 17.5), OvertimeCurve(-30, 0, 0))
    games = _simulate(normal, range(2018, 2021), 1500, seed=5).assign(n_ot=np.nan)
    shape = fit(games, 2021, "W1", 4, 8)
    assert shape.margin.sigma == pytest.approx(12.5, abs=0.45)
    assert shape.total.sigma == pytest.approx(17.5, abs=0.6)
    assert shape.overtime is None and shape.margin.log_g == ()


def test_fit_refuses_games_after_the_target(simulated: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="after the target"):
        fit(simulated, 2019, "W1", None, None)


def test_fit_is_unchanged_by_reusing_the_pooled_shape(simulated: pd.DataFrame) -> None:
    pooled = Pooled(0.25, 1.7, LOG_G, CURVE, 22.0, 21.0 / 17.0)
    one = fit(simulated, 2021, "W2", 2, 2, pooled=pooled)
    two = fit(simulated.sample(frac=1, random_state=3), 2021, "W2", 2, 2, pooled=pooled)
    assert one.margin.sigma == pytest.approx(two.margin.sigma, abs=1e-3)
    assert one.total.sigma == pytest.approx(two.total.sigma, abs=1e-3)
    assert one.margin.sigma_wide == pytest.approx(1.7 * one.margin.sigma)
