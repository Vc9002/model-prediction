"""Tests for the T2a modules of the NCAAF research model (quick 261128-64i): rating solver, margin/total heads,
integer distributions, calibrators, orientation, and full-model truncation with a mutation proof.

Run alone, never with the whole suite:
    pytest tests/research/test_ncaaf_model_261128_heads.py -o addopts='' -q -rs

Pure-math tests need no data. The data tests need the write-once inputs snapshot (``nf_run.py snapshot``) and skip
without it; locally the verify step requires zero skips. The engine under test keeps memory caches only, so a
truncated snapshot rebuilds every season-final prior, rating solve and base projection from its own rows.
"""

from __future__ import annotations

import dataclasses
import sys
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "ncaaf_research" / "model_261128"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import nf_calib
import nf_common
import nf_frame
import nf_model
import nf_ratings
import numpy as np
from nf_common import EASTERN, SealedError
from nf_frame import Frame, Game, admitted, decision_time, truncate_records
from nf_model import FeatureEngine, Fit, Model, ModelConfig
from nf_ratings import MetricSol, RatingConfig, RatingSet, _solve_group


# ================================================================================================ solver
def _round_robin(n, o, d, mu, eta, fcs=None, cO=0.0, cD=0.0, scale=10.0):
    """Every ordered pair plays once (home a, away b); noiseless points from the model's own equation."""
    fcs = fcs if fcs is not None else [0] * n
    i, j, h, fi, fj, y = [], [], [], [], [], []
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            for team, opp, side in ((a, b, 1.0), (b, a, -1.0)):
                i.append(team)
                j.append(opp)
                h.append(side)
                fi.append(float(fcs[team]))
                fj.append(float(fcs[opp]))
                y.append((mu + eta * side + cO * fcs[team] + o[team] - cD * fcs[opp] - d[opp]) / scale)
    rows = {
        "i": np.array(i, dtype=np.int64),
        "j": np.array(j, dtype=np.int64),
        "h": np.array(h),
        "fi": np.array(fi),
        "fj": np.array(fj),
        "w": np.ones(len(i)),
    }
    return rows, np.array(y).reshape(-1, 1)


def _ids(n):
    return {f"T{k:02d}": k for k in range(n)}


def test_solver_recovers_noiseless_ratings_up_to_the_shared_intercept() -> None:
    rng = np.random.default_rng(7)
    n = 9
    o, d = rng.normal(0, 6, n), rng.normal(0, 5, n)
    rows, y = _round_robin(n, o, d, mu=28.0, eta=1.7)
    sol = _solve_group(("pts",), rows, y, _ids(n), 1e-6, 1e-6, None, 1.0)["pts"]
    assert sol.eta == pytest.approx(1.7, abs=1e-3)
    for a in range(n):
        for b in range(n):
            if a != b:  # only o_a - d_b + mu is identified (a common shift moves o, d and mu together)
                truth = 28.0 + o[a] - d[b]
                assert sol.mu + sol.o[a] - sol.d[b] == pytest.approx(truth, abs=1e-3)
    diffs = sol.o - sol.o[0]
    assert diffs == pytest.approx(o - o[0], abs=1e-3)


def test_solver_with_no_data_returns_the_prior_mean() -> None:
    n = 3
    prev = RatingSet(
        {"T00": 0, "T01": 1},
        {"pts": MetricSol(28.0, 1.5, 0.0, 0.0, np.array([3.0, -2.0]), np.array([1.0, 0.5]))},
        {"pts": 100},
    )
    rows = {
        k: np.zeros(0, dtype=np.int64 if k in ("i", "j") else float) for k in ("i", "j", "h", "fi", "fj", "w")
    }
    sol = _solve_group(("pts",), rows, np.zeros((0, 1)), _ids(n), 4.0, 2.0, prev, 0.8)["pts"]
    assert sol.o == pytest.approx(
        [0.8 * 3.0, 0.8 * -2.0, 0.0], abs=1e-9
    )  # kappa x previous; unseen team = class mean
    assert sol.d == pytest.approx([0.8 * 1.0, 0.8 * 0.5, 0.0], abs=1e-9)
    assert sol.mu == pytest.approx(
        28.0, abs=1e-9
    )  # the league level carries over so week-1 totals are meaningful
    none = _solve_group(("pts",), rows, np.zeros((0, 1)), _ids(n), 4.0, 2.0, None, 1.0)["pts"]
    assert none.o == pytest.approx([0.0, 0.0, 0.0])


def test_class_intercepts_separate_two_groups_with_different_means() -> None:
    n = 10
    fcs = [0] * 6 + [1] * 4
    rows, y = _round_robin(n, np.zeros(n), np.zeros(n), mu=30.0, eta=1.0, fcs=fcs, cO=-12.0, cD=-10.0)
    sol = _solve_group(("pts",), rows, y, _ids(n), 4.0, 1e-6, None, 1.0)["pts"]
    assert sol.cO == pytest.approx(-12.0, abs=0.3)
    assert sol.cD == pytest.approx(-10.0, abs=0.3)
    assert np.abs(sol.o).max() < 0.5  # the level difference lives in the class terms, not in 4 team ratings


def test_a_team_with_no_rows_changes_no_other_rating() -> None:
    rng = np.random.default_rng(3)
    n = 7
    o, d = rng.normal(0, 5, n), rng.normal(0, 4, n)
    rows, y = _round_robin(n, o, d, mu=27.0, eta=2.0)
    small = _solve_group(("pts",), rows, y, _ids(n), 4.0, 2.0, None, 1.0)["pts"]
    big = _solve_group(("pts",), rows, y, _ids(n + 1), 4.0, 2.0, None, 1.0)["pts"]
    assert big.o[:n] == pytest.approx(small.o, abs=1e-9)
    assert big.d[:n] == pytest.approx(small.d, abs=1e-9)
    assert big.o[n] == pytest.approx(0.0, abs=1e-12)  # prior mean


def test_total_head_fits_recover_known_coefficients_and_do_not_depend_on_a_tiny_alpha() -> None:
    """Features sit near 50 next to a free intercept (as in the total head): the penalty must not decide the split."""
    rng = np.random.default_rng(2)
    n = 5000
    base = rng.normal(52.0, 6.0, n)
    pace = 0.8 * base + rng.normal(0.0, 2.0, n)  # collinear, like tot_pts and pace x efficiency
    lvl = 51.0 + rng.normal(0.0, 1.0, n)
    x = np.column_stack([np.ones(n), base, pace, lvl])
    y = 4.0 + 0.5 * base + 0.3 * pace + 0.2 * lvl + rng.standard_t(4.0, n) * 8.0
    for fit in (nf_model.ridge, nf_model.l1_fit):
        loose = fit(x, y, 1e-9, free=[0], centered=True)
        default = fit(x, y, 0.001, free=[0], centered=True)
        assert default[1:] == pytest.approx(loose[1:], abs=0.04)  # alpha 1e-3 vs 1e-9: same split
        assert default[1] == pytest.approx(0.5, abs=0.1) and default[2] == pytest.approx(0.3, abs=0.12)


def test_model_config_rejects_unsupported_values() -> None:
    for bad in ({"t_level": 3.0}, {"total_loss": "huber"}, {"dist_family": "cauchy"}, {"fcs_k": 0}):
        with pytest.raises(ValueError):
            ModelConfig(**bad)


def test_margin_cap_preserves_the_total_and_shrinks_the_margin() -> None:
    ph, pa = nf_ratings.cap_points(70.0, 7.0, ("hard", 28.0))
    assert ph + pa == pytest.approx(77.0) and ph - pa == pytest.approx(28.0)
    ph, pa = nf_ratings.cap_points(70.0, 7.0, ("soft", 35.0))
    assert ph + pa == pytest.approx(77.0) and 28.0 < ph - pa < 63.0
    assert nf_ratings.cap_points(24.0, 21.0, ("hard", 28.0)) == (24.0, 21.0)
    assert nf_ratings.cap_points(24.0, 21.0, None) == (24.0, 21.0)


# ================================================================================================ distribution
def _pm(mu, scale=15.0, family="normal", nu=8.0, mult=None):
    return nf_model.margin_pmf_matrix(np.array([mu], dtype=float), np.array([scale]), family, nu, mult)[0]


@pytest.mark.parametrize("family", ["normal", "t"])
def test_margin_pmf_sums_to_one_with_no_ties(family) -> None:
    for mu in (-30.0, -3.0, 0.0, 6.5, 24.0):
        p = _pm(mu, family=family)
        assert p.sum() == pytest.approx(1.0, abs=1e-12)
        assert p[nf_model.KEY_OFFSET] == 0.0
        assert (p >= 0).all()
        assert p[nf_model.KEY_OFFSET + 1 :].sum() + p[: nf_model.KEY_OFFSET].sum() == pytest.approx(
            1.0, abs=1e-12
        )


def _prediction(mu_m, mu_t=52.0, mult=None, scale_m=15.0, scale_t=13.0, calib=None):
    point = nf_model.Point("x", 2024, "2024-10-05", "FBS-FBS", False, 5, mu_m, 0.0, 0.0, mu_m, mu_t, 0, 0, "")
    mp = _pm(mu_m, scale_m, mult=mult)
    tp = nf_model.total_pmf_matrix(np.array([mu_t]), np.array([scale_t]), "normal", 0.0)[0]
    return nf_model.Prediction(point, {}, mp, tp, calib or {})


def test_cover_probability_is_monotone_in_the_line_and_pushes_match_the_pmf() -> None:
    pred = _prediction(4.0)
    lines = [-14.5, -10.5, -7.0, -3.5, -3.0, 0.0, 3.0, 7.5]
    wins = [pred.p_spread("home", line)["p_win"] for line in lines]
    assert all(a <= b for a, b in pairwise(wins))
    for line in (-7.0, -3.0, 3.0, 14.0):  # integer line: push mass is the pmf at -line
        out = pred.p_spread("home", line)
        assert out["p_push"] == pytest.approx(pred.margin_pmf[nf_model.KEY_OFFSET - int(line)])
        assert out["p_push"] > 0
    assert pred.p_spread("home", -3.5)["p_push"] == 0.0


def test_home_cover_and_opposite_away_cover_are_complements_on_the_no_push_conditional() -> None:
    pred = _prediction(-2.0)
    for line in (-10.0, -3.5, -3.0, 0.0, 6.0, 9.5):
        h = pred.p_spread("home", line)
        a = pred.p_spread("away", -line)
        assert h["p_push"] == pytest.approx(a["p_push"])
        assert h["p_nopush"] + a["p_nopush"] == pytest.approx(1.0, abs=1e-12)
        assert h["p_win"] + a["p_win"] + h["p_push"] == pytest.approx(1.0, abs=1e-12)


def test_moneyline_is_coherent_with_the_margin_pmf_and_monotone_in_mu() -> None:
    probs = [_prediction(m).p_home_win() for m in (-21.0, -7.0, -1.0, 0.0, 1.0, 7.0, 21.0)]
    assert all(a < b for a, b in pairwise(probs))
    assert _prediction(0.0).p_home_win() == pytest.approx(0.5, abs=1e-9)
    pred = _prediction(6.0)
    assert pred.p_home_win() == pytest.approx(
        pred.p_spread("home", 0.0)["p_win"]
    )  # a pick'em line IS the moneyline


def test_key_number_multipliers_raise_key_mass_and_keep_the_pmf_normalised() -> None:
    plain = _pm(2.0)
    keyed = _pm(2.0, mult={3: 2.5, 7: 2.0, 10: 1.5, 14: 1.5})
    assert keyed.sum() == pytest.approx(1.0, abs=1e-12)
    off = nf_model.KEY_OFFSET
    for k in nf_model.KEYS:
        assert keyed[off + k] > plain[off + k] and keyed[off - k] > plain[off - k]
    assert keyed[off + 4] < plain[off + 4]  # mass moves off the non-key neighbours


def test_fitted_key_multipliers_reproduce_the_empirical_key_frequencies() -> None:
    rng = np.random.default_rng(0)
    n = 3000
    mu = rng.normal(0, 8, n)
    scale = np.full(n, 15.0)
    truth = nf_model.margin_pmf_matrix(mu, scale, "normal", 0.0, {3: 2.5, 7: 2.0, 10: 1.5, 14: 1.5})
    margins = np.array([rng.choice(np.arange(-100, 101), p=truth[k]) for k in range(n)], dtype=float)
    base = nf_model.margin_pmf_matrix(mu, scale, "normal", 0.0, None)
    mult = nf_model.fit_key_multipliers(base, margins)
    assert mult[3] > mult[10] > 1.0 and mult[3] > 1.5
    keyed = nf_model.margin_pmf_matrix(mu, scale, "normal", 0.0, mult)
    off = nf_model.KEY_OFFSET
    for k in nf_model.KEYS:
        got = float((keyed[:, off + k] + keyed[:, off - k]).mean())
        assert got == pytest.approx(float((np.abs(margins) == k).mean()), rel=0.03)


def test_total_pmf_sums_to_one_and_over_is_monotone_with_push_mass() -> None:
    pred = _prediction(3.0, mu_t=55.0)
    assert pred.total_pmf.sum() == pytest.approx(1.0, abs=1e-12)
    overs = [pred.p_total("over", line)["p_win"] for line in (40.5, 47.0, 52.5, 55.0, 58.5, 66.0)]
    assert all(a > b for a, b in pairwise(overs))
    out = pred.p_total("over", 55.0)
    assert out["p_push"] == pytest.approx(pred.total_pmf[55])
    under = pred.p_total("under", 55.0)
    assert out["p_win"] + under["p_win"] + out["p_push"] == pytest.approx(1.0, abs=1e-12)
    assert pred.p_total("over", 55.5)["p_nopush"] + pred.p_total("under", 55.5)["p_nopush"] == pytest.approx(
        1.0
    )


def test_scale_model_fit_recovers_scale_and_tail() -> None:
    rng = np.random.default_rng(1)
    n = 6000
    cov = np.column_stack([np.ones(n), rng.uniform(0, 3, n)])
    true = np.array([2.4, 0.2])
    resid = rng.standard_t(6.0, n) * np.exp(cov @ true)
    gamma, nu = nf_model.fit_scale_model(resid, cov, "t")
    assert gamma == pytest.approx(true, abs=0.08)
    assert 3.5 < nu < 10.0
    gn, _ = nf_model.fit_scale_model(rng.normal(0, 12, n), np.ones((n, 1)), "normal")
    assert float(np.exp(gn[0])) == pytest.approx(12.0, rel=0.03)


# ================================================================================================ calibrators
def _grid(n=400):
    return np.linspace(0.02, 0.98, n)


@pytest.mark.parametrize("kind", nf_calib.KINDS)
def test_calibrators_are_monotone_single_input_maps(kind) -> None:
    rng = np.random.default_rng(5)
    p = rng.uniform(0.03, 0.97, 800)
    y = (rng.uniform(size=800) < np.clip(0.5 + 1.4 * (p - 0.5), 0.02, 0.98)).astype(float)
    cal = nf_calib.fit_calibrator(kind, p, y)
    out = cal.apply(_grid())
    assert (np.diff(out) >= -1e-12).all()  # ordering of probabilities is preserved
    assert ((out > 0) & (out < 1)).all()
    again = nf_calib.calibrator_from_dict(cal.to_dict()).apply(_grid())
    assert np.array_equal(out, again)  # JSON round trip


def test_calibrator_selection_keeps_none_when_calibrated_and_a_map_when_miscalibrated() -> None:
    rng = np.random.default_rng(11)
    n = 3000
    p = rng.uniform(0.05, 0.95, n)
    folds = rng.integers(0, 8, n)
    y_ok = (rng.uniform(size=n) < p).astype(float)
    cal, rep = nf_calib.select_calibrator(p, y_ok, folds)
    assert cal.kind == "none" and rep["chosen"] == "none"
    over = 1.0 / (1.0 + np.exp(-2.5 * np.log(p / (1 - p))))  # the truth is far sharper than the stated p
    y_bad = (rng.uniform(size=n) < over).astype(float)
    cal2, rep2 = nf_calib.select_calibrator(p, y_bad, folds)
    assert cal2.kind != "none"
    assert rep2["cross_fit_log_loss"][cal2.kind] < rep2["cross_fit_log_loss"]["none"] - 0.0005


def test_prediction_applies_calibrators_and_complements_the_other_side() -> None:
    cal = {"cover": nf_calib.Calibrator("platt", {"a": 0.5, "b": 0.0}), "ml": nf_calib.Calibrator("none")}
    pred = _prediction(3.0, calib=cal)
    home = pred.p_spread("home", -3.5, calibrated=True)
    away = pred.p_spread("away", 3.5, calibrated=True)
    key = f"p_nopush{nf_model.CAL_SUFFIX}"
    assert home[key] + away[key] == pytest.approx(1.0, abs=1e-12)
    assert abs(home[key] - 0.5) < abs(home["p_nopush"] - 0.5)  # slope 0.5 flattens toward 50%


def test_sealed_seasons_are_refused_by_the_fit_pipeline() -> None:
    with pytest.raises(SealedError):
        nf_model.fit_pipeline(None, ModelConfig(), fit_seasons=(2017, 2025))  # type: ignore[arg-type]
    with pytest.raises(SealedError):
        nf_model.fit_pipeline(None, ModelConfig(), predict_seasons=(2024, 2026))  # type: ignore[arg-type]


# ================================================================================================ PIT, no data
def _g(eid, kick, h, a, hs, aws, season=2023):
    return {
        "k": "g",
        "event_id": eid,
        "event_start_utc": kick,
        "season_year": season,
        "week": 1,
        "season_type": "regular-season",
        "status": "completed",
        "is_neutral_site": False,
        "home_team": h,
        "away_team": a,
        "home_team_id": h,
        "away_team_id": a,
        "home_score": hs,
        "away_score": aws,
        "feed_groups": [80],
    }


def _h(eid, kick, h, a):
    return {
        "k": "h",
        "event_id": eid,
        "home_id": h,
        "away_id": a,
        "game_class": "FBS-FBS",
        "neutral": False,
        "start_utc": kick,
    }


def test_prior_season_must_be_fully_admitted_at_the_query_day() -> None:
    recs = []
    for eid, kick, h, a, hs, aws, season in (
        ("a", "2023-09-02T17:00Z", "1", "2", 30, 20, 2023),
        ("b", "2023-12-02T17:00Z", "2", "1", 17, 24, 2023),
        ("c", "2024-09-07T17:00Z", "1", "2", 31, 10, 2024),
    ):
        recs += [_g(eid, kick, h, a, hs, aws, season), _h(eid, kick, h, a)]
    engine = nf_ratings.RatingEngine(Frame.from_records(recs), RatingConfig())
    assert engine.prior_for(2024, "2024-09-07") is not None
    with pytest.raises(nf_ratings.PITError):
        engine.prior_for(2024, "2023-10-01")  # a 2023 game on 2023-12-02 is not admitted yet
    assert engine.prior_for(2023, "2023-12-31") is None  # no 2022 games: no prior, never a guess


def test_half_life_scales_the_team_prior_by_the_mean_recency_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    """T2b declared rule: lambda_p is multiplied by the mean recency weight of the solve's rows, only with a half-life."""
    recs = []
    for eid, kick, h, a, hs, aws in (
        ("a", "2023-09-02T17:00Z", "1", "2", 30, 20),
        ("b", "2023-09-16T17:00Z", "3", "4", 17, 24),
        ("c", "2023-10-14T17:00Z", "1", "3", 31, 10),
        ("d", "2023-11-04T17:00Z", "2", "4", 21, 28),
    ):
        recs += [_g(eid, kick, h, a, hs, aws), _h(eid, kick, h, a)]
    frame = Frame.from_records(recs)
    seen: dict[tuple[str, ...], tuple[float, np.ndarray]] = {}
    real = nf_ratings._solve_group

    def spy(metrics, rows, y, ids, lam, lam_g, prev, kappa):
        seen[tuple(metrics)] = (lam, rows["w"])
        return real(metrics, rows, y, ids, lam, lam_g, prev, kappa)

    monkeypatch.setattr(nf_ratings, "_solve_group", spy)
    day = "2023-11-10"
    games = [g for g in frame.games if g.final]

    def lam_for(cfg: RatingConfig) -> tuple[float, np.ndarray]:
        engine = nf_ratings.RatingEngine(frame, cfg)
        engine.solve_set(2023, day, games, engine.track.view(day), None)
        return seen[("pts",)]

    lam, w = lam_for(RatingConfig(half_life=30.0, lambda_p=4.0))
    assert w.min() < 1.0 < 8 * w.max() and w.max() <= 1.0
    assert lam == pytest.approx(4.0 * float(np.mean(w)))
    assert lam < 4.0
    assert lam_for(RatingConfig(half_life=30.0, lambda_p=4.0, prior_by_mean_weight=False))[0] == 4.0
    flat_lam, flat_w = lam_for(RatingConfig(lambda_p=4.0))
    assert flat_lam == 4.0 and set(flat_w.tolist()) == {1.0}


# ================================================================================================ data tests
FULL = ModelConfig(
    m_eff=True,
    m_to=True,
    fcs_block=True,
    thin=True,
    home_adaptive=True,
    t_pace=True,
    t_level=1.0,
    total_loss="l1",
    dist_family="t",
    cond_scale=True,
    key_numbers=True,
)
RCFG = RatingConfig(class_intercepts=True, half_life=90.0, kappa=0.8)


@pytest.fixture(scope="module")
def snap() -> tuple[list[dict], Frame]:
    if not nf_common.SNAPSHOT.exists():
        pytest.skip("run nf_run.py snapshot")
    records, sha = nf_frame.load_records()
    assert sha == nf_common.read_json(nf_common.MANIFEST)["snapshot_sha256"]
    return records, Frame.from_records(records)


@pytest.fixture(scope="module")
def fitted(snap: tuple[list[dict], Frame]) -> Fit:
    """A real (small) fit on 2017-2019 seasons only: the tests check path equalities, not accuracy."""
    _, frame = snap
    res = nf_model.fit_pipeline(
        FeatureEngine(frame, RCFG),
        FULL,
        fit_seasons=(2017, 2018, 2019),
        predict_seasons=(2016, 2017, 2018, 2019),
    )
    return res.fit


def _sample(frame: Frame) -> list[tuple[str, Game]]:
    out: dict[str, tuple[str, Game]] = {}
    for season in (2018, 2024, 2025, 2026):
        gs = [g for g in frame.games if g.season == season and g.final and g.in_universe]

        def pick(cands: list[Game], label: str, season: int = season) -> None:
            if cands:
                g = cands[len(cands) // 3]
                out.setdefault(g.event_id, (f"{season}:{label}", g))

        pick([g for g in gs if g.week == 1 and g.game_class == "FBS-FCS"], "week1_fcs")
        pick([g for g in gs if g.game_class == "FBS-FBS" and not g.neutral and g.week == 6], "mid")
        pick([g for g in gs if g.neutral and not g.postseason and g.game_class == "FBS-FBS"], "neutral")
        late = gs[int(len(gs) * 0.8) :]
        pick(
            [
                g
                for g in late
                if not g.postseason
                and g.game_class == "FBS-FBS"
                and g.kickoff.astimezone(EASTERN).weekday() == 5
            ],
            "late_saturday",
        )
    return list(out.values())


def _values(pred: nf_model.Prediction) -> dict:
    """Every value-bearing output (the bookkeeping counts n_admitted / max_admitted_kickoff are not outputs)."""
    p = pred.point
    return {
        "base": p.base_margin,
        "adj_fcs": p.adj_fcs,
        "adj_home": p.adj_home,
        "mu_margin": p.mu_margin,
        "mu_total": p.mu_total,
        "min_gp": p.min_gp,
        "params": pred.params,
        "margin_pmf": pred.margin_pmf.tolist(),
        "total_pmf": pred.total_pmf.tolist(),
    }


def _leaky_same_day(h: Game, q: nf_frame.Query, t) -> bool:
    return h.final and h.event_id != q.event_id and h.et <= q.et and h.kickoff < q.kickoff


def test_sample_covers_the_regimes_and_2026_week_one_and_late(snap: tuple[list[dict], Frame]) -> None:
    _, frame = snap
    sample = _sample(frame)
    assert len(sample) >= 12
    assert {g.season for _, g in sample} == {2018, 2024, 2025, 2026}
    assert any(lab == "2026:week1_fcs" for lab, _ in sample)
    assert any(lab == "2026:late_saturday" for lab, _ in sample)


def test_full_model_truncation_game_form_equal_bit_for_bit(
    snap: tuple[list[dict], Frame], fitted: Fit
) -> None:
    """Delete every game and pbp row with et >= et(G) from the raw snapshot, rebuild the frame AND a fresh engine
    (season-final priors, rating solves, base projections, adaptive terms all recomputed in memory) and compare
    every output with ``==``. The fixed coefficients are the pinned part; nothing else is shared."""
    records, frame = snap
    full = Model(FeatureEngine(frame, RCFG), fitted)
    checked = 0
    for label, g in _sample(frame):
        trunc_frame = Frame.from_records(truncate_records(records, g.et))
        assert g.event_id not in trunc_frame.by_id
        cut = Model(FeatureEngine(trunc_frame, RCFG), fitted)
        a, b = full.predict(g.query()), cut.predict(g.query())
        assert a.point == b.point, (
            label
        )  # includes n_admitted and max admitted kickoff: the admitted set is equal
        assert _values(a) == _values(b), label
        assert a.p_home_win() == b.p_home_win()
        assert a.point.mu_margin != 0.0 and a.point.mu_total > 20.0
        checked += 1
    assert checked >= 12


def test_full_model_truncation_row_form_equal_bit_for_bit(
    snap: tuple[list[dict], Frame], fitted: Fit
) -> None:
    records, frame = snap
    full = Model(FeatureEngine(frame, RCFG), fitted)
    saturdays = sorted(
        {
            g.et
            for g in frame.games
            if g.season == 2026
            and date.fromisoformat(g.et).weekday() == 5
            and sum(1 for x in frame.games if x.et == g.et) >= 20
        }
    )
    assert len(saturdays) >= 6
    n_game_time = {}
    for sat in (saturdays[0], saturdays[-3]):
        gs = [g for g in frame.games if g.et == sat and g.final and g.game_class == "FBS-FBS"]
        g = gs[len(gs) // 2]
        d = date.fromisoformat(sat)
        n_game_time[sat] = full.point(g.query()).n_admitted
        for name, day_delta in (("wed", -3), ("sat", 0)):
            t = min(
                datetime(d.year, d.month, d.day, 15, tzinfo=UTC) + timedelta(days=day_delta),
                decision_time(sat),
            )
            trunc = Model(FeatureEngine(Frame.from_records(truncate_records(records, sat, t)), RCFG), fitted)
            a, b = full.predict(g.query(), t), trunc.predict(g.query(), t)
            assert a.point == b.point and _values(a) == _values(b), (sat, name)
            if name == "wed":
                assert a.point.n_admitted < n_game_time[sat]  # rows not final by the row's time are excluded
            else:
                assert a.point.n_admitted == n_game_time[sat]


def test_shared_day_path_equals_the_direct_history_path(snap: tuple[list[dict], Frame], fitted: Fit) -> None:
    """The cached per-day path and the rebuild-from-history_as_of path must give bit-identical outputs at T_G."""
    _, frame = snap
    model = Model(FeatureEngine(frame, RCFG), fitted)

    def same_as_admitted(h: Game, q: nf_frame.Query, t) -> bool:
        return admitted(h, q, t)  # a different function object forces the general path

    for _, g in _sample(frame)[::2]:
        shared = model.predict(g.query())
        direct = model.predict(g.query(), decision_time(g.et), same_as_admitted)
        assert shared.point == direct.point, g.event_id
        assert _values(shared) == _values(direct), g.event_id


def test_full_model_mutation_proof_leaky_admission_and_value_level_perturbation(
    snap: tuple[list[dict], Frame], fitted: Fit
) -> None:
    """The test must be able to see a leak. Value keys only (not the admitted-count bookkeeping). With ridge
    solves the same-day games couple every rating, so a date-only (no lag) admission moves the value."""
    records, frame = snap
    full = Model(FeatureEngine(frame, RCFG), fitted)
    sample = [g for _, g in _sample(frame) if g.season in (2018, 2024)]
    leaky_moved = real_moved = 0
    for g in sample:
        trunc = Model(FeatureEngine(Frame.from_records(truncate_records(records, g.et)), RCFG), fitted)
        t = decision_time(g.et)
        real_moved += int(_values(full.predict(g.query())) != _values(trunc.predict(g.query())))
        leaky_moved += int(
            _values(full.predict(g.query(), t, _leaky_same_day))
            != _values(trunc.predict(g.query(), t, _leaky_same_day))
        )
    assert real_moved == 0 and leaky_moved >= 1
    # Perturb one same-day earlier game's score (+60): the leaky admission moves the value, the real one does not.
    tested = moved_leaky = moved_real = 0
    for g in sample:
        same_day = [
            h
            for h in frame.games
            if h.et == g.et and h.kickoff < g.kickoff and h.final and h.event_id != g.event_id
        ]
        if not same_day or tested >= 3:
            continue
        h = same_day[0]
        bumped = [
            {**r, "home_score": r["home_score"] + 60} if r["k"] == "g" and r["event_id"] == h.event_id else r
            for r in records
        ]
        other = Model(FeatureEngine(Frame.from_records(bumped), RCFG), fitted)
        t = decision_time(g.et)
        moved_leaky += int(
            _values(full.predict(g.query(), t, _leaky_same_day))
            != _values(other.predict(g.query(), t, _leaky_same_day))
        )
        moved_real += int(_values(full.predict(g.query())) != _values(other.predict(g.query())))
        tested += 1
    assert tested == 3 and moved_leaky >= 1 and moved_real == 0


def test_perturbing_own_and_future_scores_changes_nothing_in_the_full_model(
    snap: tuple[list[dict], Frame], fitted: Fit
) -> None:
    records, frame = snap
    full = Model(FeatureEngine(frame, RCFG), fitted)
    for _, g in _sample(frame)[:: max(1, len(_sample(frame)) // 4)]:
        bumped = []
        for r in records:
            if r["k"] == "g" and nf_common.et_date(r["event_start_utc"]) >= g.et:
                r = {**r, "home_score": r["home_score"] + 30, "away_score": r["away_score"] - 3}
            bumped.append(r)
        other = Model(FeatureEngine(Frame.from_records(bumped), RCFG), fitted)
        a, b = full.predict(g.query()), other.predict(g.query())
        assert a.point == b.point and _values(a) == _values(b)


def test_full_model_orientation_and_neutral_symmetry(snap: tuple[list[dict], Frame], fitted: Fit) -> None:
    _, frame = snap
    model = Model(FeatureEngine(frame, RCFG), fitted)
    sample = [g for _, g in _sample(frame) if g.season == 2024]
    neutral = next(g for g in sample if g.neutral)
    q = neutral.query()
    swapped = dataclasses.replace(q, home_id=q.away_id, away_id=q.home_id)
    a, b = model.predict(q), model.predict(swapped)
    assert a.point.mu_margin == -b.point.mu_margin  # exact negation: no nominal-home edge on a neutral site
    assert a.point.mu_total == b.point.mu_total
    assert a.p_home_win() + b.p_home_win() == pytest.approx(1.0, abs=1e-12)
    assert a.margin_pmf[::-1] == pytest.approx(
        b.margin_pmf, abs=1e-12
    )  # mirrored pmf (cond. scale is |mu|-symmetric)
    home_game = next(g for g in sample if not g.neutral and g.game_class == "FBS-FBS")
    q2 = home_game.query()
    sw2 = dataclasses.replace(q2, home_id=q2.away_id, away_id=q2.home_id)
    c, d = model.predict(q2), model.predict(sw2)
    ridx = fitted.heads.margin_names.index("home")
    home_coef = fitted.heads.beta_margin[ridx]
    adj = c.point.adj_home
    assert c.point.mu_margin + d.point.mu_margin == pytest.approx(2 * (home_coef + adj), abs=1e-9)


def test_fit_round_trip_and_feature_checkpoint(snap: tuple[list[dict], Frame], fitted: Fit, tmp_path) -> None:
    _, frame = snap
    again = Fit.from_dict(fitted.to_dict())
    assert again.sha() == fitted.sha()
    engine = FeatureEngine(frame, RCFG)
    games = [g for _, g in _sample(frame)][:5]
    feats = {g.query(): engine.features(g.query()) for g in games}
    path = tmp_path / "feats.jsonl.gz"
    nf_model.dump_features(path, feats)
    loaded = nf_model.load_features(path, {g.event_id: g.query() for g in games})
    assert loaded == feats
    fresh = FeatureEngine(frame, RCFG)
    fresh.preload(loaded)
    assert (
        Model(fresh, fitted).predict(games[0].query()).point
        == Model(engine, fitted).predict(games[0].query()).point
    )
