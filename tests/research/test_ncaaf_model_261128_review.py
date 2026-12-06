"""Tests added by the independent-review fixes of the NCAAF research model (quick 261128-64i, T2 part b-2a).

Run alone, never with the whole suite:
    pytest tests/research/test_ncaaf_model_261128_review.py -o addopts='' -q -rs

Everything here is data-free (synthetic frames, tmp files): the sealed-season guards and the per-model adaptive cache
must be provable without the snapshot.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "ncaaf_research" / "model_261128"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import nf_calib
import nf_fit
import nf_lines
import nf_model
import nf_pregame
import numpy as np
from nf_common import SealedError
from nf_frame import Frame, decision_time
from nf_lines import Close
from nf_model import DistFit, FeatureEngine, Fit, HeadFit, Model, ModelConfig, NoCall
from nf_ratings import ClassTrack, PITError, RatingConfig


# ================================================================================================ synthetic frame
def _recs(eid, kick, home, away, hs, aws, cls, season=2023, neutral=False):
    return [
        {
            "k": "g",
            "event_id": eid,
            "event_start_utc": kick,
            "season_year": season,
            "week": 1,
            "season_type": "regular-season",
            "status": "completed",
            "is_neutral_site": neutral,
            "home_team": home,
            "away_team": away,
            "home_team_id": home,
            "away_team_id": away,
            "home_score": hs,
            "away_score": aws,
            "feed_groups": [80],
        },
        {
            "k": "h",
            "event_id": eid,
            "home_id": home,
            "away_id": away,
            "game_class": cls,
            "neutral": neutral,
            "start_utc": kick,
        },
    ]


def _season_frame() -> Frame:
    """2023 only: six FBS teams ("1".."6"), four FCS teams ("11".."14"), FBS-FBS, FCS-FCS and FBS-FCS games on
    Saturdays 2023-09-02 .. 2023-10-28 with varied scores (so a head change moves the FBS-FCS residuals)."""
    rng = np.random.default_rng(3)
    recs: list[dict] = []
    n = 0
    start = datetime(2023, 9, 2, 17, tzinfo=UTC)
    for wk in range(8):
        kick = (start + timedelta(days=7 * wk)).strftime("%Y-%m-%dT%H:%MZ")
        fbs = list(rng.permutation(["1", "2", "3", "4", "5", "6"]))
        fcs = list(rng.permutation(["11", "12", "13", "14"]))
        pairs = [
            (fbs[0], fbs[1], "FBS-FBS"),
            (fbs[2], fcs[0], "FBS-FCS"),
            (fbs[3], fcs[1], "FBS-FCS"),
            (fcs[2], fcs[3], "FCS-FCS"),
        ]
        for h, a, cls in pairs:
            n += 1
            hs, aws = int(rng.integers(10, 45)), int(rng.integers(0, 35))
            recs += _recs(f"e{n}", kick, h, a, hs, aws, cls)
    # the query game (FBS home vs FCS away) on 2023-11-04
    recs += _recs("q1", "2023-11-04T17:00Z", "5", "13", 38, 7, "FBS-FCS")
    return Frame.from_records(recs)


def _fit(frame_cfg: ModelConfig, margin_betas: list[float]) -> Fit:
    names = nf_model.margin_names(frame_cfg)
    assert len(names) == len(margin_betas)
    heads = HeadFit(names, margin_betas, nf_model.total_names(frame_cfg), [20.0, 0.4], 0, 0)
    return Fit(frame_cfg, RatingConfig(), heads, DistFit("normal", False, [2.8], 0.0, None, [2.8], 0.0))


FCS_BLOCK = ModelConfig(fcs_block=True, fcs_k=1)


# ================================================================================================ finding 1
def test_adaptive_terms_belong_to_the_model_not_to_the_shared_day_state() -> None:
    """Two Models with the same switches but different head coefficients on ONE engine must each get the terms their
    own heads imply, whatever the build order (a DayState is shared by every Model built on one FeatureEngine)."""
    frame = _season_frame()
    q = frame.by_id["q1"].query()
    fit_a = _fit(FCS_BLOCK, [0.5, 3.0, 0.0, 2.0])
    fit_b = _fit(FCS_BLOCK, [1.5, -3.0, 0.1, 2.0])

    def alone(fit: Fit) -> tuple[float, float]:
        eng = FeatureEngine(frame, RatingConfig())
        return Model(eng, fit).adaptive(eng.context(q))

    want_a, want_b = alone(fit_a), alone(fit_b)
    assert want_a != want_b  # the heads really change the adaptive term
    for order in ((fit_a, fit_b), (fit_b, fit_a)):
        eng = FeatureEngine(frame, RatingConfig())
        models = [Model(eng, f) for f in order]
        got = {id(m.fit): m.adaptive(eng.context(q)) for m in models}
        assert got[id(fit_a)] == want_a
        assert got[id(fit_b)] == want_b
    # the same Model asked twice reads its own cache
    eng = FeatureEngine(frame, RatingConfig())
    m = Model(eng, fit_a)
    assert m.adaptive(eng.context(q)) == m.adaptive(eng.context(q)) == want_a


# ================================================================================================ finding 5
def test_context_refuses_a_decision_time_after_the_games_decision_day() -> None:
    frame = _season_frame()
    q = frame.by_id["q1"].query()
    eng = FeatureEngine(frame, RatingConfig())
    t_g = decision_time(q.et)
    eng.context(q, t_g)  # T == T_G is the standard path
    eng.context(q, t_g - timedelta(hours=20))  # an earlier row time is allowed
    with pytest.raises(PITError):
        eng.context(q, t_g + timedelta(hours=6))
    with pytest.raises(PITError):
        eng.features(q, t_g + timedelta(seconds=1))
    with pytest.raises(PITError):
        Model(eng, _fit(FCS_BLOCK, [0.5, 3.0, 0.0, 2.0])).point(q, t_g + timedelta(days=1))


# ================================================================================================ finding 4 and 2a
def _prediction(calib=None) -> nf_model.Prediction:
    point = nf_model.Point("x", 2024, "2024-10-05", "FBS-FBS", False, 5, 4.0, 0.0, 0.0, 4.0, 52.0, 0, 0, "")
    mp = nf_model.margin_pmf_matrix(np.array([4.0]), np.array([15.0]), "normal", 0.0, None)[0]
    tp = nf_model.total_pmf_matrix(np.array([52.0]), np.array([13.0]), "normal", 0.0)[0]
    return nf_model.Prediction(point, {}, mp, tp, calib or {})


def test_selection_and_side_must_be_one_of_the_two_labels() -> None:
    pred = _prediction()
    for bad in ("Home", "HOME", "", "h", "away ", None):
        with pytest.raises(ValueError):
            pred.p_spread(bad, -3.5)  # type: ignore[arg-type]
    for bad in ("Over", "OVER", "", "o", "push", None):
        with pytest.raises(ValueError):
            pred.p_total(bad, 52.5)  # type: ignore[arg-type]
    assert pred.p_spread("away", 3.5)["p_nopush"] + pred.p_spread("home", -3.5)["p_nopush"] == pytest.approx(
        1.0
    )
    assert pred.p_total("under", 52.5)["p_nopush"] + pred.p_total("over", 52.5)["p_nopush"] == pytest.approx(
        1.0
    )


def test_raw_probabilities_are_primary_and_calibrated_fields_are_labelled() -> None:
    cal = {
        "ml": nf_calib.Calibrator("platt", {"a": 0.5, "b": 0.0}),
        "cover": nf_calib.Calibrator("platt", {"a": 0.5, "b": 0.0}, [0.40, 0.60]),
    }
    pred = _prediction(cal)
    row = pred.row()
    assert row["p_home_win"] == pred.p_home_win(False)  # unsuffixed = raw
    assert row[f"p_home_win{nf_model.CAL_SUFFIX}"] == pred.p_home_win(True)
    assert row[f"p_home_win{nf_model.CAL_SUFFIX}"] != row["p_home_win"]
    assert "p_home_win_raw" not in row
    raw = pred.p_spread("home", -3.5)
    assert set(raw) == {"p_win", "p_push", "p_nopush"}  # no calibrated key unless asked
    out = pred.p_spread("home", -3.5, calibrated=True)
    assert out["p_nopush"] == raw["p_nopush"]
    assert f"p_nopush{nf_model.CAL_SUFFIX}" in out and "p_nopush_cal" not in out
    # the raw cover probability of this prediction lies inside [0.40, 0.60]? the flag must say what the range says
    inside = 0.40 <= raw["p_nopush"] <= 0.60
    assert out[f"cal_in_fitted_range{nf_model.CAL_SUFFIX}"] is inside
    far = _prediction(cal).p_spread("home", -30.5, calibrated=True)  # raw p far outside [0.40, 0.60]
    assert far[f"cal_in_fitted_range{nf_model.CAL_SUFFIX}"] is False


# ================================================================================================ finding 2b/2c, 3
def test_calibrator_fit_range_and_in_fitted_range_round_trip() -> None:
    rng = np.random.default_rng(4)
    p = rng.uniform(0.30, 0.60, 400)
    y = (rng.uniform(size=400) < p).astype(float)
    cal = nf_calib.fit_calibrator("beta", p, y)
    assert cal.fit_range == [float(p.min()), float(p.max())]
    assert cal.in_fitted_range(0.45) is True
    assert cal.in_fitted_range(0.80) is False and cal.in_fitted_range(0.10) is False
    assert nf_calib.calibrator_from_dict(cal.to_dict()).fit_range == cal.fit_range
    assert list(cal.in_fitted_range(np.array([0.2, 0.45, 0.9]))) == [False, True, False]
    legacy = nf_calib.calibrator_from_dict({"kind": "platt", "params": {"a": 1.0, "b": 0.0}})
    assert (
        legacy.fit_range is None and legacy.in_fitted_range(0.5) is False
    )  # unknown = outside (fail closed)
    assert "fit_range" not in legacy.to_dict()


def test_bound_hits_name_the_parameters_on_a_fit_bound() -> None:
    one_sided = nf_calib.Calibrator("beta", {"a": 0.0, "b": 0.931, "c": -0.635})
    assert [h.split("=")[0] for h in one_sided.bound_hits()] == ["a"]
    assert nf_calib.Calibrator("beta", {"a": 0.397, "b": 0.0, "c": 0.302}).bound_hits()[0].startswith("b=0")
    assert nf_calib.Calibrator("beta", {"a": 0.9, "b": 1.1, "c": 0.1}).bound_hits() == []
    assert nf_calib.Calibrator("platt", {"a": 1e-6, "b": 0.2}).bound_hits()
    assert nf_calib.Calibrator("isotonic", {"x": [0.1], "y": [0.2]}).bound_hits() == []


def test_selection_reports_the_constant_baseline_and_strict_mode_rejects_a_map_that_loses_to_it() -> None:
    rng = np.random.default_rng(
        13
    )  # seed picked so a map is chosen (the raw p is far worse) yet loses to the constant
    n = 2400
    p = rng.uniform(0.02, 0.98, n)
    folds = rng.integers(0, 12, n)
    y_noise = (rng.uniform(size=n) < 0.5).astype(float)  # the stated p carries no information at all
    cal, rep = nf_calib.select_calibrator(p, y_noise, folds)
    assert cal.kind != "none"  # a flat map still beats the (badly overconfident) raw p by far
    assert rep["constant_cross_fit_log_loss"] == pytest.approx(0.6931, abs=0.01)
    assert rep["ln2"] == pytest.approx(np.log(2.0))
    assert rep["beats_constant"] is False and rep["fit_range"] == cal.fit_range
    with pytest.raises(nf_calib.CalibrationRejected):
        nf_calib.select_calibrator(p, y_noise, folds, strict=True)
    # a genuinely informative map beats the constant and strict mode lets it through
    sharp = 1.0 / (1.0 + np.exp(-2.5 * np.log(p / (1 - p))))
    y_bad = (rng.uniform(size=n) < sharp).astype(float)
    cal2, rep2 = nf_calib.select_calibrator(p, y_bad, folds, strict=True)
    assert cal2.kind != "none" and rep2["beats_constant"] is True


def test_baseline_check_requires_beating_both_the_cross_fit_base_rate_and_a_flat_half() -> None:
    ln2 = float(np.log(2.0))
    cover_map = nf_calib.baseline_check(
        0.6940, 0.6946
    )  # the D3 cover beta: beats the cross-fit base rate, loses to ln 2
    assert cover_map == {"beats_cross_fit_constant": True, "beats_ln2": False, "beats_constant": False}
    assert nf_calib.baseline_check(0.6905, 0.6933)["beats_constant"] is True  # the D3 over beta
    assert nf_calib.baseline_check(0.7138, 0.6946)["beats_constant"] is False  # the raw cover probability
    between = nf_calib.baseline_check(
        ln2 + 0.001, ln2 + 0.003
    )  # a score between ln 2 and the cross-fit base rate
    assert (between["beats_cross_fit_constant"], between["beats_ln2"], between["beats_constant"]) == (
        True,
        False,
        False,
    )


def test_strict_mode_also_rejects_a_map_that_only_beats_the_cross_fit_base_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(13)
    n = 2400
    p = rng.uniform(0.02, 0.98, n)
    folds = rng.integers(0, 12, n)
    y = (rng.uniform(size=n) < 0.5).astype(
        float
    )  # same data as the noise test: the chosen map scores about ln 2
    monkeypatch.setattr(nf_calib, "constant_cross_fit_log_loss", lambda y_, f_: 0.90)  # base rate above ln 2
    cal, rep = nf_calib.select_calibrator(p, y, folds)
    assert cal.kind != "none"
    assert (
        rep["beats_cross_fit_constant"] is True
        and rep["beats_ln2"] is False
        and rep["beats_constant"] is False
    )
    with pytest.raises(nf_calib.CalibrationRejected):
        nf_calib.select_calibrator(p, y, folds, strict=True)


def test_strict_selection_turns_a_rejected_map_into_none_not_the_next_best_kind() -> None:
    rng = np.random.default_rng(13)  # the same noise data as the rejection test above
    n = 2400
    p = rng.uniform(0.02, 0.98, n)
    folds = rng.integers(0, 12, n)
    y_noise = (rng.uniform(size=n) < 0.5).astype(float)
    free, free_rep = nf_calib.select_calibrator(p, y_noise, folds)
    assert free.kind != "none" and free_rep["beats_constant"] is False
    cal, rep = nf_calib.select_calibrator_strict(p, y_noise, folds)
    assert (
        cal.kind == "none" and rep["chosen"] == "none"
    )  # none, whatever the second-best kind would have been
    assert rep["strict_rejected"]["kind"] == free.kind
    sr = rep["strict_rejected"]
    assert not (sr["beats_cross_fit_constant"] and sr["beats_ln2"])  # it lost to at least one baseline
    assert rep["strict_rejected"]["cross_fit_log_loss"] == pytest.approx(
        free_rep["cross_fit_log_loss"][free.kind]
    )
    assert cal.fit_range == [float(p.min()), float(p.max())]
    # the report describes the map that is actually used (none): its own baseline verdict, not the rejected map's
    assert (
        rep["beats_constant"] is False
    )  # the raw p is overconfident on noise: it loses to the constants too
    np.testing.assert_array_equal(cal.apply(p), p)
    # an informative map passes unchanged and reports no rejection
    sharp = 1.0 / (1.0 + np.exp(-2.5 * np.log(p / (1 - p))))
    y_good = (rng.uniform(size=n) < sharp).astype(float)
    cal2, rep2 = nf_calib.select_calibrator_strict(p, y_good, folds)
    ref, _ = nf_calib.select_calibrator(p, y_good, folds)
    assert cal2.kind == ref.kind != "none" and rep2["strict_rejected"] is None
    assert cal2.to_dict() == ref.to_dict()


def test_calibration_rejected_carries_the_selection_report() -> None:
    rng = np.random.default_rng(13)
    n = 2400
    p = rng.uniform(0.02, 0.98, n)
    folds = rng.integers(0, 12, n)
    y = (rng.uniform(size=n) < 0.5).astype(float)
    with pytest.raises(nf_calib.CalibrationRejected) as info:
        nf_calib.select_calibrator(p, y, folds, strict=True)
    assert info.value.report["chosen"] != "none" and "cross_fit_log_loss" in info.value.report


def test_platt_with_a_clamped_slope_refits_the_intercept_to_the_base_rate() -> None:
    rng = np.random.default_rng(8)
    n = 3000
    p = rng.uniform(0.50, 0.95, n)  # logit(p) is not centred, so a stale intercept would be visibly off
    y = (rng.uniform(size=n) < np.clip(0.75 - 0.9 * (p - 0.72), 0.02, 0.98)).astype(float)  # falls with p
    cal = nf_calib.fit_calibrator("platt", p, y)
    assert cal.params["a"] == pytest.approx(1e-6)  # the unconstrained slope was negative: clamped
    base = float(np.log(y.mean() / (1.0 - y.mean())))
    assert cal.params["b"] == pytest.approx(base, abs=1e-9)
    out = cal.apply(np.linspace(0.5, 0.95, 20))
    assert (np.diff(out) >= -1e-12).all() and out.mean() == pytest.approx(y.mean(), abs=1e-4)


# ================================================================================================ finding 8
def test_l1_fit_is_the_median_and_ridge_is_the_mean_under_skewed_noise() -> None:
    rng = np.random.default_rng(1)
    n = 40000
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    noise = rng.exponential(1.0, n)  # mean 1, median ln 2
    y = 3.0 + 2.0 * x[:, 1] + noise
    ridge = nf_model.ridge(x, y, 1e-9, free=[0], centered=True)
    l1 = nf_model.l1_fit(x, y, 1e-9, free=[0], centered=True)
    assert ridge[0] == pytest.approx(4.0, abs=0.03)  # intercept absorbs the noise mean
    assert l1[0] == pytest.approx(3.0 + np.log(2.0), abs=0.03)  # ... or the noise median
    assert ridge[0] - l1[0] > 0.25
    assert ridge[1] == pytest.approx(2.0, abs=0.03) and l1[1] == pytest.approx(2.0, abs=0.03)


def test_load_closes_refuses_sealed_seasons_and_drops_later_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "espn_lines.jsonl"
    rows = [
        {"event_id": "a", "season_year": 2024, "selected": {"home_spread_line": -7.0, "total_line": 45.5}},
        {"event_id": "b", "season_year": 2025, "selected": {"home_spread_line": -3.0, "total_line": 50.5}},
        {"event_id": "c", "season_year": 2026, "selected": {"home_spread_line": 1.0, "total_line": 40.5}},
        {"event_id": "d", "season_year": "2025", "selected": {"home_spread_line": 2.0, "total_line": 41.5}},
        {"event_id": "e", "season_year": None, "selected": {"home_spread_line": 2.0, "total_line": 41.5}},
        {"event_id": "f", "season_year": 2023, "selected": {"home_spread_line": None, "total_line": 47.0}},
        {"event_id": "g", "season_year": 2023, "selected": {"home_spread_line": None, "total_line": None}},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(nf_lines, "ESPN_LINES", path)
    for sealed in (2025, 2026, 2030):
        with pytest.raises(PermissionError):
            nf_lines.load_closes(sealed)
    closes, sha = nf_lines.load_closes(2024)
    assert set(closes) == {
        "a",
        "f",
    }  # 2025/2026 dropped, non-int and missing seasons dropped, empty rows dropped
    assert closes["a"] == Close(-7.0, 45.5) and closes["f"] == Close(None, 47.0)
    assert len(sha) == 64
    assert set(nf_lines.load_closes(2023)[0]) == {"f"}


def _bundle(rows):
    """Minimal stand-in for nf_fit.Bundle: pmfs are point masses given by (margin or total -> mass)."""
    mp = np.zeros((len(rows), 2 * nf_model.K_MAX + 1))
    tp = np.zeros((len(rows), nf_model.T_MAX + 1))
    for i, r in enumerate(rows):
        for m, w in r["mpmf"].items():
            mp[i, nf_model.KEY_OFFSET + m] = w
        for t, w in r["tpmf"].items():
            tp[i, t] = w
    return SimpleNamespace(
        games=[SimpleNamespace(event_id=r["id"]) for r in rows],
        mpmf=mp,
        tpmf=tp,
        margin=np.array([float(r["margin"]) for r in rows]),
        total=np.array([float(r["total"]) for r in rows]),
        season=np.array([2024] * len(rows)),
    )


def test_contract_arrays_orientation_matches_a_hand_computed_example() -> None:
    """Independent of the model code: the home spread line L is negative for a home favourite; the home side covers
    when margin + L > 0 (pushes at 0 and is dropped); the over wins when total > line."""
    two_way = {10: 0.6, -3: 0.4}  # P(home margin = +10) = 0.6, P(margin = -3) = 0.4
    totals = {50: 0.7, 40: 0.3}
    rows = [
        {"id": "g0", "mpmf": two_way, "tpmf": totals, "margin": 10, "total": 40},  # L -7: wins at +10 only
        {
            "id": "g1",
            "mpmf": two_way,
            "tpmf": totals,
            "margin": -3,
            "total": 50,
        },  # L +3: -3 + 3 = 0 push, dropped
        {"id": "g2", "mpmf": two_way, "tpmf": totals, "margin": -3, "total": 50},  # L -3: loses
        {
            "id": "g3",
            "mpmf": {7: 0.5, 1: 0.5},
            "tpmf": totals,
            "margin": 1,
            "total": 40,
        },  # L -7: 50% push at +7
    ]
    closes = {
        "g0": Close(-7.0, 45.5),
        "g1": Close(3.0, None),
        "g2": Close(-3.0, 40.0),
        "g3": Close(-7.0, 50.0),
    }
    out = nf_fit.contract_arrays(_bundle(rows), closes)
    cover, over = out["cover"], out["over"]
    # g0: P(margin > 7) = 0.6, no push. g1 pushes in the outcome (dropped). g2: P(margin > 3) = 0.6.
    # g3: win P(margin > 7) = 0, push P(margin = 7) = 0.5 -> no-push probability 0 / 0.5 = 0.
    assert cover["idx"].tolist() == [0, 2, 3]
    assert cover["p"].tolist() == pytest.approx([0.6, 0.6, 0.0])
    assert cover["y"].tolist() == [1.0, 0.0, 0.0]  # g0 10 - 7 > 0; g2 -3 - 3 < 0; g3 1 - 7 < 0
    # over: g0 line 45.5: P(total > 45.5) = 0.7; g2 line 40: win 0.7, push 0.3 -> 1.0; g3 line 50: win 0, push 0.7 -> 0
    assert over["idx"].tolist() == [0, 2, 3]
    assert over["p"].tolist() == pytest.approx([0.7, 1.0, 0.0])
    assert over["y"].tolist() == [0.0, 1.0, 0.0]  # g0 40 < 45.5; g2 50 > 40; g3 40 < 50
    assert cover["line"].tolist() == [-7.0, -3.0, -7.0]


def test_v5_replay_parser_drops_sealed_and_malformed_seasons_before_reading_any_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = {
        "event_id": "a",
        "season": 2024,
        "raw_margin": 3.0,
        "raw_total": 50.0,
        "margin": 2.0,
        "total": 51.0,
    }
    lines = [
        json.dumps(good),
        json.dumps({"event_id": "b", "season": 2025}),  # no value fields: reading one would raise KeyError
        json.dumps({"event_id": "c", "season": 2026, "raw_margin": "not a number"}),
        json.dumps({"event_id": "d", "season": "2024", "raw_margin": 1.0}),  # not an int season
        json.dumps({"event_id": "e", "raw_margin": 1.0}),  # no season
        json.dumps({"event_id": "f", "season": True, "raw_margin": 1.0}),
    ]
    path = tmp_path / "v5_replay_rows.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(nf_fit, "REPLAY", path)
    out = nf_fit.load_v5_replay()
    assert set(out) == {"a"}  # b/c sealed, d/e/f malformed seasons (a bool is not a season)
    assert out["a"]["raw_margin"] == 3.0


def test_paired_gain_matches_a_direct_computation_and_refuses_different_games() -> None:
    rng = np.random.default_rng(9)
    before = {"event_ids": [str(i) for i in range(200)], "margin_abs_err": rng.uniform(0, 20, 200).tolist()}
    after = {
        "event_ids": before["event_ids"],
        "margin_abs_err": (np.array(before["margin_abs_err"]) - 0.5 + rng.normal(0, 2, 200)).tolist(),
    }
    got = nf_fit.paired_gain(before, after, "margin_abs_err")
    d = np.array(before["margin_abs_err"]) - np.array(after["margin_abs_err"])
    assert got["gain"] == pytest.approx(d.mean()) and got["se"] == pytest.approx(d.std(ddof=1) / np.sqrt(200))
    assert got["bootstrap_ci95"][0] < got["gain"] < got["bootstrap_ci95"][1]
    assert nf_fit.paired_gain(before, after, "margin_abs_err") == got  # seeded: reproducible
    with pytest.raises(RuntimeError):
        nf_fit.paired_gain(before, {**after, "event_ids": after["event_ids"][::-1]}, "margin_abs_err")


# ================================================================================================ finding 9
def test_outcome_carrying_game_lists_are_sealed_but_queries_are_not() -> None:
    recs = _recs("p1", "2024-09-07T17:00Z", "1", "2", 30, 20, "FBS-FBS", season=2024)
    recs += _recs("s1", "2025-09-06T17:00Z", "1", "3", 17, 24, "FBS-FBS", season=2025)
    recs += _recs("s2", "2026-09-05T17:00Z", "2", "4", 10, 3, "FBS-FBS", season=2026)
    frame = Frame.from_records(recs)
    assert [g.event_id for g in nf_model.universe_games(frame, [2024])] == ["p1"]
    for sealed in ([2025], [2026], [2024, 2025]):
        with pytest.raises(SealedError):
            nf_model.universe_games(frame, sealed)
    qs = nf_model.universe_queries(frame, [2025, 2026])
    assert {q.event_id for q in qs} == {"s1", "s2"}
    assert not any(hasattr(q, "home_score") or hasattr(q, "away_score") for q in qs)


# ================================================================================================ item 10(b)
def test_pregame_query_resolves_class_from_admitted_history_and_fails_closed() -> None:
    frame = _season_frame()
    track = ClassTrack.from_batches(frame.admission_batches())
    view = track.view("2023-11-04")
    assert nf_pregame.resolve_game_class(view, "1", "2") == "FBS-FBS"
    assert nf_pregame.resolve_game_class(view, "11", "12") == "FCS-FCS"
    assert nf_pregame.resolve_game_class(view, "5", "13") == "FBS-FCS"
    assert nf_pregame.resolve_game_class(view, "13", "5") == "FBS-FCS"  # the label is unordered
    with pytest.raises(NoCall, match="NO_CALL_UNKNOWN_TEAM_CLASS"):
        nf_pregame.resolve_game_class(view, "5", "999")  # no admitted game: never a guess
    early = track.view("2023-09-02")  # nothing is admitted yet on the opening day
    with pytest.raises(NoCall):
        nf_pregame.resolve_game_class(early, "1", "2")

    ev = {
        "event_id": "u1",
        "event_start_utc": "2023-11-04T20:00Z",
        "home_id": "5",
        "away_id": "13",
        "neutral_site": False,
    }
    q = nf_pregame.pregame_query(ev, view, season=2023, week=10, postseason=False)
    assert (q.event_id, q.et, q.game_class, q.neutral, q.home_id, q.away_id) == (
        "u1",
        "2023-11-04",
        "FBS-FCS",
        False,
        "5",
        "13",
    )
    for bad, code in (
        ({**ev, "neutral_site": None}, "NO_CALL_NEUTRAL_UNKNOWN"),
        ({k: v for k, v in ev.items() if k != "neutral_site"}, "NO_CALL_NEUTRAL_UNKNOWN"),
        ({**ev, "neutral_site": "false"}, "NO_CALL_NEUTRAL_UNKNOWN"),
        ({**ev, "event_start_utc": "garbage"}, "NO_CALL_NO_KICKOFF"),
        ({**ev, "away_id": None}, "NO_CALL_NO_TEAM_ID"),
        ({**ev, "away_id": "5"}, "NO_CALL_NO_TEAM_ID"),
        ({**ev, "away_id": "999"}, "NO_CALL_UNKNOWN_TEAM_CLASS"),
    ):
        with pytest.raises(NoCall, match=code):
            nf_pregame.pregame_query(bad, view, season=2023, week=10, postseason=False)
