"""Tests for ncaab-atlas (quick 261128-ncaab-total): pinned spec (LF/CRLF-proof sha), point-in-time box-history cut,
fail-closed NO_CALLs, determinism, probability sanity for all three markets, the read-only slate CLI and the shadow
logger (first row wins, nothing after tip, no scoring). Build only: no 2026-27 outcome is read here.

Run alone (module names are local to scripts/ncaab_research/total_261128):
    pytest tests/research/test_ncaab_atlas_261128.py -o addopts='' -q
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
D = REPO / "scripts" / "ncaab_research" / "total_261128"
if str(D) not in sys.path:
    sys.path.insert(0, str(D))

import fm_common as c
import fm_features as ff
import fm_model as fmm
import fm_shadow_logger as fsl
import predict_slate as ps

T = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)
SPEC = fmm.load_spec()


def game(**kw: object) -> dict:
    g = {"created_at_utc": "2026-11-29T12:00:00Z", "event_start_utc": "2026-11-30T00:00:00Z",
         "history_cut_day": "2026-11-29", "E_total": 146.0, "E_margin": 4.0, "n_min": 6.0, "neutral": 0.0,
         "dso": 27.0, "month": 11, "rest_h": 3.0, "rest_a": 3.0, "line_total": 145.5, "line_spread_home": 3.5}  # fmt: skip
    g.update(kw)
    return g


# ============================================================================================ spec / pin
def test_spec_matches_its_stamp_and_id() -> None:
    assert c.json_sha(fmm.SPEC_PATH) == fmm.SPEC_STAMP.read_text(encoding="utf-8").split()[0]
    assert SPEC["id"] == c.MODEL_ID == "ncaab-atlas"


def test_spec_sha_is_lf_crlf_proof(tmp_path: Path) -> None:
    raw = fmm.SPEC_PATH.read_text(encoding="utf-8")
    p = tmp_path / "crlf.json"
    p.write_bytes(raw.replace("\n", "\r\n").encode())
    assert c.json_sha(p) == c.json_sha(fmm.SPEC_PATH)


def test_spec_tampering_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = json.loads(fmm.SPEC_PATH.read_text(encoding="utf-8"))
    bad["components"]["total"]["prob_a"] = 9.0
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    monkeypatch.setattr(fmm, "SPEC_PATH", p)
    with pytest.raises(SystemExit):
        fmm.load_spec(check=True)


def test_no_served_model_input_unless_the_spec_adopted_it() -> None:
    for m in ("total", "spread"):
        used = fmm.OPTIONAL_SERVED in SPEC["components"][m]["terms"]
        assert used == SPEC["served_model_input"][m]


# ============================================================================================ fail closed / PIT
@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"event_start_utc": "2026-11-29T17:00:00Z"}, "NO_CALL_GAME_STARTED"),
        ({"created_at_utc": "2026-11-29T19:00:00Z"}, "NO_CALL_ROW_AFTER_DECISION"),
        ({"history_cut_day": "2026-11-30"}, "NO_CALL_HISTORY_AFTER_DECISION"),
        ({"history_cut_day": None}, "NO_CALL_NO_HISTORY_CUT"),
        ({"quote_observed_utc": "2026-11-29T18:00:01Z"}, "NO_CALL_QUOTE_AFTER_DECISION"),
    ],
)
def test_pit_violations_are_no_calls_for_every_market(kw: dict, reason: str) -> None:
    out = fmm.predict(game(**kw), T, SPEC)
    for m in c.MARKETS:
        assert out[m]["no_call"] == reason and out[m]["prob"] is None


def test_unrated_team_and_missing_lines_fail_closed() -> None:
    out = fmm.predict(game(E_margin=float("nan"), E_total=float("nan")), T, SPEC)
    assert all(out[m]["no_call"] == "NO_CALL_UNRATED_TEAM" for m in c.MARKETS)
    out = fmm.predict(game(line_total=None, line_spread_home=None), T, SPEC)
    assert out["total"]["no_call"] == out["spread"]["no_call"] == "NO_CALL_NO_LINE"
    assert out["total"]["prob"] is None and out["spread"]["prob"] is None
    # without a line the mean and SD still come from the engine-only component, flagged
    for m in ("total", "spread"):
        assert out[m]["basis"] == "engine_only" and np.isfinite(out[m]["mean"]) and out[m]["sd"] > 0
    eo = SPEC["components"]["total"]["engine_only"]
    assert abs(out["total"]["mean"] - (eo["q0"] + eo["q1"] * 146.0)) < 1e-9
    # moneyline without a spread line falls back to the engine-only fit, flagged
    assert out["moneyline"]["no_call"] is None and out["moneyline"]["basis"] == "engine_only"
    assert 0 < out["moneyline"]["prob"] < 1


def test_called_rows_are_line_anchored_and_finite() -> None:
    out = fmm.predict(game(), T, SPEC)
    for m in c.MARKETS:
        x = out[m]
        assert x["no_call"] is None and x["basis"] == "line_anchored"
        assert all(np.isfinite(x[k]) for k in ("mean", "point", "sd", "prob"))
        assert x["sd"] > 0


def test_box_history_cut_hides_the_cut_day_and_later() -> None:
    """The engine sees only games on days strictly before the query day: a blowout ON the cut day changes nothing."""
    en = c.en
    base = [
        en.Game("2026-11-10", "A", "B", 1.0, 70.0, 68.0),
        en.Game("2026-11-12", "B", "C", 1.0, 66.0, 71.0),
    ]
    conf = {"A": "1", "B": "1", "C": "2"}
    q = {2027: [en.Query("k", "2026-11-14", "A", "C", 1.0)]}
    spec = en.PointsSpec(lam0=5.0, rhos=(0.8,))
    a = en.points_chain({2027: (base, conf)}, q, spec)[0.8]["k"]
    later = [
        *base,
        en.Game("2026-11-14", "A", "C", 1.0, 120.0, 40.0),
        en.Game("2026-11-20", "C", "A", 1.0, 99.0, 50.0),
    ]
    b = en.points_chain({2027: (later, conf)}, q, spec)[0.8]["k"]
    assert a == b
    earlier = [*base, en.Game("2026-11-13", "A", "C", 1.0, 120.0, 40.0)]
    assert (
        en.points_chain({2027: (earlier, conf)}, q, spec)[0.8]["k"] != a
    )  # the day before the cut IS visible


def test_pit_cut_steps_back_when_late_games_had_not_ended() -> None:
    games = [{"day": "2026-11-28", "start": "2026-11-29T03:30:00Z"}]  # 22:30 ET tip, ends 01:30 ET on 11-29
    early = datetime(2026, 11, 29, 5, 30, tzinfo=UTC)  # 00:30 ET: that game had not ended + 3 h
    assert c.fw.pit_cut("2026-11-29", early, ff._Cut(games)) == "2026-11-28"
    late = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)
    assert c.fw.pit_cut("2026-11-29", late, ff._Cut(games)) == "2026-11-29"


def test_rest_uses_only_games_before_the_cut() -> None:
    td = {(2027, "A"): ["2026-11-20", "2026-11-26", "2026-11-28"]}
    assert ff._rest(td, "A", "2026-11-27", "2026-11-29") == 3.0  # 11-28 is on/after the cut: invisible
    assert ff._rest(td, "Z", "2026-11-27", "2026-11-29") == c.REST_CAP


# ============================================================================================ determinism / sanity
def test_predict_is_deterministic() -> None:
    a, b = fmm.predict(game(), T, SPEC), fmm.predict(game(), T, SPEC)
    assert a == b


def grid(market: str) -> pd.DataFrame:
    rows = []
    for dev in np.linspace(-12, 12, 25):
        for n_min in (2.0, 12.0):
            for L in (128.5, 145.5, 162.5) if market == "total" else (-14.5, -3.5, 0.5, 6.5, 18.5):
                rows.append({"market_type": market, "L": L, "E_total": L + dev, "E_margin": L + dev, "n_min": n_min,
                             "neutral": 0.0, "dso": 30.0, "month": 12, "rest_h": 2.0, "rest_a": 4.0})  # fmt: skip
    return pd.DataFrame(rows)


@pytest.mark.parametrize("market", ["total", "spread", "moneyline"])
def test_probabilities_are_finite_and_realistic(market: str) -> None:
    p = fmm.predict_frame(grid(market), SPEC)["prob"].to_numpy(float)
    assert np.isfinite(p).all()
    lo, hi = (0.02, 0.98) if market == "moneyline" else (0.25, 0.75)
    assert p.min() > lo and p.max() < hi


def test_pinned_moneyline_falls_on_both_sides_of_half() -> None:
    p = fmm.predict_frame(grid("moneyline"), SPEC)["prob"].to_numpy(float)
    assert (p > 0.5).any() and (p < 0.5).any()


@pytest.mark.parametrize("market", ["total", "spread"])
def test_pinned_line_probability_follows_the_accepted_terms(market: str) -> None:
    """With an accepted term the probability crosses 50% both ways; with none (the prior-season accuracy gate passed
    nothing) the location IS the line, so P is exactly 50% on every game and the engine has no say at the line."""
    p = fmm.predict_frame(grid(market), SPEC)["prob"].to_numpy(float)
    if SPEC["components"][market]["terms"] or SPEC["components"][market]["intercept"]:
        assert (p > 0.5).any() and (p < 0.5).any()
    else:
        assert np.all(np.abs(p - 0.5) < 1e-12)


@pytest.mark.parametrize("market", ["total", "spread"])
def test_the_location_machinery_can_disagree_with_the_line_both_ways(market: str) -> None:
    """Capability (the research-v1 always-over defect): with a dev term the probability crosses 50% both ways."""
    spec = json.loads(json.dumps(SPEC))
    comp = spec["components"][market]
    comp.update(terms=["dev"], prob_a=0.0, prob_b=[2.0], point_q0=0.0, point_beta=[0.5])
    p = fmm.predict_frame(grid(market), spec)["prob"].to_numpy(float)
    assert (p > 0.52).any() and (p < 0.48).any()


def test_moneyline_is_monotone_in_the_spread_line() -> None:
    g = pd.DataFrame([{"market_type": "moneyline", "L": L, "E_total": 145.0, "E_margin": L, "n_min": 12.0,
                       "neutral": 0.0, "dso": 40.0, "month": 12, "rest_h": 3.0, "rest_a": 3.0}
                      for L in np.linspace(-20, 20, 41)])  # fmt: skip
    p = fmm.predict_frame(g, SPEC)["prob"].to_numpy(float)
    assert np.all(np.diff(p) > 0) and p[0] < 0.1 and p[-1] > 0.9 and abs(p[20] - 0.5) < 0.1


# ============================================================================================ slate CLI / logger
def test_manual_slate_never_opens_the_ledger(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("ledger touched")

    monkeypatch.setattr(ps.fw, "load_ledger_rows", boom)
    monkeypatch.setattr(ps, "ledger_neutral", boom)

    def fake_points(pts: list, spec: dict, opt_in: bool, parity: bool = False) -> pd.DataFrame:
        return pd.DataFrame([{"key": p["key"], "history_cut_day": "2026-11-29", "E_total": 150.0, "E_margin": 5.0,
                              "n_min": 7.0, "rest_h": 3.0, "rest_a": 2.0, "dso": 27.0, "month": 11,
                              "neutral": 0.0, "no_call": None} for p in pts])  # fmt: skip

    monkeypatch.setattr(ps.ff, "build_points", fake_points)
    assert ps.main(["--at", "2026-11-29T18:00:00Z", "--game", "150,2,0,2026-11-30T00:00:00Z,145.5,3.5"]) == 0
    out = capsys.readouterr().out
    assert "ncaab-atlas" in out and "P(over)" in out and "P(home wins)" in out


def test_shadow_logger_first_row_wins_and_skips_started_games(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    games = [{"event_id": "e1"}, {"event_id": "e2"}]
    starts = {"e1": (T + timedelta(hours=2)).isoformat(), "e2": (T - timedelta(minutes=1)).isoformat()}
    probe = {"p": 0.55}

    def fake_predict(gs: list, t: datetime, opt_in: bool, parity: bool = False) -> pd.DataFrame:
        return pd.DataFrame([{"event_id": g["event_id"], "home_team": "H", "away_team": "A",
                              "start_utc": starts[g["event_id"]], "market": m, "line": 1.0, "mean": 1.0, "point": 1.0,
                              "sd": 1.0, "prob": probe["p"], "basis": "line_anchored", "no_call": None,
                              "history_cut_day": "2026-11-29", "n_min": 5.0, "rows": {"slug": None}}
                             for g in gs for m in c.MARKETS])  # fmt: skip

    monkeypatch.setattr(fsl.ps, "slate_games", lambda *_a: games)
    monkeypatch.setattr(fsl.ps, "predict_games", fake_predict)
    monkeypatch.setattr(
        fsl, "engine", lambda df, _g, _t: df.assign(engine_mean=1.0, engine_sd=1.0, engine_prob=0.5)
    )
    log = tmp_path / "log.jsonl"
    fsl.run(T, log, tmp_path, True)
    rows = c.read_jsonl(log)
    assert len(rows) == 3 and {r["event_id"] for r in rows} == {"e1"}  # e2 had started: never written
    probe["p"] = 0.40
    fsl.run(T, log, tmp_path, True)
    rows2 = c.read_jsonl(log)
    assert len(rows2) == 3 and all(r["prob"] == 0.55 for r in rows2)  # first row wins, nothing overwritten
    text = json.dumps(rows2)
    assert not any(k in text for k in ("actual", "won", "pnl", "ask", "edge", "bet"))  # predictions only


# ============================================================================================ comparison (fm_compare)
import fm_compare as fc


def test_compare_read_refuses_without_outcome_opt_in() -> None:
    with pytest.raises(SystemExit):
        fc.main(["read"])


def test_compare_one_read_guard(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    fc.append_read_line("abc", log)
    assert fc.read_logged("abc", log)
    with pytest.raises(SystemExit):
        fc.append_read_line("abc", log)  # the second read for the same addendum is refused
    fc.append_read_line("def", log)  # a different addendum is a different read


@pytest.mark.needs_data("data/research/ncaab_market/total_261128/compare_atlas_frame.parquet")
def test_compare_guard_refuses_an_uncommitted_or_changed_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if not fc.ADD.exists():
        pytest.skip("addendum not pinned yet")
    assert fc.guard(git=None) == c.json_sha(fc.ADD)
    with pytest.raises(SystemExit):
        fc.guard(git=lambda _a: False)  # not committed clean -> refused
    bad = tmp_path / "add.json"
    d = json.loads(fc.ADD.read_text(encoding="utf-8"))
    d["primary_family"]["K"] = 99
    bad.write_text(json.dumps(d), encoding="utf-8")
    monkeypatch.setattr(fc, "ADD", bad)
    with pytest.raises(SystemExit):
        fc.guard(git=None)  # differs from its stamp


def test_score_market_arithmetic() -> None:
    y = pd.DataFrame({"game_day": ["d1", "d1", "d2"], "actual_total": [150.0, 140.0, 160.0], "line_home": [145.5] * 3,
                      "mu": [148.0, 148.0, 148.0], "scale": [17.0] * 3, "dist": ["normal"] * 3, "p_served": [0.6] * 3,
                      "atlas_point": [145.5] * 3, "atlas_sd": [17.0] * 3, "atlas_prob": [0.5] * 3})  # fmt: skip
    r = fc.score_market(y, "total")
    assert abs(r["served"]["mae"] - (2 + 8 + 12) / 3) < 1e-12
    assert abs(r["atlas"]["mae"] - (4.5 + 5.5 + 14.5) / 3) < 1e-12
    assert abs(r["served"]["bias"] - (2 - 8 + 12) / 3) < 1e-12
    assert r["primary"]["point"] < 0  # served closer on average -> negative = atlas worse
    assert abs(r["atlas"]["line_event_brier"] - 0.25) < 1e-12


# ============================================================================================ PnL study (fm_pnl)
import fm_pnl as fpn


def test_pnl_read_refuses_without_outcome_opt_in() -> None:
    with pytest.raises(SystemExit):
        fpn.main(["read"])


def test_pnl_one_read_guard(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    fpn.append_read_line("abc", log)
    with pytest.raises(SystemExit):
        fpn.append_read_line("abc", log)


def test_pnl_grading_orientation_and_price() -> None:
    """grade_pick on the priced line: home covers +3.5 (expected home margin) iff it wins by 4+; push pays 0."""
    x = pd.DataFrame({"pick_id": ["a", "b", "c", "d"], "market_type": ["spread", "spread", "total", "total"],
                      "game_day": ["d1"] * 4, "price_line": [3.5, 3.5, 140.0, 140.5], "pts_home": [80, 80, 70, 70],
                      "pts_away": [76, 77, 70, 71], "side_X": [1.0, -1.0, 1.0, -1.0], "ask_X": [0.5, 0.5, 0.5, 0.5],
                      "price_basis": ["real_ask"] * 4})  # fmt: skip
    g = fpn.grade(x, "X")
    assert g["won"].tolist()[:2] == [1.0, 1.0]  # home by 4 covers 3.5; home by 3 -> away covers
    assert np.isnan(g["won"].iloc[2]) and g["pnl"].iloc[2] == 0.0  # 140 on 140 is a push
    assert g["won"].iloc[3] == 0.0  # under 140.5 loses on 141
    assert abs(g["pnl"].iloc[0] - (1 / (0.5 + 0.07 * 0.25) - 1)) < 1e-12
    assert abs(g["cost"].iloc[0] - 0.5175) < 1e-12


# ============================================================================================ improved engine (spec 2)
import fm_engine_freeze as fez


def test_engine_spec_pin_and_supersedes() -> None:
    s2 = fez.load_spec2(check=True)
    assert s2["id"] == "ncaab-atlas"
    assert s2["supersedes"]["spec_sha256"] == c.json_sha(
        fmm.SPEC_PATH
    )  # the old pin stays on disk, unchanged
    for k in ("total", "spread"):
        assert s2["components"][k] == SPEC["components"][k]  # line-anchored components unchanged


def test_engine_ridge_predict_is_finite_and_monotone_in_engine() -> None:
    s2 = fez.load_spec2()
    cols = s2["engine_only_ridge"]["inputs"]
    base = {k: np.nan for k in cols}
    rows = []
    for e in (-10.0, 0.0, 10.0):
        r = dict(base)
        r.update(E_total=145.0 + e, E_margin=e, n_min=10.0, n_h=10.0, n_a=10.0, neutral=0.0, dso=40.0, month=12,
                 rest_h=3.0, rest_a=3.0)  # fmt: skip
        rows.append(r)
    d = pd.DataFrame(rows)
    for m in ("spread", "total"):
        mean, sd = fez.engine_ridge_predict(s2, m, d)
        assert np.isfinite(mean).all() and (sd > 0).all()
        assert mean[2] > mean[0]


def test_shadow_logger_no_line_key_is_relogged_once_a_line_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state = {"line": None}

    def fake_predict(gs: list, t: datetime, opt_in: bool, parity: bool = False) -> pd.DataFrame:
        has = state["line"] is not None
        return pd.DataFrame([{"event_id": "e1", "home_team": "H", "away_team": "A", "start_utc": (T + timedelta(hours=3)).isoformat(),
                              "market": "total", "line": state["line"], "mean": 140.0, "point": 140.0, "sd": 17.0,
                              "prob": 0.5 if has else None, "basis": "line_anchored" if has else "engine_only",
                              "no_call": None if has else "NO_CALL_NO_LINE", "history_cut_day": "2026-11-29",
                              "n_min": 5.0, "rows": {}}])  # fmt: skip

    monkeypatch.setattr(fsl.ps, "slate_games", lambda *_a: [{"event_id": "e1"}])
    monkeypatch.setattr(fsl.ps, "predict_games", fake_predict)
    monkeypatch.setattr(
        fsl, "engine", lambda df, _g, _t: df.assign(engine_mean=141.0, engine_sd=17.0, engine_prob=0.47)
    )
    log = tmp_path / "log.jsonl"
    fsl.run(T, log, tmp_path, True)
    fsl.run(T, log, tmp_path, True)  # still no line: not logged twice
    assert len(c.read_jsonl(log)) == 1
    state["line"] = 145.5
    fsl.run(T, log, tmp_path, True)  # line now known: the probability row is logged
    fsl.run(T, log, tmp_path, True)  # and then the key is closed
    rows = c.read_jsonl(log)
    assert len(rows) == 2 and rows[1]["prob"] == 0.5 and rows[1]["engine_prob"] == 0.47
