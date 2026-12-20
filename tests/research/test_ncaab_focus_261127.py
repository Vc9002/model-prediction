"""Tests for the NCAAB focus work (quick 261127-ncaab-focus): research-model spec determinism and LF/CRLF-proof pin,
point-in-time / fail-closed prediction, bet-rule and scoring arithmetic, the one-read guard (with a mutation proof),
shadow-logger idempotency / no-overwrite / no-post-tip rows, daily-report refusals and buyer fee arithmetic.

Run alone (module names such as ``common`` / ``model`` are local to scripts/ncaab_research/focus_261127):
    pytest tests/research/test_ncaab_focus_261127.py -o addopts='' -q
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
F = REPO / "scripts" / "ncaab_research" / "focus_261127"
if str(F) not in sys.path:
    sys.path.insert(0, str(F))

import buyer_results as br
import compare
import daily_report as dr
import focus_common as c
import model
import shadow_logger as sl

T = datetime(2026, 11, 28, 18, 0, tzinfo=UTC)


# ============================================================================================ spec / pin
def test_spec_is_deterministic_and_matches_its_stamp() -> None:
    a, b = model.build_spec(), model.build_spec()
    assert c.canonical_sha(a) == c.canonical_sha(b)
    assert model.spec_sha() == model.SPEC_STAMP.read_text(encoding="utf-8").split()[0]
    assert c.canonical_sha(a) == model.spec_sha()  # the committed spec is exactly what build_spec produces


def test_content_sha_ignores_crlf(tmp_path: Path) -> None:
    obj = {"b": [1, 2.5, None], "a": "x"}
    p1, p2 = tmp_path / "lf.json", tmp_path / "crlf.json"
    c.write_json(p1, obj)
    p2.write_bytes(p1.read_bytes().replace(b"\n", b"\r\n"))
    assert p1.read_bytes() != p2.read_bytes()
    assert c.json_sha(p1) == c.json_sha(p2)
    assert b"\r" not in p1.read_bytes()


def test_rule_pin_matches_stamp_and_spec() -> None:
    pin = c.read_json(compare.PIN_PATH)
    assert compare.pin_sha() == compare.PIN_STAMP.read_text(encoding="utf-8").split()[0]
    assert pin["model_spec_sha256"] == model.spec_sha()
    assert pin["K_rule"] == sum(len(model.rule_grid(m)) for m in c.MARKETS)


# ============================================================================================ PIT / fail closed
def _row(**kw) -> dict:
    r = {
        "market_type": "total",
        "created_at_utc": (T - timedelta(hours=2)).isoformat(),
        "event_start_utc": (T + timedelta(hours=2)).isoformat(),
        "game_day": "2026-11-28",
        "history_cut_day": "2026-11-28",
        "quote_observed_utc": (T - timedelta(minutes=5)).isoformat(),
    }
    r.update(kw)
    return r


def test_pit_check_refuses_every_post_decision_input() -> None:
    assert model.pit_check(_row(), T) is None
    assert (
        model.pit_check(_row(created_at_utc=(T + timedelta(seconds=1)).isoformat()), T)
        == "NO_CALL_ROW_AFTER_DECISION"
    )
    assert model.pit_check(_row(event_start_utc=T.isoformat()), T) == "NO_CALL_GAME_STARTED"
    assert model.pit_check(_row(history_cut_day="2026-11-29"), T) == "NO_CALL_FEATURES_AFTER_DECISION"
    assert model.pit_check(_row(quote_observed_utc=(T + timedelta(minutes=1)).isoformat()), T) == (
        "NO_CALL_QUOTE_AFTER_DECISION"
    )


def test_predict_returns_no_call_for_a_started_game() -> None:
    out = model.predict(_row(event_start_utc=(T - timedelta(minutes=1)).isoformat()), T)
    assert out["total"]["no_call"] == "NO_CALL_GAME_STARTED" and out["total"]["prob"] is None


def test_predict_frame_fails_closed_on_unrated_and_missing_line() -> None:
    d = pd.DataFrame([
        {"market_type": "total", "game_day": "2026-11-28", "line_home": 145.5, "mu": 150.0, "scale": 18.0,
         "dist": "normal", "neutral": False, "rated": False},
        {"market_type": "moneyline", "game_day": "2026-11-28", "mu": 4.0, "L": None, "p_served": 0.6, "neutral": False},
    ])  # fmt: skip
    out = model.predict_frame(d)
    assert out["no_call_r"].tolist() == ["NO_CALL_UNRATED_FEATURES", "NO_CALL_NO_PIT_SPREAD_LINE"]
    assert out["p_r"].isna().all()


def test_moneyline_m6_is_monotone_in_the_line() -> None:
    d = pd.DataFrame([{"market_type": "moneyline", "game_day": "2026-11-28", "mu": 3.0, "L": L, "p_served": 0.6,
                       "neutral": False} for L in (-10.0, 0.0, 10.0)])  # fmt: skip
    p = model.predict_frame(d)["p_r"].to_numpy(float)
    assert np.all(np.isfinite(p)) and p[0] < p[1] < p[2]


# ============================================================================================ rule arithmetic
def test_apply_rule_needs_a_finite_ask_and_picks_the_better_side() -> None:
    r = {"t": 0.0, "band": "all", "cap": None}
    p = np.array([0.60, 0.60, 0.40, 0.515])
    ah = np.array([0.50, np.nan, 0.50, 0.50])
    aa = np.array([0.50, np.nan, 0.50, 0.50])
    s = model.apply_rule(r, p, ah, aa, np.array(["d"] * 4))
    assert s["side"].tolist() == [1.0, 0.0, -1.0, 0.0]  # no ask -> never a bet; 51.5% < 50c + 1.75c fee
    fee = 0.07 * 0.5 * 0.5
    assert s["edge_after_fee"][0] == pytest.approx(0.60 - 0.50 - fee)


def test_apply_rule_threshold_band_and_daily_cap() -> None:
    p = np.array([0.70, 0.66, 0.62, 0.58])
    a = np.array([0.50, 0.50, 0.30, 0.50])
    other = np.full(4, 0.99)
    day = np.array(["x", "x", "x", "x"])
    assert model.apply_rule({"t": 0.1, "band": "all", "cap": None}, p, a, other, day)["side"].tolist() == [
        1,
        1,
        1,
        0,
    ]
    assert model.apply_rule({"t": 0.0, "band": "35_65", "cap": None}, p, a, other, day)["side"].tolist() == [
        1,
        1,
        0,
        1,
    ]
    capped = model.apply_rule({"t": 0.0, "band": "all", "cap": 2}, p, a, other, day)["side"]
    # the cap keeps the two largest edges after fee: 0.62 at 30c (+0.30) and 0.70 at 50c (+0.18)
    assert capped.tolist() == [1, 0, 1, 0]


def test_day_record_and_paired_daily_arithmetic() -> None:
    t = pd.DataFrame({"day": ["d", "d", "d"], "game": ["g1", "g2", "g3"], "decision_ts": [0.0, 1.0, 2.0],
                      "tip_ts": [10.0, 10.0, 10.0], "edge": [0.05, 0.05, 0.05], "won": [1.0, 0.0, np.nan],
                      "ask": [0.5, 0.5, 0.5], "units_rule": [1.0, 1.0, 1.0]})  # fmt: skip
    t["pnl_unit"] = c.core.pnl_per_unit(t["won"].to_numpy(), t["ask"].to_numpy())
    rec = dr.day_record("d", "s", "r", "flat", t, "units_rule")
    win = 1 / (0.5 + 0.07 * 0.25) - 1
    assert rec["bets"] == 2 and rec["wins"] == 1 and rec["losses"] == 1  # the push is not a graded bet
    assert rec["pnl_u"] == pytest.approx(win - 1.0)
    pd_ = compare.paired_daily(np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.0]))
    assert pd_["mean"] == pytest.approx(2.0) and pd_["ci95"][0] > 0


def test_buyer_fee_is_recovered_from_net_pnl() -> None:
    loss = {"status": "settled", "result": "loss", "cost_usd": 5.712, "pnl_usd": -5.902, "shares": 11.2}
    win = {"status": "settled", "result": "win", "cost_usd": 8.1781, "pnl_usd": 8.2219, "shares": 16.69}
    assert br.fee_of(loss) == pytest.approx(0.19)
    assert br.fee_of(win) == pytest.approx(0.29)
    assert br.fee_of({**loss, "settlement_source": "manual_sell"}) is None


# ============================================================================================ one-read guard
def test_one_read_guard_refuses_a_second_read(tmp_path: Path) -> None:
    log = tmp_path / "read_log.jsonl"
    compare.append_read_line("abc", "w", log)
    assert compare.read_logged("abc", log)
    with pytest.raises(SystemExit):
        compare.append_read_line("abc", "w", log)


def test_one_read_guard_mutation_proof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the read-logged check disabled the second read goes through: the refusal is what the test pins."""
    log = tmp_path / "read_log.jsonl"
    compare.append_read_line("abc", "w", log)
    monkeypatch.setattr(compare, "read_logged", lambda sha, path=None: False)
    compare.append_read_line("abc", "w", log)
    assert len(c.read_jsonl(log)) == 2


def test_guard_refuses_a_changed_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compare, "pin_sha", lambda: "0" * 64)
    with pytest.raises(SystemExit):
        compare.guard(git=None)


def test_guard_passes_on_the_committed_pin() -> None:
    assert compare.guard(git=None) == compare.pin_sha()


# ============================================================================================ shadow logger
def _live_frame(tip: datetime) -> pd.DataFrame:
    return pd.DataFrame([{
        "event_id": "E1", "market_type": "total", "pick_id": "P1", "event_start_utc": tip.isoformat(),
        "decision_utc": T.isoformat(), "game_day": "2026-11-28", "home_team": "A", "away_team": "B",
        "model_id": "ncaab-total-v6", "served_created_at_utc": (T - timedelta(hours=1)).isoformat(),
        "selection": "over", "neutral": False, "p_r": 0.52, "p_served": 0.6,
    }])  # fmt: skip


def test_logger_is_idempotent_and_never_rewrites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "shadow_log.jsonl"
    monkeypatch.setattr(sl, "build_live", lambda t, a, b: _live_frame(T + timedelta(hours=3)))
    monkeypatch.setattr(sl, "bets_for", lambda d, pin: {})
    first = sl.run(Path("x"), Path("y"), False, log, now=T, clock=lambda: T)
    before = log.read_bytes()
    second = sl.run(Path("x"), Path("y"), False, log, now=T + timedelta(minutes=30), clock=lambda: T)
    assert len(first) == 1 and second == []
    assert log.read_bytes() == before  # the past row is byte-identical: append-only, no overwrite
    assert c.read_jsonl(log)[0]["decision_utc"] == T.isoformat()


def test_logger_never_writes_a_row_after_tip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "shadow_log.jsonl"
    tip = T + timedelta(minutes=1)
    monkeypatch.setattr(sl, "build_live", lambda t, a, b: _live_frame(tip))
    monkeypatch.setattr(sl, "bets_for", lambda d, pin: {})
    out = sl.run(Path("x"), Path("y"), False, log, now=T, clock=lambda: tip)
    assert out == [] and not log.exists()


def test_live_keys_use_only_rows_created_before_t_and_untipped_games() -> None:
    base = {
        "model_id": "ncaab-total-v6",
        "market_type": "total",
        "market_quote_provenance": "archived_two_sided_bbo",
    }
    rows = [
        {**base, "pick_id": "a", "event_id": "1", "created_at_utc": (T - timedelta(hours=2)).isoformat(),
         "event_start_utc": (T + timedelta(hours=1)).isoformat()},
        {**base, "pick_id": "b", "event_id": "1", "created_at_utc": (T + timedelta(minutes=1)).isoformat(),
         "event_start_utc": (T + timedelta(hours=1)).isoformat()},
        {**base, "pick_id": "c", "event_id": "2", "created_at_utc": (T - timedelta(hours=2)).isoformat(),
         "event_start_utc": (T - timedelta(minutes=1)).isoformat()},
    ]  # fmt: skip
    keys = sl.live_keys(rows, set(), T)
    assert [k["pick_id"] for k in keys] == ["a"]


# ============================================================================================ daily report
def test_daily_report_refuses_read_window_future_and_missing_days(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit):
        dr.check_day("2026-11-26", dry_run=False)  # inside the read window
    monkeypatch.setattr(c, "et_today", lambda: "2026-11-28")
    with pytest.raises(SystemExit):
        dr.check_day("2026-11-28", dry_run=False)  # not over
    with pytest.raises(SystemExit):
        dr.check_day("2026-11-27", dry_run=True)  # dry runs are for reproduction on read days only
    monkeypatch.setattr(c, "et_today", lambda: "2099-01-01")
    with pytest.raises(SystemExit):
        dr.check_day("2098-12-30", dry_run=False)  # no local box directory


def test_daily_report_append_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dr, "REPORT", tmp_path / "r.jsonl")
    rec = {"date": "2026-11-27", "section": "s", "rule": "r", "sizing": "flat", "bets": 1, "staked_u": 1.0,
           "pnl_u": 0.5, "wins": 1, "losses": 0}  # fmt: skip
    assert dr.append([rec]) == 1
    assert dr.append([rec]) == 0
    cum = dr.cumulative(dr.stored())
    assert cum["rules"][0]["units_net"] == pytest.approx(0.5)
    json.dumps(c.clean(cum))


def test_cumulative_handles_a_full_scored_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """score_day output carries _accuracy and _coverage records with no bets: cumulative must skip them."""
    monkeypatch.setattr(dr, "REPORT", tmp_path / "r.jsonl")
    day = [
        {"date": "2026-11-27", "section": "research_vs_served", "rule": "total:research_fixed_rule", "sizing": "flat",
         "bets": 2, "staked_u": 2.0, "pnl_u": -0.5, "wins": 1, "losses": 1},
        {"section": "_accuracy", "rule": "total", "sizing": "-", "date": "2026-11-27", "market": "total",
         "withheld": "addendum-4 W3", "n_games": 30},
        {"section": "_accuracy", "rule": "spread", "sizing": "-", "date": "2026-11-27", "market": "spread", "n": 3,
         "sum_abs_err_served": 30.0, "sum_abs_err_research": 27.0, "n_binary": 3, "sum_brier_served": 0.75,
         "sum_brier_research": 0.72},
        {"date": "2026-11-27", "section": "_coverage", "rule": "shadow_log", "sizing": "-", "logged_rows": 0},
    ]  # fmt: skip
    assert dr.append(day) == 4 and dr.append(day) == 0
    cum = dr.cumulative(dr.stored())
    assert [r["rule"] for r in cum["rules"]] == ["total:research_fixed_rule"]
    assert "total" not in cum["accuracy"] and cum["accuracy"]["spread"]["mae_research"] == pytest.approx(9.0)
    assert "research_fixed_rule" in dr.render(cum)


@pytest.mark.needs_data("data/research/ncaab_market/focus_261127/frame_le_20261126.parquet")
def test_predict_called_path_equals_the_frame() -> None:
    """predict() on one called decision point of the gate frame returns the frame's own research probability."""
    import gate

    df = pd.read_parquet(gate.FRAME_PATH)
    for m in ("spread", "total", "moneyline"):
        row = df[(df["role"] == "point") & (df["market_type"] == m) & df["p_r"].notna()].iloc[0].to_dict()
        t = c.fw.parse_utc(row["event_start_utc"]) - timedelta(minutes=1)
        out = model.predict(row, t)[m]
        assert out["no_call"] is None
        assert out["prob"] == pytest.approx(float(row["p_r"]), abs=1e-12)
        assert out["mean"] == pytest.approx(float(row["mu_r"]), abs=1e-9)


# ============================================================================================ full cohort
def test_full_cohort_csv_drops_nothing() -> None:
    import fullcohort as fc

    s = pd.read_csv(fc.CSV)
    cov = c.read_json(fc.COVERAGE)
    for co, v in cov["cohorts"].items():
        x = s[s["cohort"] == co]
        settled = x[x["row_status"] == "settled_d1_game"]
        assert len(settled) == cov["settled_games_d1_vs_d1"]  # every settled D1 game, served row or not
        assert settled["espn_event_id"].astype(str).is_unique
        assert int(x["has_served_row"].sum()) == v["served_earliest_rows"]  # every served row, matched or not
        assert int(settled["has_served_row"].sum()) == v["settled_d1_games_with_served_row"]


@pytest.mark.needs_data("data/research/ncaab_market/focus_261127/full/full_frame.parquet")
def test_full_cohort_one_read_guard(tmp_path: Path) -> None:
    import fullcohort as fc

    assert fc.guard(git=None) == fc.add_sha()
    log = tmp_path / "log.jsonl"
    fc.append_read_line("x", log)
    with pytest.raises(SystemExit):
        fc.append_read_line("x", log)


def test_every_game_rule_bets_every_priced_game_and_grades_correctly() -> None:
    import fullcohort as fc

    d = pd.DataFrame({
        "pick_id": ["a", "b", "c"], "market_type": ["total"] * 3, "game_day": ["d"] * 3, "espn_event_id": ["1", "2", "3"],
        "decision_ts": [0.0, 1.0, 2.0], "tip_ts": [9.0] * 3, "model_uncertainty": [np.nan] * 3,
        "p": [0.40, 0.55, 0.50], "ah": [0.50, 0.50, np.nan], "aa": [0.50, 0.50, np.nan],
        "line_home": [140.5, 140.5, 140.5], "actual_total": [130.0, 150.0, 150.0], "actual_margin": [0.0] * 3,
    })  # fmt: skip
    t = fc.bets(d, fc.EVERY, "p", "ah", "aa", "line_home")
    assert t["pick_id"].tolist() == ["a", "b"]  # no ask, no bet; otherwise always a bet
    assert t["side"].tolist() == [-1.0, 1.0] and t["won"].tolist() == [1.0, 1.0]
    assert fc.binary(np.array([150.0, 130.0, 140.0]), np.array([140.5, 140.5, 140.0])).tolist()[:2] == [
        1.0,
        0.0,
    ]


def test_acc_block_arithmetic() -> None:
    import fullcohort as fc

    d = pd.DataFrame({"market_type": ["spread"] * 2, "game_day": ["d1", "d2"], "actual_margin": [10.0, -4.0],
                      "line_home": [3.0, 3.0], "mu": [6.0, 0.0], "p_served": [0.6, 0.45], "mu_r": [8.0, -2.0],
                      "p_r": [0.55, 0.48]})  # fmt: skip
    a = fc.acc_block(d)
    assert a["served_all"]["mae"] == pytest.approx(4.0) and a["same_games"]["research_mae"] == pytest.approx(
        2.0
    )
    assert a["same_games"]["served_brier"] == pytest.approx(((0.6 - 1) ** 2 + 0.45**2) / 2)
