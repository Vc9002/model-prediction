"""Tests for the NCAAB daily-profit rerun (quick 261127-daily-ncaab): sizing parity with the served code, buyer
caps, daily statistics, rule application, the dev-day split guard, and the one-read guard. Synthetic except the
src sizing functions and the committed pin."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
D = REPO / "scripts" / "ncaab_research" / "daily_261127"
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
    REPO / "scripts" / "ncaab_research" / "forward_261127",
    REPO / "scripts" / "ncaab_research" / "challenger_261127",
    REPO / "scripts" / "ncaab_research" / "inv_calibration_261127",
    D,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


core = _load("ncaab_daily_core_261127", D / "core.py")
daily = _load("ncaab_daily_261127", D / "daily.py")


# ============================================================================================ sizing parity
def _src_chain(p: float, edge: float, ask: float, unc: float) -> float:
    """The served chain through the real src functions: model dynamic units, then ledger._edge_sized_units."""
    from model_prediction.pricing import implied_probability
    from model_prediction.units import edge_scaled_units

    # decimal 1/ask -> American odds, as the ledger stores them (rounded to an integer)
    dec = 1.0 / ask
    am = round((dec - 1) * 100) if dec >= 2 else round(-100 / (dec - 1))
    u = 1.0
    if edge > 0.035:
        u = round(min(2.0, max(1.0, 1.0 + (edge - 0.035) * (2.0 - 1.0) / (0.08 - 0.035))), 2)
    cap = 1.0 if p >= 0.80 else None
    if cap is not None:
        u = min(u, cap)
    if u > 0 and u != 1.0:
        units = u
    else:
        units = edge_scaled_units(p, unc, am)
        if units <= 1.0 and max(0.0, p - implied_probability(am)) > 0.01:
            units = round(1.0 + min(1.0, max(0.0, p - implied_probability(am)) / 0.08), 2)
    if cap is not None:
        units = min(units, cap)
    return units


@pytest.mark.parametrize("ask", [0.30, 0.45, 0.50, 0.52, 0.60, 0.75])
@pytest.mark.parametrize("edge", [0.0, 0.012, 0.03, 0.036, 0.05, 0.08, 0.15])
def test_ledger_units_match_src_chain(ask, edge):
    p = min(0.99, ask + edge)
    got = core.ledger_units(p, edge, ask, 0.04)
    want = _src_chain(p, edge, ask, 0.04)
    # core prices the fallback at the exact ask; the ledger at its rounded American odds. On 3,152 real ledger
    # rows the difference was <= 0.13U (mean 0.001U), so allow 0.15U here
    assert abs(got - want) <= 0.15


def test_ledger_units_high_probability_cap():
    assert core.ledger_units(0.85, 0.10, 0.75, 0.04) == 1.0


def test_buyer_scale_endpoints():
    assert core.buyer_scale(0.035) == pytest.approx(0.5)
    assert core.buyer_scale(0.12) == pytest.approx(1.0)
    assert core.buyer_scale(0.30) == pytest.approx(1.0)
    assert core.buyer_scale(0.0) == pytest.approx(0.5)


def test_buyer_game_cap_shared_across_markets():
    # three 2U bets on one game at max edge: 2 + 2 + the 1U room left
    st = core.buyer_stakes(
        [2, 2, 2], [0.12] * 3, ["g", "g", "g"], ["d"] * 3, [1, 2, 3], [100, 100, 100], [0, 0, 0]
    )
    assert st.tolist() == pytest.approx([2.0, 2.0, 1.0])


def test_buyer_daily_loss_stop_counts_only_ended_games():
    tip, h = 0.0, 3600.0
    # 10 losing 1U bets settle at tip + 3 h; a bet decided before that still buys, one after does not
    units = [1.0] * 12
    edge = [0.12] * 12
    games = [f"g{i}" for i in range(12)]
    dec = [0.0] * 10 + [2 * h, 4 * h]
    tips = [tip] * 10 + [5 * h, 5 * h]
    pnl = [-1.0] * 12
    st = core.buyer_stakes(units, edge, games, ["d"] * 12, dec, tips, pnl)
    assert st[10] == pytest.approx(1.0)
    assert st[11] == 0.0


def test_pnl_per_unit_fee_and_push():
    p = core.pnl_per_unit([1, 0, np.nan], [0.5, 0.5, 0.5])
    assert p[0] == pytest.approx(1 / (0.5 + 0.07 * 0.25) - 1)
    assert p[1] == -1.0 and p[2] == 0.0


# ============================================================================================ daily stats
def test_day_stats_counts_and_streak():
    ser = [
        {"date": "a", "bets": 2, "staked": 2, "pnl": 1.0},
        {"date": "b", "bets": 0, "staked": 0, "pnl": 0.0},
        {"date": "c", "bets": 1, "staked": 1, "pnl": -1.0},
        {"date": "d", "bets": 1, "staked": 1, "pnl": -0.5},
    ]
    s = core.day_stats(ser, resamples=200)
    assert s["bet_days"] == 3 and s["days"] == 4
    assert s["pct_positive_bet_days"] == pytest.approx(100 / 3)
    assert s["pct_positive_all_days"] == pytest.approx(25.0)
    assert s["longest_losing_streak_days"] == 2
    assert s["max_drawdown"] == pytest.approx(1.5)
    assert s["worst_day"] == -1.0


def test_p_positive_day_and_days_needed():
    assert core.p_positive_day(1, 0.6, 0.9) == pytest.approx(0.6)
    assert core.p_positive_day(2, 0.5, 0.9) == pytest.approx(0.25)
    n = core.days_needed(2.0, 0.5)
    assert n == pytest.approx(((1.959964 + 0.841621) * 4) ** 2, rel=1e-3)


def test_holm_monotone():
    assert core.holm([0.01, 0.04, None, 0.03]) == pytest.approx([0.03, 0.06, None, 0.06])


# ============================================================================================ rules
def _frame(market: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pick_id": ["a", "b", "c"],
            "market_type": market,
            "selection": ["home", "away", "home"],
            "game_day": ["2026-11-22"] * 3,
            "espn_event_id": ["1", "2", "3"],
            "decision_ts": [0.0, 1.0, 2.0],
            "tip_ts": [10.0, 10.0, 10.0],
            "ask": [0.40, 0.55, 0.70],
            "ask_home_over": [0.50, 0.48, 0.52],
            "ask_away_under": [0.52, 0.54, 0.50],
            "p_served": [0.60, 0.40, 0.50],
            "line_home": [-3.5, 2.5, 140.5],
            "model_uncertainty": [0.04] * 3,
        }
    )


def test_rule_sides_spread_picks_better_side_and_threshold():
    d = _frame("spread")
    r = {"market": "spread", "source": "served", "t": 0.0, "cap": None, "price": "all"}
    s = daily.rule_sides(d, r)
    # row a: home 0.60 - 0.5175; row b: away 0.60 - (0.54 + fee); row c: 0.50 vs 0.52 / 0.50 -> away -0.0175 < 0
    assert s["side"].tolist() == [1.0, -1.0, 0.0]
    r2 = dict(r, t=0.05)
    assert daily.rule_sides(d, r2)["side"].tolist() == [1.0, 0.0, 0.0]
    r3 = dict(r, cap=0.06)
    assert daily.rule_sides(d, r3)["side"].tolist() == [0.0, -1.0, 0.0]


def test_rule_sides_moneyline_served_side_and_price_band():
    d = _frame("moneyline")
    d["p_served"] = [0.60, 0.30, 0.80]  # home p; row b's served side is away (0.70 vs ask 0.55)
    r = {"market": "moneyline", "source": "served", "t": 0.0, "cap": None, "price": "all"}
    assert daily.rule_sides(d, r)["side"].tolist() == [1.0, -1.0, 1.0]
    r2 = dict(r, price="35_65")
    assert daily.rule_sides(d, r2)["side"].tolist() == [1.0, -1.0, 0.0]


def test_rule_grid_size_is_pinned():
    g = daily.rule_grid()
    assert len(g) == 5 * 6 + 5 * 6 + 2 * 3 * 2 * 2 == 84
    assert len({r["id"] for r in g}) == len(g)


# ============================================================================================ guards
def test_dev_join_never_reaches_test_days(monkeypatch):
    seen = {}

    def fake_index(last_day):
        seen["last_day"] = last_day
        return {}

    monkeypatch.setattr(daily.fw, "index_final_scores", fake_index)
    df = pd.DataFrame(
        {
            "game_day": ["2026-11-20", "2026-11-22"],
            "espn_event_id": ["1", "2"],
            "home_team": ["A", "B"],
            "away_team": ["C", "D"],
        }
    )
    j = daily.join_days(df, daily.DEV_LAST, True)
    assert seen["last_day"] == daily.DEV_LAST
    assert (j["game_day"] <= daily.DEV_LAST).all() and len(j) == 1


def test_join_refuses_without_opt_in(monkeypatch):
    monkeypatch.setattr(daily.fw, "index_final_scores", lambda last_day: {})
    df = pd.DataFrame(
        {"game_day": ["2026-11-20"], "espn_event_id": ["1"], "home_team": ["A"], "away_team": ["C"]}
    )
    with pytest.raises(SystemExit):
        daily.join_days(df, daily.DEV_LAST, False)


def test_one_read_guard(tmp_path):
    log = tmp_path / "read_log.jsonl"
    daily.append_read_line("abc", log)
    assert daily.read_logged("abc", log)
    with pytest.raises(SystemExit):
        daily.append_read_line("abc", log)


def test_one_read_guard_fails_when_removed(tmp_path, monkeypatch):
    """Mutation check by monkeypatch only: with the logged-read check disabled a second read would pass, so
    the guard test above is what catches a removed guard."""
    log = tmp_path / "read_log.jsonl"
    daily.append_read_line("abc", log)
    monkeypatch.setattr(daily, "read_logged", lambda sha, path=None: False)
    daily.append_read_line("abc", log)  # no refusal once the guard is gone
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2


def test_read_refuses_without_opt_in():
    import argparse

    with pytest.raises(SystemExit):
        daily.cmd_read(argparse.Namespace(allow_test_outcomes=False))


def test_pin_verifies_if_present():
    if not daily.ADD_PATH.exists():
        pytest.skip("pin not written yet")
    stamp = daily.ADD_STAMP.read_text(encoding="utf-8").split()[0]
    assert daily.add_sha() == stamp
    add = json.loads(daily.ADD_PATH.read_text(encoding="utf-8"))
    assert add["K_rule"] == len(daily.rule_grid())
    assert set(add["confirm_family"]["members"]) >= set(add["pinned_picks"])


@pytest.mark.needs_data("data/research/ncaab_market/daily_261127/inputs_2027.parquet")
def test_guard_refuses_uncommitted_pin(monkeypatch):
    if not daily.ADD_PATH.exists():
        pytest.skip("pin not written yet")
    with pytest.raises(SystemExit):
        daily.guard(git=lambda args: False)


# ============================================================================================ scoreboard
sb = _load("ncaab_daily_scoreboard_261127", D / "scoreboard.py")


def test_scoreboard_refuses_read_window_and_unfinished_days(monkeypatch):
    with pytest.raises(SystemExit):
        sb.score_day("2026-11-26", Path("x"), Path("y"))
    monkeypatch.setattr(sb, "et_today", lambda: "2026-11-28")
    with pytest.raises(SystemExit):
        sb.score_day("2026-11-28", Path("x"), Path("y"))


def test_scoreboard_dry_run_only_on_dev_days():
    with pytest.raises(SystemExit):
        sb.score_day("2026-11-22", Path("x"), Path("y"), dry_run=True)


def test_scoreboard_append_is_idempotent(tmp_path):
    p = tmp_path / "sb.jsonl"
    recs = [{"date": "2026-11-27", "rule": "r", "sizing": "flat", "bets": 1}]
    assert sb.append(recs, p) == 1
    assert sb.append(recs, p) == 0
    assert len(p.read_text(encoding="utf-8").splitlines()) == 1


def test_scoreboard_refuses_unmatched_keys(monkeypatch):
    monkeypatch.setattr(sb, "build_day", lambda day, db, rt: (pd.DataFrame({"x": [1]}), {"unmatched": 2}))
    with pytest.raises(SystemExit):
        sb.score_day(daily.DEV_LAST, Path("x"), Path("y"), dry_run=True)


# ============================================================================================ players (addendum-2)
pl = _load("ncaab_daily_players_261127", D / "players.py")


def _rec(season, day, eid, team, opp, starters, mins_extra=()):
    players = [{"athlete_id": a, "minutes": 30, "starter": True} for a in starters]
    players += [{"athlete_id": a, "minutes": 10, "starter": False} for a in mins_extra]
    side = {"team_id": team, "player_box_available": True, "players": players}
    other = {
        "team_id": opp,
        "player_box_available": True,
        "players": [{"athlete_id": f"o{eid}{i}", "minutes": 40, "starter": True} for i in range(5)],
    }
    return {
        "season_year": season,
        "game_date": day,
        "event_start_utc": day + "T20:00Z",
        "event_id": eid,
        "home": side,
        "away": other,
    }


def test_sc_features_point_in_time(monkeypatch):
    recs = [
        _rec(2026, f"2026-01-{i + 10:02d}", f"p{i}", "T", "X", ["A", "B", "C", "D", "E"]) for i in range(10)
    ]
    cur = [["A", "B", "C", "F", "G"]] * 3 + [["Z1", "Z2", "Z3", "Z4", "Z5"]]
    recs += [_rec(2027, f"2026-11-{i + 10:02d}", f"c{i}", "T", "Y", s) for i, s in enumerate(cur)]
    monkeypatch.setattr(pl, "iter_all_boxes", lambda last_day: iter(recs))
    sc = pl.sc_features("2026-11-30")
    row = sc[(sc["event_id"] == "c3") & (sc["team_id"] == "T")].iloc[0]
    # history = c0..c2 only: 9 of 15 starts by returning starters; the game's own (all-new) starters are unseen
    assert row["sc_cont"] == pytest.approx(9 / 15)
    assert row["sc_exp"] == pytest.approx((3 * 0.3 + 2 * 0.0) / 5)
    early = sc[(sc["event_id"] == "c2") & (sc["team_id"] == "T")].iloc[0]
    assert np.isnan(early["sc_cont"]) or early["sc_cont"] is None  # only 2 prior games


def test_sc_design_spread_and_total():
    d = pd.DataFrame(
        {f"{c}_{s}": [0.5, np.nan] if s == "h" else [0.2, 0.1] for c in pl.SC_COLS for s in "ha"}
    )
    x = pl.sc_design(d, "spread")
    assert x[0, 0] == pytest.approx(0.3) and x[0, -1] == 0 and x[1, -1] == 1
    assert pl.sc_design(d, "total")[0, 0] == pytest.approx(0.7)


def test_pick_source_names():
    assert pl.pick_source("a:spread:N8") == "f_a_spread_N8"
    assert pl.pick_source("a:total:SC") == "f_a_total_SC"
    assert pl.pick_source("a:moneyline:N7@spread-fit") == "f_a_moneyline_N7_sf"


def test_players_read_refuses_without_opt_in():
    import argparse

    with pytest.raises(SystemExit):
        pl.cmd_read(argparse.Namespace(allow_second_look=False))


@pytest.mark.needs_data("data/research/ncaab_market/daily_261127/players_inputs_2027.parquet")
def test_players_guard_refuses_uncommitted():
    if not pl.ADD2_PATH.exists():
        pytest.skip("addendum-2 not written yet")
    with pytest.raises(SystemExit):
        pl.guard2(git=lambda args: False)
