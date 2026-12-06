"""quick-261127-3kr T3: Stream S structure tests (S1 map, S2 stale line, ladder, trade-through, loaders).

Synthetic fixtures under tmp_path only; no MODEL_PREDICTION_* env var is needed or read.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parents[2] / "scripts" / "nba_research" / "lab_261127"
# The NCAAB lab also ships a bare ``lab_common`` module. Import ours with the others' entries set aside,
# then restore them, so one pytest process can collect several labs without binding the wrong module.
_LAB_MODULES = ("lab_common", "inventory", "structure")
_saved = {name: sys.modules.pop(name) for name in _LAB_MODULES if name in sys.modules}
sys.path.insert(0, str(LAB))
try:
    import lab_common as lc
    import structure as st
finally:
    sys.path.remove(str(LAB))
    for _name in _LAB_MODULES:
        sys.modules.pop(_name, None)
    sys.modules.update(_saved)
assert Path(lc.__file__).resolve().parent == LAB

SIGNED_PRICE = re.compile(r"(?<![\w.])[+-]\d{3}(?![\d.%])")
OUTCOME_KEYS = re.compile(r"score|result|pnl|settle|status|closing|clv|winner|resolved", re.IGNORECASE)


def _keys(obj) -> set[str]:
    if isinstance(obj, dict):
        return set(obj) | {k for v in obj.values() for k in _keys(v)}
    if isinstance(obj, list):
        return {k for v in obj for k in _keys(v)}
    return set()


# ------------------------------------------------------------------ S1


def test_s1_map_is_monotone_and_near_half_at_pickem():
    rng = np.random.default_rng(3)
    lines = rng.uniform(-12, 12, 20000)
    wins = (rng.random(20000) < 1 / (1 + np.exp(-lines / 6))).astype(int)  # symmetric around 0
    predict = st.fit_map(lines, wins)
    grid = predict(np.linspace(-12, 12, 49))
    assert np.all(np.diff(grid) >= -1e-12)
    assert abs(float(predict(0.0)[0]) - 0.5) < 0.04
    assert float(predict(10.0)[0]) > 0.75
    assert float(predict(-10.0)[0]) < 0.25


def test_s1_pairs_line_with_ml_source_and_buys_the_underpriced_side():
    predict = lambda x: np.full(np.atleast_1d(x).shape, 0.60)
    base = {"season_year": 2024, "event_start_utc": "2024-01-10T00:00Z", "et_date": "2024-01-09"}
    rows = [
        {**base, "event_id": "a", "ml_close_source": "espn_book_median", "espn_line_margin": 3.0,
         "line_margin": 9.0, "ml_close_devig_home": 0.55},
        {**base, "event_id": "b", "ml_close_source": "archive", "espn_line_margin": None,
         "line_margin": 3.0, "ml_close_devig_home": 0.65},
        {**base, "event_id": "c", "ml_close_source": "espn_book_median", "espn_line_margin": None,
         "line_margin": 3.0, "ml_close_devig_home": 0.40},
        {**base, "event_id": "d", "ml_close_source": "archive", "espn_line_margin": 1.0,
         "line_margin": 1.0, "ml_close_devig_home": 0.58},
    ]  # fmt: skip
    assert st.s1_line(rows[0]) == 3.0 and st.s1_line(rows[1]) == 3.0 and st.s1_line(rows[2]) is None
    bets, skipped = st.s1_bets(rows, predict)
    by_id = {b["event_id"]: b for b in bets}
    assert set(by_id) == {"a", "b"}  # d's 2 pp gap is below the 3 pp threshold; c has no paired line
    assert skipped["no_paired_line_or_ml"] == 1
    assert by_id["a"]["side"] == "home" and by_id["b"]["side"] == "away"
    ask = 0.55 + 0.005
    assert by_id["a"]["cost"] == pytest.approx(ask + 0.07 * ask * (1 - ask))
    assert by_id["b"]["devig"] == pytest.approx(0.35)


# ------------------------------------------------------------------ S2


def test_tr_spread_line_is_away_signed_and_already_harness_after_conversion():
    # teamrankings stores the AWAY line: +2.0 means the away side gets 2, i.e. home favoured by 2
    # (book home_spread -2.0); the harness convention is + = home favoured, so it stays +2.0.
    assert lc.to_home_margin_line(2.0, "tr_away_signed") == 2.0
    assert lc.to_home_margin_line(-2.0, "archive_home_spread") == 2.0
    tip = "2018-04-12T02:30Z"
    move = st.first_qualifying_move(
        [{"line": 1.0, "t": "2018-04-11T20:00Z"}, {"line": 2.5, "t": "2018-04-11T21:00Z"}], tip, "spread"
    )
    assert move["pre_line"] == 1.0 and move["post_line"] == 2.5 and move["direction"] == "up"
    # home favoured by 1 at the pre-move line: a 2-pt home win covers, a 1-pt win pushes
    assert st.grade_s2("spread", move, 102, 100) == 1
    assert st.grade_s2("spread", move, 101, 100) is None
    assert st.grade_s2("spread", move, 100, 101) == 0


def test_stale_move_uses_only_items_before_the_bet_and_grades_the_pre_move_line():
    tip = "2020-01-02T00:30Z"
    items = [
        {"line": 220.0, "t": "2020-01-01T15:00Z"},
        {"line": 220.5, "t": "2020-01-01T16:00Z"},  # 0.5 pt: not a move
        {"line": 219.0, "t": "2020-01-01T17:00Z"},  # first qualifying move: down 1.5 from 220.5
        {"line": 223.0, "t": "2020-01-01T18:00Z"},  # later move, never used
        {"line": 210.0, "t": "2020-01-02T00:10Z"},  # inside 30 min of tip: never usable
    ]
    move = st.first_qualifying_move(items, tip, "total")
    assert move["pre_line"] == 220.5 and move["direction"] == "down"
    assert move["move_utc"].startswith("2020-01-01T17:00")
    assert move["opening_jump"] is False
    assert st.grade_s2("total", move, 110, 110) == 1  # 220 < 220.5: under wins
    assert st.grade_s2("total", move, 111, 110) == 0
    # a move whose later item is inside 30 min of tip never qualifies
    late = st.first_qualifying_move(
        [{"line": 220.0, "t": "2020-01-01T15:00Z"}, {"line": 230.0, "t": "2020-01-02T00:05Z"}], tip, "total"
    )
    assert late is None


def test_tr_loader_filters_banned_season_first(tmp_path):
    path = tmp_path / "espn_lines.jsonl"
    rows = [
        {"event_id": "1", "season_year": 2027, "event_start_utc": "2026-11-21T00:30Z",
         "tr_spread_movement": [], "tr_total_movement": []},
        {"event_id": "2", "season_year": 2019, "event_start_utc": "2019-01-05T00:30Z",
         "tr_spread_movement": [{"line": 1.0, "line_date_utc": "2019-01-04T15:00Z"}], "tr_total_movement": []},
    ]  # fmt: skip
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    meta = {
        "1": {"home_team_id": "1", "away_team_id": "2"},
        "2": {"home_team_id": "1", "away_team_id": "2"},
    }
    events = st.load_tr_events(path, meta)
    assert [e["event_id"] for e in events] == ["2"]
    assert not _keys(events) & {"home_score", "away_score"}


def test_join_outcomes_refuses_a_planted_2026_27_game_in_the_prior_season_path():
    moves = [
        {"event_id": "ok", "season_year": 2020, "event_start_utc": "2020-01-02T00:30Z", "et_date": "2020-01-01"},
        {"event_id": "bad", "season_year": 2027, "event_start_utc": "2026-11-21T00:30Z", "et_date": "2026-11-20"},
    ]  # fmt: skip
    board = [
        {"event_id": "ok", "season_year": 2020, "event_start_utc": "2020-01-02T00:30Z", "home_score": 1,
         "away_score": 0},
        {"event_id": "bad", "season_year": 2027, "event_start_utc": "2026-11-21T00:30Z", "home_score": 1,
         "away_score": 0},
    ]  # fmt: skip
    with pytest.raises(lc.CurrentSeasonOutcomeError):
        lc.join_outcomes(moves, board)


# ------------------------------------------------------------------ ladder and trade-through


def _rung(x, yes_bid, yes_ask, slug):
    return {
        "x": x,
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "no_bid": round(1 - yes_ask, 6),
        "no_ask": round(1 - yes_bid, 6),
        "mid": (yes_bid + yes_ask) / 2,
        "slug": slug,
    }


def test_arbitrage_flagged_only_when_both_asks_plus_fees_are_below_100_cents():
    assert not st.is_arbitrage(0.50, 0.49)  # 99 c before fees, about 102.5 c after
    assert st.is_arbitrage(0.40, 0.55)  # 95 c + about 3.4 c of fees
    assert not st.is_arbitrage(0.48, 0.49)
    coherent = [_rung(-3.5, 0.60, 0.61, "a"), _rung(-1.5, 0.55, 0.56, "b")]
    chk = st.ladder_checks(coherent)
    assert not chk["arbs"] and not chk["crossed"] and not chk["violations"]
    # higher threshold priced far above the lower one: crossed and executable after fees
    broken = [_rung(-3.5, 0.40, 0.41, "a"), _rung(-1.5, 0.60, 0.61, "b")]
    chk = st.ladder_checks(broken)
    assert chk["violations"] and chk["crossed"] and chk["arbs"]
    # crossed by one cent only: pre-fee inconsistency, not an executable arbitrage
    thin = [_rung(-3.5, 0.50, 0.51, "a"), _rung(-1.5, 0.52, 0.53, "b")]
    chk = st.ladder_checks(thin)
    assert chk["crossed"] and not chk["arbs"]


def test_orient_maps_home_and_away_spread_rungs_to_home_margin():
    snap = {
        "market_type": "spread",
        "line": -4.5,
        "team": "Atlanta Hawks",
        "market_slug": "s",
        "long": {"description": "-4.50", "bid": 0.60, "ask": 0.62},
        "short": {"description": "+4.50", "bid": 0.38, "ask": 0.40},
    }
    home = st.orient(snap, "Hawks")  # Hawks -4.5 = home_margin > 4.5
    assert home["x"] == 4.5 and home["yes_ask"] == 0.62
    away = st.orient({**snap, "team": "Detroit Pistons"}, "Hawks")  # Pistons -4.5 = home_margin < -4.5
    assert away["x"] == -4.5 and away["yes_ask"] == 0.40
    assert st.orient({**snap, "line": -4.0}, "Hawks") is None  # whole lines can push
    assert st.home_nickname("DET Pistons vs. ATL Hawks") == "Hawks"
    assert st.home_nickname("ATL Hawks vs. POR Trail Blazers") == "Trail Blazers"


def test_trade_through_needs_a_later_pre_start_ask_at_or_below_the_bid():
    t0 = datetime(2026, 11, 22, 15, tzinfo=UTC)
    start = t0 + timedelta(hours=5)
    later = [
        (t0 - timedelta(minutes=5), 0.40),
        (t0 + timedelta(hours=1), 0.52),
        (start + timedelta(minutes=1), 0.40),
    ]
    assert st.trade_through(0.50, t0, later, start) is None  # earlier / post-start touches never count
    later.append((t0 + timedelta(hours=2), 0.50))
    assert st.trade_through(0.50, t0, sorted(later), start) == pytest.approx(120.0)


# ------------------------------------------------------------------ current-season loaders


def test_current_season_loaders_return_no_outcome_field_and_never_join(tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("join_outcomes called from a current-season loader")

    monkeypatch.setattr(st.lc, "join_outcomes", boom)
    day = tmp_path / "odds" / "nba" / "2026-11-22"
    day.mkdir(parents=True)
    snap = {
        "event_id": "1", "event_slug": "nba-det-atl-2026-11-22", "event_title": "DET Pistons vs. ATL Hawks",
        "event_start_utc": "2026-11-22T20:30:00Z", "market_slug": "m", "market_type": "spread", "line": 1.5,
        "team": "Detroit Pistons", "observed_at_utc": "2026-11-22T15:00:00Z", "home_score": 99,
        "result": "win", "status": "settled", "pnl_units": 1.0,
        "long": {"description": "+1.50", "bid": 0.5, "ask": 0.52, "result": "x"},
        "short": {"description": "-1.50", "bid": 0.48, "ask": 0.5},
    }  # fmt: skip
    post = {**snap, "observed_at_utc": "2026-11-22T21:00:00Z"}
    (day / "polymarket_snapshots.jsonl").write_text(json.dumps(snap) + "\n" + json.dumps(post) + "\n")
    espn = {
        "event_id": "4019", "event_start_utc": "2026-11-22T20:30Z", "observed_at_utc": "2026-11-22T16:00:00Z",
        "home_team": "Atlanta Hawks", "away_team": "Detroit Pistons", "home_score": 100, "status": "final",
        "consensus": {"moneyline": {"home": 0.45, "away": 0.55}, "spread": {"home_line": 1.5, "home": 0.5,
                      "away": 0.5}, "total": {"line": 223.5, "over": 0.5, "under": 0.5}},
    }  # fmt: skip
    (day / "espn_odds.jsonl").write_text(json.dumps(espn) + "\n")
    paper = tmp_path / "paper.jsonl"
    paper.write_text(
        json.dumps({"sport": "nba", "order_state": "ORDER_STATE_FILLED", "result": "win", "pnl_usd": 3,
                    "home_score": 1, "closing_price": "0.51", "fallback_resting_shares": 0.0})
        + "\n"
    )  # fmt: skip
    snaps = st.load_snapshots(tmp_path)
    capture = st.load_espn_capture(tmp_path)
    paper_rows = st.load_paper_rows(paper)
    assert len(snaps) == 1 and len(capture) == 1 and len(paper_rows) == 1  # the post-start row is dropped
    for rows in (snaps, capture, paper_rows):
        bad = {k for k in _keys(rows) if OUTCOME_KEYS.search(k)}
        assert not bad, bad


def test_intl_loader_reads_allowlisted_keys_and_clips_history_at_the_start(tmp_path):
    token_home, token_away = "1" * 77, "2" * 77
    start = datetime(2026, 11, 22, 20, 30, tzinfo=UTC)
    ev = [{
        "slug": "nba-det-atl-2026-11-22", "score": "101-99", "ended": True, "closed": True,
        "markets": [{"slug": "nba-det-atl-2026-11-22", "sportsMarketType": "moneyline",
                     "outcomes": '["Pistons", "Hawks"]', "clobTokenIds": json.dumps([token_away, token_home]),
                     "gameStartTime": "2026-11-22 20:30:00+00", "outcomePrices": '["0", "1"]'}],
    }]  # fmt: skip
    (tmp_path / "events").mkdir()
    (tmp_path / "history").mkdir()
    (tmp_path / "events" / "nba-det-atl-2026-11-22.json").write_text(json.dumps(ev))
    ts = int(start.timestamp())
    pts = [{"t": ts - 600, "p": 0.45}, {"t": ts + 600, "p": 0.99}]
    (tmp_path / "history" / f"{token_home[:40]}_{ts - 7200}_{ts + 3600}.json").write_text(json.dumps(pts))
    out = st.load_intl(tmp_path)
    rec = out["nba-det-atl-2026-11-22"]
    assert set(rec) == {"start", "outcomes", "series"}
    assert [p for _, p in rec["series"]["Hawks"]] == [0.45]  # the post-start 99 c point is clipped


# ------------------------------------------------------------------ card


def _stat(point, lo, hi, n=500):
    return {
        "n": n,
        "n_dates": 100,
        "point": point,
        "plain95": [lo, hi],
        "k_adjusted": [lo - 0.01, hi + 0.01],
        "k_adjusted_lower_one_sided": lo - 0.01,
        "se_clustered": 0.01,
        "mde": 0.03,
    }


def test_verdict_rules_and_card_has_no_signed_three_digit_price_token():
    s1 = _stat(-0.023, -0.081, 0.035) | {
        "verdict": st.verdict(_stat(-0.023, -0.081, 0.035), 0.0, "GO-PROVISIONAL")
    }
    assert s1["verdict"] == "NO-GO"
    assert st.verdict(_stat(0.6, 0.56, 0.64), 0.5225, "VALUE-CONFIRMED") == "VALUE-CONFIRMED"
    assert st.verdict(_stat(0.6, 0.56, 0.64, n=150), 0.5225, "VALUE-CONFIRMED") == "INSUFFICIENT-N"
    s1 |= {
        "map": {"n_train_fit": 6401, "p_home_at": {"0.0": 0.5, "5.0": 0.68}},
        "n_test_rows": 4348,
        "sources": {"espn_book_median": 10},
        "skipped": {},
        "hit_rate": 0.5,
        "mean_cost": 0.53,
        "descriptive": {"maker_reference": _stat(-1.0, -1.0, -1.0)},
    }
    s2 = _stat(0.51, 0.49, 0.53) | {
        "verdict": "NO-GO",
        "n_moves": 520,
        "median_abs_move_pts": 1.0,
        "pushes": 20,
        "p_one_sided_normal_approx": 0.04,
        "descriptive": {
            "per_season_hit_rate": {"2019": {"n": 500, "hit": 0.51}},
            "median_minutes_before_tip": 600,
        },
    }
    card = {
        "rule_id": "nba-structure-rule-1",
        "rule_sha256": "ab" * 32,
        "rule_commit": "c" * 40,
        "outcome_join_audit": {"n_joined": 10, "seasons": [2019], "max_et_date": "2019-04-10"},
        "current_season_outcome_joins": 0,
        "prior_season": {"S1": s1, "S2_spread": s2, "S2_total": s2, "s2_universe": 600},
        "current_season": {},
    }
    text = st.render_card(card)
    assert not SIGNED_PRICE.search(text), SIGNED_PRICE.findall(text)
    assert "Untested premise" in text and "orchestrator can veto" in text


def test_p_one_sided_is_a_normal_approximation_of_point_over_bar():
    assert st.p_one_sided({"point": 0.5225, "se_clustered": 0.01}, 0.5225) == pytest.approx(0.5)
    assert st.p_one_sided({"point": 0.5225 + 1.959964 * 0.01, "se_clustered": 0.01}, 0.5225) == pytest.approx(
        0.025, abs=1e-6
    )
    assert st.p_one_sided({"point": 0.6, "se_clustered": float("nan")}, 0.5) is None
