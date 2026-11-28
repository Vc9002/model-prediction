"""quick-261127-daily-ncaaf: sizing parity, rule selection, day statistics, and the read guards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ncaaf_research" / "daily_261127"))

import daily_core as dc


def _key(key, event, market, sel, ask, p, date="2026-11-21", quote="2026-11-21T14:00:00Z", **extra):
    fee = dc.fee(ask)
    return {
        "key": key,
        "event_id": event,
        "market": market,
        "sel": sel,
        "cline": extra.get("cline"),
        "ask": ask,
        "hurdle": ask + fee,
        "quote_utc": quote,
        "date": date,
        "week": "2026-W47",
        "p": p,
    }


def test_fee_and_return():
    assert dc.fee(0.5) == pytest.approx(0.0175)
    assert dc.bet_return(True, 0.5) == pytest.approx(1 / 0.5175 - 1)
    assert dc.bet_return(False, 0.5) == -1.0
    assert dc.bet_return(None, 0.5) == 0.0


@pytest.mark.parametrize(
    ("p", "ask", "units"),
    [
        (0.5455, 0.5, 1.57),  # edge 4.55 pts: esu = 1.0 -> bump 1 + edge / 0.08
        (0.605065, 0.545455, 1.75),  # ledger row (stored 1.75)
        (0.664637, 0.6, 1.81),  # ledger row (stored 1.81)
        (0.70, 0.55, 1.75),  # esu = 1 + 0.10 / 0.15 = 1.67 -> 1.75
        (0.505, 0.5, 1.0),  # edge 0.5 pt: below the 1-point bump
        (0.95, 0.5, 2.0),
    ],
)
def test_ledger_units_matches_live_rule(p, ask, units):
    assert dc.ledger_units(p, ask) == pytest.approx(units, abs=1e-9)


def test_select_dedupes_both_sides_and_game():
    keys = [
        _key("e1|spread|home", "e1", "spread", "home", 0.50, {"S": 0.60}, quote="2026-11-21T14:00:00Z"),
        _key("e1|spread|away", "e1", "spread", "away", 0.40, {"S": 0.55}, quote="2026-11-21T13:00:00Z"),
        _key("e1|total|over", "e1", "total", "over", 0.50, {"S": 0.70}, quote="2026-11-21T15:00:00Z"),
        _key("e2|moneyline|home", "e2", "moneyline", "home", 0.90, {"S": 0.95}),
    ]
    r = {"model": "S", "market": "all", "min_edge": 0.0, "band": "any", "dedupe": "game-market"}
    got = [b["key"] for b in dc.select(keys, r)]
    assert got == ["e1|spread|away", "e2|moneyline|home", "e1|total|over"]  # earliest per (event, market)
    r2 = dict(r, dedupe="game")
    assert {b["key"] for b in dc.select(keys, r2)} == {
        "e1|total|over",
        "e2|moneyline|home",
    }  # max edge per game
    r3 = dict(r, band="20-80")
    assert "e2|moneyline|home" not in {b["key"] for b in dc.select(keys, r3)}
    r4 = dict(r, market="ml+spread", min_edge=0.06)
    assert [b["key"] for b in dc.select(keys, r4)] == ["e1|spread|away"]


def test_agree_and_ensemble():
    k = _key("e|spread|home", "e", "spread", "home", 0.50, {"S": 0.60, "R": 0.51, "C": 0.40})
    assert dc.model_prob(k, "AGREE") is None  # R 0.51 < hurdle 0.5175
    k["p"]["R"] = 0.55
    assert dc.model_prob(k, "AGREE") == 0.60
    assert dc.model_prob(k, "ENS") == pytest.approx(0.50)


def test_edge_sizing_caps_per_game():
    bets = [
        {**_key(f"e|m{i}", "e", "spread", "home", 0.5, {}, quote=f"2026-11-21T1{i}:00:00Z"), "bet_p": 0.95}
        for i in range(4)
    ]
    sized = dc.size(bets, "edge")
    assert [b["stake"] for b in sized] == [2.0, 2.0, 1.0]  # 5U per game, then < 0.1U room: skipped
    assert all(b["stake"] == 1.0 for b in dc.size(bets, "flat"))


def test_day_stats_and_streaks():
    series = [
        {"date": "d1", "bets": 2, "staked": 2, "pnl": 1.0, "wins": 2, "losses": 0},
        {"date": "d2", "bets": 0, "staked": 0, "pnl": 0.0, "wins": 0, "losses": 0},
        {"date": "d3", "bets": 1, "staked": 1, "pnl": -1.0, "wins": 0, "losses": 1},
        {"date": "d4", "bets": 1, "staked": 1, "pnl": -1.0, "wins": 0, "losses": 1},
    ]
    s = dc.day_stats(series, [])
    assert s["days"] == 4 and s["active_days"] == 3
    assert s["mean_daily_pnl"] == pytest.approx(-0.25)
    assert s["longest_losing_streak_active_days"] == 2
    assert s["max_drawdown"] == pytest.approx(2.0)
    assert dc.p_positive_day(1, 0.6, 0.5) == pytest.approx(0.6)
    assert dc.days_needed(1.0, 1.0) == pytest.approx((1.6448536 + 0.8416212) ** 2)


def test_choose_requires_min_bets_and_active_days():
    few = [{"date": f"d{i}", "bets": 1, "staked": 1, "pnl": 5.0} for i in range(3)]
    many = [{"date": f"d{i}", "bets": 6, "staked": 6, "pnl": 0.1} for i in range(4)]
    best, info = dc.choose({"few": few, "many": many})
    assert best == "many" and info["eligible_rules"] == 1


# ------------------------------------------------------------------------------------------------ guards
@pytest.fixture(scope="module")
def daily():
    return pytest.importorskip("daily")


def test_outcomes_refuse_without_opt_in(daily):
    with pytest.raises(daily.DailyOptInError):
        daily.outcomes_2026(["401856746"], opt_in=None)
    with pytest.raises(daily.DailyOptInError):
        daily.require_opt_in("wrong")


def test_one_read_per_phase(daily, tmp_path):
    log = tmp_path / "read_log.jsonl"
    daily.claim("dev", "abc", log)
    with pytest.raises(SystemExit):
        daily.claim("dev", "def", log)
    daily.claim("test", "abc", log)
    with pytest.raises(SystemExit):
        daily.claim("test", "abc", log)
    assert [json.loads(x)["phase"] for x in log.read_text().splitlines()] == ["dev", "test"]


def test_dev_scope_never_joins_test_days(daily):
    keys = [
        {"event_id": "a", "date": "2026-11-14"},
        {"event_id": "b", "date": "2026-11-21"},
    ]
    served = [{"event_id": "b", "date": "2026-11-21"}, {"event_id": "a", "date": "2026-11-14"}]
    k, s, ev = daily.dev_scope(keys, served, ["2026-11-14"])
    assert ev == ["a"] and len(k) == 1 and len(s) == 1
    bad = [{"event_id": "a", "date": "2026-11-14"}, {"event_id": "a", "date": "2026-11-21"}]
    with pytest.raises(RuntimeError):
        daily.dev_scope(bad, [], ["2026-11-14"])


def test_rule_pin_verifies(daily):
    ok, sha = daily.rule_sha()
    assert ok, sha
