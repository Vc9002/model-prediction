"""Targeted checks for the NCAAB Polymarket-vs-ESPN-fair gap research (quick-261127-2zu T3).

Synthetic fixtures only; no MODEL_PREDICTION_* env var and no runtime file is touched."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "ncaab_research" / "pm_gap_261127"))

import espn_extend as ext
import pm_gap as g

from model_prediction.domain import MarketType, PickResult
from model_prediction.pricing import grade_pick

SYMMETRIC = [-12, -7, -5, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 5, 7, 12]


def _maps(resid=SYMMETRIC):
    smap = g.ResidualMap.fit(
        g.SPREAD_EDGES, ((abs(line), r) for line in (2.0, 6.0, 12.0, 20.0) for r in resid)
    )
    tmap = g.ResidualMap.fit(g.TOTAL_EDGES, ((t, r) for t in (130.0, 140.0, 150.0) for r in resid))
    return smap, tmap


def test_fair_map_half_at_zero_offset_and_monotone():
    smap, tmap = _maps()
    for line in (-2.5, -6.5, 11.5, -20.5):
        assert g.fair_home_cover(smap, line, line) == pytest.approx(0.5)
        offsets = [-6, -3, -1, 0, 1, 3, 6]
        probs = [g.fair_home_cover(smap, line, line + d) for d in offsets]
        assert probs == sorted(probs) and probs[0] < probs[-1]
        # home covers h and away covers -h are complements
        for d in offsets:
            h = line + d
            assert g.fair_home_cover(smap, line, h) + g.fair_away_cover(smap, line, -h) == pytest.approx(1.0)
    assert g.fair_over(tmap, 140.5, 140.5) == pytest.approx(0.5)
    assert g.fair_over(tmap, 140.5, 137.5) > g.fair_over(tmap, 140.5, 143.5)
    assert g.fair_over(tmap, 140.5, 142.5) + g.fair_under(tmap, 140.5, 142.5) == pytest.approx(1.0)


def test_push_mass_counts_one_half():
    smap = g.ResidualMap.fit(g.SPREAD_EDGES, [(3.0, -1.0), (3.0, 0.0), (3.0, 0.0), (3.0, 1.0)])
    # threshold 0 sits on two of four residuals: P(r > 0) + 0.5 P(r == 0) = 0.25 + 0.25
    assert smap.p_greater(3.0, 0.0) == pytest.approx(0.5)
    assert smap.p_less(3.0, 0.0) == pytest.approx(0.5)
    assert smap.p_greater(3.0, -1.0) == pytest.approx(0.75 + 0.125)


def test_bucket_index_half_open():
    assert g.bucket_index(g.SPREAD_EDGES, 0.0) == 0
    assert g.bucket_index(g.SPREAD_EDGES, 3.99) == 0
    assert g.bucket_index(g.SPREAD_EDGES, 4.0) == 1
    assert g.bucket_index(g.SPREAD_EDGES, 40.0) == 3
    assert g.bucket_index(g.TOTAL_EDGES, 137.5) == 1


@pytest.mark.parametrize("team_is_home", [True, False])
@pytest.mark.parametrize("line", [-7.5, -1.5, 2.5, 6.5])
@pytest.mark.parametrize("scores", [(60, 70), (70, 60), (65, 66), (80, 79), (55, 55 + 7)])
def test_spread_orientation_matches_grade_pick(team_is_home, line, scores):
    away, home = scores
    long, short = g.contract_sides("spread", line, team_is_home, bid=0.45, ask=0.48)
    team_margin = (home - away) if team_is_home else (away - home)
    team_covers = team_margin + line > 0
    long_result = grade_pick(MarketType.SPREAD, long.selection, long.line, away, home, league="ncaab")
    short_result = grade_pick(MarketType.SPREAD, short.selection, short.line, away, home, league="ncaab")
    assert long_result == (PickResult.WIN if team_covers else PickResult.LOSS)
    assert short_result == (PickResult.LOSS if team_covers else PickResult.WIN)
    assert short.ask == pytest.approx(1 - 0.45) and short.bid == pytest.approx(1 - 0.48)


@pytest.mark.parametrize("team_is_home", [True, False])
def test_moneyline_and_total_orientation(team_is_home):
    away, home = 61, 74
    long, short = g.contract_sides("moneyline", None, team_is_home, bid=0.6, ask=0.62)
    won = grade_pick(MarketType.MONEYLINE, long.selection, None, away, home, league="ncaab")
    assert won == (PickResult.WIN if team_is_home else PickResult.LOSS)
    assert short.selection != long.selection
    over, under = g.contract_sides("total", 140.5, None, bid=0.5, ask=0.52)
    assert (over.selection, under.selection) == ("over", "under")
    assert grade_pick(MarketType.TOTAL, over.selection, 140.5, away, home, league="ncaab") == PickResult.LOSS
    with pytest.raises(ValueError):
        g.contract_sides("spread", 3.5, None, bid=0.5, ask=0.52)


def test_home_oriented_spread_matches_contract_sides():
    h, bid, ask = g.home_oriented_spread(4.5, False, 0.40, 0.44)  # away +4.5 long
    _, short = g.contract_sides("spread", 4.5, False, 0.40, 0.44)
    assert (short.selection, short.line) == ("home", -4.5)
    assert h == -4.5 and bid == pytest.approx(short.bid) and ask == pytest.approx(short.ask)


def test_clv_in_cents_nets_the_taker_fee():
    # 100 x (55c - (50c + 0.07 x 0.5 x 0.5)) = 3.25c
    assert g.clv_cents(0.55, 0.50) == pytest.approx(3.25)
    assert g.all_in(0.5) == pytest.approx(0.5175)


def test_arbitrage_only_when_asks_plus_fees_under_100c():
    assert not g.is_arbitrage(0.49, 0.50)  # 99c of asks, but fees push it over 100c
    assert not g.is_arbitrage(0.48, 0.49)
    assert g.is_arbitrage(0.45, 0.50)  # 95c + about 3.5c of fees


def test_ladder_counts_crossed_and_arbitrage():
    cnt: Counter[str] = Counter()
    found: set = set()
    # home covers -3.5 bid 60c is above home covers +1.5 ask 50c: crossed and an executable arbitrage
    g._ladder(cnt, "spread", [(-3.5, 0.60, 0.62), (1.5, 0.48, 0.50)], found)
    assert cnt["spread_crossed_before_fees_instants"] == 1
    assert found == {("spread", -3.5, 1.5)}
    cnt2: Counter[str] = Counter()
    found2: set = set()
    g._ladder(cnt2, "spread", [(-3.5, 0.40, 0.42), (1.5, 0.58, 0.60)], found2)
    assert not found2 and cnt2["spread_crossed_before_fees_instants"] == 0
    assert cnt2["spread_monotonicity_violation_instants"] == 0


def test_resting_fill_requires_a_later_trade_through():
    assert not g.resting_fill(0.45, [0.47, 0.46])
    assert g.resting_fill(0.45, [0.47, 0.45])
    assert not g.resting_fill(0.45, [])
    side = g.Side("spread", "home", -2.5, ask=0.50, bid=0.46)
    rec = g.fill_record(side, [0.49, 0.46], final_mid=0.52, slug="s", n_obs=3)
    assert rec["filled"] and rec["fill_clv_cents"] == pytest.approx(6.0)
    assert rec["taker_clv_cents"] == pytest.approx(100 * (0.52 - g.all_in(0.50)))


def test_decimal_prices_only():
    assert ext.decimal_to_probability(2.0) == pytest.approx(0.5)
    assert ext.decimal_to_probability(1.0) is None
    assert ext.decimal_to_probability("-110") is None
    item = {
        "provider": {"name": "Book"},
        "moneylineWinner": True,
        "homeTeamOdds": {
            "moneyLine": -150,
            "open": {"moneyLine": {"decimal": 1.5, "american": "-200", "displayValue": "-200"}},
            "close": {"moneyLine": {"decimal": 1.6, "american": "-167"}, "spread": {"decimal": 1.9}},
        },
        "awayTeamOdds": {
            "open": {"moneyLine": {"decimal": 2.8, "american": "+180"}},
            "close": {"moneyLine": {"decimal": 2.5}, "spread": {"decimal": 1.9}},
        },
        "open": {"over": {"decimal": 1.91}, "under": {"decimal": 1.91}},
    }
    live = {"provider": {"name": "Book Live"}, "homeTeamOdds": {"close": {"moneyLine": {"decimal": 9.0}}}}
    out = ext.decimal_probs([item, live])
    assert out["summary"]["n_providers"] == 1
    p = out["providers"][0]
    assert p["ml_open_raw_home"] == pytest.approx(1 / 1.5)
    assert p["ml_close_fair_home"] == pytest.approx((1 / 1.6) / (1 / 1.6 + 1 / 2.5))
    assert p["spread_close_fair_home"] == pytest.approx(0.5)
    assert p["over_open_fair"] == pytest.approx(0.5)
    text = json.dumps(out)
    assert "american" not in text and "Winner" not in text
    assert not re.search(r"[-+]\d{3}\b", text)


def test_slim_event_reads_no_outcome():
    event = {
        "id": "1",
        "date": "2026-11-20T00:00Z",
        "season": {"year": 2027},
        "competitions": [
            {
                "neutralSite": True,
                "status": {"type": {"completed": True}},
                "competitors": [
                    {
                        "homeAway": "home",
                        "score": "70",
                        "team": {"id": "9", "displayName": "A"},
                        "winner": True,
                    },
                    {"homeAway": "away", "score": "60", "team": {"id": "8", "displayName": "B"}},
                ],
            }
        ],
    }
    row = ext.slim_event_no_outcome(event)
    assert row is not None and row["neutral"] is True and row["home_team_id"] == "9"
    assert not any(k for k in row if "score" in k or "complete" in k or "winner" in k or "status" in k)


def test_cluster_bootstrap_and_verdicts():
    values = [1.0] * 60 + [2.0] * 60
    days = [f"d{i % 12}" for i in range(120)]
    stats = g.summarise_clv(values, days)
    assert stats["n"] == 120 and stats["mean_clv_cents"] == pytest.approx(1.5)
    assert stats["lb_bonferroni_cents"] > 0 and stats["p_one_sided"] == 0.0
    assert g.rule_verdict(stats) == "PROMISING-UNDERPOWERED"
    few = g.summarise_clv(values[:50], days[:50])
    assert g.rule_verdict(few) == "INSUFFICIENT-N (NO-GO)"
    neg = g.summarise_clv([-v for v in values], days)
    assert g.rule_verdict(neg) == "NO-GO"
    again = g.cluster_bootstrap_mean(values, days)
    assert again.tolist() == g.cluster_bootstrap_mean(values, days).tolist()


def test_select_trades_one_per_event_market():
    base = {"market": "spread", "clv_cents": 1.0, "espn_event": "e1", "slug": "a", "open_fair": 0.60}
    sides = [
        {**base, "ask": 0.50, "gap_cents": 8.25, "slug": "a"},
        {**base, "ask": 0.45, "gap_cents": 13.3, "slug": "b"},
        {**base, "ask": 0.59, "gap_cents": -0.7, "slug": "c"},
        {**base, "espn_event": "e2", "ask": 0.58, "gap_cents": 0.3, "slug": "d"},
    ]
    picked = g.select_trades(sides, "spread", 0)
    assert sorted(s["slug"] for s in picked) == ["b", "d"]
    assert [s["slug"] for s in g.select_trades(sides, "spread", 2)] == ["b"]


def test_first_sighting_keys_earliest_bbo_and_archived_excluded():
    row = {
        "model_id": "ncaab-total-v6",
        "market_type": "total",
        "selection": "over",
        "event_id": "e1",
        "provenance": g.BBO_PROVENANCE,
        "archived": 0,
    }
    rows = [
        {**row, "pick_id": "2", "created_at_utc": "2026-11-20T10:00:00Z"},
        {**row, "pick_id": "1", "created_at_utc": "2026-11-20T09:00:00Z", "provenance": "model_opinion"},
        {**row, "pick_id": "3", "created_at_utc": "2026-11-20T11:00:00Z"},
        {**row, "pick_id": "4", "event_id": "e2", "created_at_utc": "2026-11-20T08:00:00Z"},
        {**row, "pick_id": "5", "event_id": "e2", "created_at_utc": "2026-11-20T09:00:00Z", "archived": 1},
        {
            **row,
            "pick_id": "6",
            "model_id": "ncaab-spread-v7",
            "market_type": "spread",
            "selection": "home",
            "created_at_utc": "2026-11-18T09:00:00Z",
        },  # before the v7 since-date
    ]
    keys = g.first_sighting_keys(rows)
    assert [k["pick_id"] for k in keys["ncaab-total-v6"]] == ["2"]
    assert keys["ncaab-spread-v7"] == []


def test_rule_hash_canonical_and_guard(tmp_path, monkeypatch):
    rule = {"id": "x", "k": [1, 2], "nested": {"b": 1, "a": 2}}
    assert g.canonical_sha(rule) == g.canonical_sha(json.loads(json.dumps(rule, indent=4)))
    assert g.canonical_sha(rule) != g.canonical_sha({**rule, "id": "y"})
    rule_path, sha_path = tmp_path / "rule.json", tmp_path / "rule.sha256"
    rule_path.write_text(json.dumps(rule), encoding="utf-8")
    sha_path.write_text(g.canonical_sha(rule) + "  rule.json\n", encoding="utf-8")
    monkeypatch.setattr(g, "RULE_PATH", rule_path)
    monkeypatch.setattr(g, "SHA_PATH", sha_path)
    assert g.verify_pin(check_git=False) == g.canonical_sha(rule)
    rule_path.write_text(json.dumps({**rule, "id": "edited"}), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        g.verify_pin(check_git=False)
    assert exc.value.code == 2


def test_runtime_root_fails_closed(monkeypatch):
    monkeypatch.delenv("MODEL_PREDICTION_RUNTIME_ROOT", raising=False)
    with pytest.raises(SystemExit) as exc:
        g.runtime_paths(None)
    assert exc.value.code == 2


def test_committed_rule_matches_stamp():
    assert g.rule_sha() == g.SHA_PATH.read_text(encoding="utf-8").split()[0]
    rule = json.loads(g.RULE_PATH.read_text(encoding="utf-8"))
    assert rule["operator_rules"]["realised_roi_field_value"] == g.ROI_NOT_RUN
    assert rule["statistics"]["k_a"] == g.K_A
    assert [b[0] for b in rule["fair_map"]["total"]["buckets_total_line"]] == list(g.TOTAL_EDGES)
    assert [b[0] for b in rule["fair_map"]["spread"]["buckets_abs_line"]] == list(g.SPREAD_EDGES)
