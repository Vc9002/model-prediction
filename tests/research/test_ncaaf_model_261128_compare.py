"""Tests of the T3 comparison harness (quick 261128-64i, part a): arithmetic against hand-computed numbers, mapping and side
rules, the outcome-column ban with mutation proofs, the one-read refusal and the pin guard.

Run alone, never with the whole suite:
    pytest tests/research/test_ncaaf_model_261128_compare.py -o addopts='' -q -rs

Synthetic data only: no real ledger outcome, 2025 or 2026 score or close is read by any test here.
"""

from __future__ import annotations

import ast
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "ncaaf_research" / "model_261128"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import nf_cmpread as rd
import nf_common
import nf_compare as cmp
import nf_report
from nf_common import SealedError

NL = chr(10)  # a newline without a backslash escape (the file is assembled through tools that mangle them)


# ================================================================================================ helpers
def row(**kw: Any) -> dict[str, Any]:
    """A pick row in the shape of pick_predictions_2026.jsonl (outcome already joined where ``result`` is given)."""
    base: dict[str, Any] = {
        "key": "flat|a", "pick_id": "a", "ledger_tier": "flat", "model_id": "m1", "event_id": "g1", "event_start_utc": "2026-10-03T19:00Z",
        "market": "spread", "selection": "home", "frame_selection": "home", "line": -3.5, "units": 1.0, "ask": 0.5,
        "logged_model_probability": 0.55, "logged_edge": 0.05, "created_at_utc": "2026-10-03T10:00:00Z", "mapped": True,
        "map_status": "mapped", "provenance_rule_label": "archived_two_sided_bbo", "new_no_call": None, "p_nopush": 0.6,
        "snapshot": {"opp_eligible": True, "ask_opp": 0.5, "opp_selection": "away", "opp_line": 3.5},
        "result": "win", "pnl_units": 1.0, "dedup_first": True,
    }  # fmt: skip
    base.update(kw)
    return base


@pytest.fixture
def token(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A valid UnlockToken without a clean committed tree: the spec gate is stubbed (the real gate needs git state)."""
    monkeypatch.setattr(nf_common, "_spec_gate", lambda: None)
    return nf_common.UnlockToken("a" * 64, issuer=nf_common.issuer())


# ================================================================================================ returns and decisions
def test_flat_return_hand_computed() -> None:
    assert rd.flat_return("win", 0.4) == pytest.approx(1.5)
    assert rd.flat_return("loss", 0.4) == -1.0
    assert rd.flat_return("push", 0.4) == 0.0
    cost = 0.5 + 0.07 * 0.5 * 0.5
    assert rd.fee_return("win", 0.5) == pytest.approx(1 / cost - 1)
    assert rd.fee_return("push", 0.5) == 0.0
    assert (
        rd.complement("win") == "loss" and rd.complement("loss") == "win" and rd.complement("push") == "push"
    )


def test_decide_same_pass_opposite_and_no_price() -> None:
    assert rd.decide(row(p_nopush=0.6, ask=0.5), 0.0)["side"] == "same"
    assert rd.decide(row(p_nopush=0.6, ask=0.5), 0.05)["side"] == "same"
    assert rd.decide(row(p_nopush=0.6, ask=0.5), 0.15)["side"] == "pass"  # edge 10 points < 15
    assert rd.decide(row(p_nopush=0.5, ask=0.5), 0.0)["side"] == "same"  # tie goes to the logged side
    # p < 0.5 and an executable opposite ask: edge (1 - p) - ask_opp
    opp = rd.decide(row(p_nopush=0.3, ask=0.5, snapshot={"opp_eligible": True, "ask_opp": 0.5}), 0.1)
    assert opp == {"side": "opp", "ask": 0.5}  # 0.7 - 0.5 = 0.2 >= 0.1
    assert (
        rd.decide(row(p_nopush=0.3, snapshot={"opp_eligible": True, "ask_opp": 0.65}), 0.1)["side"] == "pass"
    )
    assert rd.decide(row(p_nopush=0.3, snapshot={"opp_eligible": False}), 0.0)["side"] == "opp_no_price"
    assert rd.decide(row(new_no_call="NO_CALL_NEUTRAL_UNKNOWN"), 0.0)["side"] == "no_prediction"
    assert rd.decide(row(mapped=False), 0.0)["side"] == "no_prediction"


def test_new_model_stats_hand_computed_with_push_and_opposite() -> None:
    rows = [
        row(event_id="g1", p_nopush=0.6, ask=0.5, result="win"),  # same, win: +1
        row(event_id="g2", p_nopush=0.7, ask=0.25, result="loss"),  # same, loss: -1
        row(event_id="g3", p_nopush=0.55, ask=0.5, result="push"),  # same, push: 0
        row(
            event_id="g4",
            p_nopush=0.2,
            ask=0.5,
            result="loss",
            snapshot={"opp_eligible": True, "ask_opp": 0.5},
        ),  # opp wins: +1
        row(
            event_id="g5", p_nopush=0.2, result="win", snapshot={"opp_eligible": False}
        ),  # opp, no price: excluded
        row(
            event_id="g6",
            p_nopush=0.4,
            ask=0.5,
            result="win",
            snapshot={"opp_eligible": True, "ask_opp": 0.7},
        ),  # edge 0.6-0.7<0: pass
        row(
            event_id="g7",
            p_nopush=0.2,
            ask=0.5,
            result="push",
            snapshot={"opp_eligible": True, "ask_opp": 0.5},
        ),  # opp side of a pushed logged pick is a push too: 0
    ]
    s = rd.new_model_stats(rows, 0.0)
    assert (s["bets"], s["W"], s["L"], s["P"]) == (5, 2, 1, 2)
    assert s["pnl"] == pytest.approx(1.0 - 1.0 + 0.0 + 1.0 + 0.0)
    assert s["roi"] == pytest.approx(0.2)  # PnL / bets, pushes count as bets
    assert s["win_rate"] == pytest.approx(2 / 3)  # W / (W + L), push excluded
    assert s["decisions"] == {"opp": 2, "opp_no_price": 1, "pass": 1, "same": 3}


def test_paired_difference_hand_computed_and_exclusions() -> None:
    rows = [
        row(event_id="g1", p_nopush=0.6, ask=0.5, result="win"),  # new +1, production +1 -> 0
        row(event_id="g2", p_nopush=0.6, ask=0.5, result="loss"),  # new -1, production -1 -> 0
        row(
            event_id="g3", p_nopush=0.5, ask=0.8, result="win"
        ),  # pass (edge < 0): new 0, production +0.25 -> -0.25
        row(event_id="g4", p_nopush=0.2, result="win", snapshot={"opp_eligible": False}),  # excluded
        row(event_id="g5", new_no_call="NO_CALL_NEUTRAL_UNKNOWN", result="win"),  # excluded
    ]
    p = rd.paired_vs_production(rows, 0.0)
    assert p["pairs"] == 3
    assert p["mean_diff_pnl_per_pick"] == pytest.approx(-0.25 / 3)
    assert p["ci90_by_week"].startswith("not assessable by week")


def test_week_interval_only_from_six_weeks() -> None:
    rows = [
        row(
            event_id=f"g{i}",
            event_start_utc=f"2026-{9 + i // 5:02d}-{1 + (i % 5) * 7:02d}T19:00Z",
            result="win" if i % 2 else "loss",
        )
        for i in range(20)
    ]
    weeks = {rd.iso_week(nf_common.et_date(r["event_start_utc"])) for r in rows}
    p = rd.paired_vs_production(rows, 0.0)
    assert (len(weeks) >= 6) == isinstance(p["ci90_by_week"], dict)


def test_production_stats_units_weighted_and_flat() -> None:
    rows = [
        row(event_id="g1", units=2.0, pnl_units=2.0, ask=0.5, result="win"),
        row(event_id="g2", units=1.0, pnl_units=-1.0, ask=0.4, result="loss"),
        row(event_id="g3", units=1.5, pnl_units=0.0, ask=0.4, result="push"),
    ]
    s = rd.production_stats(rows)
    assert s["as_logged_units"]["roi"] == pytest.approx(1.0 / 4.5)  # sum pnl_units / sum units
    assert s["flat_1u_at_logged_ask"]["pnl"] == pytest.approx(1.0 - 1.0 + 0.0)
    assert s["flat_1u_at_logged_ask"]["roi"] == pytest.approx(0.0)
    by_edge = rd.production_by_logged_edge(
        [
            row(event_id="g1", logged_model_probability=0.56, ask=0.5),
            row(event_id="g2", logged_model_probability=0.52, ask=0.5),
        ]
    )
    assert by_edge["0.000"]["rows"] == 2 and by_edge["0.035"]["rows"] == 1 and by_edge["0.050"]["rows"] == 1


# ================================================================================================ bootstrap
def test_boot_ratio_point_and_determinism() -> None:
    a = rd.boot_ratio(["g1", "g1", "g2"], [1.0, 2.0, 5.0], [1.0, 1.0, 1.0])
    b = rd.boot_ratio(["g1", "g1", "g2"], [1.0, 2.0, 5.0], [1.0, 1.0, 1.0])
    assert a == b and a["point"] == pytest.approx(8 / 3)
    assert (
        a["n_clusters"] == 2 and a["lo"] >= 1.5 - 1e-12 and a["hi"] <= 5.0 + 1e-12
    )  # cluster means are 1.5 and 5
    assert rd.boot_ratio(["g1", "g1"], [1.0, 2.0], [1.0, 1.0])["lo"] is None  # one cluster has no interval
    same = rd.boot_ratio(["a", "b", "c"], [2.0, 2.0, 2.0], [1.0, 1.0, 1.0])
    assert same["lo"] == pytest.approx(2.0) and same["hi"] == pytest.approx(2.0)


def test_boot_ratio_keeps_clusters_together_against_brute_force() -> None:
    clusters = ["a", "a", "a", "b", "b", "c"]
    num = [1.0, -2.0, 4.0, 0.5, 0.5, -3.0]
    den = [1.0, 1.0, 2.0, 1.0, 1.0, 1.0]
    got = rd.boot_ratio(clusters, num, den, n_boot=500, seed=0)
    groups = {"a": [0, 1, 2], "b": [3, 4], "c": [5]}
    names = sorted(groups)
    idx = np.random.default_rng(0).integers(0, 3, size=(500, 3))
    ratios = []
    for draw in idx:
        rows = [i for c in draw for i in groups[names[c]]]  # whole clusters, in draw order
        ratios.append(sum(num[i] for i in rows) / sum(den[i] for i in rows))
    lo, hi = np.percentile(ratios, [5.0, 95.0])
    assert got["lo"] == pytest.approx(lo) and got["hi"] == pytest.approx(hi)


# ================================================================================================ mapping and orientation
GAME = SimpleNamespace(et="2026-10-03", kickoff=nf_common.parse_kickoff("2026-10-03T19:00Z"))
FACTS = {"home_name": "Kansas Jayhawks", "away_name": "Utah Utes"}


def ledger_row(
    home: str, away: str, selection: str = "home", start: str = "2026-10-03T19:00Z"
) -> dict[str, Any]:
    return {
        "p_canonical_home_team_name": home,
        "p_canonical_away_team_name": away,
        "selection": selection,
        "event_start_utc": start,
    }


def test_map_event_agree_reversed_and_selection_by_team() -> None:
    m = cmp.map_event(ledger_row("Kansas Jayhawks", "Utah Utes", "home"), GAME, FACTS)
    assert (m["orientation"], m["frame_selection"]) == ("agree", "home")
    r = cmp.map_event(
        ledger_row("Utah Utes", "Kansas Jayhawks", "home"), GAME, FACTS
    )  # ledger has home/away swapped
    assert (r["orientation"], r["frame_selection"]) == ("reversed", "away")
    r2 = cmp.map_event(ledger_row("Utah Utes", "Kansas Jayhawks", "away"), GAME, FACTS)
    assert r2["frame_selection"] == "home"
    for sel in ("over", "under"):
        assert (
            cmp.map_event(ledger_row("Utah Utes", "Kansas Jayhawks", sel), GAME, FACTS)["frame_selection"]
            == sel
        )


def test_map_event_fails_closed() -> None:
    assert (
        cmp.map_event(ledger_row("Alabama Crimson Tide", "Auburn Tigers"), GAME, FACTS)["orientation"]
        == "name_mismatch"
    )
    assert (
        cmp.map_event(ledger_row("Kansas Jayhawks", "Utah Utes"), GAME, None)["orientation"]
        == "unverified_no_names"
    )
    assert (
        cmp.map_event(ledger_row("Kansas Jayhawks", "Utah Utes", start="2026-10-04T19:00Z"), GAME, FACTS)[
            "et_date_differs"
        ]
        is True
    )


def test_map_event_shared_mascot_resolved_by_exact_names() -> None:
    owls = SimpleNamespace(et="2026-11-19", kickoff=nf_common.parse_kickoff("2026-11-19T20:30Z"))
    facts = {"home_name": "Temple Owls", "away_name": "Rice Owls"}
    straight = cmp.map_event(ledger_row("Temple Owls", "Rice Owls", start="2026-11-19T20:30Z"), owls, facts)
    swapped = cmp.map_event(ledger_row("Rice Owls", "Temple Owls", start="2026-11-19T20:30Z"), owls, facts)
    assert straight["orientation"] == "agree" and swapped["orientation"] == "reversed"


def test_opposite_contract() -> None:
    assert cmp.opposite_contract("spread", "home", -3.5) == ("away", 3.5)
    assert cmp.opposite_contract("spread", "away", 7.0) == ("home", -7.0)
    assert cmp.opposite_contract("total", "over", 48.5) == ("under", 48.5)
    assert cmp.opposite_contract("moneyline", "home", None) == ("away", None)


# ================================================================================================ snapshot facts
def snap(
    market: str,
    slug_tail: str,
    *,
    team: str,
    line: float | None,
    long_ask: float | None,
    short_ask: float | None,
    title: str = "Utah vs. Kansas",
    long_desc: str = "x",
    short_desc: str = "y",
) -> dict[str, Any]:
    return {
        "event_title": title, "market_slug": f"asc-cfb-utah-kansas-2026-10-03-{slug_tail}".rstrip("-"), "market_type": market, "team": team, "line": line,
        "long": {"ask": long_ask, "description": long_desc}, "short": {"ask": short_ask, "description": short_desc},
    }  # fmt: skip


def test_snapshot_info_eligible_spread_and_complement_side() -> None:
    r = {"market_type": "spread", "selection": "away", "line": -3.5, "market_probability": 0.52}
    s = snap("spread", "neg-3pt5", team="Utah", line=-3.5, long_ask=0.52, short_ask=0.49)
    info = cmp.snapshot_info(r, "away", "Kansas Jayhawks", "Utah Utes", s)
    assert (
        info["opp_eligible"]
        and info["ask_opp"] == 0.49
        and (info["opp_selection"], info["opp_line"]) == ("home", 3.5)
    )
    # the same snapshot read for a pick on the other team (short side)
    r2 = {"market_type": "spread", "selection": "home", "line": 3.5, "market_probability": 0.49}
    info2 = cmp.snapshot_info(r2, "home", "Kansas Jayhawks", "Utah Utes", s)
    assert info2["opp_eligible"] and info2["ask_opp"] == 0.52 and info2["snap_side"] == "short"


def test_snapshot_info_ineligible_cases() -> None:
    r = {"market_type": "spread", "selection": "away", "line": -3.5, "market_probability": 0.52}
    half = snap("spread", "1h-neg-3pt5", team="Utah", line=-3.5, long_ask=0.52, short_ask=0.49)
    assert (
        cmp.snapshot_info(r, "away", "Kansas Jayhawks", "Utah Utes", half)["opp_reason"]
        == "not_full_game_family"
    )
    one_sided = snap("spread", "neg-3pt5", team="Utah", line=-3.5, long_ask=0.52, short_ask=None)
    assert (
        cmp.snapshot_info(r, "away", "Kansas Jayhawks", "Utah Utes", one_sided)["opp_reason"]
        == "other_side_ask_missing"
    )
    wrong_game = snap(
        "spread",
        "neg-3pt5",
        team="Utah",
        line=-3.5,
        long_ask=0.52,
        short_ask=0.49,
        title="Alabama vs. Auburn",
    )
    assert cmp.snapshot_info(r, "away", "Kansas Jayhawks", "Utah Utes", wrong_game)["opp_reason"].startswith(
        "identity_"
    )
    other_line = snap("spread", "neg-7pt5", team="Utah", line=-7.5, long_ask=0.52, short_ask=0.49)
    assert (
        cmp.snapshot_info(r, "away", "Kansas Jayhawks", "Utah Utes", other_line)["opp_reason"]
        == "orientation_disagree"
    )
    far = snap("spread", "neg-3pt5", team="Utah", line=-3.5, long_ask=0.60, short_ask=0.49)
    assert (
        cmp.snapshot_info(r, "away", "Kansas Jayhawks", "Utah Utes", far)["opp_reason"] == "ask_unrecovered"
    )
    assert cmp.snapshot_info(r, "away", "Kansas Jayhawks", "Utah Utes", None)["opp_reason"] == "no_snapshot"
    mismatch = snap("moneyline", "", team="Utah", line=None, long_ask=0.52, short_ask=0.49)
    assert cmp.snapshot_info(r, "away", "Kansas Jayhawks", "Utah Utes", mismatch)["opp_eligible"] is False


def test_snapshot_info_total_and_moneyline() -> None:
    tot = snap(
        "total",
        "total-48pt5",
        team="",
        line=48.5,
        long_ask=0.51,
        short_ask=0.5,
        long_desc="Over 48.5",
        short_desc="Under 48.5",
    )
    t = cmp.snapshot_info(
        {"market_type": "total", "selection": "over", "line": 48.5, "market_probability": 0.51},
        "over",
        "Kansas Jayhawks",
        "Utah Utes",
        tot,
    )
    assert t["opp_eligible"] and (t["opp_selection"], t["opp_line"]) == ("under", 48.5)
    ml = snap("moneyline", "", team="Utah", line=None, long_ask=0.7, short_ask=0.31)
    m = cmp.snapshot_info(
        {"market_type": "moneyline", "selection": "home", "line": None, "market_probability": 0.31},
        "home",
        "Kansas Jayhawks",
        "Utah Utes",
        ml,
    )
    assert m["opp_eligible"] and m["ask_opp"] == 0.7 and m["opp_selection"] == "away"


def test_price_labels_keep_logged_triple_and_never_derive_model_opinion() -> None:
    ex = {
        "p_market_quote_provenance": "decision_time_executable_quote",
        "p_market_quote_source": "polymarket_us",
        "p_sportsbook": "polymarket_us",
    }
    assert cmp.price_labels(ex, True)["provenance_rule_label"] == "archived_two_sided_bbo"
    assert cmp.price_labels(ex, False)["provenance_rule_label"] == "executable_quote_snapshot_unrecovered"
    assert cmp.price_labels(ex, None)["provenance_rule_label"] == "executable_quote_not_checked"
    slate = {"p_market_quote_provenance": "", "p_market_quote_source": "", "p_sportsbook": "espn_consensus"}
    got = cmp.price_labels(slate, True)
    assert (
        got["provenance_rule_label"] == "indicative_slate"
        and got["provenance_logged"] == "(empty)|(empty)|espn_consensus"
    )
    assert (
        cmp.price_labels(
            {"p_market_quote_provenance": "espn_consensus_indicative", "p_sportsbook": "espn_consensus"}, True
        )["provenance_rule_label"]
        == "espn_consensus"
    )


def test_baselines_use_logged_or_eligible_opposite_price() -> None:
    rows = [
        # logged home spread at 0.5: the baseline home_spread takes it; result win -> +1
        row(event_id="g1", market="spread", frame_selection="home", line=-3.5, ask=0.5, result="win"),
        # logged away spread; the home side is eligible at 0.4: home_spread = complement of a win -> loss -1
        row(
            event_id="g2",
            market="spread",
            frame_selection="away",
            line=3.5,
            ask=0.5,
            result="win",
            snapshot={"opp_eligible": True, "ask_opp": 0.4, "opp_selection": "home", "opp_line": -3.5},
        ),
        # logged away spread, no executable opposite price: excluded and counted
        row(
            event_id="g3",
            market="spread",
            frame_selection="away",
            line=3.5,
            ask=0.5,
            result="win",
            snapshot={"opp_eligible": False},
        ),
    ]
    s = rd.baseline_stats(rows, "home_spread")
    assert (s["bets"], s["excluded_no_executable_price"]) == (2, 1)
    assert s["pnl"] == pytest.approx(1.0 - 1.0)
    dog = rd.baseline_stats(
        rows, "away_dog"
    )  # spread away with line > 0: g2 and g3 qualify at the logged price
    # g1 is a home pick (its eligible away side at 0.5 loses: -1), g2 and g3 are logged away +3.5 winners (+1 each)
    assert dog["bets"] == 3 and dog["pnl"] == pytest.approx(-1.0 + 1.0 + 1.0)
    fav = rd.baseline_stats(rows, "favourite")  # home -3.5 gives points; g2's eligible home side too
    assert fav["bets"] == 2
    ml = [
        row(
            event_id="g4",
            market="moneyline",
            frame_selection="away",
            line=None,
            ask=0.3,
            result="loss",
            snapshot={"opp_eligible": False},
        )
    ]
    assert (
        rd.baseline_stats(ml, "away_dog")["bets"] == 1
        and rd.baseline_stats(ml, "favourite")["excluded_no_executable_price"] == 1
    )


# ================================================================================================ outcome-column ban
def make_ledger(path: Path) -> None:
    con = sqlite3.connect(path)
    con.execute(rd.SCHEMA_SQL)
    payload = json.dumps(
        {
            "market_quote_provenance": "x",
            "canonical_home_team_name": "A",
            "canonical_away_team_name": "B",
            "home_score": 99,
            "result": "win",
        }
    )
    con.execute(
        "INSERT INTO ledger_records (pick_id, ledger_tier, sport, event_id, event_start_utc, market_type, selection, line, model_id, model_probability, "
        "market_probability, units, status, result, pnl_units, created_at_utc, settled_at_utc, decision_payload_json) "
        "VALUES ('p1','flat','ncaaf','401','2026-10-03T19:00Z','spread','home',-3.5,'m',0.55,0.5,1.0,'settled','win',1.0,'2026-10-03T10:00:00Z','2026-10-04T01:00:00Z',?)",
        (payload,),
    )
    con.commit()
    con.close()


def test_coverage_select_is_the_whitelist_and_returns_no_outcome(tmp_path: Path) -> None:
    db = tmp_path / "l.db"
    make_ledger(db)
    sql = cmp.coverage_sql()
    cmp.assert_outcome_free_sql(sql)
    assert (
        "result" not in sql.lower() and "pnl_units" not in sql.lower() and "settled_at_utc" not in sql.lower()
    )
    rows = cmp.read_coverage_rows(db)
    assert len(rows) == 1
    banned = {"result", "pnl_units", "settled_at_utc", "p_home_score", "p_result"}
    assert banned.isdisjoint(rows[0].keys())
    assert set(cmp.COVERAGE_COLUMNS) <= set(rows[0].keys())
    assert "p_home_score" not in rows[0]


def test_mutation_selecting_result_fails_the_coverage_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "l.db"
    make_ledger(db)
    mutated = (*cmp.COVERAGE_COLUMNS, "result")
    with pytest.raises(cmp.OutcomeSelectError):  # text guard
        cmp.read_coverage_rows(db, columns=mutated)
    with pytest.raises(cmp.OutcomeSelectError):
        cmp.read_coverage_rows(db, columns=(*cmp.COVERAGE_COLUMNS, "pnl_units"))
    # the text guard is bypassed: the sqlite authorizer still refuses to read the column
    monkeypatch.setattr(cmp, "assert_outcome_free_sql", lambda sql: None)
    for col in ("result", "pnl_units", "settled_at_utc"):
        with pytest.raises(sqlite3.DatabaseError):
            cmp.read_coverage_rows(db, columns=(*cmp.COVERAGE_COLUMNS, col))


def test_mutation_selecting_a_banned_payload_key_fails(tmp_path: Path) -> None:
    db = tmp_path / "l.db"
    make_ledger(db)
    for key in (
        "home_score",
        "away_score",
        "result",
        "pnl_units",
        "closing_line",
        "probability_clv",
        "research_pnl_units",
        "void_reason",
    ):
        with pytest.raises(cmp.OutcomeSelectError):
            cmp.read_coverage_rows(db, paths=(*cmp.PAYLOAD_PATHS, key))
    with pytest.raises(
        cmp.OutcomeSelectError
    ):  # a path outside the whitelist that is not on the word list is refused too
        cmp.read_coverage_rows(db, paths=(*cmp.PAYLOAD_PATHS, "model_probability_raw"))
    with pytest.raises(cmp.OutcomeSelectError):
        cmp.assert_outcome_free_sql("SELECT ledger_tier FROM ledger_events")


def test_whitelists_contain_no_banned_word() -> None:
    for name in (*cmp.COVERAGE_COLUMNS, *cmp.PAYLOAD_PATHS):
        assert not any(w in name.lower() for w in cmp.BANNED_SQL_WORDS), name


# ================================================================================================ outcomes, drift, one read
def test_outcome_loader_refuses_without_token_and_the_real_ledger_in_synthetic_mode(
    tmp_path: Path, token: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "l.db"
    make_ledger(db)
    with pytest.raises(SealedError):
        rd.load_ledger_outcomes(db, ["flat|p1"], token=None)
    out = rd.load_ledger_outcomes(db, ["flat|p1"], token=token)
    assert out["flat|p1"]["result"] == "win" and out["flat|p1"]["pnl_units"] == 1.0
    # a runtime root whose ledger IS the path handed to the synthetic loader: refused
    root = tmp_path / "runtime"
    (root / "ledgers").mkdir(parents=True)
    real = root / "ledgers" / "ledgers.db"
    make_ledger(real)
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(root))
    with pytest.raises(SealedError, match="real ledger"):
        rd.load_ledger_outcomes(real, ["flat|p1"], token=None, synthetic=True)


def test_join_outcomes_counts_drift_and_other_results() -> None:
    rows = [row(key=f"flat|{i}", pick_id=str(i), ask=0.5, line=-3.5, units=1.0) for i in range(7)]
    ok = {
        "status": "settled",
        "result": "win",
        "pnl_units": 1.0,
        "units": 1.0,
        "ask": 0.5,
        "line": -3.5,
        "model_probability": 0.55,
    }
    outcomes = {
        "flat|0": ok,
        "flat|1": {**ok, "status": "archived"},
        "flat|2": {**ok, "ask": 0.55},
        "flat|3": {**ok, "line": -4.5},
        "flat|4": {**ok, "units": 2.0},
        "flat|5": {**ok, "result": "void"},
        # flat|6 is gone
    }
    kept, audit = rd.join_outcomes(rows, outcomes)
    assert [r["key"] for r in kept] == ["flat|0"]
    assert audit == {
        "ask_changed": 1,
        "joined": 1,
        "line_changed": 1,
        "other_result": 1,
        "row_gone": 1,
        "status_changed": 1,
        "units_changed": 1,
    }


def test_one_read_refused_whatever_the_addendum_sha(tmp_path: Path) -> None:
    log = tmp_path / "read_log.jsonl"
    cmp.claim_read("a" * 64, path=log, spec_sha="s" * 64, head="h", what="first")
    with pytest.raises(SealedError, match="already logged"):
        cmp.claim_read("a" * 64, path=log, spec_sha="s" * 64, head="h", what="second")
    with pytest.raises(SealedError, match="already logged"):  # a re-pinned addendum cannot buy a second read
        cmp.claim_read("b" * 64, path=log, spec_sha="s" * 64, head="h", what="re-pinned")
    lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert (
        len(lines) == 1
        and lines[0]["season_set"] == cmp.SEASON_SET
        and lines[0]["addendum_sha256"] == "a" * 64
    )


def test_sealed_loaders_refuse_without_token() -> None:
    with pytest.raises(SealedError):
        rd.load_replay([2025], token=None)
    with pytest.raises(SealedError):
        rd.load_closes({"1": "2026-10-01T00:00Z"}, [2026], token=None)
    with pytest.raises(SealedError):
        rd.eval_rows([], SimpleNamespace(by_id={}), [2025], token=None)
    with pytest.raises(SealedError):
        rd.v52_reference_rows([], SimpleNamespace(by_id={}), 2025, token=None, replay={})


def test_grade_consistency_against_frame_scores(token: Any) -> None:
    frame = SimpleNamespace(
        by_id={
            "g1": SimpleNamespace(season=2026, final=True, home_score=30, away_score=20),
            "g2": SimpleNamespace(season=2026, final=True, home_score=24, away_score=24),
        }
    )
    rows = [
        row(event_id="g1", market="spread", frame_selection="home", line=-7.5, result="win"),  # 10 - 7.5 > 0
        row(event_id="g1", market="total", frame_selection="over", line=49.5, result="win"),  # 50 > 49.5
        row(event_id="g2", market="moneyline", frame_selection="home", line=None, result="push"),
        row(
            event_id="g1", market="spread", frame_selection="away", line=7.5, result="win"
        ),  # disagrees: away +7.5 loses by 2.5
    ]
    got = rd.grade_consistency(rows, frame, token=token)
    assert got == {"agree": 3, "disagree": 1, "unknown": 0}
    with pytest.raises(SealedError):
        rd.grade_consistency(rows, frame, token=None)


def test_synthetic_ledger_roundtrip(tmp_path: Path, token: Any) -> None:
    rows = [row(key=f"flat|{i}", pick_id=str(i), event_id=f"g{i}", ask=0.5, units=1.0) for i in range(30)]
    db = tmp_path / "s.db"
    rd.synthetic_ledger(db, rows)
    out = rd.load_ledger_outcomes(db, [r["key"] for r in rows], token=None, synthetic=True)
    assert len(out) == 30 and {o["result"] for o in out.values()} <= {"win", "loss", "push"}


# ================================================================================================ pin guard and audit
def test_pin_failures_detect_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    add = tmp_path / "addendum.json"
    stamp = tmp_path / "addendum.sha256"
    cov = tmp_path / "cov.json"
    spec = tmp_path / "spec.json"
    spec_stamp = tmp_path / "spec.sha256"
    preds = tmp_path / "preds.jsonl"
    for p, obj in ((cov, {"pick_keys_sha256": "k"}), (spec, {"a": 1})):
        p.write_text(json.dumps(obj), encoding="utf-8")
    spec_stamp.write_text(nf_common.canonical_sha256({"a": 1}) + "\n", encoding="utf-8")
    preds.write_text(json.dumps({"x": 1}) + "\n", encoding="utf-8")
    for name, value in (
        ("ADDENDUM", add),
        ("ADDENDUM_STAMP", stamp),
        ("COVERAGE", cov),
        ("SPEC", spec),
        ("SPEC_STAMP", spec_stamp),
        ("PICK_PRED", preds),
        ("PRED_2025_26", preds),
    ):
        monkeypatch.setattr(cmp, name, value)
    monkeypatch.setattr(
        cmp,
        "_pred_sha",
        lambda p: nf_common.canonical_sha256(
            [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
        ),
    )
    inputs = {"v5_replay_rows": "r" * 64, "espn_lines_a": "e" * 64}
    monkeypatch.setattr(cmp, "input_file_shas", lambda: dict(inputs))
    doc = {
        "pins": {
            "input_file_shas": dict(inputs),
            "spec_sha256": nf_common.canonical_sha256({"a": 1}), "coverage_sha256": nf_common.canonical_sha256({"pick_keys_sha256": "k"}), "pick_keys_sha256": "k",
            "pick_predictions_content_sha256": cmp._pred_sha(preds), "predictions_2025_2026_content_sha256": cmp._pred_sha(preds), "harness_shas": cmp.harness_shas(),
        }
    }  # fmt: skip
    nf_common.write_json(add, doc)
    stamp.write_text(cmp.addendum_sha(add) + "  x\n", encoding="utf-8")
    assert cmp.pin_failures(committed_check=False) == []
    inputs["v5_replay_rows"] = "x" * 64  # an untracked data file changed after the pin
    assert any("input file v5_replay_rows" in f for f in cmp.pin_failures(committed_check=False))
    inputs["v5_replay_rows"] = "r" * 64
    stamp.write_text("0" * 64 + "  x\n", encoding="utf-8")  # stamp no longer equals the addendum
    assert any("stamp" in f for f in cmp.pin_failures(committed_check=False))
    stamp.write_text(cmp.addendum_sha(add) + "  x\n", encoding="utf-8")
    cov.write_text(
        json.dumps({"pick_keys_sha256": "changed"}), encoding="utf-8"
    )  # coverage edited after the pin
    assert any("coverage_sha256" in f for f in cmp.pin_failures(committed_check=False))
    cov.write_text(json.dumps({"pick_keys_sha256": "k"}), encoding="utf-8")
    preds.write_text(json.dumps({"x": 2}) + "\n", encoding="utf-8")  # predictions edited after the pin
    assert any("predictions" in f for f in cmp.pin_failures(committed_check=False))
    preds.write_text(json.dumps({"x": 1}) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        cmp, "harness_shas", lambda: {**doc["pins"]["harness_shas"], "nf_cmpread": "0" * 64}
    )  # a harness file changed
    assert any("nf_cmpread" in f for f in cmp.pin_failures(committed_check=False))
    # not committed: the toy paths are outside git, so the committed check refuses
    monkeypatch.setattr(cmp, "harness_shas", lambda: doc["pins"]["harness_shas"])
    monkeypatch.setattr(
        cmp, "rel", lambda p: "scripts/ncaaf_research/model_261128/does_not_exist_261128.json"
    )
    assert any("not committed clean" in f for f in cmp.pin_failures(committed_check=True))


def test_token_only_after_the_pin_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cmp, "pin_failures", lambda **kw: ["addendum differs from its stamp"])
    with pytest.raises(SealedError, match="pin guard refused"):
        cmp.issue_token()


def test_timestamp_audit_flags_violations() -> None:
    ok = {
        "pick_id": "a",
        "no_call": None,
        "T_row": "2026-10-03T09:00:00Z",
        "created_at_utc": "2026-10-03T12:00:00.5Z",
        "max_admitted_kickoff": "2026-10-02T02:00:00Z",
        "et_date": "2026-10-03",
    }
    assert cmp.timestamp_audit([ok])["violations"] == 0
    late_history = {
        **ok,
        "pick_id": "b",
        "max_admitted_kickoff": "2026-10-03T06:00:00Z",
    }  # + 5 h is after T_row
    after_created = {
        **ok,
        "pick_id": "c",
        "created_at_utc": "2026-10-03T08:00:00Z",
    }  # T_row after the row was created
    same_day = {
        **ok,
        "pick_id": "d",
        "max_admitted_kickoff": "2026-10-03T00:30:00Z",
        "T_row": "2026-10-03T09:00:00Z",
    }  # admitted game on the pick's ET date? ET date 2026-10-02 < ok
    got = cmp.timestamp_audit([ok, late_history, after_created, same_day])
    assert got["violations"] == 2 and {v["pick"] for v in got["violating"]} == {"b", "c"}
    assert cmp.timestamp_audit([{**ok, "no_call": "NO_CALL_X"}])["checked"] == 0


def test_cells_label_and_verdicts_on_synthetic_rows() -> None:
    rows = []
    for i in range(40):
        rows.append(row(key=f"flat|{i}", pick_id=str(i), event_id=f"g{i}", model_id="cfb-structural-v5.2" if i % 2 else "cfb-structural-v5", market="spread" if i % 4 < 2 else "total",
                        selection="home", frame_selection="home" if i % 4 < 2 else "over", result="win" if i % 3 else "loss", pnl_units=0.9 if i % 3 else -1.0, created_at_utc=f"2026-10-03T10:{i:02d}:00Z"))  # fmt: skip
    built = rd.build_cells(rows)
    cells = built["cells"]
    assert (
        "flat|ALL|ALL|ALL" in cells
        and "flat|FAMILY_v4_v5|spread|ALL" in cells
        and "main|ALL|ALL|ALL" not in cells
    )
    assert cells["flat|cfb-structural-v5.2|ALL|ALL"]["headline_family"] is True
    assert cells["flat|cfb-structural-v5|spread|archived_two_sided_bbo"]["headline_family"] is False
    assert built["multiplicity"]["cells"] == len(cells)
    lab = rd.label_cells(cells)
    assert all("exploratory" in d for d in lab["distinguishable_cells"])
    v = rd.verdicts(cells)
    assert "flat|spread|new_minus_cfb-structural-v5.2" in v and set(
        v["flat|spread|new_minus_cfb-structural-v5.2"]
    ) == {"0.000", "0.035", "0.050"}
    assert all(
        x["verdict"] in ("distinguishable", "not distinguishable") for per in v.values() for x in per.values()
    )


def test_leak_suspect_tripwires() -> None:
    res = {
        "tripwire_margin_mae_vs_close": {"2025": {"hit": True, "new": 11.0, "close": 12.0}},
        "tripwire_spread_win_rate": {"ALL": {"hit": False}},
    }
    assert rd.leak_suspect(res)["leak_suspect"] is True
    assert rd.leak_suspect({"tripwire_spread_win_rate": {"ALL": {"hit": False}}})["leak_suspect"] is False
    cells = {
        "flat|ALL|spread|ALL": {"new_model": {"0.000": {"W": 120, "L": 80}}},
        "main|ALL|spread|ALL": {"new_model": {"0.000": {"W": 3, "L": 2}}},
    }
    tw = rd.spread_win_rate_tripwire(cells)["ALL"]
    assert tw["decided_bets"] == 205 and tw["hit"] is True  # 123 / 205 = 60%
    cells["flat|ALL|spread|ALL"]["new_model"]["0.000"] = {"W": 50, "L": 50}
    assert rd.spread_win_rate_tripwire(cells)["ALL"]["hit"] is False


# ================================================================================================ report and pinned outputs
def test_report_check_rejects_american_odds_and_missing_sections(tmp_path: Path) -> None:
    res = {
        "label": "X",
        "errors": {},
        "cells": {},
        "verdicts": {},
        "multiplicity": {},
        "leak_suspect": {"leak_suspect": False, "hits": []},
    }
    text = nf_report.render(res)
    p = tmp_path / "r.md"
    p.write_text(text, encoding="utf-8")
    assert nf_report.check(p) == []
    p.write_text(text + "\nprice +150 here\n", encoding="utf-8")
    assert any("american" in f.lower() for f in nf_report.check(p))
    p.write_text(text.replace("## 6. The loss report's eight questions", ""), encoding="utf-8")
    assert any("missing section" in f for f in nf_report.check(p))


# The later 2026 comparison harness (261129) reuses this one's read guards. It is outside the pinned closure.
LATER_HARNESSES = ("nf_fable26", "nf_fable26_pin")


def _local_import_closure(*roots: str) -> set[str]:
    seen: set[str] = set()
    todo = list(roots)
    while todo:
        stem = todo.pop()
        path = SCRIPTS / f"{stem}.py"
        if stem in seen or not path.exists():
            continue
        seen.add(stem)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                todo += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                todo.append(node.module)
    return seen


def test_no_pinned_module_imports_the_harness() -> None:
    """The spec pins the import closure of nf_predict / nf_spec / nf_fit: a harness import from there would invalidate it."""
    assert not _local_import_closure("nf_predict", "nf_spec", "nf_fit") & set(LATER_HARNESSES)
    for path in SCRIPTS.glob("nf_*.py"):
        if path.stem in (*cmp.HARNESS_MODULES, *cmp.INFORMATIONAL_MODULES, *LATER_HARNESSES):
            continue
        text = path.read_text(encoding="utf-8")
        for name in (*cmp.HARNESS_MODULES, *cmp.INFORMATIONAL_MODULES):
            assert f"import {name}" not in text and f"from {name} " not in text, (path.name, name)


def test_committed_pick_predictions_are_consistent_with_the_coverage() -> None:
    cov_path, pred_path = cmp.COVERAGE, cmp.PICK_PRED
    if not cov_path.exists() or not pred_path.exists():
        pytest.skip("coverage not generated")
    cov = json.loads(cov_path.read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in pred_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    keys = sorted(r["key"] for r in rows)
    assert len(set(keys)) == len(keys) == cov["pick_count"]
    assert nf_common.canonical_sha256(keys) == cov["pick_keys_sha256"]
    for r in rows:
        nf_common.assert_no_outcome_keys(r)
        assert "result" not in r and "pnl_units" not in r
    assert sum(cov["counts_tier_model_market_provenance"].values()) == cov["pick_count"]
    mapped = [r for r in rows if r["mapped"]]
    assert all(r.get("new_no_call") is not None or r.get("p_nopush") is not None for r in mapped)
    assert cov["timestamp_audit"]["violations"] == 0


def test_cmd_read_order_pin_then_preflight_then_claim_then_read_and_failure_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, token: Any
) -> None:
    calls: list[str] = []

    def rec(name: str, value: Any) -> Any:
        calls.append(name)
        return value

    monkeypatch.setattr(cmp, "pin_failures", lambda **kw: rec("pin", []))
    monkeypatch.setattr(rd, "preflight", lambda: rec("preflight", {"ok": True, "failures": []}))
    monkeypatch.setattr(cmp, "issue_token", lambda: rec("token", token))
    monkeypatch.setattr(cmp, "read_stamp", lambda p: "s" * 64)
    monkeypatch.setattr(cmp, "claim_read", lambda *a, **k: rec("claim", None))
    monkeypatch.setattr(cmp, "RESULT", tmp_path / "result.json")

    def boom(**kw: Any) -> Any:
        calls.append("read")
        raise RuntimeError("block failed")

    monkeypatch.setattr(rd, "full_read", boom)
    assert cmp.cmd_read(SimpleNamespace()) == 0
    assert calls == ["pin", "preflight", "token", "claim", "read"]
    assert (
        "RuntimeError: block failed"
        in json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["errors"]["full_read"]
    )
    # a failing pin or preflight refuses before any claim
    calls.clear()
    monkeypatch.setattr(cmp, "pin_failures", lambda **kw: ["dirty"])
    assert cmp.cmd_read(SimpleNamespace()) == 1 and calls == []
    monkeypatch.setattr(cmp, "pin_failures", lambda **kw: [])
    monkeypatch.setattr(rd, "preflight", lambda: {"ok": False, "failures": ["x"]})
    assert cmp.cmd_read(SimpleNamespace()) == 1 and "claim" not in calls


def test_secondary_calibrated_probability_only_in_range_and_labelled() -> None:
    in_range = row(
        p_nopush=0.4, p_nopush_cal_close_anchored=0.6, cal_in_fitted_range_cal_close_anchored=True, ask=0.5
    )
    assert (
        rd.decide(in_range, 0.0)["side"] == "opp"
    )  # raw 0.4 prefers the other side (eligible at 0.5: edge 0.1)
    assert (
        rd.decide(in_range, 0.0, secondary=True)["side"] == "same"
    )  # calibrated 0.6 takes the logged side (edge 0.1)
    out_of_range = {**in_range, "cal_in_fitted_range_cal_close_anchored": False}
    assert rd.decide(out_of_range, 0.0, secondary=True)["side"] == "cal_out_of_range"
    s = rd.new_model_stats([in_range, out_of_range], 0.0, secondary=True)
    assert s["bets"] == 1 and s["decisions"] == {"cal_out_of_range": 1, "same": 1}
    cell, _ = rd.one_cell([in_range], "flat", "m1", "total", "ALL", False)
    sec = cell["new_model_secondary_cal_close_anchored"]
    assert sec["label"].startswith("SECONDARY") and set(sec["by_threshold"]) == {"0.000", "0.035", "0.050"}
    # a spread / moneyline calibrator is none: calibrated == raw, so both views agree
    same = row(p_nopush=0.6, p_nopush_cal_close_anchored=0.6, cal_in_fitted_range_cal_close_anchored=True)
    assert rd.decide(same, 0.0)["side"] == rd.decide(same, 0.0, secondary=True)["side"]
    assert (
        rd.decide(row(new_no_call="NO_CALL_NEUTRAL_UNKNOWN"), 0.0, secondary=True)["side"] == "no_prediction"
    )


def test_one_bad_cell_is_recorded_not_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        row(
            key=f"flat|{i}",
            event_id=f"g{i}",
            market="spread" if i % 2 else "total",
            frame_selection="home" if i % 2 else "over",
        )
        for i in range(6)
    ]
    real = rd.one_cell

    def flaky(crows: Any, tier: str, model: str, market: str, prov: str, head: bool) -> Any:
        if market == "total" and model == "m1" and prov == "ALL":
            raise ZeroDivisionError("boom")
        return real(crows, tier, model, market, prov, head)

    monkeypatch.setattr(rd, "one_cell", flaky)
    built = rd.build_cells(rows)
    bad = built["cells"]["flat|m1|total|ALL"]
    assert bad["error"].startswith("ZeroDivisionError") and bad["paired_new_minus_production"] == {}
    assert "error" not in built["cells"]["flat|m1|spread|ALL"]
    assert built["multiplicity"]["cells_with_error"] == 1
    assert (
        rd.label_cells(built["cells"]) is not None and rd.verdicts(built["cells"]) is not None
    )  # downstream tolerates it
    assert "flat" in nf_report.render(
        {
            "label": "x",
            "cells": built["cells"],
            "verdicts": {},
            "multiplicity": built["multiplicity"],
            "errors": {},
        }
    )


def test_load_replay_skips_unparseable_rows_and_counts_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "replay.jsonl"
    f.write_text(
        NL.join(
            [
                json.dumps({"event_id": "1", "season": 2023, "raw_margin": 3.0, "raw_total": 50.0}),
                json.dumps({"event_id": "2", "season": 2024, "raw_margin": None, "raw_total": 50.0}),
                json.dumps({"event_id": "3", "season": 2024, "raw_margin": "x", "raw_total": 50.0}),
                json.dumps({"event_id": "4", "season": 2024, "raw_total": 50.0}),
                json.dumps({"event_id": "5", "season": 2024, "raw_margin": 1.5, "raw_total": 41.0}),
                json.dumps(
                    {"event_id": "6", "season": 2026, "raw_margin": None, "raw_total": 41.0}
                ),  # later season: never parsed
            ]
        )
        + NL,
        encoding="utf-8",
    )
    monkeypatch.setattr(rd, "REPLAY", f)
    out, audit = rd.load_replay([2024], token=None)
    assert sorted(out) == ["1", "5"] and audit == {"rows_kept": 2, "rows_unparseable_skipped": 3}


def test_accuracy_block_isolates_a_failed_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    games = {
        f"g{i}": SimpleNamespace(season=2024, final=True, home_score=30 + i, away_score=20) for i in range(12)
    }
    frame = SimpleNamespace(by_id=games)
    preds = [
        {"event_id": f"g{i}", "season": 2024, "no_call": None, "game_class": "FBS-FBS", "min_gp": 8, "week": 9, "postseason": False,
         "mu_margin": 9.0, "mu_total": 50.0, "p_home_win": 0.7, "v2_mu_margin": 9.5, "v2_mu_total": 49.0, "v2_p_home_win": 0.71,
         "elo_mu_margin": 8.0, "elo_mu_total": 51.0, "elo_p_home_win": 0.68, "et_date": f"2024-10-{i + 1:02d}", "kickoff_utc": "2024-10-05T16:00:00Z"}
        for i in range(12)
    ]  # fmt: skip
    monkeypatch.setattr(rd, "load_closes", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("closes down")))
    monkeypatch.setattr(
        rd, "load_replay", lambda *a, **k: ({}, {"rows_kept": 0, "rows_unparseable_skipped": 0})
    )
    acc = rd.accuracy_block(preds, frame, [2024], token=None, sigma_close=13.0, label="t")
    block = acc["2024"]
    assert "RuntimeError: closes down" in block["errors"]["closes"]
    assert "v52_reconstruction" in block["errors"]  # empty fit: recorded, not fatal
    assert block["metrics"]["new"]["all"]["n"] == 12 and block["metrics"]["elo"]["all"]["n"] == 12
    assert block["metrics"]["new"]["all"]["margin_mae"] == pytest.approx(
        np.mean([abs((10 + i) - 9.0) for i in range(12)])
    )


def test_committed_pick_predictions_prices_and_kickoffs_are_sane() -> None:
    if not cmp.PICK_PRED.exists():
        pytest.skip("coverage not generated")
    rows = [json.loads(x) for x in cmp.PICK_PRED.read_text(encoding="utf-8").splitlines() if x.strip()]
    for r in rows:
        assert 0.0 < float(r["ask"]) < 1.0, r["key"]  # flat_return divides by the ask
        assert r["event_start_utc"] >= "2026-08-29", r[
            "key"
        ]  # the pick set is the 2026 season (the SQL has no date filter)
        assert r["ledger_tier"] in ("flat", "main") and r["market"] in rd.MARKETS
        if r["market"] != "moneyline":
            assert r["line"] is not None


# ================================================================================================ neutral-flag source (switch 2026-11-28)
def test_resolve_neutral_priority_disagreement_and_missing() -> None:
    both_agree = cmp.resolve_neutral(True, "True")
    assert both_agree == {
        "neutral_site": True,
        "neutral_source": cmp.NEUTRAL_SOURCE,
        "neutral_disagreement": False,
    }
    # both present and different: the games table wins, the disagreement is flagged
    clash = cmp.resolve_neutral(False, "True")
    assert (
        clash["neutral_site"] is False
        and clash["neutral_source"] == cmp.NEUTRAL_SOURCE
        and clash["neutral_disagreement"] is True
    )
    # games table missing: the ledger's own decision-time flag, text or bool
    for raw, want in (("True", True), ("False", False), (True, True), (" false ", False)):
        got = cmp.resolve_neutral(None, raw)
        assert (
            got["neutral_site"] is want
            and got["neutral_source"] == cmp.LEDGER_NEUTRAL_SOURCE
            and got["neutral_disagreement"] is False
        )
    # missing in both (or unparseable): unknown, never defaulted to False
    for raw in (None, "", "maybe", 1, "None"):
        got = cmp.resolve_neutral(None, raw)
        assert got["neutral_site"] is None and got["neutral_disagreement"] is False
    assert cmp.parse_flag("TRUE") is True and cmp.parse_flag(0) is None


def test_ledger_neutral_flag_selected_through_the_whitelisted_feature_path(tmp_path: Path) -> None:
    db = tmp_path / "l.db"
    make_ledger(db)
    con = sqlite3.connect(db)
    con.execute(
        "UPDATE ledger_records SET feature_payload_json = ? WHERE pick_id = 'p1'",
        (json.dumps({"features": {"is_neutral_site": "True", "home_score": 99}, "result": "win"}),),
    )
    con.commit()
    con.close()
    rows = cmp.read_coverage_rows(db)
    assert rows[0][cmp.LEDGER_NEUTRAL_KEY] == "True"
    assert not any(
        "score" in k or k.endswith("result") for k in rows[0]
    )  # nothing else of the feature payload came along
    assert "features.is_neutral_site" in cmp.FEATURE_PATHS


def test_mutations_on_the_feature_payload_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "l.db"
    make_ledger(db)
    for bad in ("features.home_score", "features.model_input_snapshot", "result", "features"):
        with pytest.raises(cmp.OutcomeSelectError):
            cmp.read_coverage_rows(db, feature_paths=(*cmp.FEATURE_PATHS, bad))
    with pytest.raises(cmp.OutcomeSelectError):  # the whole payload column, not a whitelisted path
        cmp.read_coverage_rows(db, columns=(*cmp.COVERAGE_COLUMNS, "feature_payload_json"))
    with pytest.raises(cmp.OutcomeSelectError):  # a decision-payload path borrowed for the feature column
        cmp.assert_outcome_free_sql(
            "SELECT json_extract(feature_payload_json, '$.sportsbook') FROM ledger_records"
        )
    with pytest.raises(cmp.OutcomeSelectError):  # a feature path borrowed for the decision column
        cmp.assert_outcome_free_sql(
            "SELECT json_extract(decision_payload_json, '$.features.is_neutral_site') FROM ledger_records"
        )
    with pytest.raises(cmp.OutcomeSelectError):  # a JSON path outside json_extract
        cmp.assert_outcome_free_sql(
            "SELECT ledger_tier FROM ledger_records WHERE x = '$.features.is_neutral_site'"
        )
    # the authorizer still refuses the outcome columns with the text guard bypassed
    monkeypatch.setattr(cmp, "assert_outcome_free_sql", lambda sql: None)
    for col in ("result", "pnl_units", "settled_at_utc"):
        with pytest.raises(sqlite3.DatabaseError):
            cmp.read_coverage_rows(db, columns=(*cmp.COVERAGE_COLUMNS, col))


def test_build_requests_uses_games_table_first_then_the_ledger_flag() -> None:
    game = SimpleNamespace(
        et="2026-10-03",
        kickoff=nf_common.parse_kickoff("2026-10-03T19:00Z"),
        home_id="1",
        away_id="2",
        season=2026,
        week=5,
        postseason=False,
    )
    frame = SimpleNamespace(by_id={f"e{i}": game for i in range(4)}, games=[])
    facts = {
        f"e{i}": {"home_name": "Kansas Jayhawks", "away_name": "Utah Utes", "neutral": n}
        for i, n in enumerate([True, None, None, False])
    }

    def ledger(i: int, flag: Any) -> dict[str, Any]:
        return {
            "pick_id": f"p{i}", "ledger_tier": "flat", "model_id": "m", "event_id": f"e{i}", "event_start_utc": "2026-10-03T19:00Z", "market_type": "total",
            "selection": "over", "line": 48.5, "units": 1.0, "market_probability": 0.5, "model_probability": 0.5, "edge": 0.0, "created_at_utc": "2026-10-03T10:00:00Z",
            "status": "settled", "p_canonical_home_team_name": "Kansas Jayhawks", "p_canonical_away_team_name": "Utah Utes", cmp.LEDGER_NEUTRAL_KEY: flag,
        }  # fmt: skip

    rows = [ledger(0, "False"), ledger(1, "True"), ledger(2, None), ledger(3, "False")]
    cov, reqs = cmp.build_requests(rows, frame, facts, {}, "2026-11-28T00:30:00Z")
    got = {
        c["event_id"]: (c["neutral_site"], c["neutral_source_used"], c["neutral_disagreement"]) for c in cov
    }
    assert got["e0"] == (True, cmp.NEUTRAL_SOURCE, True)  # games table wins, the clash is counted
    assert got["e1"] == (True, cmp.LEDGER_NEUTRAL_SOURCE, False)
    assert got["e2"] == (None, "none", False)  # missing in both: stays unknown
    assert got["e3"] == (False, cmp.NEUTRAL_SOURCE, False)
    by_id = {r["event_id"]: r for r in reqs}
    assert by_id["e1"]["neutral_site"] is True and by_id["e1"]["neutral_source"] == cmp.LEDGER_NEUTRAL_SOURCE
    assert by_id["e2"]["neutral_site"] is None
    s = cmp.summarize([{**c, "market": "total", "provenance_rule_label": "x"} for c in cov])
    assert s["neutral_source_by_tier"]["flat|disagreement_games_table_vs_ledger_flag"] == 1


# ================================================================================================ pre-read review fixes
def synthetic_rows(n: int = 24) -> list[dict[str, Any]]:
    out = []
    for i in range(n):
        out.append(
            row(
                key=f"flat|{i}",
                pick_id=str(i),
                ledger_tier="flat",
                event_id=f"g{i}",
                market="spread" if i % 2 else "total",
                frame_selection="home" if i % 2 else "over",
                selection="home" if i % 2 else "over",
                units=1.0,
                ask=0.5,
                created_at_utc=f"2026-10-03T10:{i:02d}:00Z",
            )
        )
    return out


def test_memory_error_loading_the_frame_keeps_the_ledger_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, token: Any
) -> None:
    import nf_frame

    rows = synthetic_rows()
    db = tmp_path / "s.db"
    rd.synthetic_ledger(db, rows)

    def boom() -> Any:
        raise MemoryError("frame does not fit")

    monkeypatch.setattr(nf_frame, "load_frame", boom)
    monkeypatch.setattr(cmp, "RESULT", tmp_path / "result.json")
    seen: list[set[str]] = []

    def checkpoint(res: Any) -> None:
        seen.append(set(res))
        cmp.write_result_atomic(res)

    res = rd.full_read(token=token, checkpoint=checkpoint, rows=rows, db=db, synthetic=True)
    assert "MemoryError: frame does not fit" in res["errors"]["accuracy"]
    assert res["joined_rows"] == len(rows) and res["cells"] and res["verdicts"] is not None
    on_disk = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert on_disk["cells"] and "accuracy" not in on_disk and "MemoryError" in on_disk["errors"]["accuracy"]
    assert (
        "cells" in seen[0]
    )  # the first checkpoint already holds the ledger comparison, before any accuracy input
    assert not (tmp_path / "result.json.tmp").exists()


def test_a_crash_inside_a_checkpoint_keeps_the_previous_complete_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "result.json"
    monkeypatch.setattr(cmp, "RESULT", target)
    cmp.write_result_atomic({"label": "first", "errors": {}})
    real_write = cmp.write_json

    def half(path: Path, obj: Any) -> None:
        real_write(path, obj)
        raise OSError("disk full after the temp write")

    monkeypatch.setattr(cmp, "write_json", half)
    with pytest.raises(OSError):
        cmp.write_result_atomic({"label": "second", "errors": {}})
    assert json.loads(target.read_text(encoding="utf-8"))["label"] == "first"


def test_error_cells_do_not_break_the_tripwire_labels_verdicts_or_renderer() -> None:
    err = rd.error_cell([], "flat", "ALL", "spread", "ALL", False, "ZeroDivisionError: x")
    assert err["new_model"] == {}
    cells = {"flat|ALL|spread|ALL": err, "flat|ALL|ALL|ALL": err}
    tw = rd.spread_win_rate_tripwire(cells)
    assert tw["ALL"]["decided_bets"] == 0 and tw["ALL"]["hit"] is False
    assert rd.label_cells(cells) == {"distinguishable_cells": [], "headline_family_cells": []}
    assert rd.verdicts({"flat|cfb-structural-v5.2|spread|ALL": err}) == {
        "flat|spread|new_minus_cfb-structural-v5.2": {}
    }
    res = {
        "label": "x",
        "cells": cells,
        "errors": {"accuracy": "MemoryError: x"},
        "leak_suspect": rd.leak_suspect({"tripwire_spread_win_rate": tw}),
    }
    text = nf_report.render(res)
    assert "No tripwire hit: the new model's margin MAE" not in text
    assert "NOT EVALUATED: margin MAE vs the ESPN close" in text and "block failed: accuracy" in text
    assert "block failed: the 2025 / 2026 accuracy block did not complete" in text
    assert "Cells that failed (block failed)" in text


def test_run_read_blocks_fail_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, token: Any
) -> None:
    rows = synthetic_rows()
    db = tmp_path / "s.db"
    rd.synthetic_ledger(db, rows)
    monkeypatch.setattr(rd, "label_cells", lambda cells: (_ for _ in ()).throw(KeyError("labels")))
    res = rd.run_read(token=token, rows=rows, db=db, synthetic=True)
    assert (
        "KeyError" in res["errors"]["labels"]
        and res["verdicts"] is not None
        and res["tripwire_spread_win_rate"] is not None
    )
    assert (
        res["leak_suspect"]["spread_tripwire_evaluated"] is True
        and res["leak_suspect"]["close_tripwire_evaluated"] is False
    )


def test_ledger_status_facts_counts_changed_and_later_settled_rows() -> None:
    keys = {"flat|1", "flat|2", "main|3"}
    status = {
        "flat|1": "settled",
        "flat|2": "archived",
        "main|3": "settled",
        "flat|9": "settled",
        "flat|10": "open",
        "main|11": "settled",
    }
    got = rd.ledger_status_facts(keys, status)
    assert got["pinned_keys_present_in_ledger"] == 3 and got["pinned_keys_no_longer_settled_count"] == 1
    assert got["pinned_keys_no_longer_settled"] == ["flat|2"] and got["settled_after_pin_out_of_scope"] == 2


def test_coverage_sql_filters_the_season_start() -> None:
    assert "event_start_utc >= '2026-08-29'" in cmp.coverage_sql()
    cmp.assert_outcome_free_sql(cmp.coverage_sql())


def test_renderer_prints_every_required_block_and_the_caveats() -> None:
    rows = synthetic_rows(30)
    for i, r in enumerate(rows):
        r["result"], r["pnl_units"] = ("win" if i % 3 else "loss"), (0.9 if i % 3 else -1.0)
        r["model_id"] = "cfb-structural-v5.2" if i % 2 else "cfb-structural-v5"
        r["p_nopush_cal_close_anchored"], r["cal_in_fitted_range_cal_close_anchored"] = 0.55, True
    built = rd.build_cells(rows)
    res = {"label": "T", "errors": {}, "cells": built["cells"], "multiplicity": built["multiplicity"], "verdicts": rd.verdicts(built["cells"]),
           "leak_suspect": {"leak_suspect": False, "hits": [], "close_tripwire_evaluated": True, "spread_tripwire_evaluated": True}}  # fmt: skip
    text = nf_report.render(res)
    for needle in (
        "new-model decision counts per cell and threshold",
        "production restricted to logged edge >= threshold",
        "SECONDARY new model on the close-anchored calibrated probability (`_cal_close_anchored`",
        "ROI with taker fee (sensitivity)",
        "Conditioning caveat",
        "No minimum-games floor",
        "(n=",
        "post-game `game_class` and `neutral` labels",
        "12 predicted flat rows per market",
        "pin-time set",
        "selection-biased",
    ):
        assert needle in text, needle
    assert "opp_no_price" in text and "| games |" in text
