"""NCAAF forward read (quick-261127-fwd-ncaaf-forward-read) tests.

Synthetic fixtures for every outcome path: no test reads a 2026 outcome (the opt-in loaders are pointed at temp
files). The phase-1 guard checks read the real pinned source only to prove it still refuses 2026.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research" / "forward_261127"))

import forward as fw
import forward_core as fc

nc = fc.nc


# ------------------------------------------------------------------------------------------------ pins
def test_addendum_and_amendment_match_their_stamps():
    ok, sha = fw.rule_sha()
    assert ok, sha
    ok_a1, _ = fw.a1_sha()
    assert ok_a1
    rule = json.loads(fw.RULE_PATH.read_text(encoding="utf-8"))
    assert rule["K"] == 2
    for name, p in fw.PHASE1_RULES.items():
        stamp = p.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
        assert rule["extends"][name]["sha256"] == stamp
        assert (
            nc.canonical_sha256(json.loads(p.read_text(encoding="utf-8"))) == stamp
        )  # phase-1 pins unedited


def test_frozen_calibrator_is_the_pinned_one():
    rule = json.loads(fw.RULE_PATH.read_text(encoding="utf-8"))
    cal = rule["frozen_fits"]["v6_beta_calibrator"]
    assert nc.file_sha256(fw.FROZEN) == rule["frozen_fits"]["frozen_fit_json_sha256"]
    coefs = [cal["coef_log_p"], cal["coef_neg_log_1mp"], cal["intercept"]]
    assert nc.canonical_sha256(coefs) == cal["fit_hash"]
    assert rule["frozen_fits"]["v6_reproduction"]["abs_diff"] < 1e-9


# ------------------------------------------------------------------------------------------------ phase-1 guard
@pytest.mark.needs_data("data/research/ncaaf_v7_work/v5_replay_rows.jsonl")
def test_phase1_guard_still_refuses_2026():
    assert nc.CURRENT_SEASON == 2026
    assert not nc.is_prior_season(2026, "2026-10-03T19:00:00Z")
    assert not nc.is_prior_season(2025, "2026-08-02T00:00:00Z")
    with pytest.raises(nc.PriorSeasonGuardError):
        nc.guard_path(REPO / "data" / "research" / "ncaaf_v6" / "espn_lines_20261114.jsonl")
    two_026 = next(iter(fc.forward_meta()))  # outcome-free: meta rows drop margin and total at parse
    with pytest.raises(nc.CurrentSeasonOutcomeError):
        nc.join_outcomes([two_026])


@pytest.mark.needs_data("data/research/ncaaf_v7_work/v5_replay_rows.jsonl")
def test_forward_meta_and_walk_are_outcome_free():
    meta = fc.forward_meta()
    assert meta and not any(set(m) & fc.OUTCOME_KEYS for m in meta.values())
    walk = fc.forward_walk()
    assert walk and not any(set(r) & fc.OUTCOME_KEYS for r in walk)
    assert all(fc.in_cohort(r["start_utc"]) for r in walk)


# ------------------------------------------------------------------------------------------------ opt-in loaders
def _fake_v5(tmp_path: Path) -> Path:
    p = tmp_path / "v5_replay_rows.jsonl"
    rows = [
        {
            "event_id": "9001",
            "season": 2026,
            "start_utc": "2026-09-05T19:00:00+00:00",
            "margin": 7,
            "total": 51,
        },
        {
            "event_id": "9002",
            "season": 2025,
            "start_utc": "2025-09-05T19:00:00+00:00",
            "margin": 3,
            "total": 40,
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_forward_outcomes_refuse_without_opt_in(tmp_path, monkeypatch):
    p = _fake_v5(tmp_path)
    monkeypatch.setattr(fc, "V5_REPLAY", p)
    monkeypatch.setattr(fc, "SCORES", p)  # never the real finals, even if the guard were broken
    monkeypatch.setattr(fc, "V5_REPLAY_SHA_PREFIX", nc.file_sha256(p)[:16])
    with pytest.raises(fc.ForwardOptInError):
        fc.forward_outcomes(["9001"], opt_in=None)
    with pytest.raises(fc.ForwardOptInError):
        fc.forward_outcomes(["9001"], opt_in="yes")
    with pytest.raises(fc.ForwardOptInError):
        fc.forward_scores(opt_in=None)
    with pytest.raises(fc.ForwardOptInError):
        fw.cmd_run(type("A", (), {"opt_in": None})())


def test_forward_join_works_with_opt_in(tmp_path, monkeypatch):
    p = _fake_v5(tmp_path)
    monkeypatch.setattr(fc, "V5_REPLAY", p)
    monkeypatch.setattr(fc, "V5_REPLAY_SHA_PREFIX", nc.file_sha256(p)[:16])
    out, audit = fc.forward_outcomes(["9001"], opt_in=fc.OPT_IN_TOKEN)
    assert out == {"9001": {"margin": 7.0, "total": 51.0}}
    assert audit["n_joined"] == 1
    with pytest.raises(KeyError):  # a prior-season id is not a forward outcome
        fc.forward_outcomes(["9002"], opt_in=fc.OPT_IN_TOKEN)


def test_forward_scores_need_completed_and_both_scores(tmp_path, monkeypatch):
    p = tmp_path / "games.jsonl"
    rows = [
        {
            "event_id": "1",
            "event_start_utc": "2026-09-05T19:00Z",
            "status": "completed",
            "home_score": 21,
            "away_score": 14,
        },
        {"event_id": "2", "event_start_utc": "2026-09-05T19:00Z", "home_score": None, "away_score": None},
        {
            "event_id": "3",
            "event_start_utc": "2026-09-05T19:00Z",
            "status": "completed",
            "home_score": 10,
            "away_score": None,
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(fc, "SCORES", p)
    out, _ = fc.forward_scores(opt_in=fc.OPT_IN_TOKEN)
    assert set(out) == {"1"} and out["1"]["margin"] == 7.0


# ------------------------------------------------------------------------------------------------ ARM B cutoff
def _cur_rows(decision: datetime) -> list[dict]:
    return [
        {"event_id": "a", "start_utc": fc.nc.iso_utc(decision - timedelta(days=6))},
        {"event_id": "b", "start_utc": fc.nc.iso_utc(decision - timedelta(hours=4))},  # not final at decision
        {"event_id": "c", "start_utc": fc.nc.iso_utc(decision + timedelta(hours=7))},  # a scored game
    ]


def test_arm_b_uses_only_strictly_prior_outcomes():
    decision = datetime(2026, 9, 12, 12, tzinfo=UTC)
    rows = _cur_rows(decision)
    fit = fc.select_fit_rows(rows, decision)
    assert [r["event_id"] for r in fit] == ["a"]
    fc.assert_settled_before(
        [fc._kick(r["start_utc"]) for r in fit], decision, ["c"], [r["event_id"] for r in fit]
    )


def test_arm_b_leak_test_fails_when_the_cutoff_is_removed():
    decision = datetime(2026, 9, 12, 12, tzinfo=UTC)
    rows = _cur_rows(decision)
    fit = fc.select_fit_rows(rows, decision, enforce_cutoff=False)
    with pytest.raises(fc.ForwardLeakError):
        fc.assert_settled_before(
            [fc._kick(r["start_utc"]) for r in fit], decision, ["c"], [r["event_id"] for r in fit]
        )


def test_scored_game_in_fit_set_is_a_leak():
    decision = datetime(2026, 9, 12, 12, tzinfo=UTC)
    with pytest.raises(fc.ForwardLeakError):
        fc.assert_settled_before([decision - timedelta(days=3)], decision, ["x"], ["x"])


# ------------------------------------------------------------------------------------------------ pure pieces
def test_beta_calibrator_round_trip():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.95, 4000)
    y = (rng.uniform(size=4000) < 0.5 + 0.3 * (p - 0.5)).astype(float)
    cal = fc.fit_beta(p, y)
    out = fc.apply_beta(cal, p)
    assert np.all((out > 0) & (out < 1))
    assert np.mean(np.abs(out - 0.5)) < np.mean(np.abs(p - 0.5))  # shrinks an overconfident p


def test_within_week_derangement_has_no_fixed_point():
    weeks = np.array(["w1"] * 7 + ["w2"] * 1 + ["w3"] * 5)
    ok = np.ones(len(weeks), bool)
    perm = fw.within_week_derangement(weeks, ok, np.random.default_rng(1))
    moved = perm != np.arange(len(weeks))
    assert moved[weeks != "w2"].all()
    assert all(weeks[perm[i]] == weeks[i] for i in range(len(weeks)))
    assert sorted(perm.tolist()) == list(range(len(weeks)))


def test_grade_follows_the_ledger_line_convention():
    sc = {"margin": 3.0, "total": 50.0}
    assert fc.grade({"market_type": "spread", "selection": "away", "line": 3.5}, sc) is True  # -3 + 3.5 > 0
    assert fc.grade({"market_type": "spread", "selection": "home", "line": -3.5}, sc) is False
    assert fc.grade({"market_type": "spread", "selection": "home", "line": -3.0}, sc) is None  # push
    assert fc.grade({"market_type": "total", "selection": "over", "line": 49.5}, sc) is True
    assert fc.grade({"market_type": "moneyline", "selection": "away", "line": None}, sc) is False


def test_first_sightings_filter_string_flags_and_keep_earliest(tmp_path):
    db = tmp_path / "ledgers.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE ledger_records (pick_id TEXT, ledger_tier TEXT, sport TEXT, model_id TEXT, event_id TEXT, "
        "market_type TEXT, selection TEXT, line REAL, market_probability REAL, created_at_utc TEXT, "
        "event_start_utc TEXT, decision_payload_json TEXT)"
    )

    def payload(valid: str, recon: str) -> str:
        return json.dumps(
            {
                "market_quote_provenance": "decision_time_executable_quote",
                "market_quote_source": "polymarket_us",
                "market_quote_timestamp_valid": valid,
                "market_quote_reconstructed": recon,
                "market_snapshot_record_id": "r",
                "market_snapshot_archive_path": "x/2026-10-01/polymarket_snapshots.jsonl",
            }
        )

    rows = [
        (
            "p2",
            "main",
            "ncaaf",
            "m",
            "e1",
            "spread",
            "home",
            -3.5,
            0.52,
            "2026-10-01T12:00:00Z",
            "",
            payload("True", "False"),
        ),
        (
            "p1",
            "main",
            "ncaaf",
            "m",
            "e1",
            "spread",
            "home",
            -3.5,
            0.51,
            "2026-10-01T10:00:00Z",
            "",
            payload("True", "False"),
        ),
        (
            "p3",
            "main",
            "ncaaf",
            "m",
            "e2",
            "spread",
            "home",
            -3.5,
            0.51,
            "2026-10-01T10:00:00Z",
            "",
            payload("False", "False"),
        ),
        (
            "p4",
            "main",
            "ncaaf",
            "m",
            "e3",
            "spread",
            "home",
            -3.5,
            0.51,
            "2026-10-01T10:00:00Z",
            "",
            payload("True", "True"),
        ),
    ]
    conn.executemany("INSERT INTO ledger_records VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()
    out = fc.first_sightings(db)
    assert [r["pick_id"] for r in out] == ["p1"]


def test_no_american_odds_in_coverage_report():
    nc.assert_no_american_odds(fw.COVERAGE_MD.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ A2 quote identity
def test_amendment_a2_pin():
    ok, _ = fw.a2_sha()
    assert ok


@pytest.mark.parametrize(
    ("pm", "espn", "expected"),
    [
        ("NM State", "New Mexico State Aggies", True),
        ("Oklahoma", "Oklahoma State Cowboys", False),
        ("South Florida", "Florida Atlantic Owls", False),
        ("K-State", "Kansas State Wildcats", True),
        ("UMass", "Massachusetts Minutemen", True),
        ("LA Tech", "Louisiana Tech Bulldogs", True),
        ("Texas", "Texas A&M Aggies", False),
        ("New Haven", "New Mexico Lobos", False),
        ("Ohio", "Miami (OH) RedHawks", False),
    ],
)
def test_name_match(pm, espn, expected):
    assert fc.name_match(pm, espn) is expected


def _snap(team: str, line: float) -> dict:
    return {
        "event_title": "NM State vs. Sam Houston",
        "event_start_utc": "2026-10-22T00:00:00Z",
        "team": team,
        "line": line,
        "long": {"ask": 0.46, "description": "-3.50"},
        "short": {"ask": 0.545, "description": "+3.50"},
    }


def test_snapshot_contract_short_side_is_the_other_team():
    row = {
        "market_type": "spread",
        "selection": "away",
        "line": 3.5,
        "home_name": "Sam Houston Bearkats",
        "away_name": "New Mexico State Aggies",
    }
    info = fc.snapshot_contract(row, _snap("NM State", -3.5), "short")
    assert info["identity"] == "match"
    assert info["contract"] == ("home", 3.5)  # Sam Houston +3.5, not the ledger's NM State +3.5
    assert fc.orientation(row, info["contract"]) == "disagree"
    assert fc.grade_contract(info["contract"], "spread", {"margin": -2.0, "total": 40.0}) is True


def test_snapshot_contract_wrong_event_is_a_mismatch():
    row = {
        "market_type": "spread",
        "selection": "home",
        "line": -2.5,
        "home_name": "Oklahoma State Cowboys",
        "away_name": "Colorado Buffaloes",
    }
    snap = dict(_snap("Oklahoma", -2.5), event_title="Oklahoma vs. Mississippi State")
    assert fc.snapshot_contract(row, snap, "long")["identity"] == "mismatch"
