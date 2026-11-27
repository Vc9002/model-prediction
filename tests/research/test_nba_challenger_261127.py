"""NBA v9-avail-candidate (addendum-4): PIT availability features, fit, bet rule, one-read guards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "nba_research" / "challenger_261127"))

import challenger as ch

fw = ch.fw


def test_addendum4_pin_and_candidate_hash() -> None:
    pin = ch.verify_addendum4()
    rule = json.loads(ch.ADDENDUM4.read_text(encoding="utf-8"))
    assert pin["rule_sha256"] == ch.ADDENDUM4_SHA.read_text(encoding="utf-8").split()[0]
    cand = ch.load_candidate(rule)
    assert cand["n11_parity_vs_phase1_library"]["exact_share"] == 1.0
    assert cand["split"]["last"] < "2026-07-01"  # trained on <= 2025-26 only
    assert rule["family_per_window"]["K"] == ch.K == len(ch.FAMILY)


def _engine(report_observed: str) -> ch.Availability:
    games = []
    for i, day in enumerate(["2026-11-10", "2026-11-12", "2026-11-14"]):
        games.append(
            {
                "event_id": f"h{i}",
                "team_id": "1",
                "season": 2027,
                "et_date": day,
                "tip": f"{day}T00:00:00Z",
                "players": [("p1", "star one", 36.0), ("p2", "role two", 12.0)],
            }
        )
        games.append(
            {
                "event_id": f"a{i}",
                "team_id": "2",
                "season": 2027,
                "et_date": day,
                "tip": f"{day}T00:00:00Z",
                "players": [("q1", "other one", 30.0)],
            }
        )
    inj = {
        ("2026-11-15", "home team"): [
            {"player_name": "One, Star", "status": "Out", "observed_at_utc": report_observed},
        ]
    }
    return ch.Availability(games, inj, {"1": "home team", "2": "away team"})


def test_feature_uses_only_reports_before_decision_and_tip_minus_60() -> None:
    tip = "2026-11-16T00:30:00Z"
    eng = _engine("2026-11-15T20:00:00Z")
    f, why = eng.game("1", "2", 2027, "2026-11-15", tip, "2026-11-15T21:00:00Z")
    assert why == "ok" and f["h_out"] == 1.0 and f["h_lost"] == pytest.approx(36.0 / 48.0)
    # decision before the report was observed -> no report at cutoff -> NO_CALL (fail closed)
    assert (
        eng.game("1", "2", 2027, "2026-11-15", tip, "2026-11-15T19:00:00Z")[1]
        == "NO_CALL_NO_REPORT_AT_CUTOFF"
    )
    # report observed inside the last 60 min before tip is never used
    late = _engine("2026-11-16T00:00:00Z")
    assert late.game("1", "2", 2027, "2026-11-15", tip, tip)[1] == "NO_CALL_NO_REPORT_AT_CUTOFF"


def test_minutes_history_only_from_games_settled_before_decision() -> None:
    eng = _engine("2026-11-13T20:00:00Z")
    # a decision on 11-12 before that day's games settled sees only the 11-10 game
    _f, why = eng.team(
        "1", 2027, "2026-11-13", fw.parse_utc("2026-11-14T00:00:00Z"), fw.parse_utc("2026-11-12T01:00:00Z")
    )
    assert why == "ok"
    assert (
        eng.team(
            "1",
            2027,
            "2026-11-10",
            fw.parse_utc("2026-11-10T00:00:00Z"),
            fw.parse_utc("2026-11-09T00:00:00Z"),
        )[1]
        == "NO_CALL_NO_MINUTES_HISTORY"
    )


def test_ridge_and_split() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 2))
    y = 0.5 + x @ np.array([2.0, -1.0]) + rng.normal(0, 0.01, 500)
    f = ch.ridge(x, y, 0.0)
    assert f["intercept"] == pytest.approx(0.5, abs=0.01) and f["coef"][0] == pytest.approx(2.0, abs=0.01)
    dates = [f"2020-01-{d:02d}" for d in range(1, 11)]
    assert ch.split_dates(dates) == ("2020-01-06", "2020-01-08")


def test_bet_rule_and_as_served() -> None:
    assert ch.pick(0.50, 0.49, 0.52) == "yes"
    assert ch.pick(0.50, 0.52, 0.49) == "no"
    assert ch.pick(0.50, 0.51, 0.51) is None
    key = {
        "market": "spread",
        "key": "e|spread|away",
        "event_id": "e",
        "et_date": "2026-11-20",
        "selection": "away",
        "line_home_margin": 3.5,
        "line_total": None,
        "ask_yes": 0.48,
        "ask_no": 0.53,
    }
    served = ch.as_served([key], "x")[0]
    assert served["selection"] == "away" and served["line"] == 3.5 and served["ask"] == 0.53
    bet = ch.bet_rows([key], [0.5], "y")[0]
    assert bet["selection"] == "home" and bet["line"] == -3.5 and bet["ask"] == 0.48


def test_labels() -> None:
    small = {"n_games": 120, "ci_k": [0.1, 0.5]}
    assert ch.label(small, 0.001) == "INSUFFICIENT-N"
    big = {"n_games": 1000, "ci_k": [0.1, 0.5]}
    assert ch.label(big, 0.001) == "IMPROVES-ACCURACY"
    assert ch.label({"n_games": 1000, "ci_k": [-0.5, -0.1]}, 0.001) == "WORSE"
    assert ch.label(big, 0.3) == "NO-DIFFERENCE"


@pytest.mark.parametrize("window", ["w1", "w2", "w3"])
def test_one_read_guard_per_window(tmp_path: Path, window: str) -> None:
    log = tmp_path / f"read_log_{window}.jsonl"
    ch.assert_one_read(log)
    log.write_text('{"window": "x"}\n', encoding="utf-8")
    with pytest.raises(fw.ForwardGuardError):
        ch.assert_one_read(log)


@pytest.mark.parametrize("cmd", ["read-w2", "read-w3"])
def test_forward_reads_refuse_without_opt_in(cmd: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert ch.main([cmd]) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_resume_after_crash_is_narrow(tmp_path: Path) -> None:
    log, results = tmp_path / "read_log_w1.jsonl", tmp_path / "w1_results.json"
    with pytest.raises(fw.ForwardGuardError):
        ch.assert_resume_after_crash(log, results)  # no logged attempt
    log.write_text('{"window": "W1"}\n', encoding="utf-8")
    ch.assert_resume_after_crash(log, results)  # one crashed attempt, no results: allowed once
    results.write_text("{}", encoding="utf-8")
    with pytest.raises(fw.ForwardGuardError):
        ch.assert_resume_after_crash(log, results)
    results.unlink()
    log.write_text('{"window": "W1"}\n{"window": "W1", "attempt": 2}\n', encoding="utf-8")
    with pytest.raises(fw.ForwardGuardError):
        ch.assert_resume_after_crash(log, results)
