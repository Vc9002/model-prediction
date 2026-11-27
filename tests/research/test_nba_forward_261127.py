"""NBA forward read (quick-261127-fwd): addendum pin, opt-in guard, PIT refit cutoff, grading."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "nba_research" / "forward_261127"))

import forward as fw
import lab_common as lc

FWD_ROW = {"event_id": "401909323", "season_year": 2027, "event_start_utc": "2026-11-26T01:30Z"}
FWD_SCORE = {
    "event_id": "401909323",
    "season_year": 2027,
    "season_type": "regular-season",
    "status": "completed",
    "event_start_utc": "2026-11-26T01:30Z",
    "home_score": 101,
    "away_score": 99,
}


# ------------------------------------------------------------------ pin


def test_addendum_pin_and_frozen_fit_hash() -> None:
    pin = fw.verify_addendum()
    addendum = json.loads(fw.ADDENDUM.read_text(encoding="utf-8"))
    assert pin["rule_sha256"] == fw.ADDENDUM_SHA.read_text(encoding="utf-8").split()[0]
    assert addendum["family"]["K"] == fw.K == 3
    assert set(addendum["family"]["members"]) == {"v10", "s2", "arm_b_vs_a"}
    fits = fw.load_fits_checked(addendum)
    assert fits["v10_arm_a"]["validation_reproduction"]["match"] is True
    for key in ("intercept", "slope", "train_base_rate"):
        assert addendum["frozen_fits"]["v10_arm_a"][key] == fits["v10_arm_a"][key]


def test_phase1_guard_selftest_and_pins_untouched() -> None:
    lab = REPO / "scripts" / "nba_research" / "lab_261127"
    proc = subprocess.run(
        [sys.executable, str(lab / "lab_common.py"), "guard-selftest"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for name in ("baseline", "feature_lab", "structure"):
        lc.verify_pin(lab / f"rule_{name}_261127.json", lab / f"rule_{name}_261127.sha256")


def test_forward_sql_selects_no_outcome_field() -> None:
    selected = fw.FORWARD_SQL.split("FROM")[0]
    for field in lc.BANNED_LEDGER_FIELDS:
        assert not re.search(rf"\b{field}\b", selected), field


# ------------------------------------------------------------------ the opt-in guard


def test_guard_refuses_2026_27_without_opt_in() -> None:
    with pytest.raises(lc.CurrentSeasonOutcomeError):
        fw.join_forward_outcomes([FWD_ROW], [FWD_SCORE])


def test_read_cli_refuses_without_flag(capsys: pytest.CaptureFixture[str]) -> None:
    assert fw.main(["read"]) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_join_works_with_opt_in() -> None:
    joined, audit = fw.join_forward_outcomes([FWD_ROW], [FWD_SCORE], allow_current_season=True)
    assert len(joined) == 1 and joined[0]["home_score"] == 101 and joined[0]["away_score"] == 99
    assert audit["n_joined"] == 1 and audit["seasons"] == [2027]


def test_opt_in_join_refuses_prior_season_rows() -> None:
    prior = {"event_id": "x", "season_year": 2026, "event_start_utc": "2026-04-12T23:30Z"}
    with pytest.raises(fw.ForwardGuardError):
        fw.join_forward_outcomes([prior], [FWD_SCORE], allow_current_season=True)


def test_conflicting_duplicate_scores_fail_closed() -> None:
    dup = dict(FWD_SCORE, home_score=90)
    with pytest.raises(fw.ForwardGuardError):
        fw.join_forward_outcomes([FWD_ROW], [FWD_SCORE, dup], allow_current_season=True)


def test_preseason_and_unfinished_records_are_not_scores() -> None:
    pre = dict(FWD_SCORE, season_type="preseason")
    live = dict(FWD_SCORE, status="in")
    joined, audit = fw.join_forward_outcomes([FWD_ROW], [pre, live], allow_current_season=True)
    assert joined == [] and audit["n_unjoinable"] == 1


# ------------------------------------------------------------------ ARM B: strictly-prior outcomes only


def _rows(start: datetime, n_days: int) -> list[dict]:
    rows = []
    for i in range(n_days):
        tip = start + timedelta(days=i, hours=24)  # 19:00 ET tips
        rows.append(
            {
                "event_id": f"g{i}",
                "event_start_utc": tip.isoformat(),
                "created_at_utc": (tip - timedelta(hours=6)).isoformat(),
                "p_home_cover": 0.45 + 0.01 * (i % 10),
            }
        )
    return rows


def test_in_season_training_uses_only_games_settled_before_cutoff() -> None:
    cutoff = datetime(2026, 11, 15, 5, 0, tzinfo=UTC)  # 00:00 ET
    ended = {"event_id": "a", "event_start_utc": "2026-11-15T00:00Z"}  # tip 19:00 ET, 4 h before
    late = {"event_id": "b", "event_start_utc": "2026-11-15T03:30Z"}  # 22:30 ET tip, not settled by 00:00
    future = {"event_id": "c", "event_start_utc": "2026-11-16T00:00Z"}
    kept = fw.in_season_training([ended, late, future], cutoff)
    assert [r["event_id"] for r in kept] == ["a"]
    with pytest.raises(fw.ForwardGuardError):
        fw.in_season_training([ended], cutoff, scored_event_ids={"a"})


def test_arm_b_refits_train_only_on_strictly_prior_outcomes() -> None:
    rows = _rows(datetime(2026, 11, 8, 0, 0, tzinfo=UTC), 20)
    outcomes = np.array([i % 2 for i in range(len(rows))])
    seen: list[tuple[int, np.ndarray]] = []

    def spy(p: np.ndarray, o: np.ndarray) -> dict:
        seen.append((len(p), p.copy()))
        return {"intercept": 0.0, "slope": 1.0, "n": len(p)}

    prior = (np.full(5, 0.5), np.array([0, 1, 0, 1, 1]))
    preds, log = fw.arm_b_predictions(rows, outcomes, prior, rows, outcomes, fitter=spy)
    assert len(preds) == len(rows) and len(log) >= 2
    decisions = [fw.parse_utc(r["created_at_utc"]) for r in rows]
    cutoffs = [datetime.fromisoformat(entry["cutoff_utc"]) for entry in log]
    for entry, c in zip(log, cutoffs, strict=True):
        allowed = sum(1 for r in rows if fw.parse_utc(r["event_start_utc"]) + fw.SETTLE_LAG < c)
        assert entry["in_season_rows"] == allowed
        scored = {
            r["event_id"] for r, d in zip(rows, decisions, strict=True) if fw.cutoff_for(d, cutoffs) == c
        }
        assert all(fw.parse_utc(r["event_start_utc"]) > c for r in rows if r["event_id"] in scored)
    # the first refit has no in-season row at all; later ones grow but never reach a scored game
    assert log[0]["in_season_rows"] == 0
    assert seen[0][0] == len(prior[0])
    assert log[-1]["in_season_rows"] < len(rows)


def test_cutoff_never_after_decision() -> None:
    cutoffs = fw.refit_cutoffs("2026-11-08", "2026-11-25")
    assert len(cutoffs) == 3
    d = datetime(2026, 11, 21, 18, 0, tzinfo=UTC)
    assert fw.cutoff_for(d, cutoffs) <= d
    with pytest.raises(fw.ForwardGuardError):
        fw.cutoff_for(datetime(2026, 11, 7, tzinfo=UTC), cutoffs)


# ------------------------------------------------------------------ inputs and grading


def _v9_row(selection: str, ledger_line: float, mean: float, away_line: float, served: float) -> dict:
    return {
        "selection": selection,
        "line": ledger_line,
        "model_probability": served,
        "model_input": json.dumps({"inference_inputs": {"mean": mean, "line": away_line, "sd": 14.0}}),
    }


def test_v10_input_orientation_and_fail_closed() -> None:
    p_home = float(fw.norm.cdf((8.87 - 8.5) / 14.0))
    ok, why = fw.v10_input(_v9_row("home", -8.5, 8.87, 8.5, round(p_home, 6)))
    assert why == "ok" and abs(ok["p_home_cover"] - p_home) < 1e-12
    ok, why = fw.v10_input(_v9_row("away", 8.5, 8.87, 8.5, round(1 - p_home, 6)))
    assert why == "ok"
    assert fw.v10_input(_v9_row("home", 8.5, 8.87, 8.5, p_home))[1] == "NO_CALL_SIGN_MISMATCH"
    assert fw.v10_input(_v9_row("home", -8.5, 8.87, 8.5, 0.6))[1] == "NO_CALL_PROB_MISMATCH"
    assert (
        fw.v10_input({"selection": "home", "line": -1, "model_probability": 0.5})[1]
        == "NO_CALL_INPUT_MISSING"
    )


def test_grade_selection_conventions() -> None:
    assert fw.grade_selection("spread", "home", -8.5, 110, 100) == 1
    assert fw.grade_selection("spread", "away", 8.5, 110, 100) == 0
    assert fw.grade_selection("spread", "away", 3.0, 100, 103) == 1
    assert fw.grade_selection("spread", "home", -3.0, 103, 100) is None
    assert fw.grade_selection("total", "over", 220.5, 110, 111) == 1
    assert fw.grade_selection("total", "under", 220.5, 110, 111) == 0
    assert fw.grade_selection("moneyline", "away", None, 99, 100) == 1


def test_logit_slope_matches_phase1_calibrator() -> None:
    rng = np.random.default_rng(3)
    p = rng.uniform(0.2, 0.8, 400)
    o = (rng.uniform(size=400) < p).astype(int)
    fit = fw.fit_logit_slope(p, o)
    q = np.linspace(0.1, 0.9, 9)
    assert np.allclose(fw.apply_logit_slope(fit, q), fw.ev.calibrator("logit_slope", p, o)(q), atol=1e-9)
