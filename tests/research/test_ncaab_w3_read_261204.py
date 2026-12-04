"""Synthetic tests for the NCAAB W3 read and coverage count (sealed test A4, addendum-4) and for the daily
report's withholding of the W3 candidate's total accuracy.

Run on demand: ``pytest tests/research/test_ncaab_w3_read_261204.py -o addopts='' -q``.
Ledger, box files, read log and output directory are all temp; the phase-1 feature build (which needs untracked
data) is replaced by made-up feature columns. The committed rule and frozen candidate artifact are the real ones.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
CH = REPO / "scripts" / "ncaab_research" / "challenger_261127"
FOCUS = REPO / "scripts" / "ncaab_research" / "focus_261127"
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
    REPO / "scripts" / "ncaab_research" / "forward_261127",
    CH,
    FOCUS,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_spec = importlib.util.spec_from_file_location("ncaab_challenger_w3_under_test", CH / "challenger.py")
ch = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ch
_spec.loader.exec_module(ch)

DDL = """CREATE TABLE ledger_records (
    pick_id TEXT, ledger_tier TEXT, sport TEXT, model_id TEXT, market_type TEXT, selection TEXT, line REAL,
    edge REAL, market_probability REAL, model_probability REAL, created_at_utc TEXT, event_id TEXT,
    event_start_utc TEXT, model_artifact_hash TEXT, status TEXT, decision_payload_json TEXT)"""
DAYS = [(date(2026, 11, 27) + timedelta(days=n)).isoformat() for n in range(23)]  # 11-27 .. 12-19
OUTCOME_WORDS = ("mae", "brier", "bias", "label", "accuracy", "rmse")


def make_world(root: Path, n: int, no_box_days: tuple[str, ...] = ()) -> Path:
    """``n`` served total v6 events spread over DAYS, one ledger row and one final box file each."""
    rng = np.random.default_rng(7)
    db = root / "ledgers.db"
    root.mkdir(parents=True, exist_ok=True)
    db.unlink(missing_ok=True)
    conn = sqlite3.connect(db)
    conn.execute(DDL)
    for i in range(n):
        day = DAYS[i % len(DAYS)]
        start = f"{day}T23:00:00+00:00"
        mu, scale, line = 145.0 + float(rng.normal(0, 4)), 17.0, 144.5
        p = float(ch.ev.p_above_line(np.array([mu]), np.array([scale]), np.array([line]), np.array(["normal"]))[0])
        payload = {
            "serving_probability": p,
            "home_team": f"Home {i}",
            "away_team": f"Away {i}",
            "model_input_snapshot_json": json.dumps(
                {"features": {"expected_total": mu, "effective_total_sd": scale}}
            ),
        }
        conn.execute(
            "INSERT INTO ledger_records VALUES (?, 'flat', 'ncaab', 'ncaab-total-v6', 'total', 'over', ?, 0.06, "
            "0.5, ?, ?, ?, ?, 'h', 'settled', ?)",
            (f"p{i}", line, p, f"{day}T12:00:00+00:00", f"L{i}", start, json.dumps(payload)),
        )
        if day in no_box_days:
            continue
        folder = root / "boxes" / day
        folder.mkdir(parents=True, exist_ok=True)
        total = int(rng.integers(120, 175))
        box = {
            "event_id": f"E{i}",
            "status": "completed",
            "home": {"team_name": f"Home {i}", "team_id": f"h{i}", "points": total // 2},
            "away": {"team_name": f"Away {i}", "team_id": f"a{i}", "points": total - total // 2},
        }
        (folder / f"E{i}.json").write_text(json.dumps(box), encoding="utf-8")
    conn.commit()
    conn.close()
    (root / "boxes").mkdir(exist_ok=True)
    (root / "pboxes").mkdir(exist_ok=True)
    return db


def fake_features(points: pd.DataFrame, opt_in: bool) -> tuple[pd.DataFrame, dict]:
    art = json.loads(ch.ART_TOTAL.read_text(encoding="utf-8"))
    rng = np.random.default_rng(len(points))
    cols = {c: (0.0 if c.startswith("miss_") else rng.normal(0.3, 0.05, len(points))) for c in art["columns"]}
    return pd.DataFrame({"pick_id": points["pick_id"].to_numpy(), "rated": True, **cols}), {}


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out = tmp_path / "out"
    rule = json.loads((ch.fw.LAB / "rule_feature_lab_261127.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(ch, "OUT", out)
    monkeypatch.setattr(ch, "READ_LOG", out / "read_log.jsonl")
    monkeypatch.setattr(ch, "W3_COVERAGE", out / "w3_coverage.json")
    monkeypatch.setattr(ch, "guard4", lambda *a, **k: "sha-test")
    monkeypatch.setattr(ch, "w3_rule", lambda: rule)
    monkeypatch.setattr(ch, "w3_today", lambda: "2026-12-20")
    monkeypatch.setattr(ch.fp, "build_features", fake_features)
    monkeypatch.setattr(ch.fw, "DEFAULT_LEDGER", tmp_path / "never.db")
    monkeypatch.setattr(ch.fw, "SERVING_BOXES", tmp_path / "w" / "boxes")
    monkeypatch.setattr(ch.fw, "SERVING_PBOXES", tmp_path / "w" / "pboxes")

    def build(n: int, no_box_days: tuple[str, ...] = ()) -> Path:
        return make_world(tmp_path / "w", n, no_box_days)

    return build


def read_w3(db: Path, *extra: str) -> int:
    return ch.main(["read", "--window", "W3", "--allow-2027-history", "--allow-2027-outcomes",
                    "--ledgers-db", str(db), *extra])  # fmt: skip


def refused(db: Path, *extra: str) -> None:
    with pytest.raises(SystemExit) as ei:
        read_w3(db, *extra)
    assert ei.value.code == 2


# ============================================================================================ trigger
@pytest.mark.parametrize("flags", [[], ["--allow-2027-outcomes"], ["--allow-2027-history"]])
def test_w3_needs_both_opt_ins(world, flags: list[str]) -> None:
    db = world(710)
    with pytest.raises(SystemExit) as ei:
        ch.main(["read", "--window", "W3", "--ledgers-db", str(db), *flags])
    assert ei.value.code == 2 and not ch.READ_LOG.exists()


def test_w3_refuses_before_the_pinned_date(world, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    db = world(760)
    monkeypatch.setattr(ch, "w3_today", lambda: "2026-12-19")
    refused(db)
    assert "not before 2026-12-20" in capsys.readouterr().err
    assert not ch.READ_LOG.exists() and not (ch.OUT / "result_W3.json").exists()


def test_w3_refuses_below_700_settled_games(world, capsys) -> None:
    refused(world(699))
    assert "699 so far" in capsys.readouterr().err
    assert not ch.READ_LOG.exists()


def test_w3_refuses_a_whole_day_without_finals_unless_accepted(world, capsys) -> None:
    db = world(760, ("2026-12-05",))
    refused(db)
    assert "2026-12-05" in capsys.readouterr().err and not ch.READ_LOG.exists()
    assert read_w3(db, "--accept-missing-days") == 0


def test_w3_code_fault_does_not_spend_the_read(world, monkeypatch: pytest.MonkeyPatch) -> None:
    db = world(710)
    monkeypatch.setattr(ch, "accuracy_block", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        read_w3(db)
    assert not ch.READ_LOG.exists()


# ============================================================================================ the single read
def test_w3_reads_once_with_the_pinned_primary_and_secondary(world, capsys) -> None:
    db = world(700)
    assert read_w3(db) == 0
    result = json.loads((ch.OUT / "result_W3.json").read_text(encoding="utf-8"))
    assert result["games"] == 700 and result["first_day"] == "2026-11-27" and result["last_day"] == "2026-12-19"
    primary = result["primary_total_mae"]
    diff = primary["served_minus_candidate"]
    assert diff["point"] == pytest.approx(primary["served_v6"] - primary["candidate"])
    assert result["label"] == ch.w3_label(diff["ci95"])
    assert set(result["accuracy"]) == {"served", "candidate"}  # no shift arm, spread arm or PnL
    assert "pnl" not in result and "secondary_over_brier" in result
    log = [json.loads(x) for x in ch.READ_LOG.read_text(encoding="utf-8").splitlines()]
    assert [e["window"] for e in log] == ["W3"]
    capsys.readouterr()
    refused(db)
    assert "already read" in capsys.readouterr().err


def test_w3_second_read_is_refused_by_the_log_alone(world) -> None:
    db = world(710)
    assert read_w3(db) == 0
    (ch.OUT / "result_W3.json").unlink()
    refused(db)
    assert not (ch.OUT / "result_W3.json").exists()


def test_w3_second_read_is_refused_by_the_result_alone(world) -> None:
    db = world(710)
    assert read_w3(db) == 0
    ch.READ_LOG.unlink()
    refused(db)
    assert not ch.READ_LOG.exists()


def test_w3_cohort_is_the_earliest_pretip_row_on_complete_days(world) -> None:
    db = world(46)
    conn = sqlite3.connect(db)
    for pid, created in (("late", "2026-11-27T20:00:00+00:00"), ("posttip", "2026-11-27T01:00:00+00:00")):
        conn.execute(
            "INSERT INTO ledger_records SELECT ?, ledger_tier, sport, model_id, market_type, selection, line, edge, "
            "market_probability, model_probability, ?, event_id, event_start_utc, model_artifact_hash, status, "
            "decision_payload_json FROM ledger_records WHERE pick_id = 'p0'",
            (pid, created if pid == "late" else "2026-11-28T01:00:00+00:00"),
        )
    conn.commit()
    conn.close()
    d = ch.w3_cohort(db, "2026-11-29")
    assert sorted(d["game_day"].unique()) == ["2026-11-27", "2026-11-28"]  # 11-29 itself is not over
    assert "p0" in set(d["pick_id"]) and not {"late", "posttip"} & set(d["pick_id"])


def test_w3_label_follows_the_interval() -> None:
    assert ch.w3_label([0.01, 0.2]) == "IMPROVES-ACCURACY"
    assert ch.w3_label([-0.2, -0.01]) == "WORSE"
    assert ch.w3_label([0.0, 0.2]) == "NO-DIFFERENCE" and ch.w3_label([-0.1, 0.1]) == "NO-DIFFERENCE"


# ============================================================================================ coverage count
def test_coverage_counts_settled_games_once_boxes_exist_and_writes_nothing(world, capsys) -> None:
    db = world(100, ("2026-12-05",))
    assert ch.main(["w3-coverage", "--ledgers-db", str(db)]) == 0
    out = json.loads(capsys.readouterr().out)
    missing = sum(1 for i in range(100) if DAYS[i % len(DAYS)] == "2026-12-05")
    assert out["w3_served_total_v6_events_so_far"] == 100
    assert out["w3_settled_locally_now"] == 100 - missing
    assert out["days_with_served_events_and_no_local_final"] == ["2026-12-05"]
    assert out["trigger_met"] is False
    assert not [k for k in out if any(w in k for w in OUTCOME_WORDS)]
    assert not ch.W3_COVERAGE.exists() and not ch.READ_LOG.exists()


def test_coverage_rehearsal_builds_and_scores_made_up_totals(world, capsys) -> None:
    db = world(60)
    assert ch.main(["w3-coverage", "--allow-2027-history", "--ledgers-db", str(db)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rehearsal"].startswith("ok (60 rows")
    assert not [k for k in out if any(w in k for w in OUTCOME_WORDS)]
    assert not ch.READ_LOG.exists()


def test_a_final_box_without_points_is_not_a_settled_game(world) -> None:
    db = world(46)
    path = ch.fw.SERVING_BOXES / DAYS[0] / "E0.json"
    box = json.loads(path.read_text(encoding="utf-8"))
    box["home"]["points"] = box["away"]["points"] = 0
    path.write_text(json.dumps(box), encoding="utf-8")
    d = ch.w3_cohort(db, "2026-12-20")
    counts = ch.w3_counts(d, ch.w3_join(d, "2026-12-20"))
    assert counts["w3_served_total_v6_events_so_far"] == 46 and counts["w3_settled_locally_now"] == 45


# ============================================================================================ daily report gate
def test_daily_report_withholds_until_the_w3_read_is_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import challenger
    import daily_report as dr

    seen: list[bool] = []
    monkeypatch.setattr(challenger, "READ_LOG", tmp_path / "read_log.jsonl")
    monkeypatch.setattr(dr, "REPORT", tmp_path / "report.jsonl")
    monkeypatch.setattr(dr.c, "et_today", lambda: "2027-01-10")  # past the date gate
    monkeypatch.setattr(dr, "check_day", lambda *a: None)
    monkeypatch.setattr(dr, "research_section", lambda day, partial, w3_open: (seen.append(w3_open), ([], []))[1])
    monkeypatch.setattr(dr, "shadow_section", lambda day: ([], {}))
    monkeypatch.setattr(dr, "scoreboard_section", lambda *a: [])
    monkeypatch.setattr(dr, "buyer_section", lambda day: [])
    dr.c.append_jsonl(dr.REPORT, [{"date": "2026-12-01", "section": "_accuracy", "rule": "total",
                                   "market": "total", "n_games": 900}])  # past the game gate
    dr.score_day("2027-01-09")
    sha = challenger.add4_sha()
    challenger.append_read_line(sha, "W1")
    challenger.append_read_line("another-addendum", "W3")
    dr.score_day("2027-01-09")
    challenger.append_read_line(sha, "W3")
    dr.score_day("2027-01-09")
    assert seen == [False, False, True]
