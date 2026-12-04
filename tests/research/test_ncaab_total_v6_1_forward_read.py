"""Synthetic tests for the NCAAB total v6.1 forward read (sealed test A5).

Run on demand: ``pytest tests/research/test_ncaab_total_v6_1_forward_read.py -o addopts='' -q``.
Ledger, history file, read log and result live in a temp directory. The committed artifact, fit selection and
frozen forward-test numbers are only read.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sqlite3
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
import sealed_repo_261204 as sr

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "ncaab_research" / "total_v6_1" / "forward_read.py"
_spec = importlib.util.spec_from_file_location("ncaab_total_v6_1_forward_read_under_test", SCRIPT)
fr = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fr
_spec.loader.exec_module(fr)
ch = fr.ch
REAL_GIT = fr._git  # the autouse fixture replaces it

DDL = """CREATE TABLE ledger_records (
    pick_id TEXT, ledger_tier TEXT, sport TEXT, model_id TEXT, market_type TEXT, event_id TEXT,
    event_start_utc TEXT, selection TEXT, line REAL, model_probability REAL, status TEXT, result TEXT,
    created_at_utc TEXT, units REAL, model_artifact_hash TEXT, decision_payload_json TEXT,
    feature_payload_json TEXT)"""
OUTCOME_WORDS = ("mae", "loss", "bias", "verdict", "brier", "push_count")


def day(n: int) -> str:
    return (date(2026, 12, 3) + timedelta(days=n)).isoformat()


def row(pick: str, on: str, total: int | None = 150, *, line: float = 144.5, status: str = "settled",
        created: str | None = None, event: str | None = None, **payload) -> tuple:  # fmt: skip
    dec = {"home_team": f"Home {pick}", "away_team": f"Away {pick}", **payload}
    if total is not None and status == "settled":
        dec.setdefault("home_score", str(total // 2))
        dec.setdefault("away_score", str(total - total // 2))
    feat = {"features": {"expected_total": 147.0, "effective_total_sd": 19.0, "current_season_sample": 6}}
    return (pick, "flat", "ncaab", "ncaab-total-v6", "total", event or f"ev-{pick}", f"{on}T23:00:00+00:00", "over",
            line, 0.55, status, "win" if status == "settled" else None, created or f"{on}T12:00:00+00:00", 1.0,
            "hash-a", json.dumps(dec), json.dumps(feat))  # fmt: skip


def ledger(path: Path, rows: list[tuple]) -> Path:
    path.unlink(missing_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(DDL)
    conn.executemany(f"INSERT INTO ledger_records VALUES ({', '.join('?' * 17)})", rows)
    conn.commit()
    conn.close()
    return path


def season(n: int, per_day: int = 30) -> list[tuple]:
    rng = np.random.default_rng(3)
    return [row(f"g{i}", day(i // per_day), int(rng.integers(120, 175))) for i in range(n)]


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    out = tmp_path / "out"
    out.mkdir()
    holdout_line = {"cmd": "holdout", "head": "frozen-head"}
    (out / "read_log.jsonl").write_text(json.dumps(holdout_line) + "\n", encoding="utf-8")
    holdout = out / "holdout_result.json"
    spec = {"n_min": 1263, "first_game_day": "2026-12-03", "earliest_read_date": "2027-01-14"}
    holdout.write_text(json.dumps({"forward_test": spec}), encoding="utf-8")
    artifact = out / "artifact.json"
    shutil.copyfile(ch.ARTIFACT_OUT, artifact)
    fit = out / "fit_selection.json"
    fit.write_text(json.dumps({"artifact_sha256": ch.sha256_file(artifact)}), encoding="utf-8")
    monkeypatch.setattr(ch, "OUT", out)
    monkeypatch.setattr(ch, "READ_LOG", out / "read_log.jsonl")
    monkeypatch.setattr(ch, "HOLDOUT_PATH", holdout)
    monkeypatch.setattr(ch, "ARTIFACT_OUT", artifact)
    monkeypatch.setattr(ch, "FIT_PATH", fit)
    (tmp_path / "history.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(ch, "HISTORY_FILE", tmp_path / "history.jsonl")
    monkeypatch.setattr(fr, "GUARD_REPO", sr.make_repo(tmp_path / "repo", [fr.SCRIPT_REL]))
    assert tmp_path in fr.sealed_guard.marker_path(fr.GUARD_REPO, fr.MARKER_NAME).parents
    monkeypatch.setattr(ch, "LEDGER_DEFAULT", tmp_path / "never.db")
    monkeypatch.setattr(ch, "today_et_date", lambda: "2027-01-20")
    monkeypatch.setattr(fr, "_git", lambda _args: True)
    return tmp_path


def read(db: Path, *extra: str) -> int:
    return fr.main(["read", "--allow-forward-outcomes", "--ledger", str(db), *extra])


def marker() -> Path:
    return fr.sealed_guard.marker_path(fr.GUARD_REPO, fr.MARKER_NAME)


def refused(db: Path, *extra: str) -> None:
    with pytest.raises(SystemExit) as ei:
        read(db, *extra)
    assert ei.value.code == 2


def logged() -> list[str]:
    return [e["cmd"] for e in ch.read_log_entries()]


def test_the_frozen_numbers_are_the_ones_holdout_result_recorded() -> None:
    committed = REPO / "outputs" / "ncaab" / "total_v6_1_challenger" / "holdout_result.json"
    spec = json.loads(committed.read_text(encoding="utf-8"))["forward_test"]
    assert (spec["n_min"], spec["first_game_day"], spec["earliest_read_date"]) == (
        fr.FORWARD_N_MIN,
        fr.FORWARD_FIRST_DAY,
        fr.FORWARD_EARLIEST,
    )


# ============================================================================================ cohort
def test_cohort_takes_the_final_pretip_row_and_never_a_voided_or_early_one(isolated: Path) -> None:
    rows = [
        row("a_old", day(0), 150, line=140.5, status="superseded", event="A", created=f"{day(0)}T10:00:00+00:00"),
        row("a_new", day(0), 150, line=145.5, event="A", created=f"{day(0)}T14:00:00+00:00"),
        row("a_after", day(0), 150, line=151.5, event="A", created=f"{day(0)}T23:30:00+00:00"),
        row("v", day(0), None, line=145.0, void_reason="postponed"),
        row("early", "2026-12-02", 150),
        row("today", "2027-01-20", 150),
        row("pend", day(1), None, status="open"),
        row("hist", day(1), None, status="open", home_team="Alpha", away_team="Beta"),
        row("zero", day(1), None, status="open", home_team="Gamma", away_team="Delta"),
        row("push", day(1), 146, line=146.0),
    ]
    history = [{"event_start_utc": f"{day(1)}T23:00:00+00:00", "home_team": h, "away_team": a,
                "home_score": s, "away_score": s} for h, a, s in (("Alpha", "Beta", 70), ("Gamma", "Delta", 0))]  # fmt: skip
    ch.HISTORY_FILE.write_text("".join(json.dumps(h) + "\n" for h in history), encoding="utf-8")
    db = ledger(isolated / "l.db", rows)
    games, excluded = fr.build(fr.load_rows(db), ch.load_history_totals(), "2027-01-20")
    by = {g["event_id"]: g for g in games}
    assert set(by) == {"A", "ev-pend", "ev-hist", "ev-zero", "ev-push"}
    assert by["A"]["line"] == 145.5
    assert by["ev-pend"]["y"] is None and by["ev-zero"]["y"] is None and by["ev-hist"]["y"] == 140
    assert excluded == {"final_pretip_row_voided": 1, "outside_cohort_dates": 2}
    assert sorted(g["event_id"] for g in games if fr.is_paired(g)) == ["A", "ev-hist"]


def test_placeholder_scores_from_resolution_settlement_are_never_a_total(isolated: Path) -> None:
    over = row("over", day(0), None, home_score="145", away_score="0")
    under = row("under", day(0), None, home_score="0", away_score="0", home_team="Alpha", away_team="Beta")
    history = {"event_start_utc": f"{day(0)}T23:00:00+00:00", "home_team": "Alpha", "away_team": "Beta",
               "home_score": 66, "away_score": 61}
    ch.HISTORY_FILE.write_text(json.dumps(history) + "\n", encoding="utf-8")
    rows = fr.load_rows(ledger(isolated / "l.db", [over, under]))
    games, _ = fr.build(rows, ch.load_history_totals(), "2027-01-20")
    assert {g["event_id"]: g["y"] for g in games} == {"ev-over": None, "ev-under": 127}
    assert sum(r["placeholder_score"] for r in rows) == 2


# ============================================================================================ trigger
def test_trigger_needs_the_date_and_1263_paired_games_and_keeps_whole_days() -> None:
    games = [{"date": day(i // 30), "y": 150, "line": 144.5} for i in range(1300)]
    assert fr.trigger(games, "2027-01-13") == {
        "met": False, "cutoff": day(42), "paired": 1300, "why": "not before 2027-01-14",
    }  # fmt: skip
    state = fr.trigger(games, "2027-01-14")
    assert state["met"] and state["cutoff"] == day(42)  # paired game 1263 is on the 43rd day
    pushes = [{**g, "y": g["line"]} for g in games[:40]] + games[40:]
    assert fr.trigger(pushes, "2027-01-20")["met"] is False  # 1260 paired: pushes do not count


@pytest.mark.parametrize(("n", "today"), [(1262, "2027-01-20"), (1300, "2027-01-13")])
def test_read_refuses_before_the_trigger(isolated: Path, monkeypatch, n: int, today: str) -> None:
    db = ledger(isolated / "l.db", season(n))
    monkeypatch.setattr(ch, "today_et_date", lambda: today)
    refused(db)
    assert logged() == ["holdout"] and not fr.result_path().exists()


def test_read_needs_its_opt_in(isolated: Path) -> None:
    db = ledger(isolated / "l.db", season(1300))
    with pytest.raises(SystemExit):
        fr.main(["read", "--ledger", str(db)])
    assert logged() == ["holdout"]


# ============================================================================================ the single read
def test_reads_once_primary_and_secondary_only(isolated: Path, capsys) -> None:
    db = ledger(isolated / "l.db", season(1380))
    assert read(db) == 0
    result = json.loads(fr.result_path().read_text(encoding="utf-8"))
    assert result["cutoff_date"] == day(42) and result["games_scored"] == 1290
    assert result["paired_games"] == 1290 and result["first_date"] == "2026-12-03"
    ou = result["primary_over_under_log_loss"]
    diff = ou["v6_1_minus_v6"]
    assert diff["mean"] == pytest.approx(ou["v6_1"] - ou["v6"])
    assert result["verdict"] == ("PASS" if diff["mean"] < 0 and diff["hi"] < 0 else "FAIL")
    assert set(result["secondary_total_mae_points"]) == {"v6", "v6_1", "v6_1_minus_v6"}
    assert logged() == ["holdout", "forward"]
    assert ch.read_log_entries()[-1]["head"] == sr.git(fr.GUARD_REPO, "rev-parse", "HEAD")  # never the real one
    capsys.readouterr()
    refused(db)
    assert "read once" in capsys.readouterr().err


def test_second_read_is_refused_by_the_log_alone(isolated: Path) -> None:
    db = ledger(isolated / "l.db", season(1300))
    assert read(db) == 0
    fr.result_path().unlink()
    marker().unlink()
    refused(db)
    assert not fr.result_path().exists() and logged() == ["holdout", "forward"]


def test_second_read_is_refused_by_the_result_alone(isolated: Path) -> None:
    db = ledger(isolated / "l.db", season(1300))
    assert read(db) == 0
    ch.READ_LOG.write_text(json.dumps({"cmd": "holdout", "head": "frozen-head"}) + "\n", encoding="utf-8")
    marker().unlink()
    refused(db)
    assert logged() == ["holdout"]


def test_second_read_is_refused_by_the_shared_marker_alone(isolated: Path) -> None:
    db = ledger(isolated / "l.db", season(1300))
    assert read(db) == 0
    assert sr.markers(fr.GUARD_REPO) == ["ncaab_total_v6_1_forward.json"]
    fr.result_path().unlink()  # as another worktree or branch would see it
    ch.READ_LOG.write_text(json.dumps({"cmd": "holdout", "head": "frozen-head"}) + "\n", encoding="utf-8")
    refused(db)
    assert logged() == ["holdout"] and not fr.result_path().exists()


def test_a_linked_worktree_cannot_read(isolated: Path, monkeypatch) -> None:
    db = ledger(isolated / "l.db", season(1300))
    main_repo = fr.GUARD_REPO
    monkeypatch.setattr(fr, "GUARD_REPO", sr.linked_worktree(main_repo, isolated / "linked"))
    refused(db)
    assert logged() == ["holdout"] and sr.markers(main_repo) == []


@pytest.mark.parametrize(
    ("which", "text"), [("RESULT_REL", "{}\n"), ("READ_LOG_REL", '{"cmd": "forward", "head": "h"}\n')]
)
def test_a_read_committed_on_any_branch_refuses(isolated: Path, which: str, text: str) -> None:
    db = ledger(isolated / "l.db", season(1300))
    sr.commit_on_side_branch(fr.GUARD_REPO, getattr(fr, which), text)
    refused(db)
    assert logged() == ["holdout"] and sr.markers(fr.GUARD_REPO) == []


def test_the_earlier_reads_in_the_committed_log_do_not_block(isolated: Path) -> None:
    sr.commit(fr.GUARD_REPO, fr.READ_LOG_REL, '{"cmd": "holdout"}\n{"cmd": "settled"}\n')
    assert read(ledger(isolated / "l.db", season(1300))) == 0


def test_a_missing_history_file_refuses(isolated: Path, capsys) -> None:
    db = ledger(isolated / "l.db", season(1300))
    ch.HISTORY_FILE.unlink()
    refused(db)
    assert "history file" in capsys.readouterr().err
    assert logged() == ["holdout"] and sr.markers(fr.GUARD_REPO) == []


def test_totals_taken_from_the_history_file_are_counted(isolated: Path, capsys) -> None:
    hist = row("h", day(0), None, status="open", home_team="Alpha", away_team="Beta")
    line = {"event_start_utc": f"{day(0)}T23:00:00+00:00", "home_team": "Alpha", "away_team": "Beta",
            "home_score": 66, "away_score": 61}
    ch.HISTORY_FILE.write_text(json.dumps(line) + "\n", encoding="utf-8")
    db = ledger(isolated / "l.db", [*season(1300), hist])
    assert fr.main(["--ledger", str(db)]) == 0
    assert json.loads(capsys.readouterr().out)["totals_from_the_history_file"] == 1
    assert read(db) == 0
    assert json.loads(fr.result_path().read_text(encoding="utf-8"))["totals_from_the_history_file"] == 1


def test_games_without_a_total_block_the_read_unless_the_exact_count_is_accepted(isolated: Path, capsys) -> None:
    pending = [row(f"pend{i}", day(2), None, status="open") for i in range(2)]
    later = row("pend_later", day(43), None, status="open")  # after the cutoff: not part of the count
    db = ledger(isolated / "l.db", [*season(1300), *pending, later])
    assert fr.main(["--ledger", str(db)]) == 0
    count = json.loads(capsys.readouterr().out)["games_without_a_total_through_the_cutoff"]
    assert count == 2
    for extra in ((), ("--accept-unresolved", "1"), ("--accept-unresolved", "3")):
        refused(db, *extra)
    assert logged() == ["holdout"] and not fr.result_path().exists() and sr.markers(fr.GUARD_REPO) == []
    assert read(db, "--accept-unresolved", str(count)) == 0
    accepted = {"games_without_a_total_through_the_cutoff": 2}
    result = json.loads(fr.result_path().read_text(encoding="utf-8"))
    assert result["games_without_a_total_left_out"] == 2 and result["accepted_gaps"] == accepted
    assert ch.read_log_entries()[-1]["accepted_gaps"] == accepted
    assert '"cmd": "forward"' in ch.READ_LOG.read_text(encoding="utf-8")  # what the history search looks for


def test_a_nonzero_count_for_an_absent_gap_refuses(isolated: Path, capsys) -> None:
    db = ledger(isolated / "l.db", season(1300))
    refused(db, "--accept-unresolved", "1")
    assert "--accept-unresolved 1 was given" in capsys.readouterr().err
    assert logged() == ["holdout"] and not fr.result_path().exists() and sr.markers(fr.GUARD_REPO) == []
    assert read(db, "--accept-unresolved", "0") == 0


def test_the_rehearsal_includes_a_push(monkeypatch) -> None:
    seen: list[list[dict]] = []
    monkeypatch.setattr(fr, "score", seen.append)
    assert fr.rehearse([{"line": 144.5}] * 4) == 4
    assert [g["y"] - g["line"] for g in seen[0]] == [3.5, -3.5, 0.0, 3.5]


def fake_git_run(monkeypatch) -> list:
    """Record the environment git would get, with a hook's location variables set. No git is run."""
    seen: list = []

    def run(cmd, **kwargs):
        seen.append(kwargs.get("env"))
        return subprocess.CompletedProcess(cmd, 0, "abc123\n", "")

    monkeypatch.setenv("GIT_DIR", "elsewhere")
    monkeypatch.setenv("GIT_INDEX_FILE", "elsewhere-index")
    monkeypatch.setattr(subprocess, "run", run)
    return seen


@pytest.mark.parametrize("call", ["checks", "head"])
def test_git_calls_drop_inherited_location_variables(monkeypatch, call: str) -> None:
    seen = fake_git_run(monkeypatch)
    if call == "checks":
        assert REAL_GIT(["diff", "--quiet"]) is True
    else:
        assert fr.head_commit() == "abc123"
    assert len(seen) == 1 and seen[0] is not None
    assert not {"GIT_DIR", "GIT_INDEX_FILE"} & set(seen[0])


def test_a_head_git_cannot_name_refuses_before_the_marker(isolated: Path, monkeypatch) -> None:
    db = ledger(isolated / "l.db", season(1300))
    real = fr.sealed_guard.git_out
    monkeypatch.setattr(
        fr.sealed_guard, "git_out", lambda repo, args: None if args == ["rev-parse", "HEAD"] else real(repo, args)
    )
    refused(db)
    assert logged() == ["holdout"] and sr.markers(fr.GUARD_REPO) == [] and not fr.result_path().exists()


@pytest.mark.parametrize("broken", ["git", "artifact", "spec"])
def test_a_moved_pin_refuses(isolated: Path, monkeypatch, broken: str) -> None:
    db = ledger(isolated / "l.db", season(1300))
    if broken == "git":
        monkeypatch.setattr(fr, "_git", lambda args: "frozen-head" not in args)  # changed since the holdout
    elif broken == "artifact":
        ch.ARTIFACT_OUT.write_text(ch.ARTIFACT_OUT.read_text(encoding="utf-8") + " ", encoding="utf-8")
    else:
        ch.HOLDOUT_PATH.write_text(json.dumps({"forward_test": {"n_min": 700}}), encoding="utf-8")
    refused(db)
    assert logged() == ["holdout"]


@pytest.mark.parametrize("check", ["diff", "ls-files"])
def test_an_uncommitted_shared_guard_refuses(isolated: Path, monkeypatch, check: str) -> None:
    db = ledger(isolated / "l.db", season(1300))
    guard = fr.sealed_guard.SCRIPT_REL
    monkeypatch.setattr(fr, "_git", lambda args: not (args[0] == check and guard in args))
    refused(db)
    assert logged() == ["holdout"] and sr.markers(fr.GUARD_REPO) == []


def test_a_git_head_that_fails_leaves_no_marker(isolated: Path, monkeypatch) -> None:
    db = ledger(isolated / "l.db", season(1300))

    def broken() -> str:
        raise OSError("git is gone")

    monkeypatch.setattr(fr, "head_commit", broken)
    with pytest.raises(OSError, match="git is gone"):
        read(db)
    assert logged() == ["holdout"] and sr.markers(fr.GUARD_REPO) == [] and not fr.result_path().exists()


def test_git_is_not_asked_after_the_marker_exists(isolated: Path, monkeypatch) -> None:
    def head() -> str:
        assert not marker().exists(), "git asked between the marker and the log line"
        return "head-before-the-claim"

    monkeypatch.setattr(fr, "head_commit", head)
    assert read(ledger(isolated / "l.db", season(1300))) == 0
    entry = json.loads(ch.READ_LOG.read_text(encoding="utf-8").splitlines()[-1])
    assert set(entry) == {"cmd", "utc", "head", "artifact_sha256", "accepted_gaps"}
    assert entry["head"] == "head-before-the-claim"
    assert entry["artifact_sha256"] == ch.sha256_file(ch.ARTIFACT_OUT)


def test_a_code_fault_does_not_spend_the_read(isolated: Path, monkeypatch) -> None:
    db = ledger(isolated / "l.db", season(1300))
    monkeypatch.setattr(ch, "paired_block", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        read(db)
    assert logged() == ["holdout"] and sr.markers(fr.GUARD_REPO) == []


def test_counts_mode_prints_no_outcome_and_spends_nothing(isolated: Path, capsys) -> None:
    db = ledger(isolated / "l.db", [*season(90), row("push", day(0), 146, line=146.0)])
    assert fr.main(["--ledger", str(db)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["cohort_games_so_far"] == 91 and out["paired_games_so_far"] == 90
    assert out["not_paired_no_total_or_push"] == 1 and out["trigger_met"] is False
    assert out["rehearsal_on_made_up_totals"] == "ok (91 games)"
    assert out["served_artifact_hashes"] == {"hash-a": 91}
    assert not [k for k in out if k != "rehearsal_on_made_up_totals" and any(w in k for w in OUTCOME_WORDS)]
    assert logged() == ["holdout"] and not fr.result_path().exists()
