"""Host and scheduler health check (``health_watch``) and its chores-worker hook.

Everything runs on a synthetic runtime root under ``tmp_path`` with an explicit ``now``: the real runtime, the
real disk figures and the exchange are never read. The clock is passed in rather than mocked, so a rule that
depends on the order of two timestamps still sees them in order.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from model_prediction import auto_buyer_chores_worker as chores
from model_prediction import health_watch as hw
from model_prediction.portfolio import auto_executor
from model_prediction.run_supervisor import _SCHEMA

# 12:00 ET on a Friday (EST, UTC-5): inside the daily window, the NBA window, and after the 08:00 summary hour.
NOON = datetime(2026, 12, 4, 17, 0, tzinfo=UTC)
HISTORY = ("logs", "auto_buyer_cycle_history.jsonl")


def iso(moment: datetime) -> str:
    return moment.isoformat(timespec="microseconds")


class Runs:
    """Builds a supervisor ``runs.db`` the way the supervisor writes it."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(root / "runs.db")
        self.conn.executescript(_SCHEMA)
        self.count = 0

    def add(
        self,
        worker: str,
        start: datetime,
        *,
        minutes: float = 5.0,
        status: str = "completed",
        exit_code: int | None = 0,
        note: str | None = None,
        pid: int = 4242,
        heartbeat: datetime | None = None,
        run_id: str | None = None,
    ) -> str:
        self.count += 1
        run_id = run_id or f"{worker}-{start.strftime('%Y%m%dT%H%M%SZ')}-{self.count:04d}"
        finished = None if status == "started" else iso(start + timedelta(minutes=minutes))
        self.conn.execute(
            "INSERT INTO runs (run_id, worker, command, status, started_at_utc, finished_at_utc, "
            "heartbeat_at_utc, pid, exit_code, note) VALUES (?, ?, '[]', ?, ?, ?, ?, ?, ?, ?)",
            (run_id, worker, status, iso(start), finished, iso(heartbeat or start), pid, exit_code, note),
        )
        self.conn.commit()
        return run_id

    def killed(self, worker: str, start: datetime, limit: float) -> str:
        return self.add(
            worker,
            start,
            minutes=limit / 60,
            status="failed",
            exit_code=1,
            note=f"worker exceeded timeout {limit}s and was killed",
        )


def backup(root: Path, made: datetime, store: str = "ledgers", suffix: str = ".db.xz") -> str:
    """One nightly copy, named the way scripts/backup_runtime_databases.py names it."""
    folder = root / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{store}.{made.strftime('%Y%m%dT%H%M%SZ')}{suffix}"
    (folder / name).write_bytes(b"")
    return name


def healthy(root: Path, now: datetime = NOON, *, daily: bool = True) -> Runs:
    """A quiet system: daily every 90 minutes, NBA captures every 5, NCAAF captures every 10,
    production every 3 hours, last night's ledger copy. ``daily=False``
    leaves the daily history to the test, so a failure streak is not broken by a fixture success."""
    runs = Runs(root)
    for index in range(1, 4 if daily else 0):
        runs.add("daily", now - timedelta(minutes=90 * index + 5), minutes=20)
    for index in range(1, 19):
        runs.add("nba-pretip-capture", now - timedelta(minutes=5 * index + 2))
    for index in range(1, 10):
        runs.add("ncaaf-prekickoff-capture", now - timedelta(minutes=10 * index + 3))
    runs.add("production", now - timedelta(hours=1))
    runs.add("settle", now - timedelta(hours=6))
    backup(root, now - timedelta(hours=9))
    return runs


def free(gb_by_probe: dict[str, float] | float):
    def usage(probe: str):
        value = gb_by_probe if isinstance(gb_by_probe, (int, float)) else gb_by_probe[probe]
        return SimpleNamespace(total=int(931e9), used=0, free=int(value * 1e9))

    return usage


PLENTY = free(500.0)


@pytest.fixture
def no_gaps(monkeypatch):
    """Tests that move the clock forward would otherwise see the fixture's capture history go stale."""
    monkeypatch.setattr(hw, "GAP_WATCH", {})


def write_state(root: Path, cash: float | None, observed: datetime, *, live: bool = True) -> None:
    check = (
        None
        if cash is None
        else {"status": "ok", "available_cash_usd": cash, "observed_at_utc": iso(observed)}
    )
    state = {
        "enabled": live,
        "live_enabled": live,
        "last_live_run": {"live_cash_check": check},
        "last_run": {},
    }
    (root / "auto_buyer_state.json").write_text(json.dumps(state), encoding="utf-8")


def report(root: Path, now: datetime = NOON, **kwargs) -> hw.HealthReport:
    kwargs.setdefault("disk_usage", PLENTY)
    kwargs.setdefault("pid_probe", lambda _pid: True)
    kwargs.setdefault("system_drive", "C:")
    return hw.build_report(root, now=now, **kwargs)


def kinds(rep: hw.HealthReport, *, paged: bool = True) -> list[str]:
    return [f"{f.kind}:{f.worker}" for f in (rep.actionable() if paged else rep.findings)]


def real_append(row: dict, path: Path) -> None:
    """The buyer's own writer, so the tests exercise the real row shape."""
    auto_executor._append_auto_buyer_cycle_history(row, path)


def check(root: Path, now: datetime = NOON, **kwargs) -> dict:
    kwargs.setdefault("disk_usage", PLENTY)
    kwargs.setdefault("pid_probe", lambda _pid: True)
    kwargs.setdefault("system_drive", "C:")
    return hw.run_check(root, real_append, root.joinpath(*HISTORY), now=now, **kwargs)


def history(root: Path) -> list[dict]:
    path = root.joinpath(*HISTORY)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def alarms(root: Path) -> list[dict]:
    return [a for row in history(root) for a in row["alarms"]]


def widget_identity(alarm: dict) -> dict:
    """What the Rainmeter widget de-duplicates on: every key except at_utc (BestPicks._alarm_items)."""
    return {k: v for k, v in alarm.items() if k != "at_utc"}


def mark_summary_done(root: Path, now: datetime = NOON) -> None:
    path = root.joinpath(*hw.STATUS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    day = now.astimezone(hw.ET).date().isoformat()
    path.write_text(json.dumps({"initialized": True, "summary_date": day, "paged": {}}), encoding="utf-8")


# ------------------------------------------------------------------------------------------- healthy system
def test_a_healthy_system_has_no_findings_and_pages_nothing(tmp_path: Path) -> None:
    healthy(tmp_path)
    write_state(tmp_path, 87.0, NOON - timedelta(hours=1))
    assert report(tmp_path).findings == []
    mark_summary_done(tmp_path)
    for step in range(3):
        result = check(tmp_path, NOON + timedelta(minutes=5 * step))
        assert result["status"] == "ok" and result["new_alarms"] == 0
    assert history(tmp_path) == []  # nothing appended at all, not even an empty row


def test_lock_skips_and_exit_75_are_never_failures(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    for index in range(6):
        runs.add(
            "daily", NOON - timedelta(minutes=7 * index), status="skipped", exit_code=75, note="lock busy"
        )
    runs.add("daily", NOON - timedelta(minutes=50), status="completed", exit_code=75)
    runs.add(
        "daily", NOON - timedelta(minutes=55), status="failed", exit_code=75
    )  # no kill note: still a skip
    for index in range(5):  # a capture "streak" made only of skips
        runs.add("nba-pretip-capture", NOON - timedelta(minutes=3 * index), status="skipped", exit_code=75)
    runs.add("daily", NOON - timedelta(minutes=57), status="skipped", exit_code=1)  # status alone decides
    rep = report(tmp_path)
    assert rep.findings == []
    assert rep.workers["daily"]["skipped"] >= 9 and rep.workers["daily"]["failed"] == 0


def test_a_skipped_or_open_row_is_never_failed_whatever_its_exit_code() -> None:
    for status in ("skipped", "started", "running"):
        assert not hw.is_failed({"status": status, "exit_code": 1, "note": None})
    assert not hw.is_failed({"status": "completed", "exit_code": 0, "note": None})
    assert hw.is_failed({"status": "completed", "exit_code": 3, "note": None})
    assert hw.is_failed({"status": "failed", "exit_code": None, "note": None})


def test_exit_75_with_a_kill_note_is_still_a_kill() -> None:
    row = {"status": "failed", "exit_code": 75, "note": "worker exceeded timeout 3600.0s and was killed"}
    assert hw.is_failed(row)


# ----------------------------------------------------------------------------------------------- failures
def test_one_killed_daily_run_is_a_critical_finding_named_by_its_run(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    run_id = runs.killed("daily", NOON - timedelta(hours=2, minutes=5), 3600.0)
    found = [f for f in report(tmp_path).actionable() if f.kind == "run_failed"]
    assert [(f.worker, f.severity, f.run_id) for f in found] == [("daily", "critical", run_id)]
    assert run_id in found[0].detail and "time limit" in found[0].detail


def test_one_failed_settle_run_is_a_critical_finding(tmp_path: Path) -> None:
    # two runs a day never form a streak of three, so a single failure has to page by itself
    runs = healthy(tmp_path)
    run_id = runs.add("settle", NOON - timedelta(hours=2), status="failed", exit_code=1)
    found = [f for f in report(tmp_path).actionable() if f.worker == "settle"]
    assert [(f.kind, f.severity, f.run_id) for f in found] == [("run_failed", "critical", run_id)]


def test_a_settle_that_stops_completing_is_a_gap_after_21_hours(tmp_path: Path) -> None:
    runs = Runs(tmp_path)
    runs.add("settle", NOON - timedelta(hours=20))
    assert "capture_gap:settle" not in kinds(report(tmp_path))
    assert "capture_gap:settle" in kinds(report(tmp_path, now=NOON + timedelta(hours=2)))


def test_capture_failures_need_a_streak_of_three(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    for index in range(2):
        runs.killed("nba-pretip-capture", NOON - timedelta(minutes=1 + index), 300.0)
    assert "failure_streak:nba-pretip-capture" not in kinds(report(tmp_path))
    runs.killed("nba-pretip-capture", NOON - timedelta(seconds=30), 300.0)
    assert "failure_streak:nba-pretip-capture" in kinds(report(tmp_path))


def test_a_completed_run_or_a_skip_decides_whether_the_streak_continues(tmp_path: Path) -> None:
    runs = Runs(tmp_path)
    base = NOON - timedelta(hours=1)
    runs.killed("ncaaf-prekickoff-capture", base, 360.0)
    runs.add(
        "ncaaf-prekickoff-capture", base + timedelta(minutes=10), status="skipped", exit_code=75
    )  # ignored
    runs.killed("ncaaf-prekickoff-capture", base + timedelta(minutes=20), 360.0)
    runs.add("ncaaf-prekickoff-capture", base + timedelta(minutes=30))  # a success ends the streak
    runs.killed("ncaaf-prekickoff-capture", base + timedelta(minutes=40), 360.0)
    assert "failure_streak:ncaaf-prekickoff-capture" not in kinds(report(tmp_path), paged=False)
    # without the success in the middle the same three failures are a streak (the skip never broke it)
    other = Runs(tmp_path / "b")
    other.killed("ncaaf-prekickoff-capture", base, 360.0)
    other.add("ncaaf-prekickoff-capture", base + timedelta(minutes=10), status="skipped", exit_code=75)
    other.killed("ncaaf-prekickoff-capture", base + timedelta(minutes=20), 360.0)
    other.killed("ncaaf-prekickoff-capture", base + timedelta(minutes=40), 360.0)
    assert "failure_streak:ncaaf-prekickoff-capture" in kinds(report(tmp_path / "b"), paged=False)


def test_a_critical_path_streak_escalates_past_the_single_run_finding(tmp_path: Path) -> None:
    runs = healthy(tmp_path, daily=False)
    runs.add("daily", NOON - timedelta(minutes=170))
    ids = [runs.killed("daily", NOON - timedelta(minutes=150 - 40 * hour), 600.0) for hour in range(3)]
    found = [f for f in report(tmp_path).actionable() if f.worker == "daily"]
    singles = [f.run_id for f in found if f.kind == "run_failed"]
    streak = [f for f in found if f.kind == "failure_streak"]
    assert singles == ids  # every killed run is its own finding
    assert len(streak) == 1 and streak[0].run_id == ids[0]  # the streak is identified by its FIRST run
    assert streak[0].extra["failed_runs"] == 3 and streak[0].severity == "critical"


def test_workers_the_widget_already_pages_are_reported_but_not_paged(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    for worker, limit in (("auto-buyer", 1500.0), ("auto-buyer-live", 1200.0)):
        runs.killed(worker, NOON - timedelta(minutes=40), limit)
    rep = report(tmp_path)
    assert rep.actionable() == []
    assert {f.worker for f in rep.findings} == {"auto-buyer", "auto-buyer-live"}
    assert all(f.severity == "info" for f in rep.findings)


def test_a_host_stall_pages_once_and_absorbs_the_capture_streaks_inside_it(tmp_path: Path, no_gaps) -> None:
    runs = Runs(tmp_path)
    runs.add("daily", NOON - timedelta(minutes=40))
    start = NOON - timedelta(minutes=50)
    for index in range(3):
        runs.killed("nba-pretip-capture", start + timedelta(minutes=10 * index), 300.0)
        runs.killed("auto-buyer-cancel", start + timedelta(minutes=10 * index + 1), 115.0)
    runs.killed("daily", start - timedelta(minutes=20), 3600.0)
    rep = report(tmp_path)
    paged = kinds(rep)
    assert paged.count("host_stall:None") == 1
    assert "failure_streak:nba-pretip-capture" not in paged  # same event, demoted to info
    assert "run_failed:daily" in paged  # a critical-path worker keeps its own page
    folded = [f for f in rep.findings if f.kind == "failure_streak" and f.worker == "nba-pretip-capture"]
    assert (
        folded and folded[0].severity == "info" and folded[0].extra["folded_into"].startswith("host_stall|")
    )


def test_a_stalled_capture_inside_a_stall_is_folded_but_a_capture_gap_still_pages(
    tmp_path: Path,
) -> None:
    runs = Runs(tmp_path)
    runs.add("daily", NOON - timedelta(minutes=40))
    start = NOON - timedelta(minutes=50)
    for index in range(2):
        runs.killed("nba-pretip-capture", start + timedelta(minutes=10 * index), 300.0)
        runs.killed("auto-buyer-cancel", start + timedelta(minutes=10 * index + 1), 115.0)
        runs.killed("auto-buyer-live", start + timedelta(minutes=10 * index + 2), 1200.0)
    stalled = runs.add(
        "ncaaf-prekickoff-capture",
        start + timedelta(minutes=15),
        status="started",
        exit_code=None,
        heartbeat=start + timedelta(minutes=16),
    )
    rep = report(tmp_path)
    assert rep.stall_windows
    folded = [f for f in rep.findings if f.kind == "run_stalled" and f.run_id == stalled]
    assert folded and folded[0].severity == "info" and "folded_into" in folded[0].extra
    gaps = [f.worker for f in rep.actionable() if f.kind == "capture_gap"]
    assert "nba-pretip-capture" in gaps  # no completed capture since the stall began: still news


def test_two_failures_from_two_workers_are_not_a_host_stall(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    runs.killed("nba-pretip-capture", NOON - timedelta(minutes=30), 300.0)
    runs.killed("auto-buyer-cancel", NOON - timedelta(minutes=29), 115.0)
    assert report(tmp_path).stall_windows == []


# ------------------------------------------------------------------------------------------------ stalls
def test_a_started_row_with_a_dead_process_is_stalled(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    run_id = runs.add(
        "daily",
        NOON - timedelta(minutes=10),
        status="started",
        exit_code=None,
        heartbeat=NOON - timedelta(minutes=2),
    )
    assert "run_stalled:daily" not in kinds(report(tmp_path))  # alive
    stalled = [
        f for f in report(tmp_path, pid_probe=lambda _pid: False).actionable() if f.kind == "run_stalled"
    ]
    assert [f.run_id for f in stalled] == [run_id] and stalled[0].extra["reasons"] == ["process gone"]


def test_a_dead_process_with_a_fresh_heartbeat_is_a_run_that_just_finished(tmp_path: Path) -> None:
    """The child has exited but the supervisor has not written the outcome yet: not a stall."""
    runs = healthy(tmp_path)
    runs.add(
        "daily",
        NOON - timedelta(minutes=10),
        status="started",
        exit_code=None,
        heartbeat=NOON - timedelta(seconds=10),
    )
    assert report(tmp_path, pid_probe=lambda _pid: False).findings == []


def test_a_started_row_with_a_stale_heartbeat_is_stalled(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    runs.add(
        "production",
        NOON - timedelta(minutes=14),
        status="started",
        exit_code=None,
        heartbeat=NOON - timedelta(seconds=hw.HEARTBEAT_STALE_SECONDS + 30),
    )
    stalled = [f for f in report(tmp_path).actionable() if f.kind == "run_stalled"]
    assert len(stalled) == 1 and stalled[0].extra["reasons"] == ["heartbeat stale"]


def test_a_started_row_past_its_time_limit_is_stalled_even_with_a_beating_heart(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    limit = hw._time_limit_seconds("nba-pretip-capture")
    runs.add(
        "nba-pretip-capture",
        NOON - timedelta(seconds=limit + hw.OVER_LIMIT_GRACE_SECONDS + 30),
        status="started",
        exit_code=None,
        heartbeat=NOON,
    )
    stalled = [f for f in report(tmp_path).actionable() if f.kind == "run_stalled"]
    assert len(stalled) == 1 and stalled[0].extra["reasons"] == ["past its time limit"]


def test_the_over_limit_rule_follows_the_supervisors_table_not_a_constant(
    tmp_path: Path, monkeypatch
) -> None:
    from model_prediction import run_supervisor

    runs = healthy(tmp_path)
    runs.add("daily", NOON - timedelta(seconds=4000), status="started", exit_code=None, heartbeat=NOON, pid=1)
    monkeypatch.setitem(run_supervisor.DEFAULT_WORKER_TIMEOUTS, "daily", 5400.0)
    assert "run_stalled:daily" not in kinds(report(tmp_path))  # 4000 s is inside a 5400 s limit
    monkeypatch.setitem(run_supervisor.DEFAULT_WORKER_TIMEOUTS, "daily", 3600.0)
    stalled = [f for f in report(tmp_path).actionable() if f.kind == "run_stalled"]
    assert stalled and stalled[0].extra["reasons"] == ["past its time limit"]


def test_the_killed_manual_daily_of_2026_12_06_is_flagged_as_the_supervisor_recorded_it(
    tmp_path: Path,
) -> None:
    runs = healthy(tmp_path, datetime(2026, 12, 6, 12, 0, tzinfo=UTC))
    start = datetime(2026, 12, 6, 8, 51, 21, 206124, tzinfo=UTC)
    runs.add(
        "daily",
        start,
        minutes=60.0,
        status="failed",
        exit_code=1,
        note="worker exceeded timeout 3600.0s and was killed",
        run_id="daily-20261206T085121Z-e3d953",
    )
    found = [
        f
        for f in report(tmp_path, now=datetime(2026, 12, 6, 12, 0, tzinfo=UTC)).actionable()
        if f.kind == "run_failed"
    ]
    assert [f.run_id for f in found] == ["daily-20261206T085121Z-e3d953"]
    assert found[0].detail == "daily run daily-20261206T085121Z-e3d953 killed at its time limit"


def test_a_young_or_healthy_started_row_is_not_stalled(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    runs.add("daily", NOON - timedelta(seconds=30), status="started", exit_code=None, heartbeat=NOON)
    runs.add(
        "production", NOON - timedelta(minutes=9), status="started", exit_code=None, heartbeat=NOON, pid=2
    )
    # the daily row's process is gone but it is 30 s old (inside the grace); production's is alive
    assert report(tmp_path, pid_probe=lambda pid: pid != 4242).findings == []


# ------------------------------------------------------------------------------------------ cadence gaps
def test_a_capture_worker_with_no_completed_run_for_three_cadences_is_a_gap(tmp_path: Path) -> None:
    runs = Runs(tmp_path)
    runs.add("nba-pretip-capture", NOON - timedelta(minutes=21))  # finished 16 minutes ago
    gap = [f for f in report(tmp_path).actionable() if f.kind == "capture_gap"]
    assert "nba-pretip-capture" in [f.worker for f in gap]
    assert gap[0].run_id is not None


def test_a_capture_gap_under_three_cadences_or_outside_the_window_is_not_a_gap(tmp_path: Path) -> None:
    runs = Runs(tmp_path)
    runs.add("nba-pretip-capture", NOON - timedelta(minutes=19))  # finished 14 minutes ago
    runs.add("ncaaf-prekickoff-capture", NOON - timedelta(minutes=25))
    runs.add("production", NOON - timedelta(hours=2))
    runs.add("settle", NOON - timedelta(hours=11))
    assert [f for f in report(tmp_path).findings if f.kind == "capture_gap"] == []
    # 04:00 ET: neither capture window is open, so hours without a capture run are expected (production is
    # always on and keeps a recent run here)
    night = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)
    quiet = Runs(tmp_path / "night")
    quiet.add("nba-pretip-capture", night - timedelta(hours=8))
    quiet.add("ncaaf-prekickoff-capture", night - timedelta(hours=8))
    quiet.add("production", night - timedelta(hours=1))
    quiet.add("settle", night - timedelta(hours=8))
    assert [f for f in report(tmp_path / "night", now=night).findings if f.kind == "capture_gap"] == []


def test_the_gap_is_counted_from_the_window_opening_not_from_yesterday(tmp_path: Path) -> None:
    runs = Runs(tmp_path)
    runs.add("nba-pretip-capture", datetime(2026, 12, 4, 4, 0, tzinfo=UTC))  # last night
    opened_ago = datetime(2026, 12, 4, 16, 10, tzinfo=UTC)  # 11:10 ET, the window opened at 11:00
    assert "capture_gap:nba-pretip-capture" not in kinds(report(tmp_path, now=opened_ago))
    assert "capture_gap:nba-pretip-capture" in kinds(
        report(tmp_path, now=datetime(2026, 12, 4, 16, 20, tzinfo=UTC))
    )


# ----------------------------------------------------------------------------------------------- daily
def test_no_successful_daily_for_three_hours_inside_the_window_is_overdue(tmp_path: Path) -> None:
    runs = Runs(tmp_path)
    runs.add("daily", NOON - timedelta(hours=4), minutes=20)
    assert "daily_overdue:daily" in kinds(report(tmp_path))
    runs.add("daily", NOON - timedelta(hours=2), minutes=20)
    assert "daily_overdue:daily" not in kinds(report(tmp_path))


def test_the_daily_overdue_clock_starts_at_the_window_and_only_runs_inside_it(tmp_path: Path) -> None:
    runs = Runs(tmp_path)
    runs.add("daily", datetime(2026, 12, 4, 2, 0, tzinfo=UTC), minutes=12)  # 21:00 ET the evening before
    at_730 = datetime(2026, 12, 4, 12, 30, tzinfo=UTC)  # 07:30 ET: 10 h since a run, 30 min into the window
    assert "daily_overdue:daily" not in kinds(report(tmp_path, now=at_730))
    at_1100 = datetime(2026, 12, 4, 16, 0, tzinfo=UTC)  # 11:00 ET, still nothing since the window opened
    assert "daily_overdue:daily" in kinds(report(tmp_path, now=at_1100))
    late = datetime(2026, 12, 5, 4, 0, tzinfo=UTC)  # 23:00 ET: the window is closed
    assert "daily_overdue:daily" not in kinds(report(tmp_path, now=late))


def test_a_daily_run_over_60_minutes_warns_while_running_and_is_info_once_done(tmp_path: Path) -> None:
    running = healthy(tmp_path / "a")
    run_id = running.add(
        "daily", NOON - timedelta(minutes=65), status="started", exit_code=None, heartbeat=NOON, pid=1
    )
    slow = [f for f in report(tmp_path / "a").actionable() if f.kind == "daily_slow"]
    assert [(f.run_id, f.severity) for f in slow] == [(run_id, "warn")]

    done = healthy(tmp_path / "b")
    done.add("daily", NOON - timedelta(minutes=120), minutes=65)
    rep = report(tmp_path / "b")
    assert "daily_slow:daily" not in kinds(rep)
    assert [f.severity for f in rep.findings if f.kind == "daily_slow"] == ["info"]


def test_daily_statistics_use_completed_runs(tmp_path: Path) -> None:
    runs = Runs(tmp_path)
    runs.add("daily", NOON - timedelta(hours=1), minutes=10)
    runs.add("daily", NOON - timedelta(hours=2), minutes=30)
    assert report(tmp_path).daily["mean_minutes"] == 20.0


# -------------------------------------------------------------------------------------------- disk, cash
@pytest.mark.parametrize(
    ("free_gb", "expected"),
    [(41.0, []), (39.0, ["warn"]), (15.5, ["warn"]), (14.0, ["critical"])],
)
def test_disk_thresholds_on_the_runtime_volume(tmp_path: Path, free_gb: float, expected: list) -> None:
    healthy(tmp_path)
    usage = free({str(tmp_path): free_gb, "Z:\\": 500.0})
    rep = report(tmp_path, disk_usage=usage, system_drive="Z:")
    assert [f.severity for f in rep.findings if f.kind == "disk_low"] == expected


@pytest.mark.parametrize(("free_gb", "expected"), [(21.0, []), (19.0, ["warn"]), (7.0, ["critical"])])
def test_disk_thresholds_on_the_system_volume(tmp_path: Path, free_gb: float, expected: list) -> None:
    healthy(tmp_path)
    usage = free({str(tmp_path): 500.0, "Z:\\": free_gb})
    rep = report(tmp_path, disk_usage=usage, system_drive="Z:")
    assert [f.severity for f in rep.findings if f.kind == "disk_low"] == expected
    assert all(f.detail.startswith("Z:") for f in rep.findings if f.kind == "disk_low")


def test_disk_probe_failure_is_reported_not_raised(tmp_path: Path) -> None:
    healthy(tmp_path)

    def boom(_probe: str):
        raise OSError("device not ready")

    rep = hw.build_report(tmp_path, now=NOON, disk_usage=boom, pid_probe=lambda _p: True, system_drive="C:")
    assert rep.findings == [] and any("error" in v for v in rep.disk.values())


def test_live_cash_below_the_floor_warns_and_above_it_does_not(tmp_path: Path) -> None:
    healthy(tmp_path)
    write_state(tmp_path, 24.99, NOON - timedelta(minutes=30))
    assert "live_cash_low:None" in kinds(report(tmp_path))
    write_state(tmp_path, 25.0, NOON - timedelta(minutes=30))
    assert "live_cash_low:None" not in kinds(report(tmp_path))


def test_cash_is_not_judged_when_live_is_off_or_the_reading_is_old_or_missing(tmp_path: Path) -> None:
    healthy(tmp_path)
    write_state(tmp_path, 3.0, NOON - timedelta(minutes=30), live=False)
    assert report(tmp_path).live_cash["status"] == "live buying is off" and not report(tmp_path).findings
    write_state(tmp_path, 3.0, NOON - timedelta(hours=hw.LIVE_CASH_STALE_HOURS + 1))
    assert report(tmp_path).live_cash["status"] == "reading too old to judge"
    write_state(tmp_path, None, NOON)
    assert report(tmp_path).live_cash["status"] == "no cash reading saved"
    (tmp_path / "auto_buyer_state.json").write_text("{not json", encoding="utf-8")
    assert report(tmp_path).live_cash["status"] == "state file unreadable"


def test_the_newest_cash_check_wins_between_the_two_run_summaries() -> None:
    state = {
        "last_live_run": {
            "live_cash_check": {
                "status": "ok",
                "available_cash_usd": 80.0,
                "observed_at_utc": "2026-12-04T10:00:00Z",
            }
        },
        "last_run": {
            "live_cash_check": {
                "status": "ok",
                "available_cash_usd": 12.0,
                "observed_at_utc": "2026-12-04T11:00:00Z",
            }
        },
    }
    assert hw.live_cash_reading(state)["available_cash_usd"] == 12.0
    state["last_run"]["live_cash_check"] = {"status": "auth_error", "available_cash_usd": 1.0}
    assert hw.live_cash_reading(state)["available_cash_usd"] == 80.0


def test_a_large_wal_file_warns(tmp_path: Path) -> None:
    healthy(tmp_path)
    (tmp_path / "runs.db-wal").write_bytes(b"\0" * 1024)
    assert report(tmp_path).findings == []
    assert "wal_large:None" not in kinds(report(tmp_path))
    original = hw.WAL_WARN_MB
    try:
        hw.WAL_WARN_MB = 0.0005
        assert "wal_large:None" in kinds(report(tmp_path))
    finally:
        hw.WAL_WARN_MB = original


# -------------------------------------------------------------------------------------- stable identity
def test_the_same_incident_has_one_identity_across_three_checks(tmp_path: Path) -> None:
    """Every kind of incident, seen at three moments five minutes apart while its numbers move (age, gap,
    free space, cash, streak length): the alarm the widget would see is identical each time."""
    runs = Runs(tmp_path)
    first = NOON - timedelta(hours=1)
    for index in range(3):
        runs.killed("nba-pretip-capture", first + timedelta(minutes=10 * index), 300.0)
    runs.killed("daily", NOON - timedelta(hours=2), 3600.0)
    runs.add(
        "production",
        NOON - timedelta(minutes=20),
        status="started",
        exit_code=None,
        heartbeat=NOON - timedelta(hours=1),
    )
    runs.add("ncaaf-prekickoff-capture", NOON - timedelta(minutes=40))
    write_state(tmp_path, 10.0, NOON - timedelta(minutes=10))
    seen: list[dict[str, dict]] = []
    for step, e_free in zip(range(3), (38.0, 37.0, 36.5), strict=True):
        moment = NOON + timedelta(minutes=5 * step)
        usage = free({str(tmp_path): e_free, "C:\\": 500.0})
        rep = hw.build_report(
            tmp_path, now=moment, disk_usage=usage, pid_probe=lambda _p: False, system_drive="C:"
        )
        seen.append({f.key: widget_identity(f.alarm(moment)) for f in rep.actionable()})
    assert seen[0] and seen[0] == seen[1] == seen[2]
    wanted = {key.split("|")[0] for key in seen[0]}
    assert wanted >= {
        "run_failed",
        "failure_streak",
        "run_stalled",
        "capture_gap",
        "disk_low",
        "live_cash_low",
    }


def test_a_lost_status_file_repeats_the_alarm_with_the_identity_the_widget_dedups_on(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    runs.killed("daily", NOON - timedelta(minutes=30), 3600.0)
    mark_summary_done(tmp_path)
    check(tmp_path)  # first run seeds nothing old (the kill is recent), so it pages
    status = tmp_path.joinpath(*hw.STATUS_FILE)
    status.unlink()
    mark_summary_done(tmp_path)
    check(tmp_path, NOON + timedelta(minutes=5))
    rows = alarms(tmp_path)
    assert len(rows) == 2 and widget_identity(rows[0]) == widget_identity(rows[1])
    assert rows[0]["alarm"] == "host_health_run_failed" and rows[0]["worker"] == "daily"


def test_an_alarm_never_carries_a_volatile_number(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    runs.killed("daily", NOON - timedelta(minutes=30), 3600.0)
    write_state(tmp_path, 10.0, NOON - timedelta(minutes=10))
    usage = free({str(tmp_path): 12.34, "C:\\": 500.0})
    rep = hw.build_report(tmp_path, now=NOON, disk_usage=usage, pid_probe=lambda _p: True, system_drive="C:")
    text = json.dumps([f.alarm(NOON) for f in rep.actionable()])
    assert "12.34" not in text and "10.0" not in text


# ------------------------------------------------------------------------------------- run_check writer
def test_each_incident_is_paged_once_then_not_again(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    run_id = runs.killed("daily", NOON - timedelta(minutes=30), 3600.0)
    mark_summary_done(tmp_path)
    results = []
    for step in range(4):
        now = NOON + timedelta(minutes=5 * step)
        runs.add("nba-pretip-capture", now - timedelta(minutes=6))  # the 5-minute capture keeps running
        results.append(check(tmp_path, now))
    assert [r["new_alarms"] for r in results] == [1, 0, 0, 0]
    rows = history(tmp_path)
    assert len(rows) == 1 and rows[0]["pass"] == "cohort_live_alarms"
    assert rows[0]["alarms"][0]["run_id"] == run_id and rows[0]["alarms"][0]["severity"] == "critical"


def test_a_growing_streak_is_not_paged_again_and_a_new_incident_is(tmp_path: Path, no_gaps) -> None:
    runs = healthy(tmp_path, daily=False)
    runs.add("daily", NOON - timedelta(minutes=100), minutes=5)
    for index in range(3):
        runs.killed("daily", NOON - timedelta(minutes=80 - 10 * index), 300.0)
    mark_summary_done(tmp_path)
    check(tmp_path)
    names = [a["alarm"] for a in alarms(tmp_path)]
    assert sorted(names) == ["host_health_failure_streak"] + ["host_health_run_failed"] * 3
    runs.killed("daily", NOON + timedelta(minutes=1), 600.0)  # a fourth, same episode: its own run page only
    check(tmp_path, NOON + timedelta(minutes=10))
    names = [a["alarm"] for a in alarms(tmp_path)]
    assert names.count("host_health_failure_streak") == 1 and names.count("host_health_run_failed") == 4
    runs.add("daily", NOON + timedelta(minutes=20))  # recovery...
    runs.killed("daily", NOON + timedelta(minutes=40), 600.0)  # ...then a new incident
    check(tmp_path, NOON + timedelta(minutes=50))
    names = [a["alarm"] for a in alarms(tmp_path)]
    assert names.count("host_health_failure_streak") == 1 and names.count("host_health_run_failed") == 5


def test_a_streak_that_grew_after_its_page_is_not_repaged_when_its_first_runs_age_out(
    tmp_path: Path, no_gaps
) -> None:
    runs = Runs(tmp_path)
    first = datetime(2026, 12, 4, 3, 0, tzinfo=UTC)
    for index in range(6):  # A B C are paged as a streak, D E F join it later
        runs.killed("nba-pretip-capture", first + timedelta(minutes=10 * index), 300.0)
    mark_summary_done(tmp_path, first)
    replay = {"as_of_replay": True}
    check(tmp_path, first + timedelta(minutes=29), **replay)  # A B C exist: paged (key A)
    check(tmp_path, first + timedelta(minutes=70), **replay)  # D E F joined: same key, still no new page
    # 24 h later A B C have left the window and the streak starts at D, which was never paged under its own key
    check(tmp_path, first + timedelta(hours=24, minutes=25), **replay)
    streaks = [a for a in alarms(tmp_path) if a["alarm"] == "host_health_failure_streak"]
    assert len(streaks) == 1


def test_an_episode_that_loses_its_oldest_runs_to_the_lookback_edge_is_not_repaged(
    tmp_path: Path, no_gaps
) -> None:
    runs = healthy(tmp_path)
    start = NOON - timedelta(hours=23, minutes=50)
    for index in range(6):  # after the first two leave the window, four are still a streak (3 or more)
        runs.killed("nba-pretip-capture", start + timedelta(minutes=10 * index), 300.0)
    mark_summary_done(tmp_path)
    check(tmp_path, NOON - timedelta(minutes=2))  # pages the streak
    before = len(alarms(tmp_path))
    assert before == 1
    later = report(tmp_path, now=NOON + timedelta(minutes=30))
    streak = [f for f in later.actionable() if f.kind == "failure_streak"]
    assert len(streak) == 1 and streak[0].extra["failed_runs"] == 4  # the first two left the 24 h window
    check(tmp_path, NOON + timedelta(minutes=30))
    assert len(alarms(tmp_path)) == before


def test_old_incidents_are_seeded_silently_on_the_first_run_only(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    old = runs.killed("daily", NOON - timedelta(hours=10), 3600.0)
    mark_first = tmp_path.joinpath(*hw.STATUS_FILE)
    assert not mark_first.exists()
    result = check(tmp_path)  # first sight: the 10 hour old kill is history, recorded without a page
    assert result["seeded"] and result["new_alarms"] == 0
    assert not [a for a in alarms(tmp_path) if a.get("run_id") == old]
    recent = runs.killed("daily", NOON + timedelta(minutes=1), 3600.0)  # news on the second run is paged
    check(tmp_path, NOON + timedelta(minutes=10))
    assert [a["run_id"] for a in alarms(tmp_path) if a["alarm"] == "host_health_run_failed"] == [recent]


def test_a_recent_incident_is_paged_even_on_the_first_run(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    runs.killed("daily", NOON - timedelta(minutes=20), 600.0)
    assert check(tmp_path)["seeded"]
    assert [a["alarm"] for a in alarms(tmp_path) if a["alarm"] != "host_health_morning_summary"] == [
        "host_health_run_failed"
    ]


def test_more_new_findings_than_the_cap_collapse_into_one_burst_alarm(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    for index in range(8):  # separate incidents: a success between each
        runs.killed("daily", NOON - timedelta(minutes=50 - 5 * index), 60.0)
        runs.add("daily", NOON - timedelta(minutes=48 - 5 * index), minutes=1)
    mark_summary_done(tmp_path)
    check(tmp_path)
    names = [a["alarm"] for a in alarms(tmp_path)]
    assert names.count("host_health_run_failed") == 5 and names.count("host_health_burst") == 1
    check(tmp_path, NOON + timedelta(minutes=5))
    assert len(alarms(tmp_path)) == 6  # the overflow was marked paged too


def test_history_rows_are_not_buying_cycles(tmp_path: Path) -> None:
    """The widget's cycle clock skips pass == cohort_live_alarms; a different pass would reset it."""
    healthy(tmp_path).killed("daily", NOON - timedelta(minutes=30), 600.0)
    check(tmp_path)
    assert {row["pass"] for row in history(tmp_path)} == {"cohort_live_alarms"}
    assert hw.HISTORY_PASS == "cohort_live_alarms"


def test_a_history_write_that_silently_failed_does_not_mark_the_alarm_paged(tmp_path: Path) -> None:
    healthy(tmp_path).killed("daily", NOON - timedelta(minutes=30), 600.0)
    mark_summary_done(tmp_path)
    kwargs = {"disk_usage": PLENTY, "pid_probe": lambda _p: True, "system_drive": "C:"}
    lost = hw.run_check(tmp_path, lambda _row, _path: None, tmp_path / "h.jsonl", now=NOON, **kwargs)
    assert lost["status"] == "error" and "not written" in lost["error"]
    again = check(tmp_path, NOON + timedelta(minutes=5))
    assert again["new_alarms"] == 1  # retried, not lost


def test_the_status_file_is_valid_json_and_no_temp_files_are_left(tmp_path: Path) -> None:
    healthy(tmp_path)
    check(tmp_path)
    status = json.loads(tmp_path.joinpath(*hw.STATUS_FILE).read_text(encoding="utf-8"))
    assert status["initialized"] is True and status["consecutive_errors"] == 0
    assert not list((tmp_path / "logs").glob("*.tmp"))


def test_check_writes_only_the_status_file_and_the_history(tmp_path: Path) -> None:
    healthy(tmp_path).killed("daily", NOON - timedelta(minutes=30), 600.0)
    write_state(tmp_path, 50.0, NOON)
    before = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
    check(tmp_path)
    after = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
    assert after - before == {Path(*hw.STATUS_FILE), Path(*HISTORY)}
    assert not (before - after)


def test_check_never_rewrites_the_buyer_state_or_runs_db(tmp_path: Path) -> None:
    healthy(tmp_path).killed("daily", NOON - timedelta(minutes=30), 600.0)
    write_state(tmp_path, 50.0, NOON)
    watched = [p for p in tmp_path.rglob("*") if p.name in {"auto_buyer_state.json", "runs.db"}]
    assert watched
    before = {p: p.read_bytes() for p in watched}
    check(tmp_path)
    assert {p: p.read_bytes() for p in watched} == before


# ------------------------------------------------------------------------------------- the check itself
def test_an_unreadable_runs_db_counts_errors_and_pages_about_itself_once_a_day(tmp_path: Path) -> None:
    results = [
        check(tmp_path, NOON + timedelta(minutes=5 * step)) for step in range(hw.CHECK_ERRORS_PAGE_AT + 3)
    ]
    assert [r["consecutive_errors"] for r in results[:3]] == [1, 2, 3]
    assert all(r["status"] == "error" for r in results)
    names = [a["alarm"] for a in alarms(tmp_path)]
    assert names.count("host_health_check_failing") == 1  # at the threshold, once per ET day, never a summary
    Runs(tmp_path).add("daily", NOON - timedelta(minutes=30))  # the database appears: the counter resets
    assert check(tmp_path, NOON + timedelta(hours=1))["consecutive_errors"] == 0


def test_a_report_that_raises_returns_an_error_dict_and_still_counts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(hw, "build_report", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")))
    counts = [check(tmp_path, NOON + timedelta(minutes=5 * step)) for step in range(hw.CHECK_ERRORS_PAGE_AT)]
    assert [c["consecutive_errors"] for c in counts] == list(range(1, hw.CHECK_ERRORS_PAGE_AT + 1))
    assert counts[0]["status"] == "error" and "RuntimeError: boom" in counts[0]["error"]
    assert [a["alarm"] for a in alarms(tmp_path)] == ["host_health_check_failing"]


def test_an_unwritable_status_file_never_raises(tmp_path: Path) -> None:
    healthy(tmp_path)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "health_watch_status.json").mkdir()  # a directory where the file belongs
    result = check(tmp_path)
    assert result["status"] == "error" and isinstance(result["consecutive_errors"], int)


def test_a_section_over_the_time_budget_is_skipped_and_named(tmp_path: Path) -> None:
    healthy(tmp_path)
    rep = hw.build_report(tmp_path, now=NOON, budget_seconds=-1.0, disk_usage=PLENTY)
    assert rep.findings == [] and len(rep.errors) == 5 and all("time budget" in e for e in rep.errors)


def test_runs_db_is_opened_read_only(tmp_path: Path) -> None:
    healthy(tmp_path)
    conn = hw._open_ro(tmp_path / "runs.db")
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM runs")
    finally:
        conn.close()
    assert sqlite3.connect(tmp_path / "runs.db").execute("SELECT COUNT(*) FROM runs").fetchone()[0] > 0


# ---------------------------------------------------------------------------------------- the summary
def test_the_morning_summary_is_sent_once_at_or_after_0800_et(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    runs.add("daily", datetime(2026, 12, 3, 18, 0, tzinfo=UTC), minutes=24)  # yesterday 13:00 ET
    runs.killed("nba-pretip-capture", datetime(2026, 12, 3, 20, 0, tzinfo=UTC), 300.0)
    before_8 = datetime(2026, 12, 4, 12, 55, tzinfo=UTC)  # 07:55 ET
    assert check(tmp_path, before_8)["summary_sent"] is False
    at_8 = datetime(2026, 12, 4, 13, 5, tzinfo=UTC)  # 08:05 ET
    assert check(tmp_path, at_8)["summary_sent"] is True
    assert check(tmp_path, at_8 + timedelta(minutes=5))["summary_sent"] is False
    summary = [a for a in alarms(tmp_path) if a["alarm"] == "host_health_morning_summary"]
    assert len(summary) == 1 and summary[0]["severity"] == "info"
    text = summary[0]["detail"]
    assert (
        "2026-12-03" in text
        and "daily 1/0/0" in text
        and "nba-cap 0/0/1" in text
        and "daily mean 24 min" in text
    )
    assert "open:" in text and "GB" in text
    next_day = at_8 + timedelta(days=1)
    assert check(tmp_path, next_day)["summary_sent"] is True


def test_a_summary_is_not_resent_when_the_status_file_cannot_be_written(tmp_path: Path, monkeypatch) -> None:
    healthy(tmp_path)

    def full_disk(*_a, **_k):
        raise OSError("no space left on device")

    monkeypatch.setattr(hw, "_write_status", full_disk)
    at_8 = datetime(2026, 12, 4, 13, 5, tzinfo=UTC)
    for step in range(3):
        check(tmp_path, at_8 + timedelta(minutes=5 * step))
    assert not [a for a in alarms(tmp_path) if a["alarm"] == "host_health_morning_summary"]


def test_the_summary_day_is_recorded_before_the_row_is_written(tmp_path: Path) -> None:
    healthy(tmp_path)
    seen: list[str | None] = []

    def append(row: dict, path: Path) -> None:
        status = json.loads(tmp_path.joinpath(*hw.STATUS_FILE).read_text(encoding="utf-8"))
        seen.append(status.get("summary_date"))
        real_append(row, path)

    at_8 = datetime(2026, 12, 4, 13, 5, tzinfo=UTC)
    hw.run_check(
        tmp_path, append, tmp_path.joinpath(*HISTORY), now=at_8, disk_usage=PLENTY, system_drive="C:"
    )
    assert seen == ["2026-12-04"]


def test_no_summary_when_runs_db_cannot_be_read(tmp_path: Path) -> None:
    result = check(tmp_path, datetime(2026, 12, 4, 14, 0, tzinfo=UTC))
    assert not [a for a in alarms(tmp_path) if a["alarm"] == "host_health_morning_summary"]
    # it got as far as the status file (a section error, not a crash), but nothing was judged, so the quiet
    # first-run seeding is not spent: the next readable check must still seed instead of paging 24h of history
    assert json.loads(tmp_path.joinpath(*hw.STATUS_FILE).read_text(encoding="utf-8"))["initialized"] is False
    assert result["summary_sent"] is False


# ----------------------------------------------------------------------------------------------- misc
def test_pid_alive_knows_this_process_and_a_finished_one() -> None:
    assert hw.pid_alive(os.getpid()) is True
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    assert hw.pid_alive(proc.pid) is False
    assert hw.pid_alive(None) is None and hw.pid_alive(0) is None


def test_the_rebuild_worker_is_not_watched_and_limits_come_from_the_supervisor() -> None:
    from model_prediction.run_supervisor import DEFAULT_WORKER_TIMEOUTS

    watched = hw.watched_workers()
    assert "rebuild-shadow" not in watched and "daily" in watched
    assert hw._time_limit_seconds("daily") == DEFAULT_WORKER_TIMEOUTS["daily"]
    assert set(hw.GAP_WATCH) <= set(watched) and hw.WIDGET_COVERED_WORKERS <= set(watched)


# ------------------------------------------------------------------------------------------ as-of replay
def test_judging_a_past_moment_hides_later_runs_and_shows_open_runs_as_open(tmp_path: Path) -> None:
    runs = healthy(tmp_path)
    moment = NOON - timedelta(hours=1)
    runs.killed(
        "daily", moment - timedelta(minutes=30), 3600.0
    )  # started before, ends 30 minutes after `moment`
    runs.killed("daily", NOON - timedelta(minutes=10), 3600.0)  # starts after `moment`
    now_view = report(tmp_path, now=NOON)
    assert [f.kind for f in now_view.actionable() if f.worker == "daily"].count("run_failed") >= 1
    past = report(tmp_path, now=moment, as_of_replay=True)
    assert "run_failed:daily" not in kinds(past)  # at `moment` the first run had not been killed yet
    assert past.workers["daily"]["started"] == 1  # shown still running
    assert "daily" in {w for w, c in past.workers.items() if c["started"]}


# --------------------------------------------------------------------------------------------- the CLI
def test_cli_prints_json_and_writes_nothing(tmp_path: Path, capsys) -> None:
    healthy(tmp_path).killed("daily", NOON - timedelta(hours=2), 3600.0)  # ended before --as-of
    before = {p for p in tmp_path.rglob("*")}
    code = hw.main(["--json", "--runtime-root", str(tmp_path), "--as-of", NOON.isoformat()])
    printed = json.loads(capsys.readouterr().out)
    assert printed["runs_db_readable"] is True
    assert any(f["kind"] == "run_failed" and f["worker"] == "daily" for f in printed["findings"])
    assert code == 1  # a critical finding
    assert {p for p in tmp_path.rglob("*")} == before


def test_cli_text_report_and_a_clean_exit_when_healthy(tmp_path: Path, capsys, monkeypatch) -> None:
    healthy(tmp_path)
    monkeypatch.setattr(hw.shutil, "disk_usage", PLENTY)
    assert hw.main(["--runtime-root", str(tmp_path), "--as-of", NOON.isoformat()]) == 0
    out = capsys.readouterr().out
    assert "Findings: 0 actionable" in out and "daily" in out


def test_cli_resolves_the_runtime_through_runtime_paths(tmp_path: Path, monkeypatch, capsys) -> None:
    from model_prediction.runtime_paths import RuntimePaths

    root = tmp_path / "runtime"
    healthy(root)
    paths = SimpleNamespace(runtime_root=root, runs_db=root / "runs.db")
    seen: dict = {}

    def resolve(**kwargs):
        seen.update(kwargs)
        return paths

    monkeypatch.setattr(RuntimePaths, "resolve", staticmethod(resolve))
    monkeypatch.setattr(hw.shutil, "disk_usage", PLENTY)
    assert hw.main(["--json", "--as-of", NOON.isoformat()]) == 0
    assert seen == {"require_external_runtime": True}  # fail closed, the operational contract
    assert json.loads(capsys.readouterr().out)["runs_db_readable"] is True


def test_the_hook_passes_the_supervisors_runs_db_path_when_there_is_one(tmp_path: Path, monkeypatch) -> None:
    seen: dict = {}

    def fake(root, append, history, **kwargs):
        seen.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr(hw, "run_check", fake)
    chores._health_check(SimpleNamespace(runtime_root=tmp_path, runs_db=tmp_path / "x.db"))
    assert seen == {"runs_db": tmp_path / "x.db"}
    seen.clear()
    chores._health_check(SimpleNamespace(runtime_root=tmp_path))
    assert seen == {"runs_db": None}  # no path object: the check falls back to <runtime root>/runs.db


def test_cli_needs_a_runtime_root_and_a_readable_as_of(tmp_path: Path, monkeypatch, capsys) -> None:
    from model_prediction.runtime_paths import RuntimePaths

    def refuse(**_kwargs):
        raise RuntimeError("MODEL_PREDICTION_RUNTIME_ROOT is required")

    monkeypatch.setattr(RuntimePaths, "resolve", staticmethod(refuse))
    assert hw.main([]) == 2
    assert hw.main(["--runtime-root", str(tmp_path), "--as-of", "not a time"]) == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------------------- nightly backups
def backup_findings(root: Path, now: datetime = NOON) -> list[hw.Finding]:
    return [f for f in report(root, now).actionable() if f.kind.startswith("backup_")]


@pytest.mark.parametrize(("hours", "expected"), [(29.9, []), (30.1, ["backup_stale"])])
def test_the_newest_compressed_ledger_copy_may_be_30_hours_old(
    tmp_path: Path, hours: float, expected
) -> None:
    backup(tmp_path, NOON - timedelta(hours=hours + 24))
    newest = backup(tmp_path, NOON - timedelta(hours=hours))
    assert [f.kind for f in backup_findings(tmp_path)] == expected
    assert report(tmp_path).backups["newest_ledger_copy"] == newest


@pytest.mark.parametrize("folder_exists", [False, True])
def test_no_ledger_copy_at_all_is_a_finding(tmp_path: Path, folder_exists: bool) -> None:
    if folder_exists:
        (tmp_path / "backups").mkdir()
    found = backup_findings(tmp_path)
    assert [f.kind for f in found] == ["backup_stale"] and "newest: none" in found[0].detail


def test_only_a_packed_nightly_ledger_copy_counts_as_one(tmp_path: Path) -> None:
    recent = NOON - timedelta(hours=1)
    backup(tmp_path, NOON - timedelta(hours=40))
    backup(tmp_path, recent, store="runs")  # another store
    backup(tmp_path, recent, suffix=".db")  # not packed yet
    backup(tmp_path, recent, suffix=".db.xz.tmp")  # half written
    (tmp_path / "backups" / "ledgers-pre-settle-20261204-160000.db.xz").write_bytes(b"")  # made by hand
    (tmp_path / "backups" / "ledgers").mkdir()
    assert [f.kind for f in backup_findings(tmp_path)] == ["backup_stale"]


def test_backup_shaped_directories_are_ignored(tmp_path: Path) -> None:
    old = backup(tmp_path, NOON - timedelta(hours=40))
    folder = tmp_path / "backups"
    (folder / "ledgers.20261204T160000Z.db.xz").mkdir()
    (folder / "runs.20261204T100000Z.db").mkdir()
    rep = report(tmp_path)
    assert rep.backups["newest_ledger_copy"] == old
    assert rep.backups["left_unpacked"] == []
    assert [f.kind for f in rep.actionable() if f.kind.startswith("backup_")] == ["backup_stale"]


def test_an_unreadable_backup_folder_keeps_its_section_error(tmp_path: Path, monkeypatch) -> None:
    healthy(tmp_path)
    real_scandir = os.scandir

    def scandir(path):
        if path == tmp_path / "backups":
            raise PermissionError("backup folder access denied")
        return real_scandir(path)

    with monkeypatch.context() as scoped:
        scoped.setattr(hw.os, "scandir", scandir)
        rep = report(tmp_path)
    assert rep.runs_db_readable
    assert rep.errors == ["backups: PermissionError: backup folder access denied"]
    assert not rep.backups


def test_the_age_is_the_stamp_in_the_name_not_the_file_time(tmp_path: Path) -> None:
    name = backup(tmp_path, NOON - timedelta(hours=40))
    os.utime(tmp_path / "backups" / name, (NOON.timestamp(), NOON.timestamp()))  # moved or restored today
    assert [f.kind for f in backup_findings(tmp_path)] == ["backup_stale"]


@pytest.mark.parametrize("store", ["ledgers", "runs", "production"])
def test_an_unpacked_copy_is_a_finding_once_the_run_must_be_over(tmp_path: Path, store: str) -> None:
    backup(tmp_path, NOON - timedelta(hours=9))
    name = backup(tmp_path, NOON - timedelta(hours=1), store=store, suffix=".db")
    assert backup_findings(tmp_path) == []  # a normal night holds it for a few minutes
    found = backup_findings(tmp_path, NOON + timedelta(hours=1, minutes=1))
    assert [f.kind for f in found] == ["backup_left_unpacked"] and name in found[0].detail


def test_unpacked_copies_share_one_daily_alarm_even_when_another_appears(tmp_path: Path, no_gaps) -> None:
    healthy(tmp_path)
    mark_summary_done(tmp_path)
    names = [
        backup(tmp_path, NOON - timedelta(hours=9), store=store, suffix=".db") for store in ("ledgers", "runs")
    ]
    found = backup_findings(tmp_path)
    assert len(found) == 1
    first = found[0]
    assert first.kind == "backup_left_unpacked"
    assert all(name in first.detail for name in names)
    check(tmp_path)

    later = NOON + timedelta(minutes=5)
    new = backup(tmp_path, NOON - timedelta(hours=8), store="production", suffix=".db")
    [updated] = backup_findings(tmp_path, later)
    assert new in updated.detail and updated.key == first.key
    check(tmp_path, later)
    assert [a["alarm"] for a in alarms(tmp_path)] == ["host_health_backup_left_unpacked"]


@pytest.mark.parametrize("run_failures", [3, 4, 5])
def test_backup_alarms_use_only_spare_slots_and_are_retried(tmp_path: Path, no_gaps, monkeypatch, run_failures):
    runs = healthy(tmp_path)
    for index in range(run_failures):
        runs.killed("daily", NOON - timedelta(minutes=50 - 5 * index), 60.0)
        runs.add("daily", NOON - timedelta(minutes=48 - 5 * index), minutes=1)
    mark_summary_done(tmp_path)
    (tmp_path / "runs.db-wal").write_bytes(b"\0" * 1024)
    monkeypatch.setattr(hw, "WAL_WARN_MB", 0.0001)
    old = backup(tmp_path, NOON - timedelta(hours=9), suffix=".db")
    (tmp_path / "backups" / (old + ".xz")).unlink()

    findings = report(tmp_path).actionable()
    regular = [f for f in findings if not f.kind.startswith("backup_")]
    backups = [f for f in findings if f.kind.startswith("backup_")]
    assert [f.kind for f in regular] == ["run_failed"] * run_failures + ["wal_large"]
    assert [f.kind for f in backups] == ["backup_left_unpacked", "backup_stale"]
    cap = hw.MAX_ALARMS_PER_CHECK
    expected = [f.alarm(NOON) for f in (regular + backups)[:cap]]

    check(tmp_path)
    first = alarms(tmp_path)
    assert list(map(widget_identity, first[:cap])) == list(map(widget_identity, expected))
    assert [a["alarm"] for a in first[cap:]] == (["host_health_burst"] if len(regular) > cap else [])
    status = json.loads(tmp_path.joinpath(*hw.STATUS_FILE).read_text(encoding="utf-8"))
    deferred = backups[max(0, cap - len(regular)):]
    assert {f.key for f in deferred}.isdisjoint(status["paged"])

    check(tmp_path, NOON + timedelta(minutes=5))
    later = alarms(tmp_path)[len(first):]
    assert [a["alarm"] for a in later] == [f.alarm_name for f in deferred]


def test_backup_alarms_reach_the_history_the_widget_reads_once_a_day(tmp_path: Path, no_gaps) -> None:
    healthy(tmp_path)
    mark_summary_done(tmp_path)
    left = backup(tmp_path, NOON - timedelta(hours=9), suffix=".db")
    # The night's check failed, so nothing was packed.
    (tmp_path / "backups" / left.replace(".db", ".db.xz")).unlink()
    for step in range(3):
        check(tmp_path, NOON + timedelta(minutes=5 * step))
    sent = [a for a in alarms(tmp_path) if a["alarm"].startswith("host_health_backup_")]
    assert sorted(a["alarm"] for a in sent) == [
        "host_health_backup_left_unpacked",
        "host_health_backup_stale",
    ]


def test_a_backup_alarm_keeps_its_identity_while_the_problem_lasts(tmp_path: Path) -> None:
    backup(tmp_path, NOON - timedelta(hours=40))
    backup(tmp_path, NOON - timedelta(hours=9), suffix=".db")
    first, later = backup_findings(tmp_path), backup_findings(tmp_path, NOON + timedelta(hours=3))
    assert len(first) == 2
    assert [(f.key, f.detail) for f in first] == [(f.key, f.detail) for f in later]


# --------------------------------------------------------------------------------- the chores-worker hook
def test_the_hook_appends_through_the_buyers_writer_and_reports_ok(tmp_path: Path, monkeypatch) -> None:
    healthy(tmp_path).killed("daily", datetime.now(UTC) - timedelta(minutes=20), 600.0)
    mark_summary_done(tmp_path, datetime.now(UTC))
    result = chores._health_check(SimpleNamespace(runtime_root=tmp_path))
    assert result["status"] == "ok" and result["new_alarms"] >= 1
    assert alarms(tmp_path)[0]["alarm"].startswith("host_health_")


def test_the_hook_never_raises_and_returns_the_error_text(tmp_path: Path, monkeypatch, caplog) -> None:
    def boom(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(hw, "run_check", boom)
    with caplog.at_level("WARNING"):
        result = chores._health_check(SimpleNamespace(runtime_root=tmp_path))
    assert result["status"] == "error" and "RuntimeError: boom" in result["error"]
    assert "health watch hook failed" in caplog.text
    assert chores._health_check(SimpleNamespace())["status"] == "error"  # no runtime_root at all


def test_a_failing_health_check_never_blocks_the_settle_or_the_capture(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    order: list[str] = []

    def boom(*_a, **_k):
        order.append("health")
        raise RuntimeError("boom")

    monkeypatch.setattr(auto_executor, "DATA", tmp_path)
    monkeypatch.setattr(auto_executor, "load_auto_buyer_state", dict)
    monkeypatch.setattr(auto_executor, "live_book_settle_wanted", lambda _state: True)
    monkeypatch.setattr(
        auto_executor,
        "_settle_live_book_under_lock",
        lambda: order.append("settle") or {"status": "settled_live_book_only"},
    )
    monkeypatch.setattr(
        chores, "_pretip_close_capture", lambda *_a: order.append("capture") or {"status": "idle"}
    )
    monkeypatch.setattr(chores, "enable_background_priority", lambda: True)
    monkeypatch.setattr(chores, "_not_bought_check", lambda _paths: {"status": "ok", "consecutive_errors": 0})
    monkeypatch.setattr(chores.RuntimePaths, "resolve", lambda **_k: SimpleNamespace(runtime_root=tmp_path))
    monkeypatch.setattr(hw, "run_check", boom)
    assert chores.main() == 0
    assert order == ["health", "settle", "capture"]  # after the not-bought check, before the long work
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert printed["status"] == "ok" and printed["health_watch"]["status"] == "error"


# ----------------------------------------------------------------------- the real widget's alarm reader
WIDGET = Path.home() / "Documents" / "Rainmeter" / "Skins" / "BestPickAudit" / "@Resources" / "BestPicks.py"


def load_widget():
    """The operator's Rainmeter script (outside the repo), imported without writing bytecode beside it."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("best_picks_widget", WIDGET)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


@pytest.mark.skipif(not WIDGET.is_file(), reason="the Rainmeter widget is not installed on this machine")
def test_the_widget_pages_a_health_alarm_once_per_incident_per_day(tmp_path: Path) -> None:
    widget = load_widget()
    healthy(tmp_path).killed("daily", NOON - timedelta(minutes=30), 600.0)
    mark_summary_done(tmp_path)
    check(tmp_path)
    tmp_path.joinpath(*hw.STATUS_FILE).unlink()  # the status file is lost: the same alarm is written again
    mark_summary_done(tmp_path)
    check(tmp_path, NOON + timedelta(minutes=10))
    rows = history(tmp_path)
    assert len(rows) == 2
    day = "2026-12-04"
    first = widget._alarm_items(rows[0], day)
    second = widget._alarm_items(rows[1], day)
    assert first and [i for i, _ in first] == [i for i, _ in second]  # one widget key per incident per ET day
    assert "host_health_run_failed" in first[0][1]
    events = widget.alarm_events({}, {}, rows)
    assert events and all(kind == "buyer_alarm" for _, kind, _, _ in events)
    assert len({key for key, *_ in events}) == 1  # both rows collapse to one key, so Telegram sends once


# ------------------------------------------------------------------------- a slow or locked runs.db
def _assert_only_runs_failed(rep: hw.HealthReport) -> None:
    assert len(rep.errors) == 1 and rep.errors[0].startswith("runs: "), rep.errors
    assert not rep.runs_db_readable and rep.workers == {}
    assert rep.disk and rep.live_cash


def test_a_slow_runs_read_does_not_use_up_the_other_sections(tmp_path: Path, monkeypatch) -> None:
    healthy(tmp_path)

    def slow(*_args, **_kwargs):
        time.sleep(0.3)
        raise TimeoutError("runs.db read exceeded the time budget")

    monkeypatch.setattr(hw, "read_runs", slow)
    _assert_only_runs_failed(report(tmp_path, budget_seconds=0.2))


def test_a_long_runs_query_is_interrupted_at_the_deadline(tmp_path: Path) -> None:
    conn = sqlite3.connect(tmp_path / "runs.db")
    # every column depends on i, so SQLite cannot rule rows out without walking the whole recursion
    columns = ", ".join(
        f"CASE WHEN i < 0 THEN 'x' END AS {name.strip()}" for name in hw._RUN_COLUMNS.split(",")
    )
    conn.execute(
        f"CREATE VIEW runs AS WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n "
        f"WHERE i < 30000000) SELECT {columns} FROM n"
    )
    conn.close()
    began = time.monotonic()
    with pytest.raises(TimeoutError, match="time budget"):
        hw.read_runs(tmp_path / "runs.db", ["daily"], NOON, time.monotonic() + 0.2)
    assert time.monotonic() - began < 5


def test_a_locked_runs_db_waits_no_longer_than_its_budget(tmp_path: Path) -> None:
    healthy(tmp_path)
    writer = sqlite3.connect(tmp_path / "runs.db", isolation_level=None)
    writer.execute("BEGIN EXCLUSIVE")  # rollback journal here, so readers are locked out
    try:
        rep = report(tmp_path, budget_seconds=0.3)
    finally:
        writer.close()
    _assert_only_runs_failed(rep)
    assert rep.elapsed_seconds < hw.DB_TIMEOUT_SECONDS


def test_a_summary_read_that_fails_drops_only_the_summary(tmp_path: Path, monkeypatch) -> None:
    runs = healthy(tmp_path)
    runs.killed("daily", NOON - timedelta(minutes=30), 3600.0)
    real = hw.read_runs
    calls: list[int] = []

    def second_call_locked(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise sqlite3.OperationalError("database is locked")
        return real(*args, **kwargs)

    monkeypatch.setattr(hw, "read_runs", second_call_locked)
    first = check(tmp_path)
    assert first["status"] == "ok" and not first["summary_sent"] and len(calls) == 2
    assert first["new_alarms"] == 1 and history(tmp_path)
    status = json.loads(tmp_path.joinpath(*hw.STATUS_FILE).read_text(encoding="utf-8"))
    assert status["last_report_errors"] == ["summary: OperationalError: database is locked"]
    assert status["consecutive_errors"] == 0 and "summary_date" not in status
    assert check(tmp_path, NOON + timedelta(minutes=5))["summary_sent"]
