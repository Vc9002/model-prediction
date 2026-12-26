"""Read-only host and scheduler health check with once-per-incident alarm rows.

Why this exists: in 14 days (to 2026-12-06) six daily runs were killed at the 60 minute limit and 17 NBA
pre-tip and 19 NCAAF pre-kickoff captures failed, and nothing told anyone. ``system_health`` has no scheduled
caller and the Telegram widget only watches the four buyer workers. This module looks at everything else:
``runs.db`` (opened ``mode=ro``, bounded), free disk space, the live buyer's last cash reading, the sizes of
a few WAL files (``os.stat`` only), and the file names of the nightly database copies. It never opens ``ledgers.db``, never writes a database, never touches the
buy path, and never raises out of ``run_check``.

Two layers:

* ``build_report`` is pure: same inputs, same report. The CLI (``python -m model_prediction.health_watch``)
  prints it and writes nothing.
* ``run_check`` is the only writer. It turns the not-yet-paged findings into ONE appended cycle-history row
  (``pass: "cohort_live_alarms"``, the pass the cycle clock already ignores, see ``buyer_reporting``) and
  keeps a small status file so a condition is paged once. The Rainmeter widget (``BestPicks.py``
  ``alarm_events``) pages every alarm in a history row generically and de-duplicates it on every key except
  ``at_utc``, per ET day, so each alarm's ``detail`` is built only from values that stay the same while the
  incident lasts (worker, run id, thresholds, ET date), never counts, durations or free-space figures. Those
  live in ``Finding.extra`` and the CLI.

Definitions are the ones already in use: a lock skip (status ``skipped`` or exit 75) is never a failure
(``run_supervisor._LOCK_BUSY_EXIT``, widget ``_run_failed``); worker time limits are
``run_supervisor.DEFAULT_WORKER_TIMEOUTS``; the daily cadence is ``scripts/register_windows_tasks.ps1``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

_logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")

# ---------------------------------------------------------------------------------------------- thresholds
LOOKBACK_HOURS = 24.0  # run history window for failures, stalls and the report counters
SEED_QUIET_HOURS = 1.0  # first run: older incidents are recorded as paged without a page (no flood)
PAGED_KEEP_DAYS = 3  # paged keys older than this are pruned from the status file
HISTORY_PASS = "cohort_live_alarms"  # the pass the widget's cycle clock ignores (not a buying cycle)
ALARM_PREFIX = "host_health_"
MAX_ALARMS_PER_CHECK = 5  # more new findings than this collapse into one burst alarm
CHECK_ERRORS_PAGE_AT = 6  # consecutive failed checks (30 min at the 5 minute cadence) before it pages
TIME_BUDGET_SECONDS = 5.0  # per read of runs.db; the other sections have no deadline
DB_TIMEOUT_SECONDS = 2.0  # sqlite busy timeout for the read-only runs.db open

# Heartbeat is written every 15 s by the supervisor; ten minutes silent means the supervisor is gone or the
# host was frozen (a frozen host recovers, and the row then un-stalls without a second page).
HEARTBEAT_STALE_SECONDS = 600.0
PID_DEAD_GRACE_SECONDS = 90.0  # a row this young may simply not have its child visible yet
PID_DEAD_QUIET_SECONDS = 60.0  # heartbeat silence required before a dead pid means a dead supervisor
OVER_LIMIT_GRACE_SECONDS = 120.0  # over the worker's time limit plus this = the supervisor failed to kill it

# Workers whose single failed or killed run is already a finding. The rest run every 2 to 10 minutes; one
# failure among hundreds is routine noise (the 2026-11-27..12-03 failures came in host-stall clusters), so
# they need a streak.
CRITICAL_PATH_WORKERS = frozenset(
    {"daily", "settle", "production", "calibrate", "auto-buyer", "auto-buyer-live"}
)
FAILURE_STREAK_MIN = 3
STALL_WINDOW_MARGIN = timedelta(
    minutes=30
)  # a streak or stalled run this near a host-stall cluster is part of it
# The widget already pages these four on its own (BestPicks.py health_events: failed run, no completed run,
# no buying cycle; worker_events: failure episodes and stalls of live, cancel and chores). Paging them here too
# would send each incident twice, so their findings are kept for the CLI and the morning summary as info.
WIDGET_COVERED_WORKERS = frozenset(
    {"auto-buyer", "auto-buyer-live", "auto-buyer-cancel", "auto-buyer-chores"}
)
NOT_WATCHED_WORKERS = frozenset({"rebuild-shadow"})  # frozen tree, its task is disabled in place

# Workers whose "no completed run" gap is judged here: (cadence minutes, window start ET, window end ET), a
# None window being always on. The four buyer workers are judged by the widget's own worker_events. Cadence and
# window come from scripts/register_windows_tasks.ps1.
GAP_FACTOR = 3.0
GAP_WATCH: dict[str, tuple[float, tuple[int, int] | None, tuple[int, int] | None]] = {
    "nba-pretip-capture": (5.0, (11, 0), (2, 0)),
    "ncaaf-prekickoff-capture": (10.0, (9, 5), (1, 5)),
    "production": (180.0, None, None),
    # Triggers 01:00 and 06:00, so the longest normal gap is about 19 h: 420 minutes puts the finding at 21 h.
    # It must stay under 480, or 3x the cadence never fits inside the 24 h lookback.
    "settle": (420.0, None, None),
}

# Daily: triggers 00:30 then hourly 07:02 to 23:02 ET. The overdue check covers 07:00 to 21:00 only.
DAILY_WORKER = "daily"
DAILY_WINDOW_ET = ((7, 0), (21, 0))
DAILY_OVERDUE_HOURS = 3.0
DAILY_SLOW_MINUTES = 60.0  # a warning while it runs (a healthy daily takes up to ~46 minutes), well before the supervisor's own limit (DEFAULT_WORKER_TIMEOUTS)

# Free space in GB: (warn below, critical below). E: holds the runtime root and is ~95% full.
DISK_RUNTIME_GB = (40.0, 15.0)
DISK_SYSTEM_GB = (20.0, 8.0)
LIVE_CASH_WARN_USD = 25.0
LIVE_CASH_STALE_HOURS = 6.0  # an older reading says nothing about now
WAL_WARN_MB = 256.0  # a WAL this large means checkpoints are not happening
WAL_FILES = (("runs.db-wal",), ("ledgers", "ledgers.db-wal"), ("market_quotes.db-wal",))
# Nightly copies (scripts/backup_runtime_databases.py, 03:00 ET): ``<store>.<UTC stamp>.db``, packed to ``.db.xz``
# once its integrity check passed. A failed check or a failed or killed pack leaves the unpacked copy behind, and
# until this check nothing told anyone. Hand-made copies carry other names and never count as a nightly one.
BACKUP_DIR = "backups"
BACKUP_NAME = re.compile(r"(?P<store>[^.]+)\.(?P<stamp>\d{8}T\d{6}Z)\.db(?P<packed>\.xz)?")
BACKUP_LEDGER_STORE = "ledgers"
BACKUP_STALE_HOURS = 30.0  # one missed night shows by 09:00 ET
BACKUP_RAW_GRACE_HOURS = 2.0  # a normal night holds the unpacked copy for a few minutes

SEVERITIES = ("info", "warn", "critical")
STATUS_FILE = ("logs", "health_watch_status.json")
STATE_FILE = "auto_buyer_state.json"
RUNS_DB = "runs.db"
SUMMARY_FROM_ET = (8, 0)

_SHORT = {
    "daily": "daily",
    "settle": "settle",
    "production": "prod",
    "calibrate": "calib",
    "auto-buyer": "buyer",
    "auto-buyer-live": "live",
    "auto-buyer-cancel": "cancel",
    "auto-buyer-chores": "chores",
    "nba-pretip-capture": "nba-cap",
    "ncaaf-prekickoff-capture": "ncaaf-cap",
}


# ---------------------------------------------------------------------------------------------- data types
@dataclass(frozen=True)
class Finding:
    kind: str  # alarm name without the prefix
    severity: str  # info (shown, never paged), warn, critical
    detail: str  # STABLE for the life of the incident: it is part of the widget's dedup identity
    key: str  # this module's own dedup identity (status file)
    worker: str | None = None
    run_id: str | None = None
    event_utc: str | None = None  # when the incident happened, for the first-run quiet seeding
    extra: dict[str, Any] = field(default_factory=dict)  # volatile numbers: report and CLI only
    # Other keys this incident answers to. A streak that is still growing, or that loses its oldest runs to
    # the lookback edge, keeps being "already paged" because it shares run ids with what was paged before.
    aliases: tuple[str, ...] = ()

    @property
    def alarm_name(self) -> str:
        return ALARM_PREFIX + self.kind

    def alarm(self, at: datetime) -> dict[str, Any]:
        row: dict[str, Any] = {"alarm": self.alarm_name, "severity": self.severity}
        if self.worker:
            row["worker"] = self.worker
        if self.run_id:
            row["run_id"] = self.run_id
        row["detail"] = self.detail
        row["at_utc"] = _stamp(at)
        return row


@dataclass
class HealthReport:
    as_of_utc: str
    lookback_hours: float
    findings: list[Finding] = field(default_factory=list)
    workers: dict[str, dict[str, Any]] = field(default_factory=dict)
    daily: dict[str, Any] = field(default_factory=dict)
    disk: dict[str, Any] = field(default_factory=dict)
    live_cash: dict[str, Any] = field(default_factory=dict)
    wal: dict[str, Any] = field(default_factory=dict)
    backups: dict[str, Any] = field(default_factory=dict)
    stall_windows: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    runs_db_readable: bool = False
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def actionable(self) -> list[Finding]:
        return [f for f in self.findings if f.severity != "info"]


# ---------------------------------------------------------------------------------------------- time helpers
def _stamp(moment: datetime) -> str:
    """The cycle history's own timestamp format (``domain.iso_utc``)."""
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _parse(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _sql_bound(moment: datetime) -> str:
    """Same text shape the supervisor stores (``datetime.isoformat`` with microseconds, +00:00)."""
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


def _et_day_bounds(day: date) -> tuple[datetime, datetime]:
    start = datetime.combine(day, dt_time.min, tzinfo=ET)
    return start.astimezone(UTC), datetime.combine(
        day + timedelta(days=1), dt_time.min, tzinfo=ET
    ).astimezone(UTC)


def _at(day: date, clock: tuple[int, int]) -> datetime:
    return datetime.combine(day, dt_time(clock[0], clock[1]), tzinfo=ET)


def _window_start(now_et: datetime, start: tuple[int, int], end: tuple[int, int]) -> datetime | None:
    """Start of the window ``now_et`` is inside (a window may cross midnight), or None when outside."""
    for day in (now_et.date(), now_et.date() - timedelta(days=1)):
        begin = _at(day, start)
        finish = _at(day if end > start else day + timedelta(days=1), end)
        if begin <= now_et < finish:
            return begin
    return None


# ---------------------------------------------------------------------------------------------- run rows
_RUN_COLUMNS = (
    "run_id, worker, status, started_at_utc, finished_at_utc, heartbeat_at_utc, pid, exit_code, note"
)


def _open_ro(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=DB_TIMEOUT_SECONDS)
    conn.execute("PRAGMA query_only=ON")
    conn.row_factory = sqlite3.Row
    return conn


def _as_of(row: dict[str, Any], until: datetime) -> dict[str, Any]:
    """A run that finished after ``until`` was still in flight at ``until``: show it that way, so judging a
    past moment (``--as-of``, replays) never uses the outcome of a run that had not ended yet."""
    finished = _parse(row["finished_at_utc"])
    if finished is None or finished <= until:
        return row
    return {
        **row,
        "status": "started",
        "finished_at_utc": None,
        "exit_code": None,
        "note": None,
        "heartbeat_at_utc": _sql_bound(until),
    }


def read_runs(
    db_path: Path,
    workers: list[str],
    since: datetime,
    deadline: float | None = None,
    until: datetime | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Runs started at or after ``since``, per worker, oldest first, through the (worker, started) index.
    Rows still ``started`` from before ``since`` are added: a run that never closed is the stalled one.
    ``deadline`` (a ``time.monotonic`` value) limits the read: past it no further query starts and a running
    one is interrupted between SQLite steps (``TimeoutError``). It is not exact: the busy wait is set once,
    from the time left at the start, so a later lock wait can overrun by up to that much, and stalled disk
    I/O cannot be interrupted. ``until`` reads the table as it stood then:
    later runs are left out and runs still open then are shown open."""
    out: dict[str, list[dict[str, Any]]] = {}
    conn = _open_ro(db_path)
    try:
        if deadline is not None:
            left = max(0.0, min(DB_TIMEOUT_SECONDS, deadline - time.monotonic()))
            conn.execute(f"PRAGMA busy_timeout={int(left * 1000)}")
            conn.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
        for worker in workers:
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("runs.db read exceeded the time budget")
            cur = conn.execute(
                f"SELECT {_RUN_COLUMNS} FROM runs WHERE worker = ? AND started_at_utc >= ? "
                "AND started_at_utc <= ? ORDER BY started_at_utc",
                (worker, _sql_bound(since), _sql_bound(until or datetime.max.replace(tzinfo=UTC))),
            )
            rows = [dict(r) for r in cur.fetchall()]
            if until is not None:
                rows = [_as_of(r, until) for r in rows]
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("runs.db read exceeded the time budget")
            old = conn.execute(
                f"SELECT {_RUN_COLUMNS} FROM runs WHERE worker = ? AND status = 'started' "
                "AND started_at_utc >= ? AND started_at_utc < ?",
                (worker, _sql_bound(since - timedelta(days=7)), _sql_bound(since)),
            ).fetchall()
            out[worker] = [dict(r) for r in old] + rows
    except sqlite3.OperationalError as exc:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("runs.db read exceeded the time budget") from exc
        raise
    finally:
        conn.close()
    return out


def _is_killed(row: dict[str, Any]) -> bool:
    note = str(row.get("note") or "")
    return "exceeded timeout" in note or "did not complete" in note


def is_failed(row: dict[str, Any]) -> bool:
    """Failed or killed. A lock skip (status ``skipped`` or exit 75) is neither success nor failure, and an
    in-flight ``started`` row is judged by the stall rules instead."""
    if row["status"] in ("skipped", "started", "running"):
        return False
    if row["exit_code"] == 75 and not _is_killed(row):
        return False
    return row["status"] == "failed" or row["exit_code"] not in (None, 0, 75)


def is_ok(row: dict[str, Any]) -> bool:
    return bool(row["status"] == "completed" and row["exit_code"] in (0, None) and row["finished_at_utc"])


def pid_alive(pid: int | None) -> bool | None:
    """Whether a process exists; None when that cannot be told. Never signals the process: on Windows
    ``os.kill`` terminates it, so this asks the OS for the exit code instead."""
    if not pid or pid <= 0:
        return None
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.restype = wintypes.HANDLE
            handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                error = ctypes.get_last_error()
                return True if error == 5 else (False if error == 87 else None)  # denied / invalid pid
            try:
                code = wintypes.DWORD()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return None
                return code.value == 259  # STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:  # noqa: BLE001 -- an unreadable pid is "unknown", never a finding by itself
        return None


def _time_limit_seconds(worker: str) -> float:
    from .run_supervisor import DEFAULT_WORKER_TIMEOUTS

    # the supervisor's own fallback for a worker with no entry is 3600 s (``run_worker``)
    return float(DEFAULT_WORKER_TIMEOUTS.get(worker, 3600.0))


def watched_workers() -> list[str]:
    from .run_supervisor import WORKERS

    return [w for w in WORKERS if w not in NOT_WATCHED_WORKERS]


# ---------------------------------------------------------------------------------------------- rules
def _failure_findings(worker: str, rows: list[dict[str, Any]]) -> list[Finding]:
    """Failed or killed runs. Critical-path workers report each failed run on its own (``run_failed``,
    identified by that run). Every run of consecutive failures (skips and in-flight rows do not break it) of
    ``FAILURE_STREAK_MIN`` or more is also a ``failure_streak``, identified by its FIRST run so the identity
    stays put while the streak grows; the high-cadence workers report only that."""
    critical_path = worker in CRITICAL_PATH_WORKERS
    findings: list[Finding] = []
    streak: list[dict[str, Any]] = []

    def close() -> None:
        if critical_path:
            for run in streak:
                outcome = "killed" if _is_killed(run) else "failed"
                limit = " at its time limit" if "exceeded timeout" in str(run.get("note")) else ""
                findings.append(
                    Finding(
                        kind="run_failed",
                        severity="critical",
                        detail=f"{worker} run {run['run_id']} {outcome}{limit}",
                        key=f"run_failed|{worker}|{run['run_id']}",
                        worker=worker,
                        run_id=run["run_id"],
                        event_utc=run.get("finished_at_utc") or run["started_at_utc"],
                        extra={"exit_code": run["exit_code"], "note": run.get("note")},
                    )
                )
        if len(streak) >= FAILURE_STREAK_MIN:
            first, last = streak[0], streak[-1]
            findings.append(
                Finding(
                    kind="failure_streak",
                    severity="critical" if critical_path else "warn",
                    detail=(
                        f"{worker}: {FAILURE_STREAK_MIN} or more consecutive failed runs, "
                        f"the first is {first['run_id']}"
                    ),
                    key=f"failure_streak|{worker}|{first['run_id']}",
                    worker=worker,
                    run_id=first["run_id"],
                    event_utc=last.get("finished_at_utc") or last["started_at_utc"],
                    extra={
                        "failed_runs": len(streak),
                        "killed_runs": sum(_is_killed(r) for r in streak),
                        "exit_codes": sorted({str(r["exit_code"]) for r in streak}),
                        "last_run_id": last["run_id"],
                    },
                    aliases=tuple(f"failure_streak|{worker}|{r['run_id']}" for r in streak[1:]),
                )
            )

    for row in rows:
        if row["status"] in ("skipped", "started", "running"):
            continue
        if is_failed(row):
            streak.append(row)
        else:
            close()
            streak = []
    close()
    return findings


def _stalled_findings(
    worker: str, rows: list[dict[str, Any]], now: datetime, alive: Callable[[int | None], bool | None]
) -> list[Finding]:
    limit = _time_limit_seconds(worker)
    findings = []
    for row in rows:
        if row["status"] != "started":
            continue
        started = _parse(row["started_at_utc"])
        if started is None:
            continue
        age = (now - started).total_seconds()
        beat = _parse(row.get("heartbeat_at_utc")) or started
        reasons = []
        if (now - beat).total_seconds() > HEARTBEAT_STALE_SECONDS:
            reasons.append("heartbeat stale")
        # A child that has just exited still has its started row until the supervisor writes the outcome, so a
        # dead pid counts only once the heartbeat (every 15 s while the supervisor lives) has also gone quiet.
        quiet = (now - beat).total_seconds() > PID_DEAD_QUIET_SECONDS
        if age > PID_DEAD_GRACE_SECONDS and quiet and alive(row.get("pid")) is False:
            reasons.append("process gone")
        if age > limit + OVER_LIMIT_GRACE_SECONDS:
            reasons.append("past its time limit")
        if reasons:
            findings.append(
                Finding(
                    kind="run_stalled",
                    severity="critical" if worker in CRITICAL_PATH_WORKERS else "warn",
                    detail=(
                        f"{worker} run {row['run_id']} is stalled "
                        "(heartbeat lost, process gone or past its time limit)"
                    ),
                    key=f"run_stalled|{worker}|{row['run_id']}",
                    worker=worker,
                    run_id=row["run_id"],
                    event_utc=row["started_at_utc"],
                    extra={"reasons": reasons, "age_minutes": round(age / 60.0, 1)},
                )
            )
    return findings


def _gap_finding(worker: str, rows: list[dict[str, Any]], now: datetime) -> Finding | None:
    cadence, start, end = GAP_WATCH[worker]
    now_et = now.astimezone(ET)
    begin = now_et - timedelta(days=1)  # always on: judged from the start of the lookback
    if start is not None and end is not None:
        window_begin = _window_start(now_et, start, end)
        if window_begin is None:
            return None
        begin = window_begin
    done = [r for r in rows if is_ok(r)]
    last_done = max(done, key=lambda r: str(r["finished_at_utc"]), default=None)
    last_end = _parse(last_done["finished_at_utc"]) if last_done else None
    reference = max(x for x in (last_end, begin.astimezone(UTC)) if x is not None)
    gap_minutes = (now - reference).total_seconds() / 60.0
    if gap_minutes <= cadence * GAP_FACTOR:
        return None
    last_id = last_done["run_id"] if last_done else "none"
    return Finding(
        kind="capture_gap",
        severity="warn",
        detail=(
            f"{worker}: no completed run for more than {GAP_FACTOR:g}x its {cadence:g} minute cadence "
            "inside its active window"
        ),
        key=f"capture_gap|{worker}|{last_id}",
        worker=worker,
        run_id=None if last_id == "none" else last_id,
        event_utc=_stamp(reference),
        extra={
            "gap_minutes": round(gap_minutes, 1),
            "last_completed_utc": last_done and last_done["finished_at_utc"],
        },
    )


def _daily_findings(rows: list[dict[str, Any]], now: datetime) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    ok = [r for r in rows if is_ok(r)]
    durations = []
    for row in ok:
        start, end = _parse(row["started_at_utc"]), _parse(row["finished_at_utc"])
        if start and end:
            durations.append((row, (end - start).total_seconds() / 60.0))
    stats: dict[str, Any] = {
        "completed": len(ok),
        "mean_minutes": round(sum(d for _, d in durations) / len(durations), 1) if durations else None,
        "max_minutes": round(max((d for _, d in durations), default=0.0), 1) or None,
    }
    now_et = now.astimezone(ET)
    last_ok = max(ok, key=lambda r: str(r["finished_at_utc"]), default=None)
    last_end = _parse(last_ok["finished_at_utc"]) if last_ok else None
    stats["last_completed_utc"] = last_ok["finished_at_utc"] if last_ok else None
    window_begin = _window_start(now_et, *DAILY_WINDOW_ET)
    if window_begin is not None:
        reference = max(x for x in (last_end, window_begin.astimezone(UTC)) if x is not None)
        gap_hours = (now - reference).total_seconds() / 3600.0
        if gap_hours > DAILY_OVERDUE_HOURS:
            findings.append(
                Finding(
                    kind="daily_overdue",
                    severity="critical",
                    detail=(
                        f"no successful daily run in the last {DAILY_OVERDUE_HOURS:g} hours "
                        f"during 07:00-21:00 ET ({now_et.date().isoformat()})"
                    ),
                    key=f"daily_overdue|{now_et.date().isoformat()}|{last_ok['run_id'] if last_ok else 'none'}",
                    worker=DAILY_WORKER,
                    event_utc=_stamp(reference),
                    extra={"gap_hours": round(gap_hours, 2)},
                )
            )
    for row in rows:
        started = _parse(row["started_at_utc"])
        if started is None:
            continue
        if row["status"] == "started":
            minutes = (now - started).total_seconds() / 60.0
        elif is_ok(row) and (end := _parse(row["finished_at_utc"])) is not None:
            if (now - end) > timedelta(hours=DAILY_OVERDUE_HOURS):
                continue  # an old slow run is history, in the report counters only
            minutes = (end - started).total_seconds() / 60.0
        else:
            continue
        if minutes > DAILY_SLOW_MINUTES:
            findings.append(
                Finding(
                    kind="daily_slow",
                    severity="warn" if row["status"] == "started" else "info",
                    detail=f"daily run {row['run_id']} took more than {DAILY_SLOW_MINUTES:g} minutes",
                    key=f"daily_slow|{row['run_id']}",
                    worker=DAILY_WORKER,
                    run_id=row["run_id"],
                    event_utc=row["finished_at_utc"] or row["started_at_utc"],
                    extra={"minutes": round(minutes, 1), "still_running": row["status"] == "started"},
                )
            )
    return findings, stats


def _disk_findings(
    runtime_root: Path, now: datetime, usage: Callable[[str], Any], system_drive: str
) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    report: dict[str, Any] = {}
    # label -> (path to ask the OS about, thresholds). The runtime root's own volume is judged first; the
    # system drive only when it is a different volume.
    runtime_label = (Path(runtime_root).drive or str(runtime_root)).upper()
    targets = {runtime_label: (str(runtime_root), DISK_RUNTIME_GB)}
    targets.setdefault(system_drive.upper(), (system_drive + "\\", DISK_SYSTEM_GB))
    today = now.astimezone(ET).date().isoformat()
    for drive, (probe, (warn_gb, crit_gb)) in targets.items():
        try:
            free_gb = usage(probe).free / 1e9
        except OSError as exc:
            report[drive] = {"error": f"{type(exc).__name__}: {exc}"[:120]}
            continue
        report[drive] = {"free_gb": round(free_gb, 1), "warn_below_gb": warn_gb, "critical_below_gb": crit_gb}
        level = "critical" if free_gb < crit_gb else "warn" if free_gb < warn_gb else None
        if level:
            limit = crit_gb if level == "critical" else warn_gb
            findings.append(
                Finding(
                    kind="disk_low",
                    severity=level,
                    detail=f"{drive} free space is below the {level} threshold of {limit:g} GB",
                    key=f"disk_low|{drive}|{level}|{today}",
                    event_utc=_stamp(now),
                    extra={"free_gb": round(free_gb, 1)},
                )
            )
    return findings, report


def _read_state(runtime_root: Path) -> dict[str, Any] | None:
    path = Path(runtime_root) / STATE_FILE
    for _ in range(2):  # the buyer rewrites it often; one retry covers a read mid-replace
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            return state if isinstance(state, dict) else None
        except (OSError, ValueError):
            time.sleep(0.05)
    return None


def live_cash_reading(state: dict[str, Any]) -> dict[str, Any] | None:
    """The newest ``live_cash_check`` with a finite buying power in either saved run summary."""
    best: dict[str, Any] | None = None
    for key in ("last_live_run", "last_run"):
        run = state.get(key)
        check = run.get("live_cash_check") if isinstance(run, dict) else None
        if not isinstance(check, dict) or check.get("status") != "ok":
            continue
        cash = check.get("available_cash_usd")
        if isinstance(cash, bool) or not isinstance(cash, (int, float)) or not math.isfinite(cash):
            continue
        if best is None or str(check.get("observed_at_utc") or "") > str(best.get("observed_at_utc") or ""):
            best = check
    return best


def _live_on(state: dict[str, Any]) -> bool:
    """The buyer's own switch reading (``auto_buyer_ledger.live_switch_on``): strict true for both flags."""
    if state.get("enabled") is not True:
        return False
    return state["live_enabled"] is True if "live_enabled" in state else True


def _cash_findings(runtime_root: Path, now: datetime) -> tuple[list[Finding], dict[str, Any]]:
    state = _read_state(runtime_root)
    if state is None:
        return [], {"status": "state file unreadable"}
    if not _live_on(state):
        return [], {"status": "live buying is off"}
    reading = live_cash_reading(state)
    if reading is None:
        return [], {"status": "no cash reading saved"}
    observed = _parse(reading.get("observed_at_utc"))
    cash = float(reading["available_cash_usd"])
    info: dict[str, Any] = {
        "status": "ok",
        "available_cash_usd": round(cash, 2),
        "observed_at_utc": reading.get("observed_at_utc"),
        "warn_below_usd": LIVE_CASH_WARN_USD,
    }
    if observed is None or (now - observed) > timedelta(hours=LIVE_CASH_STALE_HOURS):
        info["status"] = "reading too old to judge"
        return [], info
    if cash >= LIVE_CASH_WARN_USD:
        return [], info
    return [
        Finding(
            kind="live_cash_low",
            severity="warn",
            detail=f"live buyer cash is below ${LIVE_CASH_WARN_USD:g} (last saved cash check)",
            key=f"live_cash_low|{now.astimezone(ET).date().isoformat()}",
            event_utc=reading.get("observed_at_utc"),
            extra={"available_cash_usd": round(cash, 2)},
        )
    ], info


def _wal_findings(runtime_root: Path, now: datetime) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    sizes: dict[str, Any] = {}
    today = now.astimezone(ET).date().isoformat()
    for parts in WAL_FILES:
        path = Path(runtime_root).joinpath(*parts)
        try:
            megabytes = path.stat().st_size / 1e6  # stat only: the database itself is never opened here
        except OSError:
            continue
        sizes["/".join(parts)] = round(megabytes, 1)
        if megabytes > WAL_WARN_MB:
            findings.append(
                Finding(
                    kind="wal_large",
                    severity="warn",
                    detail=f"{'/'.join(parts)} is over {WAL_WARN_MB:g} MB (checkpoints are not happening)",
                    key=f"wal_large|{'/'.join(parts)}|{today}",
                    event_utc=_stamp(now),
                    extra={"megabytes": round(megabytes, 1)},
                )
            )
    return findings, sizes


def _backup_findings(runtime_root: Path, now: datetime) -> tuple[list[Finding], dict[str, Any]]:
    """Is there a recent compressed ledger copy, and did a night leave an unpacked copy behind?

    Only regular files count, and no copy is opened. The age is the name's stamp (when the copy was started), because a
    file time changes when a copy is moved or restored. A missing folder is a missing copy, not a skipped check."""
    try:
        with os.scandir(Path(runtime_root) / BACKUP_DIR) as entries:
            names = [entry.name for entry in entries if entry.is_file(follow_symlinks=False)]
    except FileNotFoundError:
        names = []
    today = now.astimezone(ET).date().isoformat()
    newest: tuple[datetime, str] | None = None
    left_behind: list[str] = []
    for name in sorted(names):
        match = BACKUP_NAME.fullmatch(name)
        if match is None:
            continue
        try:
            made = datetime.strptime(match["stamp"], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        except ValueError:
            continue
        if made > now:  # a replay of a past moment, or a wrong clock: says nothing about now
            continue
        if not match["packed"]:
            if now - made > timedelta(hours=BACKUP_RAW_GRACE_HOURS):
                left_behind.append(name)
        elif match["store"] == BACKUP_LEDGER_STORE:
            newest = max(newest or (made, name), (made, name))
    age_hours = round((now - newest[0]).total_seconds() / 3600.0, 1) if newest else None
    info = {
        "newest_ledger_copy": newest[1] if newest else None,
        "age_hours": age_hours,
        "warn_over_hours": BACKUP_STALE_HOURS,
        "left_unpacked": left_behind,
    }
    findings = []
    if newest is None or now - newest[0] > timedelta(hours=BACKUP_STALE_HOURS):
        findings.append(
            Finding(
                kind="backup_stale",
                severity="warn",
                detail=f"no compressed ledger copy from the last {BACKUP_STALE_HOURS:g} hours in {BACKUP_DIR} "
                f"(newest: {newest[1] if newest else 'none'})",
                key=f"backup_stale|{today}",
                event_utc=_stamp(now),
                extra={"age_hours": age_hours},
            )
        )
    if left_behind:
        paths = ", ".join(f"{BACKUP_DIR}/{name}" for name in left_behind)
        if len(left_behind) == 1:
            detail = f"{paths} was never packed: its integrity check or compression failed, or the backup run was killed"
        else:
            detail = f"{paths} were never packed: integrity checks or compression failed, or backup runs were killed"
        findings.append(
            Finding(
                kind="backup_left_unpacked",
                severity="warn",
                detail=detail,
                key=f"backup_left_unpacked|{today}",
                event_utc=_stamp(now),
            )
        )
    return findings, info


def _stall_windows(rows_by_worker: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Clusters of failures across workers within 30 minutes of each other: a host stall, not many faults.
    ``host_stall_findings`` turns each into one page and folds the high-cadence workers' streaks into it."""
    failures = sorted(
        (
            (_parse(r["finished_at_utc"]) or _parse(r["started_at_utc"]), w, r["run_id"])
            for w, rows in rows_by_worker.items()
            for r in rows
            if is_failed(r) and (r["finished_at_utc"] or r["started_at_utc"])
        ),
        key=lambda x: x[0] or datetime.min.replace(tzinfo=UTC),
    )
    windows: list[dict[str, Any]] = []
    cluster: list[tuple[datetime | None, str, str]] = []

    def close() -> None:
        if len(cluster) >= 4 and len({w for _, w, _ in cluster}) >= 3:
            windows.append(
                {
                    "start_utc": _stamp(cluster[0][0]) if cluster[0][0] else None,
                    "end_utc": _stamp(cluster[-1][0]) if cluster[-1][0] else None,
                    "failures": len(cluster),
                    "workers": sorted({w for _, w, _ in cluster}),
                    "run_ids": [run_id for _, _, run_id in cluster],
                }
            )

    for item in failures:
        if cluster and item[0] and cluster[-1][0] and item[0] - cluster[-1][0] > timedelta(minutes=30):
            close()
            cluster = []
        cluster.append(item)
    close()
    return windows


def host_stall_findings(findings: list[Finding], windows: list[dict[str, Any]]) -> list[Finding]:
    """One ``host_stall`` finding per cluster, and the high-cadence workers' streaks and stalled runs that fall
    inside a cluster demoted to info (they are the same event; the cluster pages once). Critical-path workers
    keep their own page: a killed daily run is news even inside a stall. A capture ``capture_gap`` is never
    folded: it is judged from the last completed run, so after the stall it is the one that says the task did
    not come back. The first run id names the cluster and every member is an alias, so a cluster that loses
    its oldest runs to the lookback edge is not re-paged."""
    out: list[Finding] = []
    members: dict[str, str] = {}
    spans: list[tuple[datetime, datetime, str]] = []
    for window in windows:
        ids = window["run_ids"]
        for run_id in ids:
            members[run_id] = ids[0]
        low, high = _parse(window["start_utc"]), _parse(window["end_utc"])
        if low and high:
            spans.append((low - STALL_WINDOW_MARGIN, high + STALL_WINDOW_MARGIN, ids[0]))
        out.append(
            Finding(
                kind="host_stall",
                severity="warn",
                detail=(
                    "host stall: runs of several workers failed within 30 minutes of each other, "
                    f"the first is {ids[0]}"
                ),
                key=f"host_stall|{ids[0]}",
                run_id=ids[0],
                event_utc=window["end_utc"],
                extra={
                    "failures": window["failures"],
                    "workers": window["workers"],
                    "start_utc": window["start_utc"],
                },
                aliases=tuple(f"host_stall|{run_id}" for run_id in ids[1:]),
            )
        )
    for finding in findings:
        cluster = None
        if finding.kind in ("failure_streak", "run_stalled") and finding.worker not in CRITICAL_PATH_WORKERS:
            event = _parse(finding.event_utc)
            cluster = members.get(finding.run_id or "") or next(
                (first for low, high, first in spans if event and low <= event <= high), None
            )
        out.append(
            replace(finding, severity="info", extra={**finding.extra, "folded_into": f"host_stall|{cluster}"})
            if cluster
            else finding
        )
    return out


def _worker_counts(
    rows: list[dict[str, Any]], low: datetime | None = None, high: datetime | None = None
) -> dict[str, int]:
    counts = {"completed": 0, "failed": 0, "killed": 0, "skipped": 0, "started": 0}
    for row in rows:
        started = _parse(row["started_at_utc"])
        if started is None or (low and started < low) or (high and started >= high):
            continue
        if row["status"] == "skipped" or (row["exit_code"] == 75 and not _is_killed(row)):
            counts["skipped"] += 1
        elif row["status"] == "started":
            counts["started"] += 1
        elif is_failed(row):
            counts["killed" if _is_killed(row) else "failed"] += 1
        elif is_ok(row):
            counts["completed"] += 1
    return counts


# ---------------------------------------------------------------------------------------------- the report
def build_report(
    runtime_root: Path | str,
    *,
    now: datetime | None = None,
    lookback_hours: float = LOOKBACK_HOURS,
    disk_usage: Callable[[str], Any] | None = None,
    pid_probe: Callable[[int | None], bool | None] = pid_alive,
    system_drive: str | None = None,
    budget_seconds: float = TIME_BUDGET_SECONDS,
    as_of_replay: bool = False,
    runs_db: Path | str | None = None,
) -> HealthReport:
    """Everything this module looks at, as typed findings plus the figures behind them. Pure and read-only.

    Each section is its own try block: one failing source (a locked runs.db, an unreadable state file) is
    named in ``errors`` and never hides the others. ``budget_seconds`` is the deadline of the runs section alone:
    a slow runs.db must not use up the time of the disk, cash, WAL and backup checks. A budget of zero or less skips them all.
    ``as_of_replay`` judges ``now`` as a past moment (``read_runs(until=...)``): later runs are left out and
    runs that had not finished yet are shown open. Production passes the real clock and leaves it off."""
    started = time.monotonic()
    root = Path(runtime_root)
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    report = HealthReport(as_of_utc=_stamp(moment), lookback_hours=float(lookback_hours))
    drive = system_drive or os.environ.get("SystemDrive") or "C:"

    def section(name: str, work: Callable[[], None]) -> None:
        if budget_seconds <= 0:
            report.errors.append(f"{name}: skipped, time budget of {budget_seconds:g}s used")
            return
        try:
            work()
        except Exception as exc:  # noqa: BLE001 -- a failing source must not hide the others
            report.errors.append(f"{name}: {type(exc).__name__}: {exc}"[:200])

    def runs() -> None:
        workers = watched_workers()
        rows_by_worker = read_runs(
            Path(runs_db) if runs_db else root / RUNS_DB,
            workers,
            moment - timedelta(hours=lookback_hours),
            time.monotonic() + budget_seconds,
            moment if as_of_replay else None,
        )
        for worker, rows in rows_by_worker.items():
            report.workers[worker] = _worker_counts(rows)
            found = _failure_findings(worker, rows) + _stalled_findings(worker, rows, moment, pid_probe)
            if worker in GAP_WATCH:
                gap = _gap_finding(worker, rows, moment)
                if gap:
                    found.append(gap)
            if worker in WIDGET_COVERED_WORKERS:
                found = [
                    replace(f, severity="info", extra={**f.extra, "paged_by": "widget worker/health events"})
                    for f in found
                ]
            report.findings += found
        daily_rows = rows_by_worker.get(DAILY_WORKER, [])
        daily_findings, report.daily = _daily_findings(daily_rows, moment)
        report.findings += daily_findings
        report.stall_windows = _stall_windows(rows_by_worker)
        report.findings = host_stall_findings(report.findings, report.stall_windows)
        report.runs_db_readable = True

    def disk() -> None:
        found, report.disk = _disk_findings(root, moment, disk_usage or shutil.disk_usage, drive)
        report.findings += found

    def cash() -> None:
        found, report.live_cash = _cash_findings(root, moment)
        report.findings += found

    def wal() -> None:
        found, report.wal = _wal_findings(root, moment)
        report.findings += found

    def backups() -> None:
        found, report.backups = _backup_findings(root, moment)
        report.findings += found

    section("runs", runs)
    section("disk", disk)
    section("live_cash", cash)
    section("wal", wal)
    section("backups", backups)
    order = {"critical": 0, "warn": 1, "info": 2}
    report.findings.sort(key=lambda f: (order.get(f.severity, 3), f.kind, f.worker or "", f.run_id or ""))
    report.elapsed_seconds = round(time.monotonic() - started, 3)
    return report


# ---------------------------------------------------------------------------------------------- summary
def morning_summary(
    root: Path, now: datetime, report: HealthReport, runs_db: Path | str | None = None
) -> tuple[str, str] | None:
    """(ET date, text) of yesterday's counters, or None when runs.db cannot be read. Stable for the day
    apart from the disk and cash lines, and it is appended once, so those never reach a dedup comparison."""
    if not report.runs_db_readable:
        return None
    yesterday = now.astimezone(ET).date() - timedelta(days=1)
    low, high = _et_day_bounds(yesterday)
    try:
        rows_by_worker = read_runs(
            Path(runs_db) if runs_db else root / RUNS_DB,
            watched_workers(),
            low,
            time.monotonic() + TIME_BUDGET_SECONDS,
        )
    except (sqlite3.Error, TimeoutError) as exc:
        # the alarms matter more than the summary: drop it (unmarked, so a later check sends it)
        report.errors.append(f"summary: {type(exc).__name__}: {exc}")
        _logger.warning("morning summary skipped: runs.db unreadable", exc_info=True)
        return None
    parts = []
    daily_minutes: list[float] = []
    for worker, rows in rows_by_worker.items():
        counts = _worker_counts(rows, low, high)
        if counts["completed"] or counts["failed"] or counts["killed"]:
            parts.append(
                f"{_SHORT.get(worker, worker)} {counts['completed']}/{counts['failed']}/{counts['killed']}"
            )
        if worker == DAILY_WORKER:
            for row in rows:
                start, end = _parse(row["started_at_utc"]), _parse(row["finished_at_utc"])
                if is_ok(row) and start and end and low <= start < high:
                    daily_minutes.append((end - start).total_seconds() / 60.0)
    lines = [f"{yesterday.isoformat()} ET runs ok/failed/killed: " + (", ".join(parts) or "none recorded")]
    if daily_minutes:
        lines.append(
            f"daily mean {sum(daily_minutes) / len(daily_minutes):.0f} min over {len(daily_minutes)} runs"
        )
    free = [f"{d} {v['free_gb']:g} GB" for d, v in report.disk.items() if "free_gb" in v]
    if free:
        lines.append("free: " + ", ".join(free))
    cash = report.live_cash.get("available_cash_usd")
    lines.append(
        f"live cash ${cash:.2f}"
        if cash is not None
        else f"live cash: {report.live_cash.get('status', 'unknown')}"
    )
    openings = sorted({f"{f.kind}:{f.worker}" if f.worker else f.kind for f in report.actionable()})
    lines.append("open: " + (", ".join(openings) if openings else "none"))
    return yesterday.isoformat(), "\n".join(lines)[:580]


# ---------------------------------------------------------------------------------------------- the writer
def _size(path: Path | str) -> int:
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def _mark_paged(paged: dict[str, str], finding: Finding, moment: datetime) -> None:
    for key in (finding.key, *finding.aliases):
        paged[key] = _stamp(moment)


def _load_status(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_status(path: Path, status: dict[str, Any]) -> None:
    """Atomic: a reader (or the next run) sees the old file or the new one, never half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(status, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(temp, path)


def _check_failing_alarm(status: dict[str, Any], moment: datetime) -> dict[str, Any] | None:
    """The check's page about itself: once an ET day, after ``CHECK_ERRORS_PAGE_AT`` failures in a row.
    Marks ``failing_paged`` on ``status``; the caller writes the file."""
    today = moment.astimezone(ET).date().isoformat()
    if (
        int(status.get("consecutive_errors", 0) or 0) < CHECK_ERRORS_PAGE_AT
        or status.get("failing_paged") == today
    ):
        return None
    status["failing_paged"] = today
    return {
        "alarm": ALARM_PREFIX + "check_failing",
        "severity": "warn",
        "detail": f"the health check itself has failed repeatedly ({today} ET); see logs/health_watch_status.json",
        "at_utc": _stamp(moment),
    }


def _record_error(path: Path, error: str | None, now: datetime) -> int:
    """Consecutive failed checks, in the status file. Never raises."""
    try:
        status = _load_status(path)
        count = 0 if error is None else int(status.get("consecutive_errors", 0) or 0) + 1
        status.update(consecutive_errors=count, last_error=error, last_checked_utc=_stamp(now))
        _write_status(path, status)
        return count
    except Exception:  # noqa: BLE001 -- bookkeeping must never fail the check or the chores
        return -1


def run_check(
    runtime_root: Path | str,
    append_row: Callable[[dict[str, Any], Path], None],
    history_path: Path | str,
    *,
    now: datetime | None = None,
    runs_db: Path | str | None = None,
    **report_kwargs: Any,
) -> dict[str, Any]:
    """Build the report, append one history row for what has not been paged yet, update the status file.

    ``append_row(row, history_path)`` is ``auto_executor._append_auto_buyer_cycle_history``. Alarm rows go
    first and the status file second, so a crash between them repeats an alarm (which the widget de-duplicates
    on its stable identity) instead of losing one. Never raises: a failure comes back as ``status: error``
    and is counted; at ``CHECK_ERRORS_PAGE_AT`` consecutive failures the check pages about itself, once a day."""
    began = time.monotonic()
    root = Path(runtime_root)
    status_path = root.joinpath(*STATUS_FILE)
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    try:
        report = build_report(root, now=moment, runs_db=runs_db, **report_kwargs)
        status = _load_status(status_path)
        first_run = not status.get("initialized")
        paged: dict[str, str] = dict(status.get("paged") or {})
        today = moment.astimezone(ET).date().isoformat()
        quiet_before = moment - timedelta(hours=SEED_QUIET_HOURS)

        new: list[Finding] = []
        new_backups: list[Finding] = []
        for finding in report.actionable():
            if any(k in paged for k in (finding.key, *finding.aliases)):
                # a growing episode learns its new members, so it is still "paged" after its oldest runs leave
                # the lookback window (and its keys are not pruned while it lasts)
                _mark_paged(paged, finding, moment)
                continue
            event = _parse(finding.event_utc)
            if first_run and event is not None and event < quiet_before:
                _mark_paged(paged, finding, moment)  # an old incident at first sight: recorded, not paged
                continue
            if finding.kind.startswith("backup_"):
                new_backups.append(finding)
            else:
                new.append(finding)

        # Backup warnings use spare slots. Leave any deferred warnings pending for the next check.
        to_page = (new + new_backups)[:MAX_ALARMS_PER_CHECK]
        alarms = [f.alarm(moment) for f in to_page]
        for finding in to_page:
            _mark_paged(paged, finding, moment)
        overflow = new[MAX_ALARMS_PER_CHECK:]
        if overflow:
            burst = int(status.get("burst_count_" + today, 0) or 0) + 1
            alarms.append(
                {
                    "alarm": ALARM_PREFIX + "burst",
                    "severity": "warn",
                    "detail": (
                        f"more health findings than one check reports (burst {burst} of {today} ET); "
                        "run python -m model_prediction.health_watch for the list"
                    ),
                    "at_utc": _stamp(moment),
                }
            )
            for finding in overflow:
                _mark_paged(paged, finding, moment)
            status["burst_count_" + today] = burst

        summary_sent = False
        summary = None
        now_et = moment.astimezone(ET)
        if status.get("summary_date") != today and (now_et.hour, now_et.minute) >= SUMMARY_FROM_ET:
            summary = morning_summary(root, moment, report, runs_db)
            if summary is not None:
                # The day is recorded BEFORE the row is appended: the summary text carries live figures (disk,
                # cash), so a repeat would not de-duplicate in the widget, and a status file that cannot be
                # written (a full E:) must not turn into one summary every five minutes. If the pre-write
                # fails the summary is dropped; if the append then fails it is lost for the day.
                try:
                    early = _load_status(status_path)
                    early["summary_date"] = today
                    _write_status(status_path, early)
                    status["summary_date"] = today
                except OSError:
                    summary = None
            if summary is not None:
                alarms.append(
                    {
                        "alarm": ALARM_PREFIX + "morning_summary",
                        "severity": "info",
                        "detail": summary[1],
                        "at_utc": _stamp(moment),
                    }
                )
                summary_sent = True

        failing = _check_failing_alarm(status, moment)
        if failing:
            alarms.append(failing)

        if alarms:
            before = _size(history_path)
            append_row(
                {"executed_at_utc": _stamp(datetime.now(UTC)), "pass": HISTORY_PASS, "alarms": alarms},
                Path(history_path),
            )
            if _size(history_path) <= before:
                # the history writer only logs an OSError; an alarm that was not written must not be marked paged
                raise OSError("cycle history row was not written")
        cutoff = _stamp(moment - timedelta(days=PAGED_KEEP_DAYS))
        # No runs.db read means nothing here could be judged: that is the check failing, not a healthy system.
        check_error = report.errors[0] if report.errors and not report.runs_db_readable else None
        consecutive = int(status.get("consecutive_errors", 0) or 0) + 1 if check_error else 0
        status.update(
            initialized=bool(report.runs_db_readable or status.get("initialized")),
            paged={k: v for k, v in paged.items() if v >= cutoff},
            consecutive_errors=consecutive,
            last_error=check_error,
            last_checked_utc=_stamp(moment),
            last_seconds=round(time.monotonic() - began, 2),
            last_findings=len(report.actionable()),
            last_report_errors=report.errors,
        )
        status = {k: v for k, v in status.items() if not k.startswith("burst_count_") or k.endswith(today)}
        _write_status(status_path, status)
        return {
            "status": "error" if check_error else "ok",
            **({"error": check_error} if check_error else {}),
            "findings": len(report.actionable()),
            "new_alarms": len(alarms) - int(summary_sent),
            "summary_sent": summary_sent,
            "seeded": first_run,
            "report_errors": report.errors,
            "consecutive_errors": consecutive,
            "seconds": round(time.monotonic() - began, 2),
        }
    except Exception as exc:  # a reporting failure must never reach the chores
        error = f"{type(exc).__name__}: {exc}"[:200]
        _logger.warning("health watch failed: %s", error, exc_info=True)
        count = _record_error(status_path, error, moment)
        try:  # a check that cannot even build its report still pages about itself
            status = _load_status(status_path)
            failing = _check_failing_alarm(status, moment)
            if failing:
                before = _size(history_path)
                append_row(
                    {"executed_at_utc": _stamp(moment), "pass": HISTORY_PASS, "alarms": [failing]},
                    Path(history_path),
                )
                if _size(history_path) > before:
                    _write_status(status_path, status)
        except Exception:
            _logger.warning("health watch could not page about its own failure", exc_info=True)
        return {"status": "error", "error": error, "consecutive_errors": count}


# ---------------------------------------------------------------------------------------------- the CLI
def format_report(report: HealthReport) -> str:
    lines = [
        (
            f"Health watch as of {report.as_of_utc}, last {report.lookback_hours:g} h "
            f"({report.elapsed_seconds:.2f}s, runs.db {'read' if report.runs_db_readable else 'NOT READ'})"
        )
    ]
    actionable = report.actionable()
    lines.append(f"Findings: {len(actionable)} actionable, {len(report.findings) - len(actionable)} info")
    for finding in report.findings:
        lines.append(f"  [{finding.severity.upper():<8}] {finding.alarm_name}: {finding.detail}")
        if finding.extra:
            lines.append(f"             {json.dumps(finding.extra, default=str)}")
    lines.append("Runs per worker (completed / failed / killed / skipped / in flight):")
    for worker, counts in report.workers.items():
        lines.append(
            f"  {worker:<26} {counts['completed']:>5} {counts['failed']:>4} {counts['killed']:>4} "
            f"{counts['skipped']:>4} {counts['started']:>3}"
        )
    if report.daily:
        lines.append(f"Daily: {json.dumps(report.daily, default=str)}")
    for drive, figures in report.disk.items():
        lines.append(f"Disk {drive}: {json.dumps(figures)}")
    lines.append(f"Live cash: {json.dumps(report.live_cash, default=str)}")
    if report.wal:
        lines.append(f"WAL files (MB): {json.dumps(report.wal)}")
    if report.backups:
        lines.append(f"Backups: {json.dumps(report.backups)}")
    for window in report.stall_windows:
        lines.append(
            f"Host-stall window {window['start_utc']} to {window['end_utc']}: "
            f"{window['failures']} failures across {', '.join(window['workers'])}"
        )
    for error in report.errors:
        lines.append(f"Report error: {error}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only host and scheduler health report.")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--lookback-hours", type=float, default=LOOKBACK_HOURS)
    parser.add_argument("--as-of", help="evaluate at this UTC time (ISO 8601) instead of now")
    parser.add_argument("--runtime-root", help="default: MODEL_PREDICTION_RUNTIME_ROOT")
    args = parser.parse_args(argv)
    runs_db = None
    root = args.runtime_root
    if not root:
        # the operational contract: one resolution of the runtime root, fail closed when it is not set
        from .runtime_paths import RuntimePaths

        try:
            paths = RuntimePaths.resolve(require_external_runtime=True)
        except RuntimeError as exc:
            print(f"{exc} (or pass --runtime-root)", file=sys.stderr)
            return 2
        root, runs_db = paths.runtime_root, paths.runs_db
    as_of = _parse(args.as_of) if args.as_of else None
    if args.as_of and as_of is None:
        print(f"cannot read --as-of {args.as_of!r}", file=sys.stderr)
        return 2
    report = build_report(
        root,
        now=as_of,
        lookback_hours=args.lookback_hours,
        as_of_replay=as_of is not None,
        runs_db=runs_db,
        pid_probe=(lambda _pid: None) if as_of is not None else pid_alive,  # a past moment has no live pids
    )
    print(json.dumps(report.to_dict(), indent=1, default=str) if args.json else format_report(report))
    return 1 if any(f.severity == "critical" for f in report.findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
