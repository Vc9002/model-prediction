"""Run supervisor: launchd is a trigger, not the application architecture.

Every scheduled job funnels through one entry point. The supervisor gives a
run its identity (unique ``run_id``), holds a per-worker lease, heartbeats
while the worker runs, records success/failure, and exposes the run history
to health monitoring — so "is the job loaded?" matters less than "when was
its most recent successful run and what did it produce?".

Workers are the existing scripts/entrypoints, unchanged; this module only
adds the run-state protocol around them::

    python -m model_prediction.run_supervisor run daily
    python -m model_prediction.run_supervisor run production
    python -m model_prediction.run_supervisor run rebuild-shadow
    python -m model_prediction.run_supervisor status [worker]
    python -m model_prediction.run_supervisor runs [LIMIT]

Run state lives in a small SQLite database (WAL mode), one row per run —
the foundation the truthful-health work (next consolidation phase) reads
instead of file mtimes.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from model_prediction.filelock import lock_exclusive, unlock

from .runtime_paths import RuntimePaths, migrate_legacy_state
from .stealth_runtime import enable_background_priority


def _project_root() -> Path:
    """The repo root, resolved exactly as ``config._project_root`` does.

    Copied rather than imported: ``config`` pulls in yaml, units, pricing and domain (about 40 ms
    of every supervised run's start, and this process starts for every scheduled task fire, about
    2,000 a day).``tests/test_run_supervisor_project_root.py`` pins the two resolvers equal.
    """
    configured = os.getenv("MODEL_PREDICTION_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "config/model.yaml").exists():
        return source_root
    current = Path.cwd().resolve()
    for candidate in (current, *current.parents):
        if (candidate / "config/model.yaml").exists() and (candidate / "src/model_prediction").exists():
            return candidate
    return source_root


PROJECT_ROOT = _project_root()

# Longest ``git rev-parse HEAD`` the supervisor waits for; it runs before every worker starts.
GIT_SHA_TIMEOUT_SECONDS = 5.0

# Interpreter and launcher paths differ per OS: the venv puts python under
# Scripts on Windows and bin/ elsewhere; scheduled daily/rebuild jobs are
# bash scripts on POSIX and PowerShell scripts on Windows.
_VENV_PYTHON = str(
    (PROJECT_ROOT / ".venv/Scripts/python.exe")
    if sys.platform == "win32"
    else (PROJECT_ROOT / ".venv/bin/python")
)


def _launcher(name: str) -> list[str]:
    if sys.platform == "win32":
        return [
            "powershell",
            "-WindowStyle",
            "Hidden",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(PROJECT_ROOT / f"scripts/{name}.ps1"),
        ]
    return ["bash", str(PROJECT_ROOT / f"scripts/{name}.sh")]


# Worker name -> command. The launchd plists call the supervisor with the
# worker name; the command mapping lives HERE, not in three separate plists
# and scripts that each re-decide what "run" means.
WORKERS: dict[str, list[str]] = {
    "daily": _launcher("run_daily"),
    # 01:00 and 06:00 ET: settlement of every open pick, split out of the daily (operator 2026-12-06).
    # Same daily.lock as the daily, so a settle and a forecast never write the ledgers at once.
    "settle": _launcher("run_settle"),
    "production": [
        _VENV_PYTHON,
        "-m",
        "model_prediction.cli_production",
        "predict",
    ],
    "auto-buyer": [
        _VENV_PYTHON,
        "-m",
        "model_prediction.auto_buyer_worker",
    ],
    "rebuild-shadow": _launcher("run_rebuild"),
    "calibrate": [
        _VENV_PYTHON,
        "-m",
        "model_prediction.cli",
        "calibrate",
        "--all",
    ],
    # Every 10 minutes 11:00-02:00 ET: NBA sportsbook odds and Polymarket quotes near tip
    # (NBA v10 plan Phase 0.1). Takes no daily lock; appends capture files only.
    "nba-pretip-capture": [
        _VENV_PYTHON,
        "-m",
        "model_prediction.nba_pretip_capture_worker",
    ],
    # Twice an hour: the nba-total-v15-deep feature rows for today. Minutes of replay, so it stays
    # out of the daily run; a pass with unchanged inputs skips the replay. The build takes no daily
    # lock; the Flat paper log of games that have no row yet, run after it, does.
    "nba-total-v15-deep-day": [
        _VENV_PYTHON,
        "-m",
        "model_prediction.nba_total_v15_deep_day",
    ],
    # Every 10 minutes 09:05-01:05 ET: Polymarket closes for NCAAF games kicking off within 25
    # minutes, so settlement has a pre-kickoff close after the decision. No daily lock; appends only.
    "ncaaf-prekickoff-capture": [
        _VENV_PYTHON,
        "-m",
        "model_prediction.ncaaf_prekickoff_capture_worker",
    ],
    # Every 2 minutes 08:00-02:00 ET: the cancel-only backstop for live resting fallbacks
    # (quick-261125-hih D-01/D-02). Own lock, never daily.lock; cancels by order id only, never
    # places an order and never writes the ledger.
    "auto-buyer-cancel": [
        _VENV_PYTHON,
        "-m",
        "model_prediction.auto_buyer_cancel_worker",
    ],
    # Every 2 minutes 08:00-02:00 ET: the live cohort pass alone, in its own lease and
    # auto_buyer_live.lock, so live buys never wait behind paper work. Exits 0 at once unless the state
    # key live_pass_split is true (auto_buyer_split.py); then the auto-buyer worker skips the live pass.
    "auto-buyer-live": [
        _VENV_PYTHON,
        "-m",
        "model_prediction.auto_buyer_live_worker",
    ],
    # Every 5 minutes: live-book settlement and the NCAAB pre-tip close capture, out of the buyer run
    # (operator 2026-12-05). While it is not completing, the auto-buyer worker does both itself.
    "auto-buyer-chores": [
        _VENV_PYTHON,
        "-m",
        "model_prediction.auto_buyer_chores_worker",
    ],
}

_RUN_STATUSES = ("started", "completed", "failed", "skipped")
_LOCK_BUSY_EXIT = 75  # matches daily_lock.py's convention

DEFAULT_WORKER_TIMEOUTS: dict[str, float] = {
    # 5 minutes of work, plus up to auto_buyer_worker.LOCK_WAIT_SECONDS (600 s) spent
    # idle waiting for a daily-job or manual holder to release auto_buyer.lock.
    "auto-buyer": 1500.0,
    "production": 900.0,  # 15 minutes max
    "calibrate": 1800.0,  # 30 minutes max
    # Polymarket capture is budgeted at 180 s; the rest covers ESPN and slow starts.
    "nba-pretip-capture": 300.0,
    # A full rebuild of a 13-game day took 383 s; IgnoreNew drops triggers while one runs.
    "nba-total-v15-deep-day": 1500.0,
    # Capture is budgeted at 240 s and writes only at the end; under the 10-minute cadence.
    "ncaaf-prekickoff-capture": 360.0,
    # Under the 2-minute cadence. The worker stops starting cancels at 90 s
    # (auto_buyer_cancel_worker.RUN_DEADLINE_SECONDS); one exchange call can take ~46 s.
    "auto-buyer-cancel": 115.0,
    # 75 s lock wait + reconcile + a 40 s capture cap + a pass of up to ten orders (each up to ~47 s; the
    # pass has no order-count cap, only the dollar caps). A kill mid-submit leaves a submit_unknown order,
    # and IgnoreNew makes a long timeout free (it only drops triggers while a run is alive).
    "auto-buyer-live": 1200.0,
    # Same ceiling as the buyer, whose settlement it took over; IgnoreNew drops triggers while one runs.
    "auto-buyer-chores": 1500.0,
    # The daily takes 25-46 minutes on a quiet host (00:30 ET and the first run after settlement are the slowest) and
    # was killed at 60 minutes whenever anything else loaded the machine, which left that day's open picks cleared and
    # only partly rewritten. 90 minutes keeps a hung run bounded while a slow one can finish.
    "daily": 5400.0,  # 90 minutes max
    # Settlement took 100 s on a normal run and ~23 minutes on a heavy day (2026-12-06), plus up to 45
    # minutes waiting for daily.lock behind a running forecast.
    "settle": 5400.0,
    "rebuild-shadow": 3600.0,  # 60 minutes max
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id            TEXT PRIMARY KEY,
    worker            TEXT NOT NULL,
    command           TEXT NOT NULL,
    status            TEXT NOT NULL,
    started_at_utc    TEXT NOT NULL,
    finished_at_utc   TEXT,
    heartbeat_at_utc  TEXT,
    pid               INTEGER,
    exit_code         INTEGER,
    git_sha           TEXT,
    log_path          TEXT,
    note              TEXT,
    counters          TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_worker_started
    ON runs (worker, started_at_utc DESC);
"""


# When the final write fails, the whole row is first saved beside the log and then retried, briefly:
# the lease is still held, and the two-minute workers drop triggers while it is. If every attempt fails
# (or the machine goes down), the next run of the worker records the saved row.
FINAL_RECORD_ATTEMPTS = 3
FINAL_RECORD_PAUSE_SECONDS = 5.0
OUTCOME_SUFFIX = ".outcome.json"
_OUTCOME_FIELDS = ("status", "finished_at_utc", "exit_code", "note", "counters")

# runs.db is WAL, but a writer can still hold the single SQLite writer lock across a slow disk fsync or
# a checkpoint (lock windows of ~5-10 s were observed on this host). A 5 s busy timeout expired inside
# those windows and turned every competing start/heartbeat/outcome into a logged "database is locked".
# Wait long enough for a normal window, and retry the short lifecycle writes once after a second window.
DB_TIMEOUT_SECONDS = 15.0
DB_BUSY_TIMEOUT_MS = 15000
WRITE_RETRY_ATTEMPTS = 2
WRITE_RETRY_PAUSE_SECONDS = 0.25


class RunSupervisor:
    """Lease + heartbeat + outcome recording for one scheduled worker."""

    def __init__(
        self,
        repo_root: Path | str | None = None,
        db_path: Path | str | None = None,
        *,
        paths: RuntimePaths | None = None,
        heartbeat_interval_seconds: float = 15.0,
    ) -> None:
        # Control-plane state resolves through RuntimePaths, fail-closed:
        # the supervisor is operational, so an env-less invocation must
        # never fall back to a repo-local second runtime (split-brain).
        # Read-only callers that already resolved their paths (e.g.
        # system_health) inject them instead of resolving twice.
        if paths is not None:
            self.repo_root = paths.repo_root
            self.paths = paths
        else:
            self.repo_root = Path(repo_root) if repo_root else PROJECT_ROOT
            self.paths = RuntimePaths.resolve(repo_root=self.repo_root, require_external_runtime=True)
            migrate_legacy_state(self.paths)
        self.db_path = Path(db_path) if db_path else self.paths.runs_db
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        # Leases are mutable runtime state and live under the runtime
        # root with everything else (the daily worker's own internal
        # data/locks/daily.lock is the WORKER's lock, not the
        # supervisor's — these must not share a root).
        self.lock_dir = self.paths.lock_root
        self.log_dir = self.paths.supervisor_log_root
        self._conn: sqlite3.Connection | None = None

    # ------------------------------------------------------------- database

    def _connect(self, *, timeout: float = DB_TIMEOUT_SECONDS) -> sqlite3.Connection:
        """Open a supervisor connection with WAL and a busy timeout that covers transient writer locks.

        The busy timeout is installed before any other statement so a connection opening while another
        writer holds the lock waits instead of failing immediately in PRAGMA/schema setup.
        """
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=timeout)
        conn.execute(f"PRAGMA busy_timeout={DB_BUSY_TIMEOUT_MS}")
        # WAL is persistent in the database header. Read it instead of re-issuing the mode pragma on
        # every connection (which is an unnecessary write-path lock request when another writer is active).
        mode = conn.execute("PRAGMA journal_mode").fetchone()
        if not mode or str(mode[0]).lower() != "wal":
            conn.execute("PRAGMA journal_mode=WAL")
        return conn

    @staticmethod
    def _ensure_schema(conn: sqlite3.Connection) -> None:
        """Create/migrate the runs table only when the database does not already have it.

        Every supervisor invocation used to run executescript(_SCHEMA) (CREATE TABLE/INDEX IF NOT
        EXISTS) on connect, including read-only callers such as the auto-buyer's daily-run-history
        read. Skip that DDL when both objects exist; a live database's schema never changes.
        """
        table = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'runs'").fetchone()
        index = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_runs_worker_started'"
        ).fetchone()
        if table is None or index is None:
            conn.executescript(_SCHEMA)
        # Existing run-state DBs predate the counters column; add it
        # (CREATE TABLE IF NOT EXISTS won't touch a live table).
        columns = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
        if "counters" not in columns:
            with conn:
                conn.execute("ALTER TABLE runs ADD COLUMN counters TEXT")

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = self._connect()
            self._ensure_schema(conn)
            self._conn = conn
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _insert_run(self, row: dict[str, Any]) -> None:
        columns = ", ".join(row)
        placeholders = ", ".join(f":{k}" for k in row)
        with self.conn:
            self.conn.execute(f"INSERT INTO runs ({columns}) VALUES ({placeholders})", row)

    def _update_run(self, run_id: str, **fields: Any) -> None:
        assignments = ", ".join(f"{k} = :{k}" for k in fields)
        with self.conn:
            self.conn.execute(
                f"UPDATE runs SET {assignments} WHERE run_id = :run_id",
                {**fields, "run_id": run_id},
            )

    def _log_error(self, message: str) -> None:
        """Supervisor stderr is not captured by Task Scheduler, so errors go to a file."""
        line = f"{datetime.now(UTC).isoformat()} {message}"
        with suppress(OSError, ValueError):
            print(f"run_supervisor: {line}", file=sys.stderr)
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with (self.log_dir / "supervisor_errors.log").open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            pass

    def _try_record(
        self, what: str, action: Callable[[], None], *, attempts: int = 1, pause: float = 0.0
    ) -> bool:
        """Run a run-state write; a database or disk error is logged, never allowed to abandon a worker."""
        for attempt in range(attempts):
            try:
                action()
                return True
            except (sqlite3.Error, OSError) as exc:  # reopening the database touches the disk too
                self._log_error(f"could not {what} (attempt {attempt + 1}/{attempts}): {exc}")
                # After a disk I/O error the same handle keeps failing: the next write reopens.
                with suppress(sqlite3.Error):
                    self.close()
                self._conn = None
                if attempt + 1 < attempts:
                    time.sleep(pause)
        return False

    def _record_final(self, row: dict[str, Any]) -> None:
        """Write a run's outcome, inserting the whole row when its start could not be recorded."""
        fields = {key: row.get(key) for key in _OUTCOME_FIELDS}
        assignments = ", ".join(f"{k} = :{k}" for k in fields)
        with self.conn:
            cursor = self.conn.execute(
                f"UPDATE runs SET {assignments} WHERE run_id = :run_id",
                {**fields, "run_id": row["run_id"]},
            )
        if cursor.rowcount == 0:
            self._insert_run(row)

    def _record_final_or_save(self, row: dict[str, Any], log_path: Path) -> None:
        """Record a finished run; a copy is on disk before any retry, and removed once recorded."""
        what = "record the run outcome"
        if self._try_record(what, lambda: self._record_final(row)):
            return
        saved = Path(f"{log_path}{OUTCOME_SUFFIX}")
        try:
            partial = Path(f"{saved}.tmp")
            partial.write_text(json.dumps(row), encoding="utf-8")
            os.replace(partial, saved)
        except OSError as exc:
            self._log_error(f"could not write the outcome file for {row['run_id']}: {exc}")
        time.sleep(FINAL_RECORD_PAUSE_SECONDS)
        if self._try_record(
            what,
            lambda: self._record_final(row),
            attempts=FINAL_RECORD_ATTEMPTS - 1,
            pause=FINAL_RECORD_PAUSE_SECONDS,
        ):
            with suppress(OSError):
                saved.unlink(missing_ok=True)

    def _replay_saved_outcomes(self, worker: str) -> None:
        """Record the outcomes earlier runs of this worker could only save beside their logs, including
        runs whose start was never recorded either."""
        for path in sorted(self.log_dir.glob(f"{worker}-*{OUTCOME_SUFFIX}")):
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
                # ``auto-buyer-*`` also matches the -live and -cancel workers' files.
                if row["worker"] != worker:
                    continue
                self._record_final(row)
                path.unlink(missing_ok=True)
            except (
                ValueError,
                KeyError,
                TypeError,
                sqlite3.IntegrityError,
                sqlite3.ProgrammingError,
                sqlite3.InterfaceError,
                sqlite3.DataError,
            ) as exc:  # this file's content
                self._log_error(f"setting aside the saved outcome {path.name}: {exc}")
                with suppress(OSError):
                    path.replace(Path(f"{path}.bad"))
            except sqlite3.Error as exc:
                # The database itself (locked, damaged): every further file would fail the same way,
                # each after its timeout and before the worker has started. They keep for the next run.
                self._log_error(f"saved outcomes wait for the next run: {exc}")
                return
            except OSError as exc:
                self._log_error(f"could not read the saved outcome {path.name}: {exc}")

    def _close_orphans(self, worker: str) -> None:
        """Record saved outcomes, then close rows still marked 'started'. The lease guarantees no OTHER
        live supervisor runs this worker, so each of those was killed (reboot, bootout mid-run)."""
        self._replay_saved_outcomes(worker)
        with self.conn:
            self.conn.execute(
                "UPDATE runs SET status = 'failed', finished_at_utc = :now, "
                "note = 'previous supervisor process did not complete (killed or crashed)' "
                "WHERE worker = :worker AND status = 'started'",
                {"worker": worker, "now": datetime.now(UTC).isoformat()},
            )

    def latest_runs(self, worker: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """Most recent runs (optionally for one worker), newest first."""
        query = "SELECT * FROM runs"
        params: tuple[Any, ...] = ()
        if worker is not None:
            query += " WHERE worker = ?"
            params = (worker,)
        query += " ORDER BY started_at_utc DESC LIMIT ?"
        params = (*params, int(limit))
        rows = self.conn.execute(query, params).fetchall()
        columns = [
            description[0] for description in self.conn.execute("SELECT * FROM runs LIMIT 0").description
        ]
        return [dict(zip(columns, row)) for row in rows]

    # ---------------------------------------------------------------- lease

    def _lease_path(self, worker: str) -> Path:
        return self.lock_dir / f"supervisor-{worker}.lock"

    def _acquire_lease(self, worker: str) -> Any:
        """Return the open lock file, or None when another run holds it."""
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        # Deliberately no context manager: the flock lives on this fd for
        # the whole run, so the handle must outlive this scope.
        handle = open(self._lease_path(worker), "w", encoding="utf-8")  # noqa: SIM115
        try:
            lock_exclusive(handle, blocking=False)
        except OSError:
            handle.close()
            return None
        handle.write(str(os.getpid()))
        handle.flush()
        return handle

    # ------------------------------------------------------------------ run

    def run_worker(
        self,
        worker: str,
        *,
        command: Sequence[str] | None = None,
        timeout_seconds: float | None = None,
    ) -> int:
        """Run one worker to completion and record the outcome.

        Returns the worker's exit code, or ``_LOCK_BUSY_EXIT`` when the
        worker's lease was already held (the run is recorded as skipped).
        """
        cmd = list(command) if command else WORKERS.get(worker)
        if not cmd:
            raise ValueError(f"unknown worker: {worker}; expected one of {sorted(WORKERS)}")

        if timeout_seconds is None:
            timeout_seconds = DEFAULT_WORKER_TIMEOUTS.get(worker, 3600.0)

        lease = self._acquire_lease(worker)
        if lease is None:
            # The lease proves another live supervisor owns this worker.
            # Do not rewrite that owner's started row as an orphan.
            skipped = {
                "run_id": self._new_run_id(worker),
                "worker": worker,
                "command": json.dumps(cmd),
                "status": "skipped",
                "started_at_utc": datetime.now(UTC).isoformat(),
                "finished_at_utc": datetime.now(UTC).isoformat(),
                "heartbeat_at_utc": datetime.now(UTC).isoformat(),
                "git_sha": self._git_sha(),
                "note": f"lease held by another {worker} run",
            }
            self._try_record(
                "record a skipped run",
                lambda: self._insert_run(skipped),
                attempts=WRITE_RETRY_ATTEMPTS,
                pause=WRITE_RETRY_PAUSE_SECONDS,
            )
            return _LOCK_BUSY_EXIT

        # A killed supervisor can never write its own row: close what it left before starting fresh.
        # A stalled database must not stop the worker itself from running.
        self._try_record(
            "close orphaned rows",
            lambda: self._close_orphans(worker),
            attempts=WRITE_RETRY_ATTEMPTS,
            pause=WRITE_RETRY_PAUSE_SECONDS,
        )
        run_id = self._new_run_id(worker)
        started_at = datetime.now(UTC).isoformat()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{run_id}.log"
        note: str | None = None
        try:
            with log_path.open("wb") as log_handle:
                creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
                proc = subprocess.Popen(
                    cmd,
                    cwd=self.repo_root,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    env=self._worker_env(run_id, log_path, worker=worker),
                    creationflags=creationflags,
                )
                row = {
                    "run_id": run_id,
                    "worker": worker,
                    "command": json.dumps(cmd),
                    "status": "started",
                    "started_at_utc": started_at,
                    "heartbeat_at_utc": started_at,
                    "pid": proc.pid,
                    "git_sha": self._git_sha(),
                    "log_path": str(log_path),
                }
                # The child is already running: whatever happens to this write, it keeps its lease and
                # its time limit (an unrecorded run once ran 21 minutes against a 5 minute limit).
                self._try_record(
                    "record the run start",
                    lambda: self._insert_run(row),
                    attempts=WRITE_RETRY_ATTEMPTS,
                    pause=WRITE_RETRY_PAUSE_SECONDS,
                )
                stop_heartbeat = threading.Event()

                def _heartbeat() -> None:
                    # Own connection: sqlite3 forbids sharing the main
                    # thread's connection across threads.
                    conn: sqlite3.Connection | None = None
                    while not stop_heartbeat.wait(self.heartbeat_interval_seconds):
                        try:
                            if conn is None:
                                conn = sqlite3.connect(self.db_path, timeout=DB_TIMEOUT_SECONDS)
                                conn.execute(f"PRAGMA busy_timeout={DB_BUSY_TIMEOUT_MS}")
                            with conn:
                                conn.execute(
                                    "UPDATE runs SET heartbeat_at_utc = ? WHERE run_id = ?",
                                    (datetime.now(UTC).isoformat(), run_id),
                                )
                        except sqlite3.Error as exc:
                            # One failed beat used to end the heartbeat for the rest of the run.
                            self._log_error(f"heartbeat failed for {run_id}: {exc}")
                            if conn is not None:
                                conn.close()
                                conn = None
                    if conn is not None:
                        conn.close()

                heartbeat_thread = threading.Thread(target=_heartbeat, daemon=True)
                heartbeat_thread.start()
                try:
                    exit_code = proc.wait(timeout=timeout_seconds)
                except subprocess.TimeoutExpired:
                    if sys.platform == "win32":
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                            check=False,
                            capture_output=True,
                        )
                    else:
                        proc.kill()
                    try:
                        exit_code = proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        exit_code = -9
                    note = f"worker exceeded timeout {timeout_seconds}s and was killed"
                else:
                    note = None
                finally:
                    stop_heartbeat.set()
                    heartbeat_thread.join(timeout=self.heartbeat_interval_seconds + 1)
            metrics_path = log_path.with_suffix(log_path.suffix + ".metrics.json")
            counters = None
            if metrics_path.is_file():
                try:
                    counters = json.loads(metrics_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    counters = None
            status = "completed" if exit_code == 0 else "failed"
            if exit_code == _LOCK_BUSY_EXIT and note is None:
                # daily_lock.py exits 75 after waiting on a held lock: a coalesced skip, never a
                # failure (a timeout-killed run keeps its note and stays failed).
                status = "skipped"
                note = f"worker exited {_LOCK_BUSY_EXIT} (lock busy; coalesced skip)"
            row.update(
                status=status,
                finished_at_utc=datetime.now(UTC).isoformat(),
                exit_code=exit_code,
                note=note,
                counters=json.dumps(counters) if counters else None,
            )
            self._record_final_or_save(row, log_path)
            return exit_code
        finally:
            unlock(lease)
            lease.close()

    # -------------------------------------------------------------- helpers

    def _worker_env(self, run_id: str, log_path: Path, worker: str | None = None) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONPATH"] = "src" + (f"{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
        # Workers publish structured counters to a sidecar; the supervisor
        # stores them on the run row (observability item 18: source
        # latency, events seen, predictions, NO_BET, duration...).
        env["RUN_SUPERVISOR_RUN_ID"] = run_id
        env["RUN_SUPERVISOR_METRICS_PATH"] = str(log_path.with_suffix(log_path.suffix + ".metrics.json"))
        # numpy and scipy each bundle an OpenBLAS whose per-thread buffer pool is
        # sized to the core count at import (~740 MB private per process on this
        # 12-core host). The 00:30 ET runs have died on "OpenBLAS error: Memory
        # allocation still failed" and MemoryError; scripts/run_daily.ps1 capped
        # it for its ingest jobs only. Applied to every supervised worker (daily,
        # production, rebuild-shadow); setdefault so an operator value still wins.
        # OMP threads are deliberately NOT capped: xgboost/sklearn use OpenMP for
        # training and the daily worker has a 60-minute timeout.
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        # The 15-minute auto-buyer worker owns purchase evaluation. The macOS plist set this flag for the
        # daily job; the Windows scheduled task never did, so every daily run (11 a day) ran a second
        # step-12 buy cycle that can place live orders (OD-4). Daily only: the auto-buyer worker must
        # never be flagged, and setdefault keeps an explicit operator value (including "0") in force.
        if worker == "daily":
            env.setdefault("MODEL_PREDICTION_AUTO_BUYER_DECOUPLED", "1")
        return env

    @staticmethod
    def _new_run_id(worker: str) -> str:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        return f"{worker}-{stamp}-{uuid.uuid4().hex[:6]}"

    def _git_sha(self) -> str:
        # Bounded: a hung git (a lock held by an indexer, a stalled network drive) must not keep a
        # worker from starting; the run row just records "unknown".
        try:
            creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            out = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                cwd=self.repo_root,
                creationflags=creationflags,
                timeout=GIT_SHA_TIMEOUT_SECONDS,
            )
            return out.stdout.strip() or "unknown"
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return "unknown"


# ── CLI ──────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args or args[0] not in ("run", "status", "runs"):
        print(
            "usage: python -m model_prediction.run_supervisor {run <worker>|status [worker]|runs [LIMIT]}",
            file=sys.stderr,
        )
        return 2

    supervisor = RunSupervisor()
    try:
        cmd = args[0]
        if cmd == "run":
            if len(args) < 2:
                print("usage: run <worker>", file=sys.stderr)
                return 2
            # Demote before the worker launches so the whole tree (run_daily.ps1's powershell and
            # python steps included) inherits BELOW_NORMAL and low memory priority from birth; Windows
            # then trims worker standby pages before a foreground app's. The operator approved it
            # 2026-11-23 knowing a daily run may slow under memory pressure. Lives in main(), not
            # run_worker, so in-process callers (tests, burn-in) are never demoted.
            enable_background_priority()
            return supervisor.run_worker(args[1])
        if cmd == "status":
            worker = args[1] if len(args) > 1 else None
            rows = supervisor.latest_runs(worker=worker, limit=1)
            if not rows:
                print("no runs recorded")
                return 1
            row = rows[0]
            print(
                f"{row['worker']}: {row['status']} "
                f"(run {row['run_id']}, started {row['started_at_utc']}"
                + (f", exit {row['exit_code']}" if row.get("exit_code") is not None else "")
                + ")"
            )
            if row.get("note"):
                print(f"  note: {row['note']}")
            return 0
        limit = int(args[1]) if len(args) > 1 and args[1].isdigit() else 20
        rows = supervisor.latest_runs(limit=limit)
        if not rows:
            print("no runs recorded")
            return 0
        for row in rows:
            print(
                f"{row['worker']:<16} {row['status']:<10} "
                f"{row['started_at_utc']:<28} "
                + (f"exit={row['exit_code']} " if row.get("exit_code") is not None else "")
                + row["run_id"]
            )
        return 0
    finally:
        supervisor.close()


def notify_operator(title: str, message: str, level: str = "info") -> bool:
    """Operator notifications are disabled (removed per operator directive)."""
    # Permanently suppressed — never trigger macOS osascript desktop alerts
    if os.getenv("MODEL_PREDICTION_OPERATOR_NOTIFICATIONS", "0").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return False

    slack_url = os.getenv("SLACK_WEBHOOK_URL")
    if slack_url:
        try:
            import httpx

            payload = {"text": f"*{title}* ({level.upper()}): {message}"}
            httpx.post(slack_url, json=payload, timeout=3.0)
        except Exception:  # noqa: BLE001, S110
            pass
    return True


if __name__ == "__main__":
    sys.exit(main())
