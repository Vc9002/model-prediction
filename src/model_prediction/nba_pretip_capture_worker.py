"""Supervisor worker ``nba-pretip-capture``: ESPN odds and Polymarket quotes for NBA games about to tip.

Scheduled every 10 minutes from 11:00 to 02:00 Eastern (``scripts/register_windows_tasks.ps1``), so
every game is captured about 20 and 10 minutes before tip. The capture itself deliberately does not
take the daily writer lock (daily can hold it for most of an hour and the capture would miss its T-10
slot) and only appends to capture files. The optional pick re-price below is the one step that can
touch a ledger: it is off unless a mode file turns it on, and in apply mode it takes the daily lock
without waiting (a held lock means skip) and the live buyer's lock around each replacement.

Exit code: 0 for a run that captured, had nothing in the window, or failed on some games (the next
run is 10 minutes away); 1 only when no ESPN scoreboard could be read or the runtime root is missing,
so ``system_health`` reports a capture that is fully down.

NBA v10 forward research (``nba_v10_forward``, ``outputs/nba/v10_forward/PREREG_FORWARD.md``):
after the capture has returned and its exit code is fixed, the official injury report capture,
the player-model shadow log and the T-C2 event log run in a daemon thread with a time budget
measured from process start, so they can neither change the capture nor push the worker past its
supervisor timeout. Their summary is printed under ``nba_v10_forward``; ``--no-forward`` turns
them off.

Pick re-price (``nba_pretip_reprice``): between the capture and those research steps, an optional
step prices the NBA spread and total games about to start from the fresh captures and, in apply
mode, replaces an open row whose side or line changed. Its mode file lives under the runtime root and
defaults to off; the step is bounded, never raises, and cannot change the exit code (see that module).
Its summary is printed under ``nba_pretip_reprice``; ``--no-reprice`` turns it off.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from datetime import time as dtime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .data_sources.nba_pretip_capture import (
    DEFAULT_ESPN_WINDOW_MINUTES,
    DEFAULT_POLYMARKET_MAX_SECONDS,
    DEFAULT_WINDOW_MINUTES,
    capture_nba_pretip,
)
from .runtime_paths import RuntimePaths

_logger = logging.getLogger(__name__)

# The supervisor kills this worker at 300 s (run_supervisor.DEFAULT_WORKER_TIMEOUTS). The research
# extras must be done by FORWARD_HARD_STOP after process start, with at most FORWARD_BUDGET of
# their own, and they are skipped when less than FORWARD_MIN_BUDGET is left.
FORWARD_HARD_STOP_SECONDS = 240.0
FORWARD_BUDGET_SECONDS = 90.0
FORWARD_MIN_BUDGET_SECONDS = 15.0
# The thread is joined this long after the deadline the steps check, so a step that respects the
# deadline returns its own summary instead of a timeout marker.
FORWARD_JOIN_GRACE_SECONDS = 5.0
# The re-price runs before the research steps and must be done by REPRICE_HARD_STOP after process
# start (with at most REPRICE_BUDGET of its own); it is skipped when less than REPRICE_MIN_BUDGET is
# left, so a slow capture can never push the worker past its 300 s supervisor timeout.
REPRICE_HARD_STOP_SECONDS = 200.0
REPRICE_BUDGET_SECONDS = 100.0
REPRICE_MIN_BUDGET_SECONDS = 45.0
# A re-price thread that is writing when its budget ends is given up to this long to finish its
# current action (and never past REPRICE_PROCESS_LIMIT seconds after process start; the supervisor
# kills at 300) before the worker reports it honestly and leaves.
REPRICE_MID_APPLY_WAIT_SECONDS = 45.0
REPRICE_PROCESS_LIMIT_SECONDS = 270.0
REPRICE_CANCEL_GRACE_SECONDS = 5.0
_PROCESS_START = time.monotonic()
_ET = ZoneInfo("America/New_York")
# The host runs low on virtual memory around the 00:30 ET daily run (MemoryError, SQLite disk I/O
# errors, 0xC0000005); a cold player-state rebuild loads every box score, so research stays off then.
_MEMORY_WINDOW_ET = (dtime(0, 15), dtime(1, 20))


def _in_memory_pressure_window(now_et: datetime) -> bool:
    start, end = _MEMORY_WINDOW_ET
    return start <= now_et.time() < end


def _open_nba_pick_slugs(paths) -> frozenset[str]:
    """Open NBA Main/Flat pick slugs, so their rungs always get a sized /book quote. Fail-soft.

    Reads only the open rows: going through the ledger classes decoded every NBA row ever written
    (about 90 MB for 21 open ones) and, with the CLI import, could eat the worker's whole time limit.
    """
    try:
        from .pretip_close_capture import open_pick_slugs

        return open_pick_slugs(paths.ledgers_db, "nba", ("main", "flat"))
    except Exception:  # losing the safeguard must not stop the capture
        _logger.warning("open NBA pick slug lookup failed", exc_info=True)
        return frozenset()


def start_dec26_forward_logger(paths: RuntimePaths) -> None:
    """Start the December NBA challengers' forward logger as its own low-priority process. Never raises.

    Off unless the ``enabled`` file exists in its work directory. It is not waited for: it has its own
    lock and a 240 s deadline, so it cannot hold up the capture or change the exit code.
    """
    try:
        work = Path(paths.runtime_root) / "research" / "nba_dec26_accuracy_forward"
        if not (work / "enabled").exists() or _in_memory_pressure_window(datetime.now(_ET)):
            return
        script = Path(paths.repo_root) / "scripts" / "nba_research" / "dec26_accuracy" / "forward.py"
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        with (work / "stderr.log").open("ab") as errors:
            subprocess.Popen(
                [sys.executable, "-W", "ignore", str(script), "tick"],
                cwd=paths.repo_root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=errors,
                creationflags=flags,
            )
    except Exception:  # research must never stop or change the capture
        _logger.warning("NBA December forward logger failed to start", exc_info=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nba-pretip-capture", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--window-minutes",
        type=float,
        default=DEFAULT_WINDOW_MINUTES,
        help="capture games tipping within this many minutes (default %(default)s)",
    )
    parser.add_argument(
        "--espn-window-minutes",
        type=float,
        default=DEFAULT_ESPN_WINDOW_MINUTES,
        help="also write ESPN odds for games tipping within this many minutes (default %(default)s)",
    )
    parser.add_argument(
        "--polymarket-max-seconds",
        type=float,
        default=DEFAULT_POLYMARKET_MAX_SECONDS,
        help="time budget for the Polymarket quote capture (default %(default)s)",
    )
    parser.add_argument("--no-forward", action="store_true", help="skip the NBA v10 forward research steps")
    parser.add_argument("--no-reprice", action="store_true", help="skip the pre-tip pick re-price step")
    parser.add_argument(
        "--forward-scratch",
        type=Path,
        default=None,
        help="write every forward research output under this directory instead of the runtime root",
    )
    parser.add_argument(
        "--forward-repo-data",
        type=Path,
        default=None,
        help="read schedule and box captures from this data directory (default: <repo root>/data)",
    )
    parser.add_argument("--forward-budget-seconds", type=float, default=FORWARD_BUDGET_SECONDS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per request: half the log
    paths = RuntimePaths.resolve(require_external_runtime=True)
    result = capture_nba_pretip(
        paths.data_root,
        window_minutes=args.window_minutes,
        espn_window_minutes=args.espn_window_minutes,
        keep_slugs=_open_nba_pick_slugs(paths),
        polymarket_max_seconds=args.polymarket_max_seconds,
    )
    # Fixed from the capture alone, before any research step runs.
    exit_code = 1 if result.get("status") == "error" else 0
    timed_out = False
    if not args.no_reprice:
        reprice = run_reprice_step(paths)
        timed_out = reprice.get("status") == "timeout"
        if reprice.get("status") != "off":  # a switched-off step leaves the printed result unchanged
            result = {**result, "nba_pretip_reprice": reprice}
    if not args.no_forward:
        # After the capture and the re-price, so it competes with neither and sees this run's quotes.
        start_dec26_forward_logger(paths)
    if reprice_still_writing(reprice if not args.no_reprice else {}):
        # The thread is mid-write: no further step, and the status above says what already landed.
        result = {**result, "nba_v10_forward": {"status": "skipped_reprice_busy"}}
    elif not args.no_forward:
        forward = run_forward_extras(paths, args)
        timed_out = timed_out or forward.get("status") == "timeout"
        result = {**result, "nba_v10_forward": forward}
    print(json.dumps(result, default=str, sort_keys=True), flush=True)
    if timed_out:
        # The research thread is still running; leave without waiting for it (a daemon thread
        # can still hold interpreter shutdown up), keeping the capture's exit code.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)
    return exit_code


def reprice_still_writing(reprice: dict[str, Any]) -> bool:
    return reprice.get("status") == "timeout" and bool(reprice.get("mid_apply"))


def run_reprice_step(paths: RuntimePaths) -> dict[str, Any]:
    """The pick re-price, isolated and budgeted. Never raises; ``off`` (the default) costs one file read.

    A thread that is still writing when its budget ends is waited for (bounded) so the process is not
    left to ``os._exit`` mid retire-then-write; a thread that is only pricing is told to start no
    write. A ``timeout`` status carries ``applied_so_far``, the action records written so far.
    """
    try:
        from .nba_pretip_reprice import MODE_OFF, RepriceProgress, read_settings, run_reprice

        settings = read_settings(paths.runtime_root)
        if settings.mode == MODE_OFF:
            return {"status": "off"}
        if _in_memory_pressure_window(datetime.now(_ET)):
            return {"status": "skipped_memory_window"}
        elapsed = time.monotonic() - _PROCESS_START
        budget = min(REPRICE_BUDGET_SECONDS, REPRICE_HARD_STOP_SECONDS - elapsed)
        if budget < REPRICE_MIN_BUDGET_SECONDS:
            return {"status": "skipped_budget", "process_elapsed_seconds": round(elapsed, 1)}
        progress = RepriceProgress()
        box: dict[str, Any] = {}
        deadline = time.monotonic() + budget

        def _target() -> None:
            try:
                box["result"] = run_reprice(paths, settings=settings, deadline=deadline, progress=progress)
            except BaseException as exc:  # noqa: BLE001 -- anything stays in the thread
                box["error"] = f"{type(exc).__name__}: {exc}"[:200]

        thread = threading.Thread(target=_target, name="nba-pretip-reprice", daemon=True)
        thread.start()
        thread.join(budget + FORWARD_JOIN_GRACE_SECONDS)
        waited = False
        if thread.is_alive() and progress.applying.is_set():
            waited = True
            left = REPRICE_PROCESS_LIMIT_SECONDS - (time.monotonic() - _PROCESS_START)
            thread.join(max(0.0, min(REPRICE_MID_APPLY_WAIT_SECONDS, left)))
        if thread.is_alive():
            mid_apply = progress.applying.is_set()
            progress.cancel.set()  # the action in flight finishes; none starts after it
            thread.join(REPRICE_CANCEL_GRACE_SECONDS)
            if thread.is_alive():
                return {
                    "status": "timeout",
                    "mid_apply": mid_apply,
                    "budget_seconds": round(budget, 1),
                    "applied_so_far": list(progress.outcome),
                }
        out = dict(box.get("result") or {"status": "error", "error": box.get("error", "no result")})
        out["budget_seconds"] = round(budget, 1)
        if waited:
            out["waited_past_budget"] = True
        return out
    except Exception as exc:  # the re-price must never change the capture's outcome
        _logger.warning("NBA pretip reprice failed to start", exc_info=True)
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}


def run_forward_extras(paths: RuntimePaths, args: argparse.Namespace) -> dict[str, Any]:
    """The NBA v10 forward research steps, isolated and budgeted. Never raises."""
    try:
        if _in_memory_pressure_window(datetime.now(_ET)):
            return {"status": "skipped_memory_window"}
        from .nba_v10_forward import ForwardConfig, run_forward, run_isolated

        elapsed = time.monotonic() - _PROCESS_START
        budget = min(float(args.forward_budget_seconds), FORWARD_HARD_STOP_SECONDS - elapsed)
        if budget < FORWARD_MIN_BUDGET_SECONDS:
            return {"status": "skipped_budget", "process_elapsed_seconds": round(elapsed, 1)}
        cfg = ForwardConfig.default(paths.runtime_root, paths.repo_root, paths.research_root)
        if args.forward_repo_data is not None:
            cfg = ForwardConfig(
                runtime_root=cfg.runtime_root,
                repo_data=Path(args.forward_repo_data),
                repo_root=cfg.repo_root,
                out_root=cfg.out_root,
                injury_root=cfg.injury_root,
            )
        if args.forward_scratch is not None:
            cfg = cfg.with_scratch(Path(args.forward_scratch))
        deadline = time.monotonic() + budget
        out = run_isolated(lambda: run_forward(cfg, deadline=deadline), budget + FORWARD_JOIN_GRACE_SECONDS)
        out["budget_seconds"] = round(budget, 1)
        out["process_elapsed_at_start_seconds"] = round(elapsed, 1)
        return out
    except Exception as exc:  # research must never change the capture's outcome
        _logger.warning("NBA v10 forward extras failed to start", exc_info=True)
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}


if __name__ == "__main__":
    raise SystemExit(main())
