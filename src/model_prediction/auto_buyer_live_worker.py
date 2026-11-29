"""Supervisor worker ``auto-buyer-live``: the live cohort pass in its own process, lock and lease.

The scheduled ``auto-buyer`` run reconciles and settles, reads every pick, runs the live pass, then the
paper passes, two paper trials and the pre-tip close capture. A whole run took 76-140 s idle and 400-973 s
busy, and ``MultipleInstances IgnoreNew`` drops every trigger while one is alive, so live buys waited
behind paper work (2026-11-28: a game's picks landed 2 s after the snapshot read and the next live look
was at tip).

This worker does only what a live buy needs, every 2 minutes: reconcile the live book's resting orders
and fills, read the OPEN picks (a few hundred rows, not 16,000), check the account's cash, run the live
cohort pass, and write the live ledger, history and ``last_live_run`` state key. It runs the same
``run_auto_buyer_cycle`` the full worker runs, in ``role="live"``, so ``enabled``, ``live_enabled``, the
dollar caps, the daily loss stop, the drawdown report, quote freshness, the rate-limit breaker and the
bought-index are the same code, not copies. It does NOT settle (about 30 s of exchange and ESPN calls;
the full worker settles the live book under the same lock), run any paper pass, twin or trial, capture
pre-tip closes, or export a workbook.

Off by default. It acts only while ``live_pass_split`` is the boolean true in the state file and the
state has a ``cohorts`` key (``auto_buyer_split``); otherwise it exits 0 at once, so the registered task
is harmless before the operator flips the key, and the full worker keeps the live pass. While it is on,
the full worker, the daily job and the dashboard skip the live pass (``run_auto_buyer_cycle`` decides
the role from one state read), so exactly one process can place a live cohort order.

Locks: its OWN ``auto_buyer_live.lock`` and supervisor lease, never ``auto_buyer.lock`` (a paper cycle
holds that for minutes) and never ``daily.lock``. Every other writer of the live ledger takes the same
live lock (see ``auto_buyer_lock``), so a flag flip mid-cycle cannot let two processes write or buy.

``--preview`` runs the live role with no order, no reconcile, no lock, no state or history write, and
ignores the flag (it reports whether the split is active), so the worker can be exercised before the flip.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from .auto_buyer_lock import (
    AUTO_BUYER_LIVE_LOCK_WORKER_WAIT_SECONDS,
    LOCK_BUSY_EXIT,
    auto_buyer_live_lock_path,
)
from .auto_buyer_split import live_pass_split_active, live_pass_split_problem, read_live_pass_split_file
from .daily_lock import acquire_lock
from .runtime_paths import RuntimePaths
from .stealth_runtime import enable_background_priority

# The worker waits this long for the live ledger (the full worker's live settle is the longest holder).
LOCK_WAIT_SECONDS = AUTO_BUYER_LIVE_LOCK_WORKER_WAIT_SECONDS
# Supervisor kill (run_supervisor.DEFAULT_WORKER_TIMEOUTS["auto-buyer-live"]) must exceed the lock wait
# plus the worst pass, or a kill lands mid-submit and leaves a submit_unknown order. Ordering: this wait
# (75 s) + reconcile + capture (40 s cap) + a pass of up to ten orders (each up to ~47 s) fits in 1200 s.
WORKER_TIMEOUT_SECONDS = 1200.0


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, default=str), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="auto_buyer_live_worker")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Run the live role with no order, reconcile, lock or write, ignoring live_pass_split.",
    )
    args = parser.parse_args(argv)
    started = time.monotonic()
    enable_background_priority()
    paths = RuntimePaths.resolve(require_external_runtime=False)
    from .portfolio.auto_executor import (
        CYCLE_ROLE_LIVE,
        LiveAutoBuyerAlarm,
        load_auto_buyer_state,
        run_auto_buyer_cycle,
    )

    if args.preview:
        state = load_auto_buyer_state()
        try:
            result = run_auto_buyer_cycle(preview=True, role=CYCLE_ROLE_LIVE)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            _emit({"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:300]})
            return 1
        result["live_pass_split_active_in_state"] = live_pass_split_active(state)
        # A preview summary carries every skip record (hundreds of rows); print only how many.
        for summary in (result.get("cohort_passes") or {}).values():
            if isinstance(summary, dict) and "skip_records" in summary:
                summary["skip_records"] = len(summary["skip_records"] or [])
        result["elapsed_seconds"] = round(time.monotonic() - started, 1)
        _emit({"status": "preview", **result})
        return 0

    if not read_live_pass_split_file(paths.runtime_root / "auto_buyer_state.json"):
        # Exit 0, not 75: this is the normal state of a registered task before the flip, and a skipped
        # row would count toward system_health's lock-stuck streak.
        state = load_auto_buyer_state()
        _emit(
            {
                "status": "idle",
                "reason": "live_pass_split_off",
                "detail": live_pass_split_problem(state)
                or "live_pass_split is not true; the full worker runs the live pass",
            }
        )
        return 0
    lock = acquire_lock(auto_buyer_live_lock_path(paths), wait_seconds=LOCK_WAIT_SECONDS)
    if lock is None:
        # Exit 75 so the supervisor records `skipped`; one such row is a degrade, a long streak is down.
        _emit({"status": "skipped", "reason": "AUTO_BUYER_LIVE_LOCK_BUSY"})
        return LOCK_BUSY_EXIT
    try:
        try:
            result = run_auto_buyer_cycle(role=CYCLE_ROLE_LIVE)
        except LiveAutoBuyerAlarm as alarm:
            # The cycle saved its state and history before raising; the run still fails so the operator sees it.
            _emit({"status": "error", "reason": str(alarm), "alarms": alarm.alarms})
            return 1
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            _emit({"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:300]})
            return 1
        result["elapsed_seconds"] = round(time.monotonic() - started, 1)
        _emit({**result, "status": "skipped" if result.get("status") == "skipped" else "ok"})
        return 0
    finally:
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
