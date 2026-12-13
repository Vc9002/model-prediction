"""The slow, non-buying parts of the buyer run, in their own 5-minute task (operator 2026-12-05).

Live-book settlement (under auto_buyer_live.lock, as before) and the NCAAB pre-tip close capture
(market data only). Never places, cancels or sizes an order. Paper settlement and the paper trials stay in
the buyer worker: they write the paper ledgers, so a second task would only wait on auto_buyer.lock.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from .auto_buyer_chores import CLOSE_CAPTURE_CHORE, LIVE_SETTLE_CHORE, mark_chore_done
from .auto_buyer_worker import _pretip_close_capture
from .runtime_paths import RuntimePaths
from .stealth_runtime import enable_background_priority

NOT_BOUGHT_STATUS = ("logs", "not_bought_check_status.json")


def _record_check_outcome(root: Any, error: str | None) -> int:
    """Consecutive failed runs of the not-bought check, kept in a tiny status file so a hook that fails
    every five minutes is visible in the chores summary (it never pages). Never raises."""
    try:
        from pathlib import Path

        path = Path(root).joinpath(*NOT_BOUGHT_STATUS)
        previous = 0
        try:
            previous = int(json.loads(path.read_text(encoding="utf-8")).get("consecutive_errors", 0))
        except (OSError, ValueError, AttributeError, TypeError):
            previous = 0
        count = 0 if error is None else previous + 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"consecutive_errors": count, "last_error": error}), encoding="utf-8")
        return count
    except Exception:  # noqa: BLE001 -- bookkeeping must never fail the check or the chores
        return -1


def _not_bought_check(paths: RuntimePaths) -> dict[str, Any]:
    """Alarm for a live-cohort game market tipping soon with no live position. Read-only apart from one
    appended cycle-history row, which the widget reads like any other alarm row; never places an order.

    Bounded and never raises: it reads the open flat rows through the ledger's partial index, a few small
    files and (only when a game is unbought) the skip log and cycle history, under a 10 s SQLite timeout.
    It runs FIRST in the chores, ahead of the live settle and the up-to-120 s capture, so a long settle
    cannot make it miss a game's 10-minute window. Intentional refusals (loss stop, budget, edge window,
    cash halt) are reported in the result but append nothing. A failure is returned with its error text,
    logged, and counted in ``consecutive_errors`` (reset by the next success)."""
    started = time.monotonic()
    try:
        from pathlib import Path

        from .domain import utc_now
        from .portfolio.auto_executor import _append_auto_buyer_cycle_history
        from .portfolio.buyer_reporting import CYCLE_HISTORY
        from .portfolio.not_bought_check import check_not_bought, history_row

        now = utc_now()
        root = Path(paths.runtime_root)
        report = check_not_bought(root, now=now)
        if report["alerts"]:
            _append_auto_buyer_cycle_history(
                history_row(report["alerts"], now), root.joinpath(*CYCLE_HISTORY)
            )
        _record_check_outcome(root, None)
        return {
            "status": "ok",
            "alerts": len(report["alerts"]),
            "intentional": len(report["intentional"]),
            "consecutive_errors": 0,
            "seconds": round(time.monotonic() - started, 2),
        }
    except Exception as exc:  # a reporting failure must not block settlement or capture
        error = f"{type(exc).__name__}: {exc}"[:200]
        logging.getLogger(__name__).warning("not-bought check failed: %s", error, exc_info=True)
        root = getattr(paths, "runtime_root", None)
        count = _record_check_outcome(root, error) if root is not None else -1
        return {"status": "error", "error": error, "consecutive_errors": count}


def _health_check(paths: RuntimePaths) -> dict[str, Any]:
    """Host and scheduler health (killed or failed daily/capture runs, host stalls, free disk, live cash) as
    alarm rows in the same cycle history the not-bought check writes, plus one morning summary a day.

    Read-only apart from those rows and ``logs/health_watch_status.json``; never touches an order, the
    ledger, or any database but a read-only ``runs.db``. Bounded (about 0.3 s typical, 5 s budget) and never
    raises: ``health_watch.run_check`` answers a failure with ``status: error``, and an import failure is
    caught here, so a broken health check cannot stop the settle or the capture below it."""
    try:
        from pathlib import Path

        from .health_watch import run_check
        from .portfolio.auto_executor import _append_auto_buyer_cycle_history
        from .portfolio.buyer_reporting import CYCLE_HISTORY

        root = Path(paths.runtime_root)
        # the supervisor's own runs.db path when the paths object has one (RuntimePaths does)
        runs_db = getattr(paths, "runs_db", None)
        return run_check(
            root, _append_auto_buyer_cycle_history, root.joinpath(*CYCLE_HISTORY), runs_db=runs_db or None
        )
    except Exception as exc:  # a reporting failure must not block settlement or capture
        error = f"{type(exc).__name__}: {exc}"[:200]
        logging.getLogger(__name__).warning("health watch hook failed: %s", error, exc_info=True)
        return {"status": "error", "error": error, "consecutive_errors": -1}


def main() -> int:
    started = time.monotonic()
    enable_background_priority()
    paths = RuntimePaths.resolve(require_external_runtime=False)
    from .portfolio import auto_executor

    result: dict[str, Any] = {}
    result["not_bought_check"] = _not_bought_check(paths)
    result["not_bought_check_consecutive_errors"] = result["not_bought_check"].get("consecutive_errors", 0)
    result["health_watch"] = _health_check(paths)
    try:
        if auto_executor.live_book_settle_wanted(auto_executor.load_auto_buyer_state()):
            result["live_settle"] = auto_executor.settle_live_book_unless_idle()
        else:
            result["live_settle"] = {"status": "idle"}
    except Exception as exc:  # noqa: BLE001 -- the capture below must still run
        result["live_settle"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}
    # An idle skip counts as a completed chore too, or the buyer would take the settle over.
    if result["live_settle"]["status"] in ("settled_live_book_only", "idle_nothing_open"):
        mark_chore_done(auto_executor.DATA, LIVE_SETTLE_CHORE)
    result["pretip_close_capture"] = _pretip_close_capture(paths, started)
    if result["pretip_close_capture"].get("status") not in ("error", "skipped"):
        mark_chore_done(auto_executor.DATA, CLOSE_CAPTURE_CHORE)
    # Exit 0 even on a failed settle, as the buyer did: no mark is left, so the buyer takes the work back.
    failed = result["live_settle"]["status"] == "error"
    print(json.dumps({"status": "error" if failed else "ok", **result}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
