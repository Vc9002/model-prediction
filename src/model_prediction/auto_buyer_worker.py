"""Short, independently scheduled Auto-Buyer cycle.

The daily forecast is intentionally long-running.  This worker reconciles and
settles open positions (live and paper), refreshes active market quotes, and
evaluates the already generated candidate rows, so purchase timing is no longer
gated by forecast runtime.
"""

from __future__ import annotations

import json
import time
from typing import Any
from zoneinfo import ZoneInfo

from .auto_buyer_chores import CHORE_TAKEOVER_SECONDS, CLOSE_CAPTURE_CHORE, chore_done_within
from .auto_buyer_lock import AUTO_BUYER_LOCK_WAIT_SECONDS, LOCK_BUSY_EXIT, auto_buyer_lock_path
from .buyer_timing import timed_step
from .daily_lock import acquire_lock
from .domain import utc_now
from .portfolio import auto_executor
from .portfolio.auto_executor import run_auto_buyer_cycle
from .portfolio.nba_ml_v6_paper_trial import run_nba_ml_v6_paper_trial
from .portfolio.ncaab_paper_trial import run_ncaab_spread_paper_trial
from .pretip_close_capture import capture_pretip_closes
from .runtime_paths import RuntimePaths
from .stealth_runtime import enable_background_priority

# The worker holds auto_buyer.lock, never daily.lock: waiting on daily.lock let a 40-minute daily run
# block live settlement and buys (2026-11-25). Only the daily job's own buyer steps, a manual settle or
# a dashboard action share this lock, and each holds it for minutes at most. A hold past the wait is
# a visible exit-75 skip, and that holder (usually the daily job's own buy step) has just done the
# same reconcile, settle and buy pass.
LOCK_WAIT_SECONDS = AUTO_BUYER_LOCK_WAIT_SECONDS

# The pre-tip close capture runs after the buys and must finish well inside the supervisor's
# auto-buyer timeout (run_supervisor.DEFAULT_WORKER_TIMEOUTS["auto-buyer"], 1500 s, which
# includes the lock wait above); a killed worker would read as a failed buyer run.
PRETIP_CAPTURE_MAX_SECONDS = 120.0
WORKER_TIMEOUT_SECONDS = 1500.0
PRETIP_CAPTURE_SAFETY_MARGIN_SECONDS = 120.0
# The whole run should end within 4 minutes of starting (it starts every 5). A run that is already past
# that still gives the close capture a short slot, because the games it covers may tip before the next one.
RUN_TARGET_SECONDS = 240.0
PRETIP_CAPTURE_MIN_SECONDS = 15.0


def _pretip_close_capture(paths: Any, started: float, work_started: float | None = None) -> dict[str, Any]:
    """NCAAB pre-tip close snapshots (market data only). Never raises; never fails the cycle."""
    try:
        elapsed = time.monotonic() - started
        budget = min(
            PRETIP_CAPTURE_MAX_SECONDS,
            max(
                PRETIP_CAPTURE_MIN_SECONDS,
                RUN_TARGET_SECONDS - (time.monotonic() - (started if work_started is None else work_started)),
            ),
            WORKER_TIMEOUT_SECONDS - PRETIP_CAPTURE_SAFETY_MARGIN_SECONDS - elapsed,
        )
        if budget < 5.0:
            return {"status": "skipped", "reason": "worker_time_budget_exhausted"}
        return capture_pretip_closes(
            ledgers_db=paths.ledgers_db, runtime_root=paths.runtime_root, max_capture_seconds=budget
        )
    except Exception as exc:  # noqa: BLE001 -- accounting must never change the buyer's exit code
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:200]}


def main() -> int:
    started = time.monotonic()
    enable_background_priority()
    paths = RuntimePaths.resolve(require_external_runtime=False)
    with timed_step("lock_wait"):
        lock = acquire_lock(auto_buyer_lock_path(paths), wait_seconds=LOCK_WAIT_SECONDS)
    if lock is None:
        # Exit 75 so the supervisor records `skipped` and system_health counts the streak; an exit 0
        # here made every lock-wait timeout read as a completed cycle.
        print(json.dumps({"status": "skipped", "reason": "AUTO_BUYER_LOCK_BUSY"}), flush=True)
        return LOCK_BUSY_EXIT
    work_started = time.monotonic()
    try:
        eastern_date = utc_now().astimezone(ZoneInfo("America/New_York")).date().isoformat()
        live_error = None
        try:
            with timed_step("cycle"):
                result = run_auto_buyer_cycle(forecast_date=eastern_date)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            live_error = str(exc)
            result = {"live_auto_buyer": {"status": "error", "reason": live_error}}
        try:
            with timed_step("ncaab_spread_paper_trial"):
                result["ncaab_spread_paper_trial"] = run_ncaab_spread_paper_trial()
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            result["ncaab_spread_paper_trial"] = {"status": "error", "reason": str(exc)}
        try:
            with timed_step("nba_ml_v6_paper_trial"):
                result["nba_ml_v6_paper_trial"] = run_nba_ml_v6_paper_trial()
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            result["nba_ml_v6_paper_trial"] = {"status": "error", "reason": str(exc)}
        failed = (
            live_error is not None
            or result["ncaab_spread_paper_trial"]["status"] == "error"
            or result["nba_ml_v6_paper_trial"]["status"] == "error"
        )
        # After the buys, and deliberately not part of `failed`: CLV accounting only.
        if chore_done_within(auto_executor.DATA, CLOSE_CAPTURE_CHORE, CHORE_TAKEOVER_SECONDS):
            result["pretip_close_capture"] = {"status": "delegated_to_chores_worker"}
        else:
            with timed_step("pretip_close_capture"):
                result["pretip_close_capture"] = _pretip_close_capture(paths, started, work_started)
        print(json.dumps({"status": "error" if failed else "ok", **result}, default=str), flush=True)
        return 1 if failed else 0
    finally:
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
