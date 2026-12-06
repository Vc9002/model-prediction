"""Resting-fallback order helpers used by the pending-order reconciler.

Mechanically split out of auto_buyer_ledger.py; every name here is re-exported from
model_prediction.portfolio.auto_buyer_ledger so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

_TERMINAL_ORDER_STATES = frozenset(
    {
        "ORDER_STATE_FILLED",
        "ORDER_STATE_CANCELED",
        "ORDER_STATE_EXPIRED",
        "ORDER_STATE_REJECTED",
    }
)


def _resting_edge_window(row: dict[str, Any]) -> tuple[float, float | None, bool]:
    """(min_edge, max_edge, max_is_exclusive) a resting remainder must stay inside.

    A cohort buy records its own window on the row: the global 3.5% floor would keep a live-cohort
    remainder resting at 3.5-5% edge, below anything the cohort is allowed to buy. Rows without it
    (legacy whitelist buys) keep the global state window.
    """
    cohort_min = row.get("cohort_min_edge")
    if cohort_min is not None:
        try:
            cohort_max = row.get("cohort_max_edge")
            return float(cohort_min), (float(cohort_max) if cohort_max is not None else None), True
        except (TypeError, ValueError):
            pass
    try:
        from .auto_executor import load_auto_buyer_state

        st = load_auto_buyer_state()
        return float(st.get("min_edge", 0.035)), float(st.get("max_edge", 0.20)), False
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return 0.035, 0.20, False


def _is_resting_fallback_leg(row: dict[str, Any]) -> bool:
    """Whether ``fallback_order_id`` names a resting GTD remainder (cancellable), rather than an IOC
    whose fill is unknown: a primary's own id, or a merged top-up's IOC (``fallback_is_topup_ioc``)."""
    fid = row.get("fallback_order_id")
    if not fid or str(fid) == str(row.get("order_id") or ""):
        return False
    return row.get("fallback_is_topup_ioc") is not True


def _snapshot_cum_quantity(order: dict[str, Any]) -> float | None:
    """The order read-back's filled quantity, ``None`` when it is present but unreadable.

    Only a missing field or a blank string is the readable zero it always was. A present value that
    does not parse (the string 'abc', a dict or list, an int too big for a float) or is not finite is
    an UNKNOWN fill: read as zero it voided a terminal row that may hold shares, and an overflowing one
    raised out of the reconcile loop before the ledger write, losing every pass. The same present-versus-
    absent rule as ``fill_quantity`` in polymarket_execute, with one deliberate asymmetry: at submit a
    FILLED order with an unreadable count means the requested quantity (the exchange said filled), while
    here a terminal order with an unreadable count stays unreconciled for a person to resolve, because
    restating shares needs a real number.
    """
    raw = order.get("cum_quantity")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return 0.0
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value):
        return None
    return max(0.0, value)


def _cancel_by_id(
    executor: Any,
    order_id: str,
    market_slug: str | None,
    stop_before: Callable[[], bool] | None = None,
) -> None:
    """Cancel one order by id. Never a cancel-all: the account may hold manual orders.

    ``stop_before`` is handed on only when the slug is unknown, the one case where the executor makes
    a second (lookup) call behind the caller's single deadline check.
    """
    extra = {"stop_before": stop_before} if stop_before is not None and not market_slug else {}
    # One call: a TypeError retry re-sent the cancel without its slug whenever the executor raised a
    # TypeError of its own. Every caller already catches TypeError and records the failure.
    executor.cancel(order_id, user_command=True, market_slug=market_slug, **extra)


# (flag reconcile stamps, marker only the cycle sets once it has alarmed) -> summary key
_LEDGER_ALARM_FLAGS = (
    ("fill_unreadable_at_utc", "fill_unreadable_alarmed_at_utc", "fill_unreadable"),
    ("cancel_abandoned_at_utc", "cancel_abandoned_alarmed_at_utc", "cancel_abandoned"),
)
