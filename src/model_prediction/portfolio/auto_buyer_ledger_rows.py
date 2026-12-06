"""Line-level helpers for the JSONL ledger and small row classifiers.

Mechanically split out of auto_buyer_ledger.py; every name here is re-exported from
model_prediction.portfolio.auto_buyer_ledger so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import json
import os
import re
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from ..domain import parse_utc

AUTO_BUYER_UNIT_VALUE_USD = 0.50  # 1U = 50 cents

AUTO_BUYER_TERMINAL_RESULTS = frozenset({"win", "loss", "push"})

# An order POST whose outcome is unknown (quick-261125-hih B1): no exchange id, nothing known filled.
ORDER_STATE_SUBMIT_UNKNOWN = "ORDER_STATE_SUBMIT_UNKNOWN"
# Execution facts passed through to the JSONL row when the payload carries them.
_EXECUTION_PASSTHROUGH_FIELDS = (
    "requested_shares",
    "requested_cost_usd",
    "intent_id",
    "idempotency_key",
    "fallback_idempotency_key",
    "good_till_time",
    "fallback_status",
    "fallback_error",
    "fallback_verified_via",
    "cohort",
    "cohort_min_edge",
    "cohort_max_edge",
    "submitted_at_utc",
    "quote_observed_at_utc",
)

# Send and quote times a top-up merge keeps at the EARLIEST of the row's and the top-up leg's.
_TOPUP_EARLIEST_FIELDS = ("submitted_at_utc", "quote_observed_at_utc")


def _earliest_utc(*values: Any) -> str | None:
    """The earliest parseable timestamp among ``values`` as given; None when none parses."""
    parsed: list[tuple[datetime, str]] = []
    for value in values:
        if not value:
            continue
        try:
            parsed.append((parse_utc(str(value)), str(value)))
        except (TypeError, ValueError, OverflowError):
            continue
    return min(parsed, key=lambda pair: pair[0])[1] if parsed else None


class AutoBuyerLedgerWriteError(RuntimeError):
    """The live Auto-Buyer ledger could not record an order the exchange already has (B3)."""


def _is_ledger_row_line(line: bytes) -> bool:
    """Whether one ledger line parses to a row (a JSON object)."""
    try:
        return isinstance(json.loads(line.decode("utf-8").strip()), dict)
    except ValueError:  # JSONDecodeError and UnicodeDecodeError
        return False


def _scan_ledger_lines(j_path: Path) -> list[tuple[bytes, bool]]:
    """(line bytes without the terminator, is a row) for every non-blank line; [] when absent."""
    try:
        data = j_path.read_bytes()
    except FileNotFoundError:
        return []
    return [(line, _is_ledger_row_line(line)) for line in data.splitlines() if line.strip()]


def _ends_mid_line(path: Path) -> bool:
    """Whether the file's last byte is not a newline: an earlier append was cut short."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as f:
        f.seek(-1, os.SEEK_END)
        return f.read(1) != b"\n"


def _usd_to_auto_buyer_units(value_usd: float, unit_value_usd: float = AUTO_BUYER_UNIT_VALUE_USD) -> float:
    return round(float(value_usd) / float(unit_value_usd), 4)


def _is_settled_auto_buyer_record(record: dict[str, Any]) -> bool:
    return (
        str(record.get("status") or "").lower() == "settled"
        or str(record.get("result") or "").lower() in AUTO_BUYER_TERMINAL_RESULTS
    )


def is_manual_auto_buyer_record(record: dict[str, Any]) -> bool:
    """True for a hand-placed exchange position imported by ``_manual_position_rows``.

    Those rows carry no model edge (no ``edge`` key, no real line/units), so they must
    never be scored as a buyer or model win/loss. The prefix and model_id checks catch a
    row that is missing the boolean ``manual`` flag; this must NOT look at
    ``settlement_source`` or ``manual_exit_shares`` -- an operator-exited MODEL row
    (settlement_source "manual_sell") carries real model edge and is a separate class.
    """
    if record.get("manual") is True:
        return True
    if str(record.get("pick_id") or "").startswith("MANUAL-"):
        return True
    if str(record.get("order_id") or "").startswith("MANUAL-"):
        return True
    return str(record.get("model_id") or "").strip().lower() == "manual"


def is_fallback_submit_unknown(record: dict[str, Any]) -> bool:
    """An open row whose IOC-remainder (GTD fallback) POST has an unknown outcome.

    The remainder may rest or fill on the exchange, but there is no order id to reconcile it, so the
    row is neither reconciled nor a top-up-eligible partial, and settlement leaves it open. The
    operator resolves it: find the order and set ``fallback_order_id`` with ``fallback_reconciled``
    False (reconciliation selects only unreconciled rows, then takes over), or confirm none exists
    and set ``fallback_submit_unknown`` False with ``fallback_reconciled`` True. Rows written before
    the flag existed are recognised by ``fallback_status`` alone, and carry ``fallback_reconciled``
    True, so the first path must set it False explicitly. Edit between buyer runs (every 15 min).
    """
    if record.get("fallback_order_id") or str(record.get("status") or "open").lower() != "open":
        return False
    flag = record.get("fallback_submit_unknown")
    if flag is not None:
        return flag is True
    return record.get("fallback_status") == "submit_unknown"


def _probability_to_american(prob: float) -> int:
    p = max(0.01, min(0.99, float(prob)))
    if p >= 0.50:
        return round(-100.0 * p / (1.0 - p))
    return round(100.0 * (1.0 - p) / p)


def _extract_line_from_record(r: dict[str, Any]) -> float | None:
    """Extract over/under or spread line from record or market slug."""
    raw_line = r.get("line")
    if raw_line not in (None, ""):
        with suppress(ValueError, TypeError):
            return float(str(raw_line))
    slug = str(r.get("market_slug") or "")
    if not slug:
        return None
    m_pt = re.search(r"(neg-|pos-)?(\d+)pt(\d+)", slug)
    if m_pt:
        val = float(f"{m_pt.group(2)}.{m_pt.group(3)}")
        if m_pt.group(1) == "neg-":
            val = -val
        return val
    m_dot = re.search(r"(neg-|pos-)?(\d+)\.(\d+)", slug)
    if m_dot:
        val = float(f"{m_dot.group(2)}.{m_dot.group(3)}")
        if m_dot.group(1) == "neg-":
            val = -val
        return val
    parts = slug.split("-")
    if len(parts) >= 8:
        last = parts[-1]
        if last.isdigit():
            if parts[-2] == "neg":
                return -float(last)
            if parts[-2] == "pos":
                return float(last)
            return float(last)
    return None
