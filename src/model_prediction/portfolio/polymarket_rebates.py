"""Polymarket US taker-fee rebates: an account-level record of what the exchange credited.

A rebate is paid to the account, not to an order, so it stays out of the Auto-Buyer ledger: no pick
P&L, cost, daily spend, cap or loss stop reads this file. The rebate rate and the program dates are
deliberately not encoded; a row is whatever the exchange credited, keyed on its transaction id.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any

from ..daily_lock import acquire_lock, release_lock
from ..domain import iso_utc, utc_now
from ..runtime_paths import RuntimePaths
from ..xlsx_ledger import _replace_with_retry

__all__ = [
    "REBATES_FILE_NAME",
    "account_rebates_path",
    "parse_rebate_credit",
    "read_fee_rebates",
    "record_fee_rebates",
    "record_snapshot_fee_rebates",
    "total_fee_rebates_usd",
]

logger = logging.getLogger(__name__)

REBATES_FILE_NAME = "polymarket_rebates.jsonl"
_REBATE_ACTIVITY_TYPE = "ACTIVITY_TYPE_TAKER_FEE_REBATE"
_COMPLETED_STATUS = "ACCOUNT_BALANCE_CHANGE_STATUS_COMPLETED"
# Short on purpose: settlement runs under the live-book lock, and a credit skipped here is still in
# the next settlement's activity feed.
_LOCK_WAIT_SECONDS = 5.0


def account_rebates_path(ledger_root: Path | str | None = None) -> Path:
    """``polymarket_rebates.jsonl`` beside the live Auto-Buyer ledger.

    ``ledger_root`` is the directory settlement resolved its ledger to; a paper root maps back to its
    parent because the money is the account's. Without one it is the runtime root.
    """
    if ledger_root is None:
        return RuntimePaths.resolve().runtime_root / REBATES_FILE_NAME
    root = Path(ledger_root)
    if root.name == "paper_auto_buyer":
        root = root.parent
    return root / REBATES_FILE_NAME


def _positive_amount(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        amount = float(value)
    except (ValueError, OverflowError):
        return None
    return amount if math.isfinite(amount) and amount > 0 else None


def parse_rebate_credit(activity: Any) -> dict[str, Any] | None:
    """The record for one completed USD rebate credit; None for anything else or unexpected."""
    if not isinstance(activity, dict) or activity.get("type") != _REBATE_ACTIVITY_TYPE:
        return None
    change = activity.get("accountBalanceChange")
    if not isinstance(change, dict) or change.get("status") != _COMPLETED_STATUS:
        return None
    transaction_id = change.get("transactionId")
    money = change.get("amount")
    if not isinstance(transaction_id, str) or not transaction_id.strip() or not isinstance(money, dict):
        return None
    amount = _positive_amount(money.get("value"))
    if amount is None or money.get("currency") != "USD":
        return None
    return {
        "transaction_id": transaction_id.strip(),
        "type": _REBATE_ACTIVITY_TYPE,
        "status": _COMPLETED_STATUS,
        "amount_usd": amount,
        "currency": "USD",
        "create_time_utc": str(change.get("createTime") or ""),
        "update_time_utc": str(change.get("updateTime") or ""),
    }


def _parse_rows(raw: bytes) -> dict[str, dict[str, Any]]:
    """Recorded credits by transaction id. An unreadable line is skipped here and kept on disk."""
    rows: dict[str, dict[str, Any]] = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line.decode("utf-8"))
        except ValueError:
            row = None
        transaction_id = row.get("transaction_id") if isinstance(row, dict) else None
        if not isinstance(transaction_id, str) or _positive_amount(row.get("amount_usd")) is None:
            logger.warning("Skipping an unreadable line in %s", REBATES_FILE_NAME)
            continue
        rows.setdefault(transaction_id, row)
    return rows


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return b""


def read_fee_rebates(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Every recorded rebate credit, one per transaction id. Raises OSError if the file is unreadable."""
    target = Path(path) if path is not None else account_rebates_path()
    return list(_parse_rows(_read_bytes(target)).values())


def total_fee_rebates_usd(path: Path | str | None = None) -> float:
    return round(sum(float(row["amount_usd"]) for row in read_fee_rebates(path)), 2)


def record_fee_rebates(activities: Any, path: Path | str) -> int:
    """Append the rebate credits in ``activities`` that ``path`` does not hold yet; returns how many.

    The write is a whole-file atomic replace under a sidecar lock, so concurrent settlements neither
    duplicate a credit nor leave a torn line. Existing bytes are carried over untouched.
    """
    credits: dict[str, dict[str, Any]] = {}
    for activity in activities if isinstance(activities, list) else []:
        credit = parse_rebate_credit(activity)
        if credit is not None:
            credits.setdefault(credit["transaction_id"], credit)
    if not credits:
        return 0
    target = Path(path)
    # Unlocked look first: nearly every settlement sees only credits it already recorded.
    if credits.keys() <= _parse_rows(_read_bytes(target)).keys():
        return 0

    target.parent.mkdir(parents=True, exist_ok=True)
    handle = acquire_lock(target.with_name(f"{target.name}.lock"), wait_seconds=_LOCK_WAIT_SECONDS)
    if handle is None:
        logger.warning("Fee rebates not recorded: %s is locked; the next settlement retries", target.name)
        return 0
    try:
        existing = _read_bytes(target)
        known = _parse_rows(existing)
        recorded_at = iso_utc(utc_now())
        new = [
            {**credit, "recorded_at_utc": recorded_at}
            for transaction_id, credit in credits.items()
            if transaction_id not in known
        ]
        if not new:
            return 0
        if existing and not existing.endswith(b"\n"):
            existing += b"\n"
        added = b"".join(json.dumps(row, sort_keys=True).encode("utf-8") + b"\n" for row in new)
        tmp_path = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        with tmp_path.open("wb") as stream:
            stream.write(existing + added)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_with_retry(str(tmp_path), target)
        return len(new)
    finally:
        release_lock(handle)


def record_snapshot_fee_rebates(snapshot: Any, ledger_root: Path | str) -> int:
    """Settlement's entry point: record the credits in an already-fetched portfolio snapshot.

    Never raises. This is bookkeeping beside a real-money settlement, which must go on regardless.
    """
    try:
        return record_fee_rebates(snapshot.get("activities"), account_rebates_path(ledger_root))
    except Exception:
        logger.warning("Failed to record Polymarket fee rebates", exc_info=True)
        return 0
