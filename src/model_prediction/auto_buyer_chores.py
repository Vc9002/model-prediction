"""Completion marks for work split out of the buyer run (operator 2026-12-05).

The buyer skips a chore only while its mark is fresh, so a chores task that is not registered or keeps
failing hands the work back to the buyer. A chores run hung inside the live settle holds
auto_buyer_live.lock until its supervisor timeout, as a hung buyer settle did. An unreadable or
future-dated mark reads as stale.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from .domain import iso_utc, parse_utc, utc_now

LIVE_SETTLE_CHORE = "live_settle"
CLOSE_CAPTURE_CHORE = "close_capture"
PAPER_SETTLE_CHORE = "paper_settle"
# One missed 5-minute chores run: past this the buyer does the work itself. Kept short because the live
# daily loss stop reads settled P&L, and an early takeover only repeats a settle under the same lock.
CHORE_TAKEOVER_SECONDS = 420.0
PAPER_SETTLE_INTERVAL_SECONDS = 1800.0

_logger = logging.getLogger(__name__)


def _mark_path(data_root: Path | str, name: str) -> Path:
    return Path(data_root) / "logs" / f"auto_buyer_chore_{name}.json"


def mark_chore_done(data_root: Path | str, name: str, *, now: datetime | None = None) -> None:
    """Record that ``name`` finished at ``now`` (default: just now). A failed write only repeats the work."""
    path = _mark_path(data_root, name)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        stamp = iso_utc(now if now is not None else utc_now())
        temporary.write_text(json.dumps({"finished_at_utc": stamp}), encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        _logger.warning("Could not record the %s chore", name, exc_info=True)


def chore_done_since(
    data_root: Path | str, name: str, since: datetime, *, now: datetime | None = None
) -> bool:
    """True when the mark falls between ``since`` and ``now``.

    A clock boundary (a slot start, midnight) rather than an age: a skipped run cannot drift the cadence,
    and a test can pass both ends. Unreadable and future-dated marks read as not done, like above.
    """
    try:
        payload = json.loads(_mark_path(data_root, name).read_text(encoding="utf-8"))
        finished = parse_utc(str(payload["finished_at_utc"]))
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False
    return since <= finished <= (now if now is not None else utc_now())


def chore_done_within(data_root: Path | str, name: str, seconds: float) -> bool:
    try:
        payload = json.loads(_mark_path(data_root, name).read_text(encoding="utf-8"))
        age = (utc_now() - parse_utc(str(payload["finished_at_utc"]))).total_seconds()
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False
    return 0.0 <= age <= seconds


def settle_paper_if_due(paper_root: Path | str, settle: Callable[[], Any]) -> bool:
    """Run ``settle`` at most once per interval, shared by the buyer and the paper trials. True when it
    ran. Marked only when it returns something other than False; an exception propagates unmarked."""
    if chore_done_within(paper_root, PAPER_SETTLE_CHORE, PAPER_SETTLE_INTERVAL_SECONDS):
        return False
    if settle() is not False:
        mark_chore_done(paper_root, PAPER_SETTLE_CHORE)
    return True
