"""Rows whose stored close must not enter a CLV pool.

The ledger rows themselves are never rewritten: every pool that averages ``probability_clv`` skips
a matching row instead, and all of the row's other metrics (record, PnL, Brier) are unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .domain import parse_utc

# Commit 9adde04e (2026-11-21T21:52:38Z) made NCAAB/NCAAF closes observe strictly after the
# decision. NCAAB closes stored before it are mostly the decision's own price: 302 of the 344 audited
# flat rows had close == entry (audit 261126-uwm WP4 MED-2), and no stored close carries its observed
# time, so the bad ones cannot be told apart from the rest. The whole pre-fix set leaves the pools.
NCAAB_PRE_CLOSE_FIX_CUTOFF_UTC = "2026-11-21T21:52:00Z"
_CUTOFF = parse_utc(NCAAB_PRE_CLOSE_FIX_CUTOFF_UTC)


def _is_ncaab(row: Mapping[str, Any]) -> bool:
    for field in ("sport", "league"):
        if str(row.get(field) or "").strip().casefold() == "ncaab":
            return True
    # Model-ledger rows carry only the model id.
    return any(
        str(row.get(field) or "").strip().casefold().startswith("ncaab-")
        for field in ("model_id", "model_version")
    )


def is_pre_fix_ncaab_close(row: Mapping[str, Any]) -> bool:
    """True for an NCAAB row settled before the close fix that still carries a stored close.

    Tier-agnostic on purpose: every matching row at the time of writing is flat, and the dashboard
    reader's rows carry no tier column. A missing or unparseable settle time is not excluded.
    """
    if not _is_ncaab(row):
        return False
    if all(row.get(field) in (None, "") for field in ("probability_clv", "closing_implied_probability")):
        return False
    settled = row.get("settled_at_utc")
    if settled in (None, ""):
        return False
    try:
        return parse_utc(str(settled)) < _CUTOFF
    except (TypeError, ValueError, OverflowError):
        return False
