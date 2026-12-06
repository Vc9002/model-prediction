"""Result resolution helpers: team-name matching, scoreboard events, sold-pick grading.

Mechanically split out of auto_buyer_ledger.py; every name here is re-exported from
model_prediction.portfolio.auto_buyer_ledger so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import json
import re
from contextlib import suppress
from datetime import datetime, timedelta
from typing import Any

from ..domain import iso_utc, parse_utc
from ..esports import TITLE_SPECS as _ESPORTS_TITLE_SPECS
from ..esports import _fuzzy_match_team
from ..research_io import identity_key as _identity_key
from .auto_buyer_ledger_fees import CLV_CLOSE_MIN_SECONDS_AFTER_SEND
from .auto_buyer_ledger_rows import AUTO_BUYER_TERMINAL_RESULTS

# Reverse of esports.TITLE_SPECS[title]["polymarket_league"] -- the Auto-Buyer
# ledger's own `sport` field is written as that league string (e.g. "CS2",
# "LOL"), not the BO3 title key `finished_matches`/`teams` expect ("cs2", "lol").
ESPORTS_TITLE_BY_SPORT: dict[str, str] = {
    str(spec["polymarket_league"]): title for title, spec in _ESPORTS_TITLE_SPECS.items()
}

# How long after the start a hand-sold row's market is still asked for the pick's own outcome. A
# market not resolved a week after the start is not coming, so stop asking.
SOLD_PICK_GRADE_WINDOW = timedelta(days=7)
# Shortest gap between two such asks for one row: the public gateway shares the live buyer's rate
# limit, and settle runs every few minutes.
SOLD_PICK_RECHECK = timedelta(minutes=15)


def _resolve_esports_team(
    name: str,
    teams: dict[str, dict[str, Any]],
    team_index: dict[str, set[str]],
    manual_aliases: dict[str, str],
) -> str | None:
    key = _identity_key(name)
    if key in manual_aliases:
        alias_candidates = team_index.get(_identity_key(manual_aliases[key]))
        if alias_candidates and len(alias_candidates) == 1:
            return next(iter(alias_candidates))
    exact_candidates = team_index.get(key)
    if exact_candidates and len(exact_candidates) == 1:
        return next(iter(exact_candidates))
    return _fuzzy_match_team(name, teams, team_index)


def _normalized_team_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.casefold())


# How far an ESPN event's own tip time may sit from a ledger row's start for a reversed-orientation
# match to count as the same game. Tips move by minutes, not days; a rematch is a day or more apart.
_ESPN_REVERSED_MATCH_WINDOW = timedelta(hours=12)


def _espn_event_start(event: dict[str, Any]) -> datetime | None:
    """The ESPN event's own tz-aware start, or None when it is missing or unparseable."""
    raw = str(event.get("date") or "").strip()
    if not raw:
        return None
    try:
        event_dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return event_dt if event_dt.tzinfo is not None else None


def _espn_event_near_start(event: dict[str, Any], start_dt: datetime) -> bool:
    """True when the ESPN event's own date is within the window of ``start_dt``. Missing or
    unparseable dates are False: a reversed pairing without a time cannot be told from a rematch."""
    event_dt = _espn_event_start(event)
    if event_dt is None or start_dt.tzinfo is None:
        return False
    return abs(event_dt - start_dt) <= _ESPN_REVERSED_MATCH_WINDOW


def record_result(row: dict[str, Any]) -> str:
    """What a win-loss record counts for this row: "win", "loss", "push" or "".

    A hand-sold row's ``result`` describes the sale, so a record counts ``pick_result``, the
    pick's own final outcome; an ungraded sale is in neither W nor L. Money stays on
    ``result``/``pnl_usd``, because the sale paid what it paid.
    """
    if row.get("settlement_source") == "manual_sell":
        pick = str(row.get("pick_result") or "").lower()
        return pick if pick in AUTO_BUYER_TERMINAL_RESULTS else ""
    return str(row.get("result") or "").strip().lower()


def _resolved_market_result(m_info: dict[str, Any], token_side: str) -> str | None:
    """The bought side's outcome from a resolved gateway market, or None when it cannot be told.

    The same rule the settle pass applies to an open row: binary outcome index 0 is long and index
    1 is short; no terminal price, or a market that says it settles to fair price, is a push.
    """
    try:
        if m_info.get("status") != "MARKET_STATUS_RESOLVED" or token_side not in {"long", "short"}:
            return None
        raw_pxs = m_info.get("outcomePrices")
        prices = json.loads(raw_pxs) if isinstance(raw_pxs, str) else (raw_pxs or [])
        if len(prices) != 2:
            return None
        terminal_winners = [
            index for index, raw_price in enumerate(prices) if abs(float(raw_price) - 1.0) <= 1e-9
        ]
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    if len(terminal_winners) == 1:
        winning_side = "long" if terminal_winners[0] == 0 else "short"
        return "win" if token_side == winning_side else "loss"
    description = str(m_info.get("description") or "").lower()
    fair_terms = ("fair market price", "fair price", "last fair market price", "settle to fair")
    if not terminal_winners or any(term in description for term in fair_terms):
        return "push"
    return None


def _sold_pick_due(row: dict[str, Any], now: datetime) -> bool:
    """Whether to ask the market for a hand-sold row's pick outcome in this pass."""
    if str(row.get("pick_result") or "").lower() in AUTO_BUYER_TERMINAL_RESULTS:
        return False
    if not row.get("market_slug") or str(row.get("token_side") or "").lower() not in {"long", "short"}:
        return False
    try:
        start = parse_utc(str(row.get("event_start_utc") or ""))
    except (TypeError, ValueError, OverflowError):
        return False
    if not start <= now <= start + SOLD_PICK_GRADE_WINDOW:
        return False
    try:
        checked = parse_utc(str(row.get("pick_result_checked_at_utc") or ""))
    except (TypeError, ValueError, OverflowError):
        # Missing or unreadable counts as never asked: grading carries no money.
        return True
    return now - checked >= SOLD_PICK_RECHECK


def _clv_close_bound_utc(row: dict[str, Any]) -> str | None:
    """The earliest time a close for ``row`` may be observed after; None when it has no send time.

    Anchored like ``auto_buyer_report._buy_anchor``'s first source: the persisted send time, floored
    at the observed time of the quote that priced the order. Never the pass start
    (``executed_at_utc``), which precedes the cycle's own fresh captures. No send time means no
    close, the rule the resolver already applies to a missing decision time.
    """
    try:
        anchor = parse_utc(str(row.get("submitted_at_utc") or ""))
    except (TypeError, ValueError, OverflowError):
        return None
    with suppress(TypeError, ValueError, OverflowError):
        anchor = max(anchor, parse_utc(str(row.get("quote_observed_at_utc") or "")))
    return iso_utc(anchor + timedelta(seconds=CLV_CLOSE_MIN_SECONDS_AFTER_SEND))
