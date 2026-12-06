"""Pure refusal gates and ledger-row accounting helpers used while sizing and ordering buys.

Mechanically split out of auto_executor.py; every name here is re-exported from
model_prediction.portfolio.auto_executor so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Any

from model_prediction.domain import iso_utc, parse_utc
from model_prediction.polymarket_matching import TIP_TIME_TOLERANCE_SECONDS
from model_prediction.portfolio.auto_buyer_ledger import (
    is_fallback_submit_unknown,
    row_fee_usd,
    taker_fee_per_share,
)
from model_prediction.portfolio.auto_executor_cohorts import _auto_buyer_sport_market
from model_prediction.portfolio.auto_executor_constants import (
    ISOLATED_TRIAL_ORDER_PREFIXES,
    LIVE_SERVED_IS_RAW_METHODS,
    OLDER_ROW_MIN_GAP_SECONDS,
)

logger = logging.getLogger("model_prediction.auto_executor")


def _parse_input_flag(value: Any) -> bool | None:
    """Tri-state parse: the ledger stores these flags as the strings "True"/"False"."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower() if value is not None else ""
    if text in ("true", "1"):
        return True
    if text in ("false", "0"):
        return False
    return None


def _has_unqualified_inputs(row: dict[str, Any], ledger_flags: dict[str, dict[str, bool]] | None) -> bool:
    """True when the forecast itself flagged this pick's inputs as not qualified.

    Explicit flags only: a pick whose model publishes no such flag is not
    blocked. Totals additionally need verified pregame weather, matching the
    Main ledger's ``pregame_weather_unverified`` rejection. When the ledger is
    unreadable, NFL spread/total picks fail closed because every one of them
    carries the flag.
    """
    sport, market = _auto_buyer_sport_market(row)
    stored = (ledger_flags or {}).get(str(row.get("pick_id") or ""), {})

    def flag(name: str) -> bool | None:
        own = _parse_input_flag(row.get(name))
        return own if own is not None else stored.get(name)

    if flag("input_qualified") is False:
        return True
    if market == "total" and flag("weather_inputs_verified") is False:
        return True
    return (
        ledger_flags is None
        and sport == "nfl"
        and market in ("spread", "total")
        and flag("input_qualified") is None
    )


def _live_calibration_refusal(row: dict[str, Any], stored: list[dict[str, Any]] | None) -> str | None:
    """Why a live row's ``model_probability`` may not be the raw model output (B7), or None.

    The NCAAB forward calibrates inside the forecast and saves the served value as
    ``model_probability``, so ``calibrate_for_serving`` in the buyer only ever sees that already
    served number. A live cohort's edge window was approved on raw probabilities: refuse a
    non-identity method in any copy, any raw value that differs from the served one, and a row
    whose raw value cannot be found at all. ``LIVE_SERVED_IS_RAW_METHODS`` is the one exemption,
    keyed on the row's own model id (never one found only in a stored copy).
    """
    model_id = str(row.get("model_id") or row.get("model_version") or "").strip().lower()
    served_is_raw_method = LIVE_SERVED_IS_RAW_METHODS.get(model_id)
    copies = [row, *(stored or [])]
    for copy in copies:
        method = str(copy.get("calibration_method") or "").strip()
        if method and method.lower() not in ("identity", served_is_raw_method):
            return f"calibration_method {method}"
    try:
        served = float(row.get("model_probability"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "model_probability unreadable"
    if not math.isfinite(served):
        return "model_probability unreadable"
    # The column copy is only raw evidence once some copy actually carries the exempt method; a copy with
    # no method at all is an unlabelled row, not a v10 forecast, and needs a real raw like any model.
    exempt_method_seen = served_is_raw_method is not None and any(
        str(copy.get("calibration_method") or "").strip().lower() == served_is_raw_method for copy in copies
    )
    found_raw = False
    for copy in copies:
        for key in ("model_probability_raw", "column_model_probability"):
            value = copy.get(key)
            if value in (None, ""):
                continue
            try:
                raw = float(value)
            except (TypeError, ValueError):
                return f"{key} unreadable"
            if not math.isfinite(raw) or abs(raw - served) > 1e-6:
                return f"{key} {raw} differs from served {served}"
            # A column that reached here is finite and equals the served value.
            found_raw = (
                found_raw
                or key == "model_probability_raw"
                or (key == "column_model_probability" and exempt_method_seen)
            )
    if not found_raw:
        return "model_probability_raw missing"
    return None


class LiveAutoBuyerAlarm(RuntimeError):
    """A live pass raised an alarm (unknown order, unrecorded order, ...). Raised by
    ``run_auto_buyer_cycle`` after state and history are saved, so the scheduled run is marked
    failed; ``run_summary`` is the cycle's full summary."""

    def __init__(self, message: str, *, run_summary: dict[str, Any], alarms: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.run_summary = run_summary
        self.alarms = alarms


def _pending_exposure_cost(
    row: dict[str, Any], *, with_fee: bool = False, unreadable_usd: float = math.inf
) -> float:
    """``_pending_exposure`` without the unreadable flag; see there."""
    return _pending_exposure(row, with_fee=with_fee, unreadable_usd=unreadable_usd)[0]


def _pending_exposure(
    row: dict[str, Any], *, with_fee: bool = False, unreadable_usd: float = math.inf
) -> tuple[float, bool]:
    """(dollars an open order of this row may still add on the exchange beyond its recorded fill, whether
    an unreadable field made that figure ``unreadable_usd``).

    One helper for the daily cap, the per-game cap and the pending-orders check (C6), so none of
    them double-counts: reconcile folds a resting fallback's partial fill into ``cost_usd`` (and
    ``fallback_filled_shares``), and an unknown-fill primary's into ``shares``, so only the unfilled
    remainder is still pending. An open unknown submission counts its full requested cost and an
    unknown fallback leg its remainder: either may exist on the exchange. ``with_fee`` (the live
    book's fee-inclusive caps) adds the modeled taker fee of the pending shares, the same fee the
    order was sized with, so a game sized to its $25 cap reads as full while its order rests.

    A field the branch needs that is present but not a finite number (NaN, garbage text, an overflowing
    int) makes the order's size unknowable, and an order that may be live must never read as 0: the row
    then counts ``unreadable_usd`` (callers pass the cap they enforce; infinity refuses outright) and the
    flag is True. An absent or falsy field stays the 0.0 it always was, and readable rows are unchanged.
    """
    price = _readable_money(row.get("entry_price"))  # None: present but unreadable
    try:
        if row.get("submit_unknown") is True:
            if str(row.get("status") or "open").lower() != "open":
                return 0.0, False
            requested = _readable_money(row.get("requested_cost_usd"))
            if requested is None:
                return unreadable_usd, True
            cost = requested
        elif is_fallback_submit_unknown(row):
            resting = _readable_money(row.get("fallback_resting_shares"))
            if resting is None or price is None:
                return unreadable_usd, True
            cost = resting * price
        elif not row.get("fallback_order_id") or row.get("fallback_reconciled"):
            return 0.0, False
        else:
            resting = _readable_money(row.get("fallback_resting_shares"))
            # An unknown-fill primary: reconcile restates its fills into ``shares``.
            own = str(row.get("fallback_order_id")) == str(row.get("order_id") or "")
            filled = _readable_money(row.get("shares" if own else "fallback_filled_shares"))
            if resting is None or filled is None or price is None:
                return unreadable_usd, True
            cost = max(0.0, resting - filled) * price
        if with_fee and (price is None or price > 0):
            if price is None:
                return unreadable_usd, True
            cost += cost / price * taker_fee_per_share(price)
    except (TypeError, ValueError, OverflowError):
        return unreadable_usd, True
    if not math.isfinite(cost):
        return unreadable_usd, True
    return (cost if cost > 0 else 0.0), False


def _tip_time_refusal(row_start: datetime, exchange_start_raw: Any, now: datetime) -> str | None:
    """Why a live buy must not go out on these two start times, or None when they agree and neither
    has passed. A snapshot with no parseable start refuses (every NCAAB snapshot row carries one)."""
    try:
        exchange_start = parse_utc(str(exchange_start_raw or ""))
    except (TypeError, ValueError, OverflowError):
        return "exchange snapshot has no event start; tip time unverified"
    gap = abs((exchange_start - row_start).total_seconds())
    if gap > TIP_TIME_TOLERANCE_SECONDS:
        return (
            f"tip time mismatch: row {iso_utc(row_start)} vs exchange {iso_utc(exchange_start)} "
            f"({gap / 60:.1f} min)"
        )
    if now >= min(row_start, exchange_start):
        return f"event started at {iso_utc(min(row_start, exchange_start))} (earlier of row and exchange)"
    return None


def _warn_unreadable_row_counted(
    row: dict[str, Any], field: str, counted_toward: str, named: list[str] | None = None
) -> None:
    """Name the row whose unreadable field is being counted, so a tightened cap is traceable to
    its cause instead of surfacing only as a bare budget or loss-breaker refusal. ``named`` also
    collects ``pick_id (field)`` for the caller's skip-log detail."""
    logger.warning(
        "ledger row %s has an unreadable %s; counting it toward today's %s",
        row.get("pick_id"),
        field,
        counted_toward,
    )
    if named is not None:
        named.append(f"{row.get('pick_id')} ({field})")


def _readable_money(raw: Any) -> float | None:
    """A ledger dollar amount: an absent or falsy value is the 0.0 it always was, ``None`` means the
    value is present but not a finite number (garbage text, a dict, an int too big for a float, NaN or
    inf), which no cap may read as zero."""
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _cap_or_inf(cap: Any) -> float:
    """A configured dollar cap as the amount an unreadable ledger value counts for: the cap itself, or
    infinity (refuse outright) when it is missing, not a number, negative or not finite."""
    try:
        value = float(cap)
    except (TypeError, ValueError, OverflowError):
        return math.inf
    return value if math.isfinite(value) and value >= 0 else math.inf


def _unreadable_game_detail(names: list[str]) -> str:
    return f"game cap counted rows with an unreadable amount at the cap: {', '.join(names[:10])}"


def _row_filled_cost(row: dict[str, Any], fee_in_caps: bool, unreadable_usd: float) -> float:
    """The row's filled cost for the per-game cap: ``cost_usd`` (plus its fee on the live book).

    A ``cost_usd`` that is present but not a finite number counts as ``unreadable_usd`` (the per-game
    cap), so the game reads as full: NaN made the row's exposure ``nan > 0`` False and dropped the game
    from the cap, and garbage text or an overflowing int raised out of the whole pass. Readable values
    are the sum they always were.
    """
    cost = _readable_money(row.get("cost_usd"))
    if cost is None:
        logger.warning(
            "ledger row %s has an unreadable cost_usd; counting it as %.2f toward its game's cap",
            row.get("pick_id"),
            unreadable_usd,
        )
        return unreadable_usd
    return cost + (row_fee_usd(row) if fee_in_caps else 0.0)


def _is_isolated_trial_row(row: dict[str, Any]) -> bool:
    """A paper row owned by an isolated trial, which no other paper book counts."""
    return str(row.get("order_id") or "").startswith(ISOLATED_TRIAL_ORDER_PREFIXES)


def _is_explicit_zero(value: Any) -> bool:
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _money_or_none(value: Any) -> float | None:
    """A ledger dollar field: empty counts as zero; text or a non-finite number is unreadable."""
    try:
        number = float(value or 0.0)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _merge_auto_buyer_pick_sources(*sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate tier copies without collapsing distinct event contracts."""
    seen: set[Any] = set()
    merged: list[dict[str, Any]] = []
    for source in sources:
        for pick in source:
            pick_id = str(pick.get("pick_id") or "")
            event_id = str(pick.get("event_id") or f"{pick.get('away_team')}@{pick.get('home_team')}")
            selection = str(pick.get("selection") or "").lower()
            model = str(pick.get("model_id") or pick.get("model_version") or "")
            market = str(pick.get("market_type") or "").lower()
            line = "" if pick.get("line") is None else str(pick["line"])
            key = (event_id, market, line, selection, model) if event_id and selection else pick_id
            if key in seen:
                continue
            seen.add(key)
            merged.append(pick)
    return merged


def _older_open_duplicate_ids(picks: list[dict[str, Any]]) -> set[str]:
    """Pick ids of open rows that have a newer open row of the same (model, event, market).

    Normally a slot holds one open row. Two exist only transiently, while the pre-tip re-price has
    written a replacement and not yet retired the old row (or after a crash between the two); the
    buyer must then act on the newest row, whatever the sort order of the ids. A slot with an
    unreadable created_at_utc is left alone: with no order to trust nothing is skipped.
    """
    slots: dict[tuple[str, str, str], list[tuple[float | None, str]]] = {}
    for row in picks:
        if row.get("status") != "open":
            continue
        slot = (
            str(row.get("model_id") or row.get("model_version") or ""),
            str(row.get("event_id") or ""),
            str(row.get("market_type") or "").lower(),
        )
        if not slot[1]:
            continue
        try:
            created: float | None = parse_utc(str(row.get("created_at_utc") or "")).timestamp()
        except (TypeError, ValueError, OverflowError):
            created = None
        slots.setdefault(slot, []).append((created, str(row.get("pick_id") or "")))
    older: set[str] = set()
    for members in slots.values():
        if len(members) < 2 or any(created is None for created, _pid in members):
            continue
        newest = max(members, key=lambda item: (item[0] or 0.0, item[1]))
        # Rows written by one run share a slot within seconds and keep the buyer's start order; only a
        # row written a clear step earlier (a re-price lands minutes after the daily's row) is stale.
        older.update(
            pid
            for created, pid in members
            if (created, pid) != newest and (newest[0] or 0.0) - (created or 0.0) > OLDER_ROW_MIN_GAP_SECONDS
        )
    return older


def _auto_buyer_start_order(row: dict[str, Any]) -> tuple[float, str]:
    """Spend the cycle's budget on earlier games before later ones."""
    try:
        start = parse_utc(str(row.get("event_start_utc") or ""))
        timestamp = start.timestamp()
    except (TypeError, ValueError, OverflowError):
        timestamp = float("inf")
    return timestamp, str(row.get("pick_id") or "")


class BoughtIndexUnavailableError(RuntimeError):
    """Raised when one or more of ``_build_bought_index``'s dedup sources
    could not be read this cycle. A partial index would make an already-
    bought position look unbought to ``_is_already_bought``, so the caller
    must treat the whole cycle as blocked (fail-closed, across every sport)
    rather than trust an incomplete result.
    """
