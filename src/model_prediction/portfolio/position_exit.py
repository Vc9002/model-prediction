"""Guarded exits (sell / close) for held positions: live exchange positions and paper ledger rows.

Until 2026-12-11 ``sell-position`` built a synthetic pick row with no ``market_type`` or start time and
sent it through ``PolymarketExecutor.execute``, whose buy-shaped side resolver refused every such row,
so the system could not exit a live position (ROADMAP section 2, row 5). An exit is not a pick: there
is no model selection to resolve a side from. Its gate is the held position itself, read from the
account, plus the market checks a buy also passes.

Live exit gate, in order (``execute_live_exit``):

1. an explicit user command (never the buyer, never a model output);
2. a well-formed SELL ticket: whole-cent price inside (0, 1), positive size, GTC or IOC, no resting
   fallback, cost recomputed from price x size;
3. ``--execute`` (otherwise a dry run), then the Polymarket US credentials;
4. no earlier exit for the same position whose outcome is unknown (audit chain);
5. the account holds at least ``size_shares`` AVAILABLE on that slug and side (fresh account read);
6. a fresh quote: market open, quote at most ``_LIVE_QUOTE_MAXIMUM_AGE_SECONDS`` old, a readable bid;
7. pre-tip by default: the exchange's own start must be readable and in the future
   (``allow_in_play`` lifts only this check);
8. the price against the live bid: a GTC rests post-only, so it must sit above the bid; an IOC must
   be at or below the bid and at most ``EXIT_MAX_IOC_DISCOUNT`` under it, so a thin book is never
   swept far below the touch;
9. interactive confirmation with the exact order;
10. ``order_intent`` audited before the POST, then ``order_executed`` / ``order_rejected`` /
    ``order_submit_unknown``, the same events and idempotency keys as a buy.

The live ledger row is booked by settlement from the exchange's own sell trade (``manual_sell``,
the exchange's ``realizedPnl``), exactly as a hand sale is today; this module never writes the live
ledger.

Paper exit (``close_paper_position``): the same quote checks (6, 7) against the real book, a simulated
IOC fill at the live bid for the row's full size, the modeled taker fee, an audit event first, then
the paper row is settled as ``manual_sell`` with ``paper_exit`` set. Settlement treats a settled
``manual_sell`` row as final and only looks up the pick's own result for the win-loss record.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Callable
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from ..audit import AuditLog
from ..data_sources.polymarket_execute import (
    _AUDIT_ERRORS,
    _LIVE_QUOTE_MAXIMUM_AGE_SECONDS,
    KEY_ID_ENV,
    SECRET_KEY_ENV,
    ExecutionGateError,
    OrderSubmitUnknownError,
    OrderTicket,
    PolymarketExecutor,
    _idempotency_key,
)
from ..domain import iso_utc, parse_utc, utc_now
from .auto_buyer_ledger_fees import _fee_inclusive_cost, modeled_taker_fee_usd
from .auto_buyer_ledger_rows import AUTO_BUYER_UNIT_VALUE_USD, _usd_to_auto_buyer_units

EXIT_AUTHORIZATION = "live_position_exit"
# An IOC exit limit may sit at most this far under the live bid. The limit is a floor, so a lower one
# only lets the order walk deeper into the book; five cents bounds that walk on a thin NBA book.
EXIT_MAX_IOC_DISCOUNT = 0.05
PAPER_EXIT_SOURCE = "manual_sell"
_SHARE_SLACK = 1e-9


def exit_subject_id(market_slug: str, side: str) -> str:
    """The audit subject for a live exit: one per held slug and side, never a model pick id."""
    return f"live-position:{market_slug}:{side}"


# ------------------------------------------------------------------ shared quote check


def _finite(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("value")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def check_exit_quote(
    snapshot: dict[str, Any],
    side: str,
    *,
    now: datetime,
    allow_in_play: bool = False,
) -> float:
    """The live bid for ``side`` after the market checks every exit passes; raises when one fails.

    Pre-tip is judged on the exchange's own start, so a quote that carries none (or one we cannot
    read) refuses unless ``allow_in_play``: an unknown start cannot prove the game has not begun.
    """
    if side not in ("long", "short"):
        raise ExecutionGateError(f"REFUSED: unknown position side {side!r}.")
    try:
        observed_at = parse_utc(str(snapshot["observed_at_utc"]))
    except (KeyError, ValueError, OverflowError) as error:
        raise ExecutionGateError("REFUSED: live quote has no valid observed_at_utc.") from error
    if (now - observed_at).total_seconds() > _LIVE_QUOTE_MAXIMUM_AGE_SECONDS:
        raise ExecutionGateError(
            f"REFUSED: live quote is stale (older than {_LIVE_QUOTE_MAXIMUM_AGE_SECONDS}s); refresh and retry."
        )
    if snapshot.get("market_state") not in (None, "MARKET_STATE_OPEN"):
        raise ExecutionGateError(f"REFUSED: market is not open (state={snapshot.get('market_state')}).")
    if not allow_in_play:
        raw_start = snapshot.get("event_start_utc")
        try:
            start = parse_utc(str(raw_start or ""))
        except (ValueError, OverflowError) as error:
            raise ExecutionGateError(
                f"REFUSED: the quote's event start ({raw_start!r}) cannot be read, so the game may have "
                "started; pass allow_in_play to exit in play."
            ) from error
        if now >= start:
            raise ExecutionGateError(
                "REFUSED: event has already started; pass allow_in_play to exit in play."
            )
    bid = _finite((snapshot.get(side) or {}).get("bid"))
    if bid is None or not 0 < bid < 1:
        raise ExecutionGateError(f"REFUSED: no live {side} bid to exit against.")
    return bid


def _fetch_quote(live_quote: Callable[[str], dict[str, Any]] | None, slug: str) -> dict[str, Any]:
    try:
        if live_quote is None:
            from ..data_sources.polymarket_us import PolymarketUSClient

            live_quote = PolymarketUSClient().snapshot
        snapshot = live_quote(slug)
    except ExecutionGateError:
        raise
    except Exception as error:
        raise ExecutionGateError(
            f"REFUSED: could not fetch a live quote to verify this exit ({type(error).__name__})."
        ) from error
    if not isinstance(snapshot, dict):
        raise ExecutionGateError("REFUSED: live quote was not readable.")
    return snapshot


# ------------------------------------------------------------------ live exit


def _validate_exit_ticket(ticket: OrderTicket) -> None:
    if ticket.action != "sell":
        raise ExecutionGateError("REFUSED: an exit is a SELL; buys go through `execute`.")
    if ticket.authorization_type != EXIT_AUTHORIZATION:
        raise ExecutionGateError(f"REFUSED: an exit ticket must carry authorization {EXIT_AUTHORIZATION!r}.")
    if ticket.pick_id != exit_subject_id(ticket.market_slug, ticket.token_side):
        raise ExecutionGateError("REFUSED: exit ticket id does not match its market slug and side.")
    if ticket.token_side not in ("long", "short") or not ticket.market_slug:
        raise ExecutionGateError("REFUSED: an exit needs a market slug and a side (long|short).")
    if not 0 < ticket.price < 1 or not ticket.size_shares > 0:
        raise ExecutionGateError("REFUSED: exit size/price failed sanity checks.")
    if abs(ticket.price * 100 - round(ticket.price * 100)) > 1e-9:
        raise ExecutionGateError(
            f"REFUSED: limit price {ticket.price} is not a whole-cent tick; resubmit at a 0.01 increment."
        )
    if ticket.order_type not in {"limit_gtc", "limit_ioc"}:
        raise ExecutionGateError("REFUSED: an exit is a post-only GTC or a marketable IOC limit.")
    if ticket.ioc_fallback_resting:
        raise ExecutionGateError("REFUSED: the resting fallback is valid only for IOC buy orders.")
    recomputed = round(ticket.price * ticket.size_shares, 2)
    if abs(recomputed - ticket.estimated_cost_usd) > 0.01:
        raise ExecutionGateError(
            f"REFUSED: ticket estimated proceeds ${ticket.estimated_cost_usd:.2f} do not match "
            f"price * size_shares = ${recomputed:.2f}."
        )


def build_exit_ticket(
    market_slug: str, side: str, price: float, size_shares: float, *, ioc: bool
) -> OrderTicket:
    return OrderTicket(
        market_slug=market_slug,
        token_side=side,
        action="sell",
        order_type="limit_ioc" if ioc else "limit_gtc",
        price=price,
        size_shares=size_shares,
        pick_id=exit_subject_id(market_slug, side),
        estimated_cost_usd=round(price * size_shares, 2),
        maximum_cost_usd=None,
        authorization_type=EXIT_AUTHORIZATION,
    )


def unresolved_exit_event(audit: AuditLog, subject_id: str) -> dict[str, Any] | None:
    """The newest exit for this position whose outcome was never learned, else None.

    An ``order_submit_unknown``, or an ``order_intent`` with neither an ``order_executed`` nor an
    ``order_rejected`` after it (a crash mid-POST), may have left a sell working: a second exit could
    then sell shares twice. ``reversed_events`` yields newest first, so outcomes are seen before their
    intents.
    """
    settled_intents: set[str] = set()
    for event in audit.reversed_events():
        if event.get("subject_id") != subject_id:
            continue
        payload = event.get("payload") or {}
        intent_id = str(payload.get("intent_id") or "")
        event_type = event.get("event_type")
        if event_type in {"order_executed", "order_rejected"}:
            settled_intents.add(intent_id)
        elif (
            event_type == "order_submit_unknown"
            or event_type == "order_intent"
            and intent_id not in settled_intents
        ):
            return event
    return None


def held_available_shares(positions: Any, market_slug: str, side: str) -> float:
    """Shares on ``market_slug`` the account holds on ``side`` and may still sell.

    Positions are keyed by slug; the sign of the net position gives the side. ``qtyAvailable``
    excludes shares already committed to working sell orders, so a resting exit lowers it.
    """
    item = (positions or {}).get(market_slug) if isinstance(positions, dict) else None
    if not isinstance(item, dict):
        return 0.0
    net = _finite(item.get("netPositionDecimal") or item.get("netPosition")) or 0.0
    if abs(net) < _SHARE_SLACK or ("long" if net > 0 else "short") != side:
        return 0.0
    available = _finite(item.get("qtyAvailableDecimal") or item.get("qtyAvailable"))
    return abs(available) if available is not None else 0.0


def execute_live_exit(
    executor: PolymarketExecutor,
    ticket: OrderTicket,
    *,
    execute_flag: bool,
    user_command: bool,
    allow_in_play: bool = False,
    account_positions: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Sell shares of a live position the account holds, through the exit gate in the module doc."""
    if not user_command:
        raise ExecutionGateError(
            "REFUSED: an exit requires an explicit user command; the buyer and model output never sell."
        )
    _validate_exit_ticket(ticket)
    if not execute_flag:
        return {
            "status": "dry_run",
            "order": ticket.describe(),
            "note": "No --execute flag: preview only. No order was placed.",
        }
    missing = [name for name in (KEY_ID_ENV, SECRET_KEY_ENV) if not executor.environ.get(name)]
    if missing:
        raise ExecutionGateError(
            f"REFUSED: {', '.join(missing)} is not set. Real-money execution is impossible without "
            "Polymarket US API credentials; nothing was submitted."
        )
    prior = unresolved_exit_event(executor.audit, ticket.pick_id)
    if prior is not None:
        raise ExecutionGateError(
            f"REFUSED: an earlier exit for this position ({prior.get('event_type')} at "
            f"{prior.get('occurred_at_utc') or 'unknown time'}) has no known "
            "outcome; check the exchange's open orders and fills before another exit."
        )
    try:
        positions = (account_positions or executor.account_positions)()
    except ExecutionGateError:
        raise
    except Exception as error:
        raise ExecutionGateError(
            f"REFUSED: could not read the account's positions ({type(error).__name__}); nothing was sent."
        ) from error
    held = held_available_shares(positions, ticket.market_slug, ticket.token_side)
    if ticket.size_shares > held + _SHARE_SLACK:
        raise ExecutionGateError(
            f"REFUSED: the account holds {held:g} available {ticket.token_side} shares of "
            f"{ticket.market_slug}; cannot sell {ticket.size_shares:g}."
        )
    snapshot = _fetch_quote(executor._live_quote, ticket.market_slug)
    bid = check_exit_quote(snapshot, ticket.token_side, now=utc_now(), allow_in_play=allow_in_play)
    if ticket.order_type == "limit_gtc" and ticket.price <= bid + _SHARE_SLACK:
        raise ExecutionGateError(
            f"REFUSED: a resting (post-only) sell must be above the live bid {bid:.2f}; use an IOC to "
            "sell into the bid."
        )
    if ticket.order_type == "limit_ioc":
        if ticket.price > bid + _SHARE_SLACK:
            raise ExecutionGateError(
                f"REFUSED: an IOC sell at {ticket.price:.2f} is above the live bid {bid:.2f} and would not fill."
            )
        if ticket.price < bid - EXIT_MAX_IOC_DISCOUNT - _SHARE_SLACK:
            raise ExecutionGateError(
                f"REFUSED: an IOC sell limit {ticket.price:.2f} is more than {EXIT_MAX_IOC_DISCOUNT:.2f} "
                f"under the live bid {bid:.2f}."
            )
    exchange_start = None
    if not allow_in_play:
        exchange_start = parse_utc(str(snapshot["event_start_utc"]))
    answer = executor.confirm(f"{ticket.describe()} Live bid {bid:.2f}. Confirm? (Y/N): ").strip().casefold()
    if answer not in {"y", "yes"}:
        executor.audit.append(
            "order_declined",
            ticket.pick_id,
            {"market_slug": ticket.market_slug, "reason": "user_declined_confirmation", "action": "sell"},
        )
        return {"status": "declined", "note": "User declined at confirmation. No order placed."}
    intent_id = uuid.uuid4().hex
    primary_key = _idempotency_key(intent_id, "p")
    fallback_key = _idempotency_key(intent_id, "f")
    try:
        executor.audit.append(
            "order_intent",
            ticket.pick_id,
            {
                "intent_id": intent_id,
                "idempotency_key": primary_key,
                "fallback_idempotency_key": fallback_key,
                "market_slug": ticket.market_slug,
                "token_side": ticket.token_side,
                "action": "sell",
                "order_type": ticket.order_type,
                "price": ticket.price,
                "size_shares": ticket.size_shares,
                "position_exit": True,
                "verified_available_shares": held,
                "live_bid": bid,
                "allow_in_play": allow_in_play,
                "event_start_utc": snapshot.get("event_start_utc"),
                "created_at_utc": iso_utc(utc_now()),
            },
        )
    except _AUDIT_ERRORS as error:
        raise ExecutionGateError(
            f"REFUSED: could not audit the exit intent ({type(error).__name__}: {error}); nothing was sent."
        ) from error
    # The intent append can wait on the audit lock; pre-tip is re-checked after it, as a buy does.
    if exchange_start is not None and utc_now() >= exchange_start:
        with suppress(*_AUDIT_ERRORS):
            executor.audit.append(
                "order_rejected", ticket.pick_id, {"intent_id": intent_id, "error": "event started"}
            )
        raise ExecutionGateError("REFUSED: the event started while the exit intent was being audited.")
    try:
        submission = executor._submit(
            ticket,
            intent_id=intent_id,
            idempotency_key=primary_key,
            fallback_idempotency_key=fallback_key,
            live_snapshot=snapshot,
            event_start=exchange_start,
        )
    except ExecutionGateError as error:
        with suppress(*_AUDIT_ERRORS):
            executor.audit.append(
                "order_rejected", ticket.pick_id, {"intent_id": intent_id, "error": str(error)[:500]}
            )
        raise
    except OrderSubmitUnknownError as error:
        error.intent_id = intent_id
        with suppress(*_AUDIT_ERRORS):
            executor.audit.append(
                "order_submit_unknown",
                ticket.pick_id,
                {
                    "intent_id": intent_id,
                    "idempotency_key": error.idempotency_key,
                    "leg": error.leg,
                    "detail": str(error.detail)[:500],
                    "market_slug": ticket.market_slug,
                    "token_side": ticket.token_side,
                    "action": "sell",
                    "price": ticket.price,
                    "size_shares": ticket.size_shares,
                    "position_exit": True,
                },
            )
        raise
    executed = {
        "order_id": submission.get("order_id"),
        "order_ids": submission.get("order_ids") or [submission.get("order_id")],
        "market_slug": ticket.market_slug,
        "token_side": ticket.token_side,
        "action": "sell",
        "order_type": ticket.order_type,
        "price": ticket.price,
        "price_basis": "selected_outcome_probability",
        "exchange_price": submission.get("exchange_price"),
        "exchange_price_basis": "long_side_probability",
        "size_shares": ticket.size_shares,
        "estimated_proceeds_usd": round(ticket.price * ticket.size_shares, 2),
        "filled_size_shares": submission.get("filled_size_shares"),
        "authorization_type": ticket.authorization_type,
        "position_exit": True,
        "intent_id": intent_id,
        "idempotency_key": submission.get("idempotency_key"),
        "submitted_at_utc": iso_utc(utc_now()),
    }
    try:
        executor.audit.append("order_executed", ticket.pick_id, executed)
    except _AUDIT_ERRORS as error:
        # The order exists; raising would read as "refused" and invite a second exit.
        return {"status": "submitted", **submission, "audit_error": f"{type(error).__name__}: {error}"}
    return {"status": "submitted", **submission}


# ------------------------------------------------------------------ paper exit


def _find_paper_row(
    records: list[dict[str, Any]], order_id: str | None, pick_id: str | None
) -> dict[str, Any]:
    if not order_id and not pick_id:
        raise ValueError("a paper exit needs --order-id or --pick-id")
    matches = [
        r
        for r in records
        if (order_id and r.get("order_id") == order_id) or (pick_id and r.get("pick_id") == pick_id)
    ]
    if not matches:
        raise KeyError(f"no paper auto-buyer row for order_id={order_id!r} pick_id={pick_id!r}")
    open_rows = [r for r in matches if str(r.get("status") or "open").lower() == "open"]
    if len(open_rows) > 1:
        raise ExecutionGateError("REFUSED: more than one open paper row matches; name it by --order-id.")
    if not open_rows:
        raise ExecutionGateError("REFUSED: that paper position is already settled or closed.")
    return open_rows[0]


def _paper_exit_figures(row: dict[str, Any], bid: float) -> dict[str, float]:
    shares = float(row.get("shares") or 0.0)
    cost = float(row.get("cost_usd") or 0.0)
    proceeds = round(bid * shares, 4)
    exit_fee = modeled_taker_fee_usd(shares, bid)
    pnl = round(proceeds - exit_fee - _fee_inclusive_cost(row, cost), 4)
    return {"shares": shares, "proceeds_usd": proceeds, "exit_fee_usd": exit_fee, "pnl_usd": pnl}


def close_paper_position(
    ledger_path: Path,
    *,
    audit: AuditLog | None,
    order_id: str | None = None,
    pick_id: str | None = None,
    min_price: float | None = None,
    execute_flag: bool,
    user_command: bool,
    confirm: Callable[[str], str] | None = None,
    live_quote: Callable[[str], dict[str, Any]] | None = None,
    allow_in_play: bool = False,
) -> dict[str, Any]:
    """Close one open paper auto-buyer row at the live bid; the caller holds ``auto_buyer.lock``.

    The fill is an IOC at the real executable bid for the row's whole size. A partial paper exit is
    refused: settlement grades a row on its full shares (ROADMAP: "a partial hand sale is later
    graded on full shares"), so a partial close would book wrong P&L. ``min_price`` is the operator's
    limit: the close refuses when the fresh bid has fallen under it since the preview.
    """
    # Imported here: auto_buyer_ledger pulls in the ESPN client and the xlsx writer at import time.
    from .auto_buyer_ledger import _read_ledger_rows, _uses_live_auto_buyer_ledger, _write_jsonl_atomic

    if not user_command:
        raise ExecutionGateError("REFUSED: a paper exit requires an explicit user command.")
    ledger_path = Path(ledger_path)
    if _uses_live_auto_buyer_ledger(ledger_path):
        raise ExecutionGateError(
            "REFUSED: that is the live ledger; a live position exits on the exchange (sell-position "
            "without --paper) and settlement books the sale."
        )
    if not ledger_path.exists():
        raise ExecutionGateError(f"REFUSED: no paper ledger at {ledger_path}.")
    records = _read_ledger_rows(ledger_path)
    row = _find_paper_row(records, order_id, pick_id)
    if row.get("fill_known") is False or (
        row.get("fallback_order_id") and not row.get("fallback_reconciled")
    ):
        raise ExecutionGateError("REFUSED: the row's fill is not final yet; close it after it reconciles.")
    slug = str(row.get("market_slug") or "")
    side = str(row.get("token_side") or "").lower()
    if not slug or side not in ("long", "short") or not float(row.get("shares") or 0) > 0:
        raise ExecutionGateError("REFUSED: the paper row has no market slug, side or shares to close.")
    snapshot = _fetch_quote(live_quote, slug)
    bid = check_exit_quote(snapshot, side, now=utc_now(), allow_in_play=allow_in_play)
    if min_price is not None and bid < float(min_price) - _SHARE_SLACK:
        raise ExecutionGateError(
            f"REFUSED: the live bid {bid:.2f} is under your limit {float(min_price):.2f}; preview again."
        )
    shares = float(row["shares"])
    bid_size = _finite((snapshot.get(side) or {}).get("bid_size"))
    if bid_size is not None and bid_size + _SHARE_SLACK < shares:
        raise ExecutionGateError(
            f"REFUSED: the {side} bid {bid:.2f} shows {bid_size:g} shares; a full {shares:g}-share paper "
            "fill there is not real."
        )
    figures = _paper_exit_figures(row, bid)
    summary = {
        "order_id": row.get("order_id"),
        "pick_id": row.get("pick_id"),
        "market_slug": slug,
        "side": side,
        "exit_price": bid,
        **figures,
        "entry_price": row.get("entry_price"),
        "cost_usd": row.get("cost_usd"),
        "quote_observed_at_utc": snapshot.get("observed_at_utc"),
    }
    if not execute_flag:
        return {"status": "dry_run", **summary, "note": "No --execute flag: preview only. Nothing changed."}
    prompt = (
        f"PAPER close: sell {shares:g} {side} shares of {slug} at the bid {bid:.2f}. Proceeds "
        f"${figures['proceeds_usd']:.2f}, fee ${figures['exit_fee_usd']:.2f}, P&L ${figures['pnl_usd']:+.2f}. "
        "Confirm? (Y/N): "
    )
    if (confirm or input)(prompt).strip().casefold() not in {"y", "yes"}:
        return {"status": "declined", "note": "User declined at confirmation. Nothing changed."}
    now_iso = iso_utc(utc_now())
    # Audit first, then the ledger: a crash between them leaves an audited close to repeat, never an
    # unaudited ledger change.
    if audit is None:
        raise ExecutionGateError("REFUSED: a paper exit is audited; no audit log was given.")
    try:
        audit.append(
            "paper_position_exit",
            str(row.get("pick_id") or row.get("order_id")),
            {**summary, "at_utc": now_iso},
        )
    except _AUDIT_ERRORS as error:
        raise ExecutionGateError(
            f"REFUSED: could not audit the paper exit ({type(error).__name__}: {error}); nothing changed."
        ) from error
    unit_value = float(row.get("unit_value_usd") or AUTO_BUYER_UNIT_VALUE_USD)
    pnl = figures["pnl_usd"]
    row.update(
        {
            "status": "settled",
            "result": "win" if pnl > 0 else ("loss" if pnl < 0 else "push"),
            "pnl_usd": pnl,
            "pnl_units": _usd_to_auto_buyer_units(pnl, unit_value),
            "settlement_source": PAPER_EXIT_SOURCE,
            "paper_exit": True,
            "manual_exit_shares": shares,
            "exit_price": bid,
            "exit_proceeds_usd": figures["proceeds_usd"],
            "exit_fee_usd": figures["exit_fee_usd"],
            "exit_quote_observed_at_utc": snapshot.get("observed_at_utc"),
            "settled_at_utc": now_iso,
        }
    )
    _write_jsonl_atomic(ledger_path, records)
    return {"status": "closed", **summary, "result": row["result"], "settled_at_utc": now_iso}
