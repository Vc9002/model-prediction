"""The live buyer's limits, applied to a hand-placed (CLI or dashboard) BUY.

The scheduled auto-buyer sizes every live order against the saved state's per-game cap, daily spend
cap and daily net loss stop. A hand order goes through ``cli execute`` (the dashboard shells out to
the same command), which until 2026-12-11 checked only the pick's own unit cap, so one manual click
could exceed every limit the buyer keeps (ROADMAP section 2, row 3).

``manual_buy_refusal`` is the one check for that path. ``PolymarketExecutor`` calls it through its
``buy_limit_check`` hook after the live quote is verified and before the confirmation prompt, so it
sees the exchange's own start time. It counts, against the same caps the buyer reads:

* the live buyer book (``auto_buyer_ledger.jsonl``) through the buyer's own helpers, so a figure here
  is the figure the buyer acts on, unreadable values included; and
* today's hand-placed buys from the audit chain at their full requested cost (a resting limit may
  still fill, and one that was cancelled counts until the day ends: an over-count only refuses
  earlier).

Every unknown fails closed: missing or derived caps, an unreadable or stale live book, a quote with
no exchange start, a pick with no event id to key the game on.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from model_prediction.domain import parse_utc, utc_now

EASTERN = ZoneInfo("America/New_York")
# The buyer's own orders are already in its ledger; counting their audit events too would double them.
AUTO_AUTHORIZATION_TYPES = frozenset({"auto_whitelisted_model"})
# The per-game check's rounding slack, the same 10 cents the buyer allows.
GAME_CAP_SLACK_USD = 0.10


def _et_date(raw: Any) -> date | None:
    try:
        return parse_utc(str(raw or "")).astimezone(EASTERN).date()
    except (TypeError, ValueError, OverflowError):
        return None


def _money(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def manual_buys_today(events: Iterable[dict[str, Any]], today: date) -> list[dict[str, Any]]:
    """Today's (ET) hand-placed buys from audit events given newest first, as
    ``{"pick_id", "event_id", "cost_usd"}``.

    A buy counts from its ``order_intent`` (written before the POST, so a crash mid-POST or an unknown
    outcome still counts) unless a later ``order_rejected`` names that intent. Intents written before
    the intent carried ``authorization_type`` cannot be told apart from the buyer's, so for those the
    ``order_executed`` event counts instead, excluding the buyer's own authorization type. A cost that
    cannot be read counts as infinity, so no further hand buy fits that day.
    """
    rejected: set[str] = set()
    typed_intents: set[str] = set()
    buys: list[dict[str, Any]] = []
    for event in events:
        occurred = _et_date(event.get("occurred_at_utc"))
        # Newest first; one day of slack covers append-order clock skew around midnight.
        if occurred is not None and occurred < today - timedelta(days=1):
            break
        if occurred != today:
            continue
        event_type = event.get("event_type")
        payload = event.get("payload") or {}
        intent_id = str(payload.get("intent_id") or "")
        if event_type == "order_rejected":
            rejected.add(intent_id)
            continue
        if payload.get("action", "buy") != "buy":
            continue
        if event_type == "order_intent":
            authorization = payload.get("authorization_type")
            if authorization is None:
                continue
            typed_intents.add(intent_id)
            if authorization in AUTO_AUTHORIZATION_TYPES or intent_id in rejected:
                continue
            price, shares = _money(payload.get("price")), _money(payload.get("size_shares"))
            cost = price * shares if price is not None and shares is not None else math.inf
        elif event_type == "order_executed":
            # Seen before its own intent (newest first); a typed intent will count it, so skip here and
            # undo below if the intent turns out to be typed.
            if payload.get("authorization_type") in AUTO_AUTHORIZATION_TYPES:
                continue
            cost = _money(payload.get("estimated_cost_usd"))
            cost = math.inf if cost is None else cost
        else:
            continue
        buys.append(
            {
                "kind": event_type,
                "intent_id": intent_id,
                "pick_id": str(event.get("subject_id") or ""),
                "event_id": str(payload.get("event_id") or ""),
                "cost_usd": cost,
            }
        )
    # An executed event whose intent was typed is already counted by that intent.
    return [
        buy
        for buy in buys
        if not (buy["kind"] == "order_executed" and buy["intent_id"] and buy["intent_id"] in typed_intents)
    ]


def all_in_cost_usd(price: float, size_shares: float, order_type: str) -> float:
    """Shares x limit, plus the taker fee in full for a marketable (IOC) order: the buyer's live caps
    are fee-inclusive. A post-only resting order is a maker fill and pays none."""
    from model_prediction.portfolio.auto_buyer_ledger_fees import modeled_taker_fee_usd

    cost = round(price * size_shares, 2)
    if order_type == "limit_ioc":
        cost += modeled_taker_fee_usd(size_shares, price)
    return round(cost, 4)


def hand_buys_by_event(events: Iterable[dict[str, Any]], today: date) -> dict[str, float]:
    """Today's hand-buy dollars per event id (see ``manual_buys_today``). A buy with no event id
    cannot be keyed to a game and is left out here; the daily totals still count it."""
    totals: dict[str, float] = {}
    for buy in manual_buys_today(events, today):
        if buy["event_id"]:
            totals[buy["event_id"]] = totals.get(buy["event_id"], 0.0) + buy["cost_usd"]
    return totals


def hand_order_audit_path() -> Path:
    """The audit chain hand orders are written to: the CLI's ``audit_path`` (the dashboard runs the
    CLI), which is not the auto-buyer's runtime ``audit.jsonl``."""
    from model_prediction.config import audit_path, load_config

    return audit_path(load_config())


def manual_buy_refusal(
    *,
    cost_usd: float,
    pick_row: dict[str, Any],
    live_snapshot: dict[str, Any] | None,
    state: dict[str, Any],
    live_root: Path,
    audit_events: Iterable[dict[str, Any]],
) -> str | None:
    """Why this hand BUY must not be sent, or None. ``cost_usd`` is the all-in cost (fee included for
    a marketable order), the basis of the buyer's fee-inclusive live caps."""
    # Imported here: the buyer module is heavy and the CLI imports this one for every command.
    from model_prediction.portfolio.auto_buyer_ledger import (
        is_manual_auto_buyer_record,
        read_auto_buyer_ledger,
    )
    from model_prediction.portfolio.auto_executor import (
        _game_key,
        _live_buy_block,
        _live_open_exposure,
        _today_auto_buyer_totals,
    )
    from model_prediction.portfolio.auto_executor_guards import _pending_exposure, _row_filled_cost
    from model_prediction.portfolio.auto_executor_state_io import _live_cap_problem

    if not str((live_snapshot or {}).get("event_start_utc") or "").strip():
        return "the live quote carries no exchange start time, so the game cannot be confirmed pregame"
    if problem := _live_cap_problem(state):
        return problem
    daily_cap = float(state["max_daily_spend_usd"])
    game_cap = float(state["max_game_stake_usd"])
    loss_stop = abs(float(state["max_daily_loss_usd"]))
    if not math.isfinite(cost_usd) or cost_usd <= 0:
        return f"order cost {cost_usd!r} is not a positive amount"
    event_id = str(pick_row.get("event_id") or "").strip()
    if not event_id:
        return "the pick has no event id, so the per-game cap cannot be checked"

    if block := _live_buy_block(live_root):
        return block[1]
    auto_spend, net_pnl = _today_auto_buyer_totals(
        live_root,
        live_book=True,
        unreadable_spend_usd=daily_cap,
        unreadable_loss_usd=game_cap,
    )
    if not math.isfinite(net_pnl) or net_pnl <= -loss_stop:
        return f"the daily net loss stop (${loss_stop:.2f}) is reached: today's net is ${net_pnl:.2f}"

    today = utc_now().astimezone(EASTERN).date()
    manual = manual_buys_today(audit_events, today)
    manual_spend = sum(buy["cost_usd"] for buy in manual)
    spend = auto_spend + manual_spend + cost_usd
    if not math.isfinite(spend) or spend > daily_cap + 1e-9:
        return (
            f"the daily spend cap (${daily_cap:.2f}) would be exceeded: buyer ${auto_spend:.2f}, "
            f"hand orders ${manual_spend:.2f}, this order ${cost_usd:.2f}"
        )
    if state.get("loss_stop_counts_open_bets") is True:
        # The buyer's worst case: every unsettled bet loses, and so does this one. Hand orders are not
        # settled into the live book, so all of today's count as open here.
        at_risk = _live_open_exposure(live_root, unreadable_usd=game_cap) + manual_spend + cost_usd
        if not math.isfinite(at_risk) or at_risk - net_pnl > loss_stop + 1e-9:
            return f"open bets ${at_risk:.2f} could breach the daily net loss stop (${loss_stop:.2f})"

    game = _game_key(pick_row)
    auto_game = 0.0
    imported_hand = 0.0
    for row in read_auto_buyer_ledger(jsonl_path=live_root / "auto_buyer_ledger.jsonl"):
        if _game_key(row) != game:
            continue
        if is_manual_auto_buyer_record(row):
            # The exchange-position import (MANUAL- rows) and the audit chain see the same hand orders;
            # the larger of the two counts, so neither a missed import nor an outside trade hides one.
            imported_hand += _row_filled_cost(row, True, game_cap)
            continue
        pending, _unreadable = _pending_exposure(row, with_fee=True, unreadable_usd=game_cap)
        auto_game += _row_filled_cost(row, True, game_cap) + pending
    manual_game = max(imported_hand, sum(buy["cost_usd"] for buy in manual if buy["event_id"] == event_id))
    on_game = auto_game + manual_game + cost_usd
    if not math.isfinite(on_game) or on_game > game_cap + GAME_CAP_SLACK_USD:
        return (
            f"the per-game cap (${game_cap:.2f}) would be exceeded: buyer ${auto_game:.2f}, "
            f"hand orders ${manual_game:.2f}, this order ${cost_usd:.2f}"
        )
    return None


def make_manual_buy_check(audit: Any, live_root: Path | None = None) -> Callable[..., str | None]:
    """The executor hook for hand BUYs: reads the saved state and the live book at call time."""

    def check(*, ticket: Any, pick_row: dict[str, Any], live_snapshot: dict[str, Any] | None) -> str | None:
        from model_prediction.portfolio.auto_executor import DATA, load_auto_buyer_state

        cost_usd = all_in_cost_usd(ticket.price, ticket.size_shares, ticket.order_type)

        try:
            state = load_auto_buyer_state()
        except Exception as error:  # noqa: BLE001 - an unreadable state refuses, whatever the cause
            return f"the auto-buyer state could not be read ({type(error).__name__})"
        try:
            return manual_buy_refusal(
                cost_usd=cost_usd,
                pick_row=pick_row,
                live_snapshot=live_snapshot,
                state=state,
                live_root=Path(live_root or DATA),
                audit_events=audit.reversed_events(),
            )
        except Exception as error:  # noqa: BLE001 - a limit that cannot be computed refuses the order
            return f"the live buy limits could not be checked ({type(error).__name__}: {error})"

    return check
