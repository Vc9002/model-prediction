"""Exchange-side reconstruction: positions, fills, sales and manual-position rows.

Mechanically split out of auto_buyer_ledger.py; every name here is re-exported from
model_prediction.portfolio.auto_buyer_ledger so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import json
import math
import re
from contextlib import suppress
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ..domain import parse_utc
from .auto_buyer_ledger_fees import (
    _MAX_PLAUSIBLE_FEE_PER_SHARE,
    _fee_inclusive_cost,
    _refresh_fee_fields,
    _true_up_fee_from_position_cost,
    row_fee_usd,
)


def _exchange_position_resolutions(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Index exchange position resolutions by slug with authoritative winner.

    Polymarket supplies the winning LONG/SHORT side in ``positionResolution.side``.
    Its before/after ``realized`` values can both be zero even for a full loss,
    so zero realized delta is not evidence of a push.
    """
    resolutions: dict[str, dict[str, Any]] = {}
    for activity in snapshot.get("activities", []):
        if activity.get("type") != "ACTIVITY_TYPE_POSITION_RESOLUTION":
            continue
        details = activity.get("positionResolution") or {}
        before = details.get("beforePosition") or {}
        after = details.get("afterPosition") or {}
        metadata = before.get("marketMetadata") or after.get("marketMetadata") or {}
        slug = metadata.get("slug") or details.get("marketSlug")
        if not slug:
            continue

        def amount(value: Any) -> float | None:
            if isinstance(value, dict):
                value = value.get("value")
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        before_realized = amount(before.get("realized"))
        after_realized = amount(after.get("realized"))
        realized_delta = after_realized
        if before_realized is not None and after_realized is not None:
            realized_delta = round(after_realized - before_realized, 6)
        resolution_side = str(details.get("side") or "").removeprefix("POSITION_RESOLUTION_SIDE_").lower()
        resolutions[str(slug)] = {
            "realized_usd": realized_delta,
            "winning_side": resolution_side if resolution_side in {"long", "short"} else None,
            "position_cost_usd": amount(before.get("cost")),
            "position_quantity": amount(before.get("netPositionDecimal") or before.get("netPosition")),
            "update_time": details.get("updateTime"),
            "winning_outcome": metadata.get("outcome"),
        }
    return resolutions


def _traded_at_or_after(trade: dict[str, Any], bound: datetime) -> bool:
    """Whether the trade is dated at or after ``bound``; an undated trade is not. The earlier of its
    two stamps counts, so a later update cannot carry an old trade past the bound."""
    times: list[datetime] = []
    for key in ("createTime", "updateTime"):
        with suppress(TypeError, ValueError, OverflowError):
            times.append(parse_utc(str(trade.get(key) or "")))
    try:
        return bool(times) and min(times) >= bound
    except TypeError:  # a stamp without a zone cannot be ordered against ours
        return False


def _exchange_sell_trades(
    snapshot: dict[str, Any], not_before: datetime | None = None
) -> dict[str, dict[str, Any]]:
    """Index exchange position-closing trades by slug, totalled across fills.

    ``not_before`` leaves out trades dated earlier (see ``_exchange_row_sales``).

    A position closed by selling out of it (manually, before the market resolves)
    never produces an ACTIVITY_TYPE_POSITION_RESOLUTION -- it just stops existing
    as an open position. Without this, such a row stays "pending" forever, no
    matter how many settlement passes run, because nothing else in the activity
    feed ever tells us what happened to it. Polymarket's own trade record already
    carries an authoritative ``realizedPnl`` for the sell, so that's used directly
    rather than re-deriving P&L from buy/sell prices ourselves.
    """

    def amount(value: Any) -> float | None:
        if isinstance(value, dict):
            value = value.get("value")
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    sells: dict[str, dict[str, Any]] = {}
    notional: dict[str, float] = {}
    for activity in snapshot.get("activities", []):
        if activity.get("type") != "ACTIVITY_TYPE_TRADE":
            continue
        trade = activity.get("trade") or {}
        if not_before is not None and not _traded_at_or_after(trade, not_before):
            continue
        # A trade record carries both counterparties' orders; ``isAggressor`` says which
        # one is ours. A resting limit sell is filled as the PASSIVE side, with someone
        # else's BUY as the aggressor -- reading only the aggressor order missed every
        # such exit and left the row pending (order DMKMWVEG14ET, 2026-11-10).
        own_key = "passiveExecution" if trade.get("isAggressor") is False else "aggressorExecution"
        own_order = (trade.get(own_key) or {}).get("order") or {}
        # Order SIDE is quoted in the long token, so it cannot tell an exit from an
        # entry: opening a short is ORDER_SIDE_SELL and closing one is ORDER_SIDE_BUY.
        # Only the intent says which. Side-only matching left both 2026-11-11 short
        # exits (orders DNAJQQWG13YB, DNAHTZXG13ZK) pending after they were sold.
        intent = str(own_order.get("intent") or "")
        if intent:
            if intent not in {"ORDER_INTENT_SELL_LONG", "ORDER_INTENT_SELL_SHORT"}:
                continue
        elif str(own_order.get("side") or "") != "ORDER_SIDE_SELL":
            continue
        slug = trade.get("marketSlug") or (own_order.get("marketMetadata") or {}).get("slug")
        if not slug:
            continue
        realized = amount(trade.get("realizedPnl"))
        if realized is None:
            continue
        price = amount(trade.get("price"))
        if price is None:
            price = amount(own_order.get("price"))
        if price is not None and intent == "ORDER_INTENT_SELL_SHORT":
            price = 1.0 - price
        shares = amount(trade.get("qtyDecimal")) or amount(trade.get("qty")) or 0.0
        update_time = str(trade.get("updateTime") or trade.get("createTime") or "")
        # One exit order routinely fills in several trades; keeping only the latest
        # reported a fraction of the realized P&L as if it were the whole exit.
        key = str(slug)
        entry = sells.setdefault(
            key, {"realized_pnl_usd": 0.0, "sell_price": None, "shares_sold": 0.0, "update_time": ""}
        )
        entry["realized_pnl_usd"] = round(entry["realized_pnl_usd"] + realized, 6)
        entry["shares_sold"] = round(entry["shares_sold"] + shares, 6)
        if price is not None:
            notional[key] = notional.get(key, 0.0) + price * shares
            entry["sell_price"] = (
                round(notional[key] / entry["shares_sold"], 6) if entry["shares_sold"] else price
            )
        entry["update_time"] = max(entry["update_time"], update_time)
    return sells


# Slack for the exchange clock against ours when a sale is dated against a row's entry.
SALE_CLOCK_TOLERANCE = timedelta(seconds=5)


def _exchange_row_sales(snapshot: dict[str, Any], row: dict[str, Any]) -> dict[str, Any] | None:
    """The sales on the row's slug that can have closed it: those from its entry on.

    A hand round trip on the same contract made before the buyer bought it is not this row's exit.
    A row without a readable entry time cannot be filtered and keeps every sale on its slug.
    """
    try:
        not_before = parse_utc(str(row.get("executed_at_utc") or "")) - SALE_CLOCK_TOLERANCE
    except (TypeError, ValueError, OverflowError):
        not_before = None
    return _exchange_sell_trades(snapshot, not_before).get(str(row.get("market_slug") or ""))


_OFFSET_INTENT = {"short": "ORDER_INTENT_BUY_LONG", "long": "ORDER_INTENT_BUY_SHORT"}
_SPREAD_SIDE_SUFFIX = re.compile(r"-(?:pos|neg)-\d+pt\d+$")
# B4a: a total's line is the slug's last segment, so every line of one game's total shares the
# prefix. The ``tsc-`` marker stays in the key: the 31d per-game cap allows a spread and a total
# on one game, so a total key must never equal that game's spread or moneyline key.
_TOTAL_LINE_SLUG = re.compile(r"^(tsc-.+)-\d+pt\d+$")


def event_key_from_slug(slug: str) -> str:
    """Key shared by every contract of one game market, so a held line blocks a moved line.

    Real slug shapes (Polymarket US):

    - spread ``asc-cbb-jac-stbr-2026-11-25-pos-11pt5`` -> ``cbb-jac-stbr-2026-11-25`` (both sides and
      every line of the spread; positions report the bare ``nba-den-mem-2026-11-11`` form);
    - moneyline ``aec-cbb-lbst-sutah-2026-11-25`` -> unchanged;
    - total ``tsc-cbb-abchr-sdkst-2026-11-25-117pt5`` -> ``tsc-cbb-abchr-sdkst-2026-11-25`` (cfb and
      nfl carry ``-total-44pt5``, esports ``-tot-2pt5``; each keeps its own prefix).
    """
    text = str(slug or "")
    total = _TOTAL_LINE_SLUG.match(text)
    if total:
        return total.group(1)
    key = _SPREAD_SIDE_SUFFIX.sub("", text)
    return key.removeprefix("asc-")


def _exchange_offset_fills(snapshot: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Own entry-direction fills per slug, oldest first.

    Buying the opposite token on a contract you already hold closes it by
    netting out, with no sell order and no ``realizedPnl`` on the fill. Only a
    row's own side and entry time say whether such a fill was an exit.
    """

    def amount(value: Any) -> float | None:
        if isinstance(value, dict):
            value = value.get("value")
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    fills: dict[str, list[dict[str, Any]]] = {}
    for activity in snapshot.get("activities", []):
        if activity.get("type") != "ACTIVITY_TYPE_TRADE":
            continue
        trade = activity.get("trade") or {}
        own_key = "passiveExecution" if trade.get("isAggressor") is False else "aggressorExecution"
        own_order = (trade.get(own_key) or {}).get("order") or {}
        intent = str(own_order.get("intent") or "")
        slug = trade.get("marketSlug") or (own_order.get("marketMetadata") or {}).get("slug")
        shares = amount(trade.get("qtyDecimal")) or amount(trade.get("qty"))
        price = amount(trade.get("price"))
        if not slug or intent not in _OFFSET_INTENT.values() or not shares or price is None:
            continue
        fills.setdefault(str(slug), []).append(
            {
                "intent": intent,
                "shares": shares,
                "price": price,
                "time": str(trade.get("updateTime") or trade.get("createTime") or ""),
            }
        )
    for items in fills.values():
        items.sort(key=lambda f: f["time"])
    return fills


def _with_offset_exits(
    sell_trade: dict[str, Any] | None,
    fills: list[dict[str, Any]] | None,
    row: dict[str, Any],
) -> dict[str, Any] | None:
    """Fold netting fills after the row's entry into its exit total.

    The exchange reports no P&L for a netting fill, so it is derived from the row's
    entry price and flagged ``derived_pnl_shares`` rather than passed off as exchange-reported.
    """
    side = str(row.get("token_side") or "").lower()
    intent = _OFFSET_INTENT.get(side)
    if not fills or intent is None:
        return sell_trade
    try:
        held = float(row.get("shares"))
        entry = float(row.get("entry_price"))
        entered = parse_utc(str(row.get("executed_at_utc")))
    except (TypeError, ValueError, OverflowError):
        return sell_trade
    merged = (
        dict(sell_trade)
        if sell_trade
        else {
            "realized_pnl_usd": 0.0,
            "sell_price": None,
            "shares_sold": 0.0,
            "update_time": "",
        }
    )
    derived = 0.0
    for fill in fills:
        if fill["intent"] != intent:
            continue
        try:
            if parse_utc(fill["time"]) <= entered:
                continue
        except (TypeError, ValueError, OverflowError):
            continue
        take = min(fill["shares"], held - merged["shares_sold"])
        if take <= 0:
            break
        # Price is quoted in the long token: a short is worth 1 - price when netted out.
        exit_value = 1.0 - fill["price"] if side == "short" else fill["price"]
        merged["realized_pnl_usd"] = round(merged["realized_pnl_usd"] + (exit_value - entry) * take, 6)
        merged["shares_sold"] = round(merged["shares_sold"] + take, 6)
        merged["update_time"] = max(merged["update_time"], fill["time"])
        derived += take
    if not derived:
        return sell_trade
    merged["derived_pnl_shares"] = round(derived, 6)
    return merged


def _manual_position_rows(
    snapshot: dict[str, Any],
    records: list[dict[str, Any]],
    odds_root: Path,
    now_iso: str,
) -> list[dict[str, Any]]:
    """Ledger rows for exchange positions the buyer never opened.

    Only called while ``IMPORT_MANUAL_POSITIONS`` is on (off by default). Without them a
    hand-placed position is invisible to settlement, to the dashboard, and to the buyer's own
    dedup, which is how it re-entered a game the operator had already traded by hand. Tagged
    ``manual`` so model audits can exclude them.
    """
    known = {(str(r.get("market_slug")), str(r.get("token_side")).lower()) for r in records}
    new_rows: list[dict[str, Any]] = []
    for slug, pos in (snapshot.get("positions") or {}).items():
        if not isinstance(pos, dict):
            continue
        try:
            net = float(pos.get("netPositionDecimal") or pos.get("netPosition") or 0.0)
            cost = abs(float((pos.get("cost") or {}).get("value")))
        except (TypeError, ValueError):
            continue
        if abs(net) < 0.01 or pos.get("expired"):
            continue
        side = "long" if net > 0 else "short"
        if (str(slug), side) in known:
            continue
        shares = abs(net)
        meta = pos.get("marketMetadata") or {}
        title = str(meta.get("title") or "")
        away, _, home = title.partition(" vs. ")
        start = ""
        line = None
        match = re.search(r"(\d{4}-\d{2}-\d{2})", str(slug))
        for path in (
            sorted(odds_root.glob(f"odds/*/{match.group(1)}/polymarket_snapshots.jsonl")) if match else []
        ):
            with suppress(OSError, ValueError):
                for text in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if slug in text:
                        try:
                            rec = json.loads(text)
                        except ValueError:
                            continue  # a torn append must not hide the complete rows after it
                        if isinstance(rec, dict) and rec.get("market_slug") == slug:
                            start = str(rec.get("event_start_utc") or start)
                            line = rec.get("line", line)
        # The other line of the same game is usually already in the ledger and carries
        # the real start time and team names; without a start time the row never settles.
        sibling = next(
            (
                r
                for r in records
                if event_key_from_slug(str(r.get("market_slug"))) == event_key_from_slug(slug)
            ),
            {},
        )
        start = start or str(sibling.get("event_start_utc") or "")
        away = str(sibling.get("away_team") or away).strip()
        home = str(sibling.get("home_team") or home).strip()
        sport = str(sibling.get("sport") or str(meta.get("eventSlug") or slug).split("-")[0]).upper()
        new_rows.append(
            {
                "order_id": f"MANUAL-{slug}",
                "pick_id": f"MANUAL-{slug}",
                "manual": True,
                "model_id": "manual",
                "sport": sport,
                "event_id": str(sibling.get("event_id") or ""),
                "market_slug": str(slug),
                "market_type": "spread" if _SPREAD_SIDE_SUFFIX.search(str(slug)) else "",
                "selection": "manual",
                "token_side": side,
                "away_team": away,
                "home_team": home,
                "line": line,
                "event_start_utc": start,
                "shares": round(shares, 4),
                "cost_usd": round(cost, 4),
                "entry_price": round(cost / shares, 4),
                "executed_at_utc": str(pos.get("updateTime") or now_iso),
                "status": "open",
                "result": "open",
                "order_state": "ORDER_STATE_FILLED",
                "fill_known": True,
                "fallback_reconciled": True,
                "rationale": "Manually placed position imported from the exchange",
            }
        )
    return new_rows


_ENTRY_INTENT = {"long": "ORDER_INTENT_BUY_LONG", "short": "ORDER_INTENT_BUY_SHORT"}


def _finite_amount(value: Any) -> float | None:
    """A finite non-negative number as the exchange sends it (number or numeric string), else None."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        amount = float(value)
    except (ValueError, OverflowError):
        return None
    return amount if math.isfinite(amount) and amount >= 0 else None


def _own_fill(trade: dict[str, Any], execution: dict[str, Any]) -> tuple[str, str, float, float] | None:
    """(market slug, order intent, shares, commission USD) of our side of one trade; None if unsure."""
    order = execution.get("order") or {}
    slug = trade.get("marketSlug")
    money = execution.get("commissionNotionalCollected")
    if not isinstance(slug, str) or not slug or order.get("marketSlug", slug) != slug:
        return None
    if not isinstance(money, dict) or money.get("currency") != "USD":
        return None
    shares = _finite_amount(execution.get("lastShares"))
    commission = _finite_amount(money.get("value"))
    if not shares or commission is None:
        return None
    if trade.get("qtyDecimal") is not None:
        traded = _finite_amount(trade.get("qtyDecimal"))
        if traded is None or abs(traded - shares) > 1e-6:
            return None
    return slug, str(order.get("intent") or ""), shares, commission


def _exchange_order_fills(
    snapshot: dict[str, Any],
) -> dict[str, dict[str, tuple[str, str, float, float]] | None]:
    """{our order id: {trade id: own fill}} from the trade activities; None marks an order with a fill
    that cannot be trusted.

    ``isAggressor`` alone says which execution is ours, so a trade without a boolean one is skipped
    rather than guessed. Keyed on trade id because overlapping pages can repeat an activity.
    """
    orders: dict[str, dict[str, tuple[str, str, float, float]] | None] = {}
    activities = snapshot.get("activities")
    # This runs outside the snapshot's own try block, so a malformed feed must read as empty.
    for activity in activities if isinstance(activities, list) else []:
        if not isinstance(activity, dict) or activity.get("type") != "ACTIVITY_TYPE_TRADE":
            continue
        trade = activity.get("trade")
        if not isinstance(trade, dict) or not isinstance(trade.get("isAggressor"), bool):
            continue
        execution = trade.get("aggressorExecution" if trade["isAggressor"] else "passiveExecution")
        if not isinstance(execution, dict) or not isinstance(execution.get("order"), dict):
            continue
        order_id = execution["order"].get("id")
        if not isinstance(order_id, str) or not order_id:
            continue
        fills = orders.setdefault(order_id, {})
        if fills is None:
            continue
        trade_id = trade.get("id")
        fill = _own_fill(trade, execution)
        if not isinstance(trade_id, str) or not trade_id or fill is None or fills.get(trade_id, fill) != fill:
            orders[order_id] = None
            continue
        fills[trade_id] = fill
    return orders


def _row_order_ids(row: dict[str, Any]) -> set[str]:
    """Every exchange order behind a row: the primary, any fallback and any top-up legs."""
    listed = row.get("order_ids")
    ids = [row.get("order_id"), row.get("fallback_order_id"), *(listed if isinstance(listed, list) else [])]
    return {str(order_id) for order_id in ids if order_id}


def _true_up_fee_from_commission(
    row: dict[str, Any],
    order_fills: dict[str, dict[str, tuple[str, str, float, float]] | None],
    shared_order_ids: set[str],
) -> bool:
    """Record the commission the exchange collected on the row's own orders, and use it as the fee
    unless the position cost already set one.

    Only for a row that records fees, whose orders no other row claims, and whose fills in the feed
    add up to exactly its shares: a missing page, an unreadable fill or a stale share count leaves
    the row as it is. A leg without any trade (a zero fill) adds nothing and the share total decides.
    Returns whether the row changed.
    """
    if row.get("fee_usd") is None:
        return False
    shares = _finite_amount(row.get("shares"))
    intent = _ENTRY_INTENT.get(str(row.get("token_side") or "").lower())
    order_ids = _row_order_ids(row)
    if not shares or intent is None or order_ids & shared_order_ids:
        return False
    covered = fee = 0.0
    for order_id in order_ids & order_fills.keys():
        fills = order_fills[order_id]
        if fills is None:
            return False
        for slug, fill_intent, fill_shares, commission in fills.values():
            if slug != row.get("market_slug") or fill_intent != intent:
                return False
            covered += fill_shares
            fee += commission
    fee = round(fee, 4)
    if abs(covered - shares) > 1e-6 or fee > _MAX_PLAUSIBLE_FEE_PER_SHARE * shares:
        return False
    recorded = row.get("exchange_commission_usd")
    new_figure = recorded is None or abs(float(recorded) - fee) >= 1e-9
    row["exchange_commission_usd"] = fee
    if row.get("fee_source") == "exchange_position_cost" or (
        row.get("fee_source") == "exchange_commission" and abs(row_fee_usd(row) - fee) < 1e-9
    ):
        return new_figure
    row["fee_usd"] = fee
    row["fee_source"] = "exchange_commission"
    _refresh_fee_fields(row)
    return True


def _position_fully_exited(sell_trade: dict[str, Any] | None, held_shares: Any) -> bool:
    """Whether closing fills cover the whole recorded position.

    Selling part of a position must not settle the row: the remainder is still
    live and will be graded by the market's outcome.
    """
    if sell_trade is None:
        return False
    try:
        held = float(held_shares)
    except (TypeError, ValueError):
        return True
    # Both quantities are share-decimal; the slack only absorbs rounding, not a
    # real residual holding.
    return float(sell_trade.get("shares_sold") or 0.0) >= held - 0.05


def _exchange_resolution_result(
    resolution: dict[str, Any] | None,
    token_side: str,
    *,
    home_team: str | None = None,
    away_team: str | None = None,
    selection: str | None = None,
) -> str | None:
    """Grade a purchased side from an authenticated exchange resolution."""
    if resolution is None:
        return None
    winning_side = str(resolution.get("winning_side") or "").lower()
    if winning_side in {"long", "short"} and token_side in {"long", "short"}:
        return "win" if token_side == winning_side else "loss"
    realized_delta = resolution.get("realized_usd")
    if realized_delta is not None and abs(float(realized_delta)) > 1e-9:
        return "win" if float(realized_delta) > 0 else "loss"

    # Some exchange resolutions (observed on single-team esports "tile"
    # markets) report side POSITION_RESOLUTION_SIDE_NEUTRAL with a zero
    # realized delta rather than LONG/SHORT, so neither check above can grade
    # them -- these positions would otherwise stay pending forever, no matter
    # how many settlement passes run. The resolution still names the winning
    # team directly (``winning_outcome``); fall back to comparing it against
    # our own row's team names when available.
    winning_outcome = str(resolution.get("winning_outcome") or "").strip().casefold()
    if winning_outcome and selection in {"home", "away"}:
        picked_team = str((home_team if selection == "home" else away_team) or "").strip().casefold()
        if picked_team and winning_outcome == picked_team:
            return "win"
        other_team = str((away_team if selection == "home" else home_team) or "").strip().casefold()
        if other_team and winning_outcome == other_team:
            return "loss"
    return None


def _exchange_settlement_cost(
    resolution: dict[str, Any] | None,
    shares: float,
    recorded_cost: float,
    row: dict[str, Any] | None = None,
) -> float:
    """Use fee-inclusive exchange cost when it exactly matches this order.

    Otherwise the recorded cost plus the row's recorded fee: until 2026-11-25 P&L was fee-inclusive
    only when the exchange position matched the row share for share. A row written before fees were
    recorded keeps its recorded cost, so settled history is never restated.
    """
    fallback = _fee_inclusive_cost(row, recorded_cost) if row is not None else recorded_cost
    if resolution is None:
        return fallback
    position_cost = resolution.get("position_cost_usd")
    position_quantity = resolution.get("position_quantity")
    if position_cost is None or position_quantity is None:
        return fallback
    if abs(abs(float(position_quantity)) - shares) > 1e-9:
        # The resolution aggregates more than this one order; do not assign
        # the full position cost to every ledger row.
        return fallback
    if row is not None:
        _true_up_fee_from_position_cost(row, float(position_cost))
    return float(position_cost)


def _exchange_open_position_costs(snapshot: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """{slug: (abs net quantity, cost)} for the account's open positions, from portfolio_snapshot."""
    positions = snapshot.get("positions") or {}
    items = positions.items() if isinstance(positions, dict) else []
    out: dict[str, tuple[float, float]] = {}
    for slug, item in items:
        if not isinstance(item, dict):
            continue
        cost_raw = item.get("cost")
        if isinstance(cost_raw, dict):
            cost_raw = cost_raw.get("value")
        try:
            qty = abs(float(item.get("netPositionDecimal") or item.get("netPosition") or 0.0))
            cost = float(cost_raw)
        except (TypeError, ValueError):
            continue
        if qty > 0 and math.isfinite(cost):
            out[str(slug)] = (qty, cost)
    return out
