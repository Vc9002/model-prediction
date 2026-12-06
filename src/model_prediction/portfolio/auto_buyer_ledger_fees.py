"""Taker-fee model and fee true-up helpers for auto-buyer ledger rows.

Mechanically split out of auto_buyer_ledger.py; every name here is re-exported from
model_prediction.portfolio.auto_buyer_ledger so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import math
from typing import Any

# Polymarket US taker fee per share: coefficient x p x (1 - p) on the price paid. The research code
# documents 0.06 (docs.polymarket.us/fees, effective 2026-07-01), but the live NCAAB fills of
# 2026-11-25 cost 0.07 x p x (1 - p) to the cent: exchange position cost minus shares x limit was
# $0.29 on 16.69 sh at 49c (Rice), $0.35 on 20.02 sh at 49c, $0.20 on 11.62 sh at 56c. That is
# about 1.75c a share at 50c. The order read-back this code parses (cumQuantity) carries no fee, so
# every fill is recorded with this modeled fee and the live rows are trued up in
# settle_auto_buyer_ledger: to the commission on their own trade activities when those cover the
# row's shares, else to the exchange position cost. A post-only resting remainder is a maker fill and
# is not charged here.
TAKER_FEE_COEFFICIENT = 0.07
# The buy cycle refreshes snapshots after its pass-start stamp (executed_at_utc) and before it posts,
# so on 2026-11-25 12 of 24 live closes were observed 66-306 s before the fill (975491ee89d246ee:
# pass 15:53:03, close 15:53:07, fill 15:54:13). A close inside this window after the send is the
# cycle's own capture, not a close. Same window as auto_buyer_report.INDEPENDENT_CLOSE_SECONDS (a
# test pins the two); defined here because the ledger must not import the report module.
CLV_CLOSE_MIN_SECONDS_AFTER_SEND = 300.0
# A position-cost difference above this per share is not one order's fee (the position aggregates
# something else); the modeled fee stays.
_MAX_PLAUSIBLE_FEE_PER_SHARE = 0.05


def taker_fee_per_share(price: float) -> float:
    p = min(max(float(price), 0.0), 1.0)
    return TAKER_FEE_COEFFICIENT * p * (1.0 - p)


def modeled_taker_fee_usd(shares: float, price: float) -> float:
    return round(max(0.0, float(shares)) * taker_fee_per_share(price), 4)


def row_fee_usd(row: dict[str, Any]) -> float:
    """The row's recorded fee; 0.0 for a row written before fees were recorded."""
    try:
        fee = float(row.get("fee_usd") or 0.0)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return fee if math.isfinite(fee) else 0.0


def _refresh_fee_fields(row: dict[str, Any]) -> None:
    """Re-derive the fee-inclusive fields from ``cost_usd``, ``shares`` and ``fee_usd``.

    ``cost_usd`` stays shares x limit (reconcile, top-up merges and CLV assume it); the cost the caps
    and P&L use is ``cost_incl_fee_usd``. ``net_edge`` is reporting only: buy gating stays on gross
    edge (operator decision 2026-11-25).
    """
    if row.get("fee_usd") is None:
        return
    fee = row_fee_usd(row)
    try:
        cost = float(row.get("cost_usd") or 0.0)
        shares = float(row.get("shares") or 0.0)
        model_p = float(row.get("model_probability") or 0.0)
    except (TypeError, ValueError):
        return
    row["fee_usd"] = round(fee, 4)
    row["cost_incl_fee_usd"] = round(cost + fee, 4)
    if shares > 0:
        row["avg_fill_price"] = round(cost / shares, 4)
        if model_p > 0:
            row["net_edge"] = round(model_p - (cost + fee) / shares, 4)


def _fee_inclusive_cost(row: dict[str, Any], cost: float) -> float:
    """P&L cost basis: cost plus the recorded fee. A legacy row without ``fee_usd`` is unchanged."""
    return cost + row_fee_usd(row) if row.get("fee_usd") is not None else cost


def _win_pnl(row: dict[str, Any], shares: float, price: float, cost: float) -> float:
    """A binary win's P&L: shares less the fee-inclusive cost (legacy rows: shares x (1 - price))."""
    if row.get("fee_usd") is None:
        return shares * (1.0 - price)
    return shares - _fee_inclusive_cost(row, cost)


def _true_up_fee_from_position_cost(row: dict[str, Any], position_cost: float) -> bool:
    """Replace the modeled fee with the exchange's: position cost minus shares x limit.

    Only for a row that records fees and whose position the caller matched share for share. The
    difference also carries any price improvement below the limit, which keeps ``cost_usd + fee_usd``
    equal to what the account paid, so it replaces the exchange commission too (that figure stays in
    ``exchange_commission_usd``). Returns whether the row changed.
    """
    if row.get("fee_usd") is None:
        return False
    try:
        cost = float(row.get("cost_usd") or 0.0)
        shares = float(row.get("shares") or 0.0)
    except (TypeError, ValueError):
        return False
    fee = round(float(position_cost) - cost, 4)
    if shares <= 0 or not math.isfinite(fee) or abs(fee) > _MAX_PLAUSIBLE_FEE_PER_SHARE * shares:
        return False
    if row.get("fee_source") == "exchange_position_cost" and abs(row_fee_usd(row) - fee) < 1e-9:
        return False
    row["fee_usd"] = fee
    row["fee_source"] = "exchange_position_cost"
    _refresh_fee_fields(row)
    return True
