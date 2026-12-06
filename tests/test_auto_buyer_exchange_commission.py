"""Buyer ledger fee true-up from the commission on the row's own trade activities."""

import json
from pathlib import Path
from typing import Any

import pytest

from model_prediction.domain import iso_utc, utc_now
from model_prediction.portfolio.auto_buyer_ledger import (
    read_auto_buyer_ledger,
    record_auto_buy_execution,
    settle_auto_buyer_ledger,
)

SLUG = "asc-cbb-a-b-2026-11-25-pos-3pt5"
FUTURE = "2099-01-01T00:00:00+00:00"
PAST = "2026-11-25T00:00:00+00:00"
MODELED = 0.175  # 10 sh at 50c at the 0.07 coefficient


def _execution(order_id: str, shares: Any, commission: Any, *, intent: str, slug: str) -> dict[str, Any]:
    return {
        "lastPx": {"value": "0.50", "currency": "USD"},
        "lastShares": shares,
        "commissionNotionalCollected": {"value": commission, "currency": "USD"},
        "tradeId": f"x-{order_id}",
        "order": {"id": order_id, "marketSlug": slug, "intent": intent},
    }


def _trade(
    trade_id: str,
    order_id: str,
    shares: float,
    commission: str,
    *,
    aggressor: bool = True,
    intent: str = "ORDER_INTENT_BUY_LONG",
    slug: str = SLUG,
) -> dict[str, Any]:
    own = _execution(order_id, str(shares), commission, intent=intent, slug=slug)
    other = _execution("THEIRS", str(shares), "0.99", intent="ORDER_INTENT_SELL_LONG", slug=slug)
    return {
        "type": "ACTIVITY_TYPE_TRADE",
        "trade": {
            "id": trade_id,
            "marketSlug": slug,
            "createTime": "2026-11-24T23:00:00Z",
            "price": {"value": "0.50", "currency": "USD"},
            "qtyDecimal": str(shares),
            "isAggressor": aggressor,
            "aggressorExecution": own if aggressor else other,
            "passiveExecution": other if aggressor else own,
        },
    }


class _Executor:
    def __init__(self, activities: list[Any], positions: dict[str, Any] | None = None) -> None:
        self.activities = activities
        self.positions = positions or {}

    def portfolio_snapshot(self) -> dict[str, Any]:
        return {"status": "live", "positions": self.positions, "activities": self.activities}


class _ResolvedLong:
    def market(self, _slug: str) -> dict[str, Any]:
        return {"status": "MARKET_STATUS_RESOLVED", "outcomePrices": ["0", "1"]}


class _NoScores:
    def scoreboard(self, *_args: Any) -> dict[str, Any]:
        return {}


def _row(root: Path, *, order_id: str = "OID1", start: str = FUTURE, **payload: Any) -> None:
    record_auto_buy_execution(
        {
            "order_id": order_id,
            "market_slug": SLUG,
            "token_side": "long",
            "shares": 10.0,
            "cost_usd": 5.0,
            "limit_price": 0.5,
            "fee_usd": MODELED,
            "event_start_utc": start,
            "timestamp_utc": iso_utc(utc_now()),
            **payload,
        },
        order_id=order_id,
        jsonl_path=root / "auto_buyer_ledger.jsonl",
        xlsx_path=root / "auto_buyer_picks.xlsx",
    )


def _settle(
    root: Path, activities: list[Any], positions: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    settle_auto_buyer_ledger(
        data_root=root,
        polymarket_executor=_Executor(activities, positions),
        polymarket_client=_ResolvedLong(),
        espn=_NoScores(),
    )
    return read_auto_buyer_ledger(jsonl_path=root / "auto_buyer_ledger.jsonl")


def _position(cost: str, qty: str = "10") -> dict[str, Any]:
    return {SLUG: {"netPositionDecimal": qty, "cost": {"value": cost, "currency": "USD"}}}


def _resolution(cost: str) -> dict[str, Any]:
    return {
        "type": "ACTIVITY_TYPE_POSITION_RESOLUTION",
        "positionResolution": {
            "side": "POSITION_RESOLUTION_SIDE_SHORT",
            "beforePosition": {
                "cost": {"value": cost},
                "netPositionDecimal": "10",
                "marketMetadata": {"slug": SLUG},
            },
            "updateTime": "2026-11-25T03:00:00Z",
        },
    }


def test_an_open_row_takes_the_exchange_commission(tmp_path):
    _row(tmp_path)
    [row] = _settle(tmp_path, [_trade("T1", "OID1", 6.0, "0.10"), _trade("T2", "OID1", 4.0, "0.07")])

    assert (row["fee_usd"], row["fee_source"]) == (0.17, "exchange_commission")
    assert row["cost_incl_fee_usd"] == 5.17
    assert row["cost_usd"] == 5.0


def test_primary_and_maker_fallback_legs_are_summed_from_our_side_only(tmp_path):
    _row(tmp_path, order_ids=["OID1", "FB1"], fallback_order_id="FB1", fallback_resting_shares=4.0)
    ledger = tmp_path / "auto_buyer_ledger.jsonl"
    row = json.loads(ledger.read_text(encoding="utf-8"))
    row["fallback_reconciled"] = True  # as reconcile leaves a filled remainder
    ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")
    activities = [_trade("T1", "OID1", 6.0, "0.10"), _trade("T2", "FB1", 4.0, "0", aggressor=False)]
    [row] = _settle(tmp_path, activities)

    assert (row["fee_usd"], row["fee_source"]) == (0.1, "exchange_commission")


def test_a_short_row_matches_its_short_entry_intent(tmp_path):
    _row(tmp_path, token_side="short")
    [row] = _settle(tmp_path, [_trade("T1", "OID1", 10.0, "0.17", intent="ORDER_INTENT_BUY_SHORT")])

    assert (row["fee_usd"], row["fee_source"]) == (0.17, "exchange_commission")


def test_a_repeated_activity_is_counted_once(tmp_path):
    _row(tmp_path)
    fill = _trade("T1", "OID1", 10.0, "0.17")
    [row] = _settle(tmp_path, [fill, json.loads(json.dumps(fill))])

    assert (row["fee_usd"], row["fee_source"]) == (0.17, "exchange_commission")


def _broken(change: str) -> list[dict[str, Any]]:
    good = _trade("T1", "OID1", 6.0, "0.10")
    bad = _trade("T2", "OID1", 4.0, "0.07")
    trade = bad["trade"]
    own = trade["aggressorExecution"]
    if change == "partial_page":
        return [good]
    if change == "more_than_the_row_holds":
        return [good, bad, _trade("T3", "OID1", 1.0, "0.01")]
    if change == "no_aggressor_flag":
        del trade["isAggressor"]
    elif change == "text_aggressor_flag":
        trade["isAggressor"] = "true"
    elif change == "no_commission":
        del own["commissionNotionalCollected"]
    elif change == "other_currency":
        own["commissionNotionalCollected"]["currency"] = "EUR"
    elif change == "negative_commission":
        own["commissionNotionalCollected"]["value"] = "-0.07"
    elif change == "nan_commission":
        own["commissionNotionalCollected"]["value"] = "NaN"
    elif change == "implausible_commission":
        own["commissionNotionalCollected"]["value"] = "0.90"
    elif change == "quantities_disagree":
        trade["qtyDecimal"] = "5"
    elif change == "no_trade_id":
        del trade["id"]
    elif change == "other_market":
        return [good, _trade("T2", "OID1", 4.0, "0.07", slug="asc-cbb-c-d-2026-11-25-pos-3pt5")]
    elif change == "a_sell":
        own["order"]["intent"] = "ORDER_INTENT_SELL_LONG"
    elif change == "conflicting_repeat":
        return [good, bad, _trade("T2", "OID1", 4.0, "0.08")]
    elif change == "unreadable_extra_fill":
        extra = _trade("T3", "OID1", 1.0, "0.01")
        del extra["trade"]["aggressorExecution"]["lastShares"]
        return [good, bad, extra]
    return [good, bad]


@pytest.mark.parametrize(
    "change",
    [
        "partial_page",
        "more_than_the_row_holds",
        "no_aggressor_flag",
        "text_aggressor_flag",
        "no_commission",
        "other_currency",
        "negative_commission",
        "nan_commission",
        "implausible_commission",
        "quantities_disagree",
        "no_trade_id",
        "other_market",
        "a_sell",
        "conflicting_repeat",
        "unreadable_extra_fill",
    ],
)
def test_anything_unexpected_leaves_the_modeled_fee(tmp_path, change):
    _row(tmp_path)
    [row] = _settle(tmp_path, _broken(change))

    assert (row["fee_usd"], row["fee_source"]) == (MODELED, "modeled_taker_fee")


@pytest.mark.parametrize(
    "payload",
    [
        {"fallback_order_id": "FB1", "fallback_resting_shares": 5.0},
        {"fill_known": False},
        {"fallback_status": "submit_unknown"},
    ],
)
def test_a_row_with_an_unsettled_fill_is_left_alone(tmp_path, payload):
    _row(tmp_path, **payload)
    [row] = _settle(tmp_path, [_trade("T1", "OID1", 10.0, "0.17")])

    assert (row["fee_usd"], row["fee_source"]) == (MODELED, "modeled_taker_fee")


def test_an_order_claimed_by_two_rows_is_left_alone(tmp_path):
    _row(tmp_path, pick_id="p1")
    _row(tmp_path, pick_id="p2")
    rows = _settle(tmp_path, [_trade("T1", "OID1", 10.0, "0.17")])

    assert [r["fee_source"] for r in rows] == ["modeled_taker_fee", "modeled_taker_fee"]


def test_a_row_that_records_no_fee_gets_none(tmp_path):
    _row(tmp_path, fee_usd=None)
    [row] = _settle(tmp_path, [_trade("T1", "OID1", 10.0, "0.17")])

    assert "fee_usd" not in row


def test_the_position_cost_keeps_the_cost_basis_and_the_commission_is_recorded_beside_it(tmp_path):
    _row(tmp_path)
    # 10 shares at a 50% limit filled 5c better: the account paid 5.12, of which 0.17 is commission.
    [row] = _settle(tmp_path, [_trade("T1", "OID1", 10.0, "0.17")], _position("5.12"))
    assert (row["fee_usd"], row["fee_source"]) == (0.12, "exchange_position_cost")
    assert row["cost_incl_fee_usd"] == 5.12
    assert row["exchange_commission_usd"] == 0.17

    [again] = _settle(tmp_path, [_trade("T1", "OID1", 10.0, "0.17")], _position("5.12"))
    assert again == row


def test_settling_without_a_matching_resolution_charges_the_commission(tmp_path):
    _row(tmp_path, start=PAST)
    [row] = _settle(tmp_path, [_trade("T1", "OID1", 10.0, "0.15")])

    assert (row["status"], row["result"]) == ("settled", "loss")
    assert row["pnl_usd"] == -5.15


def test_settling_on_a_matching_resolution_still_charges_the_position_cost(tmp_path):
    _row(tmp_path, start=PAST)
    [row] = _settle(tmp_path, [_trade("T1", "OID1", 10.0, "0.17"), _resolution("5.12")])

    assert (row["result"], row["pnl_usd"]) == ("loss", -5.12)
    assert (row["fee_usd"], row["fee_source"]) == (0.12, "exchange_position_cost")
    assert row["cost_incl_fee_usd"] == 5.12
    assert row["exchange_commission_usd"] == 0.17


def test_a_later_resolution_corrects_the_pnl_once_and_keeps_the_commission(tmp_path):
    """Settled from the gateway before the exchange posted its resolution: the existing re-verification
    then moves P&L to the position cost (here 5c of price improvement), once."""
    _row(tmp_path, start=PAST)
    trades = [_trade("T1", "OID1", 10.0, "0.17")]
    [first] = _settle(tmp_path, trades)
    assert first["pnl_usd"] == -5.17

    resolved = [*trades, _resolution("5.12")]
    [second] = _settle(tmp_path, resolved)
    [third] = _settle(tmp_path, resolved)

    assert second["pnl_usd"] == -5.12
    assert second["settled_at_utc"] == "2026-11-25T03:00:00Z"
    assert (second["fee_usd"], second["fee_source"]) == (0.12, "exchange_position_cost")
    assert second["cost_incl_fee_usd"] == 5.12
    assert second["exchange_commission_usd"] == 0.17
    assert third == second


@pytest.mark.parametrize("activities", [None, 5])
def test_a_malformed_activity_feed_does_not_stop_settlement(tmp_path, activities):
    _row(tmp_path, start=PAST)
    snapshot = _Executor([])
    snapshot.activities = activities
    settle_auto_buyer_ledger(
        data_root=tmp_path, polymarket_executor=snapshot, polymarket_client=_ResolvedLong(), espn=_NoScores()
    )
    [row] = read_auto_buyer_ledger(jsonl_path=tmp_path / "auto_buyer_ledger.jsonl")

    assert (row["status"], row["pnl_usd"], row["fee_source"]) == ("settled", -5.175, "modeled_taker_fee")


def test_a_settled_row_is_not_restated(tmp_path):
    _row(tmp_path, start=PAST)
    [before] = _settle(tmp_path, [])
    assert (before["status"], before["pnl_usd"]) == ("settled", -5.175)

    [after] = _settle(tmp_path, [_trade("T1", "OID1", 10.0, "0.15")])

    assert after == before


def test_a_top_up_without_a_fee_drops_the_commission_label(tmp_path):
    _row(tmp_path, pick_id="p1")
    _settle(tmp_path, [_trade("T1", "OID1", 10.0, "0.17")])

    _row(tmp_path, order_id="OID2", pick_id="p1", is_topup=True, topup_of_order_id="OID1", fee_usd=None)
    [row] = read_auto_buyer_ledger(jsonl_path=tmp_path / "auto_buyer_ledger.jsonl")

    assert (row["shares"], row["fee_source"]) == (20.0, "modeled_taker_fee")

    [row] = _settle(tmp_path, [_trade("T1", "OID1", 10.0, "0.17"), _trade("T2", "OID2", 10.0, "0.16")])
    assert (row["fee_usd"], row["fee_source"]) == (0.33, "exchange_commission")
