"""A corrupt ledger line must not freeze settlement, and an old hand sale must not close a new buy."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from model_prediction.portfolio import auto_buyer_ledger as abl

NOW = datetime(2026, 12, 6, 6, 0, tzinfo=UTC)
START = "2026-12-06T03:00:00Z"
ENTRY = "2026-12-06T02:26:08.155951Z"
SLUG = "tsc-nba-sac-pho-2026-12-05-221pt5"
TORN = b'{"order_id": "TORN", "market_slug": "tsc-nba-'


class _Market:
    """Public gateway stub: resolved with the short side winning, or still open."""

    def __init__(self, status: str = "MARKET_STATUS_RESOLVED") -> None:
        self.status = status

    def market(self, slug: str) -> dict[str, Any]:
        return {"status": self.status, "outcomePrices": json.dumps(["0", "1"])}


class _Espn:
    def scoreboard(self, league: str, day: str) -> dict[str, Any]:
        return {"events": []}


def _row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "order_id": "BUY1",
        "pick_id": "pick-1",
        "market_slug": SLUG,
        "sport": "NBA",
        "market_type": "total",
        "selection": "under",
        "token_side": "short",
        "line": 221.5,
        "away_team": "Sacramento Kings",
        "home_team": "Phoenix Suns",
        "event_start_utc": START,
        "executed_at_utc": ENTRY,
        "entry_price": 0.52,
        "shares": 10.0,
        "cost_usd": 5.2,
        "fee_usd": 0.17,
        "unit_value_usd": 5.0,
        "units": 1.04,
        "fill_known": True,
        "status": "open",
        "result": "open",
        "pnl_usd": 0.0,
    }
    row.update(overrides)
    return row


def _line(row: dict[str, Any]) -> bytes:
    return json.dumps(row).encode()


def _ledger(root: Path, *lines: bytes, tail: bytes = b"\n") -> Path:
    path = root / "auto_buyer_ledger.jsonl"
    path.write_bytes(b"\n".join(lines) + tail)
    return path


def _sale(when: str | None, *, shares: str = "10", pnl: str = "-2.33", **stamps: str) -> dict[str, Any]:
    trade: dict[str, Any] = {
        "marketSlug": SLUG,
        "price": {"value": "0.68"},
        "qtyDecimal": shares,
        "isAggressor": True,
        "realizedPnl": {"value": pnl},
        "aggressorExecution": {"order": {"intent": "ORDER_INTENT_SELL_SHORT"}},
        **stamps,
    }
    if when is not None:
        trade["updateTime"] = when
    return {"type": "ACTIVITY_TYPE_TRADE", "trade": trade}


def _settle(root: Path, *activities: dict[str, Any], market: _Market | None = None) -> dict[str, Any]:
    executor = MagicMock()
    executor.portfolio_snapshot.return_value = {"activities": list(activities)}
    return abl.settle_auto_buyer_ledger(
        data_root=root, espn=_Espn(), polymarket_client=market or _Market(), polymarket_executor=executor
    )


def _rows(path: Path) -> list[dict[str, Any]]:
    return abl.read_auto_buyer_ledger(path)


@pytest.fixture(autouse=True)
def _frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(abl, "utc_now", lambda: NOW)
    monkeypatch.setattr(abl, "_resolve_closing_probability_for_auto_buyer", lambda *a, **k: None)


# Corrupt lines


def test_count_unreadable_lines(tmp_path):
    assert abl.count_unreadable_ledger_lines(tmp_path / "absent.jsonl") == 0
    path = _ledger(tmp_path, _line(_row()), b"", b"   ", TORN, b"[1, 2]", b"7", b"\xff\xfe junk", tail=b"")
    assert abl.count_unreadable_ledger_lines(path) == 4


@pytest.mark.parametrize("bad", [[TORN], [TORN, b"[1, 2]"]], ids=["torn", "torn-and-non-row-json"])
def test_a_corrupt_line_survives_settlement_and_the_good_rows_still_settle(tmp_path, caplog, bad):
    other = _row(order_id="BUY2", pick_id="pick-2")
    path = _ledger(tmp_path, _line(_row()), *bad, _line(other))

    first = _settle(tmp_path)
    second = _settle(tmp_path)

    assert [r["status"] for r in _rows(path) if isinstance(r, dict)] == ["settled", "settled"]
    lines = path.read_bytes().splitlines()
    assert lines[1:-1] == bad
    assert len(lines) == len(bad) + 2
    assert (first["unreadable_ledger_lines"], second["unreadable_ledger_lines"]) == (len(bad), len(bad))
    assert "unreadable line" in caplog.text


def test_a_clean_ledger_reports_no_unreadable_lines(tmp_path):
    _ledger(tmp_path, _line(_row()))
    assert "unreadable_ledger_lines" not in _settle(tmp_path)


def test_reconcile_persists_past_a_corrupt_line(tmp_path):
    resting = _row(
        fallback_order_id="REST1",
        fallback_reconciled=False,
        fallback_resting_shares=2.0,
        primary_filled_shares=10.0,
        primary_filled_cost_usd=5.2,
    )
    path = _ledger(tmp_path, TORN, _line(resting))
    executor = MagicMock()
    executor.order_snapshots.return_value = {
        "status": "live",
        "orders": [{"order_id": "REST1", "order_state": "ORDER_STATE_FILLED", "cum_quantity": 2.0}],
    }

    summary = abl.reconcile_pending_auto_buyer_fallbacks(data_root=tmp_path, executor=executor)

    row = _rows(path)[0]
    assert (row["fallback_reconciled"], row["shares"]) == (True, 12.0)
    assert path.read_bytes().splitlines()[0] == TORN
    assert summary["unreadable_ledger_lines"] == 1


def test_a_failed_recount_never_raises_out_of_a_written_pass(tmp_path, monkeypatch):
    path = _ledger(tmp_path, _line(_row()))

    def _locked(jsonl_path=None):
        raise PermissionError("locked")

    monkeypatch.setattr(abl, "count_unreadable_ledger_lines", _locked, raising=False)

    assert _settle(tmp_path)["newly_settled"] == 1
    assert _rows(path)[0]["status"] == "settled"


def test_the_rewrite_still_refuses_to_drop_a_good_row(tmp_path):
    path = _ledger(tmp_path, _line(_row()), TORN, _line(_row(order_id="BUY2")))
    before = path.read_bytes()

    with pytest.raises(ValueError, match="refusing to overwrite"):
        abl._write_jsonl_atomic(path, [_row()])

    assert path.read_bytes() == before


def test_an_append_after_a_torn_tail_keeps_the_new_order(tmp_path):
    path = _ledger(tmp_path, _line(_row()), TORN, tail=b"")

    abl.record_auto_buy_execution(
        {"market_slug": SLUG, "shares": 3.0, "limit_price": 0.5},
        order_id="NEW1",
        jsonl_path=path,
        xlsx_path=tmp_path / "auto_buyer_picks.xlsx",
    )

    assert [r["order_id"] for r in _rows(path)] == ["BUY1", "NEW1"]
    assert path.read_bytes().splitlines()[1] == TORN
    assert abl.count_unreadable_ledger_lines(path) == 1


# Hand sales


@pytest.mark.parametrize(
    "sale",
    [
        _sale("2026-12-06T01:00:00Z"),
        _sale("2026-12-06T02:26:00Z"),  # eight seconds before the entry: outside the tolerance
        _sale("2026-12-06T02:40:00Z", createTime="2026-12-06T01:00:00Z"),  # updated later, made earlier
        _sale(None),
    ],
    ids=["an-hour-before", "just-before", "old-trade-updated-later", "undated"],
)
def test_a_sale_before_the_buy_does_not_close_it(tmp_path, sale):
    path = _ledger(tmp_path, _line(_row()))

    _settle(tmp_path, sale)

    row = _rows(path)[0]
    assert row.get("settlement_source") != "manual_sell"
    assert "manual_exit_shares" not in row
    assert (row["result"], row["pnl_usd"]) == ("win", 4.63)


@pytest.mark.parametrize(
    "when",
    ["2026-12-06T02:26:05Z", "2026-12-06T02:40:00.369000566Z"],
    ids=["inside-clock-tolerance", "exchange-nanoseconds"],
)
def test_a_sale_from_the_entry_on_still_closes_the_row(tmp_path, when):
    path = _ledger(tmp_path, _line(_row()))

    _settle(tmp_path, _sale(when))

    row = _rows(path)[0]
    assert (row["settlement_source"], row["result"], row["pnl_usd"]) == ("manual_sell", "loss", -2.33)


def test_a_row_without_a_readable_entry_time_keeps_every_sale_on_its_slug(tmp_path):
    path = _ledger(tmp_path, _line(_row(executed_at_utc="")))

    _settle(tmp_path, _sale("2026-12-06T01:00:00Z"))

    assert _rows(path)[0]["settlement_source"] == "manual_sell"


def test_only_the_sales_after_the_buy_are_totalled(tmp_path):
    path = _ledger(tmp_path, _line(_row()))

    _settle(
        tmp_path,
        _sale("2026-12-06T01:00:00Z", pnl="9.00"),
        _sale("2026-12-06T02:40:00Z", shares="4", pnl="-1.00"),
        market=_Market("MARKET_STATUS_OPEN"),
    )

    row = _rows(path)[0]
    assert (row["status"], row["manual_exit_shares"]) == ("open", 4.0)


def test_a_settled_hand_sale_is_never_regraded(tmp_path):
    sold = _row(
        status="settled",
        result="loss",
        pnl_usd=-2.33,
        pnl_units=-0.466,
        settlement_source="manual_sell",
        pick_result="win",
        settled_at_utc="2026-12-06T04:00:00Z",
    )
    path = _ledger(tmp_path, _line(sold))

    _settle(tmp_path, _sale("2026-12-06T01:00:00Z", pnl="9.00"))

    row = _rows(path)[0]
    assert (row["result"], row["pnl_usd"], row["settlement_source"]) == ("loss", -2.33, "manual_sell")
