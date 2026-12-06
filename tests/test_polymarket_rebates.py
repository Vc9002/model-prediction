"""Account-level fee-rebate record: filters, idempotence, concurrency and settlement isolation."""

import json
import logging
import threading
from pathlib import Path
from typing import Any

import pytest

from model_prediction.daily_lock import acquire_lock, release_lock
from model_prediction.domain import iso_utc, utc_now
from model_prediction.portfolio import polymarket_rebates as rebates
from model_prediction.portfolio.auto_buyer_ledger import (
    read_auto_buyer_ledger,
    record_auto_buy_execution,
    settle_auto_buyer_ledger,
)
from model_prediction.portfolio.auto_buyer_report import build_auto_buyer_report, render_markdown
from model_prediction.portfolio.auto_executor import _today_auto_buyer_totals


def _credit(transaction_id: Any = "E2ZX0HMG001N", value: Any = "1.78", **changes: Any) -> dict[str, Any]:
    change = {
        "transactionId": transaction_id,
        "status": "ACCOUNT_BALANCE_CHANGE_STATUS_COMPLETED",
        "amount": {"value": value, "currency": "USD"},
        "createTime": "2026-12-02T14:23:24.369000566Z",
        "updateTime": "2026-12-02T14:23:24.369000566Z",
        **changes,
    }
    return {"type": "ACTIVITY_TYPE_TAKER_FEE_REBATE", "accountBalanceChange": change}


class _Executor:
    def __init__(self, activities: list[Any]) -> None:
        self.activities = activities

    def portfolio_snapshot(self) -> dict[str, Any]:
        return {"status": "live", "positions": {}, "activities": self.activities}


def _open_row(root: Path) -> Path:
    ledger = root / "auto_buyer_ledger.jsonl"
    record_auto_buy_execution(
        {
            "order_id": "OID1",
            "market_slug": "asc-cbb-a-b-2099-01-01-pos-3pt5",
            "token_side": "long",
            "shares": 10.0,
            "cost_usd": 5.0,
            "limit_price": 0.5,
            "fee_usd": 0.175,
            "event_start_utc": "2099-01-01T00:00:00+00:00",
            "timestamp_utc": iso_utc(utc_now()),
        },
        order_id="OID1",
        jsonl_path=ledger,
        xlsx_path=root / "auto_buyer_picks.xlsx",
    )
    return ledger


def test_settlement_records_a_rebate_once_and_outside_the_ledger(tmp_path):
    ledger = _open_row(tmp_path)
    settle_auto_buyer_ledger(data_root=tmp_path, polymarket_executor=_Executor([]))
    rows_before = read_auto_buyer_ledger(jsonl_path=ledger)
    totals_before = _today_auto_buyer_totals(tmp_path)
    path = tmp_path / "polymarket_rebates.jsonl"
    assert not path.exists()

    executor = _Executor([_credit(), _credit(), _credit("E2", "0.40")])
    settle_auto_buyer_ledger(data_root=tmp_path, polymarket_executor=executor)
    first = path.read_bytes()
    settle_auto_buyer_ledger(data_root=tmp_path, polymarket_executor=executor)

    assert path.read_bytes() == first
    assert [r["transaction_id"] for r in rebates.read_fee_rebates(path)] == ["E2ZX0HMG001N", "E2"]
    assert rebates.total_fee_rebates_usd(path) == 2.18
    assert read_auto_buyer_ledger(jsonl_path=ledger) == rows_before
    assert _today_auto_buyer_totals(tmp_path) == totals_before


@pytest.mark.parametrize(
    "activity",
    [
        _credit(status="ACCOUNT_BALANCE_CHANGE_STATUS_PENDING"),
        _credit(amount={"value": "1.78", "currency": "EUR"}),
        _credit(amount={"value": "1.78"}),
        _credit(amount="1.78"),
        _credit(value="0"),
        _credit(value="-1.78"),
        _credit(value="NaN"),
        _credit(value="Infinity"),
        _credit(value="abc"),
        _credit(value=True),
        _credit(value=10**400),
        _credit(transaction_id=""),
        _credit(transaction_id=None),
        {**_credit(), "type": "ACTIVITY_TYPE_ACCOUNT_DEPOSIT"},
        {"type": "ACTIVITY_TYPE_TAKER_FEE_REBATE"},
        "junk",
    ],
)
def test_only_completed_positive_usd_credits_are_recorded(tmp_path, activity):
    path = tmp_path / "polymarket_rebates.jsonl"
    assert rebates.record_fee_rebates([activity], path) == 0
    assert list(tmp_path.iterdir()) == []


def test_appending_keeps_existing_bytes_including_a_damaged_line(tmp_path):
    path = tmp_path / "polymarket_rebates.jsonl"
    rebates.record_fee_rebates([_credit("A", "1.00")], path)
    damaged = path.read_bytes() + b"\xff{torn"  # no trailing newline
    path.write_bytes(damaged)

    assert rebates.record_fee_rebates([_credit("A", "1.00"), _credit("B", "2.00")], path) == 1

    assert path.read_bytes().startswith(damaged + b"\n")
    assert rebates.total_fee_rebates_usd(path) == 3.0


def test_concurrent_recorders_store_each_credit_once(tmp_path, monkeypatch):
    monkeypatch.setattr(rebates, "_LOCK_WAIT_SECONDS", 60.0)
    path = tmp_path / "polymarket_rebates.jsonl"
    batches = [[_credit(f"T{i}", "1.00") for i in range(start, start + 6)] for start in range(8)]
    barrier = threading.Barrier(len(batches))
    errors: list[BaseException] = []

    def _record(batch: list[dict[str, Any]]) -> None:
        try:
            barrier.wait()
            rebates.record_fee_rebates(batch, path)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_record, args=(batch,)) for batch in batches]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert sorted(r["transaction_id"] for r in lines) == sorted(f"T{i}" for i in range(13))


def test_a_busy_lock_skips_with_a_warning(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(rebates, "_LOCK_WAIT_SECONDS", 0.0)
    path = tmp_path / "polymarket_rebates.jsonl"
    held = acquire_lock(tmp_path / "polymarket_rebates.jsonl.lock")
    try:
        with caplog.at_level(logging.WARNING, logger=rebates.__name__):
            assert rebates.record_fee_rebates([_credit()], path) == 0
    finally:
        release_lock(held)
    assert "locked" in caplog.text
    assert not path.exists()
    assert rebates.record_fee_rebates([_credit()], path) == 1


def test_a_rebate_write_failure_never_breaks_settlement(tmp_path, monkeypatch, caplog):
    ledger = _open_row(tmp_path)

    def _boom(*_args: Any) -> None:
        raise ZeroDivisionError("disk on fire")

    monkeypatch.setattr(rebates, "_replace_with_retry", _boom)
    with caplog.at_level(logging.WARNING, logger=rebates.__name__):
        summary = settle_auto_buyer_ledger(data_root=tmp_path, polymarket_executor=_Executor([_credit()]))

    assert summary["pending"] == 1
    assert read_auto_buyer_ledger(jsonl_path=ledger)[0]["status"] == "open"
    assert "Failed to record Polymarket fee rebates" in caplog.text


def test_the_rebate_file_follows_the_ledger_root(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path))
    expected = tmp_path / "polymarket_rebates.jsonl"
    assert rebates.account_rebates_path() == expected
    assert rebates.account_rebates_path(tmp_path) == expected
    assert rebates.account_rebates_path(tmp_path / "paper_auto_buyer") == expected


def test_the_daily_report_shows_the_recorded_total(tmp_path):
    empty = build_auto_buyer_report(tmp_path, "2026-12-02")
    assert empty["fee_rebates"] == {"credits": 0, "total_usd": 0}
    assert "fee rebates" not in render_markdown(empty)

    rebates.record_fee_rebates(
        [_credit("A", "1.78"), _credit("B", "0.22")], rebates.account_rebates_path(tmp_path)
    )
    report = build_auto_buyer_report(tmp_path, "2026-12-02")

    assert report["fee_rebates"] == {"credits": 2, "total_usd": 2.0}
    assert "Account fee rebates recorded to date: $2.00 (2 credits" in render_markdown(report)
