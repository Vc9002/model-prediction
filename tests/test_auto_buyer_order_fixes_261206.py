"""Order-path fixes (2026-12-06): the live switch is asked again before the resting fallback leg, and
execute() reports where its time went into the live fills record. Every exchange call is a fake (no
network, no sleeps)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
import test_live_order_safety as safety
from test_live_order_safety import (  # the shared fake exchange and order builders
    CREDS,
    GTD,
    IOC,
    FakeExchange,
    _audit_events,
    _executor,
    _pick_row,
    _snapshot,
    _start,
    _ticket,
)

from model_prediction.audit import AuditLog
from model_prediction.data_sources import polymarket_execute as pe
from model_prediction.data_sources import polymarket_us as pm
from model_prediction.portfolio import auto_buyer_tracking as tracking
from model_prediction.portfolio import auto_executor

buyer_env = safety.buyer_env


@pytest.fixture
def exchange(monkeypatch):
    fake = FakeExchange()
    monkeypatch.setattr(pe.httpx, "request", fake)
    monkeypatch.setattr(pe.time, "sleep", lambda *_a: None)
    return fake


def _tifs(exchange: FakeExchange) -> list[str]:
    return [c["json"]["tif"] for c in exchange.order_posts()]


def _run(executor: pe.PolymarketExecutor, start, **ticket: Any) -> dict[str, Any]:
    return executor.execute(_ticket(start, **ticket), _pick_row(start), execute_flag=True, user_command=True)


def _off_once_the_ioc_is_sent(exchange: FakeExchange, switch: dict[str, bool]) -> None:
    """The operator's /liveoff lands while the primary order is in flight."""

    def send(body):
        switch["on"] = False
        return exchange.default_post(body)

    exchange.post_script = [send]


def _assert_ioc_intact_and_nothing_rests(exchange: FakeExchange, result: dict[str, Any]) -> None:
    assert _tifs(exchange) == [IOC], "no fallback leg may be sent"
    assert exchange.cancels() == []
    assert result["status"] == "submitted"
    assert result["fallback_status"] == "not_placed_live_off"
    assert result["fallback_order_id"] is None
    assert result["fallback_resting_shares"] == 0.0
    assert result["good_till_time"] is None
    assert result["order_ids"] == [result["order_id"]]
    assert result["filled_size_shares"] == 4.0
    assert result["estimated_filled_cost_usd"] == pytest.approx(2.08)
    assert result["order_state"] == "ORDER_STATE_PARTIALLY_FILLED"


# ------------------------------------------------------------------ change 1: the switch recheck


def test_switch_turned_off_during_the_ioc_places_no_fallback(tmp_path, exchange):
    start = _start()
    switch = {"on": True}
    executor = _executor(tmp_path, _snapshot(start))
    executor.fallback_switch_check = lambda: switch["on"]
    _off_once_the_ioc_is_sent(exchange, switch)

    result = _run(executor, start)

    _assert_ioc_intact_and_nothing_rests(exchange, result)
    assert "switched off" in result["fallback_error"]
    (executed,) = _audit_events(tmp_path, "order_executed")
    assert executed["payload"]["fallback_status"] == "not_placed_live_off"
    assert executed["payload"]["filled_size_shares"] == 4.0


@pytest.mark.parametrize("answer", [False, None, 1, "yes", OSError("state file locked"), ValueError("bad")])
def test_anything_but_a_literal_true_places_no_fallback(tmp_path, exchange, answer):
    start = _start()
    executor = _executor(tmp_path, _snapshot(start))

    def check():
        if isinstance(answer, Exception):
            raise answer
        return answer

    executor.fallback_switch_check = check
    result = _run(executor, start)

    _assert_ioc_intact_and_nothing_rests(exchange, result)
    if isinstance(answer, Exception):
        assert type(answer).__name__ in result["fallback_error"]


def test_unreadable_buyer_state_through_the_buyers_own_check_places_no_fallback(
    tmp_path, exchange, monkeypatch
):
    def unreadable():
        raise OSError("state unreadable")

    monkeypatch.setattr(auto_executor, "load_auto_buyer_state", unreadable)
    start = _start()
    executor = _executor(tmp_path, _snapshot(start))
    executor.fallback_switch_check = auto_executor._live_buying_still_enabled

    _assert_ioc_intact_and_nothing_rests(exchange, _run(executor, start))


def test_zero_fill_ioc_with_the_switch_off_leaves_nothing_on_the_exchange(tmp_path, exchange):
    exchange.ioc_fill = 0.0
    start = _start()
    executor = _executor(tmp_path, _snapshot(start))
    executor.fallback_switch_check = lambda: False

    result = _run(executor, start)

    assert _tifs(exchange) == [IOC]
    assert result["fallback_status"] == "not_placed_live_off"
    assert result["filled_size_shares"] == 0.0
    assert result["fallback_order_id"] is None and result["fill_known"] is True


def test_switch_on_is_asked_after_the_ioc_and_the_fallback_rests(tmp_path, exchange):
    start = _start()
    posts_when_asked: list[list[str]] = []

    def check() -> bool:
        posts_when_asked.append(_tifs(exchange))
        return True

    executor = pe.PolymarketExecutor(
        AuditLog(tmp_path / "audit.jsonl"),
        confirm=lambda _prompt: "Y",
        environ=dict(CREDS),
        live_quote=lambda _slug: _snapshot(start),
        fallback_switch_check=check,
    )
    result = _run(executor, start)

    assert posts_when_asked == [[IOC]]
    assert _tifs(exchange) == [IOC, GTD]
    assert result["fallback_status"] == "resting"


def test_a_full_fill_never_asks_the_switch(tmp_path, exchange):
    exchange.ioc_fill = 10.0
    start = _start()
    executor = _executor(tmp_path, _snapshot(start))
    executor.fallback_switch_check = lambda: pytest.fail("no fallback, so nothing to ask")

    assert _run(executor, start)["fallback_status"] == "not_needed"


@pytest.mark.parametrize("authorization", ["qualified_model", "manual_research_override"])
def test_an_order_without_a_switch_rests_its_fallback_as_before(
    tmp_path, exchange, monkeypatch, authorization
):
    monkeypatch.setattr(
        auto_executor, "load_auto_buyer_state", lambda: pytest.fail("manual orders ignore the buyer switch")
    )
    start = _start()

    result = _run(_executor(tmp_path, _snapshot(start)), start, authorization_type=authorization)

    assert _tifs(exchange) == [IOC, GTD]
    assert result["fallback_status"] == "resting"


def test_buyer_pass_records_the_partial_row_without_alarm_and_stops_buying(
    tmp_path, exchange, buyer_env, monkeypatch
):
    """The buyer wired as auto_executor is meant to wire it: the switch goes off during the first IOC."""
    switch = {"on": True}
    real = pe.PolymarketExecutor

    def wired(**kwargs: Any) -> pe.PolymarketExecutor:
        executor = real(**kwargs)
        executor.fallback_switch_check = auto_executor._live_buying_still_enabled
        return executor

    monkeypatch.setattr(auto_executor, "PolymarketExecutor", wired)
    monkeypatch.setattr(auto_executor, "_live_buying_still_enabled", lambda: switch["on"])
    _off_once_the_ioc_is_sent(exchange, switch)
    rows = [safety._brow("k1", "g1"), safety._brow("k2", "g2")]
    buyer = safety._buyer(tmp_path, rows, recheck_enabled_before_submit=True)

    result = buyer.evaluate_and_execute([dict(r) for r in rows])

    assert _tifs(exchange) == [IOC]
    assert result.alarms == []
    assert result.live_halt_reason == "kill_switch"
    (row,) = safety._ledger(tmp_path)
    assert row["shares"] == 4.0
    assert row["fallback_status"] == "not_placed_live_off"
    assert not row.get("fallback_order_id")
    assert row["fallback_reconciled"] is True
    assert auto_executor._pending_exposure_cost(row, with_fee=True) == 0.0
    (record,) = _records(tracking.tracking_log_path(tmp_path, tracking.LIVE_FILL_LOG_NAME))
    assert record["fallback_status"] == "not_placed_live_off"
    assert record["fill_path"] == "ioc_partial"
    assert "primary_post" in record["execution_timings"]["stage_ms"]


# ------------------------------------------------------------------ change 2: timings and 429 waits


def _records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _logged(tmp_path: Path, executor: pe.PolymarketExecutor, start) -> tuple[Any, dict[str, Any]]:
    log = tmp_path / "fills.jsonl"
    try:
        outcome: Any = tracking.execute_with_fill_log(
            executor.execute,
            log_path=log,
            order_payload={"pick_id": "pick-1", "event_start_utc": _pick_row(start)["event_start_utc"]},
            source_row=_pick_row(start),
            ticket=_ticket(start),
            pick_row=_pick_row(start),
            execute_flag=True,
            user_command=True,
        )
    except (pe.ExecutionGateError, pe.OrderSubmitUnknownError) as error:
        outcome = error
    (record,) = _records(log)
    return outcome, record


def test_fill_record_carries_stage_timings_and_nothing_else_gains_keys(tmp_path, exchange):
    start = _start()

    result, record = _logged(tmp_path, _executor(tmp_path, _snapshot(start)), start)

    timings = record["execution_timings"]
    assert set(timings["stage_ms"]) == {
        "audit_scan",
        "verify_quote",
        "audit_intent",
        "primary_post",
        "fallback_post",
        "fallback_verify",
        "audit_outcome",
    }
    assert all(value >= 0 for value in timings["stage_ms"].values())
    assert timings["total_ms"] >= 0
    assert timings["rate_limit_wait_count"] == 0 and timings["rate_limit_wait_seconds"] == 0
    assert "execution_timings" not in result
    for event in AuditLog(tmp_path / "audit.jsonl").events():
        assert "execution_timings" not in event["payload"]


@pytest.mark.parametrize(
    ("step", "outcome"),
    [((400, "bad order"), "refused"), (httpx.ReadTimeout("read timed out"), "submit_unknown")],
)
def test_failed_attempts_are_timed_too(tmp_path, exchange, step, outcome):
    exchange.post_script = [step]
    start = _start()

    _error, record = _logged(tmp_path, _executor(tmp_path, _snapshot(start)), start)

    assert record["outcome"] == outcome
    assert {"audit_scan", "primary_post", "audit_outcome"} <= set(record["execution_timings"]["stage_ms"])


class _Gateway:
    """A gateway client that is rate limited once, with a long Retry-After, then answers."""

    def __init__(self) -> None:
        self.calls = 0

    def get(self, url: str, params: Any = None) -> httpx.Response:
        self.calls += 1
        request = httpx.Request("GET", url)
        if self.calls == 1:
            return httpx.Response(429, headers={"Retry-After": "30"}, request=request)
        return httpx.Response(200, json={}, request=request)


def test_429_waits_on_the_quote_read_and_the_post_are_counted_and_warned(
    tmp_path, exchange, monkeypatch, caplog
):
    slept: list[float] = []
    monkeypatch.setattr(pm.time, "sleep", slept.append)  # the one ``time`` module both files use
    exchange.post_script = [(429, "slow down")]
    start = _start()
    client = pm.PolymarketUSClient(client=_Gateway())  # type: ignore[arg-type]

    def quote(_slug: str) -> dict[str, Any]:
        client._get("/v1/market/slug/x")
        return _snapshot(start)

    executor = _executor(tmp_path, _snapshot(start))
    executor._live_quote = quote
    with caplog.at_level(logging.WARNING):
        result, record = _logged(tmp_path, executor, start)

    assert result["fallback_status"] == "resting"
    assert slept == [10.0, 0.5], "the waits themselves are unchanged"
    timings = record["execution_timings"]
    assert timings["rate_limit_wait_count"] == 2
    assert timings["rate_limit_wait_seconds"] == pytest.approx(10.5)
    assert [w["seconds"] for w in timings["rate_limit_waits"]] == [10.0, 0.5]
    assert "429 during order execution: waiting 10.00 s" in caplog.text
    assert pm.ORDER_RATE_LIMIT_WAITS.get() is None, "collection ends with the order"


def test_429_waits_outside_an_order_are_not_collected_or_warned(monkeypatch, caplog):
    monkeypatch.setattr(pm.time, "sleep", lambda *_a: None)
    with caplog.at_level(logging.WARNING):
        pm.PolymarketUSClient(client=_Gateway())._get("/v1/markets")  # type: ignore[arg-type]
    assert caplog.text == ""


def test_a_broken_diagnostics_clock_changes_nothing(tmp_path, exchange, monkeypatch):
    def broken() -> float:
        raise RuntimeError("no clock")

    monkeypatch.setattr(pe, "_timing_clock", broken)
    start = _start()

    result, record = _logged(tmp_path, _executor(tmp_path, _snapshot(start)), start)

    assert _tifs(exchange) == [IOC, GTD]
    assert result["fallback_status"] == "resting"
    assert record["execution_timings"]["stage_ms"] == {}
    assert record["execution_timings"]["total_ms"] is None


class _BrokenContext:
    def set(self, _value: Any) -> object:
        return object()

    def reset(self, _token: Any) -> None:
        raise ValueError("token from another context")


@pytest.mark.parametrize("broken", ["add", "report", "start", "reset"])
def test_broken_timing_bookkeeping_changes_nothing(tmp_path, exchange, monkeypatch, broken):
    def boom(*_a: Any, **_k: Any) -> None:
        raise ValueError("broken bookkeeping")

    if broken == "reset":
        monkeypatch.setattr(pe, "ORDER_RATE_LIMIT_WAITS", _BrokenContext())
    else:
        monkeypatch.setattr(pe._OrderTimings, "__init__" if broken == "start" else broken, boom)
    start = _start()

    result, record = _logged(tmp_path, _executor(tmp_path, _snapshot(start)), start)

    assert _tifs(exchange) == [IOC, GTD]
    assert result["status"] == "submitted" and result["fallback_status"] == "resting"
    assert record["order_id"] == result["order_id"]
    assert [e["event_type"] for e in AuditLog(tmp_path / "audit.jsonl").events()] == [
        "order_intent",
        "order_executed",
    ]


def test_unserializable_timings_never_cost_the_fill_record_or_the_result(tmp_path):
    class Odd:
        def __init__(self) -> None:
            loop: dict[str, Any] = {}
            loop["self"] = loop
            self.last_execution_timings = loop

        def execute(self, **_kwargs: Any) -> dict[str, Any]:
            return {"status": "submitted", "order_id": "O1"}

    log = tmp_path / "fills.jsonl"
    out = tracking.execute_with_fill_log(Odd().execute, log_path=log, order_payload={}, source_row={})

    assert out == {"status": "submitted", "order_id": "O1"}
    (record,) = _records(log)
    assert record["execution_timings"] is None and record["order_id"] == "O1"
