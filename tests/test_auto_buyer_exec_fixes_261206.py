"""Buy-blocking checks, alarm history and the open-bets loss stop (review of 2026-12-05)."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest
from test_auto_buyer_cohorts import (  # noqa: F401 -- _isolate is an autouse fixture
    FakeExecutor,
    _cycle_harness,
    _isolate,
    decorate,
)
from test_auto_buyer_live_split import (  # noqa: F401 -- real_refresh is a fixture
    _capture_state_writes,
    _live_ids,
    _open_rows,
    _rows,
    _split_state,
    real_refresh,
)

from model_prediction.auto_buyer_chores import LIVE_SETTLE_CHORE, mark_chore_done
from model_prediction.domain import iso_utc, utc_now
from model_prediction.portfolio import auto_executor

pytestmark = pytest.mark.usefixtures("decorate")


def _ledger(root: Path, lines: list[str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "auto_buyer_ledger.jsonl"
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def _bet(**extra) -> str:
    row = {
        "order_id": "o1",
        "pick_id": "old-pick",
        "status": "open",
        "result": "open",
        "cost_usd": 5.0,
        "fee_usd": 0.17,
        "market_slug": "asc-nba-aaa-bbb-2026-01-01-pos-1pt5",
        "executed_at_utc": iso_utc(utc_now() - timedelta(days=2)),
    }
    row.update(extra)
    return json.dumps(row)


def test_a_corrupt_ledger_line_blocks_live_buying(tmp_path):
    _ledger(tmp_path, [_bet(status="settled"), '{"order_id": "torn'])
    block = auto_executor._live_buy_block(tmp_path)
    assert block is not None and block[0] == "live_ledger_corrupt"


def test_open_bets_without_a_recent_settle_block_live_buying(tmp_path):
    _ledger(tmp_path, [_bet()])
    block = auto_executor._live_buy_block(tmp_path)
    assert block is not None and block[0] == "live_settle_stale"


@pytest.mark.parametrize("name", [LIVE_SETTLE_CHORE, auto_executor.LIVE_SETTLE_OK_MARK])
def test_either_settle_mark_clears_the_block(tmp_path, name):
    _ledger(tmp_path, [_bet()])
    mark_chore_done(tmp_path, name)
    assert auto_executor._live_buy_block(tmp_path) is None


def test_no_open_bets_needs_no_settle_mark(tmp_path):
    _ledger(tmp_path, [_bet(status="settled", result="win")])
    assert auto_executor._live_buy_block(tmp_path) is None
    assert auto_executor._live_buy_block(tmp_path / "empty") is None


def test_open_exposure_counts_open_rows_and_charges_an_unreadable_one(tmp_path):
    _ledger(tmp_path, [_bet(), _bet(order_id="o2", status="settled"), _bet(order_id="o3", cost_usd="x")])
    assert auto_executor._live_open_exposure(tmp_path, unreadable_usd=25.0) == pytest.approx(30.17)


def test_the_open_bets_stop_is_off_unless_the_state_says_true():
    for value, expected in ((None, False), ("true", False), (True, True)):
        state = _split_state(True)
        state["loss_stop_counts_open_bets"] = value
        kwargs = auto_executor._base_auto_execution_kwargs_from_state(state)
        assert kwargs["loss_stop_counts_open_bets"] is expected


@pytest.mark.usefixtures("real_refresh")
def test_a_blocked_live_role_buys_nothing_and_alarms(monkeypatch, tmp_path):
    _cycle_harness(monkeypatch, tmp_path, _split_state(True), _rows())
    _open_rows(monkeypatch, _rows())
    _capture_state_writes(monkeypatch)
    monkeypatch.setattr(auto_executor, "_live_buy_block", lambda _root: ("live_settle_stale", "stale"))
    with pytest.raises(auto_executor.LiveAutoBuyerAlarm) as caught:
        auto_executor.run_auto_buyer_cycle(role=auto_executor.CYCLE_ROLE_LIVE)
    assert [a["alarm"] for a in caught.value.alarms] == ["live_settle_stale"]
    assert _live_ids() == []


@pytest.mark.usefixtures("real_refresh")
def test_cycle_level_alarms_reach_the_live_history(monkeypatch, tmp_path):
    _cycle_harness(monkeypatch, tmp_path, _split_state(True), _rows())
    _open_rows(monkeypatch, _rows())
    _capture_state_writes(monkeypatch)
    written: list[dict] = []
    monkeypatch.setattr(
        auto_executor, "_append_auto_buyer_cycle_history", lambda row, history_path=None: written.append(row)
    )
    monkeypatch.setattr(auto_executor, "_live_buy_block", lambda _root: ("live_ledger_corrupt", "bad line"))
    with pytest.raises(auto_executor.LiveAutoBuyerAlarm):
        auto_executor.run_auto_buyer_cycle(role=auto_executor.CYCLE_ROLE_LIVE)
    extra = [row for row in written if row.get("pass") == "cohort_live_alarms"]
    assert [a["alarm"] for a in extra[0]["alarms"]] == ["live_ledger_corrupt"]


@pytest.mark.usefixtures("real_refresh")
@pytest.mark.parametrize("counts_open, bought", [(False, ["live-pick"]), (True, [])])
def test_open_bets_stop_refuses_a_buy_that_could_breach_it(monkeypatch, tmp_path, counts_open, bought):
    state = _split_state(True)
    state["max_daily_loss_usd"] = 50.0
    state["loss_stop_counts_open_bets"] = counts_open
    _cycle_harness(monkeypatch, tmp_path, state, _rows())
    _open_rows(monkeypatch, _rows())
    _capture_state_writes(monkeypatch)
    monkeypatch.setattr(auto_executor, "_live_buy_block", lambda _root: None)
    monkeypatch.setattr(auto_executor, "_live_open_exposure", lambda _root, **_k: 49.0)
    try:
        auto_executor.run_auto_buyer_cycle(role=auto_executor.CYCLE_ROLE_LIVE)
    except auto_executor.LiveAutoBuyerAlarm:
        pytest.fail("neither path raises an alarm")
    assert _live_ids() == bought


def test_a_settle_that_saved_nothing_leaves_no_mark(monkeypatch, tmp_path):
    from model_prediction.portfolio import auto_buyer_ledger

    monkeypatch.setattr(auto_executor, "DATA", tmp_path)
    monkeypatch.setattr(auto_executor, "_live_book_lock_path", lambda: tmp_path / "live.lock")
    monkeypatch.setattr(
        auto_buyer_ledger,
        "settle_auto_buyer_ledger",
        lambda *a, **k: {"settle_incomplete": ["ledger_not_rewritten"]},
    )
    result = auto_executor._settle_live_book_under_lock()
    assert result["status"] == "error" and "ledger_not_rewritten" in result["error"]
    assert not auto_executor.chore_done_within(tmp_path, auto_executor.LIVE_SETTLE_OK_MARK, 60)

    monkeypatch.setattr(auto_buyer_ledger, "settle_auto_buyer_ledger", lambda *a, **k: {"settled": 0})
    assert auto_executor._settle_live_book_under_lock()["status"] == "settled_live_book_only"
    assert auto_executor.chore_done_within(tmp_path, auto_executor.LIVE_SETTLE_OK_MARK, 60)


def test_the_stale_settle_block_waits_for_the_chores_window_to_open(monkeypatch, tmp_path):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    _ledger(tmp_path, [_bet()])
    for hour, minute, blocked in ((8, 5, False), (8, 20, True), (7, 59, True)):
        moment = datetime(2026, 12, 7, hour, minute, tzinfo=ZoneInfo("America/New_York"))
        monkeypatch.setattr(auto_executor, "utc_now", lambda moment=moment: moment)
        assert (auto_executor._live_buy_block(tmp_path) is not None) is blocked
