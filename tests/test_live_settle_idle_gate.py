"""The chores worker skips the 30 s live-book settle only while nothing is open or pending (2026-12-12)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_prediction.auto_buyer_chores import LIVE_SETTLE_CHORE, mark_chore_done
from model_prediction.portfolio import auto_executor


def _ledger(root: Path, *lines: str) -> Path:
    path = root / "auto_buyer_ledger.jsonl"
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def _row(**extra) -> str:
    return json.dumps({"order_id": "o1", "pick_id": "p1", "status": "settled", **extra})


@pytest.fixture
def settles(monkeypatch, tmp_path):
    """Point the executor at tmp_path and count real settle passes."""
    calls: list[str] = []
    monkeypatch.setattr(auto_executor, "DATA", tmp_path)

    def real() -> dict[str, str]:
        calls.append("settle")
        return {"status": "settled_live_book_only"}

    monkeypatch.setattr(auto_executor, "_settle_live_book_under_lock", real)
    return calls


def _recent_full_pass(root: Path) -> None:
    mark_chore_done(root, auto_executor.LIVE_SETTLE_FULL_MARK)


def test_idle_book_with_a_recent_real_pass_skips_and_refreshes_the_ok_mark(tmp_path, settles):
    _ledger(tmp_path, _row())
    _recent_full_pass(tmp_path)
    assert auto_executor.settle_live_book_unless_idle() == {"status": "idle_nothing_open"}
    assert settles == []
    assert auto_executor.chore_done_within(tmp_path, auto_executor.LIVE_SETTLE_OK_MARK, 60)


def test_idle_book_without_a_recent_real_pass_still_settles(tmp_path, settles):
    _ledger(tmp_path, _row())
    assert auto_executor.settle_live_book_unless_idle()["status"] == "settled_live_book_only"
    assert settles == ["settle"]


def test_an_open_row_always_settles(tmp_path, settles):
    _ledger(tmp_path, _row(), _row(order_id="o2", status="open", fill_known=True))
    _recent_full_pass(tmp_path)
    assert auto_executor.settle_live_book_unless_idle()["status"] == "settled_live_book_only"
    assert settles == ["settle"]


@pytest.mark.parametrize(
    "extra",
    [
        {"fallback_order_id": "f1", "fallback_reconciled": False},
        {"status": "open", "fill_known": False},
        {"status": "mystery"},
    ],
)
def test_a_pending_or_unknown_row_is_not_idle(tmp_path, settles, extra):
    _ledger(tmp_path, _row(**extra))
    _recent_full_pass(tmp_path)
    assert auto_executor.settle_live_book_unless_idle()["status"] == "settled_live_book_only"
    assert settles == ["settle"]


def test_an_unreadable_line_fails_open(tmp_path, settles):
    _ledger(tmp_path, _row(), '{"order_id": "torn')
    _recent_full_pass(tmp_path)
    assert auto_executor.settle_live_book_unless_idle()["status"] == "settled_live_book_only"
    assert settles == ["settle"]


def test_a_real_settle_stamps_the_full_pass_mark(monkeypatch, tmp_path):
    from model_prediction.portfolio import auto_buyer_ledger

    monkeypatch.setattr(auto_executor, "DATA", tmp_path)
    monkeypatch.setattr(auto_executor, "_live_book_lock_path", lambda: tmp_path / "live.lock")
    monkeypatch.setattr(auto_buyer_ledger, "settle_auto_buyer_ledger", lambda *a, **k: {"settled": 0})
    assert auto_executor._settle_live_book_under_lock()["status"] == "settled_live_book_only"
    assert auto_executor.chore_done_within(tmp_path, auto_executor.LIVE_SETTLE_FULL_MARK, 60)


def test_the_chores_worker_marks_the_chore_done_on_an_idle_skip(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from model_prediction import auto_buyer_chores_worker as worker

    monkeypatch.setattr(auto_executor, "DATA", tmp_path)
    monkeypatch.setattr(auto_executor, "load_auto_buyer_state", dict)
    monkeypatch.setattr(auto_executor, "live_book_settle_wanted", lambda _state: True)
    monkeypatch.setattr(
        auto_executor, "settle_live_book_unless_idle", lambda: {"status": "idle_nothing_open"}
    )
    monkeypatch.setattr(worker, "_pretip_close_capture", lambda *_a: {"status": "idle"})
    monkeypatch.setattr(worker, "_not_bought_check", lambda _p: {"status": "ok"})
    monkeypatch.setattr(worker, "_health_check", lambda _p: {"status": "ok"})
    monkeypatch.setattr(worker, "enable_background_priority", lambda: True)
    monkeypatch.setattr(worker.RuntimePaths, "resolve", lambda **_k: SimpleNamespace(runtime_root=tmp_path))
    assert worker.main() == 0
    assert auto_executor.chore_done_within(tmp_path, LIVE_SETTLE_CHORE, 60)


def test_a_missing_ledger_is_idle_and_skips_after_a_recent_real_pass(tmp_path, settles):
    _recent_full_pass(tmp_path)
    assert auto_executor.settle_live_book_unless_idle() == {"status": "idle_nothing_open"}
    assert settles == []
