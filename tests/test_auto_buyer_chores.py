"""Work split out of the buyer run (operator 2026-12-05), and its hand-back when the chores task is down."""

import json
from datetime import timedelta
from types import SimpleNamespace

import pytest
from test_auto_buyer_live_split import _cycle_harness, _paper_twin_cohorts, _rows, _split_state
from test_pretip_close_capture import _patch_worker

from model_prediction import auto_buyer_chores as chores
from model_prediction import auto_buyer_chores_worker, run_supervisor
from model_prediction import auto_buyer_worker as worker
from model_prediction.domain import iso_utc, utc_now
from model_prediction.portfolio import auto_executor


def _stamp(root, name, age_seconds):
    path = root / "logs" / f"auto_buyer_chore_{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"finished_at_utc": iso_utc(utc_now() - timedelta(seconds=age_seconds))}))


def test_a_chore_mark_is_fresh_only_inside_its_window(tmp_path):
    assert not chores.chore_done_within(tmp_path, "x", 60)  # never ran
    chores.mark_chore_done(tmp_path, "x")
    assert chores.chore_done_within(tmp_path, "x", 60)
    _stamp(tmp_path, "x", 120)
    assert not chores.chore_done_within(tmp_path, "x", 60)
    _stamp(tmp_path, "x", -300)  # a future stamp is not trusted
    assert not chores.chore_done_within(tmp_path, "x", 60)
    (tmp_path / "logs" / "auto_buyer_chore_x.json").write_text("not json")
    assert not chores.chore_done_within(tmp_path, "x", 60)


def _paper_cycle(monkeypatch, tmp_path):
    calls = _cycle_harness(monkeypatch, tmp_path, _split_state(True, _paper_twin_cohorts()), _rows())
    monkeypatch.setattr(auto_executor, "PAPER_AUTO_BUYER_DATA_ROOT", tmp_path / "paper_auto_buyer")
    return calls, auto_executor.run_auto_buyer_cycle(forecast_date="2026-11-28")


def test_buyer_settles_the_live_book_itself_when_the_chores_task_is_silent(monkeypatch, tmp_path):
    calls, summary = _paper_cycle(monkeypatch, tmp_path)
    assert None in calls["settled"]
    assert summary["reconciliation"] == {"status": "settled_live_book_only"}


def test_buyer_leaves_the_live_book_to_a_recent_chores_run(monkeypatch, tmp_path):
    _stamp(tmp_path, chores.LIVE_SETTLE_CHORE, 60)
    calls, summary = _paper_cycle(monkeypatch, tmp_path)
    assert None not in calls["settled"]
    assert summary["reconciliation"] == {"status": "delegated_to_chores_worker"}


def test_buyer_takes_the_live_settle_back_from_a_stale_chores_task(monkeypatch, tmp_path):
    _stamp(tmp_path, chores.LIVE_SETTLE_CHORE, chores.CHORE_TAKEOVER_SECONDS + 60)
    calls, _summary = _paper_cycle(monkeypatch, tmp_path)
    assert None in calls["settled"]


def test_paper_book_settles_after_the_buys_and_only_every_half_hour(monkeypatch, tmp_path):
    calls, summary = _paper_cycle(monkeypatch, tmp_path)
    assert auto_executor.PAPER_AUTO_BUYER_DATA_ROOT in calls["settled"]
    assert "paper_settle" in summary["phase_seconds"]
    calls, summary = _paper_cycle(monkeypatch, tmp_path)
    assert auto_executor.PAPER_AUTO_BUYER_DATA_ROOT not in calls["settled"]
    _stamp(
        tmp_path / "paper_auto_buyer", chores.PAPER_SETTLE_CHORE, chores.PAPER_SETTLE_INTERVAL_SECONDS + 60
    )
    calls, _summary = _paper_cycle(monkeypatch, tmp_path)
    assert auto_executor.PAPER_AUTO_BUYER_DATA_ROOT in calls["settled"]


def _run_chores(monkeypatch, tmp_path, settle_status, capture_status, wanted=True):
    monkeypatch.setattr(auto_executor, "DATA", tmp_path)
    monkeypatch.setattr(auto_executor, "load_auto_buyer_state", dict)
    monkeypatch.setattr(auto_executor, "live_book_settle_wanted", lambda _state: wanted)
    monkeypatch.setattr(auto_executor, "_settle_live_book_under_lock", lambda: {"status": settle_status})
    monkeypatch.setattr(
        auto_buyer_chores_worker, "_pretip_close_capture", lambda *_a: {"status": capture_status}
    )
    monkeypatch.setattr(auto_buyer_chores_worker, "enable_background_priority", lambda: True)
    monkeypatch.setattr(
        auto_buyer_chores_worker.RuntimePaths, "resolve", lambda **_k: SimpleNamespace(runtime_root=tmp_path)
    )
    return auto_buyer_chores_worker.main()


def test_chores_worker_marks_only_what_finished(monkeypatch, tmp_path):
    assert _run_chores(monkeypatch, tmp_path, "settled_live_book_only", "idle") == 0
    assert chores.chore_done_within(tmp_path, chores.LIVE_SETTLE_CHORE, 60)
    assert chores.chore_done_within(tmp_path, chores.CLOSE_CAPTURE_CHORE, 60)


@pytest.mark.parametrize("status", ["error", "skipped"])
def test_a_failed_or_skipped_chore_leaves_no_mark(monkeypatch, tmp_path, status):
    assert _run_chores(monkeypatch, tmp_path, status, status) == 0
    assert not chores.chore_done_within(tmp_path, chores.LIVE_SETTLE_CHORE, 60)
    assert not chores.chore_done_within(tmp_path, chores.CLOSE_CAPTURE_CHORE, 60)


def test_chores_leaves_the_live_book_alone_when_no_settle_is_wanted(monkeypatch, tmp_path):
    assert _run_chores(monkeypatch, tmp_path, "settled_live_book_only", "idle", wanted=False) == 0
    assert not chores.chore_done_within(tmp_path, chores.LIVE_SETTLE_CHORE, 60)


def test_settle_is_wanted_only_with_the_live_pass_split_out(monkeypatch, tmp_path):
    monkeypatch.setattr(auto_executor, "DATA", tmp_path)
    assert auto_executor.live_book_settle_wanted(_split_state(True, _paper_twin_cohorts()))
    assert not auto_executor.live_book_settle_wanted(_split_state(False, _paper_twin_cohorts()))
    off = {**_split_state(True, _paper_twin_cohorts()), "enabled": False}
    assert not auto_executor.live_book_settle_wanted(off)  # nothing pending either


def test_paper_settle_runs_once_per_interval_across_callers(tmp_path):
    ran = []
    assert chores.settle_paper_if_due(tmp_path, lambda: ran.append(1))
    assert not chores.settle_paper_if_due(tmp_path, lambda: ran.append(2))
    assert ran == [1]


def test_a_failed_paper_settle_is_retried_by_the_next_caller(tmp_path):
    assert chores.settle_paper_if_due(tmp_path, lambda: False)
    assert chores.settle_paper_if_due(tmp_path, lambda: True)


@pytest.mark.parametrize(
    ("age", "captures"), [(60, False), (chores.CHORE_TAKEOVER_SECONDS + 60, True)], ids=["fresh", "stale"]
)
def test_buyer_worker_takes_the_close_capture_only_from_a_stale_chores_task(
    monkeypatch, tmp_path, capsys, age, captures
):
    _patch_worker(monkeypatch, tmp_path)
    monkeypatch.setattr(auto_executor, "DATA", tmp_path)
    seen = []
    monkeypatch.setattr(worker, "capture_pretip_closes", lambda **_k: seen.append(1) or {"status": "ok"})
    _stamp(tmp_path, chores.CLOSE_CAPTURE_CHORE, age)
    assert worker.main() == 0
    assert bool(seen) is captures


def test_chores_is_a_supervised_worker():
    assert run_supervisor.DEFAULT_WORKER_TIMEOUTS["auto-buyer-chores"] == 1500.0
