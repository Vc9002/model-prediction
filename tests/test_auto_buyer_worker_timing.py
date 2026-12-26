"""The buyer's step timings: log lines only, which can change neither the result line nor a buy."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from model_prediction import auto_buyer_worker as worker
from model_prediction import buyer_timing
from model_prediction.portfolio import auto_executor

STEPS = ["lock_wait", "cycle", "ncaab_spread_paper_trial", "nba_ml_v6_paper_trial", "pretip_close_capture"]


class _BrokenStream:
    def write(self, _text: str) -> int:
        raise OSError("log disk is full")

    def flush(self) -> None:
        raise OSError("log disk is full")


@pytest.fixture
def calls(monkeypatch) -> list[str]:
    """The worker with every step faked; the list records the order the steps ran in."""
    ran: list[str] = []

    def step(name: str):
        def run(*_args, **_kwargs):
            ran.append(name)
            return {"status": "ok"}

        return run

    monkeypatch.setattr(worker, "enable_background_priority", lambda: None)
    monkeypatch.setattr(worker.RuntimePaths, "resolve", lambda **_: SimpleNamespace(lock_root=Path(".")))
    monkeypatch.setattr(worker, "acquire_lock", lambda *_a, **_k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(worker, "chore_done_within", lambda *_a: False)
    monkeypatch.setattr(worker, "run_auto_buyer_cycle", step("cycle"))
    monkeypatch.setattr(worker, "run_ncaab_spread_paper_trial", step("ncaab_spread_paper_trial"))
    monkeypatch.setattr(worker, "run_nba_ml_v6_paper_trial", step("nba_ml_v6_paper_trial"))
    monkeypatch.setattr(worker, "_pretip_close_capture", step("pretip_close_capture"))
    return ran


def _steps(stderr: str) -> list[str]:
    lines = [line for line in stderr.splitlines() if line.startswith(buyer_timing.LINE_PREFIX)]
    records = [json.loads(line.removeprefix(buyer_timing.LINE_PREFIX)) for line in lines]
    assert all(record["seconds"] >= 0 and record["ended_at_utc"] for record in records)
    return [record["step"] for record in records]


def test_each_step_is_timed_and_the_result_line_is_unchanged(calls, capsys):
    assert worker.main() == 0
    captured = capsys.readouterr()
    assert _steps(captured.err) == STEPS
    assert calls == STEPS[1:]
    ok = {"status": "ok"}
    expected = {**ok, **{name: ok for name in STEPS[2:]}}
    assert captured.out == json.dumps(expected) + "\n"


def test_a_step_is_logged_before_the_next_one_starts(calls, monkeypatch, capsys):
    """A run killed at the time limit has to leave the steps it finished in its log."""
    seen: list[str] = []

    def trial():
        seen.extend(_steps(capsys.readouterr().err))
        return {"status": "ok"}

    monkeypatch.setattr(worker, "run_ncaab_spread_paper_trial", trial)
    assert worker.main() == 0
    assert seen == ["lock_wait", "cycle"]


def test_a_busy_lock_logs_its_wait_and_still_exits_75(calls, monkeypatch, capsys):
    monkeypatch.setattr(worker, "acquire_lock", lambda *_a, **_k: None)
    assert worker.main() == worker.LOCK_BUSY_EXIT == 75
    captured = capsys.readouterr()
    assert _steps(captured.err) == ["lock_wait"]
    assert json.loads(captured.out) == {"status": "skipped", "reason": "AUTO_BUYER_LOCK_BUSY"}
    assert calls == []


@pytest.mark.parametrize("stream", [_BrokenStream(), None])
def test_timing_that_cannot_be_written_stops_nothing(calls, monkeypatch, capsys, stream):
    monkeypatch.setattr(sys, "stderr", stream)
    assert worker.main() == 0
    assert calls == STEPS[1:]
    assert json.loads(capsys.readouterr().out)["status"] == "ok"


def test_a_failing_step_is_timed_and_fails_the_run_as_before(calls, monkeypatch, capsys):
    def boom(**_kwargs):
        raise RuntimeError("live failed")

    monkeypatch.setattr(worker, "run_auto_buyer_cycle", boom)
    assert worker.main() == 1
    captured = capsys.readouterr()
    assert _steps(captured.err) == STEPS
    assert json.loads(captured.out)["live_auto_buyer"] == {"status": "error", "reason": "live failed"}


def test_the_trials_ledger_reads_are_timed(monkeypatch, capsys):
    monkeypatch.setattr(auto_executor, "ledger_authority", lambda: "xlsx")
    assert auto_executor.read_open_trial_picks(lambda: [{"status": "open"}]) == [{"status": "open"}]
    assert _steps(capsys.readouterr().err) == ["trial_full_read_with_cache_refresh"]
