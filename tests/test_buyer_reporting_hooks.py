"""The two integration hooks for the buyer reporting tools: the not-bought check in the chores worker and
the ``slate`` command in ``telegram_control``.

These need integration_telegram_slate_and_not_bought_hook.patch applied; the tools themselves are tested in
test_buyer_reporting_tools.py. Everything runs on a synthetic runtime root under ``tmp_path``: nothing reaches
the exchange, and the real runtime is never read.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from model_prediction import auto_buyer_chores_worker as worker
from model_prediction import domain, telegram_control
from model_prediction.portfolio import auto_executor, not_bought_check, slate_cash_plan
from tests.test_buyer_reporting_tools import (
    TIP_A,
    build_runtime,
    cycle,
    iso,
    not_bought_runtime,
    slate_picks,
)

NOW = TIP_A - timedelta(minutes=8)
HISTORY = ("logs", "auto_buyer_cycle_history.jsonl")


def history_rows(root: Path) -> list[dict]:
    path = root.joinpath(*HISTORY)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def stalled_runtime(tmp_path: Path) -> Path:
    """An unbought game 8 minutes from tip with no live cycle for 30 minutes: an alarm."""
    return not_bought_runtime(tmp_path, cycles=[cycle(NOW - timedelta(minutes=30))])


def test_hook_appends_exactly_one_history_row_for_an_alerting_run(monkeypatch, tmp_path: Path) -> None:
    root = stalled_runtime(tmp_path)
    monkeypatch.setattr(domain, "utc_now", lambda: NOW)
    before = len(history_rows(root))
    result = worker._not_bought_check(SimpleNamespace(runtime_root=root))
    assert result["status"] == "ok" and result["alerts"] == 1 and result["intentional"] == 0
    rows = history_rows(root)
    assert len(rows) == before + 1
    assert rows[-1]["pass"] == "cohort_live_alarms" and rows[-1]["executed_at_utc"] == iso(NOW)
    assert [a["alarm"] for a in rows[-1]["alarms"]] == ["not_bought_near_tip"]
    # The row the hook wrote is not a live cycle, so the next run still sees the stalled worker.
    again = worker._not_bought_check(SimpleNamespace(runtime_root=root))
    assert again["alerts"] == 1 and len(history_rows(root)) == before + 2


def test_hook_appends_nothing_for_an_intentional_refusal(monkeypatch, tmp_path: Path) -> None:
    skip = {
        "book": "live",
        "cycle_at_utc": iso(NOW - timedelta(minutes=2)),
        "pick_id": "n1",
        "reason": "rejected_daily_loss_breaker",
        "reasons": ["rejected_daily_loss_breaker"],
    }
    root = not_bought_runtime(tmp_path, cycles=[cycle(NOW - timedelta(minutes=2))], skips=[skip])
    monkeypatch.setattr(domain, "utc_now", lambda: NOW)
    before = len(history_rows(root))
    result = worker._not_bought_check(SimpleNamespace(runtime_root=root))
    assert result["status"] == "ok" and result["alerts"] == 0 and result["intentional"] == 1
    assert len(history_rows(root)) == before


def test_hook_failure_returns_an_error_dict_and_writes_nothing(monkeypatch, tmp_path: Path) -> None:
    root = stalled_runtime(tmp_path)
    monkeypatch.setattr(domain, "utc_now", lambda: NOW)

    def boom(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(not_bought_check, "check_not_bought", boom)
    before = len(history_rows(root))
    result = worker._not_bought_check(SimpleNamespace(runtime_root=root))
    assert result == {"status": "error", "error": "RuntimeError: boom", "consecutive_errors": 1}
    assert len(history_rows(root)) == before


def test_hook_without_a_state_file_is_an_error_not_an_exception(tmp_path: Path) -> None:
    result = worker._not_bought_check(SimpleNamespace(runtime_root=tmp_path))
    assert result["status"] == "error" and "FileNotFoundError" in result["error"]


def test_the_check_runs_before_the_settle_and_the_capture_and_never_fails_main(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    order: list[str] = []

    def boom(*_a, **_k):
        order.append("check")
        raise RuntimeError("boom")

    def settle() -> dict:
        order.append("settle")
        return {"status": "settled_live_book_only"}

    def capture(*_a) -> dict:
        order.append("capture")
        return {"status": "idle"}

    monkeypatch.setattr(auto_executor, "DATA", tmp_path)
    monkeypatch.setattr(auto_executor, "load_auto_buyer_state", dict)
    monkeypatch.setattr(auto_executor, "live_book_settle_wanted", lambda _state: True)
    monkeypatch.setattr(auto_executor, "_settle_live_book_under_lock", settle)
    monkeypatch.setattr(worker, "_pretip_close_capture", capture)
    monkeypatch.setattr(worker, "enable_background_priority", lambda: True)
    monkeypatch.setattr(worker.RuntimePaths, "resolve", lambda **_k: SimpleNamespace(runtime_root=tmp_path))
    monkeypatch.setattr(not_bought_check, "check_not_bought", boom)
    assert worker.main() == 0
    assert order == ["check", "settle", "capture"]
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert printed["status"] == "ok" and printed["not_bought_check"]["status"] == "error"
    assert "RuntimeError: boom" in printed["not_bought_check"]["error"]  # the error text is in the output
    assert printed["not_bought_check_consecutive_errors"] == 1
    assert printed["live_settle"]["status"] == "settled_live_book_only"


@pytest.fixture
def slate_env(monkeypatch, tmp_path: Path) -> Path:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    root = build_runtime(tmp_path / "runtime", picks=slate_picks(now - timedelta(hours=1))).resolve()
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(root))
    monkeypatch.setattr(auto_executor, "DATA", root)
    monkeypatch.setattr(slate_cash_plan, "utc_now", lambda: now)
    return root


def test_slate_command_answers_with_the_plan_and_changes_nothing(slate_env: Path) -> None:
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in slate_env.rglob("*") if p.is_file()}
    answer = telegram_control.run_command("slate", [])
    assert answer["ok"] is True
    assert (
        "Slate cash plan for 2026-12-05" in answer["message"] and "Would NOT be bought:" in answer["message"]
    )
    assert answer["expected_bets"] == 3 and answer["dollars_needed_usd"] == pytest.approx(15.53, abs=0.02)
    assert answer["not_bought"] == [] and answer["cash_on_hand_usd"] == 50.0
    assert {
        p: (p.stat().st_size, p.stat().st_mtime_ns) for p in slate_env.rglob("*") if p.is_file()
    } == before


def test_slate_message_fits_telegram_and_keeps_the_summary(monkeypatch, slate_env: Path) -> None:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    from tests.test_buyer_reporting_tools import pick

    many = [
        pick(f"p{i}", f"EV-{i}", "total", "over", 200.5, TIP_A + timedelta(minutes=i), now, status="open")
        for i in range(60)
    ]
    root = build_runtime(slate_env.parent / "many", picks=many).resolve()
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(root))
    monkeypatch.setattr(auto_executor, "DATA", root)
    answer = telegram_control.run_command("slate", [])
    message = answer["message"]
    assert answer["ok"] is True and len(message) <= telegram_control.SLATE_MESSAGE_CHARS
    assert "Would NOT be bought:" in message and "Expected live bets:" in message
    assert message.index("Would NOT be bought") < message.index("In buy order")  # summary first, detail last
    assert "more bet line(s) not shown" in message


def test_slate_command_takes_no_arguments(slate_env: Path) -> None:
    answer = telegram_control.run_command("slate", ["extra"])
    assert answer["ok"] is False and "slate takes no arguments" in answer["message"]
    assert "slate" in telegram_control.USAGE


def test_a_permanently_failing_hook_is_counted_and_a_success_resets_it(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    root = stalled_runtime(tmp_path)
    monkeypatch.setattr(domain, "utc_now", lambda: NOW)
    real = not_bought_check.check_not_bought

    def boom(*_a, **_k):
        raise RuntimeError("boom")

    paths = SimpleNamespace(runtime_root=root)
    monkeypatch.setattr(not_bought_check, "check_not_bought", boom)
    with caplog.at_level("WARNING"):
        counts = [worker._not_bought_check(paths)["consecutive_errors"] for _ in range(3)]
    assert counts == [1, 2, 3]
    assert "not-bought check failed: RuntimeError: boom" in caplog.text  # the log carries it too
    status = json.loads(root.joinpath(*worker.NOT_BOUGHT_STATUS).read_text(encoding="utf-8"))
    assert status == {"consecutive_errors": 3, "last_error": "RuntimeError: boom"}
    monkeypatch.setattr(not_bought_check, "check_not_bought", real)
    assert worker._not_bought_check(paths)["consecutive_errors"] == 0
    assert history_rows(root)[-1]["pass"] == "cohort_live_alarms"  # counting never pages: no marker row


def test_an_unwritable_status_file_never_breaks_the_hook(monkeypatch, tmp_path: Path) -> None:
    root = stalled_runtime(tmp_path)
    monkeypatch.setattr(domain, "utc_now", lambda: NOW)
    (root / "logs" / "not_bought_check_status.json").mkdir()  # a directory where the file should be
    assert worker._not_bought_check(SimpleNamespace(runtime_root=root))["status"] == "ok"
