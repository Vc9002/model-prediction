"""Settlement runs in its own scheduled worker (01:00 and 06:00 ET), not inside the daily forecast."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

from model_prediction.run_supervisor import DEFAULT_WORKER_TIMEOUTS, WORKERS

ROOT = Path(__file__).resolve().parents[1]
# the dashboard package re-exports a function called `status`, which hides the submodule on a plain import
status = import_module("model_prediction.dashboard.status")


def _read(name: str) -> str:
    return (ROOT / "scripts" / name).read_text(encoding="utf-8")


def test_settle_is_a_supervised_worker_with_room_to_wait_for_the_daily_lock() -> None:
    command = WORKERS["settle"]
    # .ps1 on Windows, .sh elsewhere (CI runs on Linux); only the Windows script exists and is scheduled
    assert command[-1].replace("\\", "/").rsplit(".", 1)[0].endswith("scripts/run_settle")
    # 45 minutes waiting for daily.lock behind a running forecast, then the settle itself
    assert DEFAULT_WORKER_TIMEOUTS["settle"] >= 2700 + 1800


def test_the_daily_wrapper_no_longer_settles_or_reports_a_settle_result() -> None:
    daily = _read("run_daily.ps1")
    assert "'settle', '--all-unsettled'" not in daily
    assert "--skip-settlement" in daily  # the unified step still skips its own settlement
    # no leftover settle variable: a fixed "settle: 0" in the summary line would read as a successful settle
    assert "$SettleExit" not in daily and "$V9SettleExit" not in daily


def test_the_settle_wrapper_settles_all_unsettled_under_the_daily_lock() -> None:
    settle = _read("run_settle.ps1")
    assert "'settle', '--all-unsettled'" in settle
    # the same lock file and the same wait as the daily, so a settle and a forecast never overlap
    assert "locks\\daily.lock" in settle and "locks\\daily.lock" in _read("run_daily.ps1")
    assert "--wait-seconds 2700" in settle
    # a failed settle makes the run fail (exit 1), so the supervisor row shows it
    assert "$SettleExit -ne 0" in settle and "exit 1" in settle


def test_the_dashboard_takes_the_settle_result_from_the_settle_log(tmp_path: Path, monkeypatch) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "daily_2026-12-07.log").write_text("Unified daily exit code: 0\n", encoding="utf-8")
    monkeypatch.setattr(status, "DATA", tmp_path)
    assert "settle_ok" not in status._daily_pipeline_status()["steps"]

    settle = logs / "settle_2026-12-07.log"
    # the v9 line must not be read as the settlement result
    settle.write_text("Settlement exit code: 0\nMLB v9 settlement exit code: 1\n", encoding="utf-8")
    assert status._daily_pipeline_status()["steps"]["settle_ok"] is True
    # a later run of the same day that stops at preflight overrides the earlier success
    with settle.open("a", encoding="utf-8") as handle:
        handle.write("PREFLIGHT FAILED (exit 1): config or CLI import is broken\n")
    assert status._daily_pipeline_status()["steps"]["settle_ok"] is False


def test_the_tasks_are_registered_at_one_and_six() -> None:
    for name in ("register_windows_tasks.ps1", "register_settle_task.ps1"):
        text = _read(name)
        assert "@('01:00', '06:00')" in text, name
    assert "run settle }" in _read("register_settle_task.ps1")
    assert "Register-WorkerTask 'ModelPrediction-Settle' 'settle'" in _read("register_windows_tasks.ps1")
