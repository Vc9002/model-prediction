"""The MLB v9 benchmark steps of run_daily.ps1 are skipped only on a clean "MLB is off season" answer."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts import mlb_v9_step_gate as gate

ROOT = Path(__file__).resolve().parents[1]
OFF = {"models": {"MLB": {"season_active": False, "daily_forecast_enabled": False}}}
ON = {"models": {"MLB": {}}}


def _decide(mode: str, root: Path, config: dict, now: datetime | None = None) -> tuple[bool, str]:
    return gate.decide(mode, root, now=now, load_config=lambda: config)


def test_season_test_is_the_one_the_daily_forecast_uses() -> None:
    assert gate.mlb_in_season(ON) is True
    assert gate.mlb_in_season(OFF) is False
    # production.yaml's off_season_sports list switches the daily forecast off too
    assert gate.mlb_in_season({"prediction_service": {"off_season_sports": ["MLB"]}}) is False


def test_in_season_runs_both_steps_and_leaves_no_mark(tmp_path: Path) -> None:
    for mode in gate.MODES:
        assert _decide(mode, tmp_path, ON)[0] is True
    assert not list(tmp_path.rglob("*.json"))


def test_off_season_forecast_is_skipped_every_time(tmp_path: Path) -> None:
    assert _decide("forecast", tmp_path, OFF)[0] is False
    assert _decide("forecast", tmp_path, OFF)[0] is False


def test_off_season_settle_runs_once_per_eastern_day(tmp_path: Path) -> None:
    # 2026-12-06 03:30Z is 22:30 ET on 12-05; 12-06 06:00Z is 01:00 ET on 12-06 (a new Eastern day).
    late_evening = datetime(2026, 12, 6, 3, 30, tzinfo=UTC)
    same_day_later = datetime(2026, 12, 6, 4, 30, tzinfo=UTC)
    next_eastern_day = datetime(2026, 12, 6, 6, 0, tzinfo=UTC)
    assert _decide("settle", tmp_path, OFF, late_evening)[0] is True
    assert _decide("settle", tmp_path, OFF, same_day_later)[0] is False
    assert _decide("settle", tmp_path, OFF, next_eastern_day)[0] is True


@pytest.mark.parametrize("mode", gate.MODES)
def test_unreadable_season_runs_the_step_and_writes_no_mark(tmp_path: Path, mode: str) -> None:
    def broken() -> dict:
        raise OSError("config/model.yaml is mid-edit")

    run, reason = gate.decide(mode, tmp_path, load_config=broken)
    assert run is True and "unreadable" in reason
    assert not list(tmp_path.rglob("*.json"))


def test_main_exit_codes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setenv(
        "MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path)
    )  # operational entry: fail closed without it
    monkeypatch.setattr(gate, "decide", lambda mode, root, **kw: (False, "off"))
    assert gate.main(["forecast"]) == gate.SKIP_EXIT_CODE == 20
    monkeypatch.setattr(gate, "decide", lambda mode, root, **kw: (True, "on"))
    assert gate.main(["settle"]) == 0

    def boom(*_args, **_kwargs):
        raise RuntimeError("anything")

    monkeypatch.setattr(gate, "decide", boom)
    assert gate.main(["settle"]) == 0  # a broken gate runs the step
    assert gate.main(["bogus"]) == 0 and gate.main([]) == 0
    assert "[v9-gate]" in capsys.readouterr().out


def test_run_daily_runs_the_v9_forecast_only_behind_the_gate() -> None:
    script = (ROOT / "scripts" / "run_daily.ps1").read_text(encoding="utf-8")
    assert f"-eq {gate.SKIP_EXIT_CODE}" in script  # the skip code the gate returns
    gated = script.index("Test-V9StepSkipped 'forecast'")
    ran = script.index("@('scripts/forecast_mlb_v9_benchmark.py')", gated)
    between = script[gated:ran]
    assert "= 0" in between and "} else {" in between  # a skip is exit 0, never a failure
    # the ungated call must not exist anywhere outside an else branch
    assert script.count("scripts/forecast_mlb_v9_benchmark.py") == 1
    # settlement (and its v9 settle) moved to run_settle.ps1: the daily must not call either again
    assert "--settle" not in script and "--all-unsettled" not in script


def test_run_settle_runs_the_v9_settle_only_behind_the_gate() -> None:
    script = (ROOT / "scripts" / "run_settle.ps1").read_text(encoding="utf-8")
    gated = script.index("scripts/mlb_v9_step_gate.py', 'settle'")
    skip = script.index(f"$GateExit -eq {gate.SKIP_EXIT_CODE}", gated)
    ran = script.index("'--settle')", skip)
    between = script[skip:ran]
    assert "= 0" in between and "} else {" in between  # a skip is exit 0, never a failure
    assert script.count("forecast_mlb_v9_benchmark.py") == 1
