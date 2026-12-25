"""The batting-order capture that runs beside the 2027 MLB test. No request leaves the machine."""

from __future__ import annotations

import importlib.util
import runpy
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from model_prediction.data_sources import mlb_lineups

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "scripts" / "mlb_research" / "pa_runs_forward" / "batting_orders" / "capture_orders.py"
# 9 p.m. on April 1 in New York, already April 2 by the UTC date the script would take by itself.
NIGHT = datetime(2027, 4, 2, 1, 0, tzinfo=UTC)


@pytest.fixture
def orders(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MODEL_PREDICTION_RUNTIME_ROOT", raising=False)
    spec = importlib.util.spec_from_file_location("forward_capture_orders", WRAPPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runs_the_existing_script_with_the_eastern_date_and_its_own_archive(
    orders, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    asked = []

    def capture_and_store(game_date: str, *, archive: str) -> dict:
        asked.append((game_date, Path(archive)))
        return {"rows_written": 0}

    def run(command: list[str], **kwargs) -> SimpleNamespace:
        assert command[0] == sys.executable
        assert Path(command[1]) == REPO / "scripts" / "capture_mlb_lineups.py"
        monkeypatch.setattr(sys, "argv", command[1:])
        monkeypatch.setattr(sys, "path", list(sys.path))
        with pytest.raises(SystemExit) as stop:
            runpy.run_path(command[1], run_name="__main__")
        return SimpleNamespace(returncode=stop.value.code)

    monkeypatch.setattr(mlb_lineups, "capture_and_store", capture_and_store)
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path))

    assert orders.main([], now=NIGHT, run=run) == 0

    wanted = tmp_path.resolve() / "research" / "mlb_batting_orders" / "lineups.jsonl"
    assert asked == [("2027-04-01", wanted)]


def test_never_the_shared_archive_and_never_without_a_place(orders, tmp_path: Path, capsys) -> None:
    def run(command: list[str], **kwargs):
        raise AssertionError("the capture was started")

    shared = mlb_lineups.DEFAULT_LINEUP_ARCHIVE
    for archive in (shared, str(tmp_path / shared), str(tmp_path / shared.upper())):
        assert orders.main(["--archive", archive], now=NIGHT, run=run) == 1
    assert orders.main([], now=NIGHT, run=run) == 1
    assert capsys.readouterr().err.count("refused") == 4


def test_a_failed_capture_is_the_exit_code(orders, tmp_path: Path) -> None:
    failed = lambda command, **kwargs: SimpleNamespace(returncode=1)
    assert orders.main(["--archive", str(tmp_path / "dry.jsonl")], now=NIGHT, run=failed) == 1
