"""The NFL early-line log looks once per UTC day even when the look appends nothing."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from model_prediction.cli import forecast, nfl_early_line_log
from model_prediction.cli.nfl_early_line_log import log_nfl_early_lines

DAY = datetime(2026, 12, 6, 5, 30, tzinfo=UTC)


class Slates:
    """Stands in for the two NFL slate builders the log imports from cli.forecast at call time."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, fail: bool = False, contracts=()):
        self.calls: list[tuple[str, str]] = []
        self.fail = fail
        self.contracts = list(contracts)
        # a real client builds an SSL context (~0.5 s) per slate and the fakes never use it
        monkeypatch.setattr(nfl_early_line_log, "ESPNClient", lambda: object())
        monkeypatch.setattr(forecast, "_forecast_nfl_spread_slate", self._slate("spread"))
        monkeypatch.setattr(forecast, "_forecast_nfl_total_slate", self._slate("total"))

    def _slate(self, market: str):
        def slate(_root, date, _client, **_kwargs):
            self.calls.append((market, date))
            if self.fail:
                raise RuntimeError("ESPN timed out")
            return {"priced_contracts": self.contracts}

        return slate


def test_second_look_the_same_day_builds_no_slate_when_nothing_was_appended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slates = Slates(monkeypatch)
    first = log_nfl_early_lines(tmp_path, now=DAY)
    assert first["status"] == "ok" and first["appended"] == 0 and len(slates.calls) == 14
    slates.calls.clear()
    later = log_nfl_early_lines(tmp_path, now=DAY.replace(hour=17))
    assert later["status"] == "skipped" and later["appended"] == 0
    assert slates.calls == []


def test_the_next_utc_day_looks_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    slates = Slates(monkeypatch)
    log_nfl_early_lines(tmp_path, now=DAY)
    slates.calls.clear()
    log_nfl_early_lines(tmp_path, now=DAY.replace(day=7, hour=0, minute=5))
    assert len(slates.calls) == 14


def test_a_failed_slate_leaves_no_mark_so_the_next_run_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slates = Slates(monkeypatch, fail=True)
    assert log_nfl_early_lines(tmp_path, now=DAY)["failures"]
    slates.calls.clear()
    slates.fail = False
    assert log_nfl_early_lines(tmp_path, now=DAY.replace(hour=7))["status"] == "ok"
    assert len(slates.calls) == 14


def test_the_manual_script_path_ignores_the_mark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    slates = Slates(monkeypatch)
    log_nfl_early_lines(tmp_path, now=DAY)
    slates.calls.clear()
    manual = log_nfl_early_lines(tmp_path, now=DAY, dates=["2026-12-09"], once_per_day=False)
    assert manual["status"] == "ok" and len(slates.calls) == 2


def test_a_manual_run_does_not_use_up_the_daily_look(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    slates = Slates(monkeypatch)
    log_nfl_early_lines(tmp_path, now=DAY, dates=["2026-12-09"], once_per_day=False)
    assert not (tmp_path / "logs").exists()
    slates.calls.clear()
    assert log_nfl_early_lines(tmp_path, now=DAY)["status"] == "ok"
    assert len(slates.calls) == 14


def test_a_day_that_appended_rows_still_trips_the_row_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract = {"event_id": "g1", "home_team": "A", "away_team": "B"}
    slates = Slates(monkeypatch, contracts=[contract])
    assert log_nfl_early_lines(tmp_path, now=DAY)["appended"] == 2  # one spread row, one total row
    (tmp_path / "logs" / "auto_buyer_chore_nfl_early_look.json").unlink()
    slates.calls.clear()
    assert log_nfl_early_lines(tmp_path, now=DAY.replace(hour=9))["reason"] == "already_logged_today"
    assert slates.calls == []
