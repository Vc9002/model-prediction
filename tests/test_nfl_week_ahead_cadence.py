"""NFL week-ahead Polymarket capture: far dates twice a day, tomorrow and open-pick dates on every run."""

from __future__ import annotations

import inspect
import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from model_prediction.auto_buyer_chores import chore_done_since, mark_chore_done
from model_prediction.cli import commands
from model_prediction.cli.commands import (
    NFL_WEEK_AHEAD_FAR_CHORE,
    _latest_far_slot_start,
    _open_nfl_pick_dates,
    capture_nfl_polymarket_week_ahead,
)
from model_prediction.domain import EASTERN

START = "2026-12-01"  # Tuesday; the week-ahead covers 12-02 (tomorrow) to 12-08
ALL_DATES = [f"2026-12-0{d}" for d in range(2, 9)]
TOMORROW, FAR = ALL_DATES[0], ALL_DATES[1:]


def et(hour: int, minute: int = 0, day: int = 1) -> datetime:
    return datetime(2026, 12, day, hour, minute, tzinfo=EASTERN).astimezone(UTC)


class FakePoly:
    def __init__(self, fail_dates: frozenset[str] = frozenset()):
        self.fail_dates = fail_dates
        self.calls: list[str] = []

    def slate(self, league: str, game_date: date, timezone_name: str) -> list[dict]:
        self.calls.append(game_date.isoformat())
        if game_date.isoformat() in self.fail_dates:
            raise httpx.ConnectError("boom")
        return [{"id": game_date.isoformat()}]


def run(
    root: Path,
    now: datetime,
    *,
    open_dates=frozenset(),
    poly: FakePoly | None = None,
    cadence=True,
    start: str = START,
):
    poly = poly or FakePoly()
    captured: list[str] = []

    def capture_fn(_client, _events, _root, game_date, **_kwargs):
        captured.append(game_date)
        return {"captured": 1}

    out = capture_nfl_polymarket_week_ahead(
        {},
        start,
        days=7,
        client=poly,
        capture_fn=capture_fn,
        snapshot_root=root,
        far_cadence=cadence,
        now=now,
        open_dates_fn=lambda _config: None if open_dates is None else set(open_dates),
    )
    return out, poly.calls, captured


@pytest.mark.parametrize(
    ("now", "expected_start"),
    [
        (et(0, 30, day=2), et(15, day=1)),  # the 00:30 run still belongs to yesterday's 15:00 slot
        (et(6, 59), datetime(2026, 11, 30, 15, tzinfo=EASTERN).astimezone(UTC)),  # the previous day's slot
        (et(7, 0), et(7)),
        (et(14, 59), et(7)),
        (et(15, 0), et(15)),
        (et(21, 0), et(15)),
    ],
)
def test_latest_far_slot_start(now: datetime, expected_start: datetime) -> None:
    assert _latest_far_slot_start(now) == expected_start


def test_first_run_of_a_slot_captures_every_date_and_marks_it(tmp_path: Path) -> None:
    out, slates, captured = run(tmp_path, et(7, 5))
    assert slates == captured == ALL_DATES
    assert out["far_dates_skipped"] == [] and out["status"] == "ok"
    assert chore_done_since(tmp_path, NFL_WEEK_AHEAD_FAR_CHORE, et(7), now=et(7, 10))


def test_later_runs_of_the_slot_capture_only_tomorrow(tmp_path: Path) -> None:
    run(tmp_path, et(7, 5))
    for later in (et(8, 30), et(10), et(14, 30)):
        out, slates, captured = run(tmp_path, later)
        assert slates == captured == [TOMORROW]
        assert out["far_dates_skipped"] == FAR


def test_next_slot_is_due_again_even_after_a_skipped_run(tmp_path: Path) -> None:
    run(tmp_path, et(7, 5))
    _, slates, _ = run(tmp_path, et(17, 30))  # the 16:00 run never happened
    assert slates == ALL_DATES
    _, slates, _ = run(tmp_path, et(0, 30, day=2), start="2026-12-02")  # overnight run: nothing due
    assert slates == ["2026-12-03"]


def test_a_rerun_for_another_day_neither_reads_nor_writes_the_slot_mark(tmp_path: Path) -> None:
    # The mark follows the wall clock; a manual `daily --date <old day>` must capture everything and leave it alone.
    _, slates, _ = run(tmp_path, et(7, 5), start="2026-11-30")
    assert slates == [f"2026-12-0{d}" for d in range(1, 8)]
    assert not chore_done_since(tmp_path, NFL_WEEK_AHEAD_FAR_CHORE, et(7), now=et(7, 10))


def test_a_date_with_an_open_pick_is_captured_on_every_run(tmp_path: Path) -> None:
    run(tmp_path, et(7, 5))
    out, slates, captured = run(tmp_path, et(9), open_dates={ALL_DATES[3]})
    assert slates == captured == [TOMORROW, ALL_DATES[3]]
    assert ALL_DATES[3] not in out["far_dates_skipped"]


def test_an_unreadable_open_pick_lookup_captures_everything(tmp_path: Path) -> None:
    run(tmp_path, et(7, 5))
    _, slates, _ = run(tmp_path, et(9), open_dates=None)
    assert slates == ALL_DATES

    def raising(_config):
        raise RuntimeError("database is locked")

    poly = FakePoly()
    out = capture_nfl_polymarket_week_ahead(
        {},
        START,
        client=poly,
        capture_fn=lambda *a, **k: {"captured": 1},
        snapshot_root=tmp_path,
        far_cadence=True,
        now=et(9),
        open_dates_fn=raising,
    )
    assert poly.calls == ALL_DATES and out["status"] == "ok"


def test_a_failed_date_leaves_no_mark_so_the_next_run_retries(tmp_path: Path) -> None:
    out, _, _ = run(tmp_path, et(7, 5), poly=FakePoly(fail_dates=frozenset({ALL_DATES[2]})))
    assert out["status"] == "partial"
    assert not chore_done_since(tmp_path, NFL_WEEK_AHEAD_FAR_CHORE, et(7), now=et(8))
    _, slates, _ = run(tmp_path, et(8, 30))
    assert slates == ALL_DATES


def test_a_capture_that_gave_up_after_429s_is_not_marked(tmp_path: Path) -> None:
    """capture_slate_snapshots returns normally when it abandons its queue; the next run must retry."""
    poly = FakePoly()
    out = capture_nfl_polymarket_week_ahead(
        {},
        START,
        client=poly,
        capture_fn=lambda *a, **k: {"captured": 3, "source_rate_limited": True},
        snapshot_root=tmp_path,
        far_cadence=True,
        now=et(7, 5),
    )
    assert out["status"] == "ok" and out["rate_limited_dates"] == ALL_DATES
    assert not chore_done_since(tmp_path, NFL_WEEK_AHEAD_FAR_CHORE, et(7), now=et(8))
    _, slates, _ = run(tmp_path, et(8, 30))
    assert slates == ALL_DATES


def test_without_the_cadence_every_date_is_captured_and_nothing_is_marked(tmp_path: Path) -> None:
    run(tmp_path, et(7, 5), cadence=False)
    _, slates, _ = run(tmp_path, et(8, 30), cadence=False)
    assert slates == ALL_DATES
    assert not list(tmp_path.rglob("*.json"))


def test_daily_asks_for_the_cadence() -> None:
    from model_prediction.cli import daily

    assert "far_cadence=True" in inspect.getsource(daily.run_daily)


def _ledger_db(path: Path, rows: list[tuple]) -> Path:
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE ledger_records (ledger_tier TEXT, sport TEXT, status TEXT, event_id TEXT,"
        " event_start_utc TEXT, decision_payload_json TEXT)"
    )
    conn.executemany("INSERT INTO ledger_records VALUES (?, ?, ?, ?, ?, '{}')", rows)
    conn.commit()
    conn.close()
    return path


def test_open_pick_dates_cover_every_tier_and_use_the_eastern_date(tmp_path: Path) -> None:
    db = _ledger_db(
        tmp_path / "ledgers.db",
        [
            ("flat", "nfl", "open", "e1", "2026-12-07T01:20Z"),  # 20:20 ET on 12-06
            ("research", "nfl", "open", "e2", "2026-12-10T18:00:00-0500"),
            ("gated_research", "nfl", "open", None, "2026-12-13T18:00Z"),
            ("main", "nfl", "settled", "e3", "2026-12-20T18:00Z"),  # not open
            ("flat", "nba", "open", "e4", "2026-12-21T18:00Z"),  # other sport
        ],
    )
    assert _open_nfl_pick_dates({}, ledgers_db=db) == {"2026-12-06", "2026-12-10", "2026-12-13"}


def test_open_pick_dates_are_unknown_not_empty_when_unreadable(tmp_path: Path) -> None:
    assert _open_nfl_pick_dates({}, ledgers_db=tmp_path / "missing.db") is None
    db = _ledger_db(tmp_path / "ledgers.db", [("flat", "nfl", "open", "e1", "")])
    assert _open_nfl_pick_dates({}, ledgers_db=db) is None  # a start that cannot be placed on a date


def test_open_pick_dates_default_to_unknown_outside_sqlite_authority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MODEL_PREDICTION_LEDGER_AUTHORITY", raising=False)
    assert _open_nfl_pick_dates({}) is None
    assert commands.NFL_WEEK_AHEAD_FAR_SLOTS_ET  # named constant, not buried in the loop


def test_chore_done_since_is_a_clock_boundary_test(tmp_path: Path) -> None:
    noon = datetime(2026, 12, 1, 12, tzinfo=UTC)
    assert not chore_done_since(tmp_path, "x", noon - timedelta(hours=1), now=noon)  # no mark
    mark_chore_done(tmp_path, "x", now=noon)
    assert chore_done_since(tmp_path, "x", noon, now=noon)
    assert chore_done_since(tmp_path, "x", noon - timedelta(hours=1), now=noon + timedelta(hours=1))
    assert not chore_done_since(tmp_path, "x", noon + timedelta(seconds=1), now=noon + timedelta(hours=1))
    assert not chore_done_since(tmp_path, "x", noon - timedelta(hours=1), now=noon - timedelta(minutes=1))
    (tmp_path / "logs" / "auto_buyer_chore_x.json").write_text("not json", encoding="utf-8")
    assert not chore_done_since(tmp_path, "x", noon - timedelta(hours=1), now=noon)
