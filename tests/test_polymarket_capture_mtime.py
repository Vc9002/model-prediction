"""A snapshot file's mtime means "when a capture last completed", although rows are appended as they arrive.

The auto-buyer's ``_capture_missing_active_snapshot_slates`` decides whether to re-capture a slate from
that mtime, so it is asked here directly, mid-capture and afterwards.
"""

import json
import os
import threading
import time
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from model_prediction.data_sources import polymarket_us
from model_prediction.data_sources.polymarket_us import (
    INCOMPLETE_CAPTURE_MTIME_NS,
    PolymarketSnapshotStore,
    capture_slate_snapshots,
    refresh_contract_snapshots,
)
from model_prediction.domain import iso_utc, utc_now
from model_prediction.portfolio.auto_executor import (
    AutoExecutionConfig,
    _capture_missing_active_snapshot_slates,
)

_MODEL = "mtime-test-model"
_TEN_MINUTES_NS = 600 * 1_000_000_000


@pytest.fixture(autouse=True)
def _unpaced_capture(monkeypatch) -> None:
    monkeypatch.setattr(polymarket_us, "CAPTURE_MIN_REQUEST_INTERVAL_SECONDS", 0.0)


class _Slate:
    """One NBA game (two hours out by default), with the archive path a capture of it writes."""

    def __init__(self, root: Path, hours_out: float = 2) -> None:
        self.root = root
        self.start = utc_now() + timedelta(hours=hours_out)
        self.day = self.start.astimezone(ZoneInfo("America/New_York")).date().isoformat()
        self.store = PolymarketSnapshotStore.for_sport_date(root, "nba", self.day)

    def events(self, *slugs: str) -> dict:
        markets = [{"market_slug": slug, "market_type": "moneyline"} for slug in slugs]
        return {"NBA": [{"event_id": "1", "event_start_utc": iso_utc(self.start), "markets": markets}]}

    def row(self, slug: str) -> dict:
        return {
            "market_slug": slug,
            "event_start_utc": iso_utc(self.start),
            "observed_at_utc": iso_utc(utc_now()),
            "long": {"ask": 0.55},
            "short": {"ask": 0.47},
        }

    def capture(self, fetch, *slugs: str) -> dict:
        class Client:
            def snapshot(self, slug: str) -> dict:
                return fetch(slug)

        return capture_slate_snapshots(Client(), self.events(*slugs), self.root, self.day, max_workers=1)

    def existing_completed_file(self) -> int:
        """A file whose last completed capture was ten minutes ago; returns its mtime."""
        self.store.append(self.row("earlier"))
        completed = time.time_ns() - _TEN_MINUTES_NS
        os.utime(self.store.path, ns=(completed, completed))
        return self.store.path.stat().st_mtime_ns

    def settle(self) -> None:
        """Wait out a write in flight: between it and the restore the mtime reads as just written."""
        with polymarket_us._snapshot_writer_lock(self.store.path):
            pass

    def mtime(self) -> int:
        self.settle()
        return self.store.path.stat().st_mtime_ns

    def slugs(self) -> list[str]:
        if not self.store.path.exists():
            return []
        lines = self.store.path.read_text("utf-8").split("\n")
        return [json.loads(line)["market_slug"] for line in lines[:-1]]  # whole lines only

    def buyer_would_recapture(self, **config) -> bool:
        requested: list[bool] = []

        class Client:
            def sport_slate(self, sport, game_date, timezone_name="America/New_York"):
                return type("Result", (), {"events": {}, "errors": {}})()

        pick = {
            "model_id": _MODEL,
            "status": "open",
            "league": "NBA",
            "market_type": "moneyline",
            "event_start_utc": iso_utc(self.start),
        }
        _capture_missing_active_snapshot_slates(
            [pick],
            config=AutoExecutionConfig(
                execute_live=True,
                whitelisted_models=(_MODEL,),
                blacklisted_models=(),
                disabled_sport_markets=frozenset(),
                **config,
            ),
            now=utc_now(),
            data_root=self.root,
            client=Client(),
            capture_fn=lambda *args, **kwargs: requested.append(True) or {"status": "ok"},
        )
        return bool(requested)


@pytest.mark.parametrize("existing", [True, False], ids=["existing-file", "new-file"])
def test_buyer_sees_an_unfinished_or_failed_capture_as_if_nothing_was_written(tmp_path, existing) -> None:
    slate = _Slate(tmp_path)
    completed = slate.existing_completed_file() if existing else INCOMPLETE_CAPTURE_MTIME_NS
    # The non-executing pass allows quotes as old as the model age limit, hours not minutes.
    limits = [{}, {"max_quote_age_seconds": 12 * 3600}] if not existing else [{}]
    mid_capture: list[tuple[int, bool]] = []

    def fetch(slug: str) -> dict:
        if slug == "m2":
            deadline = time.monotonic() + 5
            while "m1" not in slate.slugs() and time.monotonic() < deadline:
                time.sleep(0.01)
            slate.settle()  # m2 is the last request, so no further write follows
            mid_capture.extend((slate.mtime(), slate.buyer_would_recapture(**limit)) for limit in limits)
            raise RuntimeError("worker died")
        return slate.row(slug)

    with pytest.raises(RuntimeError, match="worker died"):
        slate.capture(fetch, "m0", "m1", "m2")

    assert {"m0", "m1"} <= set(slate.slugs())  # the rows are saved ...
    assert slate.mtime() == completed  # ... and the file does not claim a completed capture
    assert mid_capture == [(completed, True)] * len(limits)
    assert all(slate.buyer_would_recapture(**limit) for limit in limits)


def test_buyer_recaptures_an_unfinished_new_file_for_a_game_more_than_twelve_hours_out(tmp_path) -> None:
    slate = _Slate(tmp_path, hours_out=14)
    slate.store.append(slate.row("partial"))
    os.utime(slate.store.path, ns=(INCOMPLETE_CAPTURE_MTIME_NS, INCOMPLETE_CAPTURE_MTIME_NS))

    assert slate.buyer_would_recapture(max_event_lookahead_hours=24)


@pytest.mark.parametrize("existing", [True, False], ids=["existing-file", "new-file"])
def test_completed_capture_advances_the_mtime_even_when_some_contracts_failed(tmp_path, existing) -> None:
    slate = _Slate(tmp_path)
    if existing:
        slate.existing_completed_file()
    started = time.time_ns()

    def fetch(slug: str) -> dict:
        if slug == "m1":
            raise ValueError("no book")
        return slate.row(slug)

    result = slate.capture(fetch, "m0", "m1")

    assert result["status"] == "partial" and result["captured"] == 1
    assert slate.mtime() >= started - 1_000_000_000  # file clocks may trail time_ns slightly
    assert not slate.buyer_would_recapture()


def test_capture_that_wrote_nothing_leaves_the_file_alone(tmp_path) -> None:
    slate = _Slate(tmp_path)
    completed = slate.existing_completed_file()

    def fetch(slug: str) -> dict:
        raise ValueError("no book")

    assert slate.capture(fetch, "m0")["captured"] == 0
    assert slate.mtime() == completed


@pytest.mark.parametrize("existing", [True, False], ids=["existing-file", "new-file"])
def test_unfinished_capture_never_rewinds_another_captures_completion(tmp_path, existing) -> None:
    slate = _Slate(tmp_path)
    if existing:
        slate.existing_completed_file()
    other_completed: list[int] = []

    def fetch(slug: str) -> dict:
        if slug == "m1":
            # A second capture of the same slate starts and completes while this one is running,
            # after this one's first write.
            deadline = time.monotonic() + 5
            while "m0" not in slate.slugs() and time.monotonic() < deadline:
                time.sleep(0.01)
            slate.capture(slate.row, "other")
            other_completed.append(slate.mtime())
        if slug == "m2":
            raise RuntimeError("worker died")
        return slate.row(slug)

    with pytest.raises(RuntimeError, match="worker died"):
        slate.capture(fetch, "m0", "m1", "m2")

    assert {"m0", "m1", "other"} <= set(slate.slugs())
    assert other_completed[0] != INCOMPLETE_CAPTURE_MTIME_NS
    assert slate.mtime() == other_completed[0]


def test_single_row_writes_still_advance_the_mtime(tmp_path) -> None:
    slate = _Slate(tmp_path)
    completed = slate.existing_completed_file()

    class Client:
        def snapshot(self, slug: str) -> dict:
            return slate.row(slug)

    contract = {"sport": "nba", "market_slug": "earlier", "game_date": slate.day}
    assert refresh_contract_snapshots(Client(), [contract], tmp_path, slate.day)["refreshed"] == 1
    assert slate.mtime() > completed


def test_writer_lock_makes_a_second_thread_wait(tmp_path) -> None:
    slate = _Slate(tmp_path)
    slate.existing_completed_file()
    writer = threading.Thread(target=slate.store.append, args=(slate.row("later"),))

    with polymarket_us._snapshot_writer_lock(slate.store.path) as locked:
        assert locked
        writer.start()
        writer.join(timeout=0.3)
        assert writer.is_alive()
        assert slate.slugs() == ["earlier"]
    writer.join(timeout=5)

    assert slate.slugs() == ["earlier", "later"]


def test_row_is_saved_without_rewinding_when_the_lock_cannot_be_had(tmp_path, monkeypatch) -> None:
    slate = _Slate(tmp_path)
    completed = slate.existing_completed_file()
    monkeypatch.setattr(polymarket_us, "_SNAPSHOT_LOCK_WAIT_SECONDS", 0.05)

    with polymarket_us._snapshot_writer_lock(slate.store.path):
        slate.store.append(slate.row("later"), capture_in_progress=True)

    assert slate.slugs() == ["earlier", "later"]
    assert slate.mtime() > completed


def test_refused_mtime_change_does_not_fail_the_capture(tmp_path, monkeypatch) -> None:
    slate = _Slate(tmp_path)

    def refused(*args, **kwargs) -> None:
        raise PermissionError("utime refused")

    monkeypatch.setattr(polymarket_us.os, "utime", refused)

    assert slate.capture(slate.row, "m0", "m1")["captured"] == 2
    assert slate.slugs() == ["m0", "m1"]


@pytest.mark.parametrize(
    ("incomplete_if_cut", "advances"), [(True, False), (False, True)], ids=["run-bounded", "default"]
)
def test_a_capture_cut_by_its_budget_can_be_left_incomplete(tmp_path, incomplete_if_cut, advances) -> None:
    slate = _Slate(tmp_path)
    completed = slate.existing_completed_file()

    class Client:
        def snapshot(self, slug: str) -> dict:
            if slug == "m2":
                time.sleep(0.6)  # runs past the budget, so m3 is never requested
            return slate.row(slug)

    capture_slate_snapshots(
        Client(),
        slate.events("m1", "m2", "m3"),
        slate.root,
        slate.day,
        max_workers=1,
        max_capture_seconds=0.3,
        incomplete_if_cut=incomplete_if_cut,
    )
    assert "m1" in slate.slugs() and "m3" not in slate.slugs()
    assert (slate.mtime() > completed) is advances
