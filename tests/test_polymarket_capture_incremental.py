"""``capture_slate_snapshots`` saves quotes as they arrive.

It used to append only after every fetch had finished, so a killed or failed run lost all of them.
"""

import json
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest

from model_prediction.data_sources import polymarket_us
from model_prediction.data_sources.polymarket_us import PolymarketSnapshotStore, capture_slate_snapshots

_NOW = datetime(2026, 10, 22, 10, tzinfo=UTC)
_DAY = "2026-10-22"
_START = (_NOW + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture(autouse=True)
def _unpaced_capture(monkeypatch) -> None:
    monkeypatch.setattr(polymarket_us, "CAPTURE_MIN_REQUEST_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(polymarket_us, "EVENT_DETAIL_MIN_REQUEST_INTERVAL_SECONDS", 0.0)


def _market(slug: str) -> dict:
    return {
        "market_id": slug,
        "market_slug": slug,
        "market_type": "moneyline",
        "line": None,
        "sides": [{"description": "Hawks", "is_long": True}, {"description": "Magic", "is_long": False}],
    }


def _event(event_slug: str, slugs: list[str]) -> dict:
    return {
        "event_id": f"id-{event_slug}",
        "event_slug": event_slug,
        "event_start_utc": _START,
        "markets": [_market(slug) for slug in slugs],
    }


def _book_row(slug: str) -> dict:
    return {
        "market_slug": slug,
        "event_start_utc": _START,
        "observed_at_utc": "2026-10-22T10:00:00Z",
        "reconstruction_status_source": "live_gateway_market_and_book_response",
        "long": {"ask": 0.55},
        "short": {"ask": 0.47},
    }


def _detail(slug: str) -> polymarket_us.EventDetail:
    market = {
        "slug": slug,
        "status": "MARKET_STATUS_OPEN",
        "active": True,
        "closed": False,
        "bestBidQuote": {"value": "0.50"},
        "bestAskQuote": {"value": "0.54"},
    }
    return polymarket_us.EventDetail(event={"markets": [market]}, cache_age_seconds=1.0)


def _saved(tmp_path) -> list[str]:
    path = PolymarketSnapshotStore.for_sport_date(tmp_path, "nba", _DAY).path
    if not path.exists():
        return []
    slugs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            slugs.append(json.loads(line)["market_slug"])
        except json.JSONDecodeError:  # a line still being written by the capture under test
            continue
    return slugs


def _wait_until(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


def _capture(client, events: list[dict], tmp_path, **kwargs) -> dict:
    return capture_slate_snapshots(client, {"NBA": events}, tmp_path, _DAY, now=_NOW, **kwargs)


def test_failed_book_pass_keeps_rows_already_fetched_and_cancels_the_queue(tmp_path) -> None:
    slugs = [f"m{index}" for index in range(30)]
    calls: list[str] = []

    class Client:
        def snapshot_from_slate(self, event: dict, market: dict) -> dict:
            slug = market["market_slug"]
            calls.append(slug)
            if slug == "m2":
                raise RuntimeError("worker died")  # not one of the errors the capture absorbs
            if len(calls) > 3:
                time.sleep(0.05)
            return _book_row(slug)

    with pytest.raises(RuntimeError, match="worker died"):
        _capture(Client(), [_event("ev", slugs)], tmp_path, max_workers=1)

    # No order between markets: requests already finished when drained come out in any order.
    assert {"m0", "m1"} <= set(_saved(tmp_path))
    assert len(calls) < len(slugs)
    # Whatever was fetched is on disk; only the request that raised has no row.
    assert sorted(_saved(tmp_path)) == sorted(slug for slug in calls if slug != "m2")


def test_request_still_running_when_another_raises_is_saved(tmp_path) -> None:
    raised = threading.Event()

    class Client:
        def snapshot_from_slate(self, event: dict, market: dict) -> dict:
            if market["market_slug"] == "bad":
                raised.set()
                raise RuntimeError("worker died")
            assert raised.wait(timeout=5)
            time.sleep(0.05)
            return _book_row(market["market_slug"])

    with pytest.raises(RuntimeError, match="worker died"):
        _capture(Client(), [_event("ev", ["slow", "bad"])], tmp_path, max_workers=2)

    assert _saved(tmp_path) == ["slow"]


def test_one_slow_request_does_not_hold_back_later_rows(tmp_path) -> None:
    later_row_saved_while_slow_request_ran: list[bool] = []

    class Client:
        def snapshot_from_slate(self, event: dict, market: dict) -> dict:
            slug = market["market_slug"]
            if slug == "slow":
                later_row_saved_while_slow_request_ran.append(_wait_until(lambda: "fast" in _saved(tmp_path)))
                raise ValueError("slow failed")
            if slug == "broken":
                raise ValueError("broken failed")
            return _book_row(slug)

    result = _capture(Client(), [_event("ev", ["slow", "fast", "broken"])], tmp_path, max_workers=2)

    assert later_row_saved_while_slow_request_ran == [True]
    assert result["captured"] == 1
    # Reported in queue order, not in the order the requests happened to finish.
    assert [detail["market_slug"] for detail in result["failure_details"]] == ["slow", "broken"]


def test_event_detail_rows_are_on_disk_before_the_next_request(tmp_path) -> None:
    seen_at_detail_request: dict[str, list[str]] = {}
    seen_at_first_book_request: list[list[str]] = []

    class Client:
        def event_detail(self, slug: str):
            seen_at_detail_request[slug] = _saved(tmp_path)
            return _detail(f"{slug}-ml")

        def snapshot_from_slate(self, event: dict, market: dict) -> dict:
            if not seen_at_first_book_request:
                seen_at_first_book_request.append(_saved(tmp_path))
            return _book_row(market["market_slug"])

    events = [_event("ev-a", ["ev-a-ml"]), _event("ev-b", ["ev-b-ml"])]
    result = _capture(Client(), events, tmp_path, max_workers=1)

    assert seen_at_detail_request == {"ev-a": [], "ev-b": ["ev-a-ml"]}
    assert seen_at_first_book_request == [["ev-a-ml", "ev-b-ml"]]
    assert result["captured"] == 4
    assert result["event_detail_captured"] == 2
    saved = _saved(tmp_path)
    assert saved[:2] == ["ev-a-ml", "ev-b-ml"]  # every detail row precedes every /book row
    assert sorted(saved[2:]) == ["ev-a-ml", "ev-b-ml"]


def test_failure_during_event_detail_pass_keeps_earlier_rows(tmp_path) -> None:
    class Client:
        def event_detail(self, slug: str):
            if slug == "ev-b":
                raise RuntimeError("run killed")
            return _detail(f"{slug}-ml")

    with pytest.raises(RuntimeError, match="run killed"):
        _capture(Client(), [_event("ev-a", ["ev-a-ml"]), _event("ev-b", ["ev-b-ml"])], tmp_path)

    assert _saved(tmp_path) == ["ev-a-ml"]


def test_append_after_a_torn_last_line_does_not_swallow_the_new_row(tmp_path) -> None:
    store = PolymarketSnapshotStore(tmp_path / "polymarket_snapshots.jsonl")
    store.append(_book_row("before"))
    with store.path.open("a", encoding="utf-8") as handle:
        handle.write('{"market_slug":"torn","long":{"as')  # killed mid-write

    assert store.latest("before") is not None  # the torn last line is tolerated as it stands
    store.append(_book_row("after"))

    assert store.latest("after") is not None
    assert store.closing_snapshot("after", _START) is not None
    lines = store.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert [json.loads(line)["market_slug"] for line in (lines[0], lines[2])] == ["before", "after"]


def test_append_writes_no_blank_lines_to_new_empty_or_clean_files(tmp_path) -> None:
    store = PolymarketSnapshotStore(tmp_path / "polymarket_snapshots.jsonl")
    store.path.write_bytes(b"")
    store.append(_book_row("a"))
    store.append(_book_row("b"))

    assert [json.loads(line)["market_slug"] for line in store.path.read_text("utf-8").splitlines()] == [
        "a",
        "b",
    ]
