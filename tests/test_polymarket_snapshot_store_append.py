"""PolymarketSnapshotStore.append opens the file once and keeps its on-disk format."""

import json
import os

from model_prediction.data_sources.polymarket_us import INCOMPLETE_CAPTURE_MTIME_NS, PolymarketSnapshotStore


def _row(n: int) -> dict:
    return {"market_slug": f"slug-{n}", "observed_at_utc": f"2026-12-12T10:00:0{n}Z", "n": n}


def _raw(path) -> bytes:
    return path.read_bytes()


def test_append_writes_one_compact_sorted_line_per_row_with_platform_newlines(tmp_path) -> None:
    store = PolymarketSnapshotStore(tmp_path / "s.jsonl")
    store.append(_row(1))
    store.append(_row(2))
    expected = "".join(
        json.dumps(_row(n), sort_keys=True, separators=(",", ":")) + os.linesep for n in (1, 2)
    ).encode()
    assert _raw(store.path) == expected


def test_append_many_matches_repeated_append_byte_for_byte(tmp_path) -> None:
    one = PolymarketSnapshotStore(tmp_path / "one.jsonl")
    many = PolymarketSnapshotStore(tmp_path / "many.jsonl")
    rows = [_row(n) for n in range(4)]
    for row in rows:
        one.append(row)
    many.append_many(rows)
    assert _raw(many.path) == _raw(one.path)
    assert [json.loads(line)["n"] for line in many.path.read_text(encoding="utf-8").splitlines()] == [
        0,
        1,
        2,
        3,
    ]


def test_append_many_of_nothing_creates_no_file(tmp_path) -> None:
    store = PolymarketSnapshotStore(tmp_path / "none" / "s.jsonl")
    store.append_many([])
    assert not store.path.parent.exists()


def test_row_after_a_partial_last_line_starts_on_a_new_line(tmp_path) -> None:
    store = PolymarketSnapshotStore(tmp_path / "s.jsonl")
    store.append(_row(1))
    with store.path.open("ab") as handle:  # a run killed mid-write
        handle.write(b'{"market_slug":"slug-tr')
    store.append(_row(2))
    lines = store.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0])["n"] == 1
    assert json.loads(lines[2])["n"] == 2
    assert store.latest("slug-2") is not None


def test_a_file_ending_in_a_newline_gets_no_blank_line(tmp_path) -> None:
    store = PolymarketSnapshotStore(tmp_path / "s.jsonl")
    store.append(_row(1))
    store.append_many([_row(2), _row(3)])
    assert len(store.path.read_text(encoding="utf-8").splitlines()) == 3


def test_capture_in_progress_keeps_the_mtime_for_a_batch(tmp_path) -> None:
    store = PolymarketSnapshotStore(tmp_path / "s.jsonl")
    store.append_many([_row(1), _row(2)], capture_in_progress=True)
    assert store.path.stat().st_mtime_ns == INCOMPLETE_CAPTURE_MTIME_NS
    store.mark_captured()
    assert store.path.stat().st_mtime_ns > INCOMPLETE_CAPTURE_MTIME_NS


def test_a_new_store_repairs_a_fragment_left_by_another_process(tmp_path) -> None:
    path = tmp_path / "s.jsonl"
    PolymarketSnapshotStore(path).append(_row(1))
    with path.open("ab") as handle:
        handle.write(b'{"market_slug":"slug-tr')
    PolymarketSnapshotStore(path).append(_row(2))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["n"] for line in (lines[0], lines[2])] == [1, 2]


def test_the_tail_is_read_once_per_store_while_the_file_is_untouched(tmp_path, monkeypatch) -> None:
    from model_prediction.data_sources import polymarket_us

    reads: list[object] = []
    real = polymarket_us._ends_mid_line
    monkeypatch.setattr(polymarket_us, "_ends_mid_line", lambda path: reads.append(path) or real(path))
    store = PolymarketSnapshotStore(tmp_path / "s.jsonl")
    for n in range(4):
        store.append(_row(n))
    assert reads == []  # a new file is empty: nothing to read, and later appends know their own size
    with store.path.open("ab") as handle:
        handle.write(b"x")
    store.append(_row(9))
    assert len(reads) == 1


def test_finished_requests_are_saved_together_and_never_wait_for_a_running_one() -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from model_prediction.data_sources.polymarket_us import _persist_as_completed

    release_slow = threading.Event()
    batches: list[list[str]] = []

    def work(slug: str):
        if slug == "slow":
            assert release_slow.wait(timeout=5)
        return ("NBA", "nba", slug, {"market_slug": slug}, None)

    def persist(batch) -> None:
        batches.append([result[2] for result in batch])
        if sum(len(saved) for saved in batches) == 2:
            release_slow.set()  # both fast rows are saved while "slow" still runs

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(work, slug) for slug in ("slow", "a", "b")]
        results = _persist_as_completed(futures, persist)

    assert [result[2] for result in results] == ["slow", "a", "b"]  # submission order
    assert sorted(slug for saved in batches for slug in saved) == ["a", "b", "slow"]
    assert batches[-1] == ["slow"]
    assert all("slow" not in saved for saved in batches[:-1])


def test_a_failing_write_for_one_sport_still_saves_the_other_rows_of_the_batch(tmp_path, monkeypatch) -> None:
    import pytest

    from model_prediction.data_sources import polymarket_us
    from model_prediction.data_sources.polymarket_us import capture_slate_snapshots

    real = PolymarketSnapshotStore.append_many

    def flaky(self, snapshots, **kwargs):
        if "nba" in str(self.path):
            raise OSError("disk full")
        return real(self, snapshots, **kwargs)

    monkeypatch.setattr(PolymarketSnapshotStore, "append_many", flaky)
    monkeypatch.setattr(polymarket_us, "CAPTURE_MIN_REQUEST_INTERVAL_SECONDS", 0.0)

    import time

    real_wait = polymarket_us.wait

    def late_wait(pending, **kwargs):
        time.sleep(0.3)  # let both requests finish, so one wait returns both rows as one batch
        return real_wait(pending, **kwargs)

    monkeypatch.setattr(polymarket_us, "wait", late_wait)

    from datetime import UTC, datetime, timedelta

    now = datetime(2026, 10, 22, 10, tzinfo=UTC)
    start = (now + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def event(slug: str) -> dict:
        market = {
            "market_id": slug,
            "market_slug": slug,
            "market_type": "moneyline",
            "line": None,
            "sides": [{"description": "A", "is_long": True}, {"description": "B", "is_long": False}],
        }
        return {"event_id": slug, "event_slug": slug, "event_start_utc": start, "markets": [market]}

    class Client:
        def snapshot_from_slate(self, event: dict, market: dict) -> dict:
            slug = market["market_slug"]
            return {
                "market_slug": slug,
                "event_start_utc": start,
                "observed_at_utc": "2026-10-22T10:00:00Z",
                "reconstruction_status_source": "live_gateway_market_and_book_response",
                "long": {"ask": 0.55},
                "short": {"ask": 0.47},
            }

    with pytest.raises(OSError, match="disk full"):
        capture_slate_snapshots(
            Client(),
            {"NBA": [event("nba-1")], "NCAAB": [event("cbb-1")]},
            tmp_path,
            "2026-10-22",
            now=now,
            max_workers=2,
        )
    # NBA's writes fail (append delegates to append_many), but the NCAAB row of the same batch is saved.
    saved = PolymarketSnapshotStore.for_sport_date(tmp_path, "ncaab", "2026-10-22").path
    assert saved.exists()
    assert "cbb-1" in saved.read_text(encoding="utf-8")
