"""The raw-substring prefilter must not change what latest()/closing_snapshot() return."""

import json

import pytest

from model_prediction.data_sources.polymarket_us import PolymarketSnapshotStore


def _write(path, rows, junk=()):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
        for line in junk:
            handle.write(line + "\n")


def _reference_latest(path, slug):
    latest = None
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if item.get("market_slug") != slug:
            continue
        if latest is None or str(item.get("observed_at_utc") or "") >= str(
            latest.get("observed_at_utc") or ""
        ):
            latest = item
    return latest


def test_prefilter_matches_full_scan_including_escaped_and_similar_slugs(tmp_path):
    slugs = ["nba-a-b", "nba-a-b-spread", 'odd"slug', "café-slug", r"back\slash"]
    rows = [
        {"market_slug": s, "observed_at_utc": f"2026-11-0{i + 1}T00:00:00Z", "n": i}
        for i, s in enumerate(slugs * 2)
    ]
    path = tmp_path / "snaps.jsonl"
    _write(path, rows, junk=["not json nba-a-b", "{bad nba-a-b"])
    store = PolymarketSnapshotStore(path)
    for slug in [*slugs, "missing", ""]:
        assert store.latest(slug) == _reference_latest(path, slug)
    closing = store.closing_snapshot("nba-a-b", "2026-11-03T12:00:00Z")
    assert closing is not None and closing["market_slug"] == "nba-a-b"
    assert closing["observed_at_utc"] <= "2026-11-03T12:00:00Z"
    assert store.closing_snapshot('odd"slug', "2099-01-01T00:00:00Z")["market_slug"] == 'odd"slug'


_START = "2026-11-03T12:00:00Z"


def _index_rows():
    slugs = ["nba-a-b", "nba-a-b-spread", 'odd"slug', "café-slug", r"back\slash"]
    return [
        {
            "market_slug": s,
            "observed_at_utc": f"2026-11-0{1 + i // 5}T0{i % 5}:00:00Z",
            "n": i,
            "note": "nba-a-b",
        }
        for i, s in enumerate(slugs * 3)
    ]


@pytest.mark.parametrize(
    "extra",
    [
        b"",
        b"not json nba-a-b\n{bad\n\n",
        b'{"market_slug":"nba-a-b","observed_at_utc":"2026-11-03T05:00:00Z"}',
    ],
    ids=["clean", "junk", "no-final-newline"],
)
@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_indexed_closing_snapshot_equals_the_scan(tmp_path, extra, newline):
    path = tmp_path / "snaps.jsonl"
    _write(path, _index_rows())
    path.write_bytes((path.read_bytes().replace(b"\r\n", b"\n") + extra).replace(b"\n", newline))
    store = PolymarketSnapshotStore(path)
    for slug in ["nba-a-b", "nba-a-b-spread", 'odd"slug', "café-slug", r"back\slash", "missing", ""]:
        for start in (_START, "2026-11-01T00:30:00Z", "2099-01-01T00:00:00Z"):
            assert store.closing_snapshot(slug, start, use_index=True) == store.closing_snapshot(slug, start)
    assert store._slug_index is not None


def test_index_is_rebuilt_when_the_file_grows(tmp_path):
    path = tmp_path / "snaps.jsonl"
    _write(path, [{"market_slug": "s", "observed_at_utc": "2026-11-01T00:00:00Z", "n": 1}])
    store = PolymarketSnapshotStore(path)
    assert store.closing_snapshot("s", _START, use_index=True)["n"] == 1
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"market_slug":"s","observed_at_utc":"2026-11-02T00:00:00Z","n":2}\n')
    assert store.closing_snapshot("s", _START, use_index=True)["n"] == 2


def test_a_file_the_index_cannot_split_like_the_scan_is_scanned(tmp_path):
    # Text mode ends a line at a lone carriage return; a byte pass does not.
    path = tmp_path / "snaps.jsonl"
    path.write_bytes(
        b'{"market_slug":"s","observed_at_utc":"2026-11-01T00:00:00Z","n":1}\r'
        b'{"market_slug":"s","observed_at_utc":"2026-11-02T00:00:00Z","n":2}\n'
    )
    store = PolymarketSnapshotStore(path)
    assert store.closing_snapshot("s", _START, use_index=True)["n"] == 2
    assert store._slug_index is None
