"""The dashboard's memory trims change how the data is held and sent, never what it says."""

from __future__ import annotations

import gzip
import importlib
import json
import os
import pickle
import shutil
import sqlite3
import threading
import time
from datetime import UTC, datetime

import openpyxl
import pytest

from model_prediction.dashboard import common, evidence, picks, routes
from model_prediction.dashboard_cache import DashboardCache

# `model_prediction.dashboard.backtests` is shadowed in the package namespace by the re-exported function.
bt = importlib.import_module("model_prediction.dashboard.backtests")


def _rows(count: int) -> list[dict]:
    return [
        {
            "pick_id": f"p{index}",
            "league": "NBA" if index % 2 else "NCAAB",
            "status": "open",
            "model_version": "nba-anchor-v12",
            "created_at_utc": f"2026-12-12T00:{index % 60:02d}:00Z",
            "rationale": "long free text " * 20 + str(index),
            "line": 1.5 * index,
            "units": None,
            "nested": {"a": [1, "x", None]},
        }
        for index in range(count)
    ]


def test_compact_row_is_equal_keeps_key_order_and_shares_objects():
    pool: dict[str, str] = {}
    raw = [json.loads(json.dumps(row)) for row in _rows(6)]
    compact = [picks._compact_row(json.loads(json.dumps(row)), pool) for row in _rows(6)]
    assert compact == raw
    assert [list(row) for row in compact] == [list(row) for row in raw]
    assert json.dumps(compact) == json.dumps(raw)
    # keys and short categorical values are one object across rows ...
    assert compact[0]["league"] is compact[2]["league"]
    assert next(iter(compact[0])) is next(iter(compact[3]))
    # ... free text longer than the cap and non-strings are left as they were
    assert len(compact[0]["rationale"]) > picks._COMPACT_MAX_STR
    assert compact[1]["nested"] == {"a": [1, "x", None]}
    assert compact[1]["units"] is None


def _cache_with_rows(tmp_path, tier: str, rows: list[dict]) -> DashboardCache:
    dc = DashboardCache(tmp_path / "data", db_path=tmp_path / "cache.db", authority="xlsx")
    conn = sqlite3.connect(str(dc.db_path))
    try:
        dc._init_schema(conn)
        dc._replace_tier(conn, tier, rows, "k")
        conn.commit()
    finally:
        conn.close()
    return dc


def test_interrupted_snapshot_save_leaves_the_previous_file_loadable(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "_SNAPSHOT_FILE", tmp_path / "snap.pkl")
    monkeypatch.setattr(common, "_CACHE", {"a": (1.0, {"n": 1}), "b": (2.0, [2])})
    common._cache_snapshot_save(["a", "b"])
    good = (tmp_path / "snap.pkl").read_bytes()

    # A save that dies with the first entry already written.
    monkeypatch.setattr(common, "_CACHE", {"a": (3.0, {"n": "x" * 200_000}), "b": (4.0, threading.Lock())})
    with pytest.raises(TypeError):
        common._cache_snapshot_save(["a", "b"])
    assert (tmp_path / "snap.pkl").read_bytes() == good
    assert not list(tmp_path.glob("*.tmp"))

    # What a killed process leaves: a cut-off temporary file beside the last complete one.
    (tmp_path / "snap.pkl.123_456.tmp").write_bytes(good[: len(good) // 2])
    monkeypatch.setattr(common, "_CACHE", {})
    assert common._cache_snapshot_load() == 2
    assert common._CACHE["a"][1] == {"n": 1}


def test_tier_replacement_serialises_one_row_at_a_time(tmp_path, monkeypatch):
    dumped: list[int] = []
    at_insert: list[int] = []
    real_dumps = json.dumps

    def counting_dumps(value, *args, **kwargs):
        dumped.append(1)
        return real_dumps(value, *args, **kwargs)

    class Watching:
        def __init__(self, conn):
            self._conn = conn

        def execute(self, *args):
            return self._conn.execute(*args)

        def executemany(self, sql, params):
            at_insert.append(len(dumped))
            return self._conn.executemany(sql, params)

    rows = _rows(20)
    dc = _cache_with_rows(tmp_path, "flat", _rows(3))
    conn = sqlite3.connect(str(dc.db_path))
    try:
        monkeypatch.setattr(json, "dumps", counting_dumps)
        dc._replace_tier(Watching(conn), "flat", rows, "k2")
        monkeypatch.undo()
        conn.commit()
    finally:
        conn.close()
    assert at_insert == [0]  # nothing was serialised ahead of the insert
    assert dc.read_picks("flat") == rows


def test_tier_replacement_that_fails_partway_keeps_the_old_rows(tmp_path):
    old = _rows(3)
    dc = _cache_with_rows(tmp_path, "flat", old)
    conn = sqlite3.connect(str(dc.db_path))
    try:
        with pytest.raises(TypeError):
            dc._replace_tier(conn, "flat", [*_rows(5), {"pick_id": "bad", "value": object()}], "k2")
    finally:
        conn.close()  # as refresh() does: no commit
    assert dc.read_picks("flat") == old


def test_streamed_tier_read_matches_the_cache_read_exactly(tmp_path):
    rows = _rows(40)
    dc = _cache_with_rows(tmp_path, "flat", rows)
    streamed = picks._read_tier_rows(dc, "flat")
    reference = dc.read_picks("flat")
    assert streamed == reference == rows
    assert json.dumps(streamed) == json.dumps(reference)
    assert [list(row) for row in streamed] == [list(row) for row in reference]
    assert picks._read_tier_rows(dc, "main") == []  # a tier with no rows


def test_streamed_tier_read_returns_empty_when_the_table_is_missing(tmp_path):
    dc = DashboardCache(tmp_path / "data", db_path=tmp_path / "empty.db", authority="xlsx")
    sqlite3.connect(str(dc.db_path)).close()
    assert picks._read_tier_rows(dc, "flat") == dc.read_picks("flat") == []


def test_a_cache_object_with_its_own_read_picks_is_read_through_it():
    class Fake:
        def read_picks(self, tier):
            return [{"pick_id": "x", "league": "NBA", "tier": tier}]

    assert picks._read_tier_rows(Fake(), "main") == [{"pick_id": "x", "league": "NBA", "tier": "main"}]


def test_a_duck_typed_cache_without_a_class_level_read_picks_does_not_raise():
    from types import SimpleNamespace

    fake = SimpleNamespace(read_picks=lambda tier: [{"pick_id": "y", "tier": tier}])
    assert picks._read_tier_rows(fake, "flat") == [{"pick_id": "y", "tier": "flat"}]


def _json_text(payload) -> bytes:
    return json.dumps(payload, default=str, separators=(",", ":")).encode()


@pytest.mark.parametrize("accept_gzip", [True, False])
@pytest.mark.parametrize(
    "payload",
    [
        {"ok": True},  # small object
        [],
        [1, 2, 3],
        [
            {"id": i, "at": datetime(2026, 12, 12, tzinfo=UTC), "name": "café ☃", "x": float(i)}
            for i in range(1000)
        ],
        [{"id": i, "v": float("nan")} for i in range(300)],
        list(range(routes._JSON_LIST_CHUNK)),  # exactly one chunk
        list(range(routes._JSON_LIST_CHUNK * 2 + 1)),  # a short last chunk
        {"rows": [{"id": i, "pad": "z" * 40} for i in range(500)]},  # big object: dumped whole
        [["nested", ["lists"]]] * 600,
        ["]", "[", "],[", '"'] * 200,  # brackets inside strings must not confuse the slicing
    ],
)
def test_encoded_body_is_the_same_json_with_or_without_gzip(payload, accept_gzip):
    body, gzipped = routes._encode_body(payload, accept_gzip)
    expected = _json_text(payload)
    assert gzipped is (accept_gzip and len(expected) > 1024)
    assert (gzip.decompress(body) if gzipped else body) == expected


def test_encoded_body_passes_bytes_through_and_gzips_only_large_ones():
    small, big = b"x" * 1024, b"y" * 1025
    assert routes._encode_body(small, True) == (small, False)
    assert routes._encode_body(big, False) == (big, False)
    body, gzipped = routes._encode_body(big, True)
    assert gzipped and gzip.decompress(body) == big


def test_json_pieces_never_hold_the_whole_list_in_one_piece():
    payload = [{"id": i, "pad": "z" * 100} for i in range(2000)]
    pieces = list(routes._json_pieces(payload))
    assert b"".join(pieces) == _json_text(payload)
    assert len(pieces) > 5
    assert max(len(piece) for piece in pieces) < len(_json_text(payload)) / 4


def test_compact_snapshot_is_equal_and_shares_keys_and_values():
    pool: dict[str, str] = {}
    lines = [
        json.dumps(
            {
                "market_slug": "asc-x",
                "event_title": "A vs. B",
                "long": {"ask": 0.4 + i / 1000, "description": "+1.5"},
                "short": {"ask": 0.6, "description": "-1.5"},
                "tags": ["a", "b"],
                "observed_at_utc": f"2026-12-12T00:00:{i:02d}Z",
            }
        )
        for i in range(5)
    ]
    compact = [bt._compact_snapshot(json.loads(line), pool) for line in lines]
    assert compact == [json.loads(line) for line in lines]
    assert [list(row["long"]) for row in compact] == [list(json.loads(line)["long"]) for line in lines]
    assert compact[0]["event_title"] is compact[3]["event_title"]
    assert compact[0]["long"]["description"] is compact[4]["long"]["description"]
    assert next(iter(compact[0]["long"])) is next(iter(compact[2]["short"]))


def test_load_snapshot_file_matches_a_plain_parse(tmp_path, monkeypatch):
    path = tmp_path / "polymarket_snapshots.jsonl"
    records = [
        {
            "market_slug": f"slug-{i % 3}",
            "market_type": "total",
            "observed_at_utc": f"2026-12-12T00:00:{i:02d}+00:00",
            "long": {"ask": 0.5, "description": "Over"},
            "short": {"ask": 0.5, "description": "Under"},
        }
        for i in range(10)
    ]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n\n{broken\n", encoding="utf-8")
    monkeypatch.setattr(bt, "_SNAPSHOT_FILE_CACHE", type(bt._SNAPSHOT_FILE_CACHE)())
    monkeypatch.setattr(bt, "_SNAPSHOT_CACHE_BYTES", 0)
    loaded = bt._load_snapshot_file(path)
    assert len(loaded) == len(records)
    for got, want in zip(loaded, records, strict=True):
        parsed = got.pop("_observed_dt")
        assert parsed == datetime.fromisoformat(want["observed_at_utc"])
        assert got == want
        assert list(got) == list(want)


def test_odds_summary_streaming_counts_match_a_full_parse(tmp_path, monkeypatch):
    snaps = (
        [{"market_type": "moneyline", "long": {"ask": 0.5}, "short": {"ask": 0.5}}] * 3
        + [{"market_type": "spread", "long": {"ask": 0.5}, "short": {"ask": None}}] * 2
        + [{"market_type": "total", "long": None, "short": {"ask": 0.4}}]
        + [{"market_type": "team_win"}, {"market_type": None}, {}]
    )
    path = tmp_path / "polymarket_snapshots.jsonl"
    path.write_text("\n".join(json.dumps(s) for s in snaps) + "\n \nnot json\n", encoding="utf-8")
    monkeypatch.setattr(
        bt, "_resolve_snapshot_path", lambda sport, day: path if sport == "nba" else tmp_path / "none"
    )
    assert bt.odds_summary("nba") == {
        "snapshots": len(snaps),
        "moneyline": 3,
        "spread": 2,
        "total": 1,
        "with_executable_bbo": 3,
        "date": bt._today(),
    }
    assert list(bt.odds_summary("nba")) == [
        "snapshots",
        "moneyline",
        "spread",
        "total",
        "with_executable_bbo",
        "date",
    ]
    assert bt.odds_summary("mlb") == {"snapshots": 0, "status": "no_data"}


def test_cache_snapshot_save_and_load_round_trip_the_same_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "_SNAPSHOT_FILE", tmp_path / "cache_snapshot.pkl")
    monkeypatch.setattr(common, "_CACHE", {})
    common._CACHE["picks"] = (time.monotonic() - 5, [{"pick_id": "a", "n": 1.5}, {"pick_id": "b"}])
    common._CACHE["status"] = (time.monotonic() - 9, {"ok": True})
    common._cache_snapshot_save(["picks", "status", "absent"])
    assert not list(tmp_path.glob("*.tmp"))
    saved = pickle.loads((tmp_path / "cache_snapshot.pkl").read_bytes())
    assert set(saved) == {"picks", "status"}
    value = common._CACHE["picks"][1]
    common._CACHE.clear()
    assert common._cache_snapshot_load() == 2
    assert common._CACHE["picks"][1] == value
    assert common._CACHE["status"][1] == {"ok": True}
    (tmp_path / "cache_snapshot.pkl").write_bytes(b"not a pickle")
    assert common._cache_snapshot_load() == 0  # a corrupt snapshot is ignored, as before


def test_production_evidence_reads_only_the_workbooks_its_models_use_one_model_at_a_time(monkeypatch):
    evidence = importlib.import_module("model_prediction.dashboard.evidence")
    read: list = []
    threads: set[int] = set()

    def record(path):
        read.append(path)
        threads.add(threading.get_ident())
        return []

    monkeypatch.setattr(evidence, "_read_evidence_ledger", record)
    payload = evidence.production_evidence()
    all_ledgers = [
        path.relative_to(evidence.ROOT).as_posix()
        for path in (
            *evidence._main_ledger_paths(),
            *evidence._flat_ledger_paths(),
            *evidence._research_ledger_paths(),
        )
    ]
    # the report still names every ledger, in the order it always did ...
    assert payload["sources"]["ledgers"] == list(dict.fromkeys(all_ledgers))
    # ... but only a configured model's own workbooks are parsed, on the calling thread
    assert {p.relative_to(evidence.ROOT).as_posix() for p in read} <= set(all_ledgers)
    assert len(read) <= 3 * payload["configured_production_models"]
    assert threads <= {threading.get_ident()}


def _lines_read_one_at_a_time(path) -> tuple[int, str | None]:
    """What the status page used to compute: every line counted, the last non-blank one kept."""
    with path.open("rb") as handle:
        count = sum(1 for _ in handle)
    last = None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                last = line.strip()
    return count, last


def test_count_lines_and_last_line_match_reading_every_line(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "_LINE_COUNTS", {})
    monkeypatch.setattr(common, "_LINE_COUNT_CHUNK", 7)
    path = tmp_path / "events.jsonl"

    def check() -> None:
        count, last = _lines_read_one_at_a_time(path)
        assert common._count_lines(path) == count
        found = common._last_line(path)
        assert (found.strip() if found else None) == last

    assert common._count_lines(path) == 0
    assert common._last_line(path) is None
    for content in (b"", b"\n\n", b'{"a":1}', b'{"a":1}\n', b'{"a":1}\r\n{"b":2}\r\n\r\n  \n'):
        path.write_bytes(content)
        check()
    path.write_bytes(b'{"n":0}\n' * 20)
    check()
    with path.open("ab") as handle:
        handle.write(b'{"n":1}\n{"n":2')  # a line still being written
    check()
    with path.open("ab") as handle:
        handle.write(b"}\n" + "{\"long\":\"é".encode() + b"x" * 200_000 + b'"}\n')
    check()
    path.write_bytes(b'{"m":0}\n')  # shorter
    check()
    path.write_bytes(b"\n" * 5 + b'{"rewritten":true}\n' * 3)  # longer, different bytes before the old end
    check()
    replacement = tmp_path / "other"
    replacement.write_bytes(b'{"z":1}\n' * 40)
    replacement.replace(path)
    check()


def test_status_reads_only_what_was_appended_to_the_audit_log(tmp_path, monkeypatch):
    status_module = importlib.import_module("model_prediction.dashboard.status")
    monkeypatch.setattr(common, "_LINE_COUNTS", {})
    monkeypatch.setattr(status_module, "DATA", tmp_path)
    path = tmp_path / "events.jsonl"
    path.write_bytes(b'{"event_type":"old","payload":"' + b"x" * 1000 + b'"}\n')
    with path.open("ab") as handle:
        for _ in range(2000):
            handle.write(b'{"event_type":"older","payload":"' + b"y" * 1000 + b'"}\n')
    assert status_module._audit_log_summary() == (2001, "older")
    with path.open("ab") as handle:
        handle.write(b'{"event_type":"newest"}\n')

    taken: list[int] = []
    real_open = type(path).open

    class Counted:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def __iter__(self):
            for line in self.handle:
                taken.append(len(line))
                yield line

        def seek(self, *args):
            return self.handle.seek(*args)

        def read(self, *args):
            block = self.handle.read(*args)
            taken.append(len(block))
            return block

    monkeypatch.setattr(type(path), "open", lambda self, *a, **k: Counted(real_open(self, *a, **k)))
    assert status_module._audit_log_summary() == (2002, "newest")
    assert sum(taken) < 200_000  # the file is over 2 MB


def _write_workbook(path, rows: list[dict]) -> None:
    fields = ["prediction_id", "event_id", "market_type", "selection", "status", "event_start_utc"]
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Predictions"
    sheet.append(fields)
    for row in rows:
        sheet.append([row.get(field) for field in fields])
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)


def _open_prediction(index: int) -> dict:
    return {
        "prediction_id": f"p{index}",
        "event_id": f"e{index}",
        "market_type": "moneyline",
        "selection": "home",
        "status": "open",
        "event_start_utc": "2026-08-03T00:00:00Z",
    }


def test_model_workbooks_are_parsed_again_only_after_they_change(tmp_path, monkeypatch, patch_dash):
    patch_dash("DATA", tmp_path)
    kept, changed = (tmp_path / "model_ledgers" / name for name in ("kept.xlsx", "changed.xlsx"))
    _write_workbook(kept, [_open_prediction(1), _open_prediction(2)])
    _write_workbook(changed, [_open_prediction(3)])
    parsed: list[str] = []
    real_read = evidence._read_model_ledger_rows
    monkeypatch.setattr(
        evidence, "_read_model_ledger_rows", lambda path: parsed.append(path.stem) or real_read(path)
    )

    first = evidence.model_ledger_comparison()
    again = evidence.model_ledger_comparison()
    assert sorted(parsed) == ["changed", "kept"]
    assert (again["events"], again["models"]) == (first["events"], first["models"])
    rows = [p for event in first["events"] for p in event["predictions"] if p["model_id"] == "kept"]
    assert rows[0]["market_type"] is rows[1]["market_type"]  # shared within one workbook

    _write_workbook(changed, [_open_prediction(3), _open_prediction(4)])
    os.utime(changed, ns=(changed.stat().st_atime_ns, changed.stat().st_mtime_ns + 1_000_000))
    parsed.clear()
    after = evidence.model_ledger_comparison()
    assert parsed == ["changed"]
    assert after["models"]["changed"]["open"] == 2
    assert [event["event_id"] for event in after["events"]] == ["e3", "e4", "e1", "e2"]

    kept.unlink()
    assert set(evidence.model_ledger_comparison()["models"]) == {"changed"}


def test_a_workbook_replaced_at_the_same_size_and_time_is_parsed_again(tmp_path, monkeypatch, patch_dash):
    patch_dash("DATA", tmp_path)
    path = tmp_path / "model_ledgers" / "swapped.xlsx"
    _write_workbook(path, [_open_prediction(1)])
    evidence.model_ledger_comparison()
    before = path.stat()

    replacement = tmp_path / "replacement.xlsx"
    shutil.copy2(path, replacement)
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(replacement, path)
    after = path.stat()
    assert (after.st_mtime_ns, after.st_size) == (before.st_mtime_ns, before.st_size)

    parsed: list[str] = []
    real_read = evidence._read_model_ledger_rows
    monkeypatch.setattr(
        evidence, "_read_model_ledger_rows", lambda path: parsed.append(path.stem) or real_read(path)
    )
    evidence.model_ledger_comparison()
    assert parsed == ["swapped"]
