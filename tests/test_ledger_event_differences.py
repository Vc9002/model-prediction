"""New ledger events stored as differences from an earlier full event."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

import pytest

from model_prediction import runtime_ledger_store as store_module
from model_prediction.runtime_ledger_store import LedgerMutation, RuntimeLedgerStore
from model_prediction.runtime_paths import RuntimePaths

# The ledger_events table as every file created before the two columns has it.
OLD_EVENTS_TABLE = """
CREATE TABLE ledger_events (
    sequence       INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id       TEXT NOT NULL,
    pick_id        TEXT NOT NULL,
    event_type     TEXT NOT NULL,
    event_time_utc TEXT NOT NULL,
    payload_json   TEXT NOT NULL,
    previous_hash  TEXT,
    event_hash     TEXT NOT NULL
)"""


@pytest.fixture
def paths(tmp_path: Path) -> RuntimePaths:
    return RuntimePaths.for_test(tmp_path)


def _switch(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    # raising=False so that without the change these tests fail on what was stored, not on a missing name.
    monkeypatch.setattr(store_module, "_STORE_EVENT_DIFFERENCES", on, raising=False)


def _forecast(copy: int, **overrides) -> LedgerMutation:
    """The same forecast logged again: only its ids, time and price differ, as in the live log."""
    snapshot = {f"input_{i}": hashlib.sha256(str(i).encode()).hexdigest() for i in range(40)}
    fields: dict = {
        "pick_id": f"pick-{copy}",
        "operation_id": f"op-{copy}",
        "ledger_tier": "flat",
        "sport": "ncaab",
        "event_type": "append",
        "created_at_utc": f"2026-11-20T0{copy}:00:00+00:00",
        "event_id": "game-1",
        "market_type": "spread",
        "selection": "home",
        "line": -3.5,
        "model_id": "model-a",
        "model_probability": 0.55,
        "market_probability": 0.50 + copy / 100,
        "status": "open",
        "decision_payload": {"sportsbook": "polymarket_us", "snapshot": snapshot},
        "feature_payload": snapshot,
    }
    fields.update(overrides)
    return LedgerMutation(**fields)


def _retire(copy: int) -> LedgerMutation:
    return _forecast(copy, event_type="supersede", operation_id=f"op-retire-{copy}", status="superseded")


def _replace_forecast(store: RuntimeLedgerStore, copies: range) -> None:
    for copy in copies:
        store.apply(_forecast(copy))
        store.apply(_retire(copy))


def _rows(paths: RuntimePaths, table: str = "ledger_events") -> list[dict]:
    conn = sqlite3.connect(paths.ledgers_db)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]
    finally:
        conn.close()


def _change(paths: RuntimePaths, sql: str, values: tuple = ()) -> None:
    conn = sqlite3.connect(paths.ledgers_db)
    with conn:
        assert conn.execute(sql, values).rowcount == 1
    conn.close()


def _problems(paths: RuntimePaths) -> tuple[list[str], list[str]]:
    """What each verifier reports."""
    with RuntimeLedgerStore(paths) as store:
        simple = store.verify_integrity()[1]
    conn = sqlite3.connect(f"{paths.ledgers_db.as_uri()}?mode=ro", uri=True)
    try:
        return simple, store_module.verify_runtime_ledger_connection(conn)["problems"]
    finally:
        conn.close()


def _is_small(row: dict) -> bool:
    return row.get("payload_delta") is not None


def test_repeated_forecast_and_its_supersede_are_small_and_verify(paths, monkeypatch, tmp_path) -> None:
    _switch(monkeypatch, True)
    with RuntimeLedgerStore(paths) as store:
        _replace_forecast(store, range(1, 4))
    full_paths = RuntimePaths.for_test(tmp_path / "off")
    _switch(monkeypatch, False)
    with RuntimeLedgerStore(full_paths) as store:
        _replace_forecast(store, range(1, 4))

    events, full = _rows(paths), _rows(full_paths)
    assert [_is_small(row) for row in events] == [False, True, True, True, True, True]
    # Every difference hangs directly off the one full event, so a rebuild never chains.
    assert {row["payload_base"] for row in events[1:]} == {events[0]["sequence"]}
    for row, full_row in zip(events[1:], full[1:], strict=True):
        assert len(row["payload_delta"]) * 3 <= len(full_row["payload_json"])
        with pytest.raises(json.JSONDecodeError):
            json.loads(
                row["payload_json"]
            )  # a reader that skips event_payload cannot mistake it for a payload

    # Same hashes, same text and same picks as with the switch off.
    assert [row["event_hash"] for row in events] == [row["event_hash"] for row in full]
    conn = sqlite3.connect(paths.ledgers_db)
    conn.row_factory = sqlite3.Row
    rebuilt = [
        store_module.event_payload(conn, row)
        for row in conn.execute("SELECT * FROM ledger_events ORDER BY sequence")
    ]
    conn.close()
    assert rebuilt == [row["payload_json"] for row in full]
    assert _rows(paths, "ledger_records") == _rows(full_paths, "ledger_records")
    assert _problems(paths) == ([], [])


def test_other_games_markets_models_and_tiers_start_with_full_text(paths, monkeypatch) -> None:
    _switch(monkeypatch, True)
    with RuntimeLedgerStore(paths) as store:
        store.apply(_forecast(1))
        store.apply(_forecast(2, event_id="game-2"))
        store.apply(_forecast(3, market_type="total"))
        store.apply(_forecast(4, model_id="model-b"))
        store.apply(_forecast(5, ledger_tier="main"))
        store.apply(_forecast(6, line=-4.5))
    assert [_is_small(row) for row in _rows(paths)] == [False, False, False, False, False, True]


@pytest.mark.parametrize("damaged", ["difference", "base", "pointer", "marker", "base_missing"])
def test_damage_to_a_difference_or_its_base_is_reported(paths, monkeypatch, damaged) -> None:
    _switch(monkeypatch, True)
    with RuntimeLedgerStore(paths) as store:
        store.apply(_forecast(9, event_id="another-game"))
        _replace_forecast(store, range(1, 3))
    base, small = _rows(paths)[1], _rows(paths)[3]
    assert _is_small(small)
    broken_at = small["sequence"]
    if damaged == "difference":
        delta = bytearray(small["payload_delta"])
        delta[len(delta) // 2] ^= 1
        _change(
            paths, "UPDATE ledger_events SET payload_delta = ? WHERE sequence = ?", (bytes(delta), broken_at)
        )
    elif damaged == "base":
        broken_at = base["sequence"]
        text = base["payload_json"].replace("input_7", "input_8", 1)
        _change(paths, "UPDATE ledger_events SET payload_json = ? WHERE sequence = ?", (text, broken_at))
    elif damaged == "pointer":
        _change(paths, "UPDATE ledger_events SET payload_base = 1 WHERE sequence = ?", (broken_at,))
    elif damaged == "marker":
        _change(paths, "UPDATE ledger_events SET payload_json = '{}' WHERE sequence = ?", (broken_at,))
    else:
        _change(paths, "UPDATE ledger_events SET payload_base = 999 WHERE sequence = ?", (broken_at,))
    assert _problems(paths) == (
        [f"hash break at sequence {broken_at}"],
        [f"event_hash_break_at_sequence:{broken_at}"],
    )


def test_a_difference_from_another_difference_is_a_break(paths, monkeypatch) -> None:
    """Even one that would rebuild: a base is always full text, so damage cannot spread along a chain."""
    _switch(monkeypatch, True)
    with RuntimeLedgerStore(paths) as store:
        _replace_forecast(store, range(1, 3))
    small = _rows(paths)[3]
    assert _is_small(small)
    _change(paths, "UPDATE ledger_events SET payload_base = 2 WHERE sequence = ?", (small["sequence"],))
    assert _problems(paths)[0] == [f"hash break at sequence {small['sequence']}"]


def test_old_file_gains_the_columns_keeps_every_row_and_verifies_when_mixed(paths, monkeypatch) -> None:
    _switch(monkeypatch, False)
    with RuntimeLedgerStore(paths) as store:
        _replace_forecast(store, range(1, 3))
    conn = sqlite3.connect(paths.ledgers_db)
    names = "sequence, event_id, pick_id, event_type, event_time_utc, payload_json, previous_hash, event_hash"
    conn.executescript(
        "ALTER TABLE ledger_events RENAME TO newer;"
        + OLD_EVENTS_TABLE
        + f"; INSERT INTO ledger_events SELECT {names} FROM newer; DROP TABLE newer;"
        "CREATE INDEX idx_ledger_events_pick ON ledger_events (pick_id, sequence);"
    )
    # Old backups are verified read-only and never gain the columns.
    assert store_module.verify_runtime_ledger_connection(conn)["problems"] == []
    conn.close()
    before, picks_before = _rows(paths), _rows(paths, "ledger_records")

    _switch(monkeypatch, True)
    with RuntimeLedgerStore(paths) as store:
        after = _rows(paths)
        assert [{key: row[key] for key in before[0]} for row in after] == before
        assert all(row["payload_base"] is None and row["payload_delta"] is None for row in after)
        assert _rows(paths, "ledger_records") == picks_before
        _replace_forecast(store, range(3, 5))
    _switch(monkeypatch, False)
    with RuntimeLedgerStore(paths) as store:
        _replace_forecast(store, range(5, 6))
    assert [_is_small(row) for row in _rows(paths)] == [False] * 4 + [True] * 4 + [False] * 2
    assert _problems(paths) == ([], [])


def test_two_processes_adding_the_columns_at_once(paths, monkeypatch) -> None:
    """The other process adds a column after this one looked and before this one's own ALTER."""
    paths.ledgers_root.mkdir(parents=True)
    conn = sqlite3.connect(paths.ledgers_db)
    conn.execute(OLD_EVENTS_TABLE)
    conn.execute("INSERT INTO ledger_events VALUES (1, 'e', 'p', 'append', 't', '{}', NULL, 'h')")
    conn.commit()
    conn.close()
    added: list[str] = []

    class _RacingConnection(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql.startswith("ALTER TABLE ledger_events"):
                other = sqlite3.connect(paths.ledgers_db)
                sqlite3.Connection.execute(other, sql)
                other.close()
                added.append(sql)
            return super().execute(sql, *args)

    real_connect = sqlite3.connect
    monkeypatch.setattr(
        store_module.sqlite3,
        "connect",
        lambda *a, **k: real_connect(*a, **{"factory": _RacingConnection, **k}),
    )
    RuntimeLedgerStore(paths).close()
    monkeypatch.undo()
    assert len(added) == 2
    [row] = _rows(paths)
    assert (row["event_hash"], row["payload_base"], row["payload_delta"]) == ("h", None, None)


@pytest.mark.parametrize("failure", ["mismatch", "error"])
def test_a_failed_difference_stores_full_text(paths, monkeypatch, failure) -> None:
    _switch(monkeypatch, True)
    calls: list[int] = []

    def broken_rebuild(delta: bytes, base: str) -> str:
        calls.append(len(delta))
        if failure == "error":
            raise MemoryError
        return base

    with RuntimeLedgerStore(paths) as store:
        store.apply(_forecast(1))
        monkeypatch.setattr(store_module, "_rebuild_payload", broken_rebuild, raising=False)
        assert store.apply(_retire(1)) is True
    assert len(calls) == 1
    monkeypatch.undo()
    assert not any(_is_small(row) for row in _rows(paths))
    assert _problems(paths) == ([], [])


def test_a_transaction_lost_while_shrinking_reaches_the_caller(paths, monkeypatch) -> None:
    """SQLite may roll back on a disk error. The event must not then be saved without its pick."""
    _switch(monkeypatch, True)
    with RuntimeLedgerStore(paths) as store:
        store.apply(_forecast(1))

        def lose_transaction(mutation: LedgerMutation) -> None:
            store._conn.rollback()
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(store, "_difference_base", lose_transaction, raising=False)
        with pytest.raises(sqlite3.OperationalError):
            store.apply(_retire(1))
    assert len(_rows(paths)) == len(_rows(paths, "ledger_records")) == 1


def test_a_very_different_payload_is_stored_in_full(paths, monkeypatch) -> None:
    _switch(monkeypatch, True)
    unlike = {f"k{i}": hashlib.sha512(f"x{i}".encode()).hexdigest() for i in range(40)}
    with RuntimeLedgerStore(paths) as store:
        store.apply(_forecast(1))
        store.apply(_retire(1))
        store.apply(_forecast(2, decision_payload=unlike, feature_payload=None))
    assert [_is_small(row) for row in _rows(paths)] == [False, True, False]


def test_finding_a_base_never_scans_a_table(paths, monkeypatch) -> None:
    _switch(monkeypatch, True)
    with RuntimeLedgerStore(paths) as store:
        store.apply(_forecast(1))
        store.apply(_retire(1))
        statements: list[str] = []
        store._conn.set_trace_callback(statements.append)
        store.apply(_forecast(2))
        store._conn.set_trace_callback(None)
        lookups = [sql for sql in statements if "MIN(" in sql or "payload_base, payload_delta FROM" in sql]
        assert len(lookups) == 3
        for sql in lookups:
            plan = [row[3] for row in store._conn.execute("EXPLAIN QUERY PLAN " + sql)]
            assert plan and all(step.startswith("SEARCH") for step in plan), plan


def test_expand_restores_full_text_with_the_same_hashes(paths, monkeypatch, tmp_path) -> None:
    from scripts.expand_ledger_events import expand

    for root, on in ((paths, True), (RuntimePaths.for_test(tmp_path / "off"), False)):
        _switch(monkeypatch, on)
        with RuntimeLedgerStore(root) as store:
            _replace_forecast(store, range(1, 4))
    full = [(row["sequence"], row["payload_json"], row["event_hash"]) for row in _rows(root)]
    # A pick changed without an event, as the live ledger has: it must not block the way back.
    _change(paths, "UPDATE ledger_records SET reason_code = 'x' WHERE pick_id = 'pick-1'")
    picks = _rows(paths, "ledger_records")

    with pytest.raises(ValueError, match="refusing"):
        expand(paths.ledgers_db)
    assert sum(_is_small(row) for row in _rows(paths)) == 5

    copy = tmp_path / "copy.db"
    source, target = sqlite3.connect(paths.ledgers_db), sqlite3.connect(copy)
    source.backup(target)
    source.close()
    target.close()
    assert expand(copy) == 5
    conn = sqlite3.connect(copy)
    conn.row_factory = sqlite3.Row
    events = [dict(row) for row in conn.execute("SELECT * FROM ledger_events ORDER BY sequence")]
    assert [dict(row) for row in conn.execute("SELECT * FROM ledger_records ORDER BY rowid")] == picks
    conn.close()
    assert [(row["sequence"], row["payload_json"], row["event_hash"]) for row in events] == full
    assert all(row["payload_base"] is None and row["payload_delta"] is None for row in events)


@pytest.mark.parametrize("sequence", [1, 4])  # a full event, a small one
def test_expand_leaves_a_damaged_copy_alone(paths, monkeypatch, tmp_path, sequence) -> None:
    from scripts.expand_ledger_events import expand

    _switch(monkeypatch, True)
    with RuntimeLedgerStore(paths) as store:
        _replace_forecast(store, range(1, 3))
    _change(paths, "UPDATE ledger_events SET event_hash = 'x' WHERE sequence = ?", (sequence,))
    copy = tmp_path / "copy.db"
    paths.ledgers_db.rename(copy)
    before = copy.read_bytes()
    with pytest.raises(ValueError, match="nothing was changed"):
        expand(copy)
    assert copy.read_bytes() == before


def test_expand_refuses_a_file_without_ledger_events(tmp_path) -> None:
    from scripts.expand_ledger_events import expand

    wrong = tmp_path / "wrong.db"
    conn = sqlite3.connect(wrong)
    conn.execute("CREATE TABLE something_else (x)")
    conn.commit()
    with pytest.raises(ValueError, match="no ledger_events table"):
        expand(wrong)
    conn.execute(OLD_EVENTS_TABLE)
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="holds no ledger events"):
        expand(wrong)


def test_expand_checks_the_chain_of_a_copy_without_the_new_columns(paths, monkeypatch, tmp_path) -> None:
    from scripts.expand_ledger_events import expand

    _switch(monkeypatch, False)
    with RuntimeLedgerStore(paths) as store:
        _replace_forecast(store, range(1, 3))
    old_columns = (
        "sequence, event_id, pick_id, event_type, event_time_utc, payload_json, previous_hash, event_hash"
    )
    copy = tmp_path / "copy.db"
    conn = sqlite3.connect(copy)
    conn.execute(OLD_EVENTS_TABLE)
    conn.execute("ATTACH ? AS ledger", (str(paths.ledgers_db),))
    conn.execute(f"INSERT INTO main.ledger_events SELECT {old_columns} FROM ledger.ledger_events")
    conn.commit()
    before = copy.read_bytes()
    assert expand(copy) == 0
    assert copy.read_bytes() == before

    conn.execute("UPDATE main.ledger_events SET payload_json = '{}' WHERE sequence = 2")
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="hash chain breaks at event 2"):
        expand(copy)


def test_expand_refuses_the_configured_ledger_under_another_folder_name(paths, monkeypatch, tmp_path) -> None:
    from scripts.expand_ledger_events import expand

    # The runtime root's ledgers folder is a link, so the file's real folder is not called "ledgers" and only the
    # comparison with the configured path can recognise it.
    real_folder = tmp_path / "moved"
    real_folder.mkdir()
    paths.runtime_root.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(
            str(real_folder), str(paths.ledgers_root)
        )  # a symlink needs extra rights on Windows
    else:
        paths.ledgers_root.symlink_to(real_folder, target_is_directory=True)
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(paths.runtime_root))
    _switch(monkeypatch, True)
    with RuntimeLedgerStore(paths) as store:
        _replace_forecast(store, range(1, 3))
    before = _rows(paths)
    assert any(_is_small(row) for row in before)
    for name in (real_folder / "ledgers.db", paths.ledgers_db):
        with pytest.raises(ValueError, match="refusing to rewrite a runtime ledger"):
            expand(name)
    assert _rows(paths) == before


def test_expand_refuses_a_hard_link_to_a_ledger(paths, monkeypatch, tmp_path) -> None:
    from scripts.expand_ledger_events import expand

    _switch(monkeypatch, True)
    with RuntimeLedgerStore(paths) as store:
        _replace_forecast(store, range(1, 3))
    before = _rows(paths)
    assert any(_is_small(row) for row in before)
    looks_like_a_copy = tmp_path / "copy.db"
    os.link(paths.ledgers_db, looks_like_a_copy)
    with pytest.raises(ValueError, match="hard-linked"):
        expand(looks_like_a_copy)
    assert _rows(paths) == before


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (
            "UPDATE ledger_records SET model_probability = 0.99 WHERE pick_id = 'pick-2'",
            "projection_mismatch:('pick-2', 'flat'):model_probability",
        ),
        (
            "UPDATE ledger_records SET feature_payload_json = '{}' WHERE pick_id = 'pick-2'",
            "projection_mismatch:('pick-2', 'flat'):feature_payload_json",
        ),
        (
            "DELETE FROM ledger_events WHERE sequence = (SELECT MAX(sequence) FROM ledger_events)",
            "projection_rows_without_events:('pick-3', 'flat')",
        ),
        (
            "DELETE FROM ledger_records WHERE pick_id = 'pick-3'",
            "events_without_projection_rows:('pick-3', 'flat')",
        ),
    ],
    ids=["tampered-pick", "tampered-pick-payload", "pick-without-events", "events-without-pick"],
)
def test_a_pick_that_disagrees_with_its_events_is_reported(paths, monkeypatch, on, damage, problem) -> None:
    _switch(monkeypatch, on)
    with RuntimeLedgerStore(paths) as store:
        _replace_forecast(store, range(1, 3))
        store.apply(_forecast(3))
    assert [_is_small(row) for row in _rows(paths)] == [False, on, on, on, on]
    assert _problems(paths) == ([], [])
    _change(paths, damage)
    # The hash chain itself is still sound, so only the comparison with the picks can notice.
    assert _problems(paths) == ([], [problem])


def test_an_unexpected_primary_key_raises_and_keeps_both_tables(paths) -> None:
    paths.ledgers_root.mkdir(parents=True)
    conn = sqlite3.connect(paths.ledgers_db)
    conn.execute("CREATE TABLE ledger_records (pick_id TEXT PRIMARY KEY, ledger_tier TEXT)")
    conn.execute("INSERT INTO ledger_records VALUES ('p', 'main')")
    conn.execute(OLD_EVENTS_TABLE)
    conn.execute("INSERT INTO ledger_events VALUES (1, 'e', 'p', 'append', 't', '{}', NULL, 'h')")
    conn.commit()
    conn.close()
    with pytest.raises(RuntimeError, match="PRIMARY KEY"):
        RuntimeLedgerStore(paths)
    assert _rows(paths, "ledger_records") == [{"pick_id": "p", "ledger_tier": "main"}]
    assert [row["event_hash"] for row in _rows(paths)] == ["h"]
