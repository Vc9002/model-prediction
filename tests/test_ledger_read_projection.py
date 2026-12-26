"""Full-tier ledger reads skip what they never use (daily post-forecast speed-up, 2026-12-06).

The dashboard cache refresh (run by the daily's Polymarket edge scan) fetched and decoded every retired row of
every tier, and every ``pick_rows`` read carried the 23 KB ``feature_payload_json`` through SQLite's ORDER BY
sorter although the projection never reads it. On a copy of the live ledger the refresh went from 14.8 s to 8.7 s
with byte-identical cache rows. These tests pin that the narrower reads return exactly what the wide ones did.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from model_prediction.dashboard_cache import DashboardCache
from model_prediction.domain import RETIRED_STATUSES
from model_prediction.runtime_ledger_store import (
    _RECORD_COLUMNS_WITHOUT_FEATURES,
    LedgerMutation,
    RuntimeLedgerStore,
    new_pick_ids,
)
from model_prediction.runtime_paths import RuntimePaths

_BASE = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)


def _mutation(
    index: int, *, tier: str = "flat", sport: str = "nba", status: str = "open", **extra
) -> LedgerMutation:
    pick_id, operation_id = new_pick_ids()
    fields: dict = {
        "pick_id": pick_id,
        "operation_id": operation_id,
        "ledger_tier": tier,
        "sport": sport,
        "event_type": "append",
        # Ties on purpose: three rows share each timestamp, so the row order is the tie order.
        "created_at_utc": (_BASE + timedelta(minutes=index // 3)).isoformat(),
        "event_id": f"evt-{index}",
        "event_start_utc": "2026-12-07T00:00:00Z",
        "market_type": "spread",
        "selection": "home",
        "line": -3.5 + index,
        "model_id": "nba-spread-v1",
        "model_probability": 0.55 + index / 1000,
        "market_probability": 0.5,
        "edge": 0.05,
        "units": 1.0,
        "decision": "CALL",
        "status": status,
        "decision_payload": {
            "home_team": f"H{index}",
            "away_team": f"A{index}",
            "sportsbook": "polymarket_us",
        },
        "feature_payload": {"elo": index, "pad": "x" * 500},
    }
    fields.update(extra)
    return LedgerMutation(**fields)


def _populate(store: RuntimeLedgerStore) -> None:
    statuses = ["open", "settled", "superseded", "archived", "removed", "settled", "open", "superseded"]
    index = 0
    for tier, sport in (("flat", "nba"), ("flat", "ncaab"), ("main", "nba"), ("research", "nba")):
        for status in statuses:
            extra = (
                {"result": "win", "pnl_units": 0.9, "settled_at_utc": _BASE.isoformat()}
                if status == "settled"
                else {}
            )
            store.apply(_mutation(index, tier=tier, sport=sport, status=status, **extra))
            index += 1


def _store(tmp_path) -> RuntimeLedgerStore:
    store = RuntimeLedgerStore(RuntimePaths.for_test(tmp_path))
    _populate(store)
    return store


def test_column_list_is_every_column_but_the_feature_payload(tmp_path) -> None:
    with _store(tmp_path) as store:
        columns = [row[1] for row in store._conn.execute("PRAGMA table_info(ledger_records)")]
    assert [c for c in columns if c != "feature_payload_json"] == list(_RECORD_COLUMNS_WITHOUT_FEATURES)


def test_records_without_the_feature_payload_are_the_same_rows_minus_that_key(tmp_path) -> None:
    with _store(tmp_path) as store:
        for kwargs in (
            {},
            {"tier": "flat"},
            {"tier": "flat", "sport": "nba", "exclude_statuses": RETIRED_STATUSES},
            {"tier": "main", "status": "open", "stable_order": True},
            {"tier": "research", "status": "settled"},
        ):
            wide = store.records(**kwargs)
            narrow = store.records(**kwargs, without_feature_payload=True)
            assert wide, kwargs
            assert all(row["feature_payload_json"] for row in wide)
            assert [{k: v for k, v in row.items() if k != "feature_payload_json"} for row in wide] == narrow


def test_pick_rows_never_selects_the_feature_payload_and_returns_the_same_rows(tmp_path, monkeypatch) -> None:
    with _store(tmp_path) as store:
        statements: list[str] = []
        store._conn.set_trace_callback(statements.append)
        kwargs = {"tier": "flat", "exclude_statuses": RETIRED_STATUSES}
        narrow = store.pick_rows(**kwargs)
        selects = [s for s in statements if s.lstrip().upper().startswith("SELECT") and "ledger_records" in s]
        assert selects and not any("feature_payload_json" in s or "SELECT *" in s for s in selects)

        real_records = store.records

        def wide_records(**call):
            call.pop("without_feature_payload", None)
            return real_records(**call)

        monkeypatch.setattr(store, "records", wide_records)
        wide = store.pick_rows(**kwargs)
        assert narrow == wide and len(narrow) == 8


def test_refresh_excludes_retired_rows_in_sql_and_keeps_every_other_row_in_order(tmp_path) -> None:
    with _store(tmp_path) as store:
        calls: list[dict] = []
        real_pick_rows = store.pick_rows

        def spy(**call):
            calls.append(call)
            return real_pick_rows(**call)

        store.pick_rows = spy  # type: ignore[method-assign]
        cache = DashboardCache(
            tmp_path / "data", db_path=tmp_path / "cache.db", authority="sqlite", ledger_store=store
        )
        counts = cache.refresh()
        store.pick_rows = real_pick_rows  # type: ignore[method-assign]
        assert {call["tier"] for call in calls} == {"main", "flat", "research", "gated_research"}
        assert all(set(call["exclude_statuses"]) == set(RETIRED_STATUSES) for call in calls)

        # The previous formulation: every row of the tier, retired ones dropped in Python.
        for tier in ("main", "flat", "research"):
            expected = [
                json.loads(json.dumps(DashboardCache._dashboard_row(row)))
                for row in store.pick_rows(tier=tier)
                if row.get("status") not in RETIRED_STATUSES
            ]
            assert cache.read_picks(tier) == expected
            assert counts[tier] == len(expected) > 0
        assert counts["gated_research"] == 0


def _traced(connection, read):
    """``read()`` and the SELECTs on ledger_records it ran on ``connection``."""
    statements: list[str] = []
    connection.set_trace_callback(statements.append)
    try:
        result = read()
    finally:
        connection.set_trace_callback(None)
    return result, [sql for sql in statements if "FROM ledger_records" in sql]


def _mixed_store(tmp_path) -> RuntimeLedgerStore:
    """Two tiers and two sports, two of every three rows retired, equal timestamps throughout."""
    store = RuntimeLedgerStore(RuntimePaths.for_test(tmp_path))
    statuses = ("superseded", "open", "archived", "settled", "removed", "superseded")
    for index in range(48):
        store.apply(
            _mutation(
                index,
                tier=("flat", "main")[index // 6 % 2],
                sport=("nba", "ncaab")[index // 12 % 2],
                status=statuses[index % len(statuses)],
                created_at_utc=(_BASE + timedelta(minutes=(48 - index) // 12)).isoformat(),
            )
        )
    return store


def test_live_reads_skip_retired_rows_by_index_and_keep_the_row_order(tmp_path) -> None:
    with _mixed_store(tmp_path) as store:
        for scope in ({"tier": "flat"}, {"tier": "main", "sport": "nba"}, {"sport": "ncaab"}, {}):
            wide = [row for row in store.records(**scope) if row["status"] not in RETIRED_STATUSES]
            live, [sql] = _traced(
                store._conn, lambda scope=scope: store.records(**scope, exclude_statuses=RETIRED_STATUSES)
            )
            assert wide and live == wide, scope
            plan = [row[3] for row in store._conn.execute("EXPLAIN QUERY PLAN " + sql)]
            assert any("COVERING INDEX idx_ledger_records_model_status" in step for step in plan), plan


def test_live_reads_without_the_status_index_return_the_same_rows(tmp_path) -> None:
    with _mixed_store(tmp_path) as store:
        expected = store.records(tier="flat", exclude_statuses=RETIRED_STATUSES)
        store._conn.execute("DROP INDEX idx_ledger_records_model_status")
        assert store.records(tier="flat", exclude_statuses=RETIRED_STATUSES) == expected
        assert expected


def test_coverage_reads_live_rows_only_in_table_order(tmp_path) -> None:
    from model_prediction.ledger_coverage import _live_records

    with _mixed_store(tmp_path) as store:
        table_order = [
            row["event_id"]
            for row in store._conn.execute("SELECT * FROM ledger_records ORDER BY rowid")
            if row["status"] not in RETIRED_STATUSES
        ]
        live, [sql] = _traced(store._conn, lambda: _live_records(store._conn))
        assert [row["event_id"] for row in live] == table_order
        plan = [row[3] for row in store._conn.execute("EXPLAIN QUERY PLAN " + sql)]
        assert not any(step == "SCAN ledger_records" for step in plan), plan


def test_reading_one_dashboard_tier_leaves_the_other_tiers_unbuilt(tmp_path, monkeypatch) -> None:
    from model_prediction.dashboard import picks

    with _mixed_store(tmp_path / "store") as store:
        built: list[str] = []
        original = store.pick_rows

        def counted(*, tier, **kwargs):
            built.append(tier)
            return original(tier=tier, **kwargs)

        monkeypatch.setattr(store, "pick_rows", counted)
        cache = DashboardCache(
            tmp_path / "data", db_path=tmp_path / "cache.db", authority="sqlite", ledger_store=store
        )
        monkeypatch.setattr(picks, "ROOT", tmp_path)
        monkeypatch.setattr(picks, "_get_dashboard_cache", lambda: cache)
        read = {
            tier: picks._read_split_picks(
                [tmp_path / "data" / tier / "nba.xlsx"], {"mtime": None, "rows": []}
            )
            for tier in ("main", "flat", "main")
        }
        assert built == ["main", "flat"]
        # A tier left out earlier is still rebuilt when it is asked for, and matches a full refresh.
        cache.refresh(force=True)
        assert read == {tier: cache.read_picks(tier) for tier in ("main", "flat")}
        assert read["main"] and read["flat"]
