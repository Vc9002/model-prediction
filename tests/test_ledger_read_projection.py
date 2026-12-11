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
