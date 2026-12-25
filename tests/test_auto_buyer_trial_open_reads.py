"""The paper trials read only the open rows, and get what the full readers gave them.

Each trial used to load the whole Main and Flat ledgers (37,000 rows) on every five-minute buyer
cycle to find a few hundred open ones. The open-row read has to return the same rows, values and
order: a trial prices a game from the first row it meets, and an open-row SQL read ties rows that
share a ``created_at_utc`` differently from a full read.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from model_prediction.dashboard_cache import DashboardCache, read_sqlite_authority_picks
from model_prediction.portfolio import auto_executor
from model_prediction.portfolio import nba_ml_v6_paper_trial as nba_trial
from model_prediction.portfolio import ncaab_paper_trial as ncaab_trial
from model_prediction.runtime_ledger_store import LedgerMutation, RuntimeLedgerStore
from model_prediction.runtime_paths import RuntimePaths

TIED = "2026-11-29T01:00:00Z"

# (pick_id, sport, status, created_at_utc, event_id), in insertion order. The tied rows go in against
# both sport order and event-id order, and one has no event id, which the open-row SQL reads apart.
ROWS = (
    ("z-no-event", "ncaab", "open", TIED, None),
    ("y-ncaab", "ncaab", "open", TIED, "ev-9"),
    ("x-ncaab", "ncaab", "open", TIED, "ev-1"),
    ("w-nba", "nba", "open", TIED, "ev-8"),
    ("v-mlb", "mlb", "open", TIED, "ev-7"),
    ("u-settled", "nba", "settled", TIED, "ev-6"),
    ("t-retired", "nba", "superseded", TIED, "ev-5"),
    ("s-early", "ncaab", "open", "2026-11-28T01:00:00Z", "ev-4"),
)


def _add(store: RuntimeLedgerStore, tier: str, pick_id: str, sport: str, status: str, at: str, event) -> None:
    assert store.apply(
        LedgerMutation(
            pick_id=f"{tier}-{pick_id}",
            operation_id=f"op-{tier}-{pick_id}",
            ledger_tier=tier,
            sport=sport,
            event_type="append",
            created_at_utc=at,
            event_id=event,
            market_type="spread",
            selection="away",
            line=-3.5,
            model_id="ncaab-spread-v6",
            status=status,
            decision="CALL",
        )
    )


@pytest.fixture
def full_rows(tmp_path, monkeypatch) -> list[dict[str, Any]]:
    """A temp SQLite ledger, and its rows as the trials' old readers (the dashboard cache) list them."""
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_PREDICTION_LEDGER_AUTHORITY", "sqlite")
    store = RuntimeLedgerStore(RuntimePaths.resolve(require_external_runtime=False))
    try:
        for tier in ("main", "flat"):
            for row in ROWS:
                _add(store, tier, *row)
        cache = DashboardCache(tmp_path / "data", db_path=tmp_path / "cache.db", ledger_store=store)
        cache.refresh()
        return cache.read_picks("main") + cache.read_picks("flat")
    finally:
        store.close()


def _must_not_read() -> list[dict[str, Any]]:
    raise AssertionError("the full ledgers were read")


def _open(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("status") == "open"]


def test_open_read_matches_the_full_readers_rows_and_order(full_rows):
    rows = auto_executor.read_open_trial_picks(_must_not_read)
    assert rows == _open(full_rows)
    assert [list(row) for row in rows] == [list(row) for row in _open(full_rows)]
    assert len(rows) == 12


@pytest.mark.parametrize("legacy_id", [False, True])
def test_open_read_orders_by_the_records_own_time_not_the_payloads(tmp_path, monkeypatch, legacy_id):
    """A row whose saved decision carries a later time than its record keeps the record's place."""
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_PREDICTION_LEDGER_AUTHORITY", "sqlite")
    store = RuntimeLedgerStore(RuntimePaths.resolve(require_external_runtime=False))
    try:
        for pick_id, column_time, payload_time in (
            ("a", "2026-11-29T10:00:00Z", "2026-11-29T12:00:00Z"),
            ("b", "2026-11-29T11:00:00Z", "2026-11-29T11:00:00Z"),
        ):
            assert store.apply(
                LedgerMutation(
                    pick_id=pick_id,
                    operation_id=f"op-{pick_id}",
                    ledger_tier="main",
                    sport="ncaab",
                    event_type="append",
                    created_at_utc=column_time,
                    event_id=f"ev-{pick_id}",
                    market_type="spread",
                    selection="away",
                    line=-3.5,
                    model_id="ncaab-spread-v6",
                    decision_payload={
                        "pick_id": f"legacy-{pick_id}" if legacy_id else pick_id,
                        "created_at_utc": payload_time,
                    },
                )
            )
        cache = DashboardCache(tmp_path / "data", db_path=tmp_path / "cache.db", ledger_store=store)
        cache.refresh()
        full = cache.read_picks("main")
    finally:
        store.close()
    real_records = RuntimeLedgerStore.records
    reads = []

    def count_records(self, **kwargs):
        reads.append(kwargs["tier"])
        return real_records(self, **kwargs)

    monkeypatch.setattr(RuntimeLedgerStore, "records", count_records)
    rows = read_sqlite_authority_picks("main", status="open", full_read_order=True)
    assert [row["pick_id"] for row in full] == (["legacy-a", "legacy-b"] if legacy_id else ["a", "b"])
    assert rows == full
    assert rows[0]["created_at_utc"] == "2026-11-29T12:00:00Z"
    assert reads == ["main"]


@pytest.mark.parametrize("authority", ["xlsx", "sqlite"])
def test_the_full_readers_stay_the_source_without_a_canonical_ledger(tmp_path, monkeypatch, authority):
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path / "empty"))
    monkeypatch.setenv("MODEL_PREDICTION_LEDGER_AUTHORITY", authority)
    listed = [{"pick_id": "a", "status": "open"}, {"pick_id": "b", "status": "settled"}]
    assert auto_executor.read_open_trial_picks(lambda: listed) == [listed[0]]


def _trial_setup(module, tmp_path, monkeypatch, settings_name: str, settings: dict[str, Any]) -> None:
    (tmp_path / settings_name).write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr(module, "PAPER_AUTO_BUYER_DATA_ROOT", tmp_path / "paper_auto_buyer")
    monkeypatch.setattr(module, "read_picks", _must_not_read)
    monkeypatch.setattr(module, "read_flat_picks", _must_not_read)
    monkeypatch.setattr(
        module,
        "load_auto_buyer_state",
        lambda: {"enabled": True, "max_event_lookahead_hours": 1.0, "unit_value_usd": 5.0},
    )


def test_ncaab_trial_does_not_load_the_full_ledgers(full_rows, tmp_path, monkeypatch):
    _trial_setup(
        ncaab_trial,
        tmp_path,
        monkeypatch,
        "auto_buyer_ncaab_spread_paper_trial.json",
        {
            "enabled": True,
            "model_id": "ncaab-spread-v6",
            "market_type": "spread",
            "min_saved_edge": 0.05,
            "max_saved_edge_exclusive": 0.08,
        },
    )
    monkeypatch.setattr(ncaab_trial, "settle_auto_buyer_ledger", lambda **_: None)
    monkeypatch.setattr(ncaab_trial, "capture_unmapped_cohort_markets", lambda picks, root: 0)
    monkeypatch.setattr(
        ncaab_trial,
        "AutoPolymarketBuyer",
        lambda **_: SimpleNamespace(evaluate_and_execute=lambda picks: SimpleNamespace(dry_run_orders=[])),
    )
    assert ncaab_trial.run_ncaab_spread_paper_trial()["status"] == "paper"


def test_nba_trial_does_not_load_the_full_ledgers(full_rows, tmp_path, monkeypatch):
    _trial_setup(
        nba_trial,
        tmp_path,
        monkeypatch,
        nba_trial.SETTINGS_FILE_NAME,
        {"enabled": True, "model_id": nba_trial.TRIAL_MODEL_ID, "market_type": "moneyline"},
    )
    monkeypatch.setattr(nba_trial, "settle_paper_if_due", lambda *_: None)
    seen: list[dict[str, Any]] = []

    def capture(rows, **_):
        seen.extend(rows)
        return []

    monkeypatch.setattr(nba_trial, "_template_games", capture)
    assert nba_trial.run_nba_ml_v6_paper_trial()["status"] == "paper"
    assert seen == _open(full_rows)
