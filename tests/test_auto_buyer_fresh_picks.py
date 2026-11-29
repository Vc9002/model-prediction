"""The live pass evaluates the open rows as of right before it runs, not as of the full read's start.

2026-11-28: the v10 NBA picks for a 01:30Z tip were appended to the ledger at 01:15:53Z, seconds after
the cycle's full 16k-row read had started (a single SELECT, one snapshot, 15-60 s) and before its live
pass evaluated on that snapshot. The cycle saw none of them and the next scheduled look was at the tip.
``_refresh_open_cohort_picks`` re-reads the few hundred open rows after the cash check, right before the
live pass. These tests pin that ordering, the failure path, and the SQL-side retired-status filter.
"""

from __future__ import annotations

from typing import Any

import pytest
from test_auto_buyer_cohorts import (  # noqa: F401 -- _isolate is an autouse fixture
    SPREAD_V7,
    FakeExecutor,
    _cycle_harness,
    _entry,
    _isolate,
    _row,
    _state,
    decorate,
)

from model_prediction import dashboard_cache
from model_prediction.portfolio import auto_executor
from model_prediction.runtime_ledger_store import LedgerMutation, RuntimeLedgerStore
from model_prediction.runtime_paths import RuntimePaths

pytestmark = pytest.mark.usefixtures("decorate")

REAL_REFRESH = auto_executor._refresh_open_cohort_picks  # captured before conftest swaps in the identity stub


@pytest.fixture
def real_refresh(monkeypatch):
    monkeypatch.setattr(auto_executor, "_refresh_open_cohort_picks", REAL_REFRESH)


def _live_state() -> dict[str, Any]:
    return _state([_entry()], enabled=True)


def _executed_pick_ids() -> list[str]:
    return [row["pick_id"] for _, row in FakeExecutor.executed]


def test_pick_appended_during_the_full_read_is_bought_this_cycle(monkeypatch, tmp_path, real_refresh):
    old = _row(SPREAD_V7, pick_id="old", event="g1", edge="0.07", model_probability=0.58, ask=0.51)
    new = _row(SPREAD_V7, pick_id="new", event="g2", edge="0.07", model_probability=0.58, ask=0.51)
    _cycle_harness(monkeypatch, tmp_path, _live_state(), [old])
    ledger = [dict(old)]  # the canonical ledger; the stub below is the full read's stale snapshot
    monkeypatch.setattr(auto_executor, "_read_cohort_candidate_picks", lambda: [dict(old)])

    def cash_check():
        ledger.append(dict(new))  # the forecast commits the pick after the snapshot, before the live pass
        return {"status": "ok", "available_cash_usd": 1_000_000.0}

    monkeypatch.setattr(auto_executor, "_live_cash_check", cash_check)
    monkeypatch.setattr(
        dashboard_cache,
        "read_sqlite_authority_picks",
        lambda tier, status=None, **_k: [dict(r) for r in ledger if status is None or r["status"] == status],
    )
    summary = auto_executor.run_auto_buyer_cycle()
    assert sorted(_executed_pick_ids()) == ["new", "old"]
    assert summary["cohort_passes"]["live"]["cohort_matched"] == 2
    assert set(summary["phase_seconds"]) >= {"pre_picks", "picks_read", "open_refresh", "live_pass"}


def test_pick_superseded_after_the_snapshot_is_not_bought(monkeypatch, tmp_path, real_refresh):
    stale = _row(SPREAD_V7, pick_id="stale", event="g1", edge="0.07", model_probability=0.58, ask=0.51)
    _cycle_harness(monkeypatch, tmp_path, _live_state(), [stale])
    monkeypatch.setattr(auto_executor, "_read_cohort_candidate_picks", lambda: [dict(stale)])
    # The daily run superseded it (status leaves 'open') between the snapshot and the live pass.
    monkeypatch.setattr(dashboard_cache, "read_sqlite_authority_picks", lambda tier, status=None, **_k: [])
    summary = auto_executor.run_auto_buyer_cycle()
    assert FakeExecutor.executed == []
    assert FakeExecutor.constructed == 0
    assert summary["cohort_passes"]["live"]["cohort_matched"] == 0


def test_refresh_failure_blocks_the_live_pass_and_alarms(monkeypatch, tmp_path, real_refresh):
    row = _row(SPREAD_V7, pick_id="a", event="g1", edge="0.07", model_probability=0.58, ask=0.51)
    _cycle_harness(monkeypatch, tmp_path, _live_state(), [row])
    monkeypatch.setattr(auto_executor, "_read_cohort_candidate_picks", lambda: [dict(row)])

    def unreadable(tier, status=None, **_k):
        raise OSError("database is locked")

    monkeypatch.setattr(dashboard_cache, "read_sqlite_authority_picks", unreadable)
    with pytest.raises(auto_executor.LiveAutoBuyerAlarm) as raised:
        auto_executor.run_auto_buyer_cycle()
    assert FakeExecutor.executed == []
    assert [a["alarm"] for a in raised.value.alarms] == ["live_picks_unreadable"]
    assert raised.value.run_summary["cohort_passes"]["live"]["mode"] == "LIVE_BLOCKED"


def test_refresh_keeps_non_open_rows_and_replaces_open_ones(monkeypatch):
    settled = {"pick_id": "s", "status": "settled", "event_id": "e1", "selection": "home", "model_id": "m"}
    gone = {"pick_id": "g", "status": "open", "event_id": "e2", "selection": "home", "model_id": "m"}
    still = {"pick_id": "k", "status": "open", "event_id": "e3", "selection": "home", "model_id": "m", "v": 1}
    reopened = {"pick_id": "r", "status": "open", "event_id": "e4", "selection": "home", "model_id": "m"}
    stale_r = {**reopened, "status": "settled"}
    monkeypatch.setattr(
        dashboard_cache,
        "read_sqlite_authority_picks",
        lambda tier, status=None, **_k: [{**still, "v": 2}, reopened],
    )
    refreshed = REAL_REFRESH([settled, gone, still, stale_r])
    by_id = {r["pick_id"]: r for r in refreshed}
    assert set(by_id) == {"s", "k", "r"}
    assert by_id["k"]["v"] == 2
    assert by_id["r"]["status"] == "open"
    assert by_id["s"]["status"] == "settled"


# ---------------------------------------------------------------- the real ledger store


def _mutation(pick_id: str, status: str, **extra: Any) -> LedgerMutation:
    return LedgerMutation(
        pick_id=pick_id,
        operation_id=f"op-append-{pick_id}",
        ledger_tier="flat",
        sport="nba",
        event_type="append",
        created_at_utc=f"2026-11-29T01:{len(pick_id):02d}:00Z",
        event_id=f"ev-{pick_id}",
        market_type="spread",
        selection="away",
        line=-3.5,
        model_id="nba-anchor-v10",
        status=status,
        decision="CALL",
        **extra,
    )


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path))
    paths = RuntimePaths.resolve(require_external_runtime=False)
    ledger = RuntimeLedgerStore(paths)
    for pick_id, status in (
        ("open-1", "open"),
        ("open-22", "open"),
        ("done-333", "settled"),
        ("old-4444", "superseded"),
        ("gone-55555", "removed"),
        ("arch-666666", "archived"),
    ):
        assert ledger.apply(_mutation(pick_id, status))
    yield ledger
    ledger.close()


def test_sql_status_filters_match_the_python_filter(store):
    everything = store.pick_rows(tier="flat")
    retired = {"archived", "removed", "superseded"}
    expected = [r["pick_id"] for r in everything if r["status"] not in retired]
    assert [r["pick_id"] for r in store.pick_rows(tier="flat", exclude_statuses=retired)] == expected
    assert sorted(expected) == ["done-333", "open-1", "open-22"]
    assert sorted(r["pick_id"] for r in store.pick_rows(tier="flat", status="open")) == ["open-1", "open-22"]


def test_read_sqlite_authority_picks_status_open_reads_only_open_rows(store):
    paths = RuntimePaths.resolve(require_external_runtime=False)
    rows = dashboard_cache.read_sqlite_authority_picks("flat", paths=paths, status="open")
    assert sorted(r["pick_id"] for r in rows) == ["open-1", "open-22"]
    all_live = dashboard_cache.read_sqlite_authority_picks("flat", paths=paths)
    assert sorted(r["pick_id"] for r in all_live) == ["done-333", "open-1", "open-22"]
