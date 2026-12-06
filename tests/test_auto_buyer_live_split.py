"""``live_pass_split``: the live cohort pass in its own worker, lock and lease (quick 261128-lpw).

Off (the default): the full worker runs the live pass exactly as before and the live worker exits 0 at
once. On (the boolean true plus a ``cohorts`` key): the full worker, the daily job and the dashboard
skip the live pass and the live reconcile, the live worker runs only the live pass under
``auto_buyer_live.lock``, and every live-ledger writer takes that lock so two processes can never write
the ledger or buy the same pick.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from test_auto_buyer_cohorts import (  # noqa: F401 -- _isolate is an autouse fixture
    SPREAD_V7,
    TOTAL_V6,
    FakeExecutor,
    _cycle_harness,
    _entry,
    _isolate,
    _row,
    _state,
    decorate,
)

from model_prediction import auto_buyer_live_worker, auto_buyer_lock, dashboard_cache
from model_prediction.auto_buyer_split import (
    COHORTS_STATE_KEY,
    LIVE_PASS_SPLIT_STATE_KEY,
    live_pass_split_active,
    live_pass_split_problem,
    live_pass_split_requested,
    read_live_pass_split_file,
)
from model_prediction.daily_lock import acquire_lock, release_lock
from model_prediction.portfolio import auto_executor

pytestmark = pytest.mark.usefixtures("decorate")

REAL_REFRESH = auto_executor._refresh_open_cohort_picks  # captured before conftest swaps in the identity stub


@pytest.fixture
def real_refresh(monkeypatch):
    monkeypatch.setattr(auto_executor, "_refresh_open_cohort_picks", REAL_REFRESH)


def _split_state(on: Any = True, cohorts: Any = None) -> dict[str, Any]:
    state = _state([_entry()] if cohorts is None else cohorts, enabled=True)
    state[LIVE_PASS_SPLIT_STATE_KEY] = on
    return state


def _paper_twin_cohorts() -> list[dict[str, Any]]:
    """One live cohort and one paper cohort, so a cycle has something to do in both books."""
    return [_entry(), _entry(model_id=TOTAL_V6, market="total", max_saved_edge_exclusive=0.08, mode="paper")]


def _rows() -> list[dict[str, Any]]:
    return [
        _row(SPREAD_V7, pick_id="live-pick", event="g1", edge="0.07", model_probability=0.58, ask=0.51),
        _row(
            TOTAL_V6,
            pick_id="paper-pick",
            event="g2",
            market="total",
            edge="0.06",
            model_probability=0.58,
            ask=0.51,
        ),
    ]


def _open_rows(monkeypatch, rows: list[dict[str, Any]]) -> None:
    """The open-picks read the live role uses (the full read is stubbed by the harness)."""
    monkeypatch.setattr(
        dashboard_cache,
        "read_sqlite_authority_picks",
        lambda tier, status=None, **_k: [dict(r) for r in rows if status is None or r["status"] == status],
    )


def _capture_state_writes(monkeypatch) -> list[dict[str, Any]]:
    owned: list[dict[str, Any]] = []
    monkeypatch.setattr(
        auto_executor, "_update_auto_buyer_state", lambda updates: owned.append(dict(updates))
    )
    return owned


def _live_ids() -> list[str]:
    return [row["pick_id"] for _, row in FakeExecutor.executed]


# ---------------------------------------------------------------- the predicate


def test_cohorts_key_matches_the_executors():
    assert COHORTS_STATE_KEY == auto_executor.COHORTS_STATE_KEY


@pytest.mark.parametrize("value", ["true", "True", 1, 1.0, "yes", None, [], {}, 0, False])
def test_only_the_boolean_true_requests_the_split(value):
    state = {"enabled": True, "cohorts": [], LIVE_PASS_SPLIT_STATE_KEY: value}
    assert live_pass_split_requested(state) is False
    assert live_pass_split_active(state) is False


def test_split_needs_a_cohorts_key_and_says_why_when_it_has_none():
    ungoverned = {"enabled": True, "mode": "live", LIVE_PASS_SPLIT_STATE_KEY: True}
    assert live_pass_split_requested(ungoverned) is True
    assert live_pass_split_active(ungoverned) is False
    assert "no cohorts key" in (live_pass_split_problem(ungoverned) or "")
    # An empty or malformed cohorts value still governs (any key at all), like the cycle's own rule.
    assert live_pass_split_active({"cohorts": [], LIVE_PASS_SPLIT_STATE_KEY: True}) is True
    assert live_pass_split_active({"cohorts": "bad", LIVE_PASS_SPLIT_STATE_KEY: True}) is True
    assert live_pass_split_problem({"cohorts": [], LIVE_PASS_SPLIT_STATE_KEY: True}) is None
    assert live_pass_split_problem({}) is None
    assert "must be true or false" in (live_pass_split_problem({LIVE_PASS_SPLIT_STATE_KEY: "true"}) or "")


def test_status_surfaces_report_the_mode_and_do_not_break(monkeypatch):
    for state, requested, active in (
        (_split_state(True), True, True),
        (_split_state("true"), False, False),
        ({k: v for k, v in _split_state(True).items() if k != COHORTS_STATE_KEY}, True, False),
    ):
        monkeypatch.setattr(auto_executor, "load_auto_buyer_state", lambda state=state: dict(state))
        status = auto_executor.auto_buyer_status()
        assert status[LIVE_PASS_SPLIT_STATE_KEY] is requested
        assert status["live_pass_split_active"] is active
    assert auto_executor.auto_buyer_status()["live_pass_split_problem"] is not None  # the no-cohorts case


def test_daily_defers_its_reconcile_to_the_cycle_only_when_the_cycle_still_does_it():
    off = _split_state(False)
    on = _split_state(True)
    assert auto_executor.auto_buyer_cycle_manages_live_book(off) is True  # live cohort, live on
    assert auto_executor.auto_buyer_cycle_manages_live_book(on) is False  # the daily job does 11b itself


# ---------------------------------------------------------------- the cycle roles


def test_split_off_the_full_cycle_runs_the_live_pass_as_before(monkeypatch, tmp_path):
    calls = _cycle_harness(monkeypatch, tmp_path, _split_state(False, _paper_twin_cohorts()), _rows())
    summary = auto_executor.run_auto_buyer_cycle()
    assert summary["cycle_role"] == "full"
    assert summary["live_pass_split_active"] is False
    assert _live_ids() == ["live-pick"]
    assert summary["cohort_passes"]["live"]["mode"] == "LIVE_EXECUTION"
    assert "paper" in summary["cohort_passes"]
    assert calls["reconciled"] == [1]
    assert calls["cohort_reads"] == [1]
    assert None in calls["settled"]  # the live book is settled (data_root None) as before


def test_split_on_the_full_cycle_skips_the_live_pass_but_runs_paper(monkeypatch, tmp_path, real_refresh):
    calls = _cycle_harness(monkeypatch, tmp_path, _split_state(True, _paper_twin_cohorts()), _rows())
    _open_rows(monkeypatch, _rows())
    summary = auto_executor.run_auto_buyer_cycle(forecast_date="2026-11-28")
    assert summary["cycle_role"] == "paper"
    assert summary["live_pass_split_active"] is True
    assert FakeExecutor.executed == []  # nothing live
    assert FakeExecutor.constructed == 0  # no executor at all: no cash check, no positions read
    assert "live" not in summary["cohort_passes"]  # no live row (and so no live skip records)
    paper = summary["cohort_passes"]["paper"]
    assert paper["mode"] == "PAPER_TRADING"
    assert paper["orders_count"] == 1  # the paper cohort still buys paper
    assert calls["reconciled"] == []  # the live worker reconciles, never the full worker
    assert calls["cohort_reads"] == []  # the paper book reads open rows only (2026-12-05)
    # It still settles the live book, under the live lock (the live worker never settles).
    assert None in calls["settled"]
    assert summary["reconciliation"] == {"status": "settled_live_book_only"}


def test_split_on_the_full_cycle_leaves_the_live_ledger_flags_to_the_live_worker(monkeypatch, tmp_path):
    _cycle_harness(monkeypatch, tmp_path, _split_state(True, _paper_twin_cohorts()), _rows())
    claimed: list[Any] = []
    monkeypatch.setattr(
        "model_prediction.portfolio.auto_buyer_ledger.claim_unalarmed_ledger_flags",
        lambda root: claimed.append(root) or {},
    )
    auto_executor.run_auto_buyer_cycle()
    assert claimed == []
    _cycle_harness(monkeypatch, tmp_path, _split_state(False, _paper_twin_cohorts()), _rows())
    auto_executor.run_auto_buyer_cycle()
    assert claimed == [tmp_path]  # unsplit, the single worker claims as before


def test_live_role_runs_only_the_live_pass(monkeypatch, tmp_path, real_refresh):
    cohorts = _paper_twin_cohorts()
    calls = _cycle_harness(monkeypatch, tmp_path, _split_state(True, cohorts), _rows())
    _open_rows(monkeypatch, _rows())
    owned = _capture_state_writes(monkeypatch)
    summary = auto_executor.run_auto_buyer_cycle(role="live")
    assert summary["cycle_role"] == "live"
    assert _live_ids() == ["live-pick"]
    assert list(summary["cohort_passes"]) == ["live"]  # no paper pass, no twins
    assert summary["cohort_passes"]["live"]["mode"] == "LIVE_EXECUTION"
    assert calls["cohort_reads"] == []  # no 16k-row read: only the open rows
    assert calls["reconciled"] == [1]  # reconcile of the live book's resting orders
    assert calls["settled"] == []  # no settle at all (paper nor live): that is the full worker's
    assert all(c.cohorts and c.mode == "live" for c in calls["configs"])  # only the live pass evaluated
    assert not (tmp_path / "paper_auto_buyer").exists()  # no paper fill was recorded
    # Own state key, never `last_run` or `last_daily_date`; own history rows (live pass only).
    assert list(owned[-1]) == ["last_live_run"]
    passes = [summary_row.get("pass") for summary_row, _ in calls["history"]]
    assert passes == ["cohort_live"]


def test_live_role_caps_the_slate_capture_so_the_run_stays_short(monkeypatch, tmp_path, real_refresh):
    calls = _cycle_harness(monkeypatch, tmp_path, _split_state(True), _rows()[:1])
    _open_rows(monkeypatch, _rows()[:1])
    _capture_state_writes(monkeypatch)
    auto_executor.run_auto_buyer_cycle(role="live")
    assert [c.capture_max_seconds for c in calls["configs"]] == [auto_executor.LIVE_ROLE_CAPTURE_MAX_SECONDS]
    calls = _cycle_harness(monkeypatch, tmp_path, _split_state(False), _rows()[:1])
    auto_executor.run_auto_buyer_cycle()
    assert {c.capture_max_seconds for c in calls["configs"]} == {None}  # the full worker is unchanged


def test_live_role_refuses_when_the_split_is_off(monkeypatch, tmp_path, real_refresh):
    calls = _cycle_harness(monkeypatch, tmp_path, _split_state(False), _rows())
    _open_rows(monkeypatch, _rows())
    owned = _capture_state_writes(monkeypatch)
    summary = auto_executor.run_auto_buyer_cycle(role="live")
    assert summary["status"] == "skipped"
    assert summary["reason"] == "live_pass_split_off"
    assert FakeExecutor.executed == []
    assert FakeExecutor.constructed == 0
    assert calls["reconciled"] == [] and calls["settled"] == [] and calls["history"] == [] and owned == []


def test_live_role_honors_the_master_and_live_switches_with_the_same_code(
    monkeypatch, tmp_path, real_refresh
):
    for edit in ({"enabled": False}, {"live_enabled": False}):
        state = {**_split_state(True), **edit}
        _cycle_harness(monkeypatch, tmp_path, state, _rows())
        _open_rows(monkeypatch, _rows())
        _capture_state_writes(monkeypatch)
        FakeExecutor.executed.clear()
        summary = auto_executor.run_auto_buyer_cycle(role="live")
        assert FakeExecutor.executed == [], edit
        assert summary["cohort_passes"]["live"]["mode"] == "LIVE_DISABLED", edit


def test_live_role_refuses_and_alarms_on_a_missing_dollar_cap(monkeypatch, tmp_path, real_refresh):
    _cycle_harness(monkeypatch, tmp_path, {**_split_state(True), "max_game_stake_usd": -1.0}, _rows())
    _open_rows(monkeypatch, _rows())
    _capture_state_writes(monkeypatch)
    with pytest.raises(auto_executor.LiveAutoBuyerAlarm) as raised:
        auto_executor.run_auto_buyer_cycle(role="live")
    assert FakeExecutor.executed == []
    assert [a["alarm"] for a in raised.value.alarms] == ["live_caps_invalid"]


def test_live_role_loss_stop_blocks_buys(monkeypatch, tmp_path, real_refresh):
    _cycle_harness(monkeypatch, tmp_path, _split_state(True), _rows())
    _open_rows(monkeypatch, _rows())
    _capture_state_writes(monkeypatch)
    monkeypatch.setattr(auto_executor, "_today_auto_buyer_totals", lambda *_a, **_k: (0.0, -300.0))
    summary = auto_executor.run_auto_buyer_cycle(role="live")
    assert FakeExecutor.executed == []
    assert summary["cohort_passes"]["live"]["rejected_daily_loss_breaker"] >= 1


def test_live_role_preview_places_nothing_and_ignores_the_flag(monkeypatch, tmp_path, real_refresh):
    calls = _cycle_harness(monkeypatch, tmp_path, _split_state(False), _rows())
    _open_rows(monkeypatch, _rows())
    owned = _capture_state_writes(monkeypatch)
    summary = auto_executor.run_auto_buyer_cycle(preview=True, role="live")
    assert summary["mode"] == "PREVIEW"
    assert summary["cohort_passes"]["live"]["mode"] == "LIVE_PREVIEW"
    assert FakeExecutor.executed == [] and FakeExecutor.constructed == 0
    assert calls["reconciled"] == [] and calls["history"] == [] and owned == []


def test_unknown_role_is_refused(monkeypatch, tmp_path):
    _cycle_harness(monkeypatch, tmp_path, _split_state(True), _rows())
    with pytest.raises(ValueError, match="unknown auto-buyer cycle role"):
        auto_executor.run_auto_buyer_cycle(role="both")


# ---------------------------------------------------------------- locks


def _hold(path: Path):
    handle = acquire_lock(path)
    assert handle is not None
    return handle


def test_a_held_live_lock_stops_a_second_live_run(monkeypatch, tmp_path):
    """The full cycle (split off) takes the live lock for its whole run, so it cannot overlap the live
    worker: a flag flip mid-cycle cannot let both buy."""
    _cycle_harness(monkeypatch, tmp_path, _split_state(False), _rows())
    monkeypatch.setattr(auto_executor, "AUTO_BUYER_LIVE_LOCK_SETTLE_WAIT_SECONDS", 0.05)
    held = _hold(auto_executor._live_book_lock_path())
    try:
        summary = auto_executor.run_auto_buyer_cycle()
    finally:
        release_lock(held)
    assert summary["status"] == "skipped" and summary["reason"] == "live_book_lock_busy"
    assert FakeExecutor.executed == []
    # Released: the next full cycle runs and takes it again.
    assert auto_executor.run_auto_buyer_cycle()["cycle_role"] == "full"
    probe = acquire_lock(auto_executor._live_book_lock_path())
    assert probe is not None  # the cycle released it
    release_lock(probe)


def test_the_full_cycle_skips_the_live_settle_while_the_live_worker_holds_the_lock(
    monkeypatch, tmp_path, real_refresh
):
    calls = _cycle_harness(monkeypatch, tmp_path, _split_state(True, _paper_twin_cohorts()), _rows())
    _open_rows(monkeypatch, _rows())
    monkeypatch.setattr(auto_executor, "AUTO_BUYER_LIVE_LOCK_SETTLE_WAIT_SECONDS", 0.05)
    held = _hold(auto_executor._live_book_lock_path())
    try:
        summary = auto_executor.run_auto_buyer_cycle()
    finally:
        release_lock(held)
    assert summary["reconciliation"] == {"status": "skipped", "reason": "live_book_lock_busy"}
    assert None not in calls["settled"]  # the live ledger was not touched
    assert summary["cohort_passes"]["paper"]["orders_count"] == 1  # paper work was not held up


def test_no_double_buy_when_both_workers_see_the_same_open_pick(monkeypatch, tmp_path, real_refresh):
    """A flag flip between runs: the full worker buys the pick (split off), then the live worker sees the
    same open row. The bought-index reads the ledger the first run wrote, so the second buys nothing."""
    pick = _rows()[:1]
    _cycle_harness(monkeypatch, tmp_path, _split_state(False), pick)
    _open_rows(monkeypatch, pick)
    _capture_state_writes(monkeypatch)
    ledger = tmp_path / "auto_buyer_ledger.jsonl"
    monkeypatch.setattr(
        auto_executor.AutoPolymarketBuyer, "__init__", _bind_data_root(tmp_path), raising=True
    )
    first = auto_executor.run_auto_buyer_cycle()
    assert _live_ids() == ["live-pick"]
    assert first["cohort_passes"]["live"]["mode"] == "LIVE_EXECUTION"
    assert ledger.exists(), "the first run must have recorded the order the second run dedups against"
    _cycle_harness(monkeypatch, tmp_path, _split_state(True), pick)
    _open_rows(monkeypatch, pick)
    _capture_state_writes(monkeypatch)
    second = auto_executor.run_auto_buyer_cycle(role="live")
    assert _live_ids() == ["live-pick"]  # still one order
    assert second["cohort_passes"]["live"]["rejected_dedup"] >= 1


def _bind_data_root(root: Path):
    original = auto_executor.AutoPolymarketBuyer.__init__

    def init(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("data_root", root)
        original(self, *args, **kwargs)

    return init


# ---------------------------------------------------------------- the worker


def _worker_env(monkeypatch, tmp_path, state: dict[str, Any] | None) -> Path:
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setattr(auto_buyer_live_worker, "enable_background_priority", lambda: None)
    if state is not None:
        (tmp_path / "auto_buyer_state.json").write_text(json.dumps(state), encoding="utf-8")
    return tmp_path / "locks" / auto_buyer_lock.AUTO_BUYER_LIVE_LOCK_NAME


def test_worker_exits_zero_without_taking_the_lock_when_the_split_is_off(monkeypatch, tmp_path, capsys):
    lock_path = _worker_env(monkeypatch, tmp_path, _split_state(False))
    ran: list[Any] = []
    monkeypatch.setattr(auto_executor, "run_auto_buyer_cycle", lambda **k: ran.append(k) or {})
    assert auto_buyer_live_worker.main([]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["status"] == "idle" and out["reason"] == "live_pass_split_off"
    assert ran == []
    assert not lock_path.exists()


@pytest.mark.parametrize("state", [None, "garbage", _split_state("true")])
def test_worker_treats_an_unreadable_or_non_boolean_flag_as_off(monkeypatch, tmp_path, capsys, state):
    _worker_env(monkeypatch, tmp_path, None)
    if state == "garbage":
        (tmp_path / "auto_buyer_state.json").write_text("{not json", encoding="utf-8")
    elif state is not None:
        (tmp_path / "auto_buyer_state.json").write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(auto_executor, "run_auto_buyer_cycle", lambda **k: pytest.fail("must not run"))
    assert auto_buyer_live_worker.main([]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["status"] == "idle"


def test_worker_runs_the_live_role_under_its_own_lock_when_the_split_is_on(monkeypatch, tmp_path, capsys):
    lock_path = _worker_env(monkeypatch, tmp_path, _split_state(True))
    seen: dict[str, Any] = {}

    def fake_cycle(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        probe = acquire_lock(lock_path)  # the worker must be holding it right now
        seen["lock_was_held"] = probe is None
        release_lock(probe)
        return {"mode": "LIVE_EXECUTION", "orders_count": 0}

    monkeypatch.setattr(auto_executor, "run_auto_buyer_cycle", fake_cycle)
    assert auto_buyer_live_worker.main([]) == 0
    assert seen["role"] == "live" and seen["lock_was_held"] is True
    probe = acquire_lock(lock_path)
    assert probe is not None  # released on exit
    release_lock(probe)
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["status"] == "ok"


def test_worker_exits_75_when_the_live_lock_stays_held(monkeypatch, tmp_path, capsys):
    lock_path = _worker_env(monkeypatch, tmp_path, _split_state(True))
    monkeypatch.setattr(auto_buyer_live_worker, "LOCK_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(auto_executor, "run_auto_buyer_cycle", lambda **k: pytest.fail("must not run"))
    held = _hold(lock_path)
    try:
        assert auto_buyer_live_worker.main([]) == auto_buyer_lock.LOCK_BUSY_EXIT
    finally:
        release_lock(held)
    assert (
        json.loads(capsys.readouterr().out.strip().splitlines()[-1])["reason"] == "AUTO_BUYER_LIVE_LOCK_BUSY"
    )


def test_worker_never_takes_the_full_workers_lock(monkeypatch, tmp_path):
    """A paper cycle can hold auto_buyer.lock for 15 minutes; the live worker must not wait on it."""
    _worker_env(monkeypatch, tmp_path, _split_state(True))
    full_lock = _hold(tmp_path / "locks" / auto_buyer_lock.AUTO_BUYER_LOCK_NAME)
    monkeypatch.setattr(auto_executor, "run_auto_buyer_cycle", lambda **k: {"mode": "LIVE_EXECUTION"})
    try:
        assert auto_buyer_live_worker.main([]) == 0
    finally:
        release_lock(full_lock)


def test_worker_fails_the_run_on_a_live_alarm_and_on_a_cycle_error(monkeypatch, tmp_path, capsys):
    _worker_env(monkeypatch, tmp_path, _split_state(True))

    def alarm(**_k: Any) -> dict[str, Any]:
        raise auto_executor.LiveAutoBuyerAlarm(
            "live auto-buyer alarm: x", run_summary={}, alarms=[{"alarm": "x"}]
        )

    monkeypatch.setattr(auto_executor, "run_auto_buyer_cycle", alarm)
    assert auto_buyer_live_worker.main([]) == 1
    monkeypatch.setattr(
        auto_executor, "run_auto_buyer_cycle", lambda **k: (_ for _ in ()).throw(RuntimeError("x"))
    )
    assert auto_buyer_live_worker.main([]) == 1


def test_read_live_pass_split_file(tmp_path):
    path = tmp_path / "s.json"
    assert read_live_pass_split_file(path) is False
    path.write_text(json.dumps(_split_state(True)), encoding="utf-8")
    assert read_live_pass_split_file(path) is True
    path.write_text(json.dumps(_split_state(False)), encoding="utf-8")
    assert read_live_pass_split_file(path) is False


# ---------------------------------------------------------------- every other live-ledger writer


def test_cli_settle_skips_while_the_live_worker_holds_the_ledger(monkeypatch, tmp_path):
    from model_prediction.cli import settle

    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setattr(auto_buyer_lock, "AUTO_BUYER_LIVE_LOCK_SETTLE_WAIT_SECONDS", 0.05)
    ledger_calls: list[str] = []
    monkeypatch.setattr(
        "model_prediction.portfolio.auto_buyer_ledger.reconcile_pending_auto_buyer_fallbacks",
        lambda *a, **k: ledger_calls.append("reconcile") or {},
    )
    monkeypatch.setattr(
        "model_prediction.portfolio.auto_buyer_ledger.settle_auto_buyer_ledger",
        lambda *a, **k: ledger_calls.append("settle") or {},
    )
    held = _hold(tmp_path / "locks" / auto_buyer_lock.AUTO_BUYER_LIVE_LOCK_NAME)
    try:
        out = settle._settle_auto_buyer_books(tmp_path)
    finally:
        release_lock(held)
    assert out["auto_buyer_settlement"]["reason"] == "live_book_lock_busy"
    assert ledger_calls == []
    settle._settle_auto_buyer_books(tmp_path)
    assert ledger_calls == ["reconcile", "settle"]


def test_daily_steps_skip_their_live_ledger_writes_while_the_live_worker_holds_it(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from model_prediction.cli import daily

    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.delenv("MODEL_PREDICTION_SKIP_AUTO_BUYER", raising=False)
    monkeypatch.setattr(daily, "AUTO_BUYER_LIVE_LOCK_SETTLE_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(daily, "_auto_buyer_cycle_owns_live_reconcile", lambda: False)
    monkeypatch.setattr(daily, "_auto_buyer_is_decoupled", lambda: True)
    monkeypatch.setattr(daily, "_daily_cancels_all_resting", lambda: False)
    ledger_calls: list[str] = []
    monkeypatch.setattr(
        "model_prediction.portfolio.auto_buyer_ledger.reconcile_pending_auto_buyer_fallbacks",
        lambda *a, **k: ledger_calls.append("reconcile") or {},
    )
    monkeypatch.setattr(
        "model_prediction.portfolio.auto_buyer_ledger.settle_auto_buyer_ledger",
        lambda *a, **k: ledger_calls.append("settle") or {},
    )
    args = SimpleNamespace(skip_settlement=False, date="2026-11-28")
    held = _hold(tmp_path / "locks" / auto_buyer_lock.AUTO_BUYER_LIVE_LOCK_NAME)
    try:
        settle_result, _buy, reconcile_result = daily._run_auto_buyer_steps(
            args, tmp_path, lambda _name: None
        )
    finally:
        release_lock(held)
    assert settle_result["reason"] == "live_book_lock_busy"
    assert reconcile_result["reason"] == "live_book_lock_busy"
    assert ledger_calls == []
    daily._run_auto_buyer_steps(args, tmp_path, lambda _name: None)
    assert ledger_calls == ["reconcile", "settle", "reconcile"]


def test_live_lock_is_a_different_file_from_the_full_workers():
    assert auto_buyer_lock.AUTO_BUYER_LIVE_LOCK_NAME != auto_buyer_lock.AUTO_BUYER_LOCK_NAME
    assert auto_buyer_lock.auto_buyer_live_lock_path().name == "auto_buyer_live.lock"


# ---------------------------------------------------------------- supervisor, health, task registration

ROOT = Path(__file__).resolve().parents[1]


def test_supervisor_knows_the_live_worker_and_gives_it_room_for_its_lock_wait_and_orders():
    from model_prediction.run_supervisor import DEFAULT_WORKER_TIMEOUTS, WORKERS

    assert WORKERS["auto-buyer-live"][-1] == "model_prediction.auto_buyer_live_worker"
    # Lock wait + a capped capture + up to ten orders at ~47 s each must fit before the supervisor kills it
    # (a kill mid-submit leaves a submit_unknown order).
    budget = (
        auto_buyer_live_worker.LOCK_WAIT_SECONDS + auto_executor.LIVE_ROLE_CAPTURE_MAX_SECONDS + 10 * 47.0
    )
    assert DEFAULT_WORKER_TIMEOUTS["auto-buyer-live"] > budget
    assert auto_buyer_live_worker.WORKER_TIMEOUT_SECONDS == DEFAULT_WORKER_TIMEOUTS["auto-buyer-live"]
    # The worker waits longer than the longest holder it meets (the full worker's ~32 s live settle).
    assert auto_buyer_lock.AUTO_BUYER_LIVE_LOCK_WORKER_WAIT_SECONDS > 40.0


def test_health_does_not_flag_an_unregistered_live_worker_until_the_split_is_on(tmp_path):
    from test_system_health import _make_repo, _seed_prediction_state, _seed_successful_run

    from model_prediction.run_supervisor import WORKERS
    from model_prediction.system_health import system_health

    repo = _make_repo(tmp_path)
    for worker in WORKERS:
        if worker != "auto-buyer-live":
            _seed_successful_run(repo, worker)
    _seed_prediction_state(repo, minutes_ago=5)
    state_path = repo / "data" / "auto_buyer_state.json"
    state_path.write_text(json.dumps(_split_state(False)), encoding="utf-8")
    report = system_health(repo_root=repo, runtime_root=repo / "data")
    assert not [r for r in report["reasons"] if "auto-buyer-live" in r], report["reasons"]
    assert report["checks"]["runs"]["auto-buyer-live"] == {"latest": None}

    state_path.write_text(json.dumps(_split_state(True)), encoding="utf-8")
    report = system_health(repo_root=repo, runtime_root=repo / "data")
    assert report["status"] == "DOWN"
    assert any("auto-buyer-live" in r and "live_pass_split" in r for r in report["reasons"]), report[
        "reasons"
    ]
    _seed_successful_run(repo, "auto-buyer-live")
    report = system_health(repo_root=repo, runtime_root=repo / "data")
    assert not [r for r in report["reasons"] if "auto-buyer-live" in r], report["reasons"]


def test_health_has_a_skip_escalation_for_the_live_worker():
    from model_prediction.system_health import _SKIP_ESCALATION

    assert "auto-buyer-live" in _SKIP_ESCALATION


def test_windows_task_script_registers_the_live_worker_every_two_minutes():
    import re

    script = (ROOT / "scripts" / "register_windows_tasks.ps1").read_text(encoding="utf-8")
    assert re.search(
        r"Register-WorkerTask 'ModelPrediction-AutoBuyerLive' 'auto-buyer-live' \$autoBuyerLiveTrigger",
        script,
    )
    block = script[script.index("$autoBuyerLiveTrigger = ") :]
    assert "-Daily -At '08:00'" in block.splitlines()[0]
    assert "-RepetitionInterval (New-TimeSpan -Minutes 2)" in block.splitlines()[1]
    assert "-RepetitionDuration (New-TimeSpan -Hours 18)" in block.splitlines()[1]
    # The full worker keeps its 5-minute cadence: it still settles, buys paper and captures.
    assert "-RepetitionInterval (New-TimeSpan -Minutes 5)" in script


def test_standalone_registration_script_registers_only_the_live_worker():
    import re

    snippet = (ROOT / "scripts" / "register_auto_buyer_live_task.ps1").read_text(encoding="utf-8")
    assert len(re.findall(r"(?<!Un)Register-ScheduledTask ", snippet)) == 1
    assert "$NewTaskName = 'ModelPrediction-AutoBuyerLive'" in snippet
    assert "run auto-buyer-live" in snippet
    assert "Get-ScheduledTask -TaskName 'ModelPrediction-AutoBuyer'" in snippet
    assert "Start-ScheduledTask" not in snippet
    assert "Unregister-ScheduledTask" not in snippet
    assert "-Force" in snippet
    assert "$settings.Enabled = $true" in snippet
    assert "IsInRole" in snippet and snippet.index("IsInRole") < snippet.index(
        "Register-ScheduledTask -TaskName"
    )


def test_module_runs_as_a_script_entry_point():
    assert hasattr(auto_buyer_live_worker, "main")
    assert sys.modules["model_prediction.auto_buyer_live_worker"] is auto_buyer_live_worker


def test_health_flags_a_live_worker_that_stopped_after_running_while_the_split_is_on(tmp_path):
    import sqlite3
    from datetime import UTC, datetime, timedelta

    from test_system_health import _make_repo, _seed_prediction_state, _seed_successful_run

    from model_prediction.run_supervisor import WORKERS
    from model_prediction.system_health import system_health

    repo = _make_repo(tmp_path)
    for worker in WORKERS:
        _seed_successful_run(repo, worker)
    _seed_prediction_state(repo, minutes_ago=5)
    (repo / "data" / "auto_buyer_state.json").write_text(json.dumps(_split_state(True)), encoding="utf-8")
    report = system_health(repo_root=repo, runtime_root=repo / "data")
    assert not [r for r in report["reasons"] if "auto-buyer-live" in r], report["reasons"]

    stale = (datetime.now(UTC) - timedelta(minutes=45)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with sqlite3.connect(repo / "data" / "runs.db") as db:
        db.execute("UPDATE runs SET started_at_utc = ? WHERE worker = 'auto-buyer-live'", (stale,))
    report = system_health(repo_root=repo, runtime_root=repo / "data")
    assert report["status"] == "DOWN"
    assert any("auto-buyer-live" in r and "stopped or unregistered" in r for r in report["reasons"])

    # With the split off the same gap is not a finding: the full worker owns the live pass.
    (repo / "data" / "auto_buyer_state.json").write_text(json.dumps(_split_state(False)), encoding="utf-8")
    report = system_health(repo_root=repo, runtime_root=repo / "data")
    assert not [r for r in report["reasons"] if "auto-buyer-live" in r], report["reasons"]
