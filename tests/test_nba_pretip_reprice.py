"""NBA pre-tip re-price: mode switch, planner rules, apply ordering, and a real-ledger integration.

The planner is a pure function over open rows and fresh calls, so each rule is tested without a
ledger. ``apply_actions`` runs against a recording fake (ordering, restore, start-time recheck) and
against a real SQLite-authority ledger (the open-contract unique index that forces a side flip on the
same line to retire first). Nothing here prices, imports a forecast module or reaches a network.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from model_prediction import nba_pretip_capture_worker as worker
from model_prediction import nba_pretip_reprice as rp
from model_prediction.domain import League, MarketType, PickRequest, iso_utc
from model_prediction.eligibility import EligibilityResult
from model_prediction.entities import CanonicalTeam
from model_prediction.runtime_paths import RuntimePaths


@pytest.fixture(autouse=True)
def _fresh_worker_process(monkeypatch):
    """Budgets count from the worker module's import time (_PROCESS_START), which in a long pytest run is
    minutes before these tests, so they saw the budget already spent and reported skipped_budget. A
    test that wants a spent budget sets _PROCESS_START itself after this."""
    monkeypatch.setattr(worker, "_PROCESS_START", worker.time.monotonic())


NOW = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
MODEL = "nba-anchor-v12-spread"


def _row(
    pick_id: str = "old",
    *,
    tier: str = "flat",
    event: str = "e1",
    market: str = "spread",
    selection: str = "away",
    line: float | None = 8.5,
    start_min: float = 20,
    created_min: float = -50,
    quote_min: float = -52,
    anchor_min: float = -53,
    model: str = MODEL,
) -> rp.OpenRow:
    return rp.OpenRow(
        pick_id=pick_id,
        tier=tier,
        event_id=event,
        market=market,
        model_id=model,
        selection=selection,
        line=line,
        event_start=NOW + timedelta(minutes=start_min),
        created_at=NOW + timedelta(minutes=created_min),
        quote_observed=NOW + timedelta(minutes=quote_min),
        anchor_observed=NOW + timedelta(minutes=anchor_min),
    )


def _call(
    *,
    tier: str = "flat",
    event: str = "e1",
    market: str = "spread",
    selection: str = "home",
    line: float | None = -8.5,
    start_min: float = 20,
    decided_min: float = -1,
    quote_min: float = -3,
    anchor_min: float = -4,
    buyable: bool = True,
    model: str = MODEL,
) -> rp.FreshCall:
    return rp.FreshCall(
        tier=tier,
        event_id=event,
        market=market,
        model_id=model,
        selection=selection,
        line=line,
        event_start=NOW + timedelta(minutes=start_min),
        decided_at=NOW + timedelta(minutes=decided_min),
        quote_observed=NOW + timedelta(minutes=quote_min),
        anchor_observed=NOW + timedelta(minutes=anchor_min),
        buyable=buyable,
        units=1.0,
    )


def _plan(rows, calls, **kw):
    return rp.plan_reprice(rows, calls, now=NOW, window_minutes=30, **kw)


def _kinds(actions):
    return [(a.kind, a.reason, a.order) for a in actions]


# ---------------------------------------------------------------- settings


@pytest.mark.parametrize(
    "content",
    [
        None,
        "not json",
        "[]",
        "{}",
        '{"mode": "Apply"}',
        '{"mode": "APPLY"}',
        '{"mode": true}',
        '{"mode": "on"}',
        '{"mode": "off"}',
        '{"mode": " apply"}',
        '{"mode": null}',
        '{"mode": ["apply"]}',
    ],
)
def test_anything_but_an_exact_shadow_or_apply_is_off(tmp_path, content):
    if content is not None:
        (tmp_path / rp.SETTINGS_FILENAME).write_text(content, encoding="utf-8")
    assert rp.read_settings(tmp_path).mode == rp.MODE_OFF


def test_the_code_default_is_off_and_never_apply():
    assert rp.RepriceSettings().mode == rp.MODE_OFF


def test_modes_and_window_clamping(tmp_path):
    path = tmp_path / rp.SETTINGS_FILENAME
    path.write_text('{"mode": "apply", "window_minutes": 30}', encoding="utf-8")
    assert rp.read_settings(tmp_path) == rp.RepriceSettings("apply", 30.0)
    path.write_text('{"mode": "shadow", "window_minutes": 5}', encoding="utf-8")
    assert rp.read_settings(tmp_path).window_minutes == rp.MIN_WINDOW_MINUTES
    path.write_text('{"mode": "shadow", "window_minutes": 500}', encoding="utf-8")
    assert rp.read_settings(tmp_path).window_minutes == rp.MAX_WINDOW_MINUTES
    path.write_text('{"mode": "shadow", "window_minutes": true}', encoding="utf-8")
    assert rp.read_settings(tmp_path).window_minutes == rp.DEFAULT_WINDOW_MINUTES


# ---------------------------------------------------------------- planner


def test_unchanged_pick_writes_nothing():
    old = _row(selection="away", line=8.5)
    actions = _plan([old], [_call(selection="away", line=8.5)])
    assert _kinds(actions) == [("keep", "unchanged", "")]


def test_side_flip_on_the_same_line_retires_first():
    actions = _plan([_row(selection="away", line=8.5)], [_call(selection="home", line=-8.5)])
    assert _kinds(actions) == [("replace", "side_or_line_changed", "retire_first")]


def test_line_change_writes_first_and_so_does_a_flip_to_another_line():
    same_side = _plan([_row(selection="away", line=8.5)], [_call(selection="away", line=9.5)])
    flip_other_line = _plan([_row(selection="away", line=8.5)], [_call(selection="home", line=-9.5)])
    assert _kinds(same_side) == [("replace", "side_or_line_changed", "write_first")]
    assert _kinds(flip_other_line) == [("replace", "side_or_line_changed", "write_first")]


def test_a_dropped_game_keeps_its_row_and_retires_nothing():
    """The pricer found nothing for the game (missing injury or box feed): never retire without a replacement."""
    actions = _plan([_row()], [_call(event="other-game")])
    assert _kinds(actions) == [("keep", "no_fresh_call", "")]
    assert not [a for a in actions if a.kind != "keep"]


def test_other_models_and_markets_are_not_replacements():
    actions = _plan([_row()], [_call(model="nba-anchor-v10"), _call(market="total")])
    assert _kinds(actions) == [("keep", "no_fresh_call", "")]


def test_a_call_not_newer_than_the_row_changes_nothing():
    """The daily run wrote a row after this pricing started."""
    actions = _plan([_row(created_min=-1)], [_call(decided_min=-2)])
    assert _kinds(actions) == [("keep", "fresh_call_not_newer_than_row", "")]


def test_an_unbuyable_replacement_never_replaces():
    actions = _plan([_row()], [_call(buyable=False)])
    assert _kinds(actions) == [("keep", "new_call_not_buyable", "")]


@pytest.mark.parametrize(
    "fields",
    [
        {"quote_min": -60},  # older Polymarket quote than the row's
        {"anchor_min": -60},  # older consensus
        {"quote_min": -52, "anchor_min": -53},  # same inputs
    ],
)
def test_only_fresher_inputs_replace(fields):
    actions = _plan([_row()], [_call(**fields)])
    assert _kinds(actions) == [("keep", "inputs_not_fresher", "")]


def test_unknown_input_times_keep_the_row():
    call = _call()
    call = rp.FreshCall(**{**call.__dict__, "anchor_observed": None})
    assert _kinds(_plan([_row()], [call])) == [("keep", "inputs_not_fresher", "")]


@pytest.mark.parametrize("start_min", [-5, 0, 60, 31])
def test_only_unstarted_games_inside_the_window_are_touched(start_min):
    actions = _plan([_row(start_min=start_min)], [_call(start_min=start_min)])
    assert [a for a in actions if a.kind != "keep"] == []


def test_a_game_inside_the_minimum_lead_is_not_touched():
    actions = _plan([_row(start_min=1.5)], [_call(start_min=1.5)])
    assert actions == []


def test_main_row_without_a_main_call_is_kept_while_flat_is_replaced():
    rows = [_row("f", tier="flat"), _row("m", tier="main")]
    actions = _plan(rows, [_call(tier="flat")])
    by_tier = {a.old.tier: (a.kind, a.reason) for a in actions}
    assert by_tier == {"flat": ("replace", "side_or_line_changed"), "main": ("keep", "no_fresh_call")}


def test_two_open_rows_of_a_slot_retire_the_older_and_judge_the_newest():
    older = _row("a", created_min=-60)
    newer = _row("b", created_min=-20, selection="home", line=-8.5)
    actions = _plan([older, newer], [_call(selection="home", line=-8.5)])
    assert ("retire_duplicate", "a") in [(a.kind, a.old.pick_id) for a in actions]
    assert ("keep", "b") in [(a.kind, a.old.pick_id) for a in actions]


def test_a_started_game_is_never_reconciled():
    rows = [_row("a", created_min=-60, start_min=-3), _row("b", created_min=-20, start_min=-3)]
    assert _plan(rows, []) == []


# ---------------------------------------------------------------- apply ordering (fake ledger)


class FakeLedger:
    def __init__(self, tier="flat", *, fail_append=False, restore_ok=True, buyable=True) -> None:
        self.tier = tier
        self.log: list[tuple[str, Any]] = []
        self.fail_append = fail_append
        self.restore_ok = restore_ok
        self.buyable = buyable
        self.mirror = SimpleNamespace(pick_rows=lambda **kw: [{"pick_id": "old", "status": "superseded"}])

    def append_evaluated(self, request, eligibility, now=None):
        self.log.append(("append", request))
        if self.fail_append:
            raise RuntimeError("write failed")
        return {
            "pick_id": "new",
            "edge": "0.01",
            "line": "-8.5",
            "units": "1.00" if self.buyable else "0.00",
            "status": "open",
            "league": "NBA",
            "market_type": "spread",
            "market_quote_provenance": "decision_time_executable_quote",
            "market_quote_timestamp_valid": "True",
            "market_quote_observed_at_utc": "x",
            "market_snapshot_hash": "h",
            "market_snapshot_archive_path": "p",
        }

    def supersede_open_rows(self, ids, reason, allow_staked_removal=False):
        self.log.append(("supersede", list(ids), allow_staked_removal))
        return list(ids)

    def restore_unreplaced_picks(self, rows, exclude_slots=()):
        self.log.append(("restore", [r["pick_id"] for r in rows]))
        return [r["pick_id"] for r in rows] if self.restore_ok else []


def _replace(order: str, **row_kw) -> rp.Action:
    return rp.Action("replace", "side_or_line_changed", _row(**row_kw), _call(), order)


def test_write_first_appends_the_new_row_then_retires_the_old(tmp_path):
    ledger = FakeLedger()
    out = rp.apply_actions(
        [_replace("write_first")], {"flat": ledger}, runtime_root=tmp_path, now_fn=lambda: NOW
    )
    assert [step[0] for step in ledger.log] == ["append", "supersede"]
    assert ledger.log[1] == ("supersede", ["old"], True)
    assert out[0]["status"] == "replaced"


def test_write_first_with_an_unbuyable_written_row_reverts_and_keeps_the_old(tmp_path):
    ledger = FakeLedger(buyable=False)
    out = rp.apply_actions(
        [_replace("write_first")], {"flat": ledger}, runtime_root=tmp_path, now_fn=lambda: NOW
    )
    assert [step[1] for step in ledger.log[1:]] == [["new"]]  # the NEW row is retired, never the old
    assert out[0]["status"] == "new_row_not_buyable_reverted"


def test_retire_first_retires_then_appends_and_clears_the_journal(tmp_path):
    ledger = FakeLedger()
    out = rp.apply_actions(
        [_replace("retire_first")], {"flat": ledger}, runtime_root=tmp_path, now_fn=lambda: NOW
    )
    assert [step[0] for step in ledger.log] == ["supersede", "append"]
    assert out[0]["status"] == "replaced"
    assert rp._read_journal(tmp_path) == []


def test_retire_first_restores_the_old_row_when_the_write_fails(tmp_path):
    ledger = FakeLedger(fail_append=True)
    out = rp.apply_actions(
        [_replace("retire_first")], {"flat": ledger}, runtime_root=tmp_path, now_fn=lambda: NOW
    )
    assert [step[0] for step in ledger.log] == ["supersede", "append", "restore"]
    assert out[0]["status"] == "write_failed_restored"
    assert rp._read_journal(tmp_path) == []


def test_a_crash_between_retire_and_write_is_repaired_by_the_next_run(tmp_path):
    ledger = FakeLedger()
    rp._write_journal(
        tmp_path,
        [{"tier": "flat", "event_id": "e1", "market": "spread", "model_id": MODEL, "pick_id": "old"}],
    )
    # No open row holds the slot: the old row comes back.
    results = rp.reconcile_pending(tmp_path, {"flat": ledger}, [])
    assert results == [{"pending": "old", "status": "restored"}]
    assert ledger.log == [("restore", ["old"])]
    assert rp._read_journal(tmp_path) == []
    # A slot that does hold an open row is left alone.
    rp._write_journal(
        tmp_path,
        [{"tier": "flat", "event_id": "e1", "market": "spread", "model_id": MODEL, "pick_id": "old"}],
    )
    ledger.log.clear()
    results = rp.reconcile_pending(tmp_path, {"flat": ledger}, [_row("other")])
    assert results[0]["status"] == "slot_has_open_row" and ledger.log == []


def test_start_time_is_read_again_before_each_write(tmp_path):
    ledger = FakeLedger()
    clock = iter([NOW, NOW, NOW + timedelta(minutes=19)])  # two reads per action; the third: about to start
    actions = [_replace("write_first", event="e1"), _replace("write_first", event="e2", pick_id="old2")]
    out = rp.apply_actions(actions, {"flat": ledger}, runtime_root=tmp_path, now_fn=lambda: next(clock))
    assert [o["status"] for o in out] == ["replaced", "skipped_too_close_to_start"]
    assert len([s for s in ledger.log if s[0] == "append"]) == 1


def test_flat_is_written_before_main(tmp_path):
    flat, main = FakeLedger("flat"), FakeLedger("main")
    order: list[str] = []
    flat.append_evaluated = lambda *a, **k: (
        order.append("flat") or {"pick_id": "n", "units": "1", "edge": "0", "line": "1"}
    )
    main.append_evaluated = lambda *a, **k: order.append("main") or {"pick_id": "n"}
    flat.supersede_open_rows = main.supersede_open_rows = lambda ids, **k: list(ids)
    actions = [_replace("write_first", tier="main", pick_id="m"), _replace("write_first", tier="flat")]
    rp.apply_actions(actions, {"flat": flat, "main": main}, runtime_root=tmp_path, now_fn=lambda: NOW)
    assert order == ["flat", "main"]


def test_an_exhausted_budget_writes_nothing(tmp_path):
    ledger = FakeLedger()
    out = rp.apply_actions(
        [_replace("write_first")], {"flat": ledger}, runtime_root=tmp_path, now_fn=lambda: NOW, deadline=0.0
    )
    assert out[0]["status"] == "skipped_budget" and ledger.log == []


# ---------------------------------------------------------------- run_reprice


def _paths(tmp_path) -> RuntimePaths:
    return RuntimePaths.for_test(tmp_path)


def _write_settings(paths, mode: str, **extra) -> None:
    Path(paths.runtime_root).mkdir(parents=True, exist_ok=True)
    (Path(paths.runtime_root) / rp.SETTINGS_FILENAME).write_text(
        json.dumps({"mode": mode, **extra}), encoding="utf-8"
    )


@pytest.fixture
def patched_rows(monkeypatch):
    rows = [_row()]
    monkeypatch.setattr(rp, "read_open_rows", lambda _db: list(rows))
    return rows


def _touch_db(paths) -> None:
    Path(paths.ledgers_db).parent.mkdir(parents=True, exist_ok=True)
    Path(paths.ledgers_db).write_bytes(b"")


class Boom:
    def __call__(self, *a, **k):
        raise AssertionError("must not be called")


def test_off_by_default_touches_nothing(tmp_path, patched_rows):
    paths = _paths(tmp_path)
    out = rp.run_reprice(paths, now_fn=lambda: NOW, pricer=Boom(), ledger_factory=Boom(), lock_fn=Boom())
    assert out == {"status": "off"}


def test_shadow_prices_and_records_but_touches_no_ledger_or_lock(tmp_path, patched_rows):
    paths = _paths(tmp_path)
    _touch_db(paths)
    _write_settings(paths, "shadow")
    out = rp.run_reprice(
        paths,
        now_fn=lambda: NOW,
        pricer=lambda date: [_call()],
        ledger_factory=Boom(),
        lock_fn=Boom(),
        authority_fn=Boom(),
    )
    assert out["status"] == "shadow" and out["would_replace"] == 1
    shadow = (Path(paths.runtime_root) / rp.OUTPUT_DIRNAME / rp.SHADOW_FILENAME).read_text(encoding="utf-8")
    record = json.loads(shadow.splitlines()[0])
    assert record["kind"] == "replace" and record["old"]["pick_id"] == "old"
    assert record["new"]["selection"] == "home" and record["mode"] == "shadow"


def test_shadow_with_an_unchanged_pick_writes_no_record(tmp_path, patched_rows):
    paths = _paths(tmp_path)
    _touch_db(paths)
    _write_settings(paths, "shadow")
    out = rp.run_reprice(paths, now_fn=lambda: NOW, pricer=lambda d: [_call(selection="away", line=8.5)])
    assert out["would_replace"] == 0 and out["shadow_written"] == 0
    assert not (Path(paths.runtime_root) / rp.OUTPUT_DIRNAME / rp.SHADOW_FILENAME).exists()


def test_nothing_in_window_prices_nothing(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _touch_db(paths)
    _write_settings(paths, "apply")
    monkeypatch.setattr(rp, "read_open_rows", lambda _db: [_row(start_min=120)])
    out = rp.run_reprice(paths, now_fn=lambda: NOW, pricer=Boom(), authority_fn=lambda: "sqlite")
    assert out["status"] == "nothing_in_window"


def test_apply_refuses_unless_the_ledger_authority_is_sqlite(tmp_path, patched_rows):
    paths = _paths(tmp_path)
    _touch_db(paths)
    _write_settings(paths, "apply")
    out = rp.run_reprice(
        paths, now_fn=lambda: NOW, pricer=Boom(), lock_fn=Boom(), authority_fn=lambda: "xlsx"
    )
    assert out["status"] == "refused_ledger_authority"


def test_apply_skips_when_the_daily_run_holds_the_lock(tmp_path, patched_rows):
    paths = _paths(tmp_path)
    _touch_db(paths)
    _write_settings(paths, "apply")
    ledgers = Boom()
    out = rp.run_reprice(
        paths,
        now_fn=lambda: NOW,
        pricer=lambda d: [_call()],
        ledger_factory=ledgers,
        lock_fn=lambda path: None,
        authority_fn=lambda: "sqlite",
    )
    assert out["status"] == "skipped_daily_running"


def test_a_pricing_failure_retires_nothing_and_does_not_raise(tmp_path, patched_rows):
    paths = _paths(tmp_path)
    _touch_db(paths)
    _write_settings(paths, "apply")

    def broken(date):
        raise RuntimeError("injury feed missing")

    out = rp.run_reprice(
        paths,
        now_fn=lambda: NOW,
        pricer=broken,
        ledger_factory=Boom(),
        lock_fn=lambda path: object(),
        unlock_fn=lambda handle: None,
        authority_fn=lambda: "sqlite",
    )
    assert out["status"] == "no_priced_calls" and out["pricing_errors"]


def test_apply_replaces_under_the_lock_and_releases_it(tmp_path, patched_rows, monkeypatch):
    paths = _paths(tmp_path)
    _touch_db(paths)
    _write_settings(paths, "apply")
    ledger = FakeLedger()
    events: list[str] = []
    call = _call()
    object.__setattr__(call, "request", SimpleNamespace(tag="req"))
    out = rp.run_reprice(
        paths,
        now_fn=lambda: NOW,
        pricer=lambda d: [call],
        ledger_factory=lambda: {"flat": ledger, "main": FakeLedger("main")},
        lock_fn=lambda path: events.append("lock") or object(),
        unlock_fn=lambda handle: events.append("unlock"),
        authority_fn=lambda: "sqlite",
    )
    assert events == ["lock", "unlock", "lock", "unlock"]  # the probe before pricing, then the apply
    assert out["status"] == "applied" and out["applied"][0]["status"] == "replaced"
    assert [s[0] for s in ledger.log] == ["supersede", "append"]


def test_a_failure_inside_the_pass_is_a_status_not_an_exception(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _touch_db(paths)
    _write_settings(paths, "shadow")
    monkeypatch.setattr(rp, "read_open_rows", Boom())
    assert rp.run_reprice(paths, now_fn=lambda: NOW)["status"] == "error"


# ---------------------------------------------------------------- worker wiring


def test_the_worker_step_is_off_without_a_mode_file_and_never_raises(tmp_path):
    paths = _paths(tmp_path)
    assert worker.run_reprice_step(paths) == {"status": "off"}
    # A broken paths object is a status, never an exception out of the capture worker.
    assert worker.run_reprice_step(SimpleNamespace(runtime_root=None))["status"] == "error"


def test_the_worker_step_skips_when_the_capture_used_the_time(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _write_settings(paths, "apply")
    monkeypatch.setattr(worker, "_PROCESS_START", worker.time.monotonic() - 180)
    monkeypatch.setattr(worker, "_in_memory_pressure_window", lambda _now: False)
    out = worker.run_reprice_step(paths)
    assert out["status"] == "skipped_budget"


# ---------------------------------------------------------------- real ledger (sqlite authority)


def _team(name: str) -> CanonicalTeam:
    return CanonicalTeam(name, League.NBA, name, name, True, None, None, ())


def _eligibility() -> EligibilityResult:
    return EligibilityResult(True, "CALL", "QUALIFIED", 1.0, 70, 0.02, 0.02, _team("A"), _team("B"))


def _nba_request(selection: str, line: float, *, start: datetime, observed: datetime) -> PickRequest:
    return PickRequest(
        event_start_utc=iso_utc(start),
        event_id="e1",
        league=League.NBA,
        away_team="A",
        home_team="B",
        market_type=MarketType.SPREAD,
        selection=selection,
        line=line,
        sportsbook="polymarket_us",
        american_odds=-110,
        model_probability=0.52,
        model_uncertainty=None,
        model_version=MODEL,
        rationale=f"anchor espn_consensus_devig observed {iso_utc(observed)}; market_slug=asc-nba-a-b-2026-12-06-pos-8pt5",
        risks="test",
        observed_at_utc=iso_utc(observed),
        market_quote_observed_at_utc=iso_utc(observed),
        market_quote_timestamp_valid=True,
        market_quote_provenance="decision_time_executable_quote",
        market_snapshot_hash="h",
        market_snapshot_archive_path="archive.jsonl",
    )


@pytest.fixture
def real(tmp_path, monkeypatch):
    from model_prediction.ledger import PickLedger
    from model_prediction.runtime_ledger_store import RuntimeLedgerStore

    paths = RuntimePaths.for_test(tmp_path)
    store = RuntimeLedgerStore(paths)
    ledger = PickLedger(tmp_path / "flat.xlsx", tier="flat", mirror=store, authority="sqlite", sport="nba")
    yield SimpleNamespace(paths=paths, store=store, ledger=ledger)
    store.close()


def _open_old(real, selection="away", line=8.5):
    start = datetime.now(UTC) + timedelta(minutes=20)
    old = real.ledger.append_evaluated(
        _nba_request(selection, line, start=start, observed=datetime.now(UTC) - timedelta(minutes=40)),
        _eligibility(),
        now=datetime.now(UTC) - timedelta(minutes=40),
    )
    return old, start


def _real_call(selection, line, start, **kw) -> rp.FreshCall:
    observed = datetime.now(UTC) - timedelta(minutes=2)
    request = _nba_request(selection, line, start=start, observed=observed)
    return rp.FreshCall(
        tier="flat",
        event_id="e1",
        market="spread",
        model_id=MODEL,
        selection=selection,
        line=line,
        event_start=start,
        decided_at=datetime.now(UTC) - timedelta(minutes=1),
        quote_observed=observed,
        anchor_observed=observed,
        buyable=True,
        units=1.0,
        request=request,
        eligibility=_eligibility(),
    )


def _open_ids(real) -> list[tuple[str, str, float]]:
    return sorted(
        (r["pick_id"], r["selection"], r["line"])
        for r in real.store.pick_rows(tier="flat", sport="nba", status="open")
    )


def test_real_ledger_same_line_side_flip_leaves_exactly_one_open_row(real, tmp_path):
    old, start = _open_old(real, "away", 8.5)
    rows = rp.read_open_rows(real.paths.ledgers_db)
    assert [r.pick_id for r in rows] == [old["pick_id"]]
    actions = rp.plan_reprice(
        rows, [_real_call("home", -8.5, start)], now=datetime.now(UTC), window_minutes=30
    )
    assert actions[0].order == "retire_first"
    out = rp.apply_actions(actions, {"flat": real.ledger}, runtime_root=tmp_path)
    assert out[0]["status"] == "replaced", out
    open_rows = real.store.pick_rows(tier="flat", sport="nba", status="open")
    assert [(r["selection"], float(r["line"])) for r in open_rows] == [("home", -8.5)]
    statuses = {r["pick_id"]: r["status"] for r in real.store.pick_rows(tier="flat", sport="nba")}
    assert statuses[old["pick_id"]] == "superseded"


def test_real_ledger_line_change_writes_first_and_ends_with_one_open_row(real, tmp_path):
    _old, start = _open_old(real, "away", 8.5)
    rows = rp.read_open_rows(real.paths.ledgers_db)
    actions = rp.plan_reprice(
        rows, [_real_call("away", 9.5, start)], now=datetime.now(UTC), window_minutes=30
    )
    assert actions[0].order == "write_first"
    out = rp.apply_actions(actions, {"flat": real.ledger}, runtime_root=tmp_path)
    assert out[0]["status"] == "replaced", out
    assert [(s, float(l)) for _p, s, l in _open_ids(real)] == [("away", 9.5)]


def test_real_ledger_write_first_for_a_same_line_flip_is_impossible(real):
    """Why the same-line side flip retires first: the ledger refuses a second open row on that contract."""
    from model_prediction.ledger import DuplicatePickError

    _old, start = _open_old(real, "away", 8.5)
    call = _real_call("home", -8.5, start)
    with pytest.raises(DuplicatePickError):
        real.ledger.append_evaluated(call.request, call.eligibility, now=call.decided_at)


def test_real_ledger_failed_write_after_the_retire_reopens_the_old_row(real, tmp_path, monkeypatch):
    old, start = _open_old(real, "away", 8.5)
    rows = rp.read_open_rows(real.paths.ledgers_db)
    actions = rp.plan_reprice(
        rows, [_real_call("home", -8.5, start)], now=datetime.now(UTC), window_minutes=30
    )
    original = real.ledger.append_evaluated

    def failing(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(real.ledger, "append_evaluated", failing)
    out = rp.apply_actions(actions, {"flat": real.ledger}, runtime_root=tmp_path)
    assert out[0]["status"] == "write_failed_restored", out
    assert [(p, s) for p, s, _l in _open_ids(real)] == [(old["pick_id"], "away")]
    monkeypatch.setattr(real.ledger, "append_evaluated", original)


def test_real_ledger_unchanged_pick_writes_nothing(real, tmp_path):
    _old, start = _open_old(real, "away", 8.5)
    before = real.store.pick_rows(tier="flat", sport="nba")
    actions = rp.plan_reprice(
        rp.read_open_rows(real.paths.ledgers_db),
        [_real_call("away", 8.5, start)],
        now=datetime.now(UTC),
        window_minutes=30,
    )
    assert rp.apply_actions(actions, {"flat": real.ledger}, runtime_root=tmp_path) == []
    assert real.store.pick_rows(tier="flat", sport="nba") == before


# ---------------------------------------------------------------- recording stand-ins and the default pricer


def test_recording_ledger_turns_a_pricers_append_into_a_buyable_fresh_call(tmp_path):
    start = datetime.now(UTC) + timedelta(minutes=20)
    observed = datetime.now(UTC) - timedelta(minutes=2)
    request = _nba_request("home", -8.5, start=start, observed=observed)
    recorders = {tier: rp.RecordingLedger(tier) for tier in rp.TIERS}
    decided = datetime.now(UTC)
    assert recorders["flat"].exposure(request).event_units == 0
    recorders["flat"].append_evaluated(request, _eligibility(), now=decided)
    recorders["main"].append_evaluated(request, _eligibility(), now=decided)
    calls = rp.calls_from_recorders(recorders)
    assert sorted(c.tier for c in calls) == ["flat", "main"]
    flat = next(c for c in calls if c.tier == "flat")
    assert (flat.selection, flat.line, flat.model_id, flat.market) == ("home", -8.5, MODEL, "spread")
    assert flat.buyable and flat.units > 0
    assert flat.anchor_observed is not None and flat.quote_observed is not None


def test_a_request_without_quote_evidence_is_not_buyable():
    start = datetime.now(UTC) + timedelta(minutes=20)
    request = _nba_request("home", -8.5, start=start, observed=datetime.now(UTC))
    request = PickRequest(**{**request.__dict__, "market_quote_provenance": None})
    assert rp._buyable(request, _eligibility(), 1.0) is False


def test_default_pricer_runs_the_slate_functions_against_recording_ledgers_only(tmp_path):
    start = datetime.now(UTC) + timedelta(minutes=20)
    observed = datetime.now(UTC) - timedelta(minutes=2)
    seen: list[str] = []

    def fake_slate(market):
        def run(*, data_root, args_date, config, registry, bans, main_ledger, flat_ledger):
            seen.append(f"{market}:{args_date}")
            assert isinstance(main_ledger, rp.RecordingLedger) and isinstance(flat_ledger, rp.RecordingLedger)
            request = _nba_request("home", -8.5, start=start, observed=observed)
            flat_ledger.append_evaluated(request, _eligibility(), now=datetime.now(UTC))
            return {}

        return run

    price = rp.default_pricer(
        tmp_path,
        forecast_fns={m: fake_slate(m) for m in rp.MARKETS},
        context_fn=lambda: ({}, object(), object()),
    )
    calls = price("2026-12-06")
    assert seen == ["spread:2026-12-06", "total:2026-12-06"]
    assert len(calls) == 2 and all(c.tier == "flat" for c in calls)


# ---------------------------------------------------------------- journal never loses the old row


def _journal_entry(pick_id="old", tier="flat") -> dict[str, Any]:
    return {"tier": tier, "event_id": "e1", "market": "spread", "model_id": MODEL, "pick_id": pick_id}


def test_a_restore_that_raises_keeps_the_journal_entry(tmp_path):
    class Raising(FakeLedger):
        def restore_unreplaced_picks(self, rows, exclude_slots=()):
            raise RuntimeError("db locked")

    ledger = Raising(fail_append=True)
    out = rp.apply_actions(
        [_replace("retire_first")], {"flat": ledger}, runtime_root=tmp_path, now_fn=lambda: NOW
    )
    assert out[0]["status"] == "write_failed_not_restored"
    assert [e["pick_id"] for e in rp._read_journal(tmp_path)] == ["old"]


def test_a_restore_that_restores_nothing_keeps_the_journal_entry(tmp_path):
    ledger = FakeLedger(fail_append=True, restore_ok=False)
    out = rp.apply_actions(
        [_replace("retire_first")], {"flat": ledger}, runtime_root=tmp_path, now_fn=lambda: NOW
    )
    assert out[0]["status"] == "write_failed_not_restored"
    assert [e["pick_id"] for e in rp._read_journal(tmp_path)] == ["old"]


def test_reconcile_clears_only_resolved_entries(tmp_path):
    class Flaky(FakeLedger):
        def restore_unreplaced_picks(self, rows, exclude_slots=()):
            if rows[0]["pick_id"] == "boom":
                raise RuntimeError("db locked")
            if rows[0]["pick_id"] == "empty":
                return []
            return super().restore_unreplaced_picks(rows, exclude_slots)

    ledger = Flaky()
    ledger.mirror = SimpleNamespace(
        pick_rows=lambda **kw: [{"pick_id": p, "status": "superseded"} for p in ("ok", "boom", "empty")]
    )
    rp._write_journal(
        tmp_path,
        [
            _journal_entry("ok"),
            _journal_entry("boom"),
            _journal_entry("empty"),
            _journal_entry("nowhere"),
            {**_journal_entry("held"), "event_id": "e9"},
        ],
    )
    ledger.restore_ok = True
    results = rp.reconcile_pending(tmp_path, {"flat": ledger}, [_row("x", event="e9")])
    by = {r["pending"]: r["status"] for r in results}
    assert by == {
        "ok": "restored",
        "boom": "restore_error",
        "empty": "not_restored",
        "nowhere": "restore_row_not_found",
        "held": "slot_has_open_row",
    }
    assert sorted(e["pick_id"] for e in rp._read_journal(tmp_path)) == ["boom", "empty", "nowhere"]


def test_reconcile_runs_before_the_nothing_in_window_return(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _touch_db(paths)
    _write_settings(paths, "apply")
    rp._write_journal(paths.runtime_root, [_journal_entry()])
    ledger = FakeLedger()
    monkeypatch.setattr(rp, "read_open_rows", lambda _db: [])
    out = rp.run_reprice(
        paths,
        now_fn=lambda: NOW,
        pricer=Boom(),
        ledger_factory=lambda: {"flat": ledger},
        lock_fn=lambda path: object(),
        unlock_fn=lambda handle: None,
        authority_fn=lambda: "sqlite",
    )
    assert out["status"] == "nothing_in_window"
    assert out["reconciled_pending"] == [{"pending": "old", "status": "restored"}]
    assert ledger.log == [("restore", ["old"])]
    assert rp._read_journal(paths.runtime_root) == []


def test_a_busy_daily_lock_leaves_the_journal_for_the_next_run(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _touch_db(paths)
    _write_settings(paths, "apply")
    rp._write_journal(paths.runtime_root, [_journal_entry()])
    monkeypatch.setattr(rp, "read_open_rows", lambda _db: [])
    out = rp.run_reprice(
        paths, now_fn=lambda: NOW, lock_fn=lambda path: None, authority_fn=lambda: "sqlite", pricer=Boom()
    )
    assert out["reconciled_pending"] == {"status": "skipped_daily_running"}
    assert len(rp._read_journal(paths.runtime_root)) == 1


def test_real_ledger_a_kill_between_retire_and_write_is_repaired_by_the_next_run(real, tmp_path, monkeypatch):
    old, start = _open_old(real, "away", 8.5)
    actions = rp.plan_reprice(
        rp.read_open_rows(real.paths.ledgers_db),
        [_real_call("home", -8.5, start)],
        now=datetime.now(UTC),
        window_minutes=30,
    )

    def killed(*a, **k):
        raise KeyboardInterrupt  # not an Exception: nothing in the apply path may swallow it

    monkeypatch.setattr(real.ledger, "append_evaluated", killed)
    with pytest.raises(KeyboardInterrupt):
        rp.apply_actions(actions, {"flat": real.ledger}, runtime_root=tmp_path)
    monkeypatch.undo()
    assert _open_ids(real) == []  # retired, never replaced
    assert [e["pick_id"] for e in rp._read_journal(tmp_path)] == [old["pick_id"]]

    paths = real.paths
    _write_settings(paths, "apply")
    # The next run: nothing priced, the journal alone brings the old row back.
    paths_for_run = SimpleNamespace(
        runtime_root=tmp_path,
        ledgers_db=paths.ledgers_db,
        daily_lock=tmp_path / "daily.lock",
        data_root=tmp_path,
    )
    (tmp_path / rp.SETTINGS_FILENAME).write_text('{"mode": "apply"}', encoding="utf-8")
    out = rp.run_reprice(
        paths_for_run,
        pricer=lambda d: [],
        ledger_factory=lambda: {"flat": real.ledger},
        lock_fn=lambda path: object(),
        unlock_fn=lambda handle: None,
        authority_fn=lambda: "sqlite",
    )
    assert out["reconciled_pending"] == [{"pending": old["pick_id"], "status": "restored"}]
    assert [p for p, _s, _l in _open_ids(real)] == [old["pick_id"]]
    assert rp._read_journal(tmp_path) == []


# ---------------------------------------------------------------- budgets, cancel, buyer lock, probe


class FakeMonotonic:
    """A controllable monotonic clock; tests move it, nothing sleeps."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock(monkeypatch):
    fake = FakeMonotonic()
    monkeypatch.setattr(rp, "time", SimpleNamespace(monotonic=fake))
    return fake


def test_retire_first_needs_budget_for_both_halves(tmp_path, clock):
    ledger = FakeLedger()
    out = rp.apply_actions(
        [_replace("retire_first")],
        {"flat": ledger},
        runtime_root=tmp_path,
        now_fn=lambda: NOW,
        deadline=clock() + rp.RETIRE_FIRST_MIN_BUDGET_SECONDS - 5,
    )
    assert out[0]["status"] == "skipped_budget_for_retire_first" and ledger.log == []
    # A write-first replacement (the old row is safe whatever happens) still runs on the same budget.
    out = rp.apply_actions(
        [_replace("write_first")],
        {"flat": ledger},
        runtime_root=tmp_path,
        now_fn=lambda: NOW,
        deadline=clock() + rp.RETIRE_FIRST_MIN_BUDGET_SECONDS - 5,
    )
    assert out[0]["status"] == "replaced"


def test_a_deadline_that_arrives_during_apply_stops_before_the_next_action(tmp_path):
    ledger = FakeLedger()
    progress = rp.RepriceProgress()
    first_supersede = ledger.supersede_open_rows

    def supersede_then_cancel(ids, reason, allow_staked_removal=False):
        progress.cancel.set()  # the worker gave up while this action was in flight
        return first_supersede(ids, reason, allow_staked_removal)

    ledger.supersede_open_rows = supersede_then_cancel
    actions = [_replace("write_first"), _replace("write_first", event="e2", pick_id="old2")]
    out = rp.apply_actions(
        actions, {"flat": ledger}, runtime_root=tmp_path, now_fn=lambda: NOW, progress=progress
    )
    assert [o["status"] for o in out] == ["replaced", "cancelled"]
    assert progress.outcome is out  # the worker can report what already landed


def test_the_daily_lock_is_probed_before_pricing(tmp_path, patched_rows):
    paths = _paths(tmp_path)
    _touch_db(paths)
    _write_settings(paths, "apply")
    out = rp.run_reprice(
        paths, now_fn=lambda: NOW, pricer=Boom(), lock_fn=lambda path: None, authority_fn=lambda: "sqlite"
    )
    assert out["status"] == "skipped_daily_running" and out["phase"] == "before_pricing"


def test_a_busy_buyer_skips_the_replacement_and_a_taken_lock_is_released(tmp_path):
    ledger = FakeLedger()
    out = rp.apply_actions(
        [_replace("write_first")],
        {"flat": ledger},
        runtime_root=tmp_path,
        now_fn=lambda: NOW,
        buyer_lock_fn=lambda: None,
        buyer_unlock_fn=Boom(),
    )
    assert out[0]["status"] == "skipped_buyer_busy" and ledger.log == []
    released: list[Any] = []
    out = rp.apply_actions(
        [_replace("write_first")],
        {"flat": ledger},
        runtime_root=tmp_path,
        now_fn=lambda: NOW,
        buyer_lock_fn=lambda: "handle",
        buyer_unlock_fn=released.append,
    )
    assert out[0]["status"] == "replaced" and released == ["handle"]


# ---------------------------------------------------------------- worker: never os._exit mid-write


@pytest.fixture
def quick_worker(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _write_settings(paths, "apply")
    monkeypatch.setattr(worker, "_in_memory_pressure_window", lambda _now: False)
    monkeypatch.setattr(worker, "REPRICE_MIN_BUDGET_SECONDS", 0.0)
    monkeypatch.setattr(worker, "REPRICE_BUDGET_SECONDS", 0.05)
    monkeypatch.setattr(worker, "FORWARD_JOIN_GRACE_SECONDS", 0.0)
    return paths


def _fake_run_reprice(monkeypatch, body):
    monkeypatch.setattr(rp, "run_reprice", body)


def test_the_worker_waits_for_a_thread_that_is_mid_write(quick_worker, monkeypatch):
    import time as _time

    def slow_apply(paths, *, settings, deadline, progress):
        progress.applying.set()
        progress.outcome.append({"status": "replaced"})
        _time.sleep(0.4)
        progress.applying.clear()
        return {"status": "applied", "applied": list(progress.outcome)}

    _fake_run_reprice(monkeypatch, slow_apply)
    monkeypatch.setattr(worker, "REPRICE_MID_APPLY_WAIT_SECONDS", 5.0)
    out = worker.run_reprice_step(quick_worker)
    assert out["status"] == "applied" and out["waited_past_budget"] is True
    assert not worker.reprice_still_writing(out)


def test_a_thread_that_will_not_stop_is_reported_with_the_writes_that_landed(quick_worker, monkeypatch):
    import time as _time

    def stuck(paths, *, settings, deadline, progress):
        progress.applying.set()
        progress.outcome.append({"status": "replaced", "old_pick_id": "a"})
        _time.sleep(2.0)
        return {"status": "applied"}

    _fake_run_reprice(monkeypatch, stuck)
    monkeypatch.setattr(worker, "REPRICE_MID_APPLY_WAIT_SECONDS", 0.1)
    monkeypatch.setattr(worker, "REPRICE_CANCEL_GRACE_SECONDS", 0.1)
    out = worker.run_reprice_step(quick_worker)
    assert out["status"] == "timeout" and out["mid_apply"] is True
    assert out["applied_so_far"] == [{"status": "replaced", "old_pick_id": "a"}]
    assert worker.reprice_still_writing(out)


def test_a_thread_that_is_only_pricing_is_cancelled_and_forward_may_go_on(quick_worker, monkeypatch):
    import time as _time

    seen: dict[str, Any] = {}

    def pricing(paths, *, settings, deadline, progress):
        _time.sleep(0.3)
        seen["cancelled_before_write"] = progress.cancel.is_set()
        return {"status": "skipped_budget"}

    _fake_run_reprice(monkeypatch, pricing)
    monkeypatch.setattr(worker, "REPRICE_CANCEL_GRACE_SECONDS", 1.0)
    out = worker.run_reprice_step(quick_worker)
    assert seen["cancelled_before_write"] is True
    assert out["status"] == "skipped_budget" and not worker.reprice_still_writing(out)


# ---------------------------------------------------------------- journal trust, expiry, lock-wait rechecks


def test_an_unreadable_journal_is_not_treated_as_empty_and_is_never_overwritten(tmp_path, monkeypatch):
    rp._write_journal(tmp_path, [_journal_entry("keep-me")])
    path = rp._journal_path(tmp_path)
    before = path.read_bytes()
    real_read = Path.read_text

    def deny(self, *a, **k):
        if self == path:
            raise PermissionError("locked by another process")
        return real_read(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", deny)
    assert rp._read_journal(tmp_path) is None
    ledger = FakeLedger()
    out = rp.apply_actions(
        [_replace("retire_first")], {"flat": ledger}, runtime_root=tmp_path, now_fn=lambda: NOW
    )
    assert out[0]["status"] == "journal_unreadable"
    assert ledger.log == []  # no journal, no retire
    assert rp.reconcile_pending(tmp_path, {"flat": ledger}, []) == [
        {"pending": None, "status": "journal_unreadable"}
    ]
    assert rp._clear_pending(tmp_path, "keep-me") is False
    assert rp._add_pending(tmp_path, _journal_entry("x")) is False
    monkeypatch.undo()
    assert path.read_bytes() == before


def test_a_missing_journal_is_the_only_empty_one(tmp_path):
    assert rp._read_journal(tmp_path) == []


@pytest.mark.parametrize("content", ["{not json", '{"a": 1}', ""])
def test_a_corrupt_journal_is_moved_aside_and_reported(tmp_path, content):
    path = rp._journal_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    assert rp._read_journal(tmp_path) is None
    assert not path.exists()
    (aside,) = list(path.parent.glob(f"{rp.PENDING_FILENAME}.bad.*"))
    assert aside.read_text(encoding="utf-8") == content
    # The corrupt file is preserved; later writes start a fresh journal.
    assert rp._read_journal(tmp_path) == []


def test_a_corrupt_journal_stops_a_retire_first_replacement(tmp_path):
    path = rp._journal_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{oops", encoding="utf-8")
    ledger = FakeLedger()
    out = rp.apply_actions(
        [_replace("retire_first")], {"flat": ledger}, runtime_root=tmp_path, now_fn=lambda: NOW
    )
    assert out[0]["status"] == "journal_unreadable" and ledger.log == []


def test_a_started_game_is_still_restored_and_only_an_old_entry_is_dropped(tmp_path):
    ledger = FakeLedger()
    ledger.mirror = SimpleNamespace(
        pick_rows=lambda **kw: [{"pick_id": p, "status": "superseded"} for p in ("started", "old", "fresh")]
    )
    rp._write_journal(
        tmp_path,
        [
            {
                **_journal_entry("started"),
                "event_start_utc": iso_utc(NOW - timedelta(minutes=5)),
                "at_utc": iso_utc(NOW - timedelta(minutes=30)),
            },
            {**_journal_entry("old"), "at_utc": iso_utc(NOW - timedelta(hours=4))},
            {
                **_journal_entry("fresh"),
                "event_start_utc": iso_utc(NOW + timedelta(minutes=15)),
                "at_utc": iso_utc(NOW - timedelta(minutes=5)),
            },
        ],
    )
    results = rp.reconcile_pending(tmp_path, {"flat": ledger}, [], now=NOW)
    assert {r["pending"]: r["status"] for r in results} == {
        "started": "restored",
        "old": "dropped_too_old",
        "fresh": "restored",
    }
    assert sorted(step[1][0] for step in ledger.log) == ["fresh", "started"]
    assert rp._read_journal(tmp_path) == []


def test_a_started_game_whose_restore_fails_stays_in_the_journal(tmp_path):
    ledger = FakeLedger(restore_ok=False)
    ledger.mirror = SimpleNamespace(pick_rows=lambda **kw: [{"pick_id": "started", "status": "superseded"}])
    rp._write_journal(
        tmp_path,
        [
            {
                **_journal_entry("started"),
                "event_start_utc": iso_utc(NOW - timedelta(minutes=5)),
                "at_utc": iso_utc(NOW),
            }
        ],
    )
    results = rp.reconcile_pending(tmp_path, {"flat": ledger}, [], now=NOW + timedelta(minutes=10))
    assert results == [{"pending": "started", "status": "not_restored"}]
    assert [e["pick_id"] for e in rp._read_journal(tmp_path)] == ["started"]


def test_real_ledger_a_crash_before_tip_is_restored_after_the_game_has_started(real, tmp_path, monkeypatch):
    old, start = _open_old(real, "away", 8.5)
    actions = rp.plan_reprice(
        rp.read_open_rows(real.paths.ledgers_db),
        [_real_call("home", -8.5, start)],
        now=datetime.now(UTC),
        window_minutes=30,
    )

    def killed(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(real.ledger, "append_evaluated", killed)
    with pytest.raises(KeyboardInterrupt):
        rp.apply_actions(actions, {"flat": real.ledger}, runtime_root=tmp_path)
    monkeypatch.undo()
    assert _open_ids(real) == []
    # The next run happens after tip: the game has no row at all unless the restore still runs.
    results = rp.reconcile_pending(tmp_path, {"flat": real.ledger}, [], now=start + timedelta(minutes=5))
    assert results == [{"pending": old["pick_id"], "status": "restored"}]
    assert [p for p, _s, _l in _open_ids(real)] == [old["pick_id"]]
    assert rp._read_journal(tmp_path) == []


def test_a_journal_entry_records_the_game_start_and_row_time(tmp_path):
    ledger = FakeLedger()
    rp.apply_actions([_replace("retire_first")], {"flat": ledger}, runtime_root=tmp_path, now_fn=lambda: NOW)
    # Written and cleared within one replacement; capture the entry by failing the write.
    ledger = FakeLedger(fail_append=True, restore_ok=False)
    rp.apply_actions([_replace("retire_first")], {"flat": ledger}, runtime_root=tmp_path, now_fn=lambda: NOW)
    (entry,) = rp._read_journal(tmp_path)
    assert entry["event_start_utc"] == iso_utc(NOW + timedelta(minutes=20))
    assert entry["created_at_utc"] and entry["at_utc"]


def _lock_wait_case(tmp_path, *, on_acquire, deadline=None, now_values=None, order="write_first"):
    ledger = FakeLedger()
    progress = rp.RepriceProgress()
    released: list[Any] = []
    clock = iter(now_values or [NOW, NOW])

    def acquire():
        on_acquire(progress)
        return "handle"

    out = rp.apply_actions(
        [_replace(order)],
        {"flat": ledger},
        runtime_root=tmp_path,
        now_fn=lambda: next(clock),
        deadline=deadline,
        progress=progress,
        buyer_lock_fn=acquire,
        buyer_unlock_fn=released.append,
    )
    return out[0], ledger, released


def test_cancel_during_the_lock_wait_skips_and_releases(tmp_path):
    record, ledger, released = _lock_wait_case(tmp_path, on_acquire=lambda p: p.cancel.set())
    assert record["status"] == "cancelled" and record["after_lock_wait"] is True
    assert ledger.log == [] and released == ["handle"]


def test_a_deadline_that_passes_during_the_lock_wait_skips_and_releases(tmp_path, clock):
    def slow(_progress):
        clock.t += 30.0  # the lock wait runs past the deadline

    record, ledger, released = _lock_wait_case(tmp_path, on_acquire=slow, deadline=clock() + 10.0)
    assert record["status"] == "skipped_budget" and record["after_lock_wait"] is True
    assert ledger.log == [] and released == ["handle"]


def test_retire_first_budget_is_rechecked_after_the_lock_wait(tmp_path, clock):
    def slow(_progress):
        clock.t += 10.0  # leaves less than the retire-first minimum

    deadline = clock() + rp.RETIRE_FIRST_MIN_BUDGET_SECONDS + 5.0  # enough before the wait, not after
    record, ledger, released = _lock_wait_case(
        tmp_path, on_acquire=slow, deadline=deadline, order="retire_first"
    )
    assert record["status"] == "skipped_budget_for_retire_first" and record["after_lock_wait"] is True
    assert ledger.log == [] and released == ["handle"]


def test_enough_budget_after_the_lock_wait_still_replaces(tmp_path, clock):
    record, _ledger, released = _lock_wait_case(
        tmp_path,
        on_acquire=lambda p: setattr(clock, "t", clock.t + 1.0),
        deadline=clock() + rp.RETIRE_FIRST_MIN_BUDGET_SECONDS + 60.0,
        order="retire_first",
    )
    assert record["status"] == "replaced" and released == ["handle"]


def test_a_game_that_starts_during_the_lock_wait_is_not_touched(tmp_path):
    record, ledger, released = _lock_wait_case(
        tmp_path, on_acquire=lambda p: None, now_values=[NOW, NOW + timedelta(minutes=19)]
    )
    assert record["status"] == "skipped_too_close_to_start" and record["after_lock_wait"] is True
    assert ledger.log == [] and released == ["handle"]


def test_the_real_live_lock_held_elsewhere_means_skipped_buyer_busy(tmp_path, monkeypatch):
    from model_prediction.auto_buyer_lock import auto_buyer_live_lock_path
    from model_prediction.daily_lock import acquire_lock, release_lock

    paths = _paths(tmp_path)
    holder = acquire_lock(auto_buyer_live_lock_path(paths))  # another handle: a live pass in progress
    assert holder is not None
    try:
        monkeypatch.setattr(rp, "BUYER_LOCK_WAIT_SECONDS", 0.2)
        ledger = FakeLedger()
        out = rp.apply_actions(
            [_replace("write_first")],
            {"flat": ledger},
            runtime_root=tmp_path,
            now_fn=lambda: NOW,
            buyer_lock_fn=lambda: rp._acquire_buyer_lock(paths),
            buyer_unlock_fn=rp._release_daily_lock,
        )
        assert out[0]["status"] == "skipped_buyer_busy" and ledger.log == []
    finally:
        release_lock(holder)
    # Once the pass is over the replacement goes through and the lock is released again.
    out = rp.apply_actions(
        [_replace("write_first")],
        {"flat": ledger},
        runtime_root=tmp_path,
        now_fn=lambda: NOW,
        buyer_lock_fn=lambda: rp._acquire_buyer_lock(paths),
        buyer_unlock_fn=rp._release_daily_lock,
    )
    assert out[0]["status"] == "replaced"
    again = acquire_lock(auto_buyer_live_lock_path(paths))
    assert again is not None
    release_lock(again)


def test_ledgers_and_pricer_use_the_forecast_data_root_not_the_runtime_root(tmp_path, monkeypatch):
    """The daily builds both on the checkout's data/ (history, registry, workbooks, audit chain)."""
    from model_prediction import main_ledgers

    forecast_root = tmp_path / "repo" / "data"
    monkeypatch.setattr(rp, "forecast_data_root", lambda: forecast_root)
    built: list[Path] = []
    monkeypatch.setattr(main_ledgers, "flat_ledger", lambda root, sport: built.append(Path(root)) or "flat")
    monkeypatch.setattr(main_ledgers, "main_ledger", lambda root, sport: built.append(Path(root)) or "main")
    runtime_paths = SimpleNamespace(data_root=tmp_path / "runtime")
    assert rp._real_ledgers(runtime_paths) == {"flat": "flat", "main": "main"}
    assert built == [forecast_root, forecast_root]


# ---------------------------------------------------------------- BOM, corrupt-journal flag, data root


def test_a_settings_file_with_a_byte_order_mark_still_turns_the_step_on(tmp_path):
    (tmp_path / rp.SETTINGS_FILENAME).write_bytes(
        b"\xef\xbb\xbf" + b'{"mode": "apply", "window_minutes": 20}'
    )
    assert rp.read_settings(tmp_path) == rp.RepriceSettings("apply", 20.0)
    (tmp_path / rp.SETTINGS_FILENAME).write_bytes(b"\xff\xfe{\x00")  # undecodable: off, not an error
    assert rp.read_settings(tmp_path).mode == rp.MODE_OFF


def test_every_run_reports_corrupt_journals_moved_aside_until_they_are_handled(
    tmp_path, patched_rows, caplog
):
    paths = _paths(tmp_path)
    _touch_db(paths)
    _write_settings(paths, "shadow")
    folder = rp._journal_path(paths.runtime_root).parent
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{rp.PENDING_FILENAME}.bad.20261206T000000Z").write_text("{oops", encoding="utf-8")
    for _ in range(2):  # reported on every run, not once
        with caplog.at_level("WARNING"):
            out = rp.run_reprice(paths, now_fn=lambda: NOW, pricer=lambda d: [])
        assert out["status"] == "shadow" and out["bad_journal_files"] == 1
    assert "corrupt pending journal" in caplog.text
    assert len(list(folder.glob(f"{rp.PENDING_FILENAME}.bad.*"))) == 1  # never auto-deleted
    clean = _paths(tmp_path / "other")
    _touch_db(clean)
    _write_settings(clean, "shadow")
    assert rp.run_reprice(clean, now_fn=lambda: NOW, pricer=lambda d: [])["bad_journal_files"] == 0
    assert rp.run_reprice(_paths(tmp_path / "third"), now_fn=lambda: NOW) == {"status": "off"}


def test_run_reprice_hands_the_forecast_data_root_to_the_default_pricer(tmp_path, patched_rows, monkeypatch):
    paths = _paths(tmp_path)
    _touch_db(paths)
    _write_settings(paths, "shadow")
    forecast_root = tmp_path / "repo" / "data"
    monkeypatch.setattr(rp, "forecast_data_root", lambda: forecast_root)
    seen: list[Path] = []

    def fake_default_pricer(data_root, **_kwargs):
        seen.append(Path(data_root))
        return lambda game_date: []

    monkeypatch.setattr(rp, "default_pricer", fake_default_pricer)
    out = rp.run_reprice(paths, now_fn=lambda: NOW)
    assert out["status"] == "shadow"
    assert seen == [forecast_root]
    assert seen != [Path(paths.data_root)]


def test_forecast_data_root_is_the_dailys_ledger_data_directory():
    from model_prediction.config import ledger_path, load_config

    assert rp.forecast_data_root() == Path(ledger_path(load_config())).parent
