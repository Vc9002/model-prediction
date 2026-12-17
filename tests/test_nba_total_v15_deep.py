"""nba-total-v15-deep serve path: pinned bundle, strict features, Flat-only logging."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import StandardScaler

from model_prediction.cli import forecast as forecast_module
from model_prediction.cli import forecast_nba_total_v15_deep as hook
from model_prediction.config import PROJECT_ROOT
from model_prediction.domain import MarketType
from model_prediction.models import nba_total_v15_deep as scoring
from model_prediction.production_registry import ProductionModelRegistry

_COLS = {"tot_cols": ["f_a", "d_a"], "blind_cols": ["f_b"], "sig_cols": ["d_a"]}
_GAME = {
    "base_4layer": 230.0,
    "tot_feats": {"f_a": 1.0, "f_b": 2.0},
    "deep": {"d_a": 3.0, "sos_tot_f": 220.0},
}


def _constant(value: float, width: int) -> DummyRegressor:
    return DummyRegressor(strategy="constant", constant=value).fit(np.zeros((2, width)), [value, value])


def _artifact(root: Path) -> dict:
    def scaler(width: int) -> StandardScaler:
        return StandardScaler().fit(np.array([[0.0] * width, [1.0] * width]))

    bundle = {
        **_COLS,
        "hg_tl1": _constant(1.0, 2),
        "hg_tn": _constant(2.0, 2),
        "xg_tn": _constant(4.0, 2),
        "r_tn": _constant(10.0, 2),
        "sc_tn": scaler(2),
        "tb_r": _constant(1.0, 1),
        "sc_tb": scaler(1),
        "tb_x": _constant(3.0, 1),
        "mod_sig": _constant(3.0, 1),
        "sc_sig": scaler(1),
        "sig_mult": 1.0,
        "k_sig": 1.0,
        "blind_alpha": 2.0,
    }
    raw = pickle.dumps(bundle)
    (root / "bundle.pkl").write_bytes(raw)
    return {
        **_COLS,
        "deep_keys": ["d_a", "sos_tot_f"],
        "bundle_file": "bundle.pkl",
        "bundle_sha256": hashlib.sha256(raw).hexdigest(),
        "artifact_hash": "test",
    }


def test_score_matches_the_research_formula(tmp_path: Path) -> None:
    score = scoring.V15DeepScorer.load(_artifact(tmp_path), tmp_path).score(_GAME)
    mu = 0.55 * 230.0 + 0.45 * 220.0 + 0.30 * 1 + 0.30 * 2 + 0.25 * 4 + 0.15 * 10
    assert score.mean == pytest.approx(mu + 2.0 * (0.65 * 1 + 0.35 * 3))
    assert score.sigma == pytest.approx(math.exp(3.0))
    assert score.p_over(score.mean) == pytest.approx(0.5)
    assert score.p_over(score.mean - 10) > 0.5


def test_missing_bundle_is_a_no_call(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    (tmp_path / "bundle.pkl").unlink()
    with pytest.raises(scoring.NoCall, match="NO_CALL_BUNDLE_MISSING"):
        scoring.V15DeepScorer.load(artifact, tmp_path)


def test_changed_bundle_is_refused_before_it_is_unpickled(tmp_path: Path, monkeypatch) -> None:
    artifact = _artifact(tmp_path)
    (tmp_path / "bundle.pkl").write_bytes(b"not the pinned bytes")
    monkeypatch.setattr(scoring.pickle, "loads", lambda _raw: pytest.fail("unpickled unverified bytes"))
    with pytest.raises(scoring.NoCall, match="NO_CALL_BUNDLE_HASH_MISMATCH"):
        scoring.V15DeepScorer.load(artifact, tmp_path)


def test_artifact_columns_must_match_the_bundle(tmp_path: Path) -> None:
    artifact = {**_artifact(tmp_path), "tot_cols": ["f_a"]}
    with pytest.raises(scoring.NoCall, match="tot_cols differs"):
        scoring.V15DeepScorer.load(artifact, tmp_path)


@pytest.mark.parametrize(
    ("patch", "code"),
    [
        ({"tot_feats": {"f_a": 1.0}}, "NO_CALL_COLUMN_MISSING: f_b"),
        ({"tot_feats": {"f_a": 1.0, "f_b": float("nan")}}, "NO_CALL_COLUMN_MISSING: f_b"),
        ({"deep": {"d_a": 3.0}}, "NO_CALL_COLUMN_MISSING: sos_tot_f"),
        ({"base_4layer": None}, "NO_CALL_COLUMN_MISSING: base_4layer"),
        ({"deep": None}, "NO_CALL_FEATURES_MISSING"),
    ],
)
def test_incomplete_features_are_a_no_call(tmp_path: Path, patch: dict, code: str) -> None:
    scorer = scoring.V15DeepScorer.load(_artifact(tmp_path), tmp_path)
    with pytest.raises(scoring.NoCall, match=code):
        scorer.score({**_GAME, **patch})


DAY = "2030-01-10"
START = "2030-01-11T00:30Z"
NOW = datetime(2030, 1, 10, 18, 0, tzinfo=UTC)


@pytest.fixture
def slate(tmp_path: Path, monkeypatch):
    """One upcoming game with a built day file, a matched total market and a capturing logger."""
    from model_prediction import learned_forward
    from model_prediction import nba_total_v15_deep_day as day_builder

    artifact = _artifact(tmp_path)
    state = SimpleNamespace(
        fingerprint="same",
        available=True,
        ask=0.52,
        market=True,
        logged=[],
        market_type=None,
        game={
            **_GAME,
            "home_team": "Home Club",
            "away_team": "Away Club",
            "start_utc": START,
            "no_call": None,
            "injuries": {"fingerprint": "same", "home": [], "away": []},
        },
    )

    def write_day() -> None:
        path = day_builder.day_file_path(day_builder.work_dir(tmp_path), DAY)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": day_builder.SCHEMA_VERSION,
            "day": DAY,
            "as_of_utc": NOW.isoformat(),
            "games": {"1": state.game} if state.game else {},
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    entry = SimpleNamespace(available=True)
    monkeypatch.setattr(
        hook.ProductionModelRegistry,
        "load",
        lambda _root: SimpleNamespace(entries={hook.MODEL_ID: entry} if state.available else {}),
    )
    monkeypatch.setattr(hook, "_load_exact", lambda _id, _path: (artifact, None))
    monkeypatch.setattr(
        hook.RuntimePaths,
        "resolve",
        lambda **_kw: SimpleNamespace(runtime_root=tmp_path, models_root=tmp_path),
    )
    monkeypatch.setattr(hook, "utc_now", lambda: NOW)
    event = {"id": "1", "date": START}
    monkeypatch.setattr(
        hook, "ESPNClient", lambda: SimpleNamespace(scoreboard=lambda *_a: {"events": [event]})
    )
    monkeypatch.setattr(learned_forward, "_teams", lambda _event: ("Away Club", "Home Club"))
    monkeypatch.setattr(hook, "_total_rows", lambda *_a: [{}])
    monkeypatch.setattr(hook, "_matches_game", lambda *_a: True)
    monkeypatch.setattr(
        forecast_module,
        "_select_nba_total_market",
        lambda _rows, as_of: (
            {
                "line": 200.5,
                "market_slug": "slug",
                "long": {"ask": state.ask},
                "short": {"ask": state.ask},
            }
            if state.market
            else None
        ),
    )
    monkeypatch.setattr(day_builder, "injury_states", lambda *_a: {"1": {"fingerprint": state.fingerprint}})

    def capture(model_id, contracts, **kwargs):
        state.logged = [(model_id, contract) for contract in contracts]
        state.market_type = kwargs["market_type"]
        for contract in contracts:
            kwargs["snapshot_for"](contract)
            kwargs["rationale_for"](contract)
        return {"logged": len(contracts)}

    monkeypatch.setattr(hook, "_log_contracts", capture)

    def run(write: bool = True) -> dict:
        if write:
            write_day()
        return hook.log_nba_total_v15_deep(
            args_date=DAY, config={}, registry=None, bans=None, flat_ledger=object(), data_root=tmp_path
        )

    state.run = run
    return state


def test_a_priced_game_is_logged_as_a_total_under_its_own_id(slate) -> None:
    summary = slate.run()
    assert summary["status"] == "ok"
    assert summary["logged"] == 1
    assert slate.market_type is MarketType.TOTAL
    ((model_id, contract),) = slate.logged
    assert model_id == "nba-total-v15-deep"
    assert (contract["selection"], contract["line"]) == ("over", 200.5)
    assert contract["injuries"]["fingerprint"] == "same"


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda s: setattr(s, "fingerprint", "new report"), "NO_CALL_INJURY_CHANGED_SINCE_BUILD"),
        (lambda s: setattr(s, "game", None), "NO_CALL_GAME_MISSING"),
        (lambda s: s.game.update(home_team="Other Club"), "NO_CALL_GAME_MISMATCH"),
        (lambda s: s.game.update(start_utc="2030-01-11T03:00Z"), "NO_CALL_GAME_MISMATCH"),
        (lambda s: s.game.update(no_call="NO_CALL_BUILD_SAID_SO"), "NO_CALL_BUILD_SAID_SO"),
        (lambda s: s.game.update(deep=None), "NO_CALL_FEATURES_MISSING"),
        (lambda s: setattr(s, "market", False), "NO_CALL_NO_MARKET"),
        (lambda s: setattr(s, "ask", None), "NO_CALL_NO_ASK"),
    ],
)
def test_a_game_that_cannot_be_priced_logs_nothing(slate, change, code: str) -> None:
    change(slate)
    summary = slate.run()
    assert summary["logged"] == 0
    assert summary["no_calls"] == {code: 1}


def test_no_day_file_logs_nothing(slate) -> None:
    assert slate.run(write=False) == {
        "status": "unavailable",
        "logged": 0,
        "reason": "NO_CALL_DAY_FILE_MISSING",
    }


def test_disabled_entry_turns_the_model_off(slate) -> None:
    slate.available = False
    assert slate.run() == {"status": "off"}


def test_failures_do_not_reach_the_daily_task(monkeypatch) -> None:
    def boom(**_kw):
        raise RuntimeError("scoreboard down")

    monkeypatch.setattr(hook, "log_nba_total_v15_deep", boom)
    assert hook.run_nba_total_v15_deep_best_effort()["status"] == "unavailable"


def test_registered_shadow_with_no_champion_or_challenger_route() -> None:
    registry = ProductionModelRegistry.load(PROJECT_ROOT)
    entry = registry.entries[hook.MODEL_ID]
    assert entry.available
    assert registry.champion("NBA", "total").model_id != hook.MODEL_ID
    primary = registry.challenger("NBA", "total")
    assert primary is None or primary.model_id != hook.MODEL_ID
    artifact, problem = hook._load_exact(hook.MODEL_ID, hook.ARTIFACT_PATH)
    assert problem is None
    assert artifact["bundle_sha256"].startswith("dccdf0701139")


_STUB = {
    "event_id": "1",
    "start_utc": START,
    "home_name": "Boston Celtics",
    "away_name": "Washington Wizards",
}
_OUT = [["Player, A", "Out"]]


def _index(players):
    return SimpleNamespace(team_report=lambda *_a: SimpleNamespace(players=players))


@pytest.mark.parametrize(
    ("feature_players", "guard_players", "expected"),
    [
        (_OUT, _OUT, False),
        (_OUT, [], True),  # cleared in the newest report, carried forward in the research index
        (None, [], True),
        ([], _OUT, True),
        (_OUT, None, False),  # the guard's own reason already makes it a no-call
    ],
)
def test_features_and_guard_must_list_the_same_injuries(feature_players, guard_players, expected) -> None:
    from model_prediction.nba_total_v15_deep_day import sources_disagree

    guard = {"home": {"players": guard_players}, "away": {"players": guard_players}}
    assert sources_disagree(_index(feature_players), DAY, _STUB, guard, NOW) is expected


def test_a_fresh_republish_of_the_same_players_is_visible_without_changing_the_fingerprint(
    monkeypatch,
) -> None:
    from model_prediction import nba_total_v15_deep_day as day_builder

    def states(fresh: bool):
        def team_report(_day, _away, _home, _team, when):
            stale = when > NOW and not fresh
            return SimpleNamespace(players=None if stale else [], reason=None, observed_at_utc="x")

        monkeypatch.setattr(
            day_builder.fwd, "live_injury_index", lambda *_a: SimpleNamespace(team_report=team_report)
        )
        return day_builder.injury_states(Path("unused"), DAY, [_STUB], NOW)["1"]

    monkeypatch.setattr(day_builder.nba_injury_live, "load_reports", lambda *_a: [])
    monkeypatch.setattr(day_builder.nba_injury_live, "load_rows", lambda *_a: [])
    before, after = states(fresh=False), states(fresh=True)
    assert before["fingerprint"] == after["fingerprint"]
    assert before["fresh_at_tip"] != after["fresh_at_tip"]


def test_injury_rows_observed_after_as_of_are_dropped() -> None:
    from model_prediction.nba_total_v15_deep_day import _as_of_injury_index

    early, late = "2030-01-10T17:00:00+00:00", "2030-01-10T19:00:00+00:00"
    index = SimpleNamespace(
        _dates={DAY: {"reports": [[early, []], [late, []]], "teams": {"BOS": [[early, []], [late, _OUT]]}}}
    )
    kept = _as_of_injury_index(index, DAY, NOW)._dates[DAY]
    assert kept["reports"] == [[early, []]]
    assert kept["teams"] == {"BOS": [[early, []]]}
    assert DAY not in _as_of_injury_index(index, DAY, datetime(2030, 1, 10, tzinfo=UTC))._dates


def test_build_day_applies_the_injury_guard_and_rebuilds_on_freshness(monkeypatch, tmp_path: Path) -> None:
    from model_prediction import nba_total_v15_deep_day as day_builder

    stub = {**_STUB, "season_type": 2, "home_id": "2", "away_id": "27"}
    side = {"players": [], "reason": None}
    state = {"home": side, "away": side, "fingerprint": "f", "fresh_at_tip": [False, False]}
    monkeypatch.setattr(day_builder, "pregame_games", lambda *_a: [stub])
    monkeypatch.setattr(day_builder.fwd, "_schedule_after_holdout", lambda *_a: [])
    monkeypatch.setattr(day_builder, "_boxes", lambda *_a: {})
    monkeypatch.setattr(day_builder, "stale_box_teams", lambda *_a: set())
    monkeypatch.setattr(day_builder, "completed_event_ids", lambda *_a: set())
    monkeypatch.setattr(day_builder, "injury_states", lambda *_a: {"1": dict(state)})
    monkeypatch.setattr(day_builder, "_compute_features", lambda *_a: ({}, {}, _index(_OUT)))

    def build():
        return day_builder.build_day(
            DAY, as_of=NOW, runtime_root=tmp_path, out_dir=tmp_path, scoreboard=lambda _d: {}
        )

    assert build()["no_call"] == {"1": day_builder.NO_CALL_INJURY_SOURCES_DISAGREE}
    assert build()["result"] == "unchanged"
    state["fresh_at_tip"] = [True, True]
    assert build()["result"] == "built"


def _flat(*rows: dict) -> SimpleNamespace:
    return SimpleNamespace(open_rows=lambda: list(rows))


@pytest.mark.parametrize(
    "rows, logged",
    [
        ([], 1),
        # The line is part of the ledger's duplicate key: a moved line must not add a second row.
        ([{"event_id": "1", "model_version": hook.MODEL_ID, "line": "199.5"}], 0),
        ([{"event_id": "1", "model_version": "nba-anchor-v10", "line": "199.5"}], 1),
    ],
)
def test_only_missing_skips_games_that_already_have_an_open_row(slate, rows: list, logged: int) -> None:
    slate.run()
    slate.logged = []
    summary = hook.log_nba_total_v15_deep(
        args_date=DAY,
        config={},
        registry=None,
        bans=None,
        flat_ledger=_flat(*rows),
        data_root=".",
        only_missing=True,
    )
    assert len(slate.logged) == logged
    assert summary.get("logged", 0) == logged


@pytest.fixture
def after_build(tmp_path: Path, monkeypatch):
    """``log_after_day_build`` with the ledger, pricing context and logger replaced."""
    from model_prediction import config as config_module
    from model_prediction import main_ledgers, nba_pretip_reprice

    calls: list[dict] = []
    lock_path = tmp_path / "daily.lock"
    monkeypatch.setattr(
        hook.RuntimePaths,
        "resolve",
        lambda **_kw: SimpleNamespace(daily_lock=lock_path, runtime_root=tmp_path),
    )
    monkeypatch.setattr(hook, "LOCK_WAIT_SECONDS", 0.0)
    entry = SimpleNamespace(available=True)
    monkeypatch.setattr(
        hook.ProductionModelRegistry, "load", lambda _root: SimpleNamespace(entries={hook.MODEL_ID: entry})
    )
    monkeypatch.setattr(hook, "_load_exact", lambda _id, _path: ({}, None))
    monkeypatch.setattr(config_module, "load_config", dict)
    monkeypatch.setattr(hook, "is_sport_daily_enabled", lambda *_a: True)
    monkeypatch.setattr(nba_pretip_reprice, "_load_pricing_context", lambda: ({}, "registry", "bans"))
    monkeypatch.setattr(nba_pretip_reprice, "forecast_data_root", lambda: tmp_path)
    monkeypatch.setattr(main_ledgers, "flat_ledger", lambda root, sport: (root, sport, "flat"))
    monkeypatch.setattr(hook, "_every_game_has_a_row", lambda *_a: False)
    monkeypatch.setattr(
        hook, "log_nba_total_v15_deep", lambda **kwargs: calls.append(kwargs) or {"logged": 1}
    )
    return SimpleNamespace(calls=calls, lock_path=lock_path, root=tmp_path, entry=entry)


def test_after_a_build_missing_games_go_to_the_flat_ledger_only(after_build) -> None:
    from model_prediction.daily_lock import acquire_lock, release_lock

    assert hook.log_after_day_build(DAY) == {"logged": 1}
    (call,) = after_build.calls
    assert call["only_missing"] is True
    assert call["flat_ledger"] == (after_build.root, "nba", "flat")
    assert call["args_date"] == DAY
    lock = acquire_lock(after_build.lock_path)
    assert lock is not None, "the daily lock was not released"
    release_lock(lock)


def test_after_a_build_nothing_is_written_while_the_daily_lock_is_held(after_build) -> None:
    from model_prediction.daily_lock import acquire_lock, release_lock

    held = acquire_lock(after_build.lock_path)
    try:
        assert hook.log_after_day_build(DAY)["status"] == "daily_lock_busy"
    finally:
        release_lock(held)
    assert after_build.calls == []


def test_after_a_build_a_failure_does_not_reach_the_worker(after_build, monkeypatch) -> None:
    from model_prediction import nba_pretip_reprice

    def boom() -> None:
        raise OSError("config unreadable")

    monkeypatch.setattr(nba_pretip_reprice, "_load_pricing_context", boom)
    assert hook.log_after_day_build(DAY)["status"] == "unavailable"


@pytest.mark.parametrize(
    "argv, result, logs",
    [
        ([], "built", True),
        ([], "unchanged", True),
        ([], "no_games", False),
        (["--date", DAY], "built", False),
        (["--as-of", "2030-01-10T18:00:00Z"], "built", False),
        (["--out-dir", "replay"], "built", False),
    ],
)
def test_only_a_scheduled_day_build_logs_rows(
    tmp_path: Path, monkeypatch, argv: list, result: str, logs: bool
) -> None:
    from model_prediction import nba_total_v15_deep_day as day_builder
    from model_prediction.data_sources import espn

    logged: list[str] = []
    monkeypatch.setattr(
        day_builder.RuntimePaths, "resolve", lambda **_kw: SimpleNamespace(runtime_root=tmp_path)
    )
    monkeypatch.setattr(espn, "ESPNClient", lambda: None)
    monkeypatch.setattr(day_builder, "build_day", lambda *_a, **_k: {"result": result})
    monkeypatch.setattr(hook, "log_after_day_build", lambda day: logged.append(day) or {})
    assert day_builder.main(argv) == 0
    assert bool(logged) is logs


@pytest.mark.parametrize(
    "rows, start, done",
    [
        ([], "2030-01-11T00:30Z", False),
        ([{"event_id": "1", "model_version": hook.MODEL_ID}], "2030-01-11T00:30Z", True),
        ([], "2030-01-10T17:00Z", True),
    ],
)
def test_the_daily_lock_is_only_needed_while_a_pre_tip_game_has_no_row(
    slate, tmp_path: Path, rows: list, start: str, done: bool
) -> None:
    slate.game["start_utc"] = start
    slate.run()
    assert hook._every_game_has_a_row(DAY, tmp_path, _flat(*rows)) is done


def test_a_game_the_day_file_refused_needs_no_lock(slate, tmp_path: Path) -> None:
    slate.game["no_call"] = "NO_CALL_LINEUP_MISSING"
    slate.run()
    assert hook._every_game_has_a_row(DAY, tmp_path, _flat()) is True


@pytest.mark.parametrize("off", ["rows", "registry", "sport", "artifact"])
def test_a_pass_with_nothing_to_log_never_waits_for_the_daily_lock(after_build, monkeypatch, off) -> None:
    from model_prediction.daily_lock import acquire_lock, release_lock

    if off == "rows":
        monkeypatch.setattr(hook, "_every_game_has_a_row", lambda *_a: True)
    elif off == "registry":
        after_build.entry.available = False
    elif off == "sport":
        monkeypatch.setattr(hook, "is_sport_daily_enabled", lambda *_a: False)
    else:
        monkeypatch.setattr(hook, "_load_exact", lambda _id, _path: (None, "missing"))
    held = acquire_lock(after_build.lock_path)
    try:
        status = hook.log_after_day_build(DAY)["status"]
    finally:
        release_lock(held)
    assert status == {"rows": "ok", "artifact": "unavailable"}.get(off, "off")
    assert after_build.calls == []
