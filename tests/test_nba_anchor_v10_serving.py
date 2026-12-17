"""nba-anchor-v10 as the NBA spread and total CHAMPION (operator override 2026-11-28).

The champion route is set the way the coordinator will set it, with ``model_promotion.promote`` on a
temp copy of ``config/`` (never the real config, never the real runtime DB). Rows are written through
real ledgers; the registry is the real one loaded from that copy.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from model_prediction import calibration_pipeline, model_promotion
from model_prediction.cli import forecast as forecast_cli
from model_prediction.cli import forecast_nba_anchor_v10 as v10
from model_prediction.cli import forecast_nba_spread_challengers as spread_challengers
from model_prediction.config import load_config
from model_prediction.domain import League
from model_prediction.entities import CanonicalTeam
from model_prediction.features import nba_player_availability
from model_prediction.learned_replay import validate_decision_snapshot
from model_prediction.main_ledgers import MultiSportPickLedger
from model_prediction.model_lifecycle import validate_lifecycle_contract
from model_prediction.production_registry import ProductionModelRegistry, compute_artifact_hash
from tests.test_nba_serving_plumbing import (
    CLIPPERS,
    HISTORY,
    NOW,
    SPURS,
    _event,
    _spread_row,
    _total_row,
)

REPO = Path(__file__).resolve().parents[1]
V10 = "nba-anchor-v10"
GOLDEN = REPO / "tests" / "fixtures" / "nba_anchor_v10_serving" / "rollback_baseline.json"
AVAILABILITY = {"availability_points_gap": 2.0, "availability_total_loss": 6.0}


def _copy_config_without_v10_route(target: Path) -> None:
    """``config/`` without v10's Flat route, for tests that count another champion's own Flat rows."""
    shutil.copytree(REPO / "config", target / "config")
    path = target / "config" / "production.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    routes = config["prediction_service"]["challengers"]["NBA"]
    routes["spread"] = [model_id for model_id in routes["spread"] if model_id != V10]
    path.write_text(yaml.dump(config, default_flow_style=False, sort_keys=False), encoding="utf-8")


def _baseline_config(target: Path) -> None:
    """Copy ``config/`` and put NBA spread / total back on v9 / v9.2 in the temp yaml only, so the tests mean
    the same thing before and after the real promotion has been run on the checked-in file."""
    shutil.copytree(REPO / "config", target / "config")
    path = target / "config" / "production.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    service = config["prediction_service"]
    service["champions"]["NBA"]["spread"] = "nba-spread-margin-v9"
    service["champions"]["NBA"]["total"] = "nba-total-margin-v9.2"
    for entry in service["models"]:
        if entry["model_id"] == V10:
            entry["rollback_model"] = "nba-spread-margin-v9"
            # The checked-in file demotes v10 to rollback once v12 (spread) and v14 (total) serve.
            entry["serving_status"] = "production"
    path.write_text(yaml.dump(config, default_flow_style=False, sort_keys=False), encoding="utf-8")


def _promote_in(repo: Path, runtime: Path, markets: tuple[str, ...]) -> None:
    patch = pytest.MonkeyPatch()
    patch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(runtime))
    try:
        assert model_promotion._db_path(repo).is_relative_to(runtime.parent)  # never the real runtime DB
        for market in markets:
            model_promotion.promote(
                sport="NBA",
                market=market,
                new_model_id=V10,
                approved_by="test",
                market_evidence_unavailable_reason="test: operator override, no market claim",
                repo_root=repo,
            )
    finally:
        patch.undo()


@pytest.fixture(scope="module")
def promoted_repo(tmp_path_factory) -> Path:
    """A temp repo whose champion route names nba-anchor-v10 for NBA spread and total."""
    root = tmp_path_factory.mktemp("promoted")
    repo = root / "repo"
    _baseline_config(repo)
    _promote_in(repo, root / "runtime", ("spread", "total"))
    return repo


@pytest.fixture
def repo(promoted_repo: Path, tmp_path: Path) -> Path:
    """A private copy per test, so a test may tamper with artifacts."""
    target = tmp_path / "repo"
    shutil.copytree(promoted_repo / "config", target / "config")
    return target


@pytest.fixture
def unpromoted_repo(tmp_path: Path) -> Path:
    """v9 / v9.2 are the champions (the rollback state), whatever the checked-in file says."""
    target = tmp_path / "repo_unpromoted"
    _baseline_config(target)
    return target


@pytest.fixture
def spread_only_repo(tmp_path: Path) -> Path:
    """The state between the coordinator's two promote commands: v10 serves spread, v9.2 still serves total."""
    target = tmp_path / "repo_spread_only"
    _baseline_config(target)
    _promote_in(target, tmp_path / "runtime", ("spread",))
    return target


def _slate_env(monkeypatch, repo: Path, tmp_path: Path, *, market: str, rows: list[dict], events: list[dict]):
    """The slate environment of test_nba_serving_plumbing, but with the REAL registry of ``repo``."""
    if os.environ.get("MODEL_PREDICTION_LEDGER_AUTHORITY") != "sqlite":
        monkeypatch.setenv("MODEL_PREDICTION_LEDGER_MIRROR", "0")
    monkeypatch.setattr(forecast_cli, "PROJECT_ROOT", repo)
    monkeypatch.setattr(v10, "PROJECT_ROOT", repo)
    monkeypatch.setattr(spread_challengers, "PROJECT_ROOT", repo)
    monkeypatch.setattr(forecast_cli, "utc_now", lambda: NOW)
    monkeypatch.setattr(forecast_cli.FeatureStore, "games_before", lambda *args: list(HISTORY))
    archive = tmp_path / "polymarket_snapshots.jsonl"
    archive.write_text("{}\n", encoding="utf-8")
    prepared = []
    for row in rows:
        row = dict(row)
        lineage = forecast_cli._canonical_market_snapshot_lineage(row, archive)
        if lineage is not None:
            row["_lineage"] = lineage
        prepared.append(row)
    monkeypatch.setattr(
        forecast_cli, "_read_polymarket_snapshot_rows", lambda path: [dict(r) for r in prepared]
    )
    monkeypatch.setattr(
        nba_player_availability, "compute_nba_matchup_availability", lambda *a, **k: dict(AVAILABILITY)
    )
    monkeypatch.setattr(
        calibration_pipeline, "load_serving_calibrator", lambda *a, **k: (None, {"status": "test"})
    )
    monkeypatch.setattr(
        forecast_cli, "ESPNClient", lambda: SimpleNamespace(scoreboard=lambda *args: {"events": events})
    )


@pytest.fixture
def sqlite_runtime(monkeypatch, repo, tmp_path):
    """SQLite-authority ledgers mirrored under a temp runtime root: superseded rows stay queryable."""
    from model_prediction.runtime_paths import RuntimePaths

    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path / "runtime"))
    monkeypatch.setenv("MODEL_PREDICTION_LEDGER_AUTHORITY", "sqlite")
    monkeypatch.delenv("MODEL_PREDICTION_LEDGER_MIRROR", raising=False)
    return RuntimePaths.resolve(repo_root=repo)


def _all_rows(paths, tier: str) -> list[dict]:
    """Every stored row of a tier, retired ones included (``ledger.rows()`` hides superseded rows)."""
    from model_prediction.runtime_ledger_store import RuntimeLedgerStore

    store = RuntimeLedgerStore(paths)
    try:
        return store.pick_rows(tier=tier)
    finally:
        store.close()


def _registry_and_bans():
    teams = {
        name: CanonicalTeam(f"nba-{i}", League.NBA, name, name, True, None, None, ())
        for i, name in enumerate((CLIPPERS, SPURS, "Denver Nuggets"))
    }
    return (
        SimpleNamespace(resolve=lambda league, team, start: teams[team]),
        SimpleNamespace(check=lambda league, team_id: (None, False)),
    )


def _run(market: str, tmp_path: Path, *, with_main: bool = True, flat=None, main=None):
    registry, bans = _registry_and_bans()
    flat = flat if flat is not None else MultiSportPickLedger(tmp_path / "flat", flat=True)
    main = main if main is not None else (MultiSportPickLedger(tmp_path / "main") if with_main else None)
    sport = getattr(forecast_cli, f"_forecast_nba_{market}_sport")
    result = sport(
        data_root=tmp_path,
        args_date="2026-11-19",
        config=load_config(),
        registry=registry,
        bans=bans,
        flat_ledger=flat,
        main_ledger=main,
    )
    return result, flat, main


def _rows_for(market: str):
    return [_spread_row("Los Angeles Clippers")] if market == "spread" else [_total_row()]


def _serve(monkeypatch, repo, tmp_path, market, rows=None, **kwargs):
    events = [_event("401", CLIPPERS, SPURS)]
    _slate_env(monkeypatch, repo, tmp_path, market=market, rows=rows or _rows_for(market), events=events)
    return _run(market, tmp_path, **kwargs)


# --------------------------------------------------------------------------- registry and promote


def test_promoted_temp_config_routes_v10_and_records_each_old_champion(promoted_repo):
    registry = ProductionModelRegistry.load(promoted_repo)
    for market in ("spread", "total"):
        champion = registry.champion("NBA", market)
        assert champion.model_id == V10 and champion.available, champion.load_error
    entry = registry.entries[V10]
    assert entry.promotion_basis == "operator_override" and entry.evidence_status == "historical_only"
    # One id serves both markets, so promote's single rollback pointer holds only the LAST promoted market's
    # old champion (total first would hold the spread one). The old champions stay registered and available.
    assert entry.rollback_model == "nba-total-margin-v9.2"
    for old in ("nba-spread-margin-v9", "nba-total-margin-v9.2"):
        assert registry.entries[old].available
    # (the whole-registry invariant already fails on unrelated NCAAB/WNBA/MLB lines; only NBA is judged)
    for market in ("spread", "total"):
        contract = registry.lifecycle_contract("NBA", market)
        assert contract.serving_status == "production"
        errors = validate_lifecycle_contract(contract, entries_by_id=registry.entries)
        challenger = contract.challenger_model_id
        if challenger is None:
            assert errors == []
            continue
        # 2026-12-15: NBA spread gained three Flat-only shadows (like the moneyline shadows already
        # there), so the contract now names the first routed shadow. A research artifact is registered
        # without a promotion freeze timestamp/protocol hash by design; the freeze gate reports exactly
        # those two gaps and nothing about the champion, sport/market or artifact hash.
        assert errors == [
            f"({contract.sport}, {market}): challenger '{challenger}' has no valid artifact-bound freeze timestamp",
            f"({contract.sport}, {market}): challenger '{challenger}' has no artifact-bound promotion protocol hash",
        ]


def test_checked_in_registry_routes_v10_last_on_spread_and_nowhere_else():
    registry = ProductionModelRegistry.load(REPO)
    entry = registry.entries[V10]
    assert entry.available and entry.market == "spread,total" and entry.implementation == "json_artifact"
    artifact = json.loads((REPO / "config/models/nba-anchor-v10.json").read_text(encoding="utf-8"))
    assert entry.artifact_hash == artifact["artifact_hash"] == compute_artifact_hash(artifact)
    # The route is set by model_promotion, never by hand (the champions map is not asserted here: it moves).
    config = yaml.safe_load((REPO / "config/production.yaml").read_text(encoding="utf-8"))
    # 2026-11-29 (quick-261129-mfu): NBA moneyline gained two shadow challengers, so the NBA route is no longer
    # empty; the invariant that matters is that v10 itself is never routed as a challenger.
    # 2026-12-15: NBA spread gained three Flat-only shadows (anchor v11, margin v9.1, engine control).
    nba_routes = config["prediction_service"]["challengers"]["NBA"]
    routed_ids = {model_id for ids in nba_routes.values() for model_id in ids}
    # 2026-12-16 operator ask: v10 logs paper picks again. It is last on spread, so it is never a primary, and
    # there is no total key (v10 would be its primary); the total Flat rows are switched on by the spread route.
    assert nba_routes["spread"][-1] == V10 and len(nba_routes["spread"]) > 1
    assert V10 not in nba_routes["moneyline"]
    assert set(nba_routes) <= {"moneyline", "spread"}
    champions = config["prediction_service"]["champions"]["NBA"]
    assert V10 not in {champions["spread"], champions["total"], champions["moneyline"]}
    assert routed_ids.isdisjoint({"nba-anchor-v12-spread", "nba-spread-v13"})


def test_production_artifact_derives_from_the_research_artifact():
    research = json.loads((REPO / "config/models/research/nba-anchor-v10.json").read_text(encoding="utf-8"))
    production = json.loads((REPO / "config/models/nba-anchor-v10.json").read_text(encoding="utf-8"))
    for market in ("spread", "total"):
        shipped, base = production["markets"][market], research["markets"][market]
        assert shipped["main_min_edge"] == -1.0  # no edge floor: every call with an anchor is Main
        assert {k: v for k, v in shipped.items() if k != "main_min_edge"} == {
            k: v for k, v in base.items() if k != "main_min_edge"
        }
        assert shipped["lambda"] == 0.0
    assert production["fee_coefficient"] == research["fee_coefficient"]
    assert production["underlying_model"] == research["underlying_model"]
    for market, model_id in production["underlying_model"].items():
        engine = json.loads((REPO / f"config/models/research/{model_id}.json").read_text(encoding="utf-8"))
        assert production["underlying_artifact_hash"][market] == engine["artifact_hash"]


# --------------------------------------------------------------------------- serving: rows


@pytest.mark.parametrize("market", ["spread", "total"])
def test_champion_v10_writes_main_and_flat_rows_with_the_v10_identity(monkeypatch, repo, tmp_path, market):
    result, flat, main = _serve(monkeypatch, repo, tmp_path, market)
    assert result["model_version"] == V10 and result.get("status") != "blocked"
    flat_rows, main_rows = flat.rows(), main.rows()
    assert len(flat_rows) == 1 and len(main_rows) == 1
    for row in (flat_rows[0], main_rows[0]):
        assert row["model_version"] == V10 and row["market_type"] == market
        assert row["calibration_method"] == "anchor_normal"
        assert row["decision"] == "CALL" and float(row["units"]) > 0
    snapshot = json.loads(flat_rows[0]["model_input_snapshot_json"])
    assert snapshot["model_source"] == f"nba-{market}-margin-v9-1" and snapshot["lambda"] == 0.0
    assert snapshot["main_eligible"] is True and snapshot["anchor_source"] == "polymarket_mid"
    # The ledger replays the snapshot on append; replaying it again here proves the stored row re-derives.
    assert validate_decision_snapshot(snapshot, flat_rows[0]) == pytest.approx(
        float(flat_rows[0]["model_probability"]), abs=2e-6
    )
    assert result["main_logged"] == 1 and result["logged"] == 1
    assert [c["event_id"] for c in result["priced_contracts"]] == ["401"]
    assert "anchor_v10_inputs" not in result


@pytest.mark.parametrize("market", ["spread", "total"])
def test_champion_v10_stores_the_devigged_edge_and_leaves_stakes_on_the_ask(
    monkeypatch, repo, tmp_path, market
):
    """Operator 2026-11-30: the stored edge is consensus minus the devigged two-sided Polymarket price.
    Units are still sized from the ask (request.american_odds), so the stake must not move."""
    _, flat, main = _serve(monkeypatch, repo, tmp_path, market)
    snapshot = json.loads(flat.rows()[0]["model_input_snapshot_json"])
    ask, opp_ask, probability = snapshot["ask"], snapshot["opp_ask"], snapshot["probability"]
    devig_prob = ask / (ask + opp_ask)
    assert opp_ask is not None and 0.0 < opp_ask < 1.0
    assert snapshot["devig_prob"] == pytest.approx(devig_prob, abs=1e-6)
    assert snapshot["devig_edge"] == pytest.approx(probability - devig_prob, abs=1e-6)
    # The raw gap is untouched: T-B and net-edge pricing still read the ask.
    assert snapshot["gross_gap"] == pytest.approx(probability - ask, abs=1e-6)
    for row in (flat.rows()[0], main.rows()[0]):
        assert float(row["edge"]) == pytest.approx(snapshot["devig_edge"], abs=1e-6)
        assert row["trade_candidate"] == str(float(row["edge"]) > 0)
        assert float(row["units"]) >= 1.0  # sized from the ask, not zeroed by a thin devigged edge


def test_devig_market_probability_needs_both_sides():
    assert v10.devig_market_probability(0.51, 0.50) == pytest.approx(0.51 / 1.01)
    assert v10.devig_market_probability(0.50, 0.50) == pytest.approx(0.5)
    for ask, opp in ((None, 0.5), (0.5, None), (0.0, 0.5), (0.5, 1.0), (1.2, 0.5)):
        assert v10.devig_market_probability(ask, opp) is None


@pytest.mark.parametrize("market", ["spread", "total"])
def test_champion_v10_leaves_no_second_copy_from_the_side_logger(
    monkeypatch, repo, tmp_path, sqlite_runtime, market
):
    """Counted per tier over EVERY stored row, with a rerun: one v10 row per game and market, nothing
    superseded by a twin."""
    _, flat, main = _serve(monkeypatch, repo, tmp_path, market)
    again, _, _ = _run(market, tmp_path, flat=flat, main=main)
    for tier in ("flat", "main"):
        rows = _all_rows(sqlite_runtime, tier)
        assert [(r["model_version"], r["status"]) for r in rows] == [(V10, "open")]
    assert again["logged"] == 0 and len(again["duplicate_pick_ids"]) == 1
    assert len(again["main_duplicate_pick_ids"]) == 1
    assert not any(r["model_version"].startswith("nba-spread-margin") for r in flat.rows() + main.rows())


def test_champion_v10_prices_the_underlying_v91_engine_not_v9_or_v2(monkeypatch, repo, tmp_path):
    seen = []
    real = v10.engine_for

    def spy(underlying):
        seen.append(underlying["model_version"])
        return real(underlying)

    monkeypatch.setattr(forecast_cli, "nba_anchor_v10_engine", spy)
    for market in ("spread", "total"):
        (tmp_path / market).mkdir()
        _serve(monkeypatch, repo, tmp_path / market, market)
    assert set(seen) == {"nba-spread-margin-v9-1", "nba-total-margin-v9-1"}


# --------------------------------------------------------------------------- serving: no-call and blocked


def _wide_total_row() -> dict:
    row = _total_row()
    row["long"] = {"ask": 0.50, "bid": 0.03, "description": "Over"}
    row["short"] = {"ask": 0.53, "bid": 0.01, "description": "Under"}
    return row


def test_a_game_without_an_anchor_is_a_no_call_never_a_guess(monkeypatch, repo, tmp_path):
    """Wider-than-10-point books carry no usable mid and no consensus is captured: no row at all."""
    result, flat, main = _serve(monkeypatch, repo, tmp_path, "total", rows=[_wide_total_row()])
    assert flat.rows() == [] and main.rows() == []
    assert result["anchor_v10"]["skip_counts"] == {"NO_CALL_ANCHOR_MISSING": 1}
    assert result["priced_contracts"] == []
    # Still an evaluated slot, so the refresh cannot reopen an earlier run's row for this game.
    assert result["candidates"] == [
        {"event_id": "401", "market_type": "total", "reason": "NO_CALL_ANCHOR_MISSING"}
    ]


@pytest.mark.parametrize("market", ["spread", "total"])
def test_missing_underlying_engine_blocks_and_never_serves_an_older_model(
    monkeypatch, repo, tmp_path, market
):
    (repo / f"config/models/research/nba-{market}-margin-v9-1.json").unlink()
    result, flat, main = _serve(monkeypatch, repo, tmp_path, market)
    assert result["status"] == "blocked" and result["model_version"] == V10
    assert "underlying engine artifact unreadable" in result["reason"]
    assert result["priced_contracts"] == [] and flat.rows() == [] and main.rows() == []


def test_a_changed_underlying_engine_is_not_the_pinned_one(monkeypatch, repo, tmp_path):
    path = repo / "config/models/research/nba-total-margin-v9-1.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["margin_sd"] = float(payload.get("margin_sd", 12.0)) + 1.0
    payload["artifact_hash"] = compute_artifact_hash(payload)  # self-consistent, but not the pinned engine
    path.write_text(json.dumps(payload), encoding="utf-8")
    result, flat, _ = _serve(monkeypatch, repo, tmp_path, "total")
    assert result["status"] == "blocked" and "was pinned to" in result["reason"]
    assert flat.rows() == []


def test_a_broken_v10_artifact_blocks_even_though_the_route_still_names_it(monkeypatch, repo, tmp_path):
    path = repo / "config/models/nba-anchor-v10.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["fee_coefficient"] = 0.5  # hash no longer matches: the registry entry is unavailable
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert ProductionModelRegistry.load(repo).champion("NBA", "spread") is None
    result, flat, main = _serve(monkeypatch, repo, tmp_path, "spread")
    assert result["status"] == "blocked" and result["model_version"] == V10
    assert flat.rows() == [] and main.rows() == []


# --------------------------------------------------------------------------- rollback state is unchanged


@pytest.mark.parametrize("market", ["spread", "total"])
def test_rollback_state_still_serves_the_old_champion_and_runs_the_side_logger(
    monkeypatch, unpromoted_repo, tmp_path, market
):
    events = [_event("401", CLIPPERS, SPURS)]
    _slate_env(monkeypatch, unpromoted_repo, tmp_path, market=market, rows=_rows_for(market), events=events)
    registry, bans = _registry_and_bans()
    flat, main = MultiSportPickLedger(tmp_path / "f", flat=True), MultiSportPickLedger(tmp_path / "m")
    result = getattr(forecast_cli, f"_forecast_nba_{market}_sport")(
        data_root=tmp_path,
        args_date="2026-11-19",
        config=load_config(),
        registry=registry,
        bans=bans,
        flat_ledger=flat,
        main_ledger=main,
    )
    versions = sorted(r["model_version"] for r in flat.rows())
    old = "nba-spread-margin-v9" if market == "spread" else "nba-total-margin-v9.2"
    assert versions == sorted([old, V10]) and result["model_version"] == old
    assert result["anchor_v10"]["logged"] == 1
    assert all(r["model_version"] != V10 for r in main.rows())  # the side-logger never writes Main


# Fields added to the v10 snapshot on 2026-11-30 (quick 261130-37n); the signed hash covers them.
_DEVIG_SNAPSHOT_FIELDS = ("opp_ask", "devig_prob", "devig_edge", "snapshot_hash")


def _engine_source_hashes(source: Path) -> set[str]:
    """Raw-byte hash of an engine file on an LF checkout and on the operator's CRLF (autocrlf) one."""
    lf = source.read_bytes().replace(b"\r\n", b"\n")
    return {hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}


# The golden rows were captured on Windows, where engine_source_sha256 hashes CRLF bytes, so CI's LF checkout
# never matched. Either rendering of the same committed file stands for the same engine.
_SAME_ENGINE = _engine_source_hashes(
    Path(__file__).resolve().parents[1] / "src" / "model_prediction" / "models" / "basketball.py"
)


def _without_devig_fields(row: dict) -> dict:
    """The row with the additive devig snapshot fields removed, so the rest stays pinned to the baseline."""
    request = dict(row["request"])
    raw = request.get("model_input_snapshot_json")
    if raw:
        snapshot = {k: v for k, v in json.loads(raw).items() if k not in _DEVIG_SNAPSHOT_FIELDS}
        if snapshot.get("engine_source_sha256") in _SAME_ENGINE:
            snapshot["engine_source_sha256"] = "basketball.py"
        request["model_input_snapshot_json"] = json.dumps(snapshot, sort_keys=True)
    return {**row, "request": request}


def test_rollback_requests_match_the_baseline_captured_before_this_change(monkeypatch, tmp_path):
    """Champion v9 / v9.2 (what the wiring tests' fake registry returns): every request the slate writes
    is identical to the one the untouched code wrote (tests/fixtures/nba_anchor_v10_serving)."""
    from tests import test_nba_anchor_v10_wiring as wiring

    baseline = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for market in ("spread", "total"):
        with monkeypatch.context() as scoped:
            log, result = wiring._run_sport(scoped, tmp_path, market, _rows_for(market))
        now = [
            {
                "ledger": ledger,
                "model_version": version,
                "request": json.loads(json.dumps(dataclasses.asdict(request), default=str)),
            }
            for ledger, version, request in log
        ]
        was = json.loads(json.dumps(baseline[market]["rows"], default=str))
        assert [_without_devig_fields(row) for row in now] == [_without_devig_fields(row) for row in was]
        assert result["anchor_v10"] == baseline[market]["anchor_v10"]


# --------------------------------------------------------------------------- the side-logger twin


def test_the_side_logger_is_not_called_when_v10_is_routed_even_if_the_slate_is_blocked(
    monkeypatch, repo, tmp_path
):
    (repo / "config/models/research/nba-spread-margin-v9-1.json").unlink()
    calls = []
    monkeypatch.setattr(forecast_cli, "log_nba_anchor_v10", lambda **kw: calls.append(kw) or {})
    result, flat, _ = _serve(monkeypatch, repo, tmp_path, "spread")
    assert result["status"] == "blocked" and calls == [] and flat.rows() == []


def test_the_side_logger_still_runs_when_v9_is_champion(monkeypatch, unpromoted_repo, tmp_path):
    calls = []
    real = forecast_cli.log_nba_anchor_v10
    monkeypatch.setattr(forecast_cli, "log_nba_anchor_v10", lambda **kw: calls.append(kw) or real(**kw))
    _slate_env(
        monkeypatch,
        unpromoted_repo,
        tmp_path,
        market="spread",
        rows=_rows_for("spread"),
        events=[_event("401", CLIPPERS, SPURS)],
    )
    _run("spread", tmp_path)
    assert len(calls) == 1 and calls[0].get("serving") is None  # the Flat-only challenger call


# --------------------------------------------------------------------------- flat parity with the side-logger


def _capture_requests(monkeypatch) -> list:
    seen: list = []
    real = MultiSportPickLedger.append_evaluated

    def spy(self, request, eligibility, now=None):
        seen.append(("flat" if self._flat else "main", request))
        return real(self, request, eligibility, now)

    monkeypatch.setattr(MultiSportPickLedger, "append_evaluated", spy)
    return seen


# What may differ between the champion row and the row the side-logger wrote for the same inputs: the
# artifact the hashes name, the Flat-only wording, the spread engine (v9 mean vs v9.1 mean) and the flag
# that records Main eligibility. Everything else, including the quote lineage, must match.
_ALLOWED = {
    "model_artifact_hash",
    "calibration_artifact_hash",
    "code_revision",
    "risks",
    "model_input_snapshot_json",
    "rationale",
    "market_snapshot_archive_path",  # a per-test temp directory; the file name is compared below
}
_ALLOWED_SNAPSHOT = {
    "artifact_hash",
    "main_eligible",
    "snapshot_hash",
    "model_source",
    "model_artifact_hash",
    "model_mean",
    "v9_mean",
    "blended_mean",
    "reason_codes",  # the champion's artifact has a Main threshold, so NO_MAIN_THRESHOLD is gone
    "features",  # compared below without the model mean
}


@pytest.mark.parametrize("market", ["spread", "total"])
def test_champion_flat_row_equals_the_side_logger_row_field_by_field(
    monkeypatch, repo, unpromoted_repo, tmp_path, market
):
    seen = _capture_requests(monkeypatch)
    served = tmp_path / "served"
    served.mkdir()
    _serve(monkeypatch, repo, served, market)
    champion = [r for tier, r in seen if tier == "flat" and r.model_version == V10]
    seen.clear()
    side = tmp_path / "side"
    side.mkdir()
    _slate_env(
        monkeypatch,
        unpromoted_repo,
        side,
        market=market,
        rows=_rows_for(market),
        events=[_event("401", CLIPPERS, SPURS)],
    )
    _run(market, side)
    twin = [r for tier, r in seen if tier == "flat" and r.model_version == V10]
    assert len(champion) == len(twin) == 1
    a, b = dataclasses.asdict(champion[0]), dataclasses.asdict(twin[0])
    assert {k: v for k, v in a.items() if k not in _ALLOWED} == {
        k: v for k, v in b.items() if k not in _ALLOWED
    }
    assert a["market_quote_provenance"] == "decision_time_executable_quote"  # the lineage is carried
    assert Path(a["market_snapshot_archive_path"]).name == Path(b["market_snapshot_archive_path"]).name
    snap_a, snap_b = json.loads(a["model_input_snapshot_json"]), json.loads(b["model_input_snapshot_json"])

    def keep(snapshot: dict) -> dict:
        return {k: v for k, v in snapshot.items() if k not in _ALLOWED_SNAPSHOT}

    assert keep(snap_a) == keep(snap_b)
    assert snap_b["reason_codes"] == [*snap_a["reason_codes"], "NO_MAIN_THRESHOLD"]
    assert {k: v for k, v in snap_a["features"].items() if k != "model_mean"} == {
        k: v for k, v in snap_b["features"].items() if k != "model_mean"
    }
    assert snap_a["main_eligible"] is True and snap_b["main_eligible"] is False
    if market == "total":  # same engine on both paths, so the whole price chain agrees
        assert (
            snap_a["model_mean"] == snap_b["model_mean"] and snap_a["blended_mean"] == snap_b["blended_mean"]
        )


# --------------------------------------------------------------------------- Main rules


def _consensus(tmp_path: Path, *, home_line: float, away_fair: float) -> None:
    from model_prediction.data_sources.nba_pretip_capture import espn_odds_path

    path = espn_odds_path(tmp_path, "2026-11-19")
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "event_id": "401",
        "observed_at_utc": (NOW - timedelta(minutes=20)).isoformat(),
        "providers": [{"provider_name": "DraftKings", "is_live": False}],
        "consensus": {
            "spread": {"home_line": home_line, "home": 1 - away_fair, "away": away_fair, "n_books": 1},
            "total": {"line": 197.5, "over": 0.5, "under": 0.5, "n_books": 1},
        },
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def test_main_has_no_edge_floor_so_a_negative_edge_call_is_still_a_main_row(monkeypatch, repo, tmp_path):
    """A Polymarket-mid anchor never clears its own ask plus fee (edge < 0): Main still takes it."""
    _, flat, main = _serve(monkeypatch, repo, tmp_path, "spread")
    assert len(main.rows()) == 1
    snapshot = json.loads(flat.rows()[0]["model_input_snapshot_json"])
    # The stored edge is now devigged (a hair above 0 here); the no-floor point is the ask-based gap and net edge.
    assert snapshot["gross_gap"] < 0 and snapshot["net_edge"] < 0 and snapshot["main_eligible"] is True


def test_a_raised_main_threshold_keeps_the_call_in_flat_only(monkeypatch, repo, tmp_path):
    path = repo / "config/models/nba-anchor-v10.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["markets"]["spread"]["main_min_edge"] = 0.05
    payload["artifact_hash"] = compute_artifact_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    result, flat, main = _serve(monkeypatch, repo, tmp_path, "spread")
    assert len(flat.rows()) == 1 and main.rows() == [] and result["main_logged"] == 0
    # Still an evaluated slot: the refresh must not resurrect an older run's Main row for it.
    assert [c["event_id"] for c in result["candidates"]] == ["401"]


def _prior_moneyline(main: MultiSportPickLedger) -> dict:
    from model_prediction.config import unit_policy
    from model_prediction.domain import MarketType, ModelOrigin, PickRequest
    from model_prediction.eligibility import evaluate_eligibility

    request = PickRequest(
        event_start_utc="2026-11-20T01:00Z",
        event_id="401",
        league=League.NBA,
        away_team=CLIPPERS,
        home_team=SPURS,
        market_type=MarketType.MONEYLINE,
        selection="away",
        line=None,
        sportsbook="polymarket_us",
        american_odds=120,
        model_probability=0.55,
        model_uncertainty=None,
        model_version="nba-elo-trend-lr-v5",
        rationale="prior moneyline call",
        risks="test",
        model_origin=ModelOrigin.STATISTICAL_MODEL,
        observed_at_utc=(NOW - timedelta(minutes=5)).isoformat(),
        model_artifact_hash="h",
        calibration_artifact_hash="h",
        code_revision="h",
    )
    registry, bans = _registry_and_bans()
    eligibility = evaluate_eligibility(
        request,
        registry,
        bans,
        main.exposure(request, now=NOW, canonical_team_ids=("nba-0", "nba-1")),
        unit_policy(load_config()),
        now=NOW,
    )
    return main.append_evaluated(request, eligibility, now=NOW)


def test_a_main_spread_call_retires_a_contradicting_main_moneyline_call_as_v9_did(
    monkeypatch, repo, tmp_path, sqlite_runtime
):
    """Choice kept from the v9 champion path: the Main spread call owns side coherence; Flat is never
    touched. Totals have no such rule."""
    main = MultiSportPickLedger(tmp_path / "main")
    _prior_moneyline(main)
    assert [r["status"] for r in _all_rows(sqlite_runtime, "main")] == ["open"]
    _serve(monkeypatch, repo, tmp_path, "spread", main=main)
    by_market = {r["market_type"]: r["status"] for r in _all_rows(sqlite_runtime, "main")}
    assert by_market == {"moneyline": "superseded", "spread": "open"}
    assert [(r["market_type"], r["status"]) for r in _all_rows(sqlite_runtime, "flat")] == [
        ("spread", "open")
    ]


# --------------------------------------------------------------------------- the refresh must not reopen v9 rows


def _clear_and_snapshot(monkeypatch, flat, main) -> dict:
    from model_prediction.cli import commands

    monkeypatch.setattr(commands, "utc_now", lambda: NOW)
    prior = {"main": commands._open_rows(main, {"nba"}), "flat": commands._open_rows(flat, {"nba"})}
    for ledger in (main, flat):
        commands._clear_today_open(ledger, "2026-11-19", by_event_date=True, leagues={"nba"})
    return prior


@pytest.mark.parametrize("kind", ["no_anchor", "no_model_mean"])
def test_a_game_v10_declines_keeps_its_slot_retired_through_the_refresh(
    monkeypatch, repo, tmp_path, sqlite_runtime, kind
):
    """The day of promotion the ledgers hold open v9-era rows. The refresh clears them, then reopens any slot
    the run did not evaluate: a v10 no-call is an evaluated slot, so no older engine's row comes back."""
    from model_prediction.cli import commands

    _, flat, main = _serve(monkeypatch, repo, tmp_path, "total")
    prior = _clear_and_snapshot(monkeypatch, flat, main)
    assert len(prior["main"]) == len(prior["flat"]) == 1
    statuses = [r["status"] for tier in ("main", "flat") for r in _all_rows(sqlite_runtime, tier)]
    assert statuses == ["superseded", "superseded"]

    rows = [_wide_total_row()] if kind == "no_anchor" else _rows_for("total")
    if kind == "no_model_mean":
        monkeypatch.setattr(
            forecast_cli,
            "nba_anchor_v10_engine",
            lambda underlying: SimpleNamespace(predict_games=lambda *a, **k: []),
        )
    again = tmp_path / "again"
    again.mkdir()
    result, _, _ = _serve(monkeypatch, repo, again, "total", rows=rows, flat=flat, main=main)
    assert result["priced_contracts"] == []
    slots = [*commands._declined_slots(result), *commands._evaluated_slots({"nba_total": result}, prior)]
    restored = commands._restore_unreplaced({"main": main, "flat": flat}, prior, slots)
    assert restored == {"main": 0, "flat": 0}
    # Control: had the run reported nothing, the old rows would come back.
    control = commands._restore_unreplaced({"main": main, "flat": flat}, prior, [])
    assert control == {"main": 1, "flat": 1}


# --------------------------------------------------------------------------- the auto-buyer's view of the rows


@pytest.fixture
def buyer_ledger(monkeypatch, repo, tmp_path, sqlite_runtime):
    """Serve one spread game into SQLite-authority ledgers under a temp runtime root, with a consensus anchor
    that sits off the contract (a positive edge, as a cohort requires)."""
    events = [_event("401", CLIPPERS, SPURS)]
    _slate_env(monkeypatch, repo, tmp_path, market="spread", rows=_rows_for("spread"), events=events)
    _consensus(tmp_path, home_line=-5.5, away_fair=0.5)
    result, _, _ = _run("spread", tmp_path)
    assert result["logged"] == 1 and result["main_logged"] == 1, result
    return sqlite_runtime


def test_a_champion_flat_row_passes_the_live_and_paper_cohort_gates(buyer_ledger):
    from model_prediction.dashboard_cache import read_sqlite_authority_picks
    from model_prediction.portfolio import auto_executor as buyer

    rows = read_sqlite_authority_picks("flat", paths=buyer_ledger)
    assert len(rows) == 1
    row = rows[0]
    assert buyer._auto_buyer_sport_market(row) == ("nba", "spread")
    assert float(row["edge"]) > 0 and float(row["units"]) > 0 and row["decision"] == "CALL"
    for mode in ("live", "paper"):
        cohort = buyer.BuyCohort(V10, "nba", "spread", 0.0, 0.25, mode)
        assert buyer._row_in_cohort(row, cohort), mode
    stored = buyer._load_pick_calibration_fields([row["pick_id"]], buyer_ledger.ledgers_db)
    assert stored[row["pick_id"]][0]["calibration_method"] == "anchor_normal"
    assert buyer._live_calibration_refusal(row, stored[row["pick_id"]]) is None


def test_the_buyer_sees_one_pick_for_a_game_that_has_a_main_and_a_flat_row(buyer_ledger):
    """Cohort passes read the Flat tier only; the legacy merge would collapse the Main copy into the Flat one."""
    from model_prediction.dashboard_cache import read_sqlite_authority_picks
    from model_prediction.portfolio import auto_executor as buyer

    flat = read_sqlite_authority_picks("flat", paths=buyer_ledger)
    main = read_sqlite_authority_picks("main", paths=buyer_ledger)
    assert len(flat) == len(main) == 1 and flat[0]["pick_id"] != main[0]["pick_id"]
    assert [r["pick_id"] for r in buyer._merge_auto_buyer_pick_sources(flat, main)] == [flat[0]["pick_id"]]


# --------------------------------------------------------------------------- rollback command safety


def test_rollback_to_a_target_that_does_not_serve_the_market_is_refused_before_the_yaml_is_written(
    promoted_repo, tmp_path, monkeypatch
):
    """One id serves two markets, so rollback_model holds only the last promote's old champion (a total model).
    Rolling the SPREAD market back to it used to write a yaml that no registry load could read."""
    target = tmp_path / "repo"
    shutil.copytree(promoted_repo / "config", target / "config")
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path / "rt"))
    before = (target / "config/production.yaml").read_bytes()
    with pytest.raises(ValueError, match="NBA total, not NBA spread"):
        model_promotion.rollback(sport="NBA", market="spread", repo_root=target)
    assert (target / "config/production.yaml").read_bytes() == before
    ProductionModelRegistry.load(target)  # still loads
    # The total market rolls back to its recorded old champion with the command itself.
    record = model_promotion.rollback(sport="NBA", market="total", repo_root=target)
    assert record["rolled_back_to"] == "nba-total-margin-v9.2"
    assert ProductionModelRegistry.load(target).champion("NBA", "total").model_id == "nba-total-margin-v9.2"
    # The spread market goes back the same way every other promotion does: promote the old champion.
    model_promotion.promote(
        sport="NBA",
        market="spread",
        new_model_id="nba-spread-margin-v9",
        approved_by="test",
        market_evidence_unavailable_reason="rollback",
        repo_root=target,
    )
    assert ProductionModelRegistry.load(target).champion("NBA", "spread").model_id == "nba-spread-margin-v9"


# --------------------------------------------------------------------------- between the two promote commands


def test_with_only_spread_promoted_spread_is_v10_and_total_is_still_the_old_champion(
    monkeypatch, spread_only_repo, tmp_path
):
    (tmp_path / "s").mkdir()
    spread, flat, main = _serve(monkeypatch, spread_only_repo, tmp_path / "s", "spread")
    assert spread["model_version"] == V10 and len(flat.rows()) == len(main.rows()) == 1
    (tmp_path / "t").mkdir()
    total, flat, main = _serve(monkeypatch, spread_only_repo, tmp_path / "t", "total")
    assert total["model_version"] == "nba-total-margin-v9.2"
    assert sorted(r["model_version"] for r in flat.rows()) == sorted(
        ["nba-total-margin-v9.2", V10]
    )  # side-logger
    assert all(r["model_version"] != V10 for r in main.rows())


# --------------------------------------------------------------------------- trust gates


def test_a_call_on_a_banned_team_stays_out_of_main(monkeypatch, repo, tmp_path):
    """evaluate_eligibility never says NO_CALL: a banned team is an untrusted paper call. The champion path
    gives it a Flat row only (Flat logs everything), never a Main row."""
    _slate_env(
        monkeypatch,
        repo,
        tmp_path,
        market="spread",
        rows=_rows_for("spread"),
        events=[_event("401", CLIPPERS, SPURS)],
    )
    registry, _ = _registry_and_bans()
    bans = SimpleNamespace(check=lambda league, team_id: (None, team_id == "nba-0"))
    flat, main = MultiSportPickLedger(tmp_path / "f", flat=True), MultiSportPickLedger(tmp_path / "m")
    result = forecast_cli._forecast_nba_spread_sport(
        data_root=tmp_path,
        args_date="2026-11-19",
        config=load_config(),
        registry=registry,
        bans=bans,
        flat_ledger=flat,
        main_ledger=main,
    )
    assert len(flat.rows()) == 1 and main.rows() == [] and result["main_logged"] == 0
    assert [c["event_id"] for c in result["priced_contracts"]] == ["401"]


def test_a_trusted_call_is_labelled_unvalidated_on_main(monkeypatch, repo, tmp_path):
    _, _, main = _serve(monkeypatch, repo, tmp_path, "spread")
    assert main.rows()[0]["reason_code"] == "PAPER_CALL_MODEL_UNVALIDATED"
    assert main.rows()[0]["record_type"] == "RESEARCH_OBSERVATION"


# --------------------------------------------------------------------------- run_forecast's restore inputs


def test_run_forecast_gets_the_no_call_slot_from_the_nba_total_result_alone(monkeypatch, repo, tmp_path):
    """run_forecast hands _restore_unreplaced the declined slots of results[sport] ('nba', the moneyline result)
    but the evaluated slots of EVERY result: the v10 no-call must be visible through the second channel."""
    from model_prediction.cli import commands

    result, _, _ = _serve(monkeypatch, repo, tmp_path, "total", rows=[_wide_total_row()])
    results = {"nba": {"candidates": []}, "nba_total": result}
    assert commands._declined_slots(results["nba"]) == []
    prior = {"main": [{"league": "NBA", "event_id": "401", "market_type": "total", "pick_id": "old-v9-row"}]}
    assert commands._evaluated_slots(results, prior) == [("NBA", "401", "total")]


def test_v12_spread_production_artifact_and_serving(monkeypatch, tmp_path):
    research = json.loads(
        (REPO / "config/models/research/nba-anchor-v12-spread.json").read_text(encoding="utf-8")
    )
    production = json.loads((REPO / "config/models/nba-anchor-v12-spread.json").read_text(encoding="utf-8"))
    assert production["artifact_hash"] == compute_artifact_hash(production)
    assert production["markets"]["spread"]["main_min_edge"] == -1.0
    assert production["markets"]["spread"]["lambda"] == 0.0
    assert production["underlying_model"] == {"spread": "nba-player-v10"}
    player_art = json.loads((REPO / "config/models/research/nba-player-v10.json").read_text(encoding="utf-8"))
    assert production["underlying_artifact_hash"]["spread"] == player_art["artifact_hash"]
    assert {k: v for k, v in production["markets"]["spread"].items() if k != "main_min_edge"} == {
        k: v for k, v in research["markets"]["spread"].items() if k != "main_min_edge"
    }

    target = tmp_path / "repo_v12"
    _copy_config_without_v10_route(target)
    # Pin v12 as spread champion inside this temp checkout regardless of live champion updates.
    prod_yaml = target / "config" / "production.yaml"
    prod_yaml.write_text(
        prod_yaml.read_text(encoding="utf-8").replace(
            "spread: nba-spread-v13", "spread: nba-anchor-v12-spread"
        ),
        encoding="utf-8",
    )
    _slate_env(
        monkeypatch,
        target,
        tmp_path,
        market="spread",
        rows=_rows_for("spread"),
        events=[_event("401", CLIPPERS, SPURS)],
    )
    from model_prediction.models.base import GamePrediction

    monkeypatch.setattr(
        forecast_cli,
        "nba_anchor_v10_engine",
        lambda underlying: SimpleNamespace(
            predict_games=lambda *a, **k: [
                GamePrediction(
                    event_id="401",
                    event_start_utc="2026-11-20T01:00Z",
                    league=League.NBA,
                    away_team=SPURS,
                    home_team=CLIPPERS,
                    market_type="spread",
                    line=2.5,
                    probabilities={"away": 0.45, "home": 0.55},
                    uncertainty=13.54,
                    model_version="nba-player-v10",
                    feature_basis={"variant": "avail"},
                    rationale="test",
                    inference_inputs={"mean": 4.0, "sd": 13.54},
                )
            ]
        ),
    )
    # The captured consensus record always holds a total too; the spread-only artifact has no sigma
    # for it, which raised KeyError('total') on the first live v12 run (2026-12-05).
    _consensus(tmp_path, home_line=-5.5, away_fair=0.5)
    result, flat, main = _run("spread", tmp_path)
    assert result["model_version"] == "nba-anchor-v12-spread"
    assert result["underlying_model"] == "nba-player-v10"
    assert len(flat.rows()) == 1 and len(main.rows()) == 1
    assert flat.rows()[0]["model_version"] == "nba-anchor-v12-spread"
    assert main.rows()[0]["model_version"] == "nba-anchor-v12-spread"
    assert validate_decision_snapshot(
        json.loads(flat.rows()[0]["model_input_snapshot_json"]), flat.rows()[0]
    ) == pytest.approx(float(flat.rows()[0]["model_probability"]))


@pytest.mark.parametrize("estimated_open", [False, True], ids=["same-line", "estimated-open-noise"])
def test_v14_total_production_artifact_and_serving(monkeypatch, tmp_path, estimated_open):
    research = json.loads((REPO / "config/models/research/nba-total-v14.json").read_text(encoding="utf-8"))
    production = json.loads((REPO / "config/models/nba-total-v14.json").read_text(encoding="utf-8"))
    assert production["artifact_hash"] == compute_artifact_hash(production)
    assert production["markets"]["total"]["main_min_edge"] == -1.0
    assert production["markets"]["total"]["lambda"] == 0.0
    assert production["markets"]["total"]["logit_weight"] == 0.2
    assert production["underlying_model"] == {"total": "nba-total-v14-engine"}
    engine_art = json.loads(
        (REPO / "config/models/research/nba-total-v14-engine.json").read_text(encoding="utf-8")
    )
    assert engine_art["artifact_hash"] == compute_artifact_hash(engine_art)
    assert production["underlying_artifact_hash"]["total"] == engine_art["artifact_hash"]
    assert {k: v for k, v in production["markets"]["total"].items() if k != "main_min_edge"} == {
        k: v for k, v in research["markets"]["total"].items() if k != "main_min_edge"
    }

    target = tmp_path / "repo_v14"
    _copy_config_without_v10_route(target)
    _slate_env(
        monkeypatch,
        target,
        tmp_path,
        market="total",
        rows=_rows_for("total"),
        events=[_event("401", CLIPPERS, SPURS)],
    )
    from model_prediction.models.base import GamePrediction
    from model_prediction.models.nba_total_v14 import ORTHO_KEYS, TotalV14ProductionEngine

    # Verify day-state OSError falls back structurally inside TotalV14ProductionEngine without UnboundLocalError.
    monkeypatch.setattr(
        "model_prediction.models.nba_total_v14._load_or_build_day_state",
        lambda *a, **k: (_ for _ in ()).throw(OSError("no state")),
    )
    from model_prediction.models.basketball import UpcomingGame

    fb_preds = TotalV14ProductionEngine(engine_art).predict_games(
        HISTORY,
        [UpcomingGame("401", "2026-11-20T01:00Z", SPURS, CLIPPERS, total_line=197.5, league="NBA")],
    )
    assert len(fb_preds) == 1 and fb_preds[0].inference_inputs["v14_ctx"]["fallback"] is True

    ortho = {k: float(m) for k, m in zip(ORTHO_KEYS, engine_art["classifier"]["scaler_mean"], strict=False)}
    monkeypatch.setattr(
        forecast_cli,
        "nba_anchor_v10_engine",
        lambda underlying: SimpleNamespace(
            predict_games=lambda *a, **k: [
                GamePrediction(
                    event_id="401",
                    event_start_utc="2026-11-20T01:00Z",
                    league=League.NBA,
                    away_team=SPURS,
                    home_team=CLIPPERS,
                    market_type="total",
                    line=197.5,
                    probabilities={"over": 0.5, "under": 0.5},
                    uncertainty=18.27,
                    model_version="nba-total-v14-engine",
                    feature_basis={"variant": "v14_full"},
                    rationale="test",
                    inference_inputs={
                        "mean": 197.5,
                        "sd": 18.27,
                        "v9_mean": 197.5,
                        "p_cls_over": 0.55,
                        "v14_ctx": {
                            "fallback": False,
                            "ortho": ortho,
                            "p90": 197.5,
                            "p180": 197.5,
                            "pv10": 197.5,
                            "hl_blend": 197.5,
                            "v91": 197.5,
                        },
                    },
                )
            ]
        ),
    )
    # Write a -3.0% pre-tip Polymarket drift under data_root alongside _consensus so the override triggers cleanly.
    # The estimated-open case lists 197.5 only late: its open (50%) is read off 196.5 and 198.5, it now sits one
    # point under that, and with no consensus the anchor is the one that follows any same-line drift.
    pm_path = tmp_path / "odds" / "nba" / "2026-11-19" / "polymarket_snapshots.jsonl"
    pm_path.parent.mkdir(parents=True, exist_ok=True)
    early, late = timedelta(hours=2), timedelta(minutes=5)
    quotes = (
        [(early, 196.5, 0.52), (early, 198.5, 0.48), (late, 197.5, 0.49)]
        if estimated_open
        else [(early, 197.5, 0.52), (late, 197.5, 0.49)]
    )
    pm_path.write_text(
        "".join(
            json.dumps(
                {
                    "observed_at_utc": (NOW - age).isoformat(),
                    "market_type": "total",
                    "line": line,
                    "market_slug": f"tsc-nba-lac-sa-2026-11-19-{int(line)}pt5",
                    "event_slug": "nba-lac-sa-2026-11-19",
                    "long": {"ask": over},
                    "short": {"ask": round(1 - over, 2)},
                }
            )
            + "\n"
            for age, line, over in quotes
        ),
        encoding="utf-8",
    )
    if not estimated_open:
        _consensus(tmp_path, home_line=-5.5, away_fair=0.5)
    result, flat, main = _run("total", tmp_path)
    assert result["model_version"] == "nba-total-v14"
    assert result["underlying_model"] == "nba-total-v14-engine"
    assert len(flat.rows()) == 1
    row = flat.rows()[0]
    assert row["model_version"] == "nba-total-v14"
    snap = json.loads(row["model_input_snapshot_json"])
    assert snap["v14_fallback"] is False
    if estimated_open:
        assert snap["anchor_source"] == "polymarket_mid"
        assert snap["pm_drift"] == pytest.approx(-0.01)
        assert snap["pm_drift_triggered"] is False
        assert validate_decision_snapshot(snap, row) == pytest.approx(float(row["model_probability"]))
        return
    assert len(main.rows()) == 1
    assert main.rows()[0]["model_version"] == "nba-total-v14"
    assert row["selection"] == "under"
    assert snap["pm_drift_triggered"] is True
    assert snap["pm_drift_quotes"] == 2
    assert validate_decision_snapshot(snap, row) == pytest.approx(float(row["model_probability"]))


def _checked_in_config(tmp_path: Path, *, route_v10: bool) -> Path:
    target = tmp_path / "repo_checked_in"
    shutil.copytree(REPO / "config", target / "config")
    path = target / "config" / "production.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    service = config["prediction_service"]
    service["champions"]["NBA"]["total"] = "nba-total-v14"
    spread = [m for m in service["challengers"]["NBA"]["spread"] if m != V10]
    service["challengers"]["NBA"]["spread"] = [*spread, V10] if route_v10 else spread
    path.write_text(yaml.dump(config, default_flow_style=False, sort_keys=False), encoding="utf-8")
    return target


@pytest.mark.parametrize("route_v10", [True, False], ids=["routed", "unrouted"])
def test_routed_v10_logs_total_flat_rows_beside_the_v14_champion(monkeypatch, tmp_path, route_v10):
    target = _checked_in_config(tmp_path, route_v10=route_v10)
    result, flat, main = _serve(monkeypatch, target, tmp_path, "total")
    assert result["model_version"] == "nba-total-v14"
    v10_flat = [row for row in flat.rows() if row["model_version"] == V10]
    assert not [row for row in main.rows() if row["model_version"] == V10]
    if not route_v10:
        assert not v10_flat and "anchor_v10_shadow" not in result
        return
    assert result["anchor_v10_shadow"]["status"] == "ok", result["anchor_v10_shadow"]
    assert len(v10_flat) == 1
    assert v10_flat[0]["market_type"] == "total"
    assert v10_flat[0]["reason_code"] == "FLAT_CALL"
    snapshot = json.loads(v10_flat[0]["model_input_snapshot_json"])
    assert validate_decision_snapshot(snapshot, v10_flat[0]) == pytest.approx(
        float(v10_flat[0]["model_probability"])
    )
