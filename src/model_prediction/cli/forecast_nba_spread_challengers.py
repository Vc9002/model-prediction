"""NBA spread shadow challengers: Flat-only rows beside the champion, one set per routed challenger.

``challengers.NBA.spread`` in ``config/production.yaml`` routes the models; removing the route turns
this off. ``_forecast_nba_spread_sport`` calls :func:`run_nba_spread_challengers_best_effort` after the
champion's own rows are written. Each challenger prices the same slate the champion priced (same
history cutoff, same matched main line, same pre-tip quotes) and writes one Flat row per priced game
under its own model id. Nothing here changes a champion row, Main, or the auto-buyer: every row is
downgraded to a paper call (``PAPER_CALL_MODEL_UNVALIDATED``) and is never Main-eligible.

Routed challengers (all already have production inference code):

- ``nba-anchor-v11-spread`` -- ``nba-player-v10`` (avail) margins anchored to the devigged consensus /
  Polymarket-mid line at lambda 0.283, sigma 13.398 (artifact ``config/models/research/``); priced and
  logged by the existing ``forecast_nba_anchor_v10`` machinery, Flat path.
- ``nba-spread-margin-v9-1`` -- ``NBAStructuralV91Engine`` from its research artifact; the engine's own
  normal-CDF cover probability at the matched line.
- ``nba-anchor-v10`` -- the retired champion, priced from its production artifact through the same
  anchor machinery, Flat path (operator 2026-12-16). This route also switches on its NBA total Flat
  rows (``forecast_nba_anchor_v10.total_shadow_inputs``): a ``challengers.NBA.total`` key would make
  it the primary total challenger.
- ``nba-spread-v13-engine`` -- the frozen engine the live champion already loads. This one is a
  *control*: it repeats the champion's own probability under its own id so any divergence between the
  served ``nba-spread-v13`` row and the pinned engine is visible. It is not an independent challenger.

Rules the code below depends on (matching ``forecast_nba_moneyline_challengers``):

- The result must never contain ``"status": "error"`` or ``"failed"``: the daily job scans the whole
  NBA result for either word and turns the run red. Unavailable models report ``"unavailable"``.
- A re-run of the same slate hits the ledger's duplicate key (it includes the model id); that is a
  skip, never a logged row.
- The odds tree is read through :func:`rerouted_data_root`, exactly like the v13 champion slate.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT, unit_policy
from ..data_sources.espn import ESPNClient
from ..data_sources.polymarket_us import probability_to_american
from ..domain import League, MarketType, ModelOrigin, PickRequest, parse_utc, utc_now
from ..eligibility import evaluate_eligibility
from ..entities import EntityResolutionError
from ..feature_capture import build_snapshot as build_capture_snapshot
from ..features.base import FeatureStore
from ..production_registry import ProductionModelRegistry, compute_artifact_hash
from ..runtime_paths import rerouted_data_root

_logger = logging.getLogger(__name__)

SPORT = "NBA"
MARKET = "spread"
ANCHOR_V11 = "nba-anchor-v11-spread"
MARGIN_V91 = "nba-spread-margin-v9-1"
V13_ENGINE = "nba-spread-v13-engine"
ANCHOR_V10 = "nba-anchor-v10"
# Under any other champion v10 is already logged, as the champion itself or by the older side logger
# (``forecast._with_nba_anchor_v10``), and routing it here too would write its Flat row twice.
ANCHOR_V10_BESIDE = frozenset({"nba-spread-v13", "nba-anchor-v12-spread"})
WIRED_MODELS = (ANCHOR_V11, MARGIN_V91, V13_ENGINE, ANCHOR_V10)
RESEARCH_DIR = Path("config/models/research")
RISKS = (
    "Shadow challenger, Flat only; accuracy evidence for a possible future operator decision; "
    "never Main, never the auto-buyer"
)


def _load_exact(model_id: str, path: Path | None = None) -> tuple[dict[str, Any] | None, str | None]:
    """The artifact whose own identity matches ``model_id``, checked in ``config/models`` then research."""
    candidates = (
        (path,)
        if path is not None
        else (Path("config/models") / f"{model_id}.json", RESEARCH_DIR / f"{model_id}.json")
    )
    for relative in candidates:
        path = PROJECT_ROOT / relative
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return None, f"{relative} unreadable: {exc}"
        if payload.get("model_version") != model_id:
            return None, f"{relative} model_version does not match {model_id}"
        if payload.get("artifact_hash") != compute_artifact_hash(payload):
            return None, f"artifact_hash mismatch for {relative}"
        return payload, None
    return None, f"exact artifact missing for {model_id}"


def _spread_slate(data_root: Any, args_date: str, observed_at: datetime) -> dict[str, Any]:
    """History, future events and the matched main spread line per event, exactly as v13 reads them."""
    from ..learned_forward import _teams
    from ..models.basketball import UpcomingGame
    from . import forecast as _forecast
    from .forecast_nba_helpers import _nba_same_start_minute, _nba_team_matches

    store = FeatureStore(Path(data_root))
    history = store.games_before("nba", args_date)
    events = list(ESPNClient().scoreboard("NBA", args_date).get("events", []))
    snapshot_path = (
        rerouted_data_root(Path(data_root)) / "odds" / "nba" / args_date / "polymarket_snapshots.jsonl"
    )
    rows = _forecast._quotes_known_at(_forecast._read_polymarket_snapshot_rows(snapshot_path), observed_at)
    spread_rows = [row for row in rows if row.get("market_type") == "spread"]

    upcoming: list[Any] = []
    markets: dict[str, dict] = {}
    unmatched: list[dict[str, str]] = []
    for event in events:
        try:
            event_id = str(event["id"])
            if parse_utc(str(event["date"])) <= observed_at:
                continue
            away_team, home_team = _teams(event)
        except (KeyError, TypeError, ValueError):
            continue
        candidates = [
            row
            for row in spread_rows
            if _nba_team_matches(away_team, str(row.get("team") or ""))
            and _nba_same_start_minute(str(row.get("event_start_utc") or ""), str(event["date"]))
        ]
        market = _forecast._select_nba_spread_market(candidates, as_of=observed_at)
        if market is None:
            unmatched.append({"event_id": event_id, "reason": "no matched spread market"})
            continue
        upcoming.append(
            UpcomingGame(
                event_id=event_id,
                event_start_utc=str(event["date"]),
                away_team=away_team,
                home_team=home_team,
                spread_away_line=float(market["line"]),
                league="NBA",
                neutral_site=_forecast._nfl_is_neutral_site(event),
            )
        )
        markets[event_id] = market
    return {
        "history": history,
        "events": events,
        "upcoming": upcoming,
        "markets": markets,
        "unmatched": unmatched,
        "season_types": _forecast._nba_season_types(events),
    }


def _capture_snapshot(
    contract: dict[str, Any],
    *,
    model_version: str,
    artifact_hash: str,
    probability: float,
    features: dict[str, Any],
) -> str:
    snapshot = build_capture_snapshot(
        sport="nba",
        market_type="spread",
        model_version=model_version,
        event_id=str(contract["event_id"]),
        event_start_utc=str(contract["event_start_utc"]),
        home_team=str(contract["home_team"]),
        away_team=str(contract["away_team"]),
        selection=str(contract["selection"]),
        line=float(contract["line"]),
        probability=probability,
        observed_at_utc=str(contract.get("observed_at_utc") or utc_now().isoformat()),
        artifact_hash=artifact_hash,
        features=features,
    )
    return json.dumps(snapshot, sort_keys=True, allow_nan=False)


def _request(
    contract: dict[str, Any],
    *,
    model_version: str,
    artifact_hash: str,
    calibration_method: str,
    rationale: str,
    snapshot_json: str,
    market_type: MarketType,
) -> PickRequest:
    return PickRequest(
        event_start_utc=contract["event_start_utc"],
        event_id=str(contract["event_id"]),
        league=League.NBA,
        away_team=contract["away_team"],
        home_team=contract["home_team"],
        market_type=market_type,
        selection=contract["selection"],
        line=contract["line"],
        sportsbook="polymarket_us",
        american_odds=probability_to_american(float(contract["executable_ask"])),
        model_probability=float(contract["model_probability"]),
        model_uncertainty=contract.get("model_uncertainty"),
        model_version=model_version,
        rationale=rationale,
        risks=RISKS,
        model_origin=ModelOrigin.STATISTICAL_MODEL,
        model_enabled=True,
        observed_at_utc=contract.get("observed_at_utc"),
        model_artifact_hash=artifact_hash,
        calibration_method=calibration_method,
        calibration_version=model_version,
        calibration_artifact_hash=artifact_hash,
        feature_schema_version=model_version,
        code_revision=artifact_hash,
        model_input_snapshot_json=snapshot_json,
        **(contract.get("market_lineage") or {}),
    )


def _log_contracts(
    model_id: str,
    contracts: list[dict[str, Any]],
    *,
    artifact_hash: str,
    calibration_method: str,
    rationale_for: Any,
    snapshot_for: Any,
    config: dict,
    registry: Any,
    bans: Any,
    flat_ledger: Any,
    decision_time: datetime,
    market_type: MarketType = MarketType.SPREAD,
) -> dict[str, Any]:
    """Append one Flat paper row per contract under ``model_id``; never raises past a single row."""
    from . import forecast as _forecast

    summary: dict[str, Any] = {"logged": 0, "logged_event_ids": [], "skipped": []}
    for contract in contracts:
        try:
            request = _request(
                contract,
                model_version=model_id,
                artifact_hash=artifact_hash,
                calibration_method=calibration_method,
                rationale=rationale_for(contract),
                snapshot_json=snapshot_for(contract),
                market_type=market_type,
            )
            request.validate(now=decision_time)
            away = registry.resolve(request.league, request.away_team, request.event_start_utc)
            home = registry.resolve(request.league, request.home_team, request.event_start_utc)
            with _forecast._LEDGER_LOCK:
                eligibility = _forecast._downgrade_unserved(
                    evaluate_eligibility(
                        request,
                        registry,
                        bans,
                        flat_ledger.exposure(
                            request,
                            now=decision_time,
                            canonical_team_ids=(away.canonical_team_id, home.canonical_team_id),
                        ),
                        unit_policy(config),
                        now=decision_time,
                    )
                )
                existing_pick_id = _forecast._append_secondary_ledger(
                    flat_ledger,
                    request,
                    eligibility,
                    decision_time,
                    f"nba_spread_challenger:{model_id}:flat_ledger",
                )
        except (EntityResolutionError, ValueError) as error:
            summary["skipped"].append({"event_id": str(contract.get("event_id")), "reason": str(error)[:200]})
            continue
        except Exception:
            _logger.warning(
                "%s shadow row for %s not written", model_id, contract.get("event_id"), exc_info=True
            )
            summary["skipped"].append({"event_id": str(contract.get("event_id")), "reason": "not_written"})
            continue
        if existing_pick_id is None:
            summary["logged"] += 1
            summary["logged_event_ids"].append(str(contract["event_id"]))
        else:
            summary["skipped"].append(
                {
                    "event_id": str(contract["event_id"]),
                    "reason": "duplicate",
                    "existing_pick_id": existing_pick_id,
                }
            )
    return summary


def _v91_contracts(slate: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str | None]:
    """``nba-spread-margin-v9-1`` contracts: the engine's own cover probability at the matched line."""
    from ..models.nba_v91 import NBAStructuralV91Engine

    artifact, error = _load_exact(MARGIN_V91)
    if artifact is None:
        return [], None, error
    engine = NBAStructuralV91Engine.from_artifact(artifact)
    predictions = [
        prediction
        for prediction in engine.predict_games(
            slate["history"], slate["upcoming"], season_types=slate["season_types"]
        )
        if prediction.market_type == MARKET
    ]
    contracts: list[dict[str, Any]] = []
    for prediction in predictions:
        market = slate["markets"].get(str(prediction.event_id))
        if market is None:
            continue
        if float(prediction.probabilities.get("away", 0.0)) >= 0.5:
            selection = "away"
            model_probability = float(prediction.probabilities["away"])
            ask = market["long"]["ask"]
            line = float(market["line"])
        else:
            selection = "home"
            model_probability = float(prediction.probabilities["home"])
            ask = market["short"]["ask"]
            line = -float(market["line"])
        if ask is None or not 0 < float(ask) < 1:
            continue
        inputs = prediction.inference_inputs or {}
        contracts.append(
            {
                "event_id": str(prediction.event_id),
                "event_start_utc": str(prediction.event_start_utc),
                "away_team": prediction.away_team,
                "home_team": prediction.home_team,
                "selection": selection,
                "line": line,
                "executable_ask": float(ask),
                "model_probability": round(model_probability, 6),
                "model_uncertainty": prediction.uncertainty,
                "observed_at_utc": market["long"].get("observed_at_utc")
                or (market.get("_lineage") or {}).get("market_quote_observed_at_utc"),
                "market_slug": market.get("market_slug"),
                "market_lineage": market.get("_lineage"),
                "feature_basis": {
                    **(prediction.feature_basis or {}),
                    "mean": inputs.get("mean"),
                    "sd": inputs.get("sd"),
                    "contract_line": float(market["line"]),
                },
            }
        )
    return contracts, artifact, None


def _anchor_summary(
    slate: dict[str, Any],
    *,
    model_id: str,
    artifact_rel: Path,
    data_root: Any,
    args_date: str,
    config: dict,
    registry: Any,
    bans: Any,
    flat_ledger: Any,
) -> dict[str, Any]:
    """One market-anchored challenger through the existing anchor scaffold, Flat path only."""
    from .forecast_nba_anchor_v10 import (
        engine_for,
        load_serving_artifacts,
        log_nba_anchor_v10,
        serving_inputs,
    )

    artifact, underlying, error = load_serving_artifacts(MARKET, _load_exact, model_version=model_id)
    if artifact is None or underlying is None:
        return {"status": "unavailable", "logged": 0, "reason": error}
    engine = engine_for(underlying)
    predictions = [
        prediction
        for prediction in engine.predict_games(
            slate["history"], slate["upcoming"], season_types=slate["season_types"]
        )
        if prediction.market_type == MARKET
    ]
    inputs = serving_inputs(
        MARKET,
        predictions,
        slate["markets"],
        slate["events"],
        model_source=str(underlying.get("model_version")),
        model_artifact_hash=str(underlying.get("artifact_hash")),
    )
    if not inputs:
        return {"status": "unavailable", "logged": 0, "reason": "no model means for the matched slate"}
    summary = log_nba_anchor_v10(
        forecast={"anchor_v10_inputs": inputs},
        market=MARKET,
        data_root=data_root,
        args_date=args_date,
        config=config,
        registry=registry,
        bans=bans,
        flat_ledger=flat_ledger,
        serving=False,
        model_version=model_id,
        artifact_rel=artifact_rel,
    )
    return {
        "status": "ok",
        "games": summary.get("games", len(inputs)),
        "logged": summary.get("logged", 0),
        "anchor_sources": summary.get("anchor_sources", {}),
        "skipped": summary.get("skipped", []),
    }


def _v13_engine_summary(
    champion_forecast: dict[str, Any] | None,
    *,
    config: dict,
    registry: Any,
    bans: Any,
    flat_ledger: Any,
    decision_time: datetime,
) -> dict[str, Any]:
    """The frozen engine control: the champion's own priced contracts, re-logged under the engine id."""
    contracts = list((champion_forecast or {}).get("priced_contracts") or [])
    if (champion_forecast or {}).get("model_version") != "nba-spread-v13":
        return {"status": "unavailable", "logged": 0, "reason": "champion slate is not nba-spread-v13"}
    artifact, error = _load_exact(V13_ENGINE)
    if artifact is None:
        return {"status": "unavailable", "logged": 0, "reason": error}
    artifact_hash = str(artifact["artifact_hash"])

    def _features(contract: dict[str, Any]) -> dict[str, Any]:
        raw = contract.get("model_input_snapshot")
        try:
            features = json.loads(raw)["features"] if isinstance(raw, str) else (raw or {}).get("features")
        except (KeyError, TypeError, ValueError):
            features = None
        return {
            **(features or {}),
            "control": "frozen nba-spread-v13-engine",
            "champion_model_version": (champion_forecast or {}).get("model_version"),
            "champion_probability": contract.get("model_probability"),
        }

    def _snapshot(contract: dict[str, Any]) -> str:
        return _capture_snapshot(
            contract,
            model_version=V13_ENGINE,
            artifact_hash=artifact_hash,
            probability=float(contract["model_probability"]),
            features=_features(contract),
        )

    def _rationale(contract: dict[str, Any]) -> str:
        return (
            "Engine control (frozen nba-spread-v13-engine): repeats the champion nba-spread-v13 "
            f"probability {float(contract['model_probability']) * 100:.1f}% on {contract['selection']} "
            f"{contract['line']} at ask {float(contract['executable_ask']) * 100:.1f}%. "
            f"market_slug={contract.get('market_slug')}"
        )

    summary = _log_contracts(
        V13_ENGINE,
        contracts,
        artifact_hash=artifact_hash,
        calibration_method="margin_normal_control",
        rationale_for=_rationale,
        snapshot_for=_snapshot,
        config=config,
        registry=registry,
        bans=bans,
        flat_ledger=flat_ledger,
        decision_time=decision_time,
    )
    summary["status"] = "ok"
    summary["games"] = len(contracts)
    return summary


def log_nba_spread_challengers(
    *,
    args_date: str,
    config: dict,
    registry: Any,
    bans: Any,
    flat_ledger: Any,
    data_root: Any,
    champion_forecast: dict[str, Any] | None = None,
    observed_at: datetime | None = None,
) -> dict[str, Any]:
    """Price and log every routed NBA spread shadow challenger, Flat only.

    ``registry`` and ``bans`` are the entity registry and ban list the champion pass already built;
    ``champion_forecast`` is the champion slate result (used by the engine control only).
    """
    started = time.monotonic()
    if flat_ledger is None:
        return {"status": "no_flat_ledger"}
    production_registry = ProductionModelRegistry.load(PROJECT_ROOT)
    routed = [
        entry.model_id
        for entry in production_registry.challengers_for(SPORT, MARKET)
        if entry.model_id in WIRED_MODELS
    ]
    if ANCHOR_V10 in routed:
        champion = production_registry.champion(SPORT, MARKET)
        if champion is None or champion.model_id not in ANCHOR_V10_BESIDE:
            routed.remove(ANCHOR_V10)
    if not routed:
        return {"status": "no_challengers_routed"}

    observed = observed_at or utc_now()
    slate = _spread_slate(data_root, args_date, observed)
    decision_time = utc_now()
    summaries: dict[str, Any] = {}

    anchors = {
        ANCHOR_V11: RESEARCH_DIR / f"{ANCHOR_V11}.json",
        ANCHOR_V10: Path("config/models") / f"{ANCHOR_V10}.json",
    }
    for model_id, artifact_rel in anchors.items():
        if model_id not in routed:
            continue
        try:
            summaries[model_id] = _anchor_summary(
                slate,
                model_id=model_id,
                artifact_rel=artifact_rel,
                data_root=data_root,
                args_date=args_date,
                config=config,
                registry=registry,
                bans=bans,
                flat_ledger=flat_ledger,
            )
        except Exception as error:
            _logger.warning("%s shadow did not price", model_id, exc_info=True)
            summaries[model_id] = {
                "status": "unavailable",
                "logged": 0,
                "reason": f"{type(error).__name__}: {str(error)[:200]}",
            }

    if MARGIN_V91 in routed:
        summary: dict[str, Any] = {"status": "unavailable", "logged": 0}
        summaries[MARGIN_V91] = summary
        try:
            contracts, artifact, error = _v91_contracts(slate)
            if artifact is None:
                summary["reason"] = error
            else:
                artifact_hash = str(artifact["artifact_hash"])

                def _snapshot(contract: dict[str, Any]) -> str:
                    return _capture_snapshot(
                        contract,
                        model_version=MARGIN_V91,
                        artifact_hash=artifact_hash,
                        probability=float(contract["model_probability"]),
                        features=contract["feature_basis"],
                    )

                def _rationale(contract: dict[str, Any]) -> str:
                    basis = contract["feature_basis"]
                    return (
                        "Shadow challenger nba-spread-margin-v9-1: expected home margin "
                        f"{float(basis.get('mean') or 0.0):+.2f} vs away line "
                        f"{float(basis.get('contract_line') or 0.0):+.2f} "
                        f"(sd {basis.get('sd')}); P({contract['selection']} {contract['line']}) "
                        f"{float(contract['model_probability']) * 100:.1f}% at ask "
                        f"{float(contract['executable_ask']) * 100:.1f}%. "
                        f"market_slug={contract.get('market_slug')}"
                    )

                written = _log_contracts(
                    MARGIN_V91,
                    contracts,
                    artifact_hash=artifact_hash,
                    calibration_method="margin_normal",
                    rationale_for=_rationale,
                    snapshot_for=_snapshot,
                    config=config,
                    registry=registry,
                    bans=bans,
                    flat_ledger=flat_ledger,
                    decision_time=decision_time,
                )
                summary.update(written, status="ok", games=len(contracts))
        except Exception as error:
            _logger.warning("nba-spread-margin-v9-1 shadow did not price", exc_info=True)
            summary["reason"] = f"{type(error).__name__}: {str(error)[:200]}"

    if V13_ENGINE in routed:
        try:
            summaries[V13_ENGINE] = _v13_engine_summary(
                champion_forecast,
                config=config,
                registry=registry,
                bans=bans,
                flat_ledger=flat_ledger,
                decision_time=decision_time,
            )
        except Exception as error:
            _logger.warning("nba-spread-v13-engine control did not log", exc_info=True)
            summaries[V13_ENGINE] = {
                "status": "unavailable",
                "logged": 0,
                "reason": f"{type(error).__name__}: {str(error)[:200]}",
            }

    skipped = Counter()
    for summary in summaries.values():
        for entry in summary.get("skipped") or []:
            skipped[str(entry.get("reason"))] += 1
    return {
        "status": "ok",
        "challengers": summaries,
        "skipped": dict(skipped),
        "unmatched": slate["unmatched"],
        "seconds": round(time.monotonic() - started, 1),
    }


def run_nba_spread_challengers_best_effort(**kwargs: Any) -> dict[str, Any]:
    """:func:`log_nba_spread_challengers` that never raises into the champion's pass."""
    try:
        return log_nba_spread_challengers(**kwargs)
    except Exception as error:
        _logger.warning("NBA spread challenger logging did not run", exc_info=True)
        return {"status": "unavailable", "reason": f"{type(error).__name__}: {str(error)[:200]}"}


__all__ = [
    "log_nba_spread_challengers",
    "run_nba_spread_challengers_best_effort",
]
