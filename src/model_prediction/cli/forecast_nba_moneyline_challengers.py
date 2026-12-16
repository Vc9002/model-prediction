"""NBA moneyline shadow challengers: Flat-only rows beside the champion, one set per routed challenger.

``challengers.NBA.moneyline`` in ``config/production.yaml`` routes ``nba-elo-logit-v11`` (a regression
on the log-odds of a re-tuned Elo) and ``nba-elo-topband-v5.1`` (v5's own model with a top-band
log-odds stretch). Registering a route alone produces no rows: only NCAAF code consumes
``challengers_for`` (quick 261129-mfu TRACE Q3), so this module is the consumer for NBA moneyline.

Each routed challenger prices the same slate with its own hash-verified artifact and writes one Flat
row per game under its own model id. Rows are downgraded to paper, never reach Main, and are never
selected by the auto-buyer (it matches exact model ids and neither id is whitelisted). Nothing here
changes what ``nba-elo-trend-lr-v5`` serves, and promotion stays a separate governed decision.

The decision time is the one the champion's own Flat pass captured (``observed_at``); no second
``utc_now()`` is taken here, and each quote is bounded to its candidate's own decision time.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT, ledger_path, unit_policy
from ..data_sources.espn import ESPNClient
from ..data_sources.polymarket_us import probability_to_american
from ..domain import EASTERN, League, MarketType, ModelOrigin, PickRequest, parse_utc
from ..eligibility import evaluate_eligibility
from ..entities import EntityResolutionError
from ..features.base import FeatureStore
from ..learned_forward import build_learned_moneyline_slate, match_executable_quote
from ..production_registry import ProductionModelRegistry

_logger = logging.getLogger(__name__)

SPORT = "NBA"
MARKET = "moneyline"
PARENT_HASH_MISMATCH = "NO_CALL_PARENT_ARTIFACT_HASH_MISMATCH"
QUOTE_UNAVAILABLE = "NO_CALL_MONEYLINE_QUOTE_UNAVAILABLE"
RISKS = (
    "Shadow challenger, Flat only; accuracy evidence for a possible future operator decision; "
    "never Main, never the auto-buyer"
)


def _parent_artifact_hash(payload: dict[str, Any], forecast_module: Any) -> tuple[str | None, str | None]:
    """Hash of the exact artifact the child extends, named by the child's parent_model_version."""
    parent_model = payload.get("parent_model_version")
    if not parent_model:
        return None, "child artifact names no parent model"
    parent_payload, error = forecast_module._load_exact_artifact_contract(str(parent_model))
    if parent_payload is None:
        return None, error
    return str(parent_payload["artifact_hash"]), None


def nba_moneyline_challenger_slates(
    *,
    args_date: str,
    config: dict,
    observed_at: datetime,
    production_registry: Any | None = None,
) -> list[dict[str, Any]]:
    """Price the real NBA slate with every routed challenger. Read-only: nothing is written anywhere.

    One dict per challenger: ``model_id``, ``status`` (``ok``, ``blocked`` or ``error``), ``reason``,
    ``candidates`` and ``artifact_hash``. Each challenger runs in its own try/except, so one failing
    never removes another's slate.
    """
    from . import forecast as _forecast

    production_registry = production_registry or ProductionModelRegistry.load(PROJECT_ROOT)
    out: list[dict[str, Any]] = []
    model_config = config["models"][SPORT]
    store = FeatureStore(Path(ledger_path(config)).parent)
    for entry in production_registry.challengers_for(SPORT, MARKET):
        result: dict[str, Any] = {
            "model_id": entry.model_id,
            "status": "blocked",
            "reason": None,
            "candidates": [],
            "artifact_hash": None,
        }
        out.append(result)
        try:
            payload, error = _forecast._load_exact_artifact_contract(entry.model_id)
            if payload is None:
                result["reason"] = error
                continue
            result["artifact_hash"] = str(payload["artifact_hash"])
            parent_hash = payload.get("parent_artifact_hash")
            if parent_hash is not None:
                # The evidence for a recalibrated child belongs to one exact parent artifact; a changed
                # parent is a different model, so the child declines rather than log under the old name.
                parent_artifact_hash, parent_error = _parent_artifact_hash(payload, _forecast)
                if parent_artifact_hash is None or parent_artifact_hash != parent_hash:
                    result["reason"] = PARENT_HASH_MISMATCH + (
                        f": {parent_error}" if parent_error else ""
                    )
                    continue
            candidates, skipped, scheduled = build_learned_moneyline_slate(
                sport=SPORT.lower(),
                game_date=args_date,
                store=store,
                client=ESPNClient(),
                artifact_path=PROJECT_ROOT / "config" / "models" / f"{entry.model_id}.json",
                observed_at=observed_at,
                minimum_team_history_games=int(model_config.get("minimum_team_history_games", 10)),
            )
            result.update(
                status="ok",
                candidates=list(candidates),
                skipped=list(skipped),
                scheduled_games=scheduled,
            )
        except Exception as error:
            _logger.warning("NBA moneyline challenger %s slate failed", entry.model_id, exc_info=True)
            result.update(status="error", reason=f"{type(error).__name__}: {str(error)[:200]}")
    return out


def _calibration_method(model_id: str, payload: dict[str, Any] | None) -> str:
    calibration = ((payload or {}).get("market_models", {}).get(MARKET, {}) or {}).get("calibration") or {}
    return str(calibration.get("method") or "learned_lr")


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _log_one_challenger(
    slate: dict[str, Any],
    *,
    args_date: str,
    config: dict,
    registry: Any,
    bans: Any,
    flat_ledger: Any,
    observed_at: datetime,
    force: bool,
    data_root: Path,
    forecast_module: Any,
) -> dict[str, Any]:
    model_id = slate["model_id"]
    summary: dict[str, Any] = {
        "status": slate["status"],
        "reason": slate.get("reason"),
        "logged": 0,
        "logged_event_ids": [],
        "skipped": [],
    }
    if slate["status"] != "ok":
        return summary
    payload, _ = forecast_module._load_exact_artifact_contract(model_id)
    method = _calibration_method(model_id, payload)
    for candidate in slate["candidates"]:
        event_id = str(candidate.event_id)
        if force:
            # --force backfills a past date: each game is decided just before its own start, mirroring
            # the champion's per-candidate rule.
            try:
                effective_now = parse_utc(candidate.event_start_utc) - timedelta(seconds=1)
            except ValueError:
                effective_now = observed_at
        else:
            effective_now = observed_at
        quote = match_executable_quote(data_root, SPORT.lower(), args_date, candidate)
        lineage = None
        if quote is not None and bool(quote.get("timestamp_valid", False)):
            lineage = forecast_module._canonical_market_snapshot_lineage(
                quote,
                Path(
                    quote.get("_archive_path")
                    or Path(data_root) / "odds" / SPORT.lower() / args_date / "polymarket_snapshots.jsonl"
                ),
            )
        if quote is None or lineage is None:
            summary["skipped"].append({"event_id": event_id, "reason": QUOTE_UNAVAILABLE})
            continue
        ask = float(quote["executable_ask"])
        try:
            event_et = (
                datetime.fromisoformat(candidate.event_start_utc)
                .astimezone(EASTERN)
                .strftime("%Y-%m-%dT%H:%M:%S%z")
            )
        except (ValueError, TypeError):
            event_et = candidate.event_start_utc
        basis = candidate.feature_basis
        request = PickRequest(
            event_start_utc=event_et,
            event_id=event_id,
            league=League.NBA,
            away_team=candidate.away_team,
            home_team=candidate.home_team,
            market_type=MarketType.MONEYLINE,
            selection=candidate.selection,
            line=None,
            sportsbook="polymarket_us",
            american_odds=probability_to_american(ask),
            model_probability=candidate.model_probability,
            model_uncertainty=None,
            model_version=candidate.model_version,
            rationale=(
                f"Shadow challenger {candidate.model_version}: win probability "
                f"{_pct(candidate.model_probability)}; executable ask {_pct(ask)} ({quote['market_slug']}); "
                f"model minus ask {candidate.model_probability - ask:+.4f}."
            ),
            risks=RISKS,
            model_origin=ModelOrigin.STATISTICAL_MODEL,
            model_enabled=True,
            observed_at_utc=str(quote.get("observed_at_utc") or ""),
            model_artifact_hash=candidate.model_artifact_hash,
            calibration_method=method,
            calibration_version=candidate.model_version,
            calibration_artifact_hash=candidate.model_artifact_hash,
            feature_schema_version=candidate.feature_snapshot_hash[:16],
            entity_map_version=registry.version,
            code_revision=candidate.model_version,
            decision_no_vig_probability=quote.get("no_vig_probability"),
            elo_probability=basis.get("elo_probability"),
            trend_gap=basis.get("trend_gap"),
            defensive_trend_gap=basis.get("defensive_trend_gap"),
            model_input_snapshot_json=(
                _snapshot_json(candidate) if getattr(candidate, "model_input_snapshot", None) else None
            ),
            unavailable_features=(
                ",".join(candidate.unavailable_features) if candidate.unavailable_features else None
            ),
            **lineage,
        )
        try:
            request.validate(now=effective_now)
            away = registry.resolve(request.league, request.away_team, request.event_start_utc)
            home = registry.resolve(request.league, request.home_team, request.event_start_utc)
            with forecast_module._LEDGER_LOCK:
                eligibility = forecast_module._downgrade_unserved(
                    evaluate_eligibility(
                        request,
                        registry,
                        bans,
                        flat_ledger.exposure(
                            request,
                            now=effective_now,
                            canonical_team_ids=(away.canonical_team_id, home.canonical_team_id),
                        ),
                        unit_policy(config),
                        now=effective_now,
                    )
                )
                existing_pick_id = forecast_module._append_secondary_ledger(
                    flat_ledger, request, eligibility, effective_now, "nba_moneyline_challenger:flat_ledger"
                )
            if existing_pick_id is None:
                summary["logged"] += 1
                summary["logged_event_ids"].append(event_id)
            else:
                # A re-run of the same slate hits the ledger's duplicate key (it includes the model id);
                # that is a skip, never a logged row.
                summary["skipped"].append(
                    {"event_id": event_id, "reason": "duplicate", "existing_pick_id": existing_pick_id}
                )
        except (EntityResolutionError, ValueError) as error:
            summary["skipped"].append({"event_id": event_id, "reason": str(error)[:200]})
    return summary


def _snapshot_json(candidate: Any) -> str:
    return json.dumps(candidate.model_input_snapshot, sort_keys=True, allow_nan=False)


def log_nba_moneyline_challengers(
    *,
    args_date: str,
    config: dict,
    registry: Any,
    bans: Any,
    flat_ledger: Any,
    observed_at: datetime,
    force: bool = False,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Append one Flat row per priced game per routed challenger, under that challenger's own id.

    ``registry`` and ``bans`` are the entity registry and ban list the champion pass already built.
    Returns ``{"status": ..., "challengers": {model_id: {status, logged, logged_event_ids, skipped}}}``;
    with an empty route it logs nothing and reports ``no_challengers_routed``.
    """
    from . import forecast as _forecast

    production_registry = ProductionModelRegistry.load(PROJECT_ROOT)
    if not production_registry.challengers_for(SPORT, MARKET):
        return {"status": "no_challengers_routed", "challengers": {}}
    root = Path(data_root) if data_root is not None else Path(ledger_path(config)).parent
    slates = nba_moneyline_challenger_slates(
        args_date=args_date,
        config=config,
        observed_at=observed_at,
        production_registry=production_registry,
    )
    results: dict[str, Any] = {}
    for slate in slates:
        try:
            results[slate["model_id"]] = _log_one_challenger(
                slate,
                args_date=args_date,
                config=config,
                registry=registry,
                bans=bans,
                flat_ledger=flat_ledger,
                observed_at=observed_at,
                force=force,
                data_root=root,
                forecast_module=_forecast,
            )
        except Exception as error:
            _logger.warning("NBA moneyline challenger %s logging failed", slate["model_id"], exc_info=True)
            results[slate["model_id"]] = {
                "status": "error",
                "reason": f"{type(error).__name__}: {str(error)[:200]}",
                "logged": 0,
                "logged_event_ids": [],
                "skipped": [],
            }
    return {"status": "ok", "challengers": results}


def run_nba_moneyline_challengers_best_effort(**kwargs: Any) -> dict[str, Any]:
    """``log_nba_moneyline_challengers`` that never raises: the champion's Flat pass must not depend on it."""
    try:
        return log_nba_moneyline_challengers(**kwargs)
    except Exception as error:
        _logger.warning("NBA moneyline challenger logging failed", exc_info=True)
        return {"status": "error", "reason": f"{type(error).__name__}: {str(error)[:200]}"}


__all__ = [
    "PARENT_HASH_MISMATCH",
    "QUOTE_UNAVAILABLE",
    "log_nba_moneyline_challengers",
    "nba_moneyline_challenger_slates",
    "run_nba_moneyline_challengers_best_effort",
]
