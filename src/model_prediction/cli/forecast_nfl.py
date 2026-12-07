"""NFL spread and total sport blocks (the slate builders stay in forecast.py).

Mechanically split out of forecast.py; every name here is re-exported from
model_prediction.cli.forecast so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from ..cross_market_consistency import validate_cross_market_pick_coherence
from ..data_sources.polymarket_us import probability_to_american
from ..domain import League, MarketType, ModelOrigin, PickRequest
from ..entities import EntityResolutionError
from ..late_bound import late_bound
from ..learned_forward import reuse_moneyline_scans
from ..ledger import DuplicatePickError
from .forecast_nfl_moneyline_shadow import log_nfl_margin_moneyline_shadow, without_moneyline_shadow_rows
from .forecast_nfl_support import _main_call_eligible
from .state import _LEDGER_LOCK

logger = logging.getLogger("model_prediction.cli")


# Names the original module owns for patching: resolved there on every call (see late_bound).
ESPNClient = late_bound("model_prediction.cli.forecast", "ESPNClient")
_append_secondary_ledger = late_bound("model_prediction.cli.forecast", "_append_secondary_ledger")
_downgrade_unserved = late_bound("model_prediction.cli.forecast", "_downgrade_unserved")
_forecast_nfl_spread_slate = late_bound("model_prediction.cli.forecast", "_forecast_nfl_spread_slate")
_forecast_nfl_total_slate = late_bound("model_prediction.cli.forecast", "_forecast_nfl_total_slate")
_is_registered_serving_model = late_bound("model_prediction.cli.forecast", "_is_registered_serving_model")
evaluate_eligibility = late_bound("model_prediction.cli.forecast", "evaluate_eligibility")
unit_policy = late_bound("model_prediction.cli.forecast", "unit_policy")
utc_now = late_bound("model_prediction.cli.forecast", "utc_now")


def _memoized_registered_check() -> Callable[[str, str, str], bool]:
    """``_is_registered_serving_model`` answered once per (model, sport, market) for one sport block.

    Each call re-parses and re-validates config/production.yaml (~0.1 s), and the block asked it
    once per contract while holding the ledger lock. The champion map does not change within the
    seconds a block runs, and the answer is the same for every contract of one block.
    """
    answers: dict[tuple[str, str, str], bool] = {}

    def check(model_version: str, sport: str, market: str) -> bool:
        key = (model_version, sport, market)
        if key in answers:
            return True
        # Only a "yes" is remembered: False also comes back when production.yaml is briefly unreadable, and
        # the unmemoised code retried it for the next contract.
        registered = _is_registered_serving_model(model_version, sport, market)
        if registered:
            answers[key] = True
        return registered

    return check


def _retire_conflicting_side_calls(
    ledgers: tuple[Any, ...],
    *,
    event_id: str,
    market_type: str,
    selection: str,
    line: float | None,
) -> None:
    """Retire each Main-tier conflicting ID while preserving Flat diagnostics."""
    for ledger in {id(item): item for item in ledgers if item is not None}.values():
        conflicting_ids = []
        for row in ledger.rows(filters={"event_id": event_id}):
            if str(row.get("status", "")).lower() != "open" or row.get("decision") != "CALL":
                continue
            coherent, _ = validate_cross_market_pick_coherence(market_type, selection, line, [row])
            if not coherent:
                conflicting_ids.append(row["pick_id"])
        if conflicting_ids:
            ledger.supersede_open_rows(
                conflicting_ids,
                reason="NFL moneyline/spread models disagree; no side call",
                allow_staked_removal=True,
            )


def _forecast_nfl_spread_sport(
    *,
    data_root,
    args_date: str,
    config: dict,
    registry,
    bans,
    main_ledger=None,
    flat_ledger=None,
    force: bool = False,
    observed_at: datetime | None = None,
) -> dict:
    """Log NFL spread picks to Main (CALL only) + Flat (every candidate)."""
    decision_observed_at = observed_at or (
        utc_now() if not force else datetime.strptime(args_date, "%Y-%m-%d").replace(tzinfo=UTC)
    )
    forecast = _forecast_nfl_spread_slate(
        data_root,
        args_date,
        ESPNClient(),
        observed_at=decision_observed_at,
        max_input_age_hours=float(config.get("project", {}).get("maximum_data_age_hours", 12)),
    )
    exposure_source = flat_ledger or main_ledger
    if exposure_source is None:
        forecast["logged"] = 0
        return forecast

    observed_now = decision_observed_at
    model_config = config.get("models", {}).get("NFL", {})
    min_edge = float(model_config.get("min_edge", 0.05))
    max_disagreement = float(config.get("project", {}).get("maximum_unreviewed_market_disagreement", 0.10))
    logged: list[dict] = []
    duplicates: list[str] = []
    main_duplicates: list[str] = []
    skipped: list[dict] = []
    is_registered_serving_model = _memoized_registered_check()

    for contract in forecast["priced_contracts"]:
        ask = contract["executable_ask"]
        contract_sportsbook = str(contract.get("sportsbook") or "polymarket_us")
        request = PickRequest(
            event_start_utc=contract["event_start_utc"],
            event_id=contract["event_id"],
            league=League.NFL,
            away_team=contract["away_team"],
            home_team=contract["home_team"],
            market_type=MarketType.SPREAD,
            selection=contract["selection"],
            line=contract["line"],
            sportsbook=contract_sportsbook,
            american_odds=probability_to_american(ask),
            model_probability=contract["model_probability"],
            model_uncertainty=contract["model_uncertainty"],
            model_version=contract["model_version"],
            rationale=(f"{contract['rationale']} Executable ask {ask:.4f} ({contract['market_slug']})."),
            risks=(
                f"NFL structural engine {contract['model_version']}: in the 2021-2026 replay its structural "
                "signal carried no information beyond the closing line; treat edge as price edge only."
            ),
            model_origin=ModelOrigin.STATISTICAL_MODEL,
            model_enabled=True,
            observed_at_utc=contract["observed_at_utc"],
            model_artifact_hash=contract["model_artifact_hash"],
            calibration_method=contract.get("calibration_method", "margin_normal"),
            calibration_version=contract.get("calibration_version", contract["model_version"]),
            calibration_artifact_hash=contract.get(
                "calibration_artifact_hash", contract["model_artifact_hash"]
            ),
            feature_schema_version="2",
            code_revision=contract["model_artifact_hash"],
            decision_consensus_probability=contract.get("decision_consensus_probability"),
            decision_consensus_line=contract.get("decision_consensus_line"),
            model_input_snapshot_json=json.dumps(
                contract["model_input_snapshot"], sort_keys=True, allow_nan=False
            )
            if contract.get("model_input_snapshot") is not None
            else None,
            **(contract.get("market_lineage") or {}),
        )
        try:
            request.validate(now=observed_now)
            away = registry.resolve(request.league, request.away_team, request.event_start_utc)
            home = registry.resolve(request.league, request.home_team, request.event_start_utc)
            with _LEDGER_LOCK:
                eligibility = evaluate_eligibility(
                    request,
                    registry,
                    bans,
                    exposure_source.exposure(
                        request,
                        now=observed_now,
                        canonical_team_ids=(away.canonical_team_id, home.canonical_team_id),
                    ),
                    unit_policy(config),
                    now=observed_now,
                )
                if (
                    contract.get("model_qualified") is not True
                    or (contract_sportsbook == "polymarket_us" and contract.get("market_lineage") is None)
                    or not is_registered_serving_model(
                        request.model_version,
                        request.league.value,
                        request.market_type.value,
                    )
                ):
                    eligibility = _downgrade_unserved(eligibility)
                flat_eligibility = eligibility
                if eligibility.decision == "CALL":
                    existing_for_event = without_moneyline_shadow_rows(
                        exposure_source.rows(filters={"event_id": str(contract["event_id"])})
                    )
                    coherent, _ = validate_cross_market_pick_coherence(
                        "spread", request.selection, request.line, existing_for_event
                    )
                    if not coherent:
                        _retire_conflicting_side_calls(
                            (main_ledger,),
                            event_id=str(contract["event_id"]),
                            market_type="spread",
                            selection=request.selection,
                            line=request.line,
                        )
                        request = replace(
                            request,
                            rationale=(
                                request.rationale + " Cross-market conflict with an active NFL moneyline; "
                                "preserved as a Flat diagnostic call and excluded from Main."
                            ),
                        )
                        eligibility = replace(
                            eligibility,
                            qualified=False,
                            decision="NO_CALL",
                            reason_code="REJECTED_CROSS_MARKET_CONFLICT",
                        )
                if (
                    flat_ledger is not None
                    and _append_secondary_ledger(
                        flat_ledger, request, flat_eligibility, observed_now, "nfl_spread:flat_ledger"
                    )
                    is not None
                ):
                    duplicates.append(contract["event_id"])
                contract_edge = float(contract["model_probability"]) - float(contract["executable_ask"])
                is_heavy_dog = abs(float(contract.get("line") or 0.0)) >= 8.0
                effective_min_edge = min_edge + 0.02 if is_heavy_dog else min_edge
                if (
                    main_ledger is not None
                    and _main_call_eligible(
                        eligibility,
                        edge=contract_edge,
                        min_edge=effective_min_edge,
                        max_edge=max_disagreement,
                    )
                    and _append_secondary_ledger(
                        main_ledger, request, eligibility, observed_now, "nfl_spread:main_ledger"
                    )
                    is not None
                ):
                    main_duplicates.append(contract["event_id"])
            logged.append(contract["event_id"])
        except DuplicatePickError as error:
            duplicates.append(error.pick_id)
        except (EntityResolutionError, ValueError) as error:
            skipped.append({"event_id": contract["event_id"], "reason": str(error)[:200]})

    if flat_ledger is not None:
        # Same slate, same decision timestamp as the spread rows above. A failure
        # here must never cost the spread picks, so it is contained and reported.
        try:
            # One read of the day's snapshot file prices every game (it was one read per game).
            with reuse_moneyline_scans():
                forecast["moneyline_shadow"] = log_nfl_margin_moneyline_shadow(
                    forecast=forecast,
                    data_root=data_root,
                    args_date=args_date,
                    config=config,
                    registry=registry,
                    bans=bans,
                    flat_ledger=flat_ledger,
                    observed_now=observed_now,
                )
        except Exception:  # shadow logging is best-effort by design
            logger.warning("nfl moneyline margin challenger failed to log", exc_info=True)
            forecast["moneyline_shadow"] = {"status": "error", "logged": 0, "skipped": []}
    forecast["logged"] = len(logged)
    forecast["logged_event_ids"] = logged
    forecast["duplicate_pick_ids"] = duplicates
    forecast["main_ledger_duplicate_event_ids"] = main_duplicates
    forecast["skipped"] = forecast.get("unmatched", []) + skipped
    return forecast


def _forecast_nfl_total_sport(
    *,
    data_root,
    args_date: str,
    config: dict,
    registry,
    bans,
    main_ledger=None,
    flat_ledger=None,
    force: bool = False,
    observed_at: datetime | None = None,
) -> dict:
    """Log NFL total picks to Main (CALL only) + Flat (every candidate)."""
    decision_observed_at = observed_at or (
        utc_now() if not force else datetime.strptime(args_date, "%Y-%m-%d").replace(tzinfo=UTC)
    )
    forecast = _forecast_nfl_total_slate(
        data_root,
        args_date,
        ESPNClient(),
        observed_at=decision_observed_at,
        max_input_age_hours=float(config.get("project", {}).get("maximum_data_age_hours", 12)),
    )
    exposure_source = flat_ledger or main_ledger
    if exposure_source is None:
        forecast["logged"] = 0
        return forecast

    observed_now = decision_observed_at
    model_config = config.get("models", {}).get("NFL", {})
    min_edge = float(model_config.get("min_edge", 0.05))
    max_disagreement = float(config.get("project", {}).get("maximum_unreviewed_market_disagreement", 0.10))
    logged: list[dict] = []
    duplicates: list[str] = []
    main_duplicates: list[str] = []
    skipped: list[dict] = []
    is_registered_serving_model = _memoized_registered_check()

    for contract in forecast["priced_contracts"]:
        ask = contract["executable_ask"]
        contract_sportsbook = str(contract.get("sportsbook") or "polymarket_us")
        request = PickRequest(
            event_start_utc=contract["event_start_utc"],
            event_id=contract["event_id"],
            league=League.NFL,
            away_team=contract["away_team"],
            home_team=contract["home_team"],
            market_type=MarketType.TOTAL,
            selection=contract["selection"],
            line=contract["line"],
            sportsbook=contract_sportsbook,
            american_odds=probability_to_american(ask),
            model_probability=contract["model_probability"],
            model_uncertainty=contract["model_uncertainty"],
            model_version=contract["model_version"],
            rationale=(f"{contract['rationale']} Executable ask {ask:.4f} ({contract['market_slug']})."),
            risks=(
                f"NFL structural engine {contract['model_version']}: in the 2021-2026 replay its structural "
                "signal carried no information beyond the closing line; treat edge as price edge only."
            ),
            model_origin=ModelOrigin.STATISTICAL_MODEL,
            model_enabled=True,
            observed_at_utc=contract["observed_at_utc"],
            model_artifact_hash=contract["model_artifact_hash"],
            calibration_method=contract.get("calibration_method", "total_normal"),
            calibration_version=contract.get("calibration_version", contract["model_version"]),
            calibration_artifact_hash=contract.get(
                "calibration_artifact_hash", contract["model_artifact_hash"]
            ),
            feature_schema_version="2",
            code_revision=contract["model_artifact_hash"],
            decision_consensus_probability=contract.get("decision_consensus_probability"),
            decision_consensus_line=contract.get("decision_consensus_line"),
            model_input_snapshot_json=json.dumps(
                contract["model_input_snapshot"], sort_keys=True, allow_nan=False
            )
            if contract.get("model_input_snapshot") is not None
            else None,
            **(contract.get("market_lineage") or {}),
        )
        try:
            request.validate(now=observed_now)
            away = registry.resolve(request.league, request.away_team, request.event_start_utc)
            home = registry.resolve(request.league, request.home_team, request.event_start_utc)
            with _LEDGER_LOCK:
                eligibility = evaluate_eligibility(
                    request,
                    registry,
                    bans,
                    exposure_source.exposure(
                        request,
                        now=observed_now,
                        canonical_team_ids=(away.canonical_team_id, home.canonical_team_id),
                    ),
                    unit_policy(config),
                    now=observed_now,
                )
                if (
                    contract.get("model_qualified") is not True
                    or (contract_sportsbook == "polymarket_us" and contract.get("market_lineage") is None)
                    or not is_registered_serving_model(
                        request.model_version,
                        request.league.value,
                        request.market_type.value,
                    )
                ):
                    eligibility = _downgrade_unserved(eligibility)
                if (
                    flat_ledger is not None
                    and _append_secondary_ledger(
                        flat_ledger, request, eligibility, observed_now, "nfl_total:flat_ledger"
                    )
                    is not None
                ):
                    duplicates.append(contract["event_id"])
                contract_edge = float(contract["model_probability"]) - float(contract["executable_ask"])
                is_high_total_over = (
                    str(request.selection).lower() == "over" and float(request.line or 0.0) >= 47.0
                )
                effective_min_edge = min_edge + 0.02 if is_high_total_over else min_edge
                if (
                    main_ledger is not None
                    and _main_call_eligible(
                        eligibility,
                        edge=contract_edge,
                        min_edge=effective_min_edge,
                        max_edge=max_disagreement,
                    )
                    and _append_secondary_ledger(
                        main_ledger, request, eligibility, observed_now, "nfl_total:main_ledger"
                    )
                    is not None
                ):
                    main_duplicates.append(contract["event_id"])
            logged.append(contract["event_id"])
        except DuplicatePickError as error:
            duplicates.append(error.pick_id)
        except (EntityResolutionError, ValueError) as error:
            skipped.append({"event_id": contract["event_id"], "reason": str(error)[:200]})

    forecast["logged"] = len(logged)
    forecast["logged_event_ids"] = logged
    forecast["duplicate_pick_ids"] = duplicates
    forecast["main_ledger_duplicate_event_ids"] = main_duplicates
    forecast["skipped"] = forecast.get("unmatched", []) + skipped
    return forecast
