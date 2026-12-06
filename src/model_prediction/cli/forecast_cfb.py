"""College-football per-sport forecast block.

Mechanically split out of forecast.py; every name here is re-exported from
model_prediction.cli.forecast so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import json
import logging

from ..domain import League, MarketType, ModelOrigin, PickRequest, parse_utc
from ..late_bound import late_bound
from ..ledger import DuplicatePickError
from ..lifecycle import model_enabled
from .state import _LEDGER_LOCK

logger = logging.getLogger("model_prediction.cli")


# Names the original module owns for patching: resolved there on every call (see late_bound).
_append_secondary_ledger = late_bound("model_prediction.cli.forecast", "_append_secondary_ledger")
_load_exact_artifact_contract = late_bound("model_prediction.cli.forecast", "_load_exact_artifact_contract")
contract_snapshot_json = late_bound("model_prediction.cli.forecast", "contract_snapshot_json")
evaluate_gated_research_eligibility = late_bound(
    "model_prediction.cli.forecast", "evaluate_gated_research_eligibility"
)
unit_policy = late_bound("model_prediction.cli.forecast", "unit_policy")
utc_now = late_bound("model_prediction.cli.forecast", "utc_now")


# NCAAF model ids whose rows may reach the gated and Main ledgers (the champion line and its rollbacks). Every other
# NCAAF id (v6.2, v7, v7.1, v5.1 challengers) is research/Flat only. quick-261123-6q5 adds the v7.2 champion.
NCAAF_MAIN_VERSIONS = (
    "cfb-structural-v7.2",
    "cfb-structural-v5.2",
    "cfb-structural-v5",
    "cfb-structural-v4",
    "cfb-structural-v3",
    "cfb-structural-v2",
)


def _forecast_cfb_sport(
    *,
    data_root,
    args_date: str,
    config: dict,
    research_ledger=None,
    gated_ledger=None,
    flat_ledger=None,
    main_ledger=None,
    force: bool = False,
) -> dict:
    """Forecast and log College Football slate (Moneyline, Spread, Total).

    flat_ledger: unconditionally logs all candidate forecasts across all 3 markets.
    main_ledger: logs qualified calls meeting min_edge and uncertainty thresholds with edge-scaled sizing.
    """
    from ..data_sources.polymarket_us import probability_to_american
    from ..models.cfb_structural_v4 import main_gates_from_artifact
    from ..models.college_football import build_cfb_slate, cfb_model_for_artifact

    model_config = config.get("models", {}).get("NCAAF", {})
    serving_version = str(model_config.get("active_production_version") or "cfb-structural-v5")
    serving_artifact, artifact_error = _load_exact_artifact_contract(serving_version)
    if artifact_error or serving_artifact is None:
        raise ValueError(artifact_error or f"NCAAF serving artifact unavailable for {serving_version}")
    # The artifact's gates block is the Main contract. Review 2026-11-11 #9: block_fcs,
    # max_spread_line and max_moneyline_dog_odds were declared there and read nowhere.
    artifact_gates = main_gates_from_artifact(serving_artifact)
    max_edge = artifact_gates.max_edge
    serving_artifact_hash = str(serving_artifact["artifact_hash"])
    # Main-only total gates live in config/model.yaml (models.NCAAF.main_total_gates) so the
    # thresholds are visible and removable; they were hardcoded here with no walk-forward
    # evidence (review #12). Absent block => no extra total gate.
    total_gates = model_config.get("main_total_gates") or {}
    # The slate is priced by the exact artifact whose hash every row will carry.
    forecast = build_cfb_slate(
        data_root=data_root,
        game_date=args_date,
        observed_at=utc_now(),
        model=cfb_model_for_artifact(serving_artifact),
    )
    exposure_source = flat_ledger or research_ledger or main_ledger
    if exposure_source is None:
        forecast["logged"] = 0
        return forecast

    min_edge = float(model_config.get("min_edge", artifact_gates.min_edge))
    configured_state = str(model_config.get("status", "research"))
    forecast["status"] = configured_state
    observed_now = utc_now()
    logged = gated = flat_logged = main_logged = 0
    research_duplicates = gated_duplicates = flat_duplicates = main_duplicates = 0
    errors: list[dict] = []
    main_rejections: list[dict] = []

    effective_now = observed_now
    for contract in forecast.get("priced_contracts", []):
        if not force and parse_utc(str(contract["event_start_utc"])) <= effective_now:
            forecast.setdefault("skipped", []).append(
                {"event_id": contract.get("event_id"), "reason": "event_started"}
            )
            continue
        ask = float(contract["executable_ask"])
        mtype = MarketType(str(contract["market_type"]))
        m_version = str(
            contract.get("model_version")
            or model_config.get("active_production_version", "cfb-structural-v5")
        )

        try:
            # A forced refresh cannot manufacture a pregame decision time.
            # validate() below rejects started events using the actual clock.
            contract_obs = str(contract.get("observed_at_utc") or effective_now.isoformat())
            from ..cfb_replay import build_snapshot as build_cfb_snapshot

            cfb_snapshot_json = (
                json.dumps(
                    build_cfb_snapshot(
                        contract,
                        model_hash=serving_artifact_hash,
                        observed_at_utc=contract_obs,
                    ),
                    sort_keys=True,
                    allow_nan=False,
                )
                if contract.get("inference_inputs") is not None
                else None
            )
            if cfb_snapshot_json is None and (
                contract.get("feature_capture") or contract.get("snapshot_mode") == "feature_capture"
            ):
                # v7.1 (feature_capture flag) and v5.1 (snapshot_mode) price without NB-engine replay inputs
                # (bug hunt 2026-11-22 item 6): record every model input as a feature-capture snapshot under
                # the contract's own artifact hash; never an exact replay.
                cfb_snapshot_json = contract_snapshot_json(
                    contract,
                    sport="NCAAF",
                    selection=str(contract["selection"]),
                    line=None if contract["line"] is None else float(contract["line"]),
                    probability=float(contract["model_probability"]),
                    observed_at_utc=contract_obs,
                    artifact_hash=str(contract.get("model_artifact_hash") or ""),
                )
                # contract_snapshot_json is best-effort (returns None on bad inputs). For a champion row the
                # feature capture is the only input record, so fail this contract closed, as an NB champion row
                # whose replay snapshot cannot be built does (review 2026-11-23).
                if cfb_snapshot_json is None and m_version in NCAAF_MAIN_VERSIONS:
                    raise ValueError(
                        f"NCAAF champion contract without a feature-capture snapshot ({m_version})"
                    )
            contract_sportsbook = str(contract.get("sportsbook") or "espn_consensus")
            contract_slug = str(contract.get("market_slug") or "")
            # A challenger contract (cfb-structural-v6.2) carries its own artifact hash; champion rows keep v5's.
            contract_artifact_hash = str(contract.get("model_artifact_hash") or serving_artifact_hash)
            contract_code_revision = str(contract.get("code_revision") or forecast["model_code_hash"])
            rationale_text = str(contract.get("rationale") or "")
            if contract_sportsbook == "polymarket_us" and contract_slug:
                rationale_text = f"{rationale_text} Executable ask {ask:.4f} ({contract_slug})."
            elif contract_sportsbook == "polymarket_us_indicative" and contract_slug:
                rationale_text = f"{rationale_text} Indicative ask {ask:.4f} ({contract_slug})."

            request = PickRequest(
                event_start_utc=str(contract["event_start_utc"]),
                event_id=str(contract["event_id"]),
                league=League.NCAAF,
                away_team=str(contract["away_team"]),
                home_team=str(contract["home_team"]),
                market_type=mtype,
                selection=str(contract["selection"]),
                line=None if contract["line"] is None else float(contract["line"]),
                sportsbook=contract_sportsbook,
                american_odds=probability_to_american(ask),
                model_probability=float(contract["model_probability"]),
                model_uncertainty=float(contract["model_uncertainty"]),
                model_version=m_version,
                rationale=rationale_text,
                risks="College football model; multi-market (moneyline, spread, total).",
                model_origin=ModelOrigin.STATISTICAL_MODEL,
                model_enabled=model_enabled(model_config),
                observed_at_utc=contract_obs,
                model_artifact_hash=contract_artifact_hash,
                # A v7.2 champion contract names its own schema and calibration (quick-261123-6q5); NB rows keep
                # the engine's.
                calibration_method=str(contract.get("calibration_method") or "cfb_key_number_engine"),
                calibration_version=m_version,
                calibration_artifact_hash=contract_artifact_hash,
                feature_schema_version=str(contract.get("feature_schema_version") or "cfb-v1"),
                code_revision=contract_code_revision,
                model_input_snapshot_json=cfb_snapshot_json,
                **(contract.get("market_lineage") or {}),
            )
            request.validate(now=effective_now)
            with _LEDGER_LOCK:
                eligibility = evaluate_gated_research_eligibility(
                    request,
                    exposure_source.exposure(request, now=effective_now),
                    unit_policy(config),
                    model_inputs_valid=True,
                    minimum_edge=min_edge,
                    minimum_confidence=0.0,
                    now=effective_now,
                    maximum_age_hours=float(config.get("project", {}).get("maximum_data_age_hours", 12)),
                    maximum_unreviewed_disagreement=float(
                        config.get("project", {}).get(
                            "maximum_unreviewed_market_disagreement",
                            0.10,
                        )
                    ),
                )
                contract_edge = float(contract.get("edge_vs_executable_ask", 0.0))
                genuinely_eligible = (
                    eligibility.decision == "CALL"
                    and eligibility.qualified
                    and min_edge <= contract_edge <= max_edge
                )
                if contract_edge > max_edge:
                    main_rejections.append(
                        {"event_id": contract["event_id"], "market": mtype.value, "reason": "excessive_edge"}
                    )
                feature_basis = contract.get("feature_basis") or {}

                def _reject(
                    reason: str, *, _event_id: str = str(contract["event_id"]), _market: str = mtype.value
                ) -> None:
                    nonlocal genuinely_eligible
                    genuinely_eligible = False
                    main_rejections.append({"event_id": _event_id, "market": _market, "reason": reason})

                if mtype == MarketType.TOTAL and contract.get("weather_inputs_verified") is not True:
                    _reject("pregame_weather_unverified")
                if artifact_gates.block_fcs and bool(feature_basis.get("is_fbs_vs_fcs", False)):
                    _reject("fcs_blocked")
                if (
                    mtype == MarketType.SPREAD
                    and contract.get("line") is not None
                    and abs(float(contract["line"])) > artifact_gates.max_spread_line
                ):
                    _reject("spread_line_above_max")
                if mtype == MarketType.MONEYLINE and ask < artifact_gates.min_moneyline_ask:
                    _reject("moneyline_ask_below_floor")
                if mtype == MarketType.TOTAL and total_gates:
                    max_probability = total_gates.get("max_model_probability")
                    if max_probability is not None and float(contract.get("model_probability", 0.0)) > float(
                        max_probability
                    ):
                        _reject("total_probability_above_config_max")
                    under_min_line = total_gates.get("under_min_line")
                    if (
                        under_min_line is not None
                        and str(contract.get("selection", "")).lower() == "under"
                        and contract.get("line") is not None
                        and float(contract["line"]) >= float(under_min_line)
                    ):
                        _reject("total_under_line_above_config_min")
                    min_gap = total_gates.get("min_projection_gap")
                    if (
                        min_gap is not None
                        and contract.get("line") is not None
                        and feature_basis.get("projected_total") is not None
                        and abs(float(feature_basis["projected_total"]) - float(contract["line"]))
                        < float(min_gap)
                    ):
                        _reject("total_projection_within_config_gap")
                # CFB spread (cfb-spread-v1) and total (cfb-total-v1) artifacts explicitly declare
                # "status": "FLAT_LEDGER_ONLY" and "qualified": false. Unified cfb-structural-v3
                # produces calibrated joint probabilities and is qualified across moneyline,
                # spread, and total for main_ledger.
                is_qualified_call = (
                    genuinely_eligible
                    and not eligibility.reason_code.startswith("PAPER_CALL_")
                    and m_version in NCAAF_MAIN_VERSIONS
                )
                if (
                    research_ledger is not None
                    and _append_secondary_ledger(
                        research_ledger, request, eligibility, effective_now, "ncaaf:research_ledger"
                    )
                    is not None
                ):
                    research_duplicates += 1
                if gated_ledger is not None and genuinely_eligible and is_qualified_call:
                    if (
                        _append_secondary_ledger(
                            gated_ledger, request, eligibility, effective_now, "ncaaf:gated_ledger"
                        )
                        is None
                    ):
                        gated += 1
                    else:
                        gated_duplicates += 1
                if flat_ledger is not None:
                    if (
                        _append_secondary_ledger(
                            flat_ledger, request, eligibility, effective_now, "ncaaf:flat_ledger"
                        )
                        is None
                    ):
                        flat_logged += 1
                    else:
                        flat_duplicates += 1
                if main_ledger is not None and is_qualified_call:
                    if (
                        _append_secondary_ledger(
                            main_ledger, request, eligibility, effective_now, "ncaaf:main_ledger"
                        )
                        is None
                    ):
                        main_logged += 1
                    else:
                        main_duplicates += 1
            logged += 1
        except DuplicatePickError:
            continue
        except (KeyError, ValueError) as error:
            errors.append(
                {
                    "event_id": contract.get("event_id"),
                    "reason": f"{type(error).__name__}: {error}",
                }
            )
            logger.warning("ncaaf forecast logging failed for event %s: %s", contract.get("event_id"), error)
            continue

    forecast["logged"] = logged
    forecast["gated_logged"] = gated
    forecast["flat_logged"] = flat_logged
    forecast["main_logged"] = main_logged
    forecast["duplicates"] = {
        "research_ledger": research_duplicates,
        "gated_ledger": gated_duplicates,
        "flat_ledger": flat_duplicates,
        "main_ledger": main_duplicates,
    }
    forecast["errors"] = errors
    forecast["main_rejections"] = main_rejections
    return forecast
