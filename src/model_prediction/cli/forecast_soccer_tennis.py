"""Soccer and tennis per-sport forecast blocks.

Mechanically split out of forecast.py; every name here is re-exported from
model_prediction.cli.forecast so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import json
import logging

from ..domain import League, MarketType, ModelOrigin, PickRequest
from ..late_bound import late_bound
from ..ledger import DuplicatePickError
from ..lifecycle import model_enabled
from .state import _LEDGER_LOCK

logger = logging.getLogger("model_prediction.cli")


# Names the original module owns for patching: resolved there on every call (see late_bound).
ESPNClient = late_bound("model_prediction.cli.forecast", "ESPNClient")
_append_secondary_ledger = late_bound("model_prediction.cli.forecast", "_append_secondary_ledger")
_downgrade_unserved = late_bound("model_prediction.cli.forecast", "_downgrade_unserved")
build_soccer_total_slate = late_bound("model_prediction.cli.forecast", "build_soccer_total_slate")
build_tennis_slate = late_bound("model_prediction.cli.forecast", "build_tennis_slate")
contract_snapshot_json = late_bound("model_prediction.cli.forecast", "contract_snapshot_json")
evaluate_gated_research_eligibility = late_bound(
    "model_prediction.cli.forecast", "evaluate_gated_research_eligibility"
)
unit_policy = late_bound("model_prediction.cli.forecast", "unit_policy")
utc_now = late_bound("model_prediction.cli.forecast", "utc_now")


def _forecast_soccer_sport(
    *,
    data_root,
    args_date: str,
    config: dict,
    research_ledger=None,
    gated_ledger=None,
    flat_ledger=None,
    main_ledger=None,
) -> dict:
    """Price the draw-aware soccer score model: full-game 2.5 totals, plus
    moneyline whenever Polymarket lists a matching two-sided win market.

    flat_ledger: every priced contract, no edge/confidence gate -- same
    "log everything" semantics flat mode uses for the learned sports.
    main_ledger: appended only when genuinely eligible (same
    evaluate_gated_research_eligibility check gated_ledger would use). As of
    the 2026-08-03 Main+Flat-only operator directive, no real caller passes
    gated_ledger/research_ledger for soccer anymore (RESEARCH_LEDGER_SPORTS
    no longer includes "soccer") -- those two parameters stay for tests /
    API symmetry with the other _forecast_*_sport functions but are
    production-dead here. Soccer's config was set to status: shadow_qualified
    via an explicit manual qualification_override (operator directive,
    2026-08-02) rather than a genuine walk-forward/locked-holdout pass --
    see config/model.yaml's SOCCER.qualification_override_reason for the
    honest disclosure. Real Main-ledger rows now get produced whenever a
    contract clears min_edge; _row_artifact_qualified (cli.py) still fails
    closed for real execution since no genuinely-qualified soccer artifact
    exists, so PolymarketExecutor.execute requires --manual-research-order
    for any actual order on these rows.
    """
    from ..data_sources.polymarket_us import probability_to_american

    model_config = config["models"].get("SOCCER", {})
    configured_markets = tuple(model_config.get("markets") or ())
    from ..models.soccer_v3 import soccer_model_for_version

    model_ver = str(
        model_config.get("active_production_version")
        or model_config.get("active_research_version")
        or "soccer-poisson-dc-v3"
    )
    active_model = soccer_model_for_version(model_ver)
    forecast = build_soccer_total_slate(
        data_root=data_root,
        game_date=args_date,
        client=ESPNClient(),
        leagues=tuple(model_config.get("leagues") or ()),
        observed_at=utc_now(),
        include_draw="draw" in configured_markets,
        include_double_chance="double_chance" in configured_markets,
        model=active_model,
        min_team_games=int(model_config.get("min_team_games", 5)),
    )
    # research_ledger is the usual exposure/eligibility context; a flat-only
    # call (research_ledger=None, flat_ledger set) still needs somewhere to
    # compute exposure against, so fall back to flat_ledger in that case.
    exposure_source = research_ledger or flat_ledger
    if exposure_source is None:
        forecast["logged"] = 0
        return forecast

    min_edge = float(model_config.get("min_edge", 0.05))
    # Real edge/confidence validation for soccer's primary market lives in
    # validation.qualify_soccer_total_model (chronological 60/20/20 split,
    # learned confidence threshold, locked-holdout units_at_minus_110 +
    # monthly-consistency check -- same rigor as every other model in this
    # project). Read from config, same mechanism as esports/KBO/NPB, so a
    # validated value can be set here without another code change; defaults
    # to 0.0 (no gate) until that value is set.
    research_confidence_gate = float(model_config.get("research_confidence_gate", 0.0))
    configured_markets = tuple(model_config.get("markets") or ())
    # Both teams must have real, observed history (not the neutral
    # attack=defense=1.0 cold-start default SoccerModel._strengths falls
    # back to for a team it's never seen) before a call counts as resting
    # on a genuine model opinion. Mirrors esports' gated_research_eligible
    # check; MINIMUM_TEAM_GAMES matches this project's existing "enough to
    # say something" convention (validation.MINIMUM_MONTHLY_CALLS = 10).
    MINIMUM_TEAM_GAMES = 10
    configured_state = str(model_config.get("status", "research"))
    # build_soccer_total_slate hardcodes "status": "research" in its return
    # dict (it has no config access) -- overwrite with the real configured
    # promotion tier so the dashboard/diagnostic output doesn't show a stale
    # "research" label when config actually has soccer at shadow_qualified.
    forecast["status"] = configured_state
    observed_now = utc_now()
    logged = 0
    gated = 0
    flat_logged = 0
    main_logged = 0
    # DD-2 (deep debug audit, 2026-08-04): these count duplicates the same
    # four ledger writes below silently dropped before this fix (each was a
    # bare suppress(DuplicatePickError), with no way to tell "this exact
    # market was already logged" apart from "the model produced nothing
    # here"). See _append_secondary_ledger's docstring for the full context.
    research_duplicates = 0
    gated_duplicates = 0
    flat_duplicates = 0
    main_duplicates = 0
    errors: list[dict] = []
    for contract in forecast.get("priced_contracts", []):
        ask = float(contract["executable_ask"])
        min_team_games = float((contract.get("feature_basis") or {}).get("min_team_games", 0.0))
        model_inputs_valid = min_team_games >= MINIMUM_TEAM_GAMES
        coded_snapshot_json = None
        if contract.get("inference_inputs") and contract["market_type"] == "moneyline":
            from ..coded_market_replay import build_snapshot as build_coded_snapshot

            try:
                coded_snapshot_json = json.dumps(
                    build_coded_snapshot(
                        contract,
                        str(forecast["model_code_hash"]),
                        contract["model_inputs_observed_at_utc"],
                    ),
                    sort_keys=True,
                    allow_nan=False,
                )
            except (KeyError, ValueError, TypeError) as exc:
                errors.append({"event_id": contract["event_id"], "error": str(exc)})
                continue
        if coded_snapshot_json is None:
            coded_snapshot_json = contract_snapshot_json(
                contract,
                sport="SOCCER",
                selection=str(contract["selection"]),
                line=None if contract["line"] is None else float(contract["line"]),
                probability=float(contract["model_probability"]),
                observed_at_utc=str(contract["observed_at_utc"]),
                artifact_hash=str(forecast["model_code_hash"]),
            )
        request = PickRequest(
            event_start_utc=str(contract["event_start_utc"]),
            event_id=str(contract["event_id"]),
            league=League.SOCCER,
            away_team=str(contract["away_team"]),
            home_team=str(contract["home_team"]),
            market_type=MarketType(str(contract["market_type"])),
            selection=str(contract["selection"]),
            line=None if contract["line"] is None else float(contract["line"]),
            sportsbook="polymarket_us",
            american_odds=probability_to_american(ask),
            model_probability=float(contract["model_probability"]),
            model_uncertainty=float(contract["model_uncertainty"]),
            model_version=str(contract["model_version"]),
            rationale=(f"{contract['rationale']} Executable ask {ask:.4f} ({contract['market_slug']})."),
            risks=("Research-only soccer score model; draw-aware, but not yet locked-holdout qualified."),
            model_origin=ModelOrigin.STATISTICAL_MODEL,
            model_enabled=model_enabled(model_config),
            observed_at_utc=str(contract["observed_at_utc"]),
            model_artifact_hash=str(forecast["model_code_hash"]),
            calibration_method="poisson_dixon_coles",
            calibration_version=str(contract["model_version"]),
            calibration_artifact_hash=str(forecast["model_code_hash"]),
            feature_schema_version=str(contract["model_version"]),
            code_revision=str(forecast["model_code_hash"]),
            model_input_snapshot_json=coded_snapshot_json,
        )
        try:
            request.validate(now=observed_now)
            # Exposure check and append happen inside one held lock -- see
            # the matching comment in _log_esports_forecast.
            with _LEDGER_LOCK:
                eligibility = evaluate_gated_research_eligibility(
                    request,
                    exposure_source.exposure(request, now=observed_now),
                    unit_policy(config),
                    model_inputs_valid=model_inputs_valid,
                    minimum_edge=min_edge,
                    minimum_confidence=research_confidence_gate,
                    now=observed_now,
                    maximum_age_hours=float(config["project"].get("maximum_data_age_hours", 12)),
                    maximum_unreviewed_disagreement=float(
                        config["project"].get(
                            "maximum_unreviewed_market_disagreement",
                            0.10,
                        )
                    ),
                )
                contract_mtype = str(contract.get("market_type", ""))
                market_allowed = True
                if configured_markets:
                    is_allowed_total = contract_mtype == "total" and any(
                        m in ("full_game_total_2_5", "total") for m in configured_markets
                    )
                    is_allowed_ml = contract_mtype == "moneyline" and (
                        ("moneyline" in configured_markets and contract.get("selection") in ("home", "away"))
                        or (
                            ("draw" in configured_markets or "moneyline" in configured_markets)
                            and contract.get("selection") == "draw"
                        )
                    )
                    is_allowed_btts = contract_mtype == "btts" and "btts" in configured_markets
                    market_allowed = is_allowed_total or is_allowed_ml or is_allowed_btts
                genuinely_eligible = eligibility.decision == "CALL" and market_allowed
                _ml_max_odds = model_config.get("max_moneyline_american_odds")
                if (
                    genuinely_eligible
                    and _ml_max_odds is not None
                    and contract_mtype == "moneyline"
                    and request.american_odds is not None
                    and request.american_odds > float(_ml_max_odds)
                ):
                    genuinely_eligible = False
                _max_edge = model_config.get("max_edge")
                contract_edge = float(
                    contract.get("edge_vs_executable_ask", float(contract["model_probability"]) - ask)
                )
                if genuinely_eligible and contract_edge < min_edge:
                    genuinely_eligible = False
                if genuinely_eligible and _max_edge is not None and contract_edge > float(_max_edge):
                    genuinely_eligible = False
                if (
                    research_ledger is not None
                    and _append_secondary_ledger(
                        research_ledger, request, eligibility, observed_now, "soccer:research_ledger"
                    )
                    is not None
                ):
                    research_duplicates += 1
                if gated_ledger is not None and genuinely_eligible:
                    if (
                        _append_secondary_ledger(
                            gated_ledger, request, eligibility, observed_now, "soccer:gated_ledger"
                        )
                        is None
                    ):
                        gated += 1
                    else:
                        gated_duplicates += 1
                if flat_ledger is not None:
                    # Flat: log every priced contract regardless of
                    # eligibility, same "show everything" semantics flat
                    # mode uses for every other sport.
                    if (
                        _append_secondary_ledger(
                            flat_ledger, request, eligibility, observed_now, "soccer:flat_ledger"
                        )
                        is None
                    ):
                        flat_logged += 1
                    else:
                        flat_duplicates += 1
                if main_ledger is not None and genuinely_eligible:
                    # Mirrors gated_ledger exactly -- same eligibility
                    # result, same "only when genuinely eligible" gate. See
                    # this function's docstring: inert until soccer is
                    # promoted past status: research in config/model.yaml.
                    if (
                        _append_secondary_ledger(
                            main_ledger, request, eligibility, observed_now, "soccer:main_ledger"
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
            # Record the failure instead of silently discarding it -- see
            # the matching comment in _log_esports_forecast.
            errors.append(
                {
                    "event_id": contract.get("event_id"),
                    "reason": f"{type(error).__name__}: {error}",
                }
            )
            logger.warning(
                "soccer forecast logging failed for event %s: %s",
                contract.get("event_id"),
                error,
            )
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
    return forecast


def _forecast_tennis_sport(
    *,
    data_root,
    args_date: str,
    config: dict,
    research_ledger=None,
    gated_ledger=None,
    flat_ledger=None,
    main_ledger=None,
) -> dict:
    """Price the surface-blended Elo model against WTA and ATP moneyline
    markets -- see tennis_forward.py for why ITF can never be matched here.

    main_ledger: appended only when genuinely eligible, same as
    _forecast_soccer_sport -- and like soccer, no real caller passes
    gated_ledger/research_ledger here either (Main+Flat-only directive,
    2026-08-03); those params are test-only at this point. TENNIS's config
    was set to status: shadow_qualified via an explicit manual qualification_override
    (operator directive, 2026-08-03) rather than a genuine walk-forward/
    locked-holdout pass -- see config/model.yaml's TENNIS.
    qualification_override_reason. Real Main-ledger rows now get produced
    whenever a contract clears min_edge; _row_artifact_qualified (cli.py)
    still fails closed for real execution since no genuinely-qualified
    tennis artifact exists, so PolymarketExecutor.execute requires
    --manual-research-order for any actual order on these rows.
    """
    from ..data_sources.polymarket_us import probability_to_american

    model_config = config["models"].get("TENNIS", {})
    forecast = build_tennis_slate(
        data_root=data_root,
        game_date=args_date,
        client=ESPNClient(),
        observed_at=utc_now(),
    )
    exposure_source = research_ledger or flat_ledger
    if exposure_source is None:
        forecast["logged"] = 0
        return forecast

    min_edge = float(model_config.get("min_edge", 0.02))
    configured_markets = tuple(model_config.get("markets") or ("moneyline",))
    # Real edge/confidence validation lives in validation.qualify_tennis_elo_model
    # (chronological 60/20/20 split, learned confidence threshold, locked-
    # holdout units_at_minus_110 + monthly-consistency check -- same rigor
    # as every other model in this project). Read from config, same
    # mechanism as esports/KBO/NPB/soccer, so a validated value can be set
    # here without another code change; defaults to 0.0 (no gate) until set.
    research_confidence_gate = float(model_config.get("research_confidence_gate", 0.0))
    # Both players must have real, observed match history beyond the bare
    # minimum TennisModel.predict_games already hard-requires (it skips a
    # match entirely if either player has zero history at all -- see that
    # function's own comment -- but one win/loss is still a thin, noisy
    # rating). MINIMUM_PLAYER_MATCHES matches this project's existing
    # "enough to say something" convention (validation.MINIMUM_MONTHLY_CALLS
    # = 10), same reasoning as soccer's MINIMUM_TEAM_GAMES.
    MINIMUM_PLAYER_MATCHES = 10
    observed_now = utc_now()
    logged = 0
    gated = 0
    flat_logged = 0
    main_logged = 0
    # DD-2 (deep debug audit, 2026-08-04): see _append_secondary_ledger's
    # docstring -- these count duplicates the four ledger writes below used
    # to silently drop.
    research_duplicates = 0
    gated_duplicates = 0
    flat_duplicates = 0
    main_duplicates = 0
    errors: list[dict] = []
    for contract in forecast.get("priced_contracts", []):
        ask = float(contract["executable_ask"])
        min_player_matches = float((contract.get("feature_basis") or {}).get("min_player_matches", 0.0))
        model_inputs_valid = min_player_matches >= MINIMUM_PLAYER_MATCHES
        coded_snapshot_json = None
        if contract.get("inference_inputs") and contract["market_type"] == "moneyline":
            from ..coded_market_replay import build_snapshot as build_coded_snapshot

            try:
                coded_snapshot_json = json.dumps(
                    build_coded_snapshot(
                        contract,
                        str(forecast["model_code_hash"]),
                        contract["model_inputs_observed_at_utc"],
                    ),
                    sort_keys=True,
                    allow_nan=False,
                )
            except (KeyError, ValueError, TypeError) as exc:
                errors.append({"event_id": contract["event_id"], "error": str(exc)})
                continue
        if coded_snapshot_json is None:
            coded_snapshot_json = contract_snapshot_json(
                contract,
                sport="TENNIS",
                selection=str(contract["selection"]),
                line=None if contract["line"] is None else float(contract["line"]),
                probability=float(contract["model_probability"]),
                observed_at_utc=str(contract["observed_at_utc"]),
                artifact_hash=str(forecast["model_code_hash"]),
            )
        request = PickRequest(
            event_start_utc=str(contract["event_start_utc"]),
            event_id=str(contract["event_id"]),
            league=League.TENNIS,
            away_team=str(contract["away_team"]),
            home_team=str(contract["home_team"]),
            market_type=MarketType(str(contract["market_type"])),
            selection=str(contract["selection"]),
            line=None if contract["line"] is None else float(contract["line"]),
            sportsbook="polymarket_us",
            american_odds=probability_to_american(ask),
            model_probability=float(contract["model_probability"]),
            model_uncertainty=float(contract["model_uncertainty"]),
            model_version=str(contract["model_version"]),
            rationale=(f"{contract['rationale']} Executable ask {ask:.4f} ({contract['market_slug']})."),
            risks=(
                "Surface-blended Elo model; singles only, WTA+ATP market "
                "coverage, not yet locked-holdout qualified -- promoted by "
                "explicit operator directive, not genuine walk-forward validation."
            ),
            model_origin=ModelOrigin.STATISTICAL_MODEL,
            model_enabled=model_enabled(model_config),
            observed_at_utc=str(contract["observed_at_utc"]),
            model_artifact_hash=str(forecast["model_code_hash"]),
            calibration_method=(
                "learned_v3"
                if contract["model_version"] == "tennis-learned-v3"
                else (
                    "markov_hierarchical"
                    if contract["model_version"]
                    in (
                        "tennis-markov-hierarchical-v2",
                        "tennis-games-markov-v1",
                        "tennis-games-markov-v2",
                        "tennis-games-markov-v3",
                        "tennis-games-markov-v4",
                    )
                    else "surface_blended_elo"
                )
            ),
            calibration_version=str(contract["model_version"]),
            calibration_artifact_hash=str(forecast["model_code_hash"]),
            feature_schema_version=str(contract.get("feature_schema_version") or contract["model_version"]),
            code_revision=str(forecast["model_code_hash"]),
            model_input_snapshot_json=coded_snapshot_json,
            market_quote_observed_at_utc=contract.get("market_quote_observed_at_utc"),
            market_quote_timestamp_valid=contract.get("market_quote_timestamp_valid"),
            market_quote_source=contract.get("market_quote_source"),
            market_quote_provenance=contract.get("market_quote_provenance"),
            market_quote_reconstructed=contract.get("market_quote_reconstructed"),
            market_snapshot_hash=contract.get("market_snapshot_hash"),
            market_snapshot_archive_path=contract.get("market_snapshot_archive_path"),
            market_snapshot_record_id=contract.get("market_snapshot_record_id"),
        )
        try:
            request.validate(now=observed_now)
            # Exposure check and append happen inside one held lock -- see
            # the matching comment in _log_esports_forecast.
            with _LEDGER_LOCK:
                eligibility = evaluate_gated_research_eligibility(
                    request,
                    exposure_source.exposure(request, now=observed_now),
                    unit_policy(config),
                    model_inputs_valid=model_inputs_valid,
                    minimum_edge=min_edge,
                    minimum_confidence=research_confidence_gate,
                    now=observed_now,
                    maximum_age_hours=float(config["project"].get("maximum_data_age_hours", 12)),
                    maximum_unreviewed_disagreement=float(
                        config["project"].get(
                            "maximum_unreviewed_market_disagreement",
                            0.10,
                        )
                    ),
                )
                if not all(
                    (
                        request.market_snapshot_hash,
                        request.market_snapshot_archive_path,
                        request.market_snapshot_record_id,
                    )
                ):
                    eligibility = _downgrade_unserved(
                        eligibility,
                        reason_code="PAPER_CALL_MARKET_UNAVAILABLE",
                    )
                contract_edge = float(contract.get("edge_vs_executable_ask", 0.0))
                mtype_str = str(contract.get("market_type", "moneyline"))
                market_allowed = mtype_str in configured_markets
                genuinely_eligible = (
                    eligibility.decision == "CALL"
                    and not eligibility.reason_code.startswith("PAPER_CALL_")
                    and market_allowed
                    and (min_edge <= contract_edge <= 0.08)
                    and float(contract.get("model_probability", 0.0)) >= 0.25
                )
                if (
                    research_ledger is not None
                    and _append_secondary_ledger(
                        research_ledger, request, eligibility, observed_now, "tennis:research_ledger"
                    )
                    is not None
                ):
                    research_duplicates += 1
                if gated_ledger is not None and genuinely_eligible:
                    if (
                        _append_secondary_ledger(
                            gated_ledger, request, eligibility, observed_now, "tennis:gated_ledger"
                        )
                        is None
                    ):
                        gated += 1
                    else:
                        gated_duplicates += 1
                if flat_ledger is not None:
                    # Flat: call every priced contract on the slate for 100% full coverage (flat 1.0U, real qualified call)
                    if (
                        _append_secondary_ledger(
                            flat_ledger, request, eligibility, observed_now, "tennis:flat_ledger"
                        )
                        is None
                    ):
                        flat_logged += 1
                    else:
                        flat_duplicates += 1
                if main_ledger is not None and genuinely_eligible:
                    if (
                        _append_secondary_ledger(
                            main_ledger, request, eligibility, observed_now, "tennis:main_ledger"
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
            # Record the failure instead of silently discarding it -- see
            # the matching comment in _log_esports_forecast.
            errors.append(
                {
                    "event_id": contract.get("event_id"),
                    "reason": f"{type(error).__name__}: {error}",
                }
            )
            logger.warning(
                "tennis forecast logging failed for event %s: %s",
                contract.get("event_id"),
                error,
            )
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
    return forecast
