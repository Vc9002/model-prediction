"""Hockey, darts and generic research-sport forecast blocks.

Mechanically split out of forecast.py; every name here is re-exported from
model_prediction.cli.forecast so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..domain import League, MarketType, ModelOrigin, PickRequest, parse_utc
from ..features.base import FeatureStore
from ..late_bound import late_bound
from ..ledger import DuplicatePickError
from ..lifecycle import model_enabled
from .state import _LEDGER_LOCK

# Names the original module owns for patching: resolved there on every call (see late_bound).
_append_secondary_ledger = late_bound("model_prediction.cli.forecast", "_append_secondary_ledger")
_is_registered_serving_model = late_bound("model_prediction.cli.forecast", "_is_registered_serving_model")
_load_exact_artifact_contract = late_bound("model_prediction.cli.forecast", "_load_exact_artifact_contract")
contract_snapshot_json = late_bound("model_prediction.cli.forecast", "contract_snapshot_json")
ledger_path = late_bound("model_prediction.cli.forecast", "ledger_path")
utc_now = late_bound("model_prediction.cli.forecast", "utc_now")


def _forecast_hockey_sport(
    *,
    data_root,
    args_date: str,
    config: dict,
    research_ledger=None,
    gated_ledger=None,
    flat_ledger=None,
    main_ledger=None,
) -> dict:
    """Forecast and price hockey slates across all Polymarket leagues."""
    from ..data_sources.polymarket_us import probability_to_american
    from ..hockey_forward import build_hockey_slate
    from ..models.hockey import hockey_model

    model = hockey_model()
    if not _is_registered_serving_model(model.version, "HOCKEY", "moneyline"):
        raise ValueError(f"HOCKEY moneyline champion does not match executable model {model.version}")
    artifact, artifact_error = _load_exact_artifact_contract(model.version)
    if artifact_error or artifact is None:
        raise ValueError(artifact_error or f"HOCKEY serving artifact unavailable for {model.version}")
    max_edge = float(artifact["max_edge"])
    if not 0 < max_edge < 1:
        raise ValueError(f"HOCKEY serving artifact has invalid max_edge for {model.version}")
    model_config = config.get("models", {}).get("HOCKEY", {})
    leagues = tuple(model_config.get("leagues") or ())
    min_edge = float(model_config.get("min_edge", 0.02))
    model_enabled_val = model_enabled(model_config)

    forecast = build_hockey_slate(
        data_root=data_root,
        game_date=args_date,
        leagues=leagues,
        observed_at=utc_now(),
        model=model,
        min_team_games=int(model_config.get("min_team_games", 0)),
    )

    exposure_source = research_ledger or flat_ledger or main_ledger
    if exposure_source is None:
        forecast["logged"] = 0
        return forecast

    effective_now = utc_now()
    logged = 0
    flat_logged = 0
    main_logged = 0
    research_duplicates = 0
    flat_duplicates = 0
    main_duplicates = 0
    errors: list[dict[str, Any]] = []

    for contract in forecast.get("priced", []):
        try:
            if parse_utc(str(contract["event_start_utc"])) <= effective_now:
                forecast.setdefault("skipped", []).append(
                    {"event_id": contract.get("event_id"), "reason": "event_started"}
                )
                continue
            m_type = str(contract.get("market_type") or "moneyline")
            if not _is_registered_serving_model(model.version, "HOCKEY", m_type):
                forecast.setdefault("skipped", []).append(
                    {
                        "event_id": contract.get("event_id"),
                        "reason": "market_has_no_serving_champion",
                        "market": m_type,
                    }
                )
                continue
            market_type_enum = MarketType(m_type)
            sel_str = str(contract.get("selection") or "home").lower()
            line_val = None if contract.get("line") is None else float(contract["line"])
            prob_val = float(contract["model_probability"])
            ask_val = float(contract.get("executable_ask") or 0.5)
            contract_edge = float(contract.get("edge_vs_executable_ask") or (prob_val - ask_val))

            hockey_observed_at = str(contract.get("observed_at_utc") or effective_now.isoformat())
            hockey_model_version = str(contract.get("model_version") or "hockey-poisson-dc-v2")
            request = PickRequest(
                event_start_utc=str(contract["event_start_utc"]),
                event_id=str(contract["event_id"]),
                league=League.HOCKEY,
                away_team=str(contract["away_team"]),
                home_team=str(contract["home_team"]),
                market_type=market_type_enum,
                selection=sel_str,
                line=line_val,
                sportsbook="model_opinion_indicative_market",
                american_odds=probability_to_american(ask_val),
                model_probability=prob_val,
                model_uncertainty=float(contract.get("model_uncertainty") or 0.1),
                model_version=str(contract.get("model_version") or "hockey-poisson-dc-v2"),
                rationale=(
                    f"{contract.get('rationale', '')} Indicative market price {ask_val:.4f} "
                    f"({contract.get('market_slug', '')}); executable BBO unverified."
                ),
                risks=("Paper-mode hockey score model; bivariate Poisson with OT resolution."),
                model_origin=ModelOrigin.STATISTICAL_MODEL,
                model_enabled=model_enabled_val,
                observed_at_utc=hockey_observed_at,
                calibration_method="poisson_dixon_coles",
                calibration_version=hockey_model_version,
                model_input_snapshot_json=contract_snapshot_json(
                    {**contract, "market_type": m_type, "model_version": hockey_model_version},
                    sport="HOCKEY",
                    selection=sel_str,
                    line=line_val,
                    probability=prob_val,
                    observed_at_utc=hockey_observed_at,
                ),
            )

            from ..eligibility import EligibilityResult
            from ..entities import CanonicalTeam

            away_team_obj = CanonicalTeam(
                canonical_team_id=str(contract["away_team"]),
                league=League.HOCKEY,
                canonical_name=str(contract["away_team"]),
                abbreviation=str(contract["away_team"])[:3].upper(),
                active=True,
                valid_from=None,
                valid_to=None,
                aliases=(),
            )
            home_team_obj = CanonicalTeam(
                canonical_team_id=str(contract["home_team"]),
                league=League.HOCKEY,
                canonical_name=str(contract["home_team"]),
                abbreviation=str(contract["home_team"])[:3].upper(),
                active=True,
                valid_from=None,
                valid_to=None,
                aliases=(),
            )
            from ..models.hockey import HockeyModel

            edge_qualified = min_edge <= contract_edge <= max_edge
            dyn_units = (
                HockeyModel.compute_dynamic_units(contract_edge, min_edge=min_edge, max_edge=max_edge)
                if edge_qualified
                else 0.0
            )
            eligibility = EligibilityResult(
                qualified=False,
                decision="CALL" if edge_qualified else "NO_CALL",
                reason_code=(
                    "PAPER_CALL_MODEL_QUALIFIED"
                    if edge_qualified
                    else "NO_CALL_EXCESSIVE_EDGE"
                    if contract_edge > max_edge
                    else "NO_CALL_LOW_EDGE"
                ),
                units=dyn_units,
                confidence_score=round(prob_val * 100),
                edge=round(contract_edge, 6),
                adjusted_edge=round(contract_edge, 6),
                away_team=away_team_obj,
                home_team=home_team_obj,
            )

            with _LEDGER_LOCK:
                if flat_ledger is not None:
                    if (
                        _append_secondary_ledger(
                            flat_ledger, request, eligibility, effective_now, "hockey:flat_ledger"
                        )
                        is None
                    ):
                        flat_logged += 1
                    else:
                        flat_duplicates += 1
                if research_ledger is not None:
                    if (
                        _append_secondary_ledger(
                            research_ledger, request, eligibility, effective_now, "hockey:research_ledger"
                        )
                        is None
                    ):
                        logged += 1
                    else:
                        research_duplicates += 1
                # Spread/total are unverified (no settled-pick record): flat/research only.
                if (
                    main_ledger is not None
                    and m_type == "moneyline"
                    and edge_qualified
                    and eligibility.decision == "CALL"
                ):
                    if (
                        _append_secondary_ledger(
                            main_ledger, request, eligibility, effective_now, "hockey:main_ledger"
                        )
                        is None
                    ):
                        main_logged += 1
                    else:
                        main_duplicates += 1
        except DuplicatePickError:
            continue
        except Exception as error:  # noqa: BLE001
            errors.append({"event_id": contract.get("event_id"), "reason": str(error)})
            continue

    forecast["logged"] = logged or flat_logged
    forecast["flat_logged"] = flat_logged
    forecast["main_logged"] = main_logged
    forecast["duplicates"] = {
        "research_ledger": research_duplicates,
        "flat_ledger": flat_duplicates,
        "main_ledger": main_duplicates,
    }
    forecast["errors"] = errors
    return forecast


def _forecast_darts_sport(
    *,
    data_root,
    args_date: str,
    config: dict,
    research_ledger=None,
    gated_ledger=None,
    flat_ledger=None,
    main_ledger=None,
) -> dict:
    """Forecast and price darts slates across PDC and MODUS leagues."""
    from ..darts_forward import build_darts_slate
    from ..data_sources.polymarket_us import probability_to_american
    from ..models.darts import darts_model

    model = darts_model()
    if not _is_registered_serving_model(model.version, "DARTS", "moneyline"):
        raise ValueError(f"DARTS moneyline champion does not match executable model {model.version}")
    model_config = config.get("models", {}).get("DARTS", {})
    leagues = tuple(model_config.get("leagues") or ())
    min_edge = float(model_config.get("min_edge", 0.02))
    model_enabled_val = model_enabled(model_config)

    forecast = build_darts_slate(
        data_root=data_root,
        game_date=args_date,
        leagues=leagues,
        observed_at=utc_now(),
        model=model,
        min_team_matches=int(model_config.get("min_team_matches", 5)),
        longshot_ask_floor=model_config.get("longshot_ask_floor"),
        longshot_min_sample=int(model_config.get("longshot_min_sample", 5)),
        max_claimed_edge=model_config.get("max_claimed_edge"),
    )
    # Darts stays flat-ledger-only until the model is promoted: main_ledger_enabled opts in.
    baseline_only = not bool(model.match_counts)
    forecast["training_status"] = (
        "untrained_equal_rating_baseline" if baseline_only else "observed_match_history"
    )

    exposure_source = research_ledger or flat_ledger or main_ledger
    if exposure_source is None:
        forecast["logged"] = 0
        return forecast

    effective_now = utc_now()
    logged = 0
    flat_logged = 0
    main_logged = 0
    research_duplicates = 0
    flat_duplicates = 0
    main_duplicates = 0
    errors: list[dict[str, Any]] = []

    for contract in forecast.get("priced", []):
        try:
            if parse_utc(str(contract["event_start_utc"])) <= effective_now:
                forecast.setdefault("skipped", []).append(
                    {"event_id": contract.get("event_id"), "reason": "event_started"}
                )
                continue
            m_type = str(contract.get("market_type") or "moneyline")
            if not _is_registered_serving_model(model.version, "DARTS", m_type):
                forecast.setdefault("skipped", []).append(
                    {
                        "event_id": contract.get("event_id"),
                        "reason": "market_has_no_serving_champion",
                        "market": m_type,
                    }
                )
                continue
            market_type_enum = MarketType(m_type)
            sel_str = str(contract.get("selection") or "home").lower()
            line_val = None if contract.get("line") is None else float(contract["line"])
            prob_val = float(contract["model_probability"])
            ask_val = float(contract.get("executable_ask") or 0.5)
            contract_edge = float(contract.get("edge_vs_executable_ask") or (prob_val - ask_val))

            request = PickRequest(
                event_start_utc=str(contract["event_start_utc"]),
                event_id=str(contract["event_id"]),
                league=League.DARTS,
                away_team=str(contract["away_team"]),
                home_team=str(contract["home_team"]),
                market_type=market_type_enum,
                selection=sel_str,
                line=line_val,
                sportsbook="model_opinion_indicative_market",
                american_odds=probability_to_american(ask_val),
                model_probability=prob_val,
                model_uncertainty=float(contract.get("model_uncertainty") or 0.1),
                model_version=str(contract.get("model_version") or "darts-markov-v1"),
                rationale=(
                    f"{contract.get('rationale', '')} Indicative market price {ask_val:.4f} "
                    f"({contract.get('market_slug', '')}); executable BBO unverified."
                ),
                risks=("Paper-mode darts score model; exact Markov leg-progression distribution."),
                model_origin=ModelOrigin.STATISTICAL_MODEL,
                model_enabled=model_enabled_val,
                observed_at_utc=str(contract.get("observed_at_utc") or effective_now.isoformat()),
                calibration_method="markov_leg_progression",
                calibration_version=str(contract.get("model_version") or "darts-markov-v1"),
            )

            from ..eligibility import EligibilityResult
            from ..entities import CanonicalTeam

            away_team_obj = CanonicalTeam(
                canonical_team_id=str(contract["away_team"]),
                league=League.DARTS,
                canonical_name=str(contract["away_team"]),
                abbreviation=str(contract["away_team"])[:3].upper(),
                active=True,
                valid_from=None,
                valid_to=None,
                aliases=(),
            )
            home_team_obj = CanonicalTeam(
                canonical_team_id=str(contract["home_team"]),
                league=League.DARTS,
                canonical_name=str(contract["home_team"]),
                abbreviation=str(contract["home_team"])[:3].upper(),
                active=True,
                valid_from=None,
                valid_to=None,
                aliases=(),
            )
            from ..models.darts import DartsModel

            dyn_units = (
                DartsModel.compute_dynamic_units(contract_edge, min_edge=min_edge, max_edge=0.08)
                if not baseline_only and contract_edge >= min_edge
                else 0.0
            )
            eligibility = EligibilityResult(
                qualified=False,
                decision="CALL" if not baseline_only and contract_edge >= min_edge else "NO_CALL",
                reason_code=(
                    "NO_CALL_UNTRAINED_MODEL"
                    if baseline_only
                    else "PAPER_CALL_MODEL_QUALIFIED"
                    if contract_edge >= min_edge
                    else "NO_CALL_LOW_EDGE"
                ),
                units=dyn_units,
                confidence_score=round(prob_val * 100),
                edge=round(contract_edge, 6),
                adjusted_edge=round(contract_edge, 6),
                away_team=away_team_obj,
                home_team=home_team_obj,
            )

            with _LEDGER_LOCK:
                if flat_ledger is not None:
                    if (
                        _append_secondary_ledger(
                            flat_ledger, request, eligibility, effective_now, "darts:flat_ledger"
                        )
                        is None
                    ):
                        flat_logged += 1
                    else:
                        flat_duplicates += 1
                if research_ledger is not None:
                    if (
                        _append_secondary_ledger(
                            research_ledger, request, eligibility, effective_now, "darts:research_ledger"
                        )
                        is None
                    ):
                        logged += 1
                    else:
                        research_duplicates += 1
                if (
                    main_ledger is not None
                    and model_config.get("main_ledger_enabled", False)
                    and contract_edge >= min_edge
                    and eligibility.decision == "CALL"
                ):
                    if (
                        _append_secondary_ledger(
                            main_ledger, request, eligibility, effective_now, "darts:main_ledger"
                        )
                        is None
                    ):
                        main_logged += 1
                    else:
                        main_duplicates += 1
        except DuplicatePickError:
            continue
        except Exception as error:  # noqa: BLE001
            errors.append({"event_id": contract.get("event_id"), "reason": str(error)})
            continue

    forecast["logged"] = logged or flat_logged
    forecast["flat_logged"] = flat_logged
    forecast["main_logged"] = main_logged
    forecast["duplicates"] = {
        "research_ledger": research_duplicates,
        "flat_ledger": flat_duplicates,
        "main_ledger": main_duplicates,
    }
    forecast["errors"] = errors
    return forecast


def _forecast_research_sport(sport: str, args_date: str, config) -> dict:
    """Research-only preview for non-MLB sports from cached data. Never logs."""
    store = FeatureStore(Path(ledger_path(config)).parent)
    games = store.games_before(sport, args_date)
    if len(games) < 50:
        return {
            "sport": sport,
            "status": "insufficient_local_history",
            "cached_games_before_date": len(games),
            "note": (
                f"Run `model-prediction bootstrap --sport {sport} --from <season-start>` to build "
                "the local dataset. Research models never log qualified calls until they reach "
                "60% hit rate on 50+ locked-holdout calls with every called month positive."
            ),
        }
    from ..models.registry import get_model

    model = get_model(sport)
    return {
        "sport": sport,
        "status": "research_preview_available",
        "model_version": model.version,
        "cached_games_before_date": len(games),
        "note": (
            "Model is RESEARCH state: predictions available programmatically; no ledger writes "
            "until backtest validation and lifecycle promotion."
        ),
    }
