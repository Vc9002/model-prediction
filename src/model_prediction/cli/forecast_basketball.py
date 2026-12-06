"""NBA total pick logging plus the WNBA total/sport wrappers (the NBA spread logger stays in forecast.py: a test guards its call site there).

Mechanically split out of forecast.py; every name here is re-exported from
model_prediction.cli.forecast so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..domain import League, MarketType, ModelOrigin, PickRequest, parse_utc
from ..entities import EntityResolutionError
from ..features.base import FeatureStore
from ..late_bound import late_bound
from ..ledger import DuplicatePickError
from .forecast_market_select import _select_wnba_total_market
from .forecast_nba_helpers import _snapshot_season_games_min
from .state import _LEDGER_LOCK

# Names the original module owns for patching: resolved there on every call (see late_bound).
ESPNClient = late_bound("model_prediction.cli.forecast", "ESPNClient")
_append_secondary_ledger = late_bound("model_prediction.cli.forecast", "_append_secondary_ledger")
_downgrade_unserved = late_bound("model_prediction.cli.forecast", "_downgrade_unserved")
_is_registered_serving_model = late_bound("model_prediction.cli.forecast", "_is_registered_serving_model")
_load_exact_artifact_contract = late_bound("model_prediction.cli.forecast", "_load_exact_artifact_contract")
_quotes_known_at = late_bound("model_prediction.cli.forecast", "_quotes_known_at")
_read_polymarket_snapshot_rows = late_bound("model_prediction.cli.forecast", "_read_polymarket_snapshot_rows")
evaluate_eligibility = late_bound("model_prediction.cli.forecast", "evaluate_eligibility")
unit_policy = late_bound("model_prediction.cli.forecast", "unit_policy")
utc_now = late_bound("model_prediction.cli.forecast", "utc_now")


def _forecast_wnba_total_slate(data_root, args_date: str, client) -> dict:
    """Price WNBA totals with BasketballModel's normal-CDF score approach
    (wnba-total-margin-v1), matched against the main (most-balanced)
    Polymarket alternate line per game.
    """
    from ..learned_forward import _team_matches, _teams
    from ..models.basketball import BasketballModel, UpcomingGame

    observed_at = utc_now()
    model_version = "wnba-total-margin-v2"
    artifact, artifact_error = _load_exact_artifact_contract(model_version)
    if artifact is None:
        return {
            "status": "blocked",
            "reason": artifact_error,
            "sport": "wnba_total",
            "model_version": model_version,
            "game_date": args_date,
            "scheduled_games": 0,
            "market_candidates": 0,
            "priced_contracts": [],
            "unmatched": [],
            "observed_at_utc": observed_at.isoformat(),
        }
    model_artifact_hash = str(artifact["artifact_hash"])
    model_qualified = artifact.get("qualification", {}).get("qualified") is True

    model = BasketballModel(
        sport="wnba",
        version=model_version,
        margin_sd=float(artifact.get("margin_sd", 13.37)),
        total_sd=float(artifact.get("total_sd", 16.0)),
        league="WNBA",
        trend_total_weight=float(artifact.get("trend_total_weight", 0.60)),
        team_total_weight=float(artifact.get("team_total_weight", 0.40)),
    )
    store = FeatureStore(data_root)
    history = store.games_before("wnba", args_date)

    scoreboard = client.scoreboard("WNBA", args_date)
    events = scoreboard.get("events", [])

    snapshot_path = Path(data_root) / "odds" / "wnba" / args_date / "polymarket_snapshots.jsonl"
    snapshot_rows = _read_polymarket_snapshot_rows(snapshot_path)
    # Latest-per-slug selection would otherwise let a capture appended after observed_at win.
    snapshot_rows = _quotes_known_at(snapshot_rows, observed_at)
    total_rows = [
        row
        for row in snapshot_rows
        if row.get("market_type") in ("total", "over_under")
        or "total" in str(row.get("market_slug", "")).lower()
        or "over" in str(row.get("market_slug", "")).lower()
    ]

    prior_file = Path(data_root) / "player_priors" / "wnba" / f"{args_date}.json"
    if not prior_file.exists():
        try:
            from ..wnba_availability_evaluation import build_and_save_priors

            build_and_save_priors(
                store=store,
                client=client,
                game_date=args_date,
                data_root=data_root,
                observed_at=observed_at,
            )
        except (ValueError, KeyError, TypeError, OSError, AttributeError):
            pass

    upcoming: list[UpcomingGame] = []
    market_by_event_id: dict[str, dict] = {}
    unmatched: list[dict[str, str]] = []
    for event in events:
        try:
            event_id = str(event["id"])
            start = parse_utc(str(event["date"]))
            if start <= observed_at:
                continue
            away_team, home_team = _teams(event)
        except (KeyError, TypeError, ValueError):
            continue

        candidates = [
            row
            for row in total_rows
            if (
                _team_matches(away_team, str(row.get("team") or ""))
                or _team_matches(home_team, str(row.get("team") or ""))
                or (
                    any(
                        w in str(row.get("event_title") or "").casefold()
                        or w in str(row.get("event_slug") or "").casefold()
                        or w in str(row.get("market_slug") or "").casefold()
                        for w in [w for w in away_team.casefold().split() if len(w) > 2]
                    )
                    and any(
                        w in str(row.get("event_title") or "").casefold()
                        or w in str(row.get("event_slug") or "").casefold()
                        or w in str(row.get("market_slug") or "").casefold()
                        for w in [w for w in home_team.casefold().split() if len(w) > 2]
                    )
                )
            )
            and str(row.get("event_start_utc") or "")[:16] == str(event["date"])[:16]
        ]
        market = _select_wnba_total_market(candidates)
        if market is None:
            unmatched.append({"event_id": event_id, "reason": "no matched total market"})
            continue
        try:
            t_line = float(market["line"])
        except (KeyError, TypeError, ValueError):
            continue

        avail_total_loss = 0.0
        try:
            from ..features.player_availability import matchup_player_availability

            avail = matchup_player_availability(
                data_root=data_root,
                home_team=home_team,
                away_team=away_team,
                game_date=args_date,
                observed_at=observed_at,
                event_start=start,
                event_id=event_id,
            )
            home_loss = float(avail.get("home_expected_loss_points", 0.0))
            away_loss = float(avail.get("away_expected_loss_points", 0.0))
            avail_total_loss = home_loss + away_loss
        except (ValueError, KeyError, TypeError, OSError, AttributeError):
            pass

        upcoming.append(
            UpcomingGame(
                event_id=event_id,
                event_start_utc=str(event["date"]),
                away_team=away_team,
                home_team=home_team,
                total_line=t_line,
                availability_total_loss=avail_total_loss,
            )
        )
        market_by_event_id[event_id] = market

    predictions = [p for p in model.predict_games(history, upcoming) if p.market_type == "total"]

    priced_contracts = []
    for prediction in predictions:
        market = market_by_event_id[prediction.event_id]
        market_lineage = market.get("_lineage")
        over_prob = prediction.probability("over")
        if over_prob >= 0.5:
            selection, model_probability = "over", over_prob
            ask = market["long"]["ask"]
            line = float(market["line"])
        else:
            selection, model_probability = "under", 1 - over_prob
            ask = market["short"]["ask"]
            line = float(market["line"])
        if ask is None or not 0 < float(ask) < 1:
            continue
        from ..scalar_artifact_replay import build_snapshot as build_scalar_snapshot

        model_snapshot = (
            build_scalar_snapshot(
                artifact,
                prediction.feature_basis,
                prediction.inference_inputs,
                event_id=prediction.event_id,
                event_start_utc=prediction.event_start_utc,
                observed_at_utc=observed_at.isoformat(),
            )
            if prediction.inference_inputs is not None
            else None
        )
        priced_contracts.append(
            {
                "event_id": prediction.event_id,
                "event_start_utc": prediction.event_start_utc,
                "away_team": prediction.away_team,
                "home_team": prediction.home_team,
                "market_type": "total",
                "selection": selection,
                "line": line,
                "executable_ask": float(ask),
                "model_probability": round(model_probability, 6),
                "model_uncertainty": prediction.uncertainty,
                "model_version": model_version,
                "model_artifact_hash": model_artifact_hash,
                "model_qualified": model_qualified,
                "rationale": prediction.rationale,
                "market_slug": market.get("market_slug"),
                "observed_at_utc": (
                    market_lineage["market_quote_observed_at_utc"]
                    if market_lineage is not None
                    else observed_at.isoformat()
                ),
                "market_lineage": market_lineage,
                "model_input_snapshot": model_snapshot,
            }
        )

    return {
        "sport": "wnba_total",
        "model_name": "WNBA Total (trend normal CDF)",
        "model_version": model_version,
        "model_qualified": model_qualified,
        "game_date": args_date,
        "scheduled_games": len(events),
        "market_candidates": len(priced_contracts),
        "priced_contracts": priced_contracts,
        "unmatched": unmatched,
        "observed_at_utc": observed_at.isoformat(),
    }


def _forecast_wnba_total_sport(
    *,
    data_root,
    args_date: str,
    config: dict,
    registry,
    bans,
    main_ledger=None,
    flat_ledger=None,
) -> dict:
    """Log WNBA total picks to Main (CALL only) + Flat (every candidate)."""
    forecast = _forecast_wnba_total_slate(data_root, args_date, ESPNClient())
    return _log_basketball_total_picks(
        league=League.WNBA,
        forecast=forecast,
        tag="wnba_total",
        risks="Research-baseline total model; not yet locked-holdout qualified.",
        nba_rules=False,
        min_edge=0.0,
        max_disagreement=1.0,
        feature_schema_version="wnba-total-margin-v2",
        config=config,
        registry=registry,
        bans=bans,
        main_ledger=main_ledger,
        flat_ledger=flat_ledger,
    )


def _log_basketball_total_picks(
    *,
    league: League,
    forecast: dict,
    tag: str,
    risks: str,
    nba_rules: bool,
    min_edge: float,
    max_disagreement: float,
    feature_schema_version: str | None,
    config: dict,
    registry,
    bans,
    main_ledger=None,
    flat_ledger=None,
) -> dict:
    """Shared Main (CALL only) + Flat (every candidate) logging for NBA/WNBA total slates.

    ``nba_rules`` carries the NBA-only behaviour: SHADOW_QUALIFIED model state for qualified
    contracts, the Main edge band (incl. the thin-sample over bump), and disagreement rejections.
    WNBA stays RESEARCH-state and Main takes every CALL.
    """
    from ..data_sources.polymarket_us import probability_to_american

    exposure_source = flat_ledger or main_ledger
    if exposure_source is None:
        forecast["logged"] = 0
        return forecast

    observed_now = utc_now()
    logged: list[dict] = []
    duplicates: list[str] = []
    main_duplicates: list[str] = []
    skipped: list[dict] = []
    main_rejections: list[dict] = []
    for contract in forecast["priced_contracts"]:
        ask = contract["executable_ask"]
        request = PickRequest(
            event_start_utc=contract["event_start_utc"],
            event_id=contract["event_id"],
            league=league,
            away_team=contract["away_team"],
            home_team=contract["home_team"],
            market_type=MarketType.TOTAL,
            selection=contract["selection"],
            line=contract["line"],
            sportsbook="polymarket_us",
            american_odds=probability_to_american(ask),
            model_probability=contract["model_probability"],
            model_uncertainty=contract["model_uncertainty"],
            model_version=contract["model_version"],
            rationale=(f"{contract['rationale']} Executable ask {ask:.4f} ({contract['market_slug']})."),
            risks=risks,
            model_origin=ModelOrigin.STATISTICAL_MODEL,
            model_enabled=True,
            observed_at_utc=contract["observed_at_utc"],
            model_artifact_hash=contract["model_artifact_hash"],
            calibration_method=contract.get("calibration_method", "total_normal"),
            calibration_version=contract.get("calibration_version", contract["model_version"]),
            calibration_artifact_hash=contract.get(
                "calibration_artifact_hash", contract["model_artifact_hash"]
            ),
            feature_schema_version=feature_schema_version or contract["model_version"],
            code_revision=contract["model_artifact_hash"],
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
                    or contract.get("market_lineage") is None
                    or not _is_registered_serving_model(
                        request.model_version,
                        request.league.value,
                        request.market_type.value,
                    )
                ):
                    eligibility = _downgrade_unserved(eligibility)
                edge = float(contract["model_probability"]) - float(ask)
                effective_min_total_edge = min_edge
                if (
                    contract.get("selection") == "over"
                    and _snapshot_season_games_min(contract.get("model_input_snapshot")) < 15
                ):
                    effective_min_total_edge = max(effective_min_total_edge, 0.09)

                main_eligible = eligibility.decision == "CALL" and (
                    not nba_rules
                    or (eligibility.qualified and effective_min_total_edge <= edge <= max_disagreement)
                )
                if nba_rules and edge > max_disagreement:
                    main_rejections.append(
                        {"event_id": contract["event_id"], "reason": "market_disagreement_exceeds_limit"}
                    )
                if (
                    flat_ledger is not None
                    and _append_secondary_ledger(
                        flat_ledger, request, eligibility, observed_now, f"{tag}:flat_ledger"
                    )
                    is not None
                ):
                    duplicates.append(contract["event_id"])
                if (
                    main_ledger is not None
                    and main_eligible
                    and _append_secondary_ledger(
                        main_ledger, request, eligibility, observed_now, f"{tag}:main_ledger"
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
    if nba_rules:
        forecast["main_rejections"] = main_rejections
    forecast["duplicate_pick_ids"] = duplicates
    forecast["main_ledger_duplicate_event_ids"] = main_duplicates
    forecast["skipped"] = forecast.get("unmatched", []) + skipped
    return forecast
