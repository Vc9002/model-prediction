"""Esports forecast logging and the international-baseball sport block.

Mechanically split out of forecast.py; every name here is re-exported from
model_prediction.cli.forecast so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ..domain import League, MarketType, ModelOrigin, PickRequest
from ..late_bound import late_bound
from ..ledger import DuplicatePickError
from ..lifecycle import model_enabled
from .state import _LEDGER_LOCK

logger = logging.getLogger("model_prediction.cli")


# Names the original module owns for patching: resolved there on every call (see late_bound).
_append_secondary_ledger = late_bound("model_prediction.cli.forecast", "_append_secondary_ledger")
contract_snapshot_json = late_bound("model_prediction.cli.forecast", "contract_snapshot_json")
evaluate_gated_research_eligibility = late_bound(
    "model_prediction.cli.forecast", "evaluate_gated_research_eligibility"
)
unit_policy = late_bound("model_prediction.cli.forecast", "unit_policy")
utc_now = late_bound("model_prediction.cli.forecast", "utc_now")


def _log_esports_forecast(
    forecast: dict,
    config: dict,
    ledger: Any,
    flat_mode: bool = False,
    gated_ledger=None,
    flat_ledger=None,
) -> int:
    """Log esports contracts through the real eligibility gates.

    Esports promotion to shadow_qualified units is a DELIBERATE config
    decision (models.<TITLE>.status). This path enforces the same gates as
    every other sport — staleness, model/market disagreement, exposure caps,
    and unit-engine sizing — via ``evaluate_esports_eligibility``. Entities
    are name-based because esports teams are not in the canonical registry
    -- unlike MLB/WNBA/NBA/NFL, there is no team-ban check here at all (see
    ``evaluate_esports_eligibility``'s own docstring for why). Returns the
    count of logged rows.
    """
    from ..data_sources.polymarket_us import probability_to_american

    logged = 0
    errors: list[dict] = []
    # DD-2 (deep debug audit, 2026-08-04): see _append_secondary_ledger's
    # docstring -- these count duplicates the primary/flat/gated writes
    # below used to silently drop with no trace at all.
    primary_duplicates = 0
    flat_duplicates = 0
    gated_duplicates = 0
    if flat_mode and flat_ledger is None:
        # Research-only sports only write to Flat when a flat_ledger is
        # explicitly provided (Daily dispatches one). Direct
        # `flat-forecast --sport <esport>` calls without --all routing
        # still skip Flat for esports/KBO/NPB.
        return 0
    model_config = config["models"].get(forecast["title"].upper(), {})
    min_edge = float(model_config.get("min_edge", 0.02))
    title = forecast["title"].upper()
    league = League(title)
    observed_now = utc_now()

    for contract in forecast.get("priced_contracts", []):
        # Only log the model's pick: the side with higher model probability.
        # Consistent with every other sport (e.g. learned_forward.py's MLB
        # moneyline: `selection = "home" if home_probability >= 0.5 else
        # "away"`) -- the model's job is to call the winner; the min_edge
        # gate downstream decides whether that call is also good enough
        # value to become a real pick vs. a zero-unit research observation.
        sides = contract.get("sides", [])
        if len(sides) != 2:
            continue
        best_side = max(sides, key=lambda s: float(s["model_probability"]))
        model_prob = float(best_side["model_probability"])
        # esports.py builds the two sides as complementary (p, 1-p), so the
        # max of the two must be >= 0.5. If it isn't, something upstream
        # produced a NaN or otherwise corrupted probability — fail closed
        # rather than log a "pick" the model doesn't actually favor.
        if model_prob < 0.5:
            continue
        ask = float(best_side["executable_ask"])

        # Research preserves every safely priced candidate, including a
        # synthetic-1500-prior candidate for an unvalidated/new team --
        # evaluate_gated_research_eligibility downgrades those to a
        # unqualified NO_CALL row below rather than dropping them.
        # Gated research is the curated subset: positive executable edge, a
        # real model opinion, and both teams resolved to ratings learned by
        # this exact artifact. Exposure and model/market disagreement
        # deliberately remain relaxed for shadow research; provenance and
        # input validity do not.
        research_confidence_gate = float(model_config.get("research_confidence_gate", 0.05))
        model_inputs_valid = bool(contract.get("gated_research_eligible", False))

        from ..research_io import identity_key as _identity_key

        selected_team = str(best_side["team"])
        # Polymarket side ordering is arbitrary for venue-neutral esports;
        # teams[0]/teams[1] map to ledger home/away consistently with
        # settlement, which reconstructs the selected team the same way.
        teams = list(contract["teams"])
        home_team = teams[0]
        away_team = teams[1]
        m_type_str = str(contract.get("market_type") or "moneyline")
        m_type = MarketType(m_type_str)

        # Persist the selected contract exactly; never fabricate a default line
        # or recover identity from an ambiguous team-name substring.
        try:
            if m_type_str == "total":
                label = selected_team.strip().lower()
                if label not in {"over", "under"}:
                    raise ValueError("unresolved total selection")
                selection = label
                m_line = float(contract["line"])
                if m_line not in {2.5, 3.5, 4.5}:
                    raise ValueError("unsupported exact total line")
            elif m_type_str == "spread":
                import re

                spread_match = re.fullmatch(r"(.+?)\s+([+-](?:1\.5|2\.5))", selected_team.strip())
                if spread_match is None:
                    raise ValueError("unresolved signed spread selection")
                selected_key = _identity_key(spread_match.group(1))
                team_keys = [_identity_key(home_team), _identity_key(away_team)]
                if team_keys.count(selected_key) != 1:
                    raise ValueError("unresolved spread team")
                selection = "home" if selected_key == team_keys[0] else "away"
                m_line = float(spread_match.group(2))
                if abs(float(contract["line"])) != abs(m_line):
                    raise ValueError("spread selection/contract line mismatch")
            else:
                team_keys = [_identity_key(home_team), _identity_key(away_team)]
                selected_key = _identity_key(selected_team)
                if team_keys.count(selected_key) != 1:
                    raise ValueError("unresolved moneyline team")
                selection = "home" if selected_key == team_keys[0] else "away"
                m_line = None
        except (KeyError, TypeError, ValueError) as error:
            errors.append(
                {"event_id": contract.get("event_id"), "reason": f"Invalid exact contract: {error}"}
            )
            continue

        american_odds = probability_to_american(ask)
        from ..esports_replay import build_snapshot as build_esports_snapshot

        try:
            esports_snapshot_json = (
                json.dumps(build_esports_snapshot(contract), sort_keys=True, allow_nan=False)
                if contract.get("inference_inputs") is not None and m_type_str == "moneyline"
                else None
            )
        except (ValueError, KeyError, TypeError) as error:
            errors.append({"event_id": contract.get("event_id"), "reason": f"Invalid replay inputs: {error}"})
            continue
        contract_model_version = str(contract.get("model_version") or forecast["model_version"])
        if esports_snapshot_json is None and contract.get("observed_at_utc"):
            esports_snapshot_json = contract_snapshot_json(
                {**contract, "market_type": m_type.value, "model_version": contract_model_version},
                sport=league.value,
                selection=selection,
                line=m_line,
                probability=round(model_prob, 6),
                observed_at_utc=str(contract["observed_at_utc"]),
                artifact_hash=str(contract.get("artifact_hash", "")),
            )
        request = PickRequest(
            event_start_utc=str(contract["event_start_utc"]),
            event_id=str(contract["event_id"]),
            league=league,
            away_team=away_team,
            home_team=home_team,
            market_type=m_type,
            selection=selection,
            line=m_line,
            sportsbook="polymarket_us",
            american_odds=american_odds,
            model_probability=round(model_prob, 6),
            model_uncertainty=None,
            model_version=contract_model_version,
            rationale=(
                f"Neutral Elo baseline; executable ask {ask:.4f} (market_slug={contract['market_slug']})."
            ),
            risks=(
                "Paper observation; "
                f"actionable_inputs_valid={model_inputs_valid}; "
                f"input_ineligibility={contract.get('gated_research_ineligibility_reason') or 'none'}; "
                f"series_format_source={contract.get('series_format_source') or 'not_recorded'}; "
                f"team_resolution_methods={contract.get('team_resolution_methods') or 'not_recorded'}."
            ),
            model_origin=ModelOrigin.STATISTICAL_MODEL,
            model_enabled=model_enabled(model_config),
            observed_at_utc=str(contract.get("observed_at_utc") or "") or None,
            model_artifact_hash=str(contract.get("artifact_hash", "")),
            calibration_method="neutral_elo",
            model_input_snapshot_json=esports_snapshot_json,
            calibration_version=contract_model_version,
            calibration_artifact_hash=str(contract.get("artifact_hash", "")),
            code_revision=contract_model_version,
        )
        try:
            request.validate(now=observed_now)
            # Exposure is checked and the row appended inside one held lock,
            # not as two separately-lockable steps -- otherwise two concurrent
            # forecast threads could both read the same stale exposure before
            # either writes (in-process TOCTOU). This does not make the check
            # cross-process-atomic; that needs a lock spanning both ledgers.
            with _LEDGER_LOCK:
                exposure = ledger.exposure(request, now=observed_now)
                eligibility = evaluate_gated_research_eligibility(
                    request,
                    exposure,
                    unit_policy(config),
                    model_inputs_valid=model_inputs_valid,
                    minimum_edge=min_edge,
                    minimum_confidence=research_confidence_gate,
                    now=observed_now,
                    maximum_age_hours=float(config["project"].get("maximum_data_age_hours", 12)),
                    maximum_unreviewed_disagreement=float(
                        config["project"].get("maximum_unreviewed_market_disagreement", 0.10)
                    ),
                )
                genuinely_eligible = eligibility.decision == "CALL"
                primary_duplicate = _append_secondary_ledger(
                    ledger, request, eligibility, observed_now, f"{title}:primary_ledger"
                )
                primary_duplicates += int(primary_duplicate is not None)
                # Flat: every candidate, no edge gate (operator directive 2026-08-03).
                if (
                    flat_ledger is not None
                    and _append_secondary_ledger(
                        flat_ledger, request, eligibility, observed_now, f"{title}:flat_ledger"
                    )
                    is not None
                ):
                    flat_duplicates += 1
                # gated_ledger: curated subset of rows evaluate_esports_eligibility
                # genuinely approved as a real call. Same relationship
                # flat_picks.xlsx has to picks.xlsx, for research-only sports.
                if (
                    gated_ledger is not None
                    and genuinely_eligible
                    and _append_secondary_ledger(
                        gated_ledger, request, eligibility, observed_now, f"{title}:gated_ledger"
                    )
                    is not None
                ):
                    gated_duplicates += 1
            logged += int(primary_duplicate is None)
        except DuplicatePickError as error:
            # Primary ledger write only -- flat/gated are handled above via
            # _append_secondary_ledger, which never raises. DD-2: this used
            # to be a bare `continue` with no trace of which pick already
            # existed.
            primary_duplicates += 1
            logger.debug(
                "%s: duplicate suppressed for existing pick %s (primary ledger)",
                title,
                error.pick_id,
            )
            continue
        except (ValueError, KeyError) as error:
            # Record the failure instead of silently discarding it -- a bare
            # `continue` here previously left an entire league able to log
            # zero real predictions for a day with nothing surfaced anywhere
            # (see the KBO/NPB timestamp-ordering incident in DEBUG.md for
            # how bad a silent per-contract swallow can get).
            errors.append(
                {
                    "event_id": contract.get("event_id"),
                    "reason": f"{type(error).__name__}: {error}",
                }
            )
            logger.warning(
                "esports forecast logging failed for event %s (%s): %s",
                contract.get("event_id"),
                title,
                error,
            )
            continue

    forecast["errors"] = errors
    forecast["duplicates"] = {
        "primary_ledger": primary_duplicates,
        "flat_ledger": flat_duplicates,
        "gated_ledger": gated_duplicates,
    }
    return logged


def _forecast_international_sport(
    data_root,
    artifact_dir,
    league: str,
    args_date: str,
    config: dict,
    research_ledger,
    gated_ledger=None,
    flat_ledger=None,
) -> dict:
    """Forecast KBO/NPB slate and log to research/gated/flat ledgers.

    Uses the centralized research gate because KBO/NPB teams are not yet in the
    canonical registry. Exact-input priced contracts go to the sport's Research
    workbook; only calls clearing the configured executable-edge and confidence
    floors also go to its Gated Research workbook.
    """
    from ..data_sources.polymarket_us import probability_to_american
    from ..international_baseball import forecast_international_baseball_slate

    league_upper = league.upper()
    model_config = config["models"].get(league_upper, {})
    min_edge = float(model_config.get("min_edge", 0.02))
    # Both teams must have real, observed history beyond the bare minimum
    # forecast_international_baseball_slate already hard-requires (it
    # NO_CALLs entirely if either team_id is missing from the artifact's
    # ratings -- see NO_CALL_MODEL_UNVALIDATED_NEW_TEAM there -- but one
    # game away from cold-start is still a thin, noisy rating).
    # MINIMUM_TEAM_GAMES matches this project's existing "enough to say
    # something" convention (validation.MINIMUM_MONTHLY_CALLS = 10), same
    # reasoning as soccer/tennis.
    MINIMUM_TEAM_GAMES = 10
    forecast = forecast_international_baseball_slate(
        data_root,
        artifact_dir,
        league,
        args_date,
    )
    # Captured AFTER the slate builder, not before: forecast_international_
    # baseball_slate stamps each contract's own observed_at_utc with ITS OWN
    # internal utc_now() call, which -- since real fetch/compute time passes
    # inside that call -- always lands strictly after any observed_now
    # captured before calling it. request.validate(now=observed_now) then
    # ALWAYS saw an observation timestamp "in the future" and rejected every
    # single contract, unconditionally: real events=5/6 daily, logged=0
    # every single day this ran. Same ordering _forecast_soccer_sport/
    # _forecast_tennis_sport already use correctly.
    observed_now = utc_now()
    if research_ledger is None:
        forecast["logged"] = 0
        forecast["logging_note"] = "Preview only; no ledger was supplied and no rows were written."
        return forecast

    logged = 0
    errors: list[dict] = []
    # DD-2 (deep debug audit, 2026-08-04): see _append_secondary_ledger's
    # docstring -- these count duplicates the research/flat/gated writes
    # below used to silently drop with no trace at all.
    research_duplicates = 0
    flat_duplicates = 0
    gated_duplicates = 0
    for contract in forecast.get("priced_contracts", []):
        sides = contract.get("sides", [])
        if len(sides) != 2:
            continue
        # Pick the side the model actually favors: highest model_fair_settlement_value
        best_side = max(sides, key=lambda s: float(s["model_fair_settlement_value"]))
        model_prob = float(best_side["model_fair_settlement_value"])
        if model_prob <= 0.5:
            continue
        ask = float(best_side["executable_ask"])
        research_confidence_gate = float(model_config.get("research_confidence_gate", 0.0))
        model_inputs_valid = float(contract.get("min_team_games", 0)) >= MINIMUM_TEAM_GAMES
        selected_team = str(best_side["team"])
        # home_team/away_team are resolved tag-safely inside
        # forecast_international_baseball_slate (via each side's own
        # "selection" tag, not array position) -- market["sides"] has no
        # ordering guarantee, so trusting position here would risk a silent
        # home/away swap. Fall back to the (rare) old positional guess only
        # if an older contract predates this field.
        if contract.get("home_team") and contract.get("away_team"):
            home_team = str(contract["home_team"])
            away_team = str(contract["away_team"])
        else:
            teams = list(contract["teams"])
            if len(teams) == 2:
                home_team = teams[1]
                away_team = teams[0]
            else:
                home_team = teams[0] if len(teams) > 0 else selected_team
                away_team = selected_team if selected_team != home_team else ""
        pick_is_home = selected_team == home_team
        m_type_str = str(contract.get("market_type") or "moneyline")
        m_type = MarketType(m_type_str)
        m_line = None if contract.get("line") is None else float(contract["line"])

        selection = "home" if pick_is_home else "away"
        if m_type_str == "total":
            selection = "over" if "over" in selected_team.lower() else "under"
        elif m_type_str == "spread":
            selection = "home" if home_team in selected_team else "away"

        american_odds = probability_to_american(ask)
        from ..international_replay import build_snapshot as build_international_snapshot

        try:
            international_snapshot_json = (
                json.dumps(
                    build_international_snapshot(contract, contract["model_inputs_observed_at_utc"]),
                    sort_keys=True,
                    allow_nan=False,
                )
                if contract.get("inference_inputs") is not None and m_type_str == "moneyline"
                else None
            )
        except (ValueError, KeyError, TypeError) as error:
            errors.append({"event_id": contract.get("event_id"), "reason": f"Invalid replay inputs: {error}"})
            continue
        contract_model_version = str(contract.get("model_version") or forecast["model_version"])
        request = PickRequest(
            event_start_utc=str(contract["event_start_utc"]),
            event_id=str(contract["event_id"]),
            league=League(league_upper),
            away_team=away_team,
            home_team=home_team,
            market_type=m_type,
            selection=selection,
            line=m_line,
            sportsbook="polymarket_us",
            american_odds=american_odds,
            model_probability=round(model_prob, 6),
            model_uncertainty=None,
            model_version=contract_model_version,
            rationale=(
                f"Tie-aware Elo baseline; executable ask {ask:.4f} "
                f"(market_slug={contract['market_slug']}). "
                f"Tie probability={best_side.get('tie_probability', 0):.4f}."
            ),
            risks="Config-promoted international baseball baseline; gates enforced at log time.",
            model_origin=ModelOrigin.STATISTICAL_MODEL,
            model_enabled=model_enabled(model_config),
            observed_at_utc=str(contract.get("observed_at_utc") or "") or None,
            model_artifact_hash=str(contract.get("artifact_hash", "")),
            calibration_method="tie_aware_elo",
            model_input_snapshot_json=international_snapshot_json,
            calibration_version=contract_model_version,
            calibration_artifact_hash=str(contract.get("artifact_hash", "")),
            code_revision=contract_model_version,
        )
        try:
            request.validate(now=observed_now)
            # Exposure check and append happen inside one held lock -- see
            # the matching comment in _log_esports_forecast.
            with _LEDGER_LOCK:
                exposure = research_ledger.exposure(request, now=observed_now)
                eligibility = evaluate_gated_research_eligibility(
                    request,
                    exposure,
                    unit_policy(config),
                    model_inputs_valid=model_inputs_valid,
                    minimum_edge=min_edge,
                    minimum_confidence=research_confidence_gate,
                    now=observed_now,
                    maximum_age_hours=float(config["project"].get("maximum_data_age_hours", 12)),
                    maximum_unreviewed_disagreement=float(
                        config["project"].get("maximum_unreviewed_market_disagreement", 0.10)
                    ),
                )
                genuinely_eligible = eligibility.decision == "CALL"
                primary_duplicate = _append_secondary_ledger(
                    research_ledger, request, eligibility, observed_now, f"{league_upper}:primary_ledger"
                )
                research_duplicates += int(primary_duplicate is not None)
                # Flat: every candidate, no edge gate (operator directive 2026-08-03).
                if (
                    flat_ledger is not None
                    and _append_secondary_ledger(
                        flat_ledger, request, eligibility, observed_now, f"{league_upper}:flat_ledger"
                    )
                    is not None
                ):
                    flat_duplicates += 1
                if (
                    gated_ledger is not None
                    and genuinely_eligible
                    and _append_secondary_ledger(
                        gated_ledger, request, eligibility, observed_now, f"{league_upper}:gated_ledger"
                    )
                    is not None
                ):
                    gated_duplicates += 1
            logged += int(primary_duplicate is None)
        except DuplicatePickError as error:
            # Primary (research_ledger) write only -- flat/gated are handled
            # above via _append_secondary_ledger, which never raises. DD-2:
            # this used to be a bare `continue` with no trace of which pick
            # already existed.
            research_duplicates += 1
            logger.debug(
                "%s: duplicate suppressed for existing pick %s (research_ledger)",
                league_upper,
                error.pick_id,
            )
            continue
        except (ValueError, KeyError) as error:
            # Record the failure instead of silently discarding it -- see
            # the matching comment in _log_esports_forecast.
            errors.append(
                {
                    "event_id": contract.get("event_id"),
                    "reason": f"{type(error).__name__}: {error}",
                }
            )
            logger.warning(
                "international baseball forecast logging failed for event %s (%s): %s",
                contract.get("event_id"),
                league_upper,
                error,
            )
            continue
    forecast["logged"] = logged
    forecast["errors"] = errors
    forecast["duplicates"] = {
        "research_ledger": research_duplicates,
        "flat_ledger": flat_duplicates,
        "gated_ledger": gated_duplicates,
    }
    forecast["logging_note"] = (
        "Every model-favored priced contract was evaluated for the research ledger; "
        "only trust-valid contracts clearing edge and confidence gates were mirrored "
        "to the gated ledger."
    )
    return forecast
