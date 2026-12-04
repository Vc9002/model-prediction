"""Forecast pipeline command group.

Mechanical extraction from the former cli.py monolith (DD-6 split, stage
5). All per-sport forecast functions plus _append_secondary_ledger. This
module owns every test-patched forecast-domain name (utc_now, the
build_*_slate functions, MLBMarketOddsFeed, load_formula_spec,
_forecast_wnba_spread_slate), because monkeypatch.setattr only affects
lookups in the module where the call site lives. The logger is defined
HERE for the same BLE001-exemption reason as the other cli modules.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, cast

from ..config import (
    PROJECT_ROOT,
    config_path,
    is_sport_daily_enabled,
    ledger_path,
    market_odds_snapshot_path,
    unit_policy,
)
from ..cross_market_consistency import validate_cross_market_pick_coherence
from ..data_sources.espn import ESPNClient, ESPNMLBClient
from ..data_sources.espn_nfl_odds import consensus_for_selection, parse_espn_consensus
from ..data_sources.mlb_market_odds import (
    MarketOddsSnapshotStore,
    MLBMarketOddsFeed,
    load_verified_mlb_market_snapshot,
)
from ..data_sources.polymarket_us import probability_to_american
from ..domain import (
    EASTERN,
    LEARNED_PRODUCTION_SPORTS,
    PRODUCTION_SPORTS,
    League,
    MarketType,
    ModelOrigin,
    PickRequest,
    iso_utc,
    parse_utc,
    utc_now,
)
from ..eligibility import evaluate_eligibility, evaluate_gated_research_eligibility
from ..entities import EntityResolutionError
from ..esports import (
    TITLE_SPECS,
    forecast_esports_slate,
    refresh_recent_matches,
    validate_all_esports_baselines,
)
from ..feature_capture import contract_snapshot_json
from ..features.base import FeatureStore
from ..features.multi_sport_weather import resolve_nfl_game_weather
from ..features.nfl_efficiency import NFLEfficiencyInputError, NFLEfficiencyStore, normalize_nfl_team_code
from ..features.nfl_pregame_line import NO_CALL_PREFIX as NFL_LINE_NO_CALL_PREFIX
from ..forward import build_mlb_slate
from ..international_baseball import (
    refresh_recent_international_baseball_matches,
    validate_all_international_baseball_baselines,
)
from ..learned_forward import build_learned_moneyline_slate, match_executable_quote
from ..ledger import DuplicatePickError
from ..lifecycle import model_enabled
from ..main_ledgers import MAIN_LEDGER_SPORTS, MultiSportPickLedger
from ..market_blend import MarketBlendBlockedError, MarketBlendPolicy, canonical_config_logical_hash
from ..models.learned_market import LearnedMarketArtifact
from ..models.mlb import canonical_mlb_artifact_hash, load_formula_spec
from ..models.nba_anchor_v10 import NBA_ANCHOR_V10_VERSION
from ..models.nba_v91 import NBA_TOTAL_V92_VERSION, NBATotalModelV92
from ..pricing import implied_probability
from ..production_registry import ProductionModelRegistry, compute_artifact_hash
from ..runtime_paths import RuntimePaths
from ..soccer_forward import build_soccer_total_slate
from ..tennis_forward import build_tennis_slate
from .commands import (
    _clear_today_open,
    _declined_slots,
    _evaluated_slots,
    _open_rows,
    _research_models_dir,
    _restore_unreplaced,
    _rolling_models_write_dir,
)
from .forecast_market_select import (
    _load_market_residual_model,
    _nba_volatility_features,
    _quotes_known_at,
    _select_mlb_nrfi_market,
    _select_nba_spread_market,
    _select_nba_total_market,
    _select_wnba_spread_market,
    _select_wnba_total_market,
)
from .forecast_nba_anchor_v10 import _season_types as _nba_season_types
from .forecast_nba_anchor_v10 import engine_for as nba_anchor_v10_engine
from .forecast_nba_anchor_v10 import load_serving_artifacts as nba_anchor_v10_serving_artifacts
from .forecast_nba_anchor_v10 import log_nba_anchor_v10, log_nba_anchor_v10_serving
from .forecast_nba_anchor_v10 import serving_slate as nba_anchor_v10_serving_slate
from .forecast_nba_anchor_v10 import spread_inputs as nba_anchor_v10_spread_inputs
from .forecast_nba_anchor_v10 import total_inputs as nba_anchor_v10_total_inputs
from .forecast_nba_moneyline_challengers import run_nba_moneyline_challengers_best_effort
from .forecast_nfl_moneyline_shadow import (
    log_nfl_margin_moneyline_shadow,
    moneyline_shadow_input,
    without_moneyline_shadow_rows,
)
from .forecast_nfl_support import (  # noqa: F401 -- re-exported: tests and callers import these from forecast
    NFL_DEFAULT_SERVING_VERSION,
    NFL_DIVISIONS,
    NFL_SERVABLE_MODEL_VERSIONS,
    NFL_SPREAD_V7_FAMILY,
    NFL_TOTAL_V7_FAMILY,
    STANDARD_LAY_ASK,
    _apply_serving_calibrator,
    _espn_spread_no_vig_ask,
    _load_nfl_injuries_known_at,
    _main_call_eligible,
    _nfl_inputs_fresh,
    _nfl_is_division_game,
    _nfl_is_neutral_site,
    _nfl_serving_calibrator,
    _nfl_situational_features,
    _nfl_venue_weather,
    _select_nfl_spread_market,
    _select_nfl_total_market,
)
from .state import (
    _LEDGER_LOCK,
    DAILY_INTERNATIONAL_BASEBALL_SPORTS,
    DUAL_LEDGER_SPORTS,
    ESPORTS_TITLES,
    FLAT_LEDGER_SPORTS,
    SPORTS,
)

logger = logging.getLogger("model_prediction.cli")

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


def _load_exact_artifact_contract(model_version: str) -> tuple[dict[str, Any] | None, str | None]:
    """Load only the artifact whose own identity exactly matches the model.

    A similarly named artifact is not lineage.  Missing, mismatched, or
    hash-invalid files return a fail-closed reason and are never replaced by
    a placeholder hash.
    """
    artifact_path = PROJECT_ROOT / "config" / "models" / f"{model_version}.json"
    if not artifact_path.is_file():
        return None, f"exact serving artifact missing for {model_version}"
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return None, f"exact serving artifact unreadable for {model_version}: {exc}"
    if payload.get("model_version") != model_version:
        return None, f"artifact model_version does not match {model_version}"
    computed_hash = compute_artifact_hash(payload)
    if payload.get("artifact_hash") != computed_hash:
        return None, f"artifact_hash mismatch for {model_version}"
    return payload, None


def _is_registered_serving_model(model_version: str, sport: str, market: str) -> bool:
    """True only for the exact checked-in champion contract."""
    try:
        champion = ProductionModelRegistry.load(PROJECT_ROOT).champion(sport, market)
    except (FileNotFoundError, OSError, TypeError, ValueError):
        return False
    return champion is not None and champion.available and champion.model_id == model_version


def _nba_anchor_v10_is_routed(market: str) -> bool:
    """True when the champion map routes the NBA ``market`` to nba-anchor-v10, available or not.

    ``champion()`` returns None for an unavailable champion and the slates then fall back to an older
    engine; for v10 that would price the games with the wrong model under the wrong label, so the
    route itself decides here. An unreadable registry is not a v10 route (the old fallback applies).
    """
    try:
        registry = ProductionModelRegistry.load(PROJECT_ROOT)
        routed = ((getattr(registry, "champions", None) or {}).get("NBA") or {}).get(market)
    except (FileNotFoundError, OSError, KeyError, TypeError, ValueError):
        return False
    return routed == NBA_ANCHOR_V10_VERSION


def _nfl_serving_model_version(market: str) -> str:
    """The NFL champion for `market` when a slate engine exists for it, else the v7 default.

    Serving follows the champion map (the NBA/NCAAB precedent), so `model_promotion`
    promote/rollback alone moves the slate between v7 and v7.1; a hardcoded id would keep
    pricing the old model after promotion and _is_registered_serving_model would then drop
    every pick off Main. A registry that will not load, or a champion with no engine here,
    falls back to the default, which that same check keeps off Main unless it is champion.
    """
    default = NFL_DEFAULT_SERVING_VERSION[market]
    try:
        champion = ProductionModelRegistry.load(PROJECT_ROOT).champion("NFL", market)
    except (FileNotFoundError, OSError, KeyError, TypeError, ValueError):
        return default
    if champion is None or not champion.available:
        return default
    model_id = str(champion.model_id)
    return model_id if model_id in NFL_SERVABLE_MODEL_VERSIONS[market] else default


def _is_predictively_qualified_serving_model(model_version: str, sport: str, market: str) -> bool:
    """Require the registry's evidence verdict in addition to route identity."""
    try:
        champion = ProductionModelRegistry.load(PROJECT_ROOT).champion(sport, market)
    except (FileNotFoundError, OSError, KeyError, TypeError, ValueError):
        return False
    return bool(
        champion is not None
        and champion.available
        and champion.model_id == model_version
        and champion.evidence_status == "predictively_qualified"
    )


def _downgrade_unserved(eligibility: Any, reason_code: str = "PAPER_CALL_MODEL_UNVALIDATED") -> Any:
    return replace(
        eligibility,
        qualified=False,
        decision="CALL",
        reason_code=reason_code.replace("NO_CALL_", "PAPER_CALL_"),
    )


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


def _supersede_incoherent_moneyline_calls(
    ledgers: tuple[Any, ...],
    *,
    event_id: str,
    selection: str,
    line: float | None,
) -> None:
    """Supersede open moneyline CALLs that contradict a new structural spread CALL."""
    for ldg in ledgers:
        if ldg is None:
            continue
        conflicting_ml_ids = []
        for ex_pick in ldg.rows(filters={"event_id": event_id}):
            if str(ex_pick.get("status", "")).lower() == "open":
                raw_mkt = ex_pick.get("market_type")
                ex_mkt = str(getattr(raw_mkt, "value", raw_mkt) or "").lower()
                if ex_mkt == "moneyline" and ex_pick.get("decision") == "CALL":
                    coherent, _ = validate_cross_market_pick_coherence(
                        candidate_market_type="spread",
                        candidate_selection=selection,
                        candidate_line=line,
                        existing_picks_for_event=[ex_pick],
                    )
                    if not coherent:
                        conflicting_ml_ids.append(ex_pick.get("pick_id"))
        if conflicting_ml_ids:
            ldg.supersede_open_rows(
                conflicting_ml_ids,
                reason="Superseded by structural spread pick (cross-market coherence)",
                allow_staked_removal=True,
            )


def _canonical_market_snapshot_lineage(row: dict[str, Any], archive_path: Path) -> dict[str, Any] | None:
    """Bind a parsed prospective quote to its exact archived JSON record."""
    row = row.get("_archive_record", row)
    if not isinstance(row, dict):
        return None
    observed_at = str(row.get("observed_at_utc") or "")
    source = str(row.get("provider") or "")
    reconstructed = row.get("reconstructed")
    prospective_marker = row.get("usage") == "prospective_executable_bbo"
    if (
        not archive_path.is_file()
        or not observed_at
        or source != "polymarket_us"
        or row.get("timestamp_valid") is not True
        or not (reconstructed is False or (reconstructed is None and prospective_marker))
    ):
        return None
    payload = {key: value for key, value in row.items() if not str(key).startswith("_")}
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "market_quote_observed_at_utc": observed_at,
        "market_quote_timestamp_valid": True,
        "market_quote_source": source,
        "market_quote_provenance": "decision_time_executable_quote",
        "market_quote_reconstructed": False,
        "market_snapshot_hash": digest,
        "market_snapshot_archive_path": str(archive_path.resolve()),
        "market_snapshot_record_id": digest,
    }


def _read_polymarket_snapshot_rows(snapshot_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    from ..snapshot_archives import snapshot_paths

    sport = snapshot_path.parent.parent.name
    paths = [snapshot_path] if snapshot_path.is_file() else []
    if len(snapshot_path.parents) > 3 and snapshot_path.parents[2].name == "odds":
        paths = snapshot_paths(snapshot_path.parents[3], sport, snapshot_path.parent.name)
    for archive_path in paths:
        rows.extend(_read_single_snapshot_archive(archive_path, sport))
    return rows


def _read_single_snapshot_archive(snapshot_path: Path, sport: str) -> list[dict[str, Any]]:
    rows = []
    with snapshot_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                snapshot_path.parent.parent.name == "basketball"
                and str(row.get("league", "")).casefold() != sport.casefold()
            ):
                continue
            lineage = _canonical_market_snapshot_lineage(row, snapshot_path)
            if lineage is not None:
                row["_lineage"] = lineage
            rows.append(row)
    return rows


def _forecast_mlb(args_date: str, log: bool, config, registry, bans, ledger, audit) -> dict:
    """Legacy Measured Edge research path retained as an explicit rollback."""
    spec = load_formula_spec(PROJECT_ROOT / "config/models/mlb-analyst-poisson-trend-v0.3.yaml")
    observed_at = utc_now()
    odds_feed = MLBMarketOddsFeed(
        registry,
        MarketOddsSnapshotStore(market_odds_snapshot_path(config)),
        espn=ESPNClient(),
        observed_at=observed_at,
    )
    candidates, skipped, scheduled = build_mlb_slate(
        args_date,
        ESPNMLBClient(),
        spec,
        PROJECT_ROOT / "config/models/measured-edge-margin-v3.json",
        PROJECT_ROOT / "config/models/measured-edge-totals-v3.json",
        observed_at,
        odds_feed,
    )
    for item in skipped:
        if "NO_CALL_MARKET_UNAVAILABLE" in item["reason"]:
            audit.append(
                "forecast_no_call",
                item["event_id"],
                {
                    "reason_code": "NO_CALL_MARKET_UNAVAILABLE",
                    "detail": item["reason"],
                    "game_date": args_date,
                },
            )
    logged, duplicates = [], []
    if log:
        for candidate in candidates:
            request = PickRequest(
                event_start_utc=candidate.event_start_utc,
                event_id=candidate.event_id,
                league=League.MLB,
                away_team=candidate.away_team,
                home_team=candidate.home_team,
                market_type=candidate.market_type,
                selection=candidate.selection,
                line=candidate.line,
                sportsbook=candidate.sportsbook,
                american_odds=candidate.american_odds,
                model_probability=candidate.shrunk_probability,
                model_uncertainty=candidate.uncertainty,
                model_version=candidate.model_version,
                rationale=candidate.rationale,
                risks=candidate.risks,
                model_origin=ModelOrigin.STATISTICAL_MODEL,
                model_enabled=True,
                observed_at_utc=candidate.observed_at_utc,
                model_artifact_hash=candidate.model_artifact_hash,
                calibration_method="flat_probability_shrinkage_toward_half",
                calibration_version=candidate.calibration_version,
                calibration_artifact_hash=candidate.model_artifact_hash,
                feature_schema_version=candidate.feature_schema_version,
                entity_map_version=registry.version,
                code_revision="measured-edge-paired-v1",
                decision_no_vig_probability=candidate.no_vig_probability,
                model_input_snapshot_json=(
                    json.dumps(candidate.model_input_snapshot, sort_keys=True, allow_nan=False)
                    if candidate.model_input_snapshot
                    else None
                ),
            )
            request.validate(now=observed_at)
            away = registry.resolve(request.league, request.away_team, request.event_start_utc)
            home = registry.resolve(request.league, request.home_team, request.event_start_utc)
            eligibility = evaluate_eligibility(
                request,
                registry,
                bans,
                ledger.exposure(
                    request,
                    now=observed_at,
                    canonical_team_ids=(away.canonical_team_id, home.canonical_team_id),
                ),
                unit_policy(config),
                now=observed_at,
            )
            # Main holds only genuine qualified calls (see the same filter
            # in _forecast_learned_sport) -- this path never produces one,
            # but a NO_CALL row here would still be pure noise in main.
            if eligibility.decision != "CALL":
                continue
            try:
                logged.append(ledger.append_evaluated(request, eligibility, now=observed_at))
            except DuplicatePickError as error:
                duplicates.append(error.pick_id)
    return {
        "sport": "mlb",
        "model_name": "Measured Edge Paired Models",
        "model_versions": ["measured-edge-margin-v3", "measured-edge-totals-v3"],
        "game_date": args_date,
        "scheduled_games": scheduled,
        "market_calls_created": len(candidates),
        "logged": len(logged),
        "duplicate_pick_ids": duplicates,
        "skipped": skipped,
        "candidates": [asdict(candidate) for candidate in candidates],
        "note": "All entries are zero-unit research; closing odds are attached only after start.",
    }


def _refresh_esports_ratings(data_root) -> dict:
    """Keep esports Elo ratings from going stale.

    forecast_esports_slate only ever reads frozen ratings out of each
    title's artifact -- nothing previously re-ran the backfill+validate
    cycle automatically, so ratings only updated when someone manually ran
    `esports-backfill --all` then `validate-esports --write-artifacts`.
    Without this, team strength silently drifts further out of date every
    day the daily pipeline runs (observed 7-9 days stale in practice).
    Uses refresh_recent_matches (a bounded, incremental merge), not
    backfill_esports (a full-history overwrite -- see its own docstring for
    why that would be unsafe to run on a schedule).
    """
    titles = tuple(TITLE_SPECS)
    backfill_results = {title: refresh_recent_matches(data_root, title) for title in titles}
    validation = validate_all_esports_baselines(data_root, titles, _rolling_models_write_dir())
    # Keep the dashboard's evidence-consistency report in sync with the
    # artifacts it describes -- otherwise it goes stale again the moment new
    # matches merge in, since it's read as a pinned snapshot elsewhere
    # (dashboard_server.production_evidence).
    report_path = PROJECT_ROOT / "outputs/latest/esports-baseline-validation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(validation, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return {"backfill": backfill_results, "validation": validation}


def _refresh_international_baseball_ratings(data_root) -> dict:
    """Keep KBO/NPB Elo ratings from going stale -- same problem, same fix
    shape as _refresh_esports_ratings above (found 2026-07-31: nothing
    equivalent existed for these two leagues; confirmed live artifacts were
    6 and 14 days stale respectively with no alert anywhere surfacing it)."""
    leagues = DAILY_INTERNATIONAL_BASEBALL_SPORTS
    backfill_results = {
        league: refresh_recent_international_baseball_matches(data_root, league) for league in leagues
    }
    validation = validate_all_international_baseball_baselines(
        data_root, leagues, _rolling_models_write_dir()
    )
    report_path = PROJECT_ROOT / "outputs/latest/international-baseball-baseline-validation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(validation, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return {"backfill": backfill_results, "validation": validation}


def _forecast_mlb_totals_flat(
    args_date: str,
    log: bool,
    config,
    registry,
    bans,
    flat_ledger,
    audit,
    main_ledger=None,
    *,
    blend_policy_artifact_path: str | Path | None = None,
    blend_policy_report_path: str | Path | None = None,
    runtime_paths: RuntimePaths | None = None,
    preflight_only: bool = False,
) -> dict:
    """MLB total-runs and run-line picks (Measured Edge Monte-Carlo margin +
    totals models) into flat_picks.xlsx + main ledger. Flat logs every
    candidate (no edge gate); Main logs every candidate too (operator
    directive, 2026-08-03: MLB spread + total belong in Main alongside
    moneyline).

    Reuses build_mlb_slate's paired margin+totals output but keeps only the
    TOTAL and SPREAD candidates; MLB moneyline is already served live by
    learned_forward.py, so the moneyline third of this triple is discarded
    here rather than duplicated. The market line each candidate prices
    against is already the main/most-balanced line, not an alternate (see
    mlb_market_odds._select_full_game_market's `_market_balance`).
    """
    blend_policy: MarketBlendPolicy | None = None
    if blend_policy_artifact_path is None:
        if blend_policy_report_path is not None or runtime_paths is not None:
            raise MarketBlendBlockedError(
                "blend policy report/runtime paths require an explicit policy artifact"
            )
    else:
        if blend_policy_report_path is None:
            raise MarketBlendBlockedError("blend activation requires both policy artifact and gate report")
        runtime_paths = runtime_paths or RuntimePaths.resolve(
            repo_root=PROJECT_ROOT, require_external_runtime=True
        )
        blend_policy = MarketBlendPolicy.load(
            blend_policy_artifact_path,
            runtime_paths=runtime_paths,
            report_path=blend_policy_report_path,
        )

    spec = load_formula_spec(PROJECT_ROOT / "config/models/mlb-analyst-poisson-trend-v0.3.yaml")
    observed_at = utc_now()
    odds_feed = MLBMarketOddsFeed(
        registry,
        MarketOddsSnapshotStore(market_odds_snapshot_path(config)),
        espn=ESPNClient(),
        observed_at=observed_at,
    )
    candidates, skipped, scheduled = build_mlb_slate(
        args_date,
        ESPNMLBClient(),
        spec,
        PROJECT_ROOT / "config/models/measured-edge-margin-v3.json",
        PROJECT_ROOT / "config/models/measured-edge-totals-v3.json",
        observed_at,
        odds_feed,
    )
    totals_candidates = [
        candidate
        for candidate in candidates
        if candidate.market_type in (MarketType.TOTAL, MarketType.SPREAD)
    ]
    if blend_policy is None:
        from ..mlb_champion_forward import champion_candidates

        totals_candidates, structural_skipped = champion_candidates(
            totals_candidates, Path(ledger_path(config)).parent, PROJECT_ROOT, observed_at
        )
        skipped.extend(structural_skipped)
    stage1_config_path = config_path().resolve()
    try:
        stage1_config_bytes = stage1_config_path.read_bytes()
    except OSError:
        stage1_config_bytes = None
    stage1_config_byte_sha256 = (
        hashlib.sha256(stage1_config_bytes).hexdigest() if stage1_config_bytes is not None else None
    )
    stage1_config_hash = (
        canonical_config_logical_hash(stage1_config_bytes) if stage1_config_bytes is not None else None
    )
    logged, duplicates = [], []
    # DD-2 (deep debug audit, 2026-08-04): main_ledger's secondary write
    # below used to silently drop a duplicate with no trace at all --
    # `duplicates` above only ever tracked flat_ledger's own (the outer
    # except DuplicatePickError catches flat_ledger.append_evaluated, since
    # that call sits outside the suppress block).
    main_duplicates = []
    planned_rows: list[tuple[PickRequest, Any]] = []
    if log:
        for candidate in totals_candidates:
            model_artifact_path = (
                PROJECT_ROOT / "config/models/measured-edge-totals-v3.json"
                if candidate.market_type is MarketType.TOTAL
                else PROJECT_ROOT / "config/models/measured-edge-margin-v3.json"
            ).resolve()
            try:
                model_artifact_bytes = model_artifact_path.read_bytes()
            except OSError:
                model_artifact_bytes = None
            raw_model_probability = candidate.shrunk_probability
            market_probability = implied_probability(candidate.american_odds)
            if (
                candidate.market_snapshot_archive_path is not None
                and candidate.market_snapshot_record_id is not None
            ):
                try:
                    load_verified_mlb_market_snapshot(
                        archive_path=candidate.market_snapshot_archive_path,
                        record_id=candidate.market_snapshot_record_id,
                        approved_roots=(market_odds_snapshot_path(config).resolve().parent,),
                        expected_snapshot_hash=candidate.market_snapshot_hash,
                        event_id=candidate.event_id,
                        observed_at_utc=candidate.observed_at_utc,
                        provider=candidate.sportsbook,
                        market_type=candidate.market_type.value,
                        selection=candidate.selection,
                        line=candidate.line,
                        american_odds=candidate.american_odds,
                    )
                except ValueError as exc:
                    if blend_policy is not None:
                        raise MarketBlendBlockedError(
                            f"archived market snapshot verification failed: {exc}"
                        ) from exc
            serving_probability = raw_model_probability
            blend_weight = None
            blend_policy_hash = None
            blend_spec_hash = None
            if blend_policy is not None and candidate.market_type is MarketType.TOTAL:
                try:
                    snapshot_hash_valid = (
                        isinstance(candidate.market_snapshot_hash, str)
                        and len(candidate.market_snapshot_hash) == 64
                        and int(candidate.market_snapshot_hash, 16) >= 0
                    )
                except ValueError:
                    snapshot_hash_valid = False
                if not snapshot_hash_valid:
                    raise MarketBlendBlockedError(
                        "exact market snapshot SHA-256 is missing or invalid at the decision boundary"
                    )
                if (
                    candidate.market_quote_timestamp_valid is not True
                    or candidate.market_quote_source != "polymarket_us"
                    or candidate.market_quote_provenance != "decision_time_executable_quote"
                    or candidate.market_quote_reconstructed is not False
                ):
                    raise MarketBlendBlockedError(
                        "decision-time market quote provenance is not serving-qualified"
                    )
                if model_artifact_bytes is None:
                    raise MarketBlendBlockedError("measured-edge totals artifact bytes are unavailable")
                try:
                    model_artifact_raw = json.loads(model_artifact_bytes)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise MarketBlendBlockedError("measured-edge totals artifact is not valid JSON") from exc
                semantic_hash = canonical_mlb_artifact_hash(model_artifact_raw)
                if (
                    semantic_hash != candidate.model_artifact_hash
                    or model_artifact_raw.get("artifact_hash") != semantic_hash
                ):
                    raise MarketBlendBlockedError(
                        "candidate and measured-edge totals artifact identities differ"
                    )
                blend_audit = blend_policy.apply(
                    sport="mlb",
                    market="total",
                    model_probability=raw_model_probability,
                    market_probability=market_probability,
                    model_artifact_hash=semantic_hash,
                    config_hash=stage1_config_hash,
                )
                serving_probability = blend_audit.blended_probability
                blend_weight = blend_audit.weight
                blend_policy_hash = blend_audit.policy_artifact_hash
                blend_spec_hash = blend_audit.experiment_spec_hash
            request = PickRequest(
                event_start_utc=candidate.event_start_utc,
                event_id=candidate.event_id,
                league=League.MLB,
                away_team=candidate.away_team,
                home_team=candidate.home_team,
                market_type=candidate.market_type,
                selection=candidate.selection,
                line=candidate.line,
                sportsbook=candidate.sportsbook,
                american_odds=candidate.american_odds,
                model_probability=serving_probability,
                model_uncertainty=candidate.uncertainty,
                model_version=candidate.model_version,
                rationale=candidate.rationale,
                risks=candidate.risks,
                model_origin=ModelOrigin.STATISTICAL_MODEL,
                model_enabled=True,
                observed_at_utc=candidate.observed_at_utc,
                model_artifact_hash=candidate.model_artifact_hash,
                calibration_method="flat_probability_shrinkage_toward_half",
                calibration_version=candidate.calibration_version,
                calibration_artifact_hash=candidate.model_artifact_hash,
                feature_schema_version=candidate.feature_schema_version,
                entity_map_version=registry.version,
                code_revision="measured-edge-paired-v1",
                decision_no_vig_probability=candidate.no_vig_probability,
                model_input_snapshot_json=(
                    json.dumps(candidate.model_input_snapshot, sort_keys=True, allow_nan=False)
                    if candidate.model_input_snapshot
                    else None
                ),
                config_hash=stage1_config_hash,
                config_byte_sha256=stage1_config_byte_sha256,
                config_path=str(stage1_config_path),
                model_artifact_byte_sha256=(
                    hashlib.sha256(model_artifact_bytes).hexdigest()
                    if model_artifact_bytes is not None
                    else None
                ),
                model_artifact_path=str(model_artifact_path),
                market_quote_observed_at_utc=candidate.observed_at_utc,
                market_quote_timestamp_valid=candidate.market_quote_timestamp_valid,
                market_quote_source=candidate.market_quote_source,
                market_quote_provenance=candidate.market_quote_provenance,
                market_quote_reconstructed=candidate.market_quote_reconstructed,
                market_snapshot_hash=candidate.market_snapshot_hash,
                market_snapshot_archive_path=candidate.market_snapshot_archive_path,
                market_snapshot_record_id=candidate.market_snapshot_record_id,
                record_source="live_forecast",
                is_backfill=False,
                model_probability_raw=raw_model_probability,
                market_probability_at_decision=market_probability,
                serving_probability=serving_probability,
                blend_weight=blend_weight,
                blend_policy_artifact_hash=blend_policy_hash,
                blend_experiment_spec_hash=blend_spec_hash,
                blend_config_hash=(stage1_config_hash if blend_policy is not None else None),
            )
            try:
                request.validate(now=observed_at)
                away = registry.resolve(request.league, request.away_team, request.event_start_utc)
                home = registry.resolve(request.league, request.home_team, request.event_start_utc)
                # Preflight computes every decision before any ledger mutation.
                with _LEDGER_LOCK:
                    eligibility = evaluate_eligibility(
                        request,
                        registry,
                        bans,
                        flat_ledger.exposure(
                            request,
                            now=observed_at,
                            canonical_team_ids=(away.canonical_team_id, home.canonical_team_id),
                        ),
                        unit_policy(config),
                        now=observed_at,
                    )
                if not _is_registered_serving_model(
                    request.model_version,
                    request.league.value,
                    request.market_type.value,
                ):
                    eligibility = _downgrade_unserved(eligibility)
                planned_rows.append((request, eligibility))
            except (EntityResolutionError, ValueError) as error:
                if preflight_only or blend_policy is not None:
                    raise MarketBlendBlockedError(
                        f"MLB totals preflight failed for {candidate.event_id}: {error}"
                    ) from error
                skipped.append({"event_id": candidate.event_id, "reason": str(error)[:200]})
        if not preflight_only:
            for request, eligibility in planned_rows:
                try:
                    logged.append(flat_ledger.append_evaluated(request, eligibility, now=observed_at))
                except DuplicatePickError as error:
                    duplicates.append(error.pick_id)
                if main_ledger is not None and eligibility.decision == "CALL":
                    existing_pick_id = _append_secondary_ledger(
                        main_ledger, request, eligibility, observed_at, "mlb_totals:main_ledger"
                    )
                    if existing_pick_id is not None:
                        main_duplicates.append(existing_pick_id)
    return {
        "sport": "mlb_totals",
        "model_name": "Measured Edge Totals + Spread",
        "model_versions": ["measured-edge-totals-v3", "measured-edge-margin-v3"],
        "game_date": args_date,
        "scheduled_games": scheduled,
        "market_candidates": len(totals_candidates),
        "total_candidates": sum(1 for c in totals_candidates if c.market_type is MarketType.TOTAL),
        "spread_candidates": sum(1 for c in totals_candidates if c.market_type is MarketType.SPREAD),
        "logged": len(logged),
        "logged_pick_ids": [row["pick_id"] for row in logged],
        "duplicate_pick_ids": duplicates,
        "main_ledger_duplicate_event_ids": main_duplicates,
        "skipped": skipped,
        "note": (
            "Spread/total go to Flat for research evidence. Main receives only "
            "the exact registered champion contract; unregistered workflows fail closed."
        ),
    }


def _forecast_mlb_nrfi_flat(
    args_date: str,
    log: bool,
    config,
    registry,
    bans,
    flat_ledger,
    audit,
    main_ledger=None,
    *,
    client=None,
    data_root=None,
) -> dict:
    """MLB NRFI / YRFI 1st-inning component run model into Flat and Main ledgers.

    Evaluates decomposed 1st-inning run probabilities for every scheduled MLB game
    on `args_date`. Generates PickRequests for NRFI (under 0.5 runs) or YRFI, priced
    against prospective executable quotes from Polymarket US where available.
    Logs unconditionally to Flat Ledger, and to Main Ledger when eligible.
    """
    from ..data_sources.espn import ESPNClient
    from ..data_sources.polymarket_us import probability_to_american
    from ..learned_forward import _team_matches
    from ..models.mlb_first_inning import (
        FirstInningGameRow,
        MLBFirstInningModel,
        MLBHalfInningInteractionModel,
        MLBHalfInningModel,
    )
    from ..models.mlb_first_inning_live import live_first_inning_features

    champion = None
    try:
        champion = ProductionModelRegistry.load(PROJECT_ROOT).champion("MLB", "nrfi")
    except (KeyError, ValueError, OSError):
        pass
    model_version = champion.model_id if champion is not None else "mlb-nrfi-v4"
    artifact, artifact_error = _load_exact_artifact_contract(model_version)
    if artifact is None:
        artifact, artifact_error = _load_exact_artifact_contract("mlb-nrfi-v3")
        if artifact is None:
            artifact, artifact_error = _load_exact_artifact_contract("mlb-nrfi-v2")
            if artifact is None:
                return {
                    "status": "blocked",
                    "reason": artifact_error,
                    "sport": "mlb_nrfi",
                    "model_version": model_version,
                    "game_date": args_date,
                    "scheduled_events": 0,
                    "nrfi_candidates": 0,
                    "logged": 0,
                    "duplicate_pick_ids": [],
                    "main_duplicates": [],
                }
            model_version = "mlb-nrfi-v2"
        else:
            model_version = "mlb-nrfi-v3"

    espn_client = client or ESPNClient()
    try:
        scoreboard_data = espn_client.scoreboard("MLB", args_date)
        events = scoreboard_data.get("events", [])
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to fetch ESPN MLB scoreboard for NRFI on %s: %s", args_date, exc)
        events = []

    model: Any
    if artifact.get("method") == "half_inning_interaction":
        model = MLBHalfInningInteractionModel.from_dict(artifact)
    elif artifact.get("method") == "half_inning_logistic":
        model = MLBHalfInningModel.from_dict(artifact)
    else:
        model = MLBFirstInningModel.from_dict(artifact)

    try:
        data_dir = (
            Path(data_root)
            if data_root is not None
            else (Path(ledger_path(config)).parent if config else PROJECT_ROOT / "data")
        )
    except (KeyError, TypeError, ValueError):
        data_dir = PROJECT_ROOT / "data"
    snapshot_path = data_dir / "odds" / "mlb" / args_date / "polymarket_snapshots.jsonl"
    snapshot_rows = _read_polymarket_snapshot_rows(snapshot_path)
    nrfi_snapshot_rows = [row for row in snapshot_rows if row.get("market_type") == "nrfi"]

    logged, duplicates, main_duplicates = [], [], []
    nrfi_candidates = 0
    decision_dt = utc_now()

    for event in events:
        comps = event.get("competitions", [{}])[0]
        competitors = comps.get("competitors", [])
        if len(competitors) < 2:
            continue
        home_comp = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away_comp = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home_comp or not away_comp:
            continue

        home_team = home_comp.get("team", {}).get("displayName", "")
        away_team = away_comp.get("team", {}).get("displayName", "")
        event_id = str(event.get("id", ""))
        event_start_utc = event.get("date", "")

        if not home_team or not away_team or not event_id:
            continue

        home_probables = home_comp.get("probables") or []
        away_probables = away_comp.get("probables") or []
        home_sp_name = home_probables[0].get("athlete", {}).get("displayName", "") if home_probables else ""
        away_sp_name = away_probables[0].get("athlete", {}).get("displayName", "") if away_probables else ""

        event_decision_dt = decision_dt
        try:
            from ..domain import parse_utc

            if not event_start_utc or event_decision_dt >= parse_utc(event_start_utc):
                logger.warning("Skipping NRFI event %s: missing start or already started", event_id)
                continue
        except (ValueError, TypeError):
            logger.warning("Skipping NRFI event %s: invalid event start", event_id)
            continue

        venue_name = comps.get("venue", {}).get("fullName", "") or ""
        try:
            live_features = live_first_inning_features(
                home_team=home_team,
                away_team=away_team,
                venue_name=venue_name,
                home_starter_name=home_sp_name,
                away_starter_name=away_sp_name,
                decision=event_decision_dt,
            )
            row = FirstInningGameRow(
                game_pk=None,
                game_start_utc=event_decision_dt.isoformat(),
                home_team=home_team,
                away_team=away_team,
                venue_name=venue_name,
                features=live_features,
                nrfi=0,
                runs_1st_total=0.0,
            )
            p_nrfi = model.predict_p_nrfi(row)
            p_yrfi = round(1.0 - p_nrfi, 4)
            p_nrfi = round(p_nrfi, 4)
        except Exception as exc:  # noqa: BLE001
            logger.warning("NRFI prediction failed for %s @ %s: %s", away_team, home_team, exc)
            continue

        nrfi_candidates += 1

        if log:
            market_candidates = [
                row
                for row in nrfi_snapshot_rows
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
                and str(row.get("event_start_utc") or "")[:10] == str(event_start_utc)[:10]
            ]
            market = _select_mlb_nrfi_market(market_candidates)
            market_lineage = market.get("_lineage") if market else None

            if market is not None:
                short_ask = float(market["short"]["ask"])
                long_ask = float(market["long"]["ask"])
                edge_nrfi = p_nrfi - short_ask
                edge_yrfi = p_yrfi - long_ask
                if edge_nrfi >= edge_yrfi:
                    pick_selection = "nrfi"
                    pick_prob = p_nrfi
                    ask = short_ask
                    pick_edge = edge_nrfi
                else:
                    pick_selection = "yrfi"
                    pick_prob = p_yrfi
                    ask = long_ask
                    pick_edge = edge_yrfi

                pick_odds = probability_to_american(ask)
                sportsbook = "polymarket_us"
                observed_at_str = (
                    market_lineage["market_quote_observed_at_utc"]
                    if market_lineage is not None
                    else str(market.get("observed_at_utc") or event_decision_dt.isoformat())
                )
                pick_rationale = (
                    f"MLB 1st Inning {pick_selection.upper()}: p={pick_prob:.3f} "
                    f"vs ask {ask:.3f} ({market.get('market_slug')}; edge {pick_edge:+.4f}) "
                    f"({model_version}, {getattr(model, 'fit_n_games', 0)} training games)"
                )
            else:
                if p_yrfi >= 0.50:
                    pick_selection = "yrfi"
                    pick_prob = p_yrfi
                else:
                    pick_selection = "nrfi"
                    pick_prob = p_nrfi
                pick_odds = -110
                sportsbook = "espn"
                observed_at_str = event_decision_dt.isoformat()
                pick_rationale = (
                    f"MLB 1st Inning {pick_selection.upper()}: p={pick_prob:.3f}; "
                    f"no Polymarket quote available — using -110 default odds ({model_version})"
                )

            from ..scalar_artifact_replay import build_snapshot as build_scalar_snapshot

            nrfi_snapshot = build_scalar_snapshot(
                artifact,
                live_features,
                {},
                event_id=event_id,
                event_start_utc=event_start_utc,
                observed_at_utc=event_decision_dt.isoformat(),
            )
            req_nrfi = PickRequest(
                event_start_utc=event_start_utc,
                event_id=event_id,
                league=League.MLB,
                away_team=away_team,
                home_team=home_team,
                market_type=MarketType.NRFI,
                selection=pick_selection,
                line=0.5,
                sportsbook=sportsbook,
                american_odds=pick_odds,
                model_probability=pick_prob,
                model_uncertainty=0.04,
                model_version=model_version,
                rationale=pick_rationale,
                risks="1st inning variance, leadoff home run risk",
                model_origin=ModelOrigin.STATISTICAL_MODEL,
                model_enabled=True,
                observed_at_utc=observed_at_str,
                model_artifact_hash=artifact["artifact_hash"],
                calibration_method=artifact.get("method", "first_inning_logistic"),
                calibration_version=model_version,
                calibration_artifact_hash=artifact["artifact_hash"],
                code_revision="scalar-artifact-replay-v1",
                model_input_snapshot_json=json.dumps(nrfi_snapshot, sort_keys=True, allow_nan=False),
                **(market_lineage or {}),
            )

            # Build EligibilityResult
            from ..eligibility import EligibilityResult, evaluate_eligibility
            from ..entities import CanonicalTeam
            from ..units import UnitPolicy

            away_team_obj = CanonicalTeam(
                canonical_team_id=away_team,
                league=League.MLB,
                canonical_name=away_team,
                abbreviation=away_team[:3].upper(),
                active=True,
                valid_from=None,
                valid_to=None,
                aliases=(),
            )
            home_team_obj = CanonicalTeam(
                canonical_team_id=home_team,
                league=League.MLB,
                canonical_name=home_team,
                abbreviation=home_team[:3].upper(),
                active=True,
                valid_from=None,
                valid_to=None,
                aliases=(),
            )

            exposure_source = flat_ledger or main_ledger
            if exposure_source is not None and registry is not None and bans is not None:
                try:
                    away_obj = registry.resolve(req_nrfi.league, req_nrfi.away_team, req_nrfi.event_start_utc)
                    home_obj = registry.resolve(req_nrfi.league, req_nrfi.home_team, req_nrfi.event_start_utc)
                    with _LEDGER_LOCK:
                        eligibility = evaluate_eligibility(
                            req_nrfi,
                            registry,
                            bans,
                            exposure_source.exposure(
                                req_nrfi,
                                now=event_decision_dt,
                                canonical_team_ids=(away_obj.canonical_team_id, home_obj.canonical_team_id),
                            ),
                            unit_policy(config)
                            if config
                            else UnitPolicy(min_pick_units=0.0, max_pick_units=2.0),
                            now=event_decision_dt,
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Eligibility evaluation error for NRFI %s: %s", event_id, exc)
                    eligibility = EligibilityResult(
                        qualified=False,
                        decision="CALL",
                        reason_code="PAPER_CALL_MODEL_UNVALIDATED",
                        units=1.0,
                        confidence_score=50,
                        edge=0.05,
                        adjusted_edge=0.05,
                        away_team=away_team_obj,
                        home_team=home_team_obj,
                    )
            else:
                eligibility = EligibilityResult(
                    qualified=False,
                    decision="CALL",
                    reason_code="PAPER_CALL_MODEL_UNVALIDATED",
                    units=1.0,
                    confidence_score=50,
                    edge=0.05,
                    adjusted_edge=0.05,
                    away_team=away_team_obj,
                    home_team=home_team_obj,
                )

            if (
                market is None
                or market_lineage is None
                or not _is_registered_serving_model(
                    req_nrfi.model_version,
                    req_nrfi.league.value,
                    req_nrfi.market_type.value,
                )
            ):
                eligibility = _downgrade_unserved(eligibility)

            # Conviction gating: require max(p_nrfi, p_yrfi) >= 0.555 (|p - 0.50| >= 0.055)
            # and pick_edge >= 0.020 when executable quotes exist.
            is_conviction = (max(p_nrfi, p_yrfi) >= 0.555) and (
                pick_edge >= 0.020 if market is not None else True
            )

            # Log to Flat Ledger: records every candidate for research/flat evidence
            if flat_ledger is not None:
                with _LEDGER_LOCK:
                    if (
                        _append_secondary_ledger(
                            flat_ledger, req_nrfi, eligibility, event_decision_dt, "mlb_nrfi:flat_ledger"
                        )
                        is not None
                    ):
                        duplicates.append(event_id)
                    else:
                        logged.append(req_nrfi)

            # Log to Main Ledger
            is_main_eligible = eligibility.decision == "CALL" and (
                (market is not None and is_conviction)
                or (market is None and eligibility.reason_code == "PAPER_CALL_MODEL_UNVALIDATED")
            )
            if main_ledger is not None and is_main_eligible:
                with _LEDGER_LOCK:
                    if (
                        _append_secondary_ledger(
                            main_ledger, req_nrfi, eligibility, event_decision_dt, "mlb_nrfi:main_ledger"
                        )
                        is not None
                    ):
                        main_duplicates.append(event_id)

    return {
        "status": "ok",
        "sport": "mlb_nrfi",
        "model_name": "MLB NRFI / YRFI Component Model",
        "model_version": model_version,
        "game_date": args_date,
        "scheduled_events": len(events),
        "nrfi_candidates": nrfi_candidates,
        "logged": len(logged),
        "duplicate_pick_ids": duplicates,
        "main_duplicates": main_duplicates,
    }


def _forecast_wnba_spread_slate(data_root, args_date: str, client) -> dict:
    """Price WNBA spreads with BasketballModel's normal-CDF margin approach
    (wnba-spread-margin-v1), matched against the main (most-balanced)
    Polymarket alternate line per game.

    Snapshot rows are anchored to one team (``team``) with ``line`` always
    that team's own spread -- see PolymarketUSClient.snapshot's docstring
    comment for the exact convention this mirrors: ``long`` prices "team
    covers its own line", ``short`` prices the negation. ESPN's away team is
    matched to the snapshot's anchor team by name (verified empirically
    2026-08-14: Polymarket anchors WNBA spread rows to the away team), which
    makes the row's own ``line`` exactly BasketballModel's
    ``spread_away_line`` input with no sign transform needed.
    """
    from ..learned_forward import _team_matches, _teams
    from ..models.basketball import BasketballModel, UpcomingGame

    observed_at = utc_now()
    model_version = "wnba-spread-margin-v2"
    artifact, artifact_error = _load_exact_artifact_contract(model_version)
    if artifact is None:
        return {
            "status": "blocked",
            "reason": artifact_error,
            "sport": "wnba_spread",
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
    margin_sd = float(artifact.get("margin_sd", 13.37))
    elo_weight = float(artifact.get("elo_weight", 0.52))
    trend_weight = float(artifact.get("trend_weight", 0.44))
    rest_weight = float(artifact.get("rest_weight", 0.20))
    home_court_points = float(artifact.get("home_court_points", 2.26))
    model = BasketballModel(
        sport="wnba",
        version=model_version,
        margin_sd=margin_sd,
        total_sd=15.0,
        league="WNBA",
        elo_weight=elo_weight,
        trend_weight=trend_weight,
        rest_weight=rest_weight,
        home_court_points=home_court_points,
    )
    store = FeatureStore(data_root)
    history = store.games_before("wnba", args_date)

    scoreboard = client.scoreboard("WNBA", args_date)
    events = scoreboard.get("events", [])

    snapshot_path = Path(data_root) / "odds" / "wnba" / args_date / "polymarket_snapshots.jsonl"
    snapshot_rows = _read_polymarket_snapshot_rows(snapshot_path)
    # Latest-per-slug selection would otherwise let a capture appended after observed_at win.
    snapshot_rows = _quotes_known_at(snapshot_rows, observed_at)
    spread_rows = [row for row in snapshot_rows if row.get("market_type") == "spread"]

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
        # Matched by team name + start time, not Polymarket's own event_id
        # (a different id space than ESPN's -- these snapshot rows carry
        # Polymarket's event_id, which this loop never needs since matching
        # happens the same way every other sport in this project matches a
        # Polymarket quote to an ESPN event).
        candidates = [
            row
            for row in spread_rows
            if _team_matches(away_team, str(row.get("team") or ""))
            and str(row.get("event_start_utc") or "")[:16] == str(event["date"])[:16]
        ]
        market = _select_wnba_spread_market(candidates)
        if market is None:
            unmatched.append({"event_id": event_id, "reason": "no matched spread market"})
            continue

        avail_points_gap = 0.0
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
            avail_points_gap = float(avail.get("availability_points_gap", 0.0))
        except (ValueError, KeyError, TypeError, OSError, AttributeError):
            pass

        upcoming.append(
            UpcomingGame(
                event_id=event_id,
                event_start_utc=str(event["date"]),
                away_team=away_team,
                home_team=home_team,
                spread_away_line=float(market["line"]),
                availability_points_gap=avail_points_gap,
            )
        )
        market_by_event_id[event_id] = market

    predictions = [p for p in model.predict_games(history, upcoming) if p.market_type == "spread"]

    priced_contracts = []
    for prediction in predictions:
        market = market_by_event_id[prediction.event_id]
        market_lineage = market.get("_lineage")
        # Model's own pick: the side with higher probability (same
        # convention as every other sport in this project).
        away_prob = prediction.probability("away")
        if away_prob >= 0.5:
            selection, model_probability = "away", away_prob
            ask = market["long"]["ask"]
            line = float(market["line"])
        else:
            selection, model_probability = "home", 1 - away_prob
            ask = market["short"]["ask"]
            line = -float(market["line"])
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
                "market_type": "spread",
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
        "sport": "wnba_spread",
        "model_name": "WNBA Spread (composite margin normal CDF)",
        "model_version": model_version,
        "model_qualified": model_qualified,
        "game_date": args_date,
        "scheduled_games": len(events),
        "market_candidates": len(priced_contracts),
        "priced_contracts": priced_contracts,
        "unmatched": unmatched,
        "observed_at_utc": observed_at.isoformat(),
    }


def _forecast_wnba_spread_sport(
    *,
    data_root,
    args_date: str,
    config: dict,
    registry,
    bans,
    main_ledger=None,
    flat_ledger=None,
) -> dict:
    """Log WNBA spread picks to Main (CALL only) + Flat (every candidate) --
    same routing MLB spread/total uses (operator directive, 2026-08-03: MLB
    spread + total belong in Main alongside moneyline; WNBA is a Main-ledger
    sport under the same "show everything, human decides" philosophy).

    Trust-boundary-only eligibility (evaluate_eligibility), not the
    curated min-edge gate esports/soccer/tennis Gated Research uses -- this
    mirrors _forecast_mlb_totals_flat exactly, not _forecast_soccer_sport.
    ``registry``/``bans`` are the same instances the daily dispatch already
    builds once for WNBA moneyline -- not reconstructed here.
    """
    forecast = _forecast_wnba_spread_slate(data_root, args_date, ESPNClient())
    return _log_basketball_spread_picks(
        league=League.WNBA,
        forecast=forecast,
        tag="wnba_spread",
        edge_gated=False,
        min_edge=0.0,
        max_disagreement=1.0,
        config=config,
        registry=registry,
        bans=bans,
        main_ledger=main_ledger,
        flat_ledger=flat_ledger,
    )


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


# ESPN's NBA displayName is "LA Clippers"; Polymarket's spread/moneyline `team` field is
# "Los Angeles Clippers", which the shared _team_matches rejects, so Clippers road spreads
# were never priced (NBA review 2026-11-20, B3). Loosening the shared matcher is what
# produced the NCAAB UConn/Central Connecticut collisions, so NBA canonicalises exact
# Los Angeles strings at its own call sites only, and only inside the comparison: the
# model keeps ESPN's name because history (Elo, trends) is keyed on it.
_NBA_TEAM_ALIASES = {
    "la clippers": "los angeles clippers",
    "l.a. clippers": "los angeles clippers",
    "la lakers": "los angeles lakers",
    "l.a. lakers": "los angeles lakers",
}


def _nba_canonical_team(name: str) -> str:
    key = " ".join(str(name).casefold().split())
    return _NBA_TEAM_ALIASES.get(key, key)


def _nba_team_matches(team_name: str, side_description: str) -> bool:
    from ..learned_forward import _team_matches

    return _team_matches(_nba_canonical_team(team_name), _nba_canonical_team(side_description))


def _nba_same_start_minute(quote_start: str, event_date: str) -> bool:
    """Same tip minute, compared as instants.

    ESPN dates read ``...T01:00Z`` and Polymarket ``...T01:00:00Z``, so ``[:16]`` works
    today; an offset-form string (moneyline ledger rows store ``-0500``) names the same
    instant with different characters. Unparseable input keeps the old string compare.
    """
    try:
        return parse_utc(quote_start).replace(second=0, microsecond=0) == parse_utc(event_date).replace(
            second=0, microsecond=0
        )
    except (TypeError, ValueError):
        return str(quote_start)[:16] == str(event_date)[:16]


def _nba_trend_engine(artifact: dict, history):
    from ..features.trends import TrendEngine

    gap = artifact.get("offseason_gap_days")
    return TrendEngine(
        history,
        offseason_gap_days=float(gap) if gap is not None else None,
        offseason_retention=float(artifact.get("offseason_retention", 0.50)),
        isolate_postseason=bool(artifact.get("isolate_postseason", False)),
    )


def _nba_schedule_components(
    history, away_team: str, home_team: str, event_start_utc: str, *, trend, offseason_gap_days
) -> dict[str, Any]:
    """Rest, back-to-back and true current-season games per team, for the stored snapshot.

    Rest and b2b mirror NBAStructuralV9Engine.predict_games exactly (unfiltered history,
    prior games strictly before tip, 3.0 days when there is none, b2b at <= 1.25 days) so
    the stored flags are the ones the engine used. The engine's own
    ``current_season_games_min`` counts lifetime rows (B1); this count uses
    TrendEngine.current_season_games_played plus the season-opener override from
    _nba_volatility_sample (last game older than the offseason gap => 0), because the
    trend engine alone returns last season's trailing run before a team's first game.
    """
    start = parse_utc(event_start_utc)
    out: dict[str, Any] = {}
    counts = []
    for side, team in (("away", away_team), ("home", home_team)):
        prior = [g for g in history if g.start < start and team in (g.home_team, g.away_team)]
        last = max((g.start for g in prior), default=None)
        rest = (start - last).total_seconds() / 86400.0 if last is not None else 3.0
        out[f"rest_days_{side}"] = round(rest, 4)
        out[f"b2b_{side}"] = bool(rest <= 1.25)
        season_opener = last is None or (offseason_gap_days is not None and rest > float(offseason_gap_days))
        games = 0 if season_opener else int(trend.team_trend(team).current_season_games_played)
        out[f"current_season_games_{side}"] = games
        counts.append(games)
    out["current_season_games_played_min"] = min(counts)
    return out


def _nba_market_mid_components(market: dict, selection_side: str) -> dict[str, Any]:
    """Decision-time Polymarket mid of the exact quote row the call was priced on."""

    def _mid(side: Any) -> float | None:
        if not isinstance(side, dict):
            return None
        try:
            if side.get("midpoint") is not None:
                mid = float(side["midpoint"])
            else:
                mid = (float(side["bid"]) + float(side["ask"])) / 2.0
        except (KeyError, TypeError, ValueError):
            return None
        return round(mid, 6) if 0 < mid < 1 else None

    out: dict[str, Any] = {}
    for key, side_key in (("long", "long"), ("short", "short"), ("selection", selection_side)):
        value = _mid(market.get(side_key))
        if value is not None:
            out[f"decision_market_mid_{key}"] = value
    observed = market.get("observed_at_utc")
    if observed:
        out["decision_market_quote_observed_at_utc"] = str(observed)
    return out


def _nba_pre_availability_means(model_predict, history, upcoming: list) -> dict[str, float]:
    """Engine mean per event rerun with availability zeroed (diagnostic only, never served).

    Rerun rather than subtract: the totals OT bump keys off |margin| thresholds that the
    availability gap can cross, so served-minus-gap is not the counterfactual.
    """
    zeroed = [replace(game, availability_points_gap=0.0, availability_total_loss=0.0) for game in upcoming]
    means: dict[str, float] = {}
    for prediction in model_predict(history, zeroed):
        inputs = prediction.inference_inputs or {}
        mean = inputs.get("mean")
        if mean is not None and math.isfinite(float(mean)):
            means[str(prediction.event_id)] = float(mean)
    return means


def _nba_decision_components(
    *,
    history,
    prediction,
    upcoming_game,
    market: dict,
    selection_side: str,
    trend,
    offseason_gap_days,
    pre_availability_means: dict[str, float],
    market_type: str,
) -> dict[str, Any]:
    """New snapshot keys for loss attribution (NBA review B10). Fail-soft: a failure here
    omits the keys and logs; it must never block or alter the call."""
    try:
        components: dict[str, Any] = {}
        components.update(
            _nba_schedule_components(
                history,
                prediction.away_team,
                prediction.home_team,
                prediction.event_start_utc,
                trend=trend,
                offseason_gap_days=offseason_gap_days,
            )
        )
        components.update(_nba_market_mid_components(market, selection_side))
        if upcoming_game is not None:
            components["availability_points_gap_input"] = round(
                float(upcoming_game.availability_points_gap), 4
            )
            components["availability_total_loss_input"] = round(
                float(upcoming_game.availability_total_loss), 4
            )
        served = (prediction.inference_inputs or {}).get("mean")
        pre = pre_availability_means.get(str(prediction.event_id))
        if served is not None and pre is not None and math.isfinite(float(served)):
            name = "margin" if market_type == "spread" else "total"
            components[f"expected_{name}_pre_availability"] = round(pre, 4)
            components[f"availability_{name}_component"] = round(float(served) - pre, 4)
        return {
            key: value
            for key, value in components.items()
            if not (isinstance(value, float) and not math.isfinite(value))
        }
    except (AttributeError, KeyError, TypeError, ValueError):
        logger.warning("NBA decision components unavailable for %s", prediction.event_id, exc_info=True)
        return {}


def _nba_with_components(features: dict, components: dict[str, Any]) -> dict:
    """Add-only merge: an engine key is never overwritten."""
    merged = dict(features)
    for key, value in components.items():
        merged.setdefault(key, value)
    return merged


def _forecast_nba_spread_slate(data_root, args_date: str, client) -> dict:
    """Price NBA spreads with BasketballModel's normal-CDF margin approach
    (nba-spread-margin-v1), matched against the main (most-balanced)
    Polymarket alternate line per game.
    """
    from ..learned_forward import _teams
    from ..models.basketball import BasketballModel, UpcomingGame

    observed_at = utc_now()
    try:
        champion = ProductionModelRegistry.load(PROJECT_ROOT).champion("NBA", "spread")
    except (FileNotFoundError, OSError, KeyError, TypeError, ValueError):
        champion = None
    model_version = champion.model_id if champion and champion.available else "nba-spread-margin-v3"
    anchor_v10 = _nba_anchor_v10_is_routed("spread")
    underlying: dict[str, Any] | None = None
    if anchor_v10:
        # Operator override 2026-11-28: the anchor serves. It never falls back to an older engine.
        model_version = NBA_ANCHOR_V10_VERSION
        if champion is None or not champion.available or champion.model_id != model_version:
            artifact, artifact_error = (
                None,
                f"{model_version} is the routed NBA spread champion but unavailable",
            )
        else:
            artifact, underlying, artifact_error = nba_anchor_v10_serving_artifacts(
                "spread", _load_exact_artifact_contract
            )
    else:
        artifact, artifact_error = _load_exact_artifact_contract(model_version)
        if artifact is None and model_version != "nba-spread-margin-v2":
            model_version = "nba-spread-margin-v2"
            artifact, artifact_error = _load_exact_artifact_contract(model_version)
    if artifact is None:
        return {
            "status": "blocked",
            "reason": artifact_error,
            "sport": "nba_spread",
            "model_version": model_version,
            "game_date": args_date,
            "scheduled_games": 0,
            "market_candidates": 0,
            "priced_contracts": [],
            "unmatched": [],
            "observed_at_utc": observed_at.isoformat(),
        }
    model_artifact_hash = str(artifact["artifact_hash"])
    model_qualified = (
        artifact.get("qualification", {}).get("qualified") is True
        and champion is not None
        and getattr(champion, "evidence_status", None) == "predictively_qualified"
    )
    margin_sd = float(artifact.get("margin_sd", 13.8))
    elo_weight = float(artifact.get("elo_weight", 0.50))
    trend_weight = float(artifact.get("trend_weight", 0.50))
    rest_weight = float(artifact.get("rest_weight", 0.20))
    home_court_points = float(artifact.get("home_court_points", 1.40))
    offseason_gap_days = artifact.get("offseason_gap_days")
    if offseason_gap_days is not None:
        offseason_gap_days = float(offseason_gap_days)
    offseason_retention = float(artifact.get("offseason_retention", 0.50))
    isolate_postseason = bool(artifact.get("isolate_postseason", False))
    elo_home_advantage = artifact.get("elo_home_advantage")
    if elo_home_advantage is not None:
        elo_home_advantage = float(elo_home_advantage)
    possession_model = bool(artifact.get("possession_model", False))
    b2b_penalty_away = float(artifact.get("b2b_penalty_away", 0.0))
    b2b_penalty_home = float(artifact.get("b2b_penalty_home", 0.0))
    b2b_pace_drag = float(artifact.get("b2b_pace_drag", 0.0))
    coherent_moneyline = bool(artifact.get("coherent_moneyline", False))
    dynamic_matchup_pace = bool(artifact.get("dynamic_matchup_pace", False))
    altitude_hca = bool(artifact.get("altitude_hca", False))
    schedule_density_drag = bool(artifact.get("schedule_density_drag", False))
    dynamic_volatility = bool(artifact.get("dynamic_volatility", False))
    overtime_risk_adjustment = bool(artifact.get("overtime_risk_adjustment", False))
    use_logistic_moneyline = bool(artifact.get("use_logistic_moneyline", False))
    logistic_scale = float(artifact.get("logistic_scale", 11.2))
    pace_sd_scaling = bool(artifact.get("pace_sd_scaling", False))

    # Only the pre-v6 fallback below runs this engine; v6-v9 slates used to build
    # and discard it on every run (MODEL_REVIEW_2026-11-11, LOW). partial keeps it lazy.
    legacy_model = partial(
        BasketballModel,
        sport="nba",
        version=model_version,
        margin_sd=margin_sd,
        total_sd=float(artifact.get("total_sd", 18.2)),
        league="NBA",
        elo_weight=elo_weight,
        trend_weight=trend_weight,
        rest_weight=rest_weight,
        home_court_points=home_court_points,
        offseason_gap_days=offseason_gap_days,
        offseason_retention=offseason_retention,
        isolate_postseason=isolate_postseason,
        elo_home_advantage=elo_home_advantage,
        possession_model=possession_model,
        b2b_penalty_away=b2b_penalty_away,
        b2b_penalty_home=b2b_penalty_home,
        b2b_pace_drag=b2b_pace_drag,
        coherent_moneyline=coherent_moneyline,
        dynamic_matchup_pace=dynamic_matchup_pace,
        altitude_hca=altitude_hca,
        schedule_density_drag=schedule_density_drag,
        dynamic_volatility=dynamic_volatility,
        overtime_risk_adjustment=overtime_risk_adjustment,
        use_logistic_moneyline=use_logistic_moneyline,
        logistic_scale=logistic_scale,
        pace_sd_scaling=pace_sd_scaling,
    )
    store = FeatureStore(data_root)
    history = store.games_before("nba", args_date)

    scoreboard = client.scoreboard("NBA", args_date)
    events = scoreboard.get("events", [])

    snapshot_path = Path(data_root) / "odds" / "nba" / args_date / "polymarket_snapshots.jsonl"
    snapshot_rows = _read_polymarket_snapshot_rows(snapshot_path)
    snapshot_rows = _quotes_known_at(snapshot_rows, observed_at)
    spread_rows = [row for row in snapshot_rows if row.get("market_type") == "spread"]

    upcoming: list[UpcomingGame] = []
    market_by_event_id: dict[str, dict] = {}
    availability_diagnostics: dict[str, dict[str, float | bool]] = {}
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
            for row in spread_rows
            if _nba_team_matches(away_team, str(row.get("team") or ""))
            and _nba_same_start_minute(str(row.get("event_start_utc") or ""), str(event["date"]))
        ]
        market = _select_nba_spread_market(candidates, as_of=observed_at)
        if market is None:
            unmatched.append({"event_id": event_id, "reason": "no matched spread market"})
            continue

        from ..features.nba_player_availability import compute_nba_matchup_availability

        avail = compute_nba_matchup_availability(data_root, home_team, away_team, observed_at=observed_at)
        availability_diagnostics[event_id] = {
            "estimated_margin_adjustment": float(avail.get("availability_points_gap", 0.0)),
            "estimated_total_adjustment": float(avail.get("availability_total_loss", 0.0)),
            "applied_to_qualified_model": bool(
                model_version in ("nba-spread-margin-v7", "nba-spread-margin-v9")
            ),
        }
        upcoming.append(
            UpcomingGame(
                event_id=event_id,
                event_start_utc=str(event["date"]),
                away_team=away_team,
                home_team=home_team,
                spread_away_line=float(market["line"]),
                availability_points_gap=(
                    float(avail.get("availability_points_gap", 0.0))
                    if model_version in ("nba-spread-margin-v7", "nba-spread-margin-v9")
                    else 0.0
                ),
                availability_total_loss=(
                    float(avail.get("availability_total_loss", 0.0))
                    if model_version in ("nba-spread-margin-v7", "nba-spread-margin-v9")
                    else 0.0
                ),
                league="NBA",
                # ESPN neutralSite + international-venue heuristic; the helper is
                # league-agnostic despite its NFL name (MODEL_REVIEW #14).
                neutral_site=_nfl_is_neutral_site(event),
            )
        )
        market_by_event_id[event_id] = market

    if anchor_v10 and underlying is not None:
        # The anchor's own pricing happens in the logger; here only the underlying engine's mean per game.
        predictions = [
            p
            for p in nba_anchor_v10_engine(underlying).predict_games(
                history, upcoming, season_types=_nba_season_types(events)
            )
            if p.market_type == "spread"
        ]
        return nba_anchor_v10_serving_slate(
            "spread",
            predictions=predictions,
            market_by_event_id=market_by_event_id,
            events=events,
            args_date=args_date,
            observed_at=observed_at,
            unmatched=unmatched,
            underlying=underlying,
        )

    if model_version == "nba-spread-margin-v9":
        from ..models.nba_v9 import NBASpreadModelV9

        spread_predict = NBASpreadModelV9.from_artifact(artifact).predict_spreads
    elif model_version == "nba-spread-margin-v7":
        from ..models.nba_v7 import NBASpreadModelV7

        spread_predict = NBASpreadModelV7.from_artifact(artifact).predict_spreads
    elif model_version == "nba-spread-margin-v6":
        from ..models.nba_spread_v6 import NBASpreadModelV6

        spread_predict = NBASpreadModelV6.from_artifact(artifact).predict_spreads
    else:
        spread_predict = legacy_model().predict_games
    predictions = [p for p in spread_predict(history, upcoming) if p.market_type == "spread"]

    upcoming_by_event_id = {game.event_id: game for game in upcoming}
    component_trend = None
    pre_availability_means: dict[str, float] = {}
    if predictions:
        try:
            component_trend = _nba_trend_engine(artifact, history)
            if model_version in ("nba-spread-margin-v7", "nba-spread-margin-v9"):
                pre_availability_means = _nba_pre_availability_means(spread_predict, history, upcoming)
            else:
                # Availability is not applied to these versions: the served mean is it.
                pre_availability_means = {
                    str(p.event_id): float(p.inference_inputs["mean"])
                    for p in predictions
                    if p.inference_inputs is not None
                }
        except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError):
            logger.warning("NBA spread decision components unavailable", exc_info=True)

    priced_contracts = []
    for prediction in predictions:
        market = market_by_event_id[prediction.event_id]
        market_lineage = market.get("_lineage")
        away_prob = prediction.probability("away")
        if away_prob >= 0.5:
            selection, model_probability = "away", away_prob
            ask = market["long"]["ask"]
            line = float(market["line"])
        else:
            selection, model_probability = "home", 1 - away_prob
            ask = market["short"]["ask"]
            line = -float(market["line"])
        if ask is None or not 0 < float(ask) < 1:
            continue
        from ..scalar_artifact_replay import build_snapshot as build_scalar_snapshot

        components = _nba_decision_components(
            history=history,
            prediction=prediction,
            upcoming_game=upcoming_by_event_id.get(prediction.event_id),
            market=market,
            selection_side="long" if selection == "away" else "short",
            trend=component_trend,
            offseason_gap_days=offseason_gap_days,
            pre_availability_means=pre_availability_means,
            market_type="spread",
        )
        model_snapshot = (
            build_scalar_snapshot(
                artifact,
                _nba_with_components(_nba_volatility_features(artifact, history, prediction), components),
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
                "market_type": "spread",
                "selection": selection,
                "line": line,
                "executable_ask": float(ask),
                "model_probability": round(model_probability, 6),
                "model_uncertainty": prediction.uncertainty,
                "model_version": model_version,
                "model_artifact_hash": model_artifact_hash,
                "model_qualified": model_qualified,
                "research_availability": availability_diagnostics[prediction.event_id],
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

    # v10 challenger inputs, collected after v9's contracts are final; never touches them.
    try:
        anchor_v10_inputs = nba_anchor_v10_spread_inputs(predictions, market_by_event_id, events)
    except Exception:  # challenger inputs are best-effort by design
        logger.warning("nba-anchor-v10 spread inputs unavailable", exc_info=True)
        anchor_v10_inputs = []

    return {
        "sport": "nba_spread",
        "model_name": "NBA Spread (composite margin normal CDF)",
        "model_version": model_version,
        "model_qualified": model_qualified,
        "game_date": args_date,
        "scheduled_games": len(events),
        "market_candidates": len(priced_contracts),
        "priced_contracts": priced_contracts,
        "unmatched": unmatched,
        "observed_at_utc": observed_at.isoformat(),
        "anchor_v10_inputs": anchor_v10_inputs,
    }


def _forecast_nba_spread_sport(
    *,
    data_root,
    args_date: str,
    config: dict,
    registry,
    bans,
    main_ledger=None,
    flat_ledger=None,
) -> dict:
    """Log NBA spread picks to Main (CALL only) + Flat (every candidate)."""
    forecast = _forecast_nba_spread_slate(data_root, args_date, ESPNClient())
    if forecast.get("anchor_v10_serving"):
        return log_nba_anchor_v10_serving(
            forecast=forecast,
            market="spread",
            data_root=data_root,
            args_date=args_date,
            config=config,
            registry=registry,
            bans=bans,
            main_ledger=main_ledger,
            flat_ledger=flat_ledger,
        )
    model_config = config.get("models", {}).get("NBA", {})
    result = _log_basketball_spread_picks(
        league=League.NBA,
        forecast=forecast,
        tag="nba_spread",
        edge_gated=True,
        min_edge=float(model_config.get("min_edge", 0.05)),
        max_disagreement=float(config["project"]["maximum_unreviewed_market_disagreement"]),
        config=config,
        registry=registry,
        bans=bans,
        main_ledger=main_ledger,
        flat_ledger=flat_ledger,
    )
    return _with_nba_anchor_v10(
        result,
        "spread",
        data_root=data_root,
        args_date=args_date,
        config=config,
        registry=registry,
        bans=bans,
        flat_ledger=flat_ledger,
    )


def _with_nba_anchor_v10(
    result: dict, market: str, *, data_root, args_date: str, config: dict, registry, bans, flat_ledger
) -> dict:
    """Log the nba-anchor-v10 Flat challenger AFTER v9 has been logged (Flat only, never Main).

    Contained: a v10 failure is logged and reported here and never reaches the v9 rows.

    When v10 IS the champion for this market its rows are written by the serving path, so this logger
    must not write a second copy of them (the champion's own twin would sit in the same slot).
    """
    if result.get("model_version") == NBA_ANCHOR_V10_VERSION or _nba_anchor_v10_is_routed(market):
        result.pop("anchor_v10_inputs", None)
        return result
    try:
        if flat_ledger is not None:
            result["anchor_v10"] = log_nba_anchor_v10(
                forecast=result,
                market=market,
                data_root=data_root,
                args_date=args_date,
                config=config,
                registry=registry,
                bans=bans,
                flat_ledger=flat_ledger,
            )
    except Exception:  # challenger logging is best-effort by design
        logger.warning("nba-anchor-v10 %s challenger failed to log", market, exc_info=True)
        result["anchor_v10"] = {"status": "error", "logged": 0}
    result.pop("anchor_v10_inputs", None)
    return result


def _log_basketball_spread_picks(
    *,
    league: League,
    forecast: dict,
    tag: str,
    edge_gated: bool,
    min_edge: float,
    max_disagreement: float,
    config: dict,
    registry,
    bans,
    main_ledger=None,
    flat_ledger=None,
) -> dict:
    """Shared Main (CALL only) + Flat (every candidate) logging for NBA/WNBA spread slates.

    ``edge_gated`` is the NBA-only Main-ledger rule (min_edge <= edge <= max disagreement,
    over-limit rejections recorded); WNBA Main takes every CALL.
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
            market_type=MarketType.SPREAD,
            selection=contract["selection"],
            line=contract["line"],
            sportsbook="polymarket_us",
            american_odds=probability_to_american(ask),
            model_probability=contract["model_probability"],
            model_uncertainty=contract["model_uncertainty"],
            model_version=contract["model_version"],
            rationale=(f"{contract['rationale']} Executable ask {ask:.4f} ({contract['market_slug']})."),
            risks="Point-in-time composite Elo + trend + rest margin-normal spread model.",
            model_origin=ModelOrigin.STATISTICAL_MODEL,
            model_enabled=True,
            observed_at_utc=contract["observed_at_utc"],
            model_artifact_hash=contract["model_artifact_hash"],
            calibration_method="margin_normal",
            calibration_version=contract["model_version"],
            calibration_artifact_hash=contract["model_artifact_hash"],
            feature_schema_version=contract["model_version"],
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
                if eligibility.decision == "CALL":
                    # Only Main gates. Flat logs every game x market, so a moneyline
                    # that disagrees with the spread side stays in Flat (2026-11-17:
                    # this call dropped 3 of 8 NBA moneylines from Flat on 11/16).
                    _supersede_incoherent_moneyline_calls(
                        (main_ledger,),
                        event_id=str(contract["event_id"]),
                        selection=request.selection,
                        line=request.line,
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
                    and eligibility.decision == "CALL"
                    and (
                        not edge_gated
                        or min_edge <= (float(contract["model_probability"]) - float(ask)) <= max_disagreement
                    )
                    and _append_secondary_ledger(
                        main_ledger, request, eligibility, observed_now, f"{tag}:main_ledger"
                    )
                    is not None
                ):
                    main_duplicates.append(contract["event_id"])
                if edge_gated and (float(contract["model_probability"]) - float(ask)) > max_disagreement:
                    main_rejections.append(
                        {"event_id": contract["event_id"], "reason": "market_disagreement_exceeds_limit"}
                    )
            logged.append(contract["event_id"])
        except DuplicatePickError as error:
            duplicates.append(error.pick_id)
        except (EntityResolutionError, ValueError) as error:
            skipped.append({"event_id": contract["event_id"], "reason": str(error)[:200]})

    forecast["logged"] = len(logged)
    forecast["logged_event_ids"] = logged
    forecast["duplicate_pick_ids"] = duplicates
    forecast["main_ledger_duplicate_event_ids"] = main_duplicates
    if edge_gated:
        forecast["main_rejections"] = main_rejections
    forecast["skipped"] = forecast.get("unmatched", []) + skipped
    return forecast


# NBA total versions whose served mean takes the player-availability heuristic (B9). v9.2 is not
# one: the v9.1 engine never fitted it, and the 2026-11-19 tests showed the served heuristic raised
# live margin MAE 11.78 -> 12.51 (quick-261123-h40). NBATotalModelV92 also zeroes it itself.
NBA_TOTAL_AVAILABILITY_VERSIONS = ("nba-total-margin-v7", "nba-total-margin-v9")


def _forecast_nba_total_slate(data_root, args_date: str, client) -> dict:
    """Price NBA totals with BasketballModel's normal-CDF score approach
    (nba-total-margin-v2), matched against the main (most-balanced)
    Polymarket alternate line per game.

    Serving follows the champion map: the champion's exact artifact is loaded and dispatched on
    its id below, so `model_promotion` promote/rollback alone moves the slate between v9 and v9.2.
    """
    from ..learned_forward import _teams
    from ..models.basketball import BasketballModel, UpcomingGame

    observed_at = utc_now()
    try:
        champion = ProductionModelRegistry.load(PROJECT_ROOT).champion("NBA", "total")
    except (FileNotFoundError, OSError, KeyError, TypeError, ValueError):
        champion = None
    model_version = champion.model_id if champion and champion.available else "nba-total-margin-v3"
    anchor_v10 = _nba_anchor_v10_is_routed("total")
    underlying: dict[str, Any] | None = None
    if anchor_v10:
        # Operator override 2026-11-28: the anchor serves. It never falls back to an older engine.
        model_version = NBA_ANCHOR_V10_VERSION
        if champion is None or not champion.available or champion.model_id != model_version:
            artifact, artifact_error = (
                None,
                f"{model_version} is the routed NBA total champion but unavailable",
            )
        else:
            artifact, underlying, artifact_error = nba_anchor_v10_serving_artifacts(
                "total", _load_exact_artifact_contract
            )
    else:
        artifact, artifact_error = _load_exact_artifact_contract(model_version)
        if artifact is None and model_version != "nba-total-margin-v2":
            model_version = "nba-total-margin-v2"
            artifact, artifact_error = _load_exact_artifact_contract(model_version)
    if artifact is None:
        return {
            "status": "blocked",
            "reason": artifact_error,
            "sport": "nba_total",
            "model_version": model_version,
            "game_date": args_date,
            "scheduled_games": 0,
            "market_candidates": 0,
            "priced_contracts": [],
            "unmatched": [],
            "observed_at_utc": observed_at.isoformat(),
        }
    model_artifact_hash = str(artifact["artifact_hash"])
    model_qualified = (
        artifact.get("qualification", {}).get("qualified") is True
        and champion is not None
        and getattr(champion, "evidence_status", None) == "predictively_qualified"
    )
    offseason_gap_days = artifact.get("offseason_gap_days")
    if offseason_gap_days is not None:
        offseason_gap_days = float(offseason_gap_days)
    offseason_retention = float(artifact.get("offseason_retention", 0.50))
    isolate_postseason = bool(artifact.get("isolate_postseason", False))
    possession_model = bool(artifact.get("possession_model", False))
    b2b_pace_drag = float(artifact.get("b2b_pace_drag", 0.0))
    dynamic_matchup_pace = bool(artifact.get("dynamic_matchup_pace", False))
    schedule_density_drag = bool(artifact.get("schedule_density_drag", False))
    overtime_risk_adjustment = bool(artifact.get("overtime_risk_adjustment", False))

    # Lazy for the same reason as the spread slate: only the pre-v6 fallback uses it.
    legacy_model = partial(
        BasketballModel,
        sport="nba",
        version=model_version,
        margin_sd=float(artifact.get("margin_sd", 12.0)),
        total_sd=float(artifact.get("total_sd", 18.2)),
        league="NBA",
        trend_total_weight=float(artifact.get("trend_total_weight", 0.85)),
        team_total_weight=float(artifact.get("team_total_weight", 0.15)),
        offseason_gap_days=offseason_gap_days,
        offseason_retention=offseason_retention,
        isolate_postseason=isolate_postseason,
        possession_model=possession_model,
        b2b_pace_drag=b2b_pace_drag,
        dynamic_matchup_pace=dynamic_matchup_pace,
        schedule_density_drag=schedule_density_drag,
        overtime_risk_adjustment=overtime_risk_adjustment,
    )
    store = FeatureStore(data_root)
    history = store.games_before("nba", args_date)

    scoreboard = client.scoreboard("NBA", args_date)
    events = scoreboard.get("events", [])

    snapshot_path = Path(data_root) / "odds" / "nba" / args_date / "polymarket_snapshots.jsonl"
    snapshot_rows = _read_polymarket_snapshot_rows(snapshot_path)
    snapshot_rows = _quotes_known_at(snapshot_rows, observed_at)
    total_rows = [
        row
        for row in snapshot_rows
        if row.get("market_type") in ("total", "over_under")
        or "total" in str(row.get("market_slug", "")).lower()
        or "over" in str(row.get("market_slug", "")).lower()
    ]

    upcoming: list[UpcomingGame] = []
    market_by_event_id: dict[str, dict] = {}
    availability_diagnostics: dict[str, dict[str, float | bool]] = {}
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
                _nba_team_matches(away_team, str(row.get("team") or ""))
                or _nba_team_matches(home_team, str(row.get("team") or ""))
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
            and _nba_same_start_minute(str(row.get("event_start_utc") or ""), str(event["date"]))
        ]
        market = _select_nba_total_market(candidates, as_of=observed_at)
        if market is None:
            unmatched.append({"event_id": event_id, "reason": "no matched total market"})
            continue
        try:
            t_line = float(market["line"])
        except (KeyError, TypeError, ValueError):
            continue

        from ..features.nba_player_availability import compute_nba_matchup_availability

        avail = compute_nba_matchup_availability(data_root, home_team, away_team, observed_at=observed_at)
        availability_diagnostics[event_id] = {
            "estimated_margin_adjustment": float(avail.get("availability_points_gap", 0.0)),
            "estimated_total_adjustment": float(avail.get("availability_total_loss", 0.0)),
            "applied_to_qualified_model": bool(model_version in NBA_TOTAL_AVAILABILITY_VERSIONS),
        }
        upcoming.append(
            UpcomingGame(
                event_id=event_id,
                event_start_utc=str(event["date"]),
                away_team=away_team,
                home_team=home_team,
                total_line=t_line,
                neutral_site=_nfl_is_neutral_site(event),
                availability_points_gap=(
                    float(avail.get("availability_points_gap", 0.0))
                    if model_version in NBA_TOTAL_AVAILABILITY_VERSIONS
                    else 0.0
                ),
                availability_total_loss=(
                    float(avail.get("availability_total_loss", 0.0))
                    if model_version in NBA_TOTAL_AVAILABILITY_VERSIONS
                    else 0.0
                ),
                league="NBA",
            )
        )
        market_by_event_id[event_id] = market

    if anchor_v10 and underlying is not None:
        # The anchor's own pricing happens in the logger; here only the underlying engine's mean per game.
        predictions = [
            p
            for p in nba_anchor_v10_engine(underlying).predict_games(
                history, upcoming, season_types=_nba_season_types(events)
            )
            if p.market_type == "total"
        ]
        return nba_anchor_v10_serving_slate(
            "total",
            predictions=predictions,
            market_by_event_id=market_by_event_id,
            events=events,
            args_date=args_date,
            observed_at=observed_at,
            unmatched=unmatched,
            underlying=underlying,
        )

    if model_version == NBA_TOTAL_V92_VERSION:
        # Season types come from the scoreboard (schedule information known before tip); without
        # them the B7 playoff total offset would be silently off.
        total_predict = partial(
            NBATotalModelV92.from_artifact(artifact).predict_totals, season_types=_nba_season_types(events)
        )
    elif model_version == "nba-total-margin-v9":
        from ..models.nba_v9 import NBATotalModelV9

        total_predict = NBATotalModelV9.from_artifact(artifact).predict_totals
    elif model_version == "nba-total-margin-v7":
        from ..models.nba_v7 import NBATotalModelV7

        total_predict = NBATotalModelV7.from_artifact(artifact).predict_totals
    elif model_version == "nba-total-margin-v6":
        from ..models.nba_total_v6 import NBATotalModelV6

        total_predict = NBATotalModelV6.from_artifact(artifact).predict_totals
    else:
        total_predict = legacy_model().predict_games
    predictions = [p for p in total_predict(history, upcoming) if p.market_type == "total"]

    upcoming_by_event_id = {game.event_id: game for game in upcoming}
    component_trend = None
    pre_availability_means: dict[str, float] = {}
    if predictions:
        try:
            component_trend = _nba_trend_engine(artifact, history)
            if model_version in NBA_TOTAL_AVAILABILITY_VERSIONS:
                pre_availability_means = _nba_pre_availability_means(total_predict, history, upcoming)
            else:
                # Availability is not applied to these versions: the served mean is it.
                pre_availability_means = {
                    str(p.event_id): float(p.inference_inputs["mean"])
                    for p in predictions
                    if p.inference_inputs is not None
                }
        except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError):
            logger.warning("NBA total decision components unavailable", exc_info=True)

    from ..calibration_pipeline import load_serving_calibrator

    # Serving transforms go through the same guard every other serving path
    # uses (own-model fit provenance, MIN_SERVING_SAMPLE, OOF improvement).
    # The bare loader this replaced applied a Beta artifact fitted on 125
    # v2-v7 picks but labelled v9 from 2026-11-11T01:32Z, pushing every served
    # total to 35-46% and blacking out Main totals until the nightly pipeline
    # happened to overwrite the file (MODEL_REVIEW_2026-11-11, NBA addendum).
    calibrator, calibration_decision = load_serving_calibrator(
        model_version,
        "total",
        roots=(Path(data_root) / "calibration", PROJECT_ROOT / "data" / "calibration"),
    )

    priced_contracts = []
    for prediction in predictions:
        market = market_by_event_id[prediction.event_id]
        market_lineage = market.get("_lineage")
        over_prob = prediction.probability("over")
        if over_prob >= 0.5:
            selection, raw_prob = "over", over_prob
            ask = market["long"]["ask"]
            line = float(market["line"])
        else:
            selection, raw_prob = "under", 1 - over_prob
            ask = market["short"]["ask"]
            line = float(market["line"])
        if ask is None or not 0 < float(ask) < 1:
            continue

        if calibrator is not None:
            model_probability = float(calibrator.transform(raw_prob))
        else:
            model_probability = raw_prob

        cal_meta = getattr(calibrator, "metadata", None) if calibrator else None
        cal_method = cal_meta.calibration_method if cal_meta else "total_normal"
        cal_version = cal_meta.calibration_version if cal_meta else model_version
        cal_hash = cal_meta.artifact_hash if cal_meta else model_artifact_hash

        from ..scalar_artifact_replay import build_snapshot as build_scalar_snapshot

        components = _nba_decision_components(
            history=history,
            prediction=prediction,
            upcoming_game=upcoming_by_event_id.get(prediction.event_id),
            market=market,
            selection_side="long" if selection == "over" else "short",
            trend=component_trend,
            offseason_gap_days=offseason_gap_days,
            pre_availability_means=pre_availability_means,
            market_type="total",
        )
        model_snapshot = (
            build_scalar_snapshot(
                artifact,
                _nba_with_components(prediction.feature_basis, components),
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
                "model_probability_raw": round(raw_prob, 6),
                "calibration_method": cal_method,
                "calibration_version": cal_version,
                "calibration_artifact_hash": cal_hash,
                "model_uncertainty": prediction.uncertainty,
                "model_version": model_version,
                "model_artifact_hash": model_artifact_hash,
                "model_qualified": model_qualified,
                "research_availability": availability_diagnostics[prediction.event_id],
                "rationale": (
                    f"{prediction.rationale} Calibrated {raw_prob * 100:.1f}% -> {model_probability * 100:.1f}%."
                    if calibrator is not None
                    else prediction.rationale
                ),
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

    # v10 challenger inputs (v9.1 totals engine), collected after v9's contracts are final.
    try:
        anchor_v10_inputs = nba_anchor_v10_total_inputs(
            history, upcoming, predictions, market_by_event_id, events
        )
    except Exception:  # challenger inputs are best-effort by design
        logger.warning("nba-anchor-v10 total inputs unavailable", exc_info=True)
        anchor_v10_inputs = []

    return {
        "sport": "nba_total",
        "model_name": "NBA Total (composite trend/team normal CDF)",
        "model_version": model_version,
        "model_qualified": model_qualified,
        "game_date": args_date,
        "scheduled_games": len(events),
        "market_candidates": len(priced_contracts),
        "priced_contracts": priced_contracts,
        "unmatched": unmatched,
        "calibration": calibration_decision,
        "observed_at_utc": observed_at.isoformat(),
        "anchor_v10_inputs": anchor_v10_inputs,
    }


def _forecast_nba_total_sport(
    *,
    data_root,
    args_date: str,
    config: dict,
    registry,
    bans,
    main_ledger=None,
    flat_ledger=None,
) -> dict:
    """Log NBA total picks to Main (CALL only) + Flat (every candidate)."""
    forecast = _forecast_nba_total_slate(data_root, args_date, ESPNClient())
    if forecast.get("anchor_v10_serving"):
        return log_nba_anchor_v10_serving(
            forecast=forecast,
            market="total",
            data_root=data_root,
            args_date=args_date,
            config=config,
            registry=registry,
            bans=bans,
            main_ledger=main_ledger,
            flat_ledger=flat_ledger,
        )
    model_config = config.get("models", {}).get("NBA", {})
    result = _log_basketball_total_picks(
        league=League.NBA,
        forecast=forecast,
        tag="nba_total",
        risks="Point-in-time composite trend + team rolling total-normal model.",
        nba_rules=True,
        min_edge=float(model_config.get("min_edge", 0.05)),
        max_disagreement=float(config["project"]["maximum_unreviewed_market_disagreement"]),
        feature_schema_version=None,
        config=config,
        registry=registry,
        bans=bans,
        main_ledger=main_ledger,
        flat_ledger=flat_ledger,
    )
    return _with_nba_anchor_v10(
        result,
        "total",
        data_root=data_root,
        args_date=args_date,
        config=config,
        registry=registry,
        bans=bans,
        flat_ledger=flat_ledger,
    )


def _snapshot_season_games_min(snapshot: Any, default: int = 15) -> int:
    """Smaller team's current-season games, read from the stored model input snapshot.

    build_snapshot stores the engine inputs under ``features``; the Over floor used to read
    a ``feature_basis`` key that never exists, so it always saw the default and never fired
    (NBA review 2026-11-20, B2). The true current-season count is preferred over the v9
    engine's ``current_season_games_min``, which counts lifetime rows (B1). This runs above
    the Flat append inside a try that only catches ValueError, so it must never raise:
    unreadable values fall through to the default.
    """
    features = snapshot.get("features") if isinstance(snapshot, dict) else None
    if not isinstance(features, dict):
        return default
    for key in ("current_season_games_played_min", "current_season_games_min"):
        value = features.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            return int(value)
        except (OverflowError, TypeError, ValueError):
            continue
    return default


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


def _forecast_nfl_spread_slate(
    data_root,
    args_date: str,
    client,
    *,
    observed_at: datetime | None = None,
    max_input_age_hours: float = 12.0,
) -> dict:
    """Price NFL spreads using vintaged-input v6 research challenger."""
    from ..features.base import FeatureStore
    from ..features.nfl_qb_oline import check_nfl_qb_injury_status
    from ..learned_forward import _team_matches, _teams
    from ..models.nfl_structural_v5 import NFLStructuralV5Engine
    from ..scalar_artifact_replay import build_snapshot as build_scalar_snapshot

    observed_at = observed_at or utc_now()
    injury_entries, injury_source = _load_nfl_injuries_known_at(data_root, observed_at)
    model_version = _nfl_serving_model_version("spread")
    serving_calibrator = _nfl_serving_calibrator(model_version, "spread", data_root)
    artifact, artifact_error = _load_exact_artifact_contract(model_version)
    if artifact is None:
        return {
            "status": "blocked",
            "reason": artifact_error,
            "sport": "nfl_spread",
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
    margin_sd = float(artifact.get("margin_sd", 13.8))
    engine = NFLStructuralV5Engine(spread_sd=margin_sd)

    store = FeatureStore(data_root)
    history = store.games_before("nfl", args_date)
    team_last_date, _ = _nfl_situational_features(history)
    efficiency_store = NFLEfficiencyStore.get_default(data_root, observed_at=observed_at)

    scoreboard = client.scoreboard("NFL", args_date)
    events = scoreboard.get("events", [])

    snapshot_path = Path(data_root) / "odds" / "nfl" / args_date / "polymarket_snapshots.jsonl"
    snapshot_rows = _read_polymarket_snapshot_rows(snapshot_path)
    spread_rows = _quotes_known_at(
        [
            row
            for row in snapshot_rows
            if row.get("market_type") == "spread" or "spread" in str(row.get("market_slug", "")).lower()
        ],
        observed_at,
    )

    priced_contracts = []
    moneyline_shadow_inputs: list[dict[str, Any]] = []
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
            for row in spread_rows
            if (
                _team_matches(away_team, str(row.get("team") or ""))
                or _team_matches(home_team, str(row.get("team") or ""))
            )
            and str(row.get("event_start_utc") or "")[:16] == str(event["date"])[:16]
        ]
        comp = (event.get("competitions") or [{}])[0]
        odds_list = comp.get("odds") or []
        first_odds: dict[str, Any] = odds_list[0] if odds_list else {}
        # Sportsbook consensus (opener + current two-sided prices) is recorded on every
        # row, Polymarket-priced or not: it is the reference price CLV is measured
        # against, the opener is the only line public models have beaten (see
        # docs/NFL_LOSS_INVESTIGATION_2026-11-12.md §7), and it anchors which
        # Polymarket rung counts as the main line.
        consensus_record = parse_espn_consensus(event)
        market = _select_nfl_spread_market(
            candidates,
            reference_line=(consensus_record or {}).get("spread_home_line"),
            row_line=lambda row, _away=away_team: (
                -float(row["line"])
                if _team_matches(_away, str(row.get("team") or ""))
                else float(row["line"])
            ),
        )
        if market is None:
            espn_spread = first_odds.get("spread")
            if espn_spread is None:
                unmatched.append({"event_id": event_id, "reason": "no matched spread market"})
                continue
            try:
                spread_home_line = float(espn_spread)
            except (ValueError, TypeError):
                unmatched.append({"event_id": event_id, "reason": "invalid espn spread line"})
                continue
            anchor_team = home_team
            anchor_line = spread_home_line
            anchor_is_away = False
            market_lineage = None
            sportsbook = "espn_consensus"
            market_slug = f"nfl-spread-{event_id}"
        else:
            market_lineage = market.get("_lineage")
            anchor_team = str(market.get("team") or "")
            anchor_line = float(market["line"])
            anchor_is_away = _team_matches(away_team, anchor_team)
            spread_home_line = -anchor_line if anchor_is_away else anchor_line
            sportsbook = "polymarket_us"
            market_slug = str(market.get("market_slug"))

        is_neutral_site = _nfl_is_neutral_site(event)
        is_dome, wind_mph, temperature_f = _nfl_venue_weather(event)
        is_division_game = _nfl_is_division_game(home_team, away_team)
        # Operator decision 2026-11-11: consensus-priced contracts stay Main-eligible, but
        # the row must say so -- a de-vigged sportsbook number is not an executable ask,
        # and CLV/PnL against it means something different.
        quote_provenance = (
            "polymarket_executable_ask" if sportsbook == "polymarket_us" else "espn_consensus_indicative"
        )
        quote_note = (
            ""
            if sportsbook == "polymarket_us"
            else " Priced off ESPN sportsbook consensus (no Polymarket market matched); not an executable CLOB ask."
        )

        event_date = start.astimezone(EASTERN).date()
        h_last = team_last_date.get(home_team)
        a_last = team_last_date.get(away_team)
        home_rest_days = max(4, min(14, (event_date - h_last).days)) if h_last else 7
        away_rest_days = max(4, min(14, (event_date - a_last).days)) if a_last else 7

        projected_qbs = cast(
            "dict[str, Any]", (efficiency_store.source_manifest or {}).get("projected_qbs") or {}
        )
        qb_updates = cast(
            "dict[str, Any]", (efficiency_store.source_manifest or {}).get("projected_qb_updated_utc") or {}
        )
        h_qb = projected_qbs.get(normalize_nfl_team_code(home_team))
        a_qb = projected_qbs.get(normalize_nfl_team_code(away_team))
        h_qb_update = qb_updates.get(normalize_nfl_team_code(home_team))
        a_qb_update = qb_updates.get(normalize_nfl_team_code(away_team))

        _, _h_stat, h_qb_pen = check_nfl_qb_injury_status(home_team, h_qb or "", injury_entries)
        _, _a_stat, a_qb_pen = check_nfl_qb_injury_status(away_team, a_qb or "", injury_entries)

        try:
            eff = efficiency_store.get_matchup_efficiency(
                home_team=home_team,
                away_team=away_team,
                as_of_date=start,
                home_qb=h_qb,
                away_qb=a_qb,
            )
        except NFLEfficiencyInputError as exc:
            # Fail closed (NO_CALL): without real efficiency inputs the engine would
            # price every game off the market anchor alone while labelling it a model call.
            unmatched.append({"event_id": event_id, "reason": f"nfl_efficiency_inputs_unavailable: {exc}"})
            continue

        h_qb_tier_adj = eff.home_qb_tier_adj - h_qb_pen
        a_qb_tier_adj = eff.away_qb_tier_adj - a_qb_pen
        input_qualified = (
            eff.home_prior_games > 0
            and eff.away_prior_games > 0
            and efficiency_store.covers_last_game(home_team, h_last)
            and efficiency_store.covers_last_game(away_team, a_last)
            and bool(h_qb and a_qb)
            and _nfl_inputs_fresh(
                qb_update_utc=h_qb_update,
                last_game_date=h_last,
                injury_observed_utc=(injury_source or {}).get("observed_at_utc"),
                observed_at=observed_at,
                max_age_hours=max_input_age_hours,
            )
            and _nfl_inputs_fresh(
                qb_update_utc=a_qb_update,
                last_game_date=a_last,
                injury_observed_utc=(injury_source or {}).get("observed_at_utc"),
                observed_at=observed_at,
                max_age_hours=max_input_age_hours,
            )
            and _h_stat not in ("Out", "IR")
            and _a_stat not in ("Out", "IR")
        )

        fc: Any
        if model_version in NFL_SPREAD_V7_FAMILY:
            from ..models.nfl_spread_v7 import NFLSpreadModelV7

            spread_v7 = NFLSpreadModelV7.from_artifact(artifact)
            fc = spread_v7.forecast_spread(
                home_team=home_team,
                away_team=away_team,
                home_off_epa=eff.home_off_epa,
                home_def_epa=eff.home_def_epa,
                away_off_epa=eff.away_off_epa,
                away_def_epa=eff.away_def_epa,
                home_pass_epa=eff.home_pass_epa,
                home_rush_epa=eff.home_rush_epa,
                away_pass_epa=eff.away_pass_epa,
                away_rush_epa=eff.away_rush_epa,
                home_def_pass_epa=eff.home_def_pass_epa,
                home_def_rush_epa=eff.home_def_rush_epa,
                away_def_pass_epa=eff.away_def_pass_epa,
                away_def_rush_epa=eff.away_def_rush_epa,
                home_pressure_disparity=eff.home_pressure_disparity,
                away_pressure_disparity=eff.away_pressure_disparity,
                home_qb_tier_adj=h_qb_tier_adj,
                away_qb_tier_adj=a_qb_tier_adj,
                home_first_down_rate=eff.home_first_down_rate,
                away_first_down_rate=eff.away_first_down_rate,
                home_def_first_down_rate=eff.home_def_first_down_rate,
                away_def_first_down_rate=eff.away_def_first_down_rate,
                home_turnover_luck=eff.home_turnover_luck,
                away_turnover_luck=eff.away_turnover_luck,
                home_rest_days=home_rest_days,
                away_rest_days=away_rest_days,
                spread_home_line=spread_home_line,
                is_neutral_site=is_neutral_site,
            )
        elif model_version == "nfl-spread-structural-v6":
            from ..models.nfl_spread_v6 import NFLSpreadModelV6

            spread_v6 = NFLSpreadModelV6.from_artifact(artifact)
            fc = spread_v6.forecast_spread(
                home_team=home_team,
                away_team=away_team,
                home_off_epa=eff.home_off_epa,
                home_def_epa=eff.home_def_epa,
                away_off_epa=eff.away_off_epa,
                away_def_epa=eff.away_def_epa,
                home_pass_epa=eff.home_pass_epa,
                home_rush_epa=eff.home_rush_epa,
                away_pass_epa=eff.away_pass_epa,
                away_rush_epa=eff.away_rush_epa,
                home_def_pass_epa=eff.home_def_pass_epa,
                home_def_rush_epa=eff.home_def_rush_epa,
                away_def_pass_epa=eff.away_def_pass_epa,
                away_def_rush_epa=eff.away_def_rush_epa,
                home_pressure_disparity=eff.home_pressure_disparity,
                away_pressure_disparity=eff.away_pressure_disparity,
                home_qb_tier_adj=h_qb_tier_adj,
                away_qb_tier_adj=a_qb_tier_adj,
                home_rest_days=home_rest_days,
                away_rest_days=away_rest_days,
                spread_home_line=spread_home_line,
                is_neutral_site=is_neutral_site,
            )
        else:
            fc = engine.forecast_game(
                home_team=home_team,
                away_team=away_team,
                home_off_epa=eff.home_off_epa,
                home_def_epa=eff.home_def_epa,
                away_off_epa=eff.away_off_epa,
                away_def_epa=eff.away_def_epa,
                home_qb_tier_adj=h_qb_tier_adj,
                away_qb_tier_adj=a_qb_tier_adj,
                wind_mph=wind_mph,
                temperature_f=temperature_f,
                is_dome=is_dome,
                home_rest_days=home_rest_days,
                away_rest_days=away_rest_days,
                spread_home_line=spread_home_line,
                is_neutral_site=is_neutral_site,
            )

        # Captured before the spread-ask check on purpose: a game with no spread ask
        # still has a margin, and the moneyline challenger prices off that margin.
        shadow_input = moneyline_shadow_input(
            event_id=event_id,
            event_start_utc=str(event["date"]),
            home_team=home_team,
            away_team=away_team,
            forecast=fc,
            spread_home_line=spread_home_line,
            input_qualified=input_qualified,
            parent_model_version=model_version,
        )
        if shadow_input is not None:
            moneyline_shadow_inputs.append(shadow_input)

        cover_prob = fc.prob_away_cover if anchor_is_away else fc.prob_home_cover
        if cover_prob >= 0.5:
            selection = "away" if anchor_is_away else "home"
            model_probability = cover_prob
            if market is not None:
                ask = market["long"]["ask"]
            else:
                ask = _espn_spread_no_vig_ask(first_odds, selection)
            line = anchor_line
        else:
            selection = "home" if anchor_is_away else "away"
            model_probability = 1.0 - cover_prob
            if market is not None:
                ask = market["short"]["ask"]
            else:
                ask = _espn_spread_no_vig_ask(first_odds, selection)
            line = -anchor_line

        if ask is None or not 0 < float(ask) < 1:
            continue

        consensus_probability, consensus_line = consensus_for_selection(consensus_record, "spread", selection)
        inference_inputs = {
            "mean": fc.projected_margin_home,
            # The v7 engine widens margin_sd 1.25x on |line| >= 8. The replay recomputes
            # the probability from THIS sd, so storing the artifact's base sd made every
            # heavy-line candidate fail validate() (scalar_replay_probability_mismatch)
            # and vanish into `skipped` with no log line (2026-11-11).
            "sd": getattr(fc, "effective_sd", margin_sd),
            "line": -spread_home_line,
        }
        feature_basis = {
            "home_team": home_team,
            "away_team": away_team,
            "spread_home_line": spread_home_line,
            "home_qb": h_qb or "Unknown",
            "away_qb": a_qb or "Unknown",
            "home_rest_days": home_rest_days,
            "away_rest_days": away_rest_days,
            "is_dome": is_dome,
            "is_division_game": is_division_game,
            "efficiency_source": efficiency_store.source_manifest,
            "injury_source": injury_source,
            "input_qualified": input_qualified,
            "quote_provenance": quote_provenance,
            "consensus_provider": (consensus_record or {}).get("provider"),
            "consensus_spread_home_line_open": (consensus_record or {}).get("spread_home_line_open"),
            "consensus_spread_home_line": (consensus_record or {}).get("spread_home_line"),
        }
        model_snapshot = build_scalar_snapshot(
            artifact,
            feature_basis,
            inference_inputs,
            event_id=event_id,
            event_start_utc=str(event["date"]),
            observed_at_utc=observed_at.isoformat(),
        )

        served_probability, calibration_method, calibration_version, calibration_artifact_hash = (
            _apply_serving_calibrator(
                model_probability,
                serving_calibrator,
                default_method="margin_normal",
                model_version=model_version,
                model_artifact_hash=model_artifact_hash,
            )
        )
        priced_contracts.append(
            {
                "event_id": event_id,
                "event_start_utc": str(event["date"]),
                "away_team": away_team,
                "home_team": home_team,
                "market_type": "spread",
                "selection": selection,
                "line": line,
                "executable_ask": float(ask),
                "decision_consensus_probability": consensus_probability,
                "decision_consensus_line": consensus_line,
                "sportsbook": sportsbook,
                "model_probability": round(served_probability, 6),
                "model_probability_raw": round(model_probability, 6),
                "calibration_method": calibration_method,
                "calibration_version": calibration_version,
                "calibration_artifact_hash": calibration_artifact_hash,
                "model_uncertainty": 0.08,
                "model_version": model_version,
                "model_artifact_hash": model_artifact_hash,
                "model_qualified": model_qualified and input_qualified,
                "rationale": (
                    f"NFL spread projection ({model_version}). Projected margin {fc.projected_margin_home:+.1f} "
                    f"(Rest: {home_rest_days}v{away_rest_days}d, Dome: {is_dome}).{quote_note}"
                ),
                "joint_packet_quote": (
                    {
                        "line": anchor_line,
                        "anchor_team": anchor_team,
                        "long_ask": market["long"].get("ask"),
                        "short_ask": market["short"].get("ask"),
                        "lineage": market_lineage,
                    }
                    if market is not None and market_lineage is not None
                    else None
                ),
                "market_slug": market_slug,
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
        "sport": "nfl_spread",
        "model_name": f"NFL Spread ({model_version})",
        "model_version": model_version,
        "model_qualified": model_qualified
        and bool(priced_contracts)
        and all(row["model_qualified"] for row in priced_contracts),
        "qualified_contracts": sum(bool(row["model_qualified"]) for row in priced_contracts),
        "game_date": args_date,
        "scheduled_games": len(events),
        "event_roster": [
            {"event_id": str(event["id"]), "event_start_utc": str(event["date"])}
            for event in events
            if event.get("id") and event.get("date")
        ],
        "market_candidates": len(priced_contracts),
        "priced_contracts": priced_contracts,
        "moneyline_shadow_inputs": moneyline_shadow_inputs,
        "unmatched": unmatched,
        "observed_at_utc": observed_at.isoformat(),
    }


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
                    or not _is_registered_serving_model(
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


def _forecast_nfl_total_slate(
    data_root,
    args_date: str,
    client,
    *,
    observed_at: datetime | None = None,
    max_input_age_hours: float = 12.0,
) -> dict:
    """Price NFL totals using vintaged-input v6 research challenger."""

    from ..features.base import FeatureStore
    from ..features.nfl_qb_oline import check_nfl_qb_injury_status
    from ..learned_forward import _team_matches, _teams
    from ..models.nfl_structural_v5 import NFLStructuralV5Engine
    from ..scalar_artifact_replay import build_snapshot as build_scalar_snapshot

    observed_at = observed_at or utc_now()
    injury_entries, injury_source = _load_nfl_injuries_known_at(data_root, observed_at)
    model_version = _nfl_serving_model_version("total")
    serving_calibrator = _nfl_serving_calibrator(model_version, "total", data_root)
    artifact, artifact_error = _load_exact_artifact_contract(model_version)
    if artifact is None:
        return {
            "status": "blocked",
            "reason": artifact_error,
            "sport": "nfl_total",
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
    total_sd = float(artifact.get("total_sd", 14.2))
    league_avg_total = float(artifact.get("league_avg_total", 45.5))
    engine = NFLStructuralV5Engine(total_sd=total_sd, league_avg_total=league_avg_total)

    store = FeatureStore(data_root)
    history = store.games_before("nfl", args_date)
    team_last_date, _ = _nfl_situational_features(history)
    efficiency_store = NFLEfficiencyStore.get_default(data_root, observed_at=observed_at)

    scoreboard = client.scoreboard("NFL", args_date)
    events = scoreboard.get("events", [])

    snapshot_path = Path(data_root) / "odds" / "nfl" / args_date / "polymarket_snapshots.jsonl"
    snapshot_rows = _read_polymarket_snapshot_rows(snapshot_path)
    total_rows = _quotes_known_at(
        [
            row
            for row in snapshot_rows
            if row.get("market_type") in ("total", "over_under")
            or "total" in str(row.get("market_slug", "")).lower()
            or "over" in str(row.get("market_slug", "")).lower()
        ],
        observed_at,
    )

    priced_contracts = []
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
                or any(
                    w in str(row.get("event_title") or "").casefold()
                    or w in str(row.get("event_slug") or "").casefold()
                    or w in str(row.get("market_slug") or "").casefold()
                    for w in [w for w in away_team.casefold().split() if len(w) > 2]
                )
            )
            and str(row.get("event_start_utc") or "")[:16] == str(event["date"])[:16]
        ]
        comp = (event.get("competitions") or [{}])[0]
        odds_list = comp.get("odds") or []
        first_odds: dict[str, Any] = odds_list[0] if odds_list else {}
        consensus_record = parse_espn_consensus(event)
        market = _select_nfl_total_market(
            candidates, reference_line=(consensus_record or {}).get("total_line")
        )
        if market is None:
            espn_total = first_odds.get("overUnder")
            if espn_total is None:
                unmatched.append({"event_id": event_id, "reason": "no matched total market"})
                continue
            try:
                t_line = float(espn_total)
            except (ValueError, TypeError):
                unmatched.append({"event_id": event_id, "reason": "invalid espn overUnder"})
                continue
            market_lineage = None
            sportsbook = "espn_consensus"
            market_slug = f"nfl-total-{event_id}"
        else:
            try:
                t_line = float(market["line"])
            except (KeyError, TypeError, ValueError):
                continue
            market_lineage = market.get("_lineage")
            sportsbook = "polymarket_us"
            market_slug = str(market.get("market_slug"))

        is_neutral_site = _nfl_is_neutral_site(event)
        espn_dome, _, _ = _nfl_venue_weather(event)  # ESPN carries the roof flag only, no wind/temp
        weather_evidence: dict[str, Any] = {}
        w_temp, w_wind, w_precip, venue_dome = resolve_nfl_game_weather(
            data_root,
            home_team,
            args_date,
            event_start_utc=str(event["date"]),
            observed_at_utc=observed_at.isoformat(),
            provenance_out=weather_evidence,
            is_neutral_site=is_neutral_site,
        )
        is_dome = bool(venue_dome or espn_dome)
        # Only a hash-verified Open-Meteo forecast captured before the decision time counts.
        # Until 2026-11-11 a 5 mph / 65F placeholder stood in for every outdoor game and was
        # indistinguishable from a reading, so the engine's wind/cold terms never fired.
        weather_verified = is_dome or None not in (w_temp, w_wind)
        wind_mph = (0.0 if is_dome else w_wind) if weather_verified else None
        temperature_f = (70.0 if is_dome else w_temp) if weather_verified else None
        is_division_game = _nfl_is_division_game(home_team, away_team)
        # Operator decision 2026-11-11: consensus-priced contracts stay Main-eligible, but
        # the row must say so -- a de-vigged sportsbook number is not an executable ask,
        # and CLV/PnL against it means something different.
        quote_provenance = (
            "polymarket_executable_ask" if sportsbook == "polymarket_us" else "espn_consensus_indicative"
        )
        quote_note = (
            ""
            if sportsbook == "polymarket_us"
            else " Priced off ESPN sportsbook consensus (no Polymarket market matched); not an executable CLOB ask."
        )

        event_date = start.astimezone(EASTERN).date()
        h_last = team_last_date.get(home_team)
        a_last = team_last_date.get(away_team)
        home_rest_days = max(4, min(14, (event_date - h_last).days)) if h_last else 7
        away_rest_days = max(4, min(14, (event_date - a_last).days)) if a_last else 7

        projected_qbs = cast(
            "dict[str, Any]", (efficiency_store.source_manifest or {}).get("projected_qbs") or {}
        )
        qb_updates = cast(
            "dict[str, Any]", (efficiency_store.source_manifest or {}).get("projected_qb_updated_utc") or {}
        )
        h_qb = projected_qbs.get(normalize_nfl_team_code(home_team))
        a_qb = projected_qbs.get(normalize_nfl_team_code(away_team))
        h_qb_update = qb_updates.get(normalize_nfl_team_code(home_team))
        a_qb_update = qb_updates.get(normalize_nfl_team_code(away_team))

        _, _h_stat, h_qb_pen = check_nfl_qb_injury_status(home_team, h_qb or "", injury_entries)
        _, _a_stat, a_qb_pen = check_nfl_qb_injury_status(away_team, a_qb or "", injury_entries)

        try:
            eff = efficiency_store.get_matchup_efficiency(
                home_team=home_team,
                away_team=away_team,
                as_of_date=start,
                home_qb=h_qb,
                away_qb=a_qb,
            )
        except NFLEfficiencyInputError as exc:
            # Fail closed (NO_CALL): without real efficiency inputs the engine would
            # price every game off the market anchor alone while labelling it a model call.
            unmatched.append({"event_id": event_id, "reason": f"nfl_efficiency_inputs_unavailable: {exc}"})
            continue

        h_qb_tier_adj = eff.home_qb_tier_adj - h_qb_pen
        a_qb_tier_adj = eff.away_qb_tier_adj - a_qb_pen
        input_qualified = (
            eff.home_prior_games > 0
            and eff.away_prior_games > 0
            and efficiency_store.covers_last_game(home_team, h_last)
            and efficiency_store.covers_last_game(away_team, a_last)
            and bool(h_qb and a_qb)
            and _nfl_inputs_fresh(
                qb_update_utc=h_qb_update,
                last_game_date=h_last,
                injury_observed_utc=(injury_source or {}).get("observed_at_utc"),
                observed_at=observed_at,
                max_age_hours=max_input_age_hours,
            )
            and _nfl_inputs_fresh(
                qb_update_utc=a_qb_update,
                last_game_date=a_last,
                injury_observed_utc=(injury_source or {}).get("observed_at_utc"),
                observed_at=observed_at,
                max_age_hours=max_input_age_hours,
            )
            and _h_stat not in ("Out", "IR")
            and _a_stat not in ("Out", "IR")
        )

        fc: Any
        if model_version in NFL_TOTAL_V7_FAMILY:
            from ..models.nfl_total_v7 import NFLTotalModelV7

            total_v7 = NFLTotalModelV7.from_artifact(artifact)
            tot_pass_epa = (eff.home_pass_epa + eff.away_def_pass_epa) + (
                eff.away_pass_epa + eff.home_def_pass_epa
            )
            tot_rush_epa = (eff.home_rush_epa - eff.away_def_rush_epa) + (
                eff.away_rush_epa - eff.home_def_rush_epa
            )
            fc = total_v7.forecast_total(
                home_team=home_team,
                away_team=away_team,
                home_off_epa=eff.home_off_epa,
                away_off_epa=eff.away_off_epa,
                home_def_epa=eff.home_def_epa,
                away_def_epa=eff.away_def_epa,
                home_pace=eff.home_pace,
                away_pace=eff.away_pace,
                total_pass_epa=tot_pass_epa,
                total_rush_epa=tot_rush_epa,
                wind_mph=wind_mph,
                temperature_f=temperature_f,
                is_dome=is_dome,
                total_line=t_line,
                home_qb_tier_adj=h_qb_tier_adj,
                away_qb_tier_adj=a_qb_tier_adj,
                home_explosive_rate=eff.home_explosive_rate,
                away_explosive_rate=eff.away_explosive_rate,
                home_def_explosive_rate=eff.home_def_explosive_rate,
                away_def_explosive_rate=eff.away_def_explosive_rate,
                home_rz_td_rate=eff.home_rz_td_rate,
                away_rz_td_rate=eff.away_rz_td_rate,
                home_def_rz_td_rate=eff.home_def_rz_td_rate,
                away_def_rz_td_rate=eff.away_def_rz_td_rate,
                home_pass_ratio=eff.home_pass_ratio,
                away_pass_ratio=eff.away_pass_ratio,
            )
        elif model_version == "nfl-total-structural-v6":
            from ..models.nfl_total_v6 import NFLTotalModelV6

            total_v6 = NFLTotalModelV6.from_artifact(artifact)
            tot_pass_epa = (eff.home_pass_epa + eff.away_def_pass_epa) + (
                eff.away_pass_epa + eff.home_def_pass_epa
            )
            tot_rush_epa = (eff.home_rush_epa - eff.away_def_rush_epa) + (
                eff.away_rush_epa - eff.home_def_rush_epa
            )
            fc = total_v6.forecast_total(
                home_team=home_team,
                away_team=away_team,
                home_off_epa=eff.home_off_epa,
                home_def_epa=eff.home_def_epa,
                away_off_epa=eff.away_off_epa,
                away_def_epa=eff.away_def_epa,
                home_pace=eff.home_pace,
                away_pace=eff.away_pace,
                total_pass_epa=tot_pass_epa,
                total_rush_epa=tot_rush_epa,
                wind_mph=wind_mph,
                temperature_f=temperature_f,
                is_dome=is_dome,
                total_line=t_line,
            )
        else:
            fc = engine.forecast_game(
                home_team=home_team,
                away_team=away_team,
                home_off_epa=eff.home_off_epa,
                home_def_epa=eff.home_def_epa,
                away_off_epa=eff.away_off_epa,
                away_def_epa=eff.away_def_epa,
                home_qb_tier_adj=h_qb_tier_adj,
                away_qb_tier_adj=a_qb_tier_adj,
                wind_mph=wind_mph if wind_mph is not None else 5.0,
                temperature_f=temperature_f if temperature_f is not None else 65.0,
                is_dome=is_dome,
                home_rest_days=home_rest_days,
                away_rest_days=away_rest_days,
                total_line=t_line,
                is_neutral_site=is_neutral_site,
            )

        over_prob = fc.prob_over
        if over_prob >= 0.5:
            selection = "over"
            model_probability = over_prob
            if market is not None:
                ask = market["long"]["ask"]
            else:
                ask = consensus_for_selection(consensus_record, "total", "over")[0] or STANDARD_LAY_ASK
            line = t_line
        else:
            selection = "under"
            model_probability = 1.0 - over_prob
            if market is not None:
                ask = market["short"]["ask"]
            else:
                ask = consensus_for_selection(consensus_record, "total", "under")[0] or STANDARD_LAY_ASK
            line = t_line

        if ask is None or not 0 < float(ask) < 1:
            continue

        consensus_probability, consensus_line = consensus_for_selection(consensus_record, "total", selection)
        inference_inputs = {
            "mean": fc.projected_total,
            "sd": total_sd,
            "line": t_line,
        }
        feature_basis = {
            "home_team": home_team,
            "away_team": away_team,
            "total_line": t_line,
            "home_qb": h_qb or "Unknown",
            "away_qb": a_qb or "Unknown",
            "home_rest_days": home_rest_days,
            "away_rest_days": away_rest_days,
            "is_dome": is_dome,
            "wind_mph": wind_mph,
            "temperature_f": temperature_f,
            "precipitation_in": w_precip if weather_verified else None,
            "weather_inputs_verified": weather_verified,
            "weather_source": weather_evidence.get("source"),
            "weather_observed_at_utc": weather_evidence.get("observed_at_utc"),
            "is_division_game": is_division_game,
            "short_week_penalty": getattr(fc, "short_week_penalty", 0.0),
            "efficiency_source": efficiency_store.source_manifest,
            "injury_source": injury_source,
            "input_qualified": input_qualified,
            "quote_provenance": quote_provenance,
            "consensus_provider": (consensus_record or {}).get("provider"),
            "consensus_total_line_open": (consensus_record or {}).get("total_line_open"),
            "consensus_total_line": (consensus_record or {}).get("total_line"),
        }
        model_snapshot = build_scalar_snapshot(
            artifact,
            feature_basis,
            inference_inputs,
            event_id=event_id,
            event_start_utc=str(event["date"]),
            observed_at_utc=observed_at.isoformat(),
        )

        short_week_pen = getattr(fc, "short_week_penalty", 0.0)
        weather_note = (
            f"{wind_mph:.0f}mph/{temperature_f:.0f}F"
            if weather_verified and wind_mph is not None and temperature_f is not None
            else "unavailable, no weather adjustment applied"
        )
        tnf_note = (
            f" TNF short-week drag: -{short_week_pen:.1f} pts ({home_rest_days}d/{away_rest_days}d rest)."
            if short_week_pen > 0
            else ""
        )
        served_probability, calibration_method, calibration_version, calibration_artifact_hash = (
            _apply_serving_calibrator(
                model_probability,
                serving_calibrator,
                default_method="total_normal",
                model_version=model_version,
                model_artifact_hash=model_artifact_hash,
            )
        )
        priced_contracts.append(
            {
                "event_id": event_id,
                "event_start_utc": str(event["date"]),
                "away_team": away_team,
                "home_team": home_team,
                "market_type": "total",
                "selection": selection,
                "line": line,
                "executable_ask": float(ask),
                "decision_consensus_probability": consensus_probability,
                "decision_consensus_line": consensus_line,
                "sportsbook": sportsbook,
                "model_probability": round(served_probability, 6),
                "model_probability_raw": round(model_probability, 6),
                "calibration_method": calibration_method,
                "calibration_version": calibration_version,
                "calibration_artifact_hash": calibration_artifact_hash,
                "model_uncertainty": 0.08,
                "model_version": model_version,
                "model_artifact_hash": model_artifact_hash,
                "model_qualified": model_qualified and input_qualified,
                "rationale": (
                    f"NFL total projection ({model_version}). Projected total {fc.projected_total:.1f} "
                    f"(Dome: {is_dome}, Weather: {weather_note}).{tnf_note}{quote_note}"
                ),
                "joint_packet_quote": (
                    {
                        "line": t_line,
                        "long_ask": market["long"].get("ask"),
                        "short_ask": market["short"].get("ask"),
                        "lineage": market_lineage,
                    }
                    if market is not None and market_lineage is not None
                    else None
                ),
                "market_slug": market_slug,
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
        "sport": "nfl_total",
        "model_name": f"NFL Total ({model_version})",
        "model_version": model_version,
        "model_qualified": model_qualified
        and bool(priced_contracts)
        and all(row["model_qualified"] for row in priced_contracts),
        "qualified_contracts": sum(bool(row["model_qualified"]) for row in priced_contracts),
        "game_date": args_date,
        "scheduled_games": len(events),
        "market_candidates": len(priced_contracts),
        "priced_contracts": priced_contracts,
        "unmatched": unmatched,
        "observed_at_utc": observed_at.isoformat(),
    }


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
                    or not _is_registered_serving_model(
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


def _forecast_learned_sport(
    sport: str,
    args_date: str,
    log: bool,
    config,
    registry=None,
    bans=None,
    ledger=None,
    *,
    maximum_data_age_hours: float | None = None,
    maximum_unreviewed_disagreement: float | None = None,
    flat_mode: bool = False,
    force: bool = False,
    research_ledger=None,
    gated_ledger=None,
    exposure_ledger=None,
    observed_at: datetime | None = None,
) -> dict:
    """Default production forecast path for audited learned moneyline models.

    exposure_ledger: which ledger's existing rows count toward exposure caps
    when sizing a pick — always the MAIN ledger (picks.xlsx) regardless of
    which ledger this candidate ends up WRITTEN to. Without this, flat mode
    computed exposure against flat_picks.xlsx's own much denser history
    (every game, not just qualified ones), so the same real-world game could
    size differently in the main vs. flat view of the identical decision —
    confusing, since main's rows are always a subset of flat's candidates.
    """
    decision_observed_at = observed_at or (
        utc_now() if not force else datetime.strptime(args_date, "%Y-%m-%d").replace(tzinfo=UTC)
    )
    if not is_sport_daily_enabled(config, sport) and not force:
        logger.info("%s is off-season in daily forecast configuration; skipping.", sport.upper())
        return {
            "sport": sport,
            "status": "off_season",
            "logged": 0,
            "candidates": [],
            "reason": "season_concluded",
            "note": f"{sport.upper()} is marked off-season in configuration.",
        }
    model_config = config["models"][sport.upper()]
    residual_model = _load_market_residual_model(config)
    artifact_value = model_config.get("production_artifact")
    if not artifact_value:
        return {
            "sport": sport,
            "status": "no_production_artifact",
            "logged": 0,
            "candidates": [],
            "note": "Fail closed: no hash-verified learned artifact is configured.",
        }
    artifact_path = Path(artifact_value)
    if not artifact_path.is_absolute():
        artifact_path = PROJECT_ROOT / artifact_path
    try:
        # Soccer spans multiple ESPN leagues (EPL, LA_LIGA, ...); every other
        # learned sport maps 1:1 to a single ESPN league equal to its name and
        # passes leagues=None. config/model.yaml's models.SOCCER.leagues is
        # the single source of truth for which competitions are in scope.
        configured_leagues = model_config.get("leagues")
        min_team_history = int(model_config.get("minimum_team_history_games", 10))
        candidates, skipped, scheduled = build_learned_moneyline_slate(
            sport=sport,
            game_date=args_date,
            store=FeatureStore(Path(ledger_path(config)).parent),
            client=ESPNClient(),
            artifact_path=artifact_path,
            observed_at=decision_observed_at,
            minimum_team_history_games=min_team_history,
            leagues=tuple(configured_leagues) if configured_leagues else None,
        )
    except ValueError as error:
        return {
            "sport": sport,
            "status": "forecast_unavailable",
            "reason": str(error),
            "logged": 0,
            "candidates": [],
        }
    if sport.upper() == "NBA":
        candidates = [
            replace(
                candidate,
                model_qualified=False,
                action="PAPER_CALL_MODEL_EVIDENCE_UNVERIFIED",
                reason="Exact serving model is active with historical-only registry evidence.",
            )
            if not _is_predictively_qualified_serving_model(
                candidate.model_version, "NBA", candidate.market_type
            )
            else candidate
            for candidate in candidates
        ]
    calls = [candidate for candidate in candidates if candidate.call]
    qualified_calls = [candidate for candidate in calls if candidate.model_qualified]
    research_calls = [candidate for candidate in calls if not candidate.model_qualified]
    # Flat mode: log every game regardless of confidence threshold.
    to_log = candidates if flat_mode else calls
    logged: list[dict] = []
    duplicates: list[str] = []
    # DD-2 (deep debug audit, 2026-08-04): gated_ledger's secondary write
    # below used to silently drop a duplicate with no trace at all --
    # `duplicates` above only ever tracked the primary `ledger`'s own.
    gated_duplicates: list[str] = []
    unmatched: list[dict] = []
    edge_blocked: list[dict] = []
    if log and to_log and registry is not None and bans is not None and ledger is not None:
        data_root = Path(ledger_path(config)).parent
        # --force is meant for backfilling a past date's picks using genuinely
        # point-in-time data — request.validate()'s "cannot create a call
        # after the event has started" check needs a frozen (non-wall-clock)
        # timestamp, or every game that has since started gets rejected
        # regardless of --force. A single global freeze for the whole date
        # (e.g. midnight UTC) doesn't work: real Polymarket quote captures
        # for a date don't start until hours after midnight, so no captured
        # quote can ever be "as of midnight" and every one gets rejected by
        # the same validate() call as "in the future" relative to that
        # frozen instant. Each game gets its own effective decision time
        # instead (just before ITS OWN first pitch) — see effective_now below.
        # Main ledger: ONLY production sports (MLB, WNBA, NFL) — everything else goes to flat/research.
        # Flat ledger: every game gets diagnostic edge-scaled units.
        research_routed = False
        if not flat_mode and sport not in PRODUCTION_SPORTS:
            if research_ledger is not None:
                ledger = research_ledger
                research_routed = True
            else:
                return {
                    "sport": sport,
                    "status": "skipped_non_production_sport",
                    "logged": 0,
                    "candidates": candidates,
                    "note": f"{sport} is research-only — not logged to main ledger",
                }
        for candidate in to_log:
            if force:
                try:
                    effective_now = parse_utc(candidate.event_start_utc) - timedelta(seconds=1)
                except ValueError:
                    effective_now = decision_observed_at
            else:
                effective_now = decision_observed_at
            quote = match_executable_quote(data_root, sport, args_date, candidate)
            quote_warning: str | None = None
            quote_lineage: dict[str, Any] | None = None
            if quote is None:
                if flat_mode:
                    # Flat mode: log every game even without a Polymarket quote.
                    # Use -110 as a neutral default; rationale records the gap.
                    quote = None  # signal downstream
                elif sport in PRODUCTION_SPORTS:
                    quote_warning = "executable_quote_missing_or_unmatched"
                    unmatched.append(
                        {
                            "event_id": candidate.event_id,
                            "reason": (
                                "model call retained for Today visibility; "
                                "execution blocked because no exact executable quote matched"
                            ),
                        }
                    )
                else:
                    unmatched.append(
                        {
                            "event_id": candidate.event_id,
                            "reason": "no stored executable moneyline BBO matched this matchup",
                        }
                    )
                    continue
            elif not bool(quote.get("timestamp_valid", False)):
                if flat_mode:
                    quote = None
                elif sport in PRODUCTION_SPORTS:
                    quote_warning = "executable_quote_timestamp_invalid"
                    unmatched.append(
                        {
                            "event_id": candidate.event_id,
                            "reason": (
                                "model call retained for Today visibility; "
                                "execution blocked because quote timestamp is invalid"
                            ),
                        }
                    )
                    quote = None
                else:
                    unmatched.append(
                        {
                            "event_id": candidate.event_id,
                            "reason": "quote timestamp is invalid",
                        }
                    )
                    continue
            if quote is not None:
                quote_lineage = _canonical_market_snapshot_lineage(
                    quote,
                    Path(
                        quote.get("_archive_path")
                        or data_root / "odds" / sport / args_date / "polymarket_snapshots.jsonl"
                    ),
                )
                if quote_lineage is None:
                    quote_warning = "executable_quote_lineage_unverifiable"
                    unmatched.append(
                        {
                            "event_id": candidate.event_id,
                            "reason": (
                                "model call retained for visibility; execution blocked because "
                                "the matched quote lacks verifiable archive lineage"
                            ),
                        }
                    )
                    if flat_mode:
                        # Flat is a paper benchmark, not an execution claim.
                        # An unverifiable quote cannot be stored as its price,
                        # but the row can still be scored on the explicit
                        # standard -110 fallback used when no quote matched.
                        quote = None
            # Operator directive (2026-07-30): the minimum-edge-vs-executable-
            # ask check no longer hides a candidate from the ledger. Sizing
            # (edge_scaled_units, applied downstream in evaluate_eligibility)
            # is driven by the model's own confidence distance from 50/50,
            # not by this vs-market number, so removing this gate does not
            # risk generously sizing a trade the model itself considers bad
            # -- it only stops hiding the row before a human ever sees it.
            # model_edge is still computed and recorded below (rationale)
            # purely as a reference: how much the model currently disagrees
            # with the executable market price. Flat mode already bypassed
            # this; now every mode does.
            # Check for ESPN consensus moneyline odds if executable quote is absent or invalid
            cons_odds_data = getattr(candidate, "consensus_odds", None)
            cand_odds: int | None = None
            cand_prob: float | None = None
            cand_no_vig: float | None = None
            cons_provider: str = "consensus"
            if cons_odds_data:
                cons_provider = str(cons_odds_data.get("provider") or "consensus")
                if candidate.selection == "home":
                    cand_odds = cons_odds_data.get("home_odds")
                    cand_prob = cons_odds_data.get("home_implied_probability")
                    cand_no_vig = cons_odds_data.get("home_no_vig_probability")
                else:
                    cand_odds = cons_odds_data.get("away_odds")
                    cand_prob = cons_odds_data.get("away_implied_probability")
                    cand_no_vig = cons_odds_data.get("away_no_vig_probability")
            has_consensus = cand_odds is not None and cand_prob is not None

            min_edge = float(model_config.get("min_edge", 0.02))
            max_edge = float(model_config.get("max_edge", 0.08))
            model_edge = None
            market_ask_price = None
            if quote is not None:
                market_ask_price = quote["executable_ask"]
                model_edge = candidate.model_probability - market_ask_price
            elif has_consensus and cand_prob is not None:
                market_ask_price = cand_prob
                model_edge = candidate.model_probability - market_ask_price

            if model_edge is not None and market_ask_price is not None:
                if model_edge < min_edge:
                    edge_pct = f"{min_edge * 100:.0f}%"
                    edge_blocked.append(
                        {
                            "event_id": candidate.event_id,
                            "reason": f"model edge {model_edge:.4f} below {edge_pct} minimum over market price {market_ask_price:.4f} — logged anyway, operator review",
                        }
                    )
                elif model_edge > max_edge:
                    edge_blocked.append(
                        {
                            "event_id": candidate.event_id,
                            "reason": f"model edge {model_edge:.4f} above {max_edge * 100:.0f}% maximum over market price {market_ask_price:.4f} — extreme edge anomaly protection",
                        }
                    )
            # Convert UTC event time to Eastern for consistent ledger display
            try:
                event_et = (
                    datetime.fromisoformat(candidate.event_start_utc)
                    .astimezone(EASTERN)
                    .strftime("%Y-%m-%dT%H:%M:%S%z")
                )
            except (ValueError, TypeError):
                event_et = candidate.event_start_utc
            observed_at_utc: str | None = None
            if quote is not None:
                american_odds = probability_to_american(quote["executable_ask"])
                sportsbook = "polymarket_us"
                observed_at_utc = str(quote.get("observed_at_utc") or "")
                decision_no_vig = quote.get("no_vig_probability")
                rationale = (
                    f"Learned LR call at threshold {candidate.confidence_threshold:.4f}; "
                    f"executable ask {quote['executable_ask']:.4f} "
                    f"({quote['market_slug']}); model edge vs ask {model_edge:+.4f}."
                )
            elif has_consensus and cand_odds is not None and cand_prob is not None:
                american_odds = cand_odds
                sportsbook = f"espn_{cons_provider.lower().replace(' ', '_')}"
                observed_at_utc = iso_utc(effective_now)
                decision_no_vig = cand_no_vig
                rationale = (
                    f"Learned LR call at threshold {candidate.confidence_threshold:.4f}; "
                    f"consensus {cons_provider} moneyline {cand_odds:+d} "
                    f"(implied {cand_prob:.4f}, no-vig {cand_no_vig or cand_prob:.4f}); "
                    f"model edge vs implied {model_edge:+.4f}."
                )
            else:
                american_odds = -110
                sportsbook = "model_opinion_no_executable_quote" if quote_warning else "espn"
                observed_at_utc = iso_utc(effective_now) if quote_warning else None
                decision_no_vig = None
                model_edge = None
                rationale = (
                    f"Learned LR call at threshold {candidate.confidence_threshold:.4f}; "
                    f"no Polymarket quote or consensus odds available — using -110 default odds."
                )
                if quote_warning:
                    rationale += (
                        f" WARNING: {quote_warning}; model opinion remains visible, "
                        "but this row is not executable or price-qualified."
                    )
            row_unavailable_features = tuple(candidate.unavailable_features)
            if row_unavailable_features:
                # Never a reason to drop the game — just a visible note that
                # one input defaulted to neutral instead of using its real
                # value (e.g. ESPN hasn't posted both starters yet).
                rationale += (
                    f" NOTE: {', '.join(row_unavailable_features)} unavailable for "
                    f"this game — defaulted to neutral, other features used normally."
                )
            market_residual_probability = (
                residual_model.calibrated_probability(candidate.model_probability, decision_no_vig)
                if residual_model is not None and decision_no_vig is not None
                else None
            )
            request = PickRequest(
                event_start_utc=event_et,
                event_id=candidate.event_id,
                league=League(sport.upper()),
                away_team=candidate.away_team,
                home_team=candidate.home_team,
                market_type=MarketType.MONEYLINE,
                selection=candidate.selection,
                line=None,
                sportsbook=sportsbook,
                american_odds=american_odds,
                model_probability=candidate.model_probability,
                model_uncertainty=None,
                model_version=candidate.model_version,
                rationale=rationale,
                risks="Learned model; shadow-qualified via operator override.",
                model_origin=ModelOrigin.STATISTICAL_MODEL,
                model_enabled=model_enabled(model_config),
                observed_at_utc=observed_at_utc,
                model_artifact_hash=candidate.model_artifact_hash,
                calibration_method="learned_lr",
                calibration_version=candidate.model_version,
                calibration_artifact_hash=candidate.model_artifact_hash,
                feature_schema_version=candidate.feature_snapshot_hash[:16],
                entity_map_version=registry.version,
                code_revision=candidate.model_version,
                decision_no_vig_probability=decision_no_vig,
                elo_probability=candidate.feature_basis.get("elo_probability"),
                trend_gap=candidate.feature_basis.get("trend_gap"),
                defensive_trend_gap=candidate.feature_basis.get("defensive_trend_gap"),
                park_factor=candidate.feature_basis.get("park_factor"),
                weather_factor=candidate.feature_basis.get("weather_factor"),
                pitcher_era_gap=candidate.feature_basis.get("pitcher_era_gap"),
                probable_starter_era_gap=candidate.feature_basis.get("probable_starter_era_gap"),
                bullpen_weakness_gap=candidate.feature_basis.get("bullpen_weakness_gap"),
                starter_era_gap=candidate.feature_basis.get("starter_era_gap"),
                market_residual_probability=market_residual_probability,
                model_input_snapshot_json=(
                    json.dumps(candidate.model_input_snapshot, sort_keys=True, allow_nan=False)
                    if getattr(candidate, "model_input_snapshot", None) is not None
                    else None
                ),
                unavailable_features=(
                    ",".join(row_unavailable_features) if row_unavailable_features else None
                ),
                **(quote_lineage or {}),
            )
            try:
                request.validate(now=effective_now)
                away = registry.resolve(request.league, request.away_team, request.event_start_utc)
                home = registry.resolve(request.league, request.home_team, request.event_start_utc)
                eligibility_kwargs: dict = {"now": effective_now}
                if maximum_data_age_hours is not None:
                    eligibility_kwargs["maximum_age_hours"] = maximum_data_age_hours
                if maximum_unreviewed_disagreement is not None:
                    eligibility_kwargs["maximum_unreviewed_disagreement"] = maximum_unreviewed_disagreement
                # Exposure check and append happen inside one held lock -- see
                # the matching comment in _log_esports_forecast.
                with _LEDGER_LOCK:
                    eligibility = evaluate_eligibility(
                        request,
                        registry,
                        bans,
                        (exposure_ledger or ledger).exposure(
                            request,
                            now=effective_now,
                            canonical_team_ids=(away.canonical_team_id, home.canonical_team_id),
                        ),
                        unit_policy(config),
                        **eligibility_kwargs,
                    )
                    if quote_warning and eligibility.decision == "CALL":
                        eligibility = replace(
                            eligibility,
                            qualified=False,
                            decision="NO_CALL" if not flat_mode else "CALL",
                            reason_code="PAPER_CALL_MARKET_UNAVAILABLE",
                            units=0.0 if not flat_mode else eligibility.units,
                        )
                    # evaluate_eligibility itself no longer gates on
                    # disagreement, exposure, or edge (operator directive,
                    # 2026-07-26; see eligibility._call_result) -- those
                    # remain deliberately removed. Confidence is restored
                    # here as an explicit, separate gate (operator
                    # directive, reversing F-34/F-35): candidate.
                    # confidence_threshold is each sport's own real,
                    # walk-forward-learned value (MLB v7: 0.62419, learned
                    # on validation at a 65% target hit rate; WNBA v4:
                    # 0.50013, i.e. already-effectively-ungated because the
                    # model clears almost every game) -- not a fabricated
                    # number, the same one already computed and shown as a
                    # reference/label on every candidate.
                    if (
                        eligibility.decision == "CALL"
                        and candidate.model_probability < candidate.confidence_threshold
                    ):
                        eligibility = replace(
                            eligibility,
                            qualified=False,
                            decision="CALL",
                            reason_code="PAPER_CALL_BELOW_LEARNED_CONFIDENCE",
                        )
                    if (
                        eligibility.decision == "CALL"
                        and model_edge is not None
                        and not (min_edge <= model_edge <= max_edge)
                    ):
                        eligibility = replace(
                            eligibility,
                            qualified=False,
                            decision="NO_CALL" if not flat_mode else "CALL",
                            reason_code="PAPER_CALL_EDGE_OUT_OF_BOUNDS",
                        )
                    if eligibility.decision == "CALL" and not _is_registered_serving_model(
                        request.model_version,
                        request.league.value,
                        request.market_type.value,
                    ):
                        eligibility = _downgrade_unserved(eligibility)
                    if (
                        eligibility.decision == "CALL"
                        and request.league == League.NBA
                        and not _is_predictively_qualified_serving_model(
                            request.model_version,
                            request.league.value,
                            request.market_type.value,
                        )
                    ):
                        eligibility = _downgrade_unserved(eligibility, "PAPER_CALL_MODEL_EVIDENCE_UNVERIFIED")
                    if eligibility.decision == "CALL":
                        existing_for_event = (exposure_ledger or ledger).rows(
                            filters={"event_id": str(request.event_id)}
                        )
                        if flat_mode and exposure_ledger is not None and request.league == League.NFL:
                            existing_for_event += ledger.rows(filters={"event_id": str(request.event_id)})
                        existing_for_event = without_moneyline_shadow_rows(existing_for_event)
                        is_coherent, _ = validate_cross_market_pick_coherence(
                            candidate_market_type="moneyline",
                            candidate_selection=request.selection,
                            candidate_line=None,
                            existing_picks_for_event=existing_for_event,
                        )
                        if not is_coherent:
                            if flat_mode and request.league == League.NFL:
                                request = replace(
                                    request,
                                    rationale=(
                                        request.rationale
                                        + " Cross-market conflict with an active NFL spread; "
                                        "preserved as a Flat diagnostic call."
                                    ),
                                )
                            else:
                                eligibility = replace(
                                    eligibility,
                                    qualified=False,
                                    decision="NO_CALL",
                                    reason_code="REJECTED_CROSS_MARKET_CONFLICT",
                                )
                    # What's still NO_CALL here is always a hard trust-
                    # boundary reason or the confidence gate just above.
                    genuinely_eligible = eligibility.decision == "CALL"
                    # Main ledger (MLB/WNBA, non-flat, non-research-routed) holds
                    # ONLY genuine qualified calls -- any remaining NO_CALL is a
                    # structurally-untrustworthy reason, real diagnostic
                    # information that still belongs in flat_picks.xlsx (which
                    # already logs every game every day) rather than muddying main.
                    skip_main_no_call = (
                        not flat_mode and not research_routed and eligibility.decision != "CALL"
                    )
                    if not skip_main_no_call:
                        logged.append(
                            ledger.append_evaluated(
                                request,
                                eligibility,
                                now=effective_now,
                            )
                        )
                    # gated_ledger mirrors research_ledger but only for rows
                    # evaluate_eligibility genuinely approved as a real call —
                    # a curated subset ledger, same relationship
                    # flat_picks.xlsx has to picks.xlsx, but for research-only
                    # sports.
                    if gated_ledger is not None and research_routed and genuinely_eligible:
                        existing_pick_id = _append_secondary_ledger(
                            gated_ledger, request, eligibility, effective_now, "learned:gated_ledger"
                        )
                        if existing_pick_id is not None:
                            gated_duplicates.append(existing_pick_id)
            except DuplicatePickError as error:
                duplicates.append(error.pick_id)
            except (EntityResolutionError, ValueError) as error:
                unmatched.append({"event_id": candidate.event_id, "reason": str(error)[:200]})
    if not log:
        logging_note = "Logging not requested."
    elif flat_mode:
        logging_note = (
            f"Flat mode: logged {len(logged)} of {len(candidates)} games "
            f"({len(calls)} above threshold); "
            f"{len(duplicates)} duplicates, {len(unmatched)} without a matched quote, "
            f"{len(edge_blocked)} below min-edge (logged anyway, operator review)."
        )
    elif not calls:
        logging_note = "No calls above the learned confidence threshold."
    else:
        logging_note = (
            f"Logged {len(logged)} of {len(calls)} calls against stored executable asks; "
            f"{len(duplicates)} duplicates, {len(unmatched)} without a matched quote, "
            f"{len(edge_blocked)} below min-edge (logged anyway, operator review)."
        )
    result = {
        "sport": sport,
        "status": "learned_forecast_complete",
        "model_version": candidates[0].model_version
        if candidates
        else model_config.get("active_production_version", "unknown"),
        "artifact": str(artifact_path),
        "game_date": args_date,
        "scheduled_games": scheduled,
        "calls": len(calls),
        "qualified_shadow_calls": len(qualified_calls),
        "zero_unit_research_calls": len(research_calls),
        "logged": len(logged),
        "logged_pick_ids": [row["pick_id"] for row in logged],
        "duplicate_pick_ids": duplicates,
        "gated_ledger_duplicate_pick_ids": gated_duplicates,
        "unmatched_quotes": unmatched,
        "edge_blocked": edge_blocked,
        "skipped": skipped,
        "candidates": [candidate.to_dict() for candidate in candidates],
        "note": logging_note,
    }
    # A game the model refused for want of a current point spread must not reopen a previous champion's
    # row. This model's own earlier row was priced on a line that was current then, so it may still reopen
    # (the CLI forecast captures no line of its own, and a capture can fail).
    line_no_calls = [
        str(item.get("event_id"))
        for item in skipped
        if str(item.get("reason", "")).startswith(NFL_LINE_NO_CALL_PREFIX)
    ]
    if line_no_calls:
        logger.warning(
            "%s moneyline: no usable point spread for %d game(s); see skipped reasons",
            sport.upper(),
            len(line_no_calls),
        )
        serving_version = LearnedMarketArtifact.load(artifact_path).version
        result["declined_slots"] = [
            [sport.upper(), event_id, "moneyline", serving_version] for event_id in line_no_calls
        ]
    # NBA moneyline shadow challengers (quick 261129-mfu): after the champion's own Flat pass has finished
    # and its result dict is built, price the same slate with each routed challenger and append Flat-only
    # rows under their own ids. The wrapper never raises and the call is guarded again here, so nothing on
    # this path can change or fail what nba-elo-trend-lr-v5 just logged. data_root is deliberately not
    # passed: it is bound only inside the write block above, and the logger resolves it from config.
    if (
        sport.lower() == "nba"
        and flat_mode
        and log
        and ledger is not None
        and registry is not None
        and bans is not None
    ):
        try:
            result["moneyline_challengers"] = run_nba_moneyline_challengers_best_effort(
                args_date=args_date,
                config=config,
                registry=registry,
                bans=bans,
                flat_ledger=ledger,
                observed_at=decision_observed_at,
                force=force,
            )
        except Exception:
            logger.warning("NBA moneyline challenger hook failed", exc_info=True)
            result["moneyline_challengers"] = {"status": "error", "reason": "hook failed"}
    return result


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


def _append_secondary_ledger(
    ledger: Any, request: PickRequest, eligibility: Any, now: datetime, ledger_name: str
) -> str | None:
    """Append a request/eligibility pair to a secondary ledger (Flat/Gated
    Research/Main mirroring a primary write already logged elsewhere in the
    same forecast loop). Returns None on a genuinely new row, or the
    already-logged pick's own pick_id on a duplicate -- matching this
    codebase's existing `duplicates.append(error.pick_id)` convention for
    primary-ledger duplicates, so a secondary duplicate is now traceable
    back to the exact row that blocked it, not just a count.

    DD-2 (deep debug audit, 2026-08-04): every one of this project's
    per-sport forecast functions writes to more than one ledger per
    candidate, and previously guarded every secondary write with a bare
    `with suppress(DuplicatePickError):` -- a genuine "this exact market
    was already logged to <ledger>" event was completely invisible, with no
    way for an operator to tell it apart from "the model just didn't
    produce a candidate here."
    """
    try:
        ledger.append_evaluated(request, eligibility, now=now)
        return None
    except DuplicatePickError as error:
        logger.debug("%s: duplicate suppressed for existing pick %s", ledger_name, error.pick_id)
        return error.pick_id
    except ValueError as error:
        # None means a new durable row to every caller's counter. Returning
        # it on rejection falsely reported successful writes for whole sports.
        logger.warning("%s: ledger rejected pick (%s)", ledger_name, error)
        raise


def run_forecast(args, config, registry, bans, ledger, audit, data_root) -> dict:
    log = args.command == "log" or getattr(args, "log", False) or args.command == "flat-forecast"
    replace_today = getattr(args, "replace_today", False) or args.command == "flat-forecast"
    is_flat = args.command == "flat-forecast"
    sports = (
        [*FLAT_LEDGER_SPORTS, "soccer", "tennis"]
        if is_flat and getattr(args, "all", False)
        else (list(SPORTS) + list(ESPORTS_TITLES) if getattr(args, "all", False) else [args.sport or "mlb"])
    )
    # Constructed unconditionally (not just when is_flat) so sports whose
    # main/flat ledgers form a pair -- soccer, matching how its research/
    # gated ledgers already pair -- can log to both from either command.
    flat_ledger = MultiSportPickLedger(data_root, flat=True)
    from ..saved_forecasts import (
        existing_started_picks,
        preserve_started_args,
        stored_slate_coverage,
    )

    saved = existing_started_picks(
        args.date,
        sports,
        ledger=flat_ledger if is_flat else ledger,
        flat=is_flat,
        data_root=data_root,
    )
    other_tier_saved = existing_started_picks(
        args.date,
        sports,
        ledger=ledger if is_flat else flat_ledger,
        flat=not is_flat,
        data_root=data_root,
    )
    args = preserve_started_args(args, saved, other_tier_saved)
    # Scopes clearing to only the sport(s) this invocation is about to
    # regenerate -- flat_ledger/ledger both span every Main-ledger
    # sport (mlb/wnba/soccer/tennis), so an unscoped clear on a
    # single-sport run (e.g. `flat-forecast --sport tennis --log`)
    # would silently wipe every OTHER sport's still-open today rows
    # too, with nothing in this run to regenerate them. See
    # _clear_today_open's docstring for the 2026-08-03 incident.
    main_ledger_sport_scope = {s.casefold() for s in sports} & set(MAIN_LEDGER_SPORTS)
    # Every league this run clears (Main-ledger scope on one tier, dual-ledger sports on the other),
    # captured before the clear so an unevaluated slot reopens afterwards, as the daily job does.
    restore_scope = {s.casefold() for s in sports} & (set(MAIN_LEDGER_SPORTS) | DUAL_LEDGER_SPORTS)
    restore_prior: dict[str, list[dict[str, str]]] = {}
    if log and replace_today:
        for tier_name, source in (("main", ledger), ("flat", flat_ledger)):
            restore_prior[tier_name] = _open_rows(source, restore_scope)
    if is_flat:
        if replace_today and log:
            _clear_today_open(flat_ledger, args.date, by_event_date=True, leagues=main_ledger_sport_scope)
    elif replace_today and log:
        _clear_today_open(ledger, args.date, by_event_date=True, leagues=main_ledger_sport_scope)
    data_directory = Path(ledger_path(config)).parent
    # Soccer and tennis are the two sports whose forecast functions
    # write BOTH main_ledger and flat_ledger unconditionally whenever
    # `log` is true, regardless of which command ran (see
    # _forecast_soccer_sport/_forecast_tennis_sport call sites below:
    # `main_ledger=(ledger if log else None), flat_ledger=(flat_ledger
    # if log else None)`) -- every other sport only ever writes the
    # one ledger matching is_flat. The is_flat/not-is_flat branches
    # above only clear the ledger matching the command that ran, so
    # without this, a second same-day run of the *other* command
    # (`forecast --sport soccer --log` after an earlier `flat-forecast`,
    # or vice versa) duplicates that sport's rows in the ledger this
    # run doesn't otherwise touch. Originally patched for soccer only
    # (2026-08-03) after it was caught duplicating Main rows; tennis
    # was added to Main+Flat the same day but missed this fix, and the
    # symmetric non-flat-run-duplicates-Flat gap was never covered for
    # either sport.
    dual_ledger_sports = {s.casefold() for s in sports} & DUAL_LEDGER_SPORTS
    if replace_today and log and not is_flat:
        # Esports/KBO/NPB are dual-ledger sports since the 2026-10-22 merge: Main was
        # cleared above and Flat is cleared here.
        if dual_ledger_sports:
            _clear_today_open(flat_ledger, args.date, by_event_date=True, leagues=dual_ledger_sports)
    elif replace_today and log and is_flat and dual_ledger_sports:
        # NOTE: soccer/tennis's research/gated ledgers stopped being
        # written to entirely as of the 2026-08-03 Main+Flat-only
        # directive (RESEARCH_LEDGER_SPORTS no longer includes either)
        # -- this used to also clear those files, but research_ledger()
        # now raises ValueError for a sport outside RESEARCH_LEDGER_SPORTS,
        # so clearing them here would crash rather than no-op. Removed.
        _clear_today_open(ledger, args.date, by_event_date=True, leagues=dual_ledger_sports)
    results: dict[str, Any] = {}
    for sport in sports:
        if sport == "esports":
            continue  # handled individually as lol/cs2
        if (
            not is_sport_daily_enabled(config, sport)
            and not getattr(args, "force", False)
            and sport in ("mlb", "wnba")
        ):
            logger.info("%s is off-season; skipping in forecast run.", sport.upper())
            results[sport] = {
                "sport": sport,
                "status": "off_season",
                "logged": 0,
                "candidates": [],
                "reason": "season_concluded",
            }
            continue
        selected_model = getattr(args, "model", "learned")
        if selected_model == "legacy-measured-edge":
            if sport != "mlb":
                raise ValueError("legacy-measured-edge is available only for MLB")
            results[sport] = _forecast_mlb(args.date, log, config, registry, bans, ledger, audit)
        elif sport in ESPORTS_TITLES:
            results[sport] = forecast_esports_slate(
                data_root=data_directory,
                artifact_dir=_research_models_dir(),
                title=sport,
                game_date=args.date,
            )
            if log and ledger is not None:
                # Merged 2026-10-22: Flat gets every candidate, Main the gated CALLs. Both
                # ledgers are written whichever command ran (a dual-ledger sport), so a
                # same-day re-run of either command regenerates what it clears.
                _log_esports_forecast(
                    results[sport],
                    config,
                    flat_ledger,
                    flat_mode=False,
                    gated_ledger=ledger,
                )
        elif sport in ("kbo", "npb"):
            # Merged 2026-10-22: same routing as esports above.
            results[sport] = _forecast_international_sport(
                data_root=data_directory,
                artifact_dir=_research_models_dir(),
                league=sport,
                args_date=args.date,
                config=config,
                research_ledger=(flat_ledger if log else None),
                gated_ledger=(ledger if log else None),
            )
        elif sport == "soccer":
            # Main+Flat only (operator directive 2026-08-03).
            results[sport] = _forecast_soccer_sport(
                data_root=data_directory,
                args_date=args.date,
                config=config,
                main_ledger=(ledger if log else None),
                flat_ledger=(flat_ledger if log else None),
            )
        elif sport == "tennis":
            # Main+Flat only (operator directive 2026-08-03).
            results[sport] = _forecast_tennis_sport(
                data_root=data_directory,
                args_date=args.date,
                config=config,
                main_ledger=(ledger if log else None),
                flat_ledger=(flat_ledger if log else None),
            )
        elif sport in ("ncaaf", "cfb"):
            results[sport] = _forecast_cfb_sport(
                data_root=data_directory,
                args_date=args.date,
                config=config,
                main_ledger=(ledger if log else None),
                flat_ledger=(flat_ledger if log else None),
                force=getattr(args, "force", False),
            )
        elif sport in ("hockey", "nhl"):
            results[sport] = _forecast_hockey_sport(
                data_root=data_directory,
                args_date=args.date,
                config=config,
                main_ledger=(ledger if log else None),
                flat_ledger=(flat_ledger if log else None),
            )
        elif sport in ("darts", "pdcdarts", "modus"):
            results[sport] = _forecast_darts_sport(
                data_root=data_directory,
                args_date=args.date,
                config=config,
                main_ledger=(ledger if log else None),
                flat_ledger=(flat_ledger if log else None),
            )
        elif sport == "ncaab":
            from ..college_basketball_forward import forecast_ncaab_sport

            results[sport] = forecast_ncaab_sport(
                data_root=data_directory,
                args_date=args.date,
                config=config,
                main_ledger=ledger if log else None,
                flat_ledger=flat_ledger if log else None,
            )
        elif sport == "nbl":
            from ..nbl_forward import forecast_nbl_sport

            results[sport] = forecast_nbl_sport(
                data_root=data_directory,
                args_date=args.date,
                config=config,
                main_ledger=ledger if log else None,
                flat_ledger=flat_ledger if log else None,
            )
        elif sport == "euroleague":
            from ..euroleague_forward import forecast_euroleague_sport

            results[sport] = forecast_euroleague_sport(
                data_root=data_directory,
                args_date=args.date,
                config=config,
                main_ledger=ledger if log else None,
                flat_ledger=flat_ledger if log else None,
            )
        elif sport in LEARNED_PRODUCTION_SPORTS:
            use_ledger = flat_ledger if is_flat else ledger
            forecast_observed_at = (
                datetime.strptime(args.date, "%Y-%m-%d").replace(tzinfo=UTC)
                if getattr(args, "force", False)
                else utc_now()
            )
            results[sport] = _forecast_learned_sport(
                sport,
                args.date,
                log,
                config,
                registry,
                bans,
                use_ledger,
                maximum_data_age_hours=float(config["project"].get("maximum_data_age_hours", 12)),
                maximum_unreviewed_disagreement=float(
                    config["project"].get("maximum_unreviewed_market_disagreement", 0.10)
                ),
                flat_mode=is_flat,
                force=getattr(args, "force", False),
                research_ledger=None,
                gated_ledger=None,
                exposure_ledger=ledger,
                observed_at=forecast_observed_at,
            )
            if log and not is_flat:
                # Main qualification must never suppress Flat's full slate.
                results[f"_flat_{sport}"] = _forecast_learned_sport(
                    sport,
                    args.date,
                    True,
                    config,
                    registry,
                    bans,
                    flat_ledger,
                    maximum_data_age_hours=float(config["project"].get("maximum_data_age_hours", 12)),
                    maximum_unreviewed_disagreement=float(
                        config["project"].get("maximum_unreviewed_market_disagreement", 0.10)
                    ),
                    flat_mode=True,
                    force=getattr(args, "force", False),
                    exposure_ledger=ledger,
                    observed_at=forecast_observed_at,
                )
            if sport == "mlb":
                results["mlb_totals"] = _forecast_mlb_totals_flat(
                    args.date,
                    log,
                    config,
                    registry,
                    bans,
                    flat_ledger,
                    audit,
                    main_ledger=(ledger if log and not is_flat else None),
                )
                results["mlb_nrfi"] = _forecast_mlb_nrfi_flat(
                    args.date,
                    log,
                    config,
                    registry,
                    bans,
                    flat_ledger,
                    audit,
                    main_ledger=(ledger if log and not is_flat else None),
                    data_root=data_directory,
                )
            elif sport == "wnba":
                results["wnba_spread"] = _forecast_wnba_spread_sport(
                    data_root=data_directory,
                    args_date=args.date,
                    config=config,
                    registry=registry,
                    bans=bans,
                    main_ledger=(ledger if log and not is_flat else None),
                    flat_ledger=(flat_ledger if log else None),
                )
                results["wnba_total"] = _forecast_wnba_total_sport(
                    data_root=data_directory,
                    args_date=args.date,
                    config=config,
                    registry=registry,
                    bans=bans,
                    main_ledger=(ledger if log and not is_flat else None),
                    flat_ledger=(flat_ledger if log else None),
                )
            elif sport == "nba":
                results["nba_spread"] = _forecast_nba_spread_sport(
                    data_root=data_directory,
                    args_date=args.date,
                    config=config,
                    registry=registry,
                    bans=bans,
                    main_ledger=(ledger if log and not is_flat else None),
                    flat_ledger=(flat_ledger if log else None),
                )
                results["nba_total"] = _forecast_nba_total_sport(
                    data_root=data_directory,
                    args_date=args.date,
                    config=config,
                    registry=registry,
                    bans=bans,
                    main_ledger=(ledger if log and not is_flat else None),
                    flat_ledger=(flat_ledger if log else None),
                )
            elif sport == "nfl":
                results["nfl_spread"] = _forecast_nfl_spread_sport(
                    data_root=data_directory,
                    args_date=args.date,
                    config=config,
                    registry=registry,
                    bans=bans,
                    main_ledger=(ledger if log and not is_flat else None),
                    flat_ledger=(flat_ledger if log else None),
                    force=getattr(args, "force", False),
                )
                results["nfl_total"] = _forecast_nfl_total_sport(
                    data_root=data_directory,
                    args_date=args.date,
                    config=config,
                    registry=registry,
                    bans=bans,
                    main_ledger=(ledger if log and not is_flat else None),
                    flat_ledger=(flat_ledger if log else None),
                    force=getattr(args, "force", False),
                )
        else:
            results[sport] = _forecast_research_sport(sport, args.date, config)
    for sport in sports:
        if sport in results:
            if restore_prior:
                sport_prior = {
                    tier_name: [
                        row for row in rows if str(row.get("league", "")).casefold() == sport.casefold()
                    ]
                    for tier_name, rows in restore_prior.items()
                }
                restored_counts = _restore_unreplaced(
                    {"main": ledger, "flat": flat_ledger},
                    sport_prior,
                    [*_declined_slots(results[sport]), *_evaluated_slots(results, sport_prior)],
                )
                for tier_name, count in restored_counts.items():
                    results[sport][f"{tier_name}_unreplaced_restored"] = count
            results[sport]["existing_started_picks"] = [
                row for row in saved if str(row.get("league", "")).casefold() == sport.casefold()
            ]
            if sport in MAIN_LEDGER_SPORTS:
                results[sport]["stored_slate_coverage"] = stored_slate_coverage(
                    args.date, sport, ledger=ledger, flat_ledger=flat_ledger, data_root=data_root
                )
    if log and not getattr(args, "force", False) and "nfl" in results:
        from ..learned_forward import LearnedForwardCandidate
        from ..nfl_joint_packet_capture import capture_packets

        packet_candidates: dict[str, dict[str, dict[str, Any]]] = {}
        for candidate in results["nfl"].get("candidates", []):
            row = dict(candidate)
            quote = match_executable_quote(
                data_directory, "nfl", args.date, LearnedForwardCandidate(**candidate)
            )
            if quote is not None:
                lineage = _canonical_market_snapshot_lineage(
                    quote["_archive_record"], Path(quote["_archive_path"])
                )
                if lineage is not None and quote.get("no_vig_probability") is not None:
                    record = quote["_archive_record"]
                    row["quote"] = {
                        "selected_ask": quote["executable_ask"],
                        "no_vig_selected": quote["no_vig_probability"],
                        "long_ask": (record.get("long") or {}).get("ask"),
                        "short_ask": (record.get("short") or {}).get("ask"),
                        "lineage": lineage,
                    }
            packet_candidates.setdefault(candidate["event_id"], {})["moneyline"] = row
        for market in ("spread", "total"):
            for contract in results.get(f"nfl_{market}", {}).get("priced_contracts", []):
                row = dict(contract)
                row["quote"] = row.get("joint_packet_quote")
                packet_candidates.setdefault(contract["event_id"], {})[market] = row
        for event in results.get("nfl_spread", {}).get("event_roster", []):
            packet_candidates.setdefault(event["event_id"], {}).setdefault("scheduled", event)
        results["nfl"]["joint_packet_capture"] = capture_packets(
            data_directory, args.date, iso_utc(utc_now()), packet_candidates
        )
    output = results[sports[0]] if len(sports) == 1 and len(results) == 1 else results
    return output
