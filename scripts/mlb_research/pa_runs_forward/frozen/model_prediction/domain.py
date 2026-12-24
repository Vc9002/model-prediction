from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any
from zoneinfo import ZoneInfo

# This is a US sports-market project: "today" for forecasting, searching, and
# backfill defaults must always mean the US-Eastern calendar day, never the
# host machine's local timezone or a UTC calendar day (which drifts a day
# off during US evening games). Hardcoded here as the single source of truth
# -- other modules should import EASTERN/eastern_today from here rather than
# redefining ZoneInfo("America/New_York") themselves.
EASTERN = ZoneInfo("America/New_York")


class League(StrEnum):
    MLB = "MLB"
    NBA = "NBA"
    WNBA = "WNBA"
    NFL = "NFL"
    NCAAF = "NCAAF"
    TENNIS = "TENNIS"
    SOCCER = "SOCCER"
    LOL = "LOL"
    CS2 = "CS2"
    DOTA2 = "DOTA2"
    VALORANT = "VALORANT"
    RAINBOW_SIX = "RAINBOW_SIX"
    KBO = "KBO"
    NPB = "NPB"
    HOCKEY = "HOCKEY"
    NHL = "NHL"
    AHL = "AHL"
    KHL = "KHL"
    DEL = "DEL"
    SHL = "SHL"
    SNHL = "SNHL"
    CEHL = "CEHL"
    LIIGA = "LIIGA"
    DARTS = "DARTS"
    DARTS_PDC = "DARTS_PDC"
    DARTS_MODUS = "DARTS_MODUS"
    NCAAB = "NCAAB"
    WNCAAB = "WNCAAB"
    EUROLEAGUE = "EUROLEAGUE"
    NBL = "NBL"


# Canonical sport tuples — single source of truth for iteration and CLI choices.
# When adding a sport, update League, these tuples, and config/model.yaml together.
# WORLD_CUP retired 2026-07-27: the tournament is over, no games left to
# forecast or settle, and it was a half-removed inconsistency (dropped from
# live trading/settlement but still a valid enum value) that could have let a
# stray pick settle-stall forever. ESPN's historical scoreboard path for it
# (data_sources/espn.py) is untouched -- that's a raw ingestion string key,
# not this enum, and still works for backfilling already-played tournaments.
PRODUCTION_SPORTS: tuple[str, ...] = ("mlb", "nba", "wnba", "nfl")
LEARNED_PRODUCTION_SPORTS: tuple[str, ...] = (
    "mlb",
    "nba",
    "wnba",
    "nfl",
    "ncaaf",
    "soccer",
    "lol",
    "cs2",
    "dota2",
    "valorant",
    "rainbow_six",
)
ALL_SPORTS: tuple[str, ...] = (
    "mlb",
    "nba",
    "wnba",
    "nfl",
    "ncaaf",
    "soccer",
    "tennis",
    "hockey",
    "darts",
    "ncaab",
    "wncaab",
    "euroleague",
    "nbl",
    "lol",
    "cs2",
    "dota2",
    "valorant",
    "rainbow_six",
    "kbo",
    "npb",
)


class MarketType(StrEnum):
    MONEYLINE = "moneyline"
    SPREAD = "spread"
    TOTAL = "total"
    BTTS = "btts"  # soccer "both teams to score" -- a binary yes/no, no line
    DOUBLE_CHANCE = "double_chance"  # soccer double chance (1X, X2, 12)
    NRFI = "nrfi"  # MLB 1st inning: No Run First Inning
    YRFI = "yrfi"  # MLB 1st inning: Yes Run First Inning


class PickStatus(StrEnum):
    OPEN = "open"
    SETTLED = "settled"
    SUPERSEDED = "superseded"


# Statuses a canonical-store row can hold once it has left the live ledger.
# Such rows stay in the SQLite store as audit tombstones but are never live
# picks: readers, parity and coverage must skip them.
RETIRED_STATUSES = frozenset({"archived", "removed", PickStatus.SUPERSEDED.value})


class PickResult(StrEnum):
    WIN = "win"
    LOSS = "loss"
    PUSH = "push"


# Stored ``record_type`` column values. The enum is gone: whether a decision cleared
# the trust gates is a bool (``EligibilityResult.qualified``); these literals exist
# only so rows written before the tag directive stay readable and exports keep their
# column. Nothing outside this block should spell them.
_LEGACY_QUALIFIED_ROW = "QUALIFIED_SHADOW_CALL"
_LEGACY_RESEARCH_ROW = "RESEARCH_OBSERVATION"


def legacy_record_type(qualified: bool) -> str:
    """The value persisted in the ledger's ``record_type`` column."""
    return _LEGACY_QUALIFIED_ROW if qualified else _LEGACY_RESEARCH_ROW


def is_qualified_row(row: Mapping[str, Any]) -> bool:
    return row.get("record_type") == _LEGACY_QUALIFIED_ROW


def is_research_row(row: Mapping[str, Any]) -> bool:
    return row.get("record_type") == _LEGACY_RESEARCH_ROW


class ModelOrigin(StrEnum):
    STATISTICAL_MODEL = "statistical_model"
    ANALYST_ESTIMATE = "analyst_estimate"
    MARKET_BASELINE = "market_baseline"
    SYNTHETIC_TEST = "synthetic_test"


class PickTag(StrEnum):
    """The only three pick tags. A tag names where a pick is going, not how trusted its model is.

    Operator directive 2026-11-11 (final): research = Main/Flat ledgers, shadow = paper
    auto-buyer, qualified = live auto-buyer. Every pick, whatever its tag, carries units
    and edge. Rows persisted before this keep their legacy ``record_type`` /
    ``model_state_at_decision`` values; ``pick_tag_for`` derives the tag from destination,
    so no stored column or ledger rewrite is involved.
    """

    RESEARCH = "research"
    SHADOW = "shadow"
    QUALIFIED = "qualified"


def pick_tag_for(*, ledger_tier: str | None = None, buyer_mode: str | None = None) -> PickTag:
    """Return the tag for a destination: a buyer mode wins, else the ledger tier means research."""
    if buyer_mode is not None:
        mode = str(buyer_mode).strip().lower()
        if mode == "live":
            return PickTag.QUALIFIED
        if mode == "paper":
            return PickTag.SHADOW
        raise ValueError(f"unknown auto-buyer mode {buyer_mode!r}; expected 'paper' or 'live'")
    if ledger_tier is not None and str(ledger_tier).strip().lower() in {
        "main",
        "flat",
        "research",
        "gated_research",
    }:
        return PickTag.RESEARCH
    raise ValueError(f"cannot tag a pick for ledger_tier={ledger_tier!r}, buyer_mode={buyer_mode!r}")


class NoCallReason(StrEnum):
    LOW_EDGE = "NO_CALL_LOW_EDGE"
    STALE_DATA = "NO_CALL_STALE_DATA"
    MISSING_UNCERTAINTY = "NO_CALL_MISSING_UNCERTAINTY"
    MODEL_UNVALIDATED = "NO_CALL_MODEL_UNVALIDATED"
    EXPOSURE_LIMIT = "NO_CALL_EXPOSURE_LIMIT"
    EVENT_STARTED = "NO_CALL_EVENT_STARTED"
    INVALID_MARKET = "NO_CALL_INVALID_MARKET"
    DUPLICATE = "NO_CALL_DUPLICATE"
    TEAM_BANNED = "NO_CALL_TEAM_BANNED"
    ENTITY_UNRESOLVED = "NO_CALL_ENTITY_UNRESOLVED"
    MODEL_INELIGIBLE = "NO_CALL_MODEL_INELIGIBLE"
    LARGE_DISAGREEMENT = "NO_CALL_LARGE_DISAGREEMENT_REVIEW"
    MARKET_UNAVAILABLE = "NO_CALL_MARKET_UNAVAILABLE"


# The daily restore reads this back from forecast results: a pick rejected only for it was never decided.
EVENT_STARTED_ERROR = "cannot create a call after the event has started"

BASELINE_IDENTIFIERS = {
    "BASELINE_BOOK_RAW",
    "BASELINE_BOOK_NO_VIG",
    "BASELINE_CONSENSUS_NO_VIG",
}


LOSS_CLASSIFICATIONS = {
    "bad_luck",
    "missing_information",
    "bad_data",
    "model_error",
    "market_or_rule_error",
    "process_error",
}


def utc_now() -> datetime:
    return datetime.now(UTC)


def eastern_today() -> date:
    """Today's date in US-Eastern local time -- the canonical "today" for this project."""
    return datetime.now(UTC).astimezone(EASTERN).date()


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include a timezone")
    return parsed.astimezone(UTC)


def iso_utc(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class MarketQuote:
    """Canonical representation of an observable sportsbook or prediction market quote.

    Provides strict point-in-time provenance, executable best bid/ask, implied probabilities,
    and exchange metadata across multi-exchange feeds.
    """

    event_id: str
    sport: str
    market_type: str
    selection: str
    source: str
    observed_at_utc: str
    best_bid: float | None = None
    best_ask: float | None = None
    last_price: float | None = None
    american_odds: int | None = None
    decimal_odds: float | None = None
    raw_implied_probability: float | None = None
    no_vig_probability: float | None = None
    depth_liquidity_usd: float | None = None
    line: float | None = None
    is_executable: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "sport": self.sport,
            "market_type": self.market_type,
            "selection": self.selection,
            "source": self.source,
            "observed_at_utc": self.observed_at_utc,
            "best_bid": self.best_bid,
            "best_ask": self.best_ask,
            "last_price": self.last_price,
            "american_odds": self.american_odds,
            "decimal_odds": self.decimal_odds,
            "raw_implied_probability": self.raw_implied_probability,
            "no_vig_probability": self.no_vig_probability,
            "depth_liquidity_usd": self.depth_liquidity_usd,
            "line": self.line,
            "is_executable": self.is_executable,
        }


@dataclass(frozen=True)
class PickRequest:
    event_start_utc: str
    event_id: str
    league: League
    away_team: str
    home_team: str
    market_type: MarketType
    selection: str
    line: float | None
    sportsbook: str
    american_odds: int
    model_probability: float
    model_uncertainty: float | None
    model_version: str
    rationale: str
    risks: str
    model_origin: ModelOrigin = ModelOrigin.ANALYST_ESTIMATE
    model_enabled: bool = True
    baseline_identifier: str | None = None
    observed_at_utc: str | None = None
    model_artifact_hash: str = ""
    calibration_method: str = "identity"
    calibration_version: str = "identity-v1"
    calibration_artifact_hash: str = ""
    feature_schema_version: str = "1"
    entity_map_version: str = "1"
    code_revision: str = "unknown"
    correlation_tags: tuple[str, ...] = ("same_event", "same_team_same_day", "same_league_same_day")
    decision_no_vig_probability: float | None = None
    decision_consensus_probability: float | None = None
    decision_consensus_line: float | None = None
    # Diagnostic only: each feature's real value at decision time, for audit.
    # The ledger has held columns for all of these since 2026-07-22 ("for
    # dashboard feature attribution") but PickRequest never carried the
    # values to populate them — every one of these was silently blank for
    # every real pick until 2026-07-25, not just pitcher_era_gap. Whichever
    # subset a given sport/artifact actually uses is populated from
    # candidate.feature_basis; the rest stay None. Never read back by any
    # code path — model_probability already has these baked in via the
    # artifact's fitted coefficients.
    elo_probability: float | None = None
    trend_gap: float | None = None
    defensive_trend_gap: float | None = None
    park_factor: float | None = None
    weather_factor: float | None = None
    pitcher_era_gap: float | None = None
    probable_starter_era_gap: float | None = None
    # Recurrence of the exact bug this block's own comment describes, found
    # 2026-08-04: defensive_trend_gap (active in NBA/WNBA v4's fitted
    # coefficients) and bullpen_weakness_gap (active in MLB v7's) both had a
    # reserved ledger.py column and a real value flowing through
    # candidate.feature_basis, but as_dict() below never serialized either
    # one -- silently blank for every real pick since each was added,
    # exactly like pitcher_era_gap was until 2026-07-25. Model probability
    # itself was never affected (artifact.probability() scores off the full
    # features dict directly, not this diagnostic passthrough) -- only the
    # audit trail was blind to what these two features actually saw.
    bullpen_weakness_gap: float | None = None
    # Same recurrence again, caught 2026-08-04 within hours of the fix above
    # shipping: starter_era_gap (active in MLB v8's fitted coefficients,
    # features/starter_history.py) was wired into candidate.feature_basis and
    # scored correctly, but never added here or to as_dict() -- confirmed
    # blank on the very first real live-logged v8 pick. Model probability
    # unaffected for the same reason as the bug above; audit trail only.
    starter_era_gap: float | None = None
    # Diagnostic only, same rule as the feature block above (P0-4, 2026-08-03):
    # the market-residual layer's calibrated_probability(model_p, market_p),
    # recorded for evidence/dashboard visibility. Never read back to size or
    # gate a real pick -- model_probability remains the only number eligibility
    # and sizing consume. None whenever no executable market price was matched
    # or the rolling settled window is still below the model's own minimum
    # sample (identity-fallback artifact).
    market_residual_probability: float | None = None
    # Comma-joined feature names that fell back to a neutral default for this
    # specific game (e.g. ESPN hasn't posted both starters yet) — surfaced as
    # a visible dashboard badge, not just buried in the rationale text.
    unavailable_features: str | None = None
    # Complete learned-model inputs and serving transform, serialized as JSON
    # so the generic string-valued ledger cannot turn it into a Python repr.
    model_input_snapshot_json: str | None = None
    # Stage 1 prospective evidence lineage. These are audit-only fields and
    # never change the forecast itself. Unknown provenance remains None.
    config_hash: str | None = None
    config_byte_sha256: str | None = None
    config_path: str | None = None
    model_artifact_byte_sha256: str | None = None
    model_artifact_path: str | None = None
    market_quote_observed_at_utc: str | None = None
    market_quote_timestamp_valid: bool | None = None
    market_quote_source: str | None = None
    market_quote_provenance: str | None = None
    market_quote_reconstructed: bool | None = None
    market_snapshot_hash: str | None = None
    market_snapshot_archive_path: str | None = None
    market_snapshot_record_id: str | None = None
    record_source: str | None = None
    is_backfill: bool | None = None
    # Stage 1 serving audit. ``model_probability`` is the effective value
    # consumed by eligibility; the raw model and market inputs remain
    # explicit so a settled decision can be reproduced exactly.
    model_probability_raw: float | None = None
    market_probability_at_decision: float | None = None
    serving_probability: float | None = None
    blend_weight: float | None = None
    blend_policy_artifact_hash: str | None = None
    blend_experiment_spec_hash: str | None = None
    blend_config_hash: str | None = None
    serving_policy_block_reason: str | None = None

    def validate(self, now: datetime | None = None) -> None:
        current = now or utc_now()
        if parse_utc(self.event_start_utc) <= current:
            raise ValueError(EVENT_STARTED_ERROR)
        if not self.event_id.strip() or not self.away_team.strip() or not self.home_team.strip():
            raise ValueError("event id and both teams are required")
        if self.away_team.strip().lower() == self.home_team.strip().lower():
            raise ValueError("away and home teams must differ")
        if self.market_type is MarketType.MONEYLINE:
            # "draw" is only meaningful for 3-way sports (soccer); grade_pick
            # grades it as its own binary yes/no rather than a margin bet.
            allowed = {"away", "home", "draw"}
            if self.line is not None:
                raise ValueError("moneyline calls must not have a line")
        elif self.market_type is MarketType.SPREAD:
            allowed = {"away", "home"}
            if self.line is None:
                raise ValueError("spread calls require a selection-relative line")
        elif self.market_type is MarketType.DOUBLE_CHANCE:
            allowed = {"1x", "x2", "12"}
            if self.line is not None:
                raise ValueError("double-chance calls must not have a line")
        elif self.market_type is MarketType.BTTS:
            # A binary yes/no on both teams scoring, no line -- same shape
            # as moneyline's "draw" case, not a totals-style line bet.
            allowed = {"yes", "no"}
            if self.line is not None:
                raise ValueError("btts calls must not have a line")
        elif self.market_type in (MarketType.NRFI, MarketType.YRFI):
            allowed = {"nrfi", "yrfi", "yes", "no", "over", "under"}
            if self.line is not None and self.line != 0.5:
                raise ValueError("nrfi/yrfi calls must have line=None or line=0.5")
        else:
            allowed = {"over", "under"}
            if self.line is None or self.line <= 0:
                raise ValueError("total calls require a positive line")

        if self.selection.lower() not in allowed:
            raise ValueError(f"selection must be one of {sorted(allowed)}")
        if not (-100000 < self.american_odds < 100000) or -99 <= self.american_odds <= 99:
            raise ValueError("American odds must be <= -100 or >= +100")
        if not 0 < self.model_probability < 1:
            raise ValueError("model probability must be between 0 and 1")
        if self.model_uncertainty is not None and not 0 <= self.model_uncertainty < 0.5:
            raise ValueError("model uncertainty must be in [0, 0.5)")
        if not self.model_version.strip() or not self.rationale.strip():
            raise ValueError("model version and rationale are required")
        if self.model_origin is ModelOrigin.MARKET_BASELINE:
            if self.baseline_identifier not in BASELINE_IDENTIFIERS:
                raise ValueError(f"market baseline requires one of {sorted(BASELINE_IDENTIFIERS)}")
        elif self.baseline_identifier is not None:
            raise ValueError("baseline identifier is valid only for market_baseline origin")
        if self.observed_at_utc is not None and parse_utc(self.observed_at_utc) > current:
            raise ValueError("observation timestamp cannot be in the future")
        if self.model_input_snapshot_json is not None:
            from .learned_replay import validate_decision_snapshot

            snapshot = json.loads(self.model_input_snapshot_json)
            validate_decision_snapshot(snapshot, self.as_dict())
            if parse_utc(snapshot["observed_at_utc"]) > current:
                raise ValueError("model input snapshot timestamp cannot be in the future")
        for name, probability in (
            ("decision_no_vig_probability", self.decision_no_vig_probability),
            ("decision_consensus_probability", self.decision_consensus_probability),
            ("model_probability_raw", self.model_probability_raw),
            ("market_probability_at_decision", self.market_probability_at_decision),
            ("serving_probability", self.serving_probability),
        ):
            if probability is not None and not 0 < probability < 1:
                raise ValueError(f"{name} must be between 0 and 1")

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_start_utc": self.event_start_utc,
            "event_id": self.event_id,
            "league": self.league.value,
            "away_team": self.away_team,
            "home_team": self.home_team,
            "market_type": self.market_type.value,
            "selection": self.selection.lower(),
            "line": self.line,
            "sportsbook": self.sportsbook,
            "american_odds": self.american_odds,
            "model_probability": self.model_probability,
            "model_uncertainty": self.model_uncertainty,
            "model_version": self.model_version,
            "rationale": self.rationale,
            "risks": self.risks,
            "model_origin": self.model_origin.value,
            "model_state_at_decision": "enabled" if self.model_enabled else "disabled",
            "baseline_identifier": self.baseline_identifier,
            "observed_at_utc": self.observed_at_utc,
            "model_artifact_hash": self.model_artifact_hash,
            "calibration_method": self.calibration_method,
            "calibration_version": self.calibration_version,
            "calibration_artifact_hash": self.calibration_artifact_hash,
            "feature_schema_version": self.feature_schema_version,
            "entity_map_version": self.entity_map_version,
            "code_revision": self.code_revision,
            "correlation_tags": list(self.correlation_tags),
            "decision_no_vig_probability": self.decision_no_vig_probability,
            "decision_consensus_probability": self.decision_consensus_probability,
            "decision_consensus_line": self.decision_consensus_line,
            "elo_probability": self.elo_probability,
            "trend_gap": self.trend_gap,
            "defensive_trend_gap": self.defensive_trend_gap,
            "park_factor": self.park_factor,
            "weather_factor": self.weather_factor,
            "pitcher_era_gap": self.pitcher_era_gap,
            "probable_starter_era_gap": self.probable_starter_era_gap,
            "bullpen_weakness_gap": self.bullpen_weakness_gap,
            "starter_era_gap": self.starter_era_gap,
            "market_residual_probability": self.market_residual_probability,
            "unavailable_features": self.unavailable_features,
            "model_input_snapshot_json": self.model_input_snapshot_json,
            "config_hash": self.config_hash,
            "config_byte_sha256": self.config_byte_sha256,
            "config_path": self.config_path,
            "model_artifact_byte_sha256": self.model_artifact_byte_sha256,
            "model_artifact_path": self.model_artifact_path,
            "market_quote_observed_at_utc": self.market_quote_observed_at_utc,
            "market_quote_timestamp_valid": self.market_quote_timestamp_valid,
            "market_quote_source": self.market_quote_source,
            "market_quote_provenance": self.market_quote_provenance,
            "market_quote_reconstructed": self.market_quote_reconstructed,
            "market_snapshot_hash": self.market_snapshot_hash,
            "market_snapshot_archive_path": self.market_snapshot_archive_path,
            "market_snapshot_record_id": self.market_snapshot_record_id,
            "record_source": self.record_source,
            "is_backfill": self.is_backfill,
            "model_probability_raw": self.model_probability_raw,
            "market_probability_at_decision": self.market_probability_at_decision,
            "serving_probability": self.serving_probability,
            "blend_weight": self.blend_weight,
            "blend_policy_artifact_hash": self.blend_policy_artifact_hash,
            "blend_experiment_spec_hash": self.blend_experiment_spec_hash,
            "blend_config_hash": self.blend_config_hash,
            "serving_policy_block_reason": self.serving_policy_block_reason,
        }
