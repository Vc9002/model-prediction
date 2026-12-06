"""AutoExecutionConfig / AutoExecutionResult and the builders of per-pass configs.

Mechanically split out of auto_executor.py; every name here is re-exported from
model_prediction.portfolio.auto_executor so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from typing import Any

from model_prediction.portfolio.auto_executor_cohorts import (
    BuyCohort,
    LedgerScope,
    _auto_buyer_sport_market,
    _row_in_cohort,
)
from model_prediction.portfolio.auto_executor_constants import (
    DEFAULT_AUTO_BUYER_MAX_EDGE,
    DEFAULT_AUTO_BUYER_MODE,
    DEFAULT_AUTO_BUYER_UNIT_VALUE_USD,
    DEFAULT_MAX_EVENT_LOOKAHEAD_HOURS,
    DEFAULT_MAX_MODEL_AGE_MINUTES,
    DEFAULT_WHITELIST_MODELS,
    EXPLICIT_BLACKLIST_MODELS,
    MAX_AUTO_BUYER_QUOTE_AGE_SECONDS,
    NCAAB_SPREAD_TRIAL_MODEL_IDS,
)

logger = logging.getLogger("model_prediction.auto_executor")


@dataclass(frozen=True)
class AutoExecutionConfig:
    unit_value_usd: float = DEFAULT_AUTO_BUYER_UNIT_VALUE_USD
    min_model_probability: float = 0.50  # Must be favored outcome (>= 50% win probability)
    min_edge: float = 0.035  # Minimum edge over market ask
    max_edge: float = DEFAULT_AUTO_BUYER_MAX_EDGE  # Maximum edge (capped at 12% to prevent phantom edges)
    max_daily_spend_usd: float = 25.0  # Daily budget cap
    max_game_stake_usd: float = 2.50  # Max dollars per game/pick
    min_shares: float = 1.0  # Polymarket minimum share size
    whitelisted_models: tuple[str, ...] = DEFAULT_WHITELIST_MODELS
    blacklisted_models: tuple[str, ...] = EXPLICIT_BLACKLIST_MODELS
    disabled_sport_markets: tuple[tuple[str, str], ...] = ()
    execute_live: bool = False  # Dry-run by default unless enabled/requested
    mode: str = DEFAULT_AUTO_BUYER_MODE  # "paper" (simulated fills, recorded) or "live" (real orders)
    max_event_lookahead_hours: float = DEFAULT_MAX_EVENT_LOOKAHEAD_HOURS
    max_model_age_minutes: float = DEFAULT_MAX_MODEL_AGE_MINUTES
    require_model_timestamp: bool = False
    max_daily_loss_usd: float | None = None  # Drawdown circuit breaker; None = disabled
    # Count unsettled live bets as possible losses against the stop. Off by default: at about $5 a bet
    # and a $50 stop it stops buying at roughly 9 unsettled bets.
    loss_stop_counts_open_bets: bool = False
    edge_scaled_sizing_enabled: bool = True  # Optimized: scales stake by edge within the per-game cap
    edge_scaling_min_fraction: float = (
        0.5  # Stake fraction of the per-game cap used at min_edge, when enabled
    )
    min_tennis_edge: float | None = 0.05  # Sport-specific tightened edge for Tennis (5.0%)
    max_tennis_price: float | None = 0.68  # Sport-specific ceiling on market price for Tennis (68¢)
    min_ncaaf_edge: float | None = 0.02  # Sport-specific calibrated edge for NCAAF (2.0%)
    max_ncaaf_edge: float | None = 0.12  # Sport-specific blowout edge cap for NCAAF (12.0%)
    max_moneyline_price: float | None = 0.65  # Ceiling on moneyline buy price (implied probability above 65%)
    auto_quarantine_underperforming: bool = True  # Dynamic circuit breaker against underperforming models
    auto_quarantine_min_picks: int = 15  # Minimum sample before evaluating rolling drawdown
    auto_quarantine_max_loss_roi: float = (
        -0.10
    )  # Auto-quarantine models worse than -10% ROI on rolling window
    max_quote_age_seconds: float = MAX_AUTO_BUYER_QUOTE_AGE_SECONDS
    refresh_stale_quotes: bool = True
    capture_missing_slates: bool = True
    # Wall-clock bound handed to capture_slate_snapshots (its own ``max_capture_seconds``). None: the
    # capture runs to completion, as every pass did before the live worker existed.
    capture_max_seconds: float | None = None
    # ``time.monotonic()`` value after which a pass starts no further slate capture or live quote
    # refresh. A pick whose quote cannot be refreshed in time is refused as stale and seen again by the
    # next run. None: unbounded.
    run_deadline: float | None = None
    # Slates already captured (or attempted) by an earlier pass of the same cycle, shared between those
    # passes: a capture cut short leaves its file stale, and the next pass must not spend the budget on
    # the same slate again. None: no sharing.
    attempted_slates: set[tuple[str, str]] | None = None
    paper_ncaab_spread_v6_trial: bool = False
    # Inert: nba_ml_v6_paper_trial passes this key in its config dict. The 2026-11-10 legacy NCAAB
    # v6 live bucket is gone (operator 2026-11-26); live cohorts come only from ``cohorts``.
    ncaab_spread_v6_live_bucket: tuple[float, float] | None = None
    cohorts: tuple[BuyCohort, ...] = ()
    # Cohort passes index only their own book's auto-buyer ledger (see _build_bought_index).
    dedup_own_ledger_only: bool = False
    # C9: re-read the state file before every live submission and stop the pass unless `enabled`
    # is still exactly True, so the kill switch also stops a cycle that is already running.
    recheck_enabled_before_submit: bool = False
    # The account's buying power read once per live cycle (run_auto_buyer_cycle). A live pass stops
    # with an `insufficient_cash` alarm before any order that would take this pass's committed spend
    # above it. None: no cash check (paper, preview and direct test construction).
    available_cash_usd: float | None = None
    # Paper twins only: count just these rows of the paper ledger (see LedgerScope). None everywhere else.
    ledger_scope: LedgerScope | None = None

    def __post_init__(self) -> None:
        if self.execute_live and self.mode != "live":
            object.__setattr__(self, "mode", "live")
        if self.ledger_scope is not None and (
            self.mode != "paper" or self.execute_live or not self.dedup_own_ledger_only
        ):
            raise ValueError("a ledger scope belongs to a paper cohort pass over its own ledger only")
        object.__setattr__(self, "cohorts", tuple(self.cohorts))
        # One book per config: an executing config can never carry a paper cohort, and a paper
        # config never a live one, so a paper row has no route to the order path.
        for cohort in self.cohorts:
            if not isinstance(cohort, BuyCohort) or cohort.mode != self.mode:
                raise ValueError(f"cohort {cohort!r} does not belong in a mode={self.mode!r} config")


@dataclass
class AutoExecutionResult:
    total_evaluated: int = 0
    rejected_not_open: int = 0
    whitelisted_count: int = 0
    rejected_not_whitelisted: int = 0
    rejected_not_qualified_decision: int = 0
    rejected_blacklist: int = 0
    rejected_future_slate: int = 0
    rejected_started: int = 0
    rejected_stale_open: int = 0
    rejected_stale_model: int = 0
    rejected_stale_quote: int = 0
    rejected_unmapped_market: int = 0
    rejected_unsupported_market: int = 0
    rejected_disabled_sport_market: int = 0
    rejected_input_unqualified: int = 0
    rejected_closed_market: int = 0
    rejected_below_win_probability: int = 0
    rejected_low_edge: int = 0
    rejected_unrealistic_edge: int = 0
    rejected_budget: int = 0
    rejected_dedup: int = 0
    rejected_min_topup: int = 0
    rejected_daily_loss_breaker: int = 0
    rejected_quarantined_model: int = 0
    rejected_live_calibration: int = 0
    # A v7-id cohort row whose ledger copies are not all tagged features.margin_engine == "v7".
    rejected_margin_engine: int = 0
    # A cohort row with a newer open row of the same model, event and market (the pre-tip re-price
    # wrote its replacement before retiring it): only the newest row is bought, never the stale side.
    rejected_superseded_open_row: int = 0
    # Live only: the row's tip time and the exchange snapshot's event start disagree by more than
    # TIP_TIME_TOLERANCE_SECONDS, the earlier of the two has passed, or the snapshot has no start.
    rejected_tip_time_mismatch: int = 0
    # Live rows aged 180-360 minutes that passed the model-age gate by the D-03 overnight extension.
    live_overnight_age_extended: int = 0
    cohort_matched: int = 0
    quarantined_models: list[str] = field(default_factory=list)
    submitted_orders: list[dict[str, Any]] = field(default_factory=list)
    dry_run_orders: list[dict[str, Any]] = field(default_factory=list)
    total_spend_usd: float = 0.0
    snapshot_captures: list[dict[str, Any]] = field(default_factory=list)
    # Live-pass alarms (unknown order, unrecorded order, fallback problem) and why live buying
    # stopped early in this pass, if it did.
    alarms: list[dict[str, Any]] = field(default_factory=list)
    live_halt_reason: str | None = None
    # Why each cohort row was not bought in this pass (auto_buyer_tracking.CohortSkipRecorder).
    cohort_skips: list[dict[str, Any]] = field(default_factory=list)


def _is_paper_ncaab_spread_v6_trial(row: dict[str, Any], config: AutoExecutionConfig) -> bool:
    """Allow one quarantined model through only in the isolated paper run."""
    model_id = str(row.get("model_id") or row.get("model_version") or "")
    return (
        config.paper_ncaab_spread_v6_trial
        and config.mode == "paper"
        and not config.execute_live
        and model_id in NCAAB_SPREAD_TRIAL_MODEL_IDS
        and _auto_buyer_sport_market(row) == ("ncaab", "spread")
    )


def _match_cohort(row: dict[str, Any], config: AutoExecutionConfig) -> BuyCohort | None:
    """The config's cohort this row belongs to, or None."""
    for cohort in config.cohorts:
        if _row_in_cohort(row, cohort):
            return cohort
    return None


def _parse_disabled_sport_markets(state: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """Parse the persisted ``disabled_sport_markets`` state entry into sport/market pairs.

    Single source of truth for both production config-builders (``run_auto_buyer_cycle``
    and ``AutoPolymarketBuyer.__init__``'s fallback) so a categorical block like the
    soccer/MLB disable can't silently apply on one path and not the other.
    """
    disabled_parsed: list[tuple[str, str]] = []
    for entry in state.get("disabled_sport_markets") or []:
        if isinstance(entry, str) and ":" in entry:
            sp, mk = entry.split(":", 1)
            disabled_parsed.append((sp.strip().lower(), mk.strip().lower()))
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            disabled_parsed.append((str(entry[0]).strip().lower(), str(entry[1]).strip().lower()))
    return tuple(disabled_parsed)


_SWITCH_OFF_TEXT = frozenset({"false", "0", "no", "off"})


def parse_state_switch(value: Any, *, name: str, default: bool = False, invalid: bool = False) -> bool:
    """Read an on/off setting from a state or trial file without Python truthiness.

    ``bool("false")`` is True, so a hand-edited ``"false"`` used to read as ON. Only a real boolean
    turns a setting on, as everywhere else in the state file (``enabled is True``); a missing key
    (None) takes ``default``; the usual spellings of off read off. Anything else, including the text
    "true", is unparseable: it reads as ``invalid`` and logs a warning. ``invalid`` is the safe value
    of the setting, so a caller that enables buying passes False (the default) and a caller whose
    ON state only shrinks stakes passes True.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str) and value.strip().lower() in _SWITCH_OFF_TEXT:
        return False
    logger.warning(
        "setting %s=%r is not a boolean; treating it as %s", name, value, "ON" if invalid else "OFF"
    )
    return invalid


def _base_auto_execution_kwargs_from_state(state: dict[str, Any]) -> dict[str, Any]:
    """Build the `AutoExecutionConfig` fields shared by every call site that
    derives config from saved state (`run_auto_buyer_cycle`'s cycle config and
    `AutoPolymarketBuyer.__init__`'s no-config fallback). Keeping this in one
    place is what the 2026-11-10 settlement-immutability bug in
    `auto_buyer_ledger.py` was a reminder of: two independently-maintained
    copies of load-bearing logic drift apart silently. Callers still set their
    own execute_live/mode/require_model_timestamp/max_quote_age_seconds/
    refresh_stale_quotes -- those differ by call site on purpose.
    """
    whitelisted = state.get("whitelist_models")
    blacklisted = state.get("blacklist_models")
    return {
        # `.get(key, default)`, not `.get(key) or default` -- a user-set 0.0
        # (e.g. disabling the min-edge filter) must survive, not get silently
        # replaced by the default.
        "unit_value_usd": float(state.get("unit_value_usd", DEFAULT_AUTO_BUYER_UNIT_VALUE_USD)),
        "min_edge": float(state.get("min_edge", 0.035)),
        "max_edge": float(state.get("max_edge", DEFAULT_AUTO_BUYER_MAX_EDGE)),
        "max_daily_spend_usd": float(state.get("max_daily_spend_usd", 250.0)),
        "max_game_stake_usd": float(state.get("max_game_stake_usd", 25.0)),
        "max_event_lookahead_hours": float(
            state.get("max_event_lookahead_hours", DEFAULT_MAX_EVENT_LOOKAHEAD_HOURS)
        ),
        "max_model_age_minutes": float(state.get("max_model_age_minutes", DEFAULT_MAX_MODEL_AGE_MINUTES)),
        "whitelisted_models": tuple(whitelisted) if whitelisted is not None else DEFAULT_WHITELIST_MODELS,
        "blacklisted_models": tuple(blacklisted) if blacklisted is not None else EXPLICIT_BLACKLIST_MODELS,
        "disabled_sport_markets": _parse_disabled_sport_markets(state),
        "loss_stop_counts_open_bets": state.get("loss_stop_counts_open_bets") is True,
        "max_daily_loss_usd": (
            float(state["max_daily_loss_usd"])
            if state.get("max_daily_loss_usd") is not None
            else round(float(state.get("max_daily_spend_usd") or 250.0) * 0.5, 2)
        ),
        # Scaling only ever shrinks a stake (never above the per-game cap), so an unparseable value
        # keeps it ON; a missing key stays off, as before.
        "edge_scaled_sizing_enabled": parse_state_switch(
            state.get("edge_scaled_sizing_enabled"), name="edge_scaled_sizing_enabled", invalid=True
        ),
        "edge_scaling_min_fraction": float(state.get("edge_scaling_min_fraction", 0.5)),
        "min_tennis_edge": state.get("min_tennis_edge"),
        "max_tennis_price": state.get("max_tennis_price"),
    }


def _cycle_gate_kwargs(state: dict[str, Any]) -> dict[str, Any]:
    """Gate values every cycle pass (global and cohort) takes from saved state."""
    return {
        "min_model_probability": float(state.get("min_model_probability", 0.50)),
        "min_ncaaf_edge": (
            float(state["min_ncaaf_edge"]) if state.get("min_ncaaf_edge") is not None else 0.02
        ),
        "max_ncaaf_edge": (
            float(state["max_ncaaf_edge"]) if state.get("max_ncaaf_edge") is not None else 0.08
        ),
        "max_moneyline_price": (
            float(state["max_moneyline_price"]) if state.get("max_moneyline_price") is not None else 0.72
        ),
    }


def _cohort_pass_config(
    state: dict[str, Any],
    *,
    cohorts: tuple[BuyCohort, ...],
    mode: str,
    execute_live: bool,
    **overrides: Any,
) -> AutoExecutionConfig:
    """One book's cohort pass: whitelists nothing, so only its own cohorts can buy. A fresh ask
    (300 s, live refresh) measures the live-ask edge window in either book."""
    return AutoExecutionConfig(
        **{
            **_base_auto_execution_kwargs_from_state(state),
            "whitelisted_models": (),
            # D-06 (operator decision 2026-11-25): no cohort book auto-quarantines. The paper book
            # exists to measure its cohort; the live book gets an advisory drawdown warning instead
            # of a latch that silently stops an operator-approved cohort.
            "auto_quarantine_underperforming": False,
            **overrides,
        },
        **_cycle_gate_kwargs(state),
        cohorts=cohorts,
        mode=mode,
        execute_live=execute_live,
        require_model_timestamp=True,
        max_quote_age_seconds=MAX_AUTO_BUYER_QUOTE_AGE_SECONDS,
        refresh_stale_quotes=True,
        dedup_own_ledger_only=True,
        recheck_enabled_before_submit=mode == "live",
    )


def _merge_results(parts: list[AutoExecutionResult]) -> AutoExecutionResult:
    """One result from several passes over disjoint rows: counters add, lists join."""
    merged = AutoExecutionResult()
    for part in parts:
        for spec in dataclass_fields(AutoExecutionResult):
            value = getattr(part, spec.name)
            if isinstance(value, list):
                getattr(merged, spec.name).extend(value)
            elif isinstance(value, (int, float)):
                setattr(merged, spec.name, getattr(merged, spec.name) + value)
            elif getattr(merged, spec.name) is None:
                setattr(merged, spec.name, value)
    return merged


def _skipped_cohort_pass(
    label: str, cohorts: tuple[BuyCohort, ...], reason: str = "enabled is not true"
) -> dict[str, Any]:
    return {"mode": label, "cohorts": [c.label for c in cohorts], "skipped": reason}


def _preview_pass_overrides(preview: bool, preview_lookahead_hours: float | None) -> dict[str, Any]:
    """Config overrides a preview applies to every pass for that call only.

    A widened lookahead also turns slate capture off: a 12-hour capture burst takes minutes and
    meets the gateway 429 limit, so rows whose contracts are not already in the snapshot files
    show as unmapped. A default-lookahead preview still captures missing snapshot slates (market
    data only) and, never executing, does not read exchange positions into the dedup index.
    """
    if not preview or preview_lookahead_hours is None:
        return {}
    try:
        hours = float(preview_lookahead_hours)
    except (TypeError, ValueError):
        return {}
    if not math.isfinite(hours) or hours <= 0:
        return {}
    return {"max_event_lookahead_hours": hours, "capture_missing_slates": False}
