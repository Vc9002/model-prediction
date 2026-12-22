"""Pick ledger: xlsx-backed, audit-chained.

Atomicity note: every mutation appends to the audit chain (``self.audit.
append``) BEFORE writing the ledger row (``self._write_rows``), not after.
The two are separate files with separate locks -- true cross-file atomicity
would need a real transaction log, which doesn't exist here -- so a crash
between the two calls is possible either way. Audit-first makes that crash's
failure mode recoverable rather than silent: the worst case becomes an audit
event describing a mutation that never actually landed in the ledger,
detectable by comparing the two (an audit event with no matching row/state).
For mutations keyed on an EXISTING pick_id (``settle``, ``void``,
``remove_open_rows``, ``archive_settled_rows``, ``update_closing``,
``review_loss``, ``score_research``), retrying the identical call after such a crash is
genuinely idempotent -- e.g. ``settle`` short-circuits if the row is already
settled with the same scores. ``append_evaluated`` is the one exception:
its pick_id is a fresh ``uuid4()`` per call (not derived from the request),
so a retry after a crash creates a NEW row under a NEW id rather than
completing the crashed one -- the crashed attempt's audit event stays a
real, honestly-visible orphan (an audit trail says an append was tried and
didn't land), which is still strictly better than the old failure mode: a
real ledger mutation with no audit event at all, permanently invisible to
``verify-chain`` and impossible to reconstruct after the fact.
``write_xlsx_rows_atomic`` is "atomic" only with respect to the ledger
*file itself* (temp file + rename, so a crash mid-write never corrupts it)
-- it says nothing about the audit log, which is exactly the gap this
ordering addresses.
"""

from __future__ import annotations

import json
import logging
import shutil

logger = logging.getLogger(__name__)
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from model_prediction.filelock import lock_exclusive, unlock

from .audit import AuditLog
from .calibration import calibration_metrics
from .clv_exclusions import is_pre_fix_ncaab_close
from .domain import (
    EASTERN,
    LOSS_CLASSIFICATIONS,
    RETIRED_STATUSES,
    MarketType,
    ModelOrigin,
    PickRequest,
    PickResult,
    PickStatus,
    is_qualified_row,
    is_research_row,
    iso_utc,
    legacy_record_type,
    parse_utc,
    utc_now,
)
from .eligibility import EligibilityResult
from .model_ledger import defer_model_ledger_writes, record_from_pick_request, settle_from_pick_row
from .pricing import (
    american_to_decimal,
    grade_pick,
    implied_probability,
    probability_to_american,
    profit_units,
)
from .runtime_ledger_store import LedgerMutation, RuntimeLedgerDuplicateError, RuntimeLedgerStore
from .units import Exposure, edge_scaled_units
from .xlsx_ledger import read_xlsx_rows, write_xlsx_rows_atomic

# Exposure "day" boundaries follow US Eastern time, not UTC. A 10pm ET slate
# would otherwise straddle two UTC cap windows and reset caps mid-slate.
EXPOSURE_TIMEZONE = EASTERN

# fcntl.flock(LOCK_EX) blocks indefinitely with no built-in timeout -- a
# hung holder (not crashed; POSIX auto-releases on process death) would
# otherwise wedge every other reader/writer forever with no diagnostic.
LOCK_TIMEOUT_SECONDS = 30
LOCK_POLL_INTERVAL_SECONDS = 0.1

PREDICTION_MARKET_SPORTSBOOKS = frozenset({"kalshi", "polymarket", "polymarket_us", "prediction_market"})


_DEFERRED_XLSX_EXPORTS_LOCK = threading.RLock()
_DEFERRED_XLSX_EXPORTS_DEPTH = 0
_DEFERRED_XLSX_EXPORTS: dict[Path, PickLedger] = {}


@contextmanager
def defer_sqlite_xlsx_exports() -> Iterator[None]:
    """Batch disposable XLSX projections while SQLite remains canonical.

    Daily settlement and forecasting can mutate the same sport ledger hundreds
    of times. Rebuilding the complete workbook after every canonical SQLite
    commit makes that workload quadratic in ledger size. While this context is
    active, each dirty projection is registered and rebuilt once on exit.

    The registry is process-wide rather than context-local because the daily
    forecast fans work out through ``ThreadPoolExecutor`` workers. Canonical
    SQLite commits and audit events are still performed synchronously for every
    mutation; only the disposable XLSX export is deferred.
    """
    global _DEFERRED_XLSX_EXPORTS_DEPTH
    with _DEFERRED_XLSX_EXPORTS_LOCK:
        _DEFERRED_XLSX_EXPORTS_DEPTH += 1
    try:
        # The per-model workbooks are rewritten whole on every append (~90% of one append's cost,
        # measured 2026-11-22); they are spooled and folded once when this context exits.
        with defer_model_ledger_writes():
            yield
    finally:
        ledgers: list[PickLedger] = []
        with _DEFERRED_XLSX_EXPORTS_LOCK:
            _DEFERRED_XLSX_EXPORTS_DEPTH -= 1
            if _DEFERRED_XLSX_EXPORTS_DEPTH == 0:
                ledgers = list(_DEFERRED_XLSX_EXPORTS.values())
                _DEFERRED_XLSX_EXPORTS.clear()
        for ledger in ledgers:
            try:
                ledger.rebuild_xlsx_projection()
            except Exception:
                logging.getLogger(__name__).warning(
                    "deferred xlsx projection rebuild failed for %s",
                    ledger.path,
                    exc_info=True,
                )
                if ledger.mirror is not None:
                    _parity_alarm(ledger.mirror, f"deferred export write {ledger.path}")


def _sqlite_xlsx_export_deferred() -> bool:
    """Whether a deferral context is active, without registering a ledger as dirty."""
    with _DEFERRED_XLSX_EXPORTS_LOCK:
        return _DEFERRED_XLSX_EXPORTS_DEPTH > 0


def _defer_sqlite_xlsx_export(ledger: PickLedger) -> bool:
    with _DEFERRED_XLSX_EXPORTS_LOCK:
        if _DEFERRED_XLSX_EXPORTS_DEPTH <= 0:
            return False
        _DEFERRED_XLSX_EXPORTS[ledger.path.resolve()] = ledger
        return True


class LedgerLockTimeout(TimeoutError):
    """Raised when a ledger file lock can't be acquired within the timeout."""


def _settlement_pnl(
    *,
    result: PickResult,
    units: float,
    sportsbook: object,
    decimal_odds: float,
    entry_probability: float,
    binary_contract_settlement_value: float | None,
) -> float:
    """Return P&L from immutable decision-time economics.

    Exchange contracts settle from their recorded entry probability. Sportsbook
    rows settle from their recorded decimal odds. Do not infer the venue from a
    common price such as -110: consensus and MLB v9 sportsbook rows legitimately
    use that price too.
    """
    normalized_sportsbook = str(sportsbook or "").strip().lower()
    is_prediction_market = normalized_sportsbook in PREDICTION_MARKET_SPORTSBOOKS
    if binary_contract_settlement_value is not None or is_prediction_market:
        if not 0 < entry_probability < 1:
            raise ValueError("prediction-market settlement requires a valid decision-time entry price")
        settlement_value = binary_contract_settlement_value
        if settlement_value is None:
            if result is PickResult.PUSH:
                return 0.0
            settlement_value = 1.0 if result is PickResult.WIN else 0.0
        return units * (settlement_value / entry_probability - 1.0)
    return profit_units(
        result,
        units,
        decimal_odds if decimal_odds > 0 else 1.909091,
    )


def _acquire_exclusive_lock(fileno: int, path: Path, timeout: float = LOCK_TIMEOUT_SECONDS) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            lock_exclusive(fileno, blocking=False)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise LedgerLockTimeout(
                    f"could not acquire lock on {path} within {timeout}s -- "
                    "another process may be hung while holding it"
                ) from None
            time.sleep(LOCK_POLL_INTERVAL_SECONDS)


# Same-process threads (the daily job's ThreadPoolExecutor fan-out) used to
# discover contention only via _acquire_exclusive_lock's 100ms poll loop,
# which is correct but built for cross-process safety and far slower than an
# in-memory primitive for the common same-process case. Serializing
# same-process callers through this lock first means at most one thread per
# process ever attempts the fcntl acquire at a time, so that acquire is
# normally uncontended, while the poll loop stays reserved for genuine
# cross-process contention (a second process -- CLI re-run, dashboard,
# supervisor -- holding the fcntl lock), which is exactly what
# LOCK_TIMEOUT_SECONDS/LedgerLockTimeout exist to diagnose.
_PROCESS_LOCAL_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCAL_LOCKS: dict[Path, threading.Lock] = {}


def _process_local_lock(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _PROCESS_LOCAL_LOCKS_GUARD:
        lock = _PROCESS_LOCAL_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCAL_LOCKS[resolved] = lock
        return lock


LEDGER_SCHEMA_VERSION = "4"
LEGACY_FIELDNAMES = [
    "pick_id",
    "created_at_utc",
    "event_start_utc",
    "event_id",
    "league",
    "away_team",
    "home_team",
    "market_type",
    "selection",
    "line",
    "sportsbook",
    "american_odds",
    "decimal_odds",
    "market_implied_probability",
    "model_probability",
    "model_uncertainty",
    "edge",
    "confidence_score",
    "units",
    "model_version",
    "status",
    "result",
    "away_score",
    "home_score",
    "closing_line",
    "closing_american_odds",
    "closing_implied_probability",
    "probability_clv",
    "pnl_units",
    "settled_at_utc",
    "rationale",
    "risks",
    "review_status",
    "loss_classification",
    "loss_cause",
    "corrective_action",
    "call_type",
]
FIELDNAMES = [
    *LEGACY_FIELDNAMES,
    "ledger_schema_version",
    "record_type",
    "decision",
    "reason_code",
    "canonical_away_team_id",
    "canonical_away_team_name",
    "original_away_team",
    "canonical_home_team_id",
    "canonical_home_team_name",
    "original_home_team",
    "banned_team_id",
    "banned_team_name",
    "model_origin",
    "baseline_identifier",
    "model_state_at_decision",
    "model_artifact_hash",
    "calibration_method",
    "calibration_version",
    "calibration_artifact_hash",
    "feature_schema_version",
    "entity_map_version",
    "code_revision",
    "observed_at_utc",
    "correlation_tags",
    "decision_line",
    "decision_american_odds",
    "decision_decimal_odds",
    "decision_raw_implied_probability",
    "decision_no_vig_probability",
    "decision_consensus_probability",
    "decision_consensus_line",
    "closing_decimal_odds",
    "closing_raw_implied_probability",
    "closing_no_vig_probability",
    "closing_consensus_probability",
    "closing_consensus_line",
    "legacy_units",
    "void_reason",
    "research_score_units",
    "research_pnl_units",
    "research_scored_at_utc",
    "research_scoring_note",
    # Original model_version when a migration rewrote lineage in place
    # (e.g. the 2026-07 v3->v4 MLB migration). Empty for native rows.
    "migrated_from_version",
    # Feature value columns — one per active model feature, populated at prediction time
    # Added 2026-07-22 for dashboard feature attribution
    "elo_probability",
    "trend_gap",
    "park_factor",
    "weather_factor",
    "pitcher_era_gap",
    "probable_starter_era_gap",
    "unavailable_features",
    "defensive_trend_gap",
    "neutral_elo_rating_difference",
    # Active MLB v7 moneyline feature (features/bullpen.py); column existed
    # nowhere until 2026-08-04 -- see PickRequest.bullpen_weakness_gap's
    # comment for why this was silently blank on every real pick since v7
    # shipped 2026-07-30.
    "bullpen_weakness_gap",
    # Active MLB v8 moneyline feature (features/starter_history.py); same
    # recurrence as bullpen_weakness_gap above, caught 2026-08-04 within
    # hours of that fix shipping.
    "starter_era_gap",
    # Schedule / roadmap challenger feature columns
    "rest_disparity",
    "back_to_back_gap",
    "games_last_7_gap",
    "schedule_missingness",
    # Market-residual layer's calibrated_probability(model_p, market_p),
    # diagnostic only -- see PickRequest.market_residual_probability (P0-4).
    "market_residual_probability",
    # Operator directive, 2026-08-02: an honest label distinct from
    # record_type. QUALIFIED_SHADOW_CALL means "cleared this sport's trust/
    # provenance/edge gates" -- for MLB/WNBA/NBA/NFL (evaluate_eligibility)
    # that no longer requires positive edge at all (operator directive,
    # 2026-07-26: disagreement/exposure/edge stopped gating CALL vs NO_CALL).
    # trade_candidate = edge > 0 always, regardless of record_type or which
    # ledger a row lands in, so "the model favors this side" and "this is
    # genuinely positive expected value against the executable price" stay
    # visibly distinct instead of both hiding behind one QUALIFIED label.
    "trade_candidate",
    "config_hash",
    "config_byte_sha256",
    "config_path",
    "model_artifact_byte_sha256",
    "model_artifact_path",
    "market_quote_observed_at_utc",
    "market_quote_timestamp_valid",
    "market_quote_source",
    "market_quote_provenance",
    "market_quote_reconstructed",
    "market_snapshot_hash",
    "market_snapshot_archive_path",
    "market_snapshot_record_id",
    "record_source",
    "is_backfill",
    "model_probability_raw",
    "market_probability_at_decision",
    "serving_probability",
    "blend_weight",
    "blend_policy_artifact_hash",
    "blend_experiment_spec_hash",
    "blend_config_hash",
    "serving_policy_block_reason",
    "model_input_snapshot_json",
]
FEATURE_PAYLOAD_SCHEMA_VERSION = "ledger-row-features-v1"
FEATURE_VALUE_FIELDS = (
    "elo_probability",
    "trend_gap",
    "park_factor",
    "weather_factor",
    "pitcher_era_gap",
    "probable_starter_era_gap",
    "defensive_trend_gap",
    "neutral_elo_rating_difference",
    "bullpen_weakness_gap",
    "starter_era_gap",
    "rest_disparity",
    "back_to_back_gap",
    "games_last_7_gap",
    "schedule_missingness",
    "market_residual_probability",
)
DECISION_FIELDS = {
    "pick_id",
    "created_at_utc",
    "event_start_utc",
    "event_id",
    "league",
    "away_team",
    "home_team",
    "market_type",
    "selection",
    "line",
    "sportsbook",
    "american_odds",
    "decimal_odds",
    "market_implied_probability",
    "model_probability",
    "model_uncertainty",
    "edge",
    "trade_candidate",
    "confidence_score",
    "units",
    "model_version",
    "rationale",
    "risks",
    "call_type",
    "record_type",
    "decision",
    "reason_code",
    "canonical_away_team_id",
    "canonical_home_team_id",
    "model_origin",
    "baseline_identifier",
    "model_state_at_decision",
    "model_artifact_hash",
    "calibration_version",
    "calibration_artifact_hash",
    "feature_schema_version",
    "entity_map_version",
    "code_revision",
    "observed_at_utc",
    "correlation_tags",
    "decision_line",
    "decision_american_odds",
    "decision_decimal_odds",
    "decision_raw_implied_probability",
    "decision_no_vig_probability",
    "decision_consensus_probability",
    "decision_consensus_line",
    "legacy_units",
    "config_hash",
    "config_byte_sha256",
    "config_path",
    "model_artifact_byte_sha256",
    "model_artifact_path",
    "market_quote_observed_at_utc",
    "market_quote_timestamp_valid",
    "market_quote_source",
    "market_quote_provenance",
    "market_quote_reconstructed",
    "market_snapshot_hash",
    "market_snapshot_archive_path",
    "market_snapshot_record_id",
    "record_source",
    "is_backfill",
    "model_probability_raw",
    "market_probability_at_decision",
    "serving_probability",
    "blend_weight",
    "blend_policy_artifact_hash",
    "blend_experiment_spec_hash",
    "blend_config_hash",
    "serving_policy_block_reason",
    "model_input_snapshot_json",
}


def _market_duplicate_key(
    event_id: str,
    market_type: str,
    line: str,
    sportsbook: str,
    model_version: str,
) -> tuple[str, str, str, str, str]:
    normalized_line = line
    if line:
        with suppress(ValueError):
            normalized_line = str(abs(float(line)))
    return (event_id, market_type, normalized_line, sportsbook.casefold(), model_version)


class DuplicatePickError(ValueError):
    def __init__(self, pick_id: str) -> None:
        self.pick_id = pick_id
        super().__init__(f"duplicate call already logged as {pick_id}")


class _NullAuditLog:
    """Swapped in for a retired PickLedger's ``self.audit``.

    This module's own docstring documents audit-before-write as deliberate:
    a crash between the two calls leaves "an audit event describing a
    mutation that never actually landed in the ledger, detectable by
    comparing the two." That's the right tradeoff for a real ledger, where
    the missing row is a transient, retriable crash artifact. It is the
    wrong tradeoff for a retired ledger, where _write_rows() is a permanent,
    intentional no-op -- the row will never land, on any retry, ever. Found
    2026-08-11 during the first live run after PR #18: real audit events
    accumulated for MLB/WNBA picks that never persisted to disk, growing
    verify-chain's created_but_absent_without_removal_event count every day
    Main stays retired rather than describing a bounded, one-time gap.
    """

    def append(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}


def _num(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parity_alarm(mirror: RuntimeLedgerStore, message: str) -> None:
    """Record a mirror failure so monitoring can see the parity DEGRADED
    state — never raise; the legacy write is authoritative in phase 1."""
    try:
        alarm_path = mirror.paths.ledgers_root / "parity_alarm.jsonl"
        alarm_path.parent.mkdir(parents=True, exist_ok=True)
        with alarm_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {"at_utc": iso_utc(utc_now()), "message": message},
                    separators=(",", ":"),
                )
                + "\n"
            )
    except Exception:
        logging.getLogger(__name__).debug("parity alarm write failed", exc_info=True)


def _edge_sized_units(request: PickRequest, eligibility: EligibilityResult) -> float:
    """The one stake rule for Flat, qualified Main and downgraded Main, so a decision sizes the
    same on every tier. Every market (moneyline and NCAAF Over included) scales 1.0U-2.0U by
    edge; the 1.0U caps were removed by operator directive 2026-11-25.

    A model's own size (anything but 1.0) is kept; otherwise edge_scaled_units re-sizes it, and
    a result still at 1.0U or less gets the raw-edge bump. ``units_cap`` always binds last.
    """
    market_p = implied_probability(request.american_odds) if request.american_odds else 0.5
    calc_edge = max(0.0, request.model_probability - market_p)
    units = (
        eligibility.units
        if (eligibility.units > 0 and eligibility.units != 1.0)
        else edge_scaled_units(
            request.model_probability,
            request.model_uncertainty or 0.02,
            request.american_odds,
            market_type=request.market_type,
        )
    )
    if units <= 1.0 and calc_edge > 0.01:
        units = round(1.0 + min(1.0, calc_edge / 0.08), 2)
    if eligibility.units_cap is not None:
        units = min(units, max(0.0, float(eligibility.units_cap)))
    return units


class PickLedger:
    def __init__(
        self,
        path: str | Path,
        audit_path: str | Path | None = None,
        research_score_units: float | None = None,
        research_scoring_mode: str = "fixed",
        research_scoring_note: str = "fixed-stake hypothetical research scoring",
        retired: bool = False,
        model_ledgers_dir: str | Path | None = None,
        tier: str | None = None,
        mirror: RuntimeLedgerStore | None = None,
        sport: str | None = None,
        authority: str = "xlsx",
    ) -> None:
        self.path = Path(path)
        # Canonical per-model evidence directory. Defaults to the legacy
        # tier-relative location (path.parent / "model_ledgers"), but callers
        # pass the canonical data/model_ledgers so every tier mirrors into ONE
        # per-model ledger — the dedupe key already assumes Main/Flat/Research/
        # Gated collapse into a single row for one real decision.
        self.model_ledgers_dir = (
            Path(model_ledgers_dir) if model_ledgers_dir is not None else self.path.parent / "model_ledgers"
        )
        # Dual-write (G4): when a tier + mirror are supplied, every
        # mutation is mirrored into the runtime ledger store. The XLSX
        # stays authoritative; mirror failures are parity alarms, never
        # ledger failures. tier=None keeps the legacy no-mirror behavior.
        self.tier = tier
        self.mirror = mirror
        if authority not in ("xlsx", "sqlite"):
            raise ValueError("authority must be 'xlsx' or 'sqlite'")
        self.authority = authority
        # Canonical sport comes from the constructor, NOT the row's
        # league field (a tennis row's league is WTA/ATP — using it as
        # the mirror sport would split one tier across sport labels and
        # silently break parity, found live on flat/tennis).
        self.sport = str(sport).lower() if sport else None
        if self.path.suffix.casefold() != ".xlsx":
            raise ValueError("the active picks ledger must be an .xlsx workbook")
        if research_score_units is not None and research_score_units <= 0:
            raise ValueError("research scoring units must be positive")
        if research_scoring_mode not in {"fixed", "model_recommended"}:
            raise ValueError("research scoring mode must be fixed or model_recommended")
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.audit = (
            _NullAuditLog() if retired else AuditLog(audit_path or self.path.with_name("events.jsonl"))
        )
        self.research_score_units = research_score_units
        self.research_scoring_mode = research_scoring_mode
        self.research_scoring_note = research_scoring_note
        # A retired ledger (e.g. data/main after the 2026-08-10 archival --
        # see main_ledgers.py's module docstring) must never touch disk: not
        # a fresh empty workbook, not the parent directory, not a .lock
        # marker. initialize() and _write_rows() both short-circuit before
        # any filesystem call. rows()/_read_unlocked() already treat a
        # missing path as an empty ledger, which is exactly the behavior a
        # retired ledger needs -- no separate read-side branch required.
        self.retired = retired

    @contextmanager
    def lock_exclusive(self) -> Iterator[None]:
        """Hold the ledger file lock across exposure-sensitive operations.

        Use this when you need to read-ed-check-append as one atomic step
        (e.g. reading current exposure, verifying caps, then appending a
        new pick).  The daily pipeline already serializes via daily_lock,
        but manual CLI re-runs can race without this.
        """
        with self._lock():
            yield

    @contextmanager
    def _lock(self) -> Iterator[None]:
        if self.retired:
            # No parent directory, no .lock marker -- a retired ledger has
            # no real concurrent writers to serialize against, since
            # _write_rows() below never lets anything reach disk. Every
            # mutating method (initialize, _append_record, settle, void,
            # update_closing, review_loss, score_research, _set_legacy_units)
            # goes through this one context manager, so this single guard
            # covers all of them without touching their bodies.
            yield
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        process_lock = _process_local_lock(self.lock_path)
        if not process_lock.acquire(timeout=LOCK_TIMEOUT_SECONDS):
            raise LedgerLockTimeout(
                f"could not acquire in-process lock on {self.lock_path} within "
                f"{LOCK_TIMEOUT_SECONDS}s -- another thread in this process may be "
                "hung while holding it"
            )
        try:
            with self.lock_path.open("a+") as lock:
                _acquire_exclusive_lock(lock.fileno(), self.lock_path)
                try:
                    yield
                finally:
                    unlock(lock.fileno())
        finally:
            process_lock.release()

    def initialize(self) -> None:
        # Known residual gap in the audit-first ordering this module
        # otherwise follows (see module docstring): _migrate_if_needed is
        # called opportunistically from many mutating methods, not just
        # here, so restructuring it to audit-append before its own write
        # would touch every call site. Schema migration is a rare, one-time
        # event per ledger file (not part of the hot pick-lifecycle path),
        # so this stays lower priority than the fixes above.
        # SQLite authority never bootstraps or migrates from its XLSX export.
        # In particular, a missing projection must not be recreated as an empty
        # workbook while canonical rows already exist.
        if self.authority == "sqlite":
            return
        migrated_from: str | None = None
        with self._lock():
            if not self.path.exists() or self.path.stat().st_size == 0:
                self._write_rows([])
            else:
                migrated_from = self._migrate_if_needed()
        if migrated_from:
            self.audit.append(
                "ledger_migrated",
                str(self.path),
                {
                    "from_schema": migrated_from,
                    "to_schema": LEDGER_SCHEMA_VERSION,
                    "backup": str(self._backup_path(migrated_from)),
                },
            )

    def rows(self, filters: dict[str, str] | None = None) -> list[dict[str, str]]:
        self.initialize()
        if self.retired and not self.path.exists():
            # initialize() is a no-op for a retired ledger, so the workbook
            # genuinely does not exist -- read_xlsx_rows() would raise
            # FileNotFoundError via openpyxl. Same "missing means empty"
            # contract _read_unlocked() already uses, and the same one the
            # dashboard's picks reader already relies on post-archival.
            return self._filter_rows([], filters or {})
        # An event_id filter reads that event's rows through idx_ledger_records_event instead of decoding
        # the whole sport's slice first (~1 s a read on a busy sport, run once per contract per forecast).
        # _filter_rows still applies every filter, so the narrowing can only drop rows it would drop, and
        # stable_order keeps equal-timestamp rows in the order the full read returns them.
        event_id = (filters or {}).get("event_id")
        narrowed = event_id if isinstance(event_id, str) and event_id else None
        return self._filter_rows(
            self._read_unlocked(event_id=narrowed, stable_order=narrowed is not None), filters or {}
        )

    def open_rows(self) -> list[dict[str, str]]:
        """The ``status == "open"`` rows of ``rows()``, in the same order.

        Settlement acts on open rows only; under sqlite authority they are found through the
        partial index on open contracts instead of decoding every settled row's JSON payload.
        """
        if self.authority != "sqlite":
            return [row for row in self.rows() if row["status"] == PickStatus.OPEN.value]
        self.initialize()
        if self.retired and not self.path.exists():
            # Same "missing means empty" contract as rows().
            return []
        return self._read_unlocked(open_only=True)

    def export_rows(self) -> list[dict[str, str]]:
        """Read the XLSX projection directly, regardless of ledger authority.

        Parity and repair tooling must compare the physical export with the
        canonical store. Calling ``rows()`` after the SQLite cutover would read
        SQLite twice and manufacture a false-green parity result.
        """
        if not self.path.exists() or self.path.stat().st_size == 0:
            return []
        headers, rows = read_xlsx_rows(self.path)
        if headers != FIELDNAMES:
            raise ValueError("picks.xlsx schema does not match this code version")
        return rows

    def rebuild_xlsx_projection(self) -> int:
        """Replace the disposable XLSX export from canonical SQLite rows."""
        if self.authority != "sqlite":
            raise ValueError("XLSX projection rebuild requires sqlite authority")
        with self._lock():
            rows = self._read_unlocked()
            self._write_rows_unchecked(rows)
        return len(rows)

    def exposure(
        self,
        request: PickRequest,
        now: datetime | None = None,
        canonical_team_ids: tuple[str, str] | None = None,
    ) -> Exposure:
        current = now or utc_now()
        today = current.astimezone(EXPOSURE_TIMEZONE).date().isoformat()
        daily = league_daily = event = team_daily = 0.0
        request_teams = {request.away_team.casefold(), request.home_team.casefold()}
        if canonical_team_ids:
            request_teams.update(team_id.casefold() for team_id in canonical_team_ids)
        for row in self._exposure_rows(request, current):
            if not is_qualified_row(row) or row["decision"] != "CALL":
                continue
            # An OPEN row for this exact same bet (event + market + selection)
            # is this decision's own still-pending prior instance, not
            # competing exposure -- e.g. flat re-evaluating a game main
            # already logged a real open call for. Without this exclusion it
            # double-counts against itself and collapses to a much smaller
            # size than the same decision gets when sized fresh (main clears
            # its own open row before re-forecasting the same event, so it
            # never sees this self-collision; only a second ledger reading
            # main's still-open row can). Settled rows are never excluded --
            # audit/reporting queries for an already-decided bet expect its
            # own settled exposure to still show up.
            is_same_bet = (
                row["status"] == PickStatus.OPEN.value
                and row["event_id"] == request.event_id
                and row["market_type"] == request.market_type.value
                and row["selection"] == request.selection.lower()
            )
            units = float(row["units"] or 0)
            try:
                row_day = parse_utc(row["created_at_utc"]).astimezone(EXPOSURE_TIMEZONE).date().isoformat()
            except (KeyError, ValueError):
                row_day = ""
            if row_day == today and not is_same_bet:
                daily += units
                if row["league"] == request.league.value:
                    league_daily += units
                row_teams = {
                    row["canonical_away_team_id"].casefold(),
                    row["canonical_home_team_id"].casefold(),
                    row["away_team"].casefold(),
                    row["home_team"].casefold(),
                    row["original_away_team"].casefold(),
                    row["original_home_team"].casefold(),
                }
                if request_teams & row_teams:
                    team_daily += units
            if row["event_id"] == request.event_id and not is_same_bet:
                event += units
        return Exposure(daily, league_daily, event, team_daily)

    def _exposure_rows(self, request: PickRequest, current: datetime) -> list[dict[str, str]]:
        """The rows ``exposure`` can count, in the order ``rows()`` returns them.

        Only rows created on the exposure day (Eastern) and rows of the request's own event add to a
        total, so under sqlite authority the rest of the tier-and-sport slice is never decoded (every
        pick re-read all of it, inside the ledger lock). The event's older rows come first and the
        recent ones after, which is the (created_at_utc, rowid) order the full read has; the cut is
        two days before the Eastern date so no row that parses to today can fall on the old side.
        """
        if self.authority != "sqlite" or not request.event_id:
            return self.rows()
        self.initialize()
        if self.retired and not self.path.exists():
            return []
        since = (current.astimezone(EXPOSURE_TIMEZONE).date() - timedelta(days=2)).isoformat()
        older_event_rows = self._read_unlocked(event_id=request.event_id, created_before=since)
        recent_rows = self._read_unlocked(created_since=since)
        return [*older_event_rows, *recent_rows]

    def append_evaluated(
        self, request: PickRequest, eligibility: EligibilityResult, now: datetime | None = None
    ) -> dict[str, str]:
        from dataclasses import replace

        from .eligibility import enforce_universal_paper_call

        if self.tier == "flat":
            # Operator Directive: Flat ledger calls everything (full coverage, zero shadow picks).
            eligibility = replace(
                eligibility,
                qualified=True,
                decision="CALL",
                reason_code="QUALIFIED" if eligibility.reason_code == "QUALIFIED" else "FLAT_CALL",
                units=_edge_sized_units(request, eligibility),
            )
        elif self.tier == "main" and not eligibility.qualified:
            # A CALL the forecast path downgraded (PAPER_CALL_MODEL_EVIDENCE_UNVERIFIED,
            # PAPER_CALL_BELOW_LEARNED_CONFIDENCE, ...) stays visible on Main as a
            # paper call -- every candidate is a CALL pick (operator directive
            # 2026-10-11) -- but it must keep its reason code and research
            # record_type. The unconditional relabel below (ccc842b6) turned an
            # nba-elo-trend-lr-v4 research observation into QUALIFIED /
            # QUALIFIED_SHADOW_CALL on Main on 2026-11-11 while the champion was
            # historical_only (MODEL_REVIEW_2026-11-11 #3, NBA moneyline path).
            # Sized exactly like Flat and qualified Main (operator, 2026-11-25: nothing flat 1U);
            # enforce_universal_paper_call keeps only the reason code and record type.
            units = _edge_sized_units(request, eligibility)
            eligibility = replace(enforce_universal_paper_call(request, eligibility), units=units)
        elif self.tier == "main":
            # Main ledger is the gated ledger. Calls reaching Main as qualified stay qualified.
            eligibility = replace(
                eligibility,
                qualified=True,
                decision="CALL",
                reason_code="QUALIFIED",
                units=_edge_sized_units(request, eligibility),
            )
        else:
            eligibility = enforce_universal_paper_call(request, eligibility)
        return self._append_record(request, eligibility, now or utc_now())

    def append_call(
        self,
        request: PickRequest,
        units: float,
        confidence_score: int,
        call_type: str = "model_qualified",
        now: datetime | None = None,
    ) -> dict[str, str]:
        """Backward-compatible writer used by older callers and tests.

        Legacy forced calls remain research-only but are persisted as positive-unit paper CALLs.
        """
        from .entities import CanonicalTeam

        research = call_type == "forced_call" or units <= 0
        placeholder_away = CanonicalTeam(
            request.away_team, request.league, request.away_team, request.away_team, True, None, None, ()
        )
        placeholder_home = CanonicalTeam(
            request.home_team, request.league, request.home_team, request.home_team, True, None, None, ()
        )
        eligibility = EligibilityResult(
            not research,
            "CALL",
            "PAPER_CALL_MODEL_UNVALIDATED" if research else "QUALIFIED",
            (units if units > 0 else 1.0) if research else units,
            confidence_score,
            request.model_probability - implied_probability(request.american_odds),
            request.model_probability
            - (request.model_uncertainty or 0)
            - implied_probability(request.american_odds),
            placeholder_away,
            placeholder_home,
        )
        row = self._append_record(request, eligibility, now or utc_now())
        if research and units:
            self._set_legacy_units(row["pick_id"], units)
            row["legacy_units"] = f"{units:.2f}"
        return row

    def _append_record(
        self, request: PickRequest, eligibility: EligibilityResult, created: datetime
    ) -> dict[str, str]:
        self.initialize()
        request.validate(created)
        decimal_odds = american_to_decimal(request.american_odds)
        raw_probability = implied_probability(request.american_odds)
        line_value = "" if request.line is None else str(request.line)
        # The duplicate key deliberately EXCLUDES the selection and normalizes the
        # line so that both sides of one market (over AND under of the same total,
        # away AND home of the same spread) can never both be logged.
        key = _market_duplicate_key(
            request.event_id,
            request.market_type.value,
            line_value,
            request.sportsbook,
            request.model_version,
        )
        with self._lock():
            self._migrate_if_needed()
            # The duplicate check only needs this event's rows. Reading the whole
            # tier/sport slice here cost 1.9 s (flat/ncaaf, 4,216 rows) to 2.5 s
            # (flat/ncaab, 8,442 rows) per append on 2026-11-14 and grew daily;
            # the indexed event lookup is under a millisecond. The full list is
            # only ever needed to rebuild the XLSX export, so it is read only
            # when that export is not deferred.
            event_scoped = self.authority == "sqlite" and _sqlite_xlsx_export_deferred()
            existing = self._read_unlocked(event_id=request.event_id if event_scoped else None)
            for item in existing:
                item_key = _market_duplicate_key(
                    item["event_id"],
                    item["market_type"],
                    item["line"],
                    item["sportsbook"],
                    item["model_version"],
                )
                if item_key == key:
                    raise DuplicatePickError(item["pick_id"])
            row = dict.fromkeys(FIELDNAMES, "")
            request_values = request.as_dict()
            row.update(
                {
                    key: "" if value is None else str(value)
                    for key, value in request_values.items()
                    if key in row
                }
            )
            pick_id = uuid.uuid4().hex[:16]
            operation_id = f"op-append-{pick_id}"
            call_type = "model_qualified" if eligibility.qualified else "research_observation"
            if not eligibility.qualified:
                call_type = "paper_call"
            row.update(
                {
                    "pick_id": pick_id,
                    "created_at_utc": iso_utc(created),
                    "away_team": eligibility.away_team.canonical_name,
                    "home_team": eligibility.home_team.canonical_name,
                    "original_away_team": request.away_team,
                    "original_home_team": request.home_team,
                    "canonical_away_team_id": eligibility.away_team.canonical_team_id,
                    "canonical_away_team_name": eligibility.away_team.canonical_name,
                    "canonical_home_team_id": eligibility.home_team.canonical_team_id,
                    "canonical_home_team_name": eligibility.home_team.canonical_name,
                    "decimal_odds": f"{decimal_odds:.6f}",
                    "market_implied_probability": f"{raw_probability:.6f}",
                    "model_probability": f"{request.model_probability:.6f}",
                    "model_uncertainty": ""
                    if request.model_uncertainty is None
                    else f"{request.model_uncertainty:.6f}",
                    "edge": f"{eligibility.edge:.6f}",
                    "trade_candidate": str(eligibility.edge > 0),
                    "confidence_score": str(eligibility.confidence_score),
                    "units": f"{eligibility.units:.2f}",
                    "status": PickStatus.OPEN.value,
                    "review_status": "not_applicable",
                    "call_type": call_type,
                    "ledger_schema_version": LEDGER_SCHEMA_VERSION,
                    "record_type": legacy_record_type(eligibility.qualified),
                    "decision": eligibility.decision,
                    "reason_code": eligibility.reason_code,
                    "banned_team_id": eligibility.banned_team.canonical_team_id
                    if eligibility.banned_team
                    else "",
                    "banned_team_name": eligibility.banned_team.canonical_name
                    if eligibility.banned_team
                    else "",
                    "model_origin": request.model_origin.value,
                    "baseline_identifier": request.baseline_identifier or "",
                    "model_state_at_decision": "enabled" if request.model_enabled else "disabled",
                    "model_artifact_hash": request.model_artifact_hash,
                    "calibration_method": request.calibration_method,
                    "calibration_version": request.calibration_version,
                    "calibration_artifact_hash": request.calibration_artifact_hash,
                    "feature_schema_version": request.feature_schema_version,
                    "entity_map_version": request.entity_map_version,
                    "code_revision": request.code_revision,
                    "observed_at_utc": request.observed_at_utc or iso_utc(created),
                    "correlation_tags": json.dumps(request.correlation_tags, separators=(",", ":")),
                    "decision_line": line_value,
                    "decision_american_odds": str(request.american_odds),
                    "decision_decimal_odds": f"{decimal_odds:.6f}",
                    "decision_raw_implied_probability": f"{raw_probability:.6f}",
                    "decision_no_vig_probability": ""
                    if request.decision_no_vig_probability is None
                    else f"{request.decision_no_vig_probability:.6f}",
                    "decision_consensus_probability": ""
                    if request.decision_consensus_probability is None
                    else f"{request.decision_consensus_probability:.6f}",
                    "decision_consensus_line": ""
                    if request.decision_consensus_line is None
                    else str(request.decision_consensus_line),
                }
            )
            existing.append(row)
            # Audit append happens BEFORE the ledger write, not after -- see
            # the module docstring's atomicity note. If the process dies
            # between the two, the worst case is an audit event describing a
            # pick that never actually landed (detectable: no matching row).
            # pick_id is a fresh uuid4 each call, so a retry doesn't complete
            # this exact orphaned event -- it creates a new row under a new
            # id -- but that's still strictly better than a real ledger
            # mutation with no audit trail at all (previously possible, and
            # permanent -- no retry can recreate a dropped audit event).
            event_type = "pick_created" if eligibility.qualified else "research_observation_created"
            self.audit.append(event_type, pick_id, self._decision_audit_payload(row))
            if self.authority == "sqlite":
                # Canonical store commits first — its failure aborts the
                # mutation (the export write below becomes best-effort).
                self._mirror_row(row, "append", operation_id)
            if event_scoped and not _defer_sqlite_xlsx_export(self):
                # The deferral ended between the check and here (another
                # thread's context exited): the export needs every row, and
                # the canonical store already holds the new one.
                self._write_rows(self._read_unlocked())
            elif not event_scoped:
                self._write_rows(existing)
        # Operator directive, 2026-08-02: every model also writes to its own
        # per-model ledger going forward (data/model_ledgers/<model-id>.xlsx,
        # see model_ledger.py) -- additive, alongside this real, working
        # write, never instead of it. Must never let a failure here (e.g. an
        # unmapped league/market, a lock timeout on the new file) take down
        # the primary ledger append that already succeeded above.
        #
        # Guarded by self.retired too: this writes to self.path.parent /
        # "model_ledgers", which for a retired ledger is data/main/
        # model_ledgers -- unguarded, this alone would recreate data/main/
        # even with the primary _write_rows() above a no-op. A real, non-
        # vacuous test (test_a_retired_ledger_never_touches_disk) caught
        # this exact gap the first time this fix was written.
        if not self.retired:
            try:
                record_from_pick_request(self.model_ledgers_dir, request, eligibility, created)
            except Exception:
                logging.getLogger(__name__).warning(
                    "model_ledger write failed for pick %s (primary ledger write already succeeded)",
                    pick_id,
                    exc_info=True,
                )
        # SQLite mirror (G4): same fail-soft contract as the model-ledger
        # hook above — the XLSX write is the authority, the mirror is
        # reconciled by ledger_parity. The operation_id was generated at
        # the same boundary as pick_id (G3), so an interrupted retry is
        # idempotent in the mirror.
        self._mirror_row(row, "append", operation_id)
        return row

    def _persist(
        self,
        rows_to_write: list[dict[str, str]],
        mirror_row: dict[str, str],
        event_type: str,
        operation_id: str,
    ) -> None:
        """Commit one mutation with the authority-correct ordering.

        xlsx authority: legacy write first (authoritative), mirror
        fail-soft after — the G4 dual-write contract.

        sqlite authority: the mirror commits FIRST and its failure
        raises; the XLSX write becomes a best-effort export (failure
        logs an alarm, never a mutation failure). The legacy audit
        chain (events.jsonl) is still appended by the callers either
        way, so both chains run during the overlap.
        """
        if self.authority == "sqlite":
            self._mirror_row(mirror_row, event_type, operation_id)
            try:
                self._write_rows(rows_to_write)
            except Exception:
                logging.getLogger(__name__).warning(
                    "xlsx export write failed for pick %s (sqlite commit already succeeded)",
                    mirror_row["pick_id"],
                    exc_info=True,
                )
                if self.mirror is not None:
                    _parity_alarm(self.mirror, f"export {event_type} {mirror_row['pick_id']}")
            return
        self._write_rows(rows_to_write)
        self._mirror_row(mirror_row, event_type, operation_id)

    def _mirror_row(
        self,
        row: dict[str, str],
        event_type: str,
        operation_id: str,
        *,
        note: str | None = None,
    ) -> None:
        """Mirror write with the authority-aware failure contract.

        xlsx authority (dual-write phase): the mirror is fail-soft — a
        mirror failure logs a parity alarm and the legacy write stands.

        sqlite authority (J cutover): the mirror IS the canonical store.
        Its failure is a real mutation failure and raises — the caller's
        transaction must not pretend the mutation landed.
        """
        if self.mirror is None or not self.tier or self.retired:
            return
        try:
            self.mirror.apply(self._row_mutation(row, event_type, operation_id, note=note))
        except RuntimeLedgerDuplicateError as error:
            if self.authority == "sqlite":
                raise DuplicatePickError(error.pick_id) from error
            logging.getLogger(__name__).warning(
                "runtime ledger mirror duplicate suppressed for pick %s (xlsx authority unchanged)",
                row["pick_id"],
            )
            _parity_alarm(self.mirror, f"duplicate {row['pick_id']}")
        except Exception:
            if self.authority == "sqlite":
                raise
            logging.getLogger(__name__).warning(
                "runtime ledger mirror %s failed for pick %s (xlsx write already succeeded)",
                event_type,
                row["pick_id"],
                exc_info=True,
            )
            _parity_alarm(self.mirror, f"{event_type} {row['pick_id']}")

    def _row_mutation(
        self,
        row: dict[str, str],
        event_type: str,
        operation_id: str,
        *,
        note: str | None = None,
    ) -> LedgerMutation:
        """Map a canonical XLSX row to the mirror mutation (G3/G4).

        The full row rides along in decision_payload so reconciliation can
        replay any field exactly — the mirror stores the queried columns
        as real columns and the long tail as JSON, per the G1 schema.
        """
        line = row.get("decision_line") or row.get("line") or None
        return LedgerMutation(
            pick_id=row["pick_id"],
            operation_id=operation_id,
            ledger_tier=self.tier or "",
            sport=self.sport or (row.get("league") or "").lower(),
            event_type=event_type,
            created_at_utc=row.get("created_at_utc") or iso_utc(utc_now()),
            event_id=row.get("event_id") or None,
            event_start_utc=row.get("event_start_utc") or None,
            market_type=row.get("market_type") or None,
            selection=row.get("selection") or None,
            line=_num(line),
            model_id=row.get("model_version") or None,
            model_artifact_hash=row.get("model_artifact_hash") or None,
            market_snapshot_hash=row.get("market_snapshot_hash") or None,
            market_snapshot_archive_path=(row.get("market_snapshot_archive_path") or None),
            market_snapshot_record_id=row.get("market_snapshot_record_id") or None,
            feature_schema_version=row.get("feature_schema_version") or None,
            model_probability=_num(row.get("model_probability_raw") or row.get("model_probability")),
            market_probability=_num(
                row.get("market_probability_at_decision") or row.get("market_implied_probability")
            ),
            edge=_num(row.get("edge")),
            confidence=_num(row.get("confidence_score")),
            units=_num(row.get("units")),
            decision=row.get("decision") or None,
            reason_code=row.get("reason_code") or None,
            status=row.get("status") or "open",
            result=row.get("result") or None,
            pnl_units=_num(row.get("pnl_units")),
            settled_at_utc=row.get("settled_at_utc") or None,
            decision_payload=dict(row),
            feature_payload=self._feature_payload(row, event_type=event_type),
            note=note,
        )

    @staticmethod
    def _feature_payload(row: dict[str, str], *, event_type: str = "append") -> dict[str, Any]:
        """Build an auditable feature snapshot without synthesizing values.

        ``event_type in ("remove", "supersede")`` skips the replay-reproducibility
        assertion: removal discards a stale open row (e.g. daily
        re-forecast clearing yesterday's unsettled picks) without asserting
        any new fact about it, so it must never become permanently blocked
        by a later, unrelated code change invalidating an old capture's
        replay hash. Found live 2026-09-14: an additive esports.py change
        changed that file's hash, which made every already-open esports
        pick's mirror removal raise `esports_replay_code_mismatch` --
        uncaught above `remove_open_rows`, this aborted the entire
        multi-sport daily pipeline, not just esports. The feature values
        themselves are still recorded from the snapshot's own history,
        independent of whether replay still reproduces them.
        """
        features = {field: row[field] for field in FEATURE_VALUE_FIELDS if row.get(field) not in (None, "")}
        snapshot = None
        if row.get("model_input_snapshot_json"):
            from .learned_replay import validate_decision_snapshot

            snapshot = json.loads(row["model_input_snapshot_json"])
            # "archive" moves an already-settled row out with its full content
            # in the audit event; like settle/void it asserts no new fact, so a
            # later engine-code change must degrade to a warning, not block the
            # operator-directed archive (2026-11-21: 29 NCAAF v1-v4 rows refused
            # with cfb_replay_engine_identity_mismatch, after a stray audit event).
            if event_type in ("settle", "void", "update", "archive"):
                try:
                    validate_decision_snapshot(snapshot, row)
                except ValueError as exc:
                    logger.warning(
                        "historical replay validation degraded on %s for pick %s: %s",
                        event_type,
                        row.get("pick_id"),
                        exc,
                    )
            elif event_type not in ("remove", "supersede"):
                validate_decision_snapshot(snapshot, row)
            features.update({name: str(value) for name, value in snapshot.get("features", {}).items()})
        unavailable_features = row.get("unavailable_features") or None
        if not features:
            availability_status = "unavailable_not_recorded"
        elif unavailable_features:
            availability_status = "partial_with_unavailable_features"
        else:
            availability_status = "available"
        payload = {
            "feature_payload_schema_version": "ledger-row-features-v2"
            if snapshot
            else FEATURE_PAYLOAD_SCHEMA_VERSION,
            "feature_schema_version": row.get("feature_schema_version") or None,
            "model_version": row.get("model_version") or None,
            "model_artifact_hash": row.get("model_artifact_hash") or None,
            "availability_status": availability_status,
            "observed_feature_count": len(features),
            "unavailable_features": unavailable_features,
            "features": features,
        }
        if snapshot is not None:
            payload["model_input_snapshot"] = snapshot
        return payload

    def settle(
        self,
        pick_id: str,
        away_score: int,
        home_score: int,
        closing_line: float | None = None,
        closing_american_odds: int | None = None,
        settled_at: datetime | None = None,
        closing_no_vig_probability: float | None = None,
        closing_consensus_probability: float | None = None,
        closing_consensus_line: float | None = None,
        closing_raw_probability: float | None = None,
        binary_contract_settlement_value: float | None = None,
        correction_reason: str | None = None,
    ) -> dict[str, str]:
        """correction_reason: explicit operator override of an already-settled
        or voided row (e.g. a postponed game whose real make-up result became
        known after the original was pushed) -- required to bypass the normal
        "already settled" guard, and recorded on the audit event so a
        corrected row is distinguishable from a first-time settlement.
        """
        self.initialize()
        if away_score < 0 or home_score < 0:
            raise ValueError("scores cannot be negative")
        with self._lock():
            self._migrate_if_needed()
            # Only this pick's row is needed: a full tier-and-sport read decoded every stored row's
            # payload per settled pick (about 0.5 s on flat/ncaab). The list is otherwise used only to
            # rebuild the XLSX export, so narrow when that export is deferred (see _append_record).
            pick_scoped = self.authority == "sqlite" and _sqlite_xlsx_export_deferred()
            rows = self._read_unlocked(pick_id=pick_id if pick_scoped else None)
            row = self._find(rows, pick_id)
            if row["status"] == PickStatus.SETTLED.value:
                if row["away_score"] == str(away_score) and row["home_score"] == str(home_score):
                    # Idempotent re-settlement: the mirror may have missed
                    # the original settle (e.g. a crash between the two
                    # backends) — replay it with the SAME deterministic
                    # operation id, so the mirror heals on the next pass.
                    self._mirror_row(
                        row,
                        "settle",
                        f"op-settle-{pick_id}-{away_score}-{home_score}-{row['result']}",
                    )
                    return row
                if not correction_reason or not correction_reason.strip():
                    raise ValueError("pick is already settled with different scores")
            decision_snapshot = {field: row[field] for field in DECISION_FIELDS}
            line = (
                float(row["decision_line"] or row["line"]) if (row["decision_line"] or row["line"]) else None
            )
            result = grade_pick(
                MarketType(row["market_type"]),
                row["selection"],
                line,
                away_score,
                home_score,
                league=row["league"],
            )
            if binary_contract_settlement_value is not None:
                if not 0 <= binary_contract_settlement_value <= 1:
                    raise ValueError("binary contract settlement value must be between 0 and 1")
                if MarketType(row["market_type"]) is not MarketType.MONEYLINE:
                    raise ValueError("binary contract settlement value is moneyline-only")
                if result is not PickResult.PUSH:
                    raise ValueError("partial binary contract settlement is only valid for a tied outcome")
            closing_decimal = (
                american_to_decimal(closing_american_odds) if closing_american_odds is not None else None
            )
            if closing_raw_probability is not None and not 0 < closing_raw_probability < 1:
                raise ValueError("closing raw probability must be between 0 and 1")
            closing_probability = closing_raw_probability
            if closing_probability is None and closing_american_odds is not None:
                closing_probability = implied_probability(closing_american_odds)
            # Every logged pick — qualified or research/diagnostic — carries a
            # real unit size (see cli._log_esports_forecast / _forecast_learned_sport:
            # "every pick must have units"), and every ledger settles that size
            # into a real pnl_units, main or flat or research or gated. Whether
            # a ledger's P&L represents actually-staked money is a property of
            # the ledger itself (main only), not something settle() decides.
            units = float(row["units"] or 0)
            raw_entry = (
                row.get("market_probability_at_decision")
                or row["decision_raw_implied_probability"]
                or row["market_implied_probability"]
            )
            entry_probability = float(raw_entry) if raw_entry not in (None, "") else 0.0

            dec_odds_val = float(row["decision_decimal_odds"] or row["decimal_odds"] or 0.0)
            pnl = _settlement_pnl(
                result=result,
                units=units,
                sportsbook=row.get("sportsbook"),
                decimal_odds=dec_odds_val,
                entry_probability=entry_probability,
                binary_contract_settlement_value=binary_contract_settlement_value,
            )
            research_units = None
            if is_research_row(row) and self.research_score_units is not None:
                research_units = self.research_score_units
                if self.research_scoring_mode == "model_recommended":
                    raw_uncertainty = row["model_uncertainty"]
                    if raw_uncertainty in (None, ""):
                        # Uncertainty was never recorded for this row (e.g. a
                        # pre-model_uncertainty record); scoring it as 0 would
                        # manufacture false confidence, so leave it unscored.
                        research_units = None
                    else:
                        research_units = edge_scaled_units(
                            float(row["model_probability"]),
                            float(raw_uncertainty),
                            int(row["decision_american_odds"] or row["american_odds"]),
                        )
            if research_units is None:
                research_pnl = None
            else:
                research_pnl = _settlement_pnl(
                    result=result,
                    units=research_units,
                    sportsbook=row.get("sportsbook"),
                    decimal_odds=dec_odds_val,
                    entry_probability=entry_probability,
                    binary_contract_settlement_value=binary_contract_settlement_value,
                )
            settled_at_utc = iso_utc(settled_at or utc_now())
            row.update(
                {
                    "status": PickStatus.SETTLED.value,
                    "result": result.value,
                    "away_score": str(away_score),
                    "home_score": str(home_score),
                    "closing_line": "" if closing_line is None else str(closing_line),
                    "closing_american_odds": ""
                    if closing_american_odds is None
                    else str(closing_american_odds),
                    "closing_implied_probability": ""
                    if closing_probability is None
                    else f"{closing_probability:.6f}",
                    "closing_decimal_odds": "" if closing_decimal is None else f"{closing_decimal:.6f}",
                    "closing_raw_implied_probability": ""
                    if closing_probability is None
                    else f"{closing_probability:.6f}",
                    "closing_no_vig_probability": ""
                    if closing_no_vig_probability is None
                    else f"{closing_no_vig_probability:.6f}",
                    "closing_consensus_probability": ""
                    if closing_consensus_probability is None
                    else f"{closing_consensus_probability:.6f}",
                    "closing_consensus_line": ""
                    if closing_consensus_line is None
                    else str(closing_consensus_line),
                    "probability_clv": ""
                    if closing_probability is None
                    else f"{closing_probability - entry_probability:.6f}",
                    "pnl_units": f"{pnl:.4f}",
                    "settled_at_utc": settled_at_utc,
                    "review_status": "review_required" if result is PickResult.LOSS else "not_applicable",
                }
            )
            if correction_reason:
                # Clear the prior void_reason -- this row is no longer voided,
                # it's a real graded result. void_reason described why it was
                # a push before; leaving it would misrepresent the row now.
                row["void_reason"] = ""
            if research_units is not None:
                row.update(
                    {
                        "research_score_units": f"{research_units:.4f}",
                        "research_pnl_units": f"{research_pnl:.6f}",
                        "research_scored_at_utc": settled_at_utc,
                        "research_scoring_note": self.research_scoring_note,
                    }
                )
            self._assert_decision_snapshot(row, decision_snapshot)
            self.audit.append(
                "pick_settled" if not correction_reason else "pick_resettled_corrected",
                pick_id,
                {
                    "away_score": away_score,
                    "home_score": home_score,
                    "result": result.value,
                    "pnl_units": pnl,
                    "research_score_units": research_units,
                    "research_pnl_units": research_pnl,
                    "binary_contract_settlement_value": binary_contract_settlement_value,
                    **({"correction_reason": correction_reason} if correction_reason else {}),
                },
            )
            if self.authority == "sqlite":
                self._mirror_row(
                    row,
                    "settle",
                    f"op-settle-{pick_id}-{away_score}-{home_score}-{result.value}",
                )
            self._write_export(rows, pick_scoped)
        # Operator directive, 2026-08-02: settlement also mirrors into the
        # per-model ledger, alongside this real, working write, never
        # instead of it -- same fail-soft contract as _append_record's own
        # model_ledger hook (see model_ledger.settle_from_pick_row). Guarded
        # by self.retired for the same reason as that hook: unreachable in
        # practice (a retired ledger has no pick_id to settle), kept as
        # defense-in-depth for consistency.
        if not self.retired:
            try:
                settle_from_pick_row(self.model_ledgers_dir, row)
            except Exception:
                logging.getLogger(__name__).warning(
                    "model_ledger settle failed for pick %s (primary ledger settle already succeeded)",
                    pick_id,
                    exc_info=True,
                )
        self._mirror_row(
            row,
            "settle",
            f"op-settle-{pick_id}-{away_score}-{home_score}-{result.value}",
        )
        return row

    def recompute_research_sizing(
        self,
        policy=None,
        *,
        reason_codes: set[str] | None = None,
        pick_ids: set[str] | None = None,
    ) -> int:
        """Recompute ``units`` (and ``pnl_units`` for already-settled rows)
        for every RESEARCH_OBSERVATION row, from that row's own stored
        decision-time fields, using the current sizing rule in
        ``eligibility._research``/``_downgrade_research_call``: every reason
        gets a real edge_scaled_units paper size, including trust-blocked rows.

        One-time backfill for rows logged under an earlier, buggier version
        of that rule (a flat min_pick_units cap regardless of edge, or a
        hardcoded zero for reasons like MODEL_UNVALIDATED/LOW_EDGE) --
        brings already-logged history in line with the current rule without
        re-forecasting or touching decision/reason_code. QUALIFIED_SHADOW_CALL
        rows are never touched: their sizing always came from the real,
        validated, exposure-capped path, not this one.
        """
        from .config import load_config
        from .config import unit_policy as _unit_policy

        policy = policy or _unit_policy(load_config())
        changed_rows: list[dict[str, str]] = []
        with self._lock():
            self._migrate_if_needed()
            rows = self._read_unlocked()
            for row in rows:
                if not is_research_row(row):
                    continue
                if reason_codes is not None and row.get("reason_code") not in reason_codes:
                    continue
                if pick_ids is not None and row.get("pick_id") not in pick_ids:
                    continue
                try:
                    model_probability = float(row["model_probability"])
                    american_odds = int(float(row["decision_american_odds"] or row["american_odds"]))
                except (KeyError, ValueError, TypeError):
                    continue
                uncertainty_raw = row.get("model_uncertainty")
                uncertainty = (
                    float(uncertainty_raw) if uncertainty_raw is not None and uncertainty_raw != "" else 0.05
                )
                new_units = edge_scaled_units(
                    model_probability,
                    uncertainty or 0.05,
                    american_odds,
                    policy,
                )
                old_units = float(row["units"] or 0)
                if abs(new_units - old_units) < 1e-9:
                    continue
                row["units"] = f"{new_units:.4f}"
                if row["status"] == PickStatus.SETTLED.value and row.get("result"):
                    decimal_odds = float(row["decision_decimal_odds"] or row["decimal_odds"])
                    pnl = profit_units(PickResult(row["result"]), new_units, decimal_odds)
                    row["pnl_units"] = f"{pnl:.4f}"
                changed_rows.append(row)
            if changed_rows:
                self.audit.append(
                    "ledger_units_recomputed",
                    str(self.path),
                    {
                        "rows_changed": len(changed_rows),
                        "pick_ids": [row["pick_id"] for row in changed_rows],
                        "reason_codes": sorted(reason_codes) if reason_codes is not None else None,
                        "reason": "backfill fixed research-observation sizing rule",
                    },
                )
                if self.authority == "sqlite":
                    for row in changed_rows:
                        operation_material = f"{row['pick_id']}|{row['units']}|{row.get('pnl_units') or ''}"
                        operation_suffix = uuid.uuid5(uuid.NAMESPACE_URL, operation_material).hex[:16]
                        self._mirror_row(
                            row,
                            "update",
                            f"op-resize-{row['pick_id']}-{operation_suffix}",
                        )
                self._write_rows(rows)
        if self.authority != "sqlite":
            for row in changed_rows:
                operation_material = f"{row['pick_id']}|{row['units']}|{row.get('pnl_units') or ''}"
                operation_suffix = uuid.uuid5(uuid.NAMESPACE_URL, operation_material).hex[:16]
                self._mirror_row(
                    row,
                    "update",
                    f"op-resize-{row['pick_id']}-{operation_suffix}",
                )
        return len(changed_rows)

    def remove_open_rows(
        self, pick_ids: list[str], reason: str, allow_staked_removal: bool = False
    ) -> list[str]:
        """Physically remove OPEN rows under the ledger lock, with audit events.

        This is the ONLY sanctioned deletion path. Settled rows are always
        refused. Rows with positive units AND record_type QUALIFIED_SHADOW_CALL
        are refused too, UNLESS ``allow_staked_removal=True`` — that guard
        means "real staked exposure" only on the MAIN ledger (picks.xlsx),
        where QUALIFIED_SHADOW_CALL + units > 0 really does represent a bet
        that was placed. On flat_picks.xlsx (and research/gated ledgers),
        nothing is ever actually staked regardless of record_type — an MLB
        candidate strong enough to independently clear real eligibility still
        gets logged as QUALIFIED_SHADOW_CALL there, and without this override
        that row would silently never be replaced by any future re-forecast,
        permanently freezing its features/probability from whichever run
        first produced it. Callers pass True only for ledgers that can never
        hold real money.
        """
        return self._retire_open_rows(pick_ids, reason, allow_staked_removal, superseded=False)

    def supersede_open_rows(
        self, pick_ids: list[str], reason: str, allow_staked_removal: bool = False
    ) -> list[str]:
        """Retire OPEN rows replaced by a re-forecast, keeping them in the store.

        Same guards and locking as ``remove_open_rows``, but the canonical
        SQLite record is kept with status ``superseded`` (and a ``supersede``
        audit event) instead of ``removed``. Live reads skip superseded rows,
        so only the latest pick for a game is visible, while every earlier
        version stays queryable as audit history.
        """
        return self._retire_open_rows(pick_ids, reason, allow_staked_removal, superseded=True)

    def restore_unreplaced_picks(
        self,
        prior_rows: list[dict[str, str]],
        exclude_slots: Iterable[tuple[str, ...]] = (),
    ) -> list[str]:
        """Reopen pre-refresh calls only where no new event/market call landed.

        ``exclude_slots`` are (league, event_id, market_type) slots the refresh
        deliberately declined (a serving gate said no). Those must stay retired:
        reopening the previous run's version would resurrect exactly the pick the
        gate exists to stop. A slot may carry a fourth element, a model version: the decline
        is then about earlier models only, and that version's own row still reopens unless
        that version itself logged a new one (another model's row in the slot, such as a
        Flat-only challenger from the same run, does not replace it).
        """
        declined: dict[tuple[str, str, str], str | None] = {}
        for league, event_id, market_type, *keep in exclude_slots:
            key = (str(league).casefold(), str(event_id), str(market_type))
            version = str(keep[0]) if keep else None
            declined[key] = version if declined.get(key, version) == version else None
        restored: list[str] = []
        with self._lock():
            # Only the prior rows' own slots are tested, so a run that defers the export (the daily run)
            # reads only their events: decoding a sport's whole live history cost seconds per restore
            # (2026-12-21). A blank event_id is stored as NULL, which a per-event read cannot match.
            event_ids = list(dict.fromkeys(row["event_id"] for row in prior_rows))
            if self.authority == "sqlite" and _sqlite_xlsx_export_deferred() and all(event_ids):
                current = [item for event_id in event_ids for item in self._read_unlocked(event_id=event_id)]
            else:
                current = self._read_unlocked()
            active = [row for row in current if row["status"] in ("open", "settled")]
            active_slots = {(row["league"].casefold(), row["event_id"], row["market_type"]) for row in active}
            active_versions = {
                (row["league"].casefold(), row["event_id"], row["market_type"], row.get("model_version"))
                for row in active
            }
            for row in prior_rows:
                slot = (row["league"].casefold(), row["event_id"], row["market_type"])
                # The slot test uses the rows that were active BEFORE this restore, so every
                # superseded row of an unevaluated slot (two models share one slot) reopens.
                if row["pick_id"] in restored:
                    continue
                if slot in declined:
                    keep = declined[slot]
                    if keep is None or row.get("model_version") != keep or (*slot, keep) in active_versions:
                        continue
                elif slot in active_slots:
                    continue
                # Only the rows this refresh actually retired are eligible. Looked up one candidate at a
                # time (primary key): reading the sport's whole retired history for an id set cost most of a
                # 26.6 s restore that reopened nothing (2026-12-07).
                if (
                    self.mirror is not None
                    and self.tier
                    and not any(
                        item.get("status") == "superseded"
                        for item in self.mirror.pick_rows(
                            tier=self.tier, sport=self.sport, pick_id=row["pick_id"]
                        )
                    )
                ):
                    continue
                self._mirror_row(
                    {**row, "status": "open"},
                    "update",
                    f"op-restore-unreplaced-{row['pick_id']}",
                    note="refresh produced no replacement for event and market",
                )
                self.audit.append("pick_restored_unreplaced", row["pick_id"], {"slot": slot})
                restored.append(row["pick_id"])
                if self.authority != "sqlite":
                    current.append({**row, "status": "open"})
            if restored:
                # Under sqlite authority `current` lacks the restored rows: export from the store.
                self._write_export(current, self.authority == "sqlite")
        return restored

    def _retire_open_rows(
        self, pick_ids: list[str], reason: str, allow_staked_removal: bool, *, superseded: bool
    ) -> list[str]:
        if not reason.strip():
            raise ValueError("a removal reason is required")
        requested = {str(pick_id) for pick_id in pick_ids if str(pick_id)}
        if not requested:
            return []
        retired_status = PickStatus.SUPERSEDED.value if superseded else "removed"
        event_type = "supersede" if superseded else "remove"
        removed: list[dict[str, str]] = []
        with self._lock():
            self._migrate_if_needed()
            # Only open rows can be retired, so a run that defers the export (the daily run) reads only
            # those. Any other caller writes the workbook here and needs every row, read before the commit.
            scoped = self.authority == "sqlite" and _sqlite_xlsx_export_deferred()
            rows = self._read_unlocked(open_only=scoped)
            keep: list[dict[str, str]] = []
            for row in rows:
                if row["pick_id"] in requested and row["status"] == PickStatus.OPEN.value:
                    if not allow_staked_removal and float(row["units"] or 0) > 0 and is_qualified_row(row):
                        keep.append(row)  # never delete open staked exposure
                        continue
                    removed.append(row)
                    continue
                keep.append(row)
            if removed:
                for row in removed:
                    self.audit.append(
                        "pick_superseded" if superseded else "pick_removed",
                        row["pick_id"],
                        {
                            "reason": reason,
                            "event_id": row["event_id"],
                            "league": row["league"],
                            "market_type": row["market_type"],
                            "selection": row["selection"],
                            "model_version": row["model_version"],
                            "record_type": row["record_type"],
                            "created_at_utc": row["created_at_utc"],
                        },
                    )
                if self.authority == "sqlite":
                    for row in removed:
                        self._mirror_row(
                            {**row, "status": retired_status},
                            event_type,
                            f"op-{event_type}-{row['pick_id']}",
                        )
                self._write_export(keep, scoped)
        for row in removed:
            self._mirror_row(
                {**row, "status": retired_status},
                event_type,
                f"op-{event_type}-{row['pick_id']}",
            )
        return [row["pick_id"] for row in removed]

    def restore_rows_for_rollback(self, rows: list[dict[str, str]], reason: str) -> None:
        """Restore an exact pre-batch workbook snapshot after commit failure."""
        if not reason.strip():
            raise ValueError("a rollback reason is required")
        with self._lock():
            self._write_rows_unchecked(rows)
        self.audit.append(
            "ledger_batch_rollback_restored",
            str(self.path),
            {"reason": reason, "restored_rows": len(rows)},
        )

    def archive_settled_rows(
        self,
        pick_ids: list[str],
        reason: str,
        archive_reference: str,
    ) -> list[dict[str, str]]:
        """Physically remove SETTLED rows for retired model versions, under
        the ledger lock, with a real audit event per row.

        ``remove_open_rows`` deliberately refuses settled rows -- that's a
        real integrity safeguard (permanent historical record), not an
        oversight, and this method does not weaken it: it is a distinct,
        explicitly-invoked path for a distinct real need (2026-07-31,
        operator-directed): archiving picks logged under model versions that
        have since been fully retired and superseded (e.g. mlb-elo-trend-
        lr-v5/v6, replaced by v7), so the live ledger reflects only current
        models going forward.

        Nothing is actually lost: the audit event below records the row's
        COMPLETE content (every field), not just its id, so the full
        historical record survives in the audit chain even after removal
        from the live xlsx -- and the caller is expected to have already
        written the same rows to a separate archive file
        (``archive_reference`` records where, for traceability) before
        calling this. ``reason`` and ``archive_reference`` are both
        required and must be non-empty; there is no default/blank-reason
        path, unlike some other mutations, because this one can't be
        undone by re-settling or re-forecasting.

        Returns the full removed rows (not just their ids), so the caller
        can double check/log/re-verify precisely what left the ledger.
        """
        if not reason.strip():
            raise ValueError("a removal reason is required")
        if not archive_reference.strip():
            raise ValueError("an archive_reference (where the rows were saved) is required")
        requested = {str(pick_id) for pick_id in pick_ids if str(pick_id)}
        if not requested:
            return []
        removed: list[dict[str, str]] = []
        with self._lock():
            self._migrate_if_needed()
            rows = self._read_unlocked()
            keep: list[dict[str, str]] = []
            for row in rows:
                if row["pick_id"] in requested and row["status"] == PickStatus.SETTLED.value:
                    removed.append(row)
                    continue
                keep.append(row)
            if removed:
                for row in removed:
                    self.audit.append(
                        "settled_pick_archived",
                        row["pick_id"],
                        {
                            "reason": reason,
                            "archive_reference": archive_reference,
                            "archived_row": dict(row),
                        },
                    )
                if self.authority == "sqlite":
                    for row in removed:
                        self._mirror_row(
                            {**row, "status": "archived"},
                            "archive",
                            f"op-archive-{row['pick_id']}",
                        )
                self._write_rows(keep)
        for row in removed:
            self._mirror_row(
                {**row, "status": "archived"},
                "archive",
                f"op-archive-{row['pick_id']}",
            )
        return removed

    def import_rows(
        self,
        rows: list[dict[str, str]],
        *,
        source: str,
        reason: str,
    ) -> list[str]:
        """Import immutable ledger rows during an audited storage migration.

        Existing pick IDs remain the identity of the original prospective
        decisions. The operation is additive and idempotent; it never updates
        an existing row or fabricates a new decision timestamp.
        """
        if not source.strip() or not reason.strip():
            raise ValueError("source and reason are required")
        normalized_rows = [{field: str(row.get(field, "")) for field in FIELDNAMES} for row in rows]
        requested_ids = [row["pick_id"] for row in normalized_rows]
        if any(not pick_id for pick_id in requested_ids):
            raise ValueError("every imported row must have a pick_id")
        if len(requested_ids) != len(set(requested_ids)):
            raise ValueError("import rows contain duplicate pick IDs")

        imported: list[dict[str, str]] = []
        with self._lock():
            if self.path.exists() and self.path.stat().st_size:
                self._migrate_if_needed()
                existing = self._read_unlocked()
            else:
                existing = []
            existing_by_id = {row["pick_id"]: row for row in existing}
            for row in normalized_rows:
                prior = existing_by_id.get(row["pick_id"])
                if prior is not None:
                    if prior != row:
                        raise ValueError(f"import conflicts with existing pick {row['pick_id']}")
                    continue
                existing.append(row)
                existing_by_id[row["pick_id"]] = row
                imported.append(row)
            if imported:
                self.audit.append(
                    "ledger_rows_imported",
                    str(self.path),
                    {
                        "source": source,
                        "reason": reason,
                        "rows_imported": len(imported),
                        "pick_ids": [row["pick_id"] for row in imported],
                    },
                )
                if self.authority == "sqlite":
                    for row in imported:
                        self._mirror_row(
                            row, "append", f"op-import-{row['pick_id']}", note=f"{source}: {reason}"
                        )
                self._write_rows(existing)
        if self.authority != "sqlite":
            for row in imported:
                self._mirror_row(row, "append", f"op-import-{row['pick_id']}", note=f"{source}: {reason}")
        return [row["pick_id"] for row in imported]

    def void(
        self,
        pick_id: str,
        reason: str,
        *,
        correction_reason: str | None = None,
    ) -> dict[str, str]:
        self.initialize()
        if not reason.strip():
            raise ValueError("void reason is required")
        if correction_reason is not None and not correction_reason.strip():
            raise ValueError("a nonblank correction reason is required")
        with self._lock():
            self._migrate_if_needed()
            pick_scoped = self.authority == "sqlite" and _sqlite_xlsx_export_deferred()  # as in settle()
            rows = self._read_unlocked(pick_id=pick_id if pick_scoped else None)
            row = self._find(rows, pick_id)
            if row["status"] == PickStatus.SETTLED.value:
                if row["void_reason"] == reason:
                    return row
                if not correction_reason:
                    raise ValueError("a nonblank correction reason is required to void a settled pick")
            row.update(
                {
                    "status": PickStatus.SETTLED.value,
                    "result": PickResult.PUSH.value,
                    "pnl_units": "0.0000",
                    "settled_at_utc": iso_utc(utc_now()),
                    "void_reason": reason,
                    "review_status": "not_applicable",
                }
            )
            if row.get("research_pnl_units"):
                row["research_pnl_units"] = "0.000000"
            cleaned_correction = correction_reason.strip() if correction_reason else ""
            corrected = bool(cleaned_correction)
            self.audit.append(
                "pick_voided_corrected" if corrected else "pick_voided",
                pick_id,
                {
                    "reason": reason,
                    **({"correction_reason": cleaned_correction} if corrected else {}),
                },
            )
            operation_suffix = (
                uuid.uuid5(uuid.NAMESPACE_URL, cleaned_correction).hex if corrected else "initial"
            )
            operation_id = f"op-void-{pick_id}-{operation_suffix}"
            if self.authority == "sqlite":
                self._mirror_row(row, "void", operation_id, note=correction_reason)
            self._write_export(rows, pick_scoped)
        self._mirror_row(row, "void", operation_id, note=correction_reason)
        return row

    def update_closing(
        self,
        pick_id: str,
        closing_line: float | None,
        closing_american_odds: int | None = None,
        *,
        closing_raw_probability: float | None = None,
        closing_no_vig_probability: float | None = None,
        closing_consensus_probability: float | None = None,
        closing_consensus_line: float | None = None,
    ) -> dict[str, str]:
        self.initialize()
        if closing_american_odds is None and closing_raw_probability is not None:
            closing_american_odds = probability_to_american(closing_raw_probability)
        if closing_american_odds is None and closing_raw_probability is None:
            raise ValueError("closing odds or closing raw probability required")
        closing_decimal = (
            american_to_decimal(closing_american_odds) if closing_american_odds is not None else None
        )
        closing_probability = (
            closing_raw_probability
            if closing_raw_probability is not None
            else implied_probability(closing_american_odds)
        )
        with self._lock():
            self._migrate_if_needed()
            rows = self._read_unlocked()
            row = self._find(rows, pick_id)
            if row["status"] != PickStatus.SETTLED.value:
                raise ValueError("closing data can be attached only after result settlement")
            proposed_line = "" if closing_line is None else str(closing_line)
            proposed_odds = "" if closing_american_odds is None else str(closing_american_odds)
            if (
                proposed_odds
                and row["closing_american_odds"]
                and row["closing_american_odds"] != proposed_odds
            ):
                raise ValueError("verified closing odds already exist with a different value")
            if row["closing_line"] and row["closing_line"] != proposed_line:
                raise ValueError("verified closing line already exists with a different value")
            decision_snapshot = {field: row[field] for field in DECISION_FIELDS}
            decision_probability = float(
                row["decision_raw_implied_probability"] or row["market_implied_probability"]
            )
            row.update(
                {
                    "closing_line": proposed_line,
                    "closing_american_odds": proposed_odds,
                    "closing_implied_probability": f"{closing_probability:.6f}",
                    "closing_decimal_odds": "" if closing_decimal is None else f"{closing_decimal:.6f}",
                    "closing_raw_implied_probability": f"{closing_probability:.6f}",
                    "closing_no_vig_probability": ""
                    if closing_no_vig_probability is None
                    else f"{closing_no_vig_probability:.6f}",
                    "closing_consensus_probability": ""
                    if closing_consensus_probability is None
                    else f"{closing_consensus_probability:.6f}",
                    "closing_consensus_line": ""
                    if closing_consensus_line is None
                    else str(closing_consensus_line),
                    "probability_clv": f"{closing_probability - decision_probability:.6f}",
                }
            )
            self._assert_decision_snapshot(row, decision_snapshot)
            updated = row.copy()
            self.audit.append(
                "closing_data_updated",
                pick_id,
                {
                    "closing_line": closing_line,
                    "closing_american_odds": closing_american_odds,
                    "probability_clv": updated["probability_clv"],
                },
            )
            if self.authority == "sqlite":
                self._mirror_row(updated, "update", f"op-closing-{pick_id}")
            self._write_rows(rows)
        self._mirror_row(updated, "update", f"op-closing-{pick_id}")
        if not self.retired:
            try:
                settle_from_pick_row(self.model_ledgers_dir, updated)
            except Exception:
                logging.getLogger(__name__).warning(
                    "model_ledger update_closing failed for pick %s",
                    pick_id,
                    exc_info=True,
                )
        return updated

    def review_loss(
        self, pick_id: str, classification: str, cause: str, corrective_action: str
    ) -> dict[str, str]:
        self.initialize()
        if classification not in LOSS_CLASSIFICATIONS:
            raise ValueError(f"classification must be one of {sorted(LOSS_CLASSIFICATIONS)}")
        if not cause.strip() or not corrective_action.strip():
            raise ValueError("loss cause and corrective action are required")
        with self._lock():
            self._migrate_if_needed()
            rows = self._read_unlocked()
            row = self._find(rows, pick_id)
            if row["result"] != PickResult.LOSS.value:
                raise ValueError("only lost picks receive a loss review")
            if row["review_status"] == "complete":
                self._mirror_row(row, "update", f"op-review-{pick_id}")
                return row
            row.update(
                {
                    "review_status": "complete",
                    "loss_classification": classification,
                    "loss_cause": cause.strip(),
                    "corrective_action": corrective_action.strip(),
                }
            )
            self.audit.append(
                "loss_review_completed",
                pick_id,
                {"classification": classification, "cause": cause, "corrective_action": corrective_action},
            )
            if self.authority == "sqlite":
                self._mirror_row(row, "update", f"op-review-{pick_id}")
            self._write_rows(rows)
        self._mirror_row(row, "update", f"op-review-{pick_id}")
        return row

    def score_research(
        self,
        pick_ids: list[str],
        units: float,
        note: str = "retrospective fixed-stake research scoring",
    ) -> list[dict[str, str]]:
        self.initialize()
        if units <= 0:
            raise ValueError("research scoring units must be positive")
        if not pick_ids:
            raise ValueError("at least one pick id is required")
        scored_at = iso_utc(utc_now())
        updated: list[dict[str, str]] = []
        with self._lock():
            self._migrate_if_needed()
            rows = self._read_unlocked()
            for pick_id in pick_ids:
                row = self._find(rows, pick_id)
                if not is_research_row(row):
                    raise ValueError(f"{pick_id} is not a research observation")
                if row["status"] != PickStatus.SETTLED.value:
                    raise ValueError(f"{pick_id} must be settled before research scoring")
                result = PickResult(row["result"])
                decimal_odds = float(row["decision_decimal_odds"] or row["decimal_odds"])
                research_pnl = profit_units(result, units, decimal_odds)
                row.update(
                    {
                        "research_score_units": f"{units:.4f}",
                        "research_pnl_units": f"{research_pnl:.6f}",
                        "research_scored_at_utc": scored_at,
                        "research_scoring_note": note,
                    }
                )
                updated.append(row.copy())
            for row in updated:
                self.audit.append(
                    "research_score_updated",
                    row["pick_id"],
                    {
                        "research_score_units": row["research_score_units"],
                        "research_pnl_units": row["research_pnl_units"],
                        "note": note,
                    },
                )
            self._write_rows(rows)
        return updated

    def report(
        self,
        filters: dict[str, str] | None = None,
        *,
        by_odds_range: bool = False,
    ) -> dict[str, object]:
        rows = self.rows(filters)
        qualified = [row for row in rows if is_qualified_row(row)]
        research = [row for row in rows if is_research_row(row)]
        settled_qualified = [row for row in qualified if row["status"] == PickStatus.SETTLED.value]
        wagered = sum(float(row["units"] or 0) for row in settled_qualified)
        pnl = sum(float(row["pnl_units"] or 0) for row in settled_qualified)
        clv = [
            float(row["probability_clv"])
            for row in settled_qualified
            if row["probability_clv"] and not is_pre_fix_ncaab_close(row)
        ]
        research_clv = [
            float(row["probability_clv"])
            for row in research
            if row["probability_clv"] and not is_pre_fix_ncaab_close(row)
        ]
        scored_research = [row for row in research if row["research_score_units"]]
        research_staked = sum(float(row["research_score_units"]) for row in scored_research)
        research_pnl = sum(float(row["research_pnl_units"] or 0) for row in scored_research)
        calibration_rows = [
            row
            for row in rows
            if row["status"] == PickStatus.SETTLED.value and row["result"] in {"win", "loss"}
        ]
        calibration = calibration_metrics(
            [float(row["model_probability"]) for row in calibration_rows],
            [1 if row["result"] == "win" else 0 for row in calibration_rows],
        )
        output: dict[str, Any] = {
            "records": len(rows),
            "qualified_shadow_calls": len(qualified),
            "research_observations": len(research),
            "no_calls": sum(row["decision"] == "NO_CALL" for row in rows),
            "paper_call_team_banned_count": sum(
                row["reason_code"] == "PAPER_CALL_TEAM_BANNED" for row in rows
            ),
            "open": sum(row["status"] == PickStatus.OPEN.value for row in rows),
            "settled_qualified": len(settled_qualified),
            "qualified_wins": sum(row["result"] == "win" for row in settled_qualified),
            "qualified_losses": sum(row["result"] == "loss" for row in settled_qualified),
            "qualified_pushes": sum(row["result"] == "push" for row in settled_qualified),
            "qualified_pnl_units": round(pnl, 4),
            "qualified_roi": round(pnl / wagered, 6) if wagered else None,
            "qualified_mean_raw_probability_clv": round(sum(clv) / len(clv), 6) if clv else None,
            "research_mean_raw_probability_clv": round(sum(research_clv) / len(research_clv), 6)
            if research_clv
            else None,
            "research_scored_records": len(scored_research),
            "research_staked_units": round(research_staked, 4),
            "research_pnl_units": round(research_pnl, 6),
            "research_roi": round(research_pnl / research_staked, 6) if research_staked else None,
            "research_wins": sum(row["result"] == "win" for row in scored_research),
            "research_losses": sum(row["result"] == "loss" for row in scored_research),
            "research_pushes": sum(row["result"] == "push" for row in scored_research),
            "calibration": calibration,
            "loss_reviews_required": sum(row["review_status"] == "review_required" for row in rows),
            "by_origin": self._counts(rows, "model_origin"),
            "by_record_type": self._counts(rows, "record_type"),
            "by_model_version": self._counts(rows, "model_version"),
            "by_calibration_version": self._counts(rows, "calibration_version"),
            "by_market_evaluation": {
                market.value: self._evaluation_metrics(
                    [row for row in rows if row["market_type"] == market.value]
                )
                for market in MarketType
            },
            "filters": filters or {},
            "clv_definition": "closing raw implied probability minus decision raw implied probability at the recorded selection; line movement reported separately",
        }
        if by_odds_range:
            output["by_odds_range"] = self._odds_range_metrics(rows)
        return output

    def _migrate_if_needed(self) -> str | None:
        if self.authority == "sqlite":
            return None
        if not self.path.exists() or self.path.stat().st_size == 0:
            return None
        headers, rows = read_xlsx_rows(self.path)
        if headers == FIELDNAMES:
            return None
        if not set(headers).issubset(set(FIELDNAMES)):
            unknown = sorted(set(headers) - set(FIELDNAMES))
            raise ValueError(f"cannot migrate picks.xlsx with unknown fields: {unknown}")
        current_schema = next(
            (row.get("ledger_schema_version") for row in rows if row.get("ledger_schema_version")), "1"
        )
        backup = self._backup_path(str(current_schema))
        if not backup.exists():
            shutil.copy2(self.path, backup)
        migrated = self._migrated_rows(rows)
        self._write_rows(migrated)
        return str(current_schema)

    @staticmethod
    def _migrated_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
        migrated: list[dict[str, str]] = []
        for old in rows:
            row = {field: old.get(field, "") or "" for field in FIELDNAMES}
            forced = row["call_type"] == "forced_call"
            if not row["record_type"] and forced:
                row["legacy_units"] = row["units"]
                row["units"] = "0.00"
                row["record_type"] = legacy_record_type(False)
                row["decision"] = "RESEARCH_OBSERVATION"
                row["reason_code"] = "NO_CALL_MODEL_UNVALIDATED"
                row["call_type"] = "research_observation"
            elif not row["record_type"]:
                row["record_type"] = legacy_record_type(True)
                row["decision"] = "CALL"
                row["reason_code"] = "QUALIFIED"
            row["ledger_schema_version"] = LEDGER_SCHEMA_VERSION
            version = row["model_version"].casefold()
            row["model_origin"] = row["model_origin"] or (
                ModelOrigin.SYNTHETIC_TEST.value
                if "test" in version or "smoke" in version
                else (
                    ModelOrigin.ANALYST_ESTIMATE.value
                    if "analyst" in version
                    else ModelOrigin.STATISTICAL_MODEL.value
                )
            )
            row["model_state_at_decision"] = row["model_state_at_decision"] or "enabled"
            row["calibration_method"] = row["calibration_method"] or "identity"
            row["calibration_version"] = row["calibration_version"] or "identity-v1"
            row["feature_schema_version"] = row["feature_schema_version"] or "legacy-1"
            row["entity_map_version"] = row["entity_map_version"] or "legacy-unresolved"
            row["code_revision"] = row["code_revision"] or "legacy"
            row["original_away_team"] = row["away_team"]
            row["original_home_team"] = row["home_team"]
            row["decision_line"] = row["line"]
            row["decision_american_odds"] = row["american_odds"]
            row["decision_decimal_odds"] = row["decimal_odds"]
            row["decision_raw_implied_probability"] = row["market_implied_probability"]
            row["closing_decimal_odds"] = row["closing_decimal_odds"] or (
                f"{american_to_decimal(int(row['closing_american_odds'])):.6f}"
                if row["closing_american_odds"]
                else ""
            )
            row["closing_raw_implied_probability"] = row["closing_implied_probability"]
            migrated.append(row)
        return migrated

    def _write_rows(self, rows: list[dict[str, str]]) -> None:
        if self.authority == "sqlite":
            if _defer_sqlite_xlsx_export(self):
                return
            # The XLSX is a best-effort EXPORT under sqlite authority —
            # its failure is an alarm, never a mutation failure (the
            # canonical store already committed).
            try:
                self._write_rows_unchecked(rows)
            except Exception:
                logging.getLogger(__name__).warning(
                    "xlsx export write failed (sqlite commit already succeeded)",
                    exc_info=True,
                )
                if self.mirror is not None:
                    _parity_alarm(self.mirror, "export write")
            return
        self._write_rows_unchecked(rows)

    def _write_export(self, rows: list[dict[str, str]], pick_scoped: bool) -> None:
        """``_write_rows(rows)``, where ``rows`` is only the mutated pick when ``pick_scoped``.

        The export needs every row, so a scoped caller leaves it to the deferral's rebuild on exit
        (registering this ledger for it, as ``_write_rows`` would).
        """
        if not pick_scoped:
            self._write_rows(rows)
        elif not _defer_sqlite_xlsx_export(self):
            # The deferral ended between the check and here (another thread's context exited): the
            # canonical store already holds the mutation, so export every row from it.
            self._write_rows(self._read_unlocked())

    def _write_rows_unchecked(self, rows: list[dict[str, str]]) -> None:
        if self.retired:
            # Silent no-op, not an error: every real caller (initialize's
            # empty-workbook bootstrap, a fresh pick append, settle/void/etc.
            # on a real existing pick) is legitimate, ordinary control flow
            # for the sports that still forecast through a retired Main
            # ledger -- raising here would crash the daily command's
            # per-sport loop, which has no per-sport exception boundary. A
            # retired ledger enforces "no writes" by never persisting
            # anything, not by refusing to be called.
            return
        unknown = sorted({key for row in rows for key in row} - set(FIELDNAMES))
        if unknown:
            raise ValueError(f"cannot write picks.xlsx with unknown fields: {unknown}")
        write_xlsx_rows_atomic(self.path, FIELDNAMES, rows, fast=True)

    def _read_unlocked(
        self,
        *,
        event_id: str | None = None,
        pick_id: str | None = None,
        open_only: bool = False,
        stable_order: bool = False,
        created_since: str | None = None,
        created_before: str | None = None,
    ) -> list[dict[str, str]]:
        """Every live row of this ledger, or only one event's (``event_id``), one pick's
        (``pick_id``), the open ones (``open_only``) or those created at or after ``created_since``
        / before ``created_before`` (text order of created_at_utc).

        The narrowing applies under sqlite authority only; the XLSX path has no index to
        use and always returns every row.
        """
        if self.authority == "sqlite":
            if self.mirror is None or not self.tier:
                raise RuntimeError("sqlite ledger authority requires a RuntimeLedgerStore and ledger tier")
            canonical_rows: list[dict[str, str]] = []
            # Retired rows are dropped in SQL: settlement reads once per pick, and most stored rows of a
            # busy sport are superseded ones that were decoded only to be thrown away (about 1 s a read).
            # ``open_only`` rows are never retired and come in the order a full read yields them.
            for projected in self.mirror.pick_rows(
                tier=self.tier,
                sport=self.sport,
                event_id=event_id,
                pick_id=pick_id,
                status="open" if open_only else None,
                exclude_statuses=None if open_only else RETIRED_STATUSES,
                # An event or window read takes the (created_at_utc, rowid) order of a full read explicitly.
                stable_order=open_only
                or stable_order
                or event_id is not None
                or created_since is not None
                or created_before is not None,
                created_since=created_since,
                created_before=created_before,
            ):
                row = dict.fromkeys(FIELDNAMES, "")
                row.update(
                    {
                        key: "" if value is None else str(value)
                        for key, value in projected.items()
                        if key in row
                    }
                )
                canonical_rows.append(row)
            return canonical_rows
        if not self.path.exists() or self.path.stat().st_size == 0:
            return []
        headers, rows = read_xlsx_rows(self.path)
        if headers != FIELDNAMES:
            raise ValueError("picks.xlsx schema does not match this code version")
        return rows

    def _set_legacy_units(self, pick_id: str, units: float) -> None:
        with self._lock():
            rows = self._read_unlocked()
            row = self._find(rows, pick_id)
            row["legacy_units"] = f"{units:.2f}"
            self._write_rows(rows)

    @staticmethod
    def _find(rows: list[dict[str, str]], pick_id: str) -> dict[str, str]:
        for row in rows:
            if row["pick_id"] == pick_id:
                return row
        raise KeyError(f"unknown pick id: {pick_id}")

    @staticmethod
    def _counts(rows: list[dict[str, str]], field: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in rows:
            key = row[field] or "unknown"
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    @staticmethod
    def _evaluation_metrics(rows: list[dict[str, str]]) -> dict[str, object]:
        binary = [
            row
            for row in rows
            if row["status"] == PickStatus.SETTLED.value and row["result"] in {"win", "loss"}
        ]
        if not binary:
            return {
                "count": 0,
                "win_rate": None,
                "model_brier": None,
                "market_brier": None,
                "flat_one_unit_pnl": 0.0,
                "mean_clv": None,
                "calibration": {"status": "insufficient_sample", "sample_size": 0},
            }
        outcomes = [1 if row["result"] == "win" else 0 for row in binary]
        model_probabilities = [float(row["model_probability"]) for row in binary]
        market_probabilities = [
            float(row["decision_raw_implied_probability"] or row["market_implied_probability"])
            for row in binary
        ]
        flat_pnl = sum(
            float(row["decision_decimal_odds"] or row["decimal_odds"]) - 1 if row["result"] == "win" else -1.0
            for row in binary
        )
        clv = [
            float(row["probability_clv"])
            for row in binary
            if row["probability_clv"] and not is_pre_fix_ncaab_close(row)
        ]
        return {
            "count": len(binary),
            "win_rate": sum(outcomes) / len(outcomes),
            "model_brier": sum(
                (probability - outcome) ** 2
                for probability, outcome in zip(model_probabilities, outcomes, strict=True)
            )
            / len(binary),
            "market_brier": sum(
                (probability - outcome) ** 2
                for probability, outcome in zip(market_probabilities, outcomes, strict=True)
            )
            / len(binary),
            "flat_one_unit_pnl": round(flat_pnl, 6),
            "mean_clv": sum(clv) / len(clv) if clv else None,
            "calibration": calibration_metrics(model_probabilities, outcomes),
        }

    @classmethod
    def _odds_range_metrics(cls, rows: list[dict[str, str]]) -> list[dict[str, object]]:
        settled = [
            row
            for row in rows
            if row["status"] == PickStatus.SETTLED.value and row["result"] in {"win", "loss"}
        ]
        buckets = []
        for index in range(10):
            lower = index / 10
            upper = (index + 1) / 10
            members = []
            for row in settled:
                probability = float(
                    row["decision_raw_implied_probability"] or row["market_implied_probability"]
                )
                if lower <= probability < upper or (index == 9 and probability == 1.0):
                    members.append(row)
            buckets.append(
                {
                    "range": f"[{lower:.1f}-{upper:.1f}]",
                    "lower": lower,
                    "upper": upper,
                    **cls._evaluation_metrics(members),
                }
            )
        return buckets

    @staticmethod
    def _filter_rows(rows: list[dict[str, str]], filters: dict[str, str]) -> list[dict[str, str]]:
        aliases = {"origin": "model_origin", "market": "market_type"}
        normalized = {}
        for key, value in filters.items():
            field = aliases.get(key, key)
            if field == "record_type":
                value = {
                    "qualified": legacy_record_type(True),
                    "research": legacy_record_type(False),
                }.get(value, value)
            normalized[field] = value
        return [row for row in rows if all(row.get(field) == value for field, value in normalized.items())]

    @staticmethod
    def _decision_audit_payload(row: dict[str, str]) -> dict[str, str]:
        return {field: row[field] for field in DECISION_FIELDS if field in row}

    @staticmethod
    def _assert_decision_snapshot(row: dict[str, str], snapshot: dict[str, str]) -> None:
        for field, value in snapshot.items():
            if row[field] != value:
                raise AssertionError(f"decision field changed during settlement: {field}")

    def _backup_path(self, version: str = "1") -> Path:
        return self.path.with_suffix(self.path.suffix + f".bak-v{version}")
