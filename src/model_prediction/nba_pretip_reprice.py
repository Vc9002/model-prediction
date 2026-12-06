"""Light NBA spread and total re-price just before tip, run by the pre-tip capture worker.

Why: the anchor models (nba-anchor-v12-spread, nba-anchor-v10 total) pick a side by where the
sportsbook consensus sits against the Polymarket line, so a row saved by a daily run 35 minutes
before tip can name the other side or line by tip. The pre-tip capture (every 10 minutes) already
brings fresh consensus and Polymarket quotes; this step prices the games about to start again from
them and replaces an open row whose side or line changed. The buyer then buys the replaced row.

Mode (``<runtime root>/nba_pretip_reprice.json``, ``{"mode": "off|shadow|apply", "window_minutes": 30}``):

- ``off`` is the default, also for a missing, unreadable or unrecognised file or value. Nothing is
  imported, priced or written.
- ``shadow`` prices and writes what it WOULD change to ``<runtime root>/nba_pretip_reprice/shadow.jsonl``.
  No ledger is written (the pricers get recording stand-ins); no daily lock is taken.
- ``apply`` also replaces the rows. It refuses unless the ledger authority is ``sqlite`` (the buyer reads
  only SQLite), and only ever touches an existing open Flat or Main row of an unstarted game.

Rules (all in ``plan_reprice``, a pure function, so each is unit-tested without a ledger):

- Only open rows of games starting inside the window and further than ``MIN_LEAD_SECONDS`` away.
  Spread and total only. No row is created for a game that has none.
- A row is replaced only by a fresher call that is buyable (units above 0, quote evidence) whose side
  or line differs; an unchanged pick writes nothing. A game the pricer dropped (missing injury or box
  feed, no anchor, no ask) keeps its row: nothing is retired without a replacement.
- A line change (different absolute line) writes the new row first and retires the old after. The
  ledger's duplicate key ignores the side and uses the absolute line, and the SQLite unique index on
  the open contract does the same, so a SIDE flip on the same line cannot hold two open rows: that
  case retires first and writes second, with a pending journal that restores the old row if the write
  fails or the process dies between the two. The buyer meanwhile acts on the newest open row only.
- Fails soft: ``run_reprice`` never raises and the capture's exit code is never touched.

Locks (order: daily.lock, then auto_buyer_live.lock, the order ``auto_buyer_lock`` documents):

- ``daily.lock`` is taken without waiting. It is probed before pricing (a held lock returns
  ``skipped_daily_running`` with ``phase: before_pricing``, so a daily run costs no pricing) and taken
  again for the write phase only (``phase: before_apply``). Skipping is safe: the row stands, and the
  next capture is 10 minutes away. The disposable XLSX rebuild at the end of the deferral runs after
  the lock is released.
- The buyer never takes daily.lock (its workers take auto_buyer.lock and auto_buyer_live.lock), so a
  daily lock alone would not keep a buyer pass from reading the old row just before a replacement.
  Each replacement therefore also holds ``auto_buyer_live.lock`` (waited for up to
  ``BUYER_LOCK_WAIT_SECONDS``; busy means that action is skipped, status ``skipped_buyer_busy``).
  The live pass holds that lock for its whole run and reads the open rows once at its start, so a
  replacement lands between passes. The paper pass holds auto_buyer.lock instead and is not waited
  for: a paper buy of a row replaced a moment later is the intended control behaviour. The buyer
  waits for nothing this step holds, so the wait-for graph has no cycle.
- The journal (``pending.json``) holds every retire-first replacement from before its retire until
  its write (or a confirmed restore) lands. An entry is dropped only when the new row is written, the
  old row is restored, or the slot holds an open row; anything else stays. In apply mode a non-empty
  journal is reconciled at the start of every run, before the nothing-in-window and no-call returns.
- A retire-first replacement starts only with ``RETIRE_FIRST_MIN_BUDGET_SECONDS`` left, and the
  worker (``nba_pretip_capture_worker``) waits, bounded, for a thread that is writing instead of
  leaving through ``os._exit``; ``RepriceProgress`` carries the cancel flag and the action records.

Not done here on purpose: the moneyline coherence retirement the daily's spread path performs, and
exposure-capped sizing (the stand-in ledger reports no competing exposure, as after the daily clear).
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .domain import EASTERN, iso_utc, parse_utc, utc_now

_logger = logging.getLogger(__name__)

MODE_OFF = "off"
MODE_SHADOW = "shadow"
MODE_APPLY = "apply"
SETTINGS_FILENAME = "nba_pretip_reprice.json"
OUTPUT_DIRNAME = "nba_pretip_reprice"
SHADOW_FILENAME = "shadow.jsonl"
PENDING_FILENAME = "pending.json"

DEFAULT_WINDOW_MINUTES = 30.0
MIN_WINDOW_MINUTES = 10.0
MAX_WINDOW_MINUTES = 45.0
# A game closer than this is never touched: the buyer's resting fallback expires 90 s before the
# start, and a pricing pass takes tens of seconds.
MIN_LEAD_SECONDS = 120.0
# A retire-first replacement (retire, then write) starts only with this much budget left.
RETIRE_FIRST_MIN_BUDGET_SECONDS = 20.0
# How long the buyer's live lock may be waited for around one replacement.
BUYER_LOCK_WAIT_SECONDS = 25.0
TIERS = ("flat", "main")
MARKETS = ("spread", "total")
# Shapes the buyer needs from a row; checked on the request before anything is replaced.
_BUYABLE_PROVENANCE = {"archived_two_sided_bbo", "decision_time_executable_quote", "indicative_slate"}
_ANCHOR_RE = re.compile(r"anchor\s+\S+\s+observed\s+(\d{4}-\d\d-\d\dT[^\s;]+)")


# ------------------------------------------------------------------ settings


@dataclass(frozen=True)
class RepriceSettings:
    mode: str = MODE_OFF
    window_minutes: float = DEFAULT_WINDOW_MINUTES


def read_settings(runtime_root: Path | str) -> RepriceSettings:
    """The mode file, fail-closed: anything but an exact "shadow" or "apply" is off."""
    path = Path(runtime_root) / SETTINGS_FILENAME
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return RepriceSettings()
    if not isinstance(raw, dict):
        return RepriceSettings()
    mode = raw.get("mode")
    if mode not in (MODE_SHADOW, MODE_APPLY):
        return RepriceSettings()
    window = raw.get("window_minutes", DEFAULT_WINDOW_MINUTES)
    if isinstance(window, bool) or not isinstance(window, (int, float)) or not math.isfinite(window):
        window = DEFAULT_WINDOW_MINUTES
    window = min(MAX_WINDOW_MINUTES, max(MIN_WINDOW_MINUTES, float(window)))
    return RepriceSettings(mode=str(mode), window_minutes=window)


# ------------------------------------------------------------------ data


@dataclass(frozen=True)
class OpenRow:
    pick_id: str
    tier: str
    event_id: str
    market: str
    model_id: str
    selection: str
    line: float | None
    event_start: datetime
    created_at: datetime
    quote_observed: datetime | None
    anchor_observed: datetime | None

    @property
    def slot(self) -> tuple[str, str, str, str]:
        return (self.tier, self.event_id, self.market, self.model_id)


@dataclass(frozen=True)
class FreshCall:
    """What a pricing pass would write for one tier, event and market (nothing was written)."""

    tier: str
    event_id: str
    market: str
    model_id: str
    selection: str
    line: float | None
    event_start: datetime
    decided_at: datetime
    quote_observed: datetime | None
    anchor_observed: datetime | None
    buyable: bool
    units: float
    request: Any = field(default=None, compare=False, repr=False)
    eligibility: Any = field(default=None, compare=False, repr=False)

    @property
    def slot(self) -> tuple[str, str, str, str]:
        return (self.tier, self.event_id, self.market, self.model_id)


@dataclass(frozen=True)
class Action:
    kind: str  # "replace" | "retire_duplicate" | "keep"
    reason: str
    old: OpenRow
    new: FreshCall | None = None
    order: str = ""  # replace only: "write_first" | "retire_first"


def _same_line(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) < 1e-9


def _fresher(new: datetime | None, old: datetime | None) -> bool | None:
    """True if later, False if earlier, None if equal or either unknown."""
    if new is None or old is None or new == old:
        return None
    return new > old


# ------------------------------------------------------------------ planner (pure)


def plan_reprice(
    open_rows: Sequence[OpenRow],
    calls: Sequence[FreshCall],
    *,
    now: datetime,
    window_minutes: float,
    min_lead_seconds: float = MIN_LEAD_SECONDS,
) -> list[Action]:
    """The actions for one pass. ``keep`` entries carry the reason a row was left alone."""
    by_slot: dict[tuple[str, str, str, str], list[OpenRow]] = {}
    for row in open_rows:
        if row.tier in TIERS and row.market in MARKETS and row.event_start > now:
            by_slot.setdefault(row.slot, []).append(row)
    latest_call: dict[tuple[str, str, str, str], FreshCall] = {}
    for call in calls:
        held = latest_call.get(call.slot)
        if held is None or call.decided_at > held.decided_at:
            latest_call[call.slot] = call
    earliest = now + timedelta(seconds=min_lead_seconds)
    latest = now + timedelta(minutes=window_minutes)
    actions: list[Action] = []
    for slot, rows in sorted(by_slot.items()):
        ordered = sorted(rows, key=lambda r: (r.created_at, r.pick_id))
        current = ordered[-1]
        # Reconcile first: a slot with two open rows keeps its newest (the other was left by a
        # write-first replacement whose retire failed, or by a crash).
        for stale in ordered[:-1]:
            if stale.event_start > earliest:
                actions.append(Action("retire_duplicate", "older_open_row_of_slot", stale))
        if not earliest < current.event_start <= latest:
            continue
        call = latest_call.get(slot)
        if call is None:
            actions.append(Action("keep", "no_fresh_call", current))
        elif call.decided_at <= current.created_at:
            actions.append(Action("keep", "fresh_call_not_newer_than_row", current, call))
        elif call.selection == current.selection and _same_line(call.line, current.line):
            actions.append(Action("keep", "unchanged", current, call))
        elif not call.buyable:
            actions.append(Action("keep", "new_call_not_buyable", current, call))
        else:
            quote = _fresher(call.quote_observed, current.quote_observed)
            anchor = _fresher(call.anchor_observed, current.anchor_observed)
            if quote is False or anchor is False or (quote is None and anchor is None):
                actions.append(Action("keep", "inputs_not_fresher", current, call))
                continue
            if call.quote_observed is None or call.anchor_observed is None:
                actions.append(Action("keep", "inputs_not_fresher", current, call))
                continue
            order = (
                "write_first"
                if not _same_line(
                    None if call.line is None else abs(call.line),
                    None if current.line is None else abs(current.line),
                )
                else "retire_first"
            )
            actions.append(Action("replace", "side_or_line_changed", current, call, order))
    return actions


# ------------------------------------------------------------------ reading open rows


_OPEN_ROWS_SQL = """
SELECT pick_id, ledger_tier, event_id, lower(market_type), model_id, selection, line,
       event_start_utc, created_at_utc,
       CASE WHEN json_valid(decision_payload_json)
            THEN json_extract(decision_payload_json, '$.observed_at_utc') END,
       CASE WHEN json_valid(decision_payload_json)
            THEN json_extract(decision_payload_json, '$.rationale') END
FROM ledger_records
WHERE ledger_tier IN ('flat', 'main') AND sport = 'nba' AND status = 'open' AND event_id IS NOT NULL
"""


def _maybe_time(value: Any) -> datetime | None:
    try:
        return parse_utc(str(value)) if value not in (None, "") else None
    except (TypeError, ValueError, OverflowError):
        return None


def read_open_rows(ledgers_db: Path | str) -> list[OpenRow]:
    """Open NBA Flat and Main spread and total rows, read-only (a few dozen rows, no payload decode)."""
    conn = sqlite3.connect(f"{Path(ledgers_db).resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
    try:
        raw = conn.execute(_OPEN_ROWS_SQL).fetchall()
    finally:
        conn.close()
    rows: list[OpenRow] = []
    for (
        pick_id,
        tier,
        event_id,
        market,
        model_id,
        selection,
        line,
        start,
        created,
        observed,
        rationale,
    ) in raw:
        if market not in MARKETS:
            continue
        start_t, created_t = _maybe_time(start), _maybe_time(created)
        if start_t is None or created_t is None:
            continue
        anchor = _ANCHOR_RE.search(str(rationale or ""))
        rows.append(
            OpenRow(
                pick_id=str(pick_id),
                tier=str(tier),
                event_id=str(event_id),
                market=str(market),
                model_id=str(model_id or ""),
                selection=str(selection or "").lower(),
                line=None if line is None else float(line),
                event_start=start_t,
                created_at=created_t,
                quote_observed=_maybe_time(observed),
                anchor_observed=_maybe_time(anchor.group(1)) if anchor else None,
            )
        )
    return rows


# ------------------------------------------------------------------ pricing stand-ins


class RecordingLedger:
    """Stands in for a Main or Flat ledger while the existing slate pricers run.

    The pricers price a game and append a pick through ``append_evaluated``; here the append is
    only recorded, so pricing writes nothing. Exposure reads are answered with no competing
    exposure (as after the daily clear) and the moneyline-coherence read finds no rows, which
    leaves the daily's moneyline retirement out of this step.
    """

    def __init__(self, tier: str) -> None:
        self.tier = tier
        self.calls: list[tuple[Any, Any, datetime | None]] = []

    def exposure(self, request: Any, now: datetime | None = None, canonical_team_ids: Any = None) -> Any:
        from .units import Exposure

        return Exposure(0.0, 0.0, 0.0, 0.0)

    def append_evaluated(self, request: Any, eligibility: Any, now: datetime | None = None) -> dict[str, str]:
        self.calls.append((request, eligibility, now))
        return {"pick_id": ""}

    def rows(self, filters: dict[str, str] | None = None) -> list[dict[str, str]]:
        return []

    def supersede_open_rows(
        self, pick_ids: list[str], reason: str, allow_staked_removal: bool = False
    ) -> list[str]:
        return []


def _buyable(request: Any, eligibility: Any, units: float) -> bool:
    """Whether a row written from this call would pass the buyer's row test for its model and market."""
    from .portfolio.auto_executor import BuyCohort, _row_in_cohort

    try:
        row = {
            **request.as_dict(),
            "model_id": request.model_version,
            "status": "open",
            "edge": eligibility.edge,
            "units": units,
        }
        if row.get("market_quote_provenance") not in _BUYABLE_PROVENANCE:
            return False
        cohort = BuyCohort(request.model_version, "nba", request.market_type.value, -0.25, 0.25, "paper")
        return units > 0 and _row_in_cohort(row, cohort)
    except Exception:  # noqa: BLE001 -- an unreadable call is not buyable
        return False


def calls_from_recorders(recorders: dict[str, RecordingLedger]) -> list[FreshCall]:
    from .ledger import _edge_sized_units

    out: list[FreshCall] = []
    for tier, recorder in recorders.items():
        for request, eligibility, decided in recorder.calls:
            market = request.market_type.value
            if market not in MARKETS or decided is None:
                continue
            try:
                units = float(_edge_sized_units(request, eligibility))
                anchor = _ANCHOR_RE.search(str(request.rationale or ""))
                out.append(
                    FreshCall(
                        tier=tier,
                        event_id=str(request.event_id),
                        market=market,
                        model_id=str(request.model_version),
                        selection=str(request.selection).lower(),
                        line=None if request.line is None else float(request.line),
                        event_start=parse_utc(str(request.event_start_utc)),
                        decided_at=decided,
                        quote_observed=_maybe_time(request.observed_at_utc),
                        anchor_observed=_maybe_time(anchor.group(1)) if anchor else None,
                        buyable=_buyable(request, eligibility, units),
                        units=units,
                        request=request,
                        eligibility=eligibility,
                    )
                )
            except Exception:
                _logger.warning(
                    "nba reprice: call for %s unreadable", getattr(request, "event_id", "?"), exc_info=True
                )
    return out


def _load_pricing_context() -> tuple[Any, Any, Any]:
    """(config, entity registry, ban list) exactly as the daily run builds them."""
    from .audit import AuditLog
    from .bans import TeamBanList
    from .config import audit_path, config_path, entity_registry_path, load_config
    from .entities import EntityRegistry

    config = load_config()
    registry = EntityRegistry.from_json(entity_registry_path(config))
    return config, registry, TeamBanList(config_path(), registry, AuditLog(audit_path(config)))


def default_pricer(
    data_root: Path,
    *,
    forecast_fns: dict[str, Callable[..., Any]] | None = None,
    context_fn: Callable[[], tuple[Any, Any, Any]] | None = None,
) -> Callable[[str], list[FreshCall]]:
    """The existing NBA slate pricers, run against recording ledgers. Imports are deferred to here."""

    def price(game_date: str) -> list[FreshCall]:
        fns = forecast_fns
        if fns is None:
            from .cli.forecast import _forecast_nba_spread_sport, _forecast_nba_total_sport

            fns = {"spread": _forecast_nba_spread_sport, "total": _forecast_nba_total_sport}
        config, registry, bans = (context_fn or _load_pricing_context)()
        recorders = {tier: RecordingLedger(tier) for tier in TIERS}
        for market in MARKETS:
            fns[market](
                data_root=data_root,
                args_date=game_date,
                config=config,
                registry=registry,
                bans=bans,
                main_ledger=recorders["main"],
                flat_ledger=recorders["flat"],
            )
        return calls_from_recorders(recorders)

    return price


# ------------------------------------------------------------------ shadow output


def write_shadow(runtime_root: Path | str, actions: Sequence[Action], *, now: datetime, mode: str) -> int:
    """Append what the pass would change (replace and retire entries only) to the shadow JSONL."""
    changes = [a for a in actions if a.kind != "keep"]
    if not changes:
        return 0
    out = Path(runtime_root) / OUTPUT_DIRNAME
    out.mkdir(parents=True, exist_ok=True)
    with (out / SHADOW_FILENAME).open("a", encoding="utf-8") as handle:
        for action in changes:
            new = action.new
            handle.write(
                json.dumps(
                    {
                        "at_utc": iso_utc(now),
                        "mode": mode,
                        "kind": action.kind,
                        "reason": action.reason,
                        "order": action.order,
                        "tier": action.old.tier,
                        "event_id": action.old.event_id,
                        "market": action.old.market,
                        "model_id": action.old.model_id,
                        "event_start_utc": iso_utc(action.old.event_start),
                        "old": {
                            "pick_id": action.old.pick_id,
                            "selection": action.old.selection,
                            "line": action.old.line,
                            "created_at_utc": iso_utc(action.old.created_at),
                        },
                        "new": None
                        if new is None
                        else {
                            "selection": new.selection,
                            "line": new.line,
                            "decided_at_utc": iso_utc(new.decided_at),
                            "units": new.units,
                        },
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    return len(changes)


# ------------------------------------------------------------------ apply


def _journal_path(runtime_root: Path | str) -> Path:
    return Path(runtime_root) / OUTPUT_DIRNAME / PENDING_FILENAME


def _read_journal(runtime_root: Path | str) -> list[dict[str, Any]] | None:
    """The pending journal; ``[]`` only when there is none, ``None`` when it cannot be trusted.

    Only a missing file means empty. A read error leaves the file alone. A file that is not a JSON
    list is moved aside to ``pending.json.bad.<timestamp>`` (it may name a retired row that must be
    restored by hand) and reported loudly. Callers must not write from a ``None``.
    """
    path = _journal_path(runtime_root)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except OSError:
        _logger.exception(
            "nba reprice: pending journal %s is unreadable; nothing will be written to it", path
        )
        return None
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if not isinstance(data, list):
        aside = path.with_name(f"{path.name}.bad.{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}")
        try:
            path.replace(aside)
            _logger.error(
                "nba reprice: pending journal was corrupt; moved to %s (restore its rows by hand)", aside
            )
        except OSError:
            _logger.exception("nba reprice: pending journal is corrupt and could not be moved aside")
        return None
    return [item for item in data if isinstance(item, dict)]


def bad_journal_files(runtime_root: Path | str) -> list[Path]:
    """Corrupt journals moved aside (never auto-deleted): each may name a retired row to restore by hand."""
    folder = _journal_path(runtime_root).parent
    try:
        return sorted(folder.glob(f"{PENDING_FILENAME}.bad.*"))
    except OSError:
        return []


def _write_journal(runtime_root: Path | str, items: list[dict[str, Any]]) -> None:
    path = _journal_path(runtime_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _old_row_for_restore(ledger: Any, action_old: OpenRow) -> dict[str, str] | None:
    """The full ledger row of ``action_old`` (event-indexed read), for a restore after a failed write."""
    mirror = getattr(ledger, "mirror", None)
    if mirror is None:
        return None
    for row in mirror.pick_rows(tier=ledger.tier, sport="nba", event_id=action_old.event_id):
        if str(row.get("pick_id")) == action_old.pick_id:
            return {key: "" if value is None else str(value) for key, value in row.items()}
    return None


# Entries whose status is one of these are resolved and leave the journal; every other outcome
# (restore raised, restored nothing, row not found) stays until a later run restores the old row.
_RESOLVED_PENDING = frozenset({"restored", "slot_has_open_row", "dropped_too_old"})
# A journal entry older than this is dropped instead of restored: by then the game is long over and
# the daily settlement owns whatever row exists. A started game alone does not drop an entry.
JOURNAL_MAX_AGE = timedelta(hours=3)


def _clear_pending(runtime_root: Path | str, pick_id: str) -> bool:
    """Drop one entry; False (and nothing written) when the journal cannot be read."""
    current = _read_journal(runtime_root)
    if current is None:
        return False
    _write_journal(runtime_root, [e for e in current if e.get("pick_id") != pick_id])
    return True


def _add_pending(runtime_root: Path | str, entry: dict[str, Any]) -> bool:
    current = _read_journal(runtime_root)
    if current is None:
        return False
    _write_journal(runtime_root, [*current, entry])
    return True


def _entry_expired(entry: dict[str, Any], now: datetime) -> str | None:
    """Only age retires an entry unrestored (``JOURNAL_MAX_AGE``, long past settlement).

    A started game is deliberately NOT expired: a crash between a retire and its write a few minutes
    before tip leaves the game without any row, which settlement would then never grade. The restore
    is attempted whenever the slot is empty, and the entry leaves the journal only once the row is
    restored or the slot holds an open row again.
    """
    written = _maybe_time(entry.get("at_utc"))
    if written is not None and now - written > JOURNAL_MAX_AGE:
        return "dropped_too_old"
    return None


def reconcile_pending(
    runtime_root: Path | str,
    ledgers: dict[str, Any],
    open_rows: Sequence[OpenRow],
    *,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Reopen the old row of a retire-first replacement that never got its new row.

    Only entries that are confirmed resolved (the slot holds an open row, or the old row was restored)
    leave the journal; anything else is kept and tried again by the next run. An entry older than
    ``JOURNAL_MAX_AGE`` is dropped with a warning (its record is in the result) rather than restored; a
    started game is still restored while its slot is empty. An unreadable journal is reported and
    never rewritten.
    """
    results: list[dict[str, Any]] = []
    journal = _read_journal(runtime_root)
    if journal is None:
        return [{"pending": None, "status": "journal_unreadable"}]
    now = now or utc_now()
    held = {row.slot for row in open_rows}
    keep: list[dict[str, Any]] = []
    for entry in journal:
        slot = (entry.get("tier"), entry.get("event_id"), entry.get("market"), entry.get("model_id"))
        pick_id = str(entry.get("pick_id"))
        expired = None if slot in held else _entry_expired(entry, now)
        if slot in held:
            status = "slot_has_open_row"
        elif expired is not None:
            status = expired
            _logger.warning("nba reprice: pending %s dropped (%s), not restored", pick_id, expired)
        else:
            ledger = ledgers.get(str(entry.get("tier")))
            try:
                row = _old_row_for_restore(ledger, _pending_open_row(entry)) if ledger is not None else None
                if row is None:
                    status = "restore_row_not_found"
                else:
                    status = "restored" if ledger.restore_unreplaced_picks([row], ()) else "not_restored"
            except Exception:
                _logger.warning("nba reprice: restore of %s failed", pick_id, exc_info=True)
                status = "restore_error"
        results.append({"pending": pick_id, "status": status})
        if status not in _RESOLVED_PENDING:
            keep.append(entry)
    _write_journal(runtime_root, keep)
    return results


def _pending_open_row(entry: dict[str, Any]) -> OpenRow:
    now = utc_now()
    return OpenRow(
        pick_id=str(entry.get("pick_id")),
        tier=str(entry.get("tier")),
        event_id=str(entry.get("event_id")),
        market=str(entry.get("market")),
        model_id=str(entry.get("model_id")),
        selection="",
        line=None,
        event_start=now,
        created_at=now,
        quote_observed=None,
        anchor_observed=None,
    )


@dataclass
class RepriceProgress:
    """Shared between the re-price thread and the worker that supervises it.

    ``applying`` is set while ledger writes are in progress; ``cancel`` tells the thread to start no
    further action (the one in flight finishes); ``outcome`` collects every action's record as it
    happens, so a worker that gives up still reports the writes that did happen.
    """

    applying: threading.Event = field(default_factory=threading.Event)
    cancel: threading.Event = field(default_factory=threading.Event)
    outcome: list[dict[str, Any]] = field(default_factory=list)


def apply_actions(
    actions: Sequence[Action],
    ledgers: dict[str, Any],
    *,
    runtime_root: Path | str,
    now_fn: Callable[[], datetime] = utc_now,
    min_lead_seconds: float = MIN_LEAD_SECONDS,
    deadline: float | None = None,
    progress: RepriceProgress | None = None,
    buyer_lock_fn: Callable[[], Any] | None = None,
    buyer_unlock_fn: Callable[[Any], None] | None = None,
) -> list[dict[str, Any]]:
    """Carry out ``replace`` and ``retire_duplicate`` actions, Flat before Main. One dict per action.

    ``now_fn`` is read again immediately before every write: pricing takes tens of seconds, so a
    game that started meanwhile is never touched. A retire-first replacement starts only with
    ``RETIRE_FIRST_MIN_BUDGET_SECONDS`` left, so a deadline cannot land between its retire and write.
    With ``buyer_lock_fn`` each action holds the live buyer's lock (see the module docstring), and is
    skipped when the buyer is busy.
    """
    outcome: list[dict[str, Any]] = progress.outcome if progress is not None else []
    todo = [a for a in actions if a.kind != "keep"]
    todo.sort(key=lambda a: (a.old.tier != "flat", a.old.event_start, a.old.event_id, a.old.market))
    for action in todo:
        record: dict[str, Any] = {
            "kind": action.kind,
            "tier": action.old.tier,
            "event_id": action.old.event_id,
            "market": action.old.market,
            "old_pick_id": action.old.pick_id,
        }
        outcome.append(record)
        ledger = ledgers.get(action.old.tier)
        if ledger is None:
            record["status"] = "no_ledger"
            continue
        skip = _skip_reason(action, progress, deadline, now_fn, min_lead_seconds)
        if skip is not None:
            record["status"] = skip
            continue
        handle = buyer_lock_fn() if buyer_lock_fn is not None else True
        if handle is None:
            record["status"] = "skipped_buyer_busy"
            continue
        try:
            # The lock wait can be long (BUYER_LOCK_WAIT_SECONDS): cancel, budget and the start time are
            # checked again now that the lock is held, before anything is written.
            skip = _skip_reason(action, progress, deadline, now_fn, min_lead_seconds)
            if skip is not None:
                record["status"] = skip
                record["after_lock_wait"] = True
                continue
            _apply_one(action, ledger, record, runtime_root)
        except Exception as error:
            record["status"] = "error"
            record["error"] = f"{type(error).__name__}: {error}"[:200]
            _logger.warning("nba reprice: %s failed for %s", action.kind, action.old.event_id, exc_info=True)
        finally:
            if buyer_lock_fn is not None and buyer_unlock_fn is not None:
                buyer_unlock_fn(handle)
    return outcome


def _skip_reason(
    action: Action,
    progress: RepriceProgress | None,
    deadline: float | None,
    now_fn: Callable[[], datetime],
    min_lead_seconds: float,
) -> str | None:
    """Why this action must not start now, or None."""
    if progress is not None and progress.cancel.is_set():
        return "cancelled"
    remaining = None if deadline is None else deadline - time.monotonic()
    if remaining is not None and remaining <= 0:
        return "skipped_budget"
    if (
        remaining is not None
        and action.order == "retire_first"
        and remaining < RETIRE_FIRST_MIN_BUDGET_SECONDS
    ):
        return "skipped_budget_for_retire_first"
    if action.old.event_start - now_fn() <= timedelta(seconds=min_lead_seconds):
        return "skipped_too_close_to_start"
    return None


def _apply_one(action: Action, ledger: Any, record: dict[str, Any], runtime_root: Path | str) -> None:
    if action.kind == "retire_duplicate":
        retired = ledger.supersede_open_rows(
            [action.old.pick_id],
            reason="superseded by a newer open row of the same slot",
            allow_staked_removal=True,
        )
        record["status"] = "retired" if action.old.pick_id in retired else "retire_refused"
        return
    call = action.new
    if call is None:  # defensive: a replace always has its call
        record["status"] = "no_call"
        return
    reason = "pre-tip re-price replacement"
    if action.order == "write_first":
        new_row = ledger.append_evaluated(call.request, call.eligibility, now=call.decided_at)
        record["new_pick_id"] = new_row.get("pick_id")
        if action.old.tier == "flat" and not _written_row_buyable(new_row, call):
            ledger.supersede_open_rows(
                [str(new_row.get("pick_id"))],
                reason="re-price row not buyable; kept the earlier row",
                allow_staked_removal=True,
            )
            record["status"] = "new_row_not_buyable_reverted"
            return
        retired = ledger.supersede_open_rows([action.old.pick_id], reason=reason, allow_staked_removal=True)
        record["status"] = "replaced" if action.old.pick_id in retired else "written_old_not_retired"
        return
    # retire_first: a same-line side flip cannot hold two open rows (see the module docstring).
    restore_row = _old_row_for_restore(ledger, action.old)
    if restore_row is None:
        record["status"] = "skipped_no_restore_row"
        return
    if not _add_pending(runtime_root, _pending_entry(action)):
        # No journal, no retire: a retire-first replacement without its safety net never starts.
        record["status"] = "journal_unreadable"
        return
    # An exception from here on leaves the journal entry: whether the retire landed is unknown, and
    # the next run's reconcile settles it (slot holds an open row, or the old row comes back).
    retired = ledger.supersede_open_rows([action.old.pick_id], reason=reason, allow_staked_removal=True)
    if action.old.pick_id not in retired:
        _clear_pending(runtime_root, action.old.pick_id)
        record["status"] = "retire_refused"
        return
    try:
        new_row = ledger.append_evaluated(call.request, call.eligibility, now=call.decided_at)
    except Exception:
        _logger.warning("nba reprice: write failed for %s", action.old.event_id, exc_info=True)
        try:
            restored = ledger.restore_unreplaced_picks([restore_row], ())
        except Exception:
            _logger.warning("nba reprice: restore failed for %s", action.old.event_id, exc_info=True)
            restored = []
        if restored:
            _clear_pending(runtime_root, action.old.pick_id)
            record["status"] = "write_failed_restored"
        else:
            record["status"] = "write_failed_not_restored"
        return
    record["new_pick_id"] = new_row.get("pick_id")
    record["status"] = "replaced"
    if not _clear_pending(runtime_root, action.old.pick_id):
        record["journal"] = "unreadable_entry_left"


def _pending_entry(action: Action) -> dict[str, Any]:
    old = action.old
    return {
        "tier": old.tier,
        "event_id": old.event_id,
        "market": old.market,
        "model_id": old.model_id,
        "pick_id": old.pick_id,
        "event_start_utc": iso_utc(old.event_start),
        "created_at_utc": iso_utc(old.created_at),
        "at_utc": iso_utc(utc_now()),
    }


def _written_row_buyable(row: dict[str, str], call: FreshCall) -> bool:
    from .portfolio.auto_executor import BuyCohort, _row_in_cohort

    try:
        cohort = BuyCohort(call.model_id, "nba", call.market, -0.25, 0.25, "paper")
        return _row_in_cohort({**row, "model_id": call.model_id}, cohort)
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------ one pass


def _price_dates(rows: Sequence[OpenRow]) -> list[str]:
    dates: set[str] = set()
    for row in rows:
        local = row.event_start.astimezone(EASTERN)
        dates.add(local.date().isoformat())
        if local.hour < 5:  # ESPN lists a post-midnight tip under the previous date
            dates.add((local.date() - timedelta(days=1)).isoformat())
    return sorted(dates)


def run_reprice(
    paths: Any,
    *,
    settings: RepriceSettings | None = None,
    now_fn: Callable[[], datetime] = utc_now,
    pricer: Callable[[str], list[FreshCall]] | None = None,
    ledger_factory: Callable[[], dict[str, Any]] | None = None,
    lock_fn: Callable[[Path], Any] | None = None,
    unlock_fn: Callable[[Any], None] | None = None,
    authority_fn: Callable[[], str] | None = None,
    deadline: float | None = None,
    progress: RepriceProgress | None = None,
    buyer_lock_fn: Callable[[], Any] | None = None,
    buyer_unlock_fn: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """One pre-tip re-price pass. Never raises; every outcome is a status dict.

    Every run that is not switched off reports ``bad_journal_files`` (and logs a warning while any
    exist), so a corrupt journal that was moved aside is not forgotten after the run that found it.
    """
    result = _run_reprice_guarded(
        paths,
        settings,
        now_fn,
        pricer,
        ledger_factory,
        lock_fn,
        unlock_fn,
        authority_fn,
        deadline,
        progress,
        buyer_lock_fn,
        buyer_unlock_fn,
    )
    if result.get("status") != "off":
        try:
            bad = bad_journal_files(paths.runtime_root)
        except Exception:  # noqa: BLE001 -- a report field must never change the outcome
            bad = []
        result["bad_journal_files"] = len(bad)
        if bad:
            _logger.warning(
                "nba reprice: %d corrupt pending journal(s) moved aside and not yet handled: %s",
                len(bad),
                ", ".join(str(p) for p in bad),
            )
    return result


def _run_reprice_guarded(
    paths, settings, now_fn, pricer, ledger_factory, lock_fn, unlock_fn, authority_fn, deadline, progress,
    buyer_lock_fn, buyer_unlock_fn,
):  # fmt: skip
    try:
        return _run_reprice(
            paths,
            settings,
            now_fn,
            pricer,
            ledger_factory,
            lock_fn,
            unlock_fn,
            authority_fn,
            deadline,
            progress or RepriceProgress(),
            buyer_lock_fn,
            buyer_unlock_fn,
        )
    except Exception as error:
        _logger.warning("nba pretip reprice failed", exc_info=True)
        return {"status": "error", "error": f"{type(error).__name__}: {error}"[:200]}


def _run_reprice(
    paths, settings, now_fn, pricer, ledger_factory, lock_fn, unlock_fn, authority_fn, deadline, progress,
    buyer_lock_fn, buyer_unlock_fn,
):  # fmt: skip
    started = time.monotonic()
    settings = settings or read_settings(paths.runtime_root)
    if settings.mode == MODE_OFF:
        return {"status": "off"}
    if not Path(paths.ledgers_db).is_file():
        return {"status": "skipped_no_ledger_db", "mode": settings.mode}
    acquire = lock_fn or _acquire_daily_lock
    release = unlock_fn or _release_daily_lock
    extra: dict[str, Any] = {}
    if settings.mode == MODE_APPLY:
        authority = (authority_fn or _ledger_authority)()
        if authority != "sqlite":
            return {"status": "refused_ledger_authority", "mode": settings.mode, "authority": authority}
        # A retire-first replacement that died between its retire and its write must be repaired
        # before anything else, even when this run has nothing to price.
        journal = _read_journal(paths.runtime_root)
        if journal is None:
            extra["reconciled_pending"] = [{"pending": None, "status": "journal_unreadable"}]
        elif journal:
            extra["reconciled_pending"] = _reconcile_locked(paths, ledger_factory, acquire, release)
    now = now_fn()
    in_window = [
        row
        for row in read_open_rows(paths.ledgers_db)
        if row.event_start > now + timedelta(seconds=MIN_LEAD_SECONDS)
        and row.event_start <= now + timedelta(minutes=settings.window_minutes)
    ]
    if not in_window:
        return {"status": "nothing_in_window", "mode": settings.mode, **extra}
    if settings.mode == MODE_APPLY:
        # Probe the daily lock before spending tens of seconds on pricing; counted by its own status.
        probe = acquire(Path(paths.daily_lock))
        if probe is None:
            return {
                "status": "skipped_daily_running",
                "phase": "before_pricing",
                "mode": settings.mode,
                **extra,
            }
        release(probe)
    dates = _price_dates(in_window)
    price = pricer or default_pricer(forecast_data_root())
    calls: list[FreshCall] = []
    errors: list[str] = []
    for game_date in dates:
        if (deadline is not None and time.monotonic() >= deadline) or progress.cancel.is_set():
            errors.append(f"{game_date}: skipped_budget")
            continue
        try:
            calls.extend(price(game_date))
        except Exception as error:
            errors.append(f"{game_date}: {type(error).__name__}: {error}"[:200])
            _logger.warning("nba reprice: pricing %s failed", game_date, exc_info=True)
    summary: dict[str, Any] = {
        "mode": settings.mode,
        "window_minutes": settings.window_minutes,
        "rows_in_window": len(in_window),
        "calls_priced": len(calls),
        "pricing_errors": errors,
        **extra,
    }
    if settings.mode == MODE_SHADOW:
        # Re-read after pricing (tens of seconds) so the comparison is against the rows as they stand.
        now = now_fn()
        actions = plan_reprice(
            read_open_rows(paths.ledgers_db), calls, now=now, window_minutes=settings.window_minutes
        )
        summary.update(_count(actions))
        summary["shadow_written"] = write_shadow(paths.runtime_root, actions, now=now, mode=MODE_SHADOW)
        summary["status"] = "shadow"
        summary["elapsed_seconds"] = round(time.monotonic() - started, 1)
        return summary
    if not calls:
        summary["status"] = "no_priced_calls"
        return summary
    if progress.cancel.is_set() or (deadline is not None and time.monotonic() >= deadline - 15):
        summary["status"] = "skipped_budget"
        return summary
    if buyer_lock_fn is None:
        buyer_lock_fn = lambda: _acquire_buyer_lock(paths)
        buyer_unlock_fn = _release_daily_lock
    # The deferral wraps the lock so the disposable XLSX rebuild at its exit runs after the lock is gone.
    with _deferred_exports():
        lock = acquire(Path(paths.daily_lock))
        if lock is None:
            summary["status"] = "skipped_daily_running"
            summary["phase"] = "before_apply"
            return summary
        try:
            ledgers = (ledger_factory or (lambda: _real_ledgers(paths)))()
            rows = read_open_rows(paths.ledgers_db)
            if _read_journal(paths.runtime_root):
                summary["reconciled_pending"] = reconcile_pending(
                    paths.runtime_root, ledgers, rows, now=now_fn()
                )
                rows = read_open_rows(paths.ledgers_db)
            now = now_fn()
            actions = plan_reprice(rows, calls, now=now, window_minutes=settings.window_minutes)
            summary.update(_count(actions))
            write_shadow(paths.runtime_root, actions, now=now, mode=MODE_APPLY)
            progress.applying.set()
            summary["applied"] = apply_actions(
                actions,
                ledgers,
                runtime_root=paths.runtime_root,
                now_fn=now_fn,
                deadline=deadline,
                progress=progress,
                buyer_lock_fn=buyer_lock_fn,
                buyer_unlock_fn=buyer_unlock_fn,
            )
            summary["status"] = "applied"
        finally:
            progress.applying.clear()
            release(lock)
    summary["elapsed_seconds"] = round(time.monotonic() - started, 1)
    return summary


def _reconcile_locked(paths, ledger_factory, acquire, release) -> Any:
    """Reconcile the journal under the daily lock; a busy lock leaves it for the next run."""
    lock = acquire(Path(paths.daily_lock))
    if lock is None:
        return {"status": "skipped_daily_running"}
    try:
        ledgers = (ledger_factory or (lambda: _real_ledgers(paths)))()
        return reconcile_pending(paths.runtime_root, ledgers, read_open_rows(paths.ledgers_db), now=utc_now())
    except Exception as error:
        _logger.warning("nba reprice: journal reconcile failed", exc_info=True)
        return {"status": "error", "error": f"{type(error).__name__}: {error}"[:200]}
    finally:
        release(lock)


@contextmanager
def _deferred_exports() -> Iterator[None]:
    """Defers the disposable XLSX rebuild (and per-model workbooks) to one pass when the block exits."""
    from .ledger import defer_sqlite_xlsx_exports

    with defer_sqlite_xlsx_exports():
        yield


def _count(actions: Sequence[Action]) -> dict[str, Any]:
    kept: dict[str, int] = {}
    counts = {"replace": 0, "retire_duplicate": 0}
    for action in actions:
        if action.kind == "keep":
            kept[action.reason] = kept.get(action.reason, 0) + 1
        else:
            counts[action.kind] += 1
    return {
        "would_replace": counts["replace"],
        "would_retire_duplicates": counts["retire_duplicate"],
        "kept": kept,
    }


def _ledger_authority() -> str:
    from .main_ledgers import ledger_authority

    return ledger_authority()


def _acquire_daily_lock(path: Path) -> Any:
    from .daily_lock import acquire_lock

    return acquire_lock(path)


def _acquire_buyer_lock(paths: Any) -> Any:
    """The live buyer's writer lock, waited for briefly (None when the buyer is busy)."""
    from .auto_buyer_lock import auto_buyer_live_lock_path
    from .daily_lock import acquire_lock

    return acquire_lock(auto_buyer_live_lock_path(paths), wait_seconds=BUYER_LOCK_WAIT_SECONDS)


def _release_daily_lock(handle: Any) -> None:
    from .daily_lock import release_lock

    release_lock(handle)


def forecast_data_root() -> Path:
    """The data root the daily forecast passes to its pricers and ledgers.

    The daily uses ``Path(ledger_path(config)).parent`` (the checkout's ``data/``: game history,
    entity registry, per-sport Main and Flat workbooks, the audit chain). ``RuntimePaths.data_root`` is
    the runtime root, which holds the odds captures and the SQLite store but not that history, and
    ledger classes built on it would export workbooks and audit events to the wrong place. Odds paths
    are rerouted to the runtime root from here by ``rerouted_data_root``, as for the daily.
    """
    from .config import ledger_path, load_config

    return Path(ledger_path(load_config())).parent


def _real_ledgers(paths: Any) -> dict[str, Any]:
    """The NBA Flat and Main ledgers (one sport each, so no pick-id scan across sports), built on the
    same data root as the daily's."""
    from .main_ledgers import flat_ledger, main_ledger

    root = forecast_data_root()
    return {"flat": flat_ledger(root, "nba"), "main": main_ledger(root, "nba")}
