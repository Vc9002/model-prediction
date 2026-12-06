"""Read-only readers shared by the auto-buyer's slate cash plan, nightly digest and not-bought check.

Nothing here writes, calls the exchange or sends a message. Every file is opened for reading only (SQLite
with ``mode=ro`` and ``query_only``); a runtime root is always passed in, never inferred from the module's
own ``DATA`` binding, so the tools run against any copy of the runtime.

The buyer's own functions are reused rather than re-implemented where they are pure: the cohort parser,
the cohort row test, the tip-order sort key and the modeled taker fee. They are imported lazily so a
report that only reads files does not import the buyer until it needs a cohort decision.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ..domain import iso_utc, parse_utc

EASTERN = ZoneInfo("America/New_York")
STATE_FILE = "auto_buyer_state.json"
LEDGER_DB = ("ledgers", "ledgers.db")
RUNS_DB = "runs.db"
LIVE_LEDGER = "auto_buyer_ledger.jsonl"
CYCLE_HISTORY = ("logs", "auto_buyer_cycle_history.jsonl")
FILL_LOG = ("logs", "auto_buyer_live_fills.jsonl")
SKIP_DIR = ("logs", "auto_buyer_skip_reasons")
# The history ``pass`` of one real live cycle. Rows from other writers that merely mention "live" (the
# not-bought hook appends ``cohort_live_alarms``) are not cycles and must not count as one.
LIVE_CYCLE_PASS = "cohort_live"
NOT_BOUGHT_ALARM = "not_bought_near_tip"
LIVE_WORKER = "auto-buyer-live"
# Either worker can run the live pass (the full worker does while ``live_pass_split`` is off).
LIVE_PASS_WORKERS = ("auto-buyer-live", "auto-buyer")
# The buyer reads a pick for a buy only this close to the tip (state ``max_event_lookahead_hours``).
DEFAULT_LOOKAHEAD_HOURS = 35.0 / 60.0
# Reasons a skip record carries that say nothing about why a game was not bought: the pick was still too
# far out, the game had started (logged for every open row after tip, bought or not), the row is stale
# only because it started, or it is the bought pick showing up again.
NOT_MEANINGFUL_REASONS = frozenset(
    {"rejected_future_slate", "rejected_started", "rejected_stale_open", "rejected_dedup"}
)


# ------------------------------------------------------------------ time


def to_utc(raw: Any) -> datetime | None:
    """A timestamp string as an aware UTC datetime, or None when absent or unreadable."""
    if isinstance(raw, datetime):
        return raw.astimezone(UTC)
    if raw is None or not str(raw).strip():
        return None
    try:
        return parse_utc(str(raw).strip())
    except (TypeError, ValueError, OverflowError):
        return None


def et_date(raw: Any) -> date | None:
    moment = to_utc(raw)
    return None if moment is None else moment.astimezone(EASTERN).date()


def et_clock(raw: Any) -> str:
    """``7:30 PM ET`` for a timestamp, or an empty string."""
    moment = to_utc(raw)
    if moment is None:
        return ""
    local = moment.astimezone(EASTERN)
    return f"{local:%I:%M %p}".lstrip("0") + " ET"


def minutes_between(later: datetime | None, earlier: datetime | None) -> float | None:
    if later is None or earlier is None:
        return None
    return round((later - earlier).total_seconds() / 60.0, 1)


def finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def pct(value: Any) -> str:
    """A probability as a percentage, never American odds."""
    number = finite(value)
    return "n/a" if number is None else f"{number * 100:.1f}%"


def usd(value: Any) -> str:
    number = finite(value)
    return "n/a" if number is None else f"${number:,.2f}"


# ------------------------------------------------------------------ files


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Every JSON object in a JSON-lines file; a missing file, blank line or torn line is skipped."""
    try:
        handle = path.open(encoding="utf-8")
    except OSError:
        return
    with handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                yield record


def load_state(runtime_root: Path | str) -> dict[str, Any]:
    """The saved buyer state, read as a file. Raises when it is missing or is not an object."""
    path = Path(runtime_root) / STATE_FILE
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise TypeError(f"{path} does not hold a JSON object")
    return state


def connect_readonly(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    return connection


# ------------------------------------------------------------------ cohorts


def live_cohort_view(state: dict[str, Any]) -> tuple[list[Any], tuple[str, ...], bool]:
    """(enabled live cohorts, parse errors, whether the live switch is on) by the buyer's own rules."""
    from .auto_buyer_ledger import live_switch_on
    from .auto_executor import _parse_cohorts

    parsed = _parse_cohorts(state)
    return [c for c in parsed.active if c.mode == "live"], tuple(parsed.errors), live_switch_on(state)


def live_cohort_models(state: dict[str, Any], sport: str, market: str) -> tuple[set[str], set[str]]:
    """(every model with a live cohort entry for the sport and market, those whose entry is enabled).

    The first set includes disabled entries: a day's picks can belong to a cohort the operator has since
    retired, and a digest of that day still has to find them."""
    every: set[str] = set()
    enabled: set[str] = set()
    for entry in state.get("cohorts") or []:
        if not isinstance(entry, dict) or entry.get("mode") != "live":
            continue
        if str(entry.get("sport") or "").lower() != sport or entry.get("market") != market:
            continue
        model = str(entry.get("model_id") or "")
        if model:
            every.add(model)
            if entry.get("enabled") is True:
                enabled.add(model)
    return every, enabled


def lookahead_minutes(state: dict[str, Any]) -> float:
    hours = finite(state.get("max_event_lookahead_hours"))
    return (DEFAULT_LOOKAHEAD_HOURS if hours is None else hours) * 60.0


def tip_order_key(row: dict[str, Any]) -> tuple[float, str]:
    """The buyer's own spending order (earlier tip first, then pick id)."""
    from .auto_executor import _auto_buyer_start_order

    return _auto_buyer_start_order(row)


# ------------------------------------------------------------------ flat ledger


def _column(record: sqlite3.Row, name: str) -> Any:
    """A column's value, or None when an older ledger database does not have the column."""
    try:
        return record[name]
    except IndexError:
        return None


def _project_record(record: sqlite3.Row) -> dict[str, Any]:
    """One ledger_records row in the shape the buyer's cohort test reads: the decision payload, with the
    canonical columns filling gaps and always winning for lifecycle fields.

    The fill list and the lifecycle overwrite mirror ``RuntimeLedgerStore.pick_rows`` (runtime_ledger_store.py),
    the projection the buyer reads open rows through; keep them in step, or this tool prices a row the buyer
    reads differently (e.g. ``market_probability_at_decision`` comes from the ``market_probability`` column)."""
    row: dict[str, Any] = {}
    raw = _column(record, "decision_payload_json")
    if isinstance(raw, str) and raw:
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict):
            row = dict(decoded)
    fills = (
        ("pick_id", "pick_id"),
        ("created_at_utc", "created_at_utc"),
        ("event_start_utc", "event_start_utc"),
        ("event_id", "event_id"),
        ("market_type", "market_type"),
        ("selection", "selection"),
        ("line", "line"),
        ("model_version", "model_id"),
        ("model_artifact_hash", "model_artifact_hash"),
        ("market_snapshot_hash", "market_snapshot_hash"),
        ("market_snapshot_archive_path", "market_snapshot_archive_path"),
        ("market_snapshot_record_id", "market_snapshot_record_id"),
        ("feature_schema_version", "feature_schema_version"),
        ("model_probability", "model_probability"),
        ("market_probability_at_decision", "market_probability"),
        ("edge", "edge"),
        ("confidence_score", "confidence"),
        ("units", "units"),
        ("decision", "decision"),
        ("reason_code", "reason_code"),
    )
    for target, source in fills:
        if target not in row or row[target] in (None, ""):
            value = _column(record, source)
            row[target] = "" if value is None else str(value)
    row["model_id"] = _column(record, "model_id") or row.get("model_version") or ""
    for column in ("status", "result", "pnl_units", "settled_at_utc"):
        value = _column(record, column)
        row[column] = "" if value is None else str(value)
    row["ledger_tier"] = record["ledger_tier"]
    row["sport"] = record["sport"]
    return row


# The buyer's own open-row read (``RuntimeLedgerStore.records(status="open")``): literal ``status = 'open'``
# in two arms, because a bound ``status = ?`` cannot use the partial index on open contracts and costs a walk
# of the whole tier (docs/DEBUG.md records 401 s inside the live pass). Keep it literal.
_OPEN_ROWS_SQL = (
    "SELECT * FROM ledger_records WHERE ledger_tier = ? {sport}AND status = 'open' AND event_id IS NOT NULL "
    "UNION ALL "
    "SELECT * FROM ledger_records WHERE ledger_tier = ? {sport}AND status = 'open' AND event_id IS NULL"
)


def read_flat_rows(
    runtime_root: Path | str,
    *,
    tip_from: datetime,
    tip_to: datetime,
    sport: str | None = None,
    markets: Iterable[str] | None = None,
    statuses: Iterable[str] | None = None,
    open_rows_only: bool = False,
) -> list[dict[str, Any]]:
    """Flat-tier ledger rows whose tip falls in [tip_from, tip_to), straight from the canonical SQLite
    ledger, read-only. ``statuses`` None keeps every status (superseded rows included).

    ``open_rows_only`` is the live path (the chores worker runs it every 5 minutes): it reads the open rows
    through the partial index exactly as the buyer does and applies the tip window and ``statuses`` in
    Python. Without it the window is applied in SQL on ``event_start_utc``, which has no index: right for the
    command line and for ``as_of`` replays of old days, never for a recurring job."""
    path = Path(runtime_root).joinpath(*LEDGER_DB)
    if not path.is_file():
        raise FileNotFoundError(f"canonical ledger database is missing: {path}")
    market_set = set(markets) if markets is not None else None
    status_set = set(statuses) if statuses is not None else None
    if open_rows_only:
        sport_clause = "AND sport = ? " if sport else ""
        sql = _OPEN_ROWS_SQL.format(sport=sport_clause)
        params: list[Any] = ["flat", *([sport] if sport else []), "flat", *([sport] if sport else [])]
    else:
        # A coarse ISO bound in SQL (the stored starts mix "...03:00Z" and "...03:00:00Z"); the exact window
        # is applied below on parsed datetimes.
        low = (tip_from - timedelta(days=1)).strftime("%Y-%m-%dT%H")
        high = (tip_to + timedelta(days=1)).strftime("%Y-%m-%dT%H")
        sql = (
            "SELECT * FROM ledger_records WHERE ledger_tier = 'flat' "
            "AND event_start_utc >= ? AND event_start_utc < ?"
        )
        params = [low, high]
        if sport:
            sql += " AND sport = ?"
            params.append(sport)
    connection = connect_readonly(path)
    try:
        records = connection.execute(sql, params).fetchall()
    finally:
        connection.close()
    rows: list[dict[str, Any]] = []
    for record in records:
        if market_set is not None and record["market_type"] not in market_set:
            continue
        if status_set is not None and record["status"] not in status_set:
            continue
        tip = to_utc(record["event_start_utc"])
        if tip is None or not tip_from <= tip < tip_to:
            continue
        rows.append(_project_record(record))
    return rows


def ask_of(row: dict[str, Any]) -> float | None:
    """The executable ask the pick was priced against, when the row kept one (never from American odds)."""
    snapshot = row.get("model_input_snapshot_json")
    if isinstance(snapshot, str) and snapshot:
        try:
            decoded = json.loads(snapshot)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict):
            ask = finite(decoded.get("ask"))
            if ask is not None and 0.0 < ask < 1.0:
                return ask
    for key in ("market_implied_probability", "market_probability_at_decision"):
        value = finite(row.get(key))
        if value is not None and 0.0 < value < 1.0:
            return value
    return None


def market_slug_of(row: dict[str, Any]) -> str:
    snapshot = row.get("model_input_snapshot_json")
    if isinstance(snapshot, str) and snapshot:
        try:
            decoded = json.loads(snapshot)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict) and decoded.get("market_slug"):
            return str(decoded["market_slug"])
    return str(row.get("market_slug") or "")


def game_label(row: dict[str, Any]) -> str:
    """``MEM@POR`` from the canonical team ids, else the team names."""

    def short(id_key: str, name_key: str) -> str:
        canonical = str(row.get(id_key) or "")
        if canonical:
            return canonical.rsplit("-", 1)[-1].upper()
        return str(row.get(name_key) or "?")

    return f"{short('canonical_away_team_id', 'away_team')}@{short('canonical_home_team_id', 'home_team')}"


def line_text(line: Any, market: str = "spread") -> str:
    """A spread keeps its sign (-3.5); a total is the bare number (222.5)."""
    number = finite(line)
    if number is None:
        return ""
    return f"{number:g}" if market == "total" else f"{number:+g}"


# ------------------------------------------------------------------ live ledger


def is_manual_row(row: dict[str, Any]) -> bool:
    """A hand-placed position the buyer imported (``MANUAL-*``): no model edge, never a model result."""
    from .auto_buyer_ledger import is_manual_auto_buyer_record

    return is_manual_auto_buyer_record(row)


def read_live_ledger(runtime_root: Path | str, *, include_manual: bool = False) -> list[dict[str, Any]]:
    """The live book's rows (``auto_buyer_ledger.jsonl``). Hand-placed rows are left out unless
    ``include_manual``: they are no buyer spend and no buyer P&L (the buyer's own totals skip them), but the
    buyer's dedup DOES count them as held, so the held test reads them with ``include_manual=True``."""
    path = Path(runtime_root) / LIVE_LEDGER
    return [row for row in read_jsonl(path) if include_manual or not is_manual_row(row)]


_DEAD_STATUSES = frozenset({"expired", "cancelled", "rejected"})
_DEAD_ORDER_STATES = frozenset({"ORDER_STATE_CANCELED", "ORDER_STATE_EXPIRED", "ORDER_STATE_REJECTED"})


def live_position_exists(row: dict[str, Any]) -> bool:
    """Whether a live-ledger row is a position the buyer still counts as held, as opposed to a dead row.

    Mirrors the dead-row test in ``AutoPolymarketBuyer._build_bought_index`` (auto_executor.py, the
    ``if pending_cost <= 0 and (...): continue`` right after ``shares_cnt`` is read): a row with nothing still
    pending on the exchange is dead when its status is expired/cancelled/rejected, or its order state is
    cancelled/expired/rejected with zero shares, or it was voided with zero shares. ``auto_buyer_ledger``
    writes a zero-fill IOC (and its fallback) as ``status=settled, result=void``, so such a row is a miss,
    not a bought game. The pending-exposure figure is the buyer's own ``_pending_exposure``, imported so it
    cannot drift; an unreadable share count is NaN there (never zero, so never dead). If the buyer's test
    changes, change this one in the same commit: tests/test_buyer_reporting_tools.py replays both on the
    same rows."""
    from .auto_executor import _pending_exposure, _readable_money

    pending_cost, _unreadable = _pending_exposure(row)
    status = str(row.get("status") or "").lower()
    order_state = str(row.get("order_state") or "").upper()
    result = str(row.get("result") or "").lower()
    readable_shares = _readable_money(row.get("shares"))
    shares = math.nan if readable_shares is None else readable_shares
    dead = pending_cost <= 0 and (
        status in _DEAD_STATUSES
        or (order_state in _DEAD_ORDER_STATES and shares == 0)
        or (result == "void" and shares == 0)
    )
    return not dead


def split_live_ledger(ledger: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(rows that hold a position, dead rows) by ``live_position_exists``."""
    held: list[dict[str, Any]] = []
    dead: list[dict[str, Any]] = []
    for row in ledger:
        (held if live_position_exists(row) else dead).append(row)
    return held, dead


def live_key(row: dict[str, Any]) -> tuple[str, str]:
    """(event id, market) of a ledger or pick row: the buyer holds one position per game market. Either part
    can be blank; use ``held_key`` for anything that decides whether a game is held."""
    return str(row.get("event_id") or ""), str(row.get("market_type") or "").lower()


def held_key(row: dict[str, Any]) -> tuple[str, str] | None:
    """``live_key``, or None when the event id or the market is blank. The buyer indexes an event/market
    pair only ``if ev_id and mtype``: a blank event id must never become a key that every other blank-id
    pick would match, so such rows are matched by pick id (and slug) alone."""
    event_id, market = live_key(row)
    return (event_id, market) if event_id and market else None


def _matchup_key(row: dict[str, Any]) -> tuple[str, str, str, str] | None:
    away = str(row.get("away_team") or "").strip().lower()
    home = str(row.get("home_team") or "").strip().lower()
    start = str(row.get("event_start_utc") or "")[:10]
    market = str(row.get("market_type") or "").strip().lower()
    return (away, home, start, market) if away and home and start and market else None


def _slug_event(row: dict[str, Any]) -> str:
    from .auto_buyer_ledger import event_key_from_slug

    slug = str(row.get("market_slug") or "") or market_slug_of(row)
    return event_key_from_slug(slug) if slug else ""


# Where a held position was found, in the order a label prefers.
SOURCE_LEDGER = "ledger"
SOURCE_HAND = "hand"
SOURCE_AUDIT = "audit"
SOURCE_DASHBOARD = "dashboard"


@dataclass
class HeldIndex:
    """What the buyer would treat as already held, read from files only.

    Mirrors the keys ``AutoPolymarketBuyer._build_bought_index`` / ``_is_already_bought`` test for the live
    book: pick id, the game's slug key (``held_events``, any line of the game), (event id, market)
    (``event_markets``) and the (away, home, date, market) matchup. Every source value is where the position
    was seen (``ledger``, ``hand`` for a MANUAL row, ``audit``, ``dashboard``)."""

    pick_ids: dict[str, str] = field(default_factory=dict)
    event_markets: dict[tuple[str, str], str] = field(default_factory=dict)
    slug_events: dict[str, str] = field(default_factory=dict)
    matchups: dict[tuple[str, str, str, str], str] = field(default_factory=dict)
    dead_by_key: dict[tuple[str, str], list[dict[str, Any]]] = field(default_factory=dict)
    model_rows: list[dict[str, Any]] = field(default_factory=list)
    hand_rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, row: dict[str, Any], source: str) -> None:
        pick_id = str(row.get("pick_id") or "")
        if pick_id:
            self.pick_ids.setdefault(pick_id, source)
        key = held_key(row)
        if key is not None:
            self.event_markets.setdefault(key, source)
        slug_event = _slug_event(row)
        if slug_event:
            self.slug_events.setdefault(slug_event, source)
        matchup = _matchup_key(row)
        if matchup is not None:
            self.matchups.setdefault(matchup, source)

    def source_of(self, pick: dict[str, Any]) -> str | None:
        """Where this pick's game market is held, or None."""
        pick_id = str(pick.get("pick_id") or "")
        if pick_id and pick_id in self.pick_ids:
            return self.pick_ids[pick_id]
        key = held_key(pick)
        if key is not None and key in self.event_markets:
            return self.event_markets[key]
        slug_event = _slug_event(pick)
        if slug_event and slug_event in self.slug_events:
            return self.slug_events[slug_event]
        matchup = _matchup_key(pick)
        if matchup is not None and matchup in self.matchups:
            return self.matchups[matchup]
        return None

    def dead_rows_for(self, pick: dict[str, Any]) -> list[dict[str, Any]]:
        key = held_key(pick)
        return self.dead_by_key.get(key, []) if key is not None else []


def _default_repo_root() -> Path:
    # src/model_prediction/portfolio/buyer_reporting.py -> the checkout (where dashboard/orders.json lives).
    return Path(__file__).resolve().parents[3]


def _audit_fill_events(path: Path, now: datetime | None) -> Iterator[dict[str, Any]]:
    """Buy ``order_executed`` audit events that report shares actually filled. An intent, an unknown
    submission or a zero-fill execution is not evidence of a position, so none is returned."""
    try:
        handle = path.open(encoding="utf-8")
    except OSError:
        return
    with handle:
        for line in handle:
            if "order_executed" not in line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            payload = event.get("payload") if isinstance(event, dict) else None
            if not isinstance(payload, dict) or event.get("event_type") != "order_executed":
                continue
            if str(payload.get("action") or "buy").lower() != "buy":
                continue
            filled = finite(payload.get("filled_size_shares"))
            if filled is None or filled <= 0:
                continue
            moment = to_utc(event.get("occurred_at_utc"))
            if now is not None and moment is not None and moment > now:
                continue
            yield {
                "pick_id": str(payload.get("pick_id") or event.get("subject_id") or ""),
                "event_id": payload.get("event_id"),
                "market_type": payload.get("market_type"),
                "market_slug": payload.get("market_slug"),
            }


def build_held_index(
    runtime_root: Path | str,
    ledger: list[dict[str, Any]],
    *,
    now: datetime | None = None,
    repo_root: Path | str | None = None,
) -> HeldIndex:
    """The held index from ``ledger`` (ALL live-ledger rows, MANUAL included, see ``read_live_ledger``),
    the audit log and the dashboard orders file. Read-only.

    Mirrored from the buyer's index: ledger rows that pass ``live_position_exists`` (MANUAL rows included,
    labelled ``hand``), buy ``order_executed`` events of ``audit.jsonl`` / ``audit_log.jsonl`` that report
    filled shares, and filled buy orders of ``dashboard/orders.json``.

    NOT mirrored, on purpose: the exchange's open positions (needs the network), ``polymarket_picks.xlsx``
    (absent from the live runtime), audit intents and unknown submissions and zero-fill executions (the
    buyer treats them as held and will not retry; this check wants an actual position, so a zero-fill
    stays an alarm), the cross-market ``(event, selection)`` key (live cohorts are spread and total, whose
    selections differ), the paper book, and ``partial_contracts`` top-up logic (a partial fill is held)."""
    index = HeldIndex()
    for row in ledger:
        if now is not None and (to_utc(row.get("executed_at_utc")) or now) > now:
            continue
        manual = is_manual_row(row)
        if live_position_exists(row):
            index.add(row, SOURCE_HAND if manual else SOURCE_LEDGER)
            (index.hand_rows if manual else index.model_rows).append(row)
        elif not manual:
            key = held_key(row)
            if key is not None:
                index.dead_by_key.setdefault(key, []).append(row)
    root = Path(runtime_root)
    for name in ("audit.jsonl", "audit_log.jsonl"):
        for event in _audit_fill_events(root / name, now):
            index.add(event, SOURCE_AUDIT)
    orders_path = (
        Path(repo_root if repo_root is not None else _default_repo_root()) / "dashboard" / "orders.json"
    )
    try:
        orders = json.loads(orders_path.read_text(encoding="utf-8")).get("orders") or []
    except (OSError, ValueError, AttributeError):
        orders = []
    for order in orders:
        if (
            isinstance(order, dict)
            and str(order.get("status") or "").lower() == "filled"
            and str(order.get("action") or "buy").lower() == "buy"
        ):
            index.add(order, SOURCE_DASHBOARD)
    return index


# ------------------------------------------------------------------ buyer logs


def read_skip_records(
    runtime_root: Path | str, dates: Iterable[date], *, pick_ids: set[str] | None = None
) -> list[dict[str, Any]]:
    """Cohort skip records from the per-day files named by ET date, newest file last. ``pick_ids`` keeps
    only those picks (and avoids parsing the other lines)."""
    folder = Path(runtime_root).joinpath(*SKIP_DIR)
    records: list[dict[str, Any]] = []
    for day in sorted(set(dates)):
        path = folder / f"{day.isoformat()}.jsonl"
        try:
            handle = path.open(encoding="utf-8")
        except OSError:
            continue
        with handle:
            for line in handle:
                if pick_ids is not None and not any(pid in line for pid in pick_ids):
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict) and (pick_ids is None or record.get("pick_id") in pick_ids):
                    records.append(record)
    records.sort(key=lambda r: str(r.get("cycle_at_utc") or ""))
    return records


def read_cycle_history(
    runtime_root: Path | str, start: datetime, end: datetime, *, live_only: bool = True
) -> list[dict[str, Any]]:
    """Cycle-history rows with ``start <= executed_at_utc <= end``, oldest first."""
    rows: list[dict[str, Any]] = []
    for record in read_jsonl(Path(runtime_root).joinpath(*CYCLE_HISTORY)):
        moment = to_utc(record.get("executed_at_utc"))
        if moment is None or not start <= moment <= end:
            continue
        if live_only and record.get("pass") != LIVE_CYCLE_PASS:
            continue
        rows.append(record)
    rows.sort(key=lambda r: str(r.get("executed_at_utc") or ""))
    return rows


def read_fill_records(runtime_root: Path | str, pick_ids: set[str]) -> list[dict[str, Any]]:
    """Live order attempts (the fill log) for the given picks."""
    return [
        record
        for record in read_jsonl(Path(runtime_root).joinpath(*FILL_LOG))
        if str(record.get("pick_id") or "") in pick_ids
    ]


def read_live_runs(
    runtime_root: Path | str, start: datetime, end: datetime, *, overlapping_from: datetime | None = None
) -> list[dict[str, Any]]:
    """Supervisor runs of the workers that run the live pass started in [start, end], from runs.db, read-only.

    ``overlapping_from`` keeps only runs that were still running at that moment or finished after it."""
    path = Path(runtime_root) / RUNS_DB
    if not path.is_file():
        return []
    connection = connect_readonly(path)
    try:
        records = connection.execute(
            "SELECT run_id, status, started_at_utc, finished_at_utc, exit_code, note FROM runs "
            "WHERE worker IN (?, ?) AND started_at_utc >= ? AND started_at_utc <= ? ORDER BY started_at_utc",
            (*LIVE_PASS_WORKERS, start.isoformat(), end.isoformat()),
        ).fetchall()
    finally:
        connection.close()
    runs = [dict(record) for record in records]
    if overlapping_from is not None:
        runs = [r for r in runs if (to_utc(r.get("finished_at_utc")) or end) >= overlapping_from]
    return runs


# The buyer refuses on the daily spend / per-game cap (``rejected_budget``) or the loss stop
# (``rejected_daily_loss_breaker``) both for real and when a ledger value it cannot read is counted at the
# cap (auto_executor ``_named_detail`` / ``_unreadable_game_detail``, whose detail says "unreadable").
# The second kind is a data fault, not a decision, so it gets its own code.
UNREADABLE_LEDGER_REASONS = {
    "rejected_budget": "budget_unreadable_ledger_row",
    "rejected_daily_loss_breaker": "loss_stop_unreadable_ledger_row",
}


def last_meaningful_skip(records: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    """The newest skip record whose reason says why a pick was not bought (see NOT_MEANINGFUL_REASONS)."""
    chosen: dict[str, Any] | None = None
    for record in records:
        reasons = [str(r) for r in (record.get("reasons") or [record.get("reason")]) if r]
        meaningful = [r for r in reasons if r not in NOT_MEANINGFUL_REASONS]
        if meaningful:
            reason = meaningful[0]
            if (
                reason in UNREADABLE_LEDGER_REASONS
                and "unreadable" in str(record.get("detail") or "").lower()
            ):
                reason = UNREADABLE_LEDGER_REASONS[reason]
            chosen = {**record, "reason": reason}
    return chosen


def stamp(moment: datetime) -> str:
    return iso_utc(moment)
