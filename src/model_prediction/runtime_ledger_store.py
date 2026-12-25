"""Runtime ledger store (consolidation G1-G3).

The SQLite side of the ledger dual-write. Two design rules from the
migration plan:

1. **One canonical mutation object** — business logic builds a
   :class:`LedgerMutation` once (with ``pick_id`` + ``operation_id``
   generated at the mutation boundary, G3) and hands the SAME object to
   the legacy XLSX writer and this store. Backends never generate IDs —
   interrupted retries reconcile by deterministic operation ids.
2. **The audit chain lives in the same database** — every mutation and
   its ``ledger_events`` row commit in ONE transaction (G2): the pick
   mutation and its audit event either both exist or neither does. The
   event chain is hash-linked (``previous_hash``), mirroring the legacy
   audit chain's integrity property but without the cross-file
   atomicity gap.

Tables:
  ledger_records  — canonical, highly-queried fields in real columns;
                    long-tail snapshots as versioned JSON
  ledger_events   — hash-linked audit chain, one row per mutation. A row
                    may hold only its difference from an earlier full
                    row; read payloads through ``event_payload``
  ledger_runs     — dual-write cycle bookkeeping (parity markers)
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
import uuid
import zlib
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any, Self

from .runtime_paths import RuntimePaths

_logger = logging.getLogger(__name__)

# Store a new event as its difference from an earlier full event. Reading works either way, so turning this off
# only makes new events full text again. Keep it off until every checkout that opens the live ledger can read
# differences: older verifiers report a small event as a broken hash.
_STORE_EVENT_DIFFERENCES = False
# What ``payload_json`` holds for a small event. The column is NOT NULL on existing files, and this is not valid JSON,
# so a reader that skips ``event_payload`` fails at once instead of using a wrong payload. The format is named here
# because ``user_version`` cannot name it: older code resets that to 3 on every open.
_DIFFERENCE_MARKER = "DIFFERENCE v1: see payload_base and payload_delta"

# Every ledger_records column except the long-tail ``feature_payload_json`` (37 MB against 95 MB of decision payload
# for the live Flat tier's settled rows). ``pick_rows`` never reads it, yet ``SELECT *`` carried it through SQLite's
# ORDER BY sorter on every full tier read. A pin test compares this tuple with the table, so a new column cannot
# silently drop out of ``records(without_feature_payload=True)``.
_RECORD_COLUMNS_WITHOUT_FEATURES = (
    "pick_id",
    "operation_id",
    "ledger_tier",
    "sport",
    "event_id",
    "canonical_event_id",
    "event_start_utc",
    "market_type",
    "selection",
    "line",
    "model_id",
    "model_artifact_hash",
    "market_snapshot_hash",
    "market_snapshot_archive_path",
    "market_snapshot_record_id",
    "feature_schema_version",
    "model_probability",
    "market_probability",
    "edge",
    "confidence",
    "units",
    "decision",
    "reason_code",
    "status",
    "result",
    "pnl_units",
    "created_at_utc",
    "settled_at_utc",
    "decision_payload_json",
)

# Read failures worth reopening the connection for. SQLite reports host
# commit-limit exhaustion on a memory-mapped page as SQLITE_IOERR ("disk I/O
# error"), not SQLITE_NOMEM: the 2026-11-13 05:30Z daily run died this way in
# records() while Windows logged Resource-Exhaustion (2004) events for the
# same minute (quick-261113-jb1). "database is locked" is a busy_timeout
# overrun under the auto-buyer's concurrent full-table reads. Anything else
# (corruption, schema drift) re-raises on the first attempt.
_TRANSIENT_READ_ERRORS = ("disk i/o error", "database is locked")
# Seconds to wait before each retry; one more attempt than delays. Tests
# monkeypatch this to zeros.
_RETRY_DELAYS = (0.5, 1.5, 3.0)


def live_rowid_clause(excluded: int) -> str:
    """SQL condition that skips rows in ``excluded`` bound statuses before the table row is read.

    Superseded rows are about 80% of the table, and no index a tier or sport read uses holds
    ``status``, so ``status NOT IN`` alone fetches each of them only to drop it. The per-model
    count index does hold ``status``; reading it end to end gives the rowids worth fetching. It
    only filters: the outer query keeps its own index, and with it its row order.
    """
    return (
        "rowid IN (SELECT rowid FROM ledger_records INDEXED BY idx_ledger_records_model_status"
        f" WHERE status NOT IN ({','.join('?' * excluded)}))"
    )


_SCHEMA = """
CREATE TABLE IF NOT EXISTS ledger_records (
    pick_id                 TEXT NOT NULL,
    operation_id            TEXT NOT NULL,
    ledger_tier             TEXT NOT NULL,
    sport                   TEXT NOT NULL,

    event_id                TEXT,
    canonical_event_id      TEXT,
    event_start_utc         TEXT,

    market_type             TEXT,
    selection               TEXT,
    line                    REAL,

    model_id                TEXT,
    model_artifact_hash     TEXT,
    market_snapshot_hash    TEXT,
    market_snapshot_archive_path TEXT,
    market_snapshot_record_id TEXT,
    feature_schema_version  TEXT,

    model_probability       REAL,
    market_probability      REAL,
    edge                    REAL,
    confidence              REAL,
    units                   REAL,

    decision                TEXT,
    reason_code             TEXT,

    status                  TEXT NOT NULL DEFAULT 'open',
    result                  TEXT,
    pnl_units               REAL,

    created_at_utc          TEXT NOT NULL,
    settled_at_utc          TEXT,

    decision_payload_json   TEXT,
    feature_payload_json    TEXT,

    PRIMARY KEY (pick_id, ledger_tier)
);
CREATE INDEX IF NOT EXISTS idx_ledger_records_tier_sport
    ON ledger_records (ledger_tier, sport, created_at_utc);
CREATE INDEX IF NOT EXISTS idx_ledger_records_event
    ON ledger_records (event_id, ledger_tier);
CREATE INDEX IF NOT EXISTS idx_ledger_records_operation
    ON ledger_records (operation_id);
CREATE INDEX IF NOT EXISTS idx_ledger_records_page
    ON ledger_records (created_at_utc DESC, pick_id DESC, ledger_tier DESC);
CREATE UNIQUE INDEX IF NOT EXISTS ux_ledger_active_contract_model
    ON ledger_records (
        ledger_tier,
        sport,
        event_id,
        lower(coalesce(market_type, '')),
        coalesce(abs(line), -1.7976931348623157e308),
        lower(coalesce(json_extract(decision_payload_json, '$.sportsbook'), '')),
        coalesce(model_id, '')
    )
    WHERE status = 'open' AND event_id IS NOT NULL;
-- Serves the health monitor's per-model counts without reading the table. The leading CAST is on purpose:
-- only a query that writes the same expression can seek on it, so research scorers filtering on model_id
-- keep their plans and row order. model_id repeats at the end so the counts never touch the table.
CREATE INDEX IF NOT EXISTS idx_ledger_records_model_status
    ON ledger_records (CAST(model_id AS TEXT), status, model_id);

CREATE TABLE IF NOT EXISTS ledger_events (
    sequence       INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id       TEXT NOT NULL,
    pick_id        TEXT NOT NULL,
    event_type     TEXT NOT NULL,
    event_time_utc TEXT NOT NULL,
    payload_json   TEXT NOT NULL,
    previous_hash  TEXT,
    event_hash     TEXT NOT NULL,
    payload_base   INTEGER, -- sequence of the full event this one differs from; NULL when payload_json is the text
    payload_delta  BLOB     -- the difference; NULL when payload_json is the text
);
CREATE INDEX IF NOT EXISTS idx_ledger_events_pick
    ON ledger_events (pick_id, sequence);

CREATE TABLE IF NOT EXISTS ledger_runs (
    run_id         TEXT PRIMARY KEY,
    started_at_utc TEXT NOT NULL,
    finished_at_utc TEXT,
    tier           TEXT,
    mutations      INTEGER NOT NULL DEFAULT 0,
    status         TEXT NOT NULL DEFAULT 'running'
);
"""

_EVENT_TYPES = ("append", "settle", "void", "update", "archive", "remove", "supersede")
# v2: the primary key became (pick_id, ledger_tier) — main and flat
# legitimately share pick_ids (one decision, two tiers), so a single
# pick_id key wrongly collapsed them (found live on flat/tennis).
_SCHEMA_VERSION = 3
_EVENT_SCHEMA_VERSION = 3


@dataclass(frozen=True)
class LedgerMutation:
    """One canonical ledger mutation — identical for both backends (G3)."""

    pick_id: str
    operation_id: str
    ledger_tier: str
    sport: str
    event_type: str
    created_at_utc: str
    # identity
    event_id: str | None = None
    canonical_event_id: str | None = None
    event_start_utc: str | None = None
    # market
    market_type: str | None = None
    selection: str | None = None
    line: float | None = None
    # model lineage
    model_id: str | None = None
    model_artifact_hash: str | None = None
    market_snapshot_hash: str | None = None
    market_snapshot_archive_path: str | None = None
    market_snapshot_record_id: str | None = None
    feature_schema_version: str | None = None
    # numbers
    model_probability: float | None = None
    market_probability: float | None = None
    edge: float | None = None
    confidence: float | None = None
    units: float | None = None
    # decisions/outcome
    decision: str | None = None
    reason_code: str | None = None
    status: str = "open"
    result: str | None = None
    pnl_units: float | None = None
    settled_at_utc: str | None = None
    # long-tail snapshots (versioned JSON, not 80 columns)
    decision_payload: dict[str, Any] | None = None
    feature_payload: dict[str, Any] | None = None
    note: str | None = field(default=None, kw_only=True)


class RuntimeLedgerDuplicateError(ValueError):
    """A second active row attempted to claim one contract/model identity."""

    def __init__(self, pick_id: str) -> None:
        self.pick_id = pick_id
        super().__init__(f"active contract/model already logged as {pick_id}")


class RuntimeLedgerSchemaError(RuntimeError):
    """The ledger file's tables do not have the shape this code writes."""


class LedgerPayloadError(ValueError):
    """A small event cannot be turned back into its full payload."""


def new_pick_ids() -> tuple[str, str]:
    """Generate (pick_id, operation_id) ONCE at the mutation boundary.

    Both are stable for the lifetime of one logical mutation: retrying an
    interrupted write reuses the same pair, so reconciliation and
    idempotency are by deterministic ids, never by per-backend UUIDs.
    """
    return f"pick-{uuid.uuid4().hex}", f"op-{uuid.uuid4().hex}"


def _hash_event(event_type: str, pick_id: str, payload_json: str, previous_hash: str | None) -> str:
    digest = hashlib.sha256()
    for part in (event_type, pick_id, payload_json, previous_hash or ""):
        digest.update(part.encode())
    return digest.hexdigest()


def _shrink_payload(payload: str, base: str) -> bytes | None:
    """``payload`` as its difference from ``base``, or None when full text should be stored."""
    # The base is zlib's preset dictionary: text the two share is stored as short references into it.
    compressor = zlib.compressobj(level=9, zdict=base.encode())
    delta = compressor.compress(payload.encode()) + compressor.flush()
    # Over a third of the full text saves too little to be worth depending on another event.
    if len(delta) * 3 > len(payload.encode()):
        return None
    if _rebuild_payload(delta, base) != payload:
        _logger.warning("ledger event difference did not rebuild to the same text; storing full text")
        return None
    return delta


def _rebuild_payload(delta: bytes, base: str) -> str:
    """The full payload text from a difference and the full text it was taken from."""
    try:
        # zlib checks both the dictionary and the result, so a damaged base or difference raises here.
        decompressor = zlib.decompressobj(zdict=base.encode())
        text = decompressor.decompress(delta) + decompressor.flush()
        if not decompressor.eof or decompressor.unused_data:
            raise LedgerPayloadError("event difference is cut short or has extra bytes")
        return text.decode()
    except (zlib.error, UnicodeDecodeError, TypeError) as error:
        raise LedgerPayloadError(f"event difference cannot be rebuilt: {error}") from error


def event_payload(conn: sqlite3.Connection, row: sqlite3.Row) -> str:
    """Full payload text of one ``SELECT *`` row of ``ledger_events``, exactly as it was hashed."""
    # Files and backups from before the two columns existed hold only full text.
    if "payload_delta" not in row.keys():  # noqa: SIM118 - ``in row`` searches the values
        return row["payload_json"]
    base_sequence, delta = row["payload_base"], row["payload_delta"]
    is_small = row["payload_json"] == _DIFFERENCE_MARKER
    if not is_small and base_sequence is None and delta is None:
        return row["payload_json"]
    if not is_small or not isinstance(base_sequence, int) or delta is None:
        raise LedgerPayloadError(f"event {row['sequence']} is neither full text nor a complete difference")
    base = conn.execute(
        "SELECT payload_json, payload_delta FROM ledger_events WHERE sequence = ? AND sequence < ?",
        (base_sequence, row["sequence"]),
    ).fetchone()
    # A base is always full text. Following a second difference would let one damaged event spread further.
    if base is None or base[1] is not None or base[0] == _DIFFERENCE_MARKER:
        raise LedgerPayloadError(f"event {row['sequence']} has no full event at {base_sequence}")
    return _rebuild_payload(delta, base[0])


def _event_payload_or_none(conn: sqlite3.Connection, row: sqlite3.Row) -> str | None:
    """For the verifiers: an event that cannot be rebuilt is a broken link to report, not a crash."""
    try:
        return event_payload(conn, row)
    except LedgerPayloadError:
        return None


def _add_missing_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    present = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for column, sql_type in columns.items():
        if column in present:
            continue
        try:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")
        except sqlite3.OperationalError as error:
            # Another process opening the same file added it after the check above.
            if "duplicate column name" not in str(error):
                raise


class RuntimeLedgerStore:
    """SQLite mirror store for the ledger dual-write (phase 1: XLSX stays
    authoritative; this mirror is reconciled by ledger_parity)."""

    def __init__(self, paths: RuntimePaths) -> None:
        self.paths = paths
        paths.ledgers_root.mkdir(parents=True, exist_ok=True)
        # One connection PER THREAD. The forecast fan-out runs sports in
        # ThreadPoolExecutor workers, and sqlite3 forbids using a
        # connection from any thread other than the one that created it —
        # sharing one store connection across workers made every
        # threaded-forecast ledger write fail with
        # "SQLite objects created in a thread can only be used in that
        # same thread" (found live 2026-08-15: WNBA logged 0 rows for a
        # full day after the sqlite-authority cutover). WAL + busy_timeout
        # serialize cross-thread writes.
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        with self._conn as conn:  # bootstrap schema once
            schema_row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'ledger_records'"
            ).fetchone()
            if schema_row is not None and "PRIMARY KEY (pick_id, ledger_tier)" not in (schema_row[0] or ""):
                # This used to drop both tables, from when the XLSX files were the authority and could refill them.
                # SQLite is the authority now, so dropping them would destroy the only full history.
                raise RuntimeLedgerSchemaError(
                    f"{paths.ledgers_db}: ledger_records does not have PRIMARY KEY (pick_id, ledger_tier); "
                    "refusing to open it. Nothing was changed."
                )
            conn.executescript(_SCHEMA)
            _add_missing_columns(
                conn,
                "ledger_records",
                {
                    "market_snapshot_hash": "TEXT",
                    "market_snapshot_archive_path": "TEXT",
                    "market_snapshot_record_id": "TEXT",
                },
            )
            _add_missing_columns(conn, "ledger_events", {"payload_base": "INTEGER", "payload_delta": "BLOB"})
            conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")

    @property
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.paths.ledgers_db, timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA temp_store=MEMORY")
            # No memory-mapped I/O: the daily forecast fans out over 16 worker
            # threads, each with its own connection, so a 256MB map per
            # connection was 4GB of address space against a 1.1GB file on a
            # host that games and rust-analyzer regularly push to the commit
            # limit. mmap reads that cannot be committed fail as SQLITE_IOERR
            # (quick-261113-jb1). Plain read() goes through the page cache and
            # degrades to SQLITE_NOMEM or a retryable error instead.
            conn.execute("PRAGMA mmap_size=0")
            # 32MB page cache per connection (was 64MB): 16 threads x 64MB was
            # another 1GB of the daily process's footprint during the same
            # exhaustion window.
            conn.execute("PRAGMA cache_size=-32000")
            conn.execute("PRAGMA busy_timeout=5000")
            self._local.conn = conn
            self._connections.append(conn)
        return conn

    def _reset_connection(self) -> None:
        """Drop this thread's connection so the next access reopens it.

        A connection that has hit SQLITE_IOERR may hold a poisoned page cache
        or a stale WAL-index view; retrying on the same handle just repeats
        the failure, so the retry path in records() reopens instead.
        """
        conn = getattr(self._local, "conn", None)
        self._local.conn = None
        if conn is None:
            return
        try:
            self._connections.remove(conn)
        except ValueError:
            pass
        try:
            conn.close()
        except sqlite3.Error:
            pass

    def close(self) -> None:
        # Close every thread's connection; sqlite3 forbids closing a
        # connection from another thread, so skip any that error.
        for conn in self._connections:
            try:
                conn.close()
            except sqlite3.ProgrammingError:
                pass
        self._connections.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # ------------------------------------------------------------ mutation

    def apply(self, mutation: LedgerMutation) -> bool:
        """Record one mutation + its audit event in ONE transaction (G2).

        Returns True when the record changed, False when the mutation is
        an exact idempotent retry (same operation_id already applied) —
        reapplying is a safe no-op, never a duplicate event.
        """
        if mutation.event_type not in _EVENT_TYPES:
            raise ValueError(f"event_type must be one of {_EVENT_TYPES}")
        payload = json.dumps(_mutation_payload(mutation), sort_keys=True, separators=(",", ":"))
        with self._conn:
            existing = self._conn.execute(
                "SELECT operation_id FROM ledger_records WHERE pick_id = ? AND ledger_tier = ?",
                (mutation.pick_id, mutation.ledger_tier),
            ).fetchone()
            if existing is not None and existing["operation_id"] == mutation.operation_id:
                return False  # idempotent retry of the exact same mutation

            try:
                self._conn.execute(
                    """INSERT INTO ledger_records (
                    pick_id, operation_id, ledger_tier, sport,
                    event_id, canonical_event_id, event_start_utc,
                    market_type, selection, line,
                    model_id, model_artifact_hash, market_snapshot_hash,
                    market_snapshot_archive_path, market_snapshot_record_id,
                    feature_schema_version,
                    model_probability, market_probability, edge, confidence, units,
                    decision, reason_code, status, result, pnl_units,
                    created_at_utc, settled_at_utc,
                    decision_payload_json, feature_payload_json)
                VALUES (:pick_id, :operation_id, :ledger_tier, :sport,
                    :event_id, :canonical_event_id, :event_start_utc,
                    :market_type, :selection, :line,
                    :model_id, :model_artifact_hash, :market_snapshot_hash,
                    :market_snapshot_archive_path, :market_snapshot_record_id,
                    :feature_schema_version,
                    :model_probability, :market_probability, :edge, :confidence, :units,
                    :decision, :reason_code, :status, :result, :pnl_units,
                    :created_at_utc, :settled_at_utc,
                    :decision_payload, :feature_payload)
                ON CONFLICT (pick_id, ledger_tier) DO UPDATE SET
                    operation_id = excluded.operation_id,
                    ledger_tier = excluded.ledger_tier,
                    sport = excluded.sport,
                    event_id = excluded.event_id,
                    canonical_event_id = excluded.canonical_event_id,
                    event_start_utc = excluded.event_start_utc,
                    market_type = excluded.market_type,
                    selection = excluded.selection,
                    line = excluded.line,
                    model_id = excluded.model_id,
                    model_artifact_hash = excluded.model_artifact_hash,
                    market_snapshot_hash = excluded.market_snapshot_hash,
                    market_snapshot_archive_path = excluded.market_snapshot_archive_path,
                    market_snapshot_record_id = excluded.market_snapshot_record_id,
                    feature_schema_version = excluded.feature_schema_version,
                    model_probability = excluded.model_probability,
                    market_probability = excluded.market_probability,
                    edge = excluded.edge,
                    confidence = excluded.confidence,
                    units = excluded.units,
                    decision = excluded.decision,
                    reason_code = excluded.reason_code,
                    status = excluded.status,
                    result = excluded.result,
                    pnl_units = excluded.pnl_units,
                    settled_at_utc = excluded.settled_at_utc,
                    decision_payload_json = excluded.decision_payload_json,
                    feature_payload_json = excluded.feature_payload_json""",
                    _mutation_row(mutation),
                )
            except sqlite3.IntegrityError as error:
                # The partial unique index is the final cross-process guard.
                # Translate only that identity collision; unrelated schema or
                # constraint failures must retain their original exception.
                if "ux_ledger_active_contract_model" not in str(error):
                    raise
                sportsbook = ""
                if mutation.decision_payload:
                    sportsbook = str(mutation.decision_payload.get("sportsbook") or "").casefold()
                existing_duplicate = self._conn.execute(
                    """SELECT pick_id FROM ledger_records
                       WHERE status = 'open' AND ledger_tier = ? AND sport = ?
                         AND event_id = ? AND lower(coalesce(market_type, '')) = ?
                         AND coalesce(abs(line), -1.7976931348623157e308)
                             = coalesce(abs(?), -1.7976931348623157e308)
                         AND lower(coalesce(json_extract(decision_payload_json, '$.sportsbook'), '')) = ?
                         AND coalesce(model_id, '') = coalesce(?, '')
                       LIMIT 1""",
                    (
                        mutation.ledger_tier,
                        mutation.sport,
                        mutation.event_id,
                        str(mutation.market_type or "").casefold(),
                        mutation.line,
                        sportsbook,
                        mutation.model_id,
                    ),
                ).fetchone()
                if existing_duplicate is None:
                    raise
                raise RuntimeLedgerDuplicateError(existing_duplicate["pick_id"]) from error

            # Hash-linked audit event, SAME transaction as the record.
            previous = self._conn.execute(
                "SELECT event_hash FROM ledger_events ORDER BY sequence DESC LIMIT 1"
            ).fetchone()
            previous_hash = previous["event_hash"] if previous else None
            event_hash = _hash_event(mutation.event_type, mutation.pick_id, payload, previous_hash)
            event = {
                "event_id": f"evt-{uuid.uuid4().hex}",
                "pick_id": mutation.pick_id,
                "event_type": mutation.event_type,
                "event_time_utc": mutation.created_at_utc,
                "payload_json": payload,
                "previous_hash": previous_hash,
                "event_hash": event_hash,
            }
            if _STORE_EVENT_DIFFERENCES:
                event |= self._small_event_columns(mutation, payload)
            self._conn.execute(
                f"INSERT INTO ledger_events ({', '.join(event)}) VALUES ({', '.join('?' * len(event))})",
                tuple(event.values()),
            )
        return True

    def _small_event_columns(self, mutation: LedgerMutation, payload: str) -> dict[str, Any]:
        """Columns that store this event as a difference, or {} to store full text.

        Called inside the write transaction, so the base cannot change before the event is saved. Saving space must
        never cost a ledger write: any failure here means full text.
        """
        try:
            base = self._difference_base(mutation)
            delta = _shrink_payload(payload, base["payload_json"]) if base is not None else None
            if base is None or delta is None:
                return {}
            return {
                "payload_json": _DIFFERENCE_MARKER,
                "payload_base": base["sequence"],
                "payload_delta": delta,
            }
        except Exception:
            # SQLite can end the transaction itself on a disk or memory error. Going on would then save the event
            # without its pick, so that failure has to reach the caller.
            if not self._conn.in_transaction:
                raise
            _logger.warning("could not shrink ledger event; storing full text", exc_info=True)
            return {}

    def _difference_base(self, mutation: LedgerMutation) -> sqlite3.Row | None:
        """The full event most like this one: the pick's first, else the first for its game, market, model and tier.

        This only affects size. Whatever it returns, the event is rebuilt and compared before it is saved.
        """
        conn = self._conn
        first = conn.execute(
            "SELECT MIN(sequence) FROM ledger_events WHERE pick_id = ?", (mutation.pick_id,)
        ).fetchone()[0]
        if first is None and mutation.event_id is not None:
            # CROSS JOIN fixes the order: this game's few picks first, then each one's events, both by index.
            first = conn.execute(
                "SELECT MIN(e.sequence) FROM ledger_records r CROSS JOIN ledger_events e ON e.pick_id = r.pick_id "
                "WHERE r.event_id = ? AND r.ledger_tier = ? AND r.market_type IS ? AND r.model_id IS ?",
                (mutation.event_id, mutation.ledger_tier, mutation.market_type, mutation.model_id),
            ).fetchone()[0]
        sql = (
            "SELECT sequence, payload_json, payload_base, payload_delta FROM ledger_events WHERE sequence = ?"
        )
        base = conn.execute(sql, (first,)).fetchone()
        if base is not None and base["payload_delta"] is not None:
            # That event is small itself, so use the full one it came from.
            base = conn.execute(sql, (base["payload_base"],)).fetchone()
        return base if base is not None and base["payload_delta"] is None else None

    # ------------------------------------------------------------- reading

    def records(
        self,
        *,
        tier: str | None = None,
        sport: str | None = None,
        event_id: str | None = None,
        pick_id: str | None = None,
        created_since: str | None = None,
        created_before: str | None = None,
        status: str | None = None,
        exclude_statuses: Collection[str] | None = None,
        stable_order: bool = False,
        without_feature_payload: bool = False,
    ) -> list[dict[str, Any]]:
        """Canonical rows, oldest first. ``status`` keeps one lifecycle state (the live buyer's
        fresh read of open rows); ``exclude_statuses`` drops states in SQL instead of in Python,
        so retired rows are never decoded. ``status`` is NOT NULL, so NOT IN loses no row.
        ``stable_order`` breaks created_at_utc ties by rowid (insertion order), the order a full
        tier-and-sport read walks idx_ledger_records_tier_sport in; without it a tie is left to
        whichever plan SQLite picks, which the open-rows arms below do not share. The tie-break
        is applied in Python, so it cannot change the SQL plan (and with it the partial index).
        ``without_feature_payload`` leaves ``feature_payload_json`` out of the select list (see
        ``_RECORD_COLUMNS_WITHOUT_FEATURES``); every other column and the row order are unchanged."""
        columns = ", ".join(_RECORD_COLUMNS_WITHOUT_FEATURES) if without_feature_payload else "*"
        if stable_order:
            columns = f"rowid AS _rowid, {columns}"
        clauses: list[str] = []
        params: list[Any] = []
        live_clause = ""
        if tier is not None:
            clauses.append("ledger_tier = ?")
            params.append(tier)
        # A sport in the SQL of the open arms makes the planner walk the whole tier-and-sport slice for the
        # arm without an event id (all 3,000+ rows of flat/ncaab for a handful of open ones), where the
        # tier-only query finds them through idx_ledger_records_event. Open rows are few: filter after.
        sport_after_fetch = sport is not None and status == "open"
        if sport is not None and not sport_after_fetch:
            clauses.append("sport = ?")
            params.append(sport)
        if event_id is not None:
            # Served by idx_ledger_records_event (event_id, ledger_tier).
            clauses.append("event_id = ?")
            params.append(event_id)
        if pick_id is not None:
            # Served by the primary key (pick_id, ledger_tier) when a tier is also given.
            clauses.append("pick_id = ?")
            params.append(pick_id)
        # created_at_utc is ISO text, so ``>=`` / ``<`` against a date or timestamp prefix bounds a day.
        if created_since is not None:
            clauses.append("created_at_utc >= ?")
            params.append(created_since)
        if created_before is not None:
            clauses.append("created_at_utc < ?")
            params.append(created_before)
        if status is not None and status != "open":
            clauses.append("status = ?")
            params.append(status)
        if exclude_statuses:
            excluded = sorted(exclude_statuses)
            clauses.append(f"status NOT IN ({','.join('?' * len(excluded))})")
            params.extend(excluded)
            # Only for whole-slice reads: one scoped to an event, pick, status or start time is already narrow.
            # The unary plus keeps the planner on the index it used before, so tied rows keep their order.
            if event_id is None and pick_id is None and status is None and created_since is None:
                live_clause = f"+{live_rowid_clause(len(excluded))}"
                clauses.append(live_clause)
                params.extend(excluded)
        # An event-scoped read (not of open rows) that wants the stable order is served by
        # idx_ledger_records_event. Given the tier and sport as well, the planner preferred
        # idx_ledger_records_tier_sport (it satisfies ORDER BY) and walked the whole tier-and-sport slice for a
        # handful of rows: 37 ms per append on a 20,000-row slice. The event index answers in rowid order and
        # the (created_at_utc, rowid) order of that full walk is applied in Python below.
        index_hint = (
            " INDEXED BY idx_ledger_records_event"
            if event_id is not None and stable_order and status != "open"
            else ""
        )
        if status == "open":
            # Literal, in two arms: a bound ``status = ?`` cannot use the partial index on open
            # contracts, so a few dozen rows cost a walk of the whole tier (401 s on a busy disk,
            # inside the live buyer's pass). Rows without an event id are outside that index.
            arms = [
                " AND ".join([*clauses, "status = 'open'", f"event_id IS {null_test}"])
                for null_test in ("NOT NULL", "NULL")
            ]
            query = " UNION ALL ".join(f"SELECT {columns} FROM ledger_records WHERE {arm}" for arm in arms)
            params = params * 2
        else:
            query = f"SELECT {columns} FROM ledger_records{index_hint}"
            if clauses:
                query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at_utc"
        attempt = 0
        while True:
            try:
                rows = [dict(r) for r in self._conn.execute(query, params).fetchall()]
                if sport_after_fetch:
                    rows = [row for row in rows if row["sport"] == sport]
                if stable_order:
                    # created_at_utc is NOT NULL text: Python's order is SQLite's BINARY order.
                    rows.sort(key=lambda row: (row["created_at_utc"], row["_rowid"]))
                    for row in rows:
                        del row["_rowid"]
                return rows
            except sqlite3.OperationalError as exc:
                message = str(exc).lower()
                if index_hint and "no such index" in message:
                    # A database that predates the event index: the plain query answers the same rows.
                    index_hint = ""
                    query = query.replace(" INDEXED BY idx_ledger_records_event", "", 1)
                    continue
                if live_clause and "no such index" in message:
                    # The same for the status index. Its parameters are the last ones bound.
                    query = query.replace(f" AND {live_clause}", "", 1)
                    params = params[: -len(excluded)]
                    live_clause = ""
                    continue
                transient = any(marker in message for marker in _TRANSIENT_READ_ERRORS)
                if not transient or attempt >= len(_RETRY_DELAYS):
                    raise
                # Bounded: len(_RETRY_DELAYS) reopen-and-retry cycles, then the
                # caller sees the real error. PickLedger._append_record calls
                # this on every append, so one transient read failure no longer
                # fails a whole sport's forecast and the daily integrity check.
                self._reset_connection()
                time.sleep(_RETRY_DELAYS[attempt])
                attempt += 1

    def pick_rows(
        self,
        *,
        tier: str | None = None,
        sport: str | None = None,
        event_id: str | None = None,
        pick_id: str | None = None,
        created_since: str | None = None,
        created_before: str | None = None,
        status: str | None = None,
        exclude_statuses: Collection[str] | None = None,
        stable_order: bool = False,
        full_read_order: bool = False,
    ) -> list[dict[str, Any]]:
        """Project canonical records back into the rich PickLedger row shape.

        ``decision_payload_json`` contains the complete versioned ledger row
        supplied at each mutation.  The real SQLite columns remain authoritative
        for lifecycle fields, so a stale payload can never resurrect an open or
        unsettled state.  This is the single projection used by PickLedger and
        dashboard consumers after the SQLite authority cutover.

        ``full_read_order`` matches a full tier read for a status-filtered query:
        record timestamp, then sport, then insertion order. Sort the records before
        projecting so a saved decision's own timestamp and identity stay intact.
        """
        records = self.records(
            tier=tier,
            sport=sport,
            event_id=event_id,
            pick_id=pick_id,
            created_since=created_since,
            created_before=created_before,
            status=status,
            exclude_statuses=exclude_statuses,
            stable_order=stable_order or full_read_order,
            # The projection below never reads the feature payload.
            without_feature_payload=True,
        )
        if full_read_order:
            records.sort(key=lambda record: (record["created_at_utc"], record["sport"]))
        projected: list[dict[str, Any]] = []
        for record in records:
            payload: dict[str, Any] = {}
            raw_payload = record.get("decision_payload_json")
            if isinstance(raw_payload, str) and raw_payload:
                try:
                    decoded = json.loads(raw_payload)
                except json.JSONDecodeError:
                    decoded = None
                if isinstance(decoded, dict):
                    payload = decoded

            row = dict(payload)
            # Fill identity/decision fields when an older or manually-created
            # canonical record has only the normalized SQLite columns.
            for target, source in (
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
            ):
                if target not in row or row[target] in (None, ""):
                    value = record.get(source)
                    row[target] = "" if value is None else str(value)

            # Lifecycle state is always overwritten from normalized canonical
            # columns. These are the fields mutations change after decision time.
            for column in ("status", "result", "pnl_units", "settled_at_utc"):
                value = record.get(column)
                if column == "pnl_units" and row.get(column) not in (None, "") and value is not None:
                    try:
                        if float(row[column]) == float(value):
                            continue
                    except (TypeError, ValueError):
                        pass
                row[column] = "" if value is None else str(value)
            row["ledger_tier"] = record["ledger_tier"]
            row["sport"] = record["sport"]
            projected.append(row)
        return projected

    def event_count(self) -> int:
        """Total hash-linked audit events (I2 overlap report)."""
        row = self._conn.execute("SELECT COUNT(*) AS n FROM ledger_events").fetchone()
        return int(row["n"])

    def verify_integrity(self) -> tuple[bool, list[str]]:
        """Replay the hash chain; report the first break (I2 precursor).

        Run it on a copy, or in a quiet period. It reads the log row by row, so one read stays open for the whole
        scan (about 200 seconds on the full ledger), and until it ends SQLite cannot reset the write-ahead file:
        every write made meanwhile makes that file longer.
        """
        problems: list[str] = []
        previous_hash: str | None = None
        # One row at a time: the log is several GB of text.
        for row in self._conn.execute("SELECT * FROM ledger_events ORDER BY sequence"):
            payload = _event_payload_or_none(self._conn, row)
            if (
                payload is None
                or _hash_event(row["event_type"], row["pick_id"], payload, previous_hash) != row["event_hash"]
            ):
                problems.append(f"hash break at sequence {row['sequence']}")
                break
            previous_hash = row["event_hash"]
        return (not problems), problems


_REPLAY_FIELDS_V2 = (
    "operation_id",
    "ledger_tier",
    "sport",
    "event_id",
    "market_type",
    "selection",
    "line",
    "model_id",
    "model_artifact_hash",
    "feature_schema_version",
    "model_probability",
    "market_probability",
    "edge",
    "confidence",
    "units",
    "decision",
    "reason_code",
    "status",
    "result",
    "pnl_units",
    "settled_at_utc",
)
_REPLAY_FIELDS_V3 = (
    *_REPLAY_FIELDS_V2,
    "canonical_event_id",
    "event_start_utc",
    "market_snapshot_hash",
    "market_snapshot_archive_path",
    "market_snapshot_record_id",
)
_PROJECTION_FIELDS = _REPLAY_FIELDS_V3


def _projected_row(payload: dict[str, Any], pick_id: str, created_at_utc: str | None) -> dict[str, Any]:
    """The pick row that an event's payload says should exist."""
    projected = {field: payload.get(field) for field in _PROJECTION_FIELDS}
    if payload.get("event_schema_version", 2) == 2:
        decision_payload = payload.get("decision_payload")
        decision_payload = decision_payload if isinstance(decision_payload, dict) else {}
        projected["canonical_event_id"] = decision_payload.get("canonical_event_id") or None
        projected["event_start_utc"] = decision_payload.get("event_start_utc") or None
        projected["market_snapshot_hash"] = None
        projected["market_snapshot_archive_path"] = None
        projected["market_snapshot_record_id"] = None
    projected["pick_id"] = pick_id
    projected["created_at_utc"] = created_at_utc
    projected["decision_payload"] = payload.get("decision_payload")
    projected["feature_payload"] = payload.get("feature_payload")
    return projected


def verify_runtime_ledger_connection(conn: sqlite3.Connection) -> dict[str, Any]:
    """Verify one caller-owned read-transaction snapshot, holding one row's text at a time."""
    conn.row_factory = sqlite3.Row
    tables = {
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name IN ('ledger_records', 'ledger_events')"
        ).fetchall()
    }
    missing_tables = {"ledger_records", "ledger_events"} - tables
    if missing_tables:
        return {
            "status": "failed",
            "problems": [f"missing_table:{name}" for name in sorted(missing_tables)],
        }
    event_count = conn.execute("SELECT COUNT(*) FROM ledger_events").fetchone()[0]
    record_count = conn.execute("SELECT COUNT(*) FROM ledger_records").fetchone()[0]
    if not event_count:
        return {
            "status": "failed",
            "event_count": 0,
            "record_count": record_count,
            "problems": ["missing_ledger_event_chain"],
        }

    problems: list[str] = []
    previous_hash: str | None = None
    # Per pick and tier: its last event and first creation time. That event is read again below, because keeping every
    # payload here would hold most of the log in memory.
    replay: dict[tuple[str, str], tuple[int, str | None]] = {}
    for row in conn.execute("SELECT * FROM ledger_events ORDER BY sequence"):
        if row["previous_hash"] != previous_hash:
            problems.append(f"previous_hash_break_at_sequence:{row['sequence']}")
            break
        text = _event_payload_or_none(conn, row)
        if (
            text is None
            or _hash_event(row["event_type"], row["pick_id"], text, previous_hash) != row["event_hash"]
        ):
            problems.append(f"event_hash_break_at_sequence:{row['sequence']}")
            break
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            problems.append(f"invalid_event_payload_json_at_sequence:{row['sequence']}")
            break
        if not isinstance(payload, dict):
            problems.append(f"invalid_event_payload_type_at_sequence:{row['sequence']}")
            break
        if payload.get("pick_id") != row["pick_id"]:
            problems.append(f"event_pick_id_mismatch_at_sequence:{row['sequence']}")
            break
        if payload.get("event_type") != row["event_type"]:
            problems.append(f"event_type_mismatch_at_sequence:{row['sequence']}")
            break
        event_schema_version = payload.get("event_schema_version", 2)
        if event_schema_version not in {2, 3}:
            problems.append(f"unsupported_event_schema_at_sequence:{row['sequence']}:{event_schema_version}")
            break
        replay_fields = _REPLAY_FIELDS_V3 if event_schema_version == 3 else _REPLAY_FIELDS_V2
        missing = [field for field in replay_fields if field not in payload]
        if event_schema_version == 3 and "created_at_utc" not in payload:
            missing.append("created_at_utc")
        if missing:
            problems.append(
                f"event_payload_missing_replay_fields_at_sequence:{row['sequence']}:" + ",".join(missing)
            )
            break
        tier = payload.get("ledger_tier")
        if not isinstance(tier, str) or not tier:
            problems.append(f"event_missing_ledger_tier_at_sequence:{row['sequence']}")
            break
        key = (row["pick_id"], tier)
        prior = replay.get(key)
        decision_payload = payload.get("decision_payload")
        decision_payload = decision_payload if isinstance(decision_payload, dict) else {}
        created_at_utc = (
            prior[1]
            if prior is not None
            else payload.get("created_at_utc") or decision_payload.get("created_at_utc")
        )
        replay[key] = (row["sequence"], created_at_utc)
        previous_hash = row["event_hash"]

    if not problems:
        record_keys = {
            (row[0], row[1]) for row in conn.execute("SELECT pick_id, ledger_tier FROM ledger_records")
        }
        if record_keys != set(replay):
            missing_events = sorted(record_keys - set(replay))
            missing_records = sorted(set(replay) - record_keys)
            if missing_events:
                problems.append(f"projection_rows_without_events:{missing_events[0]}")
            if missing_records:
                problems.append(f"events_without_projection_rows:{missing_records[0]}")
        for key in sorted(record_keys & set(replay)):
            record = conn.execute(
                "SELECT * FROM ledger_records WHERE pick_id = ? AND ledger_tier = ?", key
            ).fetchone()
            sequence, created_at_utc = replay[key]
            event = conn.execute("SELECT * FROM ledger_events WHERE sequence = ?", (sequence,)).fetchone()
            expected_row = _projected_row(json.loads(event_payload(conn, event)), key[0], created_at_utc)
            record_fields = set(record.keys())
            for field in ("pick_id", "created_at_utc", *_PROJECTION_FIELDS):
                actual = record[field] if field in record_fields else None
                if actual != expected_row[field]:
                    problems.append(f"projection_mismatch:{key}:{field}")
                    break
            for column, field in (
                ("decision_payload_json", "decision_payload"),
                ("feature_payload_json", "feature_payload"),
            ):
                try:
                    actual = json.loads(record[column]) if record[column] is not None else None
                except json.JSONDecodeError:
                    problems.append(f"projection_invalid_json:{key}:{column}")
                    break
                if actual != expected_row[field]:
                    problems.append(f"projection_mismatch:{key}:{column}")
                    break
            if problems:
                break
    return {
        "status": "verified" if not problems else "failed",
        "event_count": event_count,
        "record_count": record_count,
        "chain_tip": previous_hash,
        "problems": problems,
    }


def _mutation_row(m: LedgerMutation) -> dict[str, Any]:
    return {
        "pick_id": m.pick_id,
        "operation_id": m.operation_id,
        "ledger_tier": m.ledger_tier,
        "sport": m.sport,
        "event_id": m.event_id,
        "canonical_event_id": m.canonical_event_id,
        "event_start_utc": m.event_start_utc,
        "market_type": m.market_type,
        "selection": m.selection,
        "line": m.line,
        "model_id": m.model_id,
        "model_artifact_hash": m.model_artifact_hash,
        "market_snapshot_hash": m.market_snapshot_hash,
        "market_snapshot_archive_path": m.market_snapshot_archive_path,
        "market_snapshot_record_id": m.market_snapshot_record_id,
        "feature_schema_version": m.feature_schema_version,
        "model_probability": m.model_probability,
        "market_probability": m.market_probability,
        "edge": m.edge,
        "confidence": m.confidence,
        "units": m.units,
        "decision": m.decision,
        "reason_code": m.reason_code,
        "status": m.status,
        "result": m.result,
        "pnl_units": m.pnl_units,
        "created_at_utc": m.created_at_utc,
        "settled_at_utc": m.settled_at_utc,
        "decision_payload": (json.dumps(m.decision_payload, sort_keys=True) if m.decision_payload else None),
        "feature_payload": (json.dumps(m.feature_payload, sort_keys=True) if m.feature_payload else None),
    }


def _mutation_payload(m: LedgerMutation) -> dict[str, Any]:
    """The event payload: every field the audit chain hashes."""
    return {
        "event_schema_version": _EVENT_SCHEMA_VERSION,
        "pick_id": m.pick_id,
        "operation_id": m.operation_id,
        "ledger_tier": m.ledger_tier,
        "sport": m.sport,
        "event_type": m.event_type,
        "created_at_utc": m.created_at_utc,
        "event_id": m.event_id,
        "canonical_event_id": m.canonical_event_id,
        "event_start_utc": m.event_start_utc,
        "market_type": m.market_type,
        "selection": m.selection,
        "line": m.line,
        "model_id": m.model_id,
        "model_artifact_hash": m.model_artifact_hash,
        "market_snapshot_hash": m.market_snapshot_hash,
        "market_snapshot_archive_path": m.market_snapshot_archive_path,
        "market_snapshot_record_id": m.market_snapshot_record_id,
        "feature_schema_version": m.feature_schema_version,
        "model_probability": m.model_probability,
        "market_probability": m.market_probability,
        "edge": m.edge,
        "confidence": m.confidence,
        "units": m.units,
        "decision": m.decision,
        "reason_code": m.reason_code,
        "status": m.status,
        "result": m.result,
        "pnl_units": m.pnl_units,
        "settled_at_utc": m.settled_at_utc,
        "note": m.note,
        "decision_payload": m.decision_payload,
        "feature_payload": m.feature_payload,
    }
