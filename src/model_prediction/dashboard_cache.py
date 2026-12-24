"""SQLite-backed dashboard cache for canonical or projected ledger rows.

Under SQLite ledger authority it consumes RuntimeLedgerStore directly. Under
explicit XLSX authority it retains the legacy mtime-based Excel projection.

Usage:
    cache = DashboardCache("/path/to/data")
    picks = cache.read_picks("flat")  # reads from SQLite, ~50x faster
    cache.refresh()                    # re-parses Excel if mtimes changed
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from collections.abc import Collection
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

from .domain import RETIRED_STATUSES
from .runtime_ledger_store import RuntimeLedgerStore
from .runtime_paths import RuntimePaths

# ── column mapping ──────────────────────────────────────────────────────

# Columns the dashboard actually uses from parsed pick rows
DASHBOARD_COLUMNS = [
    "pick_id",
    "sport",
    "created_at_utc",
    "event_start_utc",
    "event_id",
    "league",
    "away_team",
    "home_team",
    "market_type",
    "selection",
    "line",
    "american_odds",
    "decision_american_odds",
    "decision_decimal_odds",
    "closing_american_odds",
    "closing_decimal_odds",
    "closing_line",
    "market_implied_probability",
    "market_probability_at_decision",
    "market_quote_observed_at_utc",
    "market_quote_timestamp_valid",
    "market_quote_provenance",
    "market_snapshot_hash",
    "market_snapshot_archive_path",
    "model_probability",
    "model_uncertainty",
    "edge",
    "trade_candidate",
    "confidence_score",
    "units",
    "model_version",
    "status",
    "result",
    "away_score",
    "home_score",
    "probability_clv",
    "pnl_units",
    "settled_at_utc",
    "record_type",
    "decision",
    "reason_code",
    "research_score_units",
    "research_pnl_units",
    "sportsbook",
    "decision_no_vig_probability",
    "rationale",
    "risks",
    "unavailable_features",
    "elo_probability",
    "trend_gap",
    "defensive_trend_gap",
    "park_factor",
    "weather_factor",
    "pitcher_era_gap",
    "probable_starter_era_gap",
    "bullpen_weakness_gap",
    "starter_era_gap",
    "market_residual_probability",
]


class DashboardCache:
    """SQLite cache of dashboard rows from the configured ledger authority."""

    def __init__(
        self,
        data_root: str | Path,
        *,
        db_path: Path | None = None,
        authority: str | None = None,
        ledger_store: RuntimeLedgerStore | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        # The cache DB is mutable runtime state: callers that run
        # operationally pass the runtime root's path; the repo-local
        # default survives only for dev/test convenience.
        self.db_path = Path(db_path) if db_path is not None else self.data_root / "dashboard_cache.db"
        self.authority = authority or os.environ.get("MODEL_PREDICTION_LEDGER_AUTHORITY", "xlsx")
        if self.authority not in {"xlsx", "sqlite"}:
            raise ValueError("authority must be 'xlsx' or 'sqlite'")
        self._ledger_store = ledger_store
        self._lock = threading.Lock()

    # ── public API ──────────────────────────────────────────────────────

    def refresh(self, *, force: bool = False, tiers: Collection[str] | None = None) -> dict[str, int]:
        """Re-parse Excel ledgers if mtimes changed. Returns counts per tier.

        Set ``force=True`` to re-parse even if mtimes are unchanged. ``tiers`` limits the work to
        those tiers; the others keep their old state key and are rebuilt when next asked for.
        """
        with self._lock:
            conn = sqlite3.connect(str(self.db_path))
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            try:
                self._init_schema(conn)
                counts: dict[str, int] = {}

                if self.authority == "sqlite":
                    counts.update(self._refresh_from_canonical_store(conn, force=force, tiers=tiers))
                    conn.commit()
                    return counts

                for tier, paths in self._all_tiers().items():
                    if tiers is not None and tier not in tiers:
                        continue
                    mtimes = self._compute_mtime_key(paths)
                    if not force and self._is_fresh(conn, tier, mtimes):
                        continue
                    rows = self._parse_all(paths)
                    self._replace_tier(conn, tier, rows, mtimes)
                    counts[tier] = len(rows)

                conn.commit()
                return counts
            finally:
                conn.close()

    def _refresh_from_canonical_store(
        self,
        conn: sqlite3.Connection,
        *,
        force: bool,
        tiers: Collection[str] | None = None,
    ) -> dict[str, int]:
        store = self._ledger_store
        owned_store = store is None
        if store is None:
            paths = RuntimePaths.resolve(repo_root=self.data_root.parent)
            if not paths.ledgers_db.is_file():
                raise FileNotFoundError(f"canonical ledger database is missing: {paths.ledgers_db}")
            store = RuntimeLedgerStore(paths)
        try:
            event_count = store.event_count()
            counts: dict[str, int] = {}
            column_key = hashlib.sha256("\0".join(DASHBOARD_COLUMNS).encode()).hexdigest()[:12]
            for tier in ("main", "flat", "research", "gated_research"):
                if tiers is not None and tier not in tiers:
                    continue
                state_key = f"sqlite-events:{event_count}:tier:{tier}:columns:{column_key}"
                # Check freshness before materialising: building all four tiers'
                # rows on every no-op refresh cost ~11 s CPU in the profile, and
                # _read_split_picks refreshes once per tier read.
                if not force and self._is_fresh(conn, tier, state_key):
                    continue
                # Retired rows (39,554 of the 56,637 live Flat rows) are dropped in SQL, so they are never
                # fetched or decoded; the status check stays as the guard it was. ``status`` is NOT NULL and
                # ``pick_rows`` takes it from the column, so both filters keep exactly the same rows.
                rows = [
                    self._dashboard_row(row)
                    for row in store.pick_rows(tier=tier, exclude_statuses=RETIRED_STATUSES)
                    if row.get("status") not in RETIRED_STATUSES
                ]
                self._replace_tier(conn, tier, rows, state_key)
                counts[tier] = len(rows)
            return counts
        finally:
            if owned_store:
                store.close()

    def read_picks(self, tier: str) -> list[dict[str, Any]]:
        """Read all picks for a tier from SQLite. Falls back to empty list."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT * FROM picks WHERE tier = ? ORDER BY row_index",
                (tier,),
            ).fetchall()
            return [_row_to_dict(r) for r in rows]
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()

    # ── schema ──────────────────────────────────────────────────────────

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS _meta (
                tier TEXT PRIMARY KEY,
                mtime_key TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                refreshed_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS picks (
                tier TEXT NOT NULL,
                row_index INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (tier, row_index)
            );

            CREATE TABLE IF NOT EXISTS model_picks (
                model_id TEXT NOT NULL,
                row_index INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (model_id, row_index)
            );

            CREATE INDEX IF NOT EXISTS idx_picks_tier ON picks(tier);
            CREATE INDEX IF NOT EXISTS idx_model_picks_id ON model_picks(model_id);
        """)

    # ── file discovery ──────────────────────────────────────────────────

    def _all_tiers(self) -> dict[str, list[Path]]:
        """Return all tier → file-paths mappings."""
        flat_dir = self.data_root / "flat"
        main_dir = self.data_root / "main"
        flat_v9_dir = self.data_root / "flat_v9"
        research_dir = self.data_root / "research"
        gated_dir = self.data_root / "gated_research"
        model_dir = self.data_root / "model_ledgers"
        sports_dir = self.data_root / "sports"

        tiers: dict[str, list[Path]] = {}

        main_paths = sorted(sports_dir.glob("*/main.xlsx")) if sports_dir.exists() else []
        discovered_main_sports = {path.parent.name.lower() for path in main_paths}
        if main_dir.exists():
            for path in sorted(main_dir.glob("*.xlsx")):
                if path.stem.lower() not in discovered_main_sports:
                    main_paths.append(path)
                    discovered_main_sports.add(path.stem.lower())
        if main_paths:
            tiers["main"] = main_paths

        flat_paths = sorted(sports_dir.glob("*/flat.xlsx")) if sports_dir.exists() else []
        discovered_flat_sports = {sp.parent.name.lower() for sp in flat_paths}
        if flat_dir.exists():
            for p in sorted(flat_dir.glob("*.xlsx")):
                if p.stem.lower() not in discovered_flat_sports:
                    flat_paths.append(p)
                    discovered_flat_sports.add(p.stem.lower())
        if flat_paths:
            tiers["flat"] = flat_paths

        if flat_v9_dir.exists():
            tiers["flat_v9"] = sorted(flat_v9_dir.glob("*.xlsx"))

        research_paths = sorted(sports_dir.glob("*/research.xlsx")) if sports_dir.exists() else []
        if not research_paths and research_dir.exists():
            research_paths = sorted(research_dir.glob("*.xlsx"))
        if research_paths:
            tiers["research"] = research_paths

        gated_paths = sorted(sports_dir.glob("*/gated.xlsx")) if sports_dir.exists() else []
        if not gated_paths and gated_dir.exists():
            gated_paths = sorted(gated_dir.glob("*.xlsx"))
        if gated_paths:
            tiers["gated_research"] = gated_paths

        if model_dir.exists():
            for path in sorted(model_dir.glob("*.xlsx")):
                model_id = path.stem
                tiers[f"model:{model_id}"] = [path]

        return tiers

    # ── mtime tracking ─────────────────────────────────────────────────

    @staticmethod
    def _compute_mtime_key(paths: list[Path]) -> str:
        existing = sorted((str(p), p.stat().st_mtime) for p in paths if p.exists())
        return json.dumps(existing, sort_keys=True)

    @staticmethod
    def _is_fresh(conn: sqlite3.Connection, tier: str, mtime_key: str) -> bool:
        row = conn.execute("SELECT mtime_key FROM _meta WHERE tier = ?", (tier,)).fetchone()
        return row is not None and row[0] == mtime_key

    def _replace_tier(
        self,
        conn: sqlite3.Connection,
        tier: str,
        rows: list[dict[str, Any]],
        mtime_key: str,
    ) -> None:
        """Atomically replace all rows for a tier."""
        conn.execute("DELETE FROM picks WHERE tier = ?", (tier,))
        conn.execute("DELETE FROM _meta WHERE tier = ?", (tier,))

        from datetime import UTC, datetime

        now = datetime.now(UTC).isoformat()

        # Generators, not lists: a list held every row's JSON beside every row dict (~26k for Flat)
        # until the insert finished. A row that fails to serialise still raises before the commit.
        if tier.startswith("model:"):
            model_id = tier.split(":", 1)[1]
            conn.execute("DELETE FROM model_picks WHERE model_id = ?", (model_id,))
            conn.executemany(
                "INSERT INTO model_picks(model_id, row_index, payload_json) VALUES(?, ?, ?)",
                ((model_id, i, json.dumps(r)) for i, r in enumerate(rows)),
            )
        else:
            conn.executemany(
                "INSERT INTO picks(tier, row_index, payload_json) VALUES(?, ?, ?)",
                ((tier, i, json.dumps(r)) for i, r in enumerate(rows)),
            )

        conn.execute(
            "INSERT INTO _meta(tier, mtime_key, row_count, refreshed_at) VALUES(?, ?, ?, ?)",
            (tier, mtime_key, len(rows), now),
        )

    # ── Excel parsing ───────────────────────────────────────────────────

    def _parse_all(self, paths: list[Path]) -> list[dict[str, Any]]:
        """Parse all Excel files into rows, keeping only dashboard columns."""
        rows: list[dict[str, Any]] = []
        seen_pick_ids: set[str] = set()
        for path in paths:
            for row in self._parse_one(path):
                pick_id = str(row.get("pick_id") or "")
                if pick_id:
                    if pick_id in seen_pick_ids:
                        continue
                    seen_pick_ids.add(pick_id)
                rows.append(row)
        return rows

    @staticmethod
    def _dashboard_row(row: dict[str, Any]) -> dict[str, Any]:
        return {column: row.get(column, "") for column in DASHBOARD_COLUMNS}

    @staticmethod
    def _parse_one(path: Path) -> list[dict[str, Any]]:
        """Parse a single Excel ledger file."""
        try:
            from openpyxl import load_workbook
        except ImportError:
            return []

        try:
            wb = load_workbook(path, read_only=True, data_only=True)
        # A corrupt/foreign xlsx fails in exactly these ways (bad zip, missing
        # sheet internals, unreadable file) -- anything else is a real bug and
        # should surface instead of being swallowed as "no rows".
        except (OSError, ValueError, KeyError, BadZipFile):
            return []

        try:
            sheet = wb["Picks"] if "Picks" in wb.sheetnames else wb.active
            if sheet is None:
                wb.close()
                return []
            row_iter = sheet.iter_rows(values_only=True)
            try:
                raw_headers = next(row_iter)
            except StopIteration:
                wb.close()
                return []

            headers = [str(h) if h is not None else "" for h in raw_headers]
            rows: list[dict[str, Any]] = []
            for values in row_iter:
                if all(v is None for v in values):
                    continue
                row = {}
                for h, v in zip(headers, values):
                    if h in DASHBOARD_COLUMNS:
                        row[h] = str(v) if v is not None else ""
                rows.append(row)
            return rows
        finally:
            wb.close()


def read_sqlite_authority_picks(
    tier: str,
    *,
    paths: RuntimePaths | None = None,
    status: str | None = None,
    full_read_order: bool = False,
) -> list[dict[str, Any]]:
    """One tier's rows straight from the canonical SQLite ledger, in the cache's row shape.

    For the live buyer, which must never act on an xlsx projection: unlike ``DashboardCache`` this
    ignores MODEL_PREDICTION_LEDGER_AUTHORITY, shares no table another process can rewrite between a
    refresh and a read, and raises on any failure instead of returning [] or falling back. The JSON
    round trip gives exactly the values a cache read returns.

    ``status`` reads one lifecycle state only (the buyer's fresh look at open rows: tens of rows in
    well under a second, against the full read's 15-60 s). Retired rows are filtered in SQL.

    ``full_read_order`` lists rows that share a ``created_at_utc`` the way a full tier read does (by
    sport, then insertion): a ``status`` read walks other indexes and would tie them differently.
    """
    resolved = paths if paths is not None else RuntimePaths.resolve()
    if not resolved.ledgers_db.is_file():
        raise FileNotFoundError(f"canonical ledger database is missing: {resolved.ledgers_db}")
    store = RuntimeLedgerStore(resolved)
    column_times: dict[str, str] = {}
    try:
        rows = store.pick_rows(
            tier=tier, status=status, exclude_statuses=RETIRED_STATUSES, stable_order=full_read_order
        )
        if full_read_order:
            # ``pick_rows`` answers with the decision payload's created_at_utc, which can differ from the
            # column a full read is ordered by.
            column_times = {
                record["pick_id"]: record["created_at_utc"]
                for record in store.records(
                    tier=tier,
                    status=status,
                    exclude_statuses=RETIRED_STATUSES,
                    without_feature_payload=True,
                )
            }
    finally:
        store.close()
    if full_read_order:
        # Stable, so rows equal on both keys keep the insertion order ``stable_order`` gave them. A row
        # that left this status between the two reads raises: the caller then does the full read.
        rows.sort(key=lambda row: (column_times[row["pick_id"]], row["sport"]))
    return [
        json.loads(json.dumps(DashboardCache._dashboard_row(row)))
        for row in rows
        if row.get("status") not in RETIRED_STATUSES
    ]


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite row to a dict, unpacking payload_json."""
    d = dict(row)
    payload = d.pop("payload_json", "{}")
    if isinstance(payload, str):
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return {}
    return d


# ── module-level singleton ──────────────────────────────────────────────

_cache: DashboardCache | None = None
_cache_lock = threading.Lock()


def get_cache(data_root: str | Path | None = None, *, db_path: Path | None = None) -> DashboardCache:
    """Return the module-level DashboardCache singleton."""
    global _cache
    if _cache is None:
        with _cache_lock:
            if _cache is None:
                root = Path(data_root) if data_root else (Path(__file__).resolve().parents[1] / "data")
                _cache = DashboardCache(root, db_path=db_path)
    return _cache
