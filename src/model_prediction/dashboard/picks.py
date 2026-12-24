"""Dashboard picks module (extracted from dashboard_server.py, DD-5).

Part of the dashboard_server.py -> dashboard/ package split. See MASTER.md
DD-5 and dashboard/__init__.py for the re-export shim that keeps the old
`dashboard_server` import path and test-suite symbol references working.
"""

from __future__ import annotations

import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    from openpyxl import load_workbook
except ImportError:  # pragma: no cover
    load_workbook = None  # type: ignore[assignment]


from model_prediction.clv_exclusions import is_pre_fix_ncaab_close
from model_prediction.dashboard.common import (
    _CACHE_LOCK,
    _FLAT_PICKS_CACHE,
    _MAIN_LEDGER_SPORTS,
    _PICKS_CACHE,
    DATA,
    ROOT,
    _get_dashboard_cache,
    _number,
)

# ── SECTION: Picks & Performance ────────────────────────────────────


def _main_ledger_paths() -> list[Path]:
    paths: list[Path] = []
    for sport in _MAIN_LEDGER_SPORTS:
        new_path = DATA / "sports" / sport / "main.xlsx"
        if new_path.exists() or (DATA / "sports" / sport).exists():
            paths.append(new_path)
        else:
            paths.append(DATA / "main" / f"{sport}.xlsx")
    return paths


def _flat_ledger_paths() -> list[Path]:
    paths: list[Path] = []
    seen_sports: set[str] = set()
    for sport in _MAIN_LEDGER_SPORTS:
        new_path = DATA / "sports" / sport / "flat.xlsx"
        if new_path.exists() or (DATA / "sports" / sport).exists():
            paths.append(new_path)
            seen_sports.add(sport.lower())
        else:
            paths.append(DATA / "flat" / f"{sport}.xlsx")
            seen_sports.add(sport.lower())
    flat_dir = DATA / "flat"
    if flat_dir.exists():
        for path in sorted(flat_dir.glob("*.xlsx")):
            if not path.name.startswith(".") and path.stem.lower() not in seen_sports:
                paths.append(path)
                seen_sports.add(path.stem.lower())
    return paths


_COMPACT_MAX_STR = 64  # longer values are free text (rationale, risks) that rarely repeat across rows


def _compact_row(row: dict, pool: dict[str, str]) -> dict:
    """The same row with its keys and short string values shared across rows.

    Every ledger row is decoded from its own JSON text, so each of the ~60 columns of each of
    the ~29,000 rows carried its own key string, and categorical values (league, status, model
    version, team names) were one object per row: 622,630 key objects for the Main tier alone,
    about 220 MB for Main + Flat in the process. Sharing them keeps the values and the key order
    identical (so the JSON the API sends does not change) and the same rows measured ~3x smaller,
    which also shrinks the cache snapshot pickle (pickle memoises shared objects once).

    Keys go through sys.intern (a fixed set of column names). Values do not: 3.12 interns are
    immortal, and a timestamp or id would never be freed. They use ``pool``, which the caller
    drops with the read.
    """
    intern = sys.intern
    return {
        (intern(key) if type(key) is str else key): (
            pool.setdefault(value, value) if type(value) is str and len(value) <= _COMPACT_MAX_STR else value
        )
        for key, value in row.items()
    }


def _read_tier_rows(dc: Any, tier: str) -> list[dict]:
    """``dc.read_picks(tier)`` with the rows compacted as they are decoded.

    DashboardCache.read_picks fetches every row and its JSON text first and decodes them all
    after, so the raw text, the raw dicts and (if compacted afterwards) the compact dicts were all
    alive at once, and the freed raw dicts left the heap fragmented. This reads the same query
    through a cursor, one row at a time, with identical rows and [] on the same SQLite error. A
    cache object whose read_picks is not DashboardCache's own (a test double) is read through its
    own method and compacted afterwards.
    """
    from model_prediction.dashboard_cache import DashboardCache, _row_to_dict

    pool: dict[str, str] = {}
    if getattr(type(dc), "read_picks", None) is not DashboardCache.read_picks or not hasattr(dc, "db_path"):
        rows = dc.read_picks(tier)
        for index, row in enumerate(rows):
            rows[index] = _compact_row(row, pool)
        return rows
    conn = sqlite3.connect(str(dc.db_path))
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute("SELECT * FROM picks WHERE tier = ? ORDER BY row_index", (tier,))
        return [_compact_row(_row_to_dict(row), pool) for row in cursor]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def _read_split_picks(paths: list[Path], cache: dict[str, object]) -> list[dict]:
    """Aggregate rows across one tier's per-sport files (Main or Flat),
    keyed on the combined mtime of every file that actually exists so any
    single sport's file changing invalidates the cache -- same "only
    re-parse on change" principle read_picks() always used, just extended
    to N files instead of one.

    When the SQLite dashboard cache is available, reads from it instead of
    parsing Excel files (~100x faster).  Falls back to Excel parsing if the
    cache hasn't been built yet.
    """
    dc = _get_dashboard_cache()

    # Try SQLite cache first if paths are under the standard repo data root
    canonical_tiers = {"main", "flat", "research", "gated_research"}
    tier = None
    if paths:
        first = paths[0]
        if first.stem in canonical_tiers:
            tier = first.stem
        elif first.stem == "gated":
            tier = "gated_research"
        elif first.parent.name in canonical_tiers:
            tier = first.parent.name
    if dc is not None and paths and str(paths[0]).startswith(str(ROOT / "data")) and tier in canonical_tiers:
        try:
            # Only this tier: any ledger event makes all four stale, and this caller reads one.
            dc.refresh(tiers=(tier,))  # no-op if unchanged
            rows = _read_tier_rows(dc, tier)
            # Under SQLite authority, an empty tier is an authoritative empty
            # result. Falling through would resurrect stale XLSX projection
            # rows precisely when canonical SQLite says the tier has none.
            if rows or getattr(dc, "authority", None) == "sqlite":
                return rows
        except Exception:  # noqa: BLE001, S110 - cache read is best-effort, Excel is the fallback
            pass

    # Fallback to Excel parsing (original path)
    if load_workbook is None:
        return []
    existing = [path for path in paths if path.exists()]
    if not existing:
        return []
    mtime_key = tuple(sorted((str(path), path.stat().st_mtime) for path in existing))
    with _CACHE_LOCK:
        if cache["mtime"] == mtime_key:
            return cache["rows"]  # type: ignore[return-value]
    seen_pick_ids: set[str] = set()
    rows_out: list[dict] = []
    for path in existing:
        for row in _parse_picks(path):
            pick_id = str(row.get("pick_id") or "")
            if pick_id:
                if pick_id in seen_pick_ids:
                    continue
                seen_pick_ids.add(pick_id)
            rows_out.append(row)
    with _CACHE_LOCK:
        cache["mtime"] = mtime_key
        cache["rows"] = rows_out
    return rows_out


def read_picks() -> list[dict]:
    """Parse every sport's Main ledger (data/main/<sport>.xlsx), only
    re-parsing a file whose mtime changed -- parsing is the single most
    expensive repeated operation the dashboard performs."""
    return _read_split_picks(_main_ledger_paths(), _PICKS_CACHE)


def read_flat_picks() -> list[dict]:
    """Parse every sport's Flat ledger (data/flat/<sport>.xlsx), same
    change-detection caching as read_picks()."""
    return _read_split_picks(_flat_ledger_paths(), _FLAT_PICKS_CACHE)


_POLYMARKET_PICKS_CACHE: dict[str, object] = {"mtime": None, "rows": []}
_FLAT_V9_PICKS_CACHE: dict[str, object] = {"mtime": None, "rows": []}


def read_v9_flat_picks() -> list[dict]:
    """Parse dedicated MLB v9 Flat benchmark ledger (data/flat_v9/mlb.xlsx)."""
    path = DATA / "flat_v9" / "mlb.xlsx"
    return _read_split_picks([path], _FLAT_V9_PICKS_CACHE) if path.exists() else []


def read_polymarket_picks() -> list[dict]:
    """Parse Polymarket Edge Ledger (data/polymarket_picks.xlsx)."""
    poly_path = DATA / "polymarket_picks.xlsx"
    if not poly_path.exists():
        poly_path = DATA / "polymarket" / "picks.xlsx"
    return _read_split_picks([poly_path], _POLYMARKET_PICKS_CACHE)


def _find_pick_by_id(pick_id: str) -> dict | None:
    """Search main, flat, v9, research, and polymarket ledgers for a pick by pick_id."""
    for fn in (read_picks, read_flat_picks, read_v9_flat_picks, read_polymarket_picks):
        row = next((item for item in fn() if str(item.get("pick_id")) == pick_id), None)
        if row is not None:
            return row
    return None


def _parse_picks(path: Path) -> list[dict]:
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = wb["Picks"] if "Picks" in wb.sheetnames else wb.active
        if sheet is None:
            return []
        rows = sheet.iter_rows(values_only=True)
        try:
            headers = [str(h) if h is not None else "" for h in next(rows)]
        except StopIteration:
            return []
        keep = [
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
            "american_odds",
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
            "market_residual_probability",
        ]
        index = {name: headers.index(name) for name in keep if name in headers}
        picks = []
        for values in rows:
            if values is None or all(value is None for value in values):
                continue
            row = {name: values[position] for name, position in index.items()}
            if not row.get("pick_id"):
                continue
            picks.append(row)
        return picks
    finally:
        wb.close()


def _research_ledger_paths(*, gated: bool = False) -> list[Path]:
    filename = "gated.xlsx" if gated else "research.xlsx"
    sports_dir = DATA / "sports"
    paths: list[Path] = []
    if sports_dir.exists():
        for sdir in sorted(sports_dir.iterdir()):
            if sdir.is_dir() and (sdir / filename).exists():
                paths.append(sdir / filename)
    if paths:
        return paths
    directory = DATA / ("gated_research" if gated else "research")
    paths = sorted(directory.glob("*.xlsx")) if directory.exists() else []
    if paths:
        return paths
    legacy = DATA / ("gated_research.xlsx" if gated else "research.xlsx")
    return [legacy] if legacy.exists() else []


_RESEARCH_PICKS_CACHE: dict[str, object] = {"mtime": None, "rows": []}
_GATED_RESEARCH_PICKS_CACHE: dict[str, object] = {"mtime": None, "rows": []}


def _parse_research_picks(*, gated: bool = False) -> list[dict]:
    cache = _GATED_RESEARCH_PICKS_CACHE if gated else _RESEARCH_PICKS_CACHE
    return _read_split_picks(_research_ledger_paths(gated=gated), cache)


def _pick_probability(row) -> float | None:
    value = _number(row.get("model_probability"), -1)
    return value if 0 < value < 1 else None


def _pick_pnl(row) -> float:
    """Return recorded unit P&L for a row that actually has a scoring basis."""
    units = _number(row.get("units"))
    if units > 0:
        return _number(row.get("pnl_units"))
    if _number(row.get("research_score_units")) > 0:
        return _number(row.get("research_pnl_units"))
    return 0.0


def _pick_is_scored(row: dict) -> bool:
    return _number(row.get("units")) > 0 or _number(row.get("research_score_units")) > 0


def _performance_game_key(row: dict) -> str:
    """Stable-enough event identity for dashboard-only game coverage metrics."""
    event_id = str(row.get("event_id") or "").strip()
    if event_id:
        return f"{str(row.get('league') or '').casefold()}:{event_id}"
    parts = (
        row.get("league"),
        row.get("event_start_utc"),
        row.get("away_team"),
        row.get("home_team"),
    )
    return "|".join(str(part or "").strip().casefold() for part in parts)


def _contract_observation_identity(row: dict) -> tuple[str, ...]:
    """Identity for one ledger contract, excluding refresh/model metadata.

    The line remains part of the identity: OVER 17.5 and OVER 22.5 are
    correlated tennis exposure, but they are not duplicate records.  The
    separate tennis selection policy controls that exposure.  Model version,
    quote, and timestamps are intentionally excluded because a re-forecast is
    a replacement observation of the same contract, not another wager.
    """
    event = str(row.get("event_id") or "").strip()
    if not event:
        event = "|".join(
            str(row.get(key) or "").strip().casefold()
            for key in ("event_start_utc", "away_team", "home_team")
        )
    line = row.get("line")
    try:
        normalized_line = f"{float(line):g}" if line is not None and line != "" else ""
    except (TypeError, ValueError):
        normalized_line = str(line or "").strip().casefold()
    return (
        str(row.get("ledger_tier") or row.get("tier") or "").strip().casefold(),
        str(row.get("sport") or row.get("league") or "").strip().casefold(),
        event,
        str(row.get("market_type") or "").strip().casefold(),
        str(row.get("selection") or "").strip().casefold(),
        normalized_line,
        str(row.get("period") or row.get("horizon") or "").strip().casefold(),
        str(row.get("sportsbook") or "").strip().casefold(),
        str(row.get("status") or "").strip().casefold(),
    )


def _parse_observation_time(value: object) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _contract_observation_rank(row: dict, index: int) -> tuple[int, datetime, datetime, int]:
    observed = _parse_observation_time(row.get("observed_at_utc") or row.get("created_at_utc"))
    starts = _parse_observation_time(row.get("event_start_utc"))
    created = _parse_observation_time(row.get("created_at_utc"))
    floor = datetime.min.replace(tzinfo=UTC)
    # A verified pregame observation always outranks an unverifiable or late
    # one. This prevents a post-start refresh from becoming the dashboard or
    # performance representative merely because it was created later.
    pregame = int(observed is not None and starts is not None and observed < starts)
    return pregame, observed or floor, created or floor, index


def _dedupe_contract_observations(rows: list[dict]) -> list[dict]:
    """Keep one pregame-safe observation per exact contract and lifecycle."""
    survivors: dict[tuple[str, ...], tuple[tuple[int, datetime, datetime, int], dict]] = {}
    for index, row in enumerate(rows):
        identity = _contract_observation_identity(row)
        rank = _contract_observation_rank(row, index)
        if identity not in survivors or rank > survivors[identity][0]:
            survivors[identity] = (rank, row)
    survivor_ids = {id(item[1]) for item in survivors.values()}
    return [row for row in rows if id(row) in survivor_ids]


def _performance_breakdown(
    rows: list[dict],
    key_fn,
) -> dict[str, dict]:
    """Build the same result/risk/game metrics for any ledger-derived dimension."""
    groups: dict[str, dict] = {}
    game_keys: dict[str, set[str]] = {}
    for row in rows:
        key = str(key_fn(row) or "unknown").strip() or "unknown"
        won = row.get("result") == "win"
        entry = groups.setdefault(
            key,
            {"wins": 0, "calls": 0, "scored_calls": 0, "pnl": 0.0, "risked": 0.0},
        )
        entry["calls"] += 1
        entry["wins"] += won
        if _pick_is_scored(row):
            entry["scored_calls"] += 1
            entry["pnl"] += _pick_pnl(row)
            entry["risked"] += max(
                _number(row.get("units")),
                _number(row.get("research_score_units")),
            )
        game_keys.setdefault(key, set()).add(_performance_game_key(row))
    for key, entry in groups.items():
        entry["losses"] = entry["calls"] - entry["wins"]
        entry["win_rate"] = round(entry["wins"] / entry["calls"], 4) if entry["calls"] else None
        entry["pnl"] = round(entry["pnl"], 4) if entry["scored_calls"] else None
        entry["risked"] = round(entry["risked"], 4) if entry["scored_calls"] else None
        entry["roi"] = (
            round(entry["pnl"] / entry["risked"], 4) if entry["pnl"] is not None and entry["risked"] else None
        )
        entry["games"] = len(game_keys.get(key, set()))
    return dict(
        sorted(
            groups.items(),
            key=lambda item: (-item[1]["calls"], item[0].casefold()),
        )
    )


# The forecast path writes this sportsbook when no executable quote matched and the
# row was priced at the standard 52.38% lay instead. Its pnl pays favourites as coin
# flips (210 settled Main rows, +47u, as of 2026-11-15), so it is not performance.
PLACEHOLDER_PRICED_SPORTSBOOK = "model_opinion_no_executable_quote"


def _is_placeholder_priced(row: dict) -> bool:
    return str(row.get("sportsbook") or "").strip().casefold() == PLACEHOLDER_PRICED_SPORTSBOOK


def performance(picks: list[dict]) -> dict:
    unique_picks = _dedupe_contract_observations(picks)
    all_settled = _dedupe_contract_observations(
        [row for row in picks if row.get("status") == "settled" and row.get("result") in ("win", "loss")]
    )
    # Counted and reported, never scored: the rows stay in the ledger and in
    # total_picks, they just cannot contribute a record or pnl.
    placeholder_rows = [row for row in all_settled if _is_placeholder_priced(row)]
    settled = [row for row in all_settled if not _is_placeholder_priced(row)]
    settled.sort(key=lambda row: str(row.get("settled_at_utc") or ""))
    wins = sum(1 for row in settled if row["result"] == "win")
    cumulative, curve = 0.0, []
    for row in settled:
        if not _pick_is_scored(row):
            continue
        cumulative += _pick_pnl(row)
        curve.append(
            {
                "t": str(row.get("settled_at_utc") or "")[:16],
                "pnl": round(cumulative, 4),
            }
        )
    by_sport = _performance_breakdown(settled, lambda row: row.get("league"))
    by_market = _performance_breakdown(settled, lambda row: row.get("market_type"))
    probability_rows = [row for row in settled if _pick_probability(row) is not None]

    def probability_bucket(row: dict) -> str:
        probability = _pick_probability(row)
        if probability is None:
            return "unknown"
        index = min(19, int(probability * 20))
        lower = index / 20
        upper = (index + 1) / 20
        return f"{lower:.2f}-{upper:.2f}"

    by_bucket = dict(sorted(_performance_breakdown(probability_rows, probability_bucket).items()))
    by_month: dict[str, dict[str, Any]] = {}
    for row in settled:
        won = row["result"] == "win"
        month = str(row.get("settled_at_utc") or "")[:7]
        if month:
            entry = by_month.setdefault(
                month,
                {"pnl": 0.0, "calls": 0, "scored_calls": 0, "wins": 0},
            )
            entry["calls"] += 1
            entry["wins"] += won
            if _pick_is_scored(row):
                entry["scored_calls"] += 1
                entry["pnl"] = round(entry["pnl"] + _pick_pnl(row), 4)
    for entry in by_month.values():
        entry["losses"] = entry["calls"] - entry["wins"]
        entry["win_rate"] = round(entry["wins"] / entry["calls"], 4) if entry["calls"] else None
        if not entry["scored_calls"]:
            entry["pnl"] = None

    sport_market_groups: dict[tuple[str, str], list[dict]] = {}
    for row in settled:
        key = (
            str(row.get("league") or "unknown"),
            str(row.get("market_type") or "unknown"),
        )
        sport_market_groups.setdefault(key, []).append(row)
    by_sport_market = []
    for (sport, market_type), rows in sorted(
        sport_market_groups.items(),
        key=lambda item: (-len(item[1]), item[0][0].casefold(), item[0][1].casefold()),
    ):
        summary = next(iter(_performance_breakdown(rows, lambda _row: "all").values()))
        by_sport_market.append({"sport": sport, "market_type": market_type, **summary})

    market_contexts = []
    for market_type, market_rows in sorted(
        (
            (market_type, [row for row in settled if str(row.get("market_type") or "unknown") == market_type])
            for market_type in by_market
        ),
        key=lambda item: (-len(item[1]), item[0].casefold()),
    ):
        game_ids = {_performance_game_key(row) for row in market_rows}
        lines = [_number(row.get("line"), None) for row in market_rows if row.get("line") not in (None, "")]
        lines = [line for line in lines if line is not None]
        market_contexts.append(
            {
                "market_type": market_type,
                "calls": len(market_rows),
                "games": len(game_ids),
                "sports": sorted(
                    {str(row.get("league") or "unknown") for row in market_rows},
                    key=str.casefold,
                ),
                "selections": _performance_breakdown(
                    market_rows,
                    lambda row: row.get("selection"),
                ),
                "line": {
                    "count": len(lines),
                    "mean": round(sum(lines) / len(lines), 3) if lines else None,
                    "mean_abs": round(sum(abs(line) for line in lines) / len(lines), 3) if lines else None,
                    "min": round(min(lines), 3) if lines else None,
                    "max": round(max(lines), 3) if lines else None,
                },
            }
        )

    sport_contexts = []
    for sport, metrics in by_sport.items():
        sport_rows = [row for row in settled if str(row.get("league") or "unknown") == sport]
        sport_contexts.append(
            {
                "sport": sport,
                **metrics,
                "markets": sorted(
                    {str(row.get("market_type") or "unknown") for row in sport_rows},
                    key=str.casefold,
                ),
            }
        )

    game_market_types: dict[str, set[str]] = {}
    for row in settled:
        game_market_types.setdefault(_performance_game_key(row), set()).add(
            str(row.get("market_type") or "unknown")
        )
    unique_games = len(game_market_types)
    multi_market_games = sum(1 for markets in game_market_types.values() if len(markets) > 1)

    # calibration: 10 buckets predicted vs actual
    calibration = []
    for index in range(10):
        lo, hi = index / 10, (index + 1) / 10
        members = [
            row
            for row in settled
            if (p := _pick_probability(row)) is not None and (lo <= p < hi or (hi == 1.0 and p == 1.0))
        ]
        if members:
            calibration.append(
                {
                    "bucket": f"{lo:.1f}-{hi:.1f}",
                    "mean_p": round(sum((_pick_probability(m) or 0.0) for m in members) / len(members), 4),
                    "hit_rate": round(sum(1 for m in members if m["result"] == "win") / len(members), 4),
                    "count": len(members),
                }
            )
    # streaks
    current = longest_w = longest_l = 0
    run_w = run_l = 0
    for row in settled:
        if row["result"] == "win":
            run_w, run_l = run_w + 1, 0
        else:
            run_l, run_w = run_l + 1, 0
        longest_w, longest_l = max(longest_w, run_w), max(longest_l, run_l)
    current = run_w or -run_l
    clv = [
        _number(row.get("probability_clv"), None)
        for row in settled
        if row.get("probability_clv") not in (None, "") and not is_pre_fix_ncaab_close(row)
    ]
    clv = [value for value in clv if value is not None]
    brier_values = [
        (probability - (1.0 if row["result"] == "win" else 0.0)) ** 2
        for row in settled
        if (probability := _pick_probability(row)) is not None
    ]
    scored = [row for row in settled if _pick_is_scored(row)]
    staked = sum(max(_number(row.get("units")), _number(row.get("research_score_units"))) for row in scored)
    total_pnl = round(sum(_pick_pnl(row) for row in scored), 4) if scored else None
    event_dates = sorted(
        str(row.get("event_start_utc") or "")[:10] for row in settled if row.get("event_start_utc")
    )
    return {
        "total_picks": len(unique_picks),
        "duplicate_observations_excluded": len(picks) - len(unique_picks),
        "placeholder_priced_excluded": {
            "calls": len(placeholder_rows),
            "wins": sum(1 for row in placeholder_rows if row["result"] == "win"),
            "pnl": round(sum(_pick_pnl(row) for row in placeholder_rows if _pick_is_scored(row)), 4),
        },
        "settled": len(settled),
        "open": sum(1 for row in unique_picks if row.get("status") == "open"),
        "wins": wins,
        "losses": len(settled) - wins,
        "scored_calls": len(scored),
        "win_rate": round(wins / len(settled), 4) if settled else None,
        "total_pnl": total_pnl,
        "roi": round(total_pnl / staked, 4) if total_pnl is not None and staked else None,
        "pnl_curve": curve,
        "by_sport": by_sport,
        "by_market": by_market,
        "by_sport_market": by_sport_market,
        "by_confidence": {name: table for name, table in by_bucket.items()},
        "by_month": dict(sorted(by_month.items())),
        "calibration": calibration,
        "streaks": {"longest_win": longest_w, "longest_loss": longest_l, "current": current},
        "mean_clv": round(sum(clv) / len(clv), 6) if clv else None,
        "brier": round(sum(brier_values) / len(brier_values), 6) if brier_values else None,
        "context": {
            "sports": sport_contexts,
            "markets": market_contexts,
            "unique_games": unique_games,
            "multi_market_games": multi_market_games,
            "max_markets_per_game": max(
                (len(markets) for markets in game_market_types.values()),
                default=0,
            ),
            "probability_rows": len(brier_values),
            "clv_rows": len(clv),
            "period_start": event_dates[0] if event_dates else None,
            "period_end": event_dates[-1] if event_dates else None,
        },
    }


def performance_for_sport(
    picks: list[dict],
    sport: str | None = None,
    *,
    archived_ids: set[str] | None = None,
) -> dict:
    """Return one ledger's performance, optionally scoped to an actual ledger sport.

    Filters out archived picks when archived_ids is supplied so performance
    metrics reflect only active visible picks.
    """
    if archived_ids is not None:
        picks = [row for row in picks if str(row.get("pick_id") or "") not in archived_ids]
    available = sorted(
        {
            str(row.get("league") or "").strip()
            for row in picks
            if row.get("status") == "settled"
            and row.get("result") in ("win", "loss")
            and str(row.get("league") or "").strip()
        },
        key=str.casefold,
    )
    requested = str(sport or "").strip()
    selected = next(
        (candidate for candidate in available if candidate.casefold() == requested.casefold()),
        None,
    )
    if selected:
        scoped = [
            row for row in picks if str(row.get("league") or "").strip().casefold() == selected.casefold()
        ]
    else:
        scoped = [] if requested else picks
    payload = performance(scoped)
    payload["available_sports"] = available
    payload["selected_sport"] = selected or (requested or None)
    return payload


def explain_pick(pick_id: str) -> dict:
    """Calculate per-feature contribution breakdown for a given pick."""
    import json

    from model_prediction.dashboard.common import ROOT

    all_picks = read_picks() or read_flat_picks()
    target = next((p for p in all_picks if str(p.get("pick_id")) == str(pick_id)), None)
    if not target:
        return {"status": "not_found", "error": f"pick_id {pick_id} not found"}

    model_version = str(target.get("model_version") or "")
    artifact_path = ROOT / "config" / "models" / f"{model_version}.json"

    if not artifact_path.exists():
        return {
            "status": "ok",
            "pick_id": pick_id,
            "model_version": model_version,
            "model_probability": target.get("model_probability"),
            "edge": target.get("edge"),
            "contributions": [],
            "note": "Artifact coefficients not stored in linear/logistic format",
        }

    try:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        coeffs = artifact.get("coefficients") or artifact.get("weights") or {}
        intercept = float(artifact.get("intercept") or 0.0)

        contributions = []
        for feat_name, coef_val in coeffs.items():
            coef = float(coef_val)
            contributions.append(
                {
                    "feature": feat_name,
                    "coefficient": round(coef, 4),
                }
            )

        return {
            "status": "ok",
            "pick_id": pick_id,
            "model_version": model_version,
            "model_probability": target.get("model_probability"),
            "market_implied_probability": target.get("market_implied_probability"),
            "edge": target.get("edge"),
            "intercept": round(intercept, 4),
            "contributions": contributions,
        }
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as err:
        return {
            "status": "error",
            "pick_id": pick_id,
            "model_version": model_version,
            "error": str(err),
        }
