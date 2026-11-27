"""Outcome-free ledger and held-data inventory for the NBA lab (quick-261127-3kr T1). RESEARCH ONLY.

Replaces the brief's first-sighting ROI on 2026-27 ledger rows, which the operator hard rule of
2026-11-27 forbids. No result, pnl, score, closing or legacy-odds field is ever selected; the one
SQL statement below is a module constant that a test checks against ``BANNED_LEDGER_FIELDS``.
Every SQLite open is ``mode=ro``; snapshot files are opened read-only as stored in the ledger row.

    python inventory.py [--runtime-root PATH]     # writes outputs/nba/lab_261127/inventory.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_common as lc

from model_prediction.domain import EASTERN

REPO = lc.REPO
OUT = REPO / "outputs" / "nba" / "lab_261127"
V10 = REPO / "data" / "research" / "nba_v10"

MODELS = (
    "nba-spread-margin-v9",
    "nba-total-margin-v9",
    "nba-total-margin-v9.2",
    "nba-elo-trend-lr-v5",
    "nba-anchor-v10",
)
# Selected columns; team names are read only to orient the snapshot ask (never an outcome).
INVENTORY_SQL = (
    "SELECT pick_id, model_id, market_type, selection, line, edge, market_probability, model_probability, "
    "status, created_at_utc, event_id, event_start_utc, "
    "json_extract(decision_payload_json, '$.market_quote_provenance'), "
    "json_extract(decision_payload_json, '$.market_quote_source'), "
    "json_extract(decision_payload_json, '$.market_quote_observed_at_utc'), "
    "json_extract(decision_payload_json, '$.market_quote_timestamp_valid'), "
    "json_extract(decision_payload_json, '$.market_quote_reconstructed'), "
    "json_extract(decision_payload_json, '$.market_snapshot_archive_path'), "
    "json_extract(decision_payload_json, '$.market_snapshot_record_id'), "
    "json_extract(decision_payload_json, '$.home_team'), "
    "json_extract(decision_payload_json, '$.away_team') "
    "FROM ledger_records WHERE ledger_tier = 'flat' AND sport = 'nba'"
)
COLUMNS = (
    "pick_id",
    "model_id",
    "market_type",
    "selection",
    "line",
    "edge",
    "market_probability",
    "model_probability",
    "status",
    "created_at_utc",
    "event_id",
    "event_start_utc",
    "provenance",
    "quote_source",
    "quote_observed_at_utc",
    "quote_timestamp_valid",
    "quote_reconstructed",
    "snapshot_path",
    "snapshot_record_id",
    "home_team",
    "away_team",
)
EXECUTABLE = "decision_time_executable_quote"
BBO = "archived_two_sided_bbo"
BUCKETS = (
    ("below 0%", None, 0.0),
    ("0-5%", 0.0, 0.05),
    ("5-8%", 0.05, 0.08),
    ("8-12%", 0.08, 0.12),
    ("12%+", 0.12, None),
)


def bucket(edge: Any) -> str | None:
    if edge is None:
        return None
    value = float(edge)
    for label, low, high in BUCKETS:
        if (low is None or value >= low) and (high is None or value < high):
            return label
    return None


def is_qualifying(row: Mapping[str, Any]) -> bool:
    """The NBA executable-quote evidence class (auto_executor treats it like NCAAB archived BBO)."""
    if row.get("provenance") == BBO:
        return True
    return (
        row.get("provenance") == EXECUTABLE
        and row.get("quote_source") == "polymarket_us"
        and _flag(row.get("quote_timestamp_valid")) is True
        and _flag(row.get("quote_reconstructed")) is False
    )


def _flag(value: Any) -> bool | None:
    """The payload stores these flags as JSON booleans, ints or the strings 'True' / 'False'."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return {"true": True, "1": True, "false": False, "0": False}.get(text)


def load_ledger(ledgers_db: Path) -> list[dict[str, Any]]:
    conn = lc.connect_ro(ledgers_db)
    try:
        fetched = conn.execute(INVENTORY_SQL).fetchall()
    finally:
        conn.close()
    return [dict(zip(COLUMNS, rec, strict=True)) for rec in fetched]


def _order(row: Mapping[str, Any]) -> tuple[str, str]:
    return (str(row.get("created_at_utc") or ""), str(row.get("pick_id")))


def first_sightings(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Per (event, market, selection): earliest qualifying row, last row, counts."""
    keys: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("event_id"):
            keys[(str(r["event_id"]), str(r["market_type"]).lower(), str(r["selection"]).lower())].append(r)
    out = {}
    for key, key_rows in keys.items():
        ordered = sorted(key_rows, key=_order)
        qualifying = [r for r in ordered if is_qualifying(r)]
        out[key] = {"first": qualifying[0] if qualifying else None, "last": ordered[-1], "n": len(ordered)}
    return out


def side_flips(rows: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """(event, market) groups whose first and last row pick different selections; and group count."""
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("event_id"):
            groups[(str(r["event_id"]), str(r["market_type"]).lower())].append(r)
    flips = 0
    for g in groups.values():
        ordered = sorted(g, key=_order)
        flips += str(ordered[0]["selection"]).lower() != str(ordered[-1]["selection"]).lower()
    return flips, len(groups)


def snapshot_hash(row: Mapping[str, Any]) -> str:
    payload = {k: v for k, v in row.items() if not str(k).startswith("_")}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class SnapshotIndex:
    """Hash-indexes each archived snapshot file once (read-only)."""

    def __init__(self) -> None:
        self._files: dict[str, dict[str, dict[str, Any]] | None] = {}

    def lookup(self, path: str, record_id: str) -> tuple[dict[str, Any] | None, str]:
        if path not in self._files:
            p = Path(path)
            if not p.is_file():
                self._files[path] = None
            else:
                index: dict[str, dict[str, Any]] = {}
                with p.open(encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            rec = json.loads(line)
                            index[snapshot_hash(rec)] = rec
                self._files[path] = index
        index = self._files[path]
        if index is None:
            return None, "missing_file"
        rec = index.get(record_id)
        return (rec, "ok") if rec is not None else (None, "hash_not_found")


def recovered_ask(row: Mapping[str, Any], snap: Mapping[str, Any]) -> tuple[float | None, str]:
    """The chosen side's ask by the snapshot's long/short orientation (``_build_snapshot``)."""
    selection = str(row.get("selection") or "").lower()
    long_side, short_side = snap.get("long") or {}, snap.get("short") or {}
    market = str(row.get("market_type") or "").lower()
    if market == "total":
        long_desc = str(long_side.get("description") or "").strip().lower()
        if long_desc not in ("over", "under") or selection not in ("over", "under"):
            return None, "orientation_unresolved"
        side = long_side if long_desc == selection else short_side
    else:
        team = {"home": row.get("home_team"), "away": row.get("away_team")}.get(selection)
        anchor = snap.get("team")
        if not team or not anchor or anchor not in (row.get("home_team"), row.get("away_team")):
            return None, "orientation_unresolved"
        side = long_side if team == anchor else short_side
    ask = side.get("ask")
    return (float(ask), "ok") if ask is not None else (None, "no_ask")


def _quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


def model_inventory(rows: Sequence[Mapping[str, Any]], snaps: SnapshotIndex) -> dict[str, Any]:
    fs = first_sightings(rows)
    provenance = Counter(str(r.get("provenance") or "") for r in rows)
    qualifying_keys = [v for v in fs.values() if v["first"] is not None]
    buckets = Counter(bucket(v["first"]["edge"]) or "no edge" for v in qualifying_keys)
    changes = sum(bucket(v["first"]["edge"]) != bucket(v["last"]["edge"]) for v in qualifying_keys)
    flips, groups = side_flips(rows)
    gaps: list[float] = []
    causes: Counter[str] = Counter()
    for r in rows:
        if not r.get("snapshot_path") or not r.get("snapshot_record_id"):
            causes["no_path_or_id"] += 1
            continue
        snap, why = snaps.lookup(str(r["snapshot_path"]), str(r["snapshot_record_id"]))
        if snap is None:
            causes[why] += 1
            continue
        ask, why = recovered_ask(r, snap)
        if ask is None or r.get("market_probability") is None:
            causes[why if ask is None else "no_stored_price"] += 1
            continue
        causes["recovered"] += 1
        gaps.append(100.0 * (float(r["market_probability"]) - ask))
    abs_gaps = [abs(g) for g in gaps]
    created = sorted(str(r["created_at_utc"]) for r in rows if r.get("created_at_utc"))
    return {
        "raw_rows": len(rows),
        "distinct_keys": len(fs),
        "first_row_utc": created[0] if created else None,
        "qualifying_first_sighting_keys": len(qualifying_keys),
        "keys_without_qualifying_row": len(fs) - len(qualifying_keys),
        "provenance_rows": {
            "decision_time_executable_quote": provenance.get(EXECUTABLE, 0),
            "archived_two_sided_bbo": provenance.get(BBO, 0),
            "blank": provenance.get("", 0),
            "other": {k: v for k, v in provenance.items() if k not in ("", EXECUTABLE, BBO)},
        },
        "reprice_inflation_rows_per_key": round(len(rows) / len(fs), 2) if fs else None,
        "side_flips_first_vs_last": {"flipped_event_markets": flips, "event_markets": groups},
        "first_sighting_edge_buckets": {label: buckets.get(label, 0) for label, _, _ in BUCKETS}
        | ({"no edge": buckets["no edge"]} if buckets.get("no edge") else {}),
        "first_to_last_bucket_changes": changes,
        "stored_vs_recovered_ask_cents": {
            "n_recovered": len(gaps),
            "median_signed": statistics.median(gaps) if gaps else None,
            "median_abs": statistics.median(abs_gaps) if abs_gaps else None,
            "p95_abs": _quantile(abs_gaps, 0.95),
            "max_abs": max(abs_gaps) if abs_gaps else None,
            "share_unrecoverable": round(1 - len(gaps) / len(rows), 4) if rows else None,
            "causes": dict(causes),
        },
    }


def ledger_inventory(ledgers_db: Path) -> dict[str, Any]:
    rows = load_ledger(ledgers_db)
    snaps = SnapshotIndex()
    per_model = {}
    for model in MODELS:
        mrows = [r for r in rows if r["model_id"] == model]
        markets = sorted({str(r["market_type"]) for r in mrows})
        per_model[model] = {
            m: model_inventory([r for r in mrows if r["market_type"] == m], snaps) for m in markets
        }
    # Status is used for this one count table only; no price or edge statistic is conditioned on it.
    status = {
        m: dict(Counter(r["status"] for r in rows if r["model_id"] == m))
        for m in sorted({r["model_id"] for r in rows})
    }
    blank = Counter(r["model_id"] for r in rows if not r.get("provenance"))
    return {
        "ledger": str(ledgers_db),
        "tier": "flat",
        "rows_all_nba_models": len(rows),
        "per_model": per_model,
        "status_counts_by_model": status,
        "blank_provenance_rows_by_model": dict(blank),
        "all_models_rows": dict(Counter(r["model_id"] for r in rows)),
    }


# ------------------------------------------------------------------ held data


def _count_lines(path: Path) -> int:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def held_data(root: Path) -> dict[str, Any]:
    """Counts and coverage only; no score, result or settlement field is read into any statistic."""
    out: dict[str, Any] = {}
    sb = list(_iter_jsonl(V10 / "games" / "scoreboard_index.jsonl"))
    season_of = {str(r["event_id"]): int(r["season_year"]) for r in sb}
    out["scoreboard_index"] = {
        "rows": len(sb),
        "seasons": [min(season_of.values()), max(season_of.values())],
        "regular_season_by_season": dict(
            sorted(Counter(r["season_year"] for r in sb if r["season_type"] == "regular-season").items())
        ),
    }
    arch = V10 / "closing_lines" / "nba_closing_lines_2007_2026.jsonl"
    archive_rows = list(_iter_jsonl(arch))
    out["closing_archive"] = {
        "rows": len(archive_rows),
        "with_ml_devig": sum(r.get("ml_devig_prob_home") is not None for r in archive_rows),
        "ml_devig_by_season": dict(
            sorted(
                Counter(r["season"] for r in archive_rows if r.get("ml_devig_prob_home") is not None).items()
            )
        ),
        "open_close_2025_26_rows": _count_lines(V10 / "closing_lines" / "nba_open_close_2025_26.jsonl"),
    }
    espn = list(_iter_jsonl(V10 / "espn_odds" / "espn_lines.jsonl"))
    by_season: dict[int, Counter[str]] = defaultdict(Counter)
    for r in espn:
        c = by_season[int(r.get("season_year") or 0)]
        sel = r.get("selected") or {}
        c["events"] += 1
        c["close_spread"] += sel.get("close_home_spread") is not None
        c["close_ml_devig"] += sel.get("close_ml_devig_home") is not None
        c["open_books"] += sel.get("open_home_spread_books") is not None
        c["tr_spread_movement"] += bool(r.get("tr_spread_movement"))
        c["tr_total_movement"] += bool(r.get("tr_total_movement"))
    out["espn_lines"] = {
        "rows": len(espn),
        "by_season": {str(k): dict(v) for k, v in sorted(by_season.items())},
    }
    out["research_boxscores"] = {
        "boxscore_files": sum(1 for _ in (V10 / "games" / "espn_boxscores").glob("*.json")),
        "plays_files": sum(1 for _ in (V10 / "games" / "espn_plays").glob("*.json.gz")),
        "team_box_rows": _count_lines(V10 / "games" / "team_box.jsonl"),
        "player_box_rows": _count_lines(V10 / "games" / "player_box.jsonl"),
    }
    live = sorted((REPO / "data" / "availability" / "nba" / "espn_boxscores").glob("*.json"))
    out["live_summary_captures"] = {
        "files": len(live),
        "by_season": dict(sorted(Counter(season_of.get(p.stem, 0) for p in live).items())),
    }
    inj = sorted((V10 / "injury_reports" / "rows").glob("*.jsonl*"))
    out["injury_report_rows"] = {
        "monthly_files": len(inj),
        "first": inj[0].name if inj else None,
        "last": inj[-1].name if inj else None,
    }
    out["player_files"] = {
        "injury_index_rows": _count_lines(V10 / "player" / "injury_index.jsonl"),
        "features_rows": _count_lines(V10 / "player" / "features.jsonl"),
    }
    harness = sorted((V10 / "harness").glob("*.jsonl"))
    v9 = list(_iter_jsonl(V10 / "harness" / "v9.jsonl"))
    out["harness_cache"] = {
        "files": len(harness),
        "v9_rows": len(v9),
        "v9_dates": [v9[0]["date"], v9[-1]["date"]] if v9 else None,
        "first_history_n": v9[0].get("history_n") if v9 else None,
    }
    pm = V10 / "polymarket_intl"
    out["polymarket_intl"] = {
        "event_files": sum(1 for p in (pm / "events").rglob("*") if p.is_file()),
        "history_files": sum(1 for p in (pm / "history").rglob("*") if p.is_file()),
    }
    out["production_games"] = {"rows": _count_lines(REPO / "data" / "processed" / "nba" / "games.jsonl")}
    # Current season (runtime root, read-only): counts and coverage only.
    snap_dates = sorted(p.parent.name for p in (root / "odds" / "nba").glob("*/polymarket_snapshots.jsonl"))
    snap_rows = events = 0
    contracts: set[str] = set()
    event_ids: set[str] = set()
    pre_start: Counter[str] = Counter()
    for day in snap_dates:
        for rec in _iter_jsonl(root / "odds" / "nba" / day / "polymarket_snapshots.jsonl"):
            snap_rows += 1
            event_ids.add(str(rec.get("event_id")))
            contracts.add(str(rec.get("market_slug")))
            try:
                if lc.parse_utc(str(rec["observed_at_utc"])) < lc.parse_utc(str(rec["event_start_utc"])):
                    pre_start[str(rec.get("market_type"))] += 1
            except (KeyError, ValueError):
                pass
    events = len(event_ids)
    espn_capture = sorted((root / "odds" / "nba").glob("*/espn_odds.jsonl"))
    out["current_season_polymarket_snapshots"] = {
        "dates": len(snap_dates),
        "first": snap_dates[0] if snap_dates else None,
        "last": snap_dates[-1] if snap_dates else None,
        "rows": snap_rows,
        "events": events,
        "contracts": len(contracts),
        "pre_start_rows_by_market": dict(pre_start),
    }
    out["current_season_espn_pretip_capture"] = {
        "files": len(espn_capture),
        "dates": [p.parent.name for p in espn_capture],
        "rows": sum(_count_lines(p) for p in espn_capture),
    }
    mq = root / "market_quotes.db"
    if mq.is_file():
        conn = lc.connect_ro(mq)
        try:
            out["current_season_market_quotes_db"] = {
                str(m): {"rows": n, "first": a, "last": b}
                for m, n, a, b in conn.execute(
                    "SELECT market_type, count(*), min(observed_at_utc), max(observed_at_utc) FROM market_quotes "
                    "WHERE lower(sport) = 'nba' AND source = 'polymarket_us' GROUP BY market_type"
                )
            }
        finally:
            conn.close()
    for name, path in (
        ("paper_auto_buyer_ledger", root / "paper_auto_buyer" / "auto_buyer_ledger.jsonl"),
        ("root_auto_buyer_ledger", root / "auto_buyer_ledger.jsonl"),
    ):
        if path.is_file():
            recs = list(_iter_jsonl(path))
            out[name] = {
                "rows": len(recs),
                "nba_rows": sum("nba" in str(r.get("sport") or r.get("league") or "").lower() for r in recs),
            }
    inj_now = sorted(p.name for p in (root / "injury_reports" / "nba").glob("*") if p.is_dir())
    out["current_season_injury_reports"] = {
        "dates": len(inj_now),
        "first": inj_now[0] if inj_now else None,
        "last": inj_now[-1] if inj_now else None,
    }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runtime-root")
    args = ap.parse_args(argv)
    root = lc.runtime_root(args.runtime_root)
    result = {
        "task": "quick-261127-3kr T1",
        "generated_at_et": datetime.now(EASTERN).isoformat(timespec="seconds"),
        "rule": f"{lc.GUARD_SOURCE}: outcome-free inventory replaces the 2026-27 first-sighting ROI",
        "outcome_fields_selected": [],
        "selected_columns": list(COLUMNS),
        "qualifying_provenance": f"{EXECUTABLE} with polymarket_us, timestamp_valid, not reconstructed; or {BBO}",
        "edge_buckets": [b[0] for b in BUCKETS],
        "ledger": ledger_inventory(root / "ledgers" / "ledgers.db"),
        "held_data": held_data(root),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inventory.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                m: {k: v["qualifying_first_sighting_keys"] for k, v in d.items()}
                for m, d in result["ledger"]["per_model"].items()
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
