"""Inventory H: 2026-27 NBA line captures in market_quotes.db (read-only) and ESPN consensus capture folders.

Tip times come from the ESPN research archive (espn_lines.jsonl event_start_utc). A market event is counted
against a tip only if its event_id matches an ESPN event_id; the match rate is reported.
Games tipping on or after 2026-12-04 are counts only.

Run: PYTHONPATH="src;." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/overhaul_261221/inventory/s_market.py
"""

from __future__ import annotations

import ast
import collections
import json
import os
import sqlite3
import sys
from datetime import timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, RUNTIME, SEALED_UTC, parse_utc, season_of_tip, write_part


def espn_tips():
    tips = {}
    for line in (ROOT / "data/research/nba_v10/espn_odds/espn_lines.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        dt = parse_utc(r.get("event_start_utc"))
        if dt is not None:
            tips[str(r.get("event_id"))] = dt
    return tips


def snapshot_tips(path):
    """market event_id -> tip from the runtime odds snapshot files (they carry event_start_utc)."""
    tips = {}
    names = collections.Counter()
    espn_slug_rows = 0
    for f in sorted(path.glob("*/*.jsonl")):
        names[f.name] += 1
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                dt = parse_utc(r.get("event_start_utc"))
                if dt is None:
                    continue
                if r.get("event_id") is not None and f.name == "polymarket_snapshots.jsonl":
                    tips.setdefault(str(r["event_id"]), dt)
                if f.name == "espn_odds.jsonl":
                    # ESPN consensus capture: its 'polymarket' block (a python-repr dict string) carries the
                    # Polymarket slug that market_quotes.event_id uses (e.g. nba-mem-no-2026-12-21).
                    pm = r.get("polymarket")
                    if isinstance(pm, str):
                        try:
                            pm = ast.literal_eval(pm)
                        except (ValueError, SyntaxError):
                            pm = None
                    if isinstance(pm, dict) and pm.get("event_slug"):
                        espn_slug_rows += 1
                        tips.setdefault(str(pm["event_slug"]), dt)
    names["_espn_odds_rows_with_slug"] = espn_slug_rows
    return tips, dict(names)


def folder_summary(path):
    if not path.exists():
        return {"exists": False}
    days = sorted(p.name for p in path.iterdir() if p.is_dir())
    files = 0
    sample = None
    for d in days:
        for f in (path / d).iterdir():
            files += 1
            if sample is None and f.is_file() and f.suffix in (".json", ".jsonl"):
                sample = str(f)
    keys = None
    if sample:
        try:
            with open(sample, encoding="utf-8") as handle:
                raw = handle.read(200000)
            obj = json.loads(raw.splitlines()[0]) if sample.endswith(".jsonl") else json.loads(raw)
            keys = sorted(obj.keys()) if isinstance(obj, dict) else type(obj).__name__
        except (OSError, ValueError):
            keys = "not parsed (large or non-json)"
    return {
        "exists": True,
        "day_folders": len(days),
        "first_day_folder": days[0] if days else None,
        "last_day_folder": days[-1] if days else None,
        "files": files,
        "sample_file": sample,
        "sample_top_keys": keys,
    }


def main():
    tips = espn_tips()
    con = sqlite3.connect("file:E:/model-prediction-runtime/market_quotes.db?mode=ro", uri=True)
    con.execute("PRAGMA query_only = ON")
    cols = [r[1] for r in con.execute("PRAGMA table_info(market_quotes)")]
    out = {"market_quotes_columns": cols}

    by_month = con.execute(
        "SELECT substr(observed_at_utc,1,7) AS m, market_type, COUNT(*), COUNT(DISTINCT event_id), "
        "MIN(observed_at_utc), MAX(observed_at_utc) FROM market_quotes WHERE sport='nba' "
        "GROUP BY m, market_type ORDER BY m, market_type"
    ).fetchall()
    out["nba_rows_by_month_market"] = [
        {"month": m, "market": mt, "rows": n, "distinct_event_ids": d, "min_observed": lo, "max_observed": hi}
        for m, mt, n, d, lo, hi in by_month
    ]
    out["nba_min_max_observed"] = con.execute(
        "SELECT MIN(observed_at_utc), MAX(observed_at_utc), COUNT(*) FROM market_quotes WHERE sport='nba'"
    ).fetchone()
    out["nba_distinct_event_ids_total"] = con.execute(
        "SELECT COUNT(DISTINCT event_id) FROM market_quotes WHERE sport='nba'"
    ).fetchone()[0]

    # market_quotes.event_id is not the ESPN id; tips come from the runtime snapshot files instead.
    espn_matched = sum(
        1
        for r in con.execute("SELECT DISTINCT event_id FROM market_quotes WHERE sport='nba'")
        if str(r[0]) in tips
    )
    snap_tips, snap_names = snapshot_tips(RUNTIME / "odds/nba")
    espn_archive_count = len(tips)
    espn_2627 = sum(1 for t in tips.values() if season_of_tip(t) == "2026-27")
    tips = snap_tips
    market_ids = [
        str(r[0]) for r in con.execute("SELECT DISTINCT event_id FROM market_quotes WHERE sport='nba'")
    ]
    out["market_event_ids_matching_espn_archive"] = espn_matched
    out["market_event_ids_matching_snapshot_tips"] = {
        "distinct_market_ids": len(market_ids),
        "with_tip": sum(1 for e in market_ids if e in tips),
    }
    out["snapshot_file_names_counts"] = snap_names

    # Captures 60-90 min before tip per matched game, by month of the capture
    per_game = collections.defaultdict(lambda: collections.defaultdict(list))
    cur = con.execute("SELECT event_id, market_type, observed_at_utc FROM market_quotes WHERE sport='nba'")
    for eid, mt, obs in cur:
        tip = tips.get(str(eid))
        if tip is None:
            continue
        o = parse_utc(obs)
        if o is None:
            continue
        delta = tip - o
        if timedelta(minutes=60) <= delta <= timedelta(minutes=90):
            per_game[str(eid)][mt].append(o)
    month_table = collections.defaultdict(
        lambda: {
            "games_spread": 0,
            "games_total": 0,
            "games_moneyline": 0,
            "games_all_three": 0,
            "games_tip_sealed_count_only": 0,
        }
    )
    for eid, markets in per_game.items():
        tip = tips[eid]
        mon = tip.strftime("%Y-%m")
        if tip >= SEALED_UTC:
            month_table[mon]["games_tip_sealed_count_only"] += 1
            continue
        row = month_table[mon]
        if "spread" in markets:
            row["games_spread"] += 1
        if "total" in markets:
            row["games_total"] += 1
        if "moneyline" in markets:
            row["games_moneyline"] += 1
        if all(k in markets for k in ("spread", "total", "moneyline")):
            row["games_all_three"] += 1
    out["games_with_capture_T60_T90_by_tip_month"] = {k: dict(v) for k, v in sorted(month_table.items())}
    out["espn_tip_games_in_archive"] = espn_archive_count
    out["espn_tip_games_2026_27"] = espn_2627
    con.close()

    out["espn_consensus_capture_folders"] = {
        "model-prediction-runtime/odds/nba": folder_summary(RUNTIME / "odds/nba"),
        "E:/MP/data/odds/nba": folder_summary(ROOT / "data/odds/nba"),
    }
    write_part("H_market", out)
    print(
        "nba rows months",
        len(out["nba_rows_by_month_market"]),
        out["market_event_ids_matching_snapshot_tips"],
    )


if __name__ == "__main__":
    main()
