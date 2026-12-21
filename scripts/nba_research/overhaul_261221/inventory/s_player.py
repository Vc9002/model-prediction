"""Inventory F (player/ dir): box_games, injury_index, features, and their provenance. Read-only.

Injury PIT check: a game counts as 'injury report known T-60' when a report whose matchup is this game
has an observed time <= tip - 60 min. The report observed time is the one stored in the index.

Run: PYTHONPATH="src;." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/overhaul_261221/inventory/s_player.py
"""

from __future__ import annotations

import collections
import json
import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (
    ROOT,
    SealedCounter,
    is_sealed,
    parse_utc,
    season_of_iso_date,
    season_of_tip,
    write_part,
)


def load_injuries(path):
    """game_date -> list of (observed_dt, set(matchup strings)); also counts per-report stats."""
    idx = collections.defaultdict(list)
    keys = collections.Counter()
    n_rows = 0
    n_reports = 0
    team_entries = 0
    dates = []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        n_rows += 1
        keys.update(r.keys())
        dates.append(r.get("game_date"))
        for rep in r.get("reports") or []:
            n_reports += 1
            obs = parse_utc(rep[0])
            matchups = set(rep[1] or [])
            idx[r.get("game_date")].append((obs, matchups))
        team_entries += sum(len(v or []) for v in (r.get("teams") or {}).values())
    return idx, {
        "rows": n_rows,
        "keys": dict(keys),
        "first_game_date": min(d for d in dates if d) if dates else None,
        "last_game_date": max(d for d in dates if d) if dates else None,
        "reports_total": n_reports,
        "team_entries_total": team_entries,
    }


def main():
    base = ROOT / "data/research/nba_v10/player"
    inj_idx, inj_meta = load_injuries(base / "injury_index.jsonl")

    # box_games: one row per game with a players list
    bg_keys = collections.Counter()
    bg_sc = SealedCounter()
    bg_seen = collections.defaultdict(set)
    bg_box_source = collections.Counter()
    bg_season_type = collections.Counter()
    injury_cov = collections.defaultdict(
        lambda: {"games": 0, "matchup_in_injury_index": 0, "report_known_T60": 0, "date_in_index": 0}
    )
    bg_rows = 0
    bg_first = bg_last = None
    for line in (base / "box_games.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        bg_rows += 1
        bg_keys.update(r.keys())
        tip = parse_utc(r.get("start_utc"))
        season = season_of_tip(tip) if tip else (season_of_iso_date(r.get("date") or "") or "UNPARSED")
        sealed = is_sealed(tip)
        bg_sc.add(season, sealed)
        bg_box_source[r.get("box_source")] += 1
        bg_season_type[r.get("season_type")] += 1
        if sealed:
            continue
        bg_seen[season].add(r.get("event_id"))
        d = r.get("date")
        bg_first = d if bg_first is None or d < bg_first else bg_first
        bg_last = d if bg_last is None or d > bg_last else bg_last
        cov = injury_cov[season]
        cov["games"] += 1
        if d in inj_idx:
            cov["date_in_index"] += 1
            matchup = f"{r.get('away_name')}@{r.get('home_name')}"
            reports_for_game = [(obs, m) for obs, m in inj_idx[d] if matchup in m]
            if reports_for_game:
                cov["matchup_in_injury_index"] += 1
                if tip and any(
                    obs is not None and obs <= tip - timedelta(minutes=60) for obs, _ in reports_for_game
                ):
                    cov["report_known_T60"] += 1
    box_out = {
        "rows": bg_rows,
        "keys": dict(bg_keys),
        "box_source_counts": dict(bg_box_source),
        "season_type_counts": dict(bg_season_type),
        "first_date_unsealed": bg_first,
        "last_date_unsealed": bg_last,
        "distinct_games_unsealed_per_season": {k: len(v) for k, v in sorted(bg_seen.items())},
        "per_season_rows": bg_sc.dump(),
        "injury_pit_coverage_unsealed_per_season": {k: dict(v) for k, v in sorted(injury_cov.items())},
    }

    # features.jsonl: per-game feature rows built from the box history
    f_keys = collections.Counter()
    f_sc = SealedCounter()
    f_variant_keys = collections.Counter()
    f_exavail_ok = collections.Counter()
    f_rows = 0
    f_first = f_last = None
    f_seen = collections.defaultdict(set)
    for line in (base / "features.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        f_rows += 1
        f_keys.update(r.keys())
        season = season_of_iso_date(r.get("date") or "") or "UNPARSED"
        dt = parse_utc(r.get("start_utc")) if r.get("start_utc") else None
        sealed = is_sealed(dt)
        f_sc.add(season, sealed)
        if sealed:
            continue
        f_seen[season].add(r.get("event_id"))
        d = r.get("date")
        f_first = d if f_first is None or d < f_first else f_first
        f_last = d if f_last is None or d > f_last else f_last
        v = r.get("variants") or {}
        f_variant_keys.update(v.keys())
        ex = v.get("exavail") or {}
        f_exavail_ok[season] += 1 if (ex and ex.get("reason") is None) else 0
        f_sc.add(season, False, "exavail_reason_null", 1 if (ex and ex.get("reason") is None) else 0)
    feat_out = {
        "rows": f_rows,
        "keys": dict(f_keys),
        "variant_keys": dict(f_variant_keys),
        "first_date_unsealed": f_first,
        "last_date_unsealed": f_last,
        "distinct_events_unsealed_per_season": {k: len(v) for k, v in sorted(f_seen.items())},
        "per_season": f_sc.dump(),
    }

    meta = json.loads((base / "features.meta.json").read_text(encoding="utf-8"))
    out = {
        "injury_index": inj_meta,
        "injury_index_season_cover": collections.Counter(
            season_of_iso_date(d) or "UNPARSED" for d in inj_idx
        ),
        "box_games": box_out,
        "features": feat_out,
        "box_games_provenance_keys": list(
            json.loads((base / "box_games.provenance.json").read_text(encoding="utf-8")).keys()
        ),
        "injury_provenance_keys": list(
            json.loads((base / "injury_index.provenance.json").read_text(encoding="utf-8")).keys()
        ),
        "features_meta": {k: meta.get(k) for k in ("rows", "through_exclusive", "choice")},
    }
    out["injury_index_season_cover"] = {k: v for k, v in sorted(out["injury_index_season_cover"].items())}
    write_part("F_player", out)
    print("box rows", bg_rows, "features rows", f_rows, "injury rows", inj_meta["rows"])


if __name__ == "__main__":
    main()
