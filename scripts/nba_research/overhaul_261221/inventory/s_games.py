"""Inventory A (games_all), B (closing-line files), E (research games dir). Read-only.

Run: PYTHONPATH="src;." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/overhaul_261221/inventory/s_games.py
"""

from __future__ import annotations

import collections
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (
    ROOT,
    SealedCounter,
    is_blank,
    is_sealed,
    parse_utc,
    season_of_iso_date,
    season_of_tip,
    write_part,
)

NBA_TEAM_KEYWORDS = ("All-Star", "All Star", "Team ", "World", "Rising", "USA", "Stars")


def inv_games_all():
    path = ROOT / "data/historical/nba_games_all.jsonl"
    res = {"file": str(path), "keys": collections.Counter(), "n_rows": 0}
    sc = SealedCounter()
    ids = collections.Counter()
    by_id_lines = collections.defaultdict(list)
    season_type_by_season = collections.defaultdict(collections.Counter)
    status = collections.Counter()
    comp = collections.Counter()
    league = collections.Counter()
    team_names = collections.Counter()
    all_star_names = collections.Counter()
    season_year_mismatch = 0
    bad_ts = 0
    first_dt = last_dt = None
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            res["n_rows"] += 1
            res["keys"].update(r.keys())
            dt = parse_utc(r.get("event_start_utc"))
            if dt is None:
                bad_ts += 1
                season = "UNPARSED"
            else:
                season = season_of_tip(dt)
                first_dt = dt if first_dt is None or dt < first_dt else first_dt
                last_dt = dt if last_dt is None or dt > last_dt else last_dt
            sealed = is_sealed(dt)
            sc.add(season, sealed)
            eid = r.get("event_id")
            ids[eid] += 1
            if ids[eid] <= 2:
                by_id_lines[eid].append(line.strip())
            st = r.get("season_type")
            season_type_by_season[season][st] += 1
            status[r.get("status")] += 1
            comp[r.get("competition_type")] += 1
            league[r.get("league")] += 1
            for side in ("home_team", "away_team"):
                nm = r.get(side)
                team_names[nm] += 1
                if nm and any(k in nm for k in NBA_TEAM_KEYWORDS):
                    all_star_names[nm] += 1
            sy = r.get("season_year")
            if dt is not None and sy is not None and not sealed:
                try:
                    if int(sy) != int(season[:4]) + 1:
                        season_year_mismatch += 1
                except ValueError:
                    pass
            if not sealed and dt is not None:
                # completed-game coverage only: presence of a final score, never its value
                sc.add(season, False, "has_final_score", 1 if not is_blank(r.get("home_score")) else 0)
    dup_ids = {k: v for k, v in ids.items() if v > 1}
    dup_identical = 0
    dup_conflicting = 0
    for eid in dup_ids:
        if len(by_id_lines[eid]) >= 2 and by_id_lines[eid][0] == by_id_lines[eid][1]:
            dup_identical += 1
        else:
            dup_conflicting += 1
    res.update(
        {
            "keys": dict(res["keys"]),
            "unique_event_ids": len(ids),
            "duplicate_event_ids": len(dup_ids),
            "duplicate_event_ids_identical_text": dup_identical,
            "duplicate_event_ids_conflicting": dup_conflicting,
            "duplicate_event_id_examples": list(dup_ids)[:10],
            "unparsed_event_start": bad_ts,
            "first_tip_utc": first_dt.isoformat() if first_dt else None,
            "last_tip_utc": last_dt.isoformat() if last_dt else None,
            "season_type_by_season": {k: dict(v) for k, v in sorted(season_type_by_season.items())},
            "status_counts": dict(status),
            "competition_type_counts": dict(comp),
            "league_counts": dict(league),
            "distinct_team_names": len(team_names),
            "all_star_like_team_names": dict(all_star_names),
            "season_year_field_not_start_plus_1_count": season_year_mismatch,
            "per_season": sc.dump(),
        }
    )
    res["keys"] = dict(res["keys"]) if isinstance(res["keys"], collections.Counter) else res["keys"]
    write_part("A_games_all", res)
    return res


def inv_closing():
    out = {}
    for name, rel in (
        ("closing_lines_2007_2026", "data/research/nba_v10/closing_lines/nba_closing_lines_2007_2026.jsonl"),
        ("open_close_2025_26", "data/research/nba_v10/closing_lines/nba_open_close_2025_26.jsonl"),
    ):
        path = ROOT / rel
        keys = collections.Counter()
        sc = SealedCounter()
        sources = collections.Counter()
        methods = collections.Counter()
        season_types = collections.Counter()
        timestamp_like = set()
        date_vs_date_et_diff = 0
        n = 0
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                n += 1
                keys.update(r.keys())
                for k in r:
                    if any(t in k for t in ("time", "utc", "_at", "date", "stamp", "obs")):
                        timestamp_like.add(k)
                d = r.get("date") or (r.get("start_time_utc") or "")[:10]
                season = season_of_iso_date(d) or "UNPARSED"
                dt = parse_utc(r.get("start_time_utc")) if r.get("start_time_utc") else None
                sealed = is_sealed(dt)
                sc.add(season, sealed)
                if sealed:
                    continue
                if name.startswith("closing"):
                    if r.get("date") and r.get("date_et") and r["date"] != r["date_et"]:
                        date_vs_date_et_diff += 1
                    sources[r.get("source")] += 1
                    methods[r.get("match_method")] += 1
                    season_types["regular" if r.get("regular") == "True" else "other"] += 1
                    fields = {
                        "spread_home_spread": r.get("home_spread"),
                        "total_total_line": r.get("total_line"),
                        "moneyline_devig_home": r.get("ml_devig_prob_home"),
                        "moneyline_raw_home": r.get("moneyline_home"),
                    }
                else:
                    sources[r.get("source")] += 1
                    season_types[r.get("season_type")] += 1
                    fields = {
                        "spread_close_home_spread": r.get("close_home_spread"),
                        "spread_open_home_spread": r.get("open_home_spread"),
                        "total_close_total": r.get("close_total"),
                        "total_open_total": r.get("open_total"),
                        "moneyline_close_home_win_prob": r.get("close_home_win_prob"),
                        "moneyline_open_home_win_prob": r.get("open_home_win_prob"),
                    }
                for fk, fv in fields.items():
                    sc.add(season, False, fk, 0 if is_blank(fv) else 1)
        out[name] = {
            "file": str(path),
            "rows": n,
            "keys": dict(keys),
            "timestamp_like_fields": sorted(timestamp_like),
            "sources": dict(sources),
            "match_methods": dict(methods),
            "season_type_or_regular": dict(season_types),
            "date_vs_date_et_differs": date_vs_date_et_diff,
            "per_season": sc.dump(),
        }
    write_part("B_closing", out)
    return out


def inv_games_dir():
    base = ROOT / "data/research/nba_v10/games"
    sb_date = {}
    sb_info = collections.Counter()
    sc_sb = SealedCounter()
    sb_keys = set()
    with (base / "scoreboard_index.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            sb_keys.update(r.keys())
            dt = parse_utc(r.get("event_start_utc"))
            season = season_of_iso_date(r.get("scoreboard_date") or "") or "UNPARSED"
            sealed = is_sealed(dt)
            sb_date[r.get("event_id")] = (season, sealed)
            sc_sb.add(season, sealed, "events")
            sc_sb.add(season, sealed, "events_" + str(r.get("season_type")))
            if not sealed:
                sc_sb.add(season, False, "completed", 1 if r.get("status") == "completed" else 0)
                sc_sb.add(season, False, "with_score", 1 if not is_blank(r.get("home_score")) else 0)
            sb_info[r.get("season_type")] += 1
    write_part("E_scoreboard_keys", sorted(sb_keys))
    out = {
        "scoreboard_index": {
            "keys": sorted(sb_keys),
            "season_types": dict(sb_info),
            "per_season": sc_sb.dump(),
        }
    }

    for fname in ("team_box.jsonl", "player_box.jsonl"):
        path = base / fname
        keys = None
        seen = collections.defaultdict(set)
        rows_unsealed = collections.Counter()
        rows_sealed = collections.Counter()
        unmapped = 0
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if keys is None:
                    keys = sorted(r.keys())
                eid = r.get("event_id")
                if eid not in sb_date:
                    unmapped += 1
                    continue
                season, sealed = sb_date[eid]
                if sealed:
                    rows_sealed[season] += 1  # count only, no values read
                    continue
                rows_unsealed[season] += 1
                seen[season].add(eid)
        out[fname.replace(".jsonl", "")] = {
            "keys": keys,
            "rows_unsealed_per_season": dict(sorted(rows_unsealed.items())),
            "rows_sealed_per_season_count_only": dict(sorted(rows_sealed.items())),
            "distinct_events_unsealed_per_season": {k: len(v) for k, v in sorted(seen.items())},
            "rows_unmapped_to_scoreboard": unmapped,
        }
    prov = json.loads((base / "PROVENANCE.json").read_text(encoding="utf-8"))
    out["provenance_keys"] = list(prov.keys())
    out["provenance_boxscores_stored_by_season"] = (prov.get("boxscores") or {}).get("stored_by_season")
    out["provenance_pit_note"] = prov.get("pit_note")

    # sample a few raw boxscore / play files (keys only), no directory walk
    for sub in ("espn_boxscores", "espn_plays"):
        d = base / sub
        names = []
        with os.scandir(d) as it:
            for i, entry in enumerate(it):
                if i >= 3:
                    break
                names.append(entry.name)
        count = 0
        with os.scandir(d) as it:
            for entry in it:
                count += 1
        samples = {}
        for nm in names[:3]:
            p = d / nm
            try:
                raw = p.read_bytes()
                if raw[:2] == b"\x1f\x8b":  # gzip magic
                    raw = gzip.decompress(raw)
                obj = json.loads(raw.decode("utf-8"))
                samples[nm] = sorted(obj.keys()) if isinstance(obj, dict) else type(obj).__name__
            except (OSError, json.JSONDecodeError) as exc:
                samples[nm] = f"unreadable: {exc}"
        out[sub] = {"file_count_listing": count, "sample_names": names, "sample_top_level_keys": samples}
    write_part("E_games_dir", out)
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "A"):
        a = inv_games_all()
        print("A done rows", a["n_rows"], "dups", a["duplicate_event_ids"])
    if which in ("all", "B"):
        b = inv_closing()
        print("B done", {k: v["rows"] for k, v in b.items()})
    if which in ("all", "E"):
        e = inv_games_dir()
        print("E done", list(e.keys()))
