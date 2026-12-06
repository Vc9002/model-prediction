"""Coverage tables for the NCAAB new-data capture (research only; reads our captured files, no outcomes).

For every 2026-27 game we hold a box for (ids, tip time, team ids only; scores are never read), what share could
have each feature KNOWN before tip, judged on `knowable_at_utc <= tip` (nd_pit.is_known_at). Also coverage by
season for polls / coaches / rosters, and the forward injury-snapshot coverage of the slate.

    .venv/Scripts/python scripts/ncaab_research/data_261128/coverage.py [--write-manifest]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nd_common as nc
import nd_pit as pit

MANIFEST = nc.REPO / "outputs" / "ncaab" / "new_data_261128" / "manifest.json"


def _load(name: str) -> list[dict[str, Any]]:
    return list(nc.JsonlStore(name).iter_records())


def by_season() -> dict[str, Any]:
    teams = {r["team_id"] for r in _load("teams.jsonl")}
    rosters = _load("rosters.jsonl")
    polls = _load("polls.jsonl")
    out: dict[str, Any] = {}
    coach_by_team: dict[str, dict[int, str]] = defaultdict(dict)
    for r in rosters:
        if r["coaches"]:
            coach_by_team[r["team_id"]][r["season_year"]] = r["coaches"][0]["coach_id"]
    for season in range(2018, 2028):
        rs = [r for r in rosters if r["season_year"] == season]
        coach_teams = {r["team_id"] for r in rs if r["coaches"]}
        ath_teams = {r["team_id"] for r in rs if r["athletes"]}
        n_ath = sum(len(r["athletes"]) for r in rs)
        flags = Counter()
        for tid in coach_teams:
            flags[pit.coach_change_flags(coach_by_team[tid]).get(season, "unknown")] += 1
        ps = [p for p in polls if p["season_year"] == season]
        out[str(season)] = {
            "teams_total": len(teams),
            "teams_with_coach": len(coach_teams),
            "teams_with_any_athlete": len(ath_teams),
            "athlete_rows": n_ath,
            "avg_athletes_per_team_with_roster": round(n_ath / len(ath_teams), 1) if ath_teams else 0,
            "coach_vs_prior_season": dict(flags),
            "ap_weeks": sum(1 for p in ps if p["poll_id"] == "1"),
            "coaches_poll_weeks": sum(1 for p in ps if p["poll_id"] == "2"),
            "poll_rows_not_knowable": sum(1 for p in ps if not p["knowable_at_utc"]),
            "first_poll_release": min((p["date_utc"] for p in ps), default=None),
            "last_poll_release": max((p["date_utc"] for p in ps), default=None),
        }
    return out


def games_2027() -> dict[str, Any]:
    facts = _load("game_facts.jsonl")
    d1 = {r["team_id"] for r in _load("teams.jsonl")}
    # local boxes also hold non-D1 opponents (no conference id); the population is D1 vs D1 on ESPN's 365-team list
    local_all = [
        f for f in facts if f["source"] == "local_player_box"
    ]  # a prior game may be vs a non-D1 side
    local = [
        f
        for f in facts
        if f["source"] == "local_player_box" and f["home_team_id"] in d1 and f["away_team_id"] in d1
    ]
    summ = [f for f in facts if f["source"] == "summary"]
    polls = _load("polls.jsonl")
    rosters = _load("rosters.jsonl")
    ap = [p for p in polls if p["poll_id"] == "1" and p["season_year"] == 2027]
    coaches_poll = [p for p in polls if p["poll_id"] == "2" and p["season_year"] == 2027]
    roster_2026 = {r["team_id"]: r for r in rosters if r["season_year"] == 2026 and r["coaches"]}
    roster_2027: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rosters:
        if r["season_year"] == 2027:
            roster_2027[r["team_id"]].append(r)
    heights = {}
    for tid, rs in roster_2027.items():
        for r in rs:
            for a in r["athletes"]:
                if a["height_in"] is not None:
                    heights.setdefault(tid, {})[a["athlete_id"]] = a
    n = len(local)
    c: Counter[str] = Counter()
    for g in local:
        tip = pit.parse_utc(g["event_start_utc"])
        h, a = g["home_team_id"], g["away_team_id"]
        if pit.latest_known(ap, tip):
            c["ap_poll_known_before_tip"] += 1
        if pit.latest_known(coaches_poll, tip):
            c["coaches_poll_known_before_tip"] += 1
        both_coach = all(roster_2026.get(t) and pit.is_known_at(roster_2026[t], tip) for t in (h, a))
        c["prior_season_coach_known_both_teams"] += both_coach
        c["roster_snapshot_known_before_tip_strict"] += all(
            pit.latest_known(roster_2027.get(t, []), tip) for t in (h, a)
        )
        prev_h = pit.prior_game_fact(local_all, h, tip, g["event_id"])
        prev_a = pit.prior_game_fact(local_all, a, tip, g["event_id"])
        c["prior_game_starters_known_both_teams"] += bool(prev_h and prev_a)
        # static-attribute join: most of last game's starters are on today's roster with a listed height
        # (height/class do not change within a season; roster membership could, so this is NOT a strict-PIT number)
        ok = True
        for tid, prev in ((h, prev_h), (a, prev_a)):
            starters = (prev or {}).get("starters", {}).get(tid, [])
            hit = sum(1 for s in starters if s in heights.get(tid, {}))
            ok = ok and len(starters) >= 4 and hit >= 4
        c["height_class_join_static_not_strict_pit"] += ok
        # officials of each team's previous game: needs a fetched summary row for that game
        po_h = pit.prior_game_fact(summ, h, tip, g["event_id"])
        po_a = pit.prior_game_fact(summ, a, tip, g["event_id"])
        c["prior_game_officials_known_both_teams"] += bool(
            po_h and po_a and po_h["officials"] and po_a["officials"]
        )
    shares = {k: round(v / n, 4) if n else None for k, v in c.items()}
    for k in (
        "ap_poll_known_before_tip",
        "coaches_poll_known_before_tip",
        "prior_season_coach_known_both_teams",
        "roster_snapshot_known_before_tip_strict",
        "prior_game_starters_known_both_teams",
        "height_class_join_static_not_strict_pit",
        "prior_game_officials_known_both_teams",
    ):
        shares.setdefault(k, 0.0 if n else None)
    return {
        "games_population": n,
        "population_note": "2026-27 D1-vs-D1 games with a local player box (ids/tip/starters only; no outcomes read)",
        "summary_rows_fetched": len(summ),
        "share_with_feature_knowable_before_tip": shares,
        "injuries_before_tip": "0 (snapshots start 2026-11-28; no history exists to backfill)",
    }


def slate_coverage() -> dict[str, Any]:
    slate = _load("slate.jsonl")
    inj = [r for r in _load("injuries.jsonl") if r["kind"] == "roster_injury_field"]
    d1 = {r["team_id"] for r in _load("teams.jsonl")}
    snap_teams_by_date: dict[str, set[str]] = defaultdict(set)
    for r in inj:
        snap_teams_by_date[r["snapshot_date_et"]].add(r["team_id"])
    out: dict[str, Any] = {}
    for date_et in sorted({r["snapshot_date_et"] for r in slate}):
        evs = {r["event_id"]: r for r in slate if r["snapshot_date_et"] == date_et}
        snapped = snap_teams_by_date.get(date_et, set())
        d1_evs = [e for e in evs.values() if e["home_team_id"] in d1 or e["away_team_id"] in d1]
        both = sum(1 for e in d1_evs if e["home_team_id"] in snapped and e["away_team_id"] in snapped)
        d1d1 = [e for e in d1_evs if e["home_team_id"] in d1 and e["away_team_id"] in d1]
        d1d1_both = sum(1 for e in d1d1 if e["home_team_id"] in snapped and e["away_team_id"] in snapped)
        today = [
            e for e in evs.values() if pit.et_date(pit.parse_utc(e["event_start_utc"])).isoformat() == date_et
        ]
        today_d1d1 = [e for e in today if e["home_team_id"] in d1 and e["away_team_id"] in d1]
        today_both = sum(
            1 for e in today_d1d1 if e["home_team_id"] in snapped and e["away_team_id"] in snapped
        )
        out[date_et] = {
            "window_events": len(evs),
            "window_events_with_a_d1_team": len(d1_evs),
            "window_d1_vs_d1": len(d1d1),
            "window_d1_vs_d1_both_teams_snapshotted": d1d1_both,
            "window_events_with_a_d1_team_both_sides_snapshotted": both,
            "today_d1_vs_d1": len(today_d1d1),
            "today_d1_vs_d1_both_teams_snapshotted": today_both,
            "teams_snapshotted": len(snapped),
            "players": sum(r["n_athletes"] for r in inj if r["snapshot_date_et"] == date_et),
            "players_with_injury_entry": sum(
                r["n_with_injury_entry"] for r in inj if r["snapshot_date_et"] == date_et
            ),
            "league_feed_entries": sum(
                r["n_entries"]
                for r in _load("injuries.jsonl")
                if r["kind"] == "league_feed" and r["snapshot_date_et"] == date_et
            ),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-manifest", action="store_true")
    args = ap.parse_args()
    report = {
        "generated_at_utc": nc.utc_now_iso(),
        "by_season": by_season(),
        "games_2026_27": games_2027(),
        "injury_snapshot_slate": slate_coverage(),
        "files": {
            p.name: sum(1 for _ in p.open(encoding="utf-8")) for p in sorted(nc.OUT_DIR.glob("*.jsonl"))
        },
        "requests_by_run": [
            {
                "command": r["command"],
                "requests": r["requests"],
                "status_counts": r["status_counts"],
                "saw_429": r["saw_429"],
            }
            for r in _load("run_log.jsonl")
        ],
    }
    print(json.dumps(report, indent=1, sort_keys=True))
    if args.write_manifest:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
