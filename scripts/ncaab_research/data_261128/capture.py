"""NCAAB pre-game data capture (quick 261128-ncaab-newdata). Research only; nothing is scheduled or served.

Commands (run from the repo root with .venv/Scripts/python; every command is resumable and idempotent):

    capture.py teams                          D1 team list (365 teams)
    capture.py injuries [--days 3]            forward snapshot: roster + injury fields for D1 teams playing soon
    capture.py rosters --seasons 2018-2027    per team-season roster (height/weight/class/position) + head coach
    capture.py polls --seasons 2018-2027      AP and Coaches poll history by week, with release timestamps
    capture.py starters-local                 previous-game starters from player box files already on disk (0 requests)
    capture.py repair-polls | coach-check     recompute poll times (0 requests) / cross-check coaches (~40 requests)
    capture.py officials --start D --end D    officials + starters from game summaries (D1 vs D1 finals)

Records are written under data/research/ncaab_market/new_261128/ as append-only JSONL keyed by `_key`. Each carries
`observed_at_utc` (our fetch time), `knowable_at_utc` (earliest safe decision time, see nd_pit.py), the source URL and
ids. Scores and game outcomes are never stored: summaries are parsed for officials/starters/ids only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nd_common as nc
import nd_pit as pit

POLL_IDS = ("1", "2")  # 1 = AP Top 25, 2 = Coaches Poll
LOCAL_PLAYER_BOXES = nc.REPO / "data" / "features" / "ncaab" / "player_boxes"
CURRENT_SEASON = 2027
_logger = logging.getLogger("ncaab_newdata")


# ----------------------------------------------------------------------------- pure parsers (tested offline)


def parse_teams(payload: dict[str, Any]) -> list[dict[str, Any]]:
    teams: list[dict[str, Any]] = []
    for sport in payload.get("sports") or []:
        for league in sport.get("leagues") or []:
            for item in league.get("teams") or []:
                t = item.get("team") or {}
                if t.get("id"):
                    teams.append(
                        {
                            "team_id": str(t["id"]),
                            "display_name": t.get("displayName"),
                            "abbreviation": t.get("abbreviation"),
                            "location": t.get("location"),
                            "slug": t.get("slug"),
                            "is_active": t.get("isActive"),
                        }
                    )
    return teams


def _athlete_slim(a: dict[str, Any]) -> dict[str, Any]:
    exp = a.get("experience") or {}
    pos = a.get("position") or {}
    team_refs = a.get("teams") or []
    return {
        "athlete_id": str(a.get("id")) if a.get("id") is not None else None,
        "name": a.get("displayName") or a.get("fullName"),
        "height_in": a.get("height"),
        "weight_lb": a.get("weight"),
        "jersey": a.get("jersey"),
        "position": pos.get("abbreviation"),
        "class_years": exp.get("years"),
        "class_abbr": exp.get("abbreviation"),
        "status": (a.get("status") or {}).get("name"),
        "injuries": a.get("injuries") or [],
        "listed_team_id": nc.ref_id(team_refs[0].get("$ref"), "teams") if team_refs else None,
    }


def slim_roster(payload: dict[str, Any]) -> dict[str, Any]:
    """Reduce a site roster payload to roster + coach. Excludes the payload timestamp and record/standing summaries
    (they change daily and are not roster facts), so the content hash only moves when the roster really moves."""
    season = payload.get("season") or {}
    coaches = [
        {"coach_id": str(c.get("id")), "first_name": c.get("firstName"), "last_name": c.get("lastName")}
        for c in payload.get("coach") or []
        if c.get("id") is not None
    ]
    athletes = [_athlete_slim(a) for a in payload.get("athletes") or [] if a.get("id") is not None]
    athletes.sort(key=lambda x: x["athlete_id"] or "")
    return {
        "season_year": season.get("year"),
        "season_display": season.get("displayName"),
        "team_id": str((payload.get("team") or {}).get("id") or ""),
        "coaches": coaches,
        "athletes": athletes,
    }


def injury_content(slim: dict[str, Any]) -> dict[str, Any]:
    """What the injury row hashes: per-athlete status + injury entries, nothing else."""
    return {"athletes": [[a["athlete_id"], a["status"], a["injuries"]] for a in slim["athletes"]]}


def parse_poll_week(payload: dict[str, Any], source_url: str) -> dict[str, Any] | None:
    """One weekly poll payload to a row. Returns None for an empty/odd payload (caller logs a skip)."""
    ranks_raw = payload.get("ranks") or []
    if not ranks_raw or not payload.get("date"):
        return None

    def _row(r: dict[str, Any]) -> dict[str, Any]:
        rec = r.get("record") or {}
        return {
            "team_id": nc.ref_id((r.get("team") or {}).get("$ref"), "teams"),
            "current": r.get("current"),
            "previous": r.get("previous"),
            "points": r.get("points"),
            "first_place_votes": r.get("firstPlaceVotes"),
            "trend": r.get("trend"),
            "record": rec.get("summary") if isinstance(rec, dict) else None,
        }

    knowable, basis = pit.poll_knowable_at(payload.get("date"), payload.get("lastUpdated"))
    occ = payload.get("occurrence") or {}
    return {
        "poll_id": str(payload.get("id")),
        "poll_name": payload.get("name"),
        "poll_type": payload.get("type"),
        "week": occ.get("number"),
        "is_last": occ.get("last"),
        "date_utc": payload.get("date"),
        "last_updated_utc": payload.get("lastUpdated"),
        "headline": payload.get("headline"),
        "ranks": [_row(r) for r in ranks_raw],
        "others_receiving_votes": [_row(r) for r in payload.get("others") or []],
        "dropped_out": [_row(r) for r in payload.get("droppedOut") or []],
        "knowable_at_utc": pit.fmt_utc(knowable) if knowable else None,
        "knowable_basis": basis,
        "source_url": source_url,
    }


def parse_scoreboard_events(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Schedule facts only (ids, start, status). Scores are present in the payload and deliberately not read."""
    out = []
    for ev in payload.get("events") or []:
        comp = (ev.get("competitions") or [{}])[0]
        sides = {
            c.get("homeAway"): str((c.get("team") or {}).get("id")) for c in comp.get("competitors") or []
        }
        if "home" not in sides or "away" not in sides:
            continue
        out.append(
            {
                "event_id": str(ev.get("id")),
                "event_start_utc": ev.get("date"),
                "home_team_id": sides["home"],
                "away_team_id": sides["away"],
                "status": ((ev.get("status") or {}).get("type") or {}).get("name"),
            }
        )
    return out


def parse_summary_facts(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Officials, starters and ids from a game summary. Only reads gameInfo.officials, boxscore.players[].starter
    flags and header ids/status; the score fields in the payload are never touched."""
    header = payload.get("header") or {}
    comp = (header.get("competitions") or [{}])[0]
    sides = {c.get("homeAway"): str((c.get("team") or {}).get("id")) for c in comp.get("competitors") or []}
    if "home" not in sides or "away" not in sides or not comp.get("date"):
        return None
    officials = [
        {
            "name": o.get("displayName") or o.get("fullName"),
            "position": (o.get("position") or {}).get("name"),
            "order": o.get("order"),
        }
        for o in ((payload.get("gameInfo") or {}).get("officials") or [])
    ]
    starters: dict[str, list[str]] = {}
    n_players = 0
    for block in (payload.get("boxscore") or {}).get("players") or []:
        tid = str((block.get("team") or {}).get("id"))
        for stat in block.get("statistics") or []:
            for entry in stat.get("athletes") or []:
                aid = (entry.get("athlete") or {}).get("id")
                if aid is None:
                    continue
                n_players += 1
                if entry.get("starter"):
                    starters.setdefault(tid, []).append(str(aid))
    return {
        "event_start_utc": comp["date"],
        "home_team_id": sides["home"],
        "away_team_id": sides["away"],
        "status": ((comp.get("status") or {}).get("type") or {}).get("name"),
        "officials": officials,
        "starters": {k: sorted(v) for k, v in starters.items()},
        "n_players": n_players,
    }


def local_box_facts(path: Path) -> dict[str, Any] | None:
    """Starters from one local player-box file. Reads ids, tip time, team ids and starter flags only (no scores)."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not (d.get("event_id") and d.get("event_start_utc")):
        return None
    starters: dict[str, list[str]] = {}
    for side in ("home", "away"):
        blk = d.get(side) or {}
        tid = str(blk.get("team_id"))
        ids = sorted(
            str(p["athlete_id"]) for p in blk.get("players") or [] if p.get("starter") and p.get("athlete_id")
        )
        if ids:
            starters[tid] = ids
    return {
        "event_id": str(d["event_id"]),
        "event_start_utc": d["event_start_utc"],
        "game_date_et": d.get("game_date"),
        "season_year": d.get("season_year"),
        "home_team_id": str((d.get("home") or {}).get("team_id")),
        "away_team_id": str((d.get("away") or {}).get("team_id")),
        "starters": starters,
        "box_observed_at_utc": d.get("observed_at_utc"),
    }


# ----------------------------------------------------------------------------- commands


def _season_range(text: str) -> list[int]:
    if "-" in text:
        lo, hi = text.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in text.split(",")]


def cmd_teams(fetcher: nc.Fetcher, out_dir: Path | None = None) -> list[str]:
    store = nc.JsonlStore("teams.jsonl", out_dir)
    if store.key_set():
        return sorted(rec["team_id"] for rec in store.iter_records())
    res = fetcher.get_json(f"{nc.SITE}/teams", params={"limit": 500})
    if res is None:
        nc.log_skip("teams", "list", "fetch_failed", f"{nc.SITE}/teams", out_dir)
        return []
    teams = parse_teams(res[0])
    if len(teams) < 300:  # D1 has ~365; a short list means an odd payload, never guess
        nc.log_skip("teams", "list", f"only_{len(teams)}_teams", f"{nc.SITE}/teams", out_dir)
        return []
    now = nc.utc_now_iso()
    for t in teams:
        store.append(t["team_id"], {**t, "observed_at_utc": now, "source_url": f"{nc.SITE}/teams?limit=500"})
    return sorted(t["team_id"] for t in teams)


def _d1_ids(fetcher: nc.Fetcher, out_dir: Path | None) -> set[str]:
    return set(cmd_teams(fetcher, out_dir))


def _store_roster(
    rosters: nc.JsonlStore, slim: dict[str, Any], season: int, team_id: str, url: str, observed: str
) -> bool:
    is_current = season >= CURRENT_SEASON
    sha = nc.sha256_json(slim)
    knowable = observed if is_current else pit.fmt_utc(pit.season_rollover_knowable_at(season))
    return rosters.append(
        f"{season}|{team_id}|{sha[:16]}",
        {
            "fetch_key": f"{season}|{team_id}",
            "season_year": season,
            "team_id": team_id,
            **{k: slim[k] for k in ("coaches", "athletes")},
            "content_sha256": sha,
            "observed_at_utc": observed,
            "knowable_at_utc": knowable,
            "knowable_basis": "observed_at_utc (live snapshot)" if is_current else "next_season_rollover",
            "coach_basis": "value_at_fetch" if is_current else "end_of_season_value_noisy_see_aba_flag",
            "athlete_attr_basis": "observed_snapshot"
            if is_current
            else "latest_espn_profile_not_as_of_season_membership_partial",
            "source_url": url,
        },
    )


def _fetch_roster(
    fetcher: nc.Fetcher, team_id: str, season: int, out_dir: Path | None
) -> tuple[dict[str, Any], str] | None:
    url = f"{nc.SITE}/teams/{team_id}/roster"
    res = fetcher.get_json(url, params={"season": season})
    full_url = f"{url}?season={season}"
    if res is None:
        nc.log_skip("rosters", f"{season}|{team_id}", "fetch_failed", full_url, out_dir)
        return None
    slim = slim_roster(res[0])
    if slim["season_year"] != season:  # ESPN silently serving another season is an odd payload
        nc.log_skip(
            "rosters", f"{season}|{team_id}", f"season_mismatch_{slim['season_year']}", full_url, out_dir
        )
        return None
    if not slim["coaches"] and not slim["athletes"]:
        nc.log_skip("rosters", f"{season}|{team_id}", "no_coach_no_athletes", full_url, out_dir)
        return None
    return slim, full_url


def cmd_rosters(fetcher: nc.Fetcher, seasons: list[int], out_dir: Path | None = None) -> dict[str, int]:
    teams = sorted(_d1_ids(fetcher, out_dir))
    rosters = nc.JsonlStore("rosters.jsonl", out_dir)
    done = {r["fetch_key"] for r in rosters.iter_records() if "fetch_key" in r}
    skipped = set()
    for k in nc.JsonlStore(nc.SKIPS_FILE, out_dir).key_set():
        parts = k.split("|")
        # permanent skips only: an unreachable fetch is retried on the next run
        if len(parts) == 4 and parts[0] == "rosters" and parts[3] != "fetch_failed":
            skipped.add(f"{parts[1]}|{parts[2]}")
    stats = {"fetched": 0, "new_rows": 0, "already_done": 0}
    for season in sorted(seasons, reverse=True):
        for tid in teams:
            fk = f"{season}|{tid}"
            if fk in done or fk in skipped:
                stats["already_done"] += 1
                continue
            got = _fetch_roster(fetcher, tid, season, out_dir)
            stats["fetched"] += 1
            if got is None:
                continue
            slim, url = got
            if _store_roster(rosters, slim, season, tid, url, nc.utc_now_iso()):
                stats["new_rows"] += 1
    return stats


def cmd_injuries(
    fetcher: nc.Fetcher, days: int = 3, team_endpoint_sample: int = 0, out_dir: Path | None = None
) -> dict[str, Any]:
    """Forward snapshot. One roster call per D1 team playing inside the window carries the roster, status and the
    athlete `injuries` field; the league /injuries feed is read once. An empty injuries list is stored as observed
    empty, which is NOT evidence of health."""
    d1 = _d1_ids(fetcher, out_dir)
    now = datetime.now(UTC)
    window_end = now + timedelta(days=days)
    slate = nc.JsonlStore("slate.jsonl", out_dir)
    today_et = pit.et_date(now)
    events: dict[str, dict[str, Any]] = {}
    for i in range(days + 1):
        d = today_et + timedelta(days=i)
        res = fetcher.get_json(
            f"{nc.SITE}/scoreboard", params={"dates": d.strftime("%Y%m%d"), "groups": 50, "limit": 400}
        )
        if res is None:
            nc.log_skip("injuries", f"scoreboard|{d}", "fetch_failed", None, out_dir)
            continue
        observed = nc.utc_now_iso()
        for ev in parse_scoreboard_events(res[0]):
            if not ev["event_start_utc"]:
                continue
            start = pit.parse_utc(ev["event_start_utc"])
            if ev["status"] == "STATUS_SCHEDULED" and now <= start <= window_end:
                events[ev["event_id"]] = ev
                slate.append(
                    f"{ev['event_id']}|{today_et}",
                    {**ev, "observed_at_utc": observed, "snapshot_date_et": str(today_et)},
                )
    teams = sorted({t for ev in events.values() for t in (ev["home_team_id"], ev["away_team_id"]) if t in d1})
    snap_et = str(today_et)
    inj = nc.JsonlStore("injuries.jsonl", out_dir)
    rosters = nc.JsonlStore("rosters.jsonl", out_dir)
    stats = {
        "window_events": len(events),
        "teams_in_window": len(teams),
        "teams_fetched": 0,
        "players": 0,
        "players_with_injury_entry": 0,
        "league_injury_entries": 0,
        "team_endpoint_entries": 0,
    }
    league = fetcher.get_json(f"{nc.SITE}/injuries")
    if league is None:
        nc.log_skip("injuries", f"league|{snap_et}", "fetch_failed", f"{nc.SITE}/injuries", out_dir)
    else:
        entries = league[0].get("injuries") or []
        stats["league_injury_entries"] = len(entries)
        observed = nc.utc_now_iso()
        inj.append(
            f"league|{snap_et}|{nc.sha256_json(entries)[:16]}",
            {
                "kind": "league_feed",
                "n_entries": len(entries),
                "entries": entries,
                "observed_at_utc": observed,
                "knowable_at_utc": observed,
                "snapshot_date_et": snap_et,
                "source_url": f"{nc.SITE}/injuries",
            },
        )
    for idx, tid in enumerate(teams):
        got = _fetch_roster(fetcher, tid, CURRENT_SEASON, out_dir)
        if got is None:
            continue
        slim, url = got
        observed = nc.utc_now_iso()
        stats["teams_fetched"] += 1
        stats["players"] += len(slim["athletes"])
        n_inj = sum(1 for a in slim["athletes"] if a["injuries"])
        stats["players_with_injury_entry"] += n_inj
        _store_roster(rosters, slim, CURRENT_SEASON, tid, url, observed)
        status_counts: dict[str, int] = {}
        for a in slim["athletes"]:
            status_counts[str(a["status"])] = status_counts.get(str(a["status"]), 0) + 1
        content_sha = nc.sha256_json(injury_content(slim))
        inj.append(
            f"roster_field|{tid}|{snap_et}|{content_sha[:16]}",
            {
                "kind": "roster_injury_field",
                "team_id": tid,
                "n_athletes": len(slim["athletes"]),
                "n_with_injury_entry": n_inj,
                "status_counts": status_counts,
                "injuries": [
                    {"athlete_id": a["athlete_id"], "entries": a["injuries"]}
                    for a in slim["athletes"]
                    if a["injuries"]
                ],
                "content_sha256": content_sha,
                "observed_at_utc": observed,
                "knowable_at_utc": observed,
                "snapshot_date_et": snap_et,
                "source_url": url,
            },
        )
        if idx < team_endpoint_sample:
            turl = f"{nc.SITE}/teams/{tid}/injuries"
            tres = fetcher.get_json(turl)
            if tres is not None:
                body = tres[0] if isinstance(tres[0], (dict, list)) else {}
                ent = body if isinstance(body, list) else (body.get("injuries") or [])
                stats["team_endpoint_entries"] += len(ent)
                tobs = nc.utc_now_iso()
                inj.append(
                    f"team_endpoint|{tid}|{snap_et}|{nc.sha256_json(ent)[:16]}",
                    {
                        "kind": "team_endpoint",
                        "team_id": tid,
                        "n_entries": len(ent),
                        "entries": ent,
                        "observed_at_utc": tobs,
                        "knowable_at_utc": tobs,
                        "snapshot_date_et": snap_et,
                        "source_url": turl,
                    },
                )
    return stats


def cmd_polls(fetcher: nc.Fetcher, seasons: list[int], out_dir: Path | None = None) -> dict[str, int]:
    store = nc.JsonlStore("polls.jsonl", out_dir)
    stats = {"weeks_listed": 0, "new_rows": 0, "already_done": 0, "skipped": 0}
    for season in sorted(seasons, reverse=True):
        for poll_id in POLL_IDS:
            top_url = f"{nc.CORE}/seasons/{season}/rankings/{poll_id}"
            top = fetcher.get_json(top_url)
            if top is None:
                nc.log_skip("polls", f"{season}|{poll_id}", "top_fetch_failed", top_url, out_dir)
                stats["skipped"] += 1
                continue
            for ref in top[0].get("rankings") or []:
                url = (ref.get("$ref") or "").split("?", 1)[0]
                stype, week = nc.ref_id(url, "types"), nc.ref_id(url, "weeks")
                if not (stype and week):
                    continue
                stats["weeks_listed"] += 1
                key = f"{season}|{poll_id}|{stype}|{week}"
                if key in store.key_set():
                    stats["already_done"] += 1
                    continue
                res = fetcher.get_json(url)
                if res is None:
                    nc.log_skip("polls", key, "week_fetch_failed", url, out_dir)
                    stats["skipped"] += 1
                    continue
                row = parse_poll_week(res[0], url)
                if row is None:
                    nc.log_skip("polls", key, "empty_or_odd_payload", url, out_dir)
                    stats["skipped"] += 1
                    continue
                observed = nc.utc_now_iso()
                if store.append(
                    key, {"season_year": season, "season_type": stype, **row, "observed_at_utc": observed}
                ):
                    stats["new_rows"] += 1
    return stats


def cmd_starters_local(out_dir: Path | None = None, root: Path | None = None) -> dict[str, int]:
    """Previous-game starters from local player-box files: 0 requests."""
    store = nc.JsonlStore("game_facts.jsonl", out_dir)
    stats = {"files": 0, "new_rows": 0, "no_starters": 0}
    for path in sorted((root or LOCAL_PLAYER_BOXES).glob("*/*.json")):
        stats["files"] += 1
        facts = local_box_facts(path)
        if facts is None or not facts["starters"]:
            stats["no_starters"] += 1
            nc.log_skip("starters_local", path.stem, "no_starters_or_unreadable", None, out_dir)
            continue
        eid = facts.pop("event_id")
        knowable = pit.fmt_utc(pit.event_fact_knowable_at(facts["event_start_utc"]))
        if store.append(
            f"{eid}|local_player_box",
            {
                "event_id": eid,
                "source": "local_player_box",
                **facts,
                "officials": None,
                "observed_at_utc": nc.utc_now_iso(),
                "knowable_at_utc": knowable,
                "knowable_basis": "event_start+6h (never the box fetch time)",
                "source_url": str(path.relative_to(nc.REPO)).replace("\\", "/")
                if path.is_relative_to(nc.REPO)
                else str(path),
            },
        ):
            stats["new_rows"] += 1
    return stats


def cmd_officials(fetcher: nc.Fetcher, start: str, end: str, out_dir: Path | None = None) -> dict[str, int]:
    d1 = _d1_ids(fetcher, out_dir)
    store = nc.JsonlStore("game_facts.jsonl", out_dir)
    d, last = datetime.fromisoformat(start).date(), datetime.fromisoformat(end).date()
    stats = {
        "scoreboard_days": 0,
        "d1_finals": 0,
        "fetched": 0,
        "new_rows": 0,
        "already_done": 0,
        "no_officials": 0,
    }
    while d <= last:
        day = d
        d += timedelta(days=1)
        res = fetcher.get_json(
            f"{nc.SITE}/scoreboard", params={"dates": day.strftime("%Y%m%d"), "groups": 50, "limit": 400}
        )
        if res is None:
            nc.log_skip("officials", f"scoreboard|{day}", "fetch_failed", None, out_dir)
            continue
        stats["scoreboard_days"] += 1
        finals = [
            e
            for e in parse_scoreboard_events(res[0])
            if e["status"] == "STATUS_FINAL" and e["home_team_id"] in d1 and e["away_team_id"] in d1
        ]
        stats["d1_finals"] += len(finals)
        for ev in finals:
            key = f"{ev['event_id']}|summary"
            if key in store.key_set():
                stats["already_done"] += 1
                continue
            url = f"{nc.SITE}/summary"
            sres = fetcher.get_json(url, params={"event": ev["event_id"]})
            stats["fetched"] += 1
            full_url = f"{url}?event={ev['event_id']}"
            if sres is None:
                nc.log_skip("officials", ev["event_id"], "summary_fetch_failed", full_url, out_dir)
                continue
            facts = parse_summary_facts(sres[0])
            if facts is None:
                nc.log_skip("officials", ev["event_id"], "odd_summary_payload", full_url, out_dir)
                continue
            if not facts["officials"]:
                stats["no_officials"] += 1
                nc.log_skip("officials", ev["event_id"], "no_officials_in_summary", full_url, out_dir)
            if store.append(
                key,
                {
                    "event_id": ev["event_id"],
                    "source": "summary",
                    **facts,
                    "game_date_et": str(pit.et_date(pit.parse_utc(facts["event_start_utc"]))),
                    "summary_sha256": hashlib.sha256(sres[1]).hexdigest(),
                    "observed_at_utc": nc.utc_now_iso(),
                    "knowable_at_utc": pit.fmt_utc(pit.event_fact_knowable_at(facts["event_start_utc"])),
                    "knowable_basis": "event_start+6h (never the summary fetch time)",
                    "source_url": full_url,
                },
            ):
                stats["new_rows"] += 1
    return stats


def cmd_repair_polls(out_dir: Path | None = None) -> dict[str, int]:
    """Recompute knowable_at_utc/basis of stored poll rows from their raw date/lastUpdated fields (0 requests).
    Used after the poll rule was tightened; rewrites polls.jsonl atomically, keeping every other field."""
    store = nc.JsonlStore("polls.jsonl", out_dir)
    rows = list(store.iter_records())
    changed = 0
    for r in rows:
        knowable, basis = pit.poll_knowable_at(r.get("date_utc"), r.get("last_updated_utc"))
        new = pit.fmt_utc(knowable) if knowable else None
        if new != r.get("knowable_at_utc") or basis != r.get("knowable_basis"):
            r["knowable_at_utc"], r["knowable_basis"] = new, basis
            changed += 1
    if changed:
        tmp = store.path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
        tmp.replace(store.path)
    return {"rows": len(rows), "changed": changed}


def cmd_coach_check(fetcher: nc.Fetcher, per_group: int = 20, out_dir: Path | None = None) -> dict[str, Any]:
    """Cross-check stored head coaches against the core API's per-season coaches list. Samples `per_group`
    2023-24 'changed' team-seasons (the season with an unusual excess of changes) and `per_group` other seasons."""
    rosters = [r for r in nc.JsonlStore("rosters.jsonl", out_dir).iter_records() if r["coaches"]]
    by_team: dict[str, dict[int, str]] = {}
    for r in rosters:
        by_team.setdefault(r["team_id"], {})[r["season_year"]] = r["coaches"][0]["coach_id"]
    flags = {(t, s): f for t, m in by_team.items() for s, f in pit.coach_change_flags(m).items()}
    rng = random.Random(261128)
    focus = sorted(k for k, f in flags.items() if k[1] == 2024 and f == "changed")
    other = sorted(k for k, f in flags.items() if k[1] != 2024 and f in ("changed", "same"))
    sample = rng.sample(focus, min(per_group, len(focus))) + rng.sample(other, min(per_group, len(other)))
    store = nc.JsonlStore("coach_check.jsonl", out_dir)
    stats: dict[str, Any] = {
        "checked": 0,
        "agree": 0,
        "disagree": 0,
        "unavailable": 0,
        "focus_2024_agree": 0,
        "focus_2024_n": 0,
    }
    for tid, season in sample:
        key = f"{season}|{tid}"
        url = f"{nc.CORE}/seasons/{season}/teams/{tid}/coaches"
        res = fetcher.get_json(url) if key not in store.key_set() else None
        if key in store.key_set():
            continue
        if res is None:
            stats["unavailable"] += 1
            continue
        ids = sorted(filter(None, (nc.ref_id(i.get("$ref"), "coaches") for i in (res[0].get("items") or []))))
        stored = by_team[tid][season]
        ok = stored in ids
        stats["checked"] += 1
        stats["agree" if ok else "disagree"] += 1
        if season == 2024:
            stats["focus_2024_n"] += 1
            stats["focus_2024_agree"] += ok
        store.append(
            key,
            {
                "season_year": season,
                "team_id": tid,
                "stored_coach_id": stored,
                "core_coach_ids": ids,
                "agrees": ok,
                "flag": flags[(tid, season)],
                "observed_at_utc": nc.utc_now_iso(),
                "source_url": url,
            },
        )
    return stats


# ----------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "command",
        choices=[
            "teams",
            "injuries",
            "rosters",
            "polls",
            "starters-local",
            "officials",
            "repair-polls",
            "coach-check",
        ],
    )
    ap.add_argument("--seasons", default="2018-2027", help="season years, e.g. 2018-2027 (2027 = 2026-27)")
    ap.add_argument("--days", type=int, default=3, help="injuries: look-ahead window in days")
    ap.add_argument(
        "--team-endpoint-sample",
        type=int,
        default=0,
        help="injuries: also hit /teams/{id}/injuries for N teams",
    )
    ap.add_argument("--start", help="officials: first Eastern date YYYY-MM-DD")
    ap.add_argument("--end", help="officials: last Eastern date YYYY-MM-DD")
    ap.add_argument("--max-requests", type=int, default=nc.DEFAULT_MAX_REQUESTS)
    ap.add_argument("--delay", type=float, default=nc.DEFAULT_DELAY_S)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    fetcher = nc.Fetcher(max_requests=args.max_requests, delay_s=args.delay)
    stats: dict[str, Any] = {}
    try:
        if args.command == "teams":
            stats = {"teams": len(cmd_teams(fetcher))}
        elif args.command == "injuries":
            stats = cmd_injuries(fetcher, args.days, args.team_endpoint_sample)
        elif args.command == "rosters":
            stats = cmd_rosters(fetcher, _season_range(args.seasons))
        elif args.command == "polls":
            stats = cmd_polls(fetcher, _season_range(args.seasons))
        elif args.command == "repair-polls":
            stats = cmd_repair_polls()
        elif args.command == "coach-check":
            stats = cmd_coach_check(fetcher)
        elif args.command == "starters-local":
            stats = cmd_starters_local()
        elif args.command == "officials":
            if not (args.start and args.end):
                ap.error("officials needs --start and --end")
            stats = cmd_officials(fetcher, args.start, args.end)
    except nc.BudgetExhausted as exc:
        stats = {"stopped": str(exc)}
        _logger.warning("budget exhausted: re-run the same command to resume")
    finally:
        nc.log_run(args.command, fetcher, {"stats": stats})
        fetcher.close()
    print(json.dumps({"command": args.command, "requests": fetcher.requests, "stats": stats}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
