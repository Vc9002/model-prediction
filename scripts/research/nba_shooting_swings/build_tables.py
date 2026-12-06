"""Build team-game, player-game and shot-zone tables for the NBA shooting-swings study.

Research only. Reads ESPN summary payloads already on disk:
  * data/research/nba_v10/games/espn_boxscores + espn_plays   (2016-17 .. 2023-24)
  * data/availability/nba/espn_boxscores                      (2024-01 .. 2026-11 live captures)
and writes derived tables ONLY under
  E:/model-prediction-runtime/research/nba_shooting_swings/

Nothing is fetched. Post-game box facts are stored with their ET game date; the feature
builder (features.py) only lets a game inform decisions on strictly later ET dates.

Run:  python scripts/research/nba_shooting_swings/build_tables.py
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from model_prediction.data_sources.nba_backfill_box import parse_player_rows, parse_team_rows

ET = ZoneInfo("America/New_York")
OUT = Path("E:/model-prediction-runtime/research/nba_shooting_swings")
OLD = ROOT / "data/research/nba_v10/games"
LIVE = ROOT / "data/availability/nba/espn_boxscores"
SEASON_TYPE = {2: "regular-season", 3: "post-season", 5: "play-in-season"}
_DIST = re.compile(r"(\d+)-foot")
RIM_TYPES = ("layup", "dunk", "tip")


def zone_counts(plays: list[dict], home_id: str, away_id: str) -> dict[str, dict[str, float]]:
    """Per team: rim / mid / three attempts and makes from play-by-play text and type."""
    out = {
        t: {k: 0.0 for k in ("rim_a", "rim_m", "mid_a", "mid_m", "three_a", "three_m")}
        for t in (home_id, away_id)
    }
    for p in plays or []:
        if not isinstance(p, dict) or not p.get("shootingPlay"):
            continue
        pts = p.get("pointsAttempted")
        team = str((p.get("team") or {}).get("id"))
        if pts not in (2, 3) or team not in out:
            continue
        made = 1.0 if p.get("scoringPlay") else 0.0
        if pts == 3:
            zone = "three"
        else:
            kind = ((p.get("type") or {}).get("text") or "").lower()
            m = _DIST.search(p.get("text") or "")
            near = (m is not None and int(m.group(1)) <= 4) or any(k in kind for k in RIM_TYPES)
            zone = "rim" if near else "mid"
        out[team][f"{zone}_a"] += 1
        out[team][f"{zone}_m"] += made
    return out


def event_rows(event_id: str, payload: dict, plays: list[dict] | None):
    header = payload.get("header") or {}
    comp = (header.get("competitions") or [{}])[0]
    if (comp.get("status") or {}).get("type", {}).get("name") != "STATUS_FINAL":
        return None
    stype = SEASON_TYPE.get((header.get("season") or {}).get("type"))
    if stype is None:
        return None
    start = datetime.fromisoformat(comp["date"])
    teams = parse_team_rows(payload, event_id)
    players = parse_player_rows(payload, event_id)
    by_side = {t["home_away"]: t for t in teams}
    if set(by_side) != {"home", "away"} or any(t.get("points") is None for t in teams):
        return None
    if any(t.get("fieldGoalsAttempted") is None for t in teams):
        return None
    zones = zone_counts(
        plays or payload.get("plays") or [], by_side["home"]["team_id"], by_side["away"]["team_id"]
    )
    game = {
        "event_id": event_id,
        "date": start.astimezone(ET).date().isoformat(),
        "start_utc": start.strftime("%Y-%m-%dT%H:%MZ"),
        "season_year": (header.get("season") or {}).get("year"),
        "season_type": stype,
        "home_id": by_side["home"]["team_id"],
        "away_id": by_side["away"]["team_id"],
        "home_name": by_side["home"]["team"],
        "away_name": by_side["away"]["team"],
        "neutral": bool(comp.get("neutralSite")),
    }
    trows = []
    for side, other in (("home", "away"), ("away", "home")):
        t = by_side[side]
        z = zones[t["team_id"]]
        trows.append(
            {
                "event_id": event_id,
                "side": side,
                "team_id": t["team_id"],
                "opp_id": by_side[other]["team_id"],
                "pts": t["points"],
                "fgm": t["fieldGoalsMade"],
                "fga": t["fieldGoalsAttempted"],
                "fg3m": t["threePointFieldGoalsMade"],
                "fg3a": t["threePointFieldGoalsAttempted"],
                "ftm": t["freeThrowsMade"],
                "fta": t["freeThrowsAttempted"],
                "oreb": t.get("offensiveRebounds"),
                "dreb": t.get("defensiveRebounds"),
                "tov": t.get("totalTurnovers", t.get("turnovers")),
                "ast": t.get("assists"),
                "minutes_team": sum(p["minutes"] for p in players if p["team_id"] == t["team_id"]),
                **z,
            }
        )
    prow = [
        {
            "event_id": event_id,
            "team_id": p["team_id"],
            "pid": p["player_id"],
            "name": p["name"],
            "min": p["minutes"],
            "start": int(p["starter"]),
            "dnp": int(p["did_not_play"] or p["minutes"] <= 0),
            "pts": p["points"],
            "fgm": p["fgm"],
            "fga": p["fga"],
            "fg3m": p["fg3m"],
            "fg3a": p["fg3a"],
            "ftm": p["ftm"],
            "fta": p["fta"],
            "pm": p["plus_minus"],
            "oreb": p["oreb"],
            "tov": p["turnovers"],
        }
        for p in players
    ]
    return game, trows, prow


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    games, teams, players = [], [], []
    skipped = {"nonfinal_or_pre": 0, "dup": 0}
    sources = [(OLD / "espn_boxscores", OLD / "espn_plays", "old"), (LIVE, None, "live")]
    for box_dir, plays_dir, label in sources:
        files = sorted(box_dir.glob("*.json"))
        for i, f in enumerate(files):
            ev = f.stem
            if ev in seen:
                skipped["dup"] += 1
                continue
            d = json.loads(f.read_text(encoding="utf-8"))
            plays = None
            if plays_dir is not None:
                pf = plays_dir / f"{ev}.json.gz"
                if pf.exists():
                    with gzip.open(pf, "rt", encoding="utf-8") as ph:
                        plays = json.loads(ph.read()).get("plays")
            res = event_rows(ev, d["payload"], plays)
            if res is None:
                skipped["nonfinal_or_pre"] += 1
                continue
            g, t, p = res
            g["source"] = label
            seen.add(ev)
            games.append(g)
            teams.extend(t)
            players.extend(p)
            if i % 2000 == 0:
                print(label, i, len(files), flush=True)
    games.sort(key=lambda g: (g["start_utc"], g["event_id"]))
    with open(OUT / "games.jsonl", "w", encoding="utf-8") as h:
        for g in games:
            h.write(json.dumps(g) + "\n")
    with open(OUT / "team_games.jsonl", "w", encoding="utf-8") as h:
        for t in teams:
            h.write(json.dumps(t) + "\n")
    with gzip.open(OUT / "player_games.jsonl.gz", "wt", encoding="utf-8") as h:
        for p in players:
            h.write(json.dumps(p) + "\n")
    print({"games": len(games), "team_rows": len(teams), "player_rows": len(players), **skipped})


if __name__ == "__main__":
    main()
