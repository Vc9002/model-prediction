"""Made-up baseball games for the forward test's tests. No real player, team or result."""

from __future__ import annotations

import random
from datetime import date, timedelta

TEAMS = tuple(range(101, 109))
SEASONS = ((2024, 75), (2025, 20), (2026, 10))


def _batting_line(rng: random.Random) -> dict:
    line = dict.fromkeys(("strikeOuts", "baseOnBalls", "hitByPitch", "homeRuns", "hits"), 0)
    line["plateAppearances"] = rng.choice((3, 4, 4, 5))
    for _ in range(line["plateAppearances"]):
        roll = rng.random()
        if roll < 0.22:
            line["strikeOuts"] += 1
        elif roll < 0.30:
            line["baseOnBalls"] += 1
        elif roll < 0.31:
            line["hitByPitch"] += 1
        elif roll < 0.34:
            line["homeRuns"] += 1
            line["hits"] += 1
        elif roll < 0.54:
            line["hits"] += 1
    return line


def _pitching_line(rng: random.Random, batters: int, innings: str) -> dict:
    chances = {"strikeOuts": 0.22, "baseOnBalls": 0.08, "hitByPitch": 0.01, "homeRuns": 0.03}
    chances |= {"hits": 0.23, "earnedRuns": 0.11}
    line = {key: sum(rng.random() < chance for _ in range(batters)) for key, chance in chances.items()}
    return {"inningsPitched": innings, "battersFaced": batters, **line}


def starters(team: int) -> list[int]:
    return [team * 100 + 50 + i for i in range(5)]


def _side(rng: random.Random, team: int, turn: int, runs: int) -> dict:
    relievers = [team * 100 + 60 + i for i in range(7)]
    starter = starters(team)[turn % 5]
    if rng.random() < 0.08:  # a spot start by a reliever
        starter = rng.choice(relievers)
    relief = rng.sample([p for p in relievers if p != starter], rng.choice((2, 3)))
    hitters = [team * 100 + i for i in range(14)]
    order = rng.sample(hitters[:11], 8) + [rng.choice(hitters[11:])]
    players = [{"player_id": pid, "batting": _batting_line(rng), "pitching": {}} for pid in order]
    innings = rng.choice(("4.1", "5.0", "5.2", "6.0"))
    pitched = _pitching_line(rng, rng.randint(18, 26), innings)
    players.append({"player_id": starter, "batting": {}, "pitching": pitched})
    players += [{"player_id": p, "batting": {}, "pitching": _pitching_line(rng, 4, "1.0")} for p in relief]
    return {
        "team_id": team,
        "runs": runs,
        "pitcher_order": [starter, *relief],
        "batting_order": order,
        "players": players,
    }


def rows(seed: int = 1) -> list[dict]:
    """Box rows in the design file's layout: four games a day."""
    rng = random.Random(seed)
    out: list[dict] = []
    pk = 700000
    for season, length in SEASONS:
        for turn in range(length):
            day = date(season, 4, 1) + timedelta(days=turn)
            teams = rng.sample(TEAMS, len(TEAMS))
            for home, away in zip(teams[::2], teams[1::2], strict=True):
                pk += 1
                home_runs, away_runs = rng.randint(0, 9), rng.randint(0, 8)
                home_runs += home_runs == away_runs
                out.append(
                    {
                        "game_pk": pk,
                        "game_start_utc": f"{day.isoformat()}T23:05:00Z",
                        "venue_id": home + 1000,
                        "status": "Final",
                        "home": _side(rng, home, turn, home_runs),
                        "away": _side(rng, away, turn, away_runs),
                    }
                )
    return out


def slate() -> list[dict]:
    """The morning after the last made-up date: four games, every starter named."""
    day = date(2026, 4, 1) + timedelta(days=SEASONS[-1][1])
    return [
        {
            "game_pk": 900001 + i,
            "game_start_utc": f"{day.isoformat()}T23:05:00Z",
            "venue_id": home + 1000,
            "home_team_id": home,
            "away_team_id": home + 1,
            "home_starter": starters(home)[0],
            "away_starter": starters(home + 1)[0],
        }
        for i, home in enumerate(TEAMS[::2])
    ]
