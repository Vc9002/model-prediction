"""Point-in-time candidate features for the NBA moneyline challengers (research only).

Every value for a game on Eastern date D is computed from games on dates strictly before D, the
same day-level cut validation.build_walk_forward_rows uses (it rebuilds its state from prior
dates only). Nothing here reads a game's own score before emitting that game's features.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")
SKIP_SEASON_TYPES = {"preseason", "all-star", "exhibition"}
SKIP_COMPETITIONS = {"ALLSTAR", "EXHIBITION"}

# ESPN team id -> (lat, lon, UTC offset). Same table as scripts/research/nba_shooting_swings.
TEAM_LOC: dict[str, tuple[float, float, int]] = {
    "1": (33.76, -84.40, -5),
    "2": (42.37, -71.06, -5),
    "3": (29.95, -90.08, -6),
    "4": (41.88, -87.67, -6),
    "5": (41.50, -81.69, -5),
    "6": (32.79, -96.81, -6),
    "7": (39.75, -105.01, -7),
    "8": (42.34, -83.06, -5),
    "9": (37.77, -122.39, -8),
    "10": (29.75, -95.36, -6),
    "11": (39.76, -86.16, -5),
    "12": (34.04, -118.27, -8),
    "13": (34.04, -118.27, -8),
    "14": (25.78, -80.19, -5),
    "15": (43.04, -87.92, -6),
    "16": (44.98, -93.28, -6),
    "17": (40.68, -73.97, -5),
    "18": (40.75, -73.99, -5),
    "19": (28.54, -81.38, -5),
    "20": (39.90, -75.17, -5),
    "21": (33.45, -112.07, -7),
    "22": (45.53, -122.67, -8),
    "23": (38.58, -121.50, -8),
    "24": (29.43, -98.44, -6),
    "25": (35.46, -97.52, -6),
    "26": (40.77, -111.90, -7),
    "27": (38.90, -77.02, -5),
    "28": (43.64, -79.38, -5),
    "29": (35.14, -90.05, -6),
    "30": (35.23, -80.84, -5),
}


def parse_start(text: str) -> datetime:
    return datetime.fromisoformat(str(text))


def load_games(path: Path) -> list[dict[str, Any]]:
    """Completed NBA games with the same exclusions FeatureStore.load_games applies, keyed by team id."""
    seen: set[str] = set()
    games = []
    # Read here, not through the sibling ``common`` module, so this file imports on its own.
    for raw in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()):
        event_id = str(raw["event_id"])
        if event_id in seen:
            continue
        seen.add(event_id)
        if str(raw.get("season_type") or "unknown") in SKIP_SEASON_TYPES:
            continue
        if str(raw.get("competition_type")) in SKIP_COMPETITIONS:
            continue
        start = parse_start(raw["event_start_utc"])
        games.append(
            {
                "event_id": event_id,
                "start": start,
                "date": start.astimezone(EASTERN).date().isoformat(),
                "home": str(raw["home_team_id"]),
                "away": str(raw["away_team_id"]),
                "home_score": int(raw["home_score"]),
                "away_score": int(raw["away_score"]),
            }
        )
    games.sort(key=lambda g: (g["start"], g["event_id"]))
    return games


def _by_date(games: Sequence[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for game in games:
        grouped[game["date"]].append(game)
    return [(day, grouped[day]) for day in sorted(grouped)]


def elo_walk(
    games: Sequence[dict[str, Any]],
    *,
    k: float = 20.0,
    home_advantage: float = 70.0,
    offseason_regression: float = 0.35,
    gap_days: int = 90,
    split_shrink: float | None = None,
) -> dict[str, dict[str, float]]:
    """Incremental twin of features/elo_ratings.build_elo, emitting pregame values per event.

    Ratings move once per completed date, so every game of a date sees the same prior-date state,
    exactly as the per-day rebuild in build_walk_forward_rows does. The offseason regression fires
    when the first game after a gap is applied (not before it is predicted), also as build_elo
    does; the first date of a season is therefore predicted from unregressed ratings.

    ``split_shrink`` adds a per-team home/road split: the shrunk mean of (result - Elo expectation)
    over the team's prior home games minus the same over its prior road games.
    """
    ratings: dict[str, float] = {}
    home_resid: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    road_resid: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    last_start: datetime | None = None
    out: dict[str, dict[str, float]] = {}

    def expected(home: str, away: str) -> float:
        gap = ratings.get(home, 1500.0) + home_advantage - ratings.get(away, 1500.0)
        return 1.0 / (1.0 + 10.0 ** (-gap / 400.0))

    def split(team: str) -> float:
        assert split_shrink is not None
        h, r = home_resid[team], road_resid[team]
        return h[0] / (h[1] + split_shrink) - r[0] / (r[1] + split_shrink)

    for _day, day_games in _by_date(games):
        for game in day_games:
            record = {"p": expected(game["home"], game["away"])}
            if split_shrink is not None:
                record["split_home_team"] = split(game["home"])
                record["split_away_team"] = split(game["away"])
            out[game["event_id"]] = record
        for game in day_games:
            if (
                last_start is not None
                and (game["start"] - last_start).days > gap_days
                and offseason_regression > 0
            ):
                for team, value in ratings.items():
                    ratings[team] = 1500.0 * offseason_regression + value * (1 - offseason_regression)
            home, away = game["home"], game["away"]
            if game["home_score"] == game["away_score"]:
                outcome = 0.5
            else:
                outcome = 1.0 if game["home_score"] > game["away_score"] else 0.0
            p = expected(home, away)
            rating_gap = ratings.get(home, 1500.0) + home_advantage - ratings.get(away, 1500.0)
            winner_gap = rating_gap if outcome >= 0.5 else -rating_gap
            margin = abs(game["home_score"] - game["away_score"])
            multiplier = math.log(max(margin, 1) + 1) * (2.2 / (winner_gap * 0.001 + 2.2))
            delta = k * multiplier * (outcome - p)
            ratings[home] = ratings.get(home, 1500.0) + delta
            ratings[away] = ratings.get(away, 1500.0) - delta
            home_resid[home][0] += outcome - p
            home_resid[home][1] += 1
            road_resid[away][0] += (1 - outcome) - (1 - p)
            road_resid[away][1] += 1
            last_start = game["start"]
    return out


def margin_rating_walk(
    games: Sequence[dict[str, Any]],
    *,
    alpha: float,
    offseason_regression: float = 0.35,
    gap_days: int = 90,
) -> dict[str, float]:
    """Opponent-adjusted, exponentially decayed point-margin rating; returns the pregame expected
    home margin in points (home rating - away rating + the running league home margin)."""
    ratings: dict[str, float] = defaultdict(float)
    home_edge_sum, home_edge_n = 0.0, 0
    last_start: datetime | None = None
    out: dict[str, float] = {}
    for _day, day_games in _by_date(games):
        home_edge = home_edge_sum / home_edge_n if home_edge_n >= 100 else 2.0
        for game in day_games:
            out[game["event_id"]] = ratings[game["home"]] - ratings[game["away"]] + home_edge
        for game in day_games:
            if last_start is not None and (game["start"] - last_start).days > gap_days:
                for team in ratings:
                    ratings[team] *= 1 - offseason_regression
            margin = game["home_score"] - game["away_score"]
            error = margin - (ratings[game["home"]] - ratings[game["away"]] + home_edge)
            ratings[game["home"]] += alpha * error
            ratings[game["away"]] -= alpha * error
            home_edge_sum += margin
            home_edge_n += 1
            last_start = game["start"]
    return out


def haversine_miles(a: tuple[float, float, int], b: tuple[float, float, int]) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 3959.0 * 2 * math.asin(math.sqrt(h))


def schedule_walk(games: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Rest, back-to-back, density and travel per side, from each team's earlier games only.

    Venue is taken as the home team's city (neutral-site games are not corrected). A team with no
    earlier game, or whose last game is more than 10 days back, gets neutral values.
    """
    last: dict[str, tuple[datetime, str]] = {}
    starts: dict[str, list[datetime]] = defaultdict(list)
    out: dict[str, dict[str, float]] = {}
    for game in games:
        record: dict[str, float] = {}
        venue = game["home"]
        for side, team in (("h", game["home"]), ("a", game["away"])):
            previous = last.get(team)
            prior = [s for s in starts[team] if s < game["start"]]
            day = game["start"].astimezone(EASTERN).date()
            rest_days = 3
            miles = 0.0
            tz_shift = 0.0
            if previous is not None and previous[0] < game["start"]:
                gap = (day - previous[0].astimezone(EASTERN).date()).days
                rest_days = min(gap - 1, 3) if gap >= 1 else 0
                if gap <= 10 and venue in TEAM_LOC and previous[1] in TEAM_LOC:
                    miles = haversine_miles(TEAM_LOC[previous[1]], TEAM_LOC[venue])
                    tz_shift = float(TEAM_LOC[venue][2] - TEAM_LOC[previous[1]][2])
            record[f"rest_{side}"] = float(rest_days)
            record[f"b2b_{side}"] = float(rest_days == 0 and previous is not None)
            record[f"g4in6_{side}"] = float(
                sum(s >= game["start"] - timedelta(days=5, hours=12) for s in prior) >= 3
            )
            record[f"miles_{side}"] = miles / 1000.0
            record[f"tz_{side}"] = tz_shift
        out[game["event_id"]] = record
        # Same-day ordering is by scheduled start, which is known before either game is played.
        for team in (game["home"], game["away"]):
            last[team] = (game["start"], venue)
            starts[team].append(game["start"])
    return out
