"""The parts of the new model that do not depend on the 24 settings (plan 5.3, 5.4, 5.7).

One walk over the dates. Every game on a date is described from the state built
from games known on earlier dates; only then are that date's games added.
Forecast games arrive as SlateGame, which holds nothing known after first pitch
except the starter ids that version P is given.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date

from .loader import Batting, Game

PARK_DAYS = 1095
PARK_PRIOR_GAMES = 60
LINEUP_GAMES = 10
BULLPEN_GAMES = 13
STARTER_GAMES = 10
XBF_STARTS = 10
BAT_ONLY_NEEDED = 5
MADE_UP_CASES = 20.0
MADE_UP_RATE = 0.20


@dataclass(frozen=True, slots=True)
class SlateGame:
    pk: int
    season: int
    date: date
    venue: str
    innings: int
    home: int
    away: int
    home_starter: int | None
    away_starter: int | None


def slate_of(game: Game) -> SlateGame:
    return SlateGame(
        game.pk,
        game.season,
        game.date,
        game.venue,
        game.innings,
        game.home.team,
        game.away.team,
        game.home.starter,
        game.away.starter,
    )


@dataclass(slots=True)
class SideContext:
    team: int
    lineup: tuple[tuple[int, float], ...]  # (hitter, share of team PA)
    bullpen: tuple[tuple[int, float], ...]  # (reliever, batters faced)
    candidates: tuple[tuple[int, float], ...]  # (pitcher, chance of starting)
    unknown: float
    starter_bf: dict[int, tuple[int, int]]  # pitcher -> (BF, starts) over the last 10 starts


@dataclass(slots=True)
class GameContext:
    game: SlateGame
    home: SideContext
    away: SideContext
    park: tuple[float, float]  # (home runs, other hits)


@dataclass(slots=True)
class AppliedGame:
    game: Game
    park: tuple[float, float]
    batting: tuple[tuple[tuple[int, Batting], ...], tuple[tuple[int, Batting], ...]]  # home, away
    starter_was_candidate: tuple[bool, bool]
    outside_pa: int
    total_pa: int


@dataclass(slots=True)
class Day:
    date: date
    playing_date: int  # 1 for the era's first date
    games: list[GameContext]
    applied: list[AppliedGame]


def rest_bucket(days: int) -> int:
    if days <= 3:
        return 0
    if days <= 7:
        return days - 3
    if days <= 9:
        return 5
    return 6 if days <= 14 else 7


class _State:
    def __init__(self) -> None:
        self.games: dict[int, deque] = {}  # team -> (hitters, relievers) of recent games
        self.starters: dict[int, deque] = {}
        self.latest_team: dict[int, int] = {}
        self.last_start: dict[int, int] = {}
        self.start_bf: dict[int, deque] = {}
        self.bat_only: dict[int, int] = {}
        self.cases = [0] * 8
        self.started = [0] * 8
        self.starts = 0
        self.noncandidate_starts = 0
        self.park_rows: dict[int, deque] = {}

    def candidates(self, team: int, day: int) -> tuple[tuple[tuple[int, float], ...], float]:
        pool = sorted(
            {p for p in self.starters.get(team, ()) if self.latest_team.get(p) == team},
        )
        unknown = self.noncandidate_starts / self.starts if self.starts else 1.0
        if not pool:
            return (), 1.0
        weights = []
        for pitcher in pool:
            bucket = rest_bucket(day - self.last_start[pitcher])
            weights.append(
                (self.started[bucket] + MADE_UP_CASES * MADE_UP_RATE) / (self.cases[bucket] + MADE_UP_CASES)
            )
        total = sum(weights)
        chances = tuple((p, (1.0 - unknown) * w / total) for p, w in zip(pool, weights, strict=True))
        return chances, unknown

    def lineup(self, team: int) -> tuple[tuple[int, float], ...]:
        plate: dict[int, int] = {}
        for hitters, _ in list(self.games.get(team, ()))[-LINEUP_GAMES:]:
            for pid, pa in hitters:
                plate[pid] = plate.get(pid, 0) + pa
        kept = [(p, n) for p, n in sorted(plate.items()) if self.latest_team.get(p) == team]
        total = sum(n for _, n in kept)
        return tuple((p, n / total) for p, n in kept) if total else ()

    def bullpen(self, team: int) -> tuple[tuple[int, float], ...]:
        faced: dict[int, int] = {}
        for _, relievers in self.games.get(team, ()):
            for pid, bf in relievers:
                faced[pid] = faced.get(pid, 0) + bf
        return tuple((p, float(n)) for p, n in sorted(faced.items()) if n and self.latest_team.get(p) == team)

    def side(self, team: int, starter: int | None, day: int) -> SideContext:
        candidates, unknown = self.candidates(team, day)
        wanted = [p for p, _ in candidates] + ([starter] if starter is not None else [])
        starter_bf = {p: (sum(self.start_bf.get(p, ())), len(self.start_bf.get(p, ()))) for p in wanted}
        return SideContext(team, self.lineup(team), self.bullpen(team), candidates, unknown, starter_bf)

    def park(self, club: int, venue: str, day: int) -> tuple[float, float]:
        rows = self.park_rows.get(club)
        if not rows:
            return 1.0, 1.0
        while rows and day - rows[0][0] > PARK_DAYS:
            rows.popleft()
        home = [0, 0, 0, 0]  # HR, contact, other hits, balls in play
        road = [0, 0, 0, 0]
        games = 0
        for _, at_home, at_venue, totals in rows:
            if at_home and at_venue == venue:
                games += 1
                target = home
            elif not at_home:
                target = road
            else:
                continue
            for i in range(4):
                target[i] += totals[i]
        out = []
        for top, bottom in ((0, 1), (2, 3)):
            if not games or not home[bottom] or not road[top] or not road[bottom]:
                out.append(1.0)
                continue
            ratio = (home[top] / home[bottom]) / (road[top] / road[bottom])
            out.append(1.0 + games / (games + PARK_PRIOR_GAMES) * (ratio - 1.0))
        return out[0], out[1]

    def counted_batting(self, game: Game, side_name: str) -> tuple[tuple[int, Batting], ...]:
        side = getattr(game, side_name)
        return tuple(
            (p.pid, p.batting)
            for p in side.players
            if p.batting is not None
            and p.batting.pa > 0
            and (p.pitching is None or self.bat_only.get(p.pid, 0) >= BAT_ONLY_NEEDED)
        )

    def apply(self, applied: AppliedGame, day: int, sides: dict[int, SideContext]) -> None:
        game = applied.game
        totals = [0, 0, 0, 0]
        for index, side in enumerate((game.home, game.away)):
            relievers = []
            for player in side.players:
                line = player.pitching
                if player.batting is not None and player.batting.pa > 0 and line is None:
                    self.bat_only[player.pid] = self.bat_only.get(player.pid, 0) + 1
                if player.batting is not None or line is not None:
                    self.latest_team[player.pid] = side.team
                if line is None:
                    continue
                contact = line.bf - line.k - line.bb - line.hbp
                totals[0] += line.hr
                totals[1] += contact
                totals[2] += line.hits - line.hr
                totals[3] += contact - line.hr
                if player.pid == side.starter:
                    self.start_bf.setdefault(player.pid, deque(maxlen=XBF_STARTS)).append(line.bf)
                else:
                    relievers.append((player.pid, line.bf))
            hitters = tuple((pid, b.pa) for pid, b in applied.batting[index])
            self.games.setdefault(side.team, deque(maxlen=BULLPEN_GAMES)).append((hitters, tuple(relievers)))

            context = sides[side.team]
            for pitcher, _ in context.candidates:
                bucket = rest_bucket(day - self.last_start[pitcher])
                self.cases[bucket] += 1
                self.started[bucket] += pitcher == side.starter
            self.starts += 1
            self.noncandidate_starts += not applied.starter_was_candidate[index]
        for side in (game.home, game.away):
            self.starters.setdefault(side.team, deque(maxlen=STARTER_GAMES)).append(side.starter)
            self.last_start[side.starter] = day
        for side, at_home in ((game.home, True), (game.away, False)):
            self.park_rows.setdefault(side.team, deque()).append((day, at_home, game.venue, tuple(totals)))


def build_days(history: list[Game], slate: list[SlateGame]) -> list[Day]:
    known: dict[date, list[Game]] = {}
    for game in sorted(history, key=lambda g: (g.known, g.start_utc, g.pk)):
        known.setdefault(game.known, []).append(game)
    forecast: dict[date, list[SlateGame]] = {}
    for game in sorted(slate, key=lambda g: (g.date, g.pk)):
        forecast.setdefault(game.date, []).append(game)

    state = _State()
    days = []
    for number, today in enumerate(sorted(set(known) | set(forecast)), start=1):
        day = today.toordinal()
        contexts = [
            GameContext(
                game,
                state.side(game.home, game.home_starter, day),
                state.side(game.away, game.away_starter, day),
                state.park(game.home, game.venue, day),
            )
            for game in forecast.get(today, [])
        ]
        applied = []
        before: dict[int, SideContext] = {}
        for game in known.get(today, []):
            for side in (game.home, game.away):
                if side.team not in before:
                    before[side.team] = state.side(side.team, None, day)
            expected = [{p for p, _ in before[s.team].lineup} for s in (game.home, game.away)]
            batting = (state.counted_batting(game, "home"), state.counted_batting(game, "away"))
            applied.append(
                AppliedGame(
                    game,
                    state.park(game.home.team, game.venue, day),
                    batting,
                    tuple(  # type: ignore[arg-type]
                        s.starter in {p for p, _ in before[s.team].candidates} for s in (game.home, game.away)
                    ),
                    sum(b.pa for i in (0, 1) for p, b in batting[i] if p not in expected[i]),
                    sum(b.pa for i in (0, 1) for _, b in batting[i]),
                )
            )
        days.append(Day(today, number, contexts, applied))
        for item in applied:
            state.apply(item, day, before)
    return days
