"""The new model: decayed rates, player indexes and BaseRuns (plan 5.1, 5.2, 5.5).

Sums are plain running floats over only the people in the game, so deleting
later games cannot change a single bit of an earlier date's numbers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import log

from . import env
from .context import AppliedGame, Day, GameContext, SideContext

HITTER_CONSTANTS = (60.0, 120.0, 120.0, 800.0)  # strikeouts, walks, home runs, other hits
PITCHER_CONSTANTS = (70.0, 170.0, 1000.0, 2000.0)
FIELD_CONSTANT = 1500.0
FIELD_HALF_LIFE = 365.0
UNKNOWN_DAYS = 365
ONES = (1.0, 1.0, 1.0, 1.0)
VARIANTS = ("S", "P", "S_hit_avg", "S_pit_avg", "P_hit_avg", "P_pit_avg")
STARTER, RELIEF = 0, 1
# League pitching columns.
BF, K, W, CONTACT, HR, IN_PLAY, HITS = range(7)


@dataclass(frozen=True)
class Settings:
    s: float
    pitcher_half_life: float
    hitter_half_life: float
    league_half_life: float


class ChanceRange(RuntimeError):
    pass


def base_runs(k: float, w: float, hr: float, h: float, o: float) -> float:
    a = w + h
    tb = 1.27 * h + 4.0 * hr
    c = k + o
    b = 1.02 * (1.4 * tb - 0.6 * (h + hr) - 3.0 * hr + 0.1 * w)
    return 27.0 * (a * b / (b + c) + hr) / c


def self_test() -> None:
    if round(base_runs(0.222, 0.095, 0.030, 0.188, 0.465), 2) != 4.53:
        raise RuntimeError("BaseRuns self-test did not give 4.53")


class League:
    """Plan 5.1: weights fall by half every `half_life` league playing dates."""

    def __init__(self, half_life: float) -> None:
        self.decay = 2.0 ** (-1.0 / half_life)
        self.role = [[0.0] * 7, [0.0] * 7]
        self.runs = 0.0
        self.units = 0.0  # team-games in nine-inning units
        self.team_games = 0.0
        # For the comparison's league values: starters' walks without hit batters, earned runs and outs.
        self.starter_walks = 0.0
        self.earned = [0.0, 0.0]
        self.outs = [0.0, 0.0]

    def next_date(self) -> None:
        for row in self.role:
            for i in range(7):
                row[i] *= self.decay
        self.runs *= self.decay
        self.units *= self.decay
        self.team_games *= self.decay
        self.starter_walks *= self.decay
        for i in (0, 1):
            self.earned[i] *= self.decay
            self.outs[i] *= self.decay

    def add(self, applied: AppliedGame) -> None:
        game = applied.game
        for side in (game.home, game.away):
            self.runs += side.runs
            self.units += game.innings / 9.0
            self.team_games += 1.0
            for player in side.players:
                line = player.pitching
                if line is None:
                    continue
                role = STARTER if player.pid == side.starter else RELIEF
                contact = line.bf - line.k - line.bb - line.hbp
                row = self.role[role]
                row[BF] += line.bf
                row[K] += line.k
                row[W] += line.bb + line.hbp
                row[CONTACT] += contact
                row[HR] += line.hr
                row[IN_PLAY] += contact - line.hr
                row[HITS] += line.hits - line.hr
                if role == STARTER:
                    self.starter_walks += line.bb
                self.earned[role] += line.er
                whole, _, extra = line.ip.partition(".")
                self.outs[role] += 3 * int(whole) + int(extra or 0)

    @property
    def ready(self) -> bool:
        return self.units > 0 and all(row[IN_PLAY] > 0 for row in self.role)

    @staticmethod
    def _rates(row: list[float]) -> tuple[float, float, float, float]:
        return row[K] / row[BF], row[W] / row[BF], row[HR] / row[CONTACT], row[HITS] / row[IN_PLAY]

    def rates(self) -> tuple[tuple, tuple, tuple]:
        """(all, starters, relievers)."""
        total = [a + b for a, b in zip(*self.role, strict=True)]
        return self._rates(total), self._rates(self.role[STARTER]), self._rates(self.role[RELIEF])

    def runs_per_team(self) -> float:
        return self.runs / self.units

    def starter_bf(self) -> float:
        return self.role[STARTER][BF] / self.team_games

    def team_bf(self) -> float:
        return (self.role[STARTER][BF] + self.role[RELIEF][BF]) / self.team_games


class _Players:
    """Plan 5.2: decayed counts and expected counts, half-life in days."""

    def __init__(self, half_life: float, constants: tuple, s: float) -> None:
        self.half_life = half_life
        self.weights = tuple(s * c for c in constants)
        self.rows: dict[int, list] = {}

    def index(self, pid: int, day: int, league: tuple) -> tuple:
        row = self.rows.get(pid)
        if row is None:
            return ONES
        fade = 2.0 ** (-(day - row[0]) / self.half_life)
        out = []
        for i in range(4):
            prior = self.weights[i] * league[i]
            bottom = fade * row[5 + i] + prior
            out.append((fade * row[1 + i] + prior) / bottom if bottom > 0 else 1.0)
        return tuple(out)

    def add(self, pid: int, day: int, counts: tuple, expected: tuple) -> None:
        row = self.rows.get(pid)
        if row is None:
            self.rows[pid] = [day, *counts, *expected]
            return
        fade = 2.0 ** (-(day - row[0]) / self.half_life)
        row[0] = day
        for i in range(4):
            row[1 + i] = row[1 + i] * fade + counts[i]
            row[5 + i] = row[5 + i] * fade + expected[i]


def _weighted(players: _Players, members: tuple, day: int, league: tuple) -> tuple:
    total = 0.0
    sums = [0.0, 0.0, 0.0, 0.0]
    for pid, weight in members:
        index = players.index(pid, day, league)
        total += weight
        for i in range(4):
            sums[i] += weight * index[i]
    return tuple(v / total for v in sums) if total else ONES


def _against(league: tuple, bat: tuple, pit: tuple, park: tuple, field: float, where: str) -> tuple:
    k = league[0] * bat[0] * pit[0]
    w = league[1] * bat[1] * pit[1]
    hr = (1.0 - k - w) * league[2] * bat[2] * pit[2] * park[0]
    h = (1.0 - k - w - hr) * league[3] * bat[3] * pit[3] * park[1] * field
    o = 1.0 - k - w - hr - h
    for value in (k, w, hr, h, o):
        if not 0.0 <= value <= 1.0:
            raise ChanceRange(f"game {where}: an outcome chance left 0..1")
    return k, w, hr, h, o


@dataclass(slots=True)
class Row:
    """What one model knows about one game: per side [home, away]."""

    offset: tuple[float, float]
    features: tuple[tuple[float, ...], tuple[float, ...]]


class _Walk:
    def __init__(self, settings: Settings, diagnostics: bool) -> None:
        self.settings = settings
        self.suffixes = 3 if diagnostics else 1
        self.league = League(settings.league_half_life)
        self.hitters = _Players(settings.hitter_half_life, HITTER_CONSTANTS, settings.s)
        self.pitchers = _Players(settings.pitcher_half_life, PITCHER_CONSTANTS, settings.s)
        self.fields: dict[int, list] = {}
        self.unknown: deque = deque()  # (day, index) of past starters who were not candidates

    def field(self, team: int, day: int, league_h: float) -> float:
        row = self.fields.get(team)
        if row is None:
            return 1.0
        fade = 2.0 ** (-(day - row[0]) / FIELD_HALF_LIFE)
        prior = FIELD_CONSTANT * self.settings.s * league_h
        return (fade * row[1] + prior) / (fade * row[2] + prior)

    def unknown_index(self, day: int) -> tuple:
        while self.unknown and day - self.unknown[0][0] > UNKNOWN_DAYS:
            self.unknown.popleft()
        if not self.unknown:
            return ONES
        sums = [0.0, 0.0, 0.0, 0.0]
        for _, index in self.unknown:
            for i in range(4):
                sums[i] += index[i]
        return tuple(v / len(self.unknown) for v in sums)

    def share(self, context: SideContext, pid: int | None) -> float:
        """The starter's part of the other side's plate appearances (plan 5.4)."""
        mean = self.league.starter_bf()
        total, n = context.starter_bf.get(pid, (0, 0)) if pid is not None else (0, 0)
        expected = mean if pid is None else (total + 5.0 * mean) / (n + 5.0)
        return min(30.0, max(3.0, expected)) / self.league.team_bf()

    def features(self, game: GameContext, day: int) -> dict[str, Row]:
        overall, starters, relief = self.league.rates()
        offset = log(self.league.runs_per_team()) + log(game.game.innings / 9.0)
        usual = self.league.starter_bf() / self.league.team_bf()
        vs_usual = _against(starters, ONES, ONES, (1.0, 1.0), 1.0, str(game.game.pk))
        vs_pen = _against(relief, ONES, ONES, (1.0, 1.0), 1.0, str(game.game.pk))
        average = base_runs(*(usual * a + (1.0 - usual) * b for a, b in zip(vs_usual, vs_pen, strict=True)))
        unknown = self.unknown_index(day)
        values: dict[str, list[float]] = {name: [] for name in VARIANTS}
        for batting, pitching, actual in (
            (game.home, game.away, game.game.away_starter),
            (game.away, game.home, game.game.home_starter),
        ):
            lineup = _weighted(self.hitters, batting.lineup, day, overall)
            bullpen = _weighted(self.pitchers, pitching.bullpen, day, overall)
            field = self.field(pitching.team, day, overall[3])
            options = [
                (pid, chance, self.pitchers.index(pid, day, overall)) for pid, chance in pitching.candidates
            ]
            if pitching.unknown > 0:
                options.append((None, pitching.unknown, unknown))
            actual_index = self.pitchers.index(actual, day, overall) if actual is not None else unknown
            for suffix, bat, average_pitchers in (
                ("", lineup, False),
                ("_hit_avg", ONES, False),
                ("_pit_avg", lineup, True),
            )[: self.suffixes]:
                pen = _against(
                    relief, bat, ONES if average_pitchers else bullpen, game.park, field, str(game.game.pk)
                )

                def raw(
                    pid: int | None,
                    index: tuple,
                    bat=bat,
                    average_pitchers=average_pitchers,
                    pen=pen,
                    pitching=pitching,
                    field=field,
                ) -> float:
                    part = self.share(pitching, pid)
                    start = _against(
                        starters,
                        bat,
                        ONES if average_pitchers else index,
                        game.park,
                        field,
                        str(game.game.pk),
                    )
                    value = base_runs(*(part * a + (1.0 - part) * b for a, b in zip(start, pen, strict=True)))
                    if not value > 0:
                        raise ChanceRange(f"game {game.game.pk}: runs not above zero")
                    return value

                over_candidates = sum(chance * raw(pid, index) for pid, chance, index in options)
                values["S" + suffix].append(log(over_candidates / average))
                values["P" + suffix].append(log(raw(actual, actual_index) / average))
        return {name: Row((offset, offset), ((v[0],), (v[1],))) for name, v in values.items() if v}

    def apply(self, applied: list[AppliedGame], day: int) -> None:
        """Add a date's games, every expected count as of that date."""
        if not applied:
            return
        if self.league.ready:
            overall, starters, relief = self.league.rates()
            fields: dict[int, float] = {}
            late_unknown, hit_rows, pit_rows, field_rows = [], [], [], []
            for item in applied:
                game = item.game
                park_hr, park_h = item.park
                for i, side in enumerate((game.home, game.away)):
                    if side.team not in fields:
                        fields[side.team] = self.field(side.team, day, overall[3])
                    if not item.starter_was_candidate[i]:
                        late_unknown.append((day, self.pitchers.index(side.starter, day, overall)))
                    for pid, b in item.batting[i]:
                        walks = b.bb + b.hbp
                        contact = b.pa - b.k - walks
                        hit_rows.append(
                            (
                                pid,
                                (b.k, walks, b.hr, b.hits - b.hr),
                                (
                                    b.pa * overall[0],
                                    b.pa * overall[1],
                                    contact * overall[2] * park_hr,
                                    (contact - b.hr) * overall[3] * park_h,
                                ),
                            )
                        )
                    for player in side.players:
                        line = player.pitching
                        if line is None:
                            continue
                        rate = starters if player.pid == side.starter else relief
                        walks = line.bb + line.hbp
                        contact = line.bf - line.k - walks
                        pit_rows.append(
                            (
                                player.pid,
                                (line.k, walks, line.hr, line.hits - line.hr),
                                (
                                    line.bf * rate[0],
                                    line.bf * rate[1],
                                    contact * rate[2] * park_hr,
                                    (contact - line.hr) * rate[3] * park_h * fields[side.team],
                                ),
                            )
                        )
                        field_rows.append(
                            (side.team, line.hits - line.hr, (contact - line.hr) * overall[3] * park_h)
                        )
            self.unknown.extend(late_unknown)
            for pid, counts, expected in hit_rows:
                self.hitters.add(pid, day, counts, expected)
            for pid, counts, expected in pit_rows:
                self.pitchers.add(pid, day, counts, expected)
            for team, hits, expected in field_rows:
                row = self.fields.setdefault(team, [day, 0.0, 0.0])
                fade = 2.0 ** (-(day - row[0]) / FIELD_HALF_LIFE)
                row[0], row[1], row[2] = day, row[1] * fade + hits, row[2] * fade + expected
        for item in applied:
            self.league.add(item)


def new_model_rows(
    days: list[Day], settings: Settings, deadline: env.Deadline, diagnostics: bool = True
) -> dict[str, dict[int, Row]]:
    """variant -> game_pk -> features. Games with no earlier league data are absent."""
    walk = _Walk(settings, diagnostics)
    out: dict[str, dict[int, Row]] = {name: {} for name in VARIANTS}
    for today in days:
        deadline.check()
        walk.league.next_date()
        day = today.date.toordinal()
        if walk.league.ready:
            for game in today.games:
                for name, row in walk.features(game, day).items():
                    out[name][game.game.pk] = row
        walk.apply(today.applied, day)
    return out
