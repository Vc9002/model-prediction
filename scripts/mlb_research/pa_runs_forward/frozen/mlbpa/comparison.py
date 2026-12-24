"""The comparison model's inputs, from the served code (plan 5.8, clarifications 1, 3 and 6).

`build_materials` gathers, once per era, everything that does not depend on the
league values. `comparison_rows` then applies the values for one HL_L.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime
from math import log
from pathlib import Path

from model_prediction.features import bullpen  # noqa: E402  (env puts the served code on the path)
from model_prediction.features.base import GameRecord  # noqa: E402
from model_prediction.features.elo_ratings import build_elo  # noqa: E402
from model_prediction.features.park_factors_pit import park_factor_at  # noqa: E402
from model_prediction.features.starter_history import starter_rolling_era  # noqa: E402
from model_prediction.features.trends import TrendEngine  # noqa: E402
from model_prediction.models import mlb  # noqa: E402

from . import env
from .context import Day, SideContext
from .loader import EASTERN, Game
from .model import BF, RELIEF, STARTER, K, League, Row

UNKNOWN_DAYS = 365
FORM_GAMES = 10
VARIANTS = ("S", "P")


@dataclass(frozen=True)
class LeagueValues:
    runs: float
    starter_era: float
    strikeout: float
    walk: float
    relief_era: float


def load_spec() -> mlb.FormulaSpec:
    return mlb.load_formula_spec(env.SPEC_PATH)


def served_values(spec: mlb.FormulaSpec) -> LeagueValues:
    return LeagueValues(
        spec.league_runs_per_team_game,
        spec.league_starter_era,
        spec.league_strikeout_rate,
        spec.league_walk_rate,
        bullpen.LEAGUE_RELIEF_ERA,
    )


def era_values(league: League) -> LeagueValues:
    """The era's earlier-date values, defined as the served ones are (mlb_baseline_refresh).

    Strikeout and walk rates are starters' only; walks exclude hit batters.
    """
    faced = league.role[STARTER][BF]
    return LeagueValues(
        league.runs_per_team(),
        27.0 * league.earned[STARTER] / league.outs[STARTER],
        league.role[STARTER][K] / faced,
        league.starter_walks / faced,
        27.0 * league.earned[RELIEF] / league.outs[RELIEF],
    )


def with_values(spec: mlb.FormulaSpec, values: LeagueValues) -> mlb.FormulaSpec:
    return replace(
        spec,
        league_runs_per_team_game=values.runs,
        league_starter_era=values.starter_era,
        league_strikeout_rate=values.strikeout,
        league_walk_rate=values.walk,
    )


@contextmanager
def relief_era(value: float):
    """The served bullpen code reads its league ERA from a module constant."""
    saved = bullpen.LEAGUE_RELIEF_ERA
    bullpen.LEAGUE_RELIEF_ERA = value
    try:
        yield
    finally:
        bullpen.LEAGUE_RELIEF_ERA = saved


@dataclass(slots=True)
class SideMaterial:
    form: mlb.TeamForm
    starter: mlb.PitcherForm | None  # None: the actual starter is not given to this game
    starter_rolling: float | None
    candidates: list  # (chance, PitcherForm, rolling ERA or None)
    unknown: float
    relief_lines: list


@dataclass(slots=True)
class GameMaterial:
    pk: int
    innings: int
    home: SideMaterial
    away: SideMaterial
    park: float
    elo: float
    trend_gap: float


@dataclass(slots=True)
class DayMaterial:
    date: date
    games: list[GameMaterial]
    noncandidates: list[mlb.PitcherForm]  # as they stood on the day of that start
    applied: list


def pitcher_form(pid: int, lines: list) -> mlb.PitcherForm:
    """`lines`: this season's earlier appearances as (ip, ER, K, BB, BF), oldest first."""
    last = lines[-5:]
    return mlb.PitcherForm(
        player_id=str(pid),
        name=str(pid),
        throwing_hand=None,
        starts_before_game=len(lines),
        season_innings=sum(mlb_innings(line[0]) for line in lines),
        season_earned_runs=sum(line[1] for line in lines),
        season_strikeouts=sum(line[2] for line in lines),
        season_walks=sum(line[3] for line in lines),
        season_batters_faced=sum(line[4] for line in lines),
        last_five_innings=sum(mlb_innings(line[0]) for line in last),
        last_five_earned_runs=sum(line[1] for line in last),
        last_five_strikeouts=sum(line[2] for line in last),
        last_five_walks=sum(line[3] for line in last),
        last_five_batters_faced=sum(line[4] for line in last),
    )


def mlb_innings(value: str) -> float:
    whole, _, outs = value.partition(".")
    return int(whole) + (int(outs or 0) / 3)


def team_form(games: list) -> mlb.TeamForm:
    """`games`: this season's earlier games as (start, scored, allowed)."""
    recent = sorted(games)[-FORM_GAMES:]
    return mlb.TeamForm(
        tuple(g[1] for g in recent),
        tuple(g[2] for g in recent),
        sum(g[1] > g[2] for g in recent),
        sum(g[1] < g[2] for g in recent),
        "available" if recent else "unavailable_from_source",
    )


class _Builder:
    def __init__(self, copy_path: Path) -> None:
        self.copy_path = Path(copy_path)
        self.records: list[GameRecord] = []
        self.team_games: dict[tuple[int, int], list] = {}  # (team, season)
        self.appearances: dict[tuple[int, int], list] = {}  # (pitcher, season)

    def rolling(self, pid: int, decision: datetime) -> float | None:
        found = starter_rolling_era(str(pid), decision, snapshot_path=self.copy_path)
        return found["era"] if found["status"] == "available" else None

    def form(self, pid: int, season: int) -> mlb.PitcherForm:
        return pitcher_form(pid, self.appearances.get((pid, season), []))

    def side(
        self, context: SideContext, starter: int | None, season: int, decision: datetime
    ) -> SideMaterial:
        return SideMaterial(
            team_form(self.team_games.get((context.team, season), [])),
            None if starter is None else self.form(starter, season),
            None if starter is None else self.rolling(starter, decision),
            [(chance, self.form(p, season), self.rolling(p, decision)) for p, chance in context.candidates],
            context.unknown,
            bullpen.team_recent_relief_lines(str(context.team), decision, snapshot_path=self.copy_path),
        )

    def add(self, game: Game) -> None:
        self.records.append(
            GameRecord(
                event_id=str(game.pk),
                event_start_utc=game.start_utc,
                league="mlb",
                away_team=str(game.away.team),
                home_team=str(game.home.team),
                away_score=game.away.runs,
                home_score=game.home.runs,
            )
        )
        for side, other in ((game.home, game.away), (game.away, game.home)):
            self.team_games.setdefault((side.team, game.season), []).append(
                (game.start_utc, side.runs, other.runs)
            )
            for player in side.players:
                line = player.pitching
                if line is not None:
                    self.appearances.setdefault((player.pid, game.season), []).append(
                        (line.ip, line.er, line.k, line.bb, line.bf)
                    )


def build_materials(days: list[Day], copy_path: Path, deadline: env.Deadline) -> list[DayMaterial]:
    """`copy_path` is the loader's copy of exactly the history the days were built from."""
    builder = _Builder(copy_path)
    out = []
    for today in days:
        deadline.check()
        decision = datetime(today.date.year, today.date.month, today.date.day, tzinfo=EASTERN)
        games = []
        if today.games:
            records = sorted(builder.records, key=lambda r: r.start)
            elo = build_elo(records, "mlb")
            trends = TrendEngine(records)
            parks: dict[str, float] = {}
            for context in today.games:
                game = context.game
                home, away = str(game.home), str(game.away)
                if home not in parks:
                    found = park_factor_at(home, today.date.isoformat(), games_data=records)
                    parks[home] = found["park_factor"]
                games.append(
                    GameMaterial(
                        game.pk,
                        game.innings,
                        builder.side(context.home, game.home_starter, game.season, decision),
                        builder.side(context.away, game.away_starter, game.season, decision),
                        parks[home],
                        elo.expected_home_win(home, away),
                        trends.team_trend(home).offensive_momentum
                        - trends.team_trend(away).offensive_momentum,
                    )
                )
        noncandidates = [
            builder.form(side.starter, item.game.season)
            for item in today.applied
            for side, was_candidate in zip(
                (item.game.home, item.game.away), item.starter_was_candidate, strict=True
            )
            if not was_candidate
        ]
        out.append(DayMaterial(today.date, games, noncandidates, today.applied))
        for item in today.applied:
            builder.add(item.game)
    return out


@dataclass(slots=True)
class SideInputs:
    offense: float
    starter: dict[str, float]  # "S": over candidates; "P": the actual starter
    bullpen: float  # clipped, as the served estimate clips it
    bullpen_unclipped: float
    park: float  # clipped


def side_inputs(
    side: SideMaterial, park: float, spec: mlb.FormulaSpec, values: LeagueValues, unknown_weakness: float
) -> SideInputs:
    """Every input of one side under one set of league values; `spec` is the served one."""
    valued = with_values(spec, values)
    with relief_era(values.relief_era):
        weakness = bullpen.bullpen_profile(side.relief_lines)["bullpen_weakness_index"]
    over_candidates = side.unknown * unknown_weakness + sum(
        chance * mlb._starter_weakness(form, valued) for chance, form, _ in side.candidates
    )
    starter = {"S": over_candidates}
    if side.starter is not None:
        starter["P"] = mlb._starter_weakness(side.starter, valued)
    return SideInputs(
        mlb._offense_index(side.form, valued),
        starter,
        mlb._clip(weakness, spec.factor_bounds["bullpen_weakness"]),
        weakness,
        mlb._clip(park, spec.factor_bounds["park"]),
    )


def starter_gap(game: GameMaterial, variant: str) -> float:
    """Served rule: a gap only when both starters have two earlier starts, else 0."""
    if variant == "P":
        home, away = game.home.starter_rolling, game.away.starter_rolling
        return 0.0 if home is None or away is None else round(home - away, 6)
    total = 0.0
    for chance_home, _, home in game.home.candidates:
        for chance_away, _, away in game.away.candidates:
            if home is not None and away is not None:
                total += chance_home * chance_away * round(home - away, 6)
    return total


@dataclass(slots=True)
class Comparison:
    rows: dict[str, dict[int, Row]]  # variant -> game_pk -> log inputs
    v8: dict[str, dict[int, tuple[float, ...]]]  # variant -> game_pk -> v8 inputs without weather


def comparison_rows(materials: list[DayMaterial], half_life: float, deadline: env.Deadline) -> Comparison:
    spec = load_spec()
    league = League(half_life)
    past: deque = deque()  # (day, weakness) of starters who were not candidates
    out = Comparison({v: {} for v in VARIANTS}, {v: {} for v in VARIANTS})
    for today in materials:
        deadline.check()
        league.next_date()
        day = today.date.toordinal()
        if league.ready:
            values = era_values(league)
            valued = with_values(spec, values)
            while past and day - past[0][0] > UNKNOWN_DAYS:
                past.popleft()
            unknown = sum(w for _, w in past) / len(past) if past else 1.0
            for game in today.games:
                home = side_inputs(game.home, game.park, spec, values, unknown)
                away = side_inputs(game.away, game.park, spec, values, unknown)
                offset = log(values.runs) + log(game.innings / 9.0)
                for variant in VARIANTS:
                    sides = tuple(
                        (log(bat.offense), log(pit.starter[variant]), log(pit.bullpen), log(bat.park))
                        for bat, pit in ((home, away), (away, home))
                    )
                    out.rows[variant][game.pk] = Row((offset, offset), sides)
                    out.v8[variant][game.pk] = (
                        game.elo,
                        game.trend_gap,
                        game.park,
                        starter_gap(game, variant),
                        round(home.bullpen_unclipped - away.bullpen_unclipped, 6),
                    )
            past.extend((day, mlb._starter_weakness(form, valued)) for form in today.noncandidates)
        for item in today.applied:
            league.add(item)
    return out
