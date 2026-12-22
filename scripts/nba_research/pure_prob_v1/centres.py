"""Margin and total centres of nba-pure-v1, each with its own forecast variance.

Kalman filters over ET dates: every game of a date is forecast from the state left by earlier dates, and
only then do that date's final scores move the state. Scores are the only readings. No line, price or
number fitted on one may enter, so the starting means below are plain round guesses with wide spreads,
not the coefficients of an older model.

C1: one team effect for the margin and one for the total, with player strength as an input.
C2: attack and defence per 100 possessions for each team, times expected possessions; margin and total
    are two readings of one state.
C3: a weighted average of C1 and C2 (see `fit.py`).
C4: C2 plus shot-luck-adjusted team form (`form` terms).

The filter runs many settings side by side, so one pass gives a whole numerical gradient when tuning.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

FIRST_SEASON = 2018  # player strengths start here; this season only warms the ratings up
LEAGUE_TEAMS = 30
REPORTS_FROM = 2023  # first season with injury news in every strength table, so its absence means something
TOTAL_BASE = 222.0
CLIP_SD = 3.0  # one freak score may not move a rating by more than a 3-SD surprise
EARLY_GAMES = 10.0  # the early-season flag fades with this many games played
PRIOR_SD = 0.7  # weak pull of every log setting toward its start
MARKETS = ("margin", "total")
# Per-game facts the widths may use; `shape.py` reads these columns.
WIDTH_COLUMNS = ("early", "log_pace", "strength_unsure", "injury_size")


# ---- inputs of a game, with gaps filled from earlier dates only ------------------------------------------


@dataclass
class Memory:
    """What earlier dates leave behind for filling gaps and counting games."""

    strength: dict[str, tuple[float, float]] = field(default_factory=dict)  # team -> last (S, U)
    base: tuple[float, float, float] | None = None  # last (eff_base, total_const, poss_hat) day means
    played: dict[str, int] = field(default_factory=dict)
    season: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "strength": {k: list(v) for k, v in self.strength.items()},
            "base": None if self.base is None else list(self.base),
            "played": dict(self.played),
            "season": self.season,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Memory:
        base = d["base"]
        return cls(
            {k: (float(v[0]), float(v[1])) for k, v in d["strength"].items()},
            None if base is None else (float(base[0]), float(base[1]), float(base[2])),
            {k: int(v) for k, v in d["played"].items()},
            int(d["season"]),
        )


def _numbers(frame: pd.DataFrame, name: str) -> np.ndarray:
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def time_order(frame: pd.DataFrame) -> np.ndarray:
    ids = frame["event_id"].astype(str).to_numpy(dtype=str)
    return np.lexsort((ids, frame["date_et"].astype(str).to_numpy(dtype=str)))


def date_blocks(frame: pd.DataFrame) -> list[np.ndarray]:
    """Row positions of each ET date, in time order."""
    order = time_order(frame)
    if not len(order):
        return []
    days = frame["date_et"].astype(str).to_numpy(dtype=str)[order]
    return np.split(order, np.flatnonzero(days[1:] != days[:-1]) + 1)


def derive(frame: pd.DataFrame, memory: Memory) -> pd.DataFrame:
    """The numbers the filters read, one row per game in the order given. Moves `memory` forward.

    A team without a usable strength takes its own last known one and is flagged. `usable` is False only
    before anything at all is known (the first weeks of the first season).
    """
    n = len(frame)
    away, home = frame["away_id"].astype(str).to_numpy(), frame["home_id"].astype(str).to_numpy()
    season = frame["season"].to_numpy(dtype=int)
    raw = {
        (kind, side, tail): _numbers(frame, f"{kind}_{side}{tail}")
        for kind in "SU"
        for side in ("home", "away")
        for tail in ("", "_exavail")
    }
    bases = np.column_stack([_numbers(frame, c) for c in ("eff_base", "total_const", "poss_hat")])
    plain = np.full((n, 2, 2), np.nan)  # game, side, (S, U) without injury news
    news = np.zeros((n, 2, 2))  # what the injury report adds
    unsure = np.zeros(n)
    early = np.zeros(n)
    filled = bases.copy()
    for block in date_blocks(frame):
        if season[block[0]] != memory.season:
            memory.season, memory.played = int(season[block[0]]), {}
        for i in block:
            for s, (side, team) in enumerate((("home", home[i]), ("away", away[i]))):
                full = np.array([raw[k, side, ""][i] for k in "SU"])
                bare = np.array([raw[k, side, "_exavail"][i] for k in "SU"])
                if np.isfinite(bare).all():
                    plain[i, s] = bare
                    if np.isfinite(full).all():
                        news[i, s] = full - bare
                elif np.isfinite(full).all():
                    plain[i, s] = full
                else:
                    unsure[i] = 1.0
                    if team in memory.strength:
                        plain[i, s] = memory.strength[team]
            fewest = min(memory.played.get(home[i], 0), memory.played.get(away[i], 0))
            early[i] = math.exp(-fewest / EARLY_GAMES)
            if memory.base is not None:
                filled[i] = np.where(np.isfinite(filled[i]), filled[i], memory.base)
        for i in block:
            for s, team in enumerate((home[i], away[i])):
                memory.played[team] = memory.played.get(team, 0) + 1
                if np.isfinite(plain[i, s]).all():
                    memory.strength[team] = (float(plain[i, s, 0]), float(plain[i, s, 1]))
        known = bases[block][np.isfinite(bases[block]).all(axis=1)]
        if len(known):
            memory.base = tuple(float(v) for v in known.mean(axis=0))  # type: ignore[assignment]

    def flag(name: str) -> np.ndarray:
        return np.nan_to_num(frame[name].astype(float).to_numpy())

    neutral, playoffs = flag("neutral"), (frame["phase"] == "playoffs").to_numpy(dtype=float)
    pace = filled[:, 2] / 100.0
    unknown = 1.0 - flag("injury_known")
    out = pd.DataFrame(
        {
            "season": season,
            "home_court": 1.0 - neutral,
            "gap": plain[:, 0, 0] - plain[:, 1, 0],
            "gap_news": news[:, 0, 0] - news[:, 1, 0],
            "impact": plain[:, 0, 1] + plain[:, 1, 1],
            "impact_news": news[:, 0, 1] + news[:, 1, 1],
            "level": 2 * filled[:, 0] + filled[:, 1],
            "pace": pace,
            "b2b_edge": flag("b2b_away") - flag("b2b_home"),
            "b2b_sum": flag("b2b_away") + flag("b2b_home"),
            "tired_edge": flag("three_in_four_away") - flag("three_in_four_home"),
            "tired_sum": flag("three_in_four_away") + flag("three_in_four_home"),
            "altitude": flag("altitude"),
            "playoffs": playoffs,
            "early": early,
            "log_pace": np.log(pace),
            "strength_unsure": np.maximum(unsure, unknown * (season >= REPORTS_FROM)),
            "injury_size": np.abs(news[:, :, 0]).sum(axis=1) / 10.0,
        },
        index=frame.index,
    )
    out["usable"] = np.isfinite(out.to_numpy(dtype=float)).all(axis=1) & (season >= FIRST_SEASON)
    return out


# ---- the two rating systems ------------------------------------------------------------------------------


@dataclass(frozen=True)
class System:
    """One filter: its league-wide terms (start, spread), team blocks and tunable settings."""

    name: str
    markets: tuple[str, ...]
    terms: tuple[tuple[str, float, float], ...]
    blocks: tuple[str, ...]  # one set of 30 team effects each
    start: dict[str, float]
    drifting: tuple[str, str]  # (term, setting) whose level may wander day by day
    per_possession: bool = False
    form: tuple[str, ...] = ()  # optional pregame form columns, home minus away and home plus away


# Small team effects to start: player strength already tells most of a team's level, and looser starts had
# larger errors in 2019-20 .. 2021-22, before any season used for choosing.
C1_MARGIN = System(
    "C1_margin",
    ("margin",),
    (
        ("home_court", 2.5, 1.5),
        ("gap", 1.0, 0.3),
        ("gap_news", 1.0, 0.4),
        ("b2b_edge", 1.5, 1.5),
        ("tired_edge", 0.0, 1.0),
        ("altitude", 1.0, 1.5),
        ("playoff_gap", 0.0, 0.2),
        ("playoff_home", 0.0, 1.5),
    ),
    ("team",),
    {"q_team": 0.05, "tau_team": 1.0, "rho": 0.6, "r_margin": 12.5, "q_level": 0.02},
    ("home_court", "q_level"),
)
C1_TOTAL = System(
    "C1_total",
    ("total",),
    (
        ("league", 0.0, 10.0),
        ("player_total", 0.8, 0.3),
        ("impact_news", 0.8, 0.4),
        ("b2b_sum", 0.0, 1.0),
        ("tired_sum", 0.0, 1.0),
        ("altitude", 0.0, 1.5),
        ("playoffs", -3.0, 3.0),
    ),
    ("team",),
    {"q_team": 0.05, "tau_team": 1.0, "rho": 0.6, "r_total": 17.5, "q_level": 0.25, "tau_level": 4.0},
    ("league", "q_level"),
)
_C2_TERMS = (
    ("league", 0.0, 10.0),
    ("home_court", 2.5, 1.5),
    ("gap", 1.0, 0.3),
    ("gap_news", 1.0, 0.4),
    ("b2b_edge", 1.5, 1.5),
    ("tired_edge", 0.0, 1.0),
    ("altitude_margin", 1.0, 1.5),
    ("playoff_gap", 0.0, 0.2),
    ("playoff_home", 0.0, 1.5),
    ("level", 0.9, 0.2),
    ("impact", 0.8, 0.3),
    ("impact_news", 0.8, 0.4),
    ("b2b_sum", 0.0, 1.0),
    ("tired_sum", 0.0, 1.0),
    ("altitude_total", 0.0, 1.5),
    ("playoffs", -3.0, 3.0),
)
_C2_START = {
    "q_attack": 0.04,
    "q_defence": 0.04,
    "tau_attack": 0.7,
    "tau_defence": 0.7,
    "rho": 0.6,
    "r_margin": 12.5,
    "r_total": 17.5,
    "q_level": 0.25,
    "tau_level": 4.0,
}
C2 = System(
    "C2", MARKETS, _C2_TERMS, ("attack", "defence"), _C2_START, ("league", "q_level"), per_possession=True
)


def with_form(columns: Sequence[str]) -> System:
    """C4: C2 plus one margin term and one total term per form measure in `columns`.

    Each measure is read from `<measure>_edge` and `<measure>_sum`, in points per 100 possessions.
    """
    extra = tuple((f"{c}_{k}", 0.0, 0.3) for c in columns for k in ("edge", "sum"))
    return System(
        "C4",
        MARKETS,
        _C2_TERMS + extra,
        C2.blocks,
        _C2_START,
        C2.drifting,
        per_possession=True,
        form=tuple(columns),
    )


def _term_values(system: System, d: pd.DataFrame, market: str) -> dict[str, np.ndarray]:
    """What multiplies each league-wide term in one market's reading (before the possession scale)."""
    col = {c: d[c].to_numpy(dtype=float) for c in d.columns}
    if market == "margin":
        values = {
            "home_court": col["home_court"],
            "gap": col["gap"],
            "gap_news": col["gap_news"],
            "b2b_edge": col["b2b_edge"],
            "tired_edge": col["tired_edge"],
            "altitude": col["altitude"],
            "altitude_margin": col["altitude"],
            "playoff_gap": col["gap"] * col["playoffs"],
            "playoff_home": col["home_court"] * col["playoffs"],
        }
        values |= {f"{c}_edge": col[f"{c}_edge"] for c in system.form}
        return values
    values = {
        "league": np.ones(len(d)),
        "impact_news": col["impact_news"],
        "b2b_sum": col["b2b_sum"],
        "tired_sum": col["tired_sum"],
        "playoffs": col["playoffs"],
    }
    if system.per_possession:
        values |= {"level": col["level"] - TOTAL_BASE, "impact": col["impact"]}
        values["altitude_total"] = col["altitude"]
        values |= {f"{c}_sum": col[f"{c}_sum"] for c in system.form}
    else:
        values["player_total"] = col["pace"] * (col["level"] + col["impact"]) - TOTAL_BASE
        values["impact_news"] = col["pace"] * col["impact_news"]
        values["altitude"] = col["altitude"]
    return values


@dataclass
class Rows:
    """Sparse reading vectors of every game: game x market x width."""

    index: np.ndarray
    value: np.ndarray
    offset: np.ndarray  # game x market
    noise_scale: np.ndarray


def build_rows(system: System, d: pd.DataFrame, frame: pd.DataFrame, teams: dict[str, int]) -> Rows:
    """`teams` maps a team id to its slot and grows as new ids appear."""
    n, k = len(d), len(system.terms)
    away, home = frame["away_id"].astype(str).to_numpy(), frame["home_id"].astype(str).to_numpy()
    for i in time_order(frame):
        for team in (home[i], away[i]):
            if team not in teams:
                if len(teams) == LEAGUE_TEAMS:
                    raise ValueError(f"team {team!r} would be number 31: a non-NBA side is in the rows")
                teams[team] = len(teams)
    h = np.array([teams[t] for t in home], dtype=np.intp)
    a = np.array([teams[t] for t in away], dtype=np.intp)
    width = k + 2 * len(system.blocks)
    index = np.zeros((n, len(system.markets), width), dtype=np.intp)
    value = np.zeros((n, len(system.markets), width))
    offset = np.zeros((n, len(system.markets)))
    index[:, :, :k] = np.arange(k)
    scale = d["pace"].to_numpy(dtype=float) if system.per_possession else np.ones(n)
    for j, market in enumerate(system.markets):
        values = _term_values(system, d, market)
        for t, (name, _, _) in enumerate(system.terms):
            if name in values:
                value[:, j, t] = values[name]
        for b, block in enumerate(system.blocks):
            at = k + 2 * b
            index[:, j, at] = k + b * LEAGUE_TEAMS + h
            index[:, j, at + 1] = k + b * LEAGUE_TEAMS + a
            # A good defence adds to its own margin and takes from the total.
            sign_home = -1.0 if (market == "total" and block == "defence") else 1.0
            sign_away = -1.0 if market == "margin" else sign_home
            value[:, j, at], value[:, j, at + 1] = sign_home, sign_away
        value[:, j] *= scale[:, None]
        if market == "total":
            offset[:, j] = TOTAL_BASE * scale
    return Rows(index, value, offset, np.sqrt(scale))


# ---- the filter ------------------------------------------------------------------------------------------


@dataclass
class State:
    """B settings side by side: x is (B, size), p is (B, size, size)."""

    x: np.ndarray
    p: np.ndarray
    day: int | None = None
    season: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"x": self.x.tolist(), "p": self.p.tolist(), "day": self.day, "season": self.season}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> State:
        return cls(np.array(d["x"], dtype=float), np.array(d["p"], dtype=float), d["day"], d["season"])


def _stack(settings: Sequence[dict[str, float]], name: str) -> np.ndarray:
    return np.array([s[name] for s in settings], dtype=float)


def first_state(system: System, settings: Sequence[dict[str, float]]) -> State:
    k, b = len(system.terms), len(settings)
    size = k + LEAGUE_TEAMS * len(system.blocks)
    x, variance = np.zeros((b, size)), np.zeros((b, size))
    x[:, :k] = [t[1] for t in system.terms]
    variance[:, :k] = [t[2] ** 2 for t in system.terms]
    for i, block in enumerate(system.blocks):
        at = slice(k + i * LEAGUE_TEAMS, k + (i + 1) * LEAGUE_TEAMS)
        variance[:, at] = _stack(settings, f"tau_{block}")[:, None] ** 2
    p = np.zeros((b, size, size))
    p[:, np.arange(size), np.arange(size)] = variance
    return State(x, p)


def advance(
    system: System, settings: Sequence[dict[str, float]], state: State, day: int, season: int
) -> None:
    """Carry the state from its last date to `day`: daily drift, or the partial reset of a new season."""
    if state.day is not None:
        k, size = len(system.terms), state.x.shape[1]
        diagonal = np.arange(size)
        grow = np.zeros_like(state.x)
        new_season = season != state.season
        elapsed = day - state.day
        if new_season:
            rho = _stack(settings, "rho")
            state.x[:, k:] *= rho[:, None]
            state.p[:, k:, :] *= rho[:, None, None]
            state.p[:, :, k:] *= rho[:, None, None]
        for i, block in enumerate(system.blocks):
            at = slice(k + i * LEAGUE_TEAMS, k + (i + 1) * LEAGUE_TEAMS)
            sd = _stack(settings, f"{'tau' if new_season else 'q'}_{block}")
            grow[:, at] = (sd**2 * (1.0 if new_season else elapsed))[:, None]
        slot = [t[0] for t in system.terms].index(system.drifting[0])
        if new_season and "tau_level" in settings[0]:
            grow[:, slot] = _stack(settings, "tau_level") ** 2
        elif not new_season:
            grow[:, slot] = _stack(settings, system.drifting[1]) ** 2 * elapsed
        state.p[:, diagonal, diagonal] += grow
    state.day, state.season = day, season


def look(rows: Rows, state: State, i: int, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean, variance, P a) of one reading, per setting."""
    at, a = rows.index[i, j], rows.value[i, j]
    pa = state.p[:, :, at] @ a
    return state.x[:, at] @ a + rows.offset[i, j], pa[:, at] @ a, pa


def run_filter(
    system: System,
    settings: Sequence[dict[str, float]],
    rows: Rows,
    frame: pd.DataFrame,
    usable: np.ndarray,
    scores: np.ndarray | None,
    state: State | None = None,
) -> tuple[np.ndarray, np.ndarray, State]:
    """Walk forward. `scores` is (games, markets); None forecasts without learning.

    Returns means and state variances shaped (settings, games, markets); unusable rows stay NaN and never
    touch the state.
    """
    state = first_state(system, settings) if state is None else state
    b, n, m = len(settings), len(frame), len(system.markets)
    mean, variance = np.full((b, n, m), np.nan), np.full((b, n, m), np.nan)
    noise = np.stack([_stack(settings, f"r_{market}") ** 2 for market in system.markets])
    seasons = frame["season"].to_numpy(dtype=int)
    days = frame["date_et"].astype(str).to_numpy()
    for block in date_blocks(frame):
        block = block[usable[block]]
        if not len(block):
            continue
        advance(
            system, settings, state, date.fromisoformat(days[block[0]]).toordinal(), int(seasons[block[0]])
        )
        for i in block:
            for j in range(m):
                mean[:, i, j], variance[:, i, j], _ = look(rows, state, i, j)
        if scores is None:
            continue
        for i in block:
            for j in range(m):
                if not math.isfinite(scores[i, j]):
                    continue
                centre, spread, pa = look(rows, state, i, j)
                spread = spread + noise[j] * rows.noise_scale[i] ** 2
                limit = CLIP_SD * np.sqrt(spread)
                surprise = np.clip(scores[i, j] - centre, -limit, limit)
                state.x += pa * (surprise / spread)[:, None]
                state.p -= pa[:, :, None] * (pa / spread[:, None])[:, None, :]
    return mean, variance, state


# ---- tuning on the likelihood of final scores ------------------------------------------------------------


def _encode(name: str, number: float) -> float:
    # rho is searched as the log of the share forgotten over a summer, so it stays below 1.
    return math.log(1 - number) if name == "rho" else math.log(number)


def _decode(names: Sequence[str], free: np.ndarray) -> dict[str, float]:
    return {
        n: 1 - min(math.exp(u), 1.0) if n == "rho" else math.exp(u)
        for n, u in zip(names, np.clip(free, -10.0, 6.0), strict=True)
    }


def score_matrix(system: System, frame: pd.DataFrame) -> np.ndarray:
    home, away = _numbers(frame, "home_score"), _numbers(frame, "away_score")
    return np.column_stack([home - away if m == "margin" else home + away for m in system.markets])


def tune(
    system: System, frame: pd.DataFrame, d: pd.DataFrame, seasons: Sequence[int], *, max_steps: int = 25
) -> dict[str, float]:
    """Settings with the best one-day-ahead likelihood of scores in `seasons`. Later rows are not looked at."""
    keep = (frame["season"] <= max(seasons)).to_numpy()
    frame, d = frame[keep], d[keep]
    rows = build_rows(system, d, frame, {})
    usable = d["usable"].to_numpy()
    scores = score_matrix(system, frame)
    counted = usable & np.isin(frame["season"].to_numpy(), list(seasons)) & np.isfinite(scores).all(axis=1)
    names = list(system.start)
    start = np.array([_encode(n, system.start[n]) for n in names])
    step = 0.03

    def loss(free: np.ndarray) -> tuple[float, np.ndarray]:
        points = np.vstack([free, free + step * np.eye(len(free))])
        settings = [_decode(names, p) for p in points]
        mean, variance, _ = run_filter(system, settings, rows, frame, usable, scores)
        value = 0.5 * (((points - start) / PRIOR_SD) ** 2).sum(axis=1)
        for j, market in enumerate(system.markets):
            noise = _stack(settings, f"r_{market}")[:, None] ** 2 * rows.noise_scale[counted] ** 2
            spread = variance[:, counted, j] + noise
            error = scores[counted, j] - mean[:, counted, j]
            value += 0.5 * (np.log(2 * math.pi * spread) + error**2 / spread).sum(axis=1)
        return float(value[0]), (value[1:] - value[0]) / step

    found = minimize(
        loss,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(s - 3.0, s + 3.0) for s in start],
        options={"maxiter": max_steps, "maxfun": 2 * max_steps, "ftol": 1e-7},
    )
    return _decode(names, found.x)
