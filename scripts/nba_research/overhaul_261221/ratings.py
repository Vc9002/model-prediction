"""Own view of `nba-joint-v1`, candidates O1 and O2: team ratings that move one ET date at a time.

A Kalman filter per market. Every game of a date is forecast from the state before that date; only then
do that date's lines and scores update it. Nothing else may move the state, which is what makes a
forecast independent of anything stamped on or after its own date. O1 reads scores only; O2 also reads
the line of each earlier game as a second, much less noisy, reading of the same quantity.

`main()` tunes the noise settings and writes `own_view_settings.json`; `correction.py` does the rest.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from scripts.nba_research.overhaul_261221.data import FINAL_FROM_ET, OUT, load_training

SETTINGS_PATH = OUT / "own_view_settings.json"
MARKETS = ("margin", "total")
OBSERVERS = {"O1": False, "O2": True}  # name -> reads past lines

FIRST_SEASON = 2018  # burn-in; earlier seasons have no player inputs and would only inflate the priors
LEAGUE_SLOTS = 30
CLIP_SD = 3.0
TOTAL_BASE = 222.0  # starting league level; the player total enters as its distance from this
FALLBACK_WINDOW = 200
FALLBACK_NOISE_SD = 5.0
TUNE_SEASONS = (2019, 2020, 2021)

# Non-team state terms: (name, starting mean, starting SD). They sit ahead of the team terms so that a
# team first seen in appended games cannot shift any other index.
MARGIN_TERMS = (
    ("home_advantage", 2.0, 1.0),
    ("player_gap", 0.92, 0.10),
    ("injury_effect", 0.92, 0.20),
    ("minutes_redistribution", 0.0, 0.20),
    ("back_to_back", 2.35, 0.50),
    ("three_in_four", 0.25, 0.50),
    ("altitude", 1.0, 1.0),
    ("playoff_gap", 0.0, 0.10),
    ("playoff_home", 0.0, 1.0),
)
TOTAL_TERMS = (
    ("league_level", TOTAL_BASE, 10.0),
    ("player_total", 0.90, 0.15),
    ("player_total_injury", 0.90, 0.30),
    ("teams_on_back_to_back", 0.0, 0.50),
    ("playoffs", -3.0, 3.0),
)


@dataclass(frozen=True)
class Settings:
    """Noise and carry-over sizes of one market's filter, in points (q per square-root day)."""

    market: str
    q_team: float
    q_home: float
    rho: float
    tau_s: float
    r_line: float
    r_score: float
    q_level: float = 0.0
    tau_level: float = 0.0

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Settings:
        return cls(**data)


# Where tuning starts and what the weak priors pull toward.
START = {
    "margin": Settings("margin", q_team=0.25, q_home=0.02, rho=0.70, tau_s=3.0, r_line=1.5, r_score=12.5),
    "total": Settings(
        "total",
        q_team=0.25,
        q_home=0.0,
        rho=0.60,
        tau_s=3.0,
        r_line=2.5,
        r_score=17.5,
        q_level=0.25,
        tau_level=4.0,
    ),
}


@dataclass(frozen=True)
class Prepared:
    """Row vectors and readings of every game, built once and reused by each filter pass."""

    market: str
    dates: list[tuple[int, int, list[int]]]  # (day number, season, row positions) in time order
    index: np.ndarray  # rows x width: state positions of the non-zero terms
    value: np.ndarray  # rows x width: their values
    extra_sd: np.ndarray  # added to the noise SD where the player total had to be guessed
    line: np.ndarray
    score: np.ndarray
    season: np.ndarray
    teams: dict[str, int]  # team id -> state position


@dataclass(frozen=True)
class FilterRun:
    forecast: np.ndarray
    variance: np.ndarray
    state: np.ndarray
    covariance: np.ndarray


def _column(games: pd.DataFrame, name: str) -> np.ndarray:
    if name not in games.columns:
        return np.full(len(games), np.nan)
    return games[name].to_numpy(dtype=float, na_value=np.nan)


def past_lines(games: pd.DataFrame, market: str) -> np.ndarray:
    """The line an earlier game teaches the ratings. A prepared `past_<market>` column wins."""
    if f"past_{market}" in games.columns:
        return _column(games, f"past_{market}")
    close = _column(games, f"close_{market}")
    return np.where(np.isfinite(close), close, _column(games, f"book_{market}"))


def margin_inputs(games: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Player gap, injury effect and minutes redistribution per game; NaN gap means no forecast."""
    season = games["season"].to_numpy()
    gap = _column(games, "gap_no_injury")
    v10 = _column(games, "gap_injury_v10")
    c9 = _column(games, "gap_injury_c9")
    redistribution = c9 - v10
    # Before 2018-19 the gap is rebuilt from the older player forecast by removing its schedule terms.
    old = season < 2019
    rebuilt = (
        _column(games, "old_player_margin_no_injury")
        - 2.02374
        - 2.36571 * (_column(games, "b2b_away") - _column(games, "b2b_home"))
        - 0.34096 * (_column(games, "three_in_four_away") - _column(games, "three_in_four_home"))
    ) / 0.91247
    use = old & ~np.isfinite(gap)
    gap = np.where(use, rebuilt, gap)
    v10 = np.where(old & ~np.isfinite(v10), 0.0, v10)
    redistribution = np.where(old & ~np.isfinite(redistribution), 0.0, redistribution)
    return gap, v10, redistribution


def total_inputs(games: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Player total (without injuries), its injury effect and the extra noise SD of guessed values.

    The fallbacks look only at games on strictly earlier dates, so they are filled date by date.
    """
    season = games["season"].to_numpy()
    new = _column(games, "player_total_no_injury")
    old = _column(games, "old_player_total_no_injury")
    injury = _column(games, "player_total_injury")
    injury = np.where((season >= 2022) & np.isfinite(injury), injury, 0.0)
    value = np.full(len(games), np.nan)
    extra = np.zeros(len(games))
    differences: list[float] = []
    seen: list[float] = []
    days = games["date_et"].to_numpy()
    order = np.lexsort((games["event_id"].to_numpy(dtype=str), games["tip_ts"].to_numpy(), days))
    start = 0
    while start < len(order):
        stop = start
        while stop < len(order) and days[order[stop]] == days[order[start]]:
            stop += 1
        today = order[start:stop]
        for i in today:
            if season[i] < 2022:
                value[i] = old[i]
            elif np.isfinite(new[i]):
                value[i] = new[i]
            elif np.isfinite(old[i]) and differences:
                value[i] = old[i] + float(np.mean(differences[-FALLBACK_WINDOW:]))
            elif seen:
                value[i] = float(np.mean(seen[-FALLBACK_WINDOW:]))
                extra[i] = FALLBACK_NOISE_SD
        for i in today:
            if season[i] < FIRST_SEASON:
                continue
            observed = new[i] if season[i] >= 2022 else old[i]
            if np.isfinite(observed):
                seen.append(float(observed))
            if season[i] >= 2022 and np.isfinite(new[i]) and np.isfinite(old[i]):
                differences.append(float(new[i] - old[i]))
        start = stop
    return value, injury, extra


def prepare(games: pd.DataFrame, market: str) -> Prepared:
    if market not in MARKETS:
        raise ValueError(f"unknown market {market!r}")
    n = len(games)
    season = games["season"].to_numpy().astype(int)
    playoffs = (games["phase"] == "playoffs").to_numpy().astype(float)
    if market == "margin":
        gap, injury, redistribution = margin_inputs(games)
        neutral = games["neutral"].to_numpy().astype(bool)
        columns = [
            np.where(neutral, 0.0, 1.0),
            gap,
            injury,
            redistribution,
            _column(games, "b2b_away") - _column(games, "b2b_home"),
            _column(games, "three_in_four_away") - _column(games, "three_in_four_home"),
            _column(games, "altitude"),
            gap * playoffs,
            np.where(neutral, 0.0, playoffs),
        ]
        away_sign, extra = -1.0, np.zeros(n)
    else:
        player, injury, extra = total_inputs(games)
        columns = [
            np.ones(n),
            player - TOTAL_BASE,
            injury,
            _column(games, "b2b_home") + _column(games, "b2b_away"),
            playoffs,
        ]
        away_sign = 1.0
    terms = np.column_stack(columns)
    usable = np.isfinite(terms).all(axis=1) & (season >= FIRST_SEASON)

    days = games["date_et"].to_numpy()
    order = np.lexsort((games["event_id"].to_numpy(dtype=str), games["tip_ts"].to_numpy(), days))
    home = games["home_id"].to_numpy(dtype=str)
    away = games["away_id"].to_numpy(dtype=str)
    first_team = terms.shape[1]
    teams: dict[str, int] = {}
    index = np.zeros((n, first_team + 2), dtype=np.intp)
    value = np.zeros((n, first_team + 2))
    index[:, :first_team] = np.arange(first_team)
    value[:, :first_team] = terms
    dates: list[tuple[int, int, list[int]]] = []
    last_day = None
    for i in order:
        if not usable[i]:
            continue
        for slot, team, sign in ((first_team, home[i], 1.0), (first_team + 1, away[i], away_sign)):
            index[i, slot] = teams.setdefault(team, first_team + len(teams))
            value[i, slot] = sign
        if days[i] != last_day:
            last_day = days[i]
            dates.append((date.fromisoformat(last_day).toordinal(), int(season[i]), []))
        dates[-1][2].append(int(i))
    return Prepared(
        market=market,
        dates=dates,
        index=index,
        value=value,
        extra_sd=extra,
        line=past_lines(games, market),
        score=_column(games, market),
        season=season,
        teams=teams,
    )


def run_prepared(data: Prepared, settings: Settings, *, use_lines: bool, clip: float = CLIP_SD) -> FilterRun:
    """One walk-forward pass. Rows that are not usable stay NaN and never touch the state."""
    if settings.market != data.market:
        raise ValueError(f"settings for {settings.market} used on {data.market}")
    terms = MARGIN_TERMS if data.market == "margin" else TOTAL_TERMS
    n_terms = len(terms)
    size = n_terms + max(LEAGUE_SLOTS, len(data.teams))
    teams = slice(n_terms, size)
    diagonal = np.arange(n_terms, size)
    x = np.zeros(size)
    x[:n_terms] = [mean for _, mean, _ in terms]
    variance = np.full(size, settings.tau_s**2)
    variance[:n_terms] = [sd**2 for _, _, sd in terms]
    p = np.diag(variance)

    forecast = np.full(len(data.line), np.nan)
    forecast_var = np.full(len(data.line), np.nan)
    previous: tuple[int, int] | None = None
    for day, season, rows in data.dates:
        if previous is not None:
            last_day, last_season = previous
            if season != last_season:
                x[teams] *= settings.rho
                p[teams, :] *= settings.rho
                p[:, teams] *= settings.rho
                p[diagonal, diagonal] += settings.tau_s**2
                if data.market == "total":
                    p[0, 0] += settings.tau_level**2
            else:
                elapsed = day - last_day
                p[diagonal, diagonal] += settings.q_team**2 * elapsed
                # Position 0 is home advantage for the margin and the league level for the total.
                drift = settings.q_home if data.market == "margin" else settings.q_level
                p[0, 0] += drift**2 * elapsed
        previous = (day, season)

        for i in rows:
            at, a = data.index[i], data.value[i]
            forecast[i] = a @ x[at]
            forecast_var[i] = a @ (a @ p[at])[at] + (data.extra_sd[i] ** 2)
        for i in rows:
            at, a = data.index[i], data.value[i]
            readings = ((data.line[i], settings.r_line),) if use_lines else ()
            for reading, noise in (*readings, (data.score[i], settings.r_score)):
                if not math.isfinite(reading):
                    continue
                pa = a @ p[at]
                spread = a @ pa[at] + (noise + data.extra_sd[i]) ** 2
                surprise = reading - a @ x[at]
                limit = clip * math.sqrt(spread)
                surprise = min(max(surprise, -limit), limit)
                x += pa * (surprise / spread)
                p -= np.multiply.outer(pa, pa / spread)
    return FilterRun(forecast, forecast_var, x, p)


def run_filter(games: pd.DataFrame, market: str, settings: Settings, *, use_lines: bool) -> pd.DataFrame:
    """event_id, forecast, variance (state uncertainty only) for every row, in the order given."""
    run = run_prepared(prepare(games, market), settings, use_lines=use_lines)
    return pd.DataFrame(
        {"event_id": games["event_id"].to_numpy(), "forecast": run.forecast, "variance": run.variance}
    )


def coefficients(
    games: pd.DataFrame, market: str, settings: Settings, *, use_lines: bool
) -> dict[str, float]:
    """The learned non-team terms after the last row of `games`."""
    run = run_prepared(prepare(games, market), settings, use_lines=use_lines)
    terms = MARGIN_TERMS if market == "margin" else TOTAL_TERMS
    return {name: float(run.state[k]) for k, (name, _, _) in enumerate(terms)}


def _free_names(market: str, use_lines: bool) -> list[str]:
    names = ["q_team", "rho", "tau_s", "r_score"]
    names += ["q_home"] if market == "margin" else ["q_level", "tau_level"]
    return names + (["r_line"] if use_lines else [])


def _to_free(name: str, number: float) -> float:
    # rho is searched as the log of the share forgotten over an off-season, so it stays below 1.
    return math.log(1 - number) if name == "rho" else math.log(number)


def _from_free(market: str, names: Sequence[str], free: np.ndarray) -> Settings:
    changes = {}
    for name, u in zip(names, np.clip(free, -12.0, 8.0), strict=True):
        changes[name] = 1 - min(math.exp(u), 1.0) if name == "rho" else math.exp(u)
    return replace(START[market], **changes)


def log_likelihood(data: Prepared, settings: Settings, *, use_lines: bool, seasons: Iterable[int]) -> float:
    """Predictive log likelihood of the next line (O2) or of the next score (O1)."""
    run = run_prepared(data, settings, use_lines=use_lines)
    target = data.line if use_lines else data.score
    noise = settings.r_line if use_lines else settings.r_score
    keep = np.isin(data.season, list(seasons)) & np.isfinite(run.forecast) & np.isfinite(target)
    var = run.variance[keep] - data.extra_sd[keep] ** 2 + (noise + data.extra_sd[keep]) ** 2
    error = target[keep] - run.forecast[keep]
    return float(-0.5 * np.sum(np.log(2 * math.pi * var) + error**2 / var))


def tune(
    games: pd.DataFrame,
    market: str,
    *,
    use_lines: bool,
    score_seasons: Iterable[int],
    max_evaluations: int = 350,
    prior_sd: float = 0.7,
) -> Settings:
    seasons = sorted(score_seasons)
    data = prepare(games[games["season"] <= seasons[-1]], market)
    names = _free_names(market, use_lines)
    start = np.array([_to_free(n, getattr(START[market], n)) for n in names])

    def loss(free: np.ndarray) -> float:
        settings = _from_free(market, names, free)
        penalty = 0.5 * float(np.sum(((free - start) / prior_sd) ** 2))
        return penalty - log_likelihood(data, settings, use_lines=use_lines, seasons=seasons)

    simplex = np.vstack([start, start + 0.6 * np.eye(len(start))])
    found = minimize(
        loss,
        start,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "maxfev": max_evaluations, "xatol": 0.02, "fatol": 0.05},
    )
    return _from_free(market, names, found.x)


def settings_from_dict(data: dict) -> dict[str, dict[str, Settings]]:
    return {name: {m: Settings.from_dict(data[name][m]) for m in MARKETS} for name in OBSERVERS}


def load_settings(which: str = "tuned_2019_2021") -> dict[str, dict[str, Settings]]:
    """`which` is "tuned_2019_2021" (walk-forward seasons) or "final" (frozen version)."""
    return settings_from_dict(json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))[which])


def main() -> None:
    from scripts.nba_research.overhaul_261221.common import heavy_slot

    games, _ = load_training()
    sets = {
        "tuned_2019_2021": games[games["season"] <= max(TUNE_SEASONS)],
        "final": games[games["date_et"] < FINAL_FROM_ET],
    }
    out: dict = {}
    for label, frame in sets.items():
        seasons = TUNE_SEASONS if label == "tuned_2019_2021" else range(2019, 2027)
        out[label] = {}
        for observer, use_lines in OBSERVERS.items():
            out[label][observer] = {}
            for market in MARKETS:
                with heavy_slot(f"own view tune {label} {observer} {market}"):
                    began = time.perf_counter()
                    found = tune(frame, market, use_lines=use_lines, score_seasons=seasons)
                    took = time.perf_counter() - began
                out[label][observer][market] = found.to_dict()
                shown = {k: round(v, 4) for k, v in found.to_dict().items() if k != "market"}
                print(f"{label} {observer} {market} ({took:.0f} s): {shown}", flush=True)
    SETTINGS_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
