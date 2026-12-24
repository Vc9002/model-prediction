"""The part every model shares (plan section 5): monthly refits, the score grid, the three forecasts."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date
from math import exp, log

import numpy as np
from sklearn.linear_model import LogisticRegression, PoissonRegressor

from . import env
from .context import Day
from .model import Row

FIT_FROM_PLAYING_DATE = 60
MAX_RUNS = 30
HOME_TIE_WIN = 0.52
SHRINK = 500.0
_RUNS = np.arange(MAX_RUNS + 1)
_MARGIN = np.subtract.outer(_RUNS, _RUNS).astype(float)  # rows are the home score
_TOTAL = np.add.outer(_RUNS, _RUNS).ravel()
_HOME_AHEAD = _MARGIN > 0


@dataclass(frozen=True, slots=True)
class Target:
    pk: int
    season: int
    date: date
    playing_date: int
    innings: int


@dataclass(frozen=True, slots=True)
class Forecast:
    pk: int
    season: int
    date: date
    home_mean: float
    away_mean: float
    margin: float
    total: float
    win: float  # home win chance from the grid, level-corrected
    logit_win: float  # from the v8 inputs; equals `win` without them or before the first fit


def targets_of(days: list[Day]) -> list[Target]:
    return [
        Target(c.game.pk, c.game.season, today.date, today.playing_date, c.game.innings)
        for today in days
        for c in today.games
    ]


def runs_chances(mean: float, inverse_size: float) -> np.ndarray:
    """Gamma-Poisson chances of 0..30 runs; inverse_size 0 is Poisson."""
    if inverse_size > 0:
        size = 1.0 / inverse_size
        step = mean / (size + mean)
        first = (size / (size + mean)) ** size
        ratios = (size + _RUNS[1:] - 1.0) / _RUNS[1:] * step
    else:
        first = exp(-mean)
        ratios = mean / _RUNS[1:]
    return first * np.concatenate(([1.0], np.cumprod(ratios)))


def grid_forecasts(home: np.ndarray, away: np.ndarray) -> tuple[float, float, float]:
    """(margin, unshifted total, home win chance) of the independent score grid.

    A tied score becomes a one-run win, the home team's 52% of the time, so
    one run is added to the total.
    """
    grid = np.outer(home, away)
    mass = grid.sum()
    ties = np.diagonal(grid)
    tied = ties.sum()
    win = (grid[_HOME_AHEAD].sum() + HOME_TIE_WIN * tied) / mass
    margin = ((grid * _MARGIN).sum() + (2.0 * HOME_TIE_WIN - 1.0) * tied) / mass
    totals = np.zeros(2 * MAX_RUNS + 2)
    totals[: 2 * MAX_RUNS + 1] = np.bincount(_TOTAL, weights=grid.ravel())
    totals[2 * _RUNS] -= ties
    totals[2 * _RUNS + 1] += ties
    cumulative = np.cumsum(totals) / totals.sum()
    k = int(np.searchsorted(cumulative, 0.5))
    below = cumulative[k - 1] if k else 0.0
    median = k - 0.5 + (0.5 - below) / (cumulative[k] - below)
    return float(margin), float(median), float(win)


def _logit(p: float) -> float:
    return log(p / (1.0 - p))


@dataclass(slots=True)
class _Past:
    """One finished game with the forecast this model made for it."""

    target: Target
    row: Row
    home_runs: int
    away_runs: int
    home_mean: float
    away_mean: float
    total: float  # unshifted
    win: float  # uncorrected
    after_first_fit: bool
    v8: tuple | None


class _Fit:
    def __init__(self, width: int) -> None:
        self.coef = np.array([0.0, 0.0] + [1.0] * width)  # A_home, A_away, weights
        self.fitted = False
        self.inverse_size = 0.0
        self.level = 0.0
        self.shift = 0.0
        self.logistic: LogisticRegression | None = None

    def means(self, row: Row) -> tuple[float, float]:
        out = []
        for side in (0, 1):
            linear = self.coef[side] + float(np.dot(self.coef[2:], row.features[side]))
            out.append(exp(row.offset[side] + linear))
        return out[0], out[1]

    def refit(self, past: list[_Past]) -> None:
        train = [p for p in past if p.target.playing_date >= FIT_FROM_PLAYING_DATE]
        if train:
            design, response, weight = [], [], []
            for p in train:
                for side, runs in enumerate((p.home_runs, p.away_runs)):
                    exposure = exp(p.row.offset[side])
                    design.append((1.0 - side, float(side), *p.row.features[side]))
                    response.append(runs / exposure)
                    weight.append(exposure)
            regression = PoissonRegressor(
                alpha=0.0, fit_intercept=False, solver="newton-cholesky", tol=1e-10, max_iter=200
            )
            regression.fit(np.array(design), np.array(response), sample_weight=np.array(weight))
            self.coef = regression.coef_
            self.fitted = True
            with_inputs = [p for p in train if p.v8 is not None and p.home_runs != p.away_runs]
            labels = [p.home_runs > p.away_runs for p in with_inputs]
            if len(set(labels)) == 2:
                self.logistic = LogisticRegression(max_iter=2_000, solver="lbfgs")
                self.logistic.fit(np.array([p.v8 for p in with_inputs]), np.array(labels))

        own = [p for p in past if p.after_first_fit]
        if not own:
            return
        excess = spread = 0.0
        for p in own:
            for runs, mean in ((p.home_runs, p.home_mean), (p.away_runs, p.away_mean)):
                excess += (runs - mean) ** 2 - mean
                spread += mean**2
        self.inverse_size = max(0.0, excess / spread)
        decided = [p for p in own if p.home_runs != p.away_runs]
        rate = sum(p.home_runs > p.away_runs for p in decided) / len(decided) if decided else 0.0
        if 0.0 < rate < 1.0:
            average = sum(p.win for p in decided) / len(decided)
            self.level = len(decided) / (len(decided) + SHRINK) * (_logit(rate) - _logit(average))
        misses = [p.home_runs + p.away_runs - p.total for p in own]
        self.shift = len(misses) / (len(misses) + SHRINK) * float(np.median(misses))


def run_model(
    targets: list[Target],
    rows: dict[int, Row],
    results: dict[int, tuple[int, int, date]],
    deadline: env.Deadline,
    v8: dict[int, tuple] | None = None,
) -> tuple[dict[int, Forecast], date | None]:
    """Forecast every target that has inputs, in date order.

    `results` holds (home runs, away runs, date known) and is used only from
    the day after that date. Returns the forecasts and the first fit's date.
    """
    by_date: dict[date, list[Target]] = {}
    for target in targets:
        if target.pk in rows:
            by_date.setdefault(target.date, []).append(target)
    out: dict[int, Forecast] = {}
    past: list[_Past] = []
    waiting: list[tuple[date, _Past]] = []
    fit: _Fit | None = None
    month = None
    first_fit = None
    for today in sorted(by_date):
        deadline.check()
        games = by_date[today]
        if fit is None:
            fit = _Fit(len(rows[games[0].pk].features[0]))
        ready = [p for known, p in waiting if known < today]
        waiting = [(known, p) for known, p in waiting if known >= today]
        past.extend(ready)
        if (today.year, today.month) != month:
            month = (today.year, today.month)
            fit.refit(past)
            if fit.fitted and first_fit is None:
                first_fit = today
        for target in games:
            row = rows[target.pk]
            home_mean, away_mean = fit.means(row)
            margin, total, win = grid_forecasts(
                runs_chances(home_mean, fit.inverse_size), runs_chances(away_mean, fit.inverse_size)
            )
            corrected = 1.0 / (1.0 + exp(-(_logit(win) + fit.level)))
            inputs = None if v8 is None else v8[target.pk]
            logit_win = corrected
            if inputs is not None and fit.logistic is not None:
                logit_win = float(fit.logistic.predict_proba(np.array([inputs]))[0, 1])
            out[target.pk] = Forecast(
                target.pk,
                target.season,
                target.date,
                home_mean,
                away_mean,
                margin,
                total + fit.shift,
                corrected,
                logit_win,
            )
            if target.pk in results:
                home_runs, away_runs, known = results[target.pk]
                waiting.append(
                    (
                        known,
                        _Past(
                            target,
                            row,
                            home_runs,
                            away_runs,
                            home_mean,
                            away_mean,
                            total,
                            win,
                            fit.fitted,
                            inputs,
                        ),
                    )
                )
    return out, first_fit


def quiet_fits() -> None:
    """Turn solver convergence warnings into errors so a bad fit stops the run."""
    from sklearn.exceptions import ConvergenceWarning

    warnings.filterwarnings("error", category=ConvergenceWarning)
