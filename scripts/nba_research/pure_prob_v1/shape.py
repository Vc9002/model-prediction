"""One joint distribution of home and away score per game, and every chance read off it.

The lattice is the one of `overhaul_261221/joint.py`: margins -80..80 without 0 (no ties), totals 90..420,
and a total always has the parity of its margin. Only that file's arithmetic is reused. Every width here
is fitted on this model's own earlier forecast errors, and every game has its own width.

Overtime is not among the allowed inputs, so its share is a hidden mixture: close games have a chance of a
second, higher total. Weak priors hold it near what 5 extra minutes on 48 give.

Where the numbers come from. None is read off a line-centred shape (`overhaul_261221/fit_shape.py` or its
output).
- Fitted here, on this model's own errors in seasons before the target: both widths and their slopes, the
  blowout part's share and ratio, the |margin| weights and how far they are pulled to 1, the total's shift,
  and the overtime chance and points.
- Arithmetic: OVERTIME_SHARE is 5 minutes over 48. The overtime points prior is that share of the average
  total, the overtime width follows from the longer game, and the overtime chance prior is the model's own
  chance of a tie after 48 minutes followed by 5 more minutes (`_overtime_prior`).
- Typed by judgement: OVERTIME_PRIOR_SD (how loosely those priors hold) and the two search bounds.
- Lattice size and the number of |margin| weights (15) come from `joint.py`: they say where scores can lie.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from scripts.nba_research.overhaul_261221.joint import (
    ABS_MARGINS,
    KEY_MARGINS,
    MARGIN_MAX,
    MARGINS,
    TOTAL_MAX,
    TOTAL_MIN,
    TOTALS,
    full_log_g,
    margin_terms,
)

OVERTIME_SHARE = 5.0 / 48.0  # one overtime against regulation, in minutes
OVERTIME_RATIO = float(np.sqrt(1.0 + OVERTIME_SHARE))  # width grows with the root of the minutes played
OVERTIME_PRIOR_SD = (0.8, 0.1, 3.0)  # logit at margin 0, logit per point of margin, points
WIDE_LOG_RATIO = (0.05, 1.1)  # search bounds: the blowout part is the wider one, at most three times
WIDE_LOGIT = (-6.0, 0.0)  # and the smaller one
_ROOT = 0.5 * np.log(2 * np.pi)
_BLOCK = 1000


@dataclass(frozen=True)
class Shape:
    """Widths are exp(level + slopes . facts); the centre's own variance is added on top."""

    margin_level: float
    margin_slopes: tuple[float, ...]
    wide_share: float
    wide_ratio: float  # width of the blowout part against the main part
    log_g: tuple[float, ...]
    total_level: float
    total_slopes: tuple[float, ...]
    total_shift: float  # regulation centre minus the forecast mean, which includes overtime games
    ot_alpha: float  # logit P(overtime | |margin| = k) = alpha + beta * k
    ot_beta: float
    ot_points: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Shape:
        return cls(**{k: tuple(v) if isinstance(v, list | tuple) else float(v) for k, v in d.items()})


@dataclass(frozen=True)
class Chance:
    """P(yes) and P(push), both out of 1; P(no) is the rest."""

    p: np.ndarray
    push: np.ndarray

    @property
    def p_no_push(self) -> np.ndarray:
        """P(yes) given that the bet is decided."""
        return self.p / (1.0 - self.push)


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def _hypot(width: np.ndarray, variance: np.ndarray) -> np.ndarray:
    return np.sqrt(width**2 + variance)


class ScoreDistribution:
    """The joint distribution of a set of games, one row per game."""

    def __init__(
        self,
        shape: Shape,
        margin_centre: np.ndarray,
        total_centre: np.ndarray,
        margin_var: np.ndarray,
        total_var: np.ndarray,
        facts: np.ndarray,
    ) -> None:
        arrays = [np.asarray(v, dtype=float) for v in (margin_centre, total_centre, margin_var, total_var)]
        if not all(np.isfinite(v).all() for v in (*arrays, np.asarray(facts, dtype=float))):
            raise ValueError("a game has no finite centre, variance or width fact")
        self.shape = shape
        a, c, vm, vt = arrays
        wm = np.exp(shape.margin_level + facts @ np.array(shape.margin_slopes))
        wt = np.exp(shape.total_level + facts @ np.array(shape.total_slopes))
        terms = margin_terms(
            a, _hypot(wm, vm), _hypot(shape.wide_ratio * wm, vm), shape.wide_share, full_log_g(shape.log_g)
        )
        self.margin_pmf = terms.p  # (games, 161) over MARGINS
        self._log_margin = terms.log_p
        self._overtime = _sigmoid(shape.ot_alpha + shape.ot_beta * ABS_MARGINS)
        self._parts: tuple[tuple[np.ndarray, np.ndarray], ...] = (
            (c + shape.total_shift, _hypot(wt, vt)),
            (c + shape.total_shift + shape.ot_points, _hypot(OVERTIME_RATIO * wt, vt)),
        )
        self.total_pmf = self._total()

    def __len__(self) -> int:
        return len(self.margin_pmf)

    def take(self, rows: np.ndarray) -> ScoreDistribution:
        """The same distribution for some of the games, in the order given."""
        out = copy.copy(self)
        out.margin_pmf, out.total_pmf = self.margin_pmf[rows], self.total_pmf[rows]
        out._log_margin = self._log_margin[rows]
        out._parts = tuple((centre[rows], sigma[rows]) for centre, sigma in self._parts)
        return out

    def _density(self, part: int, parity: int, rows: Any = slice(None)) -> np.ndarray:
        """P(total | parity, overtime or not) over TOTALS, zero where the parity is wrong."""
        centre, sigma = self._parts[part]
        out = np.zeros((len(centre[rows]), len(TOTALS)))
        first = (TOTAL_MIN + parity) % 2
        exponent = -0.5 * ((TOTALS[first::2] - centre[rows][:, None]) / sigma[rows][:, None]) ** 2
        density = np.exp(exponent - exponent.max(axis=1, keepdims=True))
        out[:, first::2] = density / density.sum(axis=1, keepdims=True)
        return out

    def _total(self) -> np.ndarray:
        out = np.zeros((len(self), len(TOTALS)))
        for parity in (0, 1):
            cols = MARGINS % 2 == parity
            late = self.margin_pmf[:, cols] @ self._overtime[cols]
            for part, weight in ((0, self.margin_pmf[:, cols].sum(axis=1) - late), (1, late)):
                out += weight[:, None] * self._density(part, parity)
        return out

    def table(self, i: int) -> np.ndarray:
        """P[margin, total] of game `i` over MARGINS x TOTALS; the row of margin 0 is empty."""
        out = np.zeros((len(MARGINS), len(TOTALS)))
        for parity in (0, 1):
            cols = MARGINS % 2 == parity
            mass, late = self.margin_pmf[i, cols], self._overtime[cols]
            row = [i]
            out[cols] = np.outer(mass * (1 - late), self._density(0, parity, row)[0])
            out[cols] += np.outer(mass * late, self._density(1, parity, row)[0])
        return out

    @property
    def p_home(self) -> np.ndarray:
        return self.margin_pmf[:, MARGINS > 0].sum(axis=1)

    @staticmethod
    def _moments(pmf: np.ndarray, support: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = pmf @ support
        return mean, np.sqrt(np.maximum(pmf @ support.astype(float) ** 2 - mean**2, 0.0))

    def margin_moments(self) -> tuple[np.ndarray, np.ndarray]:
        return self._moments(self.margin_pmf, MARGINS)

    def total_moments(self) -> tuple[np.ndarray, np.ndarray]:
        return self._moments(self.total_pmf, TOTALS)

    def _above(self, pmf: np.ndarray, support: np.ndarray, x: Any) -> Chance:
        x = np.broadcast_to(np.asarray(x, dtype=float), (len(self),))[:, None]
        return Chance((pmf * (support > x)).sum(axis=1), (pmf * (support == x)).sum(axis=1))

    def p_cover(self, home_line: Any) -> Chance:
        """Home side of a spread, written the usual way: -5.5 needs a home win by 6 or more."""
        return self._above(self.margin_pmf, MARGINS, -np.asarray(home_line, dtype=float))

    def p_over(self, total_line: Any) -> Chance:
        return self._above(self.total_pmf, TOTALS, total_line)

    def log_pmf(self, margin: Any, total: Any) -> np.ndarray:
        """log P(margin, total); -inf for a tie, a wrong parity or a score off the lattice."""
        margin, total = np.asarray(margin, dtype=float), np.asarray(total, dtype=float)
        rows = np.arange(len(self))
        ok = (margin % 1 == 0) & (np.abs(margin) <= MARGIN_MAX) & (margin != 0)
        ok &= (total >= TOTAL_MIN) & (total <= TOTAL_MAX) & ((total - margin) % 2 == 0)
        m = np.where(ok, margin, 2).astype(int)
        t = np.where(ok, total, TOTAL_MIN + (m % 2)).astype(int)
        given = np.zeros((2, len(self)))
        for parity in (0, 1):
            pick = m % 2 == parity
            for part in (0, 1):
                given[part, pick] = self._density(part, parity, rows[pick])[
                    np.arange(pick.sum()), t[pick] - TOTAL_MIN
                ]
        late = self._overtime[m + MARGIN_MAX]
        with np.errstate(divide="ignore"):
            out = self._log_margin[rows, m + MARGIN_MAX] + np.log((1 - late) * given[0] + late * given[1])
        return np.where(ok, out, -np.inf)

    def interval(self, which: str, share: float) -> tuple[np.ndarray, np.ndarray]:
        """Central interval holding at least `share` of the mass, as whole scores, ends included."""
        pmf, support = (self.margin_pmf, MARGINS) if which == "margin" else (self.total_pmf, TOTALS)
        below = np.cumsum(pmf, axis=1)
        tail = (1 - share) / 2
        low = support[np.argmax(below >= tail, axis=1)]
        high = support[np.argmax(below >= 1 - tail, axis=1)]
        return low, high


# ---- fitting on the model's own earlier errors -----------------------------------------------------------


def _log_normal(x: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return -0.5 * (x / sigma) ** 2 - np.log(sigma) - _ROOT


def _mix(x: np.ndarray, width: np.ndarray, variance: np.ndarray, share: float, ratio: float) -> np.ndarray:
    narrow = np.log1p(-share) + _log_normal(x, _hypot(width, variance))
    return np.logaddexp(narrow, np.log(share) + _log_normal(x, _hypot(ratio * width, variance)))


def _log_g_step(
    margin: np.ndarray,
    a: np.ndarray,
    width: np.ndarray,
    variance: np.ndarray,
    share: float,
    ratio: float,
    log_g: np.ndarray,
) -> np.ndarray:
    """One round of proportional fitting of the |margin| weights, pulled toward 0 as far as they are noise."""
    expected = np.zeros(KEY_MARGINS)
    full = full_log_g(log_g)
    for at in range(0, len(a), _BLOCK):
        s = slice(at, at + _BLOCK)
        p = margin_terms(
            a[s], _hypot(width[s], variance[s]), _hypot(ratio * width[s], variance[s]), share, full
        ).p.sum(axis=0)
        expected += [p[ABS_MARGINS == k].sum() for k in range(1, KEY_MARGINS + 1)]
    seen = np.array([(np.abs(margin) == k).sum() for k in range(1, KEY_MARGINS + 1)], dtype=float)
    plain = np.maximum(expected / np.exp(log_g), 1e-9)
    # How much the true weights vary is what is left of their spread after counting noise (1 / games).
    spread = float(np.mean((seen / plain - 1.0) ** 2 - 1.0 / plain))
    if spread <= 0:
        return np.zeros(KEY_MARGINS)
    # The prior counts as 1 / spread games seen exactly as often as the plain curve says.
    pull = 1.0 / spread / plain
    return np.log((seen / plain + pull) / (1 + pull))


def _overtime_prior(
    centre: np.ndarray, width: np.ndarray, variance: np.ndarray, share: float, ratio: float
) -> tuple[float, float]:
    """Line through logit P(overtime | |margin| = k), k = 1..10, if 48 minutes are the plain curve.

    A game level after 48 minutes gets a new margin from 5 more, whose width shrinks with the root of time.
    """
    k = np.arange(1, 11)
    level = np.exp(_mix(-centre, width, variance, share, ratio))
    extra = width * np.sqrt(OVERTIME_SHARE)
    late = (level[:, None] * 2 * np.exp(_log_normal(k[None, :], extra[:, None]))).mean(axis=0)
    ends = sum(
        np.exp(_mix(s * k - centre[:, None], width[:, None], variance[:, None], share, ratio))
        for s in (-1, 1)
    )
    slope, start = np.polyfit(k, np.log(late / np.mean(ends, axis=0)), 1)
    return float(start), float(slope)


def fit_shape(
    margin: np.ndarray,
    total: np.ndarray,
    margin_centre: np.ndarray,
    total_centre: np.ndarray,
    margin_var: np.ndarray,
    total_var: np.ndarray,
    facts: np.ndarray,
    active: Sequence[bool],
) -> Shape:
    """Maximum likelihood, with weak priors on overtime only. `active`: which width facts may be used."""
    keep = np.flatnonzero(active)
    n_facts, used = facts.shape[1], facts[:, keep]
    log_g = np.zeros(KEY_MARGINS)
    near = np.arange(-KEY_MARGINS, KEY_MARGINS + 1)
    n = len(keep)
    free = np.r_[np.log(np.std(margin - margin_centre)), np.zeros(n), -2.0, 0.5]
    bounds = [(None, None)] * (n + 1) + [WIDE_LOGIT, WIDE_LOG_RATIO]

    def margin_loss(v: np.ndarray) -> float:
        width = np.exp(v[0] + used @ v[1:-2])
        share, ratio = float(_sigmoid(v[-2])), float(np.exp(v[-1]))
        lift = np.zeros(len(near))
        lift[near != 0] = np.exp(log_g[np.abs(near[near != 0]) - 1])
        raw = _mix(margin - margin_centre, width, margin_var, share, ratio)
        # The lattice sum of the plain curve is 1 at these widths, so only the reweighted cells change it.
        plain = np.exp(_mix(near - margin_centre[:, None], width[:, None], margin_var[:, None], share, ratio))
        return float(-(raw - np.log1p(plain @ (lift - 1.0))).sum())

    for _ in range(3):
        free = minimize(
            margin_loss, free, method="L-BFGS-B", bounds=bounds, options={"maxiter": 30, "ftol": 1e-7}
        ).x
        width = np.exp(free[0] + used @ free[1:-2])
        share, ratio = float(_sigmoid(free[-2])), float(np.exp(free[-1]))
        for _ in range(3):
            log_g = _log_g_step(margin, margin_centre, width, margin_var, share, ratio, log_g)

    size = np.abs(margin)
    prior = np.array(
        [*_overtime_prior(margin_centre, width, margin_var, share, ratio), OVERTIME_SHARE * np.mean(total)]
    )

    def total_loss(v: np.ndarray) -> float:
        width = np.exp(v[0] + used @ v[1 : 1 + n])
        shift, extra = v[-4], v[-3:]
        late = _sigmoid(extra[0] + extra[1] * size)
        error = total - total_centre - shift
        value = np.logaddexp(
            np.log1p(-late) + _log_normal(error, _hypot(width, total_var)),
            np.log(late) + _log_normal(error - extra[2], _hypot(OVERTIME_RATIO * width, total_var)),
        )
        penalty = 0.5 * (((extra - prior) / np.array(OVERTIME_PRIOR_SD)) ** 2).sum()
        return float(penalty - value.sum())

    guess = np.r_[np.log(np.std(total - total_centre)), np.zeros(n), -1.0, prior]
    end = minimize(total_loss, guess, method="L-BFGS-B", options={"maxiter": 80, "ftol": 1e-7}).x

    def spread_out(slopes: np.ndarray) -> tuple[float, ...]:
        out = np.zeros(n_facts)
        out[keep] = slopes
        return tuple(float(x) for x in out)

    return Shape(
        margin_level=float(free[0]),
        margin_slopes=spread_out(free[1:-2]),
        wide_share=share,
        wide_ratio=ratio,
        log_g=tuple(float(x) for x in log_g),
        total_level=float(end[0]),
        total_slopes=spread_out(end[1 : 1 + n]),
        total_shift=float(end[-4]),
        ot_alpha=float(end[-3]),
        ot_beta=float(end[-2]),
        ot_points=float(end[-1]),
    )
