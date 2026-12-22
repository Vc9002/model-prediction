"""One table of P(home margin, game total) on whole-number scores, and everything read off it.

Margins are -80..80 without 0 (no ties), totals 90..420, and a total always has the parity of its margin.
`a` is the margin centre and `c` the total centre. They are parameters of the table and not its median:
key-number weights and the overtime lump move the median, so use `*_centre` and `*_fair` to convert.

Every "chance" is P(X > x | no push), taken on the half-point grid and joined linearly. The fair line is
the x where it is 50%.

Read-offs are exact sums over the table. Only the inversion of a total to its centre starts from a closed
form, and it finishes on the exact sums. numpy, scipy and the standard library only, so this file can move
into the production package unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
from scipy.special import ndtr, ndtri

MARGIN_MAX = 80
MARGINS = np.arange(-MARGIN_MAX, MARGIN_MAX + 1)  # 0 is kept as an index and carries no mass
ABS_MARGINS = np.abs(MARGINS)
TOTAL_MIN, TOTAL_MAX = 90, 420
TOTALS = np.arange(TOTAL_MIN, TOTAL_MAX + 1)
KEY_MARGINS = 15  # log weights exist for |margin| 1..15
CENTRE_LIMIT = 60.0  # margin centres searched by the inversion; anything further is NaN
_FLAT = 1e-12  # chances this close to the target count as a flat stretch
_LOG_ROOT_2PI = 0.5 * np.log(2 * np.pi)
_CHUNK = 2000  # games per block, to keep memory small


@dataclass(frozen=True)
class MarginShape:
    sigma: float
    sigma_wide: float
    wide_share: float = 0.0
    log_g: tuple[float, ...] = ()  # log weights for |margin| = 1..15; 0 beyond


@dataclass(frozen=True)
class OvertimeCurve:
    """logit P(overtime | |margin| = k) = alpha + beta*k + gamma*k^2, gamma <= 0."""

    alpha: float
    beta: float
    gamma: float


@dataclass(frozen=True)
class TotalShape:
    sigma: float  # without overtime
    sigma_ot: float
    ot_shift: float = 0.0


@dataclass(frozen=True)
class JointShape:
    version: str  # "W1" or "W2"
    margin: MarginShape
    total: TotalShape
    overtime: OvertimeCurve | None


def widen(shape: JointShape, extra_sd_margin: float, extra_sd_total: float) -> JointShape:
    """Add independent uncertainty about the centre: its variance goes into every component."""

    def grow(sigma: float, extra: float) -> float:
        return float(np.hypot(sigma, extra))

    margin = replace(
        shape.margin,
        sigma=grow(shape.margin.sigma, extra_sd_margin),
        sigma_wide=grow(shape.margin.sigma_wide, extra_sd_margin),
    )
    total = replace(
        shape.total,
        sigma=grow(shape.total.sigma, extra_sd_total),
        sigma_ot=grow(shape.total.sigma_ot, extra_sd_total),
    )
    return replace(shape, margin=margin, total=total)


def shape_to_dict(shape: JointShape) -> dict[str, Any]:
    out = asdict(shape)
    out["margin"]["log_g"] = list(shape.margin.log_g)
    return out


def shape_from_dict(d: Mapping[str, Any]) -> JointShape:
    margin = dict(d["margin"])
    margin["log_g"] = tuple(float(v) for v in margin.get("log_g", ()))
    overtime = d.get("overtime")
    return JointShape(
        version=str(d["version"]),
        margin=MarginShape(**margin),
        total=TotalShape(**d["total"]),
        overtime=None if overtime is None else OvertimeCurve(**overtime),
    )


# ---- margin -------------------------------------------------------------------------------------------


@dataclass
class MarginTerms:
    """Margin probabilities for a vector of centres, one row each over `MARGINS`."""

    p: np.ndarray
    log_p: np.ndarray
    wide: np.ndarray  # posterior share of the wide component, per cell
    z: np.ndarray  # (m - a) / sigma
    z_wide: np.ndarray


def full_log_g(log_g: tuple[float, ...] | np.ndarray) -> np.ndarray:
    out = np.zeros(len(MARGINS))
    for k, value in enumerate(log_g, start=1):
        out[ABS_MARGINS == k] = value
    out[MARGIN_MAX] = -np.inf
    return out


def margin_terms(
    a: np.ndarray,
    sigma: float | np.ndarray,
    sigma_wide: float | np.ndarray,
    wide_share: float,
    log_g_full: np.ndarray,
) -> MarginTerms:
    """`a` is (n,); the widths are scalars or one per row."""
    a = np.asarray(a, dtype=float)[:, None]
    sigma = np.reshape(np.asarray(sigma, dtype=float), (-1, 1))
    sigma_wide = np.reshape(np.asarray(sigma_wide, dtype=float), (-1, 1))
    z = (MARGINS - a) / sigma
    z_wide = (MARGINS - a) / sigma_wide
    narrow = -0.5 * z**2 - np.log(sigma)
    if wide_share > 0:
        narrow = narrow + np.log1p(-wide_share)
        broad = -0.5 * z_wide**2 - np.log(sigma_wide) + np.log(wide_share)
        mixed = np.logaddexp(narrow, broad)
        wide = np.exp(broad - mixed)
    else:
        mixed = narrow
        wide = np.zeros_like(z)
    raw = mixed + log_g_full
    top = raw.max(axis=1, keepdims=True)
    weight = np.exp(raw - top)
    mass = weight.sum(axis=1, keepdims=True)
    return MarginTerms(weight / mass, raw - top - np.log(mass), wide, z, z_wide)


def overtime_chance(curve: OvertimeCurve | None, abs_margin: np.ndarray) -> np.ndarray:
    k = np.asarray(abs_margin, dtype=float)
    if curve is None:
        return np.zeros_like(k)
    return 1.0 / (1.0 + np.exp(-(curve.alpha + curve.beta * k + curve.gamma * k**2)))


# ---- half-point read-off, shared by margin and total --------------------------------------------------


def _tail(pmf: np.ndarray) -> np.ndarray:
    """(n, K + 1): tail[:, i] = sum of pmf[:, i:], so tail[:, -1] = 0."""
    out = np.zeros((pmf.shape[0], pmf.shape[1] + 1))
    out[:, :-1] = np.cumsum(pmf[:, ::-1], axis=1)[:, ::-1]
    return out


def _at_half_point(
    pmf: np.ndarray, tail: np.ndarray, low: int, j: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chance at x = j/2 per row, with the integer k = j // 2 and P(X = k) where x is whole, else 0.

    With A = P(X > k): A at x = k + 0.5, A / (1 - P(X = k)) at x = k. (At k - 0.5 it is the A of k - 1.)
    """
    rows = np.arange(len(j))
    k = j // 2
    size = pmf.shape[1]
    above = tail[rows, np.clip(k + 1 - low, 0, size)]
    inside = (k >= low) & (k < low + size)
    push = np.where((j % 2 == 0) & inside, pmf[rows, np.clip(k - low, 0, size - 1)], 0.0)
    return above / (1.0 - push), k, push


def chance(pmf: np.ndarray, low: int, x: np.ndarray) -> np.ndarray:
    """P(X > x | no push) per row of `pmf`, whose columns are the whole numbers from `low`."""
    tail = _tail(pmf)
    j = np.floor(2 * x).astype(np.int64)
    share = 2 * x - j
    first = _at_half_point(pmf, tail, low, j)[0]
    second = _at_half_point(pmf, tail, low, j + 1)[0]
    return (1 - share) * first + share * second


def chance_indicator(pmf: np.ndarray, low: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(chance, h) with d chance = sum over columns of h * d pmf, for any change that keeps the total
    mass at 1. This is what Newton steps and fit gradients need."""
    tail = _tail(pmf)
    support = low + np.arange(pmf.shape[1])
    j = np.floor(2 * x).astype(np.int64)
    share = 2 * x - j
    value = np.zeros(len(j))
    h = np.zeros_like(pmf)
    for step, weight in ((0, 1 - share), (1, share)):
        at, k, push = _at_half_point(pmf, tail, low, j + step)
        value += weight * at
        k = k[:, None]
        whole = ((j + step) % 2 == 0)[:, None]
        part = (support > k) + whole * at[:, None] * (support == k)
        h += (weight / (1.0 - push))[:, None] * part
    return value, h


def _fair_line(pmf: np.ndarray, low: int) -> np.ndarray:
    """The x where the chance is 50%; the middle of the stretch when it is flat there."""
    n, size = pmf.shape
    above = _tail(pmf)[:, 1:]
    values = np.empty((n, 2 * size))
    values[:, 0::2] = above / (1.0 - pmf)
    values[:, 1::2] = above
    xs = low + 0.5 * np.arange(2 * size)
    rows = np.arange(n)

    def crossing(i: np.ndarray, level: float) -> np.ndarray:
        """x between grid points i - 1 and i where the line joining them reaches `level`."""
        i = np.clip(i, 1, 2 * size - 1)
        before, after = values[rows, i - 1], values[rows, i]
        drop = before - after
        part = np.divide(before - level, drop, out=np.zeros(n), where=drop > 0)
        return xs[i - 1] + 0.5 * np.clip(part, 0.0, 1.0)

    left = crossing((values > 0.5 + _FLAT).sum(axis=1), 0.5 + _FLAT)
    right = crossing((values >= 0.5 - _FLAT).sum(axis=1), 0.5 - _FLAT)
    return 0.5 * (left + right)


# ---- root finding -------------------------------------------------------------------------------------


def solve_increasing(
    f: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    start: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    *,
    tol: float = 1e-11,
    steps: int = 100,
) -> np.ndarray:
    """Roots of increasing functions, one per element, by Newton kept inside a shrinking bracket.

    `f(x, index)` returns values and slopes for the elements `index`.
    """
    x = np.clip(start, low, high).astype(float)
    low, high = np.array(low, dtype=float), np.array(high, dtype=float)
    active = np.arange(len(x))
    for _ in range(steps):
        if not len(active):
            break
        value, slope = f(x[active], active)
        high[active] = np.where(value > 0, x[active], high[active])
        low[active] = np.where(value <= 0, x[active], low[active])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            step = x[active] - value / slope
        inside = (step > low[active]) & (step < high[active])
        moved = np.where(inside, step, 0.5 * (low[active] + high[active]))
        done = (np.abs(value) < tol) | (high[active] - low[active] < 1e-12)
        x[active] = np.where(done, x[active], moved)
        active = active[~done]
    return x


# ---- total --------------------------------------------------------------------------------------------


def total_chance_closed(
    x: np.ndarray,
    c: np.ndarray,
    weights: np.ndarray,
    sigma: float | np.ndarray,
    sigma_ot: float | np.ndarray,
    shift: float,
) -> np.ndarray:
    """P(T > x | no push) without summing the lattice: Euler-Maclaurin on steps of 2.

    `weights[n, parity, overtime]` is the margin mass behind each of the four densities.
    """
    centre = np.stack([c, c + shift], axis=-1)  # (n, overtime)
    width = np.stack(np.broadcast_arrays(sigma * np.ones_like(c), sigma_ot * np.ones_like(c)), axis=-1)
    j = np.floor(2 * x).astype(np.int64)
    share = 2 * x - j

    def at(half: np.ndarray) -> np.ndarray:
        k = half // 2
        total = np.zeros(len(c))
        for parity in (0, 1):
            first = k + 1 + (parity - (k + 1)) % 2
            z = (first[:, None] - 1 - centre) / width
            survive = ndtr(-z) - z * np.exp(-0.5 * z**2 - _LOG_ROOT_2PI) / (6 * width**2)
            total += (weights[:, parity] * survive).sum(axis=1)
        z = (k[:, None] - centre) / width
        density = 2 * np.exp(-0.5 * z**2 - _LOG_ROOT_2PI) / width
        push = np.where(half % 2 == 0, (weights[np.arange(len(c)), k % 2] * density).sum(axis=1), 0.0)
        return total / (1.0 - push)

    return (1 - share) * at(j) + share * at(j + 1)


def solve_total_closed(
    x: np.ndarray,
    p: np.ndarray,
    weights: np.ndarray,
    sigma: float | np.ndarray,
    sigma_ot: float | np.ndarray,
    shift: float,
    start: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(c, slope of the chance in c) on the closed form."""
    sigma = np.broadcast_to(sigma, x.shape)
    sigma_ot = np.broadcast_to(sigma_ot, x.shape)
    slopes = np.full(len(x), np.nan)
    nudge = 1e-5

    def f(c: np.ndarray, i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        value = total_chance_closed(x[i], c, weights[i], sigma[i], sigma_ot[i], shift)
        ahead = total_chance_closed(x[i], c + nudge, weights[i], sigma[i], sigma_ot[i], shift)
        slopes[i] = (ahead - value) / nudge
        return value - p[i], slopes[i]

    if start is None:
        start = x + sigma * ndtri(p)
    c = solve_increasing(f, start, x - 150.0, x + 150.0)
    return c, slopes


def total_log_density(t: np.ndarray, centre: np.ndarray, sigma: float | np.ndarray) -> np.ndarray:
    """log P(T = t | parity): twice the normal density, exact to machine precision at these widths."""
    z = (t - centre) / sigma
    return np.log(2.0) - 0.5 * z**2 - _LOG_ROOT_2PI - np.log(sigma)


def _log_density_on_table(t: np.ndarray, centre: np.ndarray, sigma: float) -> np.ndarray:
    """log P(T = t | parity) renormalised over the table's totals, as `JointTable.table` holds it."""
    out = np.empty(len(t))
    for parity in (0, 1):
        rows = np.flatnonzero(t % 2 == parity)
        points = TOTALS[(TOTAL_MIN + parity) % 2 :: 2]
        for block in _blocks(len(rows)):
            take = rows[block]
            z = (points - centre[take, None]) / sigma
            exponent = -0.5 * z * z
            top = exponent.max(axis=1)
            mass = np.log(np.exp(exponent - top[:, None]).sum(axis=1)) + top
            out[take] = -0.5 * ((t[take] - centre[take]) / sigma) ** 2 - mass
    return out


# ---- the table ----------------------------------------------------------------------------------------


def _flat(*values: Any) -> tuple[list[np.ndarray], np.ndarray, tuple[int, ...]]:
    """Broadcast, flatten and find the rows where every input is finite."""
    arrays = np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in values])
    shape = arrays[0].shape
    flat = [np.ravel(v) for v in arrays]
    good = np.flatnonzero(np.logical_and.reduce([np.isfinite(v) for v in flat]))
    return [v[good] for v in flat], good, shape


def _fill(values: np.ndarray, good: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    out = np.full(int(np.prod(shape)), np.nan)
    out[good] = values
    return out.reshape(shape)


def _blocks(n: int) -> list[slice]:
    return [slice(i, i + _CHUNK) for i in range(0, n, _CHUNK)]


class JointTable:
    """Arrays in, arrays out; NaN in gives NaN out."""

    def __init__(self, shape: JointShape) -> None:
        self.shape = shape
        self._log_g = full_log_g(shape.margin.log_g)
        self._pi = overtime_chance(shape.overtime, ABS_MARGINS)

    def _margin(self, a: np.ndarray) -> MarginTerms:
        m = self.shape.margin
        return margin_terms(a, m.sigma, m.sigma_wide, m.wide_share, self._log_g)

    def _weights(self, a: np.ndarray) -> np.ndarray:
        """(n, parity, overtime) margin mass."""
        unique, where = np.unique(a, return_inverse=True)
        out = np.zeros((len(unique), 2, 2))
        for block in _blocks(len(unique)):
            p = self._margin(unique[block]).p
            for parity in (0, 1):
                cols = MARGINS % 2 == parity
                out[block, parity, 1] = p[:, cols] @ self._pi[cols]
                out[block, parity, 0] = p[:, cols].sum(axis=1) - out[block, parity, 1]
        return out[where]

    def _total_pmf(self, c: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """(n, len(TOTALS)) total probabilities, each parity density renormalised on the lattice."""
        total = self.shape.total
        out = np.zeros((len(c), len(TOTALS)))
        parts = ((0.0, total.sigma), (total.ot_shift, total.sigma_ot))
        for overtime, (shift, sigma) in enumerate(parts):
            if self.shape.overtime is None and overtime:
                break
            for parity in (0, 1):
                first = (TOTAL_MIN + parity) % 2  # column of the first total with this parity
                z = (TOTALS[first::2] - (c + shift)[:, None]) / sigma
                exponent = -0.5 * z * z
                exponent -= exponent.max(axis=1, keepdims=True)
                density = np.exp(exponent, out=exponent)
                density *= (weights[:, parity, overtime] / density.sum(axis=1))[:, None]
                out[:, first::2] += density
        return out

    # margin

    def margin_centre(self, x: Any, p: Any = 0.5) -> np.ndarray:
        """a with P(margin > x | no push) = p."""
        (x_, p_), good, shape = _flat(x, p)
        pairs, where = np.unique(np.stack([x_, p_], axis=1), axis=0, return_inverse=True)
        lines, wanted = pairs[:, 0], pairs[:, 1]
        out = np.full(len(pairs), np.nan)

        def f(a: np.ndarray, i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            m = self.shape.margin
            terms = self._margin(a)
            value, h = chance_indicator(terms.p, -MARGIN_MAX, lines[i])
            score = (1 - terms.wide) * terms.z / m.sigma + terms.wide * terms.z_wide / m.sigma_wide
            change = terms.p * (score - (terms.p * score).sum(axis=1, keepdims=True))
            return value - wanted[i], (h * change).sum(axis=1)

        start = lines + self.shape.margin.sigma * ndtri(wanted)
        for block in _blocks(len(pairs)):
            index = np.arange(len(pairs))[block]
            out[block] = solve_increasing(
                lambda a, i, index=index: f(a, index[i]),
                start[block],
                np.full(len(index), -CENTRE_LIMIT),
                np.full(len(index), CENTRE_LIMIT),
                tol=1e-9,
            )
        # An answer on the edge of the search range means p cannot be reached inside it.
        out[np.abs(out) > CENTRE_LIMIT - 1e-6] = np.nan
        # No mass on a tie: from -0.5 to 0.5 the chance is P(home), which is 50% exactly at a = 0.
        out[(np.abs(lines) <= 0.5) & (wanted == 0.5)] = 0.0
        return _fill(out[np.ravel(where)], good, shape)

    def margin_fair(self, a: Any) -> np.ndarray:
        (a_,), good, shape = _flat(a)
        unique, where = np.unique(a_, return_inverse=True)
        out = np.empty(len(unique))
        for block in _blocks(len(unique)):
            out[block] = _fair_line(self._margin(unique[block]).p, -MARGIN_MAX)
        out[np.abs(out) < 1e-9] = 0.0  # a level game: the two ends of the flat stretch cancel to rounding
        return _fill(out[where], good, shape)

    def p_margin_over(self, a: Any, x: Any) -> np.ndarray:
        (a_, x_), good, shape = _flat(a, x)
        out = np.empty(len(a_))
        for block in _blocks(len(a_)):
            out[block] = chance(self._margin(a_[block]).p, -MARGIN_MAX, x_[block])
        return _fill(out, good, shape)

    def p_home(self, a: Any) -> np.ndarray:
        return self.p_margin_over(a, 0.0)

    def log_pmf_margin(self, a: Any, margin: Any) -> np.ndarray:
        (a_, m_), good, shape = _flat(a, margin)
        out = np.full(len(a_), -np.inf)
        valid = (m_ == np.round(m_)) & (np.abs(m_) <= MARGIN_MAX)
        col = np.where(valid, m_, 0).astype(np.int64) + MARGIN_MAX
        for block in _blocks(len(a_)):
            log_p = self._margin(a_[block]).log_p
            out[block] = np.where(valid[block], log_p[np.arange(len(log_p)), col[block]], -np.inf)
        return _fill(out, good, shape)

    # total

    def total_centre(self, x: Any, p: Any, a: Any) -> np.ndarray:
        """c with P(total > x | no push) = p, given the margin centre a."""
        (x_, p_, a_), good, shape = _flat(x, p, a)
        rows, where = np.unique(np.stack([x_, p_, a_], axis=1), axis=0, return_inverse=True)
        out = np.full(len(rows), np.nan)
        ok = np.flatnonzero(
            (rows[:, 0] > TOTAL_MIN + 1) & (rows[:, 0] < TOTAL_MAX - 1) & (rows[:, 1] > 0) & (rows[:, 1] < 1)
        )
        for block in _blocks(len(ok)):
            take = ok[block]
            x_b, p_b = rows[take, 0], rows[take, 1]
            weights = self._weights(rows[take, 2])
            total = self.shape.total
            c, slope = solve_total_closed(x_b, p_b, weights, total.sigma, total.sigma_ot, total.ot_shift)
            for _ in range(2):
                c = c - (chance(self._total_pmf(c, weights), TOTAL_MIN, x_b) - p_b) / slope
            out[take] = c
        return _fill(out[np.ravel(where)], good, shape)

    def total_fair(self, c: Any, a: Any) -> np.ndarray:
        (c_, a_), good, shape = _flat(c, a)
        weights = self._weights(a_)
        out = np.empty(len(c_))
        for block in _blocks(len(c_)):
            out[block] = _fair_line(self._total_pmf(c_[block], weights[block]), TOTAL_MIN)
        return _fill(out, good, shape)

    def p_total_over(self, c: Any, a: Any, x: Any) -> np.ndarray:
        (c_, a_, x_), good, shape = _flat(c, a, x)
        weights = self._weights(a_)
        out = np.empty(len(c_))
        for block in _blocks(len(c_)):
            out[block] = chance(self._total_pmf(c_[block], weights[block]), TOTAL_MIN, x_[block])
        return _fill(out, good, shape)

    # joint

    def log_pmf(self, a: Any, c: Any, margin: Any, total: Any) -> np.ndarray:
        """log P(margin, total); -inf for a tie, a wrong parity or a score off the table."""
        (a_, c_, m_, t_), good, shape = _flat(a, c, margin, total)
        out = np.asarray(self.log_pmf_margin(a_, m_), dtype=float)
        valid = (
            (t_ == np.round(t_)) & (t_ >= TOTAL_MIN) & (t_ <= TOTAL_MAX) & (np.mod(t_ - m_, 2) == 0)
        )  # parity of total and margin
        parts = self.shape.total
        t_on = np.where(valid, t_, TOTAL_MIN)  # the rest is set to -inf below
        given = _log_density_on_table(t_on, c_, parts.sigma)
        if self.shape.overtime is not None:
            pi = overtime_chance(self.shape.overtime, np.abs(m_))
            late = _log_density_on_table(t_on, c_ + parts.ot_shift, parts.sigma_ot)
            given = np.logaddexp(np.log1p(-pi) + given, np.log(pi) + late)
        return _fill(np.where(valid, out + given, -np.inf), good, shape)

    def table(self, a: float, c: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(margins without 0, totals, P[margin, total]) for one game."""
        keep = MARGINS != 0
        p = self._margin(np.array([a], dtype=float)).p[0]
        matrix = np.zeros((len(MARGINS), len(TOTALS)))
        total = self.shape.total
        densities = {}
        for overtime, shift, sigma in ((0, 0.0, total.sigma), (1, total.ot_shift, total.sigma_ot)):
            weight = np.exp(-0.5 * ((TOTALS - c - shift) / sigma) ** 2)
            for parity in (0, 1):
                part = np.where(TOTALS % 2 == parity, weight, 0.0)
                densities[parity, overtime] = part / part.sum()
        for row, margin in enumerate(MARGINS):
            parity, pi = int(margin % 2), self._pi[row]
            matrix[row] = p[row] * ((1 - pi) * densities[parity, 0] + pi * densities[parity, 1])
        return MARGINS[keep], TOTALS.copy(), matrix[keep]
