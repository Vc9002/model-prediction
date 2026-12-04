"""Pure functions of the NBA-3 distribution study (pin: ``outputs/nba/dist_261204/PIN.md``).

Every candidate is scored as probability mass on integers, so a normal, a Student-t, a smoothed
empirical shape and a "no tie" mass can be compared on one footing.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import optimize, stats
from scipy.special import ndtr

HALF_WIDTH = 130  # integers kept on each side of the line; over six standard deviations of a total
SHRINK_K = 300.0  # pseudo-games of the season-to-date width, the level term and the postseason shift
KDE_BANDWIDTH = 0.15
PHASE_EARLY_DAYS = 42
PHASE_LATE_DAYS = 105
REGULAR_PHASES = ("early", "mid", "late")
BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 261204

Cdf = Callable[[np.ndarray], np.ndarray]


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def phase_of(days_since_opener: int, postseason: bool) -> str:
    if postseason:
        return "post"
    if days_since_opener < PHASE_EARLY_DAYS:
        return "early"
    return "mid" if days_since_opener < PHASE_LATE_DAYS else "late"


# --------------------------------------------------------------------------- distributions
def integer_grid(line: np.ndarray) -> np.ndarray:
    """(games, integers) outcome values centred on each game's line."""
    return np.rint(line)[:, None] + np.arange(-HALF_WIDTH, HALF_WIDTH + 1)


def mass_from_cdf(grid: np.ndarray, mean: np.ndarray, sd: np.ndarray, cdf: Cdf) -> np.ndarray:
    """Mass on each grid integer k: CDF(k + 0.5) - CDF(k - 0.5); the tails go to the end cells."""
    edges = np.concatenate([grid - 0.5, grid[:, -1:] + 0.5], axis=1)
    values = cdf((edges - mean[:, None]) / sd[:, None])
    values[:, 0] = 0.0
    values[:, -1] = 1.0
    return np.diff(values, axis=1)


def remove_zero(grid: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Drop the mass at an outcome of exactly 0 (an NBA margin) and renormalise."""
    out = np.where(grid == 0, 0.0, mass)
    return out / out.sum(axis=1, keepdims=True)


def outcome_index(grid: np.ndarray, y: np.ndarray) -> np.ndarray:
    index = np.rint(y - grid[:, 0]).astype(int)
    if index.min() < 0 or index.max() >= grid.shape[1]:
        raise ValueError("an outcome falls outside the integer grid")
    return index


def log_loss(grid: np.ndarray, mass: np.ndarray, y: np.ndarray) -> np.ndarray:
    picked = mass[np.arange(len(y)), outcome_index(grid, y)]
    return -np.log(np.maximum(picked, 1e-300))


def crps(grid: np.ndarray, mass: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ranked probability score over the integers, the discrete form of CRPS (in points)."""
    cumulative = np.cumsum(mass, axis=1)
    return np.sum((cumulative - (y[:, None] <= grid)) ** 2, axis=1)


def threshold_brier(grid: np.ndarray, mass: np.ndarray, y: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """Brier of "result above threshold"; a result equal to the threshold is a push (NaN)."""
    above = np.sum(np.where(grid > threshold[:, None], mass, 0.0), axis=1)
    level = np.sum(np.where(grid == threshold[:, None], mass, 0.0), axis=1)
    probability = above / (1.0 - level)
    score = (probability - (y > threshold)) ** 2
    return np.where(y == threshold, np.nan, score)


def central_coverage(grid: np.ndarray, mass: np.ndarray, y: np.ndarray, level: float) -> np.ndarray:
    """Share of the observed integer's mass inside the central ``level`` interval: the expectation of
    "randomised PIT inside", so integer outcomes do not bias the count."""
    rows = np.arange(len(y))
    index = outcome_index(grid, y)
    upper = np.cumsum(mass, axis=1)[rows, index]
    width = mass[rows, index]
    lower = upper - width
    low, high = 0.5 - level / 2.0, 0.5 + level / 2.0
    overlap = np.clip(np.minimum(upper, high) - np.maximum(lower, low), 0.0, None)
    inside = ((lower >= low) & (lower <= high)).astype(float)
    return np.where(width > 1e-12, overlap / np.maximum(width, 1e-12), inside)


def distribution_mean(grid: np.ndarray, mass: np.ndarray) -> np.ndarray:
    return np.sum(grid * mass, axis=1)


# --------------------------------------------------------------------------- parameter fits
def blended_sd(
    prior_sd: float, sum_squares: np.ndarray, count: np.ndarray, k: float = SHRINK_K
) -> np.ndarray:
    return np.sqrt((k * prior_sd**2 + sum_squares) / (k + count))


def shrunk_shift(total: np.ndarray | float, count: np.ndarray | float, k: float = SHRINK_K) -> np.ndarray:
    return np.asarray(total, float) / (np.asarray(count, float) + k)


def earlier_date_sums(dates: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every game, the sum and count of ``values`` on strictly earlier dates."""
    unique, inverse = np.unique(dates, return_inverse=True)
    per_date = np.bincount(inverse, weights=values, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique))
    before = np.concatenate([[0.0], np.cumsum(per_date)[:-1]])
    seen = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return before[inverse], seen[inverse].astype(float)


def phase_multipliers(z: np.ndarray, phases: np.ndarray) -> dict[str, float]:
    out = {name: rms(z[phases == name]) for name in REGULAR_PHASES}
    out["post"] = 1.0  # the postseason is a separate candidate
    return out


def fit_total_line_width(z: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Normal likelihood of ``z`` with sd = exp(a + g x); ``a`` has a closed form given ``g``."""

    def intercept(g: float) -> float:
        return float(0.5 * np.log(np.mean(z**2 * np.exp(-2.0 * g * x))))

    def objective(g: float) -> float:
        return intercept(g) + g * float(np.mean(x))

    result = optimize.minimize_scalar(objective, bounds=(-10.0, 10.0), method="bounded")
    return intercept(float(result.x)), float(result.x)


def fit_student_t(z: np.ndarray) -> tuple[float, float]:
    """(degrees of freedom, scale) of a zero-location Student-t by maximum likelihood."""

    def objective(theta: np.ndarray) -> float:
        df, scale = np.exp(theta)
        return float(-np.mean(stats.t.logpdf(z, df, 0.0, scale)))

    result = optimize.minimize(
        objective, np.array([np.log(15.0), 0.0]), method="L-BFGS-B", bounds=[(0.7, 7.0), (-1.0, 1.0)]
    )
    df, scale = np.exp(result.x)
    return float(df), float(scale)


def empirical_cdf(z: np.ndarray, bandwidth: float = KDE_BANDWIDTH) -> Cdf:
    """Kernel-smoothed CDF of the demeaned ``z``, shrunk so its variance equals that of ``z``."""
    centred = z - z.mean()
    shrink = float(np.sqrt(centred.var() / (centred.var() + bandwidth**2)))
    support = np.linspace(-9.0, 9.0, 1801)
    table = np.zeros_like(support)
    for start in range(0, len(centred), 4000):
        block = centred[start : start + 4000]
        table += ndtr((support[:, None] / shrink - block[None, :]) / bandwidth).sum(axis=1)
    table /= len(centred)

    def cdf(u: np.ndarray) -> np.ndarray:
        return np.interp(u, support, table, left=0.0, right=1.0)

    return cdf


# --------------------------------------------------------------------------- uncertainty
def date_bootstrap(
    values: np.ndarray, dates: np.ndarray, draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED
) -> dict[str, float | int]:
    """Mean of ``values`` (NaN ignored) with a 95% percentile interval from resampled dates."""
    keep = ~np.isnan(values)
    values, dates = values[keep], dates[keep]
    _, inverse = np.unique(dates, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse).astype(float)
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for start in range(0, draws, 500):
        size = min(500, draws - start)
        picks = rng.integers(0, len(sums), size=(size, len(sums)))
        means[start : start + size] = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(values.mean()),
        "lo95": float(low),
        "hi95": float(high),
        "n": len(values),
        "dates": len(sums),
    }


def rms_ratio_bootstrap(
    first: np.ndarray,
    second: np.ndarray,
    first_dates: np.ndarray,
    second_dates: np.ndarray,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """rms(second) / rms(first), dates resampled within each group (the groups share no date)."""
    rng = np.random.default_rng(seed)

    def resample(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
        _, inverse = np.unique(dates, return_inverse=True)
        sums = np.bincount(inverse, weights=values**2)
        counts = np.bincount(inverse).astype(float)
        picks = rng.integers(0, len(sums), size=(draws, len(sums)))
        return sums[picks].sum(axis=1) / counts[picks].sum(axis=1)

    ratios = np.sqrt(resample(second, second_dates) / resample(first, first_dates))
    low, high = np.quantile(ratios, [0.025, 0.975])
    return {"ratio": rms(second) / rms(first), "lo95": float(low), "hi95": float(high)}


def verdict(dev: dict[str, float], held: dict[str, float], dev_crps: float, held_crps: float) -> str:
    """The pinned rule for a structural candidate: log-loss difference against C1, negative is better."""
    if not dev["hi95"] < 0.0:
        return "not supported"
    if held["hi95"] < 0.0 and dev_crps < 0.0 and held_crps < 0.0:
        return "supported"
    return "development only"
