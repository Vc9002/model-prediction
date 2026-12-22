"""Scoring for the `nba-joint-v1` study: per-game losses, date-clustered intervals, Holm, calibration,
group tables and the two verdicts of PLAN.md section 9.

Everything works on the two frames of SPEC.md section 2 (scored games, forecasts) and reads nothing else.
The final window is read once, so each rule returns the numbers it used, a missing forecast only lowers
`n`, and a rule that cannot be evaluated fails instead of passing on a NaN comparison.

Differences are always "first minus second" loss, so negative means the first forecaster is better.
Errors and bias are result minus forecast. `log_pmf` is the log probability itself (higher is better).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

SEED = 20261207
CLIP = 1e-6
Z95 = 1.959963984540054
MARKETS = ("home", "margin", "total")
PRIMARY = {"home": "brier", "margin": "abs_margin", "total": "abs_total"}
SECONDARY_BRIER = {"margin": "cover_brier", "total": "over_brier"}
LADDER = {
    "margin": ((-8, "p_m_m8"), (-4, "p_m_m4"), (0, "p_cover"), (4, "p_m_p4"), (8, "p_m_p8")),
    "total": ((-12, "p_t_m12"), (-6, "p_t_m6"), (0, "p_over"), (6, "p_t_p6"), (12, "p_t_p12")),
}
PROBABILITY_COLUMNS = ("p_home", *(column for steps in LADDER.values() for _, column in steps))
VALUE_COLUMNS = (*PROBABILITY_COLUMNS, "margin_point", "total_point", "log_pmf")
LOSS_COLUMNS = (
    "brier",
    "logloss",
    "winner",
    "abs_margin",
    "sq_margin",
    "err_margin",
    "cover_brier",
    "cover_side",
    "abs_total",
    "sq_total",
    "err_total",
    "over_brier",
    "over_side",
    "log_pmf",
)
# Thresholds of PLAN.md section 9.
ALPHA = 0.05
MIN_MONTH_GAMES = 60
MIN_GROUP_GAMES = 150
LADDER_TOLERANCE = 0.03
BIAS_LIMIT = {"margin": 1.0, "total": 1.5}
SECONDARY_BRIER_LIMIT = 0.001
LINE_LIMIT = {"home": 0.001, "margin": 0.05, "total": 0.07}
ROUNDING_P = 1e-9  # how far outside [0, 1] a probability may land and still be read as 0 or 1
ROUNDING = 1e-12  # so that a value sitting exactly on a limit is not failed by floating point


@dataclass(frozen=True)
class Paired:
    n: int
    diff: float
    low: float
    high: float
    p: float


@dataclass(frozen=True)
class Slope:
    n: int
    slope: float
    low: float
    high: float


# --- alignment and per-game losses


def _align(games: pd.DataFrame, forecasts: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Games sorted by id, and per forecaster one row per game in that order (absent = NaN).

    Sorting here is what makes every number independent of the row order of the inputs.
    """
    games = games.assign(event_id=games["event_id"].astype(str))
    forecasts = forecasts.assign(event_id=forecasts["event_id"].astype(str))
    if games["event_id"].duplicated().any():
        raise ValueError("games frame has a repeated event_id")
    repeated = forecasts.duplicated(["event_id", "name"])
    if repeated.any():
        first = forecasts.loc[repeated, ["event_id", "name"]].iloc[0].tolist()
        raise ValueError(f"forecast frame has a repeated (event_id, name): {first}")
    games = games.sort_values("event_id", ignore_index=True)
    by_name = {}
    for name, part in forecasts.groupby("name", sort=True):
        values = (
            part.set_index("event_id")
            .reindex(index=games["event_id"], columns=list(VALUE_COLUMNS))
            .astype(float)
            .reset_index(drop=True)
        )
        # An infinite value would be dropped by `paired` as if it were missing, hiding the worst misses.
        if np.isinf(values.to_numpy()).any():
            raise ValueError(f"forecaster {name!r} has an infinite value")
        chances = values[list(PROBABILITY_COLUMNS)].to_numpy()
        if ((chances < -ROUNDING_P) | (chances > 1 + ROUNDING_P)).any():
            raise ValueError(f"forecaster {name!r} has a probability outside [0, 1]")
        # a table sum can land a rounding error outside; that must not stop the one final read
        values[list(PROBABILITY_COLUMNS)] = np.clip(chances, 0.0, 1.0)
        by_name[str(name)] = values
    return games, by_name


def _require(by_name: dict[str, pd.DataFrame], *names: str) -> None:
    for name in names:
        if name not in by_name:
            raise ValueError(f"no forecaster named {name!r}; have {sorted(by_name)}")


def _outcome(result: pd.Series, x: pd.Series | float) -> np.ndarray:
    """1 if the result is above x, 0 if below, NaN on a push or a missing value."""
    gap = (result - x).to_numpy(dtype=float)
    return np.where(np.isfinite(gap) & (gap != 0), (gap > 0).astype(float), np.nan)


def _side(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    right = np.where(p == 0.5, 0.5, ((p > 0.5) == (y == 1)).astype(float))
    return np.where(np.isfinite(p) & np.isfinite(y), right, np.nan)


def _game_losses(games: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    p_home = values["p_home"].to_numpy()
    won = _outcome(games["margin"], 0.0)
    clipped = np.clip(p_home, CLIP, 1 - CLIP)
    out = {
        "brier": (p_home - won) ** 2,
        "logloss": -(won * np.log(clipped) + (1 - won) * np.log(1 - clipped)),
        "winner": _side(p_home, won),
    }
    for market, chance, scored, number in (
        ("margin", "p_cover", "cover", "x_margin"),
        ("total", "p_over", "over", "x_total"),
    ):
        error = games[market].to_numpy(dtype=float) - values[f"{market}_point"].to_numpy()
        above = _outcome(games[market], games[number])
        p = values[chance].to_numpy()
        out[f"abs_{market}"] = np.abs(error)
        out[f"sq_{market}"] = error**2
        out[f"err_{market}"] = error
        out[f"{scored}_brier"] = (p - above) ** 2
        out[f"{scored}_side"] = _side(p, above)
    out["log_pmf"] = values["log_pmf"].to_numpy()
    return pd.DataFrame(out)[list(LOSS_COLUMNS)]


def losses(games: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    """One row per forecaster and game (every game for every forecaster, NaN where it has nothing)."""
    games, by_name = _align(games, forecasts)
    keys = games[["event_id", "date_et", "season"]]
    parts = []
    for name, values in by_name.items():
        part = pd.concat([keys, _game_losses(games, values)], axis=1)
        part.insert(1, "name", name)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# --- intervals and multiplicity


@lru_cache(maxsize=64)
def _picks(dates: int, draws: int) -> np.ndarray:
    """Cached because it depends only on its arguments: same numbers as a fresh generator each call."""
    picks = np.random.default_rng(SEED).integers(0, dates, size=(draws, dates), dtype=np.int64)
    return picks.astype(np.int32)  # narrowed after drawing: drawing int32 directly gives other numbers


def paired(a: Any, b: Any, date_et: Any, draws: int = 5000) -> Paired:
    """Mean of a - b on games where both exist, with a percentile interval from resampling ET dates.

    With fewer than two dates there is no spread to resample, so the interval and p are NaN rather than
    a zero-width interval that would read as "clear of zero".
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    both = np.isfinite(diff)
    diff, days = diff[both], np.asarray(date_et)[both].astype(str)
    n = int(diff.size)
    if n == 0:
        return Paired(0, np.nan, np.nan, np.nan, np.nan)
    names, index = np.unique(days, return_inverse=True)
    if len(names) < 2:
        return Paired(n, float(diff.mean()), np.nan, np.nan, np.nan)
    sums = np.bincount(index, weights=diff)
    counts = np.bincount(index).astype(float)
    pick = _picks(len(names), draws)
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    p = 2 * min(np.mean(means <= 0), np.mean(means >= 0))
    return Paired(n, float(diff.mean()), float(low), float(high), float(min(max(p, 1 / draws), 1.0)))


def holm(p: list[float]) -> list[float]:
    """Holm step-down adjusted p-values. A NaN stays NaN but still counts toward the family size."""
    size = len(p)
    out = [np.nan] * size
    running = 0.0
    finite = sorted((value, i) for i, value in enumerate(p) if np.isfinite(value))
    for rank, (value, i) in enumerate(finite):
        running = max(running, min(1.0, (size - rank) * value))
        out[i] = float(running)
    return out


# --- calibration


def _finite_pairs(p: Any, y: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    both = np.isfinite(p) & np.isfinite(y)
    return np.clip(p[both], CLIP, 1 - CLIP), y[both], both


def ece(p: Any, y: Any) -> float:
    """Expected calibration error over 10 equal-width bins, the last one closed (as `_eval_probs`)."""
    p, y, _ = _finite_pairs(p, y)
    if p.size == 0:
        return np.nan
    edges = np.linspace(0.0, 1.0, 11)
    bins = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
    # count/n * |mean y - mean p| is |sum y - sum p| / n
    return float(np.abs(np.bincount(bins, weights=y - p, minlength=10)).sum() / p.size)


def calibration_slope(p: Any, y: Any, date_et: Any) -> Slope:
    """Slope of a logistic fit of y on logit(p) with intercept, and its date-clustered 95% interval.

    NaN where the fit does not exist (one outcome class, constant forecast, separation). `_eval_probs`
    reports 1.0 there, which would hand a pass on calibration to a forecast that was never tested.
    """
    p, y, both = _finite_pairs(p, y)
    n = int(p.size)
    missing = Slope(n, np.nan, np.nan, np.nan)
    if n == 0 or len(np.unique(y)) < 2 or np.std(p) <= 1e-6:
        return missing
    z = logit(p)
    low_side, high_side = z[y == 0], z[y == 1]
    if low_side.max() <= high_side.min() or high_side.max() <= low_side.min():
        return missing  # separated: the likelihood has no maximum, and Newton would stop anywhere
    design = np.column_stack([np.ones(n), z])

    def loglik(beta: np.ndarray) -> float:
        eta = design @ beta
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)))

    beta = np.array([0.0, 1.0])
    for _ in range(100):
        mu = expit(design @ beta)
        gradient = design.T @ (y - mu)
        hessian = design.T @ (design * (mu * (1 - mu))[:, None])
        if np.abs(gradient).max() < 1e-8 * n:
            break
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return missing
        current = loglik(beta)
        for _ in range(30):
            if loglik(beta + step) >= current:
                break
            step = step / 2
        beta = beta + step
    else:
        return missing
    _, index = np.unique(np.asarray(date_et)[both].astype(str), return_inverse=True)
    clusters = int(index.max()) + 1
    if clusters < 2:
        return Slope(n, float(beta[1]), np.nan, np.nan)
    score = design * (y - mu)[:, None]
    by_date = np.column_stack([np.bincount(index, weights=score[:, j]) for j in range(2)])
    bread = np.linalg.inv(hessian)
    covariance = bread @ (by_date.T @ by_date) @ bread * clusters / (clusters - 1)
    half = Z95 * float(np.sqrt(covariance[1, 1]))
    return Slope(n, float(beta[1]), float(beta[1]) - half, float(beta[1]) + half)


# --- per-forecaster tables


def _mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else np.nan


def _count(values: np.ndarray) -> int:
    return int(np.isfinite(values).sum())


def summary(games: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    """One row per forecaster and market (home, margin, total, and joint where log_pmf exists).

    Each forecaster is scored on every game it has, so compare rows only when their `n` agree; use
    `paired` or `group_table` for like-for-like differences.
    """
    games, by_name = _align(games, forecasts)
    won = _outcome(games["margin"], 0.0)
    rows = []
    for name, values in by_name.items():
        loss = {c: s.to_numpy() for c, s in _game_losses(games, values).items()}

        def row(market: str, column: str, name: str = name, loss: dict = loss) -> dict[str, Any]:
            return {
                "name": name,
                "market": market,
                "n": _count(loss[column]),
                "metric": column,
                "primary": _mean(loss[column]),
            }

        fit = calibration_slope(values["p_home"], won, games["date_et"])
        rows.append(
            row("home", "brier")
            | {c: _mean(loss[c]) for c in ("brier", "logloss", "winner")}
            | {"ece": ece(values["p_home"], won)}
            | {"slope": fit.slope, "slope_low": fit.low, "slope_high": fit.high}
        )
        for market, scored in (("margin", "cover"), ("total", "over")):
            entry = row(market, f"abs_{market}")
            entry["metric"] = "mae"
            entry |= {
                "mae": entry["primary"],
                "rmse": float(np.sqrt(_mean(loss[f"sq_{market}"]))),
                "bias": _mean(loss[f"err_{market}"]),
                f"{scored}_brier": _mean(loss[f"{scored}_brier"]),
                f"{scored}_side": _mean(loss[f"{scored}_side"]),
                f"n_{scored}": _count(loss[f"{scored}_brier"]),
            }
            rows.append(entry)
        if _count(loss["log_pmf"]):
            rows.append(row("joint", "log_pmf"))
    return pd.DataFrame(rows)


def _ladder_rows(games: pd.DataFrame, values: pd.DataFrame, market: str, keep: np.ndarray) -> list[dict]:
    rows = []
    for step, column in LADDER[market]:
        chance = values[column].to_numpy()
        above = _outcome(games[market], games[f"x_{market}"] + step)
        use = keep & np.isfinite(chance) & np.isfinite(above)
        forecast, observed = _mean(chance[use]), _mean(above[use])
        rows.append(
            {
                "market": market,
                "step": step,
                "column": column,
                "n": int(use.sum()),
                "forecast": forecast,
                "observed": observed,
                "gap": forecast - observed,
            }
        )
    return rows


def ladder(games: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    """Mean forecast chance against observed rate at the scored number and each step; gap = first - second."""
    games, by_name = _align(games, forecasts)
    keep = np.ones(len(games), dtype=bool)
    return pd.DataFrame(
        [
            {"name": name} | row
            for name, values in by_name.items()
            for market in LADDER
            for row in _ladder_rows(games, values, market, keep)
        ]
    )


# --- groups

_ORDER = {
    "phase": ["early", "mid", "late", "playoffs"],
    "margin_line": ["0-3", "3.5-6.5", "7-10", "over 10"],
    "total_line": ["under 225", "225-235", "over 235"],
}


def _labels(index: pd.Index, known: Any, values: Any) -> pd.Series:
    """Object series with None where the grouping value is unknown, so it joins no group."""
    out = pd.Series(np.asarray(values, dtype=object), index=index, dtype=object)
    out[~np.asarray(known, dtype=bool)] = None
    return out


def groups(games: pd.DataFrame) -> dict[str, pd.Series]:
    """The groups of PLAN.md amendment 13, each aligned with `games`."""
    index = games.index
    size = games["x_margin"].astype(float).abs()
    total = games["x_total"].astype(float)
    day = games["date_et"].astype(str)
    every = np.ones(len(games), dtype=bool)
    return {
        "season_part": _labels(index, games["season"].notna(), games["season"].astype("Int64").astype(str)),
        "month": _labels(index, every, day.str[:7]),
        "phase": _labels(index, games["phase"].notna(), games["phase"]),
        "margin_line": _labels(
            index,
            size.notna(),
            np.select([size <= 3, size < 7, size <= 10], _ORDER["margin_line"][:3], "over 10"),
        ),
        "total_line": _labels(
            index, total.notna(), np.select([total < 225, total <= 235], _ORDER["total_line"][:2], "over 235")
        ),
        "home_favourite": _labels(
            index, games["x_margin"].notna(), np.where(games["x_margin"] > 0, "yes", "no")
        ),
        "back_to_back": _labels(
            index, games["b2b_any"].notna(), np.where(games["b2b_any"].eq(1), "yes", "no")
        ),
        # A game without cached inputs has no injury report, as `data.py` counts it.
        "injury_reports": _labels(
            index, every, np.where(games["injury_covered"].eq(1), "both in", "not both")
        ),
        "source_margin": _labels(index, games["x_src_margin"].notna(), games["x_src_margin"]),
        "source_total": _labels(index, games["x_src_total"].notna(), games["x_src_total"]),
    }


def _market_groups(games: pd.DataFrame, market: str) -> dict[str, pd.Series]:
    """Groups that apply to a market: line source is the total's for totals, else the margin's."""
    other = "source_margin" if market == "total" else "source_total"
    return {name: series for name, series in groups(games).items() if name != other}


def _group_rows(games: pd.DataFrame, a: np.ndarray, b: np.ndarray, market: str, draws: int) -> list[dict]:
    both = np.isfinite(a) & np.isfinite(b)
    rows = []
    for name, series in _market_groups(games, market).items():
        labels = series.to_numpy()
        present = {value for value in labels if value is not None}
        order = _ORDER.get(name, [])
        # a value outside the listed order (a new phase name) still gets its row and its rule 7 test
        for value in [v for v in order if v in present] + sorted(present - set(order)):
            use = both & (labels == value)
            result = paired(a[use], b[use], games["date_et"].to_numpy()[use], draws)
            rows.append(
                {"group": name, "value": value, "market": market, "n": result.n}
                | {"candidate_mean": _mean(a[use]), "reference_mean": _mean(b[use])}
                | {"diff": result.diff, "low": result.low, "high": result.high, "p": result.p}
            )
    return rows


def _primary(games: pd.DataFrame, by_name: dict[str, pd.DataFrame], name: str, market: str) -> np.ndarray:
    return _game_losses(games, by_name[name])[PRIMARY[market]].to_numpy()


def group_table(
    games: pd.DataFrame,
    forecasts: pd.DataFrame,
    candidate: str,
    reference: str,
    *,
    market: str,
    draws: int = 5000,
) -> pd.DataFrame:
    """Primary metric of two forecasters in each group, on the games where both have the market."""
    games, by_name = _align(games, forecasts)
    _require(by_name, candidate, reference)
    a, b = (_primary(games, by_name, name, market) for name in (candidate, reference))
    return pd.DataFrame(_group_rows(games, a, b, market, draws))


# --- verdicts


def _rule(passed: bool | None, **numbers: Any) -> dict[str, Any]:
    applies = passed is not None
    return {"applies": applies, "passed": bool(passed) if applies else None} | numbers


def _rule_parts(games: pd.DataFrame, a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Rule 2: better in both season parts and in three quarters of the months with 60 or more games."""
    both = np.isfinite(a) & np.isfinite(b)

    def split(labels: pd.Series) -> dict[str, dict[str, Any]]:
        out = {}
        for value in sorted(set(labels[both])):
            use = both & (labels == value).to_numpy()
            out[str(value)] = {"n": int(use.sum()), "diff": float(np.mean(a[use] - b[use]))}
        return out

    seasons = split(games["season"].astype(int).astype(str))
    months = split(games["date_et"].astype(str).str[:7])
    for entry in months.values():
        entry["counted"] = entry["n"] >= MIN_MONTH_GAMES
    counted = [m for m in months.values() if m["counted"]]
    better = sum(m["diff"] < 0 for m in counted)
    seasons_ok = len(seasons) >= 2 and all(s["diff"] < 0 for s in seasons.values())
    months_ok = bool(counted) and 4 * better >= 3 * len(counted)
    return _rule(
        seasons_ok and months_ok,
        seasons=seasons,
        months=months,
        months_counted=len(counted),
        months_better=int(better),
    )


def _rule_calibration(
    games: pd.DataFrame,
    by_name: dict[str, pd.DataFrame],
    candidate: str,
    champion: str,
    market: str,
    both: np.ndarray,
) -> dict[str, Any]:
    """Rule 3, on the comparison games."""
    if market == "home":
        won = np.where(both, _outcome(games["margin"], 0.0), np.nan)
        p_candidate = by_name[candidate]["p_home"].to_numpy()
        fit = calibration_slope(p_candidate, won, games["date_et"])
        own = ece(p_candidate, won)
        other = ece(by_name[champion]["p_home"].to_numpy(), won)
        slope_ok = bool(fit.low <= 1 <= fit.high)  # False when the interval is NaN
        ece_ok = bool(own < other)
        return _rule(
            slope_ok or ece_ok,
            n=fit.n,
            slope=fit.slope,
            slope_low=fit.low,
            slope_high=fit.high,
            slope_ok=slope_ok,
            ece_candidate=own,
            ece_champion=other,
            ece_ok=ece_ok,
        )
    steps = _ladder_rows(games, by_name[candidate], market, both)
    passed = all(s["n"] > 0 and abs(s["gap"]) <= LADDER_TOLERANCE + ROUNDING for s in steps)
    gaps = [abs(s["gap"]) for s in steps if s["n"] > 0]
    return _rule(passed, steps=steps, max_abs_gap=max(gaps, default=np.nan), limit=LADDER_TOLERANCE)


def _rule_groups(games: pd.DataFrame, a: np.ndarray, b: np.ndarray, market: str, draws: int) -> dict:
    """Rule 7: no group of 150 or more comparison games where the candidate is clearly worse."""
    tested = [r for r in _group_rows(games, a, b, market, draws) if r["n"] >= MIN_GROUP_GAMES]
    for row in tested:
        row["failed"] = not row["low"] <= 0  # a NaN bound fails too
    failed = [r for r in tested if r["failed"]]
    n = int((np.isfinite(a) & np.isfinite(b)).sum())
    return _rule(n > 0 and not failed, n=n, n_groups_tested=len(tested), failed=failed, groups=tested)


def verdict_1(
    games: pd.DataFrame,
    forecasts: pd.DataFrame,
    candidate: str,
    *,
    kind: str,
    champion: str = "champion",
    line: str = "line",
    draws: int = 5000,
) -> dict[str, dict[str, Any]]:
    """PLAN.md section 9, rules 1 to 7, per market.

    Returns `{market: {"passed", "n", "kind", "rules": {1..7: {"applies", "passed", numbers...}}}}`.
    Rules 1 to 5 and 7 use the games where candidate and champion both have the market (cover and over
    scores further drop pushes); rule 6 the games where candidate and line both have it.
    """
    if kind not in ("main", "own"):
        raise ValueError(f"kind must be 'main' or 'own', not {kind!r}")
    games, by_name = _align(games, forecasts)
    _require(by_name, candidate, champion, *([line] if kind == "main" else []))
    days = games["date_et"].to_numpy()
    loss = {
        name: _game_losses(games, by_name[name])
        for name in {candidate, champion, *([line] if kind == "main" else [])}
    }
    primary = {
        market: (loss[candidate][column].to_numpy(), loss[champion][column].to_numpy())
        for market, column in PRIMARY.items()
    }
    tests = {market: paired(*primary[market], days, draws) for market in MARKETS}
    adjusted = dict(zip(MARKETS, holm([tests[m].p for m in MARKETS]), strict=True))

    out = {}
    for market in MARKETS:
        a, b = primary[market]
        both = np.isfinite(a) & np.isfinite(b)
        test = tests[market]
        rules = {
            1: _rule(
                test.diff < 0 and adjusted[market] < ALPHA,
                candidate=_mean(a[both]),
                champion=_mean(b[both]),
                p_holm=adjusted[market],
                **asdict(test),
            ),
            2: _rule_parts(games, a, b),
            3: _rule_calibration(games, by_name, candidate, champion, market, both),
            4: _rule(None),
            5: _rule(None),
            6: _rule(None),
            7: _rule_groups(games, a, b, market, draws),
        }
        if market != "home":
            error = np.where(both, loss[candidate][f"err_{market}"], np.nan)
            bias, limit = _mean(error), BIAS_LIMIT[market]
            rules[4] = _rule(abs(bias) <= limit + ROUNDING, n=_count(error), bias=bias, limit=limit)
            column = SECONDARY_BRIER[market]
            own, other = (loss[name][column].to_numpy() for name in (candidate, champion))
            use = both & np.isfinite(own) & np.isfinite(other)
            diff = _mean(own[use]) - _mean(other[use])
            rules[5] = _rule(
                diff <= SECONDARY_BRIER_LIMIT + ROUNDING,
                n=int(use.sum()),
                candidate=_mean(own[use]),
                champion=_mean(other[use]),
                diff=diff,
                limit=SECONDARY_BRIER_LIMIT,
            )
        if kind == "main":
            own, other = (loss[name][PRIMARY[market]].to_numpy() for name in (candidate, line))
            use = np.isfinite(own) & np.isfinite(other)
            diff = _mean(own[use]) - _mean(other[use])
            rules[6] = _rule(
                diff <= LINE_LIMIT[market] + ROUNDING,
                n=int(use.sum()),
                candidate=_mean(own[use]),
                line=_mean(other[use]),
                diff=diff,
                limit=LINE_LIMIT[market],
            )
        out[market] = {
            "passed": all(r["passed"] for r in rules.values() if r["applies"]),
            "n": int(both.sum()),
            "kind": kind,
            "rules": rules,
        }
    return out


def verdict_2(
    games: pd.DataFrame,
    forecasts: pd.DataFrame,
    candidate: str,
    *,
    anchor: str = "anchor",
    draws: int = 5000,
) -> dict[str, dict[str, Any]]:
    """Candidate against the existing anchor in one window: primary-metric difference and interval."""
    games, by_name = _align(games, forecasts)
    _require(by_name, candidate, anchor)
    out = {}
    for market in MARKETS:
        a, b = (_primary(games, by_name, name, market) for name in (candidate, anchor))
        both = np.isfinite(a) & np.isfinite(b)
        result = paired(a, b, games["date_et"], draws)
        out[market] = {"candidate": _mean(a[both]), "anchor": _mean(b[both])} | asdict(result)
        out[market]["clear_better"] = bool(result.high < 0)
    return out


def verdict_2_adds(choose: dict[str, dict], final: dict[str, dict]) -> dict[str, bool]:
    """ "Adds" = interval clear of zero on 2021-23 and the same direction on the final window."""
    return {m: bool(choose[m]["clear_better"] and final[m]["diff"] < 0) for m in MARKETS}


# --- report tables

_PERCENT = {"winner", "cover_side", "over_side", "ece", "forecast", "observed", "gap"}
_FOUR = {"brier", "logloss", "cover_brier", "over_brier", "p", "p_holm"}
_BY_MARKET = {"primary", "candidate_mean", "reference_mean", "candidate", "anchor", "diff", "low", "high"}


def _cell(column: str, value: Any, market: str | None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if column == "n" or column.startswith("n_") or column == "step" or isinstance(value, str):
        return str(int(value)) if isinstance(value, float) else str(value)
    if column in _PERCENT:
        return f"{100 * value:.1f}%"
    if column in _FOUR or (column in _BY_MARKET and market in ("home", "joint")):
        return f"{value:.4f}"
    return f"{value:.3f}"


def to_markdown(frame: pd.DataFrame) -> str:
    """Any table of this module as markdown: chances in %, points to 3 decimals, Brier/log loss to 4."""
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in frame.to_dict("records"):
        market = row.get("market")
        lines.append("| " + " | ".join(_cell(c, row[c], market) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def _detail(number: int, market: str, rule: dict[str, Any]) -> str:
    def show(*keys: str) -> str:
        return ", ".join(f"{k} {_cell(k, rule[k], market)}" for k in keys)

    if number == 1:
        return show("n", "candidate", "champion", "diff", "low", "high", "p", "p_holm")
    if number == 2:
        parts = ", ".join(f"{k} {_cell('diff', v['diff'], market)}" for k, v in rule["seasons"].items())
        return f"months better {rule['months_better']}/{rule['months_counted']}; seasons {parts}"
    if number == 3 and market == "home":
        return (
            f"n {rule['n']}, slope {rule['slope']:.3f} [{rule['slope_low']:.3f}, {rule['slope_high']:.3f}], "
            f"ECE {100 * rule['ece_candidate']:.1f}% vs {100 * rule['ece_champion']:.1f}%"
        )
    if number == 3:
        return ", ".join(
            f"{s['step']:+d}: {_cell('gap', s['gap'], market)} (n {s['n']})" for s in rule["steps"]
        )
    if number == 4:
        return show("n", "bias", "limit")
    if number in (5, 6):
        other = "champion" if number == 5 else "line"
        # rule 5 compares Brier scores whatever the market, so it takes the 4-decimal format
        scale = "home" if number == 5 else market
        values = ", ".join(
            f"{k} {_cell(k, rule[k], scale)}" for k in ("candidate", other, "diff") if k in rule
        )
        return f"n {rule['n']}, {values}, limit {rule['limit']}"
    failed = "; ".join(f"{r['group']}={r['value']} (n {r['n']})" for r in rule["failed"])
    return f"groups tested {rule['n_groups_tested']}, failed: {failed or 'none'}"


def verdict_markdown(verdict: dict[str, dict[str, Any]], names: Sequence[str] = MARKETS) -> str:
    """One row per market and rule of `verdict_1`, then each market's result."""
    lines = ["| market | rule | result | numbers |", "|---|---|---|---|"]
    for market in names:
        for number, rule in verdict[market]["rules"].items():
            if rule["applies"]:
                result = "pass" if rule["passed"] else "FAIL"
                lines.append(f"| {market} | {number} | {result} | {_detail(number, market, rule)} |")
        overall = "PASS" if verdict[market]["passed"] else "FAIL"
        lines.append(f"| {market} | all | {overall} | comparison games {verdict[market]['n']} |")
    return "\n".join(lines) + "\n"
