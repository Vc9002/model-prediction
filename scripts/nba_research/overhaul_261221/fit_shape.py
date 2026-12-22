"""Fit the shape of the joint table on past results around their closing lines.

Each game's centre is the closing line turned back through the table itself (inversion at 50%, inside the
likelihood), because key-number weights and overtime move the median away from the centre. There are no
free shift parameters for the margin.

Order: overtime curve; then, for W2, the pooled extra shape with a separate width per season (season
widths drift, and one pooled width would fake fat tails); then one margin width and one total width for the
target season, weighted towards recent seasons.

    .venv/Scripts/python.exe -m scripts.nba_research.overhaul_261221.fit_shape
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from scripts.nba_research.overhaul_261221.joint import (
    ABS_MARGINS,
    KEY_MARGINS,
    MARGIN_MAX,
    MARGINS,
    JointShape,
    JointTable,
    MarginShape,
    MarginTerms,
    OvertimeCurve,
    TotalShape,
    chance_indicator,
    full_log_g,
    margin_terms,
    overtime_chance,
    shape_from_dict,
    shape_to_dict,
    solve_increasing,
    solve_total_closed,
    total_chance_closed,
    total_log_density,
)

SHAPE_PATH = Path(__file__).resolve().parents[3] / "outputs/nba/overhaul_261221/shape_params.json"
HALF_LIVES: tuple[float | None, ...] = (2, 4, 8, None)
SELECTION_TARGETS = tuple(range(2013, 2022))
SHAPE_TARGETS = tuple(range(2019, 2027))
FINAL_TARGET = 2026
FIRST_OWN_OVERTIME_TARGET = 2019  # earlier targets have too few labelled seasons of their own
OVERTIME_SOURCE_LAST_SEASON = 2021
LOG_G_PRIOR_SD = 0.15
LOGIT_E_PRIOR = (float(np.log(0.25 / 0.75)), 1.0)
LOG_RATIO_PRIOR = (float(np.log(1.6)), 0.3)
MARGIN_SIGMA_BOUNDS = (6.0, 25.0)
TOTAL_SIGMA_BOUNDS = (10.0, 30.0)


@dataclass(frozen=True)
class Pooled:
    """Everything except the two widths of the target season."""

    wide_share: float
    wide_ratio: float
    log_g: tuple[float, ...]
    overtime: OvertimeCurve | None
    ot_shift: float
    ot_ratio: float  # sigma_ot / sigma


NORMAL = Pooled(0.0, 1.0, (), None, 0.0, 1.0)  # W1


def fit_overtime(rows: pd.DataFrame) -> OvertimeCurve:
    """Maximum likelihood logistic curve in |margin| on rows with a known overtime count."""
    known = rows[np.isfinite(rows["n_ot"].astype(float))]
    if not len(known):
        raise ValueError("no rows with an overtime count")
    k = np.abs(known["margin"].to_numpy(float)) / 10.0
    y = (known["n_ot"].to_numpy(float) > 0).astype(float)
    design = np.stack([np.ones_like(k), k, k**2], axis=1)

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = design @ theta
        value = np.sum(np.logaddexp(0.0, eta) - y * eta)
        return value, design.T @ (1 / (1 + np.exp(-eta)) - y)

    bounds = [(None, None), (None, None), (None, 0.0)]
    found = minimize(
        loss,
        np.array([-2.0, -1.0, -0.1]),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 500},
    )
    alpha, beta, gamma = found.x
    return OvertimeCurve(float(alpha), float(beta / 10), float(gamma / 100))


# ---- margin -------------------------------------------------------------------------------------------


@dataclass
class _MarginRows:
    """Games grouped by (season, closing line): the centre only depends on those two."""

    season: np.ndarray  # index into `seasons`
    x: np.ndarray
    counts: np.ndarray  # (rows, margins) observed games
    seasons: np.ndarray
    which: np.ndarray  # row of every game, in the order of the input frame


def _margin_rows(games: pd.DataFrame) -> _MarginRows:
    seasons, season = np.unique(games["season"].to_numpy(int), return_inverse=True)
    x = games["close_margin"].to_numpy(float)
    keys, which = np.unique(np.stack([season, x], axis=1), axis=0, return_inverse=True)
    which = np.ravel(which)
    counts = np.zeros((len(keys), len(MARGINS)))
    np.add.at(counts, (which, games["margin"].to_numpy(int) + MARGIN_MAX), 1.0)
    return _MarginRows(keys[:, 0].astype(int), keys[:, 1], counts, seasons, which)


def _score_in_centre(terms: MarginTerms, sigma: np.ndarray, sigma_wide: np.ndarray) -> np.ndarray:
    return (1 - terms.wide) * terms.z / sigma[:, None] + terms.wide * terms.z_wide / sigma_wide[:, None]


def _centres(
    x: np.ndarray,
    sigma: np.ndarray,
    ratio: float,
    wide_share: float,
    log_g_full: np.ndarray,
    start: np.ndarray,
) -> np.ndarray:
    """a with P(margin > x | no push) = 50%, one width per row."""

    def f(a: np.ndarray, i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        terms = margin_terms(a, sigma[i], ratio * sigma[i], wide_share, log_g_full)
        value, h = chance_indicator(terms.p, -MARGIN_MAX, x[i])
        score = _score_in_centre(terms, sigma[i], ratio * sigma[i])
        change = terms.p * (score - (terms.p * score).sum(axis=1, keepdims=True))
        return value - 0.5, (h * change).sum(axis=1)

    return solve_increasing(f, start, np.full(len(x), -60.0), np.full(len(x), 60.0))


def _fit_margin_extra(games: pd.DataFrame) -> tuple[float, float, np.ndarray, pd.Series]:
    """(wide share, wide ratio, log_g, width per season) by penalised maximum likelihood.

    The gradient goes through the centres by implicit differentiation: a moves so that the closing line
    stays the fair line when a parameter changes.
    """
    rows = _margin_rows(games)
    n = rows.counts.sum(axis=1)
    size = len(rows.seasons)
    warm = {"a": rows.x.copy()}
    abs_cols = [ABS_MARGINS == k for k in range(1, KEY_MARGINS + 1)]

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        logit_e, log_ratio = theta[0], theta[1]
        log_g = theta[2 : 2 + KEY_MARGINS]
        sigma = np.exp(theta[2 + KEY_MARGINS :])[rows.season]
        e, ratio = 1 / (1 + np.exp(-logit_e)), np.exp(log_ratio)
        log_g_full = full_log_g(log_g)
        warm["a"] = a = _centres(rows.x, sigma, ratio, e, log_g_full, warm["a"])
        terms = margin_terms(a, sigma, ratio * sigma, e, log_g_full)
        value = -np.sum(rows.counts * np.where(rows.counts > 0, terms.log_p, 0.0))
        _, h = chance_indicator(terms.p, -MARGIN_MAX, rows.x)
        residual = rows.counts - n[:, None] * terms.p
        q = terms.p * (h - (terms.p * h).sum(axis=1, keepdims=True))
        score_a = _score_in_centre(terms, sigma, ratio * sigma)
        lam = (residual * score_a).sum(axis=1) / (q * score_a).sum(axis=1)
        adjoint = residual - lam[:, None] * q
        wide_part = terms.wide * (terms.z_wide**2 - 1)
        by_season = np.bincount(
            rows.season,
            weights=(adjoint * ((1 - terms.wide) * (terms.z**2 - 1) + wide_part)).sum(axis=1),
            minlength=size,
        )
        grad = np.concatenate(
            [
                [np.sum(adjoint * (terms.wide - e)), np.sum(adjoint * wide_part)],
                [adjoint[:, cols].sum() for cols in abs_cols],
                by_season,
            ]
        )
        grad = -grad
        value += 0.5 * ((logit_e - LOGIT_E_PRIOR[0]) / LOGIT_E_PRIOR[1]) ** 2
        value += 0.5 * ((log_ratio - LOG_RATIO_PRIOR[0]) / LOG_RATIO_PRIOR[1]) ** 2
        value += 0.5 * np.sum((log_g / LOG_G_PRIOR_SD) ** 2)
        grad[0] += (logit_e - LOGIT_E_PRIOR[0]) / LOGIT_E_PRIOR[1] ** 2
        grad[1] += (log_ratio - LOG_RATIO_PRIOR[0]) / LOG_RATIO_PRIOR[1] ** 2
        grad[2 : 2 + KEY_MARGINS] += log_g / LOG_G_PRIOR_SD**2
        return float(value), grad

    start = np.concatenate(
        [[LOGIT_E_PRIOR[0], LOG_RATIO_PRIOR[0]], np.zeros(KEY_MARGINS), np.full(size, np.log(11.0))]
    )
    bounds = [(-6.0, 6.0), (np.log(1.05), np.log(4.0))] + [(-1.0, 1.0)] * KEY_MARGINS
    bounds += [tuple(np.log(MARGIN_SIGMA_BOUNDS))] * size
    found = minimize(
        loss,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-11, "gtol": 1e-5, "maxiter": 1000},
    )
    if not found.success:
        raise RuntimeError(f"margin shape fit did not converge: {found.message}")
    theta = found.x
    return (
        float(1 / (1 + np.exp(-theta[0]))),
        float(np.exp(theta[1])),
        theta[2 : 2 + KEY_MARGINS],
        pd.Series(np.exp(theta[2 + KEY_MARGINS :]), index=rows.seasons),
    )


def _weights_at(
    a: np.ndarray, sigma: np.ndarray, ratio: float, e: float, log_g_full: np.ndarray, pi: np.ndarray
) -> np.ndarray:
    """(rows, parity, overtime) margin mass at the given centres."""
    p = margin_terms(a, sigma, ratio * sigma, e, log_g_full).p
    out = np.zeros((len(a), 2, 2))
    for parity in (0, 1):
        cols = MARGINS % 2 == parity
        out[:, parity, 1] = p[:, cols] @ pi[cols]
        out[:, parity, 0] = p[:, cols].sum(axis=1) - out[:, parity, 1]
    return out


def _fit_overtime_totals(
    games: pd.DataFrame,
    curve: OvertimeCurve,
    wide_share: float,
    wide_ratio: float,
    log_g: np.ndarray,
    sigma_by_season: pd.Series,
) -> tuple[float, float]:
    """(ot_shift, sigma_ot / sigma) from games with a known overtime count, one total width per season."""
    known = games[np.isfinite(games["n_ot"]) & np.isfinite(games["close_total"])]
    if not (known["n_ot"] > 0).any():
        raise ValueError("no overtime games to fit the overtime total on")
    rows = _margin_rows(known)
    sigma_m = sigma_by_season.loc[rows.seasons].to_numpy()[rows.season]
    log_g_full = full_log_g(log_g)
    a = _centres(rows.x, sigma_m, wide_ratio, wide_share, log_g_full, rows.x)
    pi = overtime_chance(curve, ABS_MARGINS)
    weights = _weights_at(a, sigma_m, wide_ratio, wide_share, log_g_full, pi)[rows.which]
    season = rows.season[rows.which]
    x = known["close_total"].to_numpy(float)
    t = known["total"].to_numpy(float)
    ot = (known["n_ot"].to_numpy(float) > 0).astype(float)
    half = np.full(len(x), 0.5)
    warm: dict[str, np.ndarray | None] = {"c": None}

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        shift, log_ratio = theta[0], theta[1]
        ratio = np.exp(log_ratio)
        sigma = np.exp(theta[2:])[season]
        warm["c"], _ = solve_total_closed(x, half, weights, sigma, ratio * sigma, shift, warm["c"])
        c = warm["c"]
        width = sigma * np.where(ot > 0, ratio, 1.0)
        z = (t - c - shift * ot) / width
        value = -np.sum(total_log_density(t, c + shift * ot, width))

        def h(dc: float = 0.0, ds: float = 0.0, dshift: float = 0.0, dratio: float = 0.0) -> np.ndarray:
            moved = sigma * np.exp(ds)
            return total_chance_closed(
                x, c + dc, weights, moved, moved * np.exp(log_ratio + dratio), shift + dshift
            )

        step = 1e-5
        h_c = (h(dc=step) - h(dc=-step)) / (2 * step)
        lam = (z / width) / h_c  # d loglik / dc, divided by dH / dc
        h_sigma = (h(ds=step) - h(ds=-step)) / (2 * step)
        d_shift = np.sum(ot * z / width - lam * (h(dshift=step) - h(dshift=-step)) / (2 * step))
        d_ratio = np.sum(ot * (z**2 - 1) - lam * (h(dratio=step) - h(dratio=-step)) / (2 * step))
        d_sigma = np.bincount(season, weights=z**2 - 1 - lam * h_sigma, minlength=len(rows.seasons))
        return float(value), -np.concatenate([[d_shift, d_ratio], d_sigma])

    start = np.concatenate([[20.0, np.log(1.2)], np.full(len(rows.seasons), np.log(17.0))])
    bounds = [(0.0, 45.0), (np.log(0.6), np.log(2.5))]
    bounds += [tuple(np.log(TOTAL_SIGMA_BOUNDS))] * len(rows.seasons)
    found = minimize(
        loss,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-11, "gtol": 1e-5, "maxiter": 500},
    )
    if not found.success:
        raise RuntimeError(f"overtime total fit did not converge: {found.message}")
    return float(found.x[0]), float(np.exp(found.x[1]))


def _usable(history: pd.DataFrame) -> pd.DataFrame:
    """Games with a closing margin line. `n_ot` is optional."""
    frame = history.copy()
    frame["n_ot"] = frame["n_ot"].astype(float) if "n_ot" in frame else np.nan
    keep = np.isfinite(frame["close_margin"].astype(float)) & np.isfinite(frame["margin"].astype(float))
    return frame[keep & (frame["margin"] != 0)]


def fit_pooled(history: pd.DataFrame, overtime_history: pd.DataFrame | None = None) -> Pooled:
    """Steps 1 and 2. `overtime_history`, when given, supplies the whole overtime part (curve, shift and
    width ratio) instead of `history`; only the half-life selection for early targets uses it."""
    games = _usable(history)
    wide_share, wide_ratio, log_g, sigmas = _fit_margin_extra(games)
    if overtime_history is None:
        source, source_extra = games, (wide_share, wide_ratio, log_g, sigmas)
    else:
        source = _usable(overtime_history)
        source = source[np.isfinite(source["n_ot"])]
        source_extra = _fit_margin_extra(source)
    curve = fit_overtime(source)
    shift, ot_ratio = _fit_overtime_totals(source, curve, *source_extra)
    return Pooled(wide_share, wide_ratio, tuple(float(v) for v in log_g), curve, shift, ot_ratio)


# ---- widths of the target season ----------------------------------------------------------------------


def _season_weights(season: np.ndarray, target: int, half_life: float | None) -> np.ndarray:
    if half_life is None:
        return np.ones(len(season))
    return 0.5 ** (np.maximum(0, target - 1 - season) / half_life)


def _margin_sigma(games: pd.DataFrame, target: int, half_life: float | None, pooled: Pooled) -> float:
    x, which = np.unique(games["close_margin"].to_numpy(float), return_inverse=True)
    counts = np.zeros((len(x), len(MARGINS)))
    weight = _season_weights(games["season"].to_numpy(int), target, half_life)
    np.add.at(counts, (which, games["margin"].to_numpy(int) + MARGIN_MAX), weight)
    log_g_full = full_log_g(pooled.log_g)

    def loss(sigma: float) -> float:
        widths = np.full(len(x), sigma)
        a = _centres(x, widths, pooled.wide_ratio, pooled.wide_share, log_g_full, x)
        terms = margin_terms(a, widths, pooled.wide_ratio * widths, pooled.wide_share, log_g_full)
        return float(-np.sum(counts * np.where(counts > 0, terms.log_p, 0.0)))

    return float(
        minimize_scalar(loss, bounds=MARGIN_SIGMA_BOUNDS, method="bounded", options={"xatol": 1e-4}).x
    )


def _total_sigma(
    games: pd.DataFrame, target: int, half_life: float | None, pooled: Pooled, sigma_margin: float
) -> float:
    games = games[np.isfinite(games["close_total"].astype(float))]
    x_margin, which = np.unique(games["close_margin"].to_numpy(float), return_inverse=True)
    widths = np.full(len(x_margin), sigma_margin)
    log_g_full = full_log_g(pooled.log_g)
    a = _centres(x_margin, widths, pooled.wide_ratio, pooled.wide_share, log_g_full, x_margin)
    pi_by_margin = overtime_chance(pooled.overtime, ABS_MARGINS)
    weights = _weights_at(a, widths, pooled.wide_ratio, pooled.wide_share, log_g_full, pi_by_margin)[which]
    x = games["close_total"].to_numpy(float)
    t = games["total"].to_numpy(float)
    n_ot = games["n_ot"].to_numpy(float)
    pi = overtime_chance(pooled.overtime, np.abs(games["margin"].to_numpy(float)))
    weight = _season_weights(games["season"].to_numpy(int), target, half_life)
    half = np.full(len(x), 0.5)
    warm: dict[str, np.ndarray | None] = {"c": None}

    def loss(sigma: float) -> float:
        warm["c"], _ = solve_total_closed(
            x, half, weights, sigma, pooled.ot_ratio * sigma, pooled.ot_shift, warm["c"]
        )
        c = warm["c"]
        plain = total_log_density(t, c, sigma)
        if pooled.overtime is None:
            return float(-np.sum(weight * plain))
        late = total_log_density(t, c + pooled.ot_shift, pooled.ot_ratio * sigma)
        mixed = np.logaddexp(np.log1p(-pi) + plain, np.log(pi) + late)
        labelled = np.where(n_ot > 0, late, plain)
        return float(-np.sum(weight * np.where(np.isfinite(n_ot), labelled, mixed)))

    return float(
        minimize_scalar(loss, bounds=TOTAL_SIGMA_BOUNDS, method="bounded", options={"xatol": 1e-4}).x
    )


def _shape(version: str, pooled: Pooled, sigma_margin: float, sigma_total: float) -> JointShape:
    return JointShape(
        version=version,
        margin=MarginShape(sigma_margin, pooled.wide_ratio * sigma_margin, pooled.wide_share, pooled.log_g),
        total=TotalShape(sigma_total, pooled.ot_ratio * sigma_total, pooled.ot_shift),
        overtime=pooled.overtime,
    )


def fit(
    history: pd.DataFrame,
    target_season: int,
    version: str,
    half_life_margin: float | None,
    half_life_total: float | None,
    *,
    overtime_history: pd.DataFrame | None = None,
    pooled: Pooled | None = None,
) -> JointShape:
    """Shape for `target_season` from games before it. `history` needs season, margin, total,
    close_margin, close_total and n_ot. `pooled` reuses steps 1 and 2 of the same history."""
    if version not in ("W1", "W2"):
        raise ValueError(f"unknown version {version!r}")
    if (history["season"] > target_season).any():
        raise ValueError(f"history holds games after the target season {target_season}")
    games = _usable(history)
    if version == "W1":
        pooled = NORMAL
    elif pooled is None:
        pooled = fit_pooled(history, overtime_history)
    sigma_margin = _margin_sigma(games, target_season, half_life_margin, pooled)
    sigma_total = _total_sigma(games, target_season, half_life_total, pooled, sigma_margin)
    return _shape(version, pooled, sigma_margin, sigma_total)


# ---- scoring one season ahead -------------------------------------------------------------------------


def score(shape: JointShape, games: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(log p(margin), log p(margin, total)) per game, centred on the closing line, overtime unknown."""
    table = JointTable(shape)
    a = table.margin_centre(games["close_margin"].to_numpy(float), 0.5)
    c = table.total_centre(games["close_total"].to_numpy(float), 0.5, a)
    margin = games["margin"].to_numpy(float)
    return table.log_pmf_margin(a, margin), table.log_pmf(a, c, margin, games["total"].to_numpy(float))


def load_shapes(version: str, path: Path = SHAPE_PATH) -> dict[str, JointShape]:
    stored = json.loads(path.read_text(encoding="utf-8"))["shapes"][version]
    return {key: shape_from_dict(value) for key, value in stored.items()}


# ---- run ----------------------------------------------------------------------------------------------


def run(games: pd.DataFrame) -> dict[str, Any]:
    """Choose the half-lives on 2013 to 2021, then fit every shape that is written out."""
    games = games[["season", "margin", "total", "close_margin", "close_total", "n_ot"]]
    labelled = games[(games["season"] <= OVERTIME_SOURCE_LAST_SEASON) & np.isfinite(games["n_ot"])]
    pooled_cache: dict[int, Pooled] = {}

    def history_before(target: int) -> pd.DataFrame:
        return games[games["season"] < target]

    def pooled_for(target: int, version: str) -> Pooled:
        if version == "W1":
            return NORMAL
        if target not in pooled_cache:
            source = labelled if target < FIRST_OWN_OVERTIME_TARGET else None
            pooled_cache[target] = fit_pooled(history_before(target), source)
        return pooled_cache[target]

    def scored(target: int) -> pd.DataFrame:
        rows = _usable(games[games["season"] == target])
        return rows[np.isfinite(rows["close_total"])]

    half_life: dict[str, dict[str, float | None]] = {}
    selection: list[dict[str, Any]] = []
    for version in ("W1", "W2"):
        half_life[version] = {}
        for part in ("margin", "total"):
            results: dict[float | None, list[np.ndarray]] = {h: [] for h in HALF_LIVES}
            for target in SELECTION_TARGETS:
                past, ahead, pooled = (
                    _usable(history_before(target)),
                    scored(target),
                    pooled_for(target, version),
                )
                sigma_margin = None
                if part == "total":
                    sigma_margin = _margin_sigma(past, target, half_life[version]["margin"], pooled)
                for h in HALF_LIVES:
                    if part == "margin":
                        shape = _shape(version, pooled, _margin_sigma(past, target, h, pooled), 18.0)
                        table = JointTable(shape)
                        a = table.margin_centre(ahead["close_margin"].to_numpy(float), 0.5)
                        values = table.log_pmf_margin(a, ahead["margin"].to_numpy(float))
                    else:
                        sigma_total = _total_sigma(past, target, h, pooled, sigma_margin)
                        margin_part, joint_part = score(
                            _shape(version, pooled, sigma_margin, sigma_total), ahead
                        )
                        values = joint_part - margin_part
                    results[h].append(values)
                    selection.append(
                        {
                            "version": version,
                            "part": part,
                            "half_life": "none" if h is None else h,
                            "target": target,
                            "n": len(values),
                            "mean_loglik": float(np.mean(values)),
                        }
                    )
            half_life[version][part] = max(
                HALF_LIVES, key=lambda h: float(np.mean(np.concatenate(results[h])))
            )

    shapes: dict[str, dict[str, Any]] = {"W1": {}, "W2": {}}
    for version in ("W1", "W2"):
        chosen = half_life[version]
        for target in SHAPE_TARGETS:
            shape = fit(
                history_before(target),
                target,
                version,
                chosen["margin"],
                chosen["total"],
                pooled=pooled_for(target, version),
            )
            shapes[version][str(target)] = shape_to_dict(shape)
        shape = fit(games, FINAL_TARGET, version, chosen["margin"], chosen["total"])
        shapes[version]["final"] = shape_to_dict(shape)
    return {"half_life": half_life, "shapes": shapes, "selection": selection}


def summary(selection: list[dict[str, Any]], half_life: dict[str, dict[str, float | None]]) -> pd.DataFrame:
    """One-season-ahead log likelihood per game on the selection seasons, at the chosen half-lives."""
    rows = pd.DataFrame(selection)
    out = {}
    for version, chosen in half_life.items():
        values = {}
        for part in ("margin", "total"):
            label = "none" if chosen[part] is None else chosen[part]
            take = rows[(rows["version"] == version) & (rows["part"] == part) & (rows["half_life"] == label)]
            values[part] = float(np.average(take["mean_loglik"], weights=take["n"]))
        values["joint"] = values["margin"] + values["total"]
        out[version] = values
    return pd.DataFrame(out).T


def main() -> None:
    # Imported here so that reading the shapes back needs neither the loader nor the job queue.
    from scripts.nba_research.overhaul_261221.common import heavy_slot
    from scripts.nba_research.overhaul_261221.data import load_training

    games, _ = load_training()
    with heavy_slot("fit_shape"):
        started = time.perf_counter()
        out = run(games)
        out["fit_seconds"] = round(time.perf_counter() - started, 1)
    chosen = out["half_life"]
    out["half_life"] = {
        v: {part: "none" if h is None else h for part, h in parts.items()} for v, parts in chosen.items()
    }
    SHAPE_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("half-lives", out["half_life"])
    print(summary(out["selection"], chosen).to_string(float_format=lambda v: f"{v:.5f}"))
    for version in ("W1", "W2"):
        for key in ("2022", "final"):
            print(version, key, json.dumps(out["shapes"][version][key]))
    print("fit seconds", out["fit_seconds"])


if __name__ == "__main__":
    main()
