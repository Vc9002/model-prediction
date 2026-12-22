"""O3 of `nba-joint-v1`: a correction on O2, trained to predict the *line* of earlier games from the
champions' cached features. No market field and nothing from the game's own line is an input.

`main()` picks the model per market, adds that choice to `own_view_settings.json`, and writes
`SCRATCH/own_view.pkl` and `own_view_screen.json`.
"""

from __future__ import annotations

import json
import math
import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from scripts.nba_research.overhaul_261221.data import FINAL_FROM_ET, OUT, SCRATCH, load_training
from scripts.nba_research.overhaul_261221.ratings import (
    MARKETS,
    OBSERVERS,
    SETTINGS_PATH,
    TUNE_SEASONS,
    Settings,
    coefficients,
    load_settings,
    past_lines,
    run_filter,
)

PICKLE_PATH = SCRATCH / "own_view.pkl"
SCREEN_PATH = OUT / "own_view_screen.json"
FIRST_TRAINING_SEASON = 2019
MARKET_FIELDS = frozenset({"market", "pm_tot_mkt", "espn_tot_27", "tot_close_hist", "spread_mkt"})
RIDGE_STRENGTHS = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0)
BLEND_PRIOR_SD = 0.1
CONSTANT_SPREAD = 1e-9  # relative spread below which a training column counts as constant


@dataclass(frozen=True)
class CorrectionPlan:
    """Which model each market uses. From `freeze_from` (an ET date) on, one model fitted on the rows
    before that date serves every game; before it, each season uses earlier seasons."""

    choice: dict[str, tuple[str, float]]  # market -> (kind, strength)
    freeze_from: str | None = None


@dataclass(frozen=True)
class Correction:
    market: str
    names: tuple[str, ...]
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    model: Any  # None when there was nothing earlier to learn from: the correction is then zero


def feature_table(inputs: dict[str, dict], event_ids: Sequence[str], market: str) -> pd.DataFrame:
    """One row per id, NaN where a value is missing; an id without cached features is all NaN."""
    rows = []
    for event_id in event_ids:
        cached = inputs.get(event_id) or {}
        parts = [("pure", cached.get("pure")), ("deep", cached.get("deep"))]
        if market == "total":
            parts.append(("tot", (cached.get("tot_pure") or {}).get("feats")))
        row = {}
        for prefix, values in parts:
            for key, value in (values or {}).items():
                if key in MARKET_FIELDS:
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                row[f"{prefix}.{key}"] = number if math.isfinite(number) else math.nan
        rows.append(row)
    return pd.DataFrame(rows, index=list(event_ids), dtype=float)


def _matrix(table: pd.DataFrame, correction: Correction) -> np.ndarray:
    values = table.reindex(columns=list(correction.names)).to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, correction.median)
    return (values - correction.mean) / correction.scale


def _fit(table: pd.DataFrame, target: np.ndarray, market: str, kind: str, strength: float) -> Correction:
    empty = Correction(market, (), np.empty(0), np.empty(0), np.empty(0), None)
    if len(target) == 0:
        return empty
    table = table.dropna(axis=1, how="all")
    names = tuple(sorted(table.columns))
    values = table[list(names)].to_numpy(dtype=float)
    median = np.nanmedian(values, axis=0)
    filled = np.where(np.isfinite(values), values, median)
    scale = filled.std(axis=0)
    mean = filled.mean(axis=0)
    # Some cached features are pure rounding noise (1e-14) until injury reports start. Dividing by that
    # spread turns their later real values into numbers around 1e16.
    varies = scale > CONSTANT_SPREAD * np.maximum(1.0, np.abs(mean))
    names = tuple(n for n, keep in zip(names, varies, strict=True) if keep)
    filled, median, mean, scale = filled[:, varies], median[varies], mean[varies], scale[varies]
    if kind == "ridge":
        model: Any = Ridge(alpha=strength)
    elif kind == "boost":
        model = HistGradientBoostingRegressor(
            max_depth=3,
            max_iter=300,
            learning_rate=0.03,
            min_samples_leaf=60,
            l2_regularization=10.0,
            early_stopping=False,
            random_state=0,
        )
    else:
        raise ValueError(f"unknown correction kind {kind!r}")
    model.fit((filled - mean) / scale, target)
    return Correction(market, names, median, mean, scale, model)


def _training_rows(
    games: pd.DataFrame,
    inputs: dict[str, dict],
    base: pd.DataFrame,
    market: str,
    before_season: int | None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(features, target = past line - O2, season) of the games a correction may learn from."""
    games = games.sort_values(["date_et", "event_id"])  # a fit must not depend on the caller's row order
    forecast = base.set_index("event_id")["forecast"].reindex(games["event_id"]).to_numpy(dtype=float)
    target = past_lines(games, market) - forecast
    season = games["season"].to_numpy()
    keep = np.isfinite(target) & (season >= FIRST_TRAINING_SEASON)
    keep &= np.array([bool((inputs.get(e) or {}).get("pure")) for e in games["event_id"]], dtype=bool)
    if before_season is not None:
        keep &= season < before_season
    ids = games["event_id"].to_numpy()[keep]
    return feature_table(inputs, ids, market), target[keep], season[keep]


def fit_correction(
    games: pd.DataFrame,
    inputs: dict[str, dict],
    base: pd.DataFrame,
    market: str,
    *,
    before_season: int | None,
    kind: str,
    strength: float,
) -> Correction:
    table, target, _ = _training_rows(games, inputs, base, market, before_season)
    return _fit(table, target, market, kind, strength)


def apply_correction(
    correction: Correction, games: pd.DataFrame, inputs: dict[str, dict], base: pd.DataFrame
) -> pd.Series:
    """The corrected forecast (O2 plus correction) by event id. NaN where O2 is NaN, or where a model
    exists and the game has no cached features."""
    ids = games["event_id"].to_numpy()
    forecast = base.set_index("event_id")["forecast"].reindex(ids).to_numpy(dtype=float)
    if correction.model is None or len(ids) == 0:
        return pd.Series(forecast, index=ids)
    table = feature_table(inputs, ids, correction.market)
    add = correction.model.predict(_matrix(table, correction))
    known = np.array([bool((inputs.get(e) or {}).get("pure")) for e in ids], dtype=bool)
    return pd.Series(np.where(known, forecast + add, np.nan), index=ids)


def _corrected(
    games: pd.DataFrame,
    inputs: dict[str, dict],
    base: pd.DataFrame,
    market: str,
    plan: CorrectionPlan,
) -> np.ndarray:
    kind, strength = plan.choice[market]
    result = np.full(len(games), np.nan)
    frozen = np.zeros(len(games), dtype=bool)
    if plan.freeze_from is not None:
        frozen = (games["date_et"] >= plan.freeze_from).to_numpy()
        if frozen.any():
            correction = fit_correction(
                games[~frozen], inputs, base, market, before_season=None, kind=kind, strength=strength
            )
            result[frozen] = apply_correction(correction, games[frozen], inputs, base).to_numpy()
    for season in sorted(games.loc[~frozen, "season"].unique()):
        rows = ~frozen & (games["season"] == season).to_numpy()
        correction = fit_correction(
            games[~frozen], inputs, base, market, before_season=int(season), kind=kind, strength=strength
        )
        result[rows] = apply_correction(correction, games[rows], inputs, base).to_numpy()
    return result


def own_view(
    games: pd.DataFrame,
    inputs: dict[str, dict],
    settings: dict[str, dict[str, Settings]],
    correction_plan: CorrectionPlan,
) -> dict[str, pd.DataFrame]:
    """ "O1", "O2", "O3": event_id, own_margin, own_total, var_margin, var_total, one row per game."""
    frames = {name: pd.DataFrame({"event_id": games["event_id"].to_numpy()}) for name in ("O1", "O2", "O3")}
    for market in MARKETS:
        for name, use_lines in OBSERVERS.items():
            run = run_filter(games, market, settings[name][market], use_lines=use_lines)
            frames[name][f"own_{market}"] = run["forecast"]
            frames[name][f"var_{market}"] = run["variance"]
            if name == "O2":
                frames["O3"][f"own_{market}"] = _corrected(games, inputs, run, market, correction_plan)
                frames["O3"][f"var_{market}"] = run["variance"]
    order = ["event_id", "own_margin", "own_total", "var_margin", "var_total"]
    return {name: frame[order] for name, frame in frames.items()}


def choose(games: pd.DataFrame, inputs: dict[str, dict], base: pd.DataFrame, market: str) -> dict:
    """RMS error against the line on 2020 and 2021, each predicted from earlier seasons only."""
    table, target, season = _training_rows(games, inputs, base, market, before_season=2022)
    candidates = [("ridge", s) for s in RIDGE_STRENGTHS] + [("boost", 0.0)]
    test = (2020, 2021)
    scored = np.isin(season, test)
    errors = []
    for kind, strength in candidates:
        squared = []
        for year in test:
            train, held = season < year, season == year
            fitted = _fit(table[train], target[train], market, kind, strength)
            predicted = fitted.model.predict(_matrix(table[held], fitted))
            squared.append((target[held] - predicted) ** 2)
        rms = float(np.sqrt(np.mean(np.concatenate(squared))))
        errors.append({"kind": kind, "strength": strength, "rms": rms})
    best = min(errors, key=lambda e: e["rms"])
    return {
        "kind": best["kind"],
        "strength": best["strength"],
        "rms": best["rms"],
        "rms_without_correction": float(np.sqrt(np.mean(target[scored] ** 2))),
        "n": int(scored.sum()),
        "errors": errors,
    }


def load_plan(freeze_from: str | None = None) -> CorrectionPlan:
    chosen = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))["o3"]
    return CorrectionPlan({m: (chosen[m]["kind"], chosen[m]["strength"]) for m in MARKETS}, freeze_from)


def blend_weight(own_gap: np.ndarray, result_gap: np.ndarray) -> dict[str, float]:
    """Posterior of w in (result - line) = w (own - line) + noise, with prior N(0, 0.1^2) on w."""
    ols = float(own_gap @ result_gap / (own_gap @ own_gap))
    noise = float(np.mean(result_gap**2))  # the definition the lead's W3 weight uses
    precision = float(own_gap @ own_gap) / noise + 1 / BLEND_PRIOR_SD**2
    return {
        "weight": float(own_gap @ result_gap) / noise / precision,
        "se": math.sqrt(1 / precision),
        "unshrunk": ols,
        "n": len(own_gap),
    }


def screen(games: pd.DataFrame, views: dict[str, pd.DataFrame]) -> dict:
    """Distance to the 60-minute line by season, and blend weights learned on 2019-2021."""
    out: dict = {"distance_to_60_minute_line": {}, "blend_weight": {}}
    for market in MARKETS:
        line = games[f"book_{market}"].to_numpy(dtype=float)
        forecasts = {
            name: view.set_index("event_id")[f"own_{market}"].reindex(games["event_id"]).to_numpy(dtype=float)
            for name, view in views.items()
        }
        forecasts["player"] = games[f"player_{market}"].to_numpy(dtype=float)
        if market == "total":
            forecasts["player_old_no_injury"] = games["old_player_total_no_injury"].to_numpy(dtype=float)
        by_season = {}
        for season in range(2019, 2024):
            rows = (games["season"] == season).to_numpy() & np.isfinite(line)
            for name in ("O1", "O2", "O3"):
                rows &= np.isfinite(forecasts[name])
            # The player total only starts in 2021-22; before that the three own views share their games.
            names = [n for n, f in forecasts.items() if np.isfinite(f[rows]).any()]
            for name in names:
                if name != "player_old_no_injury":
                    rows &= np.isfinite(forecasts[name])
            entry = {"n": int(rows.sum())}
            for name in forecasts:
                gap = forecasts[name][rows] - line[rows]
                gap = gap[np.isfinite(gap)]
                entry[name] = (
                    {
                        "rms": float(np.sqrt(np.mean(gap**2))),
                        "mean": float(gap.mean()),
                        "n": len(gap),
                    }
                    if len(gap)
                    else None
                )
            by_season[str(season)] = entry
        out["distance_to_60_minute_line"][market] = by_season

        result = games[market].to_numpy(dtype=float)
        weights = {}
        for name, forecast in forecasts.items():
            rows = games["season"].isin(TUNE_SEASONS).to_numpy()
            rows &= np.isfinite(forecast) & np.isfinite(line) & np.isfinite(result)
            weights[name] = (
                blend_weight(forecast[rows] - line[rows], result[rows] - line[rows]) if rows.any() else None
            )
        out["blend_weight"][market] = weights
    return out


def main() -> None:
    from scripts.nba_research.overhaul_261221.common import heavy_slot

    games, inputs = load_training()
    settings = load_settings()
    with heavy_slot("own view correction"):
        early = games[games["season"] <= max(TUNE_SEASONS)]
        choice = {}
        for market in MARKETS:
            base = run_filter(early, market, settings["O2"][market], use_lines=True)
            choice[market] = choose(early, inputs, base, market)
        stored = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        stored["o3"] = choice
        SETTINGS_PATH.write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")

        views = own_view(games, inputs, settings, load_plan())
        keep = games["season"] >= FIRST_TRAINING_SEASON
        ids = set(games.loc[keep, "event_id"])
        saved = {k: v[v["event_id"].isin(ids)].reset_index(drop=True) for k, v in views.items()}
        with PICKLE_PATH.open("wb") as handle:
            pickle.dump(saved, handle, protocol=5)
        report = screen(games, views)
    SCREEN_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for market in MARKETS:
        c = choice[market]
        print(
            f"O3 {market}: {c['kind']} {c['strength']} rms {c['rms']:.4f}, none {c['rms_without_correction']:.4f}"
        )
        print("  " + ", ".join(f"{e['kind']}{e['strength']:g}={e['rms']:.4f}" for e in c["errors"]))
        for season, entry in report["distance_to_60_minute_line"][market].items():
            cells = [f"{k}={v['rms']:.3f}/{v['mean']:+.3f}" for k, v in entry.items() if k != "n" and v]
            print(f"  {season} n={entry['n']} " + " ".join(cells))
        for name, w in report["blend_weight"][market].items():
            if w:
                print(
                    f"  blend {name}: {w['weight']:.3f} se {w['se']:.3f} raw {w['unshrunk']:.3f} n={w['n']}"
                )
    upto = games[(games["season"] <= 2025) & (games["date_et"] < FINAL_FROM_ET)]
    for which in ("tuned_2019_2021", "final"):
        used = load_settings(which)
        for market in MARKETS:
            values = coefficients(upto, market, used["O2"][market], use_lines=True)
            print(f"end 2025 O2 {market} [{which}]: " + ", ".join(f"{k}={v:.3f}" for k, v in values.items()))


if __name__ == "__main__":
    main()
