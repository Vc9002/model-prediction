"""Total v12 research models & selection rules.

Research-only module: never modifies production/v10 files under src/ or config/.
All model weights and shrinkage parameters are fitted strictly on train (< 2025-11-03).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from spread_c9_c10.models import (
    C9Params,
    fit_box_prior,
    game_features_c9,
    iter_walk_custom,
)

from model_prediction.features.nba_player_ratings import (
    GameBox,
    InjuryReportIndex,
    PlayerLayerState,
    RatingParams,
    season_year_of,
)


class AdaptiveBaselinePlayerState(PlayerLayerState):
    """PlayerLayerState using B5-style season-adaptive eff_base and pace_base (PIT).

    Replaces the flat ``league[-max(current, 150):]`` padding (which weights prior-season
    and current-season games equally 1:1 through game 150) with a rolling current-season
    mean shrunk toward the prior season's closing mean using ``prior_games`` pseudo-games.
    """

    def __init__(
        self,
        params: RatingParams,
        prior: Any,
        minutes_model: Any,
        *,
        fringe_rates: Sequence[float] | None = None,
        rolling_games: int = 300,
        prior_games: float = 30.0,
    ) -> None:
        super().__init__(params, prior, minutes_model, fringe_rates=fringe_rates)
        self.baseline_rolling_games = rolling_games
        self.baseline_prior_games = prior_games

    def _baselines(self, day: str) -> tuple[float, float]:
        if not self.league:
            return 0.0, 0.0
        season = season_year_of(day)
        current_rows = [(s, p, e) for (s, p, e) in self.league if s == season][-self.baseline_rolling_games :]
        prev_rows = [(s, p, e) for (s, p, e) in self.league if s != season][-self.baseline_rolling_games :]

        def _means(rows: Sequence[tuple[int, float, float]]) -> tuple[float, float]:
            pace = float(np.mean([r[1] for r in rows]))
            eff = float(np.mean([r[2] for r in rows]))
            return eff, pace

        if not prev_rows:
            return _means(current_rows)
        prev_eff, prev_pace = _means(prev_rows)
        if not current_rows:
            return prev_eff, prev_pace
        cur_eff, cur_pace = _means(current_rows)
        n = float(len(current_rows))
        k = float(self.baseline_prior_games)
        w = n / (n + k)
        return w * cur_eff + (1.0 - w) * prev_eff, w * cur_pace + (1.0 - w) * prev_pace


def total_design_row(row: Mapping[str, Any], variant: str) -> np.ndarray | None:
    """5-column design vector matching `nba_player_v10.total_design`:
    [1, poss_x_eff, b2b_count, three_in_four_count, playoff].
    """
    v = row["variants"].get(variant)
    if v is None or v.get("reason") is not None:
        return None
    raw = (
        float(row["poss_hat"])
        * (2.0 * float(row["eff_base"]) + float(row["total_const"]) + float(v["U_home"]) + float(v["U_away"]))
        / 100.0
    )
    return np.array(
        [
            1.0,
            raw,
            float(int(bool(row["home_b2b"])) + int(bool(row["away_b2b"]))),
            float(int(bool(row["home_3in4"])) + int(bool(row["away_3in4"]))),
            1.0 if row["playoff"] else 0.0,
        ],
        dtype=float,
    )


@dataclass(frozen=True)
class TotalModelFit:
    coef: tuple[float, float, float, float, float]  # intercept, poss_x_eff, b2b_count, 3in4_count, playoff
    sigma_train: float
    n_train: int
    lambda_train_raw: float
    lambda_train_clipped: float
    sigma_vs_close_train: float

    def predict(self, row: Mapping[str, Any], variant: str) -> float | None:
        x = total_design_row(row, variant)
        if x is None:
            return None
        return float(x @ np.asarray(self.coef, dtype=float))


def fit_total_linear(
    train_rows: Sequence[Mapping[str, Any]],
    variant: str,
    closes_total: Mapping[str, float],
) -> TotalModelFit:
    """Fit 5-param total OLS strictly on train rows (< VAL_START) and compute train lambda/sigma."""
    xs: list[np.ndarray] = []
    ys: list[float] = []
    usable: list[tuple[Mapping[str, Any], float]] = []
    for r in train_rows:
        x = total_design_row(r, variant)
        if x is None:
            continue
        yt = float(r["home_score"] + r["away_score"])
        xs.append(x)
        ys.append(yt)
        usable.append((r, yt))
    X = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    preds = X @ beta
    sigma_train = float(np.sqrt(np.mean((y - preds) ** 2)))

    dm: list[float] = []
    da: list[float] = []
    close_res: list[float] = []
    for (r, yt), pred in zip(usable, preds, strict=True):
        eid = str(r["event_id"])
        lt = closes_total.get(eid)
        if lt is not None and math.isfinite(lt):
            dm.append(float(pred) - float(lt))
            da.append(float(yt) - float(lt))
            close_res.append(float(yt) - float(lt))
    dm_arr = np.asarray(dm, dtype=float)
    da_arr = np.asarray(da, dtype=float)
    denom = float(np.dot(dm_arr, dm_arr))
    lam_raw = float(np.dot(dm_arr, da_arr) / denom) if denom > 0.0 else 0.0
    sigma_close = float(np.sqrt(np.mean(np.square(close_res)))) if close_res else sigma_train
    return TotalModelFit(
        coef=tuple(float(b) for b in beta),
        sigma_train=sigma_train,
        n_train=len(usable),
        lambda_train_raw=lam_raw,
        lambda_train_clipped=max(0.0, lam_raw),
        sigma_vs_close_train=sigma_close,
    )


def date_cluster_lambda_ci(
    dates: Sequence[str],
    model_vals: Sequence[float],
    close_vals: Sequence[float],
    actual_vals: Sequence[float],
    *,
    draws: int = 2000,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Through-origin OLS lambda and Pearson corr with 95% date-cluster bootstrap CI."""
    if len(dates) == 0:
        return {"n": 0}
    by_day: dict[str, list[int]] = {}
    for i, d in enumerate(dates):
        by_day.setdefault(str(d), []).append(i)
    day_keys = sorted(by_day)
    dm = np.asarray(model_vals, dtype=float) - np.asarray(close_vals, dtype=float)
    da = np.asarray(actual_vals, dtype=float) - np.asarray(close_vals, dtype=float)

    def _stats(idx: Sequence[int]) -> tuple[float, float]:
        x = dm[idx]
        y = da[idx]
        xx = float(np.dot(x, x))
        lam = float(np.dot(x, y) / xx) if xx > 0 else 0.0
        sx = float(np.std(x))
        sy = float(np.std(y))
        cor = float(np.corrcoef(x, y)[0, 1]) if (sx > 0 and sy > 0) else 0.0
        return lam, cor

    all_idx = list(range(len(dates)))
    lam0, cor0 = _stats(all_idx)
    rng = np.random.default_rng(seed)
    n_days = len(day_keys)
    day_idx_lists = [by_day[k] for k in day_keys]
    lams: list[float] = []
    cors: list[float] = []
    for _ in range(draws):
        sampled_days = rng.integers(0, n_days, size=n_days)
        idx = [i for d_i in sampled_days for i in day_idx_lists[int(d_i)]]
        l, c = _stats(idx)
        lams.append(l)
        cors.append(c)
    l_lo, l_hi = np.percentile(lams, [2.5, 97.5])
    c_lo, c_hi = np.percentile(cors, [2.5, 97.5])
    return {
        "n": len(dates),
        "n_dates": n_days,
        "lambda": lam0,
        "lambda_ci": [float(l_lo), float(l_hi)],
        "corr": cor0,
        "corr_ci": [float(c_lo), float(c_hi)],
        "g1_ci_positive": bool(l_lo > 0.0 and c_lo > 0.0),
    }


def select_max_net_edge_side(
    p_over: float,
    ask_over: float,
    ask_under: float,
    *,
    fee_coeff: float = 0.06,
    tie_p_over: float | None = None,
) -> tuple[bool, float, float, float, float]:
    """Select the side maximizing expected net edge = P(side) - ask - fee(ask).

    When both sides have equal net edge (within 1e-12, e.g., symmetric asks on an exact
    50/50 coin flip), breaks the tie cleanly using `tie_p_over` (or `p_over`).
    Returns `(pick_over, chosen_p, chosen_ask, chosen_fee, chosen_net_edge)`.
    """
    p_under = 1.0 - p_over
    fee_o = fee_coeff * ask_over * (1.0 - ask_over)
    fee_u = fee_coeff * ask_under * (1.0 - ask_under)
    edge_o = p_over - ask_over - fee_o
    edge_u = p_under - ask_under - fee_u

    if abs(edge_o - edge_u) < 1e-12:
        ref = p_over if tie_p_over is None else tie_p_over
        pick_over = ref >= 0.5
    else:
        pick_over = edge_o > edge_u

    if pick_over:
        return True, p_over, ask_over, fee_o, edge_o
    return False, p_under, ask_under, fee_u, edge_u


def collect_walk_rows(
    games: Sequence[GameBox],
    state: PlayerLayerState,
    injuries: InjuryReportIndex | None,
    c9_params: C9Params,
    *,
    start: str,
    end: str,
    with_oracle: bool = False,
) -> list[dict[str, Any]]:
    """Run PIT walk capturing v10 + c9 variants alongside actual scores & timestamps."""
    rows: list[dict[str, Any]] = []

    def on_day(day: str, day_games: list[GameBox], st: PlayerLayerState) -> None:
        for g in day_games:
            feats = game_features_c9(st, g, injuries, c9_params, with_oracle=with_oracle)
            feats["home_score"] = g.home_score
            feats["away_score"] = g.away_score
            feats["start_utc"] = g.start_utc
            feats["season_year"] = g.season_year
            rows.append(feats)

    iter_walk_custom(games, state, start=start, end=end, on_day=on_day)
    return rows


def ensure_total_prior_fit(
    train_games: Sequence[GameBox],
    half_life_days: float,
    minutes_model: Any,
    fringe_rates: Sequence[float],
    prior_minutes: float,
    model_start: str,
    val_start: str,
) -> Any:
    """Fit BoxPrior strictly on [model_start, val_start)."""
    return fit_box_prior(
        train_games, half_life_days, minutes_model, fringe_rates, prior_minutes, model_start, val_start
    )


def __all_dummy() -> Iterable[str]:
    return ()
