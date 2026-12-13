"""Pure-Basketball NBA Spread & Moneyline Research Benchmark (Zero ESPN / Zero PM Anchors).

Evaluates strictly out-of-sample on Train (< 2025-11-03), Val (2025-11-03..2026-02-22),
Holdout26 (2026-02-23..2026-06-30), and S27 (2026-10-20..2026-12-12).

Zero ESPN anchor, zero Polymarket price/mid anchor, and zero Polymarket threshold `L`
as a model feature in the pure-prediction candidates (`P(Margin > L)` evaluated strictly
from pure basketball distribution `F((mu_pure - L) / sigma_pure)`).

Percentages and probability cents ONLY — never American odds.
"""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LogisticRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

REPO = Path(__file__).resolve().parents[3]
SPREAD_CACHE = REPO / "outputs" / "nba" / "spread_v13" / "dataset_cache.pkl"
ML_CACHE = REPO / "outputs" / "nba" / "ml_v13" / "dataset_cache.pkl"
OUT_DIR = REPO / "outputs" / "nba" / "pure_v14"

NORM = NormalDist()
FEE_COEFF = 0.06
TRAIN_START = "2018-10-16"
INJ_ERA_START = "2021-10-19"
VAL_START = "2025-11-03"
HOLDOUT_START = "2026-02-23"
S27_START = "2026-10-20"
FRESH_START = "2026-12-06"
L15_START = "2026-11-28"

PURE_CORE_6 = (
    "m_v10",
    "m_c9",
    "m_c10",
    "m_90",
    "m_exavail",
    "warm_elo_mid_logit",
)

PURE_FULL_FEATS = (
    "m_v10",
    "m_c9",
    "m_c10",
    "m_90",
    "m_exavail",
    "m_c9_pace",
    "inj_delta_m",
    "c9_shift_m",
    "m_90_minus_c10",
    "inj_lost_pts_diff",
    "inj_lost_ast_diff",
    "inj_lost_def_diff",
    "inj_lost_ts_diff",
    "repl_diff",
    "warm_elo_slow_logit",
    "warm_elo_mid_logit",
    "warm_elo_fast_logit",
    "warm_elo_fast_minus_slow",
    "pythag_minus_elo_diff",
    "tm_hl5_diff",
    "tm_hl12_diff",
    "tm_hl30_diff",
    "tm_trend_gap",
    "tm_sea_diff",
    "adj_margin_s",
    "adj_margin_f",
    "adj_margin_sea",
    "adj_margin_f_gated",
    "adj_margin_sea_gated",
    "tm_hl5_gated",
    "elo_early_boost",
    "venue_split_margin",
    "venue_split_gated",
    "efg_match_diff",
    "tov_match_diff",
    "oreb_match_diff",
    "ft_match_diff",
    "fg3_match_diff",
    "ast_diff",
    "disrupt_diff",
    "fg3_hot_hand_diff",
    "ts_hot_hand_diff",
    "travel_miles_1g_diff",
    "travel_miles_3g_diff",
    "tz_east_diff",
    "jet_lag_diff",
    "rest_h",
    "rest_a",
    "b2b_h",
    "b2b_a",
    "rested_vs_b2b",
    "b2b_away_road",
    "alt_away_tired",
    "cont_min",
    "sea_w",
)

ATS_ORTHO_FEATS = (
    "inj_delta_m",
    "c9_shift_m",
    "m_90_minus_c10",
    "inj_lost_pts_diff",
    "inj_lost_ast_diff",
    "inj_lost_def_diff",
    "fg3_hot_hand_diff",
    "ts_hot_hand_diff",
    "jet_lag_diff",
    "tz_east_diff",
    "rested_vs_b2b",
    "b2b_away_road",
    "alt_away_tired",
    "venue_split_gated",
    "pythag_minus_elo_diff",
    "tm_trend_gap",
    "repl_diff",
    "u_sum",
)


def _norm_cdf_vec(z: np.ndarray) -> np.ndarray:
    return np.array([NORM.cdf(float(x)) for x in z], dtype=float)


def _pm_fee(ask: float) -> float:
    return FEE_COEFF * ask * (1.0 - ask)


def _net_pnl(win: bool, ask: float) -> float:
    nc = min(0.999, ask + _pm_fee(ask))
    return ((1.0 - nc) / nc) if win else -1.0


def _add_eng_features(rows: list[dict[str, Any]]) -> np.ndarray:
    """Engineered strictly-PIT pure basketball interactions (0 market inputs)."""
    out = []
    for r in rows:
        p = r["pure"]
        sea_w = float(p.get("sea_w", 0.5))
        elo_mid = float(p.get("warm_elo_mid_logit", 0.0))
        hl5 = float(p.get("tm_hl5_diff", 0.0))
        pace = float(p.get("pace_mean_f", 99.0)) / 100.0
        net_match = (
            float(p.get("efg_match_diff", 0.0))
            - float(p.get("tov_match_diff", 0.0))
            + 0.5 * float(p.get("oreb_match_diff", 0.0))
            + 0.4 * float(p.get("ft_match_diff", 0.0))
        )
        m_avg = 0.5 * (float(p.get("m_c10", 0.0)) + float(p.get("m_v10", 0.0)))
        early_elo = (1.0 - sea_w) * elo_mid
        late_hl5 = sea_w * hl5
        inj_pts = float(p.get("inj_lost_pts_diff", 0.0))
        inj_cov = float(p.get("inj_cov_sides", 0.0)) / 2.0
        road_b2b_travel = float(p.get("b2b_away_road", 0.0)) * float(p.get("travel_miles_3g_diff", 0.0))
        hot_gap = float(p.get("ts_hot_hand_diff", 0.0)) + 0.5 * float(p.get("fg3_hot_hand_diff", 0.0))
        out.append(
            [
                m_avg * pace,
                early_elo,
                late_hl5,
                net_match,
                net_match * pace,
                inj_pts * inj_cov,
                road_b2b_travel,
                hot_gap,
            ]
        )
    return np.nan_to_num(np.asarray(out, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def _mat(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> np.ndarray:
    arr = np.array([[float(r["pure"].get(k, 0.0) or 0.0) for k in keys] for r in rows], dtype=float)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _eval_margin(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {
        "n": len(y),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
    }


def _eval_prob(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    acc = float(np.mean((pc >= 0.5) == (y >= 0.5)))
    br = float(np.mean((pc - y) ** 2))
    ll = float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))
    return {"n": len(y), "acc": acc, "brier": br, "ll": ll}


def _eval_spread_pm(rows: list[dict[str, Any]], p_home: np.ndarray) -> dict[str, Any]:
    maj, g0, g2, g35 = [], [], [], []
    for i, r in enumerate(rows):
        sm = r["spread_mkt"]
        act = float(r["margin"])
        L = float(sm["threshold_home_margin"])
        if abs(act - L) < 1e-9:
            continue
        yh = 1.0 if act > L else 0.0
        ph = float(p_home[i])
        pick_h = ph >= 0.5
        p_sel = ph if pick_h else (1.0 - ph)
        ask = float(sm["ask_home"] if pick_h else sm["ask_away"])
        win = (yh > 0.5) if pick_h else (yh < 0.5)
        edge = p_sel - ask
        pnl = _net_pnl(win, ask)
        item = (1.0 if win else 0.0, pnl)
        maj.append(item)
        if edge >= 0.0:
            g0.append(item)
        if edge >= 0.02:
            g2.append(item)
        if edge >= 0.035:
            g35.append(item)

    def _agg(sub: list[tuple[float, float]]) -> dict[str, Any]:
        if not sub:
            return {"bets": 0, "w": 0, "l": 0, "wp": 0.0, "net": 0.0, "roi": 0.0}
        w = int(sum(x[0] for x in sub))
        net = float(sum(x[1] for x in sub))
        return {
            "bets": len(sub),
            "w": w,
            "l": len(sub) - w,
            "wp": w / len(sub),
            "net": net,
            "roi": net / len(sub),
        }

    return {"maj_all": _agg(maj), "raw_ge_0": _agg(g0), "raw_ge_2": _agg(g2), "raw_ge_35": _agg(g35)}


def _eval_ml_pm(rows: list[dict[str, Any]], p_home: np.ndarray) -> dict[str, Any]:
    maj, g0, g15, g2 = [], [], [], []
    for i, r in enumerate(rows):
        live = r["market"]["live"]
        ha, aa = float(live["ha"]), float(live["aa"])
        yh = float(r["y"])
        ph = float(p_home[i])
        pick_h = ph >= 0.5
        p_sel = ph if pick_h else (1.0 - ph)
        ask = ha if pick_h else aa
        win = (yh > 0.5) if pick_h else (yh < 0.5)
        raw_edge = p_sel - ask
        net_edge = raw_edge - _pm_fee(ask)
        item = (1.0 if win else 0.0, _net_pnl(win, ask))
        maj.append(item)
        if raw_edge >= 0.015:
            g15.append(item)
        if net_edge >= 0.0:
            g0.append(item)
        if net_edge >= 0.02:
            g2.append(item)

    def _agg(sub: list[tuple[float, float]]) -> dict[str, Any]:
        if not sub:
            return {"bets": 0, "w": 0, "l": 0, "wp": 0.0, "net": 0.0, "roi": 0.0}
        w = int(sum(x[0] for x in sub))
        net = float(sum(x[1] for x in sub))
        return {
            "bets": len(sub),
            "w": w,
            "l": len(sub) - w,
            "wp": w / len(sub),
            "net": net,
            "roi": net / len(sub),
        }

    return {"maj_all": _agg(maj), "raw_ge_15": _agg(g15), "net_ge_0": _agg(g0), "net_ge_2": _agg(g2)}


def run_spread_benchmark() -> dict[str, Any]:
    cache = pickle.loads(SPREAD_CACHE.read_bytes())
    all_rows: list[dict[str, Any]] = cache["rows"]
    tr_rows = [r for r in all_rows if r["date"] < VAL_START]
    va_rows = [r for r in all_rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26_rows = [r for r in all_rows if HOLDOUT_START <= r["date"] < S27_START]
    s27_pm = [r for r in all_rows if r["date"] >= S27_START and r.get("spread_mkt") is not None]

    y_tr = np.array([float(r["margin"]) for r in tr_rows], float)
    y_va = np.array([float(r["margin"]) for r in va_rows], float)
    y_h26 = np.array([float(r["margin"]) for r in h26_rows], float)
    y_s27 = np.array([float(r["margin"]) for r in s27_pm], float)

    X6_tr, X6_va, X6_h26, X6_s27 = (_mat(rs, PURE_CORE_6) for rs in (tr_rows, va_rows, h26_rows, s27_pm))
    XF_tr, XF_va, XF_h26, XF_s27 = (_mat(rs, PURE_FULL_FEATS) for rs in (tr_rows, va_rows, h26_rows, s27_pm))
    XE_tr, XE_va, XE_h26, XE_s27 = (
        np.hstack([_mat(rs, PURE_FULL_FEATS), _add_eng_features(rs)])
        for rs in (tr_rows, va_rows, h26_rows, s27_pm)
    )

    sc6 = StandardScaler().fit(X6_tr)
    r6 = RidgeCV(alphas=(10.0, 50.0, 200.0, 800.0, 3000.0, 8000.0)).fit(sc6.transform(X6_tr), y_tr)
    tscv = TimeSeriesSplit(n_splits=5)
    scF = StandardScaler().fit(XF_tr)
    rF = RidgeCV(alphas=(100.0, 400.0, 1200.0, 3000.0, 8000.0, 15000.0, 30000.0), cv=tscv).fit(
        scF.transform(XF_tr), y_tr
    )
    scE = StandardScaler().fit(XE_tr)
    rE = RidgeCV(alphas=(200.0, 800.0, 3000.0, 8000.0, 15000.0, 30000.0), cv=tscv).fit(
        scE.transform(XE_tr), y_tr
    )
    # Huber pure margin on Full features (robust to NBA blowout noise!)
    hubE = HuberRegressor(alpha=500.0, epsilon=1.5, max_iter=500).fit(scE.transform(XE_tr), y_tr)

    # TimeSeriesSplit OOF inside Train
    n_tr = len(tr_rows)
    oof_r6 = np.zeros(n_tr)
    oof_rF = np.zeros(n_tr)
    oof_rE = np.zeros(n_tr)
    oof_hub = np.zeros(n_tr)
    oof_hg = np.zeros(n_tr)
    oof_xg = np.zeros(n_tr)
    oof_hgE = np.zeros(n_tr)
    oof_mask = np.zeros(n_tr, dtype=bool)
    for ti, vi in tscv.split(X6_tr):
        oof_mask[vi] = True
        s6 = StandardScaler().fit(X6_tr[ti])
        m6 = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(s6.transform(X6_tr[ti]), y_tr[ti])
        b_ti = m6.predict(s6.transform(X6_tr[ti]))
        b_vi = m6.predict(s6.transform(X6_tr[vi]))
        oof_r6[vi] = b_vi

        sF = StandardScaler().fit(XF_tr[ti])
        oof_rF[vi] = (
            RidgeCV(alphas=(400.0, 1200.0, 3000.0, 8000.0, 15000.0))
            .fit(sF.transform(XF_tr[ti]), y_tr[ti])
            .predict(sF.transform(XF_tr[vi]))
        )

        sE = StandardScaler().fit(XE_tr[ti])
        oof_rE[vi] = (
            RidgeCV(alphas=(400.0, 1200.0, 3000.0, 8000.0, 15000.0))
            .fit(sE.transform(XE_tr[ti]), y_tr[ti])
            .predict(sE.transform(XE_tr[vi]))
        )
        oof_hub[vi] = (
            HuberRegressor(alpha=500.0, epsilon=1.5, max_iter=500)
            .fit(sE.transform(XE_tr[ti]), y_tr[ti])
            .predict(sE.transform(XE_tr[vi]))
        )

        hg = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.02,
            max_iter=80,
            min_samples_leaf=140,
            l2_regularization=80.0,
            random_state=42,
        ).fit(XF_tr[ti], y_tr[ti] - b_ti)
        xg = XGBRegressor(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.02,
            min_child_weight=120,
            subsample=0.75,
            colsample_bytree=0.70,
            reg_lambda=80.0,
            reg_alpha=15.0,
            random_state=42,
            n_jobs=2,
        ).fit(XF_tr[ti], y_tr[ti] - b_ti)
        hgE = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.02,
            max_iter=100,
            min_samples_leaf=160,
            l2_regularization=100.0,
            random_state=43,
        ).fit(XE_tr[ti], y_tr[ti] - b_ti)
        oof_hg[vi] = b_vi + hg.predict(XF_tr[vi])
        oof_xg[vi] = b_vi + xg.predict(XF_tr[vi])
        oof_hgE[vi] = b_vi + hgE.predict(XE_tr[vi])

    b_tr = r6.predict(sc6.transform(X6_tr))
    hg_full = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=80,
        min_samples_leaf=140,
        l2_regularization=80.0,
        random_state=20261212,
    ).fit(XF_tr, y_tr - b_tr)
    xg_full = XGBRegressor(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.02,
        min_child_weight=120,
        subsample=0.75,
        colsample_bytree=0.70,
        reg_lambda=80.0,
        reg_alpha=15.0,
        random_state=20261212,
        n_jobs=2,
    ).fit(XF_tr, y_tr - b_tr)
    hgE_full = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=100,
        min_samples_leaf=160,
        l2_regularization=100.0,
        random_state=43,
    ).fit(XE_tr, y_tr - b_tr)

    # Optimal OOF simplex stack for pure margin on Train OOF
    S_oof = np.column_stack(
        [
            oof_r6[oof_mask],
            oof_rF[oof_mask],
            oof_rE[oof_mask],
            oof_hub[oof_mask],
            0.5 * (oof_hg[oof_mask] + oof_xg[oof_mask]),
            oof_hgE[oof_mask],
        ]
    )
    y_oof = y_tr[oof_mask]

    def _mse_loss(w: np.ndarray) -> float:
        wn = w / np.sum(w)
        return float(np.mean((S_oof @ wn - y_oof) ** 2))

    res_w = minimize(
        _mse_loss,
        x0=np.ones(S_oof.shape[1]) / S_oof.shape[1],
        bounds=[(0.0, 1.0)] * S_oof.shape[1],
    )
    w_opt = res_w.x / np.sum(res_w.x)

    def _margins(
        rs: list[dict[str, Any]], X6: np.ndarray, XF: np.ndarray, XE: np.ndarray
    ) -> dict[str, np.ndarray]:
        pr6 = r6.predict(sc6.transform(X6))
        prF = rF.predict(scF.transform(XF))
        prE = rE.predict(scE.transform(XE))
        phub = hubE.predict(scE.transform(XE))
        ptree = 0.5 * ((pr6 + hg_full.predict(XF)) + (pr6 + xg_full.predict(XF)))
        ptreeE = pr6 + hgE_full.predict(XE)
        p_blend = 0.40 * pr6 + 0.30 * prF + 0.30 * ptree
        p_stack = np.column_stack([pr6, prF, prE, phub, ptree, ptreeE]) @ w_opt
        return {
            "v10_avail": np.array([float(r["v10_avail_m"]) for r in rs], float),
            "P_ridge_6": pr6,
            "P_ridge_full": prF,
            "P_ridge_eng": prE,
            "P_huber_eng": phub,
            "P_blend": p_blend,
            "P_pure_stack": p_stack,
        }

    m_va = _margins(va_rows, X6_va, XF_va, XE_va)
    m_h26 = _margins(h26_rows, X6_h26, XF_h26, XE_h26)
    m_s27 = _margins(s27_pm, X6_s27, XF_s27, XE_s27)

    # Volatility models (v13 sig_dyn + v14 pure sigma with injury/season/3PT volatility)
    def _sig_feats_v13(rs: list[dict[str, Any]], m_pred: np.ndarray) -> np.ndarray:
        return np.array(
            [
                [
                    abs(float(m_pred[i])),
                    max(0.0, abs(float(m_pred[i])) - 8.0),
                    float(r["pure"]["pace_mean_f"]),
                    float(r["pure"]["u_sum"]),
                    float(r["pure"]["b2b_h"]) + float(r["pure"]["b2b_a"]),
                    float(r["pure"]["repl_sum"]),
                ]
                for i, r in enumerate(rs)
            ],
            float,
        )

    def _sig_feats_v14(rs: list[dict[str, Any]], m_pred: np.ndarray) -> np.ndarray:
        return np.array(
            [
                [
                    abs(float(m_pred[i])),
                    max(0.0, abs(float(m_pred[i])) - 8.0),
                    float(r["pure"]["pace_mean_f"]),
                    float(r["pure"]["fg3_total_rate"]),
                    float(r["pure"]["u_sum"]),
                    float(r["pure"]["b2b_h"]) + float(r["pure"]["b2b_a"]),
                    float(r["pure"]["repl_sum"]),
                    abs(float(r["pure"]["inj_lost_pts_diff"])),
                    float(r["pure"]["sea_w"]),
                    float(r["pure"]["cont_min"]),
                ]
                for i, r in enumerate(rs)
            ],
            float,
        )

    tr_oof_rows = [r for i, r in enumerate(tr_rows) if oof_mask[i]]
    oof_stack_m = S_oof @ w_opt
    base_sd = float(np.std(y_oof - oof_r6[oof_mask], ddof=1))
    sc_s13 = StandardScaler().fit(_sig_feats_v13(tr_oof_rows, oof_r6[oof_mask]))
    mod_s13 = RidgeCV(alphas=(50.0, 200.0, 800.0, 2000.0)).fit(
        sc_s13.transform(_sig_feats_v13(tr_oof_rows, oof_r6[oof_mask])),
        np.log(np.maximum(1.0, np.abs(y_oof - oof_r6[oof_mask]))),
    )
    scale_13 = base_sd / float(
        np.mean(np.exp(mod_s13.predict(sc_s13.transform(_sig_feats_v13(tr_oof_rows, oof_r6[oof_mask])))))
    )

    stack_sd = float(np.std(y_oof - oof_stack_m, ddof=1))
    sc_s14 = StandardScaler().fit(_sig_feats_v14(tr_oof_rows, oof_stack_m))
    mod_s14 = RidgeCV(alphas=(100.0, 500.0, 1500.0, 4000.0)).fit(
        sc_s14.transform(_sig_feats_v14(tr_oof_rows, oof_stack_m)),
        np.log(np.maximum(1.0, np.abs(y_oof - oof_stack_m))),
    )
    scale_14 = stack_sd / float(
        np.mean(np.exp(mod_s14.predict(sc_s14.transform(_sig_feats_v14(tr_oof_rows, oof_stack_m)))))
    )

    def _sig13(rs: list[dict[str, Any]], m_pred: np.ndarray) -> np.ndarray:
        return np.clip(
            scale_13 * np.exp(mod_s13.predict(sc_s13.transform(_sig_feats_v13(rs, m_pred)))), 11.5, 17.5
        )

    def _sig14(rs: list[dict[str, Any]], m_pred: np.ndarray, mult: float = 1.0) -> np.ndarray:
        return np.clip(
            mult * scale_14 * np.exp(mod_s14.predict(sc_s14.transform(_sig_feats_v14(rs, m_pred)))),
            11.0,
            18.0,
        )

    # Score production nba-spread-v13 champion on S27 paired set
    from model_prediction.models.nba_spread_v13 import load_spread_v13_artifacts, score_spread_v13_home

    _, eng_art = load_spread_v13_artifacts(REPO)
    v13_s27 = np.array(
        [
            score_spread_v13_home(
                eng_art,
                r["pure"],
                float(r["spread_mkt"]["threshold_home_margin"]),
                is_playoff=bool(r.get("is_playoff")),
            )["p_home"]
            for r in s27_pm
        ],
        float,
    )

    # Evaluate pure spread probabilities on Val (synthetic balanced pseudo-lines L in {-9.5,-5.5,-2.5,+2.5,+5.5,+9.5} + actual close if available) AND S27 real PM lines!
    # Wait: for Val & H26 without ESPN lines stored in dataset_cache, we can score ZERO-MARKET accuracy cleanly using:
    # (1) Pure Margin MAE & RMSE & Bias on ALL Val (n=762) and Holdout26 (n=466) and S27 (n=308)
    # (2) Multi-threshold Pure Distribution Proper Scoring on Val/H26: average LogLoss/Brier across L in {-8.5, -5.5, -2.5, +0.0, +2.5, +5.5, +8.5} (weighted like typical NBA spreads!)
    # That cleanly optimizes pure sigma/tail calibration strictly on Val WITHOUT any market anchor!
    eval_thresholds = (-9.5, -6.5, -3.5, 0.0, 3.5, 6.5, 9.5)

    def _dist_ll_brier(
        y_m: np.ndarray, mu: np.ndarray, sig: np.ndarray, df: float | None
    ) -> tuple[float, float]:
        lls, brs = [], []
        for L in eval_thresholds:
            keep = np.abs(y_m - L) > 1e-6
            yk = (y_m[keep] > L).astype(float)
            z = (mu[keep] - L) / sig[keep]
            if df is None:
                p = _norm_cdf_vec(z)
            else:
                scale_adj = math.sqrt((df - 2.0) / df)
                p = student_t.cdf(z / scale_adj, df=df)
            pc = np.clip(p, 1e-6, 1.0 - 1e-6)
            brs.append(float(np.mean((pc - yk) ** 2)))
            lls.append(float(-np.mean(yk * np.log(pc) + (1.0 - yk) * np.log(1.0 - pc))))
        return float(np.mean(lls)), float(np.mean(brs))

    # Select (df, mult) ONLY on Val multi-threshold LogLoss (zero peek at H26 or S27!)
    sig14_va = _sig14(va_rows, m_va["P_pure_stack"], 1.0)
    best_tail = (None, 1.0, 999.0)
    for df in (None, 20.0, 12.0, 9.0, 7.0):
        for mult in (0.94, 0.98, 1.00, 1.03, 1.06):
            ll, _br = _dist_ll_brier(y_va, m_va["P_pure_stack"], sig14_va * mult, df)
            if ll < best_tail[2]:
                best_tail = (df, mult, ll)
    best_df, best_mult, _ = best_tail

    def _p_pure(
        rs: list[dict[str, Any]],
        md: dict[str, np.ndarray],
        L: np.ndarray,
        key: str,
        sig_fn,
        df: float | None = None,
        mult: float = 1.0,
    ) -> np.ndarray:
        mu = md[key]
        sig = sig_fn(rs, mu) * mult if sig_fn is _sig13 else _sig14(rs, mu, mult)
        z = (mu - L) / sig
        if df is None:
            return _norm_cdf_vec(z)
        scale_adj = math.sqrt((df - 2.0) / df)
        return np.asarray(student_t.cdf(z / scale_adj, df=df), dtype=float)

    s27_L = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in s27_pm], float)
    s27_y = np.array([1.0 if float(r["margin"]) > s27_L[i] else 0.0 for i, r in enumerate(s27_pm)], float)
    s27_anch = np.array([float(r["spread_mkt"]["anchor_margin"]) for r in s27_pm], float)

    s27_probs = {
        "nba-anchor-v12-spread (USES ANCHOR)": _norm_cdf_vec((s27_anch - s27_L) / 13.792),
        "nba-spread-v13 (Champ, uses L in ATS)": v13_s27,
        "v10_avail (Pure Margin Base)": _norm_cdf_vec((m_s27["v10_avail"] - s27_L) / 13.542),
        "P_ridge_6_dyn (100% Pure, No L)": _p_pure(s27_pm, m_s27, s27_L, "P_ridge_6", _sig13, None, 1.0),
        "P_ridge_full_dyn (100% Pure, No L)": _p_pure(
            s27_pm, m_s27, s27_L, "P_ridge_full", _sig13, None, 1.0
        ),
        "P_blend_dyn (100% Pure, No L)": _p_pure(s27_pm, m_s27, s27_L, "P_blend", _sig13, None, 1.0),
        "P_pure_stack_norm (100% Pure v14 cand)": _p_pure(
            s27_pm, m_s27, s27_L, "P_pure_stack", _sig14, None, best_mult
        ),
        f"P_pure_stack_t{best_df or 'Norm'} (Val-opt Pure v14)": _p_pure(
            s27_pm, m_s27, s27_L, "P_pure_stack", _sig14, best_df, best_mult
        ),
    }

    margin_tbl = {
        k: {
            "Val": _eval_margin(y_va, m_va[k]),
            "Holdout26": _eval_margin(y_h26, m_h26[k]),
            "S27": _eval_margin(y_s27, m_s27[k]),
        }
        for k in m_va
    }

    windows = [
        ("Full S27 (n=308)", lambda r: True),
        ("Pre-12/06", lambda r: r["date"] < FRESH_START),
        ("Last 30d (11/13..12/12)", lambda r: r["date"] >= "2026-11-13"),
        ("Last 15d (11/28..12/12)", lambda r: r["date"] >= L15_START),
        ("Fresh 7d (12/06..12/12)", lambda r: r["date"] >= FRESH_START),
    ]

    s27_eval = {}
    for mname, ph in s27_probs.items():
        wres = {}
        for wname, pred in windows:
            idx = [i for i, r in enumerate(s27_pm) if pred(r)]
            sub_r = [s27_pm[i] for i in idx]
            sub_p = ph[idx]
            sub_y = s27_y[idx]
            pr = _eval_prob(sub_y, sub_p)
            pm = _eval_spread_pm(sub_r, sub_p)
            wres[wname] = {"prob": pr, "pm": pm}
        s27_eval[mname] = wres

    return {
        "w_opt_names": ["r6", "rF", "rE", "huberE", "trees_v13", "hgE"],
        "w_opt": [round(float(x), 4) for x in w_opt],
        "val_opt_tail": {"df": best_df, "mult": best_mult},
        "margin_table": margin_tbl,
        "s27_eval": s27_eval,
    }


def run_ml_benchmark() -> dict[str, Any]:
    cache = pickle.loads(ML_CACHE.read_bytes())
    rows: list[dict[str, Any]] = cache["rows"]
    tr_rows = [r for r in rows if INJ_ERA_START <= r["date"] < VAL_START]
    va_rows = [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26_rows = [r for r in rows if HOLDOUT_START <= r["date"] < S27_START]
    s27_pm = [
        r
        for r in rows
        if r["date"] >= S27_START and (r.get("market") or {}).get("live", {}).get("ha") is not None
    ]

    yb_tr = np.array([r["y"] for r in tr_rows], int)
    yb_va = np.array([r["y"] for r in va_rows], float)
    yb_h26 = np.array([r["y"] for r in h26_rows], float)
    yb_s27 = np.array([r["y"] for r in s27_pm], float)

    # 1. Exact nba-ml-v13 (6 pure features L2 C=0.02)
    X6_tr, X6_va, X6_h26, X6_s27 = (_mat(rs, PURE_CORE_6) for rs in (tr_rows, va_rows, h26_rows, s27_pm))
    sc6 = StandardScaler().fit(X6_tr)
    lr_v13 = LogisticRegression(C=0.02, max_iter=1000).fit(sc6.transform(X6_tr), yb_tr)

    # 2. Pure Full + Engineered L2 Logistic (tune C on Train 5-fold TimeSeriesSplit!)
    XE_tr, XE_va, XE_h26, XE_s27 = (
        np.hstack([_mat(rs, PURE_FULL_FEATS), _add_eng_features(rs)])
        for rs in (tr_rows, va_rows, h26_rows, s27_pm)
    )
    tscv = TimeSeriesSplit(n_splits=5)
    oof_lr6 = np.full(len(tr_rows), 0.5)
    oof_lrF = {c: np.full(len(tr_rows), 0.5) for c in (0.005, 0.01, 0.02, 0.05)}
    oof_xgb = np.full(len(tr_rows), 0.5)
    oof_marg_z = np.zeros(len(tr_rows))
    mask = np.zeros(len(tr_rows), dtype=bool)
    ym_tr = np.array([float(r["margin"]) for r in tr_rows], float)

    for ti, vi in tscv.split(XE_tr):
        mask[vi] = True
        s6 = StandardScaler().fit(X6_tr[ti])
        oof_lr6[vi] = (
            LogisticRegression(C=0.02, max_iter=1000)
            .fit(s6.transform(X6_tr[ti]), yb_tr[ti])
            .predict_proba(s6.transform(X6_tr[vi]))[:, 1]
        )
        sE = StandardScaler().fit(XE_tr[ti])
        for c, oof_arr in oof_lrF.items():
            oof_arr[vi] = (
                LogisticRegression(C=c, max_iter=1000)
                .fit(sE.transform(XE_tr[ti]), yb_tr[ti])
                .predict_proba(sE.transform(XE_tr[vi]))[:, 1]
            )
        xm = XGBClassifier(
            n_estimators=120,
            max_depth=2,
            learning_rate=0.03,
            min_child_weight=120,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_lambda=60.0,
            reg_alpha=10.0,
            eval_metric="logloss",
            random_state=42,
            n_jobs=2,
        ).fit(XE_tr[ti], yb_tr[ti])
        oof_xgb[vi] = xm.predict_proba(XE_tr[vi])[:, 1]
        rm = RidgeCV(alphas=(400.0, 1500.0, 5000.0, 15000.0)).fit(
            sE.transform(XE_tr[ti]), np.clip(ym_tr[ti], -22.0, 22.0)
        )
        oof_marg_z[vi] = rm.predict(sE.transform(XE_tr[vi])) / 13.5

    best_c = min(oof_lrF, key=lambda c: _eval_prob(yb_tr[mask].astype(float), oof_lrF[c][mask])["ll"])
    scE = StandardScaler().fit(XE_tr)
    lr_full = LogisticRegression(C=best_c, max_iter=1000).fit(scE.transform(XE_tr), yb_tr)
    xgb_full = XGBClassifier(
        n_estimators=120,
        max_depth=2,
        learning_rate=0.03,
        min_child_weight=120,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_lambda=60.0,
        reg_alpha=10.0,
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
    ).fit(XE_tr, yb_tr)
    rm_full = RidgeCV(alphas=(400.0, 1500.0, 5000.0, 15000.0)).fit(
        scE.transform(XE_tr), np.clip(ym_tr, -22.0, 22.0)
    )

    # OOF Logit-Space Ensemble (L2 regularized meta-blend across pure LR6 + PureFullLR + PureMarginCDF + PureXGB)
    S_ml_oof = np.column_stack(
        [
            logit(np.clip(oof_lr6[mask], 1e-4, 1 - 1e-4)),
            logit(np.clip(oof_lrF[best_c][mask], 1e-4, 1 - 1e-4)),
            logit(np.clip(_norm_cdf_vec(oof_marg_z[mask]), 1e-4, 1 - 1e-4)),
            logit(np.clip(oof_xgb[mask], 1e-4, 1 - 1e-4)),
        ]
    )

    def _ml_ll(w: np.ndarray) -> float:
        wn = w / np.sum(w)
        p = expit(S_ml_oof @ wn)
        return _eval_prob(yb_tr[mask].astype(float), p)["ll"]

    res_ml = minimize(_ml_ll, x0=np.ones(4) / 4.0, bounds=[(0.0, 1.0)] * 4)
    w_ml = res_ml.x / np.sum(res_ml.x)

    def _preds_ml(rs: list[dict[str, Any]], X6: np.ndarray, XE: np.ndarray) -> dict[str, np.ndarray]:
        p_v13 = lr_v13.predict_proba(sc6.transform(X6))[:, 1]
        p_full = lr_full.predict_proba(scE.transform(XE))[:, 1]
        p_m = _norm_cdf_vec(rm_full.predict(scE.transform(XE)) / 13.5)
        p_xgb = xgb_full.predict_proba(XE)[:, 1]
        p_stack = expit(
            np.column_stack(
                [
                    logit(np.clip(p_v13, 1e-4, 1 - 1e-4)),
                    logit(np.clip(p_full, 1e-4, 1 - 1e-4)),
                    logit(np.clip(p_m, 1e-4, 1 - 1e-4)),
                    logit(np.clip(p_xgb, 1e-4, 1 - 1e-4)),
                ]
            )
            @ w_ml
        )
        return {
            "nba-ml-v13 (Prod, 100% Pure 6f)": p_v13,
            f"Pure_FullEng_LR_C{best_c}": p_full,
            "Pure_Margin_Probit_Full": p_m,
            "Pure_XGB_Full": p_xgb,
            "Pure_ML_v14_Stack": p_stack,
        }

    p_va = _preds_ml(va_rows, X6_va, XE_va)
    p_h26 = _preds_ml(h26_rows, X6_h26, XE_h26)
    p_s27 = _preds_ml(s27_pm, X6_s27, XE_s27)

    # Include v5 & v11 on paired S27 subset where available
    p_s27["v5 (Old Champ)"] = np.array([float(r["baselines"]["v5"]) for r in s27_pm], float)
    p_s27["v11 (Anchor Challenger)"] = np.array([float(r["baselines"]["v11"]) for r in s27_pm], float)
    if all(r["market"]["live"].get("pm_mid") is not None for r in s27_pm):
        p_s27["PM Mid (Market)"] = np.array([float(r["market"]["live"]["pm_mid"]) for r in s27_pm], float)

    splits_prob = {
        k: {
            "Val": _eval_prob(yb_va, p_va[k]) if k in p_va else None,
            "Holdout26": _eval_prob(yb_h26, p_h26[k]) if k in p_h26 else None,
            "S27_PM": _eval_prob(yb_s27, p_s27[k]),
        }
        for k in p_s27
    }

    windows = [
        (f"Full S27 (n={len(s27_pm)})", lambda r: True),
        ("Last 15d (11/28..12/12)", lambda r: r["date"] >= L15_START),
        ("Fresh 7d (12/06..12/12)", lambda r: r["date"] >= FRESH_START),
    ]
    s27_exec = {}
    for mname, ph in p_s27.items():
        wres = {}
        for wname, pred in windows:
            idx = [i for i, r in enumerate(s27_pm) if pred(r)]
            wres[wname] = {
                "prob": _eval_prob(yb_s27[idx], ph[idx]),
                "pm": _eval_ml_pm([s27_pm[i] for i in idx], ph[idx]),
            }
        s27_exec[mname] = wres

    return {
        "best_c_full": best_c,
        "w_ml_stack": [round(float(x), 4) for x in w_ml],
        "splits_prob": splits_prob,
        "s27_exec": s27_exec,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sp = run_spread_benchmark()
    ml = run_ml_benchmark()
    res = {"spread": sp, "ml": ml}
    (OUT_DIR / "benchmark_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print("=== SPREAD MARGIN ACCURACY (0% Market) ===")
    for k, d in sp["margin_table"].items():
        print(
            f"{k:15s} | Val MAE={d['Val']['mae']:.3f} RMSE={d['Val']['rmse']:.3f} | "
            f"H26 MAE={d['Holdout26']['mae']:.3f} RMSE={d['Holdout26']['rmse']:.3f} | "
            f"S27 MAE={d['S27']['mae']:.3f} RMSE={d['S27']['rmse']:.3f}"
        )
    print("Spread OOF stack weights:", dict(zip(sp["w_opt_names"], sp["w_opt"], strict=True)))
    print("Val-opt tail:", sp["val_opt_tail"])

    print("\n=== SPREAD S27 (n=308) ALL vs FRESH 7d ===")
    for k, wr in sp["s27_eval"].items():
        full = wr["Full S27 (n=308)"]
        f7 = wr["Fresh 7d (12/06..12/12)"]
        print(
            f"{k:42s} | Full ATS={full['prob']['acc'] * 100:5.2f}% LL={full['prob']['ll']:.4f} "
            f"MajNet={full['pm']['maj_all']['net']:+6.2f}U ({full['pm']['maj_all']['roi'] * 100:+5.2f}%) "
            f"G0Net={full['pm']['raw_ge_0']['net']:+6.2f}U ({full['pm']['raw_ge_0']['bets']}b) | "
            f"7d G0={f7['pm']['raw_ge_0']['net']:+5.2f}U ({f7['pm']['raw_ge_0']['w']}-{f7['pm']['raw_ge_0']['l']})"
        )

    print("\n=== MONEYLINE OOS PROBS & S27 PM EXECUTION ===")
    print("ML stack C_full:", ml["best_c_full"], "weights:", ml["w_ml_stack"])
    for k, sp_d in ml["splits_prob"].items():
        va_s = f"Val {sp_d['Val']['acc'] * 100:.2f}%/LL={sp_d['Val']['ll']:.4f}" if sp_d["Val"] else "Val N/A"
        h_s = (
            f"H26 {sp_d['Holdout26']['acc'] * 100:.2f}%/LL={sp_d['Holdout26']['ll']:.4f}"
            if sp_d["Holdout26"]
            else "H26 N/A"
        )
        s_s = f"S27 {sp_d['S27_PM']['acc'] * 100:.2f}%/LL={sp_d['S27_PM']['ll']:.4f}"
        print(f"{k:32s} | {va_s:22s} | {h_s:22s} | {s_s}")
    for k, wr in ml["s27_exec"].items():
        full = wr[next(iter(wr))]
        f7 = wr["Fresh 7d (12/06..12/12)"]
        print(
            f"{k:32s} | MajNet={full['pm']['maj_all']['net']:+6.2f}U ({full['pm']['maj_all']['roi'] * 100:+5.2f}%) "
            f"G15={full['pm']['raw_ge_15']['net']:+6.2f}U ({full['pm']['raw_ge_15']['w']}-{full['pm']['raw_ge_15']['l']}) | "
            f"7d G15={f7['pm']['raw_ge_15']['net']:+5.2f}U ({f7['pm']['raw_ge_15']['w']}-{f7['pm']['raw_ge_15']['l']})"
        )


if __name__ == "__main__":
    main()
