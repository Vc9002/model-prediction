"""NBA Moneyline v13 Winner-Accuracy Ensemble & Zero-Cherry-Pick Evaluation Study.

Trains four genuinely distinct pure-basketball model families strictly inside Train (< 2025-11-03)
using 5-fold TimeSeriesSplit OOF predictions across 2018-2025 history (~9,000+ games):
  - M1_player_c9_v13  : Multi-HL Player+C9 + Pace Scaling + Skill Injury Deltas -> Probit CDF
  - M2_travel_ridge   : Full Orthogonal Margin + Travel/JetLag + VenueSplit + Continuity-Gated
                        Team Efficiency + Triple Warm Elo -> Clipped Ridge Margin Probit CDF
  - M3_xgb_margin_cdf : Regularized XGBoost Margin Regressor -> Probit CDF
  - M4_nonlinear_cls  : Regularized GBDT (HGBR+XGB) + L2-MLP Classifier Ensemble (50%-boundary)
  - v13_pure          : Train-OOF convex ensemble combining M1 + M2 + M3 + M4

Evaluates strictly with ZERO cherry-picking:
  - 100% slate Winner-Correct %, Brier, Log Loss, ECE, Calibration Slope across Val, Holdout26, S27
  - Paired 95% date-block bootstrap CIs vs `v5` and `v11`
  - Unconditional All-Games Polymarket 1U execution (268/268 bets: Model Fav & Best-EV Side)
  - Identical-threshold execution (`net >= 0%` & `net >= 2%`) side-by-side across all models & windows
  - Week-by-week and Month-by-month trajectories (percentages & cents only)

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/ml_v13/run_study.py
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from tb_settled_replay import fee, pnl

from model_prediction.production_registry import compute_artifact_hash

OUT_DIR = REPO / "outputs" / "nba" / "ml_v13"
CACHE_PATH = OUT_DIR / "dataset_cache.pkl"
REPORT_PATH = OUT_DIR / "REPORT.md"
SUMMARY_PATH = OUT_DIR / "summary.json"
ARTIFACT_PATH = REPO / "config" / "models" / "research" / "nba-ml-v13-pure.json"

INJ_ERA_START = "2021-10-19"
VAL_START = "2025-11-03"
HOLDOUT_START = "2026-02-23"
S27_START = "2026-10-20"
NORM = NormalDist()
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261206

PLAYER_V13_COLS = (
    "m_v10",
    "m_c9",
    "m_c10",
    "m_90",
    "m_exavail",
    "m_c9_pace",
    "inj_delta_m",
    "c9_shift_m",
    "inj_lost_pts_diff",
    "inj_lost_ast_diff",
    "inj_lost_def_diff",
)

CORE_V13_COLS = PLAYER_V13_COLS + (
    # Triple Warm MOV-Elo & Season-Early Boost
    "warm_elo_slow_logit",
    "warm_elo_mid_logit",
    "warm_elo_fast_logit",
    "warm_elo_fast_minus_slow",
    "elo_early_boost",
    # Season-Gated & Long Opponent-Adjusted Efficiency + Four-Factors + Luck Regression
    "adj_margin_f_gated",
    "adj_margin_sea_gated",
    "adj_margin_s",
    "raw_margin_f",
    "efg_match_diff",
    "tov_match_diff",
    "oreb_match_diff",
    "ft_match_diff",
    "fg3_match_diff",
    "fg3_hot_hand_diff",
    "ts_hot_hand_diff",
    "pythag_minus_elo_diff",
    "venue_split_margin",
    "venue_split_gated",
    # Margin Trends & Schedule/Travel/Jet-Lag/Altitude
    "tm_hl5_gated",
    "tm_hl12_diff",
    "tm_hl30_diff",
    "tm_trend_gap",
    "rest_diff",
    "b2b_diff",
    "both_b2b",
    "rested_vs_b2b",
    "b2b_away_road",
    "g7_diff",
    "road_streak_diff",
    "alt_away_tired",
    "travel_miles_1g_diff",
    "travel_miles_3g_diff",
    "tz_east_diff",
    "jet_lag_diff",
    "homestand_h",
    "cont_min",
    "sea_w",
    "is_playoff",
)

HETERO_COLS = ("pace_mean_f", "u_sum", "both_b2b", "sea_w")


def _norm_cdf_vec(x: np.ndarray) -> np.ndarray:
    return np.array([NORM.cdf(float(v)) for v in x], dtype=float)


def _matrix(rows: list[dict[str, Any]], cols: tuple[str, ...]) -> np.ndarray:
    arr = np.array([[float(r["pure"].get(c, 0.0) or 0.0) for c in cols] for r in rows], dtype=float)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _eval_probs(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    p_c = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    y_a = np.asarray(y, dtype=float)
    n = len(y_a)
    if n == 0:
        return {"n": 0, "wc": 0.0, "brier": 0.0, "ll": 0.0, "ece": 0.0, "slope": 0.0}
    wc = float(np.mean((p_c >= 0.5) == (y_a >= 0.5)))
    brier = float(np.mean((p_c - y_a) ** 2))
    ll = float(-np.mean(y_a * np.log(p_c) + (1.0 - y_a) * np.log(1.0 - p_c)))
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        mask = (p_c >= lo) & (p_c <= hi if i == 9 else p_c < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_a[mask])) - float(np.mean(p_c[mask])))
    slope = 1.0
    if len(np.unique(y_a)) == 2 and np.std(p_c) > 1e-6:
        lr = LogisticRegression(C=1e6, max_iter=500).fit(logit(p_c).reshape(-1, 1), y_a.astype(int))
        slope = float(lr.coef_[0, 0])
    return {"n": int(n), "wc": wc, "brier": brier, "ll": ll, "ece": float(ece), "slope": slope}


def _paired_date_bootstrap(
    dates: list[str],
    y: np.ndarray,
    p_cand: np.ndarray,
    p_ref: np.ndarray,
) -> dict[str, tuple[float, float, float]]:
    pc = np.clip(p_cand, 1e-6, 1.0 - 1e-6)
    pr = np.clip(p_ref, 1e-6, 1.0 - 1e-6)
    br_d = (pc - y) ** 2 - (pr - y) ** 2
    ll_d = -(y * np.log(pc) + (1 - y) * np.log(1 - pc)) + (y * np.log(pr) + (1 - y) * np.log(1 - pr))
    wc_d = ((pc >= 0.5) == (y >= 0.5)).astype(float) - ((pr >= 0.5) == (y >= 0.5)).astype(float)

    by_d: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        by_d[d].append(i)
    blocks = [np.array(idxs, dtype=int) for idxs in by_d.values()]
    b_br = np.array([np.sum(br_d[b]) for b in blocks])
    b_ll = np.array([np.sum(ll_d[b]) for b in blocks])
    b_wc = np.array([np.sum(wc_d[b]) for b in blocks])
    b_n = np.array([len(b) for b in blocks], dtype=float)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    m = len(blocks)
    draws_idx = rng.integers(0, m, size=(BOOTSTRAP_DRAWS, m))
    tot_n = np.sum(b_n[draws_idx], axis=1)
    s_br = np.sum(b_br[draws_idx], axis=1) / tot_n
    s_ll = np.sum(b_ll[draws_idx], axis=1) / tot_n
    s_wc = np.sum(b_wc[draws_idx], axis=1) / tot_n
    return {
        "wc_diff": (float(np.mean(wc_d)), float(np.quantile(s_wc, 0.025)), float(np.quantile(s_wc, 0.975))),
        "brier_diff": (
            float(np.mean(br_d)),
            float(np.quantile(s_br, 0.025)),
            float(np.quantile(s_br, 0.975)),
        ),
        "ll_diff": (float(np.mean(ll_d)), float(np.quantile(s_ll, 0.025)), float(np.quantile(s_ll, 0.975))),
    }


def _fit_xgb_reg(X: np.ndarray, y: np.ndarray) -> XGBRegressor:
    return XGBRegressor(
        max_depth=3,
        min_child_weight=65,
        reg_lambda=45.0,
        reg_alpha=8.0,
        subsample=0.75,
        colsample_bytree=0.60,
        learning_rate=0.03,
        n_estimators=190,
        objective="reg:squarederror",
        n_jobs=1,
        random_state=2026,
    ).fit(X, y)


def _fit_hgbr_reg(X: np.ndarray, y: np.ndarray) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_depth=3,
        max_leaf_nodes=12,
        min_samples_leaf=90,
        l2_regularization=40.0,
        learning_rate=0.035,
        max_iter=170,
        random_state=2026,
    ).fit(X, y)


def _fit_nonlinear_cls(X: np.ndarray, y: np.ndarray) -> tuple[Any, Any, Any]:
    xgbc = XGBClassifier(
        max_depth=3,
        min_child_weight=70,
        reg_lambda=50.0,
        reg_alpha=8.0,
        subsample=0.75,
        colsample_bytree=0.60,
        learning_rate=0.025,
        n_estimators=190,
        eval_metric="logloss",
        n_jobs=1,
        random_state=2026,
    ).fit(X, y)
    hgbc = HistGradientBoostingClassifier(
        max_depth=3,
        max_leaf_nodes=10,
        min_samples_leaf=100,
        l2_regularization=45.0,
        learning_rate=0.03,
        max_iter=160,
        random_state=2026,
    ).fit(X, y)
    mlpc = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        alpha=8.0,
        early_stopping=True,
        validation_fraction=0.15,
        max_iter=250,
        random_state=2026,
    ).fit(X, y)
    return xgbc, hgbc, mlpc


def _train_oof_ensemble(tr_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit M1..M4 strictly inside Train (< 2025-11-03) across 2018-2025 (~9,000 games)."""
    X_pl = _matrix(tr_rows, PLAYER_V13_COLS)
    X_core = _matrix(tr_rows, CORE_V13_COLS)
    X_het = _matrix(tr_rows, HETERO_COLS)
    y_bin = np.array([r["y"] for r in tr_rows], dtype=int)
    y_marg = np.array([r["margin"] for r in tr_rows], dtype=float)
    y_clip = np.clip(y_marg, -32.0, 32.0)

    n = len(tr_rows)
    tscv = TimeSeriesSplit(n_splits=5)
    oof_mask = np.zeros(n, dtype=bool)
    oof_m1 = np.zeros(n, dtype=float)
    oof_m2 = np.zeros(n, dtype=float)
    oof_m3_xgb = np.zeros(n, dtype=float)
    oof_m3_hgb = np.zeros(n, dtype=float)
    oof_p4_xgb = np.full(n, 0.5, dtype=float)
    oof_p4_hgb = np.full(n, 0.5, dtype=float)
    oof_p4_mlp = np.full(n, 0.5, dtype=float)

    for ti, vi in tscv.split(X_core):
        oof_mask[vi] = True
        sc_p = StandardScaler().fit(X_pl[ti])
        mod_p = RidgeCV(alphas=(30.0, 100.0, 300.0, 800.0, 2000.0)).fit(sc_p.transform(X_pl[ti]), y_clip[ti])
        oof_m1[vi] = mod_p.predict(sc_p.transform(X_pl[vi]))

        sc_c = StandardScaler().fit(X_core[ti])
        Xt_tr, Xt_va = sc_c.transform(X_core[ti]), sc_c.transform(X_core[vi])
        mod_c = RidgeCV(alphas=(50.0, 150.0, 400.0, 1200.0, 3000.0)).fit(Xt_tr, y_clip[ti])
        oof_m2[vi] = mod_c.predict(Xt_va)

        mx = _fit_xgb_reg(Xt_tr, y_clip[ti])
        mh = _fit_hgbr_reg(Xt_tr, y_clip[ti])
        oof_m3_xgb[vi] = mx.predict(Xt_va)
        oof_m3_hgb[vi] = mh.predict(Xt_va)

        cx, ch, cm = _fit_nonlinear_cls(Xt_tr, y_bin[ti])
        oof_p4_xgb[vi] = cx.predict_proba(Xt_va)[:, 1]
        oof_p4_hgb[vi] = ch.predict_proba(Xt_va)[:, 1]
        oof_p4_mlp[vi] = cm.predict_proba(Xt_va)[:, 1]

    # Focus OOF stacking on modern injury-covered window (>= 2021-10) so weights reflect live injury availability!
    inj_mask = oof_mask & np.array([r["date"] >= INJ_ERA_START for r in tr_rows], dtype=bool)
    yb_o = y_bin[inj_mask]

    def _fit_sig(m_arr: np.ndarray) -> float:
        res = minimize_scalar(
            lambda s: _eval_probs(yb_o, _norm_cdf_vec(m_arr[inj_mask] / s))["ll"],
            bounds=(9.0, 18.0),
            method="bounded",
        )
        return float(res.x)

    sig1 = _fit_sig(oof_m1)
    sig2 = _fit_sig(oof_m2)
    oof_m3 = 0.55 * oof_m3_xgb + 0.45 * oof_m3_hgb
    sig3 = _fit_sig(oof_m3)

    # Low-DOF heteroskedastic sigma on M2 (Ridge core) + M1 blend
    oof_m12 = 0.40 * oof_m1 + 0.60 * oof_m2
    sig12 = _fit_sig(oof_m12)
    H_tr = np.column_stack([X_het, np.abs(oof_m12)])
    sc_h = StandardScaler().fit(H_tr[inj_mask])
    Zh_o = sc_h.transform(H_tr[inj_mask])
    mu_o = oof_m12[inj_mask]

    def _het_obj(th: np.ndarray) -> float:
        ls = np.clip(th[0] + Zh_o @ th[1:], math.log(9.5), math.log(18.0))
        p = np.clip(_norm_cdf_vec(mu_o / np.exp(ls)), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(yb_o * np.log(p) + (1.0 - yb_o) * np.log(1.0 - p)) + 0.01 * np.sum(th[1:] ** 2))

    th0 = np.zeros(1 + Zh_o.shape[1], dtype=float)
    th0[0] = math.log(sig12)
    th_het = minimize(_het_obj, th0, method="BFGS").x
    sig_het_o = np.exp(np.clip(th_het[0] + Zh_o @ th_het[1:], math.log(9.5), math.log(18.0)))

    p1_o = _norm_cdf_vec(oof_m1[inj_mask] / sig1)
    p2_o = _norm_cdf_vec(oof_m2[inj_mask] / sig2)
    p12_het_o = _norm_cdf_vec(mu_o / sig_het_o)
    p3_o = _norm_cdf_vec(oof_m3[inj_mask] / sig3)
    p4_cls_o = 0.40 * oof_p4_xgb[inj_mask] + 0.30 * oof_p4_hgb[inj_mask] + 0.30 * oof_p4_mlp[inj_mask]

    # Fit optimal simplex blend weights strictly inside Train OOF minimizing LogLoss + 0.15 * Brier
    P_stack = np.column_stack([p1_o, p12_het_o, p3_o, p4_cls_o])

    def _blend_obj(raw_w: np.ndarray) -> float:
        ew = np.exp(raw_w - np.max(raw_w))
        w = ew / np.sum(ew)
        pb = np.clip(P_stack @ w, 1e-6, 1.0 - 1e-6)
        ev = _eval_probs(yb_o, pb)
        return float(ev["ll"] + 0.15 * ev["brier"] + 0.002 * np.sum(w**2))

    opt_b = minimize(_blend_obj, np.zeros(P_stack.shape[1]), method="BFGS")
    ew = np.exp(opt_b.x - np.max(opt_b.x))
    blend_w = ew / np.sum(ew)
    p_v13_o = P_stack @ blend_w

    # Final refit on 100% of Train (< 2025-11-03)
    # Player injury sensitivity (`M1`) fits best cleanly on injury era (>= 2021-10) AND core on all >= 2018!
    inj_full_idx = np.array([r["date"] >= INJ_ERA_START for r in tr_rows], dtype=bool)
    sc_pl_full = StandardScaler().fit(X_pl[inj_full_idx])
    mod_pl = RidgeCV(alphas=(30.0, 100.0, 300.0, 800.0, 2000.0)).fit(
        sc_pl_full.transform(X_pl[inj_full_idx]), y_clip[inj_full_idx]
    )

    sc_c_full = StandardScaler().fit(X_core)
    Xc_std = sc_c_full.transform(X_core)
    mod_core = RidgeCV(alphas=(50.0, 150.0, 400.0, 1200.0, 3000.0)).fit(Xc_std, y_clip)
    mod_xgb_r = _fit_xgb_reg(Xc_std, y_clip)
    mod_hgb_r = _fit_hgbr_reg(Xc_std, y_clip)
    mod_xgb_c, mod_hgb_c, mod_mlp_c = _fit_nonlinear_cls(Xc_std, y_bin)

    elo_tr = np.array([[float(r["pure"]["warm_elo_mid_logit"])] for r in tr_rows], dtype=float)
    mod_warm_elo = LogisticRegression(C=1.0, max_iter=500).fit(elo_tr, y_bin)

    print("=== Train OOF Diagnostics (Injury-Era OOF inside Train < 2025-11-03) ===", flush=True)
    print(f"  Sigmas: M1={sig1:.3f}, M2={sig2:.3f}, M3_tree={sig3:.3f}, M12={sig12:.3f}")
    print(
        f"  Stack weights [M1_player_c9, M12_het_ridge, M3_tree_cdf, M4_nonlinear_cls]: {[round(float(x), 3) for x in blend_w]}"
    )
    for lbl, pp in [
        ("warm_elo_mid", mod_warm_elo.predict_proba(elo_tr[inj_mask])[:, 1]),
        ("M1_player_c9", p1_o),
        ("M2_travel_ridge", p2_o),
        ("M12_het_ridge", p12_het_o),
        ("M3_tree_cdf", p3_o),
        ("M4_nonlinear_cls", p4_cls_o),
        ("v13_pure", p_v13_o),
    ]:
        ev = _eval_probs(yb_o, pp)
        print(
            f"  OOF {lbl:18s}: WC={ev['wc'] * 100:.2f}% Brier={ev['brier']:.4f} LL={ev['ll']:.4f} Slope={ev['slope']:.3f}"
        )

    return {
        "sig1": sig1,
        "sig2": sig2,
        "sig3": sig3,
        "th_het": th_het,
        "sc_h": sc_h,
        "blend_w": blend_w,
        "sc_pl": sc_pl_full,
        "mod_pl": mod_pl,
        "sc_core": sc_c_full,
        "mod_core": mod_core,
        "mod_xgb_r": mod_xgb_r,
        "mod_hgb_r": mod_hgb_r,
        "mod_xgb_c": mod_xgb_c,
        "mod_hgb_c": mod_hgb_c,
        "mod_mlp_c": mod_mlp_c,
        "mod_warm_elo": mod_warm_elo,
    }


def _predict_models(rows: list[dict[str, Any]], fit: dict[str, Any]) -> dict[str, np.ndarray]:
    X_pl = fit["sc_pl"].transform(_matrix(rows, PLAYER_V13_COLS))
    X_core = fit["sc_core"].transform(_matrix(rows, CORE_V13_COLS))
    X_het = _matrix(rows, HETERO_COLS)

    m1 = fit["mod_pl"].predict(X_pl)
    m2 = fit["mod_core"].predict(X_core)
    m12 = 0.40 * m1 + 0.60 * m2
    m3 = 0.55 * fit["mod_xgb_r"].predict(X_core) + 0.45 * fit["mod_hgb_r"].predict(X_core)

    Hr = fit["sc_h"].transform(np.column_stack([X_het, np.abs(m12)]))
    sig_het = np.exp(np.clip(fit["th_het"][0] + Hr @ fit["th_het"][1:], math.log(9.5), math.log(18.0)))

    p1 = _norm_cdf_vec(m1 / fit["sig1"])
    p2 = _norm_cdf_vec(m2 / fit["sig2"])
    p12_het = _norm_cdf_vec(m12 / sig_het)
    p3 = _norm_cdf_vec(m3 / fit["sig3"])
    p4_cls = (
        0.40 * fit["mod_xgb_c"].predict_proba(X_core)[:, 1]
        + 0.30 * fit["mod_hgb_c"].predict_proba(X_core)[:, 1]
        + 0.30 * fit["mod_mlp_c"].predict_proba(X_core)[:, 1]
    )

    bw = fit["blend_w"]
    p_v13_pure = np.clip(bw[0] * p1 + bw[1] * p12_het + bw[2] * p3 + bw[3] * p4_cls, 1e-5, 1.0 - 1e-5)
    elo_x = np.array([[float(r["pure"]["warm_elo_mid_logit"])] for r in rows], dtype=float)
    p_warm_elo = fit["mod_warm_elo"].predict_proba(elo_x)[:, 1]
    mu_ens = 0.50 * m12 + 0.50 * m3

    return {
        "warm_elo_mid": p_warm_elo,
        "M1_player_c9": p1,
        "M2_travel_ridge": p2,
        "M12_het_ridge": p12_het,
        "M3_tree_cdf": p3,
        "M4_nonlinear_cls": p4_cls,
        "v13_pure": p_v13_pure,
        "mu_ens": mu_ens,
    }


def _fit_anchor_fusion(tr_rows: list[dict[str, Any]], tr_preds: dict[str, np.ndarray]) -> dict[str, Any]:
    idx_list, sp_list = [], []
    for i, r in enumerate(tr_rows):
        if r["date"] < INJ_ERA_START:
            continue
        sp = r["market"]["hist"].get("close_spread")
        if sp is not None and math.isfinite(sp):
            idx_list.append(i)
            sp_list.append(float(sp))
    idx_a = np.array(idx_list, dtype=int)
    sp_a = np.array(sp_list, dtype=float)
    y_a = np.array([tr_rows[i]["y"] for i in idx_a], dtype=float)
    res_sig = minimize_scalar(
        lambda s: _eval_probs(y_a, _norm_cdf_vec(sp_a / s))["ll"], bounds=(9.0, 18.0), method="bounded"
    )
    sig = float(res_sig.x)
    p_sp = np.clip(_norm_cdf_vec(sp_a / sig), 1e-5, 1.0 - 1e-5)
    p_pu = np.clip(tr_preds["v13_pure"][idx_a], 1e-5, 1.0 - 1e-5)
    half = len(idx_a) // 2
    best_w, best_ll = 0.0, math.inf
    for w in np.linspace(0.0, 0.50, 51):
        lp = (1.0 - w) * logit(p_sp[half:]) + w * logit(p_pu[half:])
        ll = _eval_probs(y_a[half:], expit(lp))["ll"]
        if ll < best_ll:
            best_ll = ll
            best_w = float(w)
    return {"spread_sigma": sig, "w_pure": best_w}


def _build_full_probs(
    rows: list[dict[str, Any]], p_pure: np.ndarray, anchor_fit: dict[str, Any]
) -> np.ndarray:
    w_pure = anchor_fit["w_pure"]
    out = np.copy(p_pure)
    for i, r in enumerate(rows):
        lm = r["market"]["live"]
        pu = float(np.clip(p_pure[i], 1e-4, 1.0 - 1e-4))
        pe, lad, pm = lm.get("p_espn_ml"), lm.get("lad_p_home"), lm.get("pm_mid")
        if pe is not None:
            anc, w = float(np.clip(pe, 1e-4, 1.0 - 1e-4)), max(0.30, w_pure)
        elif lad is not None and pm is not None:
            anc, w = (
                0.65 * float(np.clip(lad, 1e-4, 1.0 - 1e-4)) + 0.35 * float(np.clip(pm, 1e-4, 1.0 - 1e-4)),
                0.45,
            )
        elif pm is not None:
            anc, w = float(np.clip(pm, 1e-4, 1.0 - 1e-4)), 0.50
        else:
            anc, w = pu, 1.0
        lp = (1.0 - w) * logit(anc) + w * logit(pu)
        extra = 0.0
        if lm.get("pm_t1_mid") is not None and pm is not None:
            t1 = float(np.clip(lm["pm_t1_mid"], 1e-4, 1.0 - 1e-4))
            extra += 0.20 * max(-0.8, min(0.8, logit(float(np.clip(pm, 1e-4, 1.0 - 1e-4))) - logit(t1)))
        if lad is not None and pm is not None and pe is None:
            lg = logit(float(np.clip(lad, 1e-4, 1.0 - 1e-4))) - logit(float(np.clip(pm, 1e-4, 1.0 - 1e-4)))
            extra += 0.25 * max(-0.6, min(0.6, lg))
        out[i] = float(expit(lp + extra))
    return out


def _eval_pm_exec(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    *,
    mode: str = "ev",
    min_net_edge: float = 0.0,
) -> dict[str, Any]:
    """Zero-cherry-pick execution evaluator (`mode='fav'` = 100% slate winner side; `mode='ev'` = best-EV side)."""
    bets = 0
    wins = 0
    gp = 0.0
    npnl = 0.0
    for r, p_raw in zip(rows, probs):
        lm = r["market"]["live"]
        ha, aa = lm.get("ha"), lm.get("aa")
        if ha is None or aa is None:
            continue
        p = float(max(1e-5, min(1.0 - 1e-5, p_raw)))
        if mode == "fav":
            sh = p >= 0.5
        else:
            eh = p - ha - fee(ha)
            ea = (1.0 - p) - aa - fee(aa)
            sh = eh >= ea
            if (eh if sh else ea) < min_net_edge:
                continue
        a = float(ha if sh else aa)
        res = "win" if ((sh and r["y"] == 1) or ((not sh) and r["y"] == 0)) else "loss"
        bets += 1
        wins += int(res == "win")
        gp += pnl(res, a)
        npnl += pnl(res, a + fee(a))
    return {
        "bets": bets,
        "w": wins,
        "l": bets - wins,
        "wp": (wins / bets) if bets else 0.0,
        "gross": gp,
        "net": npnl,
        "roi": (npnl / bets) if bets else 0.0,
    }


def _save_pure_bundle_metadata(fit: dict[str, Any], summary: dict[str, Any]) -> None:
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Store verifiable linear/CDF backbone + ensemble weights + performance summary
    payload: dict[str, Any] = {
        "schema_version": "1",
        "sport": "nba",
        "model_version": "nba-ml-v13-pure",
        "status": "research_candidate",
        "training": {
            "core_train_start": "2018-10-16",
            "player_inj_train_start": INJ_ERA_START,
            "train_end_exclusive": VAL_START,
            "market_inputs_used": False,
        },
        "architecture": {
            "components": ["M1_player_c9", "M12_het_ridge", "M3_tree_cdf", "M4_nonlinear_cls"],
            "blend_weights": [round(float(w), 6) for w in fit["blend_w"]],
            "player_v13_cols": list(PLAYER_V13_COLS),
            "core_v13_cols": list(CORE_V13_COLS),
            "hetero_cols": list(HETERO_COLS) + ["abs_mu12"],
        },
        "evaluation_summary": summary["splits"],
    }
    payload["artifact_hash"] = compute_artifact_hash(payload)
    ARTIFACT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = pickle.loads(CACHE_PATH.read_bytes())
    rows: list[dict[str, Any]] = payload["rows"]

    tr_rows = [r for r in rows if r["date"] < VAL_START]
    va_rows = [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26_rows = [r for r in rows if HOLDOUT_START <= r["date"] < S27_START]
    h26_box = [r for r in h26_rows if r["pure"]["player_usable"] > 0.5]
    s27_all = [r for r in rows if r["date"] >= S27_START]
    s27_pm = [r for r in s27_all if r["market"]["live"].get("ha") is not None]

    fit = _train_oof_ensemble(tr_rows)
    tr_preds = _predict_models(tr_rows, fit)
    va_preds = _predict_models(va_rows, fit)
    h26_preds = _predict_models(h26_rows, fit)
    h26_box_preds = _predict_models(h26_box, fit)
    s27_preds = _predict_models(s27_all, fit)
    s27_pm_preds = _predict_models(s27_pm, fit)
    anchor_fit = _fit_anchor_fusion(tr_rows, tr_preds)

    # Load v12_pure predictions on matching dates if available for direct v12 -> v13 comparison
    v12_art_path = REPO / "config" / "models" / "research" / "nba-ml-v12-pure.json"
    v12_probs_by_id: dict[str, float] = {}
    if v12_art_path.exists():
        from ml_v12.compare_windows import predict_from_artifact

        v12_cache = pickle.loads((REPO / "outputs" / "nba" / "ml_v12" / "dataset_cache.pkl").read_bytes())[
            "rows"
        ]
        v12_art = json.loads(v12_art_path.read_text(encoding="utf-8"))
        v12_p, _ = predict_from_artifact(v12_cache, v12_art)
        v12_probs_by_id = {r["event_id"]: float(p) for r, p in zip(v12_cache, v12_p)}

    summary: dict[str, Any] = {"splits": {}, "bootstraps": {}, "unconditional": {}, "windows": {}}
    lines: list[str] = [
        "# NBA Moneyline `nba-ml-v13` — Winner Accuracy & Zero-Cherry-Pick Evaluation",
        "",
        "Fit strictly on Train (`2018-10-16 .. < 2025-11-03`). All comparisons use identical paired games per split, reporting **100% slate unconditional picks** (`268/268`) alongside **identical-threshold** rules across all models. Percentages & cents only.",
        "",
        "## 1. Cross-Season Out-of-Sample Pure-Basketball Accuracy (`ZERO` market inputs)",
        "",
    ]

    for sp_name, sp_rows, sp_preds in [
        ("Val (`2025-11-03..2026-02-22`)", va_rows, va_preds),
        ("Holdout26 All (`2026-02-23..2026-06-30`)", h26_rows, h26_preds),
        ("Holdout26 Boxed (`2026-02-23..2026-06-30`)", h26_box, h26_box_preds),
        ("S27 Full Slate (`2026-10-20..2026-12-05`)", s27_all, s27_preds),
    ]:
        keep = [
            i
            for i, r in enumerate(sp_rows)
            if r["baselines"]["v5"] is not None and r["baselines"]["v11"] is not None
        ]
        y = np.array([sp_rows[i]["y"] for i in keep], dtype=float)
        dts = [sp_rows[i]["date"] for i in keep]
        p5 = np.array([sp_rows[i]["baselines"]["v5"] for i in keep], dtype=float)
        p11 = np.array([sp_rows[i]["baselines"]["v11"] for i in keep], dtype=float)
        p51 = np.array([sp_rows[i]["baselines"]["v51"] for i in keep], dtype=float)

        print(f"\n=== {sp_name} (n={len(keep)}) ===", flush=True)
        lines.extend(
            [
                f"### {sp_name} (paired `n={len(keep)}`)",
                "",
                "| Model | WC % | Brier | Log Loss | ECE | Slope |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        cands: list[tuple[str, np.ndarray]] = [
            ("v5 (champ)", p5),
            ("v11 (chal)", p11),
            ("v5.1 (chal)", p51),
        ]
        if all(sp_rows[i]["event_id"] in v12_probs_by_id for i in keep):
            cands.append(
                (
                    "v12_pure (prior)",
                    np.array([v12_probs_by_id[sp_rows[i]["event_id"]] for i in keep], dtype=float),
                )
            )
        for k in (
            "warm_elo_mid",
            "M1_player_c9",
            "M2_travel_ridge",
            "M12_het_ridge",
            "M3_tree_cdf",
            "M4_nonlinear_cls",
            "v13_pure",
        ):
            cands.append((k, sp_preds[k][keep]))

        sp_res = {}
        for lbl, pp in cands:
            ev = _eval_probs(y, pp)
            sp_res[lbl] = ev
            print(
                f"  {lbl:18s}: WC={ev['wc'] * 100:.2f}% Brier={ev['brier']:.4f} LL={ev['ll']:.4f} Slope={ev['slope']:.3f}"
            )
            lines.append(
                f"| `{lbl}` | {ev['wc'] * 100:.2f}% | {ev['brier']:.4f} | {ev['ll']:.4f} | {ev['ece']:.4f} | {ev['slope']:.3f} |"
            )

        bs_v5 = _paired_date_bootstrap(dts, y, sp_preds["v13_pure"][keep], p5)
        bs_v11 = _paired_date_bootstrap(dts, y, sp_preds["v13_pure"][keep], p11)
        summary["splits"][sp_name] = sp_res
        summary["bootstraps"][sp_name] = {"vs_v5": bs_v5, "vs_v11": bs_v11}
        lines.extend(
            [
                "",
                f"- `v13_pure` minus `v5` [95% date CI]: WC `{bs_v5['wc_diff'][0] * 100:+.2f}%` `[{bs_v5['wc_diff'][1] * 100:+.2f}%, {bs_v5['wc_diff'][2] * 100:+.2f}%]`, Brier `{bs_v5['brier_diff'][0]:+.4f}` `[{bs_v5['brier_diff'][1]:+.4f}, {bs_v5['brier_diff'][2]:+.4f}]`, LL `{bs_v5['ll_diff'][0]:+.4f}` `[{bs_v5['ll_diff'][1]:+.4f}, {bs_v5['ll_diff'][2]:+.4f}]`",
                f"- `v13_pure` minus `v11` [95% date CI]: WC `{bs_v11['wc_diff'][0] * 100:+.2f}%` `[{bs_v11['wc_diff'][1] * 100:+.2f}%, {bs_v11['wc_diff'][2] * 100:+.2f}%]`, Brier `{bs_v11['brier_diff'][0]:+.4f}` `[{bs_v11['brier_diff'][1]:+.4f}, {bs_v11['brier_diff'][2]:+.4f}]`, LL `{bs_v11['ll_diff'][0]:+.4f}` `[{bs_v11['ll_diff'][1]:+.4f}, {bs_v11['ll_diff'][2]:+.4f}]`",
                "",
            ]
        )

    # Section 2: Unconditional All-Games Execution (268/268 games - ZERO skipping!)
    p5_pm = np.array([r["baselines"]["v5"] for r in s27_pm], dtype=float)
    p11_pm = np.array([r["baselines"]["v11"] for r in s27_pm], dtype=float)
    p51_pm = np.array([r["baselines"]["v51"] for r in s27_pm], dtype=float)
    pm_mid = np.array([r["market"]["live"]["pm_mid"] for r in s27_pm], dtype=float)
    p_v13_pm = s27_pm_preds["v13_pure"]
    p_v13_full = _build_full_probs(s27_pm, p_v13_pm, anchor_fit)

    lines.extend(
        [
            f"## 2. Unconditional All-Games 2026-27 Polymarket Comparison (`{len(s27_pm)}/{len(s27_pm)}` Games — ZERO Skipping)",
            "",
            "| Model | Rule | Bets | W-L | Win% | Gross | Net (6% fee) | Net ROI |",
            "|---|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    print(f"\n=== Unconditional 268/268 Slate & Identical Thresholds (n={len(s27_pm)}) ===", flush=True)
    exec_models: list[tuple[str, np.ndarray]] = [
        ("v5", p5_pm),
        ("v11", p11_pm),
        ("v5.1", p51_pm),
    ]
    if all(r["event_id"] in v12_probs_by_id for r in s27_pm):
        exec_models.append(
            ("v12_pure", np.array([v12_probs_by_id[r["event_id"]] for r in s27_pm], dtype=float))
        )
    exec_models.extend([("v13_pure", p_v13_pm), ("v13_full", p_v13_full)])

    for mname, marr in exec_models:
        r_fav = _eval_pm_exec(s27_pm, marr, mode="fav")
        r_ev = _eval_pm_exec(s27_pm, marr, mode="ev", min_net_edge=-1.0)
        r_0 = _eval_pm_exec(s27_pm, marr, mode="ev", min_net_edge=0.0)
        r_2 = _eval_pm_exec(s27_pm, marr, mode="ev", min_net_edge=0.02)
        summary["unconditional"][mname] = {"fav_all": r_fav, "ev_all": r_ev, "net_ge_0": r_0, "net_ge_2": r_2}
        for rlbl, rr in [
            ("Pick Winner (268/268)", r_fav),
            ("Best-EV Side (268/268)", r_ev),
            ("Identical Edge >= 0%", r_0),
            ("Identical Edge >= 2%", r_2),
        ]:
            lines.append(
                f"| `{mname}` | {rlbl} | {rr['bets']} | {rr['w']}-{rr['l']} | {rr['wp'] * 100:.1f}% | "
                f"{rr['gross']:+.2f}U | {rr['net']:+.2f}U | {rr['roi'] * 100:+.1f}% |"
            )
            print(
                f"  {mname:10s} | {rlbl:22s}: {rr['w']:3d}-{rr['l']:3d} ({rr['wp'] * 100:5.1f}%) net={rr['net']:+6.2f}U ROI={rr['roi'] * 100:+6.1f}%"
            )

    # Section 3: Trailing Date Windows & Same-Game Week-by-Week (Identical rules!)
    last_d = date.fromisoformat(max(r["date"] for r in s27_pm))
    win_defs = [
        (
            "3d (`12-03..12-05`)",
            [i for i, r in enumerate(s27_pm) if date.fromisoformat(r["date"]) >= last_d - timedelta(days=2)],
        ),
        (
            "5d (`12-01..12-05`)",
            [i for i, r in enumerate(s27_pm) if date.fromisoformat(r["date"]) >= last_d - timedelta(days=4)],
        ),
        (
            "7d (`11-29..12-05`)",
            [i for i, r in enumerate(s27_pm) if date.fromisoformat(r["date"]) >= last_d - timedelta(days=6)],
        ),
        (
            "15d (`11-21..12-05`)",
            [i for i, r in enumerate(s27_pm) if date.fromisoformat(r["date"]) >= last_d - timedelta(days=14)],
        ),
        (
            "30d (`11-06..12-05`)",
            [i for i, r in enumerate(s27_pm) if date.fromisoformat(r["date"]) >= last_d - timedelta(days=29)],
        ),
        (
            "Live ESPN (`11-21..12-05`)",
            [i for i, r in enumerate(s27_pm) if r["market"]["live"].get("p_espn_ml") is not None],
        ),
        ("Full S27 (`10-21..12-05`)", list(range(len(s27_pm)))),
    ]
    lines.extend(
        [
            "",
            "## 3. Trailing Date Windows — Accuracy & Identical-Rule Execution (`All-EV 100%` & `Net >= 0%` & `Net >= 2%`)",
            "",
            "| Window | `n` | `v5` WC% / Br | `v11` WC% / Br | `pm_mid` WC% / Br | `v13_pure` WC% / Br | `v5` All-EV Net | `v13_pure` All-EV Net | `v5` Edge>=2% | `v13_pure` Edge>=2% |",
            "|---|---:|---|---|---|---|---|---|---|---|",
        ]
    )
    for wname, idx in win_defs:
        wr = [s27_pm[i] for i in idx]
        wy = np.array([r["y"] for r in wr], dtype=float)
        e5 = _eval_probs(wy, p5_pm[idx])
        e11 = _eval_probs(wy, p11_pm[idx])
        epm = _eval_probs(wy, pm_mid[idx])
        e13 = _eval_probs(wy, p_v13_pm[idx])
        t5_all = _eval_pm_exec(wr, p5_pm[idx], mode="ev", min_net_edge=-1.0)
        t13_all = _eval_pm_exec(wr, p_v13_pm[idx], mode="ev", min_net_edge=-1.0)
        t5_2 = _eval_pm_exec(wr, p5_pm[idx], mode="ev", min_net_edge=0.02)
        t13_2 = _eval_pm_exec(wr, p_v13_pm[idx], mode="ev", min_net_edge=0.02)
        lines.append(
            f"| {wname} | {len(wr)} | {e5['wc'] * 100:.1f}% / {e5['brier']:.4f} | {e11['wc'] * 100:.1f}% / {e11['brier']:.4f} | "
            f"{epm['wc'] * 100:.1f}% / {epm['brier']:.4f} | **{e13['wc'] * 100:.1f}% / {e13['brier']:.4f}** | "
            f"{t5_all['net']:+.2f}U ({t5_all['roi'] * 100:+.1f}%) | **{t13_all['net']:+.2f}U ({t13_all['roi'] * 100:+.1f}%)** | "
            f"{t5_2['w']}-{t5_2['l']} ({t5_2['net']:+.2f}U) | **{t13_2['w']}-{t13_2['l']} ({t13_2['net']:+.2f}U)** |"
        )

    # Monthly cross-season accuracy check across Val + Holdout26 + S27
    lines.extend(
        [
            "",
            "## 4. Month-by-Month Same-Game Out-of-Sample Trajectory (`Val` & `Holdout26` & `S27`)",
            "",
            "| Month | `n` | `v5` WC% / Brier | `v11` WC% / Brier | `v13_pure` WC% / Brier | WC Δ (`v13 - v5`) | Brier Δ (`v13 - v5`) |",
            "|---|---:|---|---|---|---:|---:|",
        ]
    )
    oos_all = va_rows + h26_box + s27_all
    p13_oos = np.concatenate([va_preds["v13_pure"], h26_box_preds["v13_pure"], s27_preds["v13_pure"]])
    by_m: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(oos_all):
        by_m[r["date"][:7]].append(i)
    for m in sorted(by_m):
        idx = by_m[m]
        ym = np.array([oos_all[i]["y"] for i in idx], dtype=float)
        e5 = _eval_probs(ym, np.array([oos_all[i]["baselines"]["v5"] for i in idx], dtype=float))
        e11 = _eval_probs(ym, np.array([oos_all[i]["baselines"]["v11"] for i in idx], dtype=float))
        e13 = _eval_probs(ym, p13_oos[idx])
        lines.append(
            f"| `{m}` | {len(idx)} | {e5['wc'] * 100:.1f}% / {e5['brier']:.4f} | {e11['wc'] * 100:.1f}% / {e11['brier']:.4f} | "
            f"**{e13['wc'] * 100:.1f}% / {e13['brier']:.4f}** | **{(e13['wc'] - e5['wc']) * 100:+.1f}%** | **{e13['brier'] - e5['brier']:+.4f}** |"
        )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_pure_bundle_metadata(fit, summary)
    print(f"\nWrote {REPORT_PATH}, {SUMMARY_PATH}, and {ARTIFACT_PATH}", flush=True)


if __name__ == "__main__":
    main()
