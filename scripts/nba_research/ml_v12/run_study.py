"""NBA Moneyline v12 Model Training, Calibration, & Backtest Study.

Trains pure-basketball margin, heteroskedastic scale, and calibrated probability models
strictly inside Train (< 2025-11-03) using 5-fold TimeSeriesSplit OOF predictions.
Evaluates strictly out-of-sample on:
  - Val:       2025-11-03 .. 2026-02-22
  - Holdout26: 2026-02-23 .. 2026-06-30
  - S27:       2026-10-20 .. 2026-12-05 (overall & 3d/5d/7d/15d/30d/Live ESPN/Pre-12/04/Full)

Reports accuracy (Winner-correct %, Brier, Log Loss, ECE, Slope), paired date-block
bootstrap 95% CIs vs `v5` and `v11`, and Polymarket 1U flat execution PnL (net of
0.06 * p * (1 - p) taker fee). Percentages and cents only (never American odds).

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/ml_v12/run_study.py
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
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from tb_settled_replay import fee, pnl

from model_prediction.production_registry import compute_artifact_hash

OUT_DIR = REPO / "outputs" / "nba" / "ml_v12"
CACHE_PATH = OUT_DIR / "dataset_cache.pkl"
REPORT_PATH = OUT_DIR / "REPORT.md"
SUMMARY_PATH = OUT_DIR / "summary.json"
ARTIFACT_PURE_PATH = REPO / "config" / "models" / "research" / "nba-ml-v12-pure.json"

VAL_START = "2025-11-03"
HOLDOUT_START = "2026-02-23"
S27_START = "2026-10-20"
NORM = NormalDist()
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261206

# 1. Pure Multi-Horizon Player + C9 Availability Margin Backbone
PLAYER_MARGIN_COLS = (
    "m_v10",
    "m_c9",
    "m_c10",
    "m_iso180",
    "m_iso90",
    "m_exavail",
)

# 2. Core-12: Player Backbone + Injury Shift + Schedule/Fatigue/Altitude
CORE12_COLS = PLAYER_MARGIN_COLS + (
    "inj_delta_m",
    "c9_shift_m",
    "b2b_diff",
    "rest_diff",
    "g7_diff",
    "alt_away_tired",
)

# 3. Core-18 (Pure-Basketball Orthogonal Set): Core-12 + Slow Opp-Adj Margin + Four-Factors + Warm Elo + Star Depth
CORE18_COLS = CORE12_COLS + (
    "adj_margin_s",
    "efg_match_diff",
    "tov_match_diff",
    "oreb_match_diff",
    "warm_elo_slow_logit",
    "p_star_top2_diff",
)

# Low-DOF heteroskedastic volatility drivers (+ |mu_ens| appended dynamically)
HETERO_SCALE_COLS = (
    "pace_mean_f",
    "u_sum",
    "both_b2b",
)

# Larger 48-feature pool kept cleanly as comparison ablation
FULL_PURE_COLS = CORE18_COLS + (
    "inj_delta_abs",
    "m_90_minus_365",
    "m_180_minus_1095",
    "u_diff",
    "repl_diff",
    "p_box_ts_diff",
    "p_box_oreb_diff",
    "p_box_dreb_diff",
    "p_box_ast_diff",
    "p_box_stl_blk_diff",
    "p_box_tov_diff",
    "p_box_pf_diff",
    "p_star_top1_diff",
    "adj_margin_f",
    "adj_margin_sea",
    "raw_margin_f",
    "ft_match_diff",
    "fg3_match_diff",
    "disrupt_diff",
    "ast_diff",
    "warm_elo_fast_logit",
    "warm_elo_mid_logit",
    "warm_elo_fast_minus_slow",
    "tm_hl5_diff",
    "tm_hl12_diff",
    "tm_hl30_diff",
    "tm_trend_gap",
    "tm_sea_diff",
    "road_streak_diff",
    "sea_progress",
    "is_playoff",
)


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
        return {"n": 0, "wc": 0.0, "brier": 0.0, "ll": 0.0, "ece": 0.0, "slope": 0.0, "intercept": 0.0}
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
    intercept = 0.0
    if len(np.unique(y_a)) == 2 and np.std(p_c) > 1e-6:
        lp = logit(p_c).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, max_iter=500).fit(lp, y_a.astype(int))
        slope = float(lr.coef_[0, 0])
        intercept = float(lr.intercept_[0])
    return {
        "n": int(n),
        "wc": wc,
        "brier": brier,
        "ll": ll,
        "ece": float(ece),
        "slope": slope,
        "intercept": intercept,
        "mean_p": float(np.mean(p_c)),
        "home_win": float(np.mean(y_a)),
    }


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
        "brier_diff": (
            float(np.mean(br_d)),
            float(np.quantile(s_br, 0.025)),
            float(np.quantile(s_br, 0.975)),
        ),
        "ll_diff": (float(np.mean(ll_d)), float(np.quantile(s_ll, 0.025)), float(np.quantile(s_ll, 0.975))),
        "wc_diff": (float(np.mean(wc_d)), float(np.quantile(s_wc, 0.025)), float(np.quantile(s_wc, 0.975))),
    }


def _train_oof_models(tr_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit pure-basketball candidates strictly inside Train (< 2025-11-03) via 5-fold TimeSeriesSplit."""
    X_pl = _matrix(tr_rows, PLAYER_MARGIN_COLS)
    X_c18 = _matrix(tr_rows, CORE18_COLS)
    X_full = _matrix(tr_rows, FULL_PURE_COLS)
    X_het = _matrix(tr_rows, HETERO_SCALE_COLS)
    y_bin = np.array([r["y"] for r in tr_rows], dtype=int)
    y_marg = np.array([r["margin"] for r in tr_rows], dtype=float)
    y_clip = np.clip(y_marg, -32.0, 32.0)

    n = len(tr_rows)
    tscv = TimeSeriesSplit(n_splits=5)
    oof_mask = np.zeros(n, dtype=bool)
    oof_m_pl = np.zeros(n, dtype=float)
    oof_m_c18 = np.zeros(n, dtype=float)
    oof_m_full = np.zeros(n, dtype=float)
    oof_m_hgbr = np.zeros(n, dtype=float)
    oof_p_gbdt = np.full(n, 0.5, dtype=float)

    for ti, vi in tscv.split(X_full):
        oof_mask[vi] = True
        sc_p = StandardScaler().fit(X_pl[ti])
        m_p = RidgeCV(alphas=(30.0, 100.0, 300.0, 800.0, 2000.0)).fit(sc_p.transform(X_pl[ti]), y_marg[ti])
        oof_m_pl[vi] = m_p.predict(sc_p.transform(X_pl[vi]))

        sc_18 = StandardScaler().fit(X_c18[ti])
        m_18 = RidgeCV(alphas=(30.0, 100.0, 300.0, 800.0, 2000.0)).fit(sc_18.transform(X_c18[ti]), y_clip[ti])
        oof_m_c18[vi] = m_18.predict(sc_18.transform(X_c18[vi]))

        sc_f = StandardScaler().fit(X_full[ti])
        Xt_tr, Xt_va = sc_f.transform(X_full[ti]), sc_f.transform(X_full[vi])
        m_f = RidgeCV(alphas=(100.0, 300.0, 1000.0, 3000.0)).fit(Xt_tr, y_clip[ti])
        oof_m_full[vi] = m_f.predict(Xt_va)

        hb = HistGradientBoostingRegressor(
            max_depth=3,
            max_leaf_nodes=10,
            min_samples_leaf=80,
            l2_regularization=25.0,
            learning_rate=0.04,
            max_iter=160,
            random_state=42,
        ).fit(Xt_tr, y_clip[ti])
        oof_m_hgbr[vi] = hb.predict(Xt_va)

        hc = HistGradientBoostingClassifier(
            max_depth=3,
            max_leaf_nodes=10,
            min_samples_leaf=90,
            l2_regularization=30.0,
            learning_rate=0.04,
            max_iter=160,
            random_state=42,
        ).fit(Xt_tr, y_bin[ti])
        oof_p_gbdt[vi] = hc.predict_proba(Xt_va)[:, 1]

    yb_o = y_bin[oof_mask]
    oof_m_blend = 0.50 * oof_m_pl + 0.50 * oof_m_c18

    def _fit_sigma(m_arr: np.ndarray) -> float:
        res = minimize_scalar(
            lambda s: _eval_probs(yb_o, _norm_cdf_vec(m_arr[oof_mask] / s))["ll"],
            bounds=(9.0, 18.0),
            method="bounded",
        )
        return float(res.x)

    sig_pl = _fit_sigma(oof_m_pl)
    sig_c18 = _fit_sigma(oof_m_c18)
    sig_full = _fit_sigma(oof_m_full)
    sig_blend = _fit_sigma(oof_m_blend)

    # Low-DOF 4-feature heteroskedastic sigma fit strictly on Train OOF (heavily L2 regularized)
    H_tr = np.column_stack([X_het, np.abs(oof_m_blend)])
    sc_h = StandardScaler().fit(H_tr[oof_mask])
    Zh_o = sc_h.transform(H_tr[oof_mask])
    mu_b_o = oof_m_blend[oof_mask]

    def _het_obj(theta: np.ndarray) -> float:
        ls = np.clip(theta[0] + Zh_o @ theta[1:], math.log(9.5), math.log(18.0))
        p = np.clip(_norm_cdf_vec(mu_b_o / np.exp(ls)), 1e-6, 1.0 - 1e-6)
        return float(
            -np.mean(yb_o * np.log(p) + (1.0 - yb_o) * np.log(1.0 - p)) + 0.01 * np.sum(theta[1:] ** 2)
        )

    th0 = np.zeros(1 + Zh_o.shape[1], dtype=float)
    th0[0] = math.log(sig_blend)
    th_fit = minimize(_het_obj, th0, method="BFGS").x
    sig_het_o = np.exp(np.clip(th_fit[0] + Zh_o @ th_fit[1:], math.log(9.5), math.log(18.0)))

    # Fit Student-t check on Train OOF
    r_t = minimize_scalar(
        lambda k: _eval_probs(
            yb_o, np.clip(student_t.cdf(mu_b_o / (sig_het_o * k), df=12.0), 1e-6, 1 - 1e-6)
        )["ll"],
        bounds=(0.75, 1.15),
        method="bounded",
    )
    t_scale = float(r_t.x)

    # Refit all models cleanly on 100% of Train (< 2025-11-03)
    sc_pl_full = StandardScaler().fit(X_pl)
    mod_pl = RidgeCV(alphas=(30.0, 100.0, 300.0, 800.0, 2000.0)).fit(sc_pl_full.transform(X_pl), y_marg)

    sc_c18_full = StandardScaler().fit(X_c18)
    mod_c18 = RidgeCV(alphas=(30.0, 100.0, 300.0, 800.0, 2000.0)).fit(sc_c18_full.transform(X_c18), y_clip)

    sc_full = StandardScaler().fit(X_full)
    Xf_std = sc_full.transform(X_full)
    mod_full = RidgeCV(alphas=(100.0, 300.0, 1000.0, 3000.0)).fit(Xf_std, y_clip)
    mod_hgbr = HistGradientBoostingRegressor(
        max_depth=3,
        max_leaf_nodes=10,
        min_samples_leaf=80,
        l2_regularization=25.0,
        learning_rate=0.04,
        max_iter=160,
        random_state=42,
    ).fit(Xf_std, y_clip)
    mod_gbdt = HistGradientBoostingClassifier(
        max_depth=3,
        max_leaf_nodes=10,
        min_samples_leaf=90,
        l2_regularization=30.0,
        learning_rate=0.04,
        max_iter=160,
        random_state=42,
    ).fit(Xf_std, y_bin)

    elo_tr = np.array([[float(r["pure"]["warm_elo_slow_logit"])] for r in tr_rows], dtype=float)
    mod_warm_elo = LogisticRegression(C=1.0, max_iter=500).fit(elo_tr, y_bin)

    print("=== Train OOF Diagnostics (< 2025-11-03) ===", flush=True)
    print(
        f"  Sigmas: pl={sig_pl:.3f}, c18={sig_c18:.3f}, blend={sig_blend:.3f}, full48={sig_full:.3f}, t12_scale={t_scale:.3f}"
    )
    print(f"  Hetero scale log_s0={th_fit[0]:.3f}, gammas={[round(float(x), 4) for x in th_fit[1:]]}")
    for lbl, pp in [
        ("warm_elo", mod_warm_elo.predict_proba(elo_tr[oof_mask])[:, 1]),
        ("P1_player_c9", _norm_cdf_vec(oof_m_pl[oof_mask] / sig_pl)),
        ("Core18_cdf", _norm_cdf_vec(oof_m_c18[oof_mask] / sig_c18)),
        ("v12_pure_const", _norm_cdf_vec(mu_b_o / sig_blend)),
        ("v12_pure", _norm_cdf_vec(mu_b_o / sig_het_o)),
        ("P_full48_cdf", _norm_cdf_vec(oof_m_full[oof_mask] / sig_full)),
        ("P_gbdt_direct", oof_p_gbdt[oof_mask]),
    ]:
        ev = _eval_probs(yb_o, pp)
        print(
            f"  OOF {lbl:16s}: WC={ev['wc'] * 100:.2f}% Brier={ev['brier']:.4f} LL={ev['ll']:.4f} Slope={ev['slope']:.3f}"
        )

    return {
        "home_base": float(np.mean(y_bin)),
        "sig_pl": sig_pl,
        "sig_c18": sig_c18,
        "sig_full": sig_full,
        "sig_blend": sig_blend,
        "t_scale": t_scale,
        "sc_pl": sc_pl_full,
        "mod_pl": mod_pl,
        "sc_c18": sc_c18_full,
        "mod_c18": mod_c18,
        "sc_full": sc_full,
        "mod_full": mod_full,
        "mod_hgbr": mod_hgbr,
        "mod_gbdt": mod_gbdt,
        "mod_warm_elo": mod_warm_elo,
        "sc_h": sc_h,
        "th_het": th_fit,
    }


def _predict_pure_models(rows: list[dict[str, Any]], fit_obj: dict[str, Any]) -> dict[str, np.ndarray]:
    X_pl = fit_obj["sc_pl"].transform(_matrix(rows, PLAYER_MARGIN_COLS))
    X_c18 = fit_obj["sc_c18"].transform(_matrix(rows, CORE18_COLS))
    X_full = fit_obj["sc_full"].transform(_matrix(rows, FULL_PURE_COLS))
    X_het = _matrix(rows, HETERO_SCALE_COLS)

    m_pl = fit_obj["mod_pl"].predict(X_pl)
    m_c18 = fit_obj["mod_c18"].predict(X_c18)
    m_full = fit_obj["mod_full"].predict(X_full)
    m_blend = 0.50 * m_pl + 0.50 * m_c18

    Hr = fit_obj["sc_h"].transform(np.column_stack([X_het, np.abs(m_blend)]))
    sig_het = np.exp(
        np.clip(fit_obj["th_het"][0] + Hr @ fit_obj["th_het"][1:], math.log(9.5), math.log(18.0))
    )

    p_pl = _norm_cdf_vec(m_pl / fit_obj["sig_pl"])
    p_c18 = _norm_cdf_vec(m_c18 / fit_obj["sig_c18"])
    p_blend_const = _norm_cdf_vec(m_blend / fit_obj["sig_blend"])
    p_v12_pure = _norm_cdf_vec(m_blend / sig_het)
    p_t12 = np.clip(student_t.cdf(m_blend / (sig_het * fit_obj["t_scale"]), df=12.0), 1e-5, 1.0 - 1e-5)
    p_full48 = _norm_cdf_vec(m_full / fit_obj["sig_full"])
    p_gbdt = np.clip(fit_obj["mod_gbdt"].predict_proba(X_full)[:, 1], 1e-5, 1.0 - 1e-5)

    elo_x = np.array([[float(r["pure"]["warm_elo_slow_logit"])] for r in rows], dtype=float)
    p_warm_elo = fit_obj["mod_warm_elo"].predict_proba(elo_x)[:, 1]

    return {
        "home_only": np.full(len(rows), fit_obj["home_base"], dtype=float),
        "warm_elo": p_warm_elo,
        "P1_player_c9": p_pl,
        "Core18_cdf": p_c18,
        "v12_pure_const": p_blend_const,
        "v12_pure": p_v12_pure,
        "v12_pure_t12": p_t12,
        "P_full48_cdf": p_full48,
        "P_gbdt_direct": p_gbdt,
        "mu_v12_pure": m_blend,
        "sigma_v12_pure": sig_het,
    }


def _fit_anchor_fusion(tr_rows: list[dict[str, Any]], tr_preds: dict[str, np.ndarray]) -> dict[str, Any]:
    idx_list, sp_list = [], []
    for i, r in enumerate(tr_rows):
        sp = r["market"]["hist"].get("close_spread")
        if sp is not None and math.isfinite(sp):
            idx_list.append(i)
            sp_list.append(float(sp))
    idx_a = np.array(idx_list, dtype=int)
    sp_a = np.array(sp_list, dtype=float)
    y_a = np.array([tr_rows[i]["y"] for i in idx_a], dtype=float)

    res_sig = minimize_scalar(
        lambda s: _eval_probs(y_a, _norm_cdf_vec(sp_a / s))["ll"],
        bounds=(9.0, 18.0),
        method="bounded",
    )
    spread_sigma = float(res_sig.x)
    p_sp = np.clip(_norm_cdf_vec(sp_a / spread_sigma), 1e-5, 1.0 - 1e-5)
    p_pu = np.clip(tr_preds["v12_pure"][idx_a], 1e-5, 1.0 - 1e-5)

    half = len(idx_a) // 2
    best_w, best_ll = 0.0, math.inf
    for w in np.linspace(0.0, 0.50, 51):
        lp = (1.0 - w) * logit(p_sp[half:]) + w * logit(p_pu[half:])
        ll = _eval_probs(y_a[half:], expit(lp))["ll"]
        if ll < best_ll:
            best_ll = ll
            best_w = float(w)
    print(
        f"=== Anchor Fusion (Train spread n={len(idx_a)}): spread_sigma={spread_sigma:.3f}, pure_weight={best_w:.2f} ===",
        flush=True,
    )
    return {"spread_sigma": spread_sigma, "w_pure": best_w}


def _evaluate_pm_trades(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    *,
    min_net_edge: float = 0.0,
    max_width: float = 0.05,
    require_drift_agree: bool = False,
) -> dict[str, Any]:
    bets = 0
    wins = 0
    gp = 0.0
    npnl = 0.0
    for r, p_raw in zip(rows, probs):
        lm = r["market"]["live"]
        ha, aa = lm.get("ha"), lm.get("aa")
        if ha is None or aa is None:
            continue
        w = lm.get("width")
        if w is not None and w > max_width + 1e-9:
            continue
        p = float(max(1e-5, min(1.0 - 1e-5, p_raw)))
        eh = p - ha - fee(ha)
        ea = (1.0 - p) - aa - fee(aa)
        side_home = eh >= ea
        best_edge = eh if side_home else ea
        if best_edge < min_net_edge:
            continue
        if require_drift_agree:
            dr = lm.get("pm_drift")
            if dr is not None:
                if side_home and dr < -0.02 and best_edge < 0.05:
                    continue
                if (not side_home) and dr > 0.02 and best_edge < 0.05:
                    continue
        a = float(ha if side_home else aa)
        y_side = 1 if ((side_home and r["y"] == 1) or ((not side_home) and r["y"] == 0)) else 0
        res = "win" if y_side == 1 else "loss"
        bets += 1
        if y_side == 1:
            wins += 1
        gp += pnl(res, a)
        npnl += pnl(res, a + fee(a))
    return {
        "bets": bets,
        "wins": wins,
        "losses": bets - wins,
        "win_pct": (wins / bets) if bets else 0.0,
        "gross": gp,
        "net": npnl,
        "roi": (npnl / bets) if bets else 0.0,
    }


def _build_full_s27_probs(
    rows: list[dict[str, Any]],
    p_pure: np.ndarray,
    anchor_fit: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Tier-2 PIT anchored + Polymarket microstructure probabilities on 2026-27."""
    w_pure = anchor_fit["w_pure"]
    p_anchored = np.copy(p_pure)
    p_full = np.copy(p_pure)
    for i, r in enumerate(rows):
        lm = r["market"]["live"]
        p_pu = float(np.clip(p_pure[i], 1e-4, 1.0 - 1e-4))
        p_espn = lm.get("p_espn_ml")
        lad_p = lm.get("lad_p_home")
        pm_mid = lm.get("pm_mid")
        drift = lm.get("pm_drift")

        if p_espn is not None:
            anc = float(np.clip(p_espn, 1e-4, 1.0 - 1e-4))
            w = max(0.30, w_pure)
        elif lad_p is not None and pm_mid is not None:
            anc = 0.65 * float(np.clip(lad_p, 1e-4, 1.0 - 1e-4)) + 0.35 * float(
                np.clip(pm_mid, 1e-4, 1.0 - 1e-4)
            )
            w = 0.45
        elif pm_mid is not None:
            anc = float(np.clip(pm_mid, 1e-4, 1.0 - 1e-4))
            w = 0.50
        else:
            anc = p_pu
            w = 1.0

        lp_anc = (1.0 - w) * logit(anc) + w * logit(p_pu)
        p_anchored[i] = float(expit(lp_anc))

        extra_logit = 0.0
        if drift is not None and lm.get("pm_t1_mid") is not None and pm_mid is not None:
            t1 = float(np.clip(lm["pm_t1_mid"], 1e-4, 1.0 - 1e-4))
            d_logit = max(-0.8, min(0.8, logit(float(np.clip(pm_mid, 1e-4, 1.0 - 1e-4))) - logit(t1)))
            extra_logit += 0.20 * d_logit
        if lad_p is not None and pm_mid is not None and p_espn is None:
            lad_gap = logit(float(np.clip(lad_p, 1e-4, 1.0 - 1e-4))) - logit(
                float(np.clip(pm_mid, 1e-4, 1.0 - 1e-4))
            )
            extra_logit += 0.25 * max(-0.6, min(0.6, lad_gap))
        p_full[i] = float(expit(lp_anc + extra_logit))

    return {"v12_anchored": p_anchored, "v12_full": p_full}


def _export_research_artifact(fit_obj: dict[str, Any], summary: dict[str, Any]) -> None:
    ARTIFACT_PURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": "1",
        "sport": "nba",
        "model_version": "nba-ml-v12-pure",
        "status": "research_candidate",
        "training": {
            "train_end_exclusive": VAL_START,
            "val_start": VAL_START,
            "holdout_start": HOLDOUT_START,
            "market_inputs_used": False,
        },
        "architecture": {
            "type": "blended_margin_heteroskedastic_probit",
            "blend_weights": {"P1_player_c9": 0.50, "Core18_ridge": 0.50},
            "player_margin_cols": list(PLAYER_MARGIN_COLS),
            "core18_cols": list(CORE18_COLS),
            "hetero_scale_cols": list(HETERO_SCALE_COLS) + ["abs_mu_blend"],
        },
        "parameters": {
            "p1_scaler_mean": [float(x) for x in fit_obj["sc_pl"].mean_],
            "p1_scaler_scale": [float(x) for x in fit_obj["sc_pl"].scale_],
            "p1_coef": [float(x) for x in fit_obj["mod_pl"].coef_],
            "p1_intercept": float(fit_obj["mod_pl"].intercept_),
            "core18_scaler_mean": [float(x) for x in fit_obj["sc_c18"].mean_],
            "core18_scaler_scale": [float(x) for x in fit_obj["sc_c18"].scale_],
            "core18_coef": [float(x) for x in fit_obj["mod_c18"].coef_],
            "core18_intercept": float(fit_obj["mod_c18"].intercept_),
            "hetero_scaler_mean": [float(x) for x in fit_obj["sc_h"].mean_],
            "hetero_scaler_scale": [float(x) for x in fit_obj["sc_h"].scale_],
            "hetero_log_s0": float(fit_obj["th_het"][0]),
            "hetero_gamma": [float(x) for x in fit_obj["th_het"][1:]],
        },
        "evaluation_summary": {
            "val": summary["splits"].get(f"Val ({VAL_START}..2026-02-22)", {}).get("v12_pure"),
            "holdout26_boxed": summary["splits"]
            .get(f"Holdout26 Full-Boxed ({HOLDOUT_START}..2026-06-30)", {})
            .get("v12_pure"),
            "s27_all": summary["splits"].get(f"S27 All ({S27_START}..2026-12-05)", {}).get("v12_pure"),
        },
    }
    payload["artifact_hash"] = compute_artifact_hash(payload)
    ARTIFACT_PURE_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Exported research artifact -> {ARTIFACT_PURE_PATH} (hash={payload['artifact_hash'][:16]}...)",
        flush=True,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = pickle.loads(CACHE_PATH.read_bytes())
    rows: list[dict[str, Any]] = payload["rows"]

    tr_rows = [r for r in rows if r["date"] < VAL_START]
    va_rows = [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26_rows = [r for r in rows if HOLDOUT_START <= r["date"] < S27_START]
    h26_box_rows = [r for r in h26_rows if r["pure"]["player_usable"] > 0.5]
    s27_rows = [r for r in rows if r["date"] >= S27_START]
    s27_pm_rows = [r for r in s27_rows if r["market"]["live"].get("ha") is not None]

    fit_obj = _train_oof_models(tr_rows)
    tr_preds = _predict_pure_models(tr_rows, fit_obj)
    va_preds = _predict_pure_models(va_rows, fit_obj)
    h26_preds = _predict_pure_models(h26_rows, fit_obj)
    h26_box_preds = _predict_pure_models(h26_box_rows, fit_obj)
    s27_preds = _predict_pure_models(s27_rows, fit_obj)
    s27_pm_preds = _predict_pure_models(s27_pm_rows, fit_obj)

    anchor_fit = _fit_anchor_fusion(tr_rows, tr_preds)

    summary: dict[str, Any] = {"splits": {}, "pm_windows": {}, "bootstraps": {}}
    pure_models = (
        "home_only",
        "warm_elo",
        "P1_player_c9",
        "Core18_cdf",
        "v12_pure_const",
        "v12_pure",
        "v12_pure_t12",
        "P_full48_cdf",
        "P_gbdt_direct",
    )

    lines: list[str] = [
        "# NBA Moneyline `nba-ml-v12` Research & Backtest Report",
        "",
        "Strictly walk-forward & PIT-clean (`Train < 2025-11-03` fits only). `v12_pure` combines a 50/50 multi-horizon `Player+C9` & `Core18` margin ensemble with a 4-parameter Train-OOF heteroskedastic Normal CDF (`ZERO` market inputs). Percentages and cents only (zero American odds).",
        "",
        "## 1. Pure-Basketball Accuracy Comparison (ZERO market/odds inputs)",
        "",
    ]

    for sp_name, sp_rows, sp_preds in [
        (f"Val ({VAL_START}..2026-02-22)", va_rows, va_preds),
        (f"Holdout26 All ({HOLDOUT_START}..2026-06-30)", h26_rows, h26_preds),
        (f"Holdout26 Full-Boxed ({HOLDOUT_START}..2026-06-30)", h26_box_rows, h26_box_preds),
        (f"S27 All ({S27_START}..2026-12-05)", s27_rows, s27_preds),
    ]:
        keep = [
            i
            for i, r in enumerate(sp_rows)
            if r["baselines"]["v5"] is not None and r["baselines"]["v11"] is not None
        ]
        y = np.array([sp_rows[i]["y"] for i in keep], dtype=float)
        dts = [sp_rows[i]["date"] for i in keep]
        p_v5 = np.array([sp_rows[i]["baselines"]["v5"] for i in keep], dtype=float)
        p_v11 = np.array([sp_rows[i]["baselines"]["v11"] for i in keep], dtype=float)
        p_v51 = np.array([sp_rows[i]["baselines"]["v51"] for i in keep], dtype=float)

        print(f"\n=== {sp_name} (paired n={len(keep)}) ===", flush=True)
        lines.extend(
            [
                f"### {sp_name} (paired `n={len(keep)}`)",
                "",
                "| Model | WC % | Brier | Log Loss | ECE | Cal Slope | Mean P |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        sp_dict: dict[str, Any] = {}
        eval_list: list[tuple[str, np.ndarray]] = [
            ("v5 (champ)", p_v5),
            ("v11 (chal)", p_v11),
            ("v5.1 (chal)", p_v51),
        ]
        for mk in pure_models:
            eval_list.append((mk, sp_preds[mk][keep]))

        for lbl, pp in eval_list:
            ev = _eval_probs(y, pp)
            sp_dict[lbl] = ev
            print(
                f"  {lbl:16s}: WC={ev['wc'] * 100:.2f}% Brier={ev['brier']:.4f} LL={ev['ll']:.4f} ECE={ev['ece']:.4f} Slope={ev['slope']:.3f}"
            )
            lines.append(
                f"| `{lbl}` | {ev['wc'] * 100:.2f}% | {ev['brier']:.4f} | {ev['ll']:.4f} | {ev['ece']:.4f} | {ev['slope']:.3f} | {ev['mean_p'] * 100:.1f}% |"
            )

        open_idx = [i for i in keep if sp_rows[i]["market"]["hist"].get("open_ml_prob") is not None]
        if open_idx:
            y_op = np.array([sp_rows[i]["y"] for i in open_idx], dtype=float)
            p_op = np.array([sp_rows[i]["market"]["hist"]["open_ml_prob"] for i in open_idx], dtype=float)
            p_pure_op = sp_preds["v12_pure"][open_idx]
            p_v5_op = np.array([sp_rows[i]["baselines"]["v5"] for i in open_idx], dtype=float)
            lp_blend = (1.0 - anchor_fit["w_pure"]) * logit(np.clip(p_op, 1e-4, 1.0 - 1e-4)) + anchor_fit[
                "w_pure"
            ] * logit(np.clip(p_pure_op, 1e-4, 1.0 - 1e-4))
            p_bl_op = expit(lp_blend)
            ev_op, ev_bl = _eval_probs(y_op, p_op), _eval_probs(y_op, p_bl_op)
            ev_pu, ev_v5o = _eval_probs(y_op, p_pure_op), _eval_probs(y_op, p_v5_op)
            print(
                f"  [Open ML n={len(open_idx)}] open_ml: Br={ev_op['brier']:.4f} LL={ev_op['ll']:.4f} | "
                f"v5: Br={ev_v5o['brier']:.4f} LL={ev_v5o['ll']:.4f} | "
                f"v12_pure: Br={ev_pu['brier']:.4f} LL={ev_pu['ll']:.4f} | open+v12_pure: Br={ev_bl['brier']:.4f} LL={ev_bl['ll']:.4f}"
            )
            sp_dict["open_ml_compare"] = {
                "n": len(open_idx),
                "open_ml": ev_op,
                "v5": ev_v5o,
                "v12_pure": ev_pu,
                "open_plus_v12_pure": ev_bl,
            }

        bs_v5 = _paired_date_bootstrap(dts, y, sp_preds["v12_pure"][keep], p_v5)
        bs_v11 = _paired_date_bootstrap(dts, y, sp_preds["v12_pure"][keep], p_v11)
        summary["splits"][sp_name] = sp_dict
        summary["bootstraps"][sp_name] = {"vs_v5": bs_v5, "vs_v11": bs_v11}
        lines.extend(
            [
                "",
                (
                    f"- `v12_pure` minus `v5` [95% date-block CI]: WC `{bs_v5['wc_diff'][0] * 100:+.2f}%` "
                    f"`[{bs_v5['wc_diff'][1] * 100:+.2f}%, {bs_v5['wc_diff'][2] * 100:+.2f}%]`, "
                    f"Brier `{bs_v5['brier_diff'][0]:+.4f}` `[{bs_v5['brier_diff'][1]:+.4f}, {bs_v5['brier_diff'][2]:+.4f}]`, "
                    f"Log Loss `{bs_v5['ll_diff'][0]:+.4f}` `[{bs_v5['ll_diff'][1]:+.4f}, {bs_v5['ll_diff'][2]:+.4f}]`"
                ),
                (
                    f"- `v12_pure` minus `v11` [95% date-block CI]: WC `{bs_v11['wc_diff'][0] * 100:+.2f}%` "
                    f"`[{bs_v11['wc_diff'][1] * 100:+.2f}%, {bs_v11['wc_diff'][2] * 100:+.2f}%]`, "
                    f"Brier `{bs_v11['brier_diff'][0]:+.4f}` `[{bs_v11['brier_diff'][1]:+.4f}, {bs_v11['brier_diff'][2]:+.4f}]`, "
                    f"Log Loss `{bs_v11['ll_diff'][0]:+.4f}` `[{bs_v11['ll_diff'][1]:+.4f}, {bs_v11['ll_diff'][2]:+.4f}]`"
                ),
                "",
            ]
        )

    rmse_va = float(
        np.sqrt(np.mean((va_preds["mu_v12_pure"] - np.array([r["margin"] for r in va_rows])) ** 2))
    )
    rmse_s27 = float(
        np.sqrt(np.mean((s27_preds["mu_v12_pure"] - np.array([r["margin"] for r in s27_rows])) ** 2))
    )
    print(f"\nPure-Basketball Margin RMSE (`v12_pure`): Val={rmse_va:.3f}, S27={rmse_s27:.3f}", flush=True)

    # Tier 2: Same-Game Polymarket ML Comparison Across Windows
    last_pm_date = date.fromisoformat(max(r["date"] for r in s27_pm_rows))
    full_s27_dict = _build_full_s27_probs(s27_pm_rows, s27_pm_preds["v12_pure"], anchor_fit)
    pm_mid_arr = np.array([r["market"]["live"]["pm_mid"] for r in s27_pm_rows], dtype=float)
    pm_v5_arr = np.array([r["baselines"]["v5"] for r in s27_pm_rows], dtype=float)
    pm_v11_arr = np.array([r["baselines"]["v11"] for r in s27_pm_rows], dtype=float)
    pm_v51_arr = np.array([r["baselines"]["v51"] for r in s27_pm_rows], dtype=float)

    windows = [
        (
            "3d",
            [
                i
                for i, r in enumerate(s27_pm_rows)
                if date.fromisoformat(r["date"]) >= last_pm_date - timedelta(days=2)
            ],
        ),
        (
            "5d",
            [
                i
                for i, r in enumerate(s27_pm_rows)
                if date.fromisoformat(r["date"]) >= last_pm_date - timedelta(days=4)
            ],
        ),
        (
            "7d",
            [
                i
                for i, r in enumerate(s27_pm_rows)
                if date.fromisoformat(r["date"]) >= last_pm_date - timedelta(days=6)
            ],
        ),
        (
            "15d",
            [
                i
                for i, r in enumerate(s27_pm_rows)
                if date.fromisoformat(r["date"]) >= last_pm_date - timedelta(days=14)
            ],
        ),
        (
            "30d",
            [
                i
                for i, r in enumerate(s27_pm_rows)
                if date.fromisoformat(r["date"]) >= last_pm_date - timedelta(days=29)
            ],
        ),
        ("Pre-12/04", [i for i, r in enumerate(s27_pm_rows) if r["date"] < "2026-12-04"]),
        (
            "Live ESPN",
            [i for i, r in enumerate(s27_pm_rows) if r["market"]["live"].get("p_espn_ml") is not None],
        ),
        ("Full", list(range(len(s27_pm_rows)))),
    ]

    lines.extend(
        [
            "## 2. 2026-27 Same-Game Polymarket ML Comparison (`3d`, `5d`, `7d`, `15d`, `30d`, `Pre-12/04`, `Live ESPN`, `Full`)",
            "",
            (
                f"Paired PM ML cohort: `n={len(s27_pm_rows)}` settled games "
                f"(pure margin RMSE: Val `{rmse_va:.3f}`, S27 `{rmse_s27:.3f}`). "
                "Trading assumes 1U flat at ask with Polymarket US `6% * p * (1 - p)` taker fee."
            ),
            "",
        ]
    )

    cand_map: list[tuple[str, np.ndarray, float, bool]] = [
        ("v5 (net>=0%)", pm_v5_arr, 0.00, False),
        ("v5 (net>=2%)", pm_v5_arr, 0.02, False),
        ("v11 (net>=0%)", pm_v11_arr, 0.00, False),
        ("v51 (net>=0%)", pm_v51_arr, 0.00, False),
        ("v12_pure (net>=0%)", s27_pm_preds["v12_pure"], 0.00, False),
        ("v12_pure (net>=2%)", s27_pm_preds["v12_pure"], 0.02, False),
        ("v12_pure (net>=3%+drift)", s27_pm_preds["v12_pure"], 0.03, True),
        ("v12_anchored (net>=0%)", full_s27_dict["v12_anchored"], 0.00, False),
        ("v12_anchored (net>=2%)", full_s27_dict["v12_anchored"], 0.02, False),
        ("v12_full (net>=0%)", full_s27_dict["v12_full"], 0.00, False),
        ("v12_full (net>=1.5%)", full_s27_dict["v12_full"], 0.015, True),
        ("v12_full (net>=2.5%)", full_s27_dict["v12_full"], 0.025, True),
    ]

    for wname, widx in windows:
        wrows = [s27_pm_rows[i] for i in widx]
        wy = np.array([r["y"] for r in wrows], dtype=float)
        lines.extend(
            [
                f"### {wname} (`n={len(wrows)}`)",
                "",
                "**Full-Slate Probability Accuracy:**",
                "",
                "| Model | WC % | Brier | Log Loss |",
                "|---|---:|---:|---:|",
            ]
        )
        acc_w: dict[str, Any] = {}
        for aname, arr in [
            ("v5", pm_v5_arr),
            ("v11", pm_v11_arr),
            ("v5.1", pm_v51_arr),
            ("pm_mid", pm_mid_arr),
            ("v12_pure", s27_pm_preds["v12_pure"]),
            ("v12_anchored", full_s27_dict["v12_anchored"]),
            ("v12_full", full_s27_dict["v12_full"]),
        ]:
            ev = _eval_probs(wy, arr[widx])
            acc_w[aname] = ev
            lines.append(f"| `{aname}` | {ev['wc'] * 100:.2f}% | {ev['brier']:.4f} | {ev['ll']:.4f} |")

        lines.extend(
            [
                "",
                "**Polymarket ML Execution PnL:**",
                "",
                "| Strategy | Bets | W-L | Win% | Gross | Net (6% fee) | Net ROI |",
                "|---|---:|---|---:|---:|---:|---:|",
            ]
        )
        trd_w: dict[str, Any] = {}
        print(f"\n=== Window {wname} (n={len(wrows)}) ===", flush=True)
        for aname in ("v5", "v11", "pm_mid", "v12_pure", "v12_anchored", "v12_full"):
            ev = acc_w[aname]
            print(f"  ACC {aname:12s}: WC={ev['wc'] * 100:.2f}% Brier={ev['brier']:.4f} LL={ev['ll']:.4f}")
        for cname, arr, thr, dg in cand_map:
            tr_res = _evaluate_pm_trades(wrows, arr[widx], min_net_edge=thr, require_drift_agree=dg)
            trd_w[cname] = tr_res
            lines.append(
                f"| `{cname}` | {tr_res['bets']} | {tr_res['wins']}-{tr_res['losses']} | "
                f"{tr_res['win_pct'] * 100:.1f}% | {tr_res['gross']:+.2f}U | {tr_res['net']:+.2f}U | {tr_res['roi'] * 100:+.1f}% |"
            )
            if wname in ("30d", "Live ESPN", "Pre-12/04", "Full"):
                print(
                    f"  TRD {cname:24s}: bets={tr_res['bets']:3d} W={tr_res['wins']:3d} ({tr_res['win_pct'] * 100:5.1f}%) "
                    f"gross={tr_res['gross']:+6.2f}U net={tr_res['net']:+6.2f}U ROI={tr_res['roi'] * 100:+6.1f}%"
                )
        lines.append("")
        summary["pm_windows"][wname] = {"acc": acc_w, "trades": trd_w}

    lines.extend(["## 3. Probability Band Calibration (`Val + S27` Combined, `v5` vs `v12_pure`)", ""])
    lines.append(
        "| Band | `v5` n | `v5` Pred | `v5` Actual | `v12_pure` n | `v12_pure` Pred | `v12_pure` Actual |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    comb_rows = va_rows + s27_rows
    comb_preds = np.concatenate([va_preds["v12_pure"], s27_preds["v12_pure"]])
    comb_v5 = np.array([r["baselines"]["v5"] for r in comb_rows], dtype=float)
    comb_y = np.array([r["y"] for r in comb_rows], dtype=float)
    for lo, hi, lbl in [
        (0.0, 0.25, "0–25%"),
        (0.25, 0.40, "25–40%"),
        (0.40, 0.60, "40–60%"),
        (0.60, 0.75, "60–75%"),
        (0.75, 1.01, "75–100%"),
    ]:
        m5 = (comb_v5 >= lo) & (comb_v5 < hi)
        m12 = (comb_preds >= lo) & (comb_preds < hi)
        lines.append(
            f"| {lbl} | {int(np.sum(m5))} | {np.mean(comb_v5[m5]) * 100 if np.any(m5) else 0:.1f}% | {np.mean(comb_y[m5]) * 100 if np.any(m5) else 0:.1f}% | "
            f"{int(np.sum(m12))} | {np.mean(comb_preds[m12]) * 100 if np.any(m12) else 0:.1f}% | {np.mean(comb_y[m12]) * 100 if np.any(m12) else 0:.1f}% |"
        )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _export_research_artifact(fit_obj, summary)
    print(f"\nWrote report -> {REPORT_PATH}\nWrote summary -> {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
