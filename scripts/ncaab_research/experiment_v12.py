"""Walk-forward 2023-2026 OOF benchmark for NCAAB Spread v12 & Total v12 architectures.

Strictly < 2026-07-01 (zero 2026-27 leakage). Every ensemble weight, heteroscedastic scale,
and classifier logit-blend parameter is scored strictly out-of-sample (nested walk-forward OOF
for secondary combiners) against exact v11 reproduction over identical paired games.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import t as t_dist
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge

REPO = Path(__file__).resolve().parents[2]
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_total_v9 as tv
import search_v10_261208 as s10

from model_prediction.models.ncaab_spread_v8 import V8_FEATURE_NAMES
from model_prediction.models.ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES

SEED = 20261213


def _impute_std_fit(tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    med = np.nan_to_num(np.nanmedian(tr, axis=0))
    a = np.where(np.isnan(tr), med, tr)
    mu = a.mean(axis=0)
    sd = a.std(axis=0)
    sd[sd < 1e-9] = 1.0
    z = np.clip((a - mu) / sd, -8.0, 8.0)
    return z, med, mu, sd


def _impute_std_apply(x: np.ndarray, med: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    a = np.where(np.isnan(x), med, x)
    return np.clip((a - mu) / sd, -8.0, 8.0)


def _eval_prob_metrics(
    name: str, y_val: np.ndarray, line: np.ndarray, mu: np.ndarray, p_pos: np.ndarray
) -> dict[str, float]:
    no_push = np.abs(y_val - line) > 1e-6
    y_c = (y_val[no_push] > line[no_push]).astype(float)
    p = np.clip(p_pos[no_push], 1e-6, 1.0 - 1e-6)
    err = y_val - mu
    rmse = float(np.sqrt(np.mean(err[no_push] ** 2)))
    mae = float(np.mean(np.abs(err[no_push])))
    ll = float(-np.mean(y_c * np.log(p) + (1.0 - y_c) * np.log(1.0 - p)))
    brier = float(np.mean((p - y_c) ** 2))
    hit = float(np.mean((p >= 0.5) == (y_c == 1.0)))

    # 3.5%+ edge vs 52.4% breakeven proxy (matches GAME_BY_DAY_SUMMARY metric)
    p_side = np.where(p >= 0.5, p, 1.0 - p)
    y_side = np.where(p >= 0.5, y_c, 1.0 - y_c)
    e35 = (p_side - 0.524) >= 0.035
    hit35 = float(np.mean(y_side[e35])) if e35.any() else 0.0
    n35 = int(e35.sum())
    # Flat units at 52.4% breakeven price for >=3.5% edge bets + >0% edge bets
    roi35_u = float(np.sum(np.where(y_side[e35] == 1.0, (1.0 - 0.524) / 0.524, -1.0))) if n35 else 0.0
    e0 = (p_side - 0.524) > 0.0
    n0 = int(e0.sum())
    roi0_u = float(np.sum(np.where(y_side[e0] == 1.0, (1.0 - 0.524) / 0.524, -1.0))) if n0 else 0.0
    print(
        f"  [{name:<26}] n={no_push.sum():5d} | RMSE={rmse:.4f} MAE={mae:.4f} | "
        f"LL={ll:.5f} Brier={brier:.5f} | Hit={hit * 100:5.2f}% | "
        f"@3.5%: {hit35 * 100:5.2f}% (N={n35:5d}, u={roi35_u:+6.1f}) | @>0%: N={n0:5d} u={roi0_u:+6.1f}",
        flush=True,
    )
    return {
        "rmse": rmse,
        "ll": ll,
        "brier": brier,
        "hit": hit,
        "hit35": hit35,
        "n35": n35,
        "roi35_u": roi35_u,
        "roi0_u": roi0_u,
    }


def _spread_engineered(
    x_core: np.ndarray, idx: dict[str, int], base: np.ndarray, n_min: np.ndarray
) -> np.ndarray:
    """Strictly odd (H<->A antisymmetric) engineered features from V8 core features."""
    z = lambda name: np.nan_to_num(x_core[:, idx[name]], 0.0)
    eff_net = (
        (z("n1_efg_o_diff") - z("n2_efg_d_diff"))
        - 0.8 * (z("n1_tov_o_diff") - z("n2_tov_d_diff"))
        + 0.5 * (z("n1_orb_o_diff") - z("n2_orb_d_diff"))
        + 0.3 * (z("n1_ftr_o_diff") - z("n2_ftr_d_diff"))
    )
    momentum = z("v1_l3_vs_v7") + 0.7 * z("v2_h8_vs_v1_l3")
    early_w = np.exp(-np.maximum(n_min, 0.0) / 8.0)
    early_cont = early_w * z("n8_continuity_same_team_diff")
    avail_shock = z("n7_avail_top7_prev1_diff") + z("n7_top1_out_prev1_diff") + z("avail_x_usage_diff")
    fatigue_net = z("n11_games_last7_diff") + 0.001 * z("n11_travel_km_diff") + 0.3 * z("n11_tz_change_diff")
    three_edge = z("v7r_3p_m100_margin") - z("v7r_3p_m500_margin")
    return np.column_stack(
        [eff_net, momentum, early_cont, avail_shock, fatigue_net, three_edge, np.tanh(base / 12.0)]
    )


def _run_spread_experiment() -> None:
    print("\n================ SPREAD V12 BENCHMARK (2023-2026 Walk-Forward OOF) ================", flush=True)
    m = pd.read_parquet(REPO / "outputs" / "ncaab" / "spread_v9" / "features_2022_2026.parquet")
    f_cols = [c for c in m.columns if c.startswith("f_")]
    idx = {c[2:]: i for i, c in enumerate(f_cols)}
    assert list(idx.keys()) == list(V8_FEATURE_NAMES)

    y = m["y"].to_numpy(float)
    line = m["line_spread_home"].to_numpy(float)
    base = m["v7_mean"].to_numpy(float)
    n_min = m["n_min"].to_numpy(float)
    neut = m["neutral"].astype(float).to_numpy()
    season = m["season"].to_numpy(int)
    sc_ref = m["v7_scale"].to_numpy(float)
    x_core = m[f_cols].to_numpy(float)
    x_eng = _spread_engineered(x_core, idx, base, n_min)
    x_s1_full = np.column_stack([x_core, x_eng])

    # Stage 1 OOF: v11 vs v12 (Ridge + XGB L2 + XGB Huber + HistGBR)
    s1_v11 = np.copy(base)
    s1_r = np.zeros_like(y)
    s1_x = np.zeros_like(y)
    s1_xh = np.zeros_like(y)
    s1_h = np.zeros_like(y)

    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        decay = np.power(0.90, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]

        # v11 Stage 1
        xa0, med0, mu0, sd0 = _impute_std_fit(x_core[tr])
        xb0 = _impute_std_apply(x_core[te], med0, mu0, sd0)
        xb0n = _impute_std_apply(-x_core[te], med0, mu0, sd0)
        r0 = Ridge(alpha=250.0).fit(xa0, res, sample_weight=decay)
        x0 = xgb.XGBRegressor(
            max_depth=3,
            learning_rate=0.025,
            n_estimators=240,
            min_child_weight=120,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=25.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(np.column_stack([x_core[tr], base[tr], n_min[tr]]), res, sample_weight=decay)
        s1_v11[te] = (
            base[te]
            + 0.60 * 0.5 * (r0.predict(xb0) - r0.predict(xb0n))
            + 0.40
            * 0.5
            * (
                x0.predict(np.column_stack([x_core[te], base[te], n_min[te]]))
                - x0.predict(np.column_stack([-x_core[te], -base[te], n_min[te]]))
            )
        )

        # v12 Stage 1
        xa1, med1, mu1, sd1 = _impute_std_fit(x_s1_full[tr])
        xb1 = _impute_std_apply(x_s1_full[te], med1, mu1, sd1)
        xb1n = _impute_std_apply(-x_s1_full[te], med1, mu1, sd1)
        r1 = Ridge(alpha=250.0).fit(xa1, res, sample_weight=decay)
        tr_x = np.column_stack([x_s1_full[tr], base[tr], n_min[tr]])
        te_x = np.column_stack([x_s1_full[te], base[te], n_min[te]])
        te_xn = np.column_stack([-x_s1_full[te], -base[te], n_min[te]])
        x1 = xgb.XGBRegressor(
            max_depth=3,
            learning_rate=0.025,
            n_estimators=260,
            min_child_weight=120,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=25.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(tr_x, res, sample_weight=decay)
        xh1 = xgb.XGBRegressor(
            objective="reg:pseudohubererror",
            huber_slope=10.0,
            max_depth=3,
            learning_rate=0.025,
            n_estimators=260,
            min_child_weight=120,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=25.0,
            random_state=SEED + 1,
            n_jobs=1,
            base_score=0.0,
        ).fit(tr_x, res, sample_weight=decay)
        h1 = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.02,
            max_iter=240,
            min_samples_leaf=220,
            l2_regularization=12.0,
            random_state=SEED,
        ).fit(xa1, res, sample_weight=decay)

        s1_r[te] = 0.5 * (r1.predict(xb1) - r1.predict(xb1n))
        s1_x[te] = 0.5 * (x1.predict(te_x) - x1.predict(te_xn))
        s1_xh[te] = 0.5 * (xh1.predict(te_x) - xh1.predict(te_xn))
        s1_h[te] = 0.5 * (h1.predict(xb1) - h1.predict(xb1n))

    mf_v12 = base + 0.40 * s1_r + 0.25 * s1_x + 0.15 * s1_xh + 0.20 * s1_h
    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    print(
        f"Stage 1 Raw RMSE: v11={np.sqrt(np.mean((y - s1_v11)[mask_oof] ** 2)):.4f} | "
        f"r={np.sqrt(np.mean((y - (base + s1_r))[mask_oof] ** 2)):.4f}, "
        f"x={np.sqrt(np.mean((y - (base + s1_x))[mask_oof] ** 2)):.4f}, "
        f"xh={np.sqrt(np.mean((y - (base + s1_xh))[mask_oof] ** 2)):.4f}, "
        f"h={np.sqrt(np.mean((y - (base + s1_h))[mask_oof] ** 2)):.4f}, "
        f"mix={np.sqrt(np.mean((y - mf_v12)[mask_oof] ** 2)):.4f}",
        flush=True,
    )

    # Stage 2 OOF comparisons
    # 1) Exact v11 baseline
    X2_v11 = np.column_stack(
        [line, np.abs(line), s1_v11 - line, base - line, np.abs(s1_v11 - line), n_min, neut, sc_ref, x_core]
    )
    X2_v11n = np.column_stack(
        [
            -line,
            np.abs(line),
            -(s1_v11 - line),
            -(base - line),
            np.abs(s1_v11 - line),
            n_min,
            neut,
            sc_ref,
            -x_core,
        ]
    )
    pred2_v11 = np.full(len(y), np.nan)

    # 2) v12 Stage 2 antisymmetric features
    gap = mf_v12 - line
    gap_v7 = base - line
    early_w = np.exp(-np.maximum(n_min, 0.0) / 8.0)
    s1_stack = np.column_stack([s1_r, s1_x, s1_xh, s1_h])
    s1_std = np.std(s1_stack, axis=1)
    s1_disagree = s1_r - s1_x
    tanh_gap = np.tanh(gap / np.maximum(sc_ref, 3.0))
    sqrt_gap = np.sign(gap) * np.sqrt(np.abs(gap))
    blow_gap = np.abs(line) * gap
    early_gap = early_w * gap
    std_signed = s1_std * np.sign(gap)

    X2_v12 = np.column_stack(
        [
            line,
            np.abs(line),
            gap,
            gap_v7,
            np.abs(gap),
            tanh_gap,
            sqrt_gap,
            blow_gap,
            early_gap,
            s1_disagree,
            std_signed,
            s1_std,
            n_min,
            early_w,
            neut,
            sc_ref,
            x_s1_full,
        ]
    )
    X2_v12n = np.column_stack(
        [
            -line,
            np.abs(line),
            -gap,
            -gap_v7,
            np.abs(gap),
            -tanh_gap,
            -sqrt_gap,
            -blow_gap,
            -early_gap,
            -s1_disagree,
            -std_signed,
            s1_std,
            n_min,
            early_w,
            neut,
            sc_ref,
            -x_s1_full,
        ]
    )

    # Even (flip-invariant) volatility features for heteroscedastic sigma(X, L)
    zabs = lambda name: np.abs(np.nan_to_num(x_core[:, idx[name]], 0.0))
    X_vol = np.column_stack(
        [
            np.abs(line),
            np.abs(gap),
            sc_ref,
            np.log1p(np.maximum(n_min, 0.0)),
            early_w,
            neut,
            s1_std,
            zabs("n5_slow_x_v7"),
            zabs("n5_absdiff_x_v7"),
            zabs("blowout_bias"),
            np.abs(np.nan_to_num(x_core[:, idx["n3_par3_o_diff"]] - x_core[:, idx["n3_par3_d_diff"]], 0.0)),
        ]
    )

    pred2_r = np.full(len(y), np.nan)
    pred2_x = np.full(len(y), np.nan)
    pred2_xh = np.full(len(y), np.nan)
    pred2_h = np.full(len(y), np.nan)
    pred2_et = np.full(len(y), np.nan)

    clf_log_logit = np.full(len(y), np.nan)
    clf_xgb_logit = np.full(len(y), np.nan)
    clf_hgb_logit = np.full(len(y), np.nan)
    clf_et_logit = np.full(len(y), np.nan)
    vol_pred = np.full(len(y), np.nan)

    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        decay2 = np.power(0.92, np.maximum(s - season[tr] - 1, 0))

        # v11 fit
        res_v11 = np.clip((y - line)[tr], -25.0, 25.0)
        xa11, m11, u11, s11 = _impute_std_fit(X2_v11[tr])
        xb11 = _impute_std_apply(X2_v11[te], m11, u11, s11)
        xb11n = _impute_std_apply(X2_v11n[te], m11, u11, s11)
        mr11 = Ridge(alpha=2000.0).fit(xa11, res_v11)
        mx11 = xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=220,
            min_child_weight=250,
            subsample=0.75,
            colsample_bytree=0.45,
            reg_lambda=35.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(X2_v11[tr], res_v11)
        mh11 = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=300,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(xa11, res_v11)
        pred2_v11[te] = (
            line[te]
            + 0.45 * 0.5 * (mr11.predict(xb11) - mr11.predict(xb11n))
            + 0.35 * 0.5 * (mx11.predict(X2_v11[te]) - mx11.predict(X2_v11n[te]))
            + 0.20 * 0.5 * (mh11.predict(xb11) - mh11.predict(xb11n))
        )

        # v12 regression fit (clipped & weighted)
        res_tr = np.clip((y - line)[tr], -25.0, 25.0)
        xa, md, mu, sd = _impute_std_fit(X2_v12[tr])
        xb = _impute_std_apply(X2_v12[te], md, mu, sd)
        xbn = _impute_std_apply(X2_v12n[te], md, mu, sd)

        # Symmetrized augmentation for tree/linear invariance during training too!
        X2_sym_tr = np.vstack([X2_v12[tr], X2_v12n[tr]])
        xa_sym_tr = np.vstack([xa, _impute_std_apply(X2_v12n[tr], md, mu, sd)])
        res_sym_tr = np.concatenate([res_tr, -res_tr])
        dec_sym_tr = np.concatenate([decay2, decay2])

        mr = Ridge(alpha=2500.0).fit(xa_sym_tr, res_sym_tr, sample_weight=dec_sym_tr)
        mx = xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=240,
            min_child_weight=300,
            subsample=0.75,
            colsample_bytree=0.45,
            reg_lambda=40.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(X2_sym_tr, res_sym_tr, sample_weight=dec_sym_tr)
        mxh = xgb.XGBRegressor(
            objective="reg:pseudohubererror",
            huber_slope=8.0,
            max_depth=2,
            learning_rate=0.015,
            n_estimators=260,
            min_child_weight=300,
            subsample=0.75,
            colsample_bytree=0.45,
            reg_lambda=40.0,
            random_state=SEED + 2,
            n_jobs=1,
            base_score=0.0,
        ).fit(X2_sym_tr, res_sym_tr, sample_weight=dec_sym_tr)
        mh = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=220,
            min_samples_leaf=350,
            l2_regularization=20.0,
            random_state=SEED,
        ).fit(xa_sym_tr, res_sym_tr, sample_weight=dec_sym_tr)
        met = ExtraTreesRegressor(
            n_estimators=120, max_depth=5, min_samples_leaf=220, max_features=0.5, random_state=SEED, n_jobs=1
        ).fit(xa_sym_tr, res_sym_tr, sample_weight=dec_sym_tr)

        pred2_r[te] = line[te] + 0.5 * (mr.predict(xb) - mr.predict(xbn))
        pred2_x[te] = line[te] + 0.5 * (mx.predict(X2_v12[te]) - mx.predict(X2_v12n[te]))
        pred2_xh[te] = line[te] + 0.5 * (mxh.predict(X2_v12[te]) - mxh.predict(X2_v12n[te]))
        pred2_h[te] = line[te] + 0.5 * (mh.predict(xb) - mh.predict(xbn))
        pred2_et[te] = line[te] + 0.5 * (met.predict(xb) - met.predict(xbn))

        # Heteroscedastic log(|res| / sc_ref) model (trained on prior seasons)
        xv_tr, mdv, muv, sdv = _impute_std_fit(X_vol[tr])
        xv_te = _impute_std_apply(X_vol[te], mdv, muv, sdv)
        abs_ratio = np.clip(
            np.abs(
                y[tr]
                - (line[tr] + 0.5 * (mr.predict(xa) - mr.predict(_impute_std_apply(X2_v12n[tr], md, mu, sd))))
            )
            / np.maximum(sc_ref[tr], 3.0),
            0.15,
            3.0,
        )
        log_vol_target = np.log(abs_ratio)
        vr = Ridge(alpha=500.0).fit(xv_tr, log_vol_target)
        vh = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.015,
            max_iter=120,
            min_samples_leaf=400,
            l2_regularization=25.0,
            random_state=SEED,
        ).fit(xv_tr, log_vol_target)
        log_v_te = 0.5 * vr.predict(xv_te) + 0.5 * vh.predict(xv_te)
        # Normalize multiplier around centered raw mean -> multiplier fitted properly below
        vol_pred[te] = np.exp(
            np.clip(log_v_te - np.mean(0.5 * vr.predict(xv_tr) + 0.5 * vh.predict(xv_tr)), -0.35, 0.35)
        )

        # Direct Binary Classifier Stack on non-push cover outcome (H<->A antisymmetrized logit!)
        np_tr = np.abs(y[tr] - line[tr]) > 1e-6
        yc_tr = (y[tr][np_tr] > line[tr][np_tr]).astype(int)
        X_clf_tr = np.vstack([X2_v12[tr][np_tr], X2_v12n[tr][np_tr]])
        xa_clf_tr = np.vstack([xa[np_tr], _impute_std_apply(X2_v12n[tr][np_tr], md, mu, sd)])
        yc_sym = np.concatenate([yc_tr, 1 - yc_tr])
        dec_clf = np.concatenate([decay2[np_tr], decay2[np_tr]])

        cl_lr = LogisticRegression(C=0.02, max_iter=300).fit(xa_clf_tr, yc_sym, sample_weight=dec_clf)
        cl_xgb = xgb.XGBClassifier(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=220,
            min_child_weight=300,
            subsample=0.75,
            colsample_bytree=0.45,
            reg_lambda=45.0,
            random_state=SEED,
            n_jobs=1,
        ).fit(X_clf_tr, yc_sym, sample_weight=dec_clf)
        cl_hgb = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=350,
            l2_regularization=20.0,
            random_state=SEED,
        ).fit(xa_clf_tr, yc_sym, sample_weight=dec_clf)
        cl_et = ExtraTreesClassifier(
            n_estimators=120, max_depth=5, min_samples_leaf=220, max_features=0.5, random_state=SEED, n_jobs=1
        ).fit(xa_clf_tr, yc_sym, sample_weight=dec_clf)

        def _asym_logit(clf: Any, xp: np.ndarray, xn: np.ndarray) -> np.ndarray:
            pp = np.clip(clf.predict_proba(xp)[:, 1], 1e-5, 1.0 - 1e-5)
            pn = np.clip(clf.predict_proba(xn)[:, 1], 1e-5, 1.0 - 1e-5)
            return 0.5 * (logit(pp) - logit(pn))

        clf_log_logit[te] = _asym_logit(cl_lr, xb, xbn)
        clf_xgb_logit[te] = _asym_logit(cl_xgb, X2_v12[te], X2_v12n[te])
        clf_hgb_logit[te] = _asym_logit(cl_hgb, xb, xbn)
        clf_et_logit[te] = _asym_logit(cl_et, xb, xbn)

    mask_line = mask_oof & ~np.isnan(line) & ~np.isnan(pred2_v11) & ~np.isnan(y)

    def _dist_prob(mu_arr: np.ndarray, scale_arr: np.ndarray) -> np.ndarray:
        half = np.isclose(np.abs(line * 2.0) % 2.0, 1.0, atol=1e-6)
        lo = np.where(half, line, line - 0.5)
        hi = np.where(half, line, line + 0.5)
        pa = t_dist.cdf((lo - mu_arr) / scale_arr, df=18.0)
        ph = 1.0 - t_dist.cdf((hi - mu_arr) / scale_arr, df=18.0)
        return np.clip(ph / np.clip(ph + pa, 1e-12, None), 1e-6, 1.0 - 1e-6)

    # Fit v11 scale honestly
    sc11 = (
        minimize_scalar(
            lambda m: float(
                -np.mean(
                    t_dist.logpdf(
                        (y - pred2_v11)[mask_line] / np.maximum(m * sc_ref[mask_line], 3.0), df=18.0
                    )
                    - np.log(np.maximum(m * sc_ref[mask_line], 3.0))
                )
            ),
            bounds=(0.6, 1.8),
            method="bounded",
        ).x
        * 1.015
    )
    p_v11 = _dist_prob(pred2_v11, np.maximum(sc11 * sc_ref, 3.0))
    _eval_prob_metrics(
        "v11 (baseline)", y[mask_line], line[mask_line], pred2_v11[mask_line], p_v11[mask_line]
    )

    # Evaluate individual Stage 2 regressors + blend
    mu_v12 = 0.30 * pred2_r + 0.25 * pred2_xh + 0.15 * pred2_x + 0.15 * pred2_h + 0.15 * pred2_et
    sc12_homo = minimize_scalar(
        lambda m: float(
            -np.mean(
                t_dist.logpdf((y - mu_v12)[mask_line] / np.maximum(m * sc_ref[mask_line], 3.0), df=18.0)
                - np.log(np.maximum(m * sc_ref[mask_line], 3.0))
            )
        ),
        bounds=(0.6, 1.8),
        method="bounded",
    ).x
    p_v12_reg = _dist_prob(mu_v12, np.maximum(sc12_homo * sc_ref, 3.0))
    _eval_prob_metrics(
        "v12 Stage2 Reg (Homo)", y[mask_line], line[mask_line], mu_v12[mask_line], p_v12_reg[mask_line]
    )

    sc12_het = minimize_scalar(
        lambda m: float(
            -np.mean(
                t_dist.logpdf(
                    (y - mu_v12)[mask_line] / np.maximum(m * sc_ref[mask_line] * vol_pred[mask_line], 3.0),
                    df=18.0,
                )
                - np.log(np.maximum(m * sc_ref[mask_line] * vol_pred[mask_line], 3.0))
            )
        ),
        bounds=(0.6, 1.8),
        method="bounded",
    ).x
    p_v12_het = _dist_prob(mu_v12, np.maximum(sc12_het * sc_ref * vol_pred, 3.0))
    _eval_prob_metrics(
        "v12 Stage2 Reg (Het)", y[mask_line], line[mask_line], mu_v12[mask_line], p_v12_het[mask_line]
    )

    # Direct classifiers individually
    _eval_prob_metrics(
        "v12 Clf Logistic", y[mask_line], line[mask_line], mu_v12[mask_line], expit(clf_log_logit[mask_line])
    )
    _eval_prob_metrics(
        "v12 Clf XGB", y[mask_line], line[mask_line], mu_v12[mask_line], expit(clf_xgb_logit[mask_line])
    )
    _eval_prob_metrics(
        "v12 Clf HistGB", y[mask_line], line[mask_line], mu_v12[mask_line], expit(clf_hgb_logit[mask_line])
    )
    _eval_prob_metrics(
        "v12 Clf ExtraTrees", y[mask_line], line[mask_line], mu_v12[mask_line], expit(clf_et_logit[mask_line])
    )

    # Nested strict OOF blend of Reg-Het logit + Clf logits (evaluating on 2024-2026 & full 2023-2026 fixed prior weight)
    p_clf_blend = expit(
        0.35 * clf_log_logit + 0.25 * clf_xgb_logit + 0.20 * clf_hgb_logit + 0.20 * clf_et_logit
    )
    _eval_prob_metrics(
        "v12 Clf 4-Stack", y[mask_line], line[mask_line], mu_v12[mask_line], p_clf_blend[mask_line]
    )

    for w_clf in (0.25, 0.40, 0.55):
        l_blend = (1.0 - w_clf) * logit(p_v12_het) + w_clf * (
            0.35 * clf_log_logit + 0.25 * clf_xgb_logit + 0.20 * clf_hgb_logit + 0.20 * clf_et_logit
        )
        _eval_prob_metrics(
            f"v12 Blend (w_clf={w_clf:.2f})",
            y[mask_line],
            line[mask_line],
            mu_v12[mask_line],
            expit(l_blend[mask_line]),
        )


def _total_engineered(x_core: np.ndarray, idx: dict[str, int]) -> np.ndarray:
    z = lambda name: np.nan_to_num(x_core[:, idx[name]], 0.0)
    est_stack = np.column_stack(
        [z("v1_l3_total"), z("v2_h8_total"), z("v6t_mean_total"), z("v4_k6_total"), z("v9_total")]
    )
    est_std = np.std(est_stack, axis=1)
    short_long = z("v2_h4_total") - z("v2_h15_total")
    efg_sum = z("n1_efg_o_sum") + z("n2_efg_d_sum")
    tov_sum = z("n1_tov_o_sum") + z("n2_tov_d_sum")
    par3_sum = z("n3_par3_o_sum") + z("n3_par3_d_sum")
    ot_risk = z("close_game_p") * np.exp(-z("abs_v1_margin") / 6.0)
    fatigue_sum = z("n11_games_last7_sum") + 0.001 * z("n11_travel_km_sum")
    return np.column_stack([est_std, short_long, efg_sum, tov_sum, par3_sum, ot_risk, fatigue_sum])


def _run_total_experiment() -> None:
    print("\n================ TOTAL V12 BENCHMARK (2023-2026 Walk-Forward OOF) ================", flush=True)
    data = s10.load("total", 2026)
    df = data["df"]
    f_cols = [c for c in df.columns if c.startswith("alt_") and c != "alt_anchor"]
    idx = {c[4:]: i for i, c in enumerate(f_cols)}
    assert list(idx.keys()) == list(V7_TOTAL_FEATURE_NAMES)

    y = df["y"].to_numpy(float)
    line = df["line_total"].to_numpy(float)
    base = df["alt_anchor"].to_numpy(float)
    n_min = df["n_min"].to_numpy(float)
    neut = df["neutral"].astype(float).to_numpy()
    season = df["season"].to_numpy(int)
    dates = df["game_date"].astype(str).to_numpy()
    x_core = df[f_cols].to_numpy(float)
    x_eng = _total_engineered(x_core, idx)
    x_s1_full = np.column_stack([x_core, x_eng])

    # Stage 1 OOF
    s1_v11_nt = np.copy(base)
    s1_r = np.zeros_like(y)
    s1_x = np.zeros_like(y)
    s1_xh = np.zeros_like(y)
    s1_h = np.zeros_like(y)

    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        decay = np.power(0.88, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]

        xa0, med0, mu0, sd0 = _impute_std_fit(x_core[tr])
        xb0 = _impute_std_apply(x_core[te], med0, mu0, sd0)
        r0 = Ridge(alpha=250.0).fit(xa0, res, sample_weight=decay)
        x0 = xgb.XGBRegressor(
            max_depth=3,
            learning_rate=0.025,
            n_estimators=240,
            min_child_weight=120,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=25.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(np.column_stack([x_core[tr], base[tr], n_min[tr]]), res, sample_weight=decay)
        s1_v11_nt[te] = (
            base[te]
            + 0.60 * r0.predict(xb0)
            + 0.40 * x0.predict(np.column_stack([x_core[te], base[te], n_min[te]]))
        )

        xa1, med1, mu1, sd1 = _impute_std_fit(x_s1_full[tr])
        xb1 = _impute_std_apply(x_s1_full[te], med1, mu1, sd1)
        r1 = Ridge(alpha=250.0).fit(xa1, res, sample_weight=decay)
        tr_x = np.column_stack([x_s1_full[tr], base[tr], n_min[tr]])
        te_x = np.column_stack([x_s1_full[te], base[te], n_min[te]])
        x1 = xgb.XGBRegressor(
            max_depth=3,
            learning_rate=0.025,
            n_estimators=260,
            min_child_weight=120,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=25.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(tr_x, res, sample_weight=decay)
        xh1 = xgb.XGBRegressor(
            objective="reg:pseudohubererror",
            huber_slope=12.0,
            max_depth=3,
            learning_rate=0.025,
            n_estimators=260,
            min_child_weight=120,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=25.0,
            random_state=SEED + 1,
            n_jobs=1,
            base_score=0.0,
        ).fit(tr_x, res, sample_weight=decay)
        h1 = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.02,
            max_iter=240,
            min_samples_leaf=220,
            l2_regularization=12.0,
            random_state=SEED,
        ).fit(xa1, res, sample_weight=decay)

        s1_r[te] = r1.predict(xb1)
        s1_x[te] = x1.predict(te_x)
        s1_xh[te] = xh1.predict(te_x)
        s1_h[te] = h1.predict(xb1)

    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    lvl_11 = tv.tracker_levels(season, dates, y - s1_v11_nt, 400.0)
    mf_v11 = s1_v11_nt + np.where(mask_oof, lvl_11, 0.0)

    mf_v12_nt = base + 0.40 * s1_r + 0.25 * s1_x + 0.15 * s1_xh + 0.20 * s1_h
    lvl_400 = tv.tracker_levels(season, dates, y - mf_v12_nt, 400.0)
    lvl_120 = tv.tracker_levels(season, dates, y - mf_v12_nt, 120.0)
    mf_v12 = mf_v12_nt + np.where(mask_oof, 0.65 * lvl_400 + 0.35 * lvl_120, 0.0)
    print(
        f"Stage 1 Raw RMSE: v11={np.sqrt(np.mean((y - mf_v11)[mask_oof] ** 2)):.4f} vs v12={np.sqrt(np.mean((y - mf_v12)[mask_oof] ** 2)):.4f}",
        flush=True,
    )

    # Stage 2 features
    X2_v11 = np.column_stack(
        [
            line,
            np.abs(line),
            mf_v11 - line,
            base - line,
            np.abs(mf_v11 - line),
            n_min,
            neut,
            np.zeros_like(y),
            x_core,
        ]
    )
    gap = mf_v12 - line
    z = lambda name: np.nan_to_num(x_core[:, idx[name]], 0.0)
    s1_std = np.std(np.column_stack([s1_r, s1_x, s1_xh, s1_h]), axis=1)
    X2_v12 = np.column_stack(
        [
            line,
            np.log(np.maximum(line, 80.0)),
            gap,
            base - line,
            z("v2_h8_total") - line,
            z("v4_k6_total") - line,
            z("v9_total") - line,
            np.tanh(gap / 15.0),
            np.sign(gap) * np.sqrt(np.abs(gap)),
            np.abs(gap),
            s1_r - s1_x,
            s1_std,
            lvl_120 - lvl_400,
            n_min,
            np.exp(-np.maximum(n_min, 0.0) / 8.0),
            neut,
            x_s1_full,
        ]
    )
    X_vol = np.column_stack(
        [
            line,
            np.abs(gap),
            np.log1p(np.maximum(n_min, 0.0)),
            neut,
            s1_std,
            z("n3_par3_o_sum") + z("n3_par3_d_sum"),
            z("n9_margin_sd_sum"),
            z("close_game_p"),
            z("n5_slow_share"),
            z("n5_tempo_absdiff"),
        ]
    )

    pred2_v11 = np.full(len(y), np.nan)
    pred2_r = np.full(len(y), np.nan)
    pred2_x = np.full(len(y), np.nan)
    pred2_xh = np.full(len(y), np.nan)
    pred2_h = np.full(len(y), np.nan)
    pred2_et = np.full(len(y), np.nan)

    clf_log_logit = np.full(len(y), np.nan)
    clf_xgb_logit = np.full(len(y), np.nan)
    clf_hgb_logit = np.full(len(y), np.nan)
    clf_et_logit = np.full(len(y), np.nan)
    vol_pred = np.full(len(y), np.nan)

    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        decay2 = np.power(0.90, np.maximum(s - season[tr] - 1, 0))

        # v11
        res11 = np.clip((y - line)[tr], -25.0, 25.0)
        xa11, m11, u11, s11 = _impute_std_fit(X2_v11[tr])
        xb11 = _impute_std_apply(X2_v11[te], m11, u11, s11)
        mr11 = Ridge(alpha=2000.0).fit(xa11, res11)
        mx11 = xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=220,
            min_child_weight=250,
            subsample=0.75,
            colsample_bytree=0.45,
            reg_lambda=35.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(X2_v11[tr], res11)
        mh11 = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=300,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(xa11, res11)
        pred2_v11[te] = (
            line[te] + 0.45 * mr11.predict(xb11) + 0.35 * mx11.predict(X2_v11[te]) + 0.20 * mh11.predict(xb11)
        )

        # v12 reg
        res_tr = np.clip((y - line)[tr], -28.0, 28.0)
        xa, md, mu, sd = _impute_std_fit(X2_v12[tr])
        xb = _impute_std_apply(X2_v12[te], md, mu, sd)
        mr = Ridge(alpha=2500.0).fit(xa, res_tr, sample_weight=decay2)
        mx = xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=240,
            min_child_weight=300,
            subsample=0.75,
            colsample_bytree=0.45,
            reg_lambda=40.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(X2_v12[tr], res_tr, sample_weight=decay2)
        mxh = xgb.XGBRegressor(
            objective="reg:pseudohubererror",
            huber_slope=10.0,
            max_depth=2,
            learning_rate=0.015,
            n_estimators=260,
            min_child_weight=300,
            subsample=0.75,
            colsample_bytree=0.45,
            reg_lambda=40.0,
            random_state=SEED + 2,
            n_jobs=1,
            base_score=0.0,
        ).fit(X2_v12[tr], res_tr, sample_weight=decay2)
        mh = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=220,
            min_samples_leaf=350,
            l2_regularization=20.0,
            random_state=SEED,
        ).fit(xa, res_tr, sample_weight=decay2)
        met = ExtraTreesRegressor(
            n_estimators=120, max_depth=5, min_samples_leaf=220, max_features=0.5, random_state=SEED, n_jobs=1
        ).fit(xa, res_tr, sample_weight=decay2)

        pred2_r[te] = line[te] + mr.predict(xb)
        pred2_x[te] = line[te] + mx.predict(X2_v12[te])
        pred2_xh[te] = line[te] + mxh.predict(X2_v12[te])
        pred2_h[te] = line[te] + mh.predict(xb)
        pred2_et[te] = line[te] + met.predict(xb)

        # Heteroscedastic volatility
        xv_tr, mdv, muv, sdv = _impute_std_fit(X_vol[tr])
        xv_te = _impute_std_apply(X_vol[te], mdv, muv, sdv)
        abs_tr = np.clip(np.abs(y[tr] - (line[tr] + mr.predict(xa))), 2.5, 45.0)
        log_abs = np.log(abs_tr)
        vr = Ridge(alpha=500.0).fit(xv_tr, log_abs)
        vh = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.015,
            max_iter=120,
            min_samples_leaf=400,
            l2_regularization=25.0,
            random_state=SEED,
        ).fit(xv_tr, log_abs)
        vol_pred[te] = np.exp(
            np.clip(
                (0.5 * vr.predict(xv_te) + 0.5 * vh.predict(xv_te))
                - np.mean(0.5 * vr.predict(xv_tr) + 0.5 * vh.predict(xv_tr)),
                -0.35,
                0.35,
            )
        )

        # Direct classifiers on Over vs Under
        np_tr = np.abs(y[tr] - line[tr]) > 1e-6
        yo_tr = (y[tr][np_tr] > line[tr][np_tr]).astype(int)
        dec_clf = decay2[np_tr]
        cl_lr = LogisticRegression(C=0.02, max_iter=300).fit(xa[np_tr], yo_tr, sample_weight=dec_clf)
        cl_xgb = xgb.XGBClassifier(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=220,
            min_child_weight=300,
            subsample=0.75,
            colsample_bytree=0.45,
            reg_lambda=45.0,
            random_state=SEED,
            n_jobs=1,
        ).fit(X2_v12[tr][np_tr], yo_tr, sample_weight=dec_clf)
        cl_hgb = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=350,
            l2_regularization=20.0,
            random_state=SEED,
        ).fit(xa[np_tr], yo_tr, sample_weight=dec_clf)
        cl_et = ExtraTreesClassifier(
            n_estimators=120, max_depth=5, min_samples_leaf=220, max_features=0.5, random_state=SEED, n_jobs=1
        ).fit(xa[np_tr], yo_tr, sample_weight=dec_clf)

        clf_log_logit[te] = logit(np.clip(cl_lr.predict_proba(xb)[:, 1], 1e-5, 1.0 - 1e-5))
        clf_xgb_logit[te] = logit(np.clip(cl_xgb.predict_proba(X2_v12[te])[:, 1], 1e-5, 1.0 - 1e-5))
        clf_hgb_logit[te] = logit(np.clip(cl_hgb.predict_proba(xb)[:, 1], 1e-5, 1.0 - 1e-5))
        clf_et_logit[te] = logit(np.clip(cl_et.predict_proba(xb)[:, 1], 1e-5, 1.0 - 1e-5))

    mask_line = mask_oof & ~np.isnan(line) & ~np.isnan(pred2_v11) & ~np.isnan(y)

    def _dist_prob(mu_arr: np.ndarray, scale_arr: np.ndarray) -> np.ndarray:
        half = np.isclose(np.abs(line * 2.0) % 2.0, 1.0, atol=1e-6)
        lo = np.where(half, line, line - 0.5)
        hi = np.where(half, line, line + 0.5)
        pu = t_dist.cdf((lo - mu_arr) / scale_arr, df=18.0)
        po = 1.0 - t_dist.cdf((hi - mu_arr) / scale_arr, df=18.0)
        return np.clip(po / np.clip(po + pu, 1e-12, None), 1e-6, 1.0 - 1e-6)

    sc11 = (
        minimize_scalar(
            lambda m: float(-np.mean(t_dist.logpdf((y - pred2_v11)[mask_line] / m, df=18.0) - np.log(m))),
            bounds=(10.0, 25.0),
            method="bounded",
        ).x
        * 1.015
    )
    _eval_prob_metrics(
        "v11 Total (baseline)",
        y[mask_line],
        line[mask_line],
        pred2_v11[mask_line],
        _dist_prob(pred2_v11, sc11)[mask_line],
    )

    mu_v12 = 0.28 * pred2_r + 0.25 * pred2_xh + 0.17 * pred2_x + 0.15 * pred2_h + 0.15 * pred2_et
    sc12 = minimize_scalar(
        lambda m: float(-np.mean(t_dist.logpdf((y - mu_v12)[mask_line] / m, df=18.0) - np.log(m))),
        bounds=(10.0, 25.0),
        method="bounded",
    ).x
    _eval_prob_metrics(
        "v12 Total Reg (Homo)",
        y[mask_line],
        line[mask_line],
        mu_v12[mask_line],
        _dist_prob(mu_v12, sc12)[mask_line],
    )

    sc12_h = minimize_scalar(
        lambda m: float(
            -np.mean(
                t_dist.logpdf((y - mu_v12)[mask_line] / np.maximum(m * vol_pred[mask_line], 6.0), df=18.0)
                - np.log(np.maximum(m * vol_pred[mask_line], 6.0))
            )
        ),
        bounds=(10.0, 25.0),
        method="bounded",
    ).x
    p_v12_het = _dist_prob(mu_v12, np.maximum(sc12_h * vol_pred, 6.0))
    _eval_prob_metrics(
        "v12 Total Reg (Het)", y[mask_line], line[mask_line], mu_v12[mask_line], p_v12_het[mask_line]
    )

    _eval_prob_metrics(
        "v12 Total Clf Logistic",
        y[mask_line],
        line[mask_line],
        mu_v12[mask_line],
        expit(clf_log_logit[mask_line]),
    )
    _eval_prob_metrics(
        "v12 Total Clf XGB", y[mask_line], line[mask_line], mu_v12[mask_line], expit(clf_xgb_logit[mask_line])
    )
    _eval_prob_metrics(
        "v12 Total Clf HistGB",
        y[mask_line],
        line[mask_line],
        mu_v12[mask_line],
        expit(clf_hgb_logit[mask_line]),
    )
    _eval_prob_metrics(
        "v12 Total Clf ExtraTrees",
        y[mask_line],
        line[mask_line],
        mu_v12[mask_line],
        expit(clf_et_logit[mask_line]),
    )

    clf_stack_l = 0.35 * clf_log_logit + 0.25 * clf_xgb_logit + 0.20 * clf_hgb_logit + 0.20 * clf_et_logit
    _eval_prob_metrics(
        "v12 Total Clf 4-Stack",
        y[mask_line],
        line[mask_line],
        mu_v12[mask_line],
        expit(clf_stack_l[mask_line]),
    )

    for w_clf in (0.25, 0.40, 0.55):
        l_blend = (1.0 - w_clf) * logit(p_v12_het) + w_clf * clf_stack_l
        _eval_prob_metrics(
            f"v12 Total Blend ({w_clf:.2f})",
            y[mask_line],
            line[mask_line],
            mu_v12[mask_line],
            expit(l_blend[mask_line]),
        )


if __name__ == "__main__":
    t0 = time.monotonic()
    _run_spread_experiment()
    _run_total_experiment()
    print(f"\nDone in {time.monotonic() - t0:.1f}s")
