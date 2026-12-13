"""Strictly <= 2026 walk-forward experiments for Spread v13, Total v13, and dedicated Moneyline v13.

Zero 2026-27 data is read. Evaluates BOTH Full 2023-2026 OOF AND Early-Season Nov-Dec (<2026) OOF
so we capture both full-season and Nov-Dec stability before any 2026-27 test.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import t as t_dist
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore")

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

SEED = 20261214


def _imp_fit(tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    med = np.nan_to_num(np.nanmedian(tr, axis=0), nan=0.0)
    a = np.where(np.isnan(tr), med, tr)
    mu = a.mean(axis=0)
    sd = a.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return np.clip((a - mu) / sd, -8.0, 8.0), med, mu, sd


def _imp_app(x: np.ndarray, med: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    a = np.where(np.isnan(x), med, x)
    return np.clip((a - mu) / sd, -8.0, 8.0)


def _spread_eng(x_core: np.ndarray, idx: dict[str, int], n_min: np.ndarray) -> np.ndarray:
    z = lambda nm: np.nan_to_num(x_core[:, idx[nm]], 0.0)
    eff_net = (
        (z("n1_efg_o_diff") - z("n2_efg_d_diff"))
        - 0.8 * (z("n1_tov_o_diff") - z("n2_tov_d_diff"))
        + 0.5 * (z("n1_orb_o_diff") - z("n2_orb_d_diff"))
        + 0.3 * (z("n1_ftr_o_diff") - z("n2_ftr_d_diff"))
    )
    momentum = z("v1_l3_vs_v7") + 0.7 * z("v2_h8_vs_v1_l3")
    early_cont = np.exp(-np.maximum(n_min, 0.0) / 8.0) * z("n8_continuity_same_team_diff")
    avail_shock = z("n7_avail_top7_prev1_diff") + z("n7_top1_out_prev1_diff") + z("avail_x_usage_diff")
    fatigue_net = z("n11_games_last7_diff") + 0.001 * z("n11_travel_km_diff") + 0.3 * z("n11_tz_change_diff")
    return np.column_stack([eff_net, momentum, early_cont, avail_shock, fatigue_net])


def _total_eng(x_core: np.ndarray, idx: dict[str, int]) -> np.ndarray:
    z = lambda nm: np.nan_to_num(x_core[:, idx[nm]], 0.0)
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


def _opt_weights(preds: list[np.ndarray], target: np.ndarray, max_w: float = 0.85) -> np.ndarray:
    k = len(preds)
    P = np.column_stack(preds)
    w0 = np.full(k, 1.0 / k)
    res = minimize(
        lambda w: float(np.mean((P @ w - target) ** 2) + 2e-4 * np.sum(w**2)),
        w0,
        method="SLSQP",
        bounds=[(0.0, max_w)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    w = np.maximum(res.x if res.success else w0, 0.0)
    w /= float(np.sum(w))
    return np.round(w, 4)


def _run_ml_and_spread() -> None:
    print("\n================ DEDICATED MONEYLINE + SPREAD V13 (<=2026 OOF) ================", flush=True)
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
    dates = m["game_date"].astype(str).to_numpy()
    early_m = np.array([int(d[5:7]) in (11, 12) for d in dates])
    x_core = m[f_cols].to_numpy(float)
    x_eng = _spread_eng(x_core, idx, n_min)
    x_s1 = np.column_stack([x_core, x_eng])

    # Stage 1 (v11 vs v12/v13 components)
    s1_11 = np.copy(base)
    s1_r = np.zeros_like(y)
    s1_x = np.zeros_like(y)
    s1_xh = np.zeros_like(y)
    s1_h = np.zeros_like(y)
    s1_mlp = np.zeros_like(y)

    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        dec = np.power(0.90, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]

        # v11
        xa0, m0, u0, sd0 = _imp_fit(x_core[tr])
        xb0, xb0n = _imp_app(x_core[te], m0, u0, sd0), _imp_app(-x_core[te], m0, u0, sd0)
        r0 = Ridge(alpha=250.0).fit(xa0, res, sample_weight=dec)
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
        ).fit(np.column_stack([x_core[tr], base[tr], n_min[tr]]), res, sample_weight=dec)
        s1_11[te] = (
            base[te]
            + 0.60 * 0.5 * (r0.predict(xb0) - r0.predict(xb0n))
            + 0.40
            * 0.5
            * (
                x0.predict(np.column_stack([x_core[te], base[te], n_min[te]]))
                - x0.predict(np.column_stack([-x_core[te], -base[te], n_min[te]]))
            )
        )

        # v12/v13 Stage 1 candidates
        xa, md, mu, sd = _imp_fit(x_s1[tr])
        xb, xbn = _imp_app(x_s1[te], md, mu, sd), _imp_app(-x_s1[te], md, mu, sd)
        r1 = Ridge(alpha=280.0).fit(xa, res, sample_weight=dec)
        trx = np.column_stack([x_s1[tr], base[tr], n_min[tr]])
        tex = np.column_stack([x_s1[te], base[te], n_min[te]])
        texn = np.column_stack([-x_s1[te], -base[te], n_min[te]])
        x1 = xgb.XGBRegressor(
            max_depth=3,
            learning_rate=0.025,
            n_estimators=240,
            min_child_weight=140,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=30.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(trx, res, sample_weight=dec)
        xh1 = xgb.XGBRegressor(
            objective="reg:pseudohubererror",
            huber_slope=10.0,
            max_depth=3,
            learning_rate=0.025,
            n_estimators=240,
            min_child_weight=140,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=30.0,
            random_state=SEED + 1,
            n_jobs=1,
            base_score=0.0,
        ).fit(trx, res, sample_weight=dec)
        h1 = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.02,
            max_iter=200,
            min_samples_leaf=220,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(xa, res, sample_weight=dec)
        xa_sym = np.vstack([xa, _imp_app(-x_s1[tr], md, mu, sd)])
        mlp1 = MLPRegressor(
            hidden_layer_sizes=(24, 12),
            alpha=35.0,
            batch_size=256,
            learning_rate_init=0.001,
            max_iter=45,
            early_stopping=True,
            n_iter_no_change=6,
            random_state=SEED,
        ).fit(xa_sym, np.concatenate([res, -res]))

        s1_r[te] = 0.5 * (r1.predict(xb) - r1.predict(xbn))
        s1_x[te] = 0.5 * (x1.predict(tex) - x1.predict(texn))
        s1_xh[te] = 0.5 * (xh1.predict(tex) - xh1.predict(texn))
        s1_h[te] = 0.5 * (h1.predict(xb) - h1.predict(xbn))
        s1_mlp[te] = 0.5 * (mlp1.predict(xb) - mlp1.predict(xbn))

    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    w1 = _opt_weights(
        [s1_r[mask_oof], s1_x[mask_oof], s1_xh[mask_oof], s1_h[mask_oof], s1_mlp[mask_oof]],
        (y - base)[mask_oof],
    )
    mf_13 = base + w1[0] * s1_r + w1[1] * s1_x + w1[2] * s1_xh + w1[3] * s1_h + w1[4] * s1_mlp
    print(
        f"Stage 1 OOF RMSE: v11={np.sqrt(np.mean((y - s1_11)[mask_oof] ** 2)):.4f} | s1_13={np.sqrt(np.mean((y - mf_13)[mask_oof] ** 2)):.4f} (weights={w1.tolist()})",
        flush=True,
    )

    # ---- PART A: DEDICATED MONEYLINE MODEL (ncaab-moneyline-v13) ----
    # Note non-tie ML outcomes
    z = lambda nm: np.nan_to_num(x_core[:, idx[nm]], 0.0)
    ew = np.exp(-np.maximum(n_min, 0.0) / 8.0)
    sc_safe = np.maximum(sc_ref, 3.0)
    X_ml_pos = np.column_stack(
        [
            mf_13,
            mf_13 / sc_safe,
            base,
            base / sc_safe,
            z("served_mu_margin"),
            np.abs(mf_13),
            sc_safe,
            n_min,
            ew,
            neut,
            s1_r - s1_x,
            np.abs(s1_r - s1_x),
            x_eng,
            z("blowout_bias"),
            z("n5_slow_x_v7"),
            z("v9_margin_vs_v7"),
            z("v1_l3_vs_v7"),
        ]
    )
    X_ml_neg = np.column_stack(
        [
            -mf_13,
            -mf_13 / sc_safe,
            -base,
            -base / sc_safe,
            -z("served_mu_margin"),
            np.abs(mf_13),
            sc_safe,
            n_min,
            ew,
            neut,
            -(s1_r - s1_x),
            np.abs(s1_r - s1_x),
            -x_eng,
            -z("blowout_bias"),
            -z("n5_slow_x_v7"),
            -z("v9_margin_vs_v7"),
            -z("v1_l3_vs_v7"),
        ]
    )
    X_ml_vol = np.column_stack(
        [
            np.abs(mf_13),
            sc_safe,
            np.log1p(np.maximum(n_min, 0.0)),
            ew,
            neut,
            np.abs(s1_r - s1_x),
            np.abs(z("n5_slow_x_v7")),
            np.abs(z("blowout_bias")),
        ]
    )

    ml_vol = np.ones(len(y))
    ml_lr_l = np.zeros(len(y))
    ml_xgb_l = np.zeros(len(y))
    ml_hgb_l = np.zeros(len(y))

    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & (np.abs(y) > 1e-6)
        te = season == s
        y_hw_tr = (y[tr] > 0).astype(int)

        # Heteroscedastic ML scale
        xv_tr, mdv, muv, sdv = _imp_fit(X_ml_vol[tr])
        xv_te = _imp_app(X_ml_vol[te], mdv, muv, sdv)
        lv_t = np.log(np.clip(np.abs(y[tr] - mf_13[tr]) / sc_safe[tr], 0.15, 3.0))
        vr = Ridge(alpha=600.0).fit(xv_tr, lv_t)
        vh = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.015,
            max_iter=100,
            min_samples_leaf=450,
            l2_regularization=30.0,
            random_state=SEED,
        ).fit(xv_tr, lv_t)
        ml_vol[te] = np.exp(
            np.clip(
                (0.5 * vr.predict(xv_te) + 0.5 * vh.predict(xv_te))
                - float(np.mean(0.5 * vr.predict(xv_tr) + 0.5 * vh.predict(xv_tr))),
                -0.25,
                0.25,
            )
        )

        # Antisymmetric binary ML classifiers
        xa, md, mu, sd = _imp_fit(X_ml_pos[tr])
        xan = _imp_app(X_ml_neg[tr], md, mu, sd)
        xb, xbn = _imp_app(X_ml_pos[te], md, mu, sd), _imp_app(X_ml_neg[te], md, mu, sd)
        sym_raw = np.vstack([X_ml_pos[tr], X_ml_neg[tr]])
        sym_std = np.vstack([xa, xan])
        sym_y = np.concatenate([y_hw_tr, 1 - y_hw_tr])

        c_lr = LogisticRegression(C=0.05, max_iter=300).fit(sym_std, sym_y)
        c_xgb = xgb.XGBClassifier(
            max_depth=2,
            learning_rate=0.02,
            n_estimators=220,
            min_child_weight=200,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_lambda=25.0,
            random_state=SEED,
            n_jobs=1,
        ).fit(sym_raw, sym_y)
        c_hgb = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.02,
            max_iter=200,
            min_samples_leaf=280,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(sym_std, sym_y)

        def _logit_asym(clf: Any, xp: np.ndarray, xn: np.ndarray) -> np.ndarray:
            pp = np.clip(clf.predict_proba(xp)[:, 1], 1e-5, 1.0 - 1e-5)
            pn = np.clip(clf.predict_proba(xn)[:, 1], 1e-5, 1.0 - 1e-5)
            return 0.5 * (logit(pp) - logit(pn))

        ml_lr_l[te] = _logit_asym(c_lr, xb, xbn)
        ml_xgb_l[te] = _logit_asym(c_xgb, X_ml_pos[te], X_ml_neg[te])
        ml_hgb_l[te] = _logit_asym(c_hgb, xb, xbn)

    mask_ml = mask_oof & (np.abs(y) > 1e-6)
    y_ml = (y[mask_ml] > 0).astype(float)

    def _ml_score(lbl: str, p_arr: np.ndarray) -> None:
        p = np.clip(p_arr[mask_ml], 1e-6, 1.0 - 1e-6)
        ll = float(-np.mean(y_ml * np.log(p) + (1.0 - y_ml) * np.log(1.0 - p)))
        br = float(np.mean((p - y_ml) ** 2))
        hit = float(np.mean((p >= 0.5) == (y_ml == 1.0)))
        pe = np.clip(p_arr[mask_ml & early_m], 1e-6, 1.0 - 1e-6)
        ye = (y[mask_ml & early_m] > 0).astype(float)
        lle = float(-np.mean(ye * np.log(pe) + (1.0 - ye) * np.log(1.0 - pe)))
        print(
            f"  ML [{lbl:<30}] LL={ll:.5f} Brier={br:.5f} Hit={hit * 100:.2f}% | NOVDEC LL={lle:.5f}",
            flush=True,
        )

    sc11_ml = minimize_scalar(
        lambda m_: float(
            -np.mean(
                t_dist.logpdf(
                    y[mask_ml] - s1_11[mask_ml], df=18.0, scale=np.maximum(m_ * sc_ref[mask_ml], 3.0)
                )
            )
        ),
        bounds=(0.7, 1.6),
        method="bounded",
    ).x
    p_ml_11 = 1.0 - t_dist.cdf(0.0, loc=s1_11, scale=np.maximum(sc11_ml * sc_ref, 3.0), df=18.0)
    sc13_hom = minimize_scalar(
        lambda m_: float(
            -np.mean(
                t_dist.logpdf(
                    y[mask_ml] - mf_13[mask_ml], df=18.0, scale=np.maximum(m_ * sc_ref[mask_ml], 3.0)
                )
            )
        ),
        bounds=(0.7, 1.6),
        method="bounded",
    ).x
    p_ml_13_hom = 1.0 - t_dist.cdf(0.0, loc=mf_13, scale=np.maximum(sc13_hom * sc_ref, 3.0), df=18.0)

    # Directly minimize ML LogLoss over heteroscedastic scale & classifier logit blend!
    def _nll_het(params: np.ndarray) -> float:
        m_sc, df_ml = float(params[0]), float(params[1])
        sc_ = np.maximum(m_sc * sc_safe[mask_ml] * ml_vol[mask_ml], 3.0)
        p_ = np.clip(1.0 - t_dist.cdf(-mf_13[mask_ml] / sc_, df=df_ml), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y_ml * np.log(p_) + (1.0 - y_ml) * np.log(1.0 - p_)))

    res_het_ml = minimize(
        _nll_het, np.array([1.05, 16.0]), bounds=[(0.7, 1.5), (6.0, 40.0)], method="L-BFGS-B"
    )
    p_ml_13_het = np.clip(
        1.0 - t_dist.cdf(-mf_13 / np.maximum(res_het_ml.x[0] * sc_safe * ml_vol, 3.0), df=res_het_ml.x[1]),
        1e-6,
        1.0 - 1e-6,
    )

    p_clf_ml = expit(0.25 * ml_lr_l + 0.45 * ml_xgb_l + 0.30 * ml_hgb_l)
    p_ml_hyb = expit(0.60 * logit(p_ml_13_het) + 0.40 * (0.25 * ml_lr_l + 0.45 * ml_xgb_l + 0.30 * ml_hgb_l))
    p_ml_hyb2 = expit(0.45 * logit(p_ml_13_het) + 0.55 * (0.20 * ml_lr_l + 0.45 * ml_xgb_l + 0.35 * ml_hgb_l))

    _ml_score("v11 Student-t(18)", p_ml_11)
    _ml_score("v13 S1 Student-t(18) Homo", p_ml_13_hom)
    _ml_score(f"v13 S1 Hetero t({res_het_ml.x[1]:.1f})", p_ml_13_het)
    _ml_score("v13 Clf-3Stack Only", p_clf_ml)
    _ml_score("v13 Hybrid (0.60t + 0.40Clf)", p_ml_hyb)
    _ml_score("v13 Hybrid (0.45t + 0.55Clf)", p_ml_hyb2)

    # ---- PART B: SPREAD V13 CANDIDATES ----
    gap = mf_13 - line
    X2 = np.column_stack([line, np.abs(line), gap, base - line, np.abs(gap), n_min, neut, sc_ref, x_core])
    X2n = np.column_stack(
        [-line, np.abs(line), -gap, -(base - line), np.abs(gap), n_min, neut, sc_ref, -x_core]
    )

    sp_lin = np.full(len(y), np.nan)
    sp_r2 = np.full(len(y), np.nan)
    sp_r4 = np.full(len(y), np.nan)
    sp_el = np.full(len(y), np.nan)
    sp_x2 = np.full(len(y), np.nan)
    sp_h2 = np.full(len(y), np.nan)
    sp_h3 = np.full(len(y), np.nan)
    sp_et4 = np.full(len(y), np.nan)

    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        rtr = np.clip((y - line)[tr], -25.0, 25.0)
        g = gap[tr]
        wg = float(np.sum(g * rtr) / (np.sum(g**2) + 500.0))
        sp_lin[te] = line[te] + wg * gap[te]

        xa, md, mu, sd = _imp_fit(X2[tr])
        xb, xbn = _imp_app(X2[te], md, mu, sd), _imp_app(X2n[te], md, mu, sd)
        sp_r2[te] = line[te] + 0.5 * (
            Ridge(alpha=2000.0).fit(xa, rtr).predict(xb) - Ridge(alpha=2000.0).fit(xa, rtr).predict(xbn)
        )
        mr4 = Ridge(alpha=4000.0).fit(xa, rtr)
        sp_r4[te] = line[te] + 0.5 * (mr4.predict(xb) - mr4.predict(xbn))
        mel = ElasticNet(alpha=0.12, l1_ratio=0.35, max_iter=1000, random_state=SEED).fit(xa, rtr)
        sp_el[te] = line[te] + 0.5 * (mel.predict(xb) - mel.predict(xbn))
        mx2 = xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=220,
            min_child_weight=300,
            subsample=0.75,
            colsample_bytree=0.45,
            reg_lambda=40.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(X2[tr], rtr)
        sp_x2[te] = line[te] + 0.5 * (mx2.predict(X2[te]) - mx2.predict(X2n[te]))
        mh2 = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=350,
            l2_regularization=25.0,
            random_state=SEED,
        ).fit(xa, rtr)
        sp_h2[te] = line[te] + 0.5 * (mh2.predict(xb) - mh2.predict(xbn))
        mh3 = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=300,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(xa, rtr)
        sp_h3[te] = line[te] + 0.5 * (mh3.predict(xb) - mh3.predict(xbn))
        met = ExtraTreesRegressor(
            n_estimators=180,
            max_depth=4,
            min_samples_leaf=250,
            max_features=0.45,
            random_state=SEED,
            n_jobs=1,
        ).fit(xa, rtr)
        sp_et4[te] = line[te] + 0.5 * (met.predict(xb) - met.predict(xbn))

    mask_sp = mask_oof & ~np.isnan(line) & ~np.isnan(y) & (np.abs(y - line) > 1e-6)
    ear_sp = mask_sp & early_m

    def _sp_eval(nm: str, pr: np.ndarray) -> None:
        r_all = np.sqrt(np.mean((y - pr)[mask_sp] ** 2))
        r_ear = np.sqrt(np.mean((y - pr)[ear_sp] ** 2))
        scm = (
            minimize_scalar(
                lambda m_: float(
                    -np.mean(
                        t_dist.logpdf((y - pr)[mask_sp] / np.maximum(m_ * sc_ref[mask_sp], 3.0), df=18.0)
                        - np.log(np.maximum(m_ * sc_ref[mask_sp], 3.0))
                    )
                ),
                bounds=(0.7, 1.4),
                method="bounded",
            ).x
            * 1.015
        )
        sc = np.maximum(scm * sc_ref[mask_sp], 3.0)
        half = np.isclose(np.abs(line[mask_sp] * 2.0) % 2.0, 1.0)
        lo, hi = (
            np.where(half, line[mask_sp], line[mask_sp] - 0.5),
            np.where(half, line[mask_sp], line[mask_sp] + 0.5),
        )
        pa, ph = (
            t_dist.cdf((lo - pr[mask_sp]) / sc, df=18.0),
            1.0 - t_dist.cdf((hi - pr[mask_sp]) / sc, df=18.0),
        )
        pc = np.clip(ph / np.clip(ph + pa, 1e-12, None), 1e-6, 1.0 - 1e-6)
        yc = (y[mask_sp] > line[mask_sp]).astype(float)
        ll = float(-np.mean(yc * np.log(pc) + (1.0 - yc) * np.log(1.0 - pc)))
        hit = float(np.mean((pc >= 0.5) == (yc == 1.0)))
        hit_e = float(np.mean((pc[early_m[mask_sp]] >= 0.5) == (yc[early_m[mask_sp]] == 1.0)))
        print(
            f"  SP [{nm:<32}] ALL RMSE={r_all:.4f} LL={ll:.5f} Hit={hit * 100:.2f}% | NOVDEC RMSE={r_ear:.4f} Hit={hit_e * 100:.2f}%",
            flush=True,
        )

    _sp_eval("sp_r4 (Ridge 4000)", sp_r4)
    _sp_eval("sp_el (ElasticNet sparse)", sp_el)
    _sp_eval("sp_x2 (XGB d2 mcw300)", sp_x2)
    _sp_eval("sp_h2 (HistGB d2 leaf350)", sp_h2)
    _sp_eval("sp_et4 (ExtraTrees 180 d4)", sp_et4)
    _sp_eval("Blend1 (35r4+35x2+15h3+15et4)", 0.35 * sp_r4 + 0.35 * sp_x2 + 0.15 * sp_h3 + 0.15 * sp_et4)
    _sp_eval(
        "Blend2 (20el+25r4+30x2+15h2+10et4)",
        0.20 * sp_el + 0.25 * sp_r4 + 0.30 * sp_x2 + 0.15 * sp_h2 + 0.10 * sp_et4,
    )
    _sp_eval(
        "Blend3 (15lin+25el+30x2+15h2+15et4)",
        0.15 * sp_lin + 0.25 * sp_el + 0.30 * sp_x2 + 0.15 * sp_h2 + 0.15 * sp_et4,
    )


def _run_total() -> None:
    print("\n================ TOTAL V13 CANDIDATES (<=2026 OOF) ================", flush=True)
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
    early_m = np.array([int(d[5:7]) in (11, 12) for d in dates])
    x_core = df[f_cols].to_numpy(float)
    x_eng = _total_eng(x_core, idx)
    x_s1 = np.column_stack([x_core, x_eng])

    s1_r = np.zeros_like(y)
    s1_x = np.zeros_like(y)
    s1_h = np.zeros_like(y)
    s1_mlp = np.zeros_like(y)
    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        dec = np.power(0.88, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]
        xa, md, mu, sd = _imp_fit(x_s1[tr])
        xb = _imp_app(x_s1[te], md, mu, sd)
        trx = np.column_stack([x_s1[tr], base[tr], n_min[tr]])
        tex = np.column_stack([x_s1[te], base[te], n_min[te]])
        s1_r[te] = Ridge(alpha=300.0).fit(xa, res, sample_weight=dec).predict(xb)
        s1_x[te] = (
            xgb.XGBRegressor(
                max_depth=3,
                learning_rate=0.025,
                n_estimators=240,
                min_child_weight=140,
                subsample=0.8,
                colsample_bytree=0.5,
                reg_lambda=30.0,
                random_state=SEED,
                n_jobs=1,
                base_score=0.0,
            )
            .fit(trx, res, sample_weight=dec)
            .predict(tex)
        )
        s1_h[te] = (
            HistGradientBoostingRegressor(
                max_depth=3,
                learning_rate=0.02,
                max_iter=200,
                min_samples_leaf=250,
                l2_regularization=20.0,
                random_state=SEED,
            )
            .fit(xa, res, sample_weight=dec)
            .predict(xb)
        )
        s1_mlp[te] = (
            MLPRegressor(
                hidden_layer_sizes=(24, 12),
                alpha=35.0,
                batch_size=256,
                learning_rate_init=0.001,
                max_iter=45,
                early_stopping=True,
                n_iter_no_change=6,
                random_state=SEED,
            )
            .fit(xa, res)
            .predict(xb)
        )

    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    w1 = _opt_weights(
        [s1_r[mask_oof], s1_x[mask_oof], s1_h[mask_oof], s1_mlp[mask_oof]], (y - base)[mask_oof]
    )
    mf_nt = base + w1[0] * s1_r + w1[1] * s1_x + w1[2] * s1_h + w1[3] * s1_mlp
    lv400 = tv.tracker_levels(season, dates, y - mf_nt, 400.0)
    lv150 = tv.tracker_levels(season, dates, y - mf_nt, 150.0)
    mf = mf_nt + np.where(mask_oof, 0.70 * lv400 + 0.30 * lv150, 0.0)

    gap = mf - line
    z = lambda nm: np.nan_to_num(x_core[:, idx[nm]], 0.0)
    ew = np.exp(-np.maximum(n_min, 0.0) / 8.0)
    X2 = np.column_stack(
        [
            line,
            np.log(np.maximum(line, 80.0)),
            gap,
            base - line,
            z("v2_h8_total") - line,
            z("v4_k6_total") - line,
            z("v9_total") - line,
            np.tanh(gap / 15.0),
            np.abs(gap),
            s1_r - s1_x,
            lv150 - lv400,
            n_min,
            ew,
            neut,
            x_s1,
        ]
    )
    X_vol = np.column_stack(
        [
            line,
            np.abs(gap),
            np.log1p(np.maximum(n_min, 0.0)),
            neut,
            x_eng[:, 0],
            x_eng[:, 4],
            z("n9_margin_sd_sum"),
            z("close_game_p"),
            z("n5_slow_share"),
            z("n5_tempo_absdiff"),
        ]
    )

    t_r = np.full(len(y), np.nan)
    t_el = np.full(len(y), np.nan)
    t_x = np.full(len(y), np.nan)
    t_et4 = np.full(len(y), np.nan)
    t_et5 = np.full(len(y), np.nan)
    t_rf5 = np.full(len(y), np.nan)
    vol = np.full(len(y), np.nan)

    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        dec2 = np.power(0.90, np.maximum(s - season[tr] - 1, 0))
        rtr = np.clip((y - line)[tr], -28.0, 28.0)
        xa, md, mu, sd = _imp_fit(X2[tr])
        xb = _imp_app(X2[te], md, mu, sd)

        mr = Ridge(alpha=2400.0).fit(xa, rtr, sample_weight=dec2)
        t_r[te] = line[te] + mr.predict(xb)
        t_el[te] = line[te] + ElasticNet(alpha=0.15, l1_ratio=0.30, max_iter=1000, random_state=SEED).fit(
            xa, rtr
        ).predict(xb)
        t_x[te] = line[te] + xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=220,
            min_child_weight=300,
            subsample=0.75,
            colsample_bytree=0.50,
            reg_lambda=45.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(X2[tr], rtr, sample_weight=dec2).predict(X2[te])
        t_et4[te] = line[te] + ExtraTreesRegressor(
            n_estimators=220,
            max_depth=4,
            min_samples_leaf=220,
            max_features=0.55,
            random_state=SEED,
            n_jobs=1,
        ).fit(xa, rtr, sample_weight=dec2).predict(xb)
        t_et5[te] = line[te] + ExtraTreesRegressor(
            n_estimators=240,
            max_depth=5,
            min_samples_leaf=220,
            max_features=0.50,
            random_state=SEED,
            n_jobs=1,
        ).fit(xa, rtr, sample_weight=dec2).predict(xb)
        t_rf5[te] = line[te] + RandomForestRegressor(
            n_estimators=160,
            max_depth=5,
            min_samples_leaf=260,
            max_features=0.45,
            random_state=SEED,
            n_jobs=1,
        ).fit(xa, rtr, sample_weight=dec2).predict(xb)

        xv_tr, mdv, muv, sdv = _imp_fit(X_vol[tr])
        xv_te = _imp_app(X_vol[te], mdv, muv, sdv)
        lv_t = np.log(np.clip(np.abs(y[tr] - (line[tr] + mr.predict(xa))), 2.5, 45.0))
        vr = Ridge(alpha=700.0).fit(xv_tr, lv_t)
        vh = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.015,
            max_iter=100,
            min_samples_leaf=450,
            l2_regularization=30.0,
            random_state=SEED,
        ).fit(xv_tr, lv_t)
        vol[te] = np.exp(
            np.clip(
                (0.6 * vr.predict(xv_te) + 0.4 * vh.predict(xv_te))
                - float(np.mean(0.6 * vr.predict(xv_tr) + 0.4 * vh.predict(xv_tr))),
                -0.14,
                0.16,
            )
        )

    mask_tot = mask_oof & ~np.isnan(line) & ~np.isnan(y) & (np.abs(y - line) > 1e-6)
    ear_tot = mask_tot & early_m

    def _tot_eval(nm: str, pr: np.ndarray, v_arr: np.ndarray) -> None:
        r_all = np.sqrt(np.mean((y - pr)[mask_tot] ** 2))
        r_ear = np.sqrt(np.mean((y - pr)[ear_tot] ** 2))
        scm = (
            minimize_scalar(
                lambda sc_: float(
                    -np.mean(
                        t_dist.logpdf((y - pr)[mask_tot] / np.maximum(sc_ * v_arr[mask_tot], 6.0), df=18.0)
                        - np.log(np.maximum(sc_ * v_arr[mask_tot], 6.0))
                    )
                ),
                bounds=(10.0, 25.0),
                method="bounded",
            ).x
            * 1.015
        )
        sc = np.maximum(scm * v_arr[mask_tot], 6.0)
        half = np.isclose(np.abs(line[mask_tot] * 2.0) % 2.0, 1.0)
        lo, hi = (
            np.where(half, line[mask_tot], line[mask_tot] - 0.5),
            np.where(half, line[mask_tot], line[mask_tot] + 0.5),
        )
        pu, po = (
            t_dist.cdf((lo - pr[mask_tot]) / sc, df=18.0),
            1.0 - t_dist.cdf((hi - pr[mask_tot]) / sc, df=18.0),
        )
        pc = np.clip(po / np.clip(po + pu, 1e-12, None), 1e-6, 1.0 - 1e-6)
        yo = (y[mask_tot] > line[mask_tot]).astype(float)
        ll = float(-np.mean(yo * np.log(pc) + (1.0 - yo) * np.log(1.0 - pc)))
        hit = float(np.mean((pc >= 0.5) == (yo == 1.0)))
        hit_e = float(np.mean((pc[early_m[mask_tot]] >= 0.5) == (yo[early_m[mask_tot]] == 1.0)))
        print(
            f"  TOT [{nm:<32}] ALL RMSE={r_all:.4f} LL={ll:.5f} Hit={hit * 100:.2f}% | NOVDEC RMSE={r_ear:.4f} Hit={hit_e * 100:.2f}%",
            flush=True,
        )

    ones = np.ones_like(y)
    _tot_eval("v12 ref (0.70et4+0.25x+0.05r, het)", 0.70 * t_et4 + 0.25 * t_x + 0.05 * t_r, vol)
    _tot_eval("et5 (ExtraTrees 240 d5) hom", t_et5, ones)
    _tot_eval("rf5 (RandomForest 160 d5) hom", t_rf5, ones)
    _tot_eval("el (ElasticNet sparse) hom", t_el, ones)
    _tot_eval(
        "v13 MixA (45et5+25rf5+20x+10el) hom", 0.45 * t_et5 + 0.25 * t_rf5 + 0.20 * t_x + 0.10 * t_el, ones
    )
    _tot_eval(
        "v13 MixA (45et5+25rf5+20x+10el) het", 0.45 * t_et5 + 0.25 * t_rf5 + 0.20 * t_x + 0.10 * t_el, vol
    )
    _tot_eval(
        "v13 MixB (50et5+25rf5+15el+10r) het", 0.50 * t_et5 + 0.25 * t_rf5 + 0.15 * t_el + 0.10 * t_r, vol
    )


if __name__ == "__main__":
    t0 = time.monotonic()
    _run_ml_and_spread()
    _run_total()
    print(f"\nDone in {time.monotonic() - t0:.1f}s")
