"""Focused v12 walk-forward research: high-SNR Stage 1 + Decoupled Focused Stage 2 + Heteroscedastic Scale.

Tests strictly < 2026-07-01 across 2023-2026 walk-forward OOF:
1. Decoupled Stage 1 weights & learners (Ridge, ElasticNet, XGB, HistGBR, MLP) on X_core + domain interactions.
2. Stage 2 Split Architecture:
   - 2A: High-dim heavily regularized Ridge on X_core + domain (predicting y - L residuals).
   - 2B: Focused low-dim nonlinear ensemble (XGB d2, HistGBR d2, ExtraTrees d4, MLP(16,8)) seeing 100% of
         high-SNR line & regime features [line, |line|, mf-L, base-L, r2_diff, s1_std, n_min, neutral, sc_ref,
         domain interactions] with high colsample_bytree (0.85-1.0) so key line features are never buried!
3. Heteroscedastic scale sigma(X, L) optimizing Student-t NLL + OOF df tuning.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.stats import t as t_dist
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore", category=RuntimeWarning)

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
    med = np.nan_to_num(np.nanmedian(tr, axis=0), nan=0.0)
    a = np.where(np.isnan(tr), med, tr)
    mu = a.mean(axis=0)
    sd = a.std(axis=0)
    sd[sd < 1e-9] = 1.0
    z = np.clip((a - mu) / sd, -8.0, 8.0)
    return z, med, mu, sd


def _impute_std_apply(x: np.ndarray, med: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    a = np.where(np.isnan(x), med, x)
    return np.clip((a - mu) / sd, -8.0, 8.0)


def _score(
    name: str, y: np.ndarray, line: np.ndarray, mu: np.ndarray, scale: np.ndarray, df: float = 18.0
) -> dict[str, float]:
    no_push = np.abs(y - line) > 1e-6
    half = np.isclose(np.abs(line * 2.0) % 2.0, 1.0, atol=1e-6)
    lo = np.where(half, line, line - 0.5)
    hi = np.where(half, line, line + 0.5)
    pa = t_dist.cdf((lo - mu) / scale, df=df)
    ph = 1.0 - t_dist.cdf((hi - mu) / scale, df=df)
    p = np.clip(ph / np.clip(ph + pa, 1e-12, None), 1e-6, 1.0 - 1e-6)[no_push]
    yc = (y[no_push] > line[no_push]).astype(float)
    err = (y - mu)[no_push]
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    ll = float(-np.mean(yc * np.log(p) + (1.0 - yc) * np.log(1.0 - p)))
    br = float(np.mean((p - yc) ** 2))
    hit = float(np.mean((p >= 0.5) == (yc == 1.0)))

    p_side = np.where(p >= 0.5, p, 1.0 - p)
    y_side = np.where(p >= 0.5, yc, 1.0 - yc)
    e35 = (p_side - 0.524) >= 0.035
    h35 = float(np.mean(y_side[e35])) if e35.any() else 0.0
    n35 = int(e35.sum())
    u35 = float(np.sum(np.where(y_side[e35] == 1.0, (1.0 - 0.524) / 0.524, -1.0))) if n35 else 0.0
    e0 = (p_side - 0.524) > 0.0
    n0 = int(e0.sum())
    u0 = float(np.sum(np.where(y_side[e0] == 1.0, (1.0 - 0.524) / 0.524, -1.0))) if n0 else 0.0
    print(
        f"  [{name:<28}] RMSE={rmse:.4f} MAE={mae:.4f} | LL={ll:.5f} Br={br:.5f} | "
        f"Hit={hit * 100:5.2f}% | @3.5%: {h35 * 100:5.2f}% (N={n35:4d}, u={u35:+6.1f}) | @>0%: N={n0:5d} u={u0:+6.1f}",
        flush=True,
    )
    return {
        "rmse": rmse,
        "mae": mae,
        "ll": ll,
        "br": br,
        "hit": hit,
        "h35": h35,
        "n35": n35,
        "u35": u35,
        "u0": u0,
    }


def _spread_eng(x_core: np.ndarray, idx: dict[str, int], base: np.ndarray, n_min: np.ndarray) -> np.ndarray:
    z = lambda name: np.nan_to_num(x_core[:, idx[name]], 0.0)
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


def _tune_spread() -> None:
    print("\n================ TUNE SPREAD V12 (2023-2026 Walk-Forward OOF) ================", flush=True)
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
    x_eng = _spread_eng(x_core, idx, base, n_min)
    x_s1 = np.column_stack([x_core, x_eng])

    # Stage 1 grid (pure Ridge alphas vs XGB d2/d3 vs MLP)
    s1_v11 = np.copy(base)
    s1_r250 = np.zeros_like(y)
    s1_r600 = np.zeros_like(y)
    s1_r1200 = np.zeros_like(y)
    s1_x3 = np.zeros_like(y)
    s1_x2 = np.zeros_like(y)
    s1_mlp = np.zeros_like(y)

    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        decay = np.power(0.90, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]

        # v11 Stage 1
        xa0, m0, u0, sd0 = _impute_std_fit(x_core[tr])
        xb0 = _impute_std_apply(x_core[te], m0, u0, sd0)
        xb0n = _impute_std_apply(-x_core[te], m0, u0, sd0)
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

        # v12 Stage 1 candidates
        xa, md, mu, sd = _impute_std_fit(x_s1[tr])
        xb = _impute_std_apply(x_s1[te], md, mu, sd)
        xbn = _impute_std_apply(-x_s1[te], md, mu, sd)
        for alpha_val, arr in ((250.0, s1_r250), (600.0, s1_r600), (1200.0, s1_r1200)):
            rm = Ridge(alpha=alpha_val).fit(xa, res, sample_weight=decay)
            arr[te] = 0.5 * (rm.predict(xb) - rm.predict(xbn))

        trx = np.column_stack([x_s1[tr], base[tr], n_min[tr]])
        tex = np.column_stack([x_s1[te], base[te], n_min[te]])
        texn = np.column_stack([-x_s1[te], -base[te], n_min[te]])
        mx3 = xgb.XGBRegressor(
            max_depth=3,
            learning_rate=0.02,
            n_estimators=220,
            min_child_weight=180,
            subsample=0.8,
            colsample_bytree=0.45,
            reg_lambda=40.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(trx, res, sample_weight=decay)
        mx2 = xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.02,
            n_estimators=240,
            min_child_weight=200,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=45.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(trx, res, sample_weight=decay)
        s1_x3[te] = 0.5 * (mx3.predict(tex) - mx3.predict(texn))
        s1_x2[te] = 0.5 * (mx2.predict(tex) - mx2.predict(texn))

        xa_sym = np.vstack([xa, _impute_std_apply(-x_s1[tr], md, mu, sd)])
        res_sym = np.concatenate([res, -res])
        mlp = MLPRegressor(
            hidden_layer_sizes=(24, 12),
            alpha=30.0,
            batch_size=256,
            learning_rate_init=0.001,
            max_iter=35,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=SEED,
        ).fit(xa_sym, res_sym)
        s1_mlp[te] = 0.5 * (mlp.predict(xb) - mlp.predict(xbn))

    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    for nm, pr in (
        ("v11 Stage1", s1_v11),
        ("r250", base + s1_r250),
        ("r600", base + s1_r600),
        ("r1200", base + s1_r1200),
        ("x3", base + s1_x3),
        ("x2", base + s1_x2),
        ("mlp", base + s1_mlp),
        ("0.75*r600+0.15*x2+0.10*mlp", base + 0.75 * s1_r600 + 0.15 * s1_x2 + 0.10 * s1_mlp),
        ("0.80*r600+0.20*x2", base + 0.80 * s1_r600 + 0.20 * s1_x2),
    ):
        print(f"  S1 [{nm:<26}] RMSE={np.sqrt(np.mean((y - pr)[mask_oof] ** 2)):.4f}", flush=True)

    # Use best Stage 1 for Stage 2 split architecture!
    mf_v12 = base + 0.75 * s1_r600 + 0.15 * s1_x2 + 0.10 * s1_mlp

    # Compute Stage 2A (High-dim Core Ridge on y - L) and Stage 2B (Focused low-dim nonlinear on high-SNR features!)
    pred2_v11 = np.full(len(y), np.nan)
    pred2_2a_r = np.full(len(y), np.nan)
    pred2_2b_r = np.full(len(y), np.nan)
    pred2_2b_x = np.full(len(y), np.nan)
    pred2_2b_h = np.full(len(y), np.nan)
    pred2_2b_et = np.full(len(y), np.nan)
    pred2_2b_mlp = np.full(len(y), np.nan)
    vol_pred = np.full(len(y), np.nan)

    # Full v11 matrix for strict comparison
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

    # 2A Core Ridge matrix (all core + eng + line + gap)
    gap = mf_v12 - line
    gap_v7 = base - line
    X2_2a = np.column_stack([line, gap, gap_v7, x_s1])
    X2_2an = np.column_stack([-line, -gap, -gap_v7, -x_s1])

    # 2B Focused high-SNR matrix (16 antisymmetric/regime cols ONLY so trees split on gap/L every time!)
    ew = np.exp(-np.maximum(n_min, 0.0) / 8.0)
    z = lambda nm: np.nan_to_num(x_core[:, idx[nm]], 0.0)
    X2_2b = np.column_stack(
        [
            line,
            np.abs(line),
            gap,
            gap_v7,
            np.abs(gap),
            np.tanh(gap / np.maximum(sc_ref, 3.0)),
            s1_r600 - s1_x2,
            s1_x2 - s1_mlp,
            np.abs(s1_r600 - s1_x2),
            n_min,
            ew,
            neut,
            sc_ref,
            z("served_mu_margin") - line,
            x_eng[:, 0],
            x_eng[:, 1],
            x_eng[:, 3],
            z("n5_slow_x_v7"),
        ]
    )
    X2_2bn = np.column_stack(
        [
            -line,
            np.abs(line),
            -gap,
            -gap_v7,
            np.abs(gap),
            -np.tanh(gap / np.maximum(sc_ref, 3.0)),
            -(s1_r600 - s1_x2),
            -(s1_x2 - s1_mlp),
            np.abs(s1_r600 - s1_x2),
            n_min,
            ew,
            neut,
            sc_ref,
            -(z("served_mu_margin") - line),
            -x_eng[:, 0],
            -x_eng[:, 1],
            -x_eng[:, 3],
            -z("n5_slow_x_v7"),
        ]
    )

    X_vol = np.column_stack(
        [
            np.abs(line),
            np.abs(gap),
            sc_ref,
            np.log1p(np.maximum(n_min, 0.0)),
            ew,
            neut,
            np.abs(s1_r600 - s1_x2),
            np.abs(z("n5_slow_x_v7")),
            np.abs(z("n5_absdiff_x_v7")),
            np.abs(z("n3_par3_o_diff") - z("n3_par3_d_diff")),
        ]
    )

    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        decay2 = np.power(0.92, np.maximum(s - season[tr] - 1, 0))

        # v11
        rv11 = np.clip((y - line)[tr], -25.0, 25.0)
        xa11, m11, u11, s11 = _impute_std_fit(X2_v11[tr])
        xb11 = _impute_std_apply(X2_v11[te], m11, u11, s11)
        xb11n = _impute_std_apply(X2_v11n[te], m11, u11, s11)
        mr11 = Ridge(alpha=2000.0).fit(xa11, rv11)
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
        ).fit(X2_v11[tr], rv11)
        mh11 = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=300,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(xa11, rv11)
        pred2_v11[te] = (
            line[te]
            + 0.45 * 0.5 * (mr11.predict(xb11) - mr11.predict(xb11n))
            + 0.35 * 0.5 * (mx11.predict(X2_v11[te]) - mx11.predict(X2_v11n[te]))
            + 0.20 * 0.5 * (mh11.predict(xb11) - mh11.predict(xb11n))
        )

        # 2A Ridge
        rtr = np.clip((y - line)[tr], -25.0, 25.0)
        xa, md, mu, sd = _impute_std_fit(X2_2a[tr])
        xb = _impute_std_apply(X2_2a[te], md, mu, sd)
        xbn = _impute_std_apply(X2_2an[te], md, mu, sd)
        mr2a = Ridge(alpha=3500.0).fit(xa, rtr, sample_weight=decay2)
        pred2_2a_r[te] = line[te] + 0.5 * (mr2a.predict(xb) - mr2a.predict(xbn))

        # 2B Focused models (with symmetric pairs for exact invariance)
        xb_tr, md2, mu2, sd2 = _impute_std_fit(X2_2b[tr])
        xb_te = _impute_std_apply(X2_2b[te], md2, mu2, sd2)
        xb_ten = _impute_std_apply(X2_2bn[te], md2, mu2, sd2)

        sym_raw = np.vstack([X2_2b[tr], X2_2bn[tr]])
        sym_std = np.vstack([xb_tr, _impute_std_apply(X2_2bn[tr], md2, mu2, sd2)])
        sym_y = np.concatenate([rtr, -rtr])
        sym_w = np.concatenate([decay2, decay2])

        mr2b = Ridge(alpha=1500.0).fit(sym_std, sym_y, sample_weight=sym_w)
        mx2b = xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=220,
            min_child_weight=300,
            subsample=0.8,
            colsample_bytree=0.85,
            reg_lambda=45.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(sym_raw, sym_y, sample_weight=sym_w)
        mh2b = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=350,
            l2_regularization=25.0,
            random_state=SEED,
        ).fit(sym_std, sym_y, sample_weight=sym_w)
        met2b = ExtraTreesRegressor(
            n_estimators=100, max_depth=4, min_samples_leaf=250, max_features=0.8, random_state=SEED, n_jobs=1
        ).fit(sym_std, sym_y, sample_weight=sym_w)
        mmlp2b = MLPRegressor(
            hidden_layer_sizes=(16, 8),
            alpha=40.0,
            batch_size=256,
            learning_rate_init=0.001,
            max_iter=35,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=SEED,
        ).fit(sym_std, sym_y)

        pred2_2b_r[te] = line[te] + 0.5 * (mr2b.predict(xb_te) - mr2b.predict(xb_ten))
        pred2_2b_x[te] = line[te] + 0.5 * (mx2b.predict(X2_2b[te]) - mx2b.predict(X2_2bn[te]))
        pred2_2b_h[te] = line[te] + 0.5 * (mh2b.predict(xb_te) - mh2b.predict(xb_ten))
        pred2_2b_et[te] = line[te] + 0.5 * (met2b.predict(xb_te) - met2b.predict(xb_ten))
        pred2_2b_mlp[te] = line[te] + 0.5 * (mmlp2b.predict(xb_te) - mmlp2b.predict(xb_ten))

        # Heteroscedastic scale model
        xv_tr, mdv, muv, sdv = _impute_std_fit(X_vol[tr])
        xv_te = _impute_std_apply(X_vol[te], mdv, muv, sdv)
        r_tr_mu = line[tr] + 0.5 * (
            mr2b.predict(xb_tr) - mr2b.predict(_impute_std_apply(X2_2bn[tr], md2, mu2, sd2))
        )
        log_vol_t = np.log(np.clip(np.abs(y[tr] - r_tr_mu) / np.maximum(sc_ref[tr], 3.0), 0.15, 3.0))
        vr = Ridge(alpha=600.0).fit(xv_tr, log_vol_t)
        vh = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.015,
            max_iter=100,
            min_samples_leaf=450,
            l2_regularization=30.0,
            random_state=SEED,
        ).fit(xv_tr, log_vol_t)
        vol_pred[te] = np.exp(
            np.clip(
                (0.6 * vr.predict(xv_te) + 0.4 * vh.predict(xv_te))
                - np.mean(0.6 * vr.predict(xv_tr) + 0.4 * vh.predict(xv_tr)),
                -0.35,
                0.35,
            )
        )

    mask_line = mask_oof & ~np.isnan(line) & ~np.isnan(pred2_v11) & ~np.isnan(y)

    def _best_sc(mu_arr: np.ndarray, vol_arr: np.ndarray, df_val: float = 18.0) -> np.ndarray:
        m_opt = minimize_scalar(
            lambda sc: float(
                -np.mean(
                    t_dist.logpdf(
                        (y - mu_arr)[mask_line]
                        / np.maximum(sc * sc_ref[mask_line] * vol_arr[mask_line], 3.0),
                        df=df_val,
                    )
                    - np.log(np.maximum(sc * sc_ref[mask_line] * vol_arr[mask_line], 3.0))
                )
            ),
            bounds=(0.6, 1.8),
            method="bounded",
        ).x
        return np.maximum(m_opt * sc_ref * vol_arr, 3.0)

    ones = np.ones_like(y)
    _score(
        "v11 (baseline)",
        y[mask_line],
        line[mask_line],
        pred2_v11[mask_line],
        _best_sc(pred2_v11, ones)[mask_line] * 1.015,
    )
    for nm, mu_cand in (
        ("2A Ridge (core+eng)", pred2_2a_r),
        ("2B Ridge (focused)", pred2_2b_r),
        ("2B XGB (focused d2)", pred2_2b_x),
        ("2B HistGB (focused d2)", pred2_2b_h),
        ("2B ExtraTrees (focused d4)", pred2_2b_et),
        ("2B MLP (16,8)", pred2_2b_mlp),
    ):
        _score(nm, y[mask_line], line[mask_line], mu_cand[mask_line], _best_sc(mu_cand, ones)[mask_line])

    mix_a = (
        0.30 * pred2_2a_r + 0.25 * pred2_2b_x + 0.20 * pred2_2b_h + 0.15 * pred2_2b_et + 0.10 * pred2_2b_mlp
    )
    _score(
        "v12 Split Mix (Homo df18)",
        y[mask_line],
        line[mask_line],
        mix_a[mask_line],
        _best_sc(mix_a, ones)[mask_line],
    )
    _score(
        "v12 Split Mix (Het df18)",
        y[mask_line],
        line[mask_line],
        mix_a[mask_line],
        _best_sc(mix_a, vol_pred)[mask_line],
    )
    mix_b = 0.25 * pred2_2a_r + 0.30 * pred2_2b_x + 0.25 * pred2_2b_h + 0.20 * pred2_2b_et
    _score(
        "v12 Clean 4-Tree+R (Het df18)",
        y[mask_line],
        line[mask_line],
        mix_b[mask_line],
        _best_sc(mix_b, vol_pred)[mask_line],
    )
    for df_v in (12.0, 15.0, 22.0):
        _score(
            f"v12 Clean 4-Tree+R (Het df{int(df_v)})",
            y[mask_line],
            line[mask_line],
            mix_b[mask_line],
            _best_sc(mix_b, vol_pred, df_v)[mask_line],
            df_v,
        )


def _total_eng(x_core: np.ndarray, idx: dict[str, int]) -> np.ndarray:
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


def _tune_total() -> None:
    print("\n================ TUNE TOTAL V12 (2023-2026 Walk-Forward OOF) ================", flush=True)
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
    x_eng = _total_eng(x_core, idx)
    x_s1 = np.column_stack([x_core, x_eng])

    s1_v11_nt = np.copy(base)
    s1_r400 = np.zeros_like(y)
    s1_r800 = np.zeros_like(y)
    s1_x3 = np.zeros_like(y)
    s1_x2 = np.zeros_like(y)
    s1_h = np.zeros_like(y)
    s1_mlp = np.zeros_like(y)

    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        decay = np.power(0.88, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]

        xa0, m0, u0, sd0 = _impute_std_fit(x_core[tr])
        xb0 = _impute_std_apply(x_core[te], m0, u0, sd0)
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

        xa, md, mu, sd = _impute_std_fit(x_s1[tr])
        xb = _impute_std_apply(x_s1[te], md, mu, sd)
        s1_r400[te] = Ridge(alpha=400.0).fit(xa, res, sample_weight=decay).predict(xb)
        s1_r800[te] = Ridge(alpha=800.0).fit(xa, res, sample_weight=decay).predict(xb)
        trx = np.column_stack([x_s1[tr], base[tr], n_min[tr]])
        tex = np.column_stack([x_s1[te], base[te], n_min[te]])
        s1_x3[te] = (
            xgb.XGBRegressor(
                max_depth=3,
                learning_rate=0.02,
                n_estimators=220,
                min_child_weight=180,
                subsample=0.8,
                colsample_bytree=0.45,
                reg_lambda=40.0,
                random_state=SEED,
                n_jobs=1,
                base_score=0.0,
            )
            .fit(trx, res, sample_weight=decay)
            .predict(tex)
        )
        s1_x2[te] = (
            xgb.XGBRegressor(
                max_depth=2,
                learning_rate=0.02,
                n_estimators=240,
                min_child_weight=200,
                subsample=0.8,
                colsample_bytree=0.5,
                reg_lambda=45.0,
                random_state=SEED,
                n_jobs=1,
                base_score=0.0,
            )
            .fit(trx, res, sample_weight=decay)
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
            .fit(xa, res, sample_weight=decay)
            .predict(xb)
        )
        s1_mlp[te] = (
            MLPRegressor(
                hidden_layer_sizes=(24, 12),
                alpha=35.0,
                batch_size=256,
                learning_rate_init=0.001,
                max_iter=35,
                early_stopping=True,
                n_iter_no_change=5,
                random_state=SEED,
            )
            .fit(xa, res)
            .predict(xb)
        )

    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    lvl_11 = tv.tracker_levels(season, dates, y - s1_v11_nt, 400.0)
    mf_v11 = s1_v11_nt + np.where(mask_oof, lvl_11, 0.0)

    for nm, nt in (
        ("r400", base + s1_r400),
        ("r800", base + s1_r800),
        ("x3", base + s1_x3),
        ("x2", base + s1_x2),
        ("hgb", base + s1_h),
        ("mlp", base + s1_mlp),
        ("0.55r400+0.25x2+0.10h+0.10mlp", base + 0.55 * s1_r400 + 0.25 * s1_x2 + 0.10 * s1_h + 0.10 * s1_mlp),
    ):
        lv4 = tv.tracker_levels(season, dates, y - nt, 400.0)
        lv1 = tv.tracker_levels(season, dates, y - nt, 150.0)
        print(
            f"  S1 [{nm:<30}] k400 RMSE={np.sqrt(np.mean((y - (nt + np.where(mask_oof, lv4, 0.0)))[mask_oof] ** 2)):.4f} | mix_k={np.sqrt(np.mean((y - (nt + np.where(mask_oof, 0.7 * lv4 + 0.3 * lv1, 0.0)))[mask_oof] ** 2)):.4f}",
            flush=True,
        )
    print(
        f"  S1 [v11 Total                     ] k400 RMSE={np.sqrt(np.mean((y - mf_v11)[mask_oof] ** 2)):.4f}",
        flush=True,
    )

    mf_v12_nt = base + 0.55 * s1_r400 + 0.25 * s1_x2 + 0.10 * s1_h + 0.10 * s1_mlp
    lv4 = tv.tracker_levels(season, dates, y - mf_v12_nt, 400.0)
    lv1 = tv.tracker_levels(season, dates, y - mf_v12_nt, 150.0)
    mf_v12 = mf_v12_nt + np.where(mask_oof, 0.7 * lv4 + 0.3 * lv1, 0.0)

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
    z = lambda nm: np.nan_to_num(x_core[:, idx[nm]], 0.0)
    ew = np.exp(-np.maximum(n_min, 0.0) / 8.0)

    X2_2a = np.column_stack([line, gap, base - line, x_s1])
    X2_2b = np.column_stack(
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
            s1_r400 - s1_x2,
            lv1 - lv4,
            n_min,
            ew,
            neut,
            x_eng[:, 0],
            x_eng[:, 1],
            x_eng[:, 4],
            x_eng[:, 5],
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

    pred2_v11 = np.full(len(y), np.nan)
    pred2_2a_r = np.full(len(y), np.nan)
    pred2_2b_r = np.full(len(y), np.nan)
    pred2_2b_x = np.full(len(y), np.nan)
    pred2_2b_h = np.full(len(y), np.nan)
    pred2_2b_et = np.full(len(y), np.nan)
    pred2_2b_mlp = np.full(len(y), np.nan)
    vol_pred = np.full(len(y), np.nan)

    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        decay2 = np.power(0.90, np.maximum(s - season[tr] - 1, 0))

        # v11
        rv11 = np.clip((y - line)[tr], -25.0, 25.0)
        xa11, m11, u11, s11 = _impute_std_fit(X2_v11[tr])
        xb11 = _impute_std_apply(X2_v11[te], m11, u11, s11)
        mr11 = Ridge(alpha=2000.0).fit(xa11, rv11)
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
        ).fit(X2_v11[tr], rv11)
        mh11 = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=300,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(xa11, rv11)
        pred2_v11[te] = (
            line[te] + 0.45 * mr11.predict(xb11) + 0.35 * mx11.predict(X2_v11[te]) + 0.20 * mh11.predict(xb11)
        )

        rtr = np.clip((y - line)[tr], -28.0, 28.0)
        xa, md, mu, sd = _impute_std_fit(X2_2a[tr])
        xb = _impute_std_apply(X2_2a[te], md, mu, sd)
        pred2_2a_r[te] = line[te] + Ridge(alpha=3500.0).fit(xa, rtr, sample_weight=decay2).predict(xb)

        xb_tr, md2, mu2, sd2 = _impute_std_fit(X2_2b[tr])
        xb_te = _impute_std_apply(X2_2b[te], md2, mu2, sd2)
        mr2b = Ridge(alpha=1500.0).fit(xb_tr, rtr, sample_weight=decay2)
        mx2b = xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=220,
            min_child_weight=300,
            subsample=0.8,
            colsample_bytree=0.85,
            reg_lambda=45.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(X2_2b[tr], rtr, sample_weight=decay2)
        mh2b = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=350,
            l2_regularization=25.0,
            random_state=SEED,
        ).fit(xb_tr, rtr, sample_weight=decay2)
        met2b = ExtraTreesRegressor(
            n_estimators=100, max_depth=4, min_samples_leaf=250, max_features=0.8, random_state=SEED, n_jobs=1
        ).fit(xb_tr, rtr, sample_weight=decay2)
        mmlp2b = MLPRegressor(
            hidden_layer_sizes=(16, 8),
            alpha=40.0,
            batch_size=256,
            learning_rate_init=0.001,
            max_iter=35,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=SEED,
        ).fit(xb_tr, rtr)

        pred2_2b_r[te] = line[te] + mr2b.predict(xb_te)
        pred2_2b_x[te] = line[te] + mx2b.predict(X2_2b[te])
        pred2_2b_h[te] = line[te] + mh2b.predict(xb_te)
        pred2_2b_et[te] = line[te] + met2b.predict(xb_te)
        pred2_2b_mlp[te] = line[te] + mmlp2b.predict(xb_te)

        xv_tr, mdv, muv, sdv = _impute_std_fit(X_vol[tr])
        xv_te = _impute_std_apply(X_vol[te], mdv, muv, sdv)
        log_abs = np.log(np.clip(np.abs(y[tr] - (line[tr] + mr2b.predict(xb_tr))), 2.5, 45.0))
        vr = Ridge(alpha=600.0).fit(xv_tr, log_abs)
        vh = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.015,
            max_iter=100,
            min_samples_leaf=450,
            l2_regularization=30.0,
            random_state=SEED,
        ).fit(xv_tr, log_abs)
        vol_pred[te] = np.exp(
            np.clip(
                (0.6 * vr.predict(xv_te) + 0.4 * vh.predict(xv_te))
                - np.mean(0.6 * vr.predict(xv_tr) + 0.4 * vh.predict(xv_tr)),
                -0.35,
                0.35,
            )
        )

    mask_line = mask_oof & ~np.isnan(line) & ~np.isnan(pred2_v11) & ~np.isnan(y)

    def _best_sc(mu_arr: np.ndarray, vol_arr: np.ndarray, df_val: float = 18.0) -> np.ndarray:
        m_opt = minimize_scalar(
            lambda sc: float(
                -np.mean(
                    t_dist.logpdf(
                        (y - mu_arr)[mask_line] / np.maximum(sc * vol_arr[mask_line], 6.0), df=df_val
                    )
                    - np.log(np.maximum(sc * vol_arr[mask_line], 6.0))
                )
            ),
            bounds=(10.0, 25.0),
            method="bounded",
        ).x
        return np.maximum(m_opt * vol_arr, 6.0)

    ones = np.ones_like(y)
    _score(
        "v11 Total (baseline)",
        y[mask_line],
        line[mask_line],
        pred2_v11[mask_line],
        _best_sc(pred2_v11, ones)[mask_line] * 1.015,
    )
    for nm, mu_cand in (
        ("2A Ridge (core+eng)", pred2_2a_r),
        ("2B Ridge (focused)", pred2_2b_r),
        ("2B XGB (focused d2)", pred2_2b_x),
        ("2B HistGB (focused d2)", pred2_2b_h),
        ("2B ExtraTrees (focused d4)", pred2_2b_et),
        ("2B MLP (16,8)", pred2_2b_mlp),
    ):
        _score(nm, y[mask_line], line[mask_line], mu_cand[mask_line], _best_sc(mu_cand, ones)[mask_line])

    mix_a = (
        0.25 * pred2_2a_r + 0.25 * pred2_2b_x + 0.20 * pred2_2b_h + 0.15 * pred2_2b_et + 0.15 * pred2_2b_mlp
    )
    _score(
        "v12 Split Mix (Homo df18)",
        y[mask_line],
        line[mask_line],
        mix_a[mask_line],
        _best_sc(mix_a, ones)[mask_line],
    )
    _score(
        "v12 Split Mix (Het df18)",
        y[mask_line],
        line[mask_line],
        mix_a[mask_line],
        _best_sc(mix_a, vol_pred)[mask_line],
    )
    mix_b = 0.25 * pred2_2a_r + 0.30 * pred2_2b_x + 0.25 * pred2_2b_h + 0.20 * pred2_2b_et
    _score(
        "v12 Clean 4-Tree+R (Het df18)",
        y[mask_line],
        line[mask_line],
        mix_b[mask_line],
        _best_sc(mix_b, vol_pred)[mask_line],
    )


if __name__ == "__main__":
    t0 = time.monotonic()
    _tune_spread()
    _tune_total()
    print(f"\nDone in {time.monotonic() - t0:.1f}s")
