"""Fast <=2026 OOF tuning of Spread v13, Total v13, and dedicated Student-t Moneyline v13 using cached V13 extras."""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import t as t_dist
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge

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

from model_prediction.features.ncaab_v13_features import (
    V13_SPREAD_EXTRA_NAMES,
    V13_TOTAL_EXTRA_NAMES,
    V13_VOL_EXTRA_NAMES,
)

EXTRA_PARQUET = REPO / "outputs" / "ncaab" / "v13_research" / "v13_extra_2022_2026.parquet"
SEED = 20261213

SPREAD_TOP_V13: tuple[str, ...] = (
    "v13_star_gmsc_shock_diff",
    "v13_gmsc_avail_prev1_diff",
    "v13_gmsc_out3_diff",
    "v13_star_return_prev1_diff",
    "v13_dreb_d_diff",
    "v13_dreb_o_diff",
    "v13_twop_d_diff",
    "v13_int_pts_d_diff",
    "v13_tov5_shift_o_diff",
    "v13_conf_prior_diff",
    "v13_pyth_luck_diff",
    "v13_close_luck_diff",
    "v13_streak_diff",
    "v13_top1_gmsc_share_diff",
    "v13_pace_centered_x_v7",
)

TOTAL_TOP_V13: tuple[str, ...] = (
    "v13_ot_infl_sum",
    "v13_tot_reg40_k8",
    "v13_tot_reg40_diff_anc",
    "v13_pace40_sum",
    "v13_ewma5_reg_tot_diff_anc",
    "v13_non_neut_tot_venue_split",
    "v13_ot_short_rest_sum",
    "v13_twop_o_sum",
    "v13_twop_d_sum",
    "v13_int_pts_d_sum",
    "v13_dreb_o_sum",
    "v13_gmsc_rate_d_sum",
    "v13_clash_efg_sum",
    "v13_clash_orb_sum",
    "v13_star_gmsc_shock_sum",
    "v13_tot_sd_sum",
    "v13_pts_sd_sum",
    "v13_poss_sd_sum",
)


def _imp_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    md = np.nanmedian(x, axis=0)
    md = np.where(np.isnan(md), 0.0, md)
    xi = np.where(np.isnan(x), md, x)
    mu = np.mean(xi, axis=0)
    sd = np.std(xi, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (xi - mu) / sd, md, mu, sd


def _imp_app(x: np.ndarray, md: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    xi = np.where(np.isnan(x), md, x)
    return (xi - mu) / sd


def _opt_weights(preds: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    P = np.column_stack(preds)
    k = P.shape[1]

    def obj(w: np.ndarray) -> float:
        wn = np.maximum(w, 0.0)
        s = float(np.sum(wn))
        wn = wn / s if s > 0 else np.ones(k) / k
        return float(np.mean((y - P @ wn) ** 2))

    res = minimize(obj, np.ones(k) / k, bounds=[(0.0, 1.0)] * k)
    wn = np.maximum(res.x, 0.0)
    return wn / float(np.sum(wn))


def tune_spread_and_ml(ext_df: pd.DataFrame) -> None:
    print("================ TUNING SPREAD V13 + DEDICATED ML V13 (<=2026 OOF) ================", flush=True)
    m = pd.read_parquet(REPO / "outputs" / "ncaab" / "spread_v9" / "features_2022_2026.parquet")
    m["event_id"] = m["event_id"].astype(str)
    m = m.merge(
        ext_df[["event_id", *V13_SPREAD_EXTRA_NAMES, *V13_VOL_EXTRA_NAMES]], on="event_id", how="left"
    )

    f_cols = [c for c in m.columns if c.startswith("f_")]
    v13_all = list(V13_SPREAD_EXTRA_NAMES)
    v13_top = list(SPREAD_TOP_V13)

    y = m["y"].to_numpy(float)
    line = m["line_spread_home"].to_numpy(float)
    base = m["v7_mean"].to_numpy(float)
    sc_ref = np.maximum(m["v7_scale"].to_numpy(float), 3.0)
    n_min = m["n_min"].to_numpy(float)
    neut = m["neutral"].astype(float).to_numpy()
    season = m["season"].to_numpy(int)
    dates = m["game_date"].astype(str).to_numpy()
    early_m = np.array([int(d[5:7]) in (11, 12) for d in dates])
    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    mask_sp = mask_oof & ~np.isnan(line) & ~np.isnan(y) & (np.abs(y - line) > 1e-6)
    mask_ml = mask_oof & (np.abs(y) > 1e-6)

    X_base = m[f_cols].to_numpy(float)
    X_s1 = np.column_stack([X_base, np.nan_to_num(m[v13_all].to_numpy(float), 0.0)])
    X_s1n = -X_s1

    # Train Stage 1: BOTH MSE residual (for Spread) AND Huber/Winsor-22 residual (for Moneyline close games!)
    s1_r, s1_x, s1_h, s1_xhub = np.zeros_like(y), np.zeros_like(y), np.zeros_like(y), np.zeros_like(y)
    s1_rhub = np.zeros_like(y)
    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        dec = np.power(0.90, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]
        res_hub = np.clip(y[tr], -24.0, 24.0) - np.clip(base[tr], -24.0, 24.0)
        xa, md, mu, sd = _imp_fit(X_s1[tr])
        xb, xbn = _imp_app(X_s1[te], md, mu, sd), _imp_app(X_s1n[te], md, mu, sd)
        r1 = Ridge(alpha=550.0, fit_intercept=False).fit(xa, res, sample_weight=dec)
        x1 = xgb.XGBRegressor(
            max_depth=3,
            learning_rate=0.025,
            n_estimators=220,
            min_child_weight=150,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=25.0,
            random_state=SEED,
            n_jobs=-1,
            base_score=0.0,
        ).fit(np.column_stack([X_s1[tr], neut[tr]]), res, sample_weight=dec)
        h1 = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.02,
            max_iter=180,
            min_samples_leaf=220,
            l2_regularization=20.0,
            random_state=SEED,
        ).fit(xa, res, sample_weight=dec)
        # Huber-damped linear + XGB for close-game Moneyline boundary
        rh = Ridge(alpha=650.0, fit_intercept=False).fit(xa, res_hub, sample_weight=dec)
        xh = xgb.XGBRegressor(
            max_depth=3,
            learning_rate=0.02,
            n_estimators=200,
            min_child_weight=180,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=35.0,
            random_state=SEED,
            n_jobs=-1,
            base_score=0.0,
        ).fit(np.column_stack([X_s1[tr], neut[tr]]), res_hub, sample_weight=dec)

        s1_r[te] = 0.5 * (r1.predict(xb) - r1.predict(xbn))
        s1_x[te] = 0.5 * (
            x1.predict(np.column_stack([X_s1[te], neut[te]]))
            - x1.predict(np.column_stack([X_s1n[te], neut[te]]))
        )
        s1_h[te] = 0.5 * (h1.predict(xb) - h1.predict(xbn))
        s1_rhub[te] = 0.5 * (rh.predict(xb) - rh.predict(xbn))
        s1_xhub[te] = 0.5 * (
            xh.predict(np.column_stack([X_s1[te], neut[te]]))
            - xh.predict(np.column_stack([X_s1n[te], neut[te]]))
        )

    w1 = _opt_weights([s1_r[mask_oof], s1_x[mask_oof], s1_h[mask_oof]], (y - base)[mask_oof])
    mf_13 = base + w1[0] * s1_r + w1[1] * s1_x + w1[2] * s1_h
    mf_hub = base + 0.70 * s1_rhub + 0.30 * s1_xhub
    print(
        f"  S1 MSE RMSE={np.sqrt(np.mean((y - mf_13)[mask_oof] ** 2)):.4f} (w={[round(float(z), 3) for z in w1]})",
        flush=True,
    )

    # ---- PART 1: SPREAD STAGE 2 PRUNED FEATURE ABLATION ----
    X_top = np.nan_to_num(m[v13_top].to_numpy(float), 0.0)
    gap = mf_13 - line
    X2_base = np.column_stack(
        [line, np.abs(line), gap, base - line, np.abs(gap), n_min, neut, sc_ref, X_base]
    )
    X2n_base = np.column_stack(
        [-line, np.abs(line), -gap, -(base - line), np.abs(gap), n_min, neut, sc_ref, -X_base]
    )
    X2_pruned = np.column_stack([X2_base, X_top])
    X2n_pruned = np.column_stack([X2n_base, -X_top])
    X2_top_only = np.column_stack([line, gap, base - line, X_top])
    X2n_top_only = np.column_stack([-line, -gap, -(base - line), -X_top])

    for label, X2, X2n in (
        ("Base63 + mf13 gap", X2_base, X2n_base),
        ("Base63 + Top15 V13", X2_pruned, X2n_pruned),
        ("Minimal Top15 + gaps", X2_top_only, X2n_top_only),
    ):
        sp_r4, sp_el, sp_x2, sp_et = (
            np.full(len(y), np.nan),
            np.full(len(y), np.nan),
            np.full(len(y), np.nan),
            np.full(len(y), np.nan),
        )
        for s in (2023, 2024, 2025, 2026):
            tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
            te = (season == s) & ~np.isnan(line)
            rtr = np.clip((y - line)[tr], -25.0, 25.0)
            dec = np.power(0.92, np.maximum(s - season[tr] - 1, 0))
            xa, md, mu, sd = _imp_fit(X2[tr])
            xb, xbn = _imp_app(X2[te], md, mu, sd), _imp_app(X2n[te], md, mu, sd)
            mr = Ridge(alpha=4500.0).fit(xa, rtr, sample_weight=dec)
            mel = ElasticNet(alpha=0.14, l1_ratio=0.40, max_iter=1200, random_state=SEED).fit(xa, rtr)
            mx = xgb.XGBRegressor(
                max_depth=2,
                learning_rate=0.015,
                n_estimators=200,
                min_child_weight=320,
                subsample=0.75,
                colsample_bytree=0.50,
                reg_lambda=45.0,
                random_state=SEED,
                n_jobs=-1,
                base_score=0.0,
            ).fit(X2[tr], rtr, sample_weight=dec)
            met = ExtraTreesRegressor(
                n_estimators=220,
                max_depth=4,
                min_samples_leaf=240,
                max_features=0.50,
                random_state=SEED,
                n_jobs=-1,
            ).fit(xa, rtr, sample_weight=dec)
            sp_r4[te] = line[te] + 0.5 * (mr.predict(xb) - mr.predict(xbn))
            sp_el[te] = line[te] + 0.5 * (mel.predict(xb) - mel.predict(xbn))
            sp_x2[te] = line[te] + 0.5 * (mx.predict(X2[te]) - mx.predict(X2n[te]))
            sp_et[te] = line[te] + 0.5 * (met.predict(xb) - met.predict(xbn))

        for mnm, pr in (
            ("r4(4500)", sp_r4),
            ("el", sp_el),
            ("xgb", sp_x2),
            ("et4", sp_et),
            ("Mix(35el+25r4+25x+15et)", 0.35 * sp_el + 0.25 * sp_r4 + 0.25 * sp_x2 + 0.15 * sp_et),
            ("Mix(35el+40r4+20x+5et)", 0.35 * sp_el + 0.40 * sp_r4 + 0.20 * sp_x2 + 0.05 * sp_et),
            ("Mix(40el+40r4+20x)", 0.40 * sp_el + 0.40 * sp_r4 + 0.20 * sp_x2),
            ("Mix(45el+35x+20et)", 0.45 * sp_el + 0.35 * sp_x2 + 0.20 * sp_et),
        ):
            r_all = np.sqrt(np.mean((y - pr)[mask_sp] ** 2))
            r_nd = np.sqrt(np.mean((y - pr)[mask_sp & early_m] ** 2))
            scm = (
                minimize_scalar(
                    lambda m_, _pr=pr: float(
                        -np.mean(
                            t_dist.logpdf((y - _pr)[mask_sp] / np.maximum(m_ * sc_ref[mask_sp], 3.0), df=18.0)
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
            print(
                f"    SP [{label:<20} | {mnm:<23}] RMSE={r_all:.4f} (ND={r_nd:.4f}) LL={ll:.5f} Hit={hit * 100:.2f}%",
                flush=True,
            )

    # ---- PART 2: DEDICATED MONEYLINE NLL-OPTIMIZED STUDENT-T MODEL ----
    print("\n  --- Dedicated Moneyline NLL-Optimized Parametric Student-t Walk-Forward ---", flush=True)
    ew = np.exp(-np.maximum(n_min, 0.0) / 8.0)
    # Interpretable physical ML scale drivers: [pace40_z, par3_z, tot_sd_z, ew, |mf|/10 - 1, neut, top1_gmsc_z]
    vol_map = {c: np.nan_to_num(m[c].to_numpy(float), 0.0) for c in V13_VOL_EXTRA_NAMES}
    Z_vol = np.column_stack(
        [
            (vol_map["v13_vol_pace40_sum"] - 136.0) / 8.0,
            (vol_map["v13_vol_par3_sum"] - 0.72) / 0.08,
            (vol_map["v13_vol_tot_sd_sum"] - 35.0) / 6.0,
            ew - 0.25,
            (np.abs(mf_13) - 10.0) / 10.0,
            neut - 0.15,
            (vol_map["v13_vol_top1_gmsc_sum"] - 0.44) / 0.10,
        ]
    )
    # Antisymmetric ML mean refinement features
    sp_map = {c: np.nan_to_num(m[c].to_numpy(float), 0.0) for c in V13_SPREAD_EXTRA_NAMES}
    Z_mu = np.column_stack(
        [
            mf_hub - mf_13,
            sp_map["v13_star_gmsc_shock_diff"],
            sp_map["v13_gmsc_avail_prev1_diff"],
            sp_map["v13_pyth_luck_diff"],
            sp_map["v13_close_luck_diff"],
            sp_map["v13_conf_prior_diff"],
            sp_map["v13_dreb_d_diff"],
        ]
    )
    p_oof_hom = np.full(len(y), np.nan)
    p_oof_hub_hom = np.full(len(y), np.nan)
    p_oof_het = np.full(len(y), np.nan)
    p_oof_muhom = np.full(len(y), np.nan)
    p_oof_muhet = np.full(len(y), np.nan)
    mf_blend_ml = 0.55 * mf_13 + 0.45 * mf_hub
    y_bin = (y > 0).astype(float)

    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & (np.abs(y) > 1e-6)
        te = (season == s) & (np.abs(y) > 1e-6)

        # Fit homogeneous multiplier + df strictly on prior seasons
        def _loss_hom(p_: np.ndarray, _tr: np.ndarray = tr) -> float:
            sc_ = np.maximum(p_[0] * sc_ref[_tr], 3.0)
            pr_ = np.clip(1.0 - t_dist.cdf(-mf_13[_tr] / sc_, df=p_[1]), 1e-6, 1.0 - 1e-6)
            return float(-np.mean(y_bin[_tr] * np.log(pr_) + (1.0 - y_bin[_tr]) * np.log(1.0 - pr_)))

        rhom = minimize(
            _loss_hom, np.array([1.02, 16.0]), bounds=[(0.7, 1.5), (6.0, 45.0)], method="L-BFGS-B"
        )
        p_oof_hom[te] = np.clip(
            1.0 - t_dist.cdf(-mf_13[te] / np.maximum(rhom.x[0] * sc_ref[te], 3.0), df=rhom.x[1]),
            1e-6,
            1.0 - 1e-6,
        )

        def _loss_hh(p_: np.ndarray, _tr: np.ndarray = tr) -> float:
            sc_ = np.maximum(p_[0] * sc_ref[_tr], 3.0)
            pr_ = np.clip(1.0 - t_dist.cdf(-mf_blend_ml[_tr] / sc_, df=p_[1]), 1e-6, 1.0 - 1e-6)
            return float(-np.mean(y_bin[_tr] * np.log(pr_) + (1.0 - y_bin[_tr]) * np.log(1.0 - pr_)))

        rhh = minimize(_loss_hh, np.array([1.02, 16.0]), bounds=[(0.7, 1.5), (6.0, 45.0)], method="L-BFGS-B")
        p_oof_hub_hom[te] = np.clip(
            1.0 - t_dist.cdf(-mf_blend_ml[te] / np.maximum(rhh.x[0] * sc_ref[te], 3.0), df=rhh.x[1]),
            1e-6,
            1.0 - 1e-6,
        )

        # Fit strongly-L2-regularized heteroscedastic log-scale directly minimizing ML LogLoss
        n_v = Z_vol.shape[1]

        def _loss_het(p_: np.ndarray, _tr: np.ndarray = tr, _nv: int = n_v) -> float:
            m0, df_, bv = p_[0], p_[1], p_[2 : 2 + _nv]
            ls = np.clip(Z_vol[_tr] @ bv, -0.35, 0.35)
            sc_ = np.maximum(m0 * sc_ref[_tr] * np.exp(ls), 3.0)
            pr_ = np.clip(1.0 - t_dist.cdf(-mf_13[_tr] / sc_, df=df_), 1e-6, 1.0 - 1e-6)
            return float(
                -np.mean(y_bin[_tr] * np.log(pr_) + (1.0 - y_bin[_tr]) * np.log(1.0 - pr_))
                + 0.025 * np.sum(bv**2)
            )

        x0_h = np.concatenate([[rhom.x[0], rhom.x[1]], np.zeros(n_v)])
        bnds_h = [(0.7, 1.5), (6.0, 45.0)] + [(-0.4, 0.4)] * n_v
        rhet = minimize(_loss_het, x0_h, bounds=bnds_h, method="L-BFGS-B")
        ls_te = np.clip(Z_vol[te] @ rhet.x[2 : 2 + n_v], -0.35, 0.35)
        p_oof_het[te] = np.clip(
            1.0
            - t_dist.cdf(-mf_13[te] / np.maximum(rhet.x[0] * sc_ref[te] * np.exp(ls_te), 3.0), df=rhet.x[1]),
            1e-6,
            1.0 - 1e-6,
        )

        # Pure Mu shift with Homo scale (strictly L2 regularized)
        z_tr, mdz, muz, sdz = _imp_fit(Z_mu[tr])
        z_te = _imp_app(Z_mu[te], mdz, muz, sdz)
        n_m = Z_mu.shape[1]

        def _loss_muhom(
            p_: np.ndarray, _tr: np.ndarray = tr, _nm: int = n_m, _ztr: np.ndarray = z_tr
        ) -> float:
            m0, df_, bm = p_[0], p_[1], p_[2 : 2 + _nm]
            mu_ = mf_13[_tr] + _ztr @ bm
            sc_ = np.maximum(m0 * sc_ref[_tr], 3.0)
            pr_ = np.clip(1.0 - t_dist.cdf(-mu_ / sc_, df=df_), 1e-6, 1.0 - 1e-6)
            return float(
                -np.mean(y_bin[_tr] * np.log(pr_) + (1.0 - y_bin[_tr]) * np.log(1.0 - pr_))
                + 0.005 * np.sum(bm**2)
            )

        rmh = minimize(
            _loss_muhom,
            np.concatenate([[rhom.x[0], rhom.x[1]], np.zeros(n_m)]),
            bounds=[(0.7, 1.5), (6.0, 45.0)] + [(-1.5, 1.5)] * n_m,
            method="L-BFGS-B",
        )
        p_oof_muhom[te] = np.clip(
            1.0
            - t_dist.cdf(
                -(mf_13[te] + z_te @ rmh.x[2:]) / np.maximum(rmh.x[0] * sc_ref[te], 3.0), df=rmh.x[1]
            ),
            1e-6,
            1.0 - 1e-6,
        )

        def _loss_joint(
            p_: np.ndarray, _tr: np.ndarray = tr, _nv: int = n_v, _nm: int = n_m, _ztr: np.ndarray = z_tr
        ) -> float:
            m0, df_ = p_[0], p_[1]
            bv = p_[2 : 2 + _nv]
            bm = p_[2 + _nv : 2 + _nv + _nm]
            mu_ = mf_13[_tr] + _ztr @ bm
            ls = np.clip(Z_vol[_tr] @ bv, -0.35, 0.35)
            sc_ = np.maximum(m0 * sc_ref[_tr] * np.exp(ls), 3.0)
            pr_ = np.clip(1.0 - t_dist.cdf(-mu_ / sc_, df=df_), 1e-6, 1.0 - 1e-6)
            return float(
                -np.mean(y_bin[_tr] * np.log(pr_) + (1.0 - y_bin[_tr]) * np.log(1.0 - pr_))
                + 0.025 * np.sum(bv**2)
                + 0.005 * np.sum(bm**2)
            )

        x0_j = np.concatenate([[rhet.x[0], rhet.x[1]], rhet.x[2 : 2 + n_v], np.zeros(n_m)])
        bnds_j = [(0.7, 1.5), (6.0, 45.0)] + [(-0.4, 0.4)] * n_v + [(-1.5, 1.5)] * n_m
        rjt = minimize(_loss_joint, x0_j, bounds=bnds_j, method="L-BFGS-B")
        mu_te = mf_13[te] + z_te @ rjt.x[2 + n_v :]
        ls_j = np.clip(Z_vol[te] @ rjt.x[2 : 2 + n_v], -0.35, 0.35)
        p_oof_muhet[te] = np.clip(
            1.0 - t_dist.cdf(-mu_te / np.maximum(rjt.x[0] * sc_ref[te] * np.exp(ls_j), 3.0), df=rjt.x[1]),
            1e-6,
            1.0 - 1e-6,
        )
        if s == 2026:
            print(
                f"    2026 learned vol weights: {[round(float(x), 4) for x in rjt.x[2 : 2 + n_v]]}, mu weights: {[round(float(x), 4) for x in rjt.x[2 + n_v :]]}",
                flush=True,
            )

    y_m = y_bin[mask_ml]
    for nm, pa in (
        ("WF Homo t (S1 MSE)", p_oof_hom),
        ("WF Homo t (S1+Huber)", p_oof_hub_hom),
        ("WF Hetero Vol t", p_oof_het),
        ("WF Mu-Shift Homo t", p_oof_muhom),
        ("WF Joint Mu+Vol t", p_oof_muhet),
    ):
        p = pa[mask_ml]
        ll = float(-np.mean(y_m * np.log(p) + (1.0 - y_m) * np.log(1.0 - p)))
        br = float(np.mean((p - y_m) ** 2))
        pe = pa[mask_ml & early_m]
        ye = y_bin[mask_ml & early_m]
        lle = float(-np.mean(ye * np.log(pe) + (1.0 - ye) * np.log(1.0 - pe)))
        print(f"    ML [{nm:<22}] LL={ll:.5f} Brier={br:.5f} | NOVDEC LL={lle:.5f}", flush=True)


def tune_total(ext_df: pd.DataFrame) -> None:
    print("\n================ TUNING TOTAL V13 (<=2026 OOF) ================", flush=True)
    data = s10.load("total", 2026)
    df = data["df"].copy()
    df["event_id"] = df["event_id"].astype(str)
    df = df.merge(
        ext_df[["event_id", *V13_TOTAL_EXTRA_NAMES, *V13_VOL_EXTRA_NAMES]], on="event_id", how="left"
    )

    f_cols = [c for c in df.columns if c.startswith("alt_") and c != "alt_anchor"]
    v13_all = list(V13_TOTAL_EXTRA_NAMES)
    v13_top = list(TOTAL_TOP_V13)

    y = df["y"].to_numpy(float)
    line = df["line_total"].to_numpy(float)
    base = df["alt_anchor"].to_numpy(float)
    n_min = df["n_min"].to_numpy(float)
    neut = df["neutral"].astype(float).to_numpy()
    season = df["season"].to_numpy(int)
    dates = df["game_date"].astype(str).to_numpy()
    early_m = np.array([int(d[5:7]) in (11, 12) for d in dates])
    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    mask_tot = mask_oof & ~np.isnan(line) & ~np.isnan(y) & (np.abs(y - line) > 1e-6)

    X_base = np.nan_to_num(df[f_cols].to_numpy(float), 0.0)
    X_s1 = np.column_stack([X_base, np.nan_to_num(df[v13_all].to_numpy(float), 0.0)])
    X_top = np.nan_to_num(df[v13_top].to_numpy(float), 0.0)
    X_vol = np.nan_to_num(df[list(V13_VOL_EXTRA_NAMES)].to_numpy(float), 0.0)

    s1_r, s1_x, s1_h = np.zeros_like(y), np.zeros_like(y), np.zeros_like(y)
    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        dec = np.power(0.88, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]
        xa, md, mu, sd = _imp_fit(X_s1[tr])
        xb = _imp_app(X_s1[te], md, mu, sd)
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
                n_jobs=-1,
                base_score=0.0,
            )
            .fit(np.column_stack([X_s1[tr], base[tr], n_min[tr]]), res, sample_weight=dec)
            .predict(np.column_stack([X_s1[te], base[te], n_min[te]]))
        )
        s1_h[te] = (
            HistGradientBoostingRegressor(
                max_depth=3,
                learning_rate=0.02,
                max_iter=200,
                min_samples_leaf=240,
                l2_regularization=20.0,
                random_state=SEED,
            )
            .fit(xa, res, sample_weight=dec)
            .predict(xb)
        )
    w1 = _opt_weights([s1_r[mask_oof], s1_x[mask_oof], s1_h[mask_oof]], (y - base)[mask_oof])
    mf_nt = base + w1[0] * s1_r + w1[1] * s1_x + w1[2] * s1_h
    lv400 = tv.tracker_levels(season, dates, y - mf_nt, 400.0)
    lv150 = tv.tracker_levels(season, dates, y - mf_nt, 150.0)
    mf = mf_nt + np.where(mask_oof, 0.70 * lv400 + 0.30 * lv150, 0.0)
    print(
        f"  Total S1 RMSE={np.sqrt(np.mean((y - mf)[mask_oof] ** 2)):.4f} (ND={np.sqrt(np.mean((y - mf)[mask_oof & early_m] ** 2)):.4f})",
        flush=True,
    )

    gap = mf - line
    ew = np.exp(-np.maximum(n_min, 0.0) / 8.0)
    z = lambda nm: np.nan_to_num(df[f"alt_{nm}"].to_numpy(float), 0.0)
    X2_base_core = np.column_stack(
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
            X_base,
        ]
    )
    X2_top = np.column_stack([X2_base_core, X_top])
    X2_full = np.column_stack([X2_base_core, np.nan_to_num(df[v13_all].to_numpy(float), 0.0)])

    for label, X2 in (
        ("V7 base + S1v13 gap", X2_base_core),
        ("V7 + Top18 V13", X2_top),
        ("V7 + All30 V13", X2_full),
    ):
        tr_r, tr_el, tr_x, tr_et5, tr_h = [np.full(len(y), np.nan) for _ in range(5)]
        vol = np.ones(len(y))
        Xv = np.column_stack([line, np.abs(gap), np.log1p(np.maximum(n_min, 0.0)), neut, X_vol])
        for s in (2023, 2024, 2025, 2026):
            tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
            te = (season == s) & ~np.isnan(line)
            dec = np.power(0.90, np.maximum(s - season[tr] - 1, 0))
            rtr = np.clip((y - line)[tr], -28.0, 28.0)
            xa, md, mu, sd = _imp_fit(X2[tr])
            xb = _imp_app(X2[te], md, mu, sd)
            mr = Ridge(alpha=2400.0).fit(xa, rtr, sample_weight=dec)
            mel = ElasticNet(alpha=0.14, l1_ratio=0.35, max_iter=1200, random_state=SEED).fit(xa, rtr)
            mx = xgb.XGBRegressor(
                max_depth=2,
                learning_rate=0.015,
                n_estimators=220,
                min_child_weight=300,
                subsample=0.75,
                colsample_bytree=0.50,
                reg_lambda=45.0,
                random_state=SEED,
                n_jobs=-1,
                base_score=0.0,
            ).fit(X2[tr], rtr, sample_weight=dec)
            met5 = ExtraTreesRegressor(
                n_estimators=260,
                max_depth=5,
                min_samples_leaf=220,
                max_features=0.50,
                random_state=SEED,
                n_jobs=-1,
            ).fit(xa, rtr, sample_weight=dec)
            mh = HistGradientBoostingRegressor(
                max_depth=3,
                learning_rate=0.015,
                max_iter=180,
                min_samples_leaf=300,
                l2_regularization=25.0,
                random_state=SEED,
            ).fit(xa, rtr, sample_weight=dec)
            tr_r[te] = line[te] + mr.predict(xb)
            tr_el[te] = line[te] + mel.predict(xb)
            tr_x[te] = line[te] + mx.predict(X2[te])
            tr_et5[te] = line[te] + met5.predict(xb)
            tr_h[te] = line[te] + mh.predict(xb)

            xv_tr, mdv, muv, sdv = _imp_fit(Xv[tr])
            xv_te = _imp_app(Xv[te], mdv, muv, sdv)
            lvt = np.log(np.clip(np.abs(y[tr] - (line[tr] + mr.predict(xa))), 2.5, 45.0))
            vr = Ridge(alpha=700.0).fit(xv_tr, lvt)
            vh = HistGradientBoostingRegressor(
                max_depth=2,
                learning_rate=0.015,
                max_iter=100,
                min_samples_leaf=450,
                l2_regularization=30.0,
                random_state=SEED,
            ).fit(xv_tr, lvt)
            vol[te] = np.exp(
                np.clip(
                    (0.55 * vr.predict(xv_te) + 0.45 * vh.predict(xv_te))
                    - float(np.mean(0.55 * vr.predict(xv_tr) + 0.45 * vh.predict(xv_tr))),
                    -0.15,
                    0.16,
                )
            )

        for mnm, pr in (
            ("MixA(60et5+25x+10el+5h)", 0.60 * tr_et5 + 0.25 * tr_x + 0.10 * tr_el + 0.05 * tr_h),
            ("MixB(50et5+30x+10r+10el)", 0.50 * tr_et5 + 0.30 * tr_x + 0.10 * tr_r + 0.10 * tr_el),
            ("MixC(55et5+30x+15h)", 0.55 * tr_et5 + 0.30 * tr_x + 0.15 * tr_h),
        ):
            r_all = np.sqrt(np.mean((y - pr)[mask_tot] ** 2))
            r_nd = np.sqrt(np.mean((y - pr)[mask_tot & early_m] ** 2))
            scm = (
                minimize_scalar(
                    lambda sc_, _pr=pr, _vol=vol: float(
                        -np.mean(
                            t_dist.logpdf(
                                (y - _pr)[mask_tot] / np.maximum(sc_ * _vol[mask_tot], 6.0), df=18.0
                            )
                            - np.log(np.maximum(sc_ * _vol[mask_tot], 6.0))
                        )
                    ),
                    bounds=(10.0, 25.0),
                    method="bounded",
                ).x
                * 1.015
            )
            sc = np.maximum(scm * vol[mask_tot], 6.0)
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
            print(
                f"    TOT [{label:<20} | {mnm:<25}] RMSE={r_all:.4f} (ND={r_nd:.4f}) LL={ll:.5f} Hit={hit * 100:.2f}%",
                flush=True,
            )


if __name__ == "__main__":
    t0 = time.monotonic()
    ext = pd.read_parquet(EXTRA_PARQUET)
    tune_spread_and_ml(ext)
    tune_total(ext)
    print(f"\nDone in {time.monotonic() - t0:.1f}s")
