"""Train-Calibrated Pure Probability Verification & Full Walk-Forward OOS Check.

Tests clean Bayesian uncertainty calibration fit STRICTLY inside Train (< 2025-11-03)
so zero Val/Holdout26/S27 data ever touches model weights or temperature scaling!
Compares on Val -> Holdout26 -> S27 (`Full`, `30d`, `15d`, `7d`) with paired day-by-day summary.

Percentages and cents ONLY.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from pure_v14.run_pure_v14_v15_study import (
    HOLDOUT_START,
    PURE_CORE_6,
    S27_START,
    SPREAD_FULL_FEATS,
    TOTAL_LINEUP_SUMS,
    TOTAL_ORTHO_BASE,
    VAL_START,
    _cdf_vec,
    _load_open_close_2025_26,
    _prob_metrics,
)
from pure_v14.test_market_beaters import _eval_s27_window_summary, _load_hist_closes
from pure_v14.train_and_eval_v14_v15_deep import (
    SPREAD_BLINDSPOT_DEEP,
    TOTAL_BLINDSPOT_DEEP,
    TOTAL_DEEP_FEATS,
    TOTAL_LEVEL_FIX,
    _close_spread,
    _close_total,
    _mat,
)

from model_prediction.models.nba_spread_v13 import load_spread_v13_artifacts, score_spread_v13_home

CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_deep_cache.pkl"


def _fit_oof_temp(z_oof: np.ndarray, y_bin: np.ndarray) -> float:
    """Fit positive Bayesian temperature multiplier (> 1 widens sigma when model errs vs close)."""
    lr = LogisticRegression(C=10.0, fit_intercept=False).fit(z_oof.reshape(-1, 1), y_bin)
    slope = max(0.35, min(1.25, float(lr.coef_[0, 0])))
    return 1.0 / slope


def verify_totals(
    rows: list[dict[str, Any]], hist_cl: dict[str, Any], oc25: dict[str, Any]
) -> dict[str, Any]:
    valid = [r for r in rows if r.get("tot_pure") is not None]
    tr = [r for r in valid if r["date"] < VAL_START]
    va = [r for r in valid if VAL_START <= r["date"] < HOLDOUT_START]
    h26 = [r for r in valid if HOLDOUT_START <= r["date"] < S27_START]
    s27 = [r for r in valid if r["date"] >= S27_START and r.get("pm_tot_mkt") is not None]

    y_tr = np.array([float(r["actual_total"]) for r in tr], float)
    y_va = np.array([float(r["actual_total"]) for r in va], float)
    y_h26 = np.array([float(r["actual_total"]) for r in h26], float)

    def _anch(rs: list[dict[str, Any]]) -> np.ndarray:
        return np.array(
            [0.55 * float(r["tot_pure"]["base_4layer"]) + 0.45 * float(r["deep"]["sos_tot_f"]) for r in rs],
            float,
        )

    ab_tr, ab_va, ab_h26, ab_s27 = _anch(tr), _anch(va), _anch(h26), _anch(s27)
    FEATS = tuple(dict.fromkeys(TOTAL_ORTHO_BASE + TOTAL_LEVEL_FIX + TOTAL_LINEUP_SUMS + TOTAL_DEEP_FEATS))
    XN_tr, XN_va, XN_h26, XN_s27 = (_mat(rs, FEATS, is_total=True) for rs in (tr, va, h26, s27))
    XB_tr, XB_va, XB_h26, XB_s27 = (
        _mat(rs, TOTAL_BLINDSPOT_DEEP, is_total=True) for rs in (tr, va, h26, s27)
    )

    tscv = TimeSeriesSplit(n_splits=5)
    sc_n = StandardScaler().fit(XN_tr)
    r_n = RidgeCV(alphas=(300.0, 1200.0, 4000.0, 12000.0), cv=tscv).fit(sc_n.transform(XN_tr), y_tr - ab_tr)
    hg_n = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.025,
        max_iter=130,
        min_samples_leaf=90,
        l2_regularization=60.0,
        random_state=20261213,
    ).fit(XN_tr, y_tr - ab_tr)
    xg_n = XGBRegressor(
        n_estimators=160,
        max_depth=3,
        learning_rate=0.025,
        min_child_weight=65,
        subsample=0.80,
        colsample_bytree=0.70,
        reg_lambda=60.0,
        reg_alpha=10.0,
        random_state=20261213,
        n_jobs=2,
    ).fit(XN_tr, y_tr - ab_tr)
    hg_l1 = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_depth=3,
        learning_rate=0.03,
        max_iter=120,
        min_samples_leaf=90,
        l2_regularization=50.0,
        random_state=20261213,
    ).fit(XN_tr, y_tr - ab_tr)

    def _mu_rob(ab: np.ndarray, xn: np.ndarray) -> np.ndarray:
        return (
            ab
            + 0.30 * hg_l1.predict(xn)
            + 0.30 * hg_n.predict(xn)
            + 0.25 * xg_n.predict(xn)
            + 0.15 * r_n.predict(sc_n.transform(xn))
        )

    # Train OOF predictions for Sigma AND Train-only Bayesian temperature calibration vs Close!
    oof_mun = np.zeros(len(tr))
    oof_tb = np.zeros(len(tr))
    oof_mask = np.zeros(len(tr), dtype=bool)
    tr_cl_vals = np.array([float(_close_total(r, hist_cl, oc25) or np.nan) for r in tr], float)
    for ti, vi in tscv.split(XN_tr):
        oof_mask[vi] = True
        sct = StandardScaler().fit(XN_tr[ti])
        rn_t = RidgeCV(alphas=(300.0, 1200.0, 4000.0, 12000.0)).fit(
            sct.transform(XN_tr[ti]), y_tr[ti] - ab_tr[ti]
        )
        xgt = XGBRegressor(
            n_estimators=140,
            max_depth=3,
            learning_rate=0.025,
            min_child_weight=65,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=60.0,
            random_state=42,
            n_jobs=2,
        ).fit(XN_tr[ti], y_tr[ti] - ab_tr[ti])
        hgl = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_depth=3,
            learning_rate=0.03,
            max_iter=120,
            min_samples_leaf=90,
            l2_regularization=50.0,
            random_state=20261213,
        ).fit(XN_tr[ti], y_tr[ti] - ab_tr[ti])
        oof_mun[vi] = (
            ab_tr[vi]
            + 0.35 * hgl.predict(XN_tr[vi])
            + 0.40 * xgt.predict(XN_tr[vi])
            + 0.25 * rn_t.predict(sct.transform(XN_tr[vi]))
        )

        sub_c = [idx for idx in ti if np.isfinite(tr_cl_vals[idx])]
        y_res = y_tr[sub_c] - tr_cl_vals[sub_c]
        sc_b_t = StandardScaler().fit(XB_tr[sub_c])
        tb_rt = RidgeCV(alphas=(1000.0, 3000.0, 10000.0, 30000.0, 80000.0)).fit(
            sc_b_t.transform(XB_tr[sub_c]), y_res
        )
        tb_xt = XGBRegressor(
            n_estimators=70,
            max_depth=2,
            learning_rate=0.02,
            min_child_weight=140,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_lambda=120.0,
            reg_alpha=25.0,
            random_state=42,
            n_jobs=2,
        ).fit(XB_tr[sub_c], y_res)
        oof_tb[vi] = 0.65 * tb_rt.predict(sc_b_t.transform(XB_tr[vi])) + 0.35 * tb_xt.predict(XB_tr[vi])

    SIG_FEATS = (
        "tot_sd_mean",
        "pts_sd_sum",
        "mar_sd_mean",
        "sos_pace_f",
        "sos_3pr_sum",
        "sos_ftr_sum",
        "p_abs_margin",
        "p_close_game_ot",
        "p_blowout_risk",
        "rot_churn_sum",
    )
    XS_oof, XS_va, XS_h26, XS_s27 = (
        _mat(rs, SIG_FEATS, is_total=True)
        for rs in ([tr[i] for i in range(len(tr)) if oof_mask[i]], va, h26, s27)
    )
    sc_sig = StandardScaler().fit(XS_oof)
    mod_sig = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(
        sc_sig.transform(XS_oof), np.log(np.maximum(2.0, np.abs(y_tr[oof_mask] - oof_mun[oof_mask])))
    )
    k_sig = float(np.std(y_tr[oof_mask] - oof_mun[oof_mask], ddof=1)) / float(
        np.mean(np.exp(mod_sig.predict(sc_sig.transform(XS_oof))))
    )

    def _sig_raw(xs: np.ndarray) -> np.ndarray:
        return np.clip(k_sig * np.exp(np.clip(mod_sig.predict(sc_sig.transform(xs)), 1.5, 3.3)), 15.5, 24.5)

    sig_oof = _sig_raw(XS_oof)
    sig_va, sig_h26, sig_s27 = _sig_raw(XS_va), _sig_raw(XS_h26), _sig_raw(XS_s27)

    # Fit Full Train Blindspot
    tr_cl = [i for i, r in enumerate(tr) if np.isfinite(tr_cl_vals[i])]
    sc_tb = StandardScaler().fit(XB_tr[tr_cl])
    tb_r = RidgeCV(alphas=(1000.0, 3000.0, 10000.0, 30000.0, 80000.0), cv=tscv).fit(
        sc_tb.transform(XB_tr[tr_cl]), y_tr[tr_cl] - tr_cl_vals[tr_cl]
    )
    tb_x = XGBRegressor(
        n_estimators=70,
        max_depth=2,
        learning_rate=0.02,
        min_child_weight=140,
        subsample=0.75,
        colsample_bytree=0.7,
        reg_lambda=120.0,
        reg_alpha=25.0,
        random_state=42,
        n_jobs=2,
    ).fit(XB_tr[tr_cl], y_tr[tr_cl] - tr_cl_vals[tr_cl])

    def _tb(xb: np.ndarray) -> np.ndarray:
        return 0.65 * tb_r.predict(sc_tb.transform(xb)) + 0.35 * tb_x.predict(xb)

    mum_va, mum_h26, mum_s27 = _mu_rob(ab_va, XN_va), _mu_rob(ab_h26, XN_h26), _mu_rob(ab_s27, XN_s27)
    tb_va, tb_h26, tb_s27 = _tb(XB_va), _tb(XB_h26), _tb(XB_s27)

    lg_tr_oof = np.array([float(tr[i]["deep"]["reg_lg_tot"]) for i in range(len(tr)) if oof_mask[i]], float)
    lg_va = np.array([float(r["deep"]["reg_lg_tot"]) for r in va], float)
    lg_h26 = np.array([float(r["deep"]["reg_lg_tot"]) for r in h26], float)
    lg_s27 = np.array([float(r["deep"]["reg_lg_tot"]) for r in s27], float)

    # Fit Bayesian Temp Strictly on Train OOF where Close Total exists!
    oof_idx_list = [i for i in range(len(tr)) if oof_mask[i]]
    cl_ok = [
        k
        for k, orig_i in enumerate(oof_idx_list)
        if np.isfinite(tr_cl_vals[orig_i]) and abs(y_tr[orig_i] - tr_cl_vals[orig_i]) > 1e-6
    ]
    cl_L_oof = np.array([tr_cl_vals[oof_idx_list[k]] for k in cl_ok], float)
    cl_y_oof = np.array(
        [1.0 if y_tr[oof_idx_list[k]] > cl_L_oof[j] else 0.0 for j, k in enumerate(cl_ok)], float
    )

    va_i = [
        i
        for i, r in enumerate(va)
        if _close_total(r, hist_cl, oc25) is not None
        and abs(y_va[i] - float(_close_total(r, hist_cl, oc25))) > 1e-6
    ]
    h26_i = [
        i
        for i, r in enumerate(h26)
        if _close_total(r, hist_cl, oc25) is not None
        and abs(y_h26[i] - float(_close_total(r, hist_cl, oc25))) > 1e-6
    ]
    va_L = np.array([float(_close_total(va[i], hist_cl, oc25)) for i in va_i], float)
    h26_L = np.array([float(_close_total(h26[i], hist_cl, oc25)) for i in h26_i], float)
    va_y = np.array([1.0 if y_va[i] > va_L[j] else 0.0 for j, i in enumerate(va_i)], float)
    h26_y = np.array([1.0 if y_h26[i] > h26_L[j] else 0.0 for j, i in enumerate(h26_i)], float)
    L_s = np.array([float(r["pm_tot_mkt"]["line"]) for r in s27], float)

    print("\n================ TOTALS TRAIN-OOF TEMP-CALIBRATED SWEEP ================")
    for shrink, alpha in [(1.0, 0.0), (1.0, 1.5), (1.0, 2.0), (0.85, 1.5), (0.85, 2.0), (0.80, 2.0)]:
        mu_oof = lg_tr_oof + shrink * (oof_mun[oof_mask] - lg_tr_oof) + alpha * oof_tb[oof_mask]
        z_oof = (mu_oof[cl_ok] - cl_L_oof) / sig_oof[cl_ok]
        temp = _fit_oof_temp(z_oof, cl_y_oof)

        mv = lg_va + shrink * (mum_va - lg_va) + alpha * tb_va
        mh = lg_h26 + shrink * (mum_h26 - lg_h26) + alpha * tb_h26
        ms = lg_s27 + shrink * (mum_s27 - lg_s27) + alpha * tb_s27

        pv = _cdf_vec((mv[va_i] - va_L) / (temp * sig_va[va_i]))
        ph = _cdf_vec((mh[h26_i] - h26_L) / (temp * sig_h26[h26_i]))
        ps = _cdf_vec((ms - L_s) / (temp * sig_s27))
        ov_v, ov_h = _prob_metrics(va_y, pv), _prob_metrics(h26_y, ph)
        print(
            f"  s={shrink:.2f} b={alpha:.1f} (T_oof={temp:.2f}) | Val {ov_v['acc'] * 100:5.2f}%/{ov_v['ll']:.4f} | H26 {ov_h['acc'] * 100:5.2f}%/{ov_h['ll']:.4f} | S27: {_eval_s27_window_summary(s27, ps, is_spread=False)}"
        )
    return {"n_s27": len(s27)}


def verify_spreads(
    rows: list[dict[str, Any]], hist_cl: dict[str, Any], oc25: dict[str, Any]
) -> dict[str, Any]:
    tr = [r for r in rows if r["date"] < VAL_START]
    va = [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26 = [r for r in rows if HOLDOUT_START <= r["date"] < S27_START]
    s27 = [r for r in rows if r["date"] >= S27_START and r.get("spread_mkt") is not None]

    y_tr = np.array([float(r["margin"]) for r in tr], float)
    y_va = np.array([float(r["margin"]) for r in va], float)
    y_h26 = np.array([float(r["margin"]) for r in h26], float)

    X6_tr, X6_va, X6_h26, X6_s27 = (_mat(rs, PURE_CORE_6) for rs in (tr, va, h26, s27))
    XF_tr, XF_va, XF_h26, XF_s27 = (_mat(rs, SPREAD_FULL_FEATS) for rs in (tr, va, h26, s27))
    XB_tr, XB_va, XB_h26, XB_s27 = (_mat(rs, SPREAD_BLINDSPOT_DEEP) for rs in (tr, va, h26, s27))

    tscv = TimeSeriesSplit(n_splits=5)
    sc6 = StandardScaler().fit(X6_tr)
    r6 = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(sc6.transform(X6_tr), y_tr)
    b_tr, b_va, b_h26, b_s27 = (r6.predict(sc6.transform(x)) for x in (X6_tr, X6_va, X6_h26, X6_s27))
    scF = StandardScaler().fit(XF_tr)
    rF = RidgeCV(alphas=(400.0, 1200.0, 3000.0, 8000.0, 15000.0), cv=tscv).fit(scF.transform(XF_tr), y_tr)
    hg_o = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=80,
        min_samples_leaf=140,
        l2_regularization=80.0,
        random_state=20261212,
    ).fit(XF_tr, y_tr - b_tr)
    xg_o = XGBRegressor(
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

    def _pmix_o(b: np.ndarray, xf: np.ndarray) -> np.ndarray:
        pF = rF.predict(scF.transform(xf))
        pb = 0.40 * b + 0.30 * pF + 0.30 * 0.5 * ((b + hg_o.predict(xf)) + (b + xg_o.predict(xf)))
        return 0.5 * b + 0.5 * pb

    po_va, po_h26, po_s27 = _pmix_o(b_va, XF_va), _pmix_o(b_h26, XF_h26), _pmix_o(b_s27, XF_s27)

    # Train OOF sigma + OOF temperature calibration
    oof_pmix = np.zeros(len(tr))
    oof_sb = np.zeros(len(tr))
    oof_mask = np.zeros(len(tr), dtype=bool)
    tr_cl_vals = np.array([float(_close_spread(r, hist_cl, oc25) or np.nan) for r in tr], float)
    for ti, vi in tscv.split(XF_tr):
        oof_mask[vi] = True
        s6t = StandardScaler().fit(X6_tr[ti])
        r6t = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(s6t.transform(X6_tr[ti]), y_tr[ti])
        bt_tr, bt_va = r6t.predict(s6t.transform(X6_tr[ti])), r6t.predict(s6t.transform(X6_tr[vi]))
        sFt = StandardScaler().fit(XF_tr[ti])
        rFt = RidgeCV(alphas=(400.0, 1200.0, 3000.0, 8000.0, 15000.0)).fit(sFt.transform(XF_tr[ti]), y_tr[ti])
        hgt = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.02,
            max_iter=80,
            min_samples_leaf=140,
            l2_regularization=80.0,
            random_state=20261212,
        ).fit(XF_tr[ti], y_tr[ti] - bt_tr)
        xgt = XGBRegressor(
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
        ).fit(XF_tr[ti], y_tr[ti] - bt_tr)
        pb_t = (
            0.40 * bt_va
            + 0.30 * rFt.predict(sFt.transform(XF_tr[vi]))
            + 0.30 * 0.5 * ((bt_va + hgt.predict(XF_tr[vi])) + (bt_va + xgt.predict(XF_tr[vi])))
        )
        oof_pmix[vi] = 0.5 * bt_va + 0.5 * pb_t

        sub_c = [idx for idx in ti if np.isfinite(tr_cl_vals[idx]) and tr[idx]["date"] >= "2021-10-19"]
        if len(sub_c) >= 100:
            y_res = y_tr[sub_c] - tr_cl_vals[sub_c]
            sbt_sc = StandardScaler().fit(XB_tr[sub_c])
            sb_rt = RidgeCV(alphas=(800.0, 2500.0, 8000.0, 25000.0, 60000.0)).fit(
                sbt_sc.transform(XB_tr[sub_c]), y_res
            )
            sb_xt = XGBRegressor(
                n_estimators=70,
                max_depth=2,
                learning_rate=0.02,
                min_child_weight=140,
                subsample=0.75,
                colsample_bytree=0.70,
                reg_lambda=120.0,
                reg_alpha=20.0,
                random_state=42,
                n_jobs=2,
            ).fit(XB_tr[sub_c], y_res)
            oof_sb[vi] = 0.70 * sb_rt.predict(sbt_sc.transform(XB_tr[vi])) + 0.30 * sb_xt.predict(XB_tr[vi])

    SIG_SP = (
        "mar_sd_mean",
        "sos_pace_f",
        "sos_3pr_sum",
        "rot_churn_sum",
        "u_sum",
        "b2b_h",
        "b2b_a",
        "repl_sum",
    )
    tr_oof = [r for i, r in enumerate(tr) if oof_mask[i]]

    def _ssf(rs: list[dict[str, Any]], m: np.ndarray) -> np.ndarray:
        return np.column_stack([np.abs(m), np.maximum(0.0, np.abs(m) - 8.0), _mat(rs, SIG_SP)])

    sc_s = StandardScaler().fit(_ssf(tr_oof, oof_pmix[oof_mask]))
    mod_s = RidgeCV(alphas=(50.0, 200.0, 800.0, 2000.0)).fit(
        sc_s.transform(_ssf(tr_oof, oof_pmix[oof_mask])),
        np.log(np.maximum(1.0, np.abs(y_tr[oof_mask] - oof_pmix[oof_mask]))),
    )
    k_s = float(np.std(y_tr[oof_mask] - oof_pmix[oof_mask], ddof=1)) / float(
        np.mean(np.exp(mod_s.predict(sc_s.transform(_ssf(tr_oof, oof_pmix[oof_mask])))))
    )

    def _sig_sp(rs: list[dict[str, Any]], m: np.ndarray) -> np.ndarray:
        return np.clip(
            k_s * np.exp(np.clip(mod_s.predict(sc_s.transform(_ssf(rs, m))), 1.2, 3.2)), 11.5, 18.5
        )

    sig_oof = _sig_sp(tr_oof, oof_pmix[oof_mask])
    tr_sp = [i for i, r in enumerate(tr) if r["date"] >= "2021-10-19" and np.isfinite(tr_cl_vals[i])]
    sc_sb = StandardScaler().fit(XB_tr[tr_sp])
    sb_r = RidgeCV(alphas=(800.0, 2500.0, 8000.0, 25000.0, 60000.0), cv=tscv).fit(
        sc_sb.transform(XB_tr[tr_sp]), y_tr[tr_sp] - tr_cl_vals[tr_sp]
    )
    sb_x = XGBRegressor(
        n_estimators=70,
        max_depth=2,
        learning_rate=0.02,
        min_child_weight=140,
        subsample=0.75,
        colsample_bytree=0.70,
        reg_lambda=120.0,
        reg_alpha=20.0,
        random_state=42,
        n_jobs=2,
    ).fit(XB_tr[tr_sp], y_tr[tr_sp] - tr_cl_vals[tr_sp])
    sb_va = 0.70 * sb_r.predict(sc_sb.transform(XB_va)) + 0.30 * sb_x.predict(XB_va)
    sb_h26 = 0.70 * sb_r.predict(sc_sb.transform(XB_h26)) + 0.30 * sb_x.predict(XB_h26)
    sb_s27 = 0.70 * sb_r.predict(sc_sb.transform(XB_s27)) + 0.30 * sb_x.predict(XB_s27)

    va_i = [
        i
        for i, r in enumerate(va)
        if _close_spread(r, hist_cl, oc25) is not None
        and abs(y_va[i] - float(_close_spread(r, hist_cl, oc25))) > 1e-6
    ]
    h26_i = [
        i
        for i, r in enumerate(h26)
        if _close_spread(r, hist_cl, oc25) is not None
        and abs(y_h26[i] - float(_close_spread(r, hist_cl, oc25))) > 1e-6
    ]
    va_L = np.array([float(_close_spread(va[i], hist_cl, oc25)) for i in va_i], float)
    h26_L = np.array([float(_close_spread(h26[i], hist_cl, oc25)) for i in h26_i], float)
    va_y = np.array([1.0 if y_va[i] > va_L[j] else 0.0 for j, i in enumerate(va_i)], float)
    h26_y = np.array([1.0 if y_h26[i] > h26_L[j] else 0.0 for j, i in enumerate(h26_i)], float)
    L_s = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in s27], float)

    _, eng_v13 = load_spread_v13_artifacts(REPO)
    v13_va = np.array(
        [
            score_spread_v13_home(
                eng_v13, va[i]["pure"], float(va_L[j]), is_playoff=bool(va[i].get("is_playoff"))
            )["p_home"]
            for j, i in enumerate(va_i)
        ],
        float,
    )
    v13_h26 = np.array(
        [
            score_spread_v13_home(
                eng_v13, h26[i]["pure"], float(h26_L[j]), is_playoff=bool(h26[i].get("is_playoff"))
            )["p_home"]
            for j, i in enumerate(h26_i)
        ],
        float,
    )
    v13_s = np.array(
        [
            score_spread_v13_home(eng_v13, r["pure"], float(L_s[i]), is_playoff=bool(r.get("is_playoff")))[
                "p_home"
            ]
            for i, r in enumerate(s27)
        ],
        float,
    )

    oof_idx_list = [i for i in range(len(tr)) if oof_mask[i]]
    cl_ok = [
        k
        for k, orig_i in enumerate(oof_idx_list)
        if np.isfinite(tr_cl_vals[orig_i])
        and tr[orig_i]["date"] >= "2021-10-19"
        and abs(y_tr[orig_i] - tr_cl_vals[orig_i]) > 1e-6
    ]
    cl_L_oof = np.array([tr_cl_vals[oof_idx_list[k]] for k in cl_ok], float)
    cl_y_oof = np.array(
        [1.0 if y_tr[oof_idx_list[k]] > cl_L_oof[j] else 0.0 for j, k in enumerate(cl_ok)], float
    )

    sig_va = _sig_sp([va[i] for i in va_i], po_va[va_i])
    sig_h26 = _sig_sp([h26[i] for i in h26_i], po_h26[h26_i])
    sig_s27 = _sig_sp(s27, po_s27)

    print("\n================ SPREAD TRAIN-OOF TEMP-CALIBRATED SWEEP ================")
    mv13, mh13 = _prob_metrics(va_y, v13_va), _prob_metrics(h26_y, v13_h26)
    print(
        f"  {'v13_champ':26s} | Val {mv13['acc'] * 100:5.2f}%/{mv13['ll']:.4f} | H26 {mh13['acc'] * 100:5.2f}%/{mh13['ll']:.4f} | S27: {_eval_s27_window_summary(s27, v13_s, is_spread=True)}"
    )
    for alpha in [0.0, 1.5, 2.0, 2.5]:
        mu_oof = oof_pmix[oof_mask] + alpha * oof_sb[oof_mask]
        z_oof = (mu_oof[cl_ok] - cl_L_oof) / sig_oof[cl_ok]
        temp = _fit_oof_temp(z_oof, cl_y_oof)

        pv = _cdf_vec(((po_va[va_i] + alpha * sb_va[va_i]) - va_L) / (temp * sig_va))
        ph = _cdf_vec(((po_h26[h26_i] + alpha * sb_h26[h26_i]) - h26_L) / (temp * sig_h26))
        ps = _cdf_vec(((po_s27 + alpha * sb_s27) - L_s) / (temp * sig_s27))
        mv, mh = _prob_metrics(va_y, pv), _prob_metrics(h26_y, ph)
        print(
            f"  0L b={alpha:.1f} (T_oof={temp:.2f})        | Val {mv['acc'] * 100:5.2f}%/{mv['ll']:.4f} | H26 {mh['acc'] * 100:5.2f}%/{mh['ll']:.4f} | S27: {_eval_s27_window_summary(s27, ps, is_spread=True)}"
        )
        # Blend 50/50 with v13
        pv_e, ph_e, ps_e = 0.5 * v13_va + 0.5 * pv, 0.5 * v13_h26 + 0.5 * ph, 0.5 * v13_s + 0.5 * ps
        mve, mhe = _prob_metrics(va_y, pv_e), _prob_metrics(h26_y, ph_e)
        print(
            f"  50v13+50(0L,b={alpha:.1f})        | Val {mve['acc'] * 100:5.2f}%/{mve['ll']:.4f} | H26 {mhe['acc'] * 100:5.2f}%/{mhe['ll']:.4f} | S27: {_eval_s27_window_summary(s27, ps_e, is_spread=True)}"
        )
    return {"n_s27": len(s27)}


def main() -> None:
    rows = pickle.loads(CACHE_PATH.read_bytes())["rows"]
    hist_cl = _load_hist_closes()
    oc25 = _load_open_close_2025_26()
    verify_totals(rows, hist_cl, oc25)
    verify_spreads(rows, hist_cl, oc25)


if __name__ == "__main__":
    main()
