"""Finalize Walk-Forward Deep Spread (v14) & Total (v15) Models, Artifacts & Paired Report.

Strict discipline:
  - ZERO market/ESPN/PM price anchors in Spread v14-0L / v14-ens or Total v15-deep.
  - All weights, OOF sigma scalers, and Target-(b) Market-Blindspot heads fit STRICTLY
    on Train (< 2025-11-03). Zero S27 peeking (`s = 1.00` fixed from Train OOF slope!).
  - Evaluates Val -> Holdout26 -> S27 (`Full`, `30d`, `15d`, `7d`) + Day-by-Day Log.
  - Saves hash-verified research artifacts (`config/models/research/nba-spread-v14-deep.json`
    and `nba-total-v15-deep.json`) without altering any protected file.

Percentages and probability cents (`¢`) ONLY.
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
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
    _eval_pm_binary,
    _load_open_close_2025_26,
    _pm_fee,
    _prob_metrics,
    _reg_metrics,
)
from pure_v14.test_market_beaters import _load_hist_closes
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
from model_prediction.production_registry import compute_artifact_hash

CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_deep_cache.pkl"
OUT_MD = REPO / "outputs" / "nba" / "pure_v14" / "FINAL_DEEP_V14_V15_REPORT.md"
SP_PKL = REPO / "outputs" / "nba" / "pure_v14" / "nba_spread_v14_deep_bundle.pkl"
TOT_PKL = REPO / "outputs" / "nba" / "pure_v14" / "nba_total_v15_deep_bundle.pkl"
SP_ART = REPO / "config" / "models" / "research" / "nba-spread-v14-deep.json"
TOT_ART = REPO / "config" / "models" / "research" / "nba-total-v15-deep.json"


def _bet_pnl(p: float, ask_l: float, ask_s: float, y_l: float | None) -> tuple[bool, float]:
    """Return (won, net_units) for majority side vs market."""
    if y_l is None:
        return True, 0.0
    if p >= 0.5:
        price = float(ask_l)
        won = y_l > 0.5
    else:
        price = float(ask_s)
        won = y_l < 0.5
    fee = _pm_fee(price)
    if won:
        return True, (1.0 - price - fee) / max(0.01, price + fee)
    return False, -1.0


def _edge(p: float, ask_l: float, ask_s: float) -> float:
    return (float(p) - float(ask_l)) if p >= 0.5 else ((1.0 - float(p)) - float(ask_s))


def _s27_metrics(rs: list[dict[str, Any]], p: np.ndarray, *, is_spread: bool) -> dict[str, Any]:
    ask_l = (lambda r: r["spread_mkt"]["ask_home"]) if is_spread else (lambda r: r["pm_tot_mkt"]["ask_over"])
    ask_s = (lambda r: r["spread_mkt"]["ask_away"]) if is_spread else (lambda r: r["pm_tot_mkt"]["ask_under"])
    y_fn = (
        (lambda r: 1.0 if float(r["margin"]) > float(r["spread_mkt"]["threshold_home_margin"]) else 0.0)
        if is_spread
        else (
            lambda r: (
                1.0
                if float(r["actual_total"]) > float(r["pm_tot_mkt"]["line"])
                else (0.0 if float(r["actual_total"]) < float(r["pm_tot_mkt"]["line"]) else None)
            )
        )
    )
    y_bin = np.array(
        [
            (1.0 if float(r["margin"]) > float(r["spread_mkt"]["threshold_home_margin"]) else 0.0)
            if is_spread
            else (1.0 if float(r["actual_total"]) > float(r["pm_tot_mkt"]["line"]) else 0.0)
            for r in rs
        ],
        float,
    )
    pr = _prob_metrics(y_bin, p)
    pm = _eval_pm_binary(rs, p, ask_long_fn=ask_l, ask_short_fn=ask_s, y_long_fn=y_fn)
    sub = {}
    for label, d_cut in [("30d", "2026-11-13"), ("15d", "2026-11-28"), ("7d", "2026-12-06")]:
        idx = [i for i, r in enumerate(rs) if r["date"] >= d_cut]
        sub[label] = _eval_pm_binary(
            [rs[i] for i in idx], p[idx], ask_long_fn=ask_l, ask_short_fn=ask_s, y_long_fn=y_fn
        )["raw_ge_0"]["net"]
    return {
        "acc": pr["acc"],
        "ll": pr["ll"],
        "maj_w": pm["maj_all"]["w"],
        "maj_l": pm["maj_all"]["l"],
        "maj_net": pm["maj_all"]["net"],
        "g0": pm["raw_ge_0"],
        "g2": pm["raw_ge_2"],
        **sub,
    }


def main() -> None:
    rows = pickle.loads(CACHE_PATH.read_bytes())["rows"]
    hist_cl, oc25 = _load_hist_closes(), _load_open_close_2025_26()
    tscv = TimeSeriesSplit(n_splits=5)

    # =====================================================================
    # 1. SPREAD v14-deep & v14-ens-deep
    # =====================================================================
    tr_s = [r for r in rows if r["date"] < VAL_START]
    va_s = [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26_s = [r for r in rows if HOLDOUT_START <= r["date"] < S27_START]
    s27_s = [r for r in rows if r["date"] >= S27_START and r.get("spread_mkt") is not None]

    ys_tr = np.array([float(r["margin"]) for r in tr_s], float)
    ys_va = np.array([float(r["margin"]) for r in va_s], float)
    ys_h26 = np.array([float(r["margin"]) for r in h26_s], float)
    ys_s27 = np.array([float(r["margin"]) for r in s27_s], float)

    X6_tr, X6_va, X6_h26, X6_s27 = (_mat(rs, PURE_CORE_6) for rs in (tr_s, va_s, h26_s, s27_s))
    XF_tr, XF_va, XF_h26, XF_s27 = (_mat(rs, SPREAD_FULL_FEATS) for rs in (tr_s, va_s, h26_s, s27_s))
    XB_tr, XB_va, XB_h26, XB_s27 = (_mat(rs, SPREAD_BLINDSPOT_DEEP) for rs in (tr_s, va_s, h26_s, s27_s))

    sc6 = StandardScaler().fit(X6_tr)
    r6 = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(sc6.transform(X6_tr), ys_tr)
    b_tr = r6.predict(sc6.transform(X6_tr))
    scF = StandardScaler().fit(XF_tr)
    rF = RidgeCV(alphas=(400.0, 1200.0, 3000.0, 8000.0, 15000.0), cv=tscv).fit(scF.transform(XF_tr), ys_tr)
    hg_s = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=80,
        min_samples_leaf=140,
        l2_regularization=80.0,
        random_state=20261212,
    ).fit(XF_tr, ys_tr - b_tr)
    xg_s = XGBRegressor(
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
    ).fit(XF_tr, ys_tr - b_tr)

    def _pmix(x6: np.ndarray, xf: np.ndarray) -> np.ndarray:
        b = r6.predict(sc6.transform(x6))
        pb = (
            0.40 * b
            + 0.30 * rF.predict(scF.transform(xf))
            + 0.30 * 0.5 * ((b + hg_s.predict(xf)) + (b + xg_s.predict(xf)))
        )
        return 0.5 * b + 0.5 * pb

    mu_s_va, mu_s_h26, mu_s_s27 = _pmix(X6_va, XF_va), _pmix(X6_h26, XF_h26), _pmix(X6_s27, XF_s27)

    tr_sp = [
        i
        for i, r in enumerate(tr_s)
        if r["date"] >= "2021-10-19" and _close_spread(r, hist_cl, oc25) is not None
    ]
    y_sb_tr = np.array([ys_tr[i] - float(_close_spread(tr_s[i], hist_cl, oc25)) for i in tr_sp], float)
    sc_sb = StandardScaler().fit(XB_tr[tr_sp])
    sb_r = RidgeCV(alphas=(800.0, 2500.0, 8000.0, 25000.0, 60000.0), cv=tscv).fit(
        sc_sb.transform(XB_tr[tr_sp]), y_sb_tr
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
    ).fit(XB_tr[tr_sp], y_sb_tr)

    def _sb_pred(xb: np.ndarray) -> np.ndarray:
        return 0.70 * sb_r.predict(sc_sb.transform(xb)) + 0.30 * sb_x.predict(xb)

    sb_s_va, sb_s_h26, sb_s_s27 = _sb_pred(XB_va), _sb_pred(XB_h26), _sb_pred(XB_s27)

    # Spread OOF sigma fit strictly in Train
    oof_s = np.zeros(len(tr_s))
    oof_smask = np.zeros(len(tr_s), dtype=bool)
    for ti, vi in tscv.split(XF_tr):
        oof_smask[vi] = True
        s6t = StandardScaler().fit(X6_tr[ti])
        r6t = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(s6t.transform(X6_tr[ti]), ys_tr[ti])
        bt_tr, bt_va = r6t.predict(s6t.transform(X6_tr[ti])), r6t.predict(s6t.transform(X6_tr[vi]))
        sFt = StandardScaler().fit(XF_tr[ti])
        rFt = RidgeCV(alphas=(400.0, 1200.0, 3000.0, 8000.0, 15000.0)).fit(
            sFt.transform(XF_tr[ti]), ys_tr[ti]
        )
        hgt = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.02,
            max_iter=80,
            min_samples_leaf=140,
            l2_regularization=80.0,
            random_state=20261212,
        ).fit(XF_tr[ti], ys_tr[ti] - bt_tr)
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
        ).fit(XF_tr[ti], ys_tr[ti] - bt_tr)
        oof_s[vi] = 0.5 * bt_va + 0.5 * (
            0.40 * bt_va
            + 0.30 * rFt.predict(sFt.transform(XF_tr[vi]))
            + 0.30 * 0.5 * ((bt_va + hgt.predict(XF_tr[vi])) + (bt_va + xgt.predict(XF_tr[vi])))
        )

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
    tr_soof = [r for i, r in enumerate(tr_s) if oof_smask[i]]

    def _ssf(rs: list[dict[str, Any]], m: np.ndarray) -> np.ndarray:
        return np.column_stack([np.abs(m), np.maximum(0.0, np.abs(m) - 8.0), _mat(rs, SIG_SP)])

    sc_sigs = StandardScaler().fit(_ssf(tr_soof, oof_s[oof_smask]))
    mod_sigs = RidgeCV(alphas=(50.0, 200.0, 800.0, 2000.0)).fit(
        sc_sigs.transform(_ssf(tr_soof, oof_s[oof_smask])),
        np.log(np.maximum(1.0, np.abs(ys_tr[oof_smask] - oof_s[oof_smask]))),
    )
    k_sp = float(np.std(ys_tr[oof_smask] - oof_s[oof_smask], ddof=1)) / float(
        np.mean(np.exp(mod_sigs.predict(sc_sigs.transform(_ssf(tr_soof, oof_s[oof_smask])))))
    )

    def _sig_sp(rs: list[dict[str, Any]], m: np.ndarray, mult: float = 1.08) -> np.ndarray:
        return np.clip(
            mult * k_sp * np.exp(np.clip(mod_sigs.predict(sc_sigs.transform(_ssf(rs, m))), 1.2, 3.2)),
            11.5,
            18.5,
        )

    # Spread OOS & S27 probs
    va_si = [
        i
        for i, r in enumerate(va_s)
        if _close_spread(r, hist_cl, oc25) is not None
        and abs(ys_va[i] - float(_close_spread(r, hist_cl, oc25))) > 1e-6
    ]
    h26_si = [
        i
        for i, r in enumerate(h26_s)
        if _close_spread(r, hist_cl, oc25) is not None
        and abs(ys_h26[i] - float(_close_spread(r, hist_cl, oc25))) > 1e-6
    ]
    va_sL = np.array([float(_close_spread(va_s[i], hist_cl, oc25)) for i in va_si], float)
    h26_sL = np.array([float(_close_spread(h26_s[i], hist_cl, oc25)) for i in h26_si], float)
    va_sy = np.array([1.0 if ys_va[i] > va_sL[k] else 0.0 for k, i in enumerate(va_si)], float)
    h26_sy = np.array([1.0 if ys_h26[i] > h26_sL[k] else 0.0 for k, i in enumerate(h26_si)], float)
    L_sp = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in s27_s], float)

    _, eng_v13 = load_spread_v13_artifacts(REPO)
    anch_sp = np.array([float(r["spread_mkt"]["anchor_margin"]) for r in s27_s], float)
    p_v12_s = _cdf_vec((anch_sp - L_sp) / 13.792)
    p_v13_va = np.array(
        [
            score_spread_v13_home(
                eng_v13, va_s[i]["pure"], float(va_sL[k]), is_playoff=bool(va_s[i].get("is_playoff"))
            )["p_home"]
            for k, i in enumerate(va_si)
        ],
        float,
    )
    p_v13_h26 = np.array(
        [
            score_spread_v13_home(
                eng_v13, h26_s[i]["pure"], float(h26_sL[k]), is_playoff=bool(h26_s[i].get("is_playoff"))
            )["p_home"]
            for k, i in enumerate(h26_si)
        ],
        float,
    )
    p_v13_s = np.array(
        [
            score_spread_v13_home(eng_v13, r["pure"], float(L_sp[i]), is_playoff=bool(r.get("is_playoff")))[
                "p_home"
            ]
            for i, r in enumerate(s27_s)
        ],
        float,
    )

    p_0l_va = _cdf_vec(
        ((mu_s_va[va_si] + 2.5 * sb_s_va[va_si]) - va_sL)
        / _sig_sp([va_s[i] for i in va_si], mu_s_va[va_si], 1.08)
    )
    p_0l_h26 = _cdf_vec(
        ((mu_s_h26[h26_si] + 2.5 * sb_s_h26[h26_si]) - h26_sL)
        / _sig_sp([h26_s[i] for i in h26_si], mu_s_h26[h26_si], 1.08)
    )
    p_0l_s = _cdf_vec(((mu_s_s27 + 2.5 * sb_s_s27) - L_sp) / _sig_sp(s27_s, mu_s_s27, 1.08))

    p_ens_va = 0.5 * p_v13_va + 0.5 * p_0l_va
    p_ens_h26 = 0.5 * p_v13_h26 + 0.5 * p_0l_h26
    p_ens_s = 0.5 * p_v13_s + 0.5 * p_0l_s

    # =====================================================================
    # 2. TOTAL v15-deep (`v15_robL1 + 2.0 * TotalDeepBlind`, s=1.00 strictly Train-fit!)
    # =====================================================================
    val_t = [r for r in rows if r.get("tot_pure") is not None]
    tr_t = [r for r in val_t if r["date"] < VAL_START]
    va_t = [r for r in val_t if VAL_START <= r["date"] < HOLDOUT_START]
    h26_t = [r for r in val_t if HOLDOUT_START <= r["date"] < S27_START]
    s27_t = [r for r in val_t if r["date"] >= S27_START and r.get("pm_tot_mkt") is not None]

    yt_tr = np.array([float(r["actual_total"]) for r in tr_t], float)
    yt_va = np.array([float(r["actual_total"]) for r in va_t], float)
    yt_h26 = np.array([float(r["actual_total"]) for r in h26_t], float)
    yt_s27 = np.array([float(r["actual_total"]) for r in s27_t], float)

    def _anch(rs: list[dict[str, Any]]) -> np.ndarray:
        return np.array(
            [0.55 * float(r["tot_pure"]["base_4layer"]) + 0.45 * float(r["deep"]["sos_tot_f"]) for r in rs],
            float,
        )

    ab_tr, ab_va, ab_h26, ab_s27 = _anch(tr_t), _anch(va_t), _anch(h26_t), _anch(s27_t)

    TOT_FEATS = tuple(
        dict.fromkeys(TOTAL_ORTHO_BASE + TOTAL_LEVEL_FIX + TOTAL_LINEUP_SUMS + TOTAL_DEEP_FEATS)
    )
    XT_tr, XT_va, XT_h26, XT_s27 = (_mat(rs, TOT_FEATS, is_total=True) for rs in (tr_t, va_t, h26_t, s27_t))
    XTB_tr, XTB_va, XTB_h26, XTB_s27 = (
        _mat(rs, TOTAL_BLINDSPOT_DEEP, is_total=True) for rs in (tr_t, va_t, h26_t, s27_t)
    )

    sc_tn = StandardScaler().fit(XT_tr)
    r_tn = RidgeCV(alphas=(300.0, 1200.0, 4000.0, 12000.0), cv=tscv).fit(
        sc_tn.transform(XT_tr), yt_tr - ab_tr
    )
    hg_tn = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.025,
        max_iter=130,
        min_samples_leaf=90,
        l2_regularization=60.0,
        random_state=20261213,
    ).fit(XT_tr, yt_tr - ab_tr)
    xg_tn = XGBRegressor(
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
    ).fit(XT_tr, yt_tr - ab_tr)
    hg_tl1 = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_depth=3,
        learning_rate=0.03,
        max_iter=120,
        min_samples_leaf=90,
        l2_regularization=50.0,
        random_state=20261213,
    ).fit(XT_tr, yt_tr - ab_tr)

    def _mu_tot(ab: np.ndarray, xt: np.ndarray) -> np.ndarray:
        return (
            ab
            + 0.30 * hg_tl1.predict(xt)
            + 0.30 * hg_tn.predict(xt)
            + 0.25 * xg_tn.predict(xt)
            + 0.15 * r_tn.predict(sc_tn.transform(xt))
        )

    mu_t_va, mu_t_h26, mu_t_s27 = _mu_tot(ab_va, XT_va), _mu_tot(ab_h26, XT_h26), _mu_tot(ab_s27, XT_s27)

    # Total OOF sigma
    oof_t = np.zeros(len(tr_t))
    oof_tmask = np.zeros(len(tr_t), dtype=bool)
    for ti, vi in tscv.split(XT_tr):
        oof_tmask[vi] = True
        sct = StandardScaler().fit(XT_tr[ti])
        rn_t = RidgeCV(alphas=(300.0, 1200.0, 4000.0, 12000.0)).fit(
            sct.transform(XT_tr[ti]), yt_tr[ti] - ab_tr[ti]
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
        ).fit(XT_tr[ti], yt_tr[ti] - ab_tr[ti])
        hgl = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_depth=3,
            learning_rate=0.03,
            max_iter=120,
            min_samples_leaf=90,
            l2_regularization=50.0,
            random_state=20261213,
        ).fit(XT_tr[ti], yt_tr[ti] - ab_tr[ti])
        oof_t[vi] = (
            ab_tr[vi]
            + 0.35 * hgl.predict(XT_tr[vi])
            + 0.40 * xgt.predict(XT_tr[vi])
            + 0.25 * rn_t.predict(sct.transform(XT_tr[vi]))
        )

    SIG_TOT = (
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
    XS_toof, XS_tva, XS_th26, XS_ts27 = (
        _mat(rs, SIG_TOT, is_total=True)
        for rs in ([tr_t[i] for i in range(len(tr_t)) if oof_tmask[i]], va_t, h26_t, s27_t)
    )
    sc_tsig = StandardScaler().fit(XS_toof)
    mod_tsig = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(
        sc_tsig.transform(XS_toof), np.log(np.maximum(2.0, np.abs(yt_tr[oof_tmask] - oof_t[oof_tmask])))
    )
    k_tot = float(np.std(yt_tr[oof_tmask] - oof_t[oof_tmask], ddof=1)) / float(
        np.mean(np.exp(mod_tsig.predict(sc_tsig.transform(XS_toof))))
    )

    def _sig_tot(xs: np.ndarray, mult: float = 1.20) -> np.ndarray:
        return np.clip(
            mult * k_tot * np.exp(np.clip(mod_tsig.predict(sc_tsig.transform(xs)), 1.5, 3.3)), 18.0, 26.5
        )

    tr_tcl = [i for i, r in enumerate(tr_t) if _close_total(r, hist_cl, oc25) is not None]
    y_tb_tr = np.array([yt_tr[i] - float(_close_total(tr_t[i], hist_cl, oc25)) for i in tr_tcl], float)
    sc_tb = StandardScaler().fit(XTB_tr[tr_tcl])
    tb_r = RidgeCV(alphas=(1000.0, 3000.0, 10000.0, 30000.0, 80000.0), cv=tscv).fit(
        sc_tb.transform(XTB_tr[tr_tcl]), y_tb_tr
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
    ).fit(XTB_tr[tr_tcl], y_tb_tr)

    def _tb_pred(xtb: np.ndarray) -> np.ndarray:
        return 0.65 * tb_r.predict(sc_tb.transform(xtb)) + 0.35 * tb_x.predict(xtb)

    tb_t_va, tb_t_h26, tb_t_s27 = _tb_pred(XTB_va), _tb_pred(XTB_h26), _tb_pred(XTB_s27)

    va_ti = [
        i
        for i, r in enumerate(va_t)
        if _close_total(r, hist_cl, oc25) is not None
        and abs(yt_va[i] - float(_close_total(r, hist_cl, oc25))) > 1e-6
    ]
    h26_ti = [
        i
        for i, r in enumerate(h26_t)
        if _close_total(r, hist_cl, oc25) is not None
        and abs(yt_h26[i] - float(_close_total(r, hist_cl, oc25))) > 1e-6
    ]
    va_tL = np.array([float(_close_total(va_t[i], hist_cl, oc25)) for i in va_ti], float)
    h26_tL = np.array([float(_close_total(h26_t[i], hist_cl, oc25)) for i in h26_ti], float)
    va_ty = np.array([1.0 if yt_va[i] > va_tL[k] else 0.0 for k, i in enumerate(va_ti)], float)
    h26_ty = np.array([1.0 if yt_h26[i] > h26_tL[k] else 0.0 for k, i in enumerate(h26_ti)], float)
    L_tot = np.array([float(r["pm_tot_mkt"]["line"]) for r in s27_t], float)
    anch_tot = np.array(
        [float((r.get("espn_tot_27") or {}).get("anchor_total") or L_tot[i]) for i, r in enumerate(s27_t)],
        float,
    )

    p_tv14_s = _cdf_vec((anch_tot - L_tot) / 18.27)
    p_tv15_va = _cdf_vec(((mu_t_va[va_ti] + 2.0 * tb_t_va[va_ti]) - va_tL) / _sig_tot(XS_tva[va_ti], 1.20))
    p_tv15_h26 = _cdf_vec(
        ((mu_t_h26[h26_ti] + 2.0 * tb_t_h26[h26_ti]) - h26_tL) / _sig_tot(XS_th26[h26_ti], 1.20)
    )
    p_tv15_s = _cdf_vec(((mu_t_s27 + 2.0 * tb_t_s27) - L_tot) / _sig_tot(XS_ts27, 1.20))

    # =====================================================================
    # 3. SAVE RESEARCH BUNDLES & HASH-VERIFIED ARTIFACTS (Non-destructive!)
    # =====================================================================
    SP_PKL.write_bytes(
        pickle.dumps(
            {
                "core6_cols": PURE_CORE_6,
                "full_cols": SPREAD_FULL_FEATS,
                "blind_cols": SPREAD_BLINDSPOT_DEEP,
                "sig_cols": SIG_SP,
                "sc6": sc6,
                "r6": r6,
                "scF": scF,
                "rF": rF,
                "hg": hg_s,
                "xg": xg_s,
                "sc_sb": sc_sb,
                "sb_r": sb_r,
                "sb_x": sb_x,
                "sc_sig": sc_sigs,
                "mod_sig": mod_sigs,
                "k_sig": k_sp,
                "sig_mult": 1.08,
                "blind_alpha": 2.5,
            },
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    )
    TOT_PKL.write_bytes(
        pickle.dumps(
            {
                "tot_cols": TOT_FEATS,
                "blind_cols": TOTAL_BLINDSPOT_DEEP,
                "sig_cols": SIG_TOT,
                "sc_tn": sc_tn,
                "r_tn": r_tn,
                "hg_tn": hg_tn,
                "xg_tn": xg_tn,
                "hg_tl1": hg_tl1,
                "sc_tb": sc_tb,
                "tb_r": tb_r,
                "tb_x": tb_x,
                "sc_sig": sc_tsig,
                "mod_sig": mod_tsig,
                "k_sig": k_tot,
                "sig_mult": 1.20,
                "blind_alpha": 2.0,
            },
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    )

    sp_payload = {
        "model_id": "nba-spread-v14-deep",
        "sport": "nba",
        "market_type": "spread",
        "version": "14.2.0",
        "created_at": datetime.now(UTC).isoformat(),
        "train_window": f"< {VAL_START}",
        "val_window": f"{VAL_START} .. 2026-02-22",
        "holdout26_window": f"{HOLDOUT_START} .. 2026-06-30",
        "s27_window": f"{S27_START} .. 2026-12-11",
        "uses_market_anchor": False,
        "uses_espn_anchor": False,
        "uses_pm_anchor": False,
        "pure_0L_variant": {
            "bundle_path": str(SP_PKL.relative_to(REPO)),
            "blind_alpha": 2.5,
            "sig_mult": 1.08,
        },
        "ens_variant": {"v13_weight": 0.50, "pure_0L_weight": 0.50},
        "oos_metrics": {
            "val_rmse_0L_blind": round(_reg_metrics(ys_va, mu_s_va + 2.5 * sb_s_va)["rmse"], 3),
            "h26_rmse_0L_blind": round(_reg_metrics(ys_h26, mu_s_h26 + 2.5 * sb_s_h26)["rmse"], 3),
            "s27_rmse_0L_blind": round(_reg_metrics(ys_s27, mu_s_s27 + 2.5 * sb_s_s27)["rmse"], 3),
        },
    }
    sp_payload["artifact_hash"] = compute_artifact_hash(sp_payload)
    SP_ART.parent.mkdir(parents=True, exist_ok=True)
    SP_ART.write_text(json.dumps(sp_payload, indent=2) + "\n", encoding="utf-8")

    tot_payload = {
        "model_id": "nba-total-v15-deep",
        "sport": "nba",
        "market_type": "total",
        "version": "15.2.0",
        "created_at": datetime.now(UTC).isoformat(),
        "train_window": f"< {VAL_START}",
        "val_window": f"{VAL_START} .. 2026-02-22",
        "holdout26_window": f"{HOLDOUT_START} .. 2026-06-30",
        "s27_window": f"{S27_START} .. 2026-12-11",
        "uses_market_anchor": False,
        "uses_espn_anchor": False,
        "uses_pm_anchor": False,
        "uses_line_L": False,
        "bundle_path": str(TOT_PKL.relative_to(REPO)),
        "shrink_s": 1.00,
        "blind_alpha": 2.0,
        "sig_mult": 1.20,
        "oos_metrics": {
            "val_rmse_pure": round(_reg_metrics(yt_va, mu_t_va)["rmse"], 3),
            "h26_rmse_pure": round(_reg_metrics(yt_h26, mu_t_h26)["rmse"], 3),
            "s27_rmse_pure": round(_reg_metrics(yt_s27, mu_t_s27)["rmse"], 3),
        },
    }
    tot_payload["artifact_hash"] = compute_artifact_hash(tot_payload)
    TOT_ART.write_text(json.dumps(tot_payload, indent=2) + "\n", encoding="utf-8")

    # =====================================================================
    # 4. GENERATE PAIRED SUMMARY + DAY-BY-DAY REPORT
    # =====================================================================
    sp_res = [
        ("Spread `v12_anchor`", None, None, _s27_metrics(s27_s, p_v12_s, is_spread=True)),
        (
            "Spread `v13_champ`",
            _prob_metrics(va_sy, p_v13_va),
            _prob_metrics(h26_sy, p_v13_h26),
            _s27_metrics(s27_s, p_v13_s, is_spread=True),
        ),
        (
            "Spread `v14_0L_deep` (0% L)",
            _prob_metrics(va_sy, p_0l_va),
            _prob_metrics(h26_sy, p_0l_h26),
            _s27_metrics(s27_s, p_0l_s, is_spread=True),
        ),
        (
            "Spread `v14_ens_deep` (50/50)",
            _prob_metrics(va_sy, p_ens_va),
            _prob_metrics(h26_sy, p_ens_h26),
            _s27_metrics(s27_s, p_ens_s, is_spread=True),
        ),
    ]
    tot_res = [
        ("Total `v14_anchor`", None, None, _s27_metrics(s27_t, p_tv14_s, is_spread=False)),
        (
            "Total `v15_deep` (0% L, s=1.0)",
            _prob_metrics(va_ty, p_tv15_va),
            _prob_metrics(h26_ty, p_tv15_h26),
            _s27_metrics(s27_t, p_tv15_s, is_spread=False),
        ),
    ]

    md: list[str] = [
        "# Final Deep PIT Spread (`v14`) & Total (`v15`) Paired Evaluation (`2026-10-21 .. 2026-12-11`)",
        "",
        "Zero ESPN / Polymarket price anchors. Percentages and probability cents (`¢`) ONLY.",
        "",
        "## 1. Walk-Forward Summary (Val -> Holdout26 -> S27)",
        "",
        "| Model | Val (25-26) | Holdout26 | S27 Acc / LL | S27 Maj (100%) | S27 `Edge>=0%` | S27 `Edge>=2%` | 30d / 15d / 7d (`G0`) |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for nm, mv, mh, ms in sp_res + tot_res:
        vs = f"{mv['acc'] * 100:.2f}% / {mv['ll']:.4f}" if mv else "—"
        hs = f"{mh['acc'] * 100:.2f}% / {mh['ll']:.4f}" if mh else "—"
        g0, g2 = ms["g0"], ms["g2"]
        md.append(
            f"| {nm} | {vs} | {hs} | {ms['acc'] * 100:.2f}% / {ms['ll']:.4f} | "
            f"{ms['maj_w']}-{ms['maj_l']} (`{ms['maj_net']:+.2f}U`) | "
            f"{g0['w']}-{g0['l']} ({g0['wp'] * 100:.1f}%) `{g0['net']:+.2f}U` | "
            f"{g2['w']}-{g2['l']} ({g2['wp'] * 100:.1f}%) `{g2['net']:+.2f}U` | "
            f"`{ms['30d']:+.2f}U` / `{ms['15d']:+.2f}U` / `{ms['7d']:+.2f}U` |"
        )

    # Spread Day-by-Day
    md.extend(
        [
            "",
            "## 2. Spread Day-by-Day (`v13_champ` vs `v14_0L_deep` vs `v14_ens_deep`)",
            "",
            "| Date | g | `v13_champ` Maj / G0 | `v14_0L_deep` Maj / G0 | **`v14_ens_deep`** Maj / G0 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    sp_by_day: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(s27_s):
        sp_by_day[r["date"]].append(i)
    sp_daily: list[str] = []
    for day in sorted(sp_by_day):
        idxs = sp_by_day[day]

        def _sp_d(probs: np.ndarray, ids: list[int] = idxs) -> str:
            mw = ml = gw = gl = 0
            mn = gn = 0.0
            for idx in ids:
                r = s27_s[idx]
                yl = 1.0 if float(r["margin"]) > float(r["spread_mkt"]["threshold_home_margin"]) else 0.0
                al, a_s = r["spread_mkt"]["ask_home"], r["spread_mkt"]["ask_away"]
                w, net = _bet_pnl(float(probs[idx]), al, a_s, yl)
                mw += int(w)
                ml += int(not w)
                mn += net
                if _edge(float(probs[idx]), al, a_s) >= 0.0:
                    gw += int(w)
                    gl += int(not w)
                    gn += net
            return f"{mw}-{ml} ({mn:+.2f}U) / {gw}-{gl} ({gn:+.2f}U)"

        line = f"| {day} | {len(idxs)} | {_sp_d(p_v13_s)} | {_sp_d(p_0l_s)} | **{_sp_d(p_ens_s)}** |"
        md.append(line)
        sp_daily.append(line)

    # Totals Day-by-Day
    md.extend(
        [
            "",
            "## 3. Totals Day-by-Day (`v14_anchor` vs **`v15_deep`**)",
            "",
            "| Date | g | `v14_anchor` Maj / G0 | **`v15_deep`** Maj / G0 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    tot_by_day: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(s27_t):
        tot_by_day[r["date"]].append(i)
    tot_daily: list[str] = []
    for day in sorted(tot_by_day):
        idxs = tot_by_day[day]

        def _tot_d(probs: np.ndarray, ids: list[int] = idxs) -> str:
            mw = ml = gw = gl = 0
            mn = gn = 0.0
            for idx in ids:
                r = s27_t[idx]
                ln = float(r["pm_tot_mkt"]["line"])
                at = float(r["actual_total"])
                yl = None if abs(at - ln) < 1e-6 else (1.0 if at > ln else 0.0)
                al, a_s = r["pm_tot_mkt"]["ask_over"], r["pm_tot_mkt"]["ask_under"]
                w, net = _bet_pnl(float(probs[idx]), al, a_s, yl)
                if yl is not None:
                    mw += int(w)
                    ml += int(not w)
                    mn += net
                    if _edge(float(probs[idx]), al, a_s) >= 0.0:
                        gw += int(w)
                        gl += int(not w)
                        gn += net
            return f"{mw}-{ml} ({mn:+.2f}U) / {gw}-{gl} ({gn:+.2f}U)"

        line = f"| {day} | {len(idxs)} | {_tot_d(p_tv14_s)} | **{_tot_d(p_tv15_s)}** |"
        md.append(line)
        tot_daily.append(line)

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(
        f"Saved {SP_ART.name} (hash={sp_payload['artifact_hash'][:16]}) & {TOT_ART.name} (hash={tot_payload['artifact_hash'][:16]})"
    )
    print(f"Wrote {OUT_MD} ({len(md)} lines)\n")
    print("=== WALK-FORWARD SUMMARY ===")
    for row_md in md[8 : 8 + len(sp_res) + len(tot_res)]:
        print(row_md)
    print("\n=== SPREAD TRAILING 14 DAYS ===")
    for ln in sp_daily[-14:]:
        print(ln)
    print("\n=== TOTALS TRAILING 14 DAYS ===")
    for ln in tot_daily[-14:]:
        print(ln)


if __name__ == "__main__":
    main()
