"""Paired Same-Game Day-by-Day & Game-by-Game Comparison: New Pure Models vs Older Models.

Matches identical settled S27 games (`2026-10-20 .. 2026-12-12`) across:
  - Spread (`n=308`): `nba-anchor-v12-spread` vs `nba-spread-v13` vs `nba-spread-v14-pure`
  - Totals (`n=280`): `nba-total-v14` (anchored) vs `v10_avail` vs `v14_pure_blend` vs `nba-total-v15-pure`

Reuses exact Train-only (`< 2025-11-03`) models & Val calibration from `run_pure_v14_v15_study.py`.
Percentages and probability cents ONLY — never American odds.
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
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
    SPREAD_LINEUP_DIFFS,
    TOTAL_LINEUP_SUMS,
    TOTAL_ORTHO_BASE,
    VAL_START,
    _cdf_vec,
    _load_open_close_2025_26,
    _mat_dict,
    _net_pnl,
    _prob_metrics,
)

from model_prediction.models.nba_spread_v13 import load_spread_v13_artifacts, score_spread_v13_home

CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_cache.pkl"
SUMMARY_PATH = REPO / "outputs" / "nba" / "pure_v14" / "pure_v14_v15_summary.json"
OUT_MD = REPO / "outputs" / "nba" / "pure_v14" / "DAY_BY_DAY_COMPARISON.md"


def _spread_predictions(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    tr = [r for r in rows if r["date"] < VAL_START]
    va = [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START]
    s27 = sorted(
        [r for r in rows if r["date"] >= S27_START and r.get("spread_mkt") is not None],
        key=lambda r: (r["date"], str(r.get("start_utc") or ""), str(r["event_id"])),
    )

    y_tr = np.array([float(r["margin"]) for r in tr], float)
    y_va = np.array([float(r["margin"]) for r in va], float)
    X6_tr, X6_va, X6_s27 = (_mat_dict(rs, "pure", PURE_CORE_6) for rs in (tr, va, s27))
    XF_tr, XF_va, XF_s27 = (_mat_dict(rs, "pure", SPREAD_FULL_FEATS) for rs in (tr, va, s27))
    XLU_tr, XLU_va, XLU_s27 = (_mat_dict(rs, "pure", SPREAD_LINEUP_DIFFS) for rs in (tr, va, s27))

    tscv = TimeSeriesSplit(n_splits=5)
    sc6 = StandardScaler().fit(X6_tr)
    r6 = RidgeCV(alphas=(10.0, 50.0, 200.0, 800.0, 3000.0, 8000.0)).fit(sc6.transform(X6_tr), y_tr)
    scF = StandardScaler().fit(XF_tr)
    rF = RidgeCV(alphas=(100.0, 400.0, 1200.0, 3000.0, 8000.0, 15000.0, 30000.0), cv=tscv).fit(
        scF.transform(XF_tr), y_tr
    )

    oof_r6, oof_rF, oof_hg, oof_xg = (np.zeros(len(tr)) for _ in range(4))
    oof_mask = np.zeros(len(tr), dtype=bool)
    for ti, vi in tscv.split(X6_tr):
        oof_mask[vi] = True
        s6 = StandardScaler().fit(X6_tr[ti])
        m6 = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(s6.transform(X6_tr[ti]), y_tr[ti])
        bti, bvi = m6.predict(s6.transform(X6_tr[ti])), m6.predict(s6.transform(X6_tr[vi]))
        oof_r6[vi] = bvi
        sF = StandardScaler().fit(XF_tr[ti])
        oof_rF[vi] = (
            RidgeCV(alphas=(400.0, 1200.0, 3000.0, 8000.0, 15000.0))
            .fit(sF.transform(XF_tr[ti]), y_tr[ti])
            .predict(sF.transform(XF_tr[vi]))
        )
        hg = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.02,
            max_iter=80,
            min_samples_leaf=140,
            l2_regularization=80.0,
            random_state=20261212,
        ).fit(XF_tr[ti], y_tr[ti] - bti)
        xg = XGBRegressor(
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
        ).fit(XF_tr[ti], y_tr[ti] - bti)
        oof_hg[vi] = bvi + hg.predict(XF_tr[vi])
        oof_xg[vi] = bvi + xg.predict(XF_tr[vi])

    b_tr = r6.predict(sc6.transform(X6_tr))
    hg_b = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=80,
        min_samples_leaf=140,
        l2_regularization=80.0,
        random_state=20261212,
    ).fit(XF_tr, y_tr - b_tr)
    xg_b = XGBRegressor(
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

    oof_blend = 0.40 * oof_r6 + 0.30 * oof_rF + 0.30 * 0.5 * (oof_hg + oof_xg)
    oof_mix50 = 0.50 * oof_r6 + 0.50 * oof_blend
    inj_idx = [i for i, r in enumerate(tr) if oof_mask[i] and r["date"] >= "2021-10-19"]
    scLU = StandardScaler().fit(XLU_tr[inj_idx])
    res_lu = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0)).fit(
        scLU.transform(XLU_tr[inj_idx]), y_tr[inj_idx] - oof_mix50[inj_idx]
    )

    def _sf_lu(rs: list[dict[str, Any]], m: np.ndarray) -> np.ndarray:
        return np.array(
            [
                [
                    abs(float(m[i])),
                    max(0.0, abs(float(m[i])) - 8.0),
                    float(r["pure"]["pace_mean_f"]),
                    float(r["pure"]["u_sum"]),
                    float(r["pure"]["b2b_h"]) + float(r["pure"]["b2b_a"]),
                    float(r["pure"]["repl_sum"]),
                    float(r["pure"]["star_conc_sum"]),
                    float(r["pure"]["inj_lost_pts_sum"]),
                ]
                for i, r in enumerate(rs)
            ],
            float,
        )

    tr_oof = [r for i, r in enumerate(tr) if oof_mask[i]]
    sc_sl = StandardScaler().fit(_sf_lu(tr_oof, oof_mix50[oof_mask]))
    mod_sl = RidgeCV(alphas=(100.0, 400.0, 1200.0, 4000.0)).fit(
        sc_sl.transform(_sf_lu(tr_oof, oof_mix50[oof_mask])),
        np.log(np.maximum(1.0, np.abs(y_tr[oof_mask] - oof_mix50[oof_mask]))),
    )
    mix_sd = float(np.std(y_tr[oof_mask] - oof_mix50[oof_mask], ddof=1))
    k_sl = mix_sd / float(
        np.mean(np.exp(mod_sl.predict(sc_sl.transform(_sf_lu(tr_oof, oof_mix50[oof_mask])))))
    )

    def _sig_lu(rs: list[dict[str, Any]], m: np.ndarray, mult: float) -> np.ndarray:
        z = np.clip(mod_sl.predict(sc_sl.transform(_sf_lu(rs, m))), -3.0, 3.0)
        return np.clip(mult * k_sl * np.exp(z), 11.5, 18.0)

    # Val calibration exactly matching study (P_mix50_plus_resLU, g=0.9, sig_mult=1.12, df=None)
    oc_2526 = _load_open_close_2025_26()
    va_sp_idx = [
        i
        for i, r in enumerate(va)
        if str(r["event_id"]) in oc_2526
        and abs(y_va[i] - (-float(oc_2526[str(r["event_id"])]["close_home_spread"]))) > 1e-6
    ]
    va_sp_L = np.array(
        [-float(oc_2526[str(va[i]["event_id"])]["close_home_spread"]) for i in va_sp_idx], float
    )
    va_sp_y = np.array([1.0 if y_va[i] > va_sp_L[k] else 0.0 for k, i in enumerate(va_sp_idx)], float)
    pr6_va = r6.predict(sc6.transform(X6_va))
    prF_va = rF.predict(scF.transform(XF_va))
    pmix_va = (
        0.5 * pr6_va
        + 0.5
        * (
            0.40 * pr6_va
            + 0.30 * prF_va
            + 0.30 * 0.5 * ((pr6_va + hg_b.predict(XF_va)) + (pr6_va + xg_b.predict(XF_va)))
        )
        + res_lu.predict(scLU.transform(XLU_va))
    )
    sig_va = _sig_lu([va[i] for i in va_sp_idx], pmix_va[va_sp_idx], 1.0)
    best = (1.0, 1.0, 999.0)
    for g in (0.90, 0.95, 1.00):
        for mult in (0.98, 1.00, 1.04, 1.08, 1.12):
            ll = _prob_metrics(va_sp_y, _cdf_vec((g * pmix_va[va_sp_idx] - va_sp_L) / (sig_va * mult)))["ll"]
            if ll < best[2]:
                best = (g, mult, ll)
    val_g, val_mult, _ = best

    pr6_s = r6.predict(sc6.transform(X6_s27))
    prF_s = rF.predict(scF.transform(XF_s27))
    pblend_s = (
        0.40 * pr6_s
        + 0.30 * prF_s
        + 0.30 * 0.5 * ((pr6_s + hg_b.predict(XF_s27)) + (pr6_s + xg_b.predict(XF_s27)))
    )
    pmix_res_s = 0.5 * pr6_s + 0.5 * pblend_s + res_lu.predict(scLU.transform(XLU_s27))
    sig_v14 = _sig_lu(s27, pmix_res_s, val_mult)

    _, eng_v13 = load_spread_v13_artifacts(REPO)
    L_s = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in s27], float)
    anch_s = np.array([float(r["spread_mkt"]["anchor_margin"]) for r in s27], float)
    v13_p = np.array(
        [
            score_spread_v13_home(eng_v13, r["pure"], float(L_s[i]), is_playoff=bool(r.get("is_playoff")))[
                "p_home"
            ]
            for i, r in enumerate(s27)
        ],
        float,
    )
    v13_m = np.array(
        [
            score_spread_v13_home(eng_v13, r["pure"], float(L_s[i]), is_playoff=bool(r.get("is_playoff")))[
                "p_blend_margin"
            ]
            for i, r in enumerate(s27)
        ],
        float,
    )

    return s27, {
        "v12_anchor": {"p": _cdf_vec((anch_s - L_s) / 13.792), "mu": anch_s},
        "spread_v13": {"p": v13_p, "mu": v13_m},
        "spread_v14_pure": {"p": _cdf_vec((val_g * pmix_res_s - L_s) / sig_v14), "mu": val_g * pmix_res_s},
    }


def _total_predictions(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    valid = [r for r in rows if r.get("tot_pure") is not None]
    tr = [r for r in valid if r["date"] < VAL_START]
    va = [r for r in valid if VAL_START <= r["date"] < HOLDOUT_START]
    s27 = sorted(
        [r for r in valid if r["date"] >= S27_START and r.get("pm_tot_mkt") is not None],
        key=lambda r: (r["date"], str(r.get("start_utc") or ""), str(r["event_id"])),
    )

    y_tr = np.array([float(r["actual_total"]) for r in tr], float)
    y_va = np.array([float(r["actual_total"]) for r in va], float)
    b_tr = np.array([float(r["tot_pure"]["base_4layer"]) for r in tr], float)
    b_va = np.array([float(r["tot_pure"]["base_4layer"]) for r in va], float)
    b_s27 = np.array([float(r["tot_pure"]["base_4layer"]) for r in s27], float)

    FEATS_LU = TOTAL_ORTHO_BASE + TOTAL_LINEUP_SUMS
    XO_tr, _XO_va, XO_s27 = (_mat_dict(rs, "tot_pure", TOTAL_ORTHO_BASE) for rs in (tr, va, s27))
    XOL_tr, XOL_va, XOL_s27 = (_mat_dict(rs, "tot_pure", FEATS_LU) for rs in (tr, va, s27))

    tscv = TimeSeriesSplit(n_splits=5)
    sc_o = StandardScaler().fit(XO_tr)
    r_o = RidgeCV(alphas=(50.0, 200.0, 800.0, 2500.0, 8000.0), cv=tscv).fit(
        sc_o.transform(XO_tr), y_tr - b_tr
    )
    hg_o = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.03,
        max_iter=110,
        min_samples_leaf=75,
        l2_regularization=40.0,
        random_state=42,
    ).fit(XO_tr, y_tr - b_tr)
    xg_o = XGBRegressor(
        n_estimators=140,
        max_depth=3,
        learning_rate=0.03,
        min_child_weight=55,
        subsample=0.80,
        colsample_bytree=0.75,
        reg_lambda=40.0,
        reg_alpha=5.0,
        random_state=42,
        n_jobs=2,
    ).fit(XO_tr, y_tr - b_tr)

    sc_ol = StandardScaler().fit(XOL_tr)
    r_ol = RidgeCV(alphas=(50.0, 200.0, 800.0, 2500.0, 8000.0), cv=tscv).fit(
        sc_ol.transform(XOL_tr), y_tr - b_tr
    )
    hg_ol = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.03,
        max_iter=110,
        min_samples_leaf=75,
        l2_regularization=40.0,
        random_state=42,
    ).fit(XOL_tr, y_tr - b_tr)
    xg_ol = XGBRegressor(
        n_estimators=140,
        max_depth=3,
        learning_rate=0.03,
        min_child_weight=55,
        subsample=0.80,
        colsample_bytree=0.75,
        reg_lambda=40.0,
        reg_alpha=5.0,
        random_state=42,
        n_jobs=2,
    ).fit(XOL_tr, y_tr - b_tr)

    oof_o, oof_ol = np.zeros(len(tr)), np.zeros(len(tr))
    oof_mask = np.zeros(len(tr), dtype=bool)
    for ti, vi in tscv.split(XO_tr):
        oof_mask[vi] = True
        s0 = StandardScaler().fit(XO_tr[ti])
        oof_o[vi] = (
            b_tr[vi]
            + 0.45
            * HistGradientBoostingRegressor(
                max_depth=3,
                learning_rate=0.03,
                max_iter=110,
                min_samples_leaf=75,
                l2_regularization=40.0,
                random_state=42,
            )
            .fit(XO_tr[ti], y_tr[ti] - b_tr[ti])
            .predict(XO_tr[vi])
            + 0.45
            * XGBRegressor(
                n_estimators=140,
                max_depth=3,
                learning_rate=0.03,
                min_child_weight=55,
                subsample=0.80,
                colsample_bytree=0.75,
                reg_lambda=40.0,
                reg_alpha=5.0,
                random_state=42,
                n_jobs=2,
            )
            .fit(XO_tr[ti], y_tr[ti] - b_tr[ti])
            .predict(XO_tr[vi])
            + 0.10
            * RidgeCV(alphas=(200.0, 800.0, 2500.0))
            .fit(s0.transform(XO_tr[ti]), y_tr[ti] - b_tr[ti])
            .predict(s0.transform(XO_tr[vi]))
        )
        s1 = StandardScaler().fit(XOL_tr[ti])
        oof_ol[vi] = (
            b_tr[vi]
            + 0.45
            * HistGradientBoostingRegressor(
                max_depth=3,
                learning_rate=0.03,
                max_iter=110,
                min_samples_leaf=75,
                l2_regularization=40.0,
                random_state=42,
            )
            .fit(XOL_tr[ti], y_tr[ti] - b_tr[ti])
            .predict(XOL_tr[vi])
            + 0.45
            * XGBRegressor(
                n_estimators=140,
                max_depth=3,
                learning_rate=0.03,
                min_child_weight=55,
                subsample=0.80,
                colsample_bytree=0.75,
                reg_lambda=40.0,
                reg_alpha=5.0,
                random_state=42,
                n_jobs=2,
            )
            .fit(XOL_tr[ti], y_tr[ti] - b_tr[ti])
            .predict(XOL_tr[vi])
            + 0.10
            * RidgeCV(alphas=(200.0, 800.0, 2500.0))
            .fit(s1.transform(XOL_tr[ti]), y_tr[ti] - b_tr[ti])
            .predict(s1.transform(XOL_tr[vi]))
        )

    def _sf14(rs: list[dict[str, Any]]) -> np.ndarray:
        return np.array(
            [
                [
                    float(r["tot_pure"]["feats"][k])
                    for k in (
                        "pace_geo_f",
                        "p_abs_margin",
                        "p_blowout_risk",
                        "fatigue_total",
                        "combined_pf_rate",
                    )
                ]
                for r in rs
            ],
            float,
        )

    def _sf15(rs: list[dict[str, Any]]) -> np.ndarray:
        return np.array(
            [
                [
                    float(r["tot_pure"]["feats"][k])
                    for k in (
                        "pace_geo_f",
                        "p_abs_margin",
                        "p_blowout_risk",
                        "fatigue_total",
                        "combined_pf_rate",
                        "av_foul_fta_collision_sum",
                        "av_reb_chaos_sum",
                        "star_conc_sum",
                    )
                ]
                for r in rs
            ],
            float,
        )

    tr_oof = [r for i, r in enumerate(tr) if oof_mask[i]]
    sc14 = StandardScaler().fit(_sf14(tr_oof))
    m14 = RidgeCV(alphas=(50.0, 200.0, 800.0, 2500.0)).fit(
        sc14.transform(_sf14(tr_oof)), np.log(np.maximum(1.0, np.abs(y_tr[oof_mask] - oof_o[oof_mask])))
    )
    k14 = float(np.std(y_tr[oof_mask] - oof_o[oof_mask], ddof=1)) / float(
        np.mean(np.exp(m14.predict(sc14.transform(_sf14(tr_oof)))))
    )

    sc15 = StandardScaler().fit(_sf15(tr_oof))
    m15 = RidgeCV(alphas=(50.0, 200.0, 800.0, 2500.0)).fit(
        sc15.transform(_sf15(tr_oof)), np.log(np.maximum(1.0, np.abs(y_tr[oof_mask] - oof_ol[oof_mask])))
    )
    k15 = float(np.std(y_tr[oof_mask] - oof_ol[oof_mask], ddof=1)) / float(
        np.mean(np.exp(m15.predict(sc15.transform(_sf15(tr_oof)))))
    )

    def _sig14(rs: list[dict[str, Any]]) -> np.ndarray:
        return np.clip(k14 * np.exp(np.clip(m14.predict(sc14.transform(_sf14(rs))), -3.0, 3.0)), 13.0, 25.0)

    def _sig15(rs: list[dict[str, Any]], mult: float) -> np.ndarray:
        return np.clip(
            mult * k15 * np.exp(np.clip(m15.predict(sc15.transform(_sf15(rs))), -3.0, 3.0)), 13.0, 26.0
        )

    oc_2526 = _load_open_close_2025_26()

    def _ct(r: dict[str, Any]) -> float | None:
        if r.get("tot_close_hist") is not None:
            return float(r["tot_close_hist"])
        rec = oc_2526.get(str(r["event_id"]))
        return float(rec["close_total"]) if rec and rec.get("close_total") is not None else None

    va_idx = [i for i, r in enumerate(va) if _ct(r) is not None and abs(y_va[i] - float(_ct(r))) > 1e-6]
    va_L = np.array([float(_ct(va[i])) for i in va_idx], float)
    va_y = np.array([1.0 if y_va[i] > va_L[k] else 0.0 for k, i in enumerate(va_idx)], float)
    mu_v15_va = (
        b_va
        + 0.45 * hg_ol.predict(XOL_va)
        + 0.45 * xg_ol.predict(XOL_va)
        + 0.10 * r_ol.predict(sc_ol.transform(XOL_va))
    )
    sig_va = _sig15([va[i] for i in va_idx], 1.0)
    best_m = min(
        (0.95, 1.00, 1.05, 1.10, 1.15),
        key=lambda m: _prob_metrics(va_y, _cdf_vec((mu_v15_va[va_idx] - va_L) / (sig_va * m)))["ll"],
    )

    L_s = np.array([float(r["pm_tot_mkt"]["line"]) for r in s27], float)
    anch_s = np.array(
        [float((r.get("espn_tot_27") or {}).get("anchor_total") or L_s[i]) for i, r in enumerate(s27)], float
    )
    v10_s = np.array([float(r["tot_pure"]["v10_avail"]) for r in s27], float)
    mu_v14p = (
        b_s27
        + 0.45 * hg_o.predict(XO_s27)
        + 0.45 * xg_o.predict(XO_s27)
        + 0.10 * r_o.predict(sc_o.transform(XO_s27))
    )
    mu_v15 = (
        b_s27
        + 0.45 * hg_ol.predict(XOL_s27)
        + 0.45 * xg_ol.predict(XOL_s27)
        + 0.10 * r_ol.predict(sc_ol.transform(XOL_s27))
    )

    return s27, {
        "total_v14_anchor": {"p": _cdf_vec((anch_s - L_s) / 18.27), "mu": anch_s},
        "v10_avail": {"p": _cdf_vec((v10_s - L_s) / 17.615), "mu": v10_s},
        "v14_pure_blend": {"p": _cdf_vec((mu_v14p - L_s) / _sig14(s27)), "mu": mu_v14p},
        "total_v15_pure": {"p": _cdf_vec((mu_v15 - L_s) / _sig15(s27, best_m)), "mu": mu_v15},
    }


def _game_outcome(
    p_long: float, ask_l: float, ask_s: float, y_long: float | None, side_labels: tuple[str, str]
) -> dict[str, Any]:
    pick_long = p_long >= 0.5
    p_sel = p_long if pick_long else (1.0 - p_long)
    ask = ask_l if pick_long else ask_s
    edge = p_sel - ask
    if y_long is None:
        return {
            "side": side_labels[0] if pick_long else side_labels[1],
            "p": p_sel,
            "ask": ask,
            "edge": edge,
            "win": None,
            "pnl": 0.0,
        }
    win = (y_long > 0.5) if pick_long else (y_long < 0.5)
    return {
        "side": side_labels[0] if pick_long else side_labels[1],
        "p": p_sel,
        "ask": ask,
        "edge": edge,
        "win": win,
        "pnl": _net_pnl(win, ask),
    }


def main() -> None:
    data = pickle.loads(CACHE_PATH.read_bytes())
    rows = data["rows"]
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    sp_rows, sp_mods = _spread_predictions(rows)
    tot_rows, tot_mods = _total_predictions(rows)

    # Parity check vs pure_v14_v15_summary.json
    exp_sp_pnl = summary["spread_v14_pure"]["s27_table"]["nba-spread-v14-pure (Val-opt Pure)"][
        "Full S27 (308)"
    ]["pm"]["maj_all"]["net"]
    got_sp_pnl = sum(
        _game_outcome(
            float(sp_mods["spread_v14_pure"]["p"][i]),
            float(r["spread_mkt"]["ask_home"]),
            float(r["spread_mkt"]["ask_away"]),
            1.0 if float(r["margin"]) > float(r["spread_mkt"]["threshold_home_margin"]) else 0.0,
            ("HOME", "AWAY"),
        )["pnl"]
        for i, r in enumerate(sp_rows)
    )
    assert abs(exp_sp_pnl - got_sp_pnl) < 1e-6, (exp_sp_pnl, got_sp_pnl)

    exp_tot_pnl = summary["total_v15_pure"]["s27_table"]["nba-total-v15-pure (Val-opt Pure)"][
        "Full S27 (280)"
    ]["pm"]["maj_all"]["net"]
    got_tot_pnl = sum(
        _game_outcome(
            float(tot_mods["total_v15_pure"]["p"][i]),
            float(r["pm_tot_mkt"]["ask_over"]),
            float(r["pm_tot_mkt"]["ask_under"]),
            1.0
            if abs(float(r["actual_total"]) - float(r["pm_tot_mkt"]["line"])) > 1e-9
            and float(r["actual_total"]) > float(r["pm_tot_mkt"]["line"])
            else (0.0 if abs(float(r["actual_total"]) - float(r["pm_tot_mkt"]["line"])) > 1e-9 else None),
            ("OVER", "UNDER"),
        )["pnl"]
        for i, r in enumerate(tot_rows)
    )
    assert abs(exp_tot_pnl - got_tot_pnl) < 1e-6, (exp_tot_pnl, got_tot_pnl)
    print(
        f"Parity verified: spread_v14_pure={got_sp_pnl:+.2f}U, total_v15_pure={got_tot_pnl:+.2f}U", flush=True
    )

    # Aggregate Day-by-Day
    def _day_stats(
        rs: list[dict[str, Any]], mods: dict[str, dict[str, np.ndarray]], is_spread: bool
    ) -> dict[str, dict[str, Any]]:
        by_day: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for i, r in enumerate(rs):
            by_day[r["date"]].append((i, r))
        out: dict[str, dict[str, Any]] = {}
        for d in sorted(by_day):
            items = by_day[d]
            rec: dict[str, Any] = {"n": len(items), "models": {}}
            for mname, md in mods.items():
                maj_w = maj_l = g0_w = g0_l = 0
                maj_net = g0_net = 0.0
                for i, r in items:
                    if is_spread:
                        yl = (
                            1.0
                            if float(r["margin"]) > float(r["spread_mkt"]["threshold_home_margin"])
                            else 0.0
                        )
                        g = _game_outcome(
                            float(md["p"][i]),
                            float(r["spread_mkt"]["ask_home"]),
                            float(r["spread_mkt"]["ask_away"]),
                            yl,
                            ("H", "A"),
                        )
                    else:
                        L = float(r["pm_tot_mkt"]["line"])
                        act = float(r["actual_total"])
                        yl = (
                            1.0 if abs(act - L) > 1e-9 and act > L else (0.0 if abs(act - L) > 1e-9 else None)
                        )
                        g = _game_outcome(
                            float(md["p"][i]),
                            float(r["pm_tot_mkt"]["ask_over"]),
                            float(r["pm_tot_mkt"]["ask_under"]),
                            yl,
                            ("O", "U"),
                        )
                    if g["win"] is None:
                        continue
                    maj_w += int(g["win"])
                    maj_l += int(not g["win"])
                    maj_net += g["pnl"]
                    if g["edge"] >= 0.0:
                        g0_w += int(g["win"])
                        g0_l += int(not g["win"])
                        g0_net += g["pnl"]
                rec["models"][mname] = {"maj": (maj_w, maj_l, maj_net), "g0": (g0_w, g0_l, g0_net)}
            out[d] = rec
        return out

    sp_days = _day_stats(sp_rows, sp_mods, True)
    tot_days = _day_stats(tot_rows, tot_mods, False)

    lines: list[str] = [
        "# Day-by-Day & Game-by-Game Paired Comparison (`2026-10-20 .. 2026-12-12`)",
        "",
        "Identical settled games per date across every model. Percentages and cents ONLY.",
        "",
        "## 1. NBA Spread Day-by-Day (Paired `n=308`)",
        "",
        "| Date | Games | `v12_anchor` Maj (Edge>=0%) | `nba-spread-v13` Maj (Edge>=0%) | **`nba-spread-v14-pure`** Maj (Edge>=0%) | Cum Maj: v12 / v13 / **v14_pure** |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _fmt_cell(m: dict[str, Any], k: str) -> str:
        w, l, net = m[k]["maj"]
        gw, gl, gnet = m[k]["g0"]
        return f"{w}-{l} ({net:+.2f}U) / {gw}-{gl} ({gnet:+.2f}U)"

    c_v12 = c_v13 = c_v14 = 0.0
    for d, rec in sp_days.items():
        m = rec["models"]
        c_v12 += m["v12_anchor"]["maj"][2]
        c_v13 += m["spread_v13"]["maj"][2]
        c_v14 += m["spread_v14_pure"]["maj"][2]
        lines.append(
            f"| {d} | {rec['n']} | {_fmt_cell(m, 'v12_anchor')} | {_fmt_cell(m, 'spread_v13')} | **{_fmt_cell(m, 'spread_v14_pure')}** | {c_v12:+.1f} / {c_v13:+.1f} / **{c_v14:+.1f}U** |"
        )

    lines.extend(
        [
            "",
            "## 2. NBA Totals Day-by-Day (Paired `n=280`)",
            "",
            "| Date | Games | `total-v14` (Anchor) Maj (Edge>=0%) | `v14_pure_blend` Maj (Edge>=0%) | **`total-v15-pure`** Maj (Edge>=0%) | Cum Maj: v14_anch / v14_pure / **v15_pure** |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    t_a = t_14 = t_15 = 0.0
    for d, rec in tot_days.items():
        m = rec["models"]
        t_a += m["total_v14_anchor"]["maj"][2]
        t_14 += m["v14_pure_blend"]["maj"][2]
        t_15 += m["total_v15_pure"]["maj"][2]
        lines.append(
            f"| {d} | {rec['n']} | {_fmt_cell(m, 'total_v14_anchor')} | {_fmt_cell(m, 'v14_pure_blend')} | **{_fmt_cell(m, 'total_v15_pure')}** | {t_a:+.1f} / {t_14:+.1f} / **{t_15:+.1f}U** |"
        )

    lines.extend(
        [
            "",
            "## 3. Game-by-Game Log — Spread (`2026-10-20 .. 2026-12-12`, Paired `n=308`)",
            "",
            "| Date | Matchup | Score / Margin | Line (H) | Cover | `v12_anchor` | `nba-spread-v13` | **`nba-spread-v14-pure`** |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for i, r in enumerate(sp_rows):
        sm = r["spread_mkt"]
        L = float(sm["threshold_home_margin"])
        act = float(r["margin"])
        yl = 1.0 if act > L else 0.0
        cov = "HOME" if yl > 0.5 else "AWAY"
        ah, aa = float(sm["ask_home"]), float(sm["ask_away"])
        cells = []
        for k in ("v12_anchor", "spread_v13", "spread_v14_pure"):
            g = _game_outcome(float(sp_mods[k]["p"][i]), ah, aa, yl, ("H", "A"))
            tag = "W" if g["win"] else "L"
            cells.append(
                f"{g['side']} {g['p'] * 100:.1f}% vs {g['ask'] * 100:.0f}¢ ({g['edge'] * 100:+.1f}%) {tag} {g['pnl']:+.2f}U"
            )
        lines.append(
            f"| {r['date']} | {r['away_team']} @ {r['home_team']} | {int(r['away_score'])}-{int(r['home_score'])} ({act:+.0f}) | {-L:+.1f} | {cov} | {cells[0]} | {cells[1]} | {cells[2]} |"
        )

    lines.extend(
        [
            "",
            "## 4. Game-by-Game Log — Totals (`2026-10-20 .. 2026-12-12`, Paired `n=280`)",
            "",
            "| Date | Matchup | Actual Tot | PM Line | Result | `total-v14` (Anchor) | `v14_pure_blend` | **`total-v15-pure`** |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for i, r in enumerate(tot_rows):
        pm = r["pm_tot_mkt"]
        L = float(pm["line"])
        act = float(r["actual_total"])
        yl = 1.0 if abs(act - L) > 1e-9 and act > L else (0.0 if abs(act - L) > 1e-9 else None)
        res_s = "PUSH" if yl is None else ("OVER" if yl > 0.5 else "UNDER")
        ao, au = float(pm["ask_over"]), float(pm["ask_under"])
        cells = []
        for k in ("total_v14_anchor", "v14_pure_blend", "total_v15_pure"):
            g = _game_outcome(float(tot_mods[k]["p"][i]), ao, au, yl, ("O", "U"))
            tag = "P" if g["win"] is None else ("W" if g["win"] else "L")
            cells.append(
                f"{g['side']} {g['p'] * 100:.1f}% vs {g['ask'] * 100:.0f}¢ ({g['edge'] * 100:+.1f}%) {tag} {g['pnl']:+.2f}U"
            )
        lines.append(
            f"| {r['date']} | {r['away_team']} @ {r['home_team']} | {act:.0f} | {L:.1f} | {res_s} | {cells[0]} | {cells[1]} | {cells[2]} |"
        )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)", flush=True)

    # Also print compact console summaries for Last 14 days (2026-11-29..12-12) Day-by-Day & Dec 10-12 Game-by-Game
    print("\n=== SPREAD DAY-BY-DAY (LAST 14 DAYS: 2026-11-29..12-12) ===")
    for d in sorted(sp_days)[-14:]:
        m = sp_days[d]["models"]
        print(
            f"{d} ({sp_days[d]['n']:2d}g) | "
            f"v12: {m['v12_anchor']['maj'][0]}-{m['v12_anchor']['maj'][1]} ({m['v12_anchor']['maj'][2]:+5.2f}U) / G0:{m['v12_anchor']['g0'][2]:+5.2f}U | "
            f"v13: {m['spread_v13']['maj'][0]}-{m['spread_v13']['maj'][1]} ({m['spread_v13']['maj'][2]:+5.2f}U) / G0:{m['spread_v13']['g0'][2]:+5.2f}U | "
            f"v14_pure: {m['spread_v14_pure']['maj'][0]}-{m['spread_v14_pure']['maj'][1]} ({m['spread_v14_pure']['maj'][2]:+5.2f}U) / G0:{m['spread_v14_pure']['g0'][2]:+5.2f}U"
        )

    print("\n=== TOTALS DAY-BY-DAY (LAST 14 DAYS: 2026-11-29..12-12) ===")
    for d in sorted(tot_days)[-14:]:
        m = tot_days[d]["models"]
        print(
            f"{d} ({tot_days[d]['n']:2d}g) | "
            f"v14_anch: {m['total_v14_anchor']['maj'][0]}-{m['total_v14_anchor']['maj'][1]} ({m['total_v14_anchor']['maj'][2]:+5.2f}U) / G0:{m['total_v14_anchor']['g0'][2]:+5.2f}U | "
            f"v14_pure: {m['v14_pure_blend']['maj'][0]}-{m['v14_pure_blend']['maj'][1]} ({m['v14_pure_blend']['maj'][2]:+5.2f}U) / G0:{m['v14_pure_blend']['g0'][2]:+5.2f}U | "
            f"v15_pure: {m['total_v15_pure']['maj'][0]}-{m['total_v15_pure']['maj'][1]} ({m['total_v15_pure']['maj'][2]:+5.2f}U) / G0:{m['total_v15_pure']['g0'][2]:+5.2f}U"
        )


if __name__ == "__main__":
    main()
