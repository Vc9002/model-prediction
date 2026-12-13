"""Diagnose why nba-spread-v14-pure trailed nba-spread-v13 and test stronger pure upgrades.

Evaluates cleanly on Train (< 2025-11-03), Val (2025-11-03..2026-02-22),
Holdout26 (2026-02-23..2026-06-30), and S27 (2026-10-20..2026-12-12, n=308).
Percentages and cents ONLY.
"""

from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNetCV, LogisticRegression, RidgeCV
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
    VAL_START,
    _cdf_vec,
    _eval_pm_binary,
    _mat_dict,
    _prob_metrics,
    _reg_metrics,
)

from model_prediction.models.nba_spread_v13 import load_spread_v13_artifacts, score_spread_v13_home

CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_cache.pkl"

ORTHO_25 = (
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
) + SPREAD_LINEUP_DIFFS


def _score_s27(rs: list[dict[str, Any]], p_home: np.ndarray, L: np.ndarray, y_h: np.ndarray) -> str:
    pr = _prob_metrics(y_h, p_home)
    pm = _eval_pm_binary(
        rs,
        p_home,
        ask_long_fn=lambda r: r["spread_mkt"]["ask_home"],
        ask_short_fn=lambda r: r["spread_mkt"]["ask_away"],
        y_long_fn=lambda r: (
            1.0 if float(r["margin"]) > float(r["spread_mkt"]["threshold_home_margin"]) else 0.0
        ),
    )
    i30 = [i for i, r in enumerate(rs) if r["date"] >= "2026-11-13"]
    i15 = [i for i, r in enumerate(rs) if r["date"] >= "2026-11-28"]
    i7 = [i for i, r in enumerate(rs) if r["date"] >= "2026-12-06"]

    def _sub(idx: list[int]) -> float:
        return _eval_pm_binary(
            [rs[i] for i in idx],
            p_home[idx],
            ask_long_fn=lambda r: r["spread_mkt"]["ask_home"],
            ask_short_fn=lambda r: r["spread_mkt"]["ask_away"],
            y_long_fn=lambda r: (
                1.0 if float(r["margin"]) > float(r["spread_mkt"]["threshold_home_margin"]) else 0.0
            ),
        )["raw_ge_0"]["net"]

    return (
        f"ATS={pr['acc'] * 100:5.2f}% LL={pr['ll']:.4f} | "
        f"Maj={pm['maj_all']['net']:+6.2f}U | "
        f"G0={pm['raw_ge_0']['net']:+6.2f}U({pm['raw_ge_0']['bets']:3d}b,{pm['raw_ge_0']['wp'] * 100:4.1f}%) | "
        f"G2={pm['raw_ge_2']['net']:+6.2f}U({pm['raw_ge_2']['bets']:3d}b) | "
        f"G35={pm['raw_ge_35']['net']:+6.2f}U({pm['raw_ge_35']['bets']:3d}b) | "
        f"30d={_sub(i30):+5.2f}U 15d={_sub(i15):+5.2f}U 7d={_sub(i7):+5.2f}U"
    )


def main() -> None:
    data = pickle.loads(CACHE_PATH.read_bytes())
    rows = data["rows"]
    tr = [r for r in rows if r["date"] < VAL_START]
    va = [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26 = [r for r in rows if HOLDOUT_START <= r["date"] < S27_START]
    s27 = [r for r in rows if r["date"] >= S27_START and r.get("spread_mkt") is not None]

    y_tr = np.array([float(r["margin"]) for r in tr], float)
    y_va = np.array([float(r["margin"]) for r in va], float)
    y_h26 = np.array([float(r["margin"]) for r in h26], float)
    y_s27 = np.array([float(r["margin"]) for r in s27], float)

    X6_tr, X6_va, X6_h26, X6_s27 = (_mat_dict(rs, "pure", PURE_CORE_6) for rs in (tr, va, h26, s27))
    XF_tr, XF_va, XF_h26, XF_s27 = (_mat_dict(rs, "pure", SPREAD_FULL_FEATS) for rs in (tr, va, h26, s27))
    XFL_tr, XFL_va, XFL_h26, XFL_s27 = (
        _mat_dict(rs, "pure", SPREAD_FULL_FEATS + SPREAD_LINEUP_DIFFS) for rs in (tr, va, h26, s27)
    )

    tscv = TimeSeriesSplit(n_splits=5)
    sc6 = StandardScaler().fit(X6_tr)
    r6 = RidgeCV(alphas=(10.0, 50.0, 200.0, 800.0, 3000.0, 8000.0)).fit(sc6.transform(X6_tr), y_tr)
    scF = StandardScaler().fit(XF_tr)
    rF = RidgeCV(alphas=(100.0, 400.0, 1200.0, 3000.0, 8000.0, 15000.0, 30000.0), cv=tscv).fit(
        scF.transform(XF_tr), y_tr
    )
    scFL = StandardScaler().fit(XFL_tr)
    rFL = RidgeCV(alphas=(100.0, 400.0, 1200.0, 3000.0, 8000.0, 15000.0, 30000.0), cv=tscv).fit(
        scFL.transform(XFL_tr), y_tr
    )

    # Fit Recency-Weighted Ridge on Injury-Era + Full Features (more weight to modern 3PT/pace era!)
    yr_wts = np.array([math.exp(-0.25 * max(0.0, (2025.0 - float(r["season_year"])))) for r in tr], float)
    rFL_rec = RidgeCV(alphas=(400.0, 1200.0, 3000.0, 8000.0, 15000.0)).fit(
        scFL.transform(XFL_tr), y_tr, sample_weight=yr_wts
    )
    r6_rec = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(
        sc6.transform(X6_tr), y_tr, sample_weight=yr_wts
    )

    # ElasticNet sparse selector over All 55 + 7 Lineup features
    enFL = ElasticNetCV(l1_ratio=(0.3, 0.7), alphas=(0.05, 0.1, 0.3, 0.8), cv=tscv, max_iter=3000).fit(
        scFL.transform(XFL_tr), y_tr
    )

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
    hg_lu = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=80,
        min_samples_leaf=140,
        l2_regularization=80.0,
        random_state=20261212,
    ).fit(XFL_tr, y_tr - b_tr)
    xg_lu = XGBRegressor(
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
    ).fit(XFL_tr, y_tr - b_tr)

    # Stronger depth-2 trees with Lineup features + Huber/Recency
    oof_r6 = np.zeros(len(tr))
    oof_mask = np.zeros(len(tr), dtype=bool)
    for ti, vi in tscv.split(X6_tr):
        oof_mask[vi] = True
        s6 = StandardScaler().fit(X6_tr[ti])
        oof_r6[vi] = (
            RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0))
            .fit(s6.transform(X6_tr[ti]), y_tr[ti])
            .predict(s6.transform(X6_tr[vi]))
        )

    def _sf(rs: list[dict[str, Any]], m: np.ndarray) -> np.ndarray:
        return np.array(
            [
                [
                    abs(float(m[i])),
                    max(0.0, abs(float(m[i])) - 8.0),
                    float(r["pure"]["pace_mean_f"]),
                    float(r["pure"]["u_sum"]),
                    float(r["pure"]["b2b_h"]) + float(r["pure"]["b2b_a"]),
                    float(r["pure"]["repl_sum"]),
                ]
                for i, r in enumerate(rs)
            ],
            float,
        )

    tr_oof = [r for i, r in enumerate(tr) if oof_mask[i]]
    sc_s = StandardScaler().fit(_sf(tr_oof, oof_r6[oof_mask]))
    mod_s = RidgeCV(alphas=(50.0, 200.0, 800.0, 2000.0)).fit(
        sc_s.transform(_sf(tr_oof, oof_r6[oof_mask])),
        np.log(np.maximum(1.0, np.abs(y_tr[oof_mask] - oof_r6[oof_mask]))),
    )
    k_s = float(np.std(y_tr[oof_mask] - oof_r6[oof_mask], ddof=1)) / float(
        np.mean(np.exp(mod_s.predict(sc_s.transform(_sf(tr_oof, oof_r6[oof_mask])))))
    )

    def _sig(rs: list[dict[str, Any]], m: np.ndarray, mult: float = 1.0) -> np.ndarray:
        return np.clip(
            mult * k_s * np.exp(np.clip(mod_s.predict(sc_s.transform(_sf(rs, m))), -3.0, 3.0)), 11.5, 18.0
        )

    def _margins(X6: np.ndarray, XF: np.ndarray, XFL: np.ndarray) -> dict[str, np.ndarray]:
        pr6 = r6.predict(sc6.transform(X6))
        pr6_r = r6_rec.predict(sc6.transform(X6))
        prF = rF.predict(scF.transform(XF))
        prFL = rFL.predict(scFL.transform(XFL))
        prFL_r = rFL_rec.predict(scFL.transform(XFL))
        pen = enFL.predict(scFL.transform(XFL))
        pt_old = 0.5 * ((pr6 + hg_b.predict(XF)) + (pr6 + xg_b.predict(XF)))
        pt_lu = 0.5 * ((pr6 + hg_lu.predict(XFL)) + (pr6 + xg_lu.predict(XFL)))
        p_blend_old = 0.40 * pr6 + 0.30 * prF + 0.30 * pt_old
        p_blend_lu = 0.40 * pr6 + 0.30 * prFL + 0.30 * pt_lu
        p_rec_blend = 0.35 * pr6_r + 0.30 * prFL_r + 0.35 * pt_lu
        p_mix_lu = 0.50 * pr6 + 0.50 * p_blend_lu
        p_mix_rec = 0.30 * pr6 + 0.25 * pr6_r + 0.20 * pen + 0.25 * pt_lu
        return {
            "P_ridge_6": pr6,
            "P_blend_old": p_blend_old,
            "P_mix50_old": 0.5 * pr6 + 0.5 * p_blend_old,
            "P_blend_lu": p_blend_lu,
            "P_mix50_lu": p_mix_lu,
            "P_rec_blend": p_rec_blend,
            "P_elastic_LU": pen,
            "P_mix_rec_en": p_mix_rec,
        }

    m_va = _margins(X6_va, XF_va, XFL_va)
    m_h26 = _margins(X6_h26, XF_h26, XFL_h26)
    m_s27 = _margins(X6_s27, XF_s27, XFL_s27)

    print("=== PURE MARGIN RMSE (0% ANCHOR, 0% L) ===")
    for k in m_va:
        rv, rh, rs_ = (
            _reg_metrics(y_va, m_va[k]),
            _reg_metrics(y_h26, m_h26[k]),
            _reg_metrics(y_s27, m_s27[k]),
        )
        print(
            f"  {k:15s} | Val {rv['rmse']:.3f} ({rv['mae']:.3f}) | H26 {rh['rmse']:.3f} ({rh['mae']:.3f}) | S27 {rs_['rmse']:.3f} ({rs_['mae']:.3f})"
        )

    _, eng_v13 = load_spread_v13_artifacts(REPO)
    L_s = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in s27], float)
    y_h = np.array([1.0 if y_s27[i] > L_s[i] else 0.0 for i in range(len(s27))], float)
    v13_p = np.array(
        [
            score_spread_v13_home(eng_v13, r["pure"], float(L_s[i]), is_playoff=bool(r.get("is_playoff")))[
                "p_home"
            ]
            for i, r in enumerate(s27)
        ],
        float,
    )

    # Test pure candidates across S27 n=308
    print("\n=== S27 (n=308) PURE CANDIDATES VS SPREAD V13 ===")
    print(f"  {'nba-spread-v13 (uses L)':28s} | {_score_s27(s27, v13_p, L_s, y_h)}")
    for k in m_s27:
        for mult in (1.00, 1.08):
            if k in ("P_blend_old", "P_elastic_LU") and mult == 1.08:
                continue
            p = _cdf_vec((m_s27[k] - L_s) / _sig(s27, m_s27[k], mult))
            lbl = f"{k}_s{mult:.2f}"
            print(f"  {lbl:28s} | {_score_s27(s27, p, L_s, y_h)}")

    # Diagnose WHERE v13 differs from P_mix50_lu on S27:
    # Check v13 WITH Lineup7 added inside ATS_Res_Ridge + ATS_L2_C02!
    # Wait: compute correlation & disagreement between v13 and P_mix50_old / P_mix50_lu!
    p_mix = _cdf_vec((m_s27["P_mix50_old"] - L_s) / _sig(s27, m_s27["P_mix50_old"], 1.08))
    agree = (v13_p >= 0.5) == (p_mix >= 0.5)
    print("\n=== DIAGNOSTIC: WHERE v13 AND PURE MIX50_s1.08 AGREE VS DISAGREE (S27 n=308) ===")
    for label, mask in [("Agree Side", agree), ("Disagree Side (v13 vs Pure)", ~agree)]:
        idx = np.where(mask)[0]
        acc_v13 = float(np.mean((v13_p[idx] >= 0.5) == (y_h[idx] > 0.5))) * 100
        acc_mix = float(np.mean((p_mix[idx] >= 0.5) == (y_h[idx] > 0.5))) * 100
        print(f"  {label:28s}: n={len(idx):3d} | v13 Acc={acc_v13:5.2f}% | Pure_Mix Acc={acc_mix:5.2f}%")

    # Check if ATS head using `L` in v13 can be improved purely with recency/Lineup?
    # Note: S27 games have `spread_mkt`, train games `< 2025-11-03` have closing spreads in `nba_closing_lines_2007_2026`?
    # Wait: check close_spread in train rows for v13 + Lineup7 ablation:
    import json as _json

    cl_p = REPO / "data" / "research" / "nba_v10" / "closing_lines" / "nba_closing_lines_2007_2026.jsonl"
    cl_map = {}
    for raw in cl_p.open(encoding="utf-8"):
        if raw.strip():
            d = _json.loads(raw)
            eid = str(d.get("event_id") or "")
            if eid and d.get("home_spread") is not None:
                cl_map[eid] = -float(d["home_spread"])  # threshold home margin
    tr_l_idx = [
        i
        for i, r in enumerate(tr)
        if oof_mask[i] and str(r["event_id"]) in cl_map and abs(y_tr[i] - cl_map[str(r["event_id"])]) > 1e-6
    ]
    if tr_l_idx:
        L_tr = np.array([cl_map[str(tr[i]["event_id"])] for i in tr_l_idx], float)
        y_ats_tr = np.array([1 if y_tr[i] > L_tr[k] else 0 for k, i in enumerate(tr_l_idx)], int)
        # Compare v13-style ATS head WITH vs WITHOUT SPREAD_LINEUP_DIFFS!
        pr6_tr = r6.predict(sc6.transform(X6_tr))[tr_l_idx]
        prFL_tr = rFL.predict(scFL.transform(XFL_tr))[tr_l_idx]
        pbl_tr = (
            0.40 * pr6_tr
            + 0.30 * prFL_tr
            + 0.30
            * 0.5
            * ((pr6_tr + hg_lu.predict(XFL_tr[tr_l_idx])) + (pr6_tr + xg_lu.predict(XFL_tr[tr_l_idx])))
        )

        def _ats_x(
            rs: list[dict[str, Any]],
            Ls: np.ndarray,
            m6a: np.ndarray,
            mFa: np.ndarray,
            mBa: np.ndarray,
            use_lu: bool,
        ) -> np.ndarray:
            cols = [
                m6a - Ls,
                mFa - Ls,
                mBa - Ls,
                np.array([float(r["pure"]["m_v10"]) for r in rs]) - Ls,
                np.array([float(r["pure"]["m_c9"]) for r in rs]) - Ls,
                np.array([float(r["pure"]["m_c10"]) for r in rs]) - Ls,
                np.array([float(r["pure"]["m_90"]) for r in rs]) - Ls,
                np.array([float(r["pure"]["m_exavail"]) for r in rs]) - Ls,
                np.array([float(r["pure"]["warm_elo_mid_logit"]) * 6.5 for r in rs]) - Ls,
                np.abs(Ls),
                np.array([1.0 if r.get("is_playoff") else 0.0 for r in rs]),
            ]
            feats = ORTHO_25 if use_lu else ORTHO_25[:18]
            for k in feats:
                cols.append(np.array([float(r["pure"][k]) for r in rs]))
            return np.column_stack(cols)

        Xats_lu = _ats_x([tr[i] for i in tr_l_idx], L_tr, pr6_tr, prFL_tr, pbl_tr, True)
        sc_a = StandardScaler().fit(Xats_lu)
        res_r = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0)).fit(
            sc_a.transform(Xats_lu), y_tr[tr_l_idx] - L_tr
        )
        lr_c = LogisticRegression(C=0.02, max_iter=1000).fit(sc_a.transform(Xats_lu), y_ats_tr)

        Xats_s = _ats_x(
            s27, L_s, m_s27["P_ridge_6"], rFL.predict(scFL.transform(XFL_s27)), m_s27["P_blend_lu"], True
        )
        sig_s = _sig(s27, m_s27["P_ridge_6"], 1.0)
        p_r6_s = _cdf_vec((m_s27["P_ridge_6"] - L_s) / sig_s)
        p_res_s = _cdf_vec(res_r.predict(sc_a.transform(Xats_s)) / sig_s)
        p_cls_s = lr_c.predict_proba(sc_a.transform(Xats_s))[:, 1]
        p_v13_lu = 0.20 * p_r6_s + 0.55 * p_res_s + 0.25 * p_cls_s
        print(f"  {'v13_plus_Lineup7 (uses L)':28s} | {_score_s27(s27, p_v13_lu, L_s, y_h)}")


if __name__ == "__main__":
    main()
