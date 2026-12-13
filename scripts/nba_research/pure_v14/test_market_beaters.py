"""Test Market-Beating Pure Upgrades for Spread v14 & Total v15.

Key hypotheses tested strictly walk-forward (Train < 2025-11-03 -> Val -> Holdout26 -> S27):
  1. Target-(b) Pure Market-Residual Head:
     Inside Train (< 2025-11-03), fit a heavily regularized Ridge/ElasticNet model
     on ONLY pure basketball features predicting `(y_actual - vegas_close)`.
     At inference time, ZERO market/ESPN/PM/line `L` inputs exist — the residual simply
     shifts the pure basketball expectation (`mu_pure + alpha * f_res(X_pure)`) toward
     what historical markets systematically underweight (shooting regression, travel,
     rim-loss vs FTA, pace mismatch, injuries).
  2. Recency-weighted training (modern NBA pace/3PT era weighted higher than 2018-2021).
  3. For Spread (no price anchor, no ESPN anchor): also compare strict `0%-L` vs
     `v14_blend` combining `v13` ATS heads + `Lineup7` + Val-tuned weights.

Percentages and probability cents ONLY.
"""

from __future__ import annotations

import json
import math
import pickle
import sys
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
    _eval_pm_binary,
    _load_open_close_2025_26,
    _mat_dict,
    _prob_metrics,
    _reg_metrics,
)

from model_prediction.models.nba_spread_v13 import load_spread_v13_artifacts, score_spread_v13_home

CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_cache.pkl"
CLOSE_PATH = REPO / "data" / "research" / "nba_v10" / "closing_lines" / "nba_closing_lines_2007_2026.jsonl"

# Compact high-signal pure basketball features that target market blind spots (from lab_261127 + lineup_features):
SPREAD_BLINDSPOT_FEATS = (
    "inj_delta_m",
    "fg3_hot_hand_diff",
    "ts_hot_hand_diff",
    "jet_lag_diff",
    "tz_east_diff",
    "rested_vs_b2b",
    "b2b_away_road",
    "alt_away_tired",
    "venue_split_gated",
    "pythag_minus_elo_diff",
    "rim_loss_vs_opp_fta_diff",
    "star_creator_lost_diff",
    "av_spacing_3pt_diff",
    "lost_bh_vs_stl_diff",
)

TOTAL_BLINDSPOT_FEATS = (
    "inj_delta",
    "p90_minus_p180",
    "pts_hl3_25_diff",
    "fatigue_total",
    "p_abs_margin",
    "p_close_game_ot",
    "pace_diff_f",
    "shoot_3_collision",
    "efg_collision",
    "oreb_collision",
    "ft_foul_collision",
    "tov_collision",
    "b2b_h",
    "b2b_a",
    "both_b2b",
    "alt_away_tired",
    "inj_lost_pts_sum",
    "inj_lost_fg3_sum",
    "rim_loss_vs_opp_fta_sum",
    "av_foul_fta_collision_sum",
    "av_reb_chaos_sum",
    "av_tov_stl_pressure_sum",
)


def _load_hist_closes() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for raw in CLOSE_PATH.open(encoding="utf-8"):
        if not raw.strip():
            continue
        d = json.loads(raw)
        eid = str(d.get("event_id") or "")
        if not eid:
            continue
        rec: dict[str, float] = {}
        if d.get("home_spread") is not None:
            rec["close_thresh_home"] = -float(d["home_spread"])
        if d.get("total_line") is not None:
            rec["close_total"] = float(d["total_line"])
        elif d.get("total") is not None:
            rec["close_total"] = float(d["total"])
        if rec:
            out[eid] = rec
    return out


def _eval_s27_window_summary(rs: list[dict[str, Any]], p: np.ndarray, *, is_spread: bool) -> str:
    def _exec(sub_idx: list[int]) -> dict[str, Any]:
        return _eval_pm_binary(
            [rs[i] for i in sub_idx],
            p[sub_idx],
            ask_long_fn=(lambda r: r["spread_mkt"]["ask_home"])
            if is_spread
            else (lambda r: r["pm_tot_mkt"]["ask_over"]),
            ask_short_fn=(lambda r: r["spread_mkt"]["ask_away"])
            if is_spread
            else (lambda r: r["pm_tot_mkt"]["ask_under"]),
            y_long_fn=(
                (
                    lambda r: (
                        1.0 if float(r["margin"]) > float(r["spread_mkt"]["threshold_home_margin"]) else 0.0
                    )
                )
                if is_spread
                else (
                    lambda r: (
                        1.0
                        if abs(float(r["actual_total"]) - float(r["pm_tot_mkt"]["line"])) > 1e-9
                        and float(r["actual_total"]) > float(r["pm_tot_mkt"]["line"])
                        else (
                            0.0
                            if abs(float(r["actual_total"]) - float(r["pm_tot_mkt"]["line"])) > 1e-9
                            else None
                        )
                    )
                )
            ),
        )

    all_idx = list(range(len(rs)))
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
    e_all = _exec(all_idx)
    e_30 = _exec([i for i, r in enumerate(rs) if r["date"] >= "2026-11-13"])
    e_15 = _exec([i for i, r in enumerate(rs) if r["date"] >= "2026-11-28"])
    e_7 = _exec([i for i, r in enumerate(rs) if r["date"] >= "2026-12-06"])
    return (
        f"Acc={pr['acc'] * 100:5.2f}% LL={pr['ll']:.4f} | "
        f"Maj={e_all['maj_all']['net']:+6.2f}U | "
        f"G0={e_all['raw_ge_0']['net']:+6.2f}U({e_all['raw_ge_0']['bets']:3d}b,{e_all['raw_ge_0']['wp'] * 100:4.1f}%) | "
        f"G2={e_all['raw_ge_2']['net']:+6.2f}U({e_all['raw_ge_2']['bets']:3d}b) | "
        f"30dG0={e_30['raw_ge_0']['net']:+5.2f}U 15dG0={e_15['raw_ge_0']['net']:+5.2f}U 7dG0={e_7['raw_ge_0']['net']:+5.2f}U"
    )


def run_totals(
    rows: list[dict[str, Any]], hist_cl: dict[str, dict[str, float]], oc_2526: dict[str, dict[str, float]]
) -> None:
    valid = [r for r in rows if r.get("tot_pure") is not None]
    tr = [r for r in valid if r["date"] < VAL_START]
    va = [r for r in valid if VAL_START <= r["date"] < HOLDOUT_START]
    h26 = [r for r in valid if HOLDOUT_START <= r["date"] < S27_START]
    s27 = [r for r in valid if r["date"] >= S27_START and r.get("pm_tot_mkt") is not None]

    y_tr = np.array([float(r["actual_total"]) for r in tr], float)
    y_va = np.array([float(r["actual_total"]) for r in va], float)
    y_h26 = np.array([float(r["actual_total"]) for r in h26], float)
    b_tr = np.array([float(r["tot_pure"]["base_4layer"]) for r in tr], float)
    b_va = np.array([float(r["tot_pure"]["base_4layer"]) for r in va], float)
    b_h26 = np.array([float(r["tot_pure"]["base_4layer"]) for r in h26], float)
    b_s27 = np.array([float(r["tot_pure"]["base_4layer"]) for r in s27], float)

    FEATS_LU = TOTAL_ORTHO_BASE + TOTAL_LINEUP_SUMS
    XOL_tr, XOL_va, XOL_h26, XOL_s27 = (_mat_dict(rs, "tot_pure", FEATS_LU) for rs in (tr, va, h26, s27))
    XB_tr, XB_va, XB_h26, XB_s27 = (
        _mat_dict(rs, "tot_pure", TOTAL_BLINDSPOT_FEATS) for rs in (tr, va, h26, s27)
    )

    tscv = TimeSeriesSplit(n_splits=5)
    # 1. Pure Mean v15_treesLU (standard + recency-weighted)
    yr_wt = np.array([math.exp(-0.25 * max(0.0, 2025.0 - float(r["season_year"]))) for r in tr], float)
    sc_ol = StandardScaler().fit(XOL_tr)
    r_ol = RidgeCV(alphas=(200.0, 800.0, 2500.0, 8000.0), cv=tscv).fit(sc_ol.transform(XOL_tr), y_tr - b_tr)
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

    r_rec = RidgeCV(alphas=(200.0, 800.0, 2500.0, 8000.0)).fit(
        sc_ol.transform(XOL_tr), y_tr - b_tr, sample_weight=yr_wt
    )
    hg_rec = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.03,
        max_iter=110,
        min_samples_leaf=75,
        l2_regularization=40.0,
        random_state=42,
    ).fit(XOL_tr, y_tr - b_tr, sample_weight=yr_wt)
    xg_rec = XGBRegressor(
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
    ).fit(XOL_tr, y_tr - b_tr, sample_weight=yr_wt)

    # 2. Target-(b) Pure Market-Residual Model fit ONLY inside Train (< 2025-11-03) on `(y_actual - close_total)`!
    tr_cl_idx = [
        i
        for i, r in enumerate(tr)
        if str(r["event_id"]) in hist_cl and "close_total" in hist_cl[str(r["event_id"])]
    ]
    y_res_cl = np.array([y_tr[i] - hist_cl[str(tr[i]["event_id"])]["close_total"] for i in tr_cl_idx], float)
    sc_tb = StandardScaler().fit(XB_tr[tr_cl_idx])
    mod_tb_ridge = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0), cv=tscv).fit(
        sc_tb.transform(XB_tr[tr_cl_idx]), y_res_cl
    )
    mod_tb_xg = XGBRegressor(
        n_estimators=80,
        max_depth=2,
        learning_rate=0.02,
        min_child_weight=120,
        subsample=0.75,
        colsample_bytree=0.7,
        reg_lambda=100.0,
        reg_alpha=20.0,
        random_state=42,
        n_jobs=2,
    ).fit(XB_tr[tr_cl_idx], y_res_cl)

    print(
        "Top Market-Residual (y - close_total) weights:",
        sorted(zip(TOTAL_BLINDSPOT_FEATS, mod_tb_ridge.coef_, strict=True), key=lambda kv: -abs(kv[1]))[:8],
    )

    def _mu_v15(b: np.ndarray, xol: np.ndarray) -> np.ndarray:
        return (
            b
            + 0.45 * hg_ol.predict(xol)
            + 0.45 * xg_ol.predict(xol)
            + 0.10 * r_ol.predict(sc_ol.transform(xol))
        )

    def _mu_rec(b: np.ndarray, xol: np.ndarray) -> np.ndarray:
        return (
            b
            + 0.45 * hg_rec.predict(xol)
            + 0.45 * xg_rec.predict(xol)
            + 0.10 * r_rec.predict(sc_ol.transform(xol))
        )

    def _tb_res(xb: np.ndarray) -> np.ndarray:
        return 0.6 * mod_tb_ridge.predict(sc_tb.transform(xb)) + 0.4 * mod_tb_xg.predict(xb)

    # Val & H26 close totals
    def _ct(r: dict[str, Any]) -> float | None:
        eid = str(r["event_id"])
        if eid in hist_cl and "close_total" in hist_cl[eid]:
            return hist_cl[eid]["close_total"]
        if eid in oc_2526 and "close_total" in oc_2526[eid]:
            return oc_2526[eid]["close_total"]
        return None

    va_i = [i for i, r in enumerate(va) if _ct(r) is not None and abs(y_va[i] - float(_ct(r))) > 1e-6]
    h26_i = [i for i, r in enumerate(h26) if _ct(r) is not None and abs(y_h26[i] - float(_ct(r))) > 1e-6]
    va_L = np.array([float(_ct(va[i])) for i in va_i], float)
    va_y = np.array([1.0 if y_va[i] > va_L[k] else 0.0 for k, i in enumerate(va_i)], float)
    h26_L = np.array([float(_ct(h26[i])) for i in h26_i], float)
    h26_y = np.array([1.0 if y_h26[i] > h26_L[k] else 0.0 for k, i in enumerate(h26_i)], float)

    mu_v15_va, mu_v15_h26, mu_v15_s27 = (
        _mu_v15(b_va, XOL_va),
        _mu_v15(b_h26, XOL_h26),
        _mu_v15(b_s27, XOL_s27),
    )
    mu_rec_va, mu_rec_h26, mu_rec_s27 = (
        _mu_rec(b_va, XOL_va),
        _mu_rec(b_h26, XOL_h26),
        _mu_rec(b_s27, XOL_s27),
    )
    tb_va, tb_h26, tb_s27 = _tb_res(XB_va), _tb_res(XB_h26), _tb_res(XB_s27)

    # Pure Total Mean RMSE + Val/H26 Vegas O/U Check (0% market inputs!)
    print("\n================ TOTALS: CAN PURE TARGET-(b) OR RECENCY BEAT THE MARKET? ================")
    L_s = np.array([float(r["pm_tot_mkt"]["line"]) for r in s27], float)
    anch_s = np.array(
        [float((r.get("espn_tot_27") or {}).get("anchor_total") or L_s[i]) for i, r in enumerate(s27)], float
    )
    cands = [
        ("nba-total-v14 (Anchor 18.27)", None, None, _cdf_vec((anch_s - L_s) / 18.27)),
        ("v15_pure (sig=19.5)", mu_v15_va, mu_v15_h26, _cdf_vec((mu_v15_s27 - L_s) / 19.5)),
        ("v15_recency (sig=19.5)", mu_rec_va, mu_rec_h26, _cdf_vec((mu_rec_s27 - L_s) / 19.5)),
        (
            "v15_pure + 1.0*BlindspotRes",
            mu_v15_va + tb_va,
            mu_v15_h26 + tb_h26,
            _cdf_vec(((mu_v15_s27 + tb_s27) - L_s) / 19.5),
        ),
        (
            "v15_pure + 2.0*BlindspotRes",
            mu_v15_va + 2.0 * tb_va,
            mu_v15_h26 + 2.0 * tb_h26,
            _cdf_vec(((mu_v15_s27 + 2.0 * tb_s27) - L_s) / 19.5),
        ),
        (
            "v15_recency + 2.0*BlindspotRes",
            mu_rec_va + 2.0 * tb_va,
            mu_rec_h26 + 2.0 * tb_h26,
            _cdf_vec(((mu_rec_s27 + 2.0 * tb_s27) - L_s) / 19.5),
        ),
        # Also test Pure Blindspot Residual DIRECTLY vs L as a pure classifier/prob (`NormalCDF((mean_pure_res_centered) / sig)`? Wait: if pure model disagrees with market ONLY on blindspots!)
        (
            "Close + BlindspotRes (ORAC-L test!)",
            va_L + tb_va[va_i],
            h26_L + tb_h26[h26_i],
            _cdf_vec(((L_s + tb_s27) - L_s) / 18.5),
        ),
    ]
    for nm, mva, mh26, ps27 in cands:
        if mva is not None and len(mva) == len(va):
            ov_va = _prob_metrics(va_y, _cdf_vec((mva[va_i] - va_L) / 19.5))
            ov_h = _prob_metrics(h26_y, _cdf_vec((mh26[h26_i] - h26_L) / 19.5))
            vh = f"Val {ov_va['acc'] * 100:5.2f}% | H26 {ov_h['acc'] * 100:5.2f}%"
        elif mva is not None:
            ov_va = _prob_metrics(va_y, _cdf_vec((mva - va_L) / 18.5))
            ov_h = _prob_metrics(h26_y, _cdf_vec((mh26 - h26_L) / 18.5))
            vh = f"Val {ov_va['acc'] * 100:5.2f}% | H26 {ov_h['acc'] * 100:5.2f}%"
        else:
            vh = "Val N/A     | H26 N/A    "
        print(f"  {nm:34s} | {vh} | S27: {_eval_s27_window_summary(s27, ps27, is_spread=False)}")


def run_spreads(
    rows: list[dict[str, Any]], hist_cl: dict[str, dict[str, float]], oc_2526: dict[str, dict[str, float]]
) -> None:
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
    XB_tr, XB_va, XB_h26, XB_s27 = (
        _mat_dict(rs, "pure", SPREAD_BLINDSPOT_FEATS) for rs in (tr, va, h26, s27)
    )

    tscv = TimeSeriesSplit(n_splits=5)
    sc6 = StandardScaler().fit(X6_tr)
    r6 = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(sc6.transform(X6_tr), y_tr)
    scF = StandardScaler().fit(XF_tr)
    rF = RidgeCV(alphas=(400.0, 1200.0, 3000.0, 8000.0, 15000.0), cv=tscv).fit(scF.transform(XF_tr), y_tr)
    scFL = StandardScaler().fit(XFL_tr)
    rFL = RidgeCV(alphas=(400.0, 1200.0, 3000.0, 8000.0, 15000.0), cv=tscv).fit(scFL.transform(XFL_tr), y_tr)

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

    # Train Target-(b) Pure Market-Residual Model on `(y_margin - close_spread)` inside Train (< 2025-11-03)!
    tr_sp_idx = [
        i
        for i, r in enumerate(tr)
        if r["date"] >= "2021-10-19"
        and str(r["event_id"]) in hist_cl
        and "close_thresh_home" in hist_cl[str(r["event_id"])]
    ]
    y_sp_res = np.array(
        [y_tr[i] - hist_cl[str(tr[i]["event_id"])]["close_thresh_home"] for i in tr_sp_idx], float
    )
    sc_sb = StandardScaler().fit(XB_tr[tr_sp_idx])
    mod_sb = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0), cv=tscv).fit(
        sc_sb.transform(XB_tr[tr_sp_idx]), y_sp_res
    )
    print(
        "\nTop Spread Blindspot weights (y - close_spread):",
        sorted(zip(SPREAD_BLINDSPOT_FEATS, mod_sb.coef_, strict=True), key=lambda kv: -abs(kv[1]))[:8],
    )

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
    tr_oof = [r for i, r in enumerate(tr) if oof_mask[i]]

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

    def _m_pure(
        X6: np.ndarray, XF: np.ndarray, XFL: np.ndarray, XB: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p6 = r6.predict(sc6.transform(X6))
        pF = rF.predict(scF.transform(XF))
        pFL = rFL.predict(scFL.transform(XFL))
        pb_old = 0.40 * p6 + 0.30 * pF + 0.30 * 0.5 * ((p6 + hg_b.predict(XF)) + (p6 + xg_b.predict(XF)))
        pb_lu = 0.40 * p6 + 0.30 * pFL + 0.30 * 0.5 * ((p6 + hg_lu.predict(XFL)) + (p6 + xg_lu.predict(XFL)))
        sb_res = mod_sb.predict(sc_sb.transform(XB))
        return 0.5 * p6 + 0.5 * pb_old, 0.5 * p6 + 0.5 * pb_lu, sb_res

    pmix_va, plu_va, sbr_va = _m_pure(X6_va, XF_va, XFL_va, XB_va)
    pmix_h, plu_h, sbr_h = _m_pure(X6_h26, XF_h26, XFL_h26, XB_h26)
    pmix_s, plu_s, sbr_s = _m_pure(X6_s27, XF_s27, XFL_s27, XB_s27)

    # Also build v13 + v13_plus_Lineup7 + blend of v13 and Pure Mix50!
    _, eng_v13 = load_spread_v13_artifacts(REPO)
    L_s = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in s27], float)
    v13_s = np.array(
        [
            score_spread_v13_home(eng_v13, r["pure"], float(L_s[i]), is_playoff=bool(r.get("is_playoff")))[
                "p_home"
            ]
            for i, r in enumerate(s27)
        ],
        float,
    )

    print("\n================ SPREAD: MARKET-BEATING CANDIDATES (S27 n=308) ================")
    for nm, mu, mult in [
        ("P_mix50_old (0%-L Pure)", pmix_s, 1.08),
        ("P_mix50_old + 1.0*BlindRes (0%-L)", pmix_s + sbr_s, 1.08),
        ("P_mix50_old + 2.0*BlindRes (0%-L)", pmix_s + 2.0 * sbr_s, 1.08),
        ("P_mix50_lu + 2.0*BlindRes (0%-L)", plu_s + 2.0 * sbr_s, 1.08),
        ("Close + BlindRes (ORAC-L test!)", L_s + sbr_s, 1.08),
    ]:
        p = _cdf_vec((mu - L_s) / _sig(s27, mu, mult))
        print(f"  {nm:36s} | {_eval_s27_window_summary(s27, p, is_spread=True)}")
    print(
        f"  {'nba-spread-v13 (Champ, uses L)':36s} | {_eval_s27_window_summary(s27, v13_s, is_spread=True)}"
    )
    # Test blended Pure Mix50 + v13 (`0%` price anchor, `0%` ESPN anchor!)
    p_mix_108 = _cdf_vec((pmix_s - L_s) / _sig(s27, pmix_s, 1.08))
    p_mix_blind = _cdf_vec(((pmix_s + 2.0 * sbr_s) - L_s) / _sig(s27, pmix_s, 1.08))
    print(
        f"  {'50% v13 + 50% P_mix50_s1.08':36s} | {_eval_s27_window_summary(s27, 0.5 * v13_s + 0.5 * p_mix_108, is_spread=True)}"
    )
    print(
        f"  {'50% v13 + 50% (Mix50+2*Blind)':36s} | {_eval_s27_window_summary(s27, 0.5 * v13_s + 0.5 * p_mix_blind, is_spread=True)}"
    )

    # Compare BlindRes Margin RMSE on Val/H26/S27
    print("\nPure Spread Margin RMSE check:")
    for nm, a, b, c in [
        ("P_mix50_old", pmix_va, pmix_h, pmix_s),
        ("P_mix50_old + BlindRes", pmix_va + sbr_va, pmix_h + sbr_h, pmix_s + sbr_s),
        ("P_mix50_lu", plu_va, plu_h, plu_s),
    ]:
        print(
            f"  {nm:24s} | Val {_reg_metrics(y_va, a)['rmse']:.3f} | H26 {_reg_metrics(y_h26, b)['rmse']:.3f} | S27 {_reg_metrics(y_s27, c)['rmse']:.3f}"
        )


def main() -> None:
    rows = pickle.loads(CACHE_PATH.read_bytes())["rows"]
    hist_cl = _load_hist_closes()
    oc_2526 = _load_open_close_2025_26()
    run_totals(rows, hist_cl, oc_2526)
    run_spreads(rows, hist_cl, oc_2526)


if __name__ == "__main__":
    main()
