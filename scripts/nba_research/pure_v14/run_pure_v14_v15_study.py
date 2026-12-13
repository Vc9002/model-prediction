"""Walk-Forward Benchmark: Pure NBA Spread (`nba-spread-v14-pure`), Pure Total (`nba-total-v15-pure`), & Pure ML.

ZERO ESPN anchors, ZERO Polymarket mid/price anchors, ZERO Polymarket line `L` features
in ANY candidate model (`P(outcome > L) = CDF((mu_pure - L) / sig_pure)`).

Tests:
  1. Direct incremental value of the 16 NEW PIT availability-weighted Lineup Archetype,
     Rim-Protection, 3PT-Spacing, Rebound-Battle, and Star-Creator-Shock features.
  2. Walk-forward fit strictly on Train (< 2025-11-03) -> Val-only calibration (2025-11-03..2026-02-22)
     -> Locked OOS Holdout26 (2026-02-23..2026-06-30) -> Locked S27 (2026-10-20..2026-12-12).
  3. Zero-cherry-pick Polymarket execution across Full S27, 30d, 15d, Fresh 7d (12/06..12/12).

Percentages and probability cents ONLY — never American odds.
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from model_prediction.production_registry import compute_artifact_hash

CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_cache.pkl"
OUT_DIR = REPO / "outputs" / "nba" / "pure_v14"
SPREAD_ART_OUT = REPO / "config" / "models" / "research" / "nba-spread-v14-pure.json"
TOTAL_ART_OUT = REPO / "config" / "models" / "research" / "nba-total-v15-pure.json"

NORM = NormalDist()
FEE_COEFF = 0.06
VAL_START = "2025-11-03"
HOLDOUT_START = "2026-02-23"
S27_START = "2026-10-20"
L30_START = "2026-11-13"
L15_START = "2026-11-28"
FRESH_START = "2026-12-06"

SPREAD_LINEUP_DIFFS = (
    "av_rim_prot_diff",
    "rim_loss_vs_opp_fta_diff",
    "av_spacing_3pt_diff",
    "av_reb_battle_diff",
    "star_creator_lost_diff",
    "lost_bh_vs_stl_diff",
    "star_conc_diff",
)

TOTAL_LINEUP_SUMS = (
    "av_box_pts_sum",
    "av_star_top2_pts_sum",
    "inj_lost_pts_sum",
    "inj_lost_fg3_sum",
    "rim_loss_vs_opp_fta_sum",
    "av_foul_fta_collision_sum",
    "av_reb_chaos_sum",
    "av_tov_stl_pressure_sum",
    "star_conc_sum",
)

PURE_CORE_6 = ("m_v10", "m_c9", "m_c10", "m_90", "m_exavail", "warm_elo_mid_logit")

SPREAD_FULL_FEATS = (
    "m_v10",
    "m_c9",
    "m_c10",
    "m_90",
    "m_exavail",
    "m_c9_pace",
    "inj_delta_m",
    "c9_shift_m",
    "m_90_minus_c10",
    "inj_lost_pts_diff",
    "inj_lost_ast_diff",
    "inj_lost_def_diff",
    "inj_lost_ts_diff",
    "repl_diff",
    "warm_elo_slow_logit",
    "warm_elo_mid_logit",
    "warm_elo_fast_logit",
    "warm_elo_fast_minus_slow",
    "pythag_minus_elo_diff",
    "tm_hl5_diff",
    "tm_hl12_diff",
    "tm_hl30_diff",
    "tm_trend_gap",
    "tm_sea_diff",
    "adj_margin_s",
    "adj_margin_f",
    "adj_margin_sea",
    "adj_margin_f_gated",
    "adj_margin_sea_gated",
    "tm_hl5_gated",
    "elo_early_boost",
    "venue_split_margin",
    "venue_split_gated",
    "efg_match_diff",
    "tov_match_diff",
    "oreb_match_diff",
    "ft_match_diff",
    "fg3_match_diff",
    "ast_diff",
    "disrupt_diff",
    "fg3_hot_hand_diff",
    "ts_hot_hand_diff",
    "travel_miles_1g_diff",
    "travel_miles_3g_diff",
    "tz_east_diff",
    "jet_lag_diff",
    "rest_h",
    "rest_a",
    "b2b_h",
    "b2b_a",
    "rested_vs_b2b",
    "b2b_away_road",
    "alt_away_tired",
    "cont_min",
    "sea_w",
)

TOTAL_ORTHO_BASE = (
    "inj_delta",
    "p90_minus_p180",
    "pts_hl3_25_diff",
    "fatigue_total",
    "p_abs_margin",
    "p_close_game_ot",
    "p_blowout_risk",
    "p_margin_inj_shift",
    "p_repl_c9",
    "p_box_ts",
    "p_box_oreb",
    "p_box_pf",
    "pace_diff_f",
    "adj_margin_f",
    "shoot_3_collision",
    "efg_collision",
    "oreb_collision",
    "ft_foul_collision",
    "tov_collision",
    "combined_pf_rate",
    "combined_disrupt",
    "combined_ast_rate",
    "rest_h",
    "rest_a",
    "b2b_h",
    "b2b_a",
    "both_b2b",
    "g7_h",
    "g7_a",
    "road_streak_a",
    "alt_away_tired",
    "sea_progress",
)


def _cdf_vec(z: np.ndarray, df: float | None = None) -> np.ndarray:
    if df is None:
        return np.array([NORM.cdf(float(x)) for x in z], dtype=float)
    sc = math.sqrt((df - 2.0) / df)
    return np.asarray(student_t.cdf(z / sc, df=df), dtype=float)


def _mat_dict(rows: list[dict[str, Any]], key: str, cols: tuple[str, ...]) -> np.ndarray:
    if key == "pure":
        arr = [[float(r["pure"].get(c, 0.0) or 0.0) for c in cols] for r in rows]
    else:
        arr = [[float(r["tot_pure"]["feats"].get(c, 0.0) or 0.0) for c in cols] for r in rows]
    return np.nan_to_num(np.asarray(arr, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def _pm_fee(ask: float) -> float:
    return FEE_COEFF * ask * (1.0 - ask)


def _net_pnl(win: bool, ask: float) -> float:
    nc = min(0.999, ask + _pm_fee(ask))
    return ((1.0 - nc) / nc) if win else -1.0


def _load_open_close_2025_26() -> dict[str, dict[str, float]]:
    p = REPO / "data" / "research" / "nba_v10" / "closing_lines" / "nba_open_close_2025_26.jsonl"
    out: dict[str, dict[str, float]] = {}
    if not p.exists():
        return out
    for raw in p.open(encoding="utf-8"):
        if not raw.strip():
            continue
        d = json.loads(raw)
        eid = str(d.get("event_id") or "")
        if eid and d.get("close_total") is not None:
            out[eid] = {
                "close_total": float(d["close_total"]),
                "close_home_spread": float(d["close_home_spread"])
                if d.get("close_home_spread") is not None
                else 0.0,
            }
    return out


def _reg_metrics(y: np.ndarray, pred: np.ndarray, sig: np.ndarray | None = None) -> dict[str, float]:
    err = pred - y
    out = {
        "n": len(y),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
    }
    if sig is not None:
        s = np.maximum(1.0, sig)
        out["nll"] = float(np.mean(0.5 * ((err / s) ** 2) + np.log(s) + 0.5 * math.log(2.0 * math.pi)))
    return out


def _prob_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return {
        "n": len(y),
        "acc": float(np.mean((pc >= 0.5) == (y >= 0.5))),
        "brier": float(np.mean((pc - y) ** 2)),
        "ll": float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))),
    }


def _date_cluster_ci(
    dates: list[str], y: np.ndarray, p_cand: np.ndarray, p_base: np.ndarray
) -> dict[str, Any]:
    day_map: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        day_map[d].append(i)
    groups = [np.array(idxs, int) for idxs in day_map.values()]
    pc, pb = np.clip(p_cand, 1e-6, 1 - 1e-6), np.clip(p_base, 1e-6, 1 - 1e-6)
    acc_d = ((pc >= 0.5) == (y >= 0.5)).astype(float) - ((pb >= 0.5) == (y >= 0.5)).astype(float)
    ll_d = -(y * np.log(pc) + (1 - y) * np.log(1 - pc)) + (y * np.log(pb) + (1 - y) * np.log(1 - pb))
    rng = np.random.default_rng(20261213)
    m = len(groups)
    a_boot, l_boot = np.empty(1500), np.empty(1500)
    for b in range(1500):
        idx = np.concatenate([groups[c] for c in rng.integers(0, m, size=m)])
        a_boot[b] = np.mean(acc_d[idx])
        l_boot[b] = np.mean(ll_d[idx])
    return {
        "acc_diff": float(np.mean(acc_d)),
        "acc_ci95": [float(np.percentile(a_boot, 2.5)), float(np.percentile(a_boot, 97.5))],
        "ll_diff": float(np.mean(ll_d)),
        "ll_ci95": [float(np.percentile(l_boot, 2.5)), float(np.percentile(l_boot, 97.5))],
    }


def _eval_pm_binary(
    rows: list[dict[str, Any]],
    p_long: np.ndarray,
    *,
    ask_long_fn: Any,
    ask_short_fn: Any,
    y_long_fn: Any,
) -> dict[str, Any]:
    buckets: dict[str, list[tuple[float, float]]] = {
        "maj_all": [],
        "raw_ge_0": [],
        "raw_ge_2": [],
        "raw_ge_35": [],
    }
    for i, r in enumerate(rows):
        yl = y_long_fn(r)
        if yl is None:
            continue
        pl = float(p_long[i])
        pick_long = pl >= 0.5
        ps = pl if pick_long else (1.0 - pl)
        ask = float(ask_long_fn(r) if pick_long else ask_short_fn(r))
        win = (yl > 0.5) if pick_long else (yl < 0.5)
        edge = ps - ask
        it = (1.0 if win else 0.0, _net_pnl(win, ask))
        buckets["maj_all"].append(it)
        if edge >= 0.0:
            buckets["raw_ge_0"].append(it)
        if edge >= 0.02:
            buckets["raw_ge_2"].append(it)
        if edge >= 0.035:
            buckets["raw_ge_35"].append(it)
    out = {}
    for k, sub in buckets.items():
        if not sub:
            out[k] = {"bets": 0, "w": 0, "l": 0, "wp": 0.0, "net": 0.0, "roi": 0.0}
        else:
            w = int(sum(x[0] for x in sub))
            net = float(sum(x[1] for x in sub))
            out[k] = {
                "bets": len(sub),
                "w": w,
                "l": len(sub) - w,
                "wp": w / len(sub),
                "net": net,
                "roi": net / len(sub),
            }
    return out


# ==============================================================================
# PART 1: NBA SPREAD V14 PURE (ZERO ESPN, ZERO PM, ZERO LINE L IN MODEL)
# ==============================================================================
def run_spread_v14(all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    tr = [r for r in all_rows if r["date"] < VAL_START]
    va = [r for r in all_rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26 = [r for r in all_rows if HOLDOUT_START <= r["date"] < S27_START]
    s27 = [r for r in all_rows if r["date"] >= S27_START and r.get("spread_mkt") is not None]

    y_tr = np.array([float(r["margin"]) for r in tr], float)
    y_va = np.array([float(r["margin"]) for r in va], float)
    y_h26 = np.array([float(r["margin"]) for r in h26], float)
    y_s27 = np.array([float(r["margin"]) for r in s27], float)

    X6_tr, X6_va, X6_h26, X6_s27 = (_mat_dict(rs, "pure", PURE_CORE_6) for rs in (tr, va, h26, s27))
    XF_tr, XF_va, XF_h26, XF_s27 = (_mat_dict(rs, "pure", SPREAD_FULL_FEATS) for rs in (tr, va, h26, s27))
    FEATS_WITH_LU = SPREAD_FULL_FEATS + SPREAD_LINEUP_DIFFS
    XFL_tr, XFL_va, XFL_h26, XFL_s27 = (_mat_dict(rs, "pure", FEATS_WITH_LU) for rs in (tr, va, h26, s27))
    XLU_tr, XLU_va, XLU_h26, XLU_s27 = (
        _mat_dict(rs, "pure", SPREAD_LINEUP_DIFFS) for rs in (tr, va, h26, s27)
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

    # OOF for trees & sigma
    oof_r6, oof_rF, oof_hg, oof_xg, oof_hgL, oof_xgL = (np.zeros(len(tr)) for _ in range(6))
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
        for xf_tr, x_ti, x_vi, out_hg, out_xg in [
            (XF_tr, XF_tr[ti], XF_tr[vi], oof_hg, oof_xg),
            (XFL_tr, XFL_tr[ti], XFL_tr[vi], oof_hgL, oof_xgL),
        ]:
            _ = xf_tr
            hg = HistGradientBoostingRegressor(
                max_depth=2,
                learning_rate=0.02,
                max_iter=80,
                min_samples_leaf=140,
                l2_regularization=80.0,
                random_state=20261212,
            ).fit(x_ti, y_tr[ti] - bti)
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
            ).fit(x_ti, y_tr[ti] - bti)
            out_hg[vi] = bvi + hg.predict(x_vi)
            out_xg[vi] = bvi + xg.predict(x_vi)

    b_tr = r6.predict(sc6.transform(X6_tr))
    hg_base = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=80,
        min_samples_leaf=140,
        l2_regularization=80.0,
        random_state=20261212,
    ).fit(XF_tr, y_tr - b_tr)
    xg_base = XGBRegressor(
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

    # Compact orthogonal Ridge residual purely on NEW Lineup Archetype features (fit strictly in Injury Era >= 2021-10-19!)
    oof_blend_base = 0.40 * oof_r6 + 0.30 * oof_rF + 0.30 * 0.5 * (oof_hg + oof_xg)
    oof_mix50_base = 0.50 * oof_r6 + 0.50 * oof_blend_base
    inj_idx = [i for i, r in enumerate(tr) if oof_mask[i] and r["date"] >= "2021-10-19"]
    scLU = StandardScaler().fit(XLU_tr[inj_idx])
    res_lu = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0)).fit(
        scLU.transform(XLU_tr[inj_idx]), y_tr[inj_idx] - oof_mix50_base[inj_idx]
    )

    def _pred_margins(
        rs: list[dict[str, Any]], X6: np.ndarray, XF: np.ndarray, XFL: np.ndarray, XLU: np.ndarray
    ) -> dict[str, np.ndarray]:
        pr6 = r6.predict(sc6.transform(X6))
        prF = rF.predict(scF.transform(XF))
        prFL = rFL.predict(scFL.transform(XFL))
        pblend_old = (
            0.40 * pr6 + 0.30 * prF + 0.30 * 0.5 * ((pr6 + hg_base.predict(XF)) + (pr6 + xg_base.predict(XF)))
        )
        pmix50 = 0.50 * pr6 + 0.50 * pblend_old
        pblend_lu = (
            0.40 * pr6 + 0.30 * prFL + 0.30 * 0.5 * ((pr6 + hg_lu.predict(XFL)) + (pr6 + xg_lu.predict(XFL)))
        )
        pmix50_lu = 0.50 * pr6 + 0.50 * pblend_lu
        pmix50_reslu = pmix50 + res_lu.predict(scLU.transform(XLU))
        return {
            "v10_avail": np.array([float(r["v10_avail_m"]) for r in rs], float),
            "P_ridge_6": pr6,
            "P_blend_old": pblend_old,
            "P_pure_mix50": pmix50,
            "P_blend_lineup": pblend_lu,
            "P_pure_mix50_lineup": pmix50_lu,
            "P_mix50_plus_resLU": pmix50_reslu,
        }

    m_va = _pred_margins(va, X6_va, XF_va, XFL_va, XLU_va)
    m_h26 = _pred_margins(h26, X6_h26, XF_h26, XFL_h26, XLU_h26)
    m_s27 = _pred_margins(s27, X6_s27, XF_s27, XFL_s27, XLU_s27)

    # Pure Sigma models (base v13 vs v14 with star_conc_sum & inj_lost_pts_sum)
    def _sf_old(rs: list[dict[str, Any]], m: np.ndarray) -> np.ndarray:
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

    tr_oof_rows = [r for i, r in enumerate(tr) if oof_mask[i]]
    base_sd = float(np.std(y_tr[oof_mask] - oof_r6[oof_mask], ddof=1))

    sc_so = StandardScaler().fit(_sf_old(tr_oof_rows, oof_r6[oof_mask]))
    mod_so = RidgeCV(alphas=(50.0, 200.0, 800.0, 2000.0)).fit(
        sc_so.transform(_sf_old(tr_oof_rows, oof_r6[oof_mask])),
        np.log(np.maximum(1.0, np.abs(y_tr[oof_mask] - oof_r6[oof_mask]))),
    )
    k_so = base_sd / float(
        np.mean(np.exp(mod_so.predict(sc_so.transform(_sf_old(tr_oof_rows, oof_r6[oof_mask])))))
    )

    sc_sl = StandardScaler().fit(_sf_lu(tr_oof_rows, oof_mix50_base[oof_mask]))
    mod_sl = RidgeCV(alphas=(100.0, 400.0, 1200.0, 4000.0)).fit(
        sc_sl.transform(_sf_lu(tr_oof_rows, oof_mix50_base[oof_mask])),
        np.log(np.maximum(1.0, np.abs(y_tr[oof_mask] - oof_mix50_base[oof_mask]))),
    )
    mix_sd = float(np.std(y_tr[oof_mask] - oof_mix50_base[oof_mask], ddof=1))
    k_sl = mix_sd / float(
        np.mean(np.exp(mod_sl.predict(sc_sl.transform(_sf_lu(tr_oof_rows, oof_mix50_base[oof_mask])))))
    )

    def _sig_old(rs: list[dict[str, Any]], m: np.ndarray) -> np.ndarray:
        z = np.clip(mod_so.predict(sc_so.transform(_sf_old(rs, m))), -3.0, 3.0)
        return np.clip(k_so * np.exp(z), 11.5, 17.5)

    def _sig_lu(rs: list[dict[str, Any]], m: np.ndarray, mult: float = 1.0) -> np.ndarray:
        z = np.clip(mod_sl.predict(sc_sl.transform(_sf_lu(rs, m))), -3.0, 3.0)
        return np.clip(mult * k_sl * np.exp(z), 11.5, 18.0)

    # Margin accuracy summary across ALL 3 OOS splits
    margin_tbl = {
        k: {
            "Val": _reg_metrics(y_va, m_va[k], _sig_old(va, m_va[k])),
            "Holdout26": _reg_metrics(y_h26, m_h26[k], _sig_old(h26, m_h26[k])),
            "S27": _reg_metrics(y_s27, m_s27[k], _sig_old(s27, m_s27[k])),
        }
        for k in m_va
    }

    # Tune pure (shrink_g, sig_mult, df) ONLY on Val non-push Vegas Closing Spreads (ZERO H26/S27 peek!)
    oc_2526 = _load_open_close_2025_26()
    va_sp_idx = [
        i
        for i, r in enumerate(va)
        if str(r["event_id"]) in oc_2526
        and oc_2526[str(r["event_id"])].get("close_home_spread") is not None
        and abs(y_va[i] - (-float(oc_2526[str(r["event_id"])]["close_home_spread"]))) > 1e-6
    ]
    h26_sp_idx = [
        i
        for i, r in enumerate(h26)
        if str(r["event_id"]) in oc_2526
        and oc_2526[str(r["event_id"])].get("close_home_spread") is not None
        and abs(y_h26[i] - (-float(oc_2526[str(r["event_id"])]["close_home_spread"]))) > 1e-6
    ]
    va_sp_L = np.array(
        [-float(oc_2526[str(va[i]["event_id"])]["close_home_spread"]) for i in va_sp_idx], float
    )
    va_sp_y = np.array([1.0 if y_va[i] > va_sp_L[k] else 0.0 for k, i in enumerate(va_sp_idx)], float)
    h26_sp_L = np.array(
        [-float(oc_2526[str(h26[i]["event_id"])]["close_home_spread"]) for i in h26_sp_idx], float
    )
    h26_sp_y = np.array([1.0 if y_h26[i] > h26_sp_L[k] else 0.0 for k, i in enumerate(h26_sp_idx)], float)

    best_cand_key = min(
        ("P_pure_mix50", "P_pure_mix50_lineup", "P_mix50_plus_resLU"),
        key=lambda k: margin_tbl[k]["Val"]["rmse"],
    )
    mu_va_cand = m_va[best_cand_key][va_sp_idx]
    sig_va_cand = _sig_lu([va[i] for i in va_sp_idx], mu_va_cand, 1.0)
    best_cal = (1.0, 1.0, None, 999.0)
    for g in (0.90, 0.95, 1.00):
        for mult in (0.98, 1.00, 1.04, 1.08, 1.12):
            for df in (None, 25.0, 15.0):
                p = _cdf_vec((g * mu_va_cand - va_sp_L) / (sig_va_cand * mult), df)
                ll_m = _prob_metrics(va_sp_y, p)["ll"]
                if ll_m < best_cal[3]:
                    best_cal = (g, mult, df, ll_m)
    val_g, val_mult, val_df, _ = best_cal

    vegas_ats_tbl = {}
    for k in m_va:
        sig_v = (
            _sig_lu([va[i] for i in va_sp_idx], m_va[k][va_sp_idx], 1.0)
            if "lineup" in k or "resLU" in k
            else _sig_old([va[i] for i in va_sp_idx], m_va[k][va_sp_idx])
        )
        sig_h = (
            _sig_lu([h26[i] for i in h26_sp_idx], m_h26[k][h26_sp_idx], 1.0)
            if "lineup" in k or "resLU" in k
            else _sig_old([h26[i] for i in h26_sp_idx], m_h26[k][h26_sp_idx])
        )
        vegas_ats_tbl[k] = {
            "Val": _prob_metrics(va_sp_y, _cdf_vec((m_va[k][va_sp_idx] - va_sp_L) / sig_v)),
            "Holdout26": _prob_metrics(h26_sp_y, _cdf_vec((m_h26[k][h26_sp_idx] - h26_sp_L) / sig_h)),
        }
    vegas_ats_tbl["nba-spread-v14-pure (Val-opt)"] = {
        "Val": _prob_metrics(
            va_sp_y,
            _cdf_vec(
                (val_g * mu_va_cand - va_sp_L) / _sig_lu([va[i] for i in va_sp_idx], mu_va_cand, val_mult),
                val_df,
            ),
        ),
        "Holdout26": _prob_metrics(
            h26_sp_y,
            _cdf_vec(
                (val_g * m_h26[best_cand_key][h26_sp_idx] - h26_sp_L)
                / _sig_lu([h26[i] for i in h26_sp_idx], m_h26[best_cand_key][h26_sp_idx], val_mult),
                val_df,
            ),
        ),
    }
    sp_xg_imps = sorted(zip(FEATS_WITH_LU, xg_lu.feature_importances_, strict=True), key=lambda kv: -kv[1])

    # S27 Evaluation (n=308) comparing baselines vs pure-only + new lineup candidate
    from model_prediction.models.nba_spread_v13 import load_spread_v13_artifacts, score_spread_v13_home

    _, eng_v13 = load_spread_v13_artifacts(REPO)
    s27_L = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in s27], float)
    s27_y = np.array([1.0 if y_s27[i] > s27_L[i] else 0.0 for i in range(len(s27))], float)
    s27_anch = np.array([float(r["spread_mkt"]["anchor_margin"]) for r in s27], float)
    v13_s27 = np.array(
        [
            score_spread_v13_home(eng_v13, r["pure"], float(s27_L[i]), is_playoff=bool(r.get("is_playoff")))[
                "p_home"
            ]
            for i, r in enumerate(s27)
        ],
        float,
    )

    s27_cands = {
        "nba-anchor-v12-spread (Anchor)": _cdf_vec((s27_anch - s27_L) / 13.792),
        "nba-spread-v13 (Champ, uses L)": v13_s27,
        "v10_avail (Pure)": _cdf_vec((m_s27["v10_avail"] - s27_L) / 13.542),
        "P_ridge_6_dyn (Pure, no L)": _cdf_vec(
            (m_s27["P_ridge_6"] - s27_L) / _sig_old(s27, m_s27["P_ridge_6"])
        ),
        "P_blend_old_dyn (Pure, no L)": _cdf_vec(
            (m_s27["P_blend_old"] - s27_L) / _sig_old(s27, m_s27["P_blend_old"])
        ),
        "P_pure_mix50_dyn (Pure, no L)": _cdf_vec(
            (m_s27["P_pure_mix50"] - s27_L) / _sig_old(s27, m_s27["P_pure_mix50"])
        ),
        "P_pure_mix50_lineup (Pure+LU, no L)": _cdf_vec(
            (m_s27["P_pure_mix50_lineup"] - s27_L) / _sig_lu(s27, m_s27["P_pure_mix50_lineup"], 1.0)
        ),
        "P_pure_mix50_resLU (Pure+ResLU, no L)": _cdf_vec(
            (m_s27["P_mix50_plus_resLU"] - s27_L) / _sig_lu(s27, m_s27["P_mix50_plus_resLU"], 1.0)
        ),
        "nba-spread-v14-pure (Val-opt Pure)": _cdf_vec(
            (val_g * m_s27[best_cand_key] - s27_L) / _sig_lu(s27, m_s27[best_cand_key], val_mult), val_df
        ),
    }

    wins_spec = [
        ("Full S27 (308)", lambda r: True),
        ("30d (11/13..12/12)", lambda r: r["date"] >= L30_START),
        ("15d (11/28..12/12)", lambda r: r["date"] >= L15_START),
        ("Fresh 7d (12/06..12/12)", lambda r: r["date"] >= FRESH_START),
    ]
    s27_tbl = {}
    for nm, ph in s27_cands.items():
        s27_tbl[nm] = {}
        for wn, pred in wins_spec:
            idx = [i for i, r in enumerate(s27) if pred(r)]
            sub_r = [s27[i] for i in idx]
            sub_p = ph[idx]
            sub_y = s27_y[idx]
            s27_tbl[nm][wn] = {
                "prob": _prob_metrics(sub_y, sub_p),
                "pm": _eval_pm_binary(
                    sub_r,
                    sub_p,
                    ask_long_fn=lambda r: r["spread_mkt"]["ask_home"],
                    ask_short_fn=lambda r: r["spread_mkt"]["ask_away"],
                    y_long_fn=lambda r: (
                        1.0
                        if abs(float(r["margin"]) - float(r["spread_mkt"]["threshold_home_margin"])) > 1e-9
                        and float(r["margin"]) > float(r["spread_mkt"]["threshold_home_margin"])
                        else (
                            0.0
                            if abs(float(r["margin"]) - float(r["spread_mkt"]["threshold_home_margin"]))
                            > 1e-9
                            else None
                        )
                    ),
                ),
            }

    s27_dates = [r["date"] for r in s27]
    ci_vs_v12 = _date_cluster_ci(
        s27_dates,
        s27_y,
        s27_cands["nba-spread-v14-pure (Val-opt Pure)"],
        s27_cands["nba-anchor-v12-spread (Anchor)"],
    )
    ci_vs_v13 = _date_cluster_ci(
        s27_dates,
        s27_y,
        s27_cands["nba-spread-v14-pure (Val-opt Pure)"],
        s27_cands["nba-spread-v13 (Champ, uses L)"],
    )
    return {
        "best_margin_model": best_cand_key,
        "val_calibration": {"g": val_g, "sig_mult": val_mult, "df": val_df},
        "va_sp_n": len(va_sp_idx),
        "h26_sp_n": len(h26_sp_idx),
        "margin_table": margin_tbl,
        "vegas_ats_table": vegas_ats_tbl,
        "s27_table": s27_tbl,
        "ci_vs_v12": ci_vs_v12,
        "ci_vs_v13": ci_vs_v13,
        "top_xgb_lu_feats": [[k, float(v)] for k, v in sp_xg_imps if k in SPREAD_LINEUP_DIFFS],
        "top_xgb_all": [[k, float(v)] for k, v in sp_xg_imps[:12]],
    }


# ==============================================================================
# PART 2: NBA TOTAL V15 PURE (ZERO ESPN, ZERO PM ANCHOR, ZERO LINE L IN MODEL)
# ==============================================================================
def run_total_v15(all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in all_rows if r.get("tot_pure") is not None]
    tr = [r for r in rows if r["date"] < VAL_START]
    va = [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26 = [r for r in rows if HOLDOUT_START <= r["date"] < S27_START]
    s27_all = [r for r in rows if r["date"] >= S27_START]
    s27_pm = [r for r in s27_all if r.get("pm_tot_mkt") is not None]

    y_tr = np.array([float(r["actual_total"]) for r in tr], float)
    y_va = np.array([float(r["actual_total"]) for r in va], float)
    y_h26 = np.array([float(r["actual_total"]) for r in h26], float)
    y_s27_all = np.array([float(r["actual_total"]) for r in s27_all], float)
    y_s27_pm = np.array([float(r["actual_total"]) for r in s27_pm], float)

    b_tr = np.array([float(r["tot_pure"]["base_4layer"]) for r in tr], float)
    b_va = np.array([float(r["tot_pure"]["base_4layer"]) for r in va], float)
    b_h26 = np.array([float(r["tot_pure"]["base_4layer"]) for r in h26], float)
    b_s27_a = np.array([float(r["tot_pure"]["base_4layer"]) for r in s27_all], float)
    b_s27_p = np.array([float(r["tot_pure"]["base_4layer"]) for r in s27_pm], float)

    FEATS_WITH_LU = TOTAL_ORTHO_BASE + TOTAL_LINEUP_SUMS
    XO_tr, XO_va, XO_h26, XO_s27a, XO_s27p = (
        _mat_dict(rs, "tot_pure", TOTAL_ORTHO_BASE) for rs in (tr, va, h26, s27_all, s27_pm)
    )
    XOL_tr, XOL_va, XOL_h26, XOL_s27a, XOL_s27p = (
        _mat_dict(rs, "tot_pure", FEATS_WITH_LU) for rs in (tr, va, h26, s27_all, s27_pm)
    )
    XLU_tr, XLU_va, XLU_h26, XLU_s27a, XLU_s27p = (
        _mat_dict(rs, "tot_pure", TOTAL_LINEUP_SUMS) for rs in (tr, va, h26, s27_all, s27_pm)
    )

    tscv = TimeSeriesSplit(n_splits=5)
    sc_o = StandardScaler().fit(XO_tr)
    ridge_o = RidgeCV(alphas=(50.0, 200.0, 800.0, 2500.0, 8000.0), cv=tscv).fit(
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
    ridge_ol = RidgeCV(alphas=(50.0, 200.0, 800.0, 2500.0, 8000.0), cv=tscv).fit(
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

    # Train OOF for sigma & linear LU residual
    oof_blend_o, oof_blend_ol = np.zeros(len(tr)), np.zeros(len(tr))
    oof_mask = np.zeros(len(tr), dtype=bool)
    for ti, vi in tscv.split(XO_tr):
        oof_mask[vi] = True
        s0 = StandardScaler().fit(XO_tr[ti])
        ro = (
            RidgeCV(alphas=(200.0, 800.0, 2500.0))
            .fit(s0.transform(XO_tr[ti]), y_tr[ti] - b_tr[ti])
            .predict(s0.transform(XO_tr[vi]))
        )
        ho = (
            HistGradientBoostingRegressor(
                max_depth=3,
                learning_rate=0.03,
                max_iter=110,
                min_samples_leaf=75,
                l2_regularization=40.0,
                random_state=42,
            )
            .fit(XO_tr[ti], y_tr[ti] - b_tr[ti])
            .predict(XO_tr[vi])
        )
        xo = (
            XGBRegressor(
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
        )
        oof_blend_o[vi] = b_tr[vi] + 0.45 * ho + 0.45 * xo + 0.10 * ro

        s1 = StandardScaler().fit(XOL_tr[ti])
        rl = (
            RidgeCV(alphas=(200.0, 800.0, 2500.0))
            .fit(s1.transform(XOL_tr[ti]), y_tr[ti] - b_tr[ti])
            .predict(s1.transform(XOL_tr[vi]))
        )
        hl = (
            HistGradientBoostingRegressor(
                max_depth=3,
                learning_rate=0.03,
                max_iter=110,
                min_samples_leaf=75,
                l2_regularization=40.0,
                random_state=42,
            )
            .fit(XOL_tr[ti], y_tr[ti] - b_tr[ti])
            .predict(XOL_tr[vi])
        )
        xl = (
            XGBRegressor(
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
        )
        oof_blend_ol[vi] = b_tr[vi] + 0.45 * hl + 0.45 * xl + 0.10 * rl

    sc_tlu = StandardScaler().fit(XLU_tr[oof_mask])
    res_tlu = RidgeCV(alphas=(400.0, 1500.0, 5000.0, 15000.0)).fit(
        sc_tlu.transform(XLU_tr[oof_mask]), y_tr[oof_mask] - oof_blend_o[oof_mask]
    )

    def _pred_totals(
        rs: list[dict[str, Any]], b: np.ndarray, xo: np.ndarray, xol: np.ndarray, xlu: np.ndarray
    ) -> dict[str, np.ndarray]:
        v14_b = (
            b + 0.45 * hg_o.predict(xo) + 0.45 * xg_o.predict(xo) + 0.10 * ridge_o.predict(sc_o.transform(xo))
        )
        v15_b = (
            b
            + 0.45 * hg_ol.predict(xol)
            + 0.45 * xg_ol.predict(xol)
            + 0.10 * ridge_ol.predict(sc_ol.transform(xol))
        )
        v14_plus_reslu = v14_b + res_tlu.predict(sc_tlu.transform(xlu))
        return {
            "v9_1": np.array([float(r["tot_pure"]["v9_1"]) for r in rs], float),
            "v10_avail": np.array([float(r["tot_pure"]["v10_avail"]) for r in rs], float),
            "base_4layer": b,
            "v14_pure_blend": v14_b,
            "v15_pure_treesLU": v15_b,
            "v15_pure_resLU": v14_plus_reslu,
        }

    t_va = _pred_totals(va, b_va, XO_va, XOL_va, XLU_va)
    t_h26 = _pred_totals(h26, b_h26, XO_h26, XOL_h26, XLU_h26)
    t_s27a = _pred_totals(s27_all, b_s27_a, XO_s27a, XOL_s27a, XLU_s27a)
    t_s27p = _pred_totals(s27_pm, b_s27_p, XO_s27p, XOL_s27p, XLU_s27p)

    # Dynamic Total Volatility model: old 5 vs new 8 (with foul/reb chaos/star conc)
    def _sig_tot_v14(rs: list[dict[str, Any]]) -> np.ndarray:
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

    def _sig_tot_v15(rs: list[dict[str, Any]]) -> np.ndarray:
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
    oof_sd = float(np.std(y_tr[oof_mask] - oof_blend_o[oof_mask], ddof=1))
    sc_st14 = StandardScaler().fit(_sig_tot_v14(tr_oof))
    m_st14 = RidgeCV(alphas=(50.0, 200.0, 800.0, 2500.0)).fit(
        sc_st14.transform(_sig_tot_v14(tr_oof)),
        np.log(np.maximum(1.0, np.abs(y_tr[oof_mask] - oof_blend_o[oof_mask]))),
    )
    k_st14 = oof_sd / float(np.mean(np.exp(m_st14.predict(sc_st14.transform(_sig_tot_v14(tr_oof))))))

    sc_st15 = StandardScaler().fit(_sig_tot_v15(tr_oof))
    m_st15 = RidgeCV(alphas=(50.0, 200.0, 800.0, 2500.0)).fit(
        sc_st15.transform(_sig_tot_v15(tr_oof)),
        np.log(np.maximum(1.0, np.abs(y_tr[oof_mask] - oof_blend_ol[oof_mask]))),
    )
    oof_sd15 = float(np.std(y_tr[oof_mask] - oof_blend_ol[oof_mask], ddof=1))
    k_st15 = oof_sd15 / float(np.mean(np.exp(m_st15.predict(sc_st15.transform(_sig_tot_v15(tr_oof))))))

    def _sig14_t(rs: list[dict[str, Any]]) -> np.ndarray:
        z = np.clip(m_st14.predict(sc_st14.transform(_sig_tot_v14(rs))), -3.0, 3.0)
        return np.clip(k_st14 * np.exp(z), 13.0, 25.0)

    def _sig15_t(rs: list[dict[str, Any]], mult: float = 1.0) -> np.ndarray:
        z = np.clip(m_st15.predict(sc_st15.transform(_sig_tot_v15(rs))), -3.0, 3.0)
        return np.clip(mult * k_st15 * np.exp(z), 13.0, 26.0)

    # Reg accuracy table across Val, Holdout26, Full S27
    reg_tbl = {}
    for k in t_va:
        reg_tbl[k] = {
            "Val": _reg_metrics(y_va, t_va[k], _sig14_t(va)),
            "Holdout26": _reg_metrics(y_h26, t_h26[k], _sig14_t(h26)),
            "S27_All": _reg_metrics(y_s27_all, t_s27a[k], _sig14_t(s27_all)),
        }

    # Vegas close benchmark & Val O/U LogLoss check (NO peeking at H26 or S27!)
    oc_2526 = _load_open_close_2025_26()

    def _close_tot(r: dict[str, Any]) -> float | None:
        if r.get("tot_close_hist") is not None:
            return float(r["tot_close_hist"])
        rec = oc_2526.get(str(r["event_id"]))
        return float(rec["close_total"]) if rec and rec.get("close_total") is not None else None

    va_cl_idx = [
        i
        for i, r in enumerate(va)
        if _close_tot(r) is not None and abs(y_va[i] - float(_close_tot(r))) > 1e-6
    ]
    h26_cl_idx = [
        i
        for i, r in enumerate(h26)
        if _close_tot(r) is not None and abs(y_h26[i] - float(_close_tot(r))) > 1e-6
    ]
    va_cl_L = np.array([float(_close_tot(va[i])) for i in va_cl_idx], float)
    va_cl_y = np.array([1.0 if y_va[i] > va_cl_L[k] else 0.0 for k, i in enumerate(va_cl_idx)], float)
    h26_cl_L = np.array([float(_close_tot(h26[i])) for i in h26_cl_idx], float)
    h26_cl_y = np.array([1.0 if y_h26[i] > h26_cl_L[k] else 0.0 for k, i in enumerate(h26_cl_idx)], float)

    best_t_key = min(
        ("v14_pure_blend", "v15_pure_treesLU", "v15_pure_resLU"), key=lambda k: reg_tbl[k]["Val"]["rmse"]
    )
    # Calibrate pure sig multiplier + tail ONLY on Val Gaussian/Student-t O/U LogLoss
    sig_va15 = _sig15_t([va[i] for i in va_cl_idx], 1.0)
    mu_va_t = t_va[best_t_key][va_cl_idx]
    best_t_cal = (1.0, None, 999.0)
    for mult in (0.95, 1.00, 1.05, 1.10, 1.15):
        for df in (None, 25.0, 15.0):
            p = _cdf_vec((mu_va_t - va_cl_L) / (sig_va15 * mult), df)
            ll = _prob_metrics(va_cl_y, p)["ll"]
            if ll < best_t_cal[2]:
                best_t_cal = (mult, df, ll)
    val_mult_t, val_df_t, _ = best_t_cal

    ou_vegas = {}
    for k in t_va:
        sig_v = (
            _sig15_t([va[i] for i in va_cl_idx], 1.0) if "v15" in k else _sig14_t([va[i] for i in va_cl_idx])
        )
        sig_h = (
            _sig15_t([h26[i] for i in h26_cl_idx], 1.0)
            if "v15" in k
            else _sig14_t([h26[i] for i in h26_cl_idx])
        )
        ou_vegas[k] = {
            "Val": _prob_metrics(va_cl_y, _cdf_vec((t_va[k][va_cl_idx] - va_cl_L) / sig_v)),
            "Holdout26": _prob_metrics(h26_cl_y, _cdf_vec((t_h26[k][h26_cl_idx] - h26_cl_L) / sig_h)),
        }
    ou_vegas["nba-total-v15-pure (Val-opt)"] = {
        "Val": _prob_metrics(
            va_cl_y,
            _cdf_vec(
                (t_va[best_t_key][va_cl_idx] - va_cl_L) / _sig15_t([va[i] for i in va_cl_idx], val_mult_t),
                val_df_t,
            ),
        ),
        "Holdout26": _prob_metrics(
            h26_cl_y,
            _cdf_vec(
                (t_h26[best_t_key][h26_cl_idx] - h26_cl_L)
                / _sig15_t([h26[i] for i in h26_cl_idx], val_mult_t),
                val_df_t,
            ),
        ),
    }

    # S27 PM Total Execution vs Anchor (`nba-total-v14` ESPN/PM anchor baseline)
    s27_L = np.array([float(r["pm_tot_mkt"]["line"]) for r in s27_pm], float)
    s27_y = np.array([1.0 if y_s27_pm[i] > s27_L[i] else 0.0 for i in range(len(s27_pm))], float)
    # Reconstruct ESPN/PM anchor total (`p_over_fair` or anchor_total if available, else line)
    anch_tot = np.array(
        [float((r.get("espn_tot_27") or {}).get("anchor_total") or s27_L[i]) for i, r in enumerate(s27_pm)],
        float,
    )
    # Exact P_anchor_over at nba-total-v14 anchor sigma=18.27 (and ESPN-covered subset noted)
    p_anch_over = _cdf_vec((anch_tot - s27_L) / 18.27)

    s27_cands = {
        "nba-total-v14 (Anchor 18.27)": p_anch_over,
        "v9_1 (Pure old)": _cdf_vec((t_s27p["v9_1"] - s27_L) / 17.615),
        "v10_avail (Pure old)": _cdf_vec((t_s27p["v10_avail"] - s27_L) / 17.615),
        "base_4layer (Pure, 17.615)": _cdf_vec((t_s27p["base_4layer"] - s27_L) / 17.615),
        "v14_pure_blend (Pure, sig14)": _cdf_vec((t_s27p["v14_pure_blend"] - s27_L) / _sig14_t(s27_pm)),
        "v15_pure_treesLU (Pure+LU, sig15)": _cdf_vec(
            (t_s27p["v15_pure_treesLU"] - s27_L) / _sig15_t(s27_pm, 1.0)
        ),
        "v15_pure_resLU (Pure+ResLU, sig15)": _cdf_vec(
            (t_s27p["v15_pure_resLU"] - s27_L) / _sig15_t(s27_pm, 1.0)
        ),
        "nba-total-v15-pure (Val-opt Pure)": _cdf_vec(
            (t_s27p[best_t_key] - s27_L) / _sig15_t(s27_pm, val_mult_t), val_df_t
        ),
    }

    wins_spec = [
        (f"Full S27 ({len(s27_pm)})", lambda r: True),
        ("30d (11/13..12/12)", lambda r: r["date"] >= L30_START),
        ("15d (11/28..12/12)", lambda r: r["date"] >= L15_START),
        ("Fresh 7d (12/06..12/12)", lambda r: r["date"] >= FRESH_START),
    ]
    s27_tbl = {}
    for nm, ph in s27_cands.items():
        s27_tbl[nm] = {}
        for wn, pred in wins_spec:
            idx = [i for i, r in enumerate(s27_pm) if pred(r)]
            sub_r = [s27_pm[i] for i in idx]
            sub_p = ph[idx]
            sub_y = s27_y[idx]
            s27_tbl[nm][wn] = {
                "prob": _prob_metrics(sub_y, sub_p),
                "pm": _eval_pm_binary(
                    sub_r,
                    sub_p,
                    ask_long_fn=lambda r: r["pm_tot_mkt"]["ask_over"],
                    ask_short_fn=lambda r: r["pm_tot_mkt"]["ask_under"],
                    y_long_fn=lambda r: (
                        1.0
                        if abs(float(r["actual_total"]) - float(r["pm_tot_mkt"]["line"])) > 1e-9
                        and float(r["actual_total"]) > float(r["pm_tot_mkt"]["line"])
                        else (
                            0.0
                            if abs(float(r["actual_total"]) - float(r["pm_tot_mkt"]["line"])) > 1e-9
                            else None
                        )
                    ),
                ),
            }

    tot_xg_imps = sorted(zip(FEATS_WITH_LU, xg_ol.feature_importances_, strict=True), key=lambda kv: -kv[1])

    return {
        "best_total_model": best_t_key,
        "val_calibration": {"sig_mult": val_mult_t, "df": val_df_t},
        "counts": {
            "tr": len(tr),
            "va": len(va),
            "h26": len(h26),
            "s27_all": len(s27_all),
            "s27_pm": len(s27_pm),
            "va_cl": len(va_cl_idx),
            "h26_cl": len(h26_cl_idx),
        },
        "reg_table": reg_tbl,
        "ou_vegas_table": ou_vegas,
        "s27_table": s27_tbl,
        "top_xgb_lu_feats": [[k, float(v)] for k, v in tot_xg_imps if k in TOTAL_LINEUP_SUMS],
        "top_xgb_all": [[k, float(v)] for k, v in tot_xg_imps[:12]],
    }


def run_ml_lineup_check(all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Quick walk-forward check: does adding our 7 new Lineup Archetype diffs help Pure ML?"""
    tr = [r for r in all_rows if "2021-10-19" <= r["date"] < VAL_START]
    va = [r for r in all_rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26 = [r for r in all_rows if HOLDOUT_START <= r["date"] < S27_START]
    s27 = [
        r
        for r in all_rows
        if r["date"] >= S27_START and (r.get("market") or {}).get("live", {}).get("ha") is not None
    ]

    yt = np.array([int(r["y"]) for r in tr], int)
    yv = np.array([float(r["y"]) for r in va], float)
    yh = np.array([float(r["y"]) for r in h26], float)
    ys = np.array([float(r["y"]) for r in s27], float)

    def _fit_ml(cols: tuple[str, ...], C: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xt, Xv, Xh, Xs = (_mat_dict(rs, "pure", cols) for rs in (tr, va, h26, s27))
        sc = StandardScaler().fit(Xt)
        clf = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(Xt), yt)
        return (
            clf.predict_proba(sc.transform(Xv))[:, 1],
            clf.predict_proba(sc.transform(Xh))[:, 1],
            clf.predict_proba(sc.transform(Xs))[:, 1],
        )

    v_b, h_b, s_b = _fit_ml(PURE_CORE_6, 0.02)
    v_lu, h_lu, s_lu = _fit_ml(PURE_CORE_6 + SPREAD_LINEUP_DIFFS, 0.01)

    def _ml_exec(rs: list[dict[str, Any]], ps: np.ndarray) -> dict[str, Any]:
        return _eval_pm_binary(
            rs,
            ps,
            ask_long_fn=lambda r: r["market"]["live"]["ha"],
            ask_short_fn=lambda r: r["market"]["live"]["aa"],
            y_long_fn=lambda r: float(r["y"]),
        )

    return {
        "nba-ml-v13 (6f Pure)": {
            "Val": _prob_metrics(yv, v_b),
            "H26": _prob_metrics(yh, h_b),
            "S27": _prob_metrics(ys, s_b),
            "S27_PM": _ml_exec(s27, s_b),
        },
        "nba-ml-v13 + Lineup7 (C=0.01 Pure)": {
            "Val": _prob_metrics(yv, v_lu),
            "H26": _prob_metrics(yh, h_lu),
            "S27": _prob_metrics(ys, s_lu),
            "S27_PM": _ml_exec(s27, s_lu),
        },
    }


def _write_reports_and_artifacts(sp: dict[str, Any], tot: dict[str, Any], ml: dict[str, Any]) -> None:
    SPREAD_ART_OUT.parent.mkdir(parents=True, exist_ok=True)
    sp_doc: dict[str, Any] = {
        "schema_version": "1",
        "sport": "nba",
        "market_type": "spread",
        "model_version": "nba-spread-v14-pure",
        "status": "research_candidate",
        "method": "pure_basketball_margin_cdf_no_line_inputs",
        "training": {
            "train_end_exclusive": VAL_START,
            "val_start": VAL_START,
            "holdout_start": HOLDOUT_START,
            "s27_start": S27_START,
            "market_anchor_inputs_used": False,
            "spread_line_inputs_used": False,
        },
        "selected_margin_model": sp["best_margin_model"],
        "val_calibration": sp["val_calibration"],
        "lineup_archetype_features": list(SPREAD_LINEUP_DIFFS),
        "evaluation_summary": {
            "margin_accuracy": sp["margin_table"],
            "vegas_ats_val_holdout26": sp["vegas_ats_table"],
            "s27_pm_execution": sp["s27_table"],
            "ci_vs_v12_anchor": sp["ci_vs_v12"],
            "ci_vs_spread_v13": sp["ci_vs_v13"],
        },
    }
    sp_doc["artifact_hash"] = compute_artifact_hash(sp_doc)
    SPREAD_ART_OUT.write_text(json.dumps(sp_doc, indent=2) + "\n", encoding="utf-8")

    tot_doc: dict[str, Any] = {
        "schema_version": "1",
        "sport": "nba",
        "market_type": "total",
        "model_version": "nba-total-v15-pure",
        "status": "research_candidate",
        "method": "pure_basketball_total_cdf_zero_anchor",
        "training": {
            "train_start": "2021-10-19",
            "train_end_exclusive": VAL_START,
            "val_start": VAL_START,
            "holdout_start": HOLDOUT_START,
            "s27_start": S27_START,
            "espn_anchor_used": False,
            "pm_anchor_or_drift_used": False,
            "total_line_inputs_used": False,
        },
        "selected_total_model": tot["best_total_model"],
        "val_calibration": tot["val_calibration"],
        "lineup_archetype_features": list(TOTAL_LINEUP_SUMS),
        "evaluation_summary": {
            "counts": tot["counts"],
            "total_accuracy": tot["reg_table"],
            "ou_vegas_val_holdout26": tot["ou_vegas_table"],
            "s27_pm_execution": tot["s27_table"],
        },
    }
    tot_doc["artifact_hash"] = compute_artifact_hash(tot_doc)
    TOTAL_ART_OUT.write_text(json.dumps(tot_doc, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Pure Basketball NBA Spread (`nba-spread-v14-pure`) & Total (`nba-total-v15-pure`) Study",
        "",
        "Zero ESPN consensus anchors, zero Polymarket price/mid anchors, zero PM drift, and zero contract line `L` features inside any candidate model.",
        "Fit strictly `< 2025-11-03` (`Train`), calibrated solely on `Val` (`2025-11-03..2026-02-22`), evaluated OOS on `Holdout26` (`2026-02-23..2026-06-30`) and `S27` (`2026-10-20..2026-12-12`). Percentages and cents ONLY.",
        "",
        "## 1. New PIT Lineup Archetype Features Impact (`availability`-weighted vs old)",
        "",
        "Added 16 strictly-PIT per-48 player box features weighted by `avail` vs `exavail`: rim-protection (`blk + 0.3*dreb`) loss vs opponent FTA rate, 3PT floor spacing, offensive-vs-defensive rebound battle, star-creator loss shock (`max_p ((lost_min/48)*(pts+1.5*ast))`), lost ball-handler vs steals, foul/FTA collision, and star concentration.",
        "",
        "### Top Lineup Feature Importances in Pure XGBoost",
        "- Spread: " + ", ".join(f"`{k}` ({v:.4f})" for k, v in sp["top_xgb_lu_feats"]),
        "- Total: " + ", ".join(f"`{k}` ({v:.4f})" for k, v in tot["top_xgb_lu_feats"]),
        "",
        "## 2. NBA Spread (`nba-spread-v14-pure` vs Baselines, paired S27 `n=308`)",
        "",
        f"Val-selected pure spread model: `{sp['best_margin_model']}`, Val-calibrated `(g={sp['val_calibration']['g']}, sig_mult={sp['val_calibration']['sig_mult']}, df={sp['val_calibration']['df']})`.",
        "",
        "| Model | Val RMSE | H26 RMSE | S27 RMSE | S27 ATS% | S27 LL | MajAll Net | Edge `>=0%` (b) | 30d `>=0%` | 15d `>=0%` | Fresh 7d `>=0%` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    sp_map = {
        "nba-anchor-v12-spread (Anchor)": None,
        "nba-spread-v13 (Champ, uses L)": None,
        "P_ridge_6_dyn (Pure, no L)": "P_ridge_6",
        "P_blend_old_dyn (Pure, no L)": "P_blend_old",
        "P_pure_mix50_dyn (Pure, no L)": "P_pure_mix50",
        "P_pure_mix50_lineup (Pure+LU, no L)": "P_pure_mix50_lineup",
        "P_pure_mix50_resLU (Pure+ResLU, no L)": "P_mix50_plus_resLU",
        "nba-spread-v14-pure (Val-opt Pure)": sp["best_margin_model"],
    }
    for nm, mk in sp_map.items():
        wr = sp["s27_table"][nm]
        f = wr["Full S27 (308)"]
        w30, w15, w7 = wr["30d (11/13..12/12)"], wr["15d (11/28..12/12)"], wr["Fresh 7d (12/06..12/12)"]
        mt = sp["margin_table"].get(mk) if mk else None
        vr = f"{mt['Val']['rmse']:.3f}" if mt else "-"
        hr = f"{mt['Holdout26']['rmse']:.3f}" if mt else "-"
        sr = f"{mt['S27']['rmse']:.3f}" if mt else "-"
        md.append(
            f"| `{nm}` | {vr} | {hr} | {sr} | {f['prob']['acc'] * 100:.2f}% | {f['prob']['ll']:.4f} | "
            f"{f['pm']['maj_all']['net']:+.2f}U | {f['pm']['raw_ge_0']['net']:+.2f}U ({f['pm']['raw_ge_0']['bets']}) | "
            f"{w30['pm']['raw_ge_0']['net']:+.2f}U | {w15['pm']['raw_ge_0']['net']:+.2f}U | {w7['pm']['raw_ge_0']['net']:+.2f}U |"
        )

    md.extend(
        [
            "",
            "## 3. NBA Total (`nba-total-v15-pure` vs `nba-total-v14` Anchor & Old Pure, paired S27 PM `n=280`)",
            "",
            f"Val-selected pure total model: `{tot['best_total_model']}`, Val-calibrated `(sig_mult={tot['val_calibration']['sig_mult']}, df={tot['val_calibration']['df']})`.",
            "",
            "| Model | Val RMSE | H26 RMSE | S27 RMSE | Val O/U LL | H26 O/U LL | S27 O/U% | S27 LL | MajAll Net | Edge `>=0%` (b) | 30d `>=0%` | 15d `>=0%` | 7d `>=0%` |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    tot_map = {
        "nba-total-v14 (Anchor 18.27)": None,
        "v9_1 (Pure old)": "v9_1",
        "v10_avail (Pure old)": "v10_avail",
        "base_4layer (Pure, 17.615)": "base_4layer",
        "v14_pure_blend (Pure, sig14)": "v14_pure_blend",
        "v15_pure_treesLU (Pure+LU, sig15)": "v15_pure_treesLU",
        "nba-total-v15-pure (Val-opt Pure)": tot["best_total_model"],
    }
    for nm, tk in tot_map.items():
        wr = tot["s27_table"][nm]
        fk = next(iter(wr))
        f = wr[fk]
        w30, w15, w7 = wr["30d (11/13..12/12)"], wr["15d (11/28..12/12)"], wr["Fresh 7d (12/06..12/12)"]
        rt = tot["reg_table"].get(tk) if tk else None
        ou_k = "nba-total-v15-pure (Val-opt)" if nm.startswith("nba-total-v15-pure") else tk
        ou = tot["ou_vegas_table"].get(ou_k) if ou_k else None
        vr = f"{rt['Val']['rmse']:.3f}" if rt else "-"
        hr = f"{rt['Holdout26']['rmse']:.3f}" if rt else "-"
        sr = f"{rt['S27_All']['rmse']:.3f}" if rt else "-"
        vll = f"{ou['Val']['ll']:.4f}" if ou else "-"
        hll = f"{ou['Holdout26']['ll']:.4f}" if ou else "-"
        md.append(
            f"| `{nm}` | {vr} | {hr} | {sr} | {vll} | {hll} | {f['prob']['acc'] * 100:.2f}% | {f['prob']['ll']:.4f} | "
            f"{f['pm']['maj_all']['net']:+.2f}U | {f['pm']['raw_ge_0']['net']:+.2f}U ({f['pm']['raw_ge_0']['bets']}) | "
            f"{w30['pm']['raw_ge_0']['net']:+.2f}U | {w15['pm']['raw_ge_0']['net']:+.2f}U | {w7['pm']['raw_ge_0']['net']:+.2f}U |"
        )

    md.extend(
        [
            "",
            "## 4. Pure Moneyline Ablation (`nba-ml-v13` vs `+ Lineup7`)",
            "",
            "| Model | Val WC / LL | H26 WC / LL | S27 WC / LL | S27 MajAll |",
            "| --- | --- | --- | --- | ---: |",
        ]
    )
    for nm, d in ml.items():
        md.append(
            f"| `{nm}` | {d['Val']['acc'] * 100:.2f}% / {d['Val']['ll']:.4f} | "
            f"{d['H26']['acc'] * 100:.2f}% / {d['H26']['ll']:.4f} | "
            f"{d['S27']['acc'] * 100:.2f}% / {d['S27']['ll']:.4f} | {d['S27_PM']['maj_all']['net']:+.2f}U |"
        )
    (OUT_DIR / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pickle.loads(CACHE_PATH.read_bytes())
    all_rows = data["rows"]
    print(f"Unified cache loaded: {data['stats']}", flush=True)

    sp = run_spread_v14(all_rows)
    tot = run_total_v15(all_rows)
    ml = run_ml_lineup_check(all_rows)
    summary = {"spread_v14_pure": sp, "total_v15_pure": tot, "ml_lineup": ml}
    (OUT_DIR / "pure_v14_v15_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_reports_and_artifacts(sp, tot, ml)

    print("\n================ SPREAD V14 PURE (0% ANCHOR, 0% LINE L) ================")
    print(
        "Val-selected Spread pure model:",
        sp["best_margin_model"],
        sp["val_calibration"],
        f"(Val Vegas n={sp['va_sp_n']}, H26 n={sp['h26_sp_n']})",
    )
    print("Top Spread Lineup Importances:", sp["top_xgb_lu_feats"])
    for k, d in sp["margin_table"].items():
        print(
            f"  {k:22s} | Val RMSE={d['Val']['rmse']:.3f} MAE={d['Val']['mae']:.3f} | H26 RMSE={d['Holdout26']['rmse']:.3f} | S27 RMSE={d['S27']['rmse']:.3f} MAE={d['S27']['mae']:.3f}"
        )
    print("\nVegas Close ATS (Val & Holdout26):")
    for k, d in sp["vegas_ats_table"].items():
        print(
            f"  {k:32s} | Val {d['Val']['acc'] * 100:5.2f}% LL={d['Val']['ll']:.4f} | H26 {d['Holdout26']['acc'] * 100:5.2f}% LL={d['Holdout26']['ll']:.4f}"
        )
    print("\nS27 Paired n=308 Execution:")
    for nm, wr in sp["s27_table"].items():
        f = wr["Full S27 (308)"]
        w30 = wr["30d (11/13..12/12)"]
        w15 = wr["15d (11/28..12/12)"]
        w7 = wr["Fresh 7d (12/06..12/12)"]
        print(
            f"  {nm:38s} | Full ATS={f['prob']['acc'] * 100:5.2f}% LL={f['prob']['ll']:.4f} "
            f"Maj={f['pm']['maj_all']['net']:+6.2f}U G0={f['pm']['raw_ge_0']['net']:+6.2f}U({f['pm']['raw_ge_0']['bets']}b) G2={f['pm']['raw_ge_2']['net']:+6.2f}U | "
            f"30dG0={w30['pm']['raw_ge_0']['net']:+5.2f}U 15dG0={w15['pm']['raw_ge_0']['net']:+5.2f}U 7dG0={w7['pm']['raw_ge_0']['net']:+5.2f}U"
        )
    print("95% Date-Cluster CI vs v12_anchor:", sp["ci_vs_v12"])
    print("95% Date-Cluster CI vs spread-v13:", sp["ci_vs_v13"])

    print("\n================ TOTAL V15 PURE (0% ANCHOR, 0% DRIFT, 0% LINE L) ================")
    print("Counts:", tot["counts"], "Val-selected Total:", tot["best_total_model"], tot["val_calibration"])
    print("Top Total Lineup Importances:", tot["top_xgb_lu_feats"])
    for k, d in tot["reg_table"].items():
        print(
            f"  {k:20s} | Val RMSE={d['Val']['rmse']:.3f} NLL={d['Val']['nll']:.4f} | H26 RMSE={d['Holdout26']['rmse']:.3f} | S27 RMSE={d['S27_All']['rmse']:.3f} Bias={d['S27_All']['bias']:+.2f}"
        )
    print("\nO/U vs Vegas Close (Val & H26):")
    for k, d in tot["ou_vegas_table"].items():
        print(
            f"  {k:32s} | Val {d['Val']['acc'] * 100:5.2f}% LL={d['Val']['ll']:.4f} | H26 {d['Holdout26']['acc'] * 100:5.2f}% LL={d['Holdout26']['ll']:.4f}"
        )
    print("\nS27 PM Totals Execution:")
    for nm, wr in tot["s27_table"].items():
        fk = next(iter(wr))
        f = wr[fk]
        w30 = wr["30d (11/13..12/12)"]
        w15 = wr["15d (11/28..12/12)"]
        w7 = wr["Fresh 7d (12/06..12/12)"]
        print(
            f"  {nm:36s} | Full O/U={f['prob']['acc'] * 100:5.2f}% LL={f['prob']['ll']:.4f} "
            f"Maj={f['pm']['maj_all']['net']:+6.2f}U G0={f['pm']['raw_ge_0']['net']:+6.2f}U({f['pm']['raw_ge_0']['bets']}b) G2={f['pm']['raw_ge_2']['net']:+6.2f}U | "
            f"30dG0={w30['pm']['raw_ge_0']['net']:+5.2f}U 15dG0={w15['pm']['raw_ge_0']['net']:+5.2f}U 7dG0={w7['pm']['raw_ge_0']['net']:+5.2f}U"
        )
    print("\n================ PURE ML + LINEUP ARCHETYPE CHECK ================")
    for nm, d in ml.items():
        print(
            f"  {nm:34s} | Val {d['Val']['acc'] * 100:.2f}%/{d['Val']['ll']:.4f} | H26 {d['H26']['acc'] * 100:.2f}%/{d['H26']['ll']:.4f} | S27 {d['S27']['acc'] * 100:.2f}%/{d['S27']['ll']:.4f} Maj={d['S27_PM']['maj_all']['net']:+.2f}U"
        )


if __name__ == "__main__":
    main()
