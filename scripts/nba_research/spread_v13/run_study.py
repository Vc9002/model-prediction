"""Full PIT Training, Ablation, Window Comparison, & Artifact Export for NBA Spread v13 (`nba-spread-v13`).

Strictly walk-forward:
  - Pure margin & residual volatility & ATS cover models fit ONLY on Train (`2018-10-16 .. < 2025-11-03`).
  - Evaluated out-of-sample on Val (`2025-11-03..2026-02-22`), Holdout26 (`2026-02-23..2026-06-30`),
    and 2026-27 S27 (`2026-10-20..2026-12-12`, split Pre-12/06 vs Fresh 12-06..12-12).
  - ZERO cherry-picking: identical games & thresholds across every baseline and model.
  - Percentages and probability cents ONLY — never American odds.

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/spread_v13/run_study.py
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import NormalDist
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

from model_prediction.production_registry import compute_artifact_hash

CACHE_PATH = REPO / "outputs" / "nba" / "spread_v13" / "dataset_cache.pkl"
OUT_DIR = REPO / "outputs" / "nba" / "spread_v13"
ARTIFACT_PATH = REPO / "config" / "models" / "research" / "nba-spread-v13.json"
NORM = NormalDist()
FEE_COEFF = 0.06

TRAIN_START = "2018-10-16"
VAL_START = "2025-11-03"
HOLDOUT_START = "2026-02-23"
S27_START = "2026-10-20"
FRESH_START = "2026-12-06"
END_DATE_STR = "2026-12-12"

PURE_CORE_6 = (
    "m_v10",
    "m_c9",
    "m_c10",
    "m_90",
    "m_exavail",
    "warm_elo_mid_logit",
)

PURE_FULL_FEATS = (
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

ATS_ORTHO_FEATS = (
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
)

ENSEMBLE_WEIGHTS = (0.20, 0.55, 0.25)  # P_ridge_6_dyn, ATS_Res_Ridge, ATS_L2_C02


def _norm_cdf_vec(z: np.ndarray) -> np.ndarray:
    return np.array([NORM.cdf(float(x)) for x in z], dtype=float)


def _mat(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> np.ndarray:
    return np.array([[float(r["pure"][k]) for k in keys] for r in rows], dtype=float)


def _eval_margin(rows: list[dict[str, Any]], pred: np.ndarray) -> dict[str, Any]:
    act = np.array([float(r["margin"]) for r in rows], float)
    err = pred - act
    return {
        "n": len(rows),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
    }


def _eval_cover_prob(y_cov: np.ndarray, p_home_cov: np.ndarray) -> dict[str, float]:
    p = np.clip(p_home_cov, 1e-6, 1.0 - 1e-6)
    pred_side = (p >= 0.5).astype(float)
    return {
        "n": len(y_cov),
        "ats_acc": float(np.mean(pred_side == y_cov)),
        "brier": float(np.mean((p - y_cov) ** 2)),
        "ll": float(-np.mean(y_cov * np.log(p) + (1.0 - y_cov) * np.log(1.0 - p))),
    }


def _eval_pm_execution(
    rows: list[dict[str, Any]],
    p_home_cov: np.ndarray,
    tie_break_p_home: np.ndarray | None = None,
) -> dict[str, Any]:
    """Zero-cherry-pick execution on Polymarket spread contracts (fee = 0.06 * ask * (1 - ask))."""
    maj_items = []
    ev_items = []
    for i, r in enumerate(rows):
        sm = r.get("spread_mkt")
        if sm is None:
            continue
        act_m = float(r["margin"])
        thresh = float(sm["threshold_home_margin"])
        if abs(act_m - thresh) < 1e-9:
            continue
        y_home = 1.0 if act_m > thresh else 0.0
        ph = float(p_home_cov[i])
        ah, aa = float(sm["ask_home"]), float(sm["ask_away"])

        # Majority (>50%) side rule (with optional tie-breaker at exact 50.0%)
        if abs(ph - 0.5) < 1e-12 and tie_break_p_home is not None:
            pick_h = float(tie_break_p_home[i]) >= 0.5
        else:
            pick_h = ph >= 0.5
        p_sel = ph if pick_h else (1.0 - ph)
        ask_sel = ah if pick_h else aa
        y_sel = y_home if pick_h else (1.0 - y_home)
        raw_edge = p_sel - ask_sel
        fee = FEE_COEFF * ask_sel * (1.0 - ask_sel)
        net_cost = min(0.999, ask_sel + fee)
        net_pnl = ((1.0 - net_cost) / net_cost) if y_sel > 0.5 else -1.0
        maj_items.append((y_sel, p_sel, ask_sel, raw_edge, net_pnl))

        # Best-EV side rule
        eh = ph - ah - FEE_COEFF * ah * (1.0 - ah)
        ea = (1.0 - ph) - aa - FEE_COEFF * aa * (1.0 - aa)
        ev_h = eh >= ea
        p_ev = ph if ev_h else (1.0 - ph)
        ask_ev = ah if ev_h else aa
        y_ev = y_home if ev_h else (1.0 - y_home)
        raw_ev = p_ev - ask_ev
        net_ev = max(eh, ea)
        fee_ev = FEE_COEFF * ask_ev * (1.0 - ask_ev)
        net_cost_ev = min(0.999, ask_ev + fee_ev)
        pnl_ev = ((1.0 - net_cost_ev) / net_cost_ev) if y_ev > 0.5 else -1.0
        ev_items.append((y_ev, p_ev, ask_ev, raw_ev, pnl_ev, net_ev))

    def _agg(sub: list[tuple[Any, ...]]) -> dict[str, Any]:
        if not sub:
            return {"bets": 0, "w": 0, "l": 0, "wp": 0.0, "net": 0.0, "roi": 0.0, "brier": None}
        w = sum(1 for x in sub if x[0] > 0.5)
        l = len(sub) - w
        net = float(sum(x[4] for x in sub))
        p_arr = np.array([x[1] for x in sub])
        y_arr = np.array([x[0] for x in sub])
        return {
            "bets": len(sub),
            "w": w,
            "l": l,
            "wp": w / len(sub),
            "net": net,
            "roi": net / len(sub),
            "brier": float(np.mean((p_arr - y_arr) ** 2)),
        }

    return {
        "maj_all": _agg(maj_items),
        "maj_raw_ge_0": _agg([x for x in maj_items if x[3] >= 0.0]),
        "maj_raw_ge_2": _agg([x for x in maj_items if x[3] >= 0.02]),
        "maj_raw_ge_35": _agg([x for x in maj_items if x[3] >= 0.035]),
        "maj_raw_ge_5": _agg([x for x in maj_items if x[3] >= 0.05]),
        "ev_all": _agg(ev_items),
        "ev_net_ge_0": _agg([x for x in ev_items if x[5] >= 0.0]),
        "ev_net_ge_2": _agg([x for x in ev_items if x[5] >= 0.02]),
    }


def _date_cluster_boot_diff(
    dates: list[str],
    y: np.ndarray,
    p_cand: np.ndarray,
    p_base: np.ndarray,
    *,
    asks_home: np.ndarray | None = None,
    asks_away: np.ndarray | None = None,
    tb_base: np.ndarray | None = None,
    draws: int = 2000,
    seed: int = 20261212,
) -> dict[str, Any]:
    """95% paired date-block bootstrap CI for ATS%, Brier, LogLoss (and optional MajAll Net PnL)."""
    day_map: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        day_map[d].append(i)
    day_keys = sorted(day_map)
    day_groups = [np.array(day_map[k], dtype=int) for k in day_keys]
    n_days = len(day_groups)

    pc = np.clip(p_cand, 1e-6, 1.0 - 1e-6)
    pb = np.clip(p_base, 1e-6, 1.0 - 1e-6)
    brier_d = (pc - y) ** 2 - (pb - y) ** 2
    ll_d = -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)) + (y * np.log(pb) + (1.0 - y) * np.log(1.0 - pb))

    # Majority-side ATS indicator & optional net PnL
    pick_c = pc >= 0.5
    if tb_base is not None:
        pick_b = np.where(np.abs(pb - 0.5) < 1e-12, tb_base >= 0.5, pb >= 0.5)
    else:
        pick_b = pb >= 0.5
    ats_d = (pick_c == (y > 0.5)).astype(float) - (pick_b == (y > 0.5)).astype(float)

    pnl_d = None
    if asks_home is not None and asks_away is not None:

        def _vec_pnl(picks: np.ndarray) -> np.ndarray:
            ask_s = np.where(picks, asks_home, asks_away)
            y_s = np.where(picks, y > 0.5, y < 0.5)
            nc = np.minimum(0.999, ask_s + FEE_COEFF * ask_s * (1.0 - ask_s))
            return np.where(y_s, (1.0 - nc) / nc, -1.0)

        pnl_d = _vec_pnl(pick_c) - _vec_pnl(pick_b)

    rng = np.random.default_rng(seed)
    ats_boots = np.empty(draws)
    br_boots = np.empty(draws)
    ll_boots = np.empty(draws)
    pnl_boots = np.empty(draws) if pnl_d is not None else None
    for b in range(draws):
        chosen = rng.integers(0, n_days, size=n_days)
        idx = np.concatenate([day_groups[c] for c in chosen])
        ats_boots[b] = float(np.mean(ats_d[idx]))
        br_boots[b] = float(np.mean(brier_d[idx]))
        ll_boots[b] = float(np.mean(ll_d[idx]))
        if pnl_boots is not None and pnl_d is not None:
            pnl_boots[b] = float(np.mean(pnl_d[idx]))

    out: dict[str, Any] = {
        "n": len(y),
        "dates": n_days,
        "ats_diff": float(np.mean(ats_d)),
        "ats_ci95": [float(np.percentile(ats_boots, 2.5)), float(np.percentile(ats_boots, 97.5))],
        "brier_diff": float(np.mean(brier_d)),
        "brier_ci95": [float(np.percentile(br_boots, 2.5)), float(np.percentile(br_boots, 97.5))],
        "ll_diff": float(np.mean(ll_d)),
        "ll_ci95": [float(np.percentile(ll_boots, 2.5)), float(np.percentile(ll_boots, 97.5))],
    }
    if pnl_boots is not None and pnl_d is not None:
        out["roi_diff"] = float(np.mean(pnl_d))
        out["roi_ci95"] = [float(np.percentile(pnl_boots, 2.5)), float(np.percentile(pnl_boots, 97.5))]
    return out


def _et_week_start(day_str: str) -> str:
    d = date.fromisoformat(day_str)
    return (d - timedelta(days=d.weekday())).isoformat()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache = pickle.loads(CACHE_PATH.read_bytes())
    all_rows: list[dict[str, Any]] = cache["rows"]

    tr_rows = [r for r in all_rows if r["date"] < VAL_START]
    va_rows = [r for r in all_rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26_rows = [r for r in all_rows if HOLDOUT_START <= r["date"] < S27_START]
    s27_rows = [r for r in all_rows if r["date"] >= S27_START]
    s27_pm = [r for r in s27_rows if r.get("spread_mkt") is not None]

    # 1. Pure Margin Models fitted strictly on Train (< 2025-11-03)
    y_tr = np.array([float(r["margin"]) for r in tr_rows], float)
    X6_tr, X6_va, X6_h26, X6_s27 = (_mat(rows, PURE_CORE_6) for rows in (tr_rows, va_rows, h26_rows, s27_pm))
    XF_tr, XF_va, XF_h26, XF_s27 = (
        _mat(rows, PURE_FULL_FEATS) for rows in (tr_rows, va_rows, h26_rows, s27_pm)
    )

    sc6 = StandardScaler().fit(X6_tr)
    r6 = RidgeCV(alphas=(10.0, 50.0, 200.0, 800.0, 3000.0, 8000.0)).fit(sc6.transform(X6_tr), y_tr)
    scF = StandardScaler().fit(XF_tr)
    tscv = TimeSeriesSplit(n_splits=5)
    rF = RidgeCV(alphas=(100.0, 400.0, 1200.0, 3000.0, 8000.0, 15000.0, 30000.0), cv=tscv).fit(
        scF.transform(XF_tr), y_tr
    )

    # TimeSeriesSplit(5) OOF base predictions inside Train for stacking & volatility
    base_tr_cv = np.zeros(len(tr_rows))
    res_oof_hg = np.zeros(len(tr_rows))
    res_oof_xg = np.zeros(len(tr_rows))
    oof_mask = np.zeros(len(tr_rows), dtype=bool)
    for ti, vi in tscv.split(X6_tr):
        sc6_f = StandardScaler().fit(X6_tr[ti])
        r6_f = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(sc6_f.transform(X6_tr[ti]), y_tr[ti])
        b_ti, b_vi = r6_f.predict(sc6_f.transform(X6_tr[ti])), r6_f.predict(sc6_f.transform(X6_tr[vi]))
        base_tr_cv[vi] = b_vi
        hg_f = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.02,
            max_iter=80,
            min_samples_leaf=140,
            l2_regularization=80.0,
            random_state=20261212,
        ).fit(XF_tr[ti], y_tr[ti] - b_ti)
        xg_f = XGBRegressor(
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
        ).fit(XF_tr[ti], y_tr[ti] - b_ti)
        res_oof_hg[vi] = b_vi + hg_f.predict(XF_tr[vi])
        res_oof_xg[vi] = b_vi + xg_f.predict(XF_tr[vi])
        oof_mask[vi] = True

    b_tr_full = r6.predict(sc6.transform(X6_tr))
    hg_full = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=80,
        min_samples_leaf=140,
        l2_regularization=80.0,
        random_state=20261212,
    ).fit(XF_tr, y_tr - b_tr_full)
    xg_full = XGBRegressor(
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
    ).fit(XF_tr, y_tr - b_tr_full)

    def _pure_margins(rows_s: list[dict[str, Any]], X6: np.ndarray, XF: np.ndarray) -> dict[str, np.ndarray]:
        pr6 = r6.predict(sc6.transform(X6))
        prf = rF.predict(scF.transform(XF))
        phg = pr6 + hg_full.predict(XF)
        pxg = pr6 + xg_full.predict(XF)
        return {
            "v10_exavail": np.array([float(r["v10_exavail_m"]) for r in rows_s], float),
            "v10_avail": np.array([float(r["v10_avail_m"]) for r in rows_s], float),
            "P_ridge_6": pr6,
            "P_ridge_full": prf,
            "P_blend": 0.40 * pr6 + 0.30 * prf + 0.30 * (0.5 * phg + 0.5 * pxg),
        }

    m_va = _pure_margins(va_rows, X6_va, XF_va)
    m_h26 = _pure_margins(h26_rows, X6_h26, XF_h26)
    m_s27 = _pure_margins(s27_pm, X6_s27, XF_s27)

    # 2. Heteroskedastic Margin Volatility (Train OOF)
    SIGMA_FEATS = ("abs_m6", "blowout_risk", "pace_mean_f", "u_sum", "b2b_sum", "repl_sum")

    def _sig_feats(rows_s: list[dict[str, Any]], m_pred: np.ndarray) -> np.ndarray:
        return np.array(
            [
                [
                    abs(float(m_pred[i])),
                    max(0.0, abs(float(m_pred[i])) - 8.0),
                    float(r["pure"]["pace_mean_f"]),
                    float(r["pure"]["u_sum"]),
                    float(r["pure"]["b2b_h"]) + float(r["pure"]["b2b_a"]),
                    float(r["pure"]["repl_sum"]),
                ]
                for i, r in enumerate(rows_s)
            ],
            dtype=float,
        )

    tr_oof_rows = [r for i, r in enumerate(tr_rows) if oof_mask[i]]
    oof_res_abs = np.abs(y_tr[oof_mask] - base_tr_cv[oof_mask])
    base_sd_train = float(np.std(y_tr[oof_mask] - base_tr_cv[oof_mask], ddof=1))
    Xs_tr = _sig_feats(tr_oof_rows, base_tr_cv[oof_mask])
    sc_sig = StandardScaler().fit(Xs_tr)
    sig_ridge = RidgeCV(alphas=(50.0, 200.0, 800.0, 2000.0)).fit(
        sc_sig.transform(Xs_tr), np.log(np.maximum(1.0, oof_res_abs))
    )
    sig_scale = base_sd_train / float(np.mean(np.exp(sig_ridge.predict(sc_sig.transform(Xs_tr)))))

    def _dyn_sig(rows_s: list[dict[str, Any]], m_pred: np.ndarray) -> np.ndarray:
        return np.clip(
            sig_scale * np.exp(sig_ridge.predict(sc_sig.transform(_sig_feats(rows_s, m_pred)))), 11.5, 17.5
        )

    # 3. Line-Relative ATS Models (Ridge residual over L + L2 logistic cover classifier)
    ATS_LINE_DIFF_NAMES = (
        "P_ridge_6_minus_L",
        "P_ridge_full_minus_L",
        "P_blend_minus_L",
        "m_v10_minus_L",
        "m_c9_minus_L",
        "m_c10_minus_L",
        "m_90_minus_L",
        "m_exavail_minus_L",
        "warm_elo_m_minus_L",
        "abs_L",
        "is_playoff",
    )
    ALL_ATS_NAMES = ATS_LINE_DIFF_NAMES + ATS_ORTHO_FEATS

    def _build_ats(
        rows_s: list[dict[str, Any]], lines_s: np.ndarray, m_dict: dict[str, np.ndarray]
    ) -> np.ndarray:
        return np.array(
            [
                [
                    float(m_dict["P_ridge_6"][i]) - float(lines_s[i]),
                    float(m_dict["P_ridge_full"][i]) - float(lines_s[i]),
                    float(m_dict["P_blend"][i]) - float(lines_s[i]),
                    float(r["pure"]["m_v10"]) - float(lines_s[i]),
                    float(r["pure"]["m_c9"]) - float(lines_s[i]),
                    float(r["pure"]["m_c10"]) - float(lines_s[i]),
                    float(r["pure"]["m_90"]) - float(lines_s[i]),
                    float(r["pure"]["m_exavail"]) - float(lines_s[i]),
                    float(r["pure"]["warm_elo_mid_logit"]) * 6.5 - float(lines_s[i]),
                    abs(float(lines_s[i])),
                    1.0 if r.get("is_playoff") else 0.0,
                    *[float(r["pure"][k]) for k in ATS_ORTHO_FEATS],
                ]
                for i, r in enumerate(rows_s)
            ],
            dtype=float,
        )

    m_tr_oof = {
        "P_ridge_6": base_tr_cv,
        "P_ridge_full": 0.5 * base_tr_cv + 0.5 * res_oof_hg,
        "P_blend": 0.5 * base_tr_cv + 0.25 * res_oof_hg + 0.25 * res_oof_xg,
    }
    tr_idx = [
        i
        for i, r in enumerate(tr_rows)
        if oof_mask[i]
        and (r.get("market") or {}).get("hist", {}).get("close_spread") is not None
        and abs(float(r["margin"]) - float(r["market"]["hist"]["close_spread"])) > 1e-6
    ]
    tr_L = np.array([float(tr_rows[i]["market"]["hist"]["close_spread"]) for i in tr_idx], float)
    tr_y = np.array(
        [1.0 if float(tr_rows[i]["margin"]) > tr_L[j] else 0.0 for j, i in enumerate(tr_idx)], float
    )
    res_tr = np.array([float(tr_rows[i]["margin"]) - tr_L[j] for j, i in enumerate(tr_idx)], float)
    X_ats_tr = _build_ats([tr_rows[i] for i in tr_idx], tr_L, {k: v[tr_idx] for k, v in m_tr_oof.items()})
    sc_ats = StandardScaler().fit(X_ats_tr)
    res_ridge = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0)).fit(
        sc_ats.transform(X_ats_tr), res_tr
    )
    lr_02 = LogisticRegression(C=0.02, max_iter=1000).fit(sc_ats.transform(X_ats_tr), tr_y)

    w6, wr, wc = ENSEMBLE_WEIGHTS

    def _score_split(
        rows_s: list[dict[str, Any]],
        lines_s: np.ndarray,
        m_s: dict[str, np.ndarray],
        anchor_m: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        sig = _dyn_sig(rows_s, m_s["P_ridge_6"])
        X = _build_ats(rows_s, lines_s, m_s)
        p_v10 = _norm_cdf_vec((m_s["v10_avail"] - lines_s) / 13.542)
        p_r6 = _norm_cdf_vec((m_s["P_ridge_6"] - lines_s) / sig)
        p_res = _norm_cdf_vec(res_ridge.predict(sc_ats.transform(X)) / sig)
        p_cls = lr_02.predict_proba(sc_ats.transform(X))[:, 1]
        p_v13 = w6 * p_r6 + wr * p_res + wc * p_cls
        out = {
            "v10_avail": p_v10,
            "P_ridge_6_dyn": p_r6,
            "ATS_Res_Ridge": p_res,
            "ATS_L2_C02": p_cls,
            "nba-spread-v13": p_v13,
            "sig_dyn": sig,
        }
        if anchor_m is not None:
            out["nba-anchor-v12-spread"] = _norm_cdf_vec((anchor_m - lines_s) / 13.792)
        return out

    # Non-push Val & Holdout26
    va_idx = [
        i
        for i, r in enumerate(va_rows)
        if abs(float(r["margin"]) - float(r["market"]["hist"]["close_spread"])) > 1e-6
    ]
    va_keep = [va_rows[i] for i in va_idx]
    va_L = np.array([float(r["market"]["hist"]["close_spread"]) for r in va_keep], float)
    va_y = np.array(
        [1.0 if float(va_keep[i]["margin"]) > va_L[i] else 0.0 for i in range(len(va_keep))], float
    )
    sva = _score_split(va_keep, va_L, {k: v[va_idx] for k, v in m_va.items()}, anchor_m=va_L)

    h26_idx = [
        i
        for i, r in enumerate(h26_rows)
        if abs(float(r["margin"]) - float(r["market"]["hist"]["close_spread"])) > 1e-6
    ]
    h26_keep = [h26_rows[i] for i in h26_idx]
    h26_L = np.array([float(r["market"]["hist"]["close_spread"]) for r in h26_keep], float)
    h26_y = np.array(
        [1.0 if float(h26_keep[i]["margin"]) > h26_L[i] else 0.0 for i in range(len(h26_keep))], float
    )
    sh26 = _score_split(h26_keep, h26_L, {k: v[h26_idx] for k, v in m_h26.items()}, anchor_m=h26_L)

    # S27 (n=308 PM spread games)
    s27_L = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in s27_pm], float)
    s27_y = np.array(
        [1.0 if float(s27_pm[i]["margin"]) > s27_L[i] else 0.0 for i in range(len(s27_pm))], float
    )
    s27_anch = np.array([float(r["spread_mkt"]["anchor_margin"]) for r in s27_pm], float)
    ss27 = _score_split(s27_pm, s27_L, m_s27, anchor_m=s27_anch)
    ss27["pm_mid"] = np.array([float(r["spread_mkt"]["mid_home"]) for r in s27_pm], float)

    # Margin accuracy summary
    close_va = np.array([float(r["market"]["hist"]["close_spread"]) for r in va_rows], float)
    close_h26 = np.array([float(r["market"]["hist"]["close_spread"]) for r in h26_rows], float)
    margin_table = {}
    for nm in ("v10_exavail", "v10_avail", "P_ridge_6", "P_ridge_full", "P_blend"):
        margin_table[nm] = {
            "Val": _eval_margin(va_rows, m_va[nm]),
            "Holdout26": _eval_margin(h26_rows, m_h26[nm]),
            "S27": _eval_margin(s27_pm, m_s27[nm]),
        }
    margin_table["Market_Anchor"] = {
        "Val": _eval_margin(va_rows, close_va),
        "Holdout26": _eval_margin(h26_rows, close_h26),
        "S27": _eval_margin(s27_pm, s27_anch),
    }

    # Unconditional & Threshold Execution Summary on S27 (n=308)
    models_s27 = (
        "nba-anchor-v12-spread",
        "pm_mid",
        "v10_avail",
        "P_ridge_6_dyn",
        "ATS_Res_Ridge",
        "ATS_L2_C02",
        "nba-spread-v13",
    )
    pm_summary = {
        nm: _eval_pm_execution(
            s27_pm,
            ss27[nm],
            tie_break_p_home=(ss27["v10_avail"] if nm == "nba-anchor-v12-spread" else None),
        )
        for nm in models_s27
    }

    # Bootstrap CIs vs nba-anchor-v12-spread and vs v10_avail
    s27_dates = [r["date"] for r in s27_pm]
    ah_s27 = np.array([float(r["spread_mkt"]["ask_home"]) for r in s27_pm], float)
    aa_s27 = np.array([float(r["spread_mkt"]["ask_away"]) for r in s27_pm], float)
    boot_vs_v12 = _date_cluster_boot_diff(
        s27_dates,
        s27_y,
        ss27["nba-spread-v13"],
        ss27["nba-anchor-v12-spread"],
        asks_home=ah_s27,
        asks_away=aa_s27,
        tb_base=ss27["v10_avail"],
    )
    boot_vs_v10 = _date_cluster_boot_diff(
        s27_dates,
        s27_y,
        ss27["nba-spread-v13"],
        ss27["v10_avail"],
        asks_home=ah_s27,
        asks_away=aa_s27,
    )

    # Same-game Trailing & Forward Date Windows
    end_d = date.fromisoformat(END_DATE_STR)
    trailing_defs = [
        ("3d (`12-10..12-12`)", lambda r: r["date"] >= (end_d - timedelta(days=2)).isoformat()),
        ("5d (`12-08..12-12`)", lambda r: r["date"] >= (end_d - timedelta(days=4)).isoformat()),
        ("7d (`12-06..12-12`)", lambda r: r["date"] >= (end_d - timedelta(days=6)).isoformat()),
        ("Fresh `12-06..12-12`", lambda r: r["date"] >= FRESH_START),
        ("Pre-12/06 (`10-21..12-05`)", lambda r: r["date"] < FRESH_START),
        ("15d (`11-28..12-12`)", lambda r: r["date"] >= (end_d - timedelta(days=14)).isoformat()),
        ("30d (`11-13..12-12`)", lambda r: r["date"] >= (end_d - timedelta(days=29)).isoformat()),
        ("Live ESPN (`11-21..12-12`)", lambda r: r["spread_mkt"].get("espn_anchor_margin") is not None),
        ("Full S27 (`10-21..12-12`)", lambda r: True),
    ]

    # Build WINDOW_COMPARISON.md
    wmd = [
        "# NBA Spread `nba-spread-v13` — Same-Game Comparison Over Various Dates (ZERO Cherry-Picking)",
        "",
        f"All metrics computed on **identical games** (`n={len(s27_pm)}` Polymarket-paired S27 spread games + OOS Val/Holdout26).",
        "Reports **100% Majority-Side**, **Raw Edge >= 0%**, **Raw Edge >= 2%**, and **Best-EV (100%)** net of `6% * p * (1 - p)` taker fee. Percentages only.",
        "",
        "## 1. Trailing & Forward Date Windows (`2026-27` S27)",
        "",
        "| Window | `n` | `v12_anch` ATS% / Net | `v10_avail` ATS% / Net | `ATS_Res` ATS% / Net | **`nba-spread-v13` ATS% / Net** | `v13` Raw>=0% | `v13` Best-EV |",
        "|---|---:|---|---|---|---|---|---|",
    ]
    for label, pred in trailing_defs:
        idx = [i for i, r in enumerate(s27_pm) if pred(r)]
        sub = [s27_pm[i] for i in idx]
        e12 = _eval_pm_execution(
            sub, ss27["nba-anchor-v12-spread"][idx], tie_break_p_home=ss27["v10_avail"][idx]
        )["maj_all"]
        e10 = _eval_pm_execution(sub, ss27["v10_avail"][idx])["maj_all"]
        eres = _eval_pm_execution(sub, ss27["ATS_Res_Ridge"][idx])["maj_all"]
        e13 = _eval_pm_execution(sub, ss27["nba-spread-v13"][idx])
        m13, g0, ev = e13["maj_all"], e13["maj_raw_ge_0"], e13["ev_all"]
        wmd.append(
            f"| {label} | {len(sub)} | {e12['wp'] * 100:.1f}% / {e12['net']:+.2f}U | {e10['wp'] * 100:.1f}% / {e10['net']:+.2f}U "
            f"| {eres['wp'] * 100:.1f}% / {eres['net']:+.2f}U | **{m13['wp'] * 100:.1f}% / {m13['net']:+.2f}U ({m13['roi'] * 100:+.1f}%)** "
            f"| {g0['net']:+.2f}U ({g0['bets']}) | {ev['net']:+.2f}U ({ev['roi'] * 100:+.1f}%) |"
        )

    wmd += [
        "",
        "## 2. Week-by-Week Same-Game Trajectory (`2026-10-19 .. 2026-12-12`)",
        "",
        "| ET Week | `n` | `v12_anch` ATS% / Net | `v10_avail` ATS% / Net | **`nba-spread-v13` ATS% / Net** | `v13` Raw>=0% |",
        "|---|---:|---|---|---|---|",
    ]
    weeks = sorted({_et_week_start(r["date"]) for r in s27_pm})
    for wk in weeks:
        idx = [i for i, r in enumerate(s27_pm) if _et_week_start(r["date"]) == wk]
        sub = [s27_pm[i] for i in idx]
        e12 = _eval_pm_execution(
            sub, ss27["nba-anchor-v12-spread"][idx], tie_break_p_home=ss27["v10_avail"][idx]
        )["maj_all"]
        e10 = _eval_pm_execution(sub, ss27["v10_avail"][idx])["maj_all"]
        e13 = _eval_pm_execution(sub, ss27["nba-spread-v13"][idx])
        m13, g0 = e13["maj_all"], e13["maj_raw_ge_0"]
        wmd.append(
            f"| `{wk}` | {len(sub)} | {e12['wp'] * 100:.1f}% / {e12['net']:+.2f}U | {e10['wp'] * 100:.1f}% / {e10['net']:+.2f}U "
            f"| **{m13['wp'] * 100:.1f}% / {m13['net']:+.2f}U** | {g0['net']:+.2f}U ({g0['bets']}) |"
        )

    wmd += [
        "",
        "## 3. Historical Out-of-Sample Month-by-Month ATS Trajectory (`Val` + `Holdout26` + `S27`)",
        "",
        "| Month | `n` | `v10_avail` ATS% / Brier | `ATS_Res` ATS% / Brier | **`nba-spread-v13` ATS% / Brier** |",
        "|---|---:|---|---|---|",
    ]
    oos_dates = [r["date"] for r in va_keep] + [r["date"] for r in h26_keep] + s27_dates
    oos_y = np.concatenate([va_y, h26_y, s27_y])
    oos_v10 = np.concatenate([sva["v10_avail"], sh26["v10_avail"], ss27["v10_avail"]])
    oos_res = np.concatenate([sva["ATS_Res_Ridge"], sh26["ATS_Res_Ridge"], ss27["ATS_Res_Ridge"]])
    oos_v13 = np.concatenate([sva["nba-spread-v13"], sh26["nba-spread-v13"], ss27["nba-spread-v13"]])
    months = sorted({d[:7] for d in oos_dates})
    for mo in months:
        idx = np.array([d[:7] == mo for d in oos_dates], dtype=bool)
        c10 = _eval_cover_prob(oos_y[idx], oos_v10[idx])
        cres = _eval_cover_prob(oos_y[idx], oos_res[idx])
        c13 = _eval_cover_prob(oos_y[idx], oos_v13[idx])
        wmd.append(
            f"| `{mo}` | {c13['n']} | {c10['ats_acc'] * 100:.1f}% / {c10['brier']:.4f} | {cres['ats_acc'] * 100:.1f}% / {cres['brier']:.4f} | **{c13['ats_acc'] * 100:.1f}% / {c13['brier']:.4f}** |"
        )
    (OUT_DIR / "WINDOW_COMPARISON.md").write_text("\n".join(wmd) + "\n", encoding="utf-8")

    # Build REPORT.md
    val_cov = {
        nm: _eval_cover_prob(va_y, sva[nm])
        for nm in (
            "nba-anchor-v12-spread",
            "v10_avail",
            "P_ridge_6_dyn",
            "ATS_Res_Ridge",
            "ATS_L2_C02",
            "nba-spread-v13",
        )
    }
    h26_cov = {
        nm: _eval_cover_prob(h26_y, sh26[nm])
        for nm in (
            "nba-anchor-v12-spread",
            "v10_avail",
            "P_ridge_6_dyn",
            "ATS_Res_Ridge",
            "ATS_L2_C02",
            "nba-spread-v13",
        )
    }
    s27_cov = {
        nm: _eval_cover_prob(s27_y, ss27[nm])
        for nm in (
            "nba-anchor-v12-spread",
            "v10_avail",
            "P_ridge_6_dyn",
            "ATS_Res_Ridge",
            "ATS_L2_C02",
            "nba-spread-v13",
        )
    }

    rmd = [
        "# NBA Spread `nba-spread-v13` — Research Evaluation & Zero-Cherry-Pick Report",
        "",
        f"Train strictly `< {VAL_START}` (`n={len(tr_rows)}`). Percentages and probability cents ONLY.",
        "",
        "## 1. Pure Margin Accuracy (MAE / RMSE, ZERO market inputs)",
        "",
        "| Model | Val MAE / RMSE (`n=762`) | Holdout26 MAE / RMSE (`n=466`) | S27 MAE / RMSE (`n=308`) |",
        "|---|---|---|---|",
    ]
    for nm, disp in [
        ("v10_exavail", "v10_exavail"),
        ("v10_avail", "nba-player-v10 (`v10_avail`)"),
        ("P_ridge_6", "**`P_ridge_6` (core spread v13 margin)**"),
        ("P_ridge_full", "P_ridge_full"),
        ("P_blend", "P_blend (linear + tree)"),
        ("Market_Anchor", "Market Anchor (`close` / `ESPN+PM`)"),
    ]:
        mv, mh, ms = margin_table[nm]["Val"], margin_table[nm]["Holdout26"], margin_table[nm]["S27"]
        rmd.append(
            f"| {disp} | {mv['mae']:.3f} / {mv['rmse']:.3f} | {mh['mae']:.3f} / {mh['rmse']:.3f} | {ms['mae']:.3f} / {ms['rmse']:.3f} |"
        )

    rmd += [
        "",
        "## 2. Out-of-Sample ATS Accuracy & Probability Calibration (`Val` / `Holdout26` / `S27`)",
        "",
        "| Model | Val ATS% / Brier (`n=749`) | Holdout26 ATS% / Brier (`n=459`) | S27 ATS% / Brier (`n=308`) |",
        "|---|---|---|---|",
    ]
    for nm in (
        "nba-anchor-v12-spread",
        "v10_avail",
        "P_ridge_6_dyn",
        "ATS_Res_Ridge",
        "ATS_L2_C02",
        "nba-spread-v13",
    ):
        cv, ch, cs = val_cov[nm], h26_cov[nm], s27_cov[nm]
        rmd.append(
            f"| `{nm}` | {cv['ats_acc'] * 100:.2f}% / {cv['brier']:.4f} | {ch['ats_acc'] * 100:.2f}% / {ch['brier']:.4f} | **{cs['ats_acc'] * 100:.2f}% / {cs['brier']:.4f}** |"
        )

    rmd += [
        "",
        f"## 3. Unconditional & Edge-Gated Polymarket Execution (`n={len(s27_pm)}` S27 Games, 6% Taker Fee Netted)",
        "",
        "| Model | MajAll (100%) W-L | MajAll Net / ROI | Raw>=0% (`n` / Net / ROI) | Raw>=2% (`n` / Net / ROI) | EVAll (100%) Net / ROI |",
        "|---|---|---|---|---|---|",
    ]
    for nm in models_s27:
        p = pm_summary[nm]
        ma, g0, g2, ev = p["maj_all"], p["maj_raw_ge_0"], p["maj_raw_ge_2"], p["ev_all"]
        rmd.append(
            f"| `{nm}` | {ma['w']}-{ma['l']} ({ma['wp'] * 100:.1f}%) | {ma['net']:+.2f}U ({ma['roi'] * 100:+.1f}%) "
            f"| {g0['bets']} / {g0['net']:+.2f}U ({g0['roi'] * 100:+.1f}%) "
            f"| {g2['bets']} / {g2['net']:+.2f}U ({g2['roi'] * 100:+.1f}%) "
            f"| {ev['net']:+.2f}U ({ev['roi'] * 100:+.1f}%) |"
        )

    rmd += [
        "",
        "## 4. 95% Paired Date-Block Bootstrap (`nba-spread-v13` deltas, 2,000 draws)",
        "",
        (
            f"- **vs `nba-anchor-v12-spread` (`n={boot_vs_v12['n']}` on `{boot_vs_v12['dates']}` dates):** "
            f"ATS Δ `{boot_vs_v12['ats_diff'] * 100:+.2f}%` `[{boot_vs_v12['ats_ci95'][0] * 100:+.2f}%, {boot_vs_v12['ats_ci95'][1] * 100:+.2f}%]`; "
            f"ROI Δ `{boot_vs_v12['roi_diff'] * 100:+.2f}%` `[{boot_vs_v12['roi_ci95'][0] * 100:+.2f}%, {boot_vs_v12['roi_ci95'][1] * 100:+.2f}%]`; "
            f"Brier Δ `{boot_vs_v12['brier_diff']:+.4f}` `[{boot_vs_v12['brier_ci95'][0]:+.4f}, {boot_vs_v12['brier_ci95'][1]:+.4f}]`"
        ),
        (
            f"- **vs `v10_avail` (`n={boot_vs_v10['n']}` on `{boot_vs_v10['dates']}` dates):** "
            f"ATS Δ `{boot_vs_v10['ats_diff'] * 100:+.2f}%` `[{boot_vs_v10['ats_ci95'][0] * 100:+.2f}%, {boot_vs_v10['ats_ci95'][1] * 100:+.2f}%]`; "
            f"ROI Δ `{boot_vs_v10['roi_diff'] * 100:+.2f}%` `[{boot_vs_v10['roi_ci95'][0] * 100:+.2f}%, {boot_vs_v10['roi_ci95'][1] * 100:+.2f}%]`"
        ),
    ]
    (OUT_DIR / "REPORT.md").write_text("\n".join(rmd) + "\n", encoding="utf-8")

    # Export hash-verified research artifact
    artifact_payload: dict[str, Any] = {
        "schema_version": "1",
        "sport": "nba",
        "market_type": "spread",
        "model_version": "nba-spread-v13",
        "status": "research_candidate",
        "training": {
            "train_start": TRAIN_START,
            "train_end_exclusive": VAL_START,
            "val_start": VAL_START,
            "holdout_start": HOLDOUT_START,
            "s27_start": S27_START,
            "pure_margin_market_inputs_used": False,
        },
        "elo_settings": {"k": 16.0, "home_advantage": 75.0, "offseason_regression": 0.50, "gap_days": 90},
        "player_settings": {
            "v10_half_life_days": 365.0,
            "c10_half_life_days": 1095.0,
            "fast_half_life_days": 90.0,
            "c9_params": {
                "rot_weight": 1.0,
                "starter_weight": 0.7,
                "deep_weight": 0.7,
                "max_upscale": 1.65,
                "max_player_min": 39.0,
                "replacement_scale": 1.0,
            },
        },
        "ensemble_weights": {"p_ridge_6_dyn": w6, "ats_res_ridge": wr, "ats_l2_c02": wc},
        "pure_margin_6": {
            "features": list(PURE_CORE_6),
            "scaler_mean": [float(x) for x in sc6.mean_],
            "scaler_scale": [float(x) for x in sc6.scale_],
            "coef": [float(x) for x in r6.coef_],
            "intercept": float(r6.intercept_),
            "alpha": float(r6.alpha_),
        },
        "pure_margin_full": {
            "features": list(PURE_FULL_FEATS),
            "scaler_mean": [float(x) for x in scF.mean_],
            "scaler_scale": [float(x) for x in scF.scale_],
            "coef": [float(x) for x in rF.coef_],
            "intercept": float(rF.intercept_),
            "alpha": float(rF.alpha_),
        },
        "volatility_model": {
            "features": list(SIGMA_FEATS),
            "scaler_mean": [float(x) for x in sc_sig.mean_],
            "scaler_scale": [float(x) for x in sc_sig.scale_],
            "coef": [float(x) for x in sig_ridge.coef_],
            "intercept": float(sig_ridge.intercept_),
            "scale": float(sig_scale),
            "min_sigma": 11.5,
            "max_sigma": 17.5,
        },
        "ats_models": {
            "features": list(ALL_ATS_NAMES),
            "scaler_mean": [float(x) for x in sc_ats.mean_],
            "scaler_scale": [float(x) for x in sc_ats.scale_],
            "res_ridge": {
                "coef": [float(x) for x in res_ridge.coef_],
                "intercept": float(res_ridge.intercept_),
                "alpha": float(res_ridge.alpha_),
            },
            "l2_c02": {
                "c": 0.02,
                "coef": [float(x) for x in lr_02.coef_[0]],
                "intercept": float(lr_02.intercept_[0]),
            },
        },
        "evaluation_summary": {
            "margin_accuracy": margin_table,
            "ats_coverage": {"Val": val_cov, "Holdout26": h26_cov, "S27": s27_cov},
            "s27_pm_execution": pm_summary,
            "bootstrap_vs_v12": boot_vs_v12,
            "bootstrap_vs_v10": boot_vs_v10,
        },
    }
    artifact_payload["artifact_hash"] = compute_artifact_hash(artifact_payload)
    ARTIFACT_PATH.write_text(json.dumps(artifact_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    (OUT_DIR / "summary.json").write_text(
        json.dumps(artifact_payload["evaluation_summary"], indent=2) + "\n", encoding="utf-8"
    )
    s27_preds = {
        str(r["event_id"]): {
            "p_blend_margin": float(m_s27["P_blend"][i]),
            "sig_dyn": float(ss27["sig_dyn"][i]),
            "P_ridge_6_dyn": float(ss27["P_ridge_6_dyn"][i]),
            "ATS_Res_Ridge": float(ss27["ATS_Res_Ridge"][i]),
            "ATS_L2_C02": float(ss27["ATS_L2_C02"][i]),
            "nba-spread-v13": float(ss27["nba-spread-v13"][i]),
        }
        for i, r in enumerate(s27_pm)
    }
    (OUT_DIR / "s27_model_preds.json").write_text(json.dumps(s27_preds, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {ARTIFACT_PATH} (hash={artifact_payload['artifact_hash']})")
    print(f"Saved {OUT_DIR / 'REPORT.md'} and {OUT_DIR / 'WINDOW_COMPARISON.md'}")


if __name__ == "__main__":
    main()
