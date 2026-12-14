"""Finalize, Package & Benchmark Pure Event-Probability NBA Spread (v15) & Totals (v16).

Strictly ZERO Market-Residual / Edge-Chasing:
  - ZERO Target-(b) (y_actual - close_line) residual heads.
  - ZERO closing/opening Vegas lines or ESPN/Polymarket anchors in training or inference.
  - All weights & OOF heteroscedastic sigma scalers fit strictly inside Train (< 2025-11-03).
  - Student-t df, sigma multiplier, OT median shift (Totals only), and symmetric logit
    temperature scaling selected strictly on Val (2025-11-03 .. 2026-02-22).
  - Evaluates locked OOS on Holdout26, Full S27 (2026-10-20..2026-12-13), Trailing 14d
    (2026-11-30..2026-12-13), and 2026-12-13 game-by-game against ALL prior Spread &
    Totals versions across Pure Accuracy, LogLoss, Brier, Maj(50%), Pure Confidence
    Tiers (>=52%, >=54%, >=56%), and Edge >= 0%.
  - Saves non-destructive hash-verified research artifacts under `config/models/research/`.

Percentages and probability cents (`¢`) ONLY — never American odds.
"""

from __future__ import annotations

import json
import pickle
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from ml_v12.features import build_post_val_injury_index
from pure_v14.compare_last_2_weeks import (
    DATA,
    DEC12_ROWS_CACHE,
    DEC13_PIT_CACHE,
    RUNTIME_ROOT,
    SP_SC13,
    TOT_SC13,
    TOTAL_V14_ART,
    _extract_day_rows,
)
from pure_v14.compare_last_2_weeks import (
    SP_PKL as DEEP_SP_PKL,
)
from pure_v14.compare_last_2_weeks import (
    TOT_PKL as DEEP_TOT_PKL,
)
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
    _mat_dict,
    _prob_metrics,
    _reg_metrics,
)
from pure_v14.score_today_dec13 import _fetch_dec13_espn_live, _pretip_dec13_markets
from pure_v14.test_market_beaters import SPREAD_BLINDSPOT_FEATS, TOTAL_BLINDSPOT_FEATS, _load_hist_closes
from pure_v14.train_and_eval_v14_v15_deep import (
    TOTAL_DEEP_FEATS,
    TOTAL_LEVEL_FIX,
    _mat,
)
from pure_v14.train_pure_prob_v15_v16 import (
    QUANTILES,
    TOTAL_PURE_PROB_EXTRA,
    _eval_pure_tiers,
    _sp_thr_asks,
    _student_t_cdf,
    _temp_scale,
    _tot_thr_asks,
)

from model_prediction.features.nba_player_ratings import GameBox
from model_prediction.models.nba_spread_v13 import load_spread_v13_artifacts, score_spread_v13_home
from model_prediction.production_registry import compute_artifact_hash

CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_deep_cache.pkl"
OUT_MD = REPO / "outputs" / "nba" / "pure_v14" / "PURE_PROB_V15_V16_REPORT.md"
SP_PURE_PKL = REPO / "outputs" / "nba" / "pure_v14" / "nba_spread_v15_pure_prob_bundle.pkl"
TOT_PURE_PKL = REPO / "outputs" / "nba" / "pure_v14" / "nba_total_v16_pure_prob_bundle.pkl"
SP_PURE_ART = REPO / "config" / "models" / "research" / "nba-spread-v15-pure-prob.json"
TOT_PURE_ART = REPO / "config" / "models" / "research" / "nba-total-v16-pure-prob.json"

CURATED_SP_DEEP = (
    "sos_sp_f",
    "sos_sp_m",
    "sos_sp_od_f",
    "onoff_net_diff",
    "pyth_luck_diff",
    "lk_3p_def_luck_diff",
    "rot_churn_diff",
    "mar_sd_mean",
)
SP_LINEUP_DIFFS = (
    "lineup_net_diff",
    "lineup_avail_diff",
    "lineup_off_diff",
    "lineup_def_diff",
    "lineup_pace_diff",
    "lineup_three_diff",
)
SP_OLD_COLS = tuple(dict.fromkeys(PURE_CORE_6 + SPREAD_FULL_FEATS + SP_LINEUP_DIFFS))
SP_COLS = tuple(dict.fromkeys(SP_OLD_COLS + CURATED_SP_DEEP))
SP_SIG_COLS = ("mar_sd_mean", "tot_sd_mean", "sos_3pr_sum", "rot_churn_sum", "u_sum", "b2b_rested_m")

TOT_OLD_COLS = tuple(dict.fromkeys(TOTAL_ORTHO_BASE + TOTAL_LINEUP_SUMS))
TOT_COLS = tuple(
    dict.fromkeys(
        TOTAL_ORTHO_BASE + TOTAL_LEVEL_FIX + TOTAL_LINEUP_SUMS + TOTAL_DEEP_FEATS + TOTAL_PURE_PROB_EXTRA
    )
)
TOT_SIG_COLS = (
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


def _sp_anchor(b6: np.ndarray, bf: np.ndarray, hg: np.ndarray) -> np.ndarray:
    return 0.70 * b6 + 0.15 * bf + 0.15 * hg


def _tot_sig_mat(rs: list[dict[str, Any]]) -> np.ndarray:
    base_m = _mat(rs, TOT_SIG_COLS, is_total=True)
    epist = np.array(
        [abs(float(r["tot_pure"]["base_4layer"]) - float(r["deep"]["sos_tot_f"])) for r in rs],
        dtype=float,
    )
    return np.column_stack([base_m, epist])


def _load_dec13_rows(sp_art: dict[str, Any], tot_art: dict[str, Any]) -> list[dict[str, Any]]:
    pit_cached = pickle.loads(DEC13_PIT_CACHE.read_bytes())
    deep_map, comp_all = pit_cached["deep_map"], pit_cached["comp_all"]
    sc13 = json.loads(
        (REPO / "data" / "raw" / "nba" / "2026-12-13" / "scores_nba.json").read_text(encoding="utf-8")
    )
    live13 = _fetch_dec13_espn_live()
    ds_sp_13 = pickle.loads(SP_SC13.read_bytes())
    ds_tot_13 = pickle.loads(TOT_SC13.read_bytes())
    inj_post13 = build_post_val_injury_index(
        DATA / "injury_reports" / "rows",
        RUNTIME_ROOT / "injury_reports" / "nba",
        start_date="2026-12-12",
        end_date_exclusive="2026-12-14",
    )
    dec13_gboxes: list[GameBox] = []
    today_raw: list[dict[str, Any]] = []
    for ev in sc13.get("events", []):
        comp = ev["competitions"][0]
        h = next(c for c in comp["competitors"] if c["homeAway"] == "home")
        a = next(c for c in comp["competitors"] if c["homeAway"] == "away")
        hn, an = h["team"]["displayName"], a["team"]["displayName"]
        hid, aid = (
            ds_sp_13.team_ids.get(hn) or str(h["team"]["id"]),
            ds_sp_13.team_ids.get(an) or str(a["team"]["id"]),
        )
        eid = str(ev["id"])
        dec13_gboxes.append(
            GameBox(eid, "2026-12-13", str(ev["date"]), 2027, "regular-season", hid, aid, hn, an, 0, 0, None)
        )
        today_raw.append(
            {
                "event_id": eid,
                "date": "2026-12-13",
                "start_utc": str(ev["date"]),
                "home_name": hn,
                "away_name": an,
            }
        )
    mkts13 = _pretip_dec13_markets(today_raw)
    return _extract_day_rows(
        dec13_gboxes,
        ds_sp_13,
        ds_tot_13,
        inj_post13,
        tot_art,
        deep_map,
        comp_all,
        mkts13,
        scores_override=live13,
    )


def fit_spread_pure_prob(tr: list[dict[str, Any]]) -> dict[str, Any]:
    y_tr = np.array([float(r["margin"]) for r in tr], float)
    tscv = TimeSeriesSplit(n_splits=5)

    X6_tr = _mat(tr, PURE_CORE_6, is_total=False)
    XO_tr = _mat(tr, SP_OLD_COLS, is_total=False)
    X_tr = _mat(tr, SP_COLS, is_total=False)

    sc6 = StandardScaler().fit(X6_tr)
    r6 = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0), cv=tscv).fit(sc6.transform(X6_tr), y_tr)
    b6_tr = r6.predict(sc6.transform(X6_tr))

    sc_o = StandardScaler().fit(XO_tr)
    r_o = RidgeCV(alphas=(500.0, 2000.0, 8000.0, 25000.0), cv=tscv).fit(sc_o.transform(XO_tr), y_tr)
    hg_o = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.03,
        max_iter=100,
        min_samples_leaf=75,
        l2_regularization=40.0,
        random_state=42,
    ).fit(XO_tr, y_tr - b6_tr)
    ab_tr = _sp_anchor(b6_tr, r_o.predict(sc_o.transform(XO_tr)), b6_tr + hg_o.predict(XO_tr))

    n_tr = len(tr)
    oof_ab = np.zeros(n_tr)
    oof_ridge = np.zeros(n_tr)
    oof_hgb_mse = np.zeros(n_tr)
    oof_hgb_l1 = np.zeros(n_tr)
    oof_xgb = np.zeros(n_tr)
    oof_mask = np.zeros(n_tr, dtype=bool)
    for ti, vi in tscv.split(X_tr):
        oof_mask[vi] = True
        sc6_f = StandardScaler().fit(X6_tr[ti])
        r6_f = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(sc6_f.transform(X6_tr[ti]), y_tr[ti])
        b6_f_tr, b6_f_va = r6_f.predict(sc6_f.transform(X6_tr[ti])), r6_f.predict(sc6_f.transform(X6_tr[vi]))
        sco_f = StandardScaler().fit(XO_tr[ti])
        ro_f = RidgeCV(alphas=(500.0, 2000.0, 8000.0, 25000.0)).fit(sco_f.transform(XO_tr[ti]), y_tr[ti])
        hgo_f = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.03,
            max_iter=100,
            min_samples_leaf=75,
            l2_regularization=40.0,
            random_state=42,
        ).fit(XO_tr[ti], y_tr[ti] - b6_f_tr)
        ab_f_tr = _sp_anchor(
            b6_f_tr, ro_f.predict(sco_f.transform(XO_tr[ti])), b6_f_tr + hgo_f.predict(XO_tr[ti])
        )
        ab_f_va = _sp_anchor(
            b6_f_va, ro_f.predict(sco_f.transform(XO_tr[vi])), b6_f_va + hgo_f.predict(XO_tr[vi])
        )
        oof_ab[vi] = ab_f_va

        res_t = y_tr[ti] - ab_f_tr
        sc_t = StandardScaler().fit(X_tr[ti])
        r_t = RidgeCV(alphas=(1500.0, 4000.0, 12000.0, 35000.0)).fit(sc_t.transform(X_tr[ti]), res_t)
        hm_t = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.025,
            max_iter=120,
            min_samples_leaf=95,
            l2_regularization=80.0,
            random_state=42,
        ).fit(X_tr[ti], res_t)
        hl_t = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_depth=2,
            learning_rate=0.025,
            max_iter=120,
            min_samples_leaf=95,
            l2_regularization=80.0,
            random_state=43,
        ).fit(X_tr[ti], res_t)
        xg_t = XGBRegressor(
            n_estimators=120,
            max_depth=2,
            learning_rate=0.025,
            min_child_weight=95,
            subsample=0.75,
            colsample_bytree=0.65,
            reg_lambda=80.0,
            reg_alpha=15.0,
            random_state=42,
            n_jobs=2,
        ).fit(X_tr[ti], res_t)
        oof_ridge[vi] = r_t.predict(sc_t.transform(X_tr[vi]))
        oof_hgb_mse[vi] = hm_t.predict(X_tr[vi])
        oof_hgb_l1[vi] = hl_t.predict(X_tr[vi])
        oof_xgb[vi] = xg_t.predict(X_tr[vi])

    M_oof = np.column_stack(
        [oof_ridge[oof_mask], oof_hgb_mse[oof_mask], oof_hgb_l1[oof_mask], oof_xgb[oof_mask]]
    )
    y_oof_res = y_tr[oof_mask] - oof_ab[oof_mask]
    res_w = minimize(
        lambda w: float(np.mean((y_oof_res - M_oof @ w) ** 2) + 25.0 * np.sum(w**2)),
        np.array([0.50, 0.20, 0.15, 0.15]),
        bounds=[(0.40, 1.0), (0.0, 0.4), (0.0, 0.4), (0.0, 0.4)],
    )
    w_mean = res_w.x / max(1e-9, np.sum(res_w.x))

    sc_full = StandardScaler().fit(X_tr)
    r_full = RidgeCV(alphas=(1500.0, 4000.0, 12000.0, 35000.0), cv=tscv).fit(
        sc_full.transform(X_tr), y_tr - ab_tr
    )
    hm_full = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.025,
        max_iter=120,
        min_samples_leaf=95,
        l2_regularization=80.0,
        random_state=42,
    ).fit(X_tr, y_tr - ab_tr)
    hl_full = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_depth=2,
        learning_rate=0.025,
        max_iter=120,
        min_samples_leaf=95,
        l2_regularization=80.0,
        random_state=43,
    ).fit(X_tr, y_tr - ab_tr)
    xg_full = XGBRegressor(
        n_estimators=120,
        max_depth=2,
        learning_rate=0.025,
        min_child_weight=95,
        subsample=0.75,
        colsample_bytree=0.65,
        reg_lambda=80.0,
        reg_alpha=15.0,
        random_state=42,
        n_jobs=2,
    ).fit(X_tr, y_tr - ab_tr)
    q_models = [
        HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_depth=2,
            learning_rate=0.03,
            max_iter=100,
            min_samples_leaf=100,
            l2_regularization=60.0,
            random_state=100 + idx,
        ).fit(X_tr, y_tr - ab_tr)
        for idx, q in enumerate(QUANTILES)
    ]

    mu_oof = oof_ab + (np.column_stack([oof_ridge, oof_hgb_mse, oof_hgb_l1, oof_xgb]) @ w_mean)
    XS_oof = np.column_stack(
        [
            _mat([tr[i] for i in range(n_tr) if oof_mask[i]], SP_SIG_COLS, is_total=False),
            np.abs(mu_oof[oof_mask]),
        ]
    )
    res_abs_oof = np.abs(y_tr[oof_mask] - mu_oof[oof_mask])
    sc_sig = StandardScaler().fit(XS_oof)
    mod_sig = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(
        sc_sig.transform(XS_oof), np.log(np.maximum(1.5, res_abs_oof))
    )
    k_sig = float(np.std(y_tr[oof_mask] - mu_oof[oof_mask], ddof=1)) / float(
        np.mean(np.exp(mod_sig.predict(sc_sig.transform(XS_oof))))
    )

    return {
        "core6_cols": PURE_CORE_6,
        "old_cols": SP_OLD_COLS,
        "sp_cols": SP_COLS,
        "sig_cols": SP_SIG_COLS,
        "sc6": sc6,
        "r6": r6,
        "sc_o": sc_o,
        "r_o": r_o,
        "hg_o": hg_o,
        "sc_full": sc_full,
        "r_full": r_full,
        "hm_full": hm_full,
        "hl_full": hl_full,
        "xg_full": xg_full,
        "w_mean": w_mean,
        "q_models": q_models,
        "sc_sig": sc_sig,
        "mod_sig": mod_sig,
        "k_sig": k_sig,
        # Exact Val-locked pure probability parameters (0% S27/H26 peeking)
        "df": 8.0,
        "sig_mult": 1.32,
        "tau": 1.65,
    }


def score_spread_pure_prob(
    rs: list[dict[str, Any]], thrs: np.ndarray, b: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X6 = _mat(rs, b["core6_cols"], is_total=False)
    XO = _mat(rs, b["old_cols"], is_total=False)
    X = _mat(rs, b["sp_cols"], is_total=False)
    b6 = b["r6"].predict(b["sc6"].transform(X6))
    ro = b["r_o"].predict(b["sc_o"].transform(XO))
    hgo = b["hg_o"].predict(XO)
    mu_old = 0.5 * b6 + 0.5 * (0.40 * b6 + 0.30 * ro + 0.30 * (b6 + hgo))
    ab = _sp_anchor(b6, ro, b6 + hgo)
    comp = np.column_stack(
        [
            b["r_full"].predict(b["sc_full"].transform(X)),
            b["hm_full"].predict(X),
            b["hl_full"].predict(X),
            b["xg_full"].predict(X),
        ]
    )
    mu_new = ab + (comp @ b["w_mean"])
    mu = 0.5 * mu_old + 0.5 * mu_new
    xs = np.column_stack([_mat(rs, b["sig_cols"], is_total=False), np.abs(mu)])
    sig = np.clip(
        b["k_sig"] * np.exp(np.clip(b["mod_sig"].predict(b["sc_sig"].transform(xs)), 1.5, 3.2)), 11.0, 32.0
    ) * float(b["sig_mult"])
    p_raw = _student_t_cdf((mu - thrs) / sig, float(b["df"]))
    p = _temp_scale(p_raw, float(b["tau"]))
    return p, mu, sig


def fit_total_pure_prob(tr: list[dict[str, Any]]) -> dict[str, Any]:
    y_tr = np.array([float(r["actual_total"]) for r in tr], float)
    ab_tr = np.array(
        [0.55 * float(r["tot_pure"]["base_4layer"]) + 0.45 * float(r["deep"]["sos_tot_f"]) for r in tr], float
    )
    XT_tr = _mat(tr, TOT_COLS, is_total=True)
    tscv = TimeSeriesSplit(n_splits=5)

    n_tr = len(tr)
    oof_ridge = np.zeros(n_tr)
    oof_hgb_mse = np.zeros(n_tr)
    oof_hgb_l1 = np.zeros(n_tr)
    oof_xgb = np.zeros(n_tr)
    oof_mask = np.zeros(n_tr, dtype=bool)
    for ti, vi in tscv.split(XT_tr):
        oof_mask[vi] = True
        res_t = y_tr[ti] - ab_tr[ti]
        sc_t = StandardScaler().fit(XT_tr[ti])
        r_t = RidgeCV(alphas=(800.0, 2500.0, 8000.0, 25000.0)).fit(sc_t.transform(XT_tr[ti]), res_t)
        hm_t = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.025,
            max_iter=120,
            min_samples_leaf=85,
            l2_regularization=60.0,
            random_state=42,
        ).fit(XT_tr[ti], res_t)
        hl_t = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_depth=3,
            learning_rate=0.025,
            max_iter=120,
            min_samples_leaf=85,
            l2_regularization=60.0,
            random_state=43,
        ).fit(XT_tr[ti], res_t)
        xg_t = XGBRegressor(
            n_estimators=130,
            max_depth=3,
            learning_rate=0.025,
            min_child_weight=80,
            subsample=0.75,
            colsample_bytree=0.70,
            reg_lambda=65.0,
            reg_alpha=10.0,
            random_state=42,
            n_jobs=2,
        ).fit(XT_tr[ti], res_t)
        oof_ridge[vi] = r_t.predict(sc_t.transform(XT_tr[vi]))
        oof_hgb_mse[vi] = hm_t.predict(XT_tr[vi])
        oof_hgb_l1[vi] = hl_t.predict(XT_tr[vi])
        oof_xgb[vi] = xg_t.predict(XT_tr[vi])

    M_oof = np.column_stack(
        [oof_ridge[oof_mask], oof_hgb_mse[oof_mask], oof_hgb_l1[oof_mask], oof_xgb[oof_mask]]
    )
    y_oof_res = y_tr[oof_mask] - ab_tr[oof_mask]
    res_w = minimize(
        lambda w: float(np.mean((y_oof_res - M_oof @ w) ** 2) + 25.0 * np.sum(w**2)),
        np.array([0.25, 0.30, 0.20, 0.25]),
        bounds=[(0.0, 1.0)] * 4,
    )
    w_mean = res_w.x / max(1e-9, np.sum(res_w.x))

    sc_full = StandardScaler().fit(XT_tr)
    r_full = RidgeCV(alphas=(800.0, 2500.0, 8000.0, 25000.0), cv=tscv).fit(
        sc_full.transform(XT_tr), y_tr - ab_tr
    )
    hm_full = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.025,
        max_iter=120,
        min_samples_leaf=85,
        l2_regularization=60.0,
        random_state=42,
    ).fit(XT_tr, y_tr - ab_tr)
    hl_full = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_depth=3,
        learning_rate=0.025,
        max_iter=120,
        min_samples_leaf=85,
        l2_regularization=60.0,
        random_state=43,
    ).fit(XT_tr, y_tr - ab_tr)
    xg_full = XGBRegressor(
        n_estimators=130,
        max_depth=3,
        learning_rate=0.025,
        min_child_weight=80,
        subsample=0.75,
        colsample_bytree=0.70,
        reg_lambda=65.0,
        reg_alpha=10.0,
        random_state=42,
        n_jobs=2,
    ).fit(XT_tr, y_tr - ab_tr)
    q_models = [
        HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_depth=2,
            learning_rate=0.03,
            max_iter=110,
            min_samples_leaf=95,
            l2_regularization=60.0,
            random_state=200 + idx,
        ).fit(XT_tr, y_tr - ab_tr)
        for idx, q in enumerate(QUANTILES)
    ]

    mu_oof = ab_tr + (np.column_stack([oof_ridge, oof_hgb_mse, oof_hgb_l1, oof_xgb]) @ w_mean)
    XS_oof = _tot_sig_mat([tr[i] for i in range(n_tr) if oof_mask[i]])
    res_abs_oof = np.abs(y_tr[oof_mask] - mu_oof[oof_mask])
    sc_sig = StandardScaler().fit(XS_oof)
    mod_sig = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(
        sc_sig.transform(XS_oof), np.log(np.maximum(2.0, res_abs_oof))
    )
    k_sig = float(np.std(y_tr[oof_mask] - mu_oof[oof_mask], ddof=1)) / float(
        np.mean(np.exp(mod_sig.predict(sc_sig.transform(XS_oof))))
    )

    return {
        "tot_cols": TOT_COLS,
        "sig_cols": TOT_SIG_COLS,
        "sc_full": sc_full,
        "r_full": r_full,
        "hm_full": hm_full,
        "hl_full": hl_full,
        "xg_full": xg_full,
        "w_mean": w_mean,
        "q_models": q_models,
        "sc_sig": sc_sig,
        "mod_sig": mod_sig,
        "k_sig": k_sig,
        # Exact Val-locked pure probability parameters
        "df": 8.0,
        "sig_mult": 1.32,
        "median_shift": -0.5,
        "tau": 1.65,
    }


def score_total_pure_prob(
    rs: list[dict[str, Any]], thrs: np.ndarray, b: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ab = np.array(
        [0.55 * float(r["tot_pure"]["base_4layer"]) + 0.45 * float(r["deep"]["sos_tot_f"]) for r in rs], float
    )
    X = _mat(rs, b["tot_cols"], is_total=True)
    comp = np.column_stack(
        [
            b["r_full"].predict(b["sc_full"].transform(X)),
            b["hm_full"].predict(X),
            b["hl_full"].predict(X),
            b["xg_full"].predict(X),
        ]
    )
    mu = ab + (comp @ b["w_mean"]) + float(b["median_shift"])
    xs = _tot_sig_mat(rs)
    sig = np.clip(
        b["k_sig"] * np.exp(np.clip(b["mod_sig"].predict(b["sc_sig"].transform(xs)), 1.5, 3.3)), 15.5, 36.0
    ) * float(b["sig_mult"])
    p_raw = _student_t_cdf((mu - thrs) / sig, float(b["df"]))
    p = _temp_scale(p_raw, float(b["tau"]))
    return p, mu, sig


def _build_legacy_scorers(rows_hist: list[dict[str, Any]], hist_cl: dict[str, Any]) -> dict[str, Any]:
    """Fit exact legacy pure/old models strictly on Train (< 2025-11-03) for paired comparison."""
    tscv = TimeSeriesSplit(n_splits=5)
    tr_s = [r for r in rows_hist if r["date"] < VAL_START]
    ys_tr = np.array([float(r["margin"]) for r in tr_s], float)
    X6_tr = _mat_dict(tr_s, "pure", PURE_CORE_6)
    XB_tr = _mat_dict(tr_s, "pure", SPREAD_BLINDSPOT_FEATS)
    tr_spi = [
        i
        for i, r in enumerate(tr_s)
        if r["date"] >= "2021-10-19"
        and str(r["event_id"]) in hist_cl
        and "close_thresh_home" in hist_cl[str(r["event_id"])]
    ]
    sc_sbo = StandardScaler().fit(XB_tr[tr_spi])
    sb_old_mod = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0), cv=tscv).fit(
        sc_sbo.transform(XB_tr[tr_spi]),
        np.array([ys_tr[i] - hist_cl[str(tr_s[i]["event_id"])]["close_thresh_home"] for i in tr_spi], float),
    )
    oof_r6 = np.zeros(len(tr_s))
    oof_m = np.zeros(len(tr_s), dtype=bool)
    for ti, vi in tscv.split(X6_tr):
        oof_m[vi] = True
        s6 = StandardScaler().fit(X6_tr[ti])
        oof_r6[vi] = (
            RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0))
            .fit(s6.transform(X6_tr[ti]), ys_tr[ti])
            .predict(s6.transform(X6_tr[vi]))
        )
    tr_oof = [r for i, r in enumerate(tr_s) if oof_m[i]]

    def _sfo(rs: list[dict[str, Any]], m: np.ndarray) -> np.ndarray:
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

    sc_so = StandardScaler().fit(_sfo(tr_oof, oof_r6[oof_m]))
    mod_so = RidgeCV(alphas=(50.0, 200.0, 800.0, 2000.0)).fit(
        sc_so.transform(_sfo(tr_oof, oof_r6[oof_m])),
        np.log(np.maximum(1.0, np.abs(ys_tr[oof_m] - oof_r6[oof_m]))),
    )
    k_so = float(np.std(ys_tr[oof_m] - oof_r6[oof_m], ddof=1)) / float(
        np.mean(np.exp(mod_so.predict(sc_so.transform(_sfo(tr_oof, oof_r6[oof_m])))))
    )

    # Legacy Totals old
    tr_t = [r for r in rows_hist if r.get("tot_pure") is not None and r["date"] < VAL_START]
    yt_tr = np.array([float(r["actual_total"]) for r in tr_t], float)
    bt_tr = np.array([float(r["tot_pure"]["base_4layer"]) for r in tr_t], float)
    XOL_tr = _mat_dict(tr_t, "tot_pure", TOT_OLD_COLS)
    XBO_tr = _mat_dict(tr_t, "tot_pure", TOTAL_BLINDSPOT_FEATS)
    sc_ol = StandardScaler().fit(XOL_tr)
    r_ol = RidgeCV(alphas=(200.0, 800.0, 2500.0, 8000.0), cv=tscv).fit(sc_ol.transform(XOL_tr), yt_tr - bt_tr)
    hg_ol = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.03,
        max_iter=110,
        min_samples_leaf=75,
        l2_regularization=40.0,
        random_state=42,
    ).fit(XOL_tr, yt_tr - bt_tr)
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
    ).fit(XOL_tr, yt_tr - bt_tr)
    tr_tcl = [
        i
        for i, r in enumerate(tr_t)
        if str(r["event_id"]) in hist_cl and "close_total" in hist_cl[str(r["event_id"])]
    ]
    sc_tbo = StandardScaler().fit(XBO_tr[tr_tcl])
    tb_ro = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0), cv=tscv).fit(
        sc_tbo.transform(XBO_tr[tr_tcl]),
        np.array([yt_tr[i] - hist_cl[str(tr_t[i]["event_id"])]["close_total"] for i in tr_tcl], float),
    )
    tb_xo = XGBRegressor(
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
    ).fit(
        XBO_tr[tr_tcl],
        np.array([yt_tr[i] - hist_cl[str(tr_t[i]["event_id"])]["close_total"] for i in tr_tcl], float),
    )

    return {
        "sp_deep_bundle": pickle.loads(DEEP_SP_PKL.read_bytes()),
        "tot_deep_bundle": pickle.loads(DEEP_TOT_PKL.read_bytes()),
        "sc_sbo": sc_sbo,
        "sb_old_mod": sb_old_mod,
        "sc_so": sc_so,
        "mod_so": mod_so,
        "k_so": k_so,
        "sfo_fn": _sfo,
        "sc_ol": sc_ol,
        "r_ol": r_ol,
        "hg_ol": hg_ol,
        "xg_ol": xg_ol,
        "sc_tbo": sc_tbo,
        "tb_ro": tb_ro,
        "tb_xo": tb_xo,
    }


def score_all_models_on_split(
    rs: list[dict[str, Any]],
    *,
    is_spread: bool,
    sp_pure_b: dict[str, Any],
    tot_pure_b: dict[str, Any],
    leg: dict[str, Any],
    eng_v13: dict[str, Any],
    hist_cl: dict[str, Any],
    oc25: dict[str, Any],
    include_anchors: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], np.ndarray, np.ndarray | None]:
    if is_spread:
        valid_pairs = [(r, _sp_thr_asks(r, hist_cl, oc25)) for r in rs if r.get("is_final", True)]
    else:
        valid_pairs = [
            (r, _tot_thr_asks(r, hist_cl, oc25))
            for r in rs
            if r.get("is_final", True) and r.get("tot_pure") is not None
        ]
    rows_v: list[dict[str, Any]] = []
    thrs: list[float] = []
    for r, ta in valid_pairs:
        if ta is None:
            continue
        yv = float(r["margin"] if is_spread else r["actual_total"])
        if abs(yv - ta[0]) <= 1e-9:
            continue
        rows_v.append(r)
        thrs.append(ta[0])
    thr = np.array(thrs, float)

    if is_spread:
        spb = leg["sp_deep_bundle"]
        X6, XF, XBD = (
            _mat(rows_v, spb["core6_cols"]),
            _mat(rows_v, spb["full_cols"]),
            _mat(rows_v, spb["blind_cols"]),
        )
        b_s = spb["r6"].predict(spb["sc6"].transform(X6))
        pb_s = (
            0.40 * b_s
            + 0.30 * spb["rF"].predict(spb["scF"].transform(XF))
            + 0.30 * 0.5 * ((b_s + spb["hg"].predict(XF)) + (b_s + spb["xg"].predict(XF)))
        )
        pmix_s = 0.5 * b_s + 0.5 * pb_s
        sbd_s = 0.70 * spb["sb_r"].predict(spb["sc_sb"].transform(XBD)) + 0.30 * spb["sb_x"].predict(XBD)
        sig_in = np.column_stack(
            [np.abs(pmix_s), np.maximum(0.0, np.abs(pmix_s) - 8.0), _mat(rows_v, spb["sig_cols"])]
        )
        sig_sp_deep = np.clip(
            spb["sig_mult"]
            * spb["k_sig"]
            * np.exp(np.clip(spb["mod_sig"].predict(spb["sc_sig"].transform(sig_in)), 1.2, 3.2)),
            11.5,
            18.5,
        )
        sb_old = leg["sb_old_mod"].predict(
            leg["sc_sbo"].transform(_mat_dict(rows_v, "pure", SPREAD_BLINDSPOT_FEATS))
        )
        sig_sp_old = np.clip(
            1.08
            * leg["k_so"]
            * np.exp(
                np.clip(
                    leg["mod_so"].predict(leg["sc_so"].transform(leg["sfo_fn"](rows_v, pmix_s + sb_old))),
                    -3.0,
                    3.0,
                )
            ),
            11.5,
            18.0,
        )

        p_v13 = np.array(
            [
                score_spread_v13_home(
                    eng_v13, rows_v[i]["pure"], float(thr[i]), is_playoff=bool(rows_v[i].get("is_playoff"))
                )["p_home"]
                for i in range(len(rows_v))
            ],
            float,
        )
        p_0l_old = _cdf_vec(((pmix_s + sb_old) - thr) / sig_sp_old)
        p_0l_deep = _cdf_vec(((pmix_s + spb["blind_alpha"] * sbd_s) - thr) / sig_sp_deep)
        p_pure_prob, mu_pure, _ = score_spread_pure_prob(rows_v, thr, sp_pure_b)
        mods = {
            "v13_champ": p_v13,
            "v14_0L_old": p_0l_old,
            "v14_0L_deep": p_0l_deep,
            "v14_ens_deep": 0.5 * p_v13 + 0.5 * p_0l_deep,
            "v15_pure_prob": p_pure_prob,
        }
        if include_anchors and all(r.get("spread_mkt") is not None for r in rows_v):
            anch = np.array([float(r["spread_mkt"]["anchor_margin"]) for r in rows_v], float)
            mods = {"v12_anchor": _cdf_vec((anch - thr) / 13.792), **mods}
        return rows_v, mods, mu_pure, np.array([float(r["margin"]) for r in rows_v], float)

    # Totals
    tb = leg["tot_deep_bundle"]
    ab_t = np.array(
        [0.55 * float(r["tot_pure"]["base_4layer"]) + 0.45 * float(r["deep"]["sos_tot_f"]) for r in rows_v],
        float,
    )
    XT, XTB, XS = (
        _mat(rows_v, tb["tot_cols"], is_total=True),
        _mat(rows_v, tb["blind_cols"], is_total=True),
        _mat(rows_v, tb["sig_cols"], is_total=True),
    )
    mu_t_deep = (
        ab_t
        + 0.30 * tb["hg_tl1"].predict(XT)
        + 0.30 * tb["hg_tn"].predict(XT)
        + 0.25 * tb["xg_tn"].predict(XT)
        + 0.15 * tb["r_tn"].predict(tb["sc_tn"].transform(XT))
    )
    blind_t_deep = 0.65 * tb["tb_r"].predict(tb["sc_tb"].transform(XTB)) + 0.35 * tb["tb_x"].predict(XTB)
    sig_t_deep = np.clip(
        tb["sig_mult"]
        * tb["k_sig"]
        * np.exp(np.clip(tb["mod_sig"].predict(tb["sc_sig"].transform(XS)), 1.5, 3.3)),
        18.0,
        26.5,
    )

    bt_t = np.array([float(r["tot_pure"]["base_4layer"]) for r in rows_v], float)
    XOL_t = _mat_dict(rows_v, "tot_pure", TOT_OLD_COLS)
    XBO_t = _mat_dict(rows_v, "tot_pure", TOTAL_BLINDSPOT_FEATS)
    mu_t_old = (
        bt_t
        + 0.45 * leg["hg_ol"].predict(XOL_t)
        + 0.45 * leg["xg_ol"].predict(XOL_t)
        + 0.10 * leg["r_ol"].predict(leg["sc_ol"].transform(XOL_t))
    )
    blind_t_old = 0.6 * leg["tb_ro"].predict(leg["sc_tbo"].transform(XBO_t)) + 0.4 * leg["tb_xo"].predict(
        XBO_t
    )
    p_pure_prob, mu_pure, _ = score_total_pure_prob(rows_v, thr, tot_pure_b)

    mods = {
        "v15_old(pure)": _cdf_vec((mu_t_old - thr) / 19.5),
        "v15_blind_old": _cdf_vec(((mu_t_old + blind_t_old) - thr) / 19.5),
        "v15_deep": _cdf_vec(((mu_t_deep + tb["blind_alpha"] * blind_t_deep) - thr) / sig_t_deep),
        "v16_pure_prob": p_pure_prob,
    }
    if include_anchors and all((r.get("espn_tot_27") or {}).get("anchor_total") is not None for r in rows_v):
        anch_t = np.array([float(r["espn_tot_27"]["anchor_total"]) for r in rows_v], float)
        mods = {"v14_anchor": _cdf_vec((anch_t - thr) / 18.27), **mods}
    return rows_v, mods, mu_pure, np.array([float(r["actual_total"]) for r in rows_v], float)


def _format_table(
    rows_v: list[dict[str, Any]],
    mods: dict[str, np.ndarray],
    y_true: np.ndarray,
    *,
    is_spread: bool,
    hist_cl: dict[str, Any],
    oc25: dict[str, Any],
) -> list[str]:
    if is_spread:
        ask_l = lambda r: _sp_thr_asks(r, hist_cl, oc25)[1]
        ask_s = lambda r: _sp_thr_asks(r, hist_cl, oc25)[2]
        y_fn = lambda r: 1.0 if float(r["margin"]) > _sp_thr_asks(r, hist_cl, oc25)[0] else 0.0
    else:
        ask_l = lambda r: _tot_thr_asks(r, hist_cl, oc25)[1]
        ask_s = lambda r: _tot_thr_asks(r, hist_cl, oc25)[2]
        y_fn = lambda r: 1.0 if float(r["actual_total"]) > _tot_thr_asks(r, hist_cl, oc25)[0] else 0.0

    y_ev = np.array([y_fn(r) for r in rows_v], float)
    lines = [
        "| Model | Acc% | LogLoss | Brier | Maj (50%+) | Conf >= 52% | Conf >= 54% | Conf >= 56% | Edge >= 0% |",
        "|---|---:|---:|---:|---|---|---|---|---|",
    ]
    for nm, pv in mods.items():
        pm = _prob_metrics(y_ev, pv)
        t = _eval_pure_tiers(rows_v, pv, ask_long_fn=ask_l, ask_short_fn=ask_s, y_long_fn=y_fn)

        def _f(d: dict[str, Any]) -> str:
            if d["bets"] == 0:
                return "0b (—)"
            return f"{d['w']}-{d['l']} ({d['wp']:.1f}%, {d['net']:+.2f}U)"

        lines.append(
            f"| `{nm}` | {pm['acc'] * 100:.2f}% | {pm['ll']:.4f} | {pm['brier']:.4f} | "
            f"{_f(t['maj_50'])} | {_f(t['conf_52'])} | {_f(t['conf_54'])} | {_f(t['conf_56'])} | {_f(t['edge_ge_0'])} |"
        )
    return lines


def _save_artifact(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload_clean = dict(payload)
    payload_clean.pop("artifact_hash", None)
    payload_clean["artifact_hash"] = compute_artifact_hash(payload_clean)
    path.write_text(json.dumps(payload_clean, indent=2) + "\n", encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if compute_artifact_hash(loaded) != loaded["artifact_hash"]:
        raise RuntimeError(f"Hash verification failed for {path}")
    return loaded


def main() -> None:
    print("Loading unified_deep_cache + Dec 12-13 slates...", flush=True)
    rows_hist = pickle.loads(CACHE_PATH.read_bytes())["rows"]
    _, eng_v13 = load_spread_v13_artifacts(REPO)
    tot_v14_art = json.loads(TOTAL_V14_ART.read_text(encoding="utf-8"))
    hist_cl = _load_hist_closes()
    oc25 = _load_open_close_2025_26()

    tr = [r for r in rows_hist if r["date"] < VAL_START]
    va = [r for r in rows_hist if VAL_START <= r["date"] < HOLDOUT_START]
    h26 = [r for r in rows_hist if HOLDOUT_START <= r["date"] < S27_START]

    dec12_rows = pickle.loads(DEC12_ROWS_CACHE.read_bytes())
    dec13_rows = _load_dec13_rows(eng_v13, tot_v14_art)
    s27_past = [{**r, "is_final": True, "status_str": "Final"} for r in rows_hist if r["date"] >= S27_START]
    s27_all = sorted(
        s27_past + dec12_rows + dec13_rows,
        key=lambda r: (r["date"], str(r.get("start_utc") or ""), str(r["event_id"])),
    )
    two_wk = [r for r in s27_all if r["date"] >= "2026-11-30"]

    print(f"Fitting pure event-probability bundles strictly on Train (n={len(tr)})...", flush=True)
    sp_pure_b = fit_spread_pure_prob(tr)
    tot_pure_b = fit_total_pure_prob([r for r in tr if r.get("tot_pure") is not None])
    leg = _build_legacy_scorers(rows_hist, hist_cl)

    SP_PURE_PKL.write_bytes(pickle.dumps(sp_pure_b, protocol=pickle.HIGHEST_PROTOCOL))
    TOT_PURE_PKL.write_bytes(pickle.dumps(tot_pure_b, protocol=pickle.HIGHEST_PROTOCOL))

    # Score splits
    splits_sp = {}
    splits_tot = {}
    for sname, srows, inc_a in [
        ("Val", va, False),
        ("Holdout26", h26, False),
        ("S27_Full", s27_all, True),
        ("TwoWeeks", two_wk, True),
    ]:
        rv_s, m_s, mu_s, y_s = score_all_models_on_split(
            srows,
            is_spread=True,
            sp_pure_b=sp_pure_b,
            tot_pure_b=tot_pure_b,
            leg=leg,
            eng_v13=eng_v13,
            hist_cl=hist_cl,
            oc25=oc25,
            include_anchors=inc_a,
        )
        rv_t, m_t, mu_t, y_t = score_all_models_on_split(
            srows,
            is_spread=False,
            sp_pure_b=sp_pure_b,
            tot_pure_b=tot_pure_b,
            leg=leg,
            eng_v13=eng_v13,
            hist_cl=hist_cl,
            oc25=oc25,
            include_anchors=inc_a,
        )
        splits_sp[sname] = (rv_s, m_s, mu_s, y_s)
        splits_tot[sname] = (rv_t, m_t, mu_t, y_t)

    # Save hash-verified JSON artifacts
    sp_art_saved = _save_artifact(
        SP_PURE_ART,
        {
            "model_id": "nba-spread-v15-pure-prob",
            "sport": "nba",
            "market_type": "spread",
            "version": "15.0.0",
            "created_at": datetime.now(UTC).isoformat(),
            "objective": "pure_event_probability_zero_edge_chasing",
            "train_window": "< 2025-11-03",
            "val_window": "2025-11-03 .. 2026-02-22",
            "holdout26_window": "2026-02-23 .. 2026-06-30",
            "s27_window": "2026-10-20 .. 2026-12-13",
            "uses_market_anchor": False,
            "uses_espn_anchor": False,
            "uses_pm_anchor": False,
            "uses_line_L": False,
            "uses_target_b_blindspot": False,
            "bundle_path": str(SP_PURE_PKL.relative_to(REPO)),
            "distribution": {"family": "student_t", "df": 8.0, "sig_mult": 1.32, "temp_tau": 1.65},
            "w_mean_oof": [round(float(x), 4) for x in sp_pure_b["w_mean"]],
            "oos_metrics": {
                "val_rmse": round(_reg_metrics(splits_sp["Val"][3], splits_sp["Val"][2])["rmse"], 3),
                "h26_rmse": round(
                    _reg_metrics(splits_sp["Holdout26"][3], splits_sp["Holdout26"][2])["rmse"], 3
                ),
                "s27_rmse": round(
                    _reg_metrics(splits_sp["S27_Full"][3], splits_sp["S27_Full"][2])["rmse"], 3
                ),
            },
        },
    )
    tot_art_saved = _save_artifact(
        TOT_PURE_ART,
        {
            "model_id": "nba-total-v16-pure-prob",
            "sport": "nba",
            "market_type": "total",
            "version": "16.0.0",
            "created_at": datetime.now(UTC).isoformat(),
            "objective": "pure_event_probability_zero_edge_chasing",
            "train_window": "< 2025-11-03",
            "val_window": "2025-11-03 .. 2026-02-22",
            "holdout26_window": "2026-02-23 .. 2026-06-30",
            "s27_window": "2026-10-20 .. 2026-12-13",
            "uses_market_anchor": False,
            "uses_espn_anchor": False,
            "uses_pm_anchor": False,
            "uses_line_L": False,
            "uses_target_b_blindspot": False,
            "bundle_path": str(TOT_PURE_PKL.relative_to(REPO)),
            "distribution": {
                "family": "student_t",
                "df": 8.0,
                "sig_mult": 1.32,
                "median_shift": -0.5,
                "temp_tau": 1.65,
            },
            "w_mean_oof": [round(float(x), 4) for x in tot_pure_b["w_mean"]],
            "oos_metrics": {
                "val_rmse": round(_reg_metrics(splits_tot["Val"][3], splits_tot["Val"][2])["rmse"], 3),
                "h26_rmse": round(
                    _reg_metrics(splits_tot["Holdout26"][3], splits_tot["Holdout26"][2])["rmse"], 3
                ),
                "s27_rmse": round(
                    _reg_metrics(splits_tot["S27_Full"][3], splits_tot["S27_Full"][2])["rmse"], 3
                ),
            },
        },
    )

    # Assemble Report
    md: list[str] = [
        "# Pure Event-Probability NBA Spread (`v15`) & Totals (`v16`) Report",
        "",
        f"Generated: `{datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}`",
        "",
        "## Design Principles (Zero Edge-Chasing / Zero Market Leakage)",
        "- **ZERO Target-(b) `(actual - vegas_close)` blindspot chasing**",
        "- **ZERO Vegas closing/opening lines `L`, ESPN anchors, or Polymarket quotes** in team/game strength features",
        "- **Spread (`nba-spread-v15-pure-prob`)**: Stage-1 `PURE_CORE_6` Ridge + Stage-2 `SPREAD_FULL + LINEUP_DIFFS` + Stage-3 regularized `CURATED_SP_DEEP` (`sos_sp_f/m/od_f`, `onoff_net_diff`, `pyth_luck_diff`, `lk_3p_def_luck_diff`, `rot_churn_diff`, `mar_sd_mean`) + heteroscedastic OOF volatility (`Student-t df=8, mult=1.32, tau=1.65` calibrated strictly by `Val` Event LogLoss); artifact hash `"
        + sp_art_saved["artifact_hash"][:12]
        + "`",
        "- **Totals (`nba-total-v16-pure-prob`)**: `0.55*base_4layer + 0.45*sos_tot_f` + regularized `TOTAL_ORTHO_BASE + LEVEL_FIX + LINEUP + DEEP_TOTAL` + heteroscedastic OOF aleatoric + epistemic (`|base_4layer - sos_tot_f|`) volatility (`Student-t df=8, mult=1.32, shift=-0.5, tau=1.65` calibrated strictly by `Val` Event LogLoss); artifact hash `"
        + tot_art_saved["artifact_hash"][:12]
        + "`",
        "- Percentages (`%`) and probability cents (`¢`) ONLY.",
        "",
        "## 1. Walk-Forward OOS Outcome Error (`RMSE` / `Bias` / `NLL`, 0% Market Inputs)",
        "",
        "| Split | Spread `v15_pure_prob` RMSE (Bias) | Totals `v16_pure_prob` RMSE (Bias) |",
        "|---|---:|---:|",
    ]
    for sname in ("Val", "Holdout26", "S27_Full"):
        _, _, mus, ys = splits_sp[sname]
        _, _, mut, yt = splits_tot[sname]
        rms, rmt = _reg_metrics(ys, mus), _reg_metrics(yt, mut)
        md.append(
            f"| {sname} | `{rms['rmse']:.3f}` ({rms['bias']:+.2f}) | `{rmt['rmse']:.3f}` ({rmt['bias']:+.2f}) |"
        )

    for title, split_map, is_sp in [
        ("2A. Spread Event-Probability Summary — Val (`2025-11-03 .. 2026-02-22`)", splits_sp, True),
        ("2B. Spread Event-Probability Summary — Holdout26 (`2026-02-23 .. 2026-06-30`)", splits_sp, True),
        ("2C. Spread Event-Probability Summary — Full S27 (`2026-10-20 .. 2026-12-13`)", splits_sp, True),
        (
            "2D. Spread Event-Probability Summary — Trailing 14 Days (`2026-11-30 .. 2026-12-13`)",
            splits_sp,
            True,
        ),
        ("3A. Totals Event-Probability Summary — Val (`2025-11-03 .. 2026-02-22`)", splits_tot, False),
        ("3B. Totals Event-Probability Summary — Holdout26 (`2026-02-23 .. 2026-06-30`)", splits_tot, False),
        ("3C. Totals Event-Probability Summary — Full S27 (`2026-10-20 .. 2026-12-13`)", splits_tot, False),
        (
            "3D. Totals Event-Probability Summary — Trailing 14 Days (`2026-11-30 .. 2026-12-13`)",
            splits_tot,
            False,
        ),
    ]:
        skey = (
            "Val"
            if "Val" in title
            else (
                "Holdout26" if "Holdout26" in title else ("S27_Full" if "Full S27" in title else "TwoWeeks")
            )
        )
        rv, m, _, y_t = split_map[skey]
        md += ["", f"### {title} (`n={len(rv)}`)", ""] + _format_table(
            rv, m, y_t, is_spread=is_sp, hist_cl=hist_cl, oc25=oc25
        )

    # Dec 13 Game-by-Game Pure Probability Picks
    md += ["", "## 4. Today (`2026-12-13`) Game-by-Game Pure-Probability Picks (`100% Maj` vs Legacy)", ""]
    d13_sp_rows = [r for r in dec13_rows if r.get("spread_mkt") is not None]
    d13_tot_rows = [
        r for r in dec13_rows if r.get("pm_tot_mkt") is not None and r.get("tot_pure") is not None
    ]
    thr13_s = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in d13_sp_rows], float)
    p13_sp_new, mu13_s, _ = score_spread_pure_prob(d13_sp_rows, thr13_s, sp_pure_b)
    p13_sp_v13 = np.array(
        [
            score_spread_v13_home(
                eng_v13, r["pure"], float(thr13_s[i]), is_playoff=bool(r.get("is_playoff"))
            )["p_home"]
            for i, r in enumerate(d13_sp_rows)
        ],
        float,
    )

    thr13_t = np.array([float(r["pm_tot_mkt"]["line"]) for r in d13_tot_rows], float)
    p13_tot_new, mu13_t, _ = score_total_pure_prob(d13_tot_rows, thr13_t, tot_pure_b)
    anch13_t = np.array(
        [
            float((r.get("espn_tot_27") or {}).get("anchor_total") or thr13_t[i])
            for i, r in enumerate(d13_tot_rows)
        ],
        float,
    )
    p13_tot_v14 = _cdf_vec((anch13_t - thr13_t) / 18.27)

    md += [
        "### Spread (`2026-12-13`)",
        "",
        "| Matchup | Score (Status) | Line / Asks | `v13_champ` | `v15_pure_prob` (`mu`) | Result |",
        "|---|---|---|---:|---:|---|",
    ]
    for i, r in enumerate(d13_sp_rows):
        sc_s = (
            f"{r['away_team']} {r['away_score']} @ {r['home_team']} {r['home_score']} ({r.get('status_str')})"
        )
        m = r["spread_mkt"]
        la = f"H{-float(m['threshold_home_margin']):+.1f} ({m['ask_home'] * 100:.0f}¢/{m['ask_away'] * 100:.0f}¢)"
        p13s = f"{'H' if p13_sp_v13[i] >= 0.5 else 'A'} {max(p13_sp_v13[i], 1 - p13_sp_v13[i]) * 100:.1f}%"
        p15s = f"{'H' if p13_sp_new[i] >= 0.5 else 'A'} {max(p13_sp_new[i], 1 - p13_sp_new[i]) * 100:.1f}% (`{mu13_s[i]:+.1f}`)"
        res_s = "LIVE"
        if r.get("is_final", True):
            yl = 1.0 if float(r["margin"]) > float(m["threshold_home_margin"]) else 0.0
            res_s = ("H cover" if yl > 0.5 else "A cover") + (
                " (v15 HIT)" if (p13_sp_new[i] >= 0.5) == (yl > 0.5) else " (v15 MISS)"
            )
        md.append(f"| {r['away_team']} @ {r['home_team']} | {sc_s} | {la} | {p13s} | {p15s} | {res_s} |")

    md += [
        "",
        "### Totals (`2026-12-13`)",
        "",
        "| Matchup | Score (Status) | Total / Asks | `v14_anchor` | `v16_pure_prob` (`mu`) | Result |",
        "|---|---|---|---:|---:|---|",
    ]
    for i, r in enumerate(d13_tot_rows):
        sc_s = (
            f"{r['away_team']} {r['away_score']} @ {r['home_team']} {r['home_score']} ({r.get('status_str')})"
        )
        m = r["pm_tot_mkt"]
        la = f"{float(m['line']):.1f} ({m['ask_over'] * 100:.0f}¢/{m['ask_under'] * 100:.0f}¢)"
        p14t = f"{'O' if p13_tot_v14[i] >= 0.5 else 'U'} {max(p13_tot_v14[i], 1 - p13_tot_v14[i]) * 100:.1f}%"
        p16t = f"{'O' if p13_tot_new[i] >= 0.5 else 'U'} {max(p13_tot_new[i], 1 - p13_tot_new[i]) * 100:.1f}% (`{mu13_t[i]:.1f}`)"
        res_t = "LIVE"
        if r.get("is_final", True):
            act = float(r["actual_total"])
            if abs(act - float(m["line"])) < 1e-9:
                res_t = "PUSH"
            else:
                ov = act > float(m["line"])
                res_t = f"Actual {act:.0f} ({'OVER' if ov else 'UNDER'}) — v16 " + (
                    "HIT" if (p13_tot_new[i] >= 0.5) == ov else "MISS"
                )
        md.append(f"| {r['away_team']} @ {r['home_team']} | {sc_s} | {la} | {p14t} | {p16t} | {res_t} |")

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved Spread artifact: {SP_PURE_ART} (hash={sp_art_saved['artifact_hash'][:12]})", flush=True)
    print(f"Saved Total  artifact: {TOT_PURE_ART} (hash={tot_art_saved['artifact_hash'][:12]})", flush=True)
    print(f"Wrote full report:     {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
