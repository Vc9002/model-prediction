"""Walk-Forward Training & Strict OOS Evaluation: Deep Spread v14 & Deep Total v15.

Strictly enforces Walk-Forward Discipline:
  - Train (< 2025-11-03): fit ALL base mean models, OOF sigma models, and Target-(b)
    Market-Blindspot residual heads ONLY inside Train.
  - Val (2025-11-03 .. 2026-02-22): compare candidates, tune ONLY simple shrinkage /
    blend multipliers / sigma scale on Val.
  - Holdout26 (2026-02-23 .. 2026-06-30) & S27 (2026-10-20 .. 2026-12-12):
    strictly locked zero-peeking evaluation + paired Polymarket execution (`100%` Maj,
    `Edge >= 0%`, `Edge >= 2%`, plus trailing `30d`, `15d`, `7d`).

Percentages and probability cents (`¢`) ONLY — never American odds.
"""

from __future__ import annotations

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

from pure_v14.pit_deep_features import DEEP_PIT_KEYS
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
    _prob_metrics,
    _reg_metrics,
)
from pure_v14.test_market_beaters import _eval_s27_window_summary, _load_hist_closes

from model_prediction.models.nba_spread_v13 import load_spread_v13_artifacts, score_spread_v13_home

CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_deep_cache.pkl"

SPREAD_DEEP_FEATS = (
    "sos_sp_f",
    "sos_sp_m",
    "sos_sp_f_minus_m",
    "sos_ng_sp_f",
    "sos_sp_od_f",
    "sos_sp_od_m",
    "sos_efg_diff",
    "sos_tov_diff",
    "sos_orb_diff",
    "sos_ftr_diff",
    "sos_3pr_diff",
    "sos_2pp_diff",
    "lk_3p_off_diff",
    "lk_3p_def_luck_diff",
    "lk_ft_diff",
    "lk_2p_def_luck_diff",
    "pyth_luck_diff",
    "close_luck_diff",
    "rot_churn_diff",
    "rot_churn_sum",
    "lost_usg_diff",
    "lost_usg_x_dtov_diff",
    "rem_top1_share_diff",
    "onoff_net_diff",
    "is_3in4_diff",
    "is_4in6_diff",
    "first_home_trip_h",
    "wp_diff",
    "tank_diff",
    "revenge_spot",
    "mar_sd_mean",
    "starter_min_diff",
)

SPREAD_BLINDSPOT_DEEP = (
    # Proven pre-existing + new Train&Val-consistent Market Blindspots:
    "jet_lag_diff",
    "tz_east_diff",
    "inj_delta_m",
    "rested_vs_b2b",
    "road_streak_diff",
    "fg3_match_diff",
    "ts_hot_hand_diff",
    "av_spacing_3pt_diff",
    "rim_loss_vs_opp_fta_diff",
    "lost_bh_vs_stl_diff",
    "lk_3p_def_luck_diff",
    "pyth_luck_diff",
    "close_luck_diff",
    "lost_usg_x_dtov_diff",
    "rot_churn_diff",
    "revenge_spot",
    "sos_3pr_diff",
    "lk_ft_diff",
    "tank_diff",
    "onoff_net_diff",
)

# Crucial fix for Totals: include level/pace/player-projection rel features that `TOTAL_ORTHO_BASE` dropped!
TOTAL_LEVEL_FIX = (
    "poss_hl10_rel",
    "hl_blend_rel",
    "pv10_rel",
    "p180_rel",
    "p90_rel",
    "poss_iso_rel",
    "exp_ortg_sum_f",
    "exp_ortg_sum_s",
    "pace_mean_f",
    "pace_mean_s",
    "pace_min_f",
    "pace_max_f",
    "p_box_pts_raw",
    "lg_tot_45",
    "lg_pace_45",
    "lg_ortg_45",
)

TOTAL_DEEP_FEATS = (
    "sos_tot_f",
    "sos_tot_m",
    "sos_tot_f_minus_m",
    "sos_pace_f",
    "sos_pace_m",
    "reg_lg_tot",
    "reg_lg_pace",
    "reg_lg_ortg",
    "reg_lg_ortg_trend",
    "reg_lg_pace_trend",
    "sos_efg_sum",
    "sos_tov_sum",
    "sos_orb_sum",
    "sos_ftr_sum",
    "sos_3pr_sum",
    "sos_2pp_sum",
    "sos_3pr_collision_sum",
    "sos_ftr_collision_sum",
    "lk_3p_off_sum",
    "lk_3p_def_luck_sum",
    "lk_ft_sum",
    "lk_2p_def_luck_sum",
    "lk_2p_def_luck_diff",
    "pts_sd_sum",
    "tot_sd_mean",
    "mar_sd_mean",
    "starter_min_sum",
    "starter_min_diff",
    "rot_churn_sum",
    "lost_usg_sum",
    "rem_top1_share_sum",
    "onoff_pace_sum",
    "is_3in4_h",
    "is_3in4_a",
    "is_4in6_sum",
    "is_4in6_diff",
    "tank_diff",
)

TOTAL_BLINDSPOT_DEEP = (
    "rim_loss_vs_opp_fta_sum",
    "av_tov_stl_pressure_sum",
    "av_reb_chaos_sum",
    "av_box_pts_sum",
    "shoot_3_collision",
    "combined_pf_rate",
    "inj_lost_pts_sum",
    "inj_lost_fg3_sum",
    "p_blowout_risk",
    "p_close_game_ot",
    "alt_away_tired",
    "rest_h",
    "onoff_pace_sum",
    "rot_churn_sum",
    "lost_usg_sum",
    "sos_3pr_sum",
    "lk_3p_def_luck_sum",
    "sos_efg_sum",
    "reg_lg_pace",
    "is_4in6_diff",
    "lk_2p_def_luck_diff",
)


def _mat(rows: list[dict[str, Any]], cols: tuple[str, ...], *, is_total: bool = False) -> np.ndarray:
    deep_set = set(DEEP_PIT_KEYS)
    out = []
    for r in rows:
        src_deep = r["deep"]
        src_main = r["tot_pure"]["feats"] if is_total else r["pure"]
        out.append([float((src_deep if c in deep_set else src_main).get(c, 0.0) or 0.0) for c in cols])
    return np.nan_to_num(np.asarray(out, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def _close_spread(r: dict[str, Any], hist_cl: dict[str, Any], oc25: dict[str, Any]) -> float | None:
    eid = str(r["event_id"])
    if eid in hist_cl and "close_thresh_home" in hist_cl[eid]:
        return float(hist_cl[eid]["close_thresh_home"])
    if eid in oc25 and "close_thresh_home" in oc25[eid]:
        return float(oc25[eid]["close_thresh_home"])
    return None


def _close_total(r: dict[str, Any], hist_cl: dict[str, Any], oc25: dict[str, Any]) -> float | None:
    eid = str(r["event_id"])
    if eid in hist_cl and "close_total" in hist_cl[eid]:
        return float(hist_cl[eid]["close_total"])
    if eid in oc25 and "close_total" in oc25[eid]:
        return float(oc25[eid]["close_total"])
    return None


def run_totals(rows: list[dict[str, Any]], hist_cl: dict[str, Any], oc25: dict[str, Any]) -> None:
    valid = [r for r in rows if r.get("tot_pure") is not None]
    tr = [r for r in valid if r["date"] < VAL_START]
    va = [r for r in valid if VAL_START <= r["date"] < HOLDOUT_START]
    h26 = [r for r in valid if HOLDOUT_START <= r["date"] < S27_START]
    s27 = [r for r in valid if r["date"] >= S27_START and r.get("pm_tot_mkt") is not None]

    y_tr = np.array([float(r["actual_total"]) for r in tr], float)
    y_va = np.array([float(r["actual_total"]) for r in va], float)
    y_h26 = np.array([float(r["actual_total"]) for r in h26], float)
    y_s27 = np.array([float(r["actual_total"]) for r in s27], float)

    b_tr = np.array([float(r["tot_pure"]["base_4layer"]) for r in tr], float)
    b_va = np.array([float(r["tot_pure"]["base_4layer"]) for r in va], float)
    b_h26 = np.array([float(r["tot_pure"]["base_4layer"]) for r in h26], float)
    b_s27 = np.array([float(r["tot_pure"]["base_4layer"]) for r in s27], float)

    # Also build clean OT-free anchor (`0.5 * sos_tot_f + 0.5 * base_4layer`)
    def _anch(rs: list[dict[str, Any]], b: np.ndarray) -> np.ndarray:
        sos = np.array([float(r["deep"]["sos_tot_f"]) for r in rs], float)
        return 0.55 * b + 0.45 * sos

    ab_tr, ab_va, ab_h26, ab_s27 = _anch(tr, b_tr), _anch(va, b_va), _anch(h26, b_h26), _anch(s27, b_s27)

    OLD_FEATS = TOTAL_ORTHO_BASE + TOTAL_LINEUP_SUMS
    NEW_FEATS = tuple(
        dict.fromkeys(TOTAL_ORTHO_BASE + TOTAL_LEVEL_FIX + TOTAL_LINEUP_SUMS + TOTAL_DEEP_FEATS)
    )
    XO_tr, XO_va, XO_h26, XO_s27 = (_mat(rs, OLD_FEATS, is_total=True) for rs in (tr, va, h26, s27))
    XN_tr, XN_va, XN_h26, XN_s27 = (_mat(rs, NEW_FEATS, is_total=True) for rs in (tr, va, h26, s27))
    XB_tr, XB_va, XB_h26, XB_s27 = (
        _mat(rs, TOTAL_BLINDSPOT_DEEP, is_total=True) for rs in (tr, va, h26, s27)
    )

    tscv = TimeSeriesSplit(n_splits=5)

    # Old v15_pure
    sc_o = StandardScaler().fit(XO_tr)
    r_o = RidgeCV(alphas=(200.0, 800.0, 2500.0, 8000.0), cv=tscv).fit(sc_o.transform(XO_tr), y_tr - b_tr)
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

    def _mu_o(b: np.ndarray, xo: np.ndarray) -> np.ndarray:
        return b + 0.45 * hg_o.predict(xo) + 0.45 * xg_o.predict(xo) + 0.10 * r_o.predict(sc_o.transform(xo))

    # New Deep v15 mean predicting residual over clean SOS+Player anchor `ab`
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

    # Also fit Huber/L1-loss HGB (less corrupted by OT spikes!) predicting residual
    hg_l1 = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_depth=3,
        learning_rate=0.03,
        max_iter=120,
        min_samples_leaf=90,
        l2_regularization=50.0,
        random_state=20261213,
    ).fit(XN_tr, y_tr - ab_tr)

    def _mu_n(ab: np.ndarray, xn: np.ndarray) -> np.ndarray:
        return ab + 0.35 * hg_n.predict(xn) + 0.40 * xg_n.predict(xn) + 0.25 * r_n.predict(sc_n.transform(xn))

    def _mu_n_med(ab: np.ndarray, xn: np.ndarray) -> np.ndarray:
        return (
            ab
            + 0.30 * hg_l1.predict(xn)
            + 0.30 * hg_n.predict(xn)
            + 0.25 * xg_n.predict(xn)
            + 0.15 * r_n.predict(sc_n.transform(xn))
        )

    muo_va, muo_h26, muo_s27 = _mu_o(b_va, XO_va), _mu_o(b_h26, XO_h26), _mu_o(b_s27, XO_s27)
    mun_va, mun_h26, mun_s27 = _mu_n(ab_va, XN_va), _mu_n(ab_h26, XN_h26), _mu_n(ab_s27, XN_s27)
    mum_va, mum_h26, mum_s27 = _mu_n_med(ab_va, XN_va), _mu_n_med(ab_h26, XN_h26), _mu_n_med(ab_s27, XN_s27)

    print("\n================ TOTALS MEAN ACCURACY (0% MARKET INPUTS) ================")
    for nm, pv, ph, ps in [
        ("base_4layer", b_va, b_h26, b_s27),
        ("v15_pure_old", muo_va, muo_h26, muo_s27),
        ("v15_deep_new", mun_va, mun_h26, mun_s27),
        ("v15_deep_robustL1", mum_va, mum_h26, mum_s27),
    ]:
        print(
            f"  {nm:20s} | Val RMSE={_reg_metrics(y_va, pv)['rmse']:.3f} Bias={np.mean(pv - y_va):+.2f} | H26 RMSE={_reg_metrics(y_h26, ph)['rmse']:.3f} Bias={np.mean(ph - y_h26):+.2f} | S27 RMSE={_reg_metrics(y_s27, ps)['rmse']:.3f} Bias={np.mean(ps - y_s27):+.2f}"
        )

    # Heteroscedastic Sigma Model fit strictly on Train OOF residuals!
    oof_mun = np.zeros(len(tr))
    oof_mask = np.zeros(len(tr), dtype=bool)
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
        oof_mun[vi] = ab_tr[vi] + 0.6 * xgt.predict(XN_tr[vi]) + 0.4 * rn_t.predict(sct.transform(XN_tr[vi]))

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
    XS_tr_oof, XS_va, XS_h26, XS_s27 = (
        _mat(rs, SIG_FEATS, is_total=True)
        for rs in ([tr[i] for i in range(len(tr)) if oof_mask[i]], va, h26, s27)
    )
    res_oof = np.abs(y_tr[oof_mask] - oof_mun[oof_mask])
    sc_sig = StandardScaler().fit(XS_tr_oof)
    mod_sig = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(
        sc_sig.transform(XS_tr_oof), np.log(np.maximum(2.0, res_oof))
    )
    k_sig = float(np.std(y_tr[oof_mask] - oof_mun[oof_mask], ddof=1)) / float(
        np.mean(np.exp(mod_sig.predict(sc_sig.transform(XS_tr_oof))))
    )

    def _sig_vec(xs: np.ndarray, mult: float = 1.0) -> np.ndarray:
        raw_log = np.clip(mod_sig.predict(sc_sig.transform(xs)), 1.5, 3.3)
        return np.clip(mult * k_sig * np.exp(raw_log), 15.5, 24.5)

    sig_va, sig_h26, sig_s27 = _sig_vec(XS_va, 1.0), _sig_vec(XS_h26, 1.0), _sig_vec(XS_s27, 1.0)
    print(
        f"Dynamic Totals sigma summary (Val): min={sig_va.min():.2f}, mean={sig_va.mean():.2f}, max={sig_va.max():.2f}"
    )

    # Target-(b) Pure Market-Residual Model fit STRICTLY inside Train (< 2025-11-03) on (y_actual - close_total)
    tr_cl = [i for i, r in enumerate(tr) if _close_total(r, hist_cl, oc25) is not None]
    y_tb_tr = np.array([y_tr[i] - float(_close_total(tr[i], hist_cl, oc25)) for i in tr_cl], float)
    sc_tb = StandardScaler().fit(XB_tr[tr_cl])
    tb_r = RidgeCV(alphas=(1000.0, 3000.0, 10000.0, 30000.0, 80000.0), cv=tscv).fit(
        sc_tb.transform(XB_tr[tr_cl]), y_tb_tr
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
    ).fit(XB_tr[tr_cl], y_tb_tr)

    def _tb(xb: np.ndarray) -> np.ndarray:
        return 0.65 * tb_r.predict(sc_tb.transform(xb)) + 0.35 * tb_x.predict(xb)

    tb_va, tb_h26, tb_s27 = _tb(XB_va), _tb(XB_h26), _tb(XB_s27)
    print(
        "Top Total Blindspot weights:",
        sorted(zip(TOTAL_BLINDSPOT_DEEP, tb_r.coef_, strict=True), key=lambda kv: -abs(kv[1]))[:8],
    )

    # Evaluation vs Vegas Closing Totals (Val & H26) and S27 PM
    va_i = [i for i, r in enumerate(va) if _close_total(r, hist_cl, oc25) is not None]
    h26_i = [i for i, r in enumerate(h26) if _close_total(r, hist_cl, oc25) is not None]
    va_L = np.array([float(_close_total(va[i], hist_cl, oc25)) for i in va_i], float)
    h26_L = np.array([float(_close_total(h26[i], hist_cl, oc25)) for i in h26_i], float)
    va_y = np.array([1.0 if y_va[i] > va_L[k] else 0.0 for k, i in enumerate(va_i)], float)
    h26_y = np.array([1.0 if y_h26[i] > h26_L[k] else 0.0 for k, i in enumerate(h26_i)], float)
    L_s = np.array([float(r["pm_tot_mkt"]["line"]) for r in s27], float)
    anch_s = np.array(
        [float((r.get("espn_tot_27") or {}).get("anchor_total") or L_s[i]) for i, r in enumerate(s27)], float
    )

    print("\n================ TOTALS: OOS & S27 BENCHMARK ================")
    lg_va = np.array([float(r["deep"]["reg_lg_tot"]) for r in va], float)
    lg_h26 = np.array([float(r["deep"]["reg_lg_tot"]) for r in h26], float)
    lg_s27 = np.array([float(r["deep"]["reg_lg_tot"]) for r in s27], float)
    cands = [
        ("v14_anchor (18.27)", None, None, None, None, _cdf_vec((anch_s - L_s) / 18.27)),
        ("v15_old (19.5)", muo_va, muo_h26, 19.5, 19.5, _cdf_vec((muo_s27 - L_s) / 19.5)),
        ("v15_deep (dyn sig)", mun_va, mun_h26, sig_va, sig_h26, _cdf_vec((mun_s27 - L_s) / sig_s27)),
        (
            "v15_deep (dyn sig*1.08)",
            mun_va,
            mun_h26,
            sig_va * 1.08,
            sig_h26 * 1.08,
            _cdf_vec((mun_s27 - L_s) / (sig_s27 * 1.08)),
        ),
        (
            "v15_deep + 1.5*Blind (dyn)",
            mun_va + 1.5 * tb_va,
            mun_h26 + 1.5 * tb_h26,
            sig_va * 1.05,
            sig_h26 * 1.05,
            _cdf_vec(((mun_s27 + 1.5 * tb_s27) - L_s) / (sig_s27 * 1.05)),
        ),
        (
            "v15_deep + 2.0*Blind (dyn)",
            mun_va + 2.0 * tb_va,
            mun_h26 + 2.0 * tb_h26,
            sig_va * 1.05,
            sig_h26 * 1.05,
            _cdf_vec(((mun_s27 + 2.0 * tb_s27) - L_s) / (sig_s27 * 1.05)),
        ),
        (
            "v15_robL1 + 1.5*Blind (dyn)",
            mum_va + 1.5 * tb_va,
            mum_h26 + 1.5 * tb_h26,
            sig_va * 1.05,
            sig_h26 * 1.05,
            _cdf_vec(((mum_s27 + 1.5 * tb_s27) - L_s) / (sig_s27 * 1.05)),
        ),
        (
            "v15_robL1 + 2.0*Blind (dyn)",
            mum_va + 2.0 * tb_va,
            mum_h26 + 2.0 * tb_h26,
            sig_va * 1.05,
            sig_h26 * 1.05,
            _cdf_vec(((mum_s27 + 2.0 * tb_s27) - L_s) / (sig_s27 * 1.05)),
        ),
        (
            "v15_robL1 0.85*(mu-lg)+1.5B",
            lg_va + 0.85 * (mum_va - lg_va) + 1.5 * tb_va,
            lg_h26 + 0.85 * (mum_h26 - lg_h26) + 1.5 * tb_h26,
            sig_va * 1.05,
            sig_h26 * 1.05,
            _cdf_vec(((lg_s27 + 0.85 * (mum_s27 - lg_s27) + 1.5 * tb_s27) - L_s) / (sig_s27 * 1.05)),
        ),
        (
            "v15_robL1 0.85*(mu-lg)+2.0B",
            lg_va + 0.85 * (mum_va - lg_va) + 2.0 * tb_va,
            lg_h26 + 0.85 * (mum_h26 - lg_h26) + 2.0 * tb_h26,
            sig_va * 1.05,
            sig_h26 * 1.05,
            _cdf_vec(((lg_s27 + 0.85 * (mum_s27 - lg_s27) + 2.0 * tb_s27) - L_s) / (sig_s27 * 1.05)),
        ),
        ("Close + Blind (ORAC-L test)", None, None, None, None, _cdf_vec(tb_s27 / sig_s27)),
    ]
    for nm, mva, mh26, sva, sh26, ps27 in cands:
        if mva is not None:
            sv = sva[va_i] if isinstance(sva, np.ndarray) else float(sva)
            sh = sh26[h26_i] if isinstance(sh26, np.ndarray) else float(sh26)
            ov_v = _prob_metrics(va_y, _cdf_vec((mva[va_i] - va_L) / sv))
            ov_h = _prob_metrics(h26_y, _cdf_vec((mh26[h26_i] - h26_L) / sh))
            vh = f"Val {ov_v['acc'] * 100:5.2f}%/{ov_v['ll']:.4f} | H26 {ov_h['acc'] * 100:5.2f}%/{ov_h['ll']:.4f}"
        elif "ORAC" in nm:
            ov_v = _prob_metrics(va_y, _cdf_vec(tb_va[va_i] / sig_va[va_i]))
            ov_h = _prob_metrics(h26_y, _cdf_vec(tb_h26[h26_i] / sig_h26[h26_i]))
            vh = f"Val {ov_v['acc'] * 100:5.2f}%/{ov_v['ll']:.4f} | H26 {ov_h['acc'] * 100:5.2f}%/{ov_h['ll']:.4f}"
        else:
            vh = "Val N/A            | H26 N/A           "
        print(f"  {nm:28s} | {vh} | S27: {_eval_s27_window_summary(s27, ps27, is_spread=False)}")


def run_spreads(rows: list[dict[str, Any]], hist_cl: dict[str, Any], oc25: dict[str, Any]) -> None:
    tr = [r for r in rows if r["date"] < VAL_START]
    va = [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26 = [r for r in rows if HOLDOUT_START <= r["date"] < S27_START]
    s27 = [r for r in rows if r["date"] >= S27_START and r.get("spread_mkt") is not None]

    y_tr = np.array([float(r["margin"]) for r in tr], float)
    y_va = np.array([float(r["margin"]) for r in va], float)
    y_h26 = np.array([float(r["margin"]) for r in h26], float)
    y_s27 = np.array([float(r["margin"]) for r in s27], float)

    X6_tr, X6_va, X6_h26, X6_s27 = (_mat(rs, PURE_CORE_6) for rs in (tr, va, h26, s27))
    XF_tr, XF_va, XF_h26, XF_s27 = (_mat(rs, SPREAD_FULL_FEATS) for rs in (tr, va, h26, s27))
    NEW_SP = tuple(dict.fromkeys(SPREAD_FULL_FEATS + SPREAD_LINEUP_DIFFS + SPREAD_DEEP_FEATS))
    XN_tr, XN_va, XN_h26, XN_s27 = (_mat(rs, NEW_SP) for rs in (tr, va, h26, s27))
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

    scN = StandardScaler().fit(XN_tr)
    rN = RidgeCV(alphas=(600.0, 2000.0, 6000.0, 15000.0, 35000.0), cv=tscv).fit(scN.transform(XN_tr), y_tr)
    hg_n = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=100,
        min_samples_leaf=130,
        l2_regularization=90.0,
        random_state=20261213,
    ).fit(XN_tr, y_tr - b_tr)
    xg_n = XGBRegressor(
        n_estimators=120,
        max_depth=2,
        learning_rate=0.02,
        min_child_weight=110,
        subsample=0.75,
        colsample_bytree=0.65,
        reg_lambda=90.0,
        reg_alpha=20.0,
        random_state=20261213,
        n_jobs=2,
    ).fit(XN_tr, y_tr - b_tr)

    def _pmix_o(b: np.ndarray, xf: np.ndarray) -> np.ndarray:
        pF = rF.predict(scF.transform(xf))
        pb = 0.40 * b + 0.30 * pF + 0.30 * 0.5 * ((b + hg_o.predict(xf)) + (b + xg_o.predict(xf)))
        return 0.5 * b + 0.5 * pb

    def _pmix_n(b: np.ndarray, xn: np.ndarray) -> np.ndarray:
        pN = rN.predict(scN.transform(xn))
        pn = 0.35 * b + 0.35 * pN + 0.30 * 0.5 * ((b + hg_n.predict(xn)) + (b + xg_n.predict(xn)))
        return 0.35 * b + 0.65 * pn

    po_va, po_h26, po_s27 = _pmix_o(b_va, XF_va), _pmix_o(b_h26, XF_h26), _pmix_o(b_s27, XF_s27)
    pn_va, pn_h26, pn_s27 = _pmix_n(b_va, XN_va), _pmix_n(b_h26, XN_h26), _pmix_n(b_s27, XN_s27)

    # Target-(b) Pure Market-Residual Head fit STRICTLY inside Train (< 2025-11-03) on `(margin - close_spread)`
    tr_sp = [
        i
        for i, r in enumerate(tr)
        if r["date"] >= "2021-10-19" and _close_spread(r, hist_cl, oc25) is not None
    ]
    y_sb_tr = np.array([y_tr[i] - float(_close_spread(tr[i], hist_cl, oc25)) for i in tr_sp], float)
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

    def _sb(xb: np.ndarray) -> np.ndarray:
        return 0.70 * sb_r.predict(sc_sb.transform(xb)) + 0.30 * sb_x.predict(xb)

    sb_va, sb_h26, sb_s27 = _sb(XB_va), _sb(XB_h26), _sb(XB_s27)
    print(
        "\nTop Spread Blindspot weights:",
        sorted(zip(SPREAD_BLINDSPOT_DEEP, sb_r.coef_, strict=True), key=lambda kv: -abs(kv[1]))[:8],
    )

    print("\n================ SPREAD MEAN ACCURACY (0% MARKET INPUTS) ================")
    for nm, pv, ph, ps in [
        ("P_mix50_old", po_va, po_h26, po_s27),
        ("P_mix_deep_new", pn_va, pn_h26, pn_s27),
        ("P_mix_deep + 1.5*Blind", pn_va + 1.5 * sb_va, pn_h26 + 1.5 * sb_h26, pn_s27 + 1.5 * sb_s27),
    ]:
        print(
            f"  {nm:24s} | Val {_reg_metrics(y_va, pv)['rmse']:.3f} | H26 {_reg_metrics(y_h26, ph)['rmse']:.3f} | S27 {_reg_metrics(y_s27, ps)['rmse']:.3f}"
        )

    # Spread Heteroscedastic Sigma fit strictly on Train OOF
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
        x = _mat(rs, SIG_SP)
        return np.column_stack([np.abs(m), np.maximum(0.0, np.abs(m) - 8.0), x])

    sc_s = StandardScaler().fit(_ssf(tr_oof, oof_r6[oof_mask]))
    mod_s = RidgeCV(alphas=(50.0, 200.0, 800.0, 2000.0)).fit(
        sc_s.transform(_ssf(tr_oof, oof_r6[oof_mask])),
        np.log(np.maximum(1.0, np.abs(y_tr[oof_mask] - oof_r6[oof_mask]))),
    )
    k_s = float(np.std(y_tr[oof_mask] - oof_r6[oof_mask], ddof=1)) / float(
        np.mean(np.exp(mod_s.predict(sc_s.transform(_ssf(tr_oof, oof_r6[oof_mask])))))
    )

    def _sig_sp(rs: list[dict[str, Any]], m: np.ndarray, mult: float = 1.08) -> np.ndarray:
        raw_log = np.clip(mod_s.predict(sc_s.transform(_ssf(rs, m))), 1.2, 3.2)
        return np.clip(mult * k_s * np.exp(raw_log), 11.5, 18.5)

    # Val / H26 Vegas ATS + S27 Polymarket comparison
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
    va_y = np.array([1.0 if y_va[i] > va_L[k] else 0.0 for k, i in enumerate(va_i)], float)
    h26_y = np.array([1.0 if y_h26[i] > h26_L[k] else 0.0 for k, i in enumerate(h26_i)], float)

    _, eng_v13 = load_spread_v13_artifacts(REPO)
    v13_va = np.array(
        [
            score_spread_v13_home(
                eng_v13, va[i]["pure"], float(va_L[k]), is_playoff=bool(va[i].get("is_playoff"))
            )["p_home"]
            for k, i in enumerate(va_i)
        ],
        float,
    )
    v13_h26 = np.array(
        [
            score_spread_v13_home(
                eng_v13, h26[i]["pure"], float(h26_L[k]), is_playoff=bool(h26[i].get("is_playoff"))
            )["p_home"]
            for k, i in enumerate(h26_i)
        ],
        float,
    )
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

    print("\n================ SPREAD: OOS & S27 BENCHMARK ================")
    p_po_v = _cdf_vec((po_va[va_i] - va_L) / _sig_sp([va[i] for i in va_i], po_va[va_i]))
    p_po_h = _cdf_vec((po_h26[h26_i] - h26_L) / _sig_sp([h26[i] for i in h26_i], po_h26[h26_i]))
    p_po_s = _cdf_vec((po_s27 - L_s) / _sig_sp(s27, po_s27))

    p_pn_v = _cdf_vec((pn_va[va_i] - va_L) / _sig_sp([va[i] for i in va_i], pn_va[va_i]))
    p_pn_h = _cdf_vec((pn_h26[h26_i] - h26_L) / _sig_sp([h26[i] for i in h26_i], pn_h26[h26_i]))
    p_pn_s = _cdf_vec((pn_s27 - L_s) / _sig_sp(s27, pn_s27))

    p_pnb1_v = _cdf_vec(
        ((pn_va[va_i] + 1.5 * sb_va[va_i]) - va_L) / _sig_sp([va[i] for i in va_i], pn_va[va_i])
    )
    p_pnb1_h = _cdf_vec(
        ((pn_h26[h26_i] + 1.5 * sb_h26[h26_i]) - h26_L) / _sig_sp([h26[i] for i in h26_i], pn_h26[h26_i])
    )
    p_pnb1_s = _cdf_vec(((pn_s27 + 1.5 * sb_s27) - L_s) / _sig_sp(s27, pn_s27))

    p_pnb2_v = _cdf_vec(
        ((pn_va[va_i] + 2.5 * sb_va[va_i]) - va_L) / _sig_sp([va[i] for i in va_i], pn_va[va_i])
    )
    p_pnb2_h = _cdf_vec(
        ((pn_h26[h26_i] + 2.5 * sb_h26[h26_i]) - h26_L) / _sig_sp([h26[i] for i in h26_i], pn_h26[h26_i])
    )
    p_pnb2_s = _cdf_vec(((pn_s27 + 2.5 * sb_s27) - L_s) / _sig_sp(s27, pn_s27))

    p_pob1_v = _cdf_vec(
        ((po_va[va_i] + 1.5 * sb_va[va_i]) - va_L) / _sig_sp([va[i] for i in va_i], po_va[va_i])
    )
    p_pob1_h = _cdf_vec(
        ((po_h26[h26_i] + 1.5 * sb_h26[h26_i]) - h26_L) / _sig_sp([h26[i] for i in h26_i], po_h26[h26_i])
    )
    p_pob1_s = _cdf_vec(((po_s27 + 1.5 * sb_s27) - L_s) / _sig_sp(s27, po_s27))

    p_pob2_v = _cdf_vec(
        ((po_va[va_i] + 2.5 * sb_va[va_i]) - va_L) / _sig_sp([va[i] for i in va_i], po_va[va_i])
    )
    p_pob2_h = _cdf_vec(
        ((po_h26[h26_i] + 2.5 * sb_h26[h26_i]) - h26_L) / _sig_sp([h26[i] for i in h26_i], po_h26[h26_i])
    )
    p_pob2_s = _cdf_vec(((po_s27 + 2.5 * sb_s27) - L_s) / _sig_sp(s27, po_s27))

    cands = [
        ("nba-spread-v13 (Champ, uses L)", v13_va, v13_h26, v13_s),
        ("v14_0L_old (0%-L Pure)", p_po_v, p_po_h, p_po_s),
        ("v14_deep_pure (0%-L)", p_pn_v, p_pn_h, p_pn_s),
        ("P_mix50_old + 1.5*DeepBlind(0L)", p_pob1_v, p_pob1_h, p_pob1_s),
        ("P_mix50_old + 2.5*DeepBlind(0L)", p_pob2_v, p_pob2_h, p_pob2_s),
        ("v14_deep + 1.5*Blind (0%-L)", p_pnb1_v, p_pnb1_h, p_pnb1_s),
        ("v14_deep + 2.5*Blind (0%-L)", p_pnb2_v, p_pnb2_h, p_pnb2_s),
        (
            "50% v13 + 50% (Mix50+1.5DeepB)",
            0.5 * v13_va + 0.5 * p_pob1_v,
            0.5 * v13_h26 + 0.5 * p_pob1_h,
            0.5 * v13_s + 0.5 * p_pob1_s,
        ),
        (
            "50% v13 + 50% (Mix50+2.5DeepB)",
            0.5 * v13_va + 0.5 * p_pob2_v,
            0.5 * v13_h26 + 0.5 * p_pob2_h,
            0.5 * v13_s + 0.5 * p_pob2_s,
        ),
        (
            "50% v13 + 50% (v14_deep+1.5B)",
            0.5 * v13_va + 0.5 * p_pnb1_v,
            0.5 * v13_h26 + 0.5 * p_pnb1_h,
            0.5 * v13_s + 0.5 * p_pnb1_s,
        ),
        (
            "Close + Blind (ORAC-L test)",
            _cdf_vec(sb_va[va_i] / 14.0),
            _cdf_vec(sb_h26[h26_i] / 14.0),
            _cdf_vec(sb_s27 / 14.0),
        ),
    ]
    for nm, pv, ph, ps in cands:
        mv, mh = _prob_metrics(va_y, pv), _prob_metrics(h26_y, ph)
        print(
            f"  {nm:32s} | Val {mv['acc'] * 100:5.2f}%/{mv['ll']:.4f} | H26 {mh['acc'] * 100:5.2f}%/{mh['ll']:.4f} | S27: {_eval_s27_window_summary(s27, ps, is_spread=True)}"
        )


def main() -> None:
    rows = pickle.loads(CACHE_PATH.read_bytes())["rows"]
    hist_cl = _load_hist_closes()
    oc25 = _load_open_close_2025_26()
    run_totals(rows, hist_cl, oc25)
    run_spreads(rows, hist_cl, oc25)


if __name__ == "__main__":
    main()
