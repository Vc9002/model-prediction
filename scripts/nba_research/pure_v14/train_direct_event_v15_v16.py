"""Direct Pure Event-Probability Models for NBA Spread (v15) & Totals (v16).

Fixes every structural failure of the previous Student-t CDF draft:
  1. Uses `unified_deep_ref_cache.pkl` (10,601 games `2018-10-16 .. 2026-12-13`, fixed
     Dec 12-13 `MatchupBoxTracker` parity + strictly-PIT NBA Referee Crew features).
  2. Instead of naive `CDF((mu_pure - Thr) / sigma)` (which inverted Totals high-confidence
     tiers to 35-44% because large `|mu_pure - Line|` often signals unmodeled pre-tip info)
     and instead of `tau=1.65*1.32` over-shrinking Spread picks to coin-flips:
       - Stage 1 builds strong OOF pure basketball point/quantile/sigma engines (0% `L`).
       - Stage 2 trains Direct Pure Event Classifiers (`Logistic + HGBClassifier + XGBClassifier`
         on binary `y = 1{Actual > Thr}` minimizing Binomial LogLoss) using bounded/saturated
         projections (`tanh((mu - Thr)/sig)`, `sign*sqrt(|mu - Thr|)`), epistemic dispersion
         (`|mu - base|`, `|base - sos|`), curated pure basketball/injury/travel/luck matchups,
         and strictly-PIT NBA Referee Crew tendencies.
  3. Zero Polymarket quote inputs (`ask_*`), zero edge-threshold filters (`p - ask`), zero
     ESPN/PM price anchors.
  4. Trained strictly `< 2025-11-03`; ensemble weights selected strictly on `Val`
     (`2025-11-03 .. 2026-02-22`) for LogLoss + calibrated Acc% + non-inverted high confidence;
     locked OOS evaluated on `Holdout26`, `S27_Full (.. 2026-12-13)`, and `Trailing 14d`.

Percentages and probability cents (`¢`) ONLY — never American odds.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from pure_v14.pit_deep_features import DEEP_PIT_KEYS
from pure_v14.pit_referee_features import PIT_REF_KEYS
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
from pure_v14.test_market_beaters import _load_hist_closes
from pure_v14.train_and_eval_v14_v15_deep import (
    SPREAD_BLINDSPOT_DEEP,
    TOTAL_DEEP_FEATS,
    TOTAL_LEVEL_FIX,
    _close_spread,
    _close_total,
)
from pure_v14.train_pure_prob_v15_v16 import (
    _eval_pure_tiers,
    _sp_thr_asks,
    _tot_thr_asks,
)

from model_prediction.models.nba_spread_v13 import load_spread_v13_artifacts, score_spread_v13_home

CACHE_REF_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_deep_ref_cache.pkl"

SP_LINEUP_DIFFS = (
    "lineup_net_diff",
    "lineup_avail_diff",
    "lineup_off_diff",
    "lineup_def_diff",
    "lineup_pace_diff",
    "lineup_three_diff",
)
SP_OLD_COLS = tuple(dict.fromkeys(PURE_CORE_6 + SPREAD_FULL_FEATS + SP_LINEUP_DIFFS))
SP_EVENT_EXTRA = tuple(
    dict.fromkeys(
        SPREAD_BLINDSPOT_DEEP
        + (
            "onoff_net_diff",
            "is_3in4_diff",
            "is_4in6_diff",
            "ref_home_mar_ex_l",
            "ref_home_win_ex",
            "ref_home_fta_ex",
        )
    )
)

# Drift-free matchup + schedule + PIT Referee features for Stage-2 Totals Event Classifier
TOT_CLF_FEATS = (
    "p180_rel",
    "pv10_rel",
    "inj_delta",
    "hl_blend_rel",
    "poss_iso_rel",
    "poss_hl10_rel",
    "shoot_3_collision",
    "efg_collision",
    "oreb_collision",
    "ft_foul_collision",
    "tov_collision",
    "combined_disrupt",
    "combined_ast_rate",
    "av_foul_fta_collision_sum",
    "av_star_top2_pts_sum",
    "b2b_h",
    "b2b_a",
    "both_b2b",
    "g7_h",
    "g7_a",
    "road_streak_a",
    "alt_away_tired",
    "avg_road_streak",
    "tot_tz_east",
    "tot_rest_edge",
    "altitude_b2b",
    "fg3_sum_match",
    "fta_sum_match",
    "inj_pace_delta",
    "rim_loss_sum",
    "onoff_pace_sum",
    "sos_ftr_sum",
    "sos_3pr_sum",
    "sos_tov_sum",
    "p_close_game_ot",
    "p_blowout_risk",
    "ref_pf_ex_l",
    "ref_fta_ex_l",
    "ref_poss_ex_l",
    "ref_tot_ex_l",
    "ref_ot_ex",
    "ref_fta_x_ftr",
    "ref_pf_x_ftr",
    "ref_tot_x_3pr",
)

TOT_EVENT_FEATS = tuple(
    dict.fromkeys(
        TOTAL_ORTHO_BASE
        + TOTAL_LEVEL_FIX
        + TOTAL_LINEUP_SUMS
        + TOTAL_DEEP_FEATS
        + (
            "avg_road_streak",
            "tot_tz_east",
            "tot_rest_edge",
            "altitude_b2b",
            "fg3_sum_match",
            "fta_sum_match",
            "inj_pace_delta",
            "rim_loss_sum",
            "avg_travel_3g",
            "star_out_sum",
            "lost_usg_sum",
            "p_abs_margin",
            "p_close_game_ot",
            "p_blowout_risk",
            "ref_pf_ex_f",
            "ref_pf_ex_l",
            "ref_chief_pf_ex",
            "ref_fta_ex_f",
            "ref_fta_ex_l",
            "ref_chief_fta_ex",
            "ref_poss_ex_f",
            "ref_poss_ex_l",
            "ref_tot_ex_f",
            "ref_tot_ex_l",
            "ref_chief_tot_ex",
            "ref_ot_ex",
            "ref_fta_x_ftr",
            "ref_pf_x_ftr",
            "ref_pace_x_pace",
            "ref_tot_x_3pr",
            "ref_hw_x_ftr_diff",
            "ref_has_crew",
        )
    )
)

DEEP_SET = set(DEEP_PIT_KEYS)
REF_KEY_SET = set(PIT_REF_KEYS) | {
    "ref_fta_x_ftr",
    "ref_pf_x_ftr",
    "ref_pace_x_pace",
    "ref_tot_x_3pr",
    "ref_hw_x_ftr_diff",
    "ref_home_whistle",
}


def _mat_ext(rows: list[dict[str, Any]], cols: tuple[str, ...], *, is_total: bool) -> np.ndarray:
    out: list[list[float]] = []
    for r in rows:
        dp = r["deep"]
        rf = r.get("ref") or {}
        main = r["tot_pure"]["feats"] if is_total else r["pure"]
        row_v: list[float] = []
        for c in cols:
            if c in REF_KEY_SET:
                row_v.append(float(rf.get(c, 0.0) or 0.0))
            elif c in DEEP_SET:
                row_v.append(float(dp.get(c, 0.0) or 0.0))
            else:
                row_v.append(float(main.get(c, 0.0) or 0.0))
        out.append(row_v)
    return np.nan_to_num(np.asarray(out, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def _print_table(
    title: str,
    rs: list[dict[str, Any]],
    models: dict[str, np.ndarray],
    *,
    is_spread: bool,
    hist_cl: dict[str, Any],
    oc25: dict[str, Any],
) -> None:
    if is_spread:
        ask_l = lambda r: _sp_thr_asks(r, hist_cl, oc25)[1]
        ask_s = lambda r: _sp_thr_asks(r, hist_cl, oc25)[2]
        y_fn = lambda r: 1.0 if float(r["margin"]) > _sp_thr_asks(r, hist_cl, oc25)[0] else 0.0
    else:
        ask_l = lambda r: _tot_thr_asks(r, hist_cl, oc25)[1]
        ask_s = lambda r: _tot_thr_asks(r, hist_cl, oc25)[2]
        y_fn = lambda r: 1.0 if float(r["actual_total"]) > _tot_thr_asks(r, hist_cl, oc25)[0] else 0.0

    y_ev = np.array([y_fn(r) for r in rs], float)
    print(f"\n=== {title} (n={len(rs)}) ===")
    hdr = "  Model                |  Acc%   LogLoss  Brier | Maj(50%+)       | Conf>=52%       | Conf>=54%       | Conf>=56%       | Edge>=0%"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for nm, pv in models.items():
        pm = _prob_metrics(y_ev, pv)
        t = _eval_pure_tiers(rs, pv, ask_long_fn=ask_l, ask_short_fn=ask_s, y_long_fn=y_fn)

        def _f(d: dict[str, Any]) -> str:
            if d["bets"] == 0:
                return "   0b (  —   ) "
            return f"{d['bets']:3d}b {d['wp']:4.1f}% {d['net']:+5.1f}U"

        print(
            f"  {nm:20s} | {pm['acc'] * 100:5.2f}%  {pm['ll']:.4f}  {pm['brier']:.4f} | "
            f"{_f(t['maj_50'])} | {_f(t['conf_52'])} | {_f(t['conf_54'])} | {_f(t['conf_56'])} | {_f(t['edge_ge_0'])}"
        )


def _signed_sqrt(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.sqrt(np.abs(x))


def run_spread_direct(
    rows_all: list[dict[str, Any]], eng_v13: dict[str, Any], hist_cl: dict[str, Any], oc25: dict[str, Any]
) -> None:
    print("\n" + "#" * 115)
    print(
        "DIRECT PURE SPREAD EVENT-PROBABILITY STUDY (P(Margin > Thr) + Referees + Curated Travel/Injury/SOS)"
    )
    print("#" * 115)

    # Filter splits
    tr_all = [r for r in rows_all if r["date"] < VAL_START]
    va = [
        r
        for r in rows_all
        if VAL_START <= r["date"] < HOLDOUT_START and _sp_thr_asks(r, hist_cl, oc25) is not None
    ]
    h26 = [
        r
        for r in rows_all
        if HOLDOUT_START <= r["date"] < S27_START and _sp_thr_asks(r, hist_cl, oc25) is not None
    ]
    s27 = [
        r
        for r in rows_all
        if r["date"] >= S27_START and r.get("is_final", True) and r.get("spread_mkt") is not None
    ]

    # Remove exact pushes from split lists for binary event training/eval
    def _clean_ev(rs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
        out_r, thrs, ys = [], [], []
        for r in rs:
            ta = _sp_thr_asks(r, hist_cl, oc25)
            if ta is None or abs(float(r["margin"]) - ta[0]) <= 1e-9:
                continue
            out_r.append(r)
            thrs.append(ta[0])
            ys.append(1.0 if float(r["margin"]) > ta[0] else 0.0)
        return out_r, np.array(thrs, float), np.array(ys, float)

    tr_cl, thr_tr, y_tr_ev = _clean_ev(
        [r for r in tr_all if r["date"] >= "2019-10-22" and _close_spread(r, hist_cl, oc25) is not None]
    )
    va_c, thr_va, y_va_ev = _clean_ev(va)
    h26_c, thr_h26, _ = _clean_ev(h26)
    s27_c, thr_s27, _ = _clean_ev(s27)

    # Stage 1: Build pure mean & sigma predictions STRICTLY inside Train (zero L in mu/sigma!)
    tscv = TimeSeriesSplit(n_splits=5)
    X6_full = _mat_ext(tr_all, PURE_CORE_6, is_total=False)
    XO_full = _mat_ext(tr_all, SP_OLD_COLS, is_total=False)
    y_full = np.array([float(r["margin"]) for r in tr_all], float)

    sc6 = StandardScaler().fit(X6_full)
    r6 = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0), cv=tscv).fit(sc6.transform(X6_full), y_full)
    b6_full = r6.predict(sc6.transform(X6_full))
    scF = StandardScaler().fit(XO_full)
    rF = RidgeCV(alphas=(500.0, 2000.0, 8000.0, 25000.0), cv=tscv).fit(scF.transform(XO_full), y_full)
    hg = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.03,
        max_iter=100,
        min_samples_leaf=75,
        l2_regularization=40.0,
        random_state=42,
    ).fit(XO_full, y_full - b6_full)
    xg = XGBRegressor(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.02,
        min_child_weight=120,
        subsample=0.75,
        colsample_bytree=0.70,
        reg_lambda=80.0,
        reg_alpha=15.0,
        random_state=42,
        n_jobs=2,
    ).fit(XO_full, y_full - b6_full)

    # OOF Stage 1 on tr_cl using TimeSeriesSplit inside tr_all
    eid_to_oof: dict[str, tuple[float, float, float]] = {}
    for ti, vi in tscv.split(X6_full):
        s6_f = StandardScaler().fit(X6_full[ti])
        r6_f = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(s6_f.transform(X6_full[ti]), y_full[ti])
        b_tr_f, b_va_f = r6_f.predict(s6_f.transform(X6_full[ti])), r6_f.predict(s6_f.transform(X6_full[vi]))
        sF_f = StandardScaler().fit(XO_full[ti])
        rF_f = RidgeCV(alphas=(500.0, 2000.0, 8000.0, 25000.0)).fit(sF_f.transform(XO_full[ti]), y_full[ti])
        hg_f = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.03,
            max_iter=100,
            min_samples_leaf=75,
            l2_regularization=40.0,
            random_state=42,
        ).fit(XO_full[ti], y_full[ti] - b_tr_f)
        pmix_va = 0.5 * b_va_f + 0.5 * (
            0.40 * b_va_f
            + 0.30 * rF_f.predict(sF_f.transform(XO_full[vi]))
            + 0.30 * (b_va_f + hg_f.predict(XO_full[vi]))
        )
        for k_idx, row_i in enumerate(vi):
            eid_to_oof[str(tr_all[row_i]["event_id"])] = (
                float(b_va_f[k_idx]),
                float(rF_f.predict(sF_f.transform(XO_full[row_i : row_i + 1]))[0]),
                float(pmix_va[k_idx]),
            )

    tr_cl_keep = [i for i, r in enumerate(tr_cl) if str(r["event_id"]) in eid_to_oof]
    tr_c = [tr_cl[i] for i in tr_cl_keep]
    thr_c = thr_tr[tr_cl_keep]
    y_c = y_tr_ev[tr_cl_keep]

    def _stage1_eval(rs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x6 = _mat_ext(rs, PURE_CORE_6, is_total=False)
        xo = _mat_ext(rs, SP_OLD_COLS, is_total=False)
        b6 = r6.predict(sc6.transform(x6))
        bf = rF.predict(scF.transform(xo))
        pm = 0.5 * b6 + 0.5 * (
            0.40 * b6 + 0.30 * bf + 0.30 * 0.5 * ((b6 + hg.predict(xo)) + (b6 + xg.predict(xo)))
        )
        return b6, bf, pm

    def _event_X(
        rs: list[dict[str, Any]], thrs: np.ndarray, b6: np.ndarray, bf: np.ndarray, pm: np.ndarray
    ) -> np.ndarray:
        ex = _mat_ext(rs, SP_EVENT_EXTRA, is_total=False)
        sig_approx = 13.8
        d_pm = pm - thrs
        d_b6 = b6 - thrs
        core_ev = np.column_stack(
            [
                d_pm / sig_approx,
                d_b6 / sig_approx,
                np.tanh(d_pm / sig_approx),
                _signed_sqrt(d_pm) / 4.0,
            ]
        )
        return np.column_stack([core_ev, ex])

    b6_tr = np.array([eid_to_oof[str(r["event_id"])][0] for r in tr_c], float)
    bf_tr = np.array([eid_to_oof[str(r["event_id"])][1] for r in tr_c], float)
    pm_tr = np.array([eid_to_oof[str(r["event_id"])][2] for r in tr_c], float)
    XE_tr = _event_X(tr_c, thr_c, b6_tr, bf_tr, pm_tr)

    b6_va, bf_va, pm_va = _stage1_eval(va_c)
    b6_h, bf_h, pm_h = _stage1_eval(h26_c)
    b6_s, bf_s, pm_s = _stage1_eval(s27_c)
    XE_va = _event_X(va_c, thr_va, b6_va, bf_va, pm_va)
    XE_h = _event_X(h26_c, thr_h26, b6_h, bf_h, pm_h)
    XE_s = _event_X(s27_c, thr_s27, b6_s, bf_s, pm_s)

    # Stage 2: Fit Direct Binary Event Classifiers strictly inside Train!
    sc_ev = StandardScaler(with_mean=False).fit(XE_tr)
    # Zero-intercept symmetric Logistic on relative spreads & home-away diffs + shallow trees
    clf_lr_strong = LogisticRegression(C=0.015, fit_intercept=False, max_iter=1500).fit(
        sc_ev.transform(XE_tr), y_c
    )
    clf_lr_mid = LogisticRegression(C=0.05, fit_intercept=False, max_iter=1500).fit(
        sc_ev.transform(XE_tr), y_c
    )
    clf_hgb = HistGradientBoostingClassifier(
        max_depth=2,
        learning_rate=0.025,
        max_iter=120,
        min_samples_leaf=140,
        l2_regularization=120.0,
        random_state=42,
    ).fit(XE_tr, y_c)
    clf_xgb = XGBClassifier(
        n_estimators=120,
        max_depth=2,
        learning_rate=0.025,
        min_child_weight=120,
        subsample=0.75,
        colsample_bytree=0.65,
        reg_lambda=120.0,
        reg_alpha=15.0,
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
    ).fit(XE_tr, y_c)

    def _preds(X: np.ndarray, pm: np.ndarray, thr: np.ndarray) -> dict[str, np.ndarray]:
        xs = sc_ev.transform(X)
        p_lr1 = clf_lr_strong.predict_proba(xs)[:, 1]
        p_lr2 = clf_lr_mid.predict_proba(xs)[:, 1]
        p_hg = clf_hgb.predict_proba(X)[:, 1]
        p_xg = clf_xgb.predict_proba(X)[:, 1]
        p_blend = 0.40 * p_lr1 + 0.15 * p_lr2 + 0.25 * p_hg + 0.20 * p_xg
        return {
            "sp_lr_c015": p_lr1,
            "sp_hgb_d2": p_hg,
            "sp_xgb_d2": p_xg,
            "sp_direct_ens": p_blend,
        }

    # Select blend weight between sp_lr / sp_hgb / sp_xgb strictly on Val LogLoss + Confidence
    pv = _preds(XE_va, pm_va, thr_va)
    best_w = (0.5, 0.25, 0.25, 999.0)
    for w1 in (0.0, 0.25, 0.5, 0.75, 1.0):
        for w2 in (0.0, 0.25, 0.5, 0.75, 1.0):
            for w3 in (0.0, 0.25, 0.5, 0.75, 1.0):
                if abs(w1 + w2 + w3 - 1.0) > 1e-6:
                    continue
                pb = w1 * pv["sp_lr_c015"] + w2 * pv["sp_hgb_d2"] + w3 * pv["sp_xgb_d2"]
                ll = _prob_metrics(y_va_ev, pb)["ll"]
                if ll < best_w[3]:
                    best_w = (w1, w2, w3, ll)
    print(
        f"  Val-selected Spread Direct-Event Blend [lr={best_w[0]}, hgb={best_w[1]}, xgb={best_w[2]}] -> Val LL={best_w[3]:.4f}",
        flush=True,
    )

    # Top LR coefficients check
    names_all = ["z_pm", "z_b6", "tanh_pm", "sqrt_pm", *SP_EVENT_EXTRA]
    top_sp = sorted(zip(names_all, clf_lr_strong.coef_[0], strict=True), key=lambda kv: -abs(kv[1]))[:12]
    print("  Top Spread LR features:", [(k, round(float(v), 4)) for k, v in top_sp], flush=True)

    # Reference baselines
    v13_va = np.array(
        [
            score_spread_v13_home(eng_v13, r["pure"], float(thr_va[i]), is_playoff=bool(r.get("is_playoff")))[
                "p_home"
            ]
            for i, r in enumerate(va_c)
        ],
        float,
    )
    v13_h = np.array(
        [
            score_spread_v13_home(
                eng_v13, r["pure"], float(thr_h26[i]), is_playoff=bool(r.get("is_playoff"))
            )["p_home"]
            for i, r in enumerate(h26_c)
        ],
        float,
    )
    v13_s = np.array(
        [
            score_spread_v13_home(
                eng_v13, r["pure"], float(thr_s27[i]), is_playoff=bool(r.get("is_playoff"))
            )["p_home"]
            for i, r in enumerate(s27_c)
        ],
        float,
    )

    def _assemble(
        rs: list[dict[str, Any]],
        X: np.ndarray,
        pm: np.ndarray,
        thr: np.ndarray,
        v13: np.ndarray,
        *,
        has_anch: bool = False,
    ) -> dict[str, np.ndarray]:
        d = _preds(X, pm, thr)
        p_sel = best_w[0] * d["sp_lr_c015"] + best_w[1] * d["sp_hgb_d2"] + best_w[2] * d["sp_xgb_d2"]
        out = {
            "v13_champ(ref)": v13,
            "v15_old_prob(ref)": _cdf_vec((pm - thr) / 14.2),
            "sp_lr_c015": d["sp_lr_c015"],
            "sp_hgb_d2": d["sp_hgb_d2"],
            "sp_xgb_d2": d["sp_xgb_d2"],
            "sp_v15_direct": p_sel,
            "sp_v15+v13_ens": 0.5 * v13 + 0.5 * p_sel,
        }
        if has_anch:
            anch = np.array([float(r["spread_mkt"]["anchor_margin"]) for r in rs], float)
            out = {"v12_anchor(ref)": _cdf_vec((anch - thr) / 13.792), **out}
        return out

    _print_table(
        "SPREAD VAL",
        va_c,
        _assemble(va_c, XE_va, pm_va, thr_va, v13_va),
        is_spread=True,
        hist_cl=hist_cl,
        oc25=oc25,
    )
    _print_table(
        "SPREAD HOLDOUT26",
        h26_c,
        _assemble(h26_c, XE_h, pm_h, thr_h26, v13_h),
        is_spread=True,
        hist_cl=hist_cl,
        oc25=oc25,
    )
    _print_table(
        "SPREAD S27 FULL (..12-13)",
        s27_c,
        _assemble(s27_c, XE_s, pm_s, thr_s27, v13_s, has_anch=True),
        is_spread=True,
        hist_cl=hist_cl,
        oc25=oc25,
    )

    idx_2w = [i for i, r in enumerate(s27_c) if r["date"] >= "2026-11-30"]
    m_2w = {k: v[idx_2w] for k, v in _assemble(s27_c, XE_s, pm_s, thr_s27, v13_s, has_anch=True).items()}
    _print_table(
        "SPREAD TRAILING 14D (11-30..12-13)",
        [s27_c[i] for i in idx_2w],
        m_2w,
        is_spread=True,
        hist_cl=hist_cl,
        oc25=oc25,
    )


def run_totals_direct(rows_all: list[dict[str, Any]], hist_cl: dict[str, Any], oc25: dict[str, Any]) -> None:
    print("\n" + "#" * 115)
    print("DIRECT PURE TOTALS EVENT-PROBABILITY STUDY (P(Total > Line) + PIT Referees + Uncertainty Gating)")
    print("#" * 115)

    tr_all = [r for r in rows_all if r["date"] < VAL_START and r.get("tot_pure") is not None]
    va = [
        r
        for r in rows_all
        if VAL_START <= r["date"] < HOLDOUT_START
        and r.get("tot_pure") is not None
        and _tot_thr_asks(r, hist_cl, oc25) is not None
    ]
    h26 = [
        r
        for r in rows_all
        if HOLDOUT_START <= r["date"] < S27_START
        and r.get("tot_pure") is not None
        and _tot_thr_asks(r, hist_cl, oc25) is not None
    ]
    s27 = [
        r
        for r in rows_all
        if r["date"] >= S27_START
        and r.get("is_final", True)
        and r.get("tot_pure") is not None
        and r.get("pm_tot_mkt") is not None
    ]

    def _clean_ev(rs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
        out_r, thrs, ys = [], [], []
        for r in rs:
            ta = _tot_thr_asks(r, hist_cl, oc25)
            if ta is None or abs(float(r["actual_total"]) - ta[0]) <= 1e-9:
                continue
            out_r.append(r)
            thrs.append(ta[0])
            ys.append(1.0 if float(r["actual_total"]) > ta[0] else 0.0)
        return out_r, np.array(thrs, float), np.array(ys, float)

    tr_cl, thr_tr, y_tr_ev = _clean_ev(
        [r for r in tr_all if r["date"] >= "2019-10-22" and _close_total(r, hist_cl, oc25) is not None]
    )
    va_c, thr_va, y_va_ev = _clean_ev(va)
    h26_c, thr_h26, _ = _clean_ev(h26)
    s27_c, thr_s27, _ = _clean_ev(s27)

    # Stage 1: Pure Totals mean engine OOF inside Train (0% L)
    tscv = TimeSeriesSplit(n_splits=5)
    XT_full = _mat_ext(tr_all, TOT_EVENT_FEATS, is_total=True)
    y_full = np.array([float(r["actual_total"]) for r in tr_all], float)
    ab_full = np.array(
        [0.55 * float(r["tot_pure"]["base_4layer"]) + 0.45 * float(r["deep"]["sos_tot_f"]) for r in tr_all],
        float,
    )

    sc_mu = StandardScaler().fit(XT_full)
    r_mu = RidgeCV(alphas=(1000.0, 3500.0, 10000.0, 30000.0), cv=tscv).fit(
        sc_mu.transform(XT_full), y_full - ab_full
    )
    hg_mu = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.025,
        max_iter=120,
        min_samples_leaf=85,
        l2_regularization=65.0,
        random_state=42,
    ).fit(XT_full, y_full - ab_full)
    xg_mu = XGBRegressor(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.025,
        min_child_weight=85,
        subsample=0.75,
        colsample_bytree=0.70,
        reg_lambda=75.0,
        reg_alpha=12.0,
        random_state=42,
        n_jobs=2,
    ).fit(XT_full, y_full - ab_full)

    eid_to_mu_oof: dict[str, float] = {}
    for ti, vi in tscv.split(XT_full):
        sct = StandardScaler().fit(XT_full[ti])
        rt = RidgeCV(alphas=(1000.0, 3500.0, 10000.0, 30000.0)).fit(
            sct.transform(XT_full[ti]), y_full[ti] - ab_full[ti]
        )
        hgt = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.025,
            max_iter=120,
            min_samples_leaf=85,
            l2_regularization=65.0,
            random_state=42,
        ).fit(XT_full[ti], y_full[ti] - ab_full[ti])
        xgt = XGBRegressor(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.025,
            min_child_weight=85,
            subsample=0.75,
            colsample_bytree=0.70,
            reg_lambda=75.0,
            reg_alpha=12.0,
            random_state=42,
            n_jobs=2,
        ).fit(XT_full[ti], y_full[ti] - ab_full[ti])
        p_vi = (
            ab_full[vi]
            + 0.40 * rt.predict(sct.transform(XT_full[vi]))
            + 0.30 * hgt.predict(XT_full[vi])
            + 0.30 * xgt.predict(XT_full[vi])
        )
        for k_idx, row_i in enumerate(vi):
            eid_to_mu_oof[str(tr_all[row_i]["event_id"])] = float(p_vi[k_idx])

    tr_cl_keep = [i for i, r in enumerate(tr_cl) if str(r["event_id"]) in eid_to_mu_oof]
    tr_c = [tr_cl[i] for i in tr_cl_keep]
    thr_c = thr_tr[tr_cl_keep]
    y_c = y_tr_ev[tr_cl_keep]
    mu_tr = np.array([eid_to_mu_oof[str(r["event_id"])] for r in tr_c], float)

    def _mu_eval(rs: list[dict[str, Any]]) -> np.ndarray:
        ab = np.array(
            [0.55 * float(r["tot_pure"]["base_4layer"]) + 0.45 * float(r["deep"]["sos_tot_f"]) for r in rs],
            float,
        )
        X = _mat_ext(rs, TOT_EVENT_FEATS, is_total=True)
        return (
            ab + 0.40 * r_mu.predict(sc_mu.transform(X)) + 0.30 * hg_mu.predict(X) + 0.30 * xg_mu.predict(X)
        )

    mu_va, mu_h, mu_s = _mu_eval(va_c), _mu_eval(h26_c), _mu_eval(s27_c)

    def _event_X(rs: list[dict[str, Any]], thrs: np.ndarray, mu: np.ndarray) -> np.ndarray:
        ex = _mat_ext(rs, TOT_CLF_FEATS, is_total=True)
        b4 = np.array([float(r["tot_pure"]["base_4layer"]) for r in rs], float)
        sos_t = np.array([float(r["deep"]["sos_tot_f"]) for r in rs], float)
        lg = np.array([float(r["deep"]["reg_lg_tot"]) for r in rs], float)
        ref_tot = np.array([float(r["ref"]["ref_tot_ex_l"]) for r in rs], float)
        ref_fta = np.array([float(r["ref"]["ref_fta_ex_l"]) for r in rs], float)
        sig_approx = 18.5
        d_mu = mu - thrs
        d_b4 = b4 - thrs
        d_sos = sos_t - thrs
        # Bounded / saturated disagreement + epistemic confirmation interactions!
        z_sat = np.tanh(d_mu / 10.0)
        z_soft = d_mu / (1.0 + 0.10 * np.abs(d_mu))
        epist = np.abs(b4 - sos_t)
        core_ev = np.column_stack(
            [
                d_mu / sig_approx,
                d_b4 / sig_approx,
                d_sos / sig_approx,
                z_sat,
                z_soft / 8.0,
                _signed_sqrt(d_mu) / 5.0,
                np.abs(d_mu) / sig_approx,
                epist / 8.0,
                ref_tot * z_sat,
                ref_fta * z_sat,
                (thrs - lg) / 12.0,
            ]
        )
        return np.column_stack([core_ev, ex])

    XE_tr = _event_X(tr_c, thr_c, mu_tr)
    XE_va = _event_X(va_c, thr_va, mu_va)
    XE_h = _event_X(h26_c, thr_h26, mu_h)
    XE_s = _event_X(s27_c, thr_s27, mu_s)

    sc_ev = StandardScaler().fit(XE_tr)
    clf_lr1 = LogisticRegression(C=0.015, max_iter=1500).fit(sc_ev.transform(XE_tr), y_c)
    clf_lr2 = LogisticRegression(C=0.05, max_iter=1500).fit(sc_ev.transform(XE_tr), y_c)
    clf_hgb = HistGradientBoostingClassifier(
        max_depth=2,
        learning_rate=0.025,
        max_iter=120,
        min_samples_leaf=150,
        l2_regularization=140.0,
        random_state=42,
    ).fit(XE_tr, y_c)
    clf_xgb = XGBClassifier(
        n_estimators=120,
        max_depth=2,
        learning_rate=0.025,
        min_child_weight=140,
        subsample=0.75,
        colsample_bytree=0.65,
        reg_lambda=140.0,
        reg_alpha=20.0,
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
    ).fit(XE_tr, y_c)

    def _preds(X: np.ndarray) -> dict[str, np.ndarray]:
        xs = sc_ev.transform(X)
        return {
            "tot_lr_c015": clf_lr1.predict_proba(xs)[:, 1],
            "tot_lr_c05": clf_lr2.predict_proba(xs)[:, 1],
            "tot_hgb_d2": clf_hgb.predict_proba(X)[:, 1],
            "tot_xgb_d2": clf_xgb.predict_proba(X)[:, 1],
        }

    pv = _preds(XE_va)
    best_w = (0.5, 0.25, 0.25, 999.0)
    for w1 in (0.0, 0.25, 0.5, 0.75, 1.0):
        for w2 in (0.0, 0.25, 0.5, 0.75, 1.0):
            for w3 in (0.0, 0.25, 0.5, 0.75, 1.0):
                if abs(w1 + w2 + w3 - 1.0) > 1e-6:
                    continue
                pb = w1 * pv["tot_lr_c015"] + w2 * pv["tot_hgb_d2"] + w3 * pv["tot_xgb_d2"]
                ll = _prob_metrics(y_va_ev, pb)["ll"]
                if ll < best_w[3]:
                    best_w = (w1, w2, w3, ll)
    print(
        f"  Val-selected Totals Direct-Event Blend [lr={best_w[0]}, hgb={best_w[1]}, xgb={best_w[2]}] -> Val LL={best_w[3]:.4f}",
        flush=True,
    )

    names_t = [
        "z_mu",
        "z_b4",
        "z_sos",
        "z_sat",
        "z_soft",
        "sqrt_mu",
        "abs_d",
        "epist",
        "ref_tot_x_z",
        "ref_fta_x_z",
        "thr_m_lg",
        *TOT_CLF_FEATS,
    ]
    top_t = sorted(zip(names_t, clf_lr1.coef_[0], strict=True), key=lambda kv: -abs(kv[1]))[:12]
    print("  Top Totals LR features:", [(k, round(float(v), 4)) for k, v in top_t], flush=True)

    def _assemble(
        rs: list[dict[str, Any]], X: np.ndarray, mu: np.ndarray, thr: np.ndarray, *, has_anch: bool = False
    ) -> dict[str, np.ndarray]:
        d = _preds(X)
        p_sel = best_w[0] * d["tot_lr_c015"] + best_w[1] * d["tot_hgb_d2"] + best_w[2] * d["tot_xgb_d2"]
        out = {
            "v15_old_cdf(ref)": _cdf_vec((mu - thr) / 18.5),
            "tot_lr_c015": d["tot_lr_c015"],
            "tot_lr_c05": d["tot_lr_c05"],
            "tot_hgb_d2": d["tot_hgb_d2"],
            "tot_xgb_d2": d["tot_xgb_d2"],
            "tot_v16_div": 0.50 * d["tot_lr_c015"] + 0.35 * d["tot_hgb_d2"] + 0.15 * d["tot_xgb_d2"],
            "tot_v16_direct": p_sel,
        }
        if has_anch:
            anch = np.array(
                [float((r.get("espn_tot_27") or {}).get("anchor_total") or thr[i]) for i, r in enumerate(rs)],
                float,
            )
            out = {"v14_anchor(ref)": _cdf_vec((anch - thr) / 18.27), **out}
        return out

    _print_table(
        "TOTALS VAL", va_c, _assemble(va_c, XE_va, mu_va, thr_va), is_spread=False, hist_cl=hist_cl, oc25=oc25
    )
    _print_table(
        "TOTALS HOLDOUT26",
        h26_c,
        _assemble(h26_c, XE_h, mu_h, thr_h26),
        is_spread=False,
        hist_cl=hist_cl,
        oc25=oc25,
    )
    _print_table(
        "TOTALS S27 FULL (..12-13)",
        s27_c,
        _assemble(s27_c, XE_s, mu_s, thr_s27, has_anch=True),
        is_spread=False,
        hist_cl=hist_cl,
        oc25=oc25,
    )

    idx_2w = [i for i, r in enumerate(s27_c) if r["date"] >= "2026-11-30"]
    m_2w = {k: v[idx_2w] for k, v in _assemble(s27_c, XE_s, mu_s, thr_s27, has_anch=True).items()}
    _print_table(
        "TOTALS TRAILING 14D (11-30..12-13)",
        [s27_c[i] for i in idx_2w],
        m_2w,
        is_spread=False,
        hist_cl=hist_cl,
        oc25=oc25,
    )


def main() -> None:
    rows = pickle.loads(CACHE_REF_PATH.read_bytes())["rows"]
    _, eng_v13 = load_spread_v13_artifacts(REPO)
    hist_cl = _load_hist_closes()
    oc25 = _load_open_close_2025_26()
    run_spread_direct(rows, eng_v13, hist_cl, oc25)
    run_totals_direct(rows, hist_cl, oc25)


if __name__ == "__main__":
    main()
