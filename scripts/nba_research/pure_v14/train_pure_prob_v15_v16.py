"""Pure Event-Probability Models for NBA Spread (v15) & Totals (v16).

Strictly ZERO market-residual chasing:
  - ZERO Target-(b) (y_actual - close_line) residual heads.
  - ZERO closing/opening Vegas lines or ESPN/Polymarket anchors in training or inference.
  - Trained strictly inside Train (< 2025-11-03) optimizing true outcome distributions
    (Student-t NLL, Direct Quantile CDF q10..q90 for OT/blowout skew & tails, and
    synthetic-threshold Binomial Event LogLoss calibration).
  - Hyperparameters / architecture variants selected strictly on Val (2025-11-03..2026-02-22),
    then evaluated locked out-of-sample on Holdout26 and S27 (2026-10-20..2026-12-13).

Percentages and probability cents (`¢`) ONLY — never American odds.
"""

from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import t as student_t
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
    _pm_fee,
    _prob_metrics,
    _reg_metrics,
)
from pure_v14.test_market_beaters import _load_hist_closes
from pure_v14.train_and_eval_v14_v15_deep import (
    TOTAL_DEEP_FEATS,
    TOTAL_LEVEL_FIX,
    _close_spread,
    _close_total,
    _mat,
)

from model_prediction.models.nba_spread_v13 import load_spread_v13_artifacts, score_spread_v13_home

CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_deep_cache.pkl"

# Strictly pure basketball features (ZERO Vegas lines / anchors / residual targets)
SPREAD_PURE_PROB_EXTRA = (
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
    "star_out_diff",
    "role_out_diff",
    "home_away_fatigue",
    "b2b_rested_m",
)

TOTAL_PURE_PROB_EXTRA = (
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
)

QUANTILES = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)


def _student_t_cdf(z: np.ndarray, df: float) -> np.ndarray:
    if not math.isfinite(df) or df > 200.0:
        return _cdf_vec(z)
    return np.asarray(student_t.cdf(z, df=df), dtype=float)


def _temp_scale(p: np.ndarray, tau: float) -> np.ndarray:
    lp = logit(np.clip(p, 1e-4, 1.0 - 1e-4))
    return np.clip(expit(lp / float(tau)), 1e-4, 1.0 - 1e-4)


def _best_temp(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    best = (1.0, 999.0)
    for tau in (1.0, 1.15, 1.30, 1.45, 1.65):
        ll = _prob_metrics(y, _temp_scale(p, tau))["ll"]
        if ll < best[1]:
            best = (tau, ll)
    return best


def _quantile_prob_over(
    q_mat: np.ndarray, thr: np.ndarray, sig_tail: np.ndarray, df_tail: float = 10.0
) -> np.ndarray:
    """Compute P(Y > thr) cleanly from conditional quantiles (q10..q90) + smooth t-tails.

    q_mat: shape (N, 9) sorted strictly non-decreasing along QUANTILES.
    thr: shape (N,) strike thresholds.
    """
    qs = np.maximum.accumulate(np.asarray(q_mat, dtype=float), axis=1)
    probs = np.empty(len(thr), dtype=float)
    q_levels = np.asarray(QUANTILES, dtype=float)
    z10 = float(student_t.ppf(0.10, df=df_tail))  # negative
    z90 = float(student_t.ppf(0.90, df=df_tail))  # positive
    for i in range(len(thr)):
        qi = qs[i]
        t = float(thr[i])
        iqr_sig = max(6.0, float((qi[6] - qi[2]) / 1.05))  # q70 - q30 ~ 1.05 * sigma
        s_tail = max(5.0, 0.5 * float(sig_tail[i]) + 0.5 * iqr_sig)
        if t <= qi[0]:
            z = z10 + (t - qi[0]) / s_tail
            cdf = float(student_t.cdf(z, df=df_tail))
        elif t >= qi[-1]:
            z = z90 + (t - qi[-1]) / s_tail
            cdf = float(student_t.cdf(z, df=df_tail))
        else:
            cdf = float(np.interp(t, qi, q_levels))
        probs[i] = np.clip(1.0 - cdf, 1e-4, 1.0 - 1e-4)
    return probs


def _nll_student_t(y: np.ndarray, mu: np.ndarray, sig: np.ndarray, df: float) -> float:
    scale = np.maximum(2.0, sig)
    if not math.isfinite(df) or df > 200.0:
        lp = -0.5 * np.log(2.0 * math.pi) - np.log(scale) - 0.5 * ((y - mu) / scale) ** 2
    else:
        lp = student_t.logpdf(y, df=df, loc=mu, scale=scale)
    return float(-np.mean(lp))


def _eval_pure_tiers(
    rs: list[dict[str, Any]],
    p_long: np.ndarray,
    *,
    ask_long_fn,
    ask_short_fn,
    y_long_fn,
) -> dict[str, dict[str, Any]]:
    """Evaluate zero-edge-chasing Pure Probability tiers (`p>=50%`, `52%`, `54%`, `56%`) + `Edge>=0%`."""
    tiers: dict[str, list[float]] = {
        "maj_50": [],
        "conf_52": [],
        "conf_54": [],
        "conf_56": [],
        "edge_ge_0": [],
    }
    wins: dict[str, int] = {k: 0 for k in tiers}
    cnts: dict[str, int] = {k: 0 for k in tiers}

    for i, r in enumerate(rs):
        yl = y_long_fn(r)
        if yl is None:
            continue
        p = float(p_long[i])
        ask_l = float(ask_long_fn(r))
        ask_s = float(ask_short_fn(r))
        if p >= 0.5:
            p_side, price, won = p, ask_l, yl > 0.5
        else:
            p_side, price, won = 1.0 - p, ask_s, yl < 0.5
        fee = _pm_fee(price)
        net = ((1.0 - price - fee) / max(0.01, price + fee)) if won else -1.0
        edge = p_side - price

        for key, cond in [
            ("maj_50", True),
            ("conf_52", p_side >= 0.52),
            ("conf_54", p_side >= 0.54),
            ("conf_56", p_side >= 0.56),
            ("edge_ge_0", edge >= 0.0),
        ]:
            if cond:
                cnts[key] += 1
                wins[key] += int(won)
                tiers[key].append(net)

    out: dict[str, dict[str, Any]] = {}
    for key, pnls in tiers.items():
        n = cnts[key]
        w = wins[key]
        net = float(sum(pnls))
        out[key] = {
            "bets": n,
            "w": w,
            "l": n - w,
            "wp": (100.0 * w / n) if n else 0.0,
            "net": net,
            "roi": (100.0 * net / n) if n else 0.0,
        }
    return out


def _sp_thr_asks(
    r: dict[str, Any], hist_cl: dict[str, Any], oc25: dict[str, Any]
) -> tuple[float, float, float] | None:
    if r.get("spread_mkt") is not None:
        m = r["spread_mkt"]
        return float(m["threshold_home_margin"]), float(m["ask_home"]), float(m["ask_away"])
    c = _close_spread(r, hist_cl, oc25)
    if c is not None:
        return float(c), 0.5238, 0.5238
    return None


def _tot_thr_asks(
    r: dict[str, Any], hist_cl: dict[str, Any], oc25: dict[str, Any]
) -> tuple[float, float, float] | None:
    if r.get("pm_tot_mkt") is not None:
        m = r["pm_tot_mkt"]
        return float(m["line"]), float(m["ask_over"]), float(m["ask_under"])
    c = _close_total(r, hist_cl, oc25)
    if c is not None:
        return float(c), 0.5238, 0.5238
    return None


def _print_eval_block(
    title: str,
    rs: list[dict[str, Any]],
    models: dict[str, np.ndarray],
    *,
    is_spread: bool,
    y_true: np.ndarray,
    hist_cl: dict[str, Any],
    oc25: dict[str, Any],
    mus: dict[str, np.ndarray] | None = None,
    sigs: dict[str, np.ndarray] | None = None,
) -> None:
    if is_spread:
        ask_l = lambda r: _sp_thr_asks(r, hist_cl, oc25)[1]
        ask_s = lambda r: _sp_thr_asks(r, hist_cl, oc25)[2]

        def y_fn(r: dict[str, Any]) -> float | None:
            ta = _sp_thr_asks(r, hist_cl, oc25)
            if ta is None:
                return None
            m = float(r["margin"])
            if abs(m - ta[0]) <= 1e-9:
                return None
            return 1.0 if m > ta[0] else 0.0
    else:
        ask_l = lambda r: _tot_thr_asks(r, hist_cl, oc25)[1]
        ask_s = lambda r: _tot_thr_asks(r, hist_cl, oc25)[2]

        def y_fn(r: dict[str, Any]) -> float | None:
            ta = _tot_thr_asks(r, hist_cl, oc25)
            if ta is None:
                return None
            act = float(r["actual_total"])
            if abs(act - ta[0]) <= 1e-9:
                return None
            return 1.0 if act > ta[0] else 0.0

    ys_list = [y_fn(r) for r in rs]
    keep = [i for i, yv in enumerate(ys_list) if yv is not None]
    y_ev = np.array([ys_list[i] for i in keep], dtype=float)
    rs_k = [rs[i] for i in keep]

    print(f"\n=== {title} (n={len(rs_k)}) ===")
    hdr = "  Model                |  RMSE   Bias    NLL  |  Acc%   LogLoss  Brier | Maj(50%)        | Conf>=52%       | Conf>=54%       | Conf>=56%       | Edge>=0%"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for nm, p_vec in models.items():
        pk = p_vec[keep]
        pm = _prob_metrics(y_ev, pk)
        tiers = _eval_pure_tiers(rs_k, pk, ask_long_fn=ask_l, ask_short_fn=ask_s, y_long_fn=y_fn)
        if mus and nm in mus:
            rm = _reg_metrics(y_true, mus[nm])
            sig_v = sigs[nm] if (sigs and nm in sigs) else np.full(len(y_true), rm["rmse"])
            nll_v = _nll_student_t(y_true, mus[nm], sig_v, df=12.0 if "t" in nm or "pure" in nm else 999.0)
            r_str = f"{rm['rmse']:5.2f} {rm['bias']:+5.2f} {nll_v:6.3f}"
        else:
            r_str = "   —     —      —  "

        def _fmt_t(d: dict[str, Any]) -> str:
            if d["bets"] == 0:
                return "   0b (  —   ) "
            return f"{d['bets']:3d}b {d['wp']:4.1f}% {d['net']:+5.1f}U"

        print(
            f"  {nm:20s} | {r_str} | {pm['acc'] * 100:5.2f}%  {pm['ll']:.4f}  {pm['brier']:.4f} | "
            f"{_fmt_t(tiers['maj_50'])} | {_fmt_t(tiers['conf_52'])} | {_fmt_t(tiers['conf_54'])} | {_fmt_t(tiers['conf_56'])} | {_fmt_t(tiers['edge_ge_0'])}"
        )


def _build_synthetic_thresholds(
    y: np.ndarray,
    mu_oof: np.ndarray,
    sig_oof: np.ndarray,
    q_oof: np.ndarray,
    extra: np.ndarray,
    offsets: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic threshold events strictly inside Train OOF (0 Vegas closes read!)."""
    rows_x: list[np.ndarray] = []
    rows_y: list[float] = []
    rows_base_logit: list[float] = []
    n = len(y)
    for i in range(n):
        mu = float(mu_oof[i])
        sig = float(sig_oof[i])
        qi = q_oof[i]
        ex = extra[i]
        t0 = round(mu)
        thrs = np.array([t0 + off for off in offsets], dtype=float)
        p_q = _quantile_prob_over(np.repeat(qi[None, :], len(thrs), axis=0), thrs, np.full(len(thrs), sig))
        for j, thr in enumerate(thrs):
            if abs(float(y[i]) - float(thr)) < 1e-9:
                continue
            z = (mu - float(thr)) / max(2.0, sig)
            pq = float(p_q[j])
            lq = float(logit(np.clip(pq, 1e-4, 1.0 - 1e-4)))
            z_t8 = float(logit(np.clip(float(_student_t_cdf(np.array([z]), 8.0)[0]), 1e-4, 1.0 - 1e-4)))
            # Antisymmetric core in z/lq + interaction with uncertainty & game shape
            x_row = np.concatenate(
                [
                    np.array(
                        [
                            z,
                            lq,
                            z_t8,
                            z * abs(z),
                            np.tanh(z / 1.5),
                            z * ex[0],
                            z * ex[1],
                            z * ex[2],
                        ],
                        dtype=float,
                    ),
                ]
            )
            rows_x.append(x_row)
            rows_y.append(1.0 if float(y[i]) > float(thr) else 0.0)
            rows_base_logit.append(0.5 * z + 0.5 * lq)
    return np.vstack(rows_x), np.array(rows_y, dtype=float), np.array(rows_base_logit, dtype=float)


def _featurize_clf_eval(
    mu: np.ndarray,
    sig: np.ndarray,
    q_mat: np.ndarray,
    extra: np.ndarray,
    thr: np.ndarray,
) -> np.ndarray:
    z = (mu - thr) / np.maximum(2.0, sig)
    p_q = _quantile_prob_over(q_mat, thr, sig)
    lq = logit(np.clip(p_q, 1e-4, 1.0 - 1e-4))
    z_t8 = logit(np.clip(_student_t_cdf(z, 8.0), 1e-4, 1.0 - 1e-4))
    return np.column_stack(
        [
            z,
            lq,
            z_t8,
            z * np.abs(z),
            np.tanh(z / 1.5),
            z * extra[:, 0],
            z * extra[:, 1],
            z * extra[:, 2],
        ]
    )


def run_spread_study(
    rows_all: list[dict[str, Any]],
    sp_art: dict[str, Any],
    hist_cl: dict[str, Any],
    oc25: dict[str, Any],
) -> dict[str, Any]:
    print("\n" + "#" * 110)
    print("SPREAD PURE EVENT-PROBABILITY STUDY (0% L, 0% ANCHORS, 0% TARGET-(b) BLINDSPOT)")
    print("#" * 110)

    tr = [r for r in rows_all if r["date"] < VAL_START]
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
    s27 = [r for r in rows_all if r["date"] >= S27_START and r.get("spread_mkt") is not None]

    y_tr = np.array([float(r["margin"]) for r in tr], float)
    y_va = np.array([float(r["margin"]) for r in va], float)
    y_h26 = np.array([float(r["margin"]) for r in h26], float)
    y_s27 = np.array([float(r["margin"]) for r in s27], float)

    # Pure structural features ONLY (curated zero-noise deep subset + full feats, zero Vegas L)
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
    SP_COLS = tuple(
        dict.fromkeys(
            PURE_CORE_6
            + SPREAD_FULL_FEATS
            + (
                "lineup_net_diff",
                "lineup_avail_diff",
                "lineup_off_diff",
                "lineup_def_diff",
                "lineup_pace_diff",
                "lineup_three_diff",
            )
            + CURATED_SP_DEEP
        )
    )
    SP_OLD_COLS = tuple(
        dict.fromkeys(
            PURE_CORE_6
            + SPREAD_FULL_FEATS
            + (
                "lineup_net_diff",
                "lineup_avail_diff",
                "lineup_off_diff",
                "lineup_def_diff",
                "lineup_pace_diff",
                "lineup_three_diff",
            )
        )
    )

    X_tr, X_va, X_h26, X_s27 = (_mat(rs, SP_COLS, is_total=False) for rs in (tr, va, h26, s27))
    XO_tr, XO_va, XO_h26, XO_s27 = (_mat(rs, SP_OLD_COLS, is_total=False) for rs in (tr, va, h26, s27))
    tscv = TimeSeriesSplit(n_splits=5)

    # Stage-1 + Stage-2 low-variance Core Pure Mean (0% deep noise, 0% Vegas L)
    def _anchor(rs: list[dict[str, Any]], b6_v: np.ndarray, bf_v: np.ndarray, hg_v: np.ndarray) -> np.ndarray:
        return 0.70 * b6_v + 0.15 * bf_v + 0.15 * hg_v

    X6_tr, X6_va, X6_h26, X6_s27 = (_mat(rs, PURE_CORE_6, is_total=False) for rs in (tr, va, h26, s27))
    sc6 = StandardScaler().fit(X6_tr)
    r6 = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0), cv=tscv).fit(sc6.transform(X6_tr), y_tr)
    b6_tr, b6_va, b6_h26, b6_s27 = (r6.predict(sc6.transform(x)) for x in (X6_tr, X6_va, X6_h26, X6_s27))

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

    ab_tr = _anchor(tr, b6_tr, r_o.predict(sc_o.transform(XO_tr)), b6_tr + hg_o.predict(XO_tr))
    ab_va = _anchor(va, b6_va, r_o.predict(sc_o.transform(XO_va)), b6_va + hg_o.predict(XO_va))
    ab_h26 = _anchor(h26, b6_h26, r_o.predict(sc_o.transform(XO_h26)), b6_h26 + hg_o.predict(XO_h26))
    ab_s27 = _anchor(s27, b6_s27, r_o.predict(sc_o.transform(XO_s27)), b6_s27 + hg_o.predict(XO_s27))

    # 1) Baseline Pure Old (v14_pure_old, 0L: 0.5*b6 + 0.5*(0.40*b6 + 0.30*rF + 0.30*hg))
    mu_old_va = 0.5 * b6_va + 0.5 * (
        0.40 * b6_va + 0.30 * r_o.predict(sc_o.transform(XO_va)) + 0.30 * (b6_va + hg_o.predict(XO_va))
    )
    mu_old_h26 = 0.5 * b6_h26 + 0.5 * (
        0.40 * b6_h26 + 0.30 * r_o.predict(sc_o.transform(XO_h26)) + 0.30 * (b6_h26 + hg_o.predict(XO_h26))
    )
    mu_old_s27 = 0.5 * b6_s27 + 0.5 * (
        0.40 * b6_s27 + 0.30 * r_o.predict(sc_o.transform(XO_s27)) + 0.30 * (b6_s27 + hg_o.predict(XO_s27))
    )

    # 2) New Rich Pure Mean Models: OOF strictly inside Train (anchor computed inside each fold!)
    n_tr = len(tr)
    oof_ab = np.zeros(n_tr)
    oof_ridge = np.zeros(n_tr)
    oof_hgb_mse = np.zeros(n_tr)
    oof_hgb_l1 = np.zeros(n_tr)
    oof_xgb = np.zeros(n_tr)
    oof_q = np.zeros((n_tr, len(QUANTILES)))
    oof_mask = np.zeros(n_tr, dtype=bool)

    print("  Training Spread 5-fold OOF pure mean & quantile ensembles...", flush=True)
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
        ab_f_tr = _anchor(
            [], b6_f_tr, ro_f.predict(sco_f.transform(XO_tr[ti])), b6_f_tr + hgo_f.predict(XO_tr[ti])
        )
        ab_f_va = _anchor(
            [], b6_f_va, ro_f.predict(sco_f.transform(XO_tr[vi])), b6_f_va + hgo_f.predict(XO_tr[vi])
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

        for qi_idx, q in enumerate(QUANTILES):
            hq = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_depth=2,
                learning_rate=0.03,
                max_iter=100,
                min_samples_leaf=100,
                l2_regularization=60.0,
                random_state=100 + qi_idx,
            ).fit(X_tr[ti], res_t)
            oof_q[vi, qi_idx] = ab_f_va + hq.predict(X_tr[vi])

    # Fit optimal convex combination on Train OOF strictly for MSE + Huber!
    M_oof = np.column_stack(
        [oof_ridge[oof_mask], oof_hgb_mse[oof_mask], oof_hgb_l1[oof_mask], oof_xgb[oof_mask]]
    )
    y_oof_res = y_tr[oof_mask] - oof_ab[oof_mask]

    def _loss_w(w: np.ndarray) -> float:
        pred = M_oof @ w
        return float(np.mean((y_oof_res - pred) ** 2) + 25.0 * np.sum(w**2))

    res_w = minimize(
        _loss_w, np.array([0.50, 0.20, 0.15, 0.15]), bounds=[(0.40, 1.0), (0.0, 0.4), (0.0, 0.4), (0.0, 0.4)]
    )
    w_mean = res_w.x / max(1e-9, np.sum(res_w.x))
    print(
        f"  Spread Train-OOF weights [Ridge, HGB_MSE, HGB_L1, XGB]: {[round(float(x), 3) for x in w_mean]}",
        flush=True,
    )

    # Fit full Train models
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

    q_models: list[HistGradientBoostingRegressor] = []
    for qi_idx, q in enumerate(QUANTILES):
        q_models.append(
            HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_depth=2,
                learning_rate=0.03,
                max_iter=100,
                min_samples_leaf=100,
                l2_regularization=60.0,
                random_state=100 + qi_idx,
            ).fit(X_tr, y_tr - ab_tr)
        )

    def _pred_mu(ab: np.ndarray, X: np.ndarray, shrink: float = 1.0) -> np.ndarray:
        comp = np.column_stack(
            [r_full.predict(sc_full.transform(X)), hm_full.predict(X), hl_full.predict(X), xg_full.predict(X)]
        )
        return ab + shrink * (comp @ w_mean)

    def _pred_q(ab: np.ndarray, X: np.ndarray) -> np.ndarray:
        qm = np.column_stack([ab + m.predict(X) for m in q_models])
        return np.maximum.accumulate(qm, axis=1)

    mu_oof = oof_ab + (np.column_stack([oof_ridge, oof_hgb_mse, oof_hgb_l1, oof_xgb]) @ w_mean)

    # Heteroscedastic pure sigma model fit strictly on Train OOF residuals
    SIG_COLS = ("mar_sd_mean", "tot_sd_mean", "sos_3pr_sum", "rot_churn_sum", "u_sum", "b2b_rested_m")
    XS_oof_base = _mat([tr[i] for i in range(n_tr) if oof_mask[i]], SIG_COLS, is_total=False)
    XS_oof = np.column_stack([XS_oof_base, np.abs(mu_oof[oof_mask])])
    res_abs_oof = np.abs(y_tr[oof_mask] - mu_oof[oof_mask])
    sc_sig = StandardScaler().fit(XS_oof)
    mod_sig = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(
        sc_sig.transform(XS_oof), np.log(np.maximum(1.5, res_abs_oof))
    )
    k_sig = float(np.std(y_tr[oof_mask] - mu_oof[oof_mask], ddof=1)) / float(
        np.mean(np.exp(mod_sig.predict(sc_sig.transform(XS_oof))))
    )

    def _pred_sig(rs: list[dict[str, Any]], mu_v: np.ndarray, mult: float = 1.0) -> np.ndarray:
        xs = np.column_stack([_mat(rs, SIG_COLS, is_total=False), np.abs(mu_v)])
        raw = np.clip(mod_sig.predict(sc_sig.transform(xs)), 1.5, 3.2)
        return np.clip(mult * k_sig * np.exp(raw), 11.0, 32.0)

    sig_oof = np.zeros(n_tr)
    sig_oof[oof_mask] = _pred_sig([tr[i] for i in range(n_tr) if oof_mask[i]], mu_oof[oof_mask], 1.0)

    # Direct Pure Event Binomial LogLoss Classifier trained on synthetic spreads inside Train OOF
    EXTRA_COLS = ("tot_sd_mean", "rot_churn_sum")
    EX_oof_raw = _mat([tr[i] for i in range(n_tr) if oof_mask[i]], EXTRA_COLS, is_total=False)
    sc_ex = StandardScaler().fit(np.column_stack([sig_oof[oof_mask], EX_oof_raw]))
    EX_oof = sc_ex.transform(np.column_stack([sig_oof[oof_mask], EX_oof_raw]))

    Xs_clf, ys_clf, _ = _build_synthetic_thresholds(
        y_tr[oof_mask],
        mu_oof[oof_mask],
        sig_oof[oof_mask],
        oof_q[oof_mask],
        EX_oof,
        offsets=(-11.5, -7.5, -4.5, -2.5, -0.5, 0.5, 2.5, 4.5, 7.5, 11.5),
    )
    sc_clf = StandardScaler(with_mean=False).fit(Xs_clf)
    # Zero intercept so home/away symmetry is strictly preserved!
    clf_ev = LogisticRegression(C=0.25, fit_intercept=False, max_iter=1000).fit(
        sc_clf.transform(Xs_clf), ys_clf
    )
    print(f"  Spread Event LogLoss Clf coefs: {[round(float(c), 4) for c in clf_ev.coef_[0]]}", flush=True)

    # Predict splits
    mu_va, mu_h26, mu_s27 = (
        _pred_mu(ab, X, 1.0) for ab, X in [(ab_va, X_va), (ab_h26, X_h26), (ab_s27, X_s27)]
    )
    q_va, q_h26, q_s27 = (_pred_q(ab, X) for ab, X in [(ab_va, X_va), (ab_h26, X_h26), (ab_s27, X_s27)])
    sig_va = _pred_sig(va, mu_va, 1.0)
    sig_h26 = _pred_sig(h26, mu_h26, 1.0)
    sig_s27 = _pred_sig(s27, mu_s27, 1.0)

    # Calibrate residual shrink + Student-t df & sigma multiplier strictly on Val!
    thr_va = np.array([_sp_thr_asks(r, hist_cl, oc25)[0] for r in va], float)
    keep_va = np.abs(y_va - thr_va) > 1e-9
    y_ev_va = (y_va[keep_va] > thr_va[keep_va]).astype(float)

    best_shr = (1.0, _reg_metrics(y_va, mu_va)["rmse"])
    for shr_c in (0.0, 0.25, 0.50, 0.75, 1.00):
        rm_c = _reg_metrics(y_va, _pred_mu(ab_va, X_va, shr_c))["rmse"]
        if rm_c < best_shr[1]:
            best_shr = (shr_c, rm_c)
    best_shrink = best_shr[0]
    mu_va = 0.5 * mu_old_va + 0.5 * _pred_mu(ab_va, X_va, best_shrink)
    mu_h26 = 0.5 * mu_old_h26 + 0.5 * _pred_mu(ab_h26, X_h26, best_shrink)
    mu_s27 = 0.5 * mu_old_s27 + 0.5 * _pred_mu(ab_s27, X_s27, best_shrink)
    q_va = 0.5 * q_va + 0.5 * (mu_old_va[:, None] - mu_va[:, None] + q_va)
    q_h26 = 0.5 * q_h26 + 0.5 * (mu_old_h26[:, None] - mu_h26[:, None] + q_h26)
    q_s27 = 0.5 * q_s27 + 0.5 * (mu_old_s27[:, None] - mu_s27[:, None] + q_s27)
    sig_va = _pred_sig(va, mu_va, 1.0)
    sig_h26 = _pred_sig(h26, mu_h26, 1.0)
    sig_s27 = _pred_sig(s27, mu_s27, 1.0)
    print(
        f"  Val-selected deep residual shrink={best_shrink} -> Val RMSE={best_shr[1]:.3f} (vs old {_reg_metrics(y_va, mu_old_va)['rmse']:.3f})",
        flush=True,
    )

    best_cfg = (999.0, 1.0, 999.0)  # (df, mult, ll)
    for df_c in (8.0, 12.0, 20.0, 999.0):
        for mult_c in (1.00, 1.08, 1.16, 1.24, 1.32):
            pc = _student_t_cdf((mu_va[keep_va] - thr_va[keep_va]) / (mult_c * sig_va[keep_va]), df_c)
            ll = _prob_metrics(y_ev_va, pc)["ll"]
            if ll < best_cfg[2]:
                best_cfg = (df_c, mult_c, ll)
    best_df, best_mult, best_ll = best_cfg
    print(
        f"  Val-selected Student-t calibration: df={best_df}, sig_mult={best_mult} (Val LL={best_ll:.4f})",
        flush=True,
    )

    # Also calibrate Quantile & Event Clf temperatures on Val LogLoss before blending cleanly
    def _eval_raw(
        rs: list[dict[str, Any]], mu: np.ndarray, sig: np.ndarray, qm: np.ndarray
    ) -> dict[str, np.ndarray]:
        thr = np.array([_sp_thr_asks(r, hist_cl, oc25)[0] for r in rs], float)
        ex_raw = np.column_stack([sig, _mat(rs, EXTRA_COLS, is_total=False)])
        ex_sc = sc_ex.transform(ex_raw)
        xc = _featurize_clf_eval(mu, sig, qm, ex_sc, thr)
        p_t = _student_t_cdf((mu - thr) / (best_mult * sig), best_df)
        p_q = _quantile_prob_over(qm, thr, best_mult * sig, df_tail=best_df if best_df < 100 else 12.0)
        p_ev = clf_ev.predict_proba(sc_clf.transform(xc))[:, 1]
        return {"p_t": p_t, "p_quant": p_q, "p_ev_clf": p_ev}

    pv_raw = _eval_raw(va, mu_va, sig_va, q_va)
    tau_t, ll_t = _best_temp(pv_raw["p_t"][keep_va], y_ev_va)
    tau_q, ll_q = _best_temp(pv_raw["p_quant"][keep_va], y_ev_va)
    tau_e, ll_e = _best_temp(pv_raw["p_ev_clf"][keep_va], y_ev_va)
    print(
        f"  Val temp scaling: t tau={tau_t} ({ll_t:.4f}) | quant tau={tau_q} ({ll_q:.4f}) | ev_clf tau={tau_e} ({ll_e:.4f})",
        flush=True,
    )

    def _eval_split_probs(
        rs: list[dict[str, Any]], mu: np.ndarray, sig: np.ndarray, qm: np.ndarray
    ) -> dict[str, np.ndarray]:
        d = _eval_raw(rs, mu, sig, qm)
        return {
            "p_t": _temp_scale(d["p_t"], tau_t),
            "p_quant": _temp_scale(d["p_quant"], tau_q),
            "p_ev_clf": _temp_scale(d["p_ev_clf"], tau_e),
        }

    pv = _eval_split_probs(va, mu_va, sig_va, q_va)
    best_bw = (1.0, 0.0, 0.0, 999.0)
    for wt in (0.0, 0.25, 0.5, 0.75, 1.0):
        for wq in (0.0, 0.25, 0.5, 0.75, 1.0):
            for we in (0.0, 0.25, 0.5, 0.75, 1.0):
                if abs(wt + wq + we - 1.0) > 1e-6:
                    continue
                pb = wt * pv["p_t"][keep_va] + wq * pv["p_quant"][keep_va] + we * pv["p_ev_clf"][keep_va]
                ll = _prob_metrics(y_ev_va, pb)["ll"]
                if ll < best_bw[3]:
                    best_bw = (wt, wq, we, ll)
    wt_opt, wq_opt, we_opt, ll_opt = best_bw
    print(
        f"  Val-selected Pure-Prob Blend [t={wt_opt}, quant={wq_opt}, ev_clf={we_opt}] -> Val LL={ll_opt:.4f}",
        flush=True,
    )

    # Also build v13_champ baseline for side-by-side reference
    v13_va = np.array(
        [score_spread_v13_home(sp_art, r["pure"], _sp_thr_asks(r, hist_cl, oc25)[0])["p_home"] for r in va],
        float,
    )
    v13_h26 = np.array(
        [score_spread_v13_home(sp_art, r["pure"], _sp_thr_asks(r, hist_cl, oc25)[0])["p_home"] for r in h26],
        float,
    )
    v13_s27 = np.array(
        [score_spread_v13_home(sp_art, r["pure"], _sp_thr_asks(r, hist_cl, oc25)[0])["p_home"] for r in s27],
        float,
    )

    def _make_dict(
        rs: list[dict[str, Any]],
        mu_o: np.ndarray,
        mu: np.ndarray,
        sig: np.ndarray,
        qm: np.ndarray,
        v13: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        thr = np.array([_sp_thr_asks(r, hist_cl, oc25)[0] for r in rs], float)
        d = _eval_split_probs(rs, mu, sig, qm)
        p_blend = wt_opt * d["p_t"] + wq_opt * d["p_quant"] + we_opt * d["p_ev_clf"]
        # Pure v14_old gauss
        sig_o = 13.85
        p_old = _cdf_vec((mu_o - thr) / sig_o)
        mods = {
            "v13_champ(ref)": v13,
            "v14_pure_old": p_old,
            "v15_t_dist": d["p_t"],
            "v15_quant_cdf": d["p_quant"],
            "v15_ev_clf": d["p_ev_clf"],
            "v15_pure_prob": p_blend,
        }
        mus = {
            "v14_pure_old": mu_o,
            "v15_t_dist": mu,
            "v15_quant_cdf": qm[:, 4],  # q50 median
            "v15_pure_prob": mu,
        }
        sigs = {
            "v14_pure_old": np.full(len(mu_o), sig_o),
            "v15_t_dist": best_mult * sig,
            "v15_pure_prob": best_mult * sig,
        }
        return mods, mus, sigs

    mv, muv, sigv = _make_dict(va, mu_old_va, mu_va, sig_va, q_va, v13_va)
    mh, muh, sigh = _make_dict(h26, mu_old_h26, mu_h26, sig_h26, q_h26, v13_h26)
    ms, mus, sigs = _make_dict(s27, mu_old_s27, mu_s27, sig_s27, q_s27, v13_s27)

    _print_eval_block(
        "SPREAD VAL (2025-11-03..2026-02-22)",
        va,
        mv,
        is_spread=True,
        y_true=y_va,
        hist_cl=hist_cl,
        oc25=oc25,
        mus=muv,
        sigs=sigv,
    )
    _print_eval_block(
        "SPREAD HOLDOUT26 (2026-02-23..2026-06-30)",
        h26,
        mh,
        is_spread=True,
        y_true=y_h26,
        hist_cl=hist_cl,
        oc25=oc25,
        mus=muh,
        sigs=sigh,
    )
    _print_eval_block(
        "SPREAD S27 (2026-10-20..2026-12-11)",
        s27,
        ms,
        is_spread=True,
        y_true=y_s27,
        hist_cl=hist_cl,
        oc25=oc25,
        mus=mus,
        sigs=sigs,
    )

    # Also check Straight-Up Winner Accuracy P(Home Margin > 0) purely from event probabilities!
    print("\n--- SPREAD STRAIGHT-UP WINNER CHECK: P(Margin > 0) ---")
    for label, rs, mu, sig, qm, mu_o in [
        ("Val", va, mu_va, sig_va, q_va, mu_old_va),
        ("H26", h26, mu_h26, sig_h26, q_h26, mu_old_h26),
        ("S27", s27, mu_s27, sig_s27, q_s27, mu_old_s27),
    ]:
        ym = np.array([float(r["margin"]) for r in rs], float)
        nz = ym != 0.0
        y_su = (ym[nz] > 0.0).astype(float)
        zero_thr = np.zeros(len(rs), float)
        ex_sc = sc_ex.transform(np.column_stack([sig, _mat(rs, EXTRA_COLS, is_total=False)]))
        p_t0 = _student_t_cdf(mu / (best_mult * sig), best_df)
        p_q0 = _quantile_prob_over(qm, zero_thr, best_mult * sig, df_tail=best_df if best_df < 100 else 12.0)
        p_e0 = clf_ev.predict_proba(sc_clf.transform(_featurize_clf_eval(mu, sig, qm, ex_sc, zero_thr)))[:, 1]
        p_su = wt_opt * p_t0 + wq_opt * p_q0 + we_opt * p_e0
        p_old0 = _cdf_vec(mu_o / 13.85)
        pm_new = _prob_metrics(y_su, p_su[nz])
        pm_old = _prob_metrics(y_su, p_old0[nz])
        print(
            f"  {label:4s} (n={len(y_su)}): v14_old SU Acc={pm_old['acc'] * 100:.2f}% LL={pm_old['ll']:.4f} | v15_pure_prob SU Acc={pm_new['acc'] * 100:.2f}% LL={pm_new['ll']:.4f}"
        )

    return {"best_df": best_df, "best_mult": best_mult, "weights": (wt_opt, wq_opt, we_opt)}


def run_total_study(
    rows_all: list[dict[str, Any]],
    hist_cl: dict[str, Any],
    oc25: dict[str, Any],
) -> dict[str, Any]:
    print("\n" + "#" * 110)
    print("TOTALS PURE EVENT-PROBABILITY STUDY (0% L, 0% ANCHORS, 0% TARGET-(b) BLINDSPOT)")
    print("#" * 110)

    tr = [r for r in rows_all if r.get("tot_pure") is not None and r["date"] < VAL_START]
    va = [
        r
        for r in rows_all
        if r.get("tot_pure") is not None
        and VAL_START <= r["date"] < HOLDOUT_START
        and _tot_thr_asks(r, hist_cl, oc25) is not None
    ]
    h26 = [
        r
        for r in rows_all
        if r.get("tot_pure") is not None
        and HOLDOUT_START <= r["date"] < S27_START
        and _tot_thr_asks(r, hist_cl, oc25) is not None
    ]
    s27 = [
        r
        for r in rows_all
        if r.get("tot_pure") is not None and r["date"] >= S27_START and r.get("pm_tot_mkt") is not None
    ]

    y_tr = np.array([float(r["actual_total"]) for r in tr], float)
    y_va = np.array([float(r["actual_total"]) for r in va], float)
    y_h26 = np.array([float(r["actual_total"]) for r in h26], float)
    y_s27 = np.array([float(r["actual_total"]) for r in s27], float)

    TOT_COLS = tuple(
        dict.fromkeys(
            TOTAL_ORTHO_BASE + TOTAL_LEVEL_FIX + TOTAL_LINEUP_SUMS + TOTAL_DEEP_FEATS + TOTAL_PURE_PROB_EXTRA
        )
    )
    TOT_OLD_COLS = tuple(dict.fromkeys(TOTAL_ORTHO_BASE + TOTAL_LINEUP_SUMS))

    def _anchor(rs: list[dict[str, Any]]) -> np.ndarray:
        return np.array(
            [0.55 * float(r["tot_pure"]["base_4layer"]) + 0.45 * float(r["deep"]["sos_tot_f"]) for r in rs],
            float,
        )

    def _base4(rs: list[dict[str, Any]]) -> np.ndarray:
        return np.array([float(r["tot_pure"]["base_4layer"]) for r in rs], float)

    ab_tr, ab_va, ab_h26, ab_s27 = (_anchor(rs) for rs in (tr, va, h26, s27))
    b4_tr, b4_va, b4_h26, b4_s27 = (_base4(rs) for rs in (tr, va, h26, s27))

    XT_tr, XT_va, XT_h26, XT_s27 = (_mat(rs, TOT_COLS, is_total=True) for rs in (tr, va, h26, s27))
    XO_tr, XO_va, XO_h26, XO_s27 = (_mat(rs, TOT_OLD_COLS, is_total=True) for rs in (tr, va, h26, s27))

    tscv = TimeSeriesSplit(n_splits=5)

    # 1) Baseline Pure Old (v15_old, 0L)
    sc_o = StandardScaler().fit(XO_tr)
    r_o = RidgeCV(alphas=(200.0, 800.0, 2500.0, 8000.0), cv=tscv).fit(sc_o.transform(XO_tr), y_tr - b4_tr)
    hg_o = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.03,
        max_iter=110,
        min_samples_leaf=75,
        l2_regularization=40.0,
        random_state=42,
    ).fit(XO_tr, y_tr - b4_tr)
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
    ).fit(XO_tr, y_tr - b4_tr)
    mu_old_va = (
        b4_va
        + 0.45 * hg_o.predict(XO_va)
        + 0.45 * xg_o.predict(XO_va)
        + 0.10 * r_o.predict(sc_o.transform(XO_va))
    )
    mu_old_h26 = (
        b4_h26
        + 0.45 * hg_o.predict(XO_h26)
        + 0.45 * xg_o.predict(XO_h26)
        + 0.10 * r_o.predict(sc_o.transform(XO_h26))
    )
    mu_old_s27 = (
        b4_s27
        + 0.45 * hg_o.predict(XO_s27)
        + 0.45 * xg_o.predict(XO_s27)
        + 0.10 * r_o.predict(sc_o.transform(XO_s27))
    )

    # 2) New Rich Pure Total Distribution & Quantile CDF Models inside Train OOF
    n_tr = len(tr)
    oof_ab = np.zeros(n_tr)
    oof_ridge = np.zeros(n_tr)
    oof_hgb_mse = np.zeros(n_tr)
    oof_hgb_l1 = np.zeros(n_tr)
    oof_xgb = np.zeros(n_tr)
    oof_q = np.zeros((n_tr, len(QUANTILES)))
    oof_mask = np.zeros(n_tr, dtype=bool)

    print("  Training Totals 5-fold OOF pure mean & quantile ensembles...", flush=True)
    for ti, vi in tscv.split(XT_tr):
        oof_mask[vi] = True
        oof_ab[vi] = ab_tr[vi]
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

        for qi_idx, q in enumerate(QUANTILES):
            hq = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_depth=2,
                learning_rate=0.03,
                max_iter=110,
                min_samples_leaf=95,
                l2_regularization=60.0,
                random_state=200 + qi_idx,
            ).fit(XT_tr[ti], res_t)
            oof_q[vi, qi_idx] = ab_tr[vi] + hq.predict(XT_tr[vi])

    # Blend mean vs L1 median weights strictly on Train OOF
    M_oof = np.column_stack(
        [oof_ridge[oof_mask], oof_hgb_mse[oof_mask], oof_hgb_l1[oof_mask], oof_xgb[oof_mask]]
    )
    y_oof_res = y_tr[oof_mask] - oof_ab[oof_mask]

    def _loss_w(w: np.ndarray) -> float:
        pred = M_oof @ w
        return float(np.mean((y_oof_res - pred) ** 2) + 25.0 * np.sum(w**2))

    res_w = minimize(_loss_w, np.array([0.25, 0.30, 0.20, 0.25]), bounds=[(0.0, 1.0)] * 4)
    w_mean = res_w.x / max(1e-9, np.sum(res_w.x))
    print(
        f"  Totals Train-OOF weights [Ridge, HGB_MSE, HGB_L1, XGB]: {[round(float(x), 3) for x in w_mean]}",
        flush=True,
    )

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

    q_models: list[HistGradientBoostingRegressor] = []
    for qi_idx, q in enumerate(QUANTILES):
        q_models.append(
            HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_depth=2,
                learning_rate=0.03,
                max_iter=110,
                min_samples_leaf=95,
                l2_regularization=60.0,
                random_state=200 + qi_idx,
            ).fit(XT_tr, y_tr - ab_tr)
        )

    def _pred_mu(ab: np.ndarray, X: np.ndarray) -> np.ndarray:
        comp = np.column_stack(
            [r_full.predict(sc_full.transform(X)), hm_full.predict(X), hl_full.predict(X), xg_full.predict(X)]
        )
        return ab + (comp @ w_mean)

    def _pred_q(ab: np.ndarray, X: np.ndarray) -> np.ndarray:
        qm = np.column_stack([ab + m.predict(X) for m in q_models])
        return np.maximum.accumulate(qm, axis=1)

    mu_oof = oof_ab + (np.column_stack([oof_ridge, oof_hgb_mse, oof_hgb_l1, oof_xgb]) @ w_mean)

    SIG_COLS = (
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

    def _tot_sig_mat(rs: list[dict[str, Any]]) -> np.ndarray:
        base_m = _mat(rs, SIG_COLS, is_total=True)
        epist = np.array(
            [abs(float(r["tot_pure"]["base_4layer"]) - float(r["deep"]["sos_tot_f"])) for r in rs],
            dtype=float,
        )
        return np.column_stack([base_m, epist])

    XS_oof = _tot_sig_mat([tr[i] for i in range(n_tr) if oof_mask[i]])
    res_abs_oof = np.abs(y_tr[oof_mask] - mu_oof[oof_mask])
    sc_sig = StandardScaler().fit(XS_oof)
    mod_sig = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(
        sc_sig.transform(XS_oof), np.log(np.maximum(2.0, res_abs_oof))
    )
    k_sig = float(np.std(y_tr[oof_mask] - mu_oof[oof_mask], ddof=1)) / float(
        np.mean(np.exp(mod_sig.predict(sc_sig.transform(XS_oof))))
    )

    def _pred_sig(rs: list[dict[str, Any]], mult: float = 1.0) -> np.ndarray:
        xs = _tot_sig_mat(rs)
        raw = np.clip(mod_sig.predict(sc_sig.transform(xs)), 1.5, 3.3)
        return np.clip(mult * k_sig * np.exp(raw), 15.5, 36.0)

    sig_oof = np.zeros(n_tr)
    sig_oof[oof_mask] = _pred_sig([tr[i] for i in range(n_tr) if oof_mask[i]], 1.0)

    # Synthetic-threshold Total Event Classifier (models OT skew + exact P(Total > T) LogLoss!)
    EXTRA_COLS = ("p_close_game_ot", "p_blowout_risk")
    EX_oof_raw = np.column_stack(
        [sig_oof[oof_mask], _mat([tr[i] for i in range(n_tr) if oof_mask[i]], EXTRA_COLS, is_total=True)]
    )
    sc_ex = StandardScaler().fit(EX_oof_raw)
    EX_oof = sc_ex.transform(EX_oof_raw)
    Xs_clf, ys_clf, _ = _build_synthetic_thresholds(
        y_tr[oof_mask],
        mu_oof[oof_mask] - 0.5,
        sig_oof[oof_mask],
        oof_q[oof_mask],
        EX_oof,
        offsets=(-15.5, -10.5, -6.5, -3.5, -1.5, -0.5, 0.5, 1.5, 3.5, 6.5, 10.5, 15.5),
    )
    sc_clf = StandardScaler(with_mean=False).fit(Xs_clf)
    clf_ev = LogisticRegression(C=0.25, fit_intercept=False, max_iter=1000).fit(
        sc_clf.transform(Xs_clf), ys_clf
    )
    print(f"  Total Event LogLoss Clf coefs={[round(float(c), 4) for c in clf_ev.coef_[0]]}", flush=True)

    mu_va, mu_h26, mu_s27 = (
        _pred_mu(ab, X) for ab, X in [(ab_va, XT_va), (ab_h26, XT_h26), (ab_s27, XT_s27)]
    )
    q_va, q_h26, q_s27 = (_pred_q(ab, X) for ab, X in [(ab_va, XT_va), (ab_h26, XT_h26), (ab_s27, XT_s27)])
    sig_va, sig_h26, sig_s27 = (_pred_sig(rs, 1.0) for rs in (va, h26, s27))

    thr_va = np.array([_tot_thr_asks(r, hist_cl, oc25)[0] for r in va], float)
    keep_va = np.abs(y_va - thr_va) > 1e-9
    y_ev_va = (y_va[keep_va] > thr_va[keep_va]).astype(float)

    best_cfg = (999.0, 1.0, 0.0, 999.0)  # (df, mult, ot_med_shift, ll)
    for df_c in (8.0, 12.0, 20.0, 999.0):
        for mult_c in (1.00, 1.08, 1.16, 1.24, 1.32):
            for shift_c in (0.0, -0.5, -1.0):
                pc = _student_t_cdf(
                    ((mu_va[keep_va] + shift_c) - thr_va[keep_va]) / (mult_c * sig_va[keep_va]), df_c
                )
                ll = _prob_metrics(y_ev_va, pc)["ll"]
                if ll < best_cfg[3]:
                    best_cfg = (df_c, mult_c, shift_c, ll)
    best_df, best_mult, best_shift, best_ll = best_cfg
    print(
        f"  Val-selected Totals Student-t: df={best_df}, sig_mult={best_mult}, median_shift={best_shift} (Val LL={best_ll:.4f})",
        flush=True,
    )

    def _eval_raw(
        rs: list[dict[str, Any]], mu: np.ndarray, sig: np.ndarray, qm: np.ndarray
    ) -> dict[str, np.ndarray]:
        thr = np.array([_tot_thr_asks(r, hist_cl, oc25)[0] for r in rs], float)
        ex_sc = sc_ex.transform(np.column_stack([sig, _mat(rs, EXTRA_COLS, is_total=True)]))
        xc = _featurize_clf_eval(mu, sig, qm, ex_sc, thr)
        p_t = _student_t_cdf(((mu + best_shift) - thr) / (best_mult * sig), best_df)
        p_q = _quantile_prob_over(qm, thr, best_mult * sig, df_tail=best_df if best_df < 100 else 12.0)
        p_ev = clf_ev.predict_proba(sc_clf.transform(xc))[:, 1]
        return {"p_t": p_t, "p_quant": p_q, "p_ev_clf": p_ev}

    pv_raw = _eval_raw(va, mu_va, sig_va, q_va)
    tau_t, ll_t = _best_temp(pv_raw["p_t"][keep_va], y_ev_va)
    tau_q, ll_q = _best_temp(pv_raw["p_quant"][keep_va], y_ev_va)
    tau_e, ll_e = _best_temp(pv_raw["p_ev_clf"][keep_va], y_ev_va)
    print(
        f"  Val Totals temp scaling: t tau={tau_t} ({ll_t:.4f}) | quant tau={tau_q} ({ll_q:.4f}) | ev_clf tau={tau_e} ({ll_e:.4f})",
        flush=True,
    )

    def _eval_split_probs(
        rs: list[dict[str, Any]], mu: np.ndarray, sig: np.ndarray, qm: np.ndarray
    ) -> dict[str, np.ndarray]:
        d = _eval_raw(rs, mu, sig, qm)
        return {
            "p_t": _temp_scale(d["p_t"], tau_t),
            "p_quant": _temp_scale(d["p_quant"], tau_q),
            "p_ev_clf": _temp_scale(d["p_ev_clf"], tau_e),
        }

    pv = _eval_split_probs(va, mu_va, sig_va, q_va)
    best_bw = (1.0, 0.0, 0.0, 999.0)
    for wt in (0.0, 0.25, 0.5, 0.75, 1.0):
        for wq in (0.0, 0.25, 0.5, 0.75, 1.0):
            for we in (0.0, 0.25, 0.5, 0.75, 1.0):
                if abs(wt + wq + we - 1.0) > 1e-6:
                    continue
                pb = wt * pv["p_t"][keep_va] + wq * pv["p_quant"][keep_va] + we * pv["p_ev_clf"][keep_va]
                ll = _prob_metrics(y_ev_va, pb)["ll"]
                if ll < best_bw[3]:
                    best_bw = (wt, wq, we, ll)
    wt_opt, wq_opt, we_opt, ll_opt = best_bw
    print(
        f"  Val-selected Totals Pure-Prob Blend [t={wt_opt}, quant={wq_opt}, ev_clf={we_opt}] -> Val LL={ll_opt:.4f}",
        flush=True,
    )

    def _make_dict(
        rs: list[dict[str, Any]], mu_o: np.ndarray, mu: np.ndarray, sig: np.ndarray, qm: np.ndarray
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        thr = np.array([_tot_thr_asks(r, hist_cl, oc25)[0] for r in rs], float)
        anch = np.array(
            [float((r.get("espn_tot_27") or {}).get("anchor_total") or thr[i]) for i, r in enumerate(rs)],
            float,
        )
        d = _eval_split_probs(rs, mu, sig, qm)
        p_blend = wt_opt * d["p_t"] + wq_opt * d["p_quant"] + we_opt * d["p_ev_clf"]
        mods = {
            "v14_anchor(ref)": _cdf_vec((anch - thr) / 18.27),
            "v15_pure_old": _cdf_vec((mu_o - thr) / 19.5),
            "v16_t_dist": d["p_t"],
            "v16_quant_cdf": d["p_quant"],
            "v16_ev_clf": d["p_ev_clf"],
            "v16_pure_prob": p_blend,
        }
        mus = {
            "v15_pure_old": mu_o,
            "v16_t_dist": mu + best_shift,
            "v16_quant_cdf": qm[:, 4],
            "v16_pure_prob": mu + best_shift,
        }
        sigs = {
            "v15_pure_old": np.full(len(mu_o), 19.5),
            "v16_t_dist": best_mult * sig,
            "v16_pure_prob": best_mult * sig,
        }
        return mods, mus, sigs

    mv, muv, sigv = _make_dict(va, mu_old_va, mu_va, sig_va, q_va)
    mh, muh, sigh = _make_dict(h26, mu_old_h26, mu_h26, sig_h26, q_h26)
    ms, mus, sigs = _make_dict(s27, mu_old_s27, mu_s27, sig_s27, q_s27)

    _print_eval_block(
        "TOTALS VAL (2025-11-03..2026-02-22)",
        va,
        mv,
        is_spread=False,
        y_true=y_va,
        hist_cl=hist_cl,
        oc25=oc25,
        mus=muv,
        sigs=sigv,
    )
    _print_eval_block(
        "TOTALS HOLDOUT26 (2026-02-23..2026-06-30)",
        h26,
        mh,
        is_spread=False,
        y_true=y_h26,
        hist_cl=hist_cl,
        oc25=oc25,
        mus=muh,
        sigs=sigh,
    )
    _print_eval_block(
        "TOTALS S27 (2026-10-20..2026-12-11)",
        s27,
        ms,
        is_spread=False,
        y_true=y_s27,
        hist_cl=hist_cl,
        oc25=oc25,
        mus=mus,
        sigs=sigs,
    )

    return {
        "best_df": best_df,
        "best_mult": best_mult,
        "best_shift": best_shift,
        "weights": (wt_opt, wq_opt, we_opt),
    }


def main() -> None:
    rows = pickle.loads(CACHE_PATH.read_bytes())["rows"]
    _, sp_art = load_spread_v13_artifacts(REPO)
    hist_cl = _load_hist_closes()
    oc25 = _load_open_close_2025_26()
    run_spread_study(rows, sp_art, hist_cl, oc25)
    run_total_study(rows, hist_cl, oc25)


if __name__ == "__main__":
    main()
