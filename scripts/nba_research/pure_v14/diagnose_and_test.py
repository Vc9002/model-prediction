"""Diagnose Pure-Basketball Spread & ML Upgrades (Zero ESPN / Zero PM / Zero Spread-Line L).

Checks:
1. Where does `nba-spread-v13` differ from `P_ridge_6_dyn` & `P_blend_dyn`?
   Is `P_blend` / `P_ridge_6` slightly over-dispersed on margin, or missing pure ortho weights,
   or relying on `L`-anchoring inside `ATS_Res` / `ATS_L2`?
2. Pure-only NLL Joint (mu, sigma) & Pure Ortho-Residual models (0 market / 0 L inputs).
3. Compact Pure ML candidates (`nba-ml-v13` + compact ortho + spread-coherent P(Margin > 0)).

Percentages and cents ONLY.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
SPREAD_CACHE = REPO / "outputs" / "nba" / "spread_v13" / "dataset_cache.pkl"
ML_CACHE = REPO / "outputs" / "nba" / "ml_v13" / "dataset_cache.pkl"
NORM = NormalDist()
FEE_COEFF = 0.06

VAL_START = "2025-11-03"
HOLDOUT_START = "2026-02-23"
S27_START = "2026-10-20"
FRESH_START = "2026-12-06"
L15_START = "2026-11-28"
L30_START = "2026-11-13"

PURE_CORE_6 = ("m_v10", "m_c9", "m_c10", "m_90", "m_exavail", "warm_elo_mid_logit")
COMPACT_ORTHO = (
    "inj_delta_m",
    "c9_shift_m",
    "m_90_minus_c10",
    "inj_lost_pts_diff",
    "inj_lost_def_diff",
    "fg3_hot_hand_diff",
    "ts_hot_hand_diff",
    "jet_lag_diff",
    "rested_vs_b2b",
    "b2b_away_road",
    "alt_away_tired",
    "venue_split_gated",
    "pythag_minus_elo_diff",
    "tm_trend_gap",
    "adj_margin_s",
)


def _norm_cdf_vec(z: np.ndarray) -> np.ndarray:
    return np.array([NORM.cdf(float(x)) for x in z], dtype=float)


def _mat(rs: list[dict[str, Any]], cols: tuple[str, ...]) -> np.ndarray:
    return np.nan_to_num(
        np.array([[float(r["pure"].get(c, 0.0) or 0.0) for c in cols] for r in rs], float),
        nan=0.0,
    )


def _pm_fee(ask: float) -> float:
    return FEE_COEFF * ask * (1.0 - ask)


def _eval_prob(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return {
        "n": len(y),
        "acc": float(np.mean((pc >= 0.5) == (y >= 0.5))),
        "brier": float(np.mean((pc - y) ** 2)),
        "ll": float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))),
    }


def _eval_spread_pm(rows: list[dict[str, Any]], p_home: np.ndarray) -> dict[str, Any]:
    buckets: dict[str, list[tuple[float, float]]] = {"maj": [], "g0": [], "g2": [], "g35": []}
    for i, r in enumerate(rows):
        sm = r["spread_mkt"]
        act = float(r["margin"])
        L = float(sm["threshold_home_margin"])
        if abs(act - L) < 1e-9:
            continue
        yh = 1.0 if act > L else 0.0
        ph = float(p_home[i])
        pick_h = ph >= 0.5
        p_sel = ph if pick_h else (1.0 - ph)
        ask = float(sm["ask_home"] if pick_h else sm["ask_away"])
        win = (yh > 0.5) if pick_h else (yh < 0.5)
        edge = p_sel - ask
        nc = min(0.999, ask + _pm_fee(ask))
        pnl = ((1.0 - nc) / nc) if win else -1.0
        it = (1.0 if win else 0.0, pnl)
        buckets["maj"].append(it)
        if edge >= 0.0:
            buckets["g0"].append(it)
        if edge >= 0.02:
            buckets["g2"].append(it)
        if edge >= 0.035:
            buckets["g35"].append(it)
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


def _eval_ml_pm(rows: list[dict[str, Any]], p_home: np.ndarray) -> dict[str, Any]:
    buckets: dict[str, list[tuple[float, float]]] = {"maj": [], "g15": [], "n0": [], "n2": []}
    for i, r in enumerate(rows):
        live = r["market"]["live"]
        ha, aa = float(live["ha"]), float(live["aa"])
        yh = float(r["y"])
        ph = float(p_home[i])
        pick_h = ph >= 0.5
        p_sel = ph if pick_h else (1.0 - ph)
        ask = ha if pick_h else aa
        win = (yh > 0.5) if pick_h else (yh < 0.5)
        raw_edge = p_sel - ask
        net_edge = raw_edge - _pm_fee(ask)
        nc = min(0.999, ask + _pm_fee(ask))
        pnl = ((1.0 - nc) / nc) if win else -1.0
        it = (1.0 if win else 0.0, pnl)
        buckets["maj"].append(it)
        if raw_edge >= 0.015:
            buckets["g15"].append(it)
        if net_edge >= 0.0:
            buckets["n0"].append(it)
        if net_edge >= 0.02:
            buckets["n2"].append(it)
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


def main() -> None:
    # --- PART 1: SPREAD ---
    sc = pickle.loads(SPREAD_CACHE.read_bytes())
    rows = sc["rows"]
    tr = [r for r in rows if r["date"] < VAL_START]
    va = [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26 = [r for r in rows if HOLDOUT_START <= r["date"] < S27_START]
    s27 = [r for r in rows if r["date"] >= S27_START and r.get("spread_mkt") is not None]

    y_tr = np.array([float(r["margin"]) for r in tr], float)
    y_va = np.array([float(r["margin"]) for r in va], float)
    y_h26 = np.array([float(r["margin"]) for r in h26], float)
    y_s27 = np.array([float(r["margin"]) for r in s27], float)
    s27_L = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in s27], float)
    s27_y = np.array([1.0 if y_s27[i] > s27_L[i] else 0.0 for i in range(len(s27))], float)

    # Fit compact pure core + pure ortho residual model (0% market/L)
    X6_tr, X6_va, X6_h26, X6_s27 = (_mat(rs, PURE_CORE_6) for rs in (tr, va, h26, s27))
    XO_tr, XO_va, XO_h26, XO_s27 = (_mat(rs, COMPACT_ORTHO) for rs in (tr, va, h26, s27))
    XC_tr = np.hstack([X6_tr, XO_tr])
    XC_va = np.hstack([X6_va, XO_va])
    XC_h26 = np.hstack([X6_h26, XO_h26])
    XC_s27 = np.hstack([X6_s27, XO_s27])

    sc6 = StandardScaler().fit(X6_tr)
    r6 = RidgeCV(alphas=(10.0, 50.0, 200.0, 800.0, 3000.0, 8000.0)).fit(sc6.transform(X6_tr), y_tr)
    tscv = TimeSeriesSplit(n_splits=5)
    scC = StandardScaler().fit(XC_tr)
    rC = RidgeCV(alphas=(200.0, 600.0, 1500.0, 4000.0, 10000.0), cv=tscv).fit(scC.transform(XC_tr), y_tr)

    # Pure Engine artifact for runtime P_blend & sig_dyn & nba-spread-v13
    from model_prediction.models.nba_spread_v13 import load_spread_v13_artifacts, score_spread_v13_home

    _, eng = load_spread_v13_artifacts(REPO)
    s27_v13 = []
    s27_r6_m = []
    s27_blend_m = []
    s27_sig_dyn = []
    for i, r in enumerate(s27):
        sc_res = score_spread_v13_home(eng, r["pure"], float(s27_L[i]), is_playoff=bool(r.get("is_playoff")))
        s27_v13.append(sc_res["p_home"])
        s27_r6_m.append(sc_res["m6_margin"])
        s27_blend_m.append(sc_res["p_blend_margin"])
        s27_sig_dyn.append(sc_res["sig_dyn"])
    s27_v13_a = np.array(s27_v13)
    s27_r6_a = np.array(s27_r6_m)
    s27_bl_a = np.array(s27_blend_m)
    s27_sig_a = np.array(s27_sig_dyn)

    # Gaussian NLL Joint Pure Optimization: optimize alpha (shrinkage/bias on [1, m_r6, XO]) and beta_sig on Train OOF!
    # Wait: test on Train OOF first, check Val!
    oof_r6 = np.zeros(len(tr))
    oof_rC = np.zeros(len(tr))
    oof_mask = np.zeros(len(tr), dtype=bool)
    for ti, vi in tscv.split(X6_tr):
        oof_mask[vi] = True
        s6 = StandardScaler().fit(X6_tr[ti])
        oof_r6[vi] = (
            RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0))
            .fit(s6.transform(X6_tr[ti]), y_tr[ti])
            .predict(s6.transform(X6_tr[vi]))
        )
        sC = StandardScaler().fit(XC_tr[ti])
        oof_rC[vi] = (
            RidgeCV(alphas=(400.0, 1500.0, 4000.0, 10000.0))
            .fit(sC.transform(XC_tr[ti]), y_tr[ti])
            .predict(sC.transform(XC_tr[vi]))
        )

    def _sig_feats(rs: list[dict[str, Any]], mu: np.ndarray) -> np.ndarray:
        return np.array(
            [
                [
                    abs(float(mu[i])),
                    max(0.0, abs(float(mu[i])) - 8.0),
                    float(r["pure"]["pace_mean_f"]),
                    float(r["pure"]["u_sum"]),
                    float(r["pure"]["b2b_h"]) + float(r["pure"]["b2b_a"]),
                    float(r["pure"]["repl_sum"]),
                ]
                for i, r in enumerate(rs)
            ],
            float,
        )

    sc_sig = StandardScaler().fit(
        _sig_feats([tr[i] for i in range(len(tr)) if oof_mask[i]], oof_r6[oof_mask])
    )
    Xs_tr = sc_sig.transform(_sig_feats([tr[i] for i in range(len(tr)) if oof_mask[i]], oof_r6[oof_mask]))
    ym_oof = y_tr[oof_mask]
    mC_oof = oof_rC[oof_mask]

    # Joint Gaussian NLL over margin scale `g` + sigma linear weights `(c0, c_feats)` on Train OOF
    def _gauss_nll(params: np.ndarray) -> float:
        g = params[0]
        b0 = params[1]
        log_s0 = params[2]
        w_s = params[3:]
        mu = b0 + g * mC_oof
        sig = np.clip(np.exp(log_s0 + Xs_tr @ w_s), 10.5, 18.5)
        nll = 0.5 * np.mean(2.0 * np.log(sig) + ((ym_oof - mu) / sig) ** 2)
        reg = 0.002 * float(np.sum(w_s**2)) + 0.005 * ((g - 1.0) ** 2)
        return float(nll + reg)

    x0 = np.array([1.0, 0.0, math.log(13.6)] + [0.0] * Xs_tr.shape[1])
    res_g = minimize(_gauss_nll, x0, method="BFGS")
    g_opt, b0_opt, ls0_opt, ws_opt = res_g.x[0], res_g.x[1], res_g.x[2], res_g.x[3:]

    def _pure_nll_predict(
        rs: list[dict[str, Any]], XC: np.ndarray, X6: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        mu = b0_opt + g_opt * rC.predict(scC.transform(XC))
        mu6 = r6.predict(sc6.transform(X6))
        sig = np.clip(np.exp(ls0_opt + sc_sig.transform(_sig_feats(rs, mu6)) @ ws_opt), 10.5, 18.5)
        return mu, sig

    _mu_s27_nll, _sig_s27_nll = _pure_nll_predict(s27, XC_s27, X6_s27)
    mu_s27_nll, sig_s27_nll = _mu_s27_nll, _sig_s27_nll

    # Also test pure shrinkage on P_blend (Pure NBA calibration: slope on Val or Train)
    # Wait: check regression slope of actual y_s27 vs s27_bl_a (for insight) and vs Val/H26!
    rC_va = rC.predict(scC.transform(XC_va))
    rC_h26 = rC.predict(scC.transform(XC_h26))
    rC_s27 = rC.predict(scC.transform(XC_s27))

    # Print diagnostic slopes (Margin actual ~ a + b * mu_pred)
    for name, m_va_p, m_h26_p, m_s27_p in [
        ("r6 (6 feats)", r6.predict(sc6.transform(X6_va)), r6.predict(sc6.transform(X6_h26)), s27_r6_a),
        ("rC (6+15 ortho)", rC_va, rC_h26, rC_s27),
        ("P_blend (v13 pure)", rC_va, rC_h26, s27_bl_a),
    ]:
        sl_va = np.polyfit(m_va_p, y_va, 1)[0]
        sl_h26 = np.polyfit(m_h26_p, y_h26, 1)[0]
        sl_s27 = np.polyfit(m_s27_p, y_s27, 1)[0]
        print(
            f"Slope {name:20s}: Val={sl_va:.3f} RMSE={np.sqrt(np.mean((m_va_p - y_va) ** 2)):.3f} | H26={sl_h26:.3f} RMSE={np.sqrt(np.mean((m_h26_p - y_h26) ** 2)):.3f} | S27={sl_s27:.3f} RMSE={np.sqrt(np.mean((m_s27_p - y_s27) ** 2)):.3f}"
        )

    # Test several pure-only Spread CDF variants (0% market/L!) vs nba-spread-v13
    cands_sp = {
        "nba-spread-v13 (Champ, uses L)": s27_v13_a,
        "P_ridge_6_dyn (Pure, No L)": _norm_cdf_vec((s27_r6_a - s27_L) / s27_sig_a),
        "P_blend_dyn (Pure, No L)": _norm_cdf_vec((s27_bl_a - s27_L) / s27_sig_a),
        "P_compact21_dyn (Pure, No L)": _norm_cdf_vec((rC_s27 - s27_L) / s27_sig_a),
        "P_gaussNLL_compact21 (Pure, No L)": _norm_cdf_vec((mu_s27_nll - s27_L) / sig_s27_nll),
        "P_blend_0.85shrink (Pure, No L)": _norm_cdf_vec((0.85 * s27_bl_a - s27_L) / s27_sig_a),
        "P_blend_sig15 (Pure, No L)": _norm_cdf_vec((s27_bl_a - s27_L) / (s27_sig_a * 1.10)),
        "P_mix_pure (50 r6 + 50 blend)": _norm_cdf_vec(
            ((0.5 * s27_r6_a + 0.5 * s27_bl_a) - s27_L) / s27_sig_a
        ),
    }

    print("\n=== SPREAD S27 COMPARISON (Full n=308 vs Last 15d vs Fresh 7d) ===")
    for nm, ph in cands_sp.items():
        pr = _eval_prob(s27_y, ph)
        pm = _eval_spread_pm(s27, ph)
        i15 = [i for i, r in enumerate(s27) if r["date"] >= L15_START]
        i7 = [i for i, r in enumerate(s27) if r["date"] >= FRESH_START]
        pm15 = _eval_spread_pm([s27[i] for i in i15], ph[i15])
        pm7 = _eval_spread_pm([s27[i] for i in i7], ph[i7])
        print(
            f"{nm:35s} | ATS={pr['acc'] * 100:5.2f}% LL={pr['ll']:.4f} "
            f"| Maj={pm['maj']['net']:+6.2f}U G0={pm['g0']['net']:+6.2f}U({pm['g0']['bets']}b) G2={pm['g2']['net']:+6.2f}U({pm['g2']['bets']}b) "
            f"| 15dG0={pm15['g0']['net']:+5.2f}U 7dG0={pm7['g0']['net']:+5.2f}U"
        )

    # --- PART 2: COMPACT PURE MONEYLINE ---
    mc = pickle.loads(ML_CACHE.read_bytes())
    mrows = mc["rows"]
    mtr = [r for r in mrows if "2021-10-19" <= r["date"] < VAL_START]
    mva = [r for r in mrows if VAL_START <= r["date"] < HOLDOUT_START]
    mh26 = [r for r in mrows if HOLDOUT_START <= r["date"] < S27_START]
    ms27 = [
        r
        for r in mrows
        if r["date"] >= S27_START and (r.get("market") or {}).get("live", {}).get("ha") is not None
    ]

    # Compact ML sets: 6f vs 6f+phys(7) vs 6f+ortho(15) + Spread-coherent P_blend_cdf(0)
    P_PHYS = PURE_CORE_6 + (
        "m_c9_pace",
        "b2b_diff",
        "rested_vs_b2b",
        "tz_east_diff",
        "travel_miles_3g_diff",
        "alt_away_tired",
        "adj_margin_s",
    )
    P_RICH16 = PURE_CORE_6 + (
        "adj_margin_s",
        "rested_vs_b2b",
        "b2b_away_road",
        "alt_away_tired",
        "jet_lag_diff",
        "inj_delta_m",
        "venue_split_gated",
        "pythag_minus_elo_diff",
        "tm_trend_gap",
        "fg3_hot_hand_diff",
    )

    my_tr = np.array([r["y"] for r in mtr], int)
    my_va = np.array([r["y"] for r in mva], float)
    my_h26 = np.array([r["y"] for r in mh26], float)
    my_s27 = np.array([r["y"] for r in ms27], float)

    def _fit_eval_lr(cols: tuple[str, ...], C: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xtr, Xva, Xh, Xs = (_mat(rs, cols) for rs in (mtr, mva, mh26, ms27))
        sc_ = StandardScaler().fit(Xtr)
        m_ = LogisticRegression(C=C, max_iter=1000).fit(sc_.transform(Xtr), my_tr)
        return (
            m_.predict_proba(sc_.transform(Xva))[:, 1],
            m_.predict_proba(sc_.transform(Xh))[:, 1],
            m_.predict_proba(sc_.transform(Xs))[:, 1],
        )

    p_v13_va, p_v13_h26, p_v13_s27 = _fit_eval_lr(PURE_CORE_6, 0.02)
    p_ph_va, p_ph_h26, p_ph_s27 = _fit_eval_lr(P_PHYS, 0.02)
    p_r16_va, p_r16_h26, p_r16_s27 = _fit_eval_lr(P_RICH16, 0.01)

    # Also test Spread-Coherent P(Margin > 0) using r6 & rC & G-NLL sigma!
    _, m_va_sc, m_h26_sc, m_s27_sc = (_mat(rs, PURE_CORE_6) for rs in (mtr, mva, mh26, ms27))
    r6_m_s27 = r6.predict(sc6.transform(m_s27_sc))
    r6_m_va = r6.predict(sc6.transform(m_va_sc))
    r6_m_h26 = r6.predict(sc6.transform(m_h26_sc))
    rC_ml_s27 = rC.predict(scC.transform(np.hstack([m_s27_sc, _mat(ms27, COMPACT_ORTHO)])))
    rC_ml_va = rC.predict(scC.transform(np.hstack([m_va_sc, _mat(mva, COMPACT_ORTHO)])))
    rC_ml_h26 = rC.predict(scC.transform(np.hstack([m_h26_sc, _mat(mh26, COMPACT_ORTHO)])))

    p_r6cdf_va = _norm_cdf_vec(r6_m_va / 13.5)
    p_r6cdf_h26 = _norm_cdf_vec(r6_m_h26 / 13.5)
    p_r6cdf_s27 = _norm_cdf_vec(r6_m_s27 / 13.5)

    p_rCcdf_va = _norm_cdf_vec(rC_ml_va / 13.5)
    p_rCcdf_h26 = _norm_cdf_vec(rC_ml_h26 / 13.5)
    p_rCcdf_s27 = _norm_cdf_vec(rC_ml_s27 / 13.5)

    cands_ml = {
        "nba-ml-v13 (Prod, 6f C0.02)": (p_v13_va, p_v13_h26, p_v13_s27),
        "ML_Phys13_C0.02 (v13+phys)": (p_ph_va, p_ph_h26, p_ph_s27),
        "ML_Rich16_C0.01 (v13+ortho)": (p_r16_va, p_r16_h26, p_r16_s27),
        "ML_R6_MarginProbit": (p_r6cdf_va, p_r6cdf_h26, p_r6cdf_s27),
        "ML_Compact21_Probit": (p_rCcdf_va, p_rCcdf_h26, p_rCcdf_s27),
        "ML_Coherent_50v13_50R6": (
            0.5 * p_v13_va + 0.5 * p_r6cdf_va,
            0.5 * p_v13_h26 + 0.5 * p_r6cdf_h26,
            0.5 * p_v13_s27 + 0.5 * p_r6cdf_s27,
        ),
        "ML_Blend_70v13_30Phys": (
            0.7 * p_v13_va + 0.3 * p_ph_va,
            0.7 * p_v13_h26 + 0.3 * p_ph_h26,
            0.7 * p_v13_s27 + 0.3 * p_ph_s27,
        ),
    }

    print("\n=== COMPACT PURE ML COMPARISON ===")
    for nm, (pv, ph, ps) in cands_ml.items():
        ev_v = _eval_prob(my_va, pv)
        ev_h = _eval_prob(my_h26, ph)
        ev_s = _eval_prob(my_s27, ps)
        pm = _eval_ml_pm(ms27, ps)
        i15 = [i for i, r in enumerate(ms27) if r["date"] >= L15_START]
        i7 = [i for i, r in enumerate(ms27) if r["date"] >= FRESH_START]
        pm15 = _eval_ml_pm([ms27[i] for i in i15], ps[i15])
        pm7 = _eval_ml_pm([ms27[i] for i in i7], ps[i7])
        print(
            f"{nm:28s} | Val {ev_v['acc'] * 100:5.2f}%/{ev_v['ll']:.4f} | H26 {ev_h['acc'] * 100:5.2f}%/{ev_h['ll']:.4f} | S27 {ev_s['acc'] * 100:5.2f}%/{ev_s['ll']:.4f} "
            f"| G15={pm['g15']['net']:+6.2f}U({pm['g15']['w']}-{pm['g15']['l']}) 15dG15={pm15['g15']['net']:+5.2f}U 7dG15={pm7['g15']['net']:+5.2f}U"
        )


if __name__ == "__main__":
    main()
