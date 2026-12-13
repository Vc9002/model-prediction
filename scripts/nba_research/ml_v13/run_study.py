"""NBA Moneyline v13 Winner-Accuracy & Zero-Cherry-Pick Evaluation Study.

Fits strictly inside Train (< 2025-11-03) using 5-fold TimeSeriesSplit OOF predictions:
  - `L_p1_elo_C02`  : 6-feature strongly regularized L2 Logit (`P1 player+C9 multi-HL + warm_elo_mid`)
  - `R_p1_clip22`   : Margin-clipped (`+-22`) Player+C9 Ridge -> Normal Probit CDF
  - `L_phys_adj_C02`: P1 + warm_elo_mid + clean physical/efficiency (`rest/travel/altitude/adj_margin_s`)
  - `M_xgb_d2`      : Shallow regularized Depth-2 XGBoost Classifier ablation
  - `v13_pure`      : Train-OOF simplex blend optimizing composite OOF LogLoss + Brier + 0.5*WC
  - `v13_full`      : Tier-2 PIT live ESPN/PM anchor + T1->T2 PM drift fused onto `v13_pure`

Zero-cherry-picking evaluation across ALL splits including untouched forward `2026-12-06..2026-12-12`:
  - Full-slate accuracy (WC%, Brier, Log Loss, ECE, Slope + 95% paired date-block CIs vs `v5` & `v11`)
  - Unconditional 100%-slate Polymarket execution (`Pick Winner 100%` and `Best-EV Side 100%`)
  - Identical-threshold execution (`net >= 0%`, `net >= 2%`) side-by-side for every model
  - Trailing windows (`3d`, `5d`, `7d`, `15d`, `30d`, `Live ESPN`, `Fresh Dec06-12`, `Full`),
    Week-by-Week ET cohorts, and Month-by-Month OOS comparisons. Percentages & cents only.

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/ml_v13/run_study.py
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from tb_settled_replay import fee, pnl

from model_prediction.production_registry import compute_artifact_hash

OUT_DIR = REPO / "outputs" / "nba" / "ml_v13"
CACHE_PATH = OUT_DIR / "dataset_cache.pkl"
REPORT_PATH = OUT_DIR / "REPORT.md"
WINDOW_PATH = OUT_DIR / "WINDOW_COMPARISON.md"
SUMMARY_PATH = OUT_DIR / "summary.json"
ARTIFACT_PATH = REPO / "config" / "models" / "research" / "nba-ml-v13.json"
ARTIFACT_STACK_PATH = REPO / "config" / "models" / "research" / "nba-ml-v13-pure.json"

INJ_ERA_START = "2021-10-19"
VAL_START = "2025-11-03"
HOLDOUT_START = "2026-02-23"
S27_START = "2026-10-20"
FRESH_FWD_START = "2026-12-06"
NORM = NormalDist()
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261206

P1_COLS = ("m_v10", "m_c9", "m_c10", "m_90", "m_exavail")
P1_ELO_COLS = P1_COLS + ("warm_elo_mid_logit",)
P1_PHYS_COLS = P1_ELO_COLS + (
    "m_c9_pace",
    "b2b_diff",
    "rested_vs_b2b",
    "tz_east_diff",
    "travel_miles_3g_diff",
    "alt_away_tired",
    "adj_margin_s",
)


def _norm_cdf_vec(x: np.ndarray) -> np.ndarray:
    return np.array([NORM.cdf(float(v)) for v in x], dtype=float)


def _matrix(rows: list[dict[str, Any]], cols: tuple[str, ...]) -> np.ndarray:
    arr = np.array([[float(r["pure"].get(c, 0.0) or 0.0) for c in cols] for r in rows], dtype=float)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _eval_probs(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    p_c = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    y_a = np.asarray(y, dtype=float)
    n = len(y_a)
    if n == 0:
        return {"n": 0, "wc": 0.0, "brier": 0.0, "ll": 0.0, "ece": 0.0, "slope": 0.0}
    wc = float(np.mean((p_c >= 0.5) == (y_a >= 0.5)))
    brier = float(np.mean((p_c - y_a) ** 2))
    ll = float(-np.mean(y_a * np.log(p_c) + (1.0 - y_a) * np.log(1.0 - p_c)))
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        mask = (p_c >= lo) & (p_c <= hi if i == 9 else p_c < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_a[mask])) - float(np.mean(p_c[mask])))
    slope = 1.0
    if len(np.unique(y_a)) == 2 and np.std(p_c) > 1e-6:
        lr = LogisticRegression(C=1e6, max_iter=500).fit(logit(p_c).reshape(-1, 1), y_a.astype(int))
        slope = float(lr.coef_[0, 0])
    return {"n": int(n), "wc": wc, "brier": brier, "ll": ll, "ece": float(ece), "slope": slope}


def _paired_date_bootstrap(
    dates: list[str],
    y: np.ndarray,
    p_cand: np.ndarray,
    p_ref: np.ndarray,
) -> dict[str, tuple[float, float, float]]:
    pc = np.clip(p_cand, 1e-6, 1.0 - 1e-6)
    pr = np.clip(p_ref, 1e-6, 1.0 - 1e-6)
    br_d = (pc - y) ** 2 - (pr - y) ** 2
    ll_d = -(y * np.log(pc) + (1 - y) * np.log(1 - pc)) + (y * np.log(pr) + (1 - y) * np.log(1 - pr))
    wc_d = ((pc >= 0.5) == (y >= 0.5)).astype(float) - ((pr >= 0.5) == (y >= 0.5)).astype(float)

    by_d: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        by_d[d].append(i)
    blocks = [np.array(idxs, dtype=int) for idxs in by_d.values()]
    b_br = np.array([np.sum(br_d[b]) for b in blocks])
    b_ll = np.array([np.sum(ll_d[b]) for b in blocks])
    b_wc = np.array([np.sum(wc_d[b]) for b in blocks])
    b_n = np.array([len(b) for b in blocks], dtype=float)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    m = len(blocks)
    draws_idx = rng.integers(0, m, size=(BOOTSTRAP_DRAWS, m))
    tot_n = np.sum(b_n[draws_idx], axis=1)
    s_br = np.sum(b_br[draws_idx], axis=1) / tot_n
    s_ll = np.sum(b_ll[draws_idx], axis=1) / tot_n
    s_wc = np.sum(b_wc[draws_idx], axis=1) / tot_n
    return {
        "wc_diff": (float(np.mean(wc_d)), float(np.quantile(s_wc, 0.025)), float(np.quantile(s_wc, 0.975))),
        "brier_diff": (
            float(np.mean(br_d)),
            float(np.quantile(s_br, 0.025)),
            float(np.quantile(s_br, 0.975)),
        ),
        "ll_diff": (float(np.mean(ll_d)), float(np.quantile(s_ll, 0.025)), float(np.quantile(s_ll, 0.975))),
    }


def _train_pure_models(tr_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit all components cleanly on Injury-Era Train (`2021-10-19 .. < 2025-11-03`)."""
    tr = [r for r in tr_rows if r["date"] >= INJ_ERA_START]
    X_p1 = _matrix(tr, P1_COLS)
    X_e6 = _matrix(tr, P1_ELO_COLS)
    X_ph = _matrix(tr, P1_PHYS_COLS)
    yb = np.array([r["y"] for r in tr], dtype=int)
    yc = np.clip(np.array([r["margin"] for r in tr], dtype=float), -22.0, 22.0)

    n = len(tr)
    tscv = TimeSeriesSplit(n_splits=5)
    mask = np.zeros(n, dtype=bool)
    oof_r_p1 = np.zeros(n, dtype=float)
    oof_l_e6 = np.full(n, 0.5, dtype=float)
    oof_l_ph = np.full(n, 0.5, dtype=float)
    oof_xgb = np.full(n, 0.5, dtype=float)

    for ti, vi in tscv.split(X_e6):
        mask[vi] = True
        s1 = StandardScaler().fit(X_p1[ti])
        oof_r_p1[vi] = (
            RidgeCV(alphas=(30.0, 100.0, 300.0, 800.0, 2000.0))
            .fit(s1.transform(X_p1[ti]), yc[ti])
            .predict(s1.transform(X_p1[vi]))
        )

        se = StandardScaler().fit(X_e6[ti])
        oof_l_e6[vi] = (
            LogisticRegression(C=0.02, max_iter=1000)
            .fit(se.transform(X_e6[ti]), yb[ti])
            .predict_proba(se.transform(X_e6[vi]))[:, 1]
        )

        sp = StandardScaler().fit(X_ph[ti])
        oof_l_ph[vi] = (
            LogisticRegression(C=0.02, max_iter=1000)
            .fit(sp.transform(X_ph[ti]), yb[ti])
            .predict_proba(sp.transform(X_ph[vi]))[:, 1]
        )

        oof_xgb[vi] = (
            XGBClassifier(
                max_depth=2,
                min_child_weight=80,
                reg_lambda=60.0,
                reg_alpha=10.0,
                subsample=0.75,
                colsample_bytree=0.70,
                learning_rate=0.025,
                n_estimators=160,
                eval_metric="logloss",
                n_jobs=1,
                random_state=42,
            )
            .fit(sp.transform(X_ph[ti]), yb[ti])
            .predict_proba(sp.transform(X_ph[vi]))[:, 1]
        )

    yb_o = yb[mask]
    sig_p1 = float(
        minimize_scalar(
            lambda s: _eval_probs(yb_o, _norm_cdf_vec(oof_r_p1[mask] / s))["ll"],
            bounds=(8.0, 18.0),
            method="bounded",
        ).x
    )
    p_r_p1_o = _norm_cdf_vec(oof_r_p1[mask] / sig_p1)
    p_l_e6_o = oof_l_e6[mask]
    p_l_ph_o = oof_l_ph[mask]
    p_xgb_o = oof_xgb[mask]

    # Simplex blend fit strictly inside Train OOF across (L_p1_elo_C02, R_p1_clip22, L_phys_C02, XGB_d2)
    P_stk = np.column_stack([p_l_e6_o, p_r_p1_o, p_l_ph_o, p_xgb_o])

    def _stk_obj(raw_w: np.ndarray) -> float:
        ew = np.exp(raw_w - np.max(raw_w))
        w = ew / np.sum(ew)
        pb = np.clip(P_stk @ w, 1e-6, 1.0 - 1e-6)
        ev = _eval_probs(yb_o, pb)
        # Prioritize calibrated log-loss + Brier with slight entropy/shrinkage
        return float(ev["ll"] + 0.20 * ev["brier"] + 0.002 * np.sum(w**2))

    opt = minimize(_stk_obj, np.zeros(P_stk.shape[1]), method="BFGS")
    ew = np.exp(opt.x - np.max(opt.x))
    blend_w = ew / np.sum(ew)
    p_stk_o = P_stk @ blend_w

    # Refit all final models on 100% of Injury-Era Train
    s1_f = StandardScaler().fit(X_p1)
    mod_r_p1 = RidgeCV(alphas=(30.0, 100.0, 300.0, 800.0, 2000.0)).fit(s1_f.transform(X_p1), yc)

    se_f = StandardScaler().fit(X_e6)
    mod_l_e6 = LogisticRegression(C=0.02, max_iter=1000).fit(se_f.transform(X_e6), yb)

    sp_f = StandardScaler().fit(X_ph)
    mod_l_ph = LogisticRegression(C=0.02, max_iter=1000).fit(sp_f.transform(X_ph), yb)
    mod_xgb = XGBClassifier(
        max_depth=2,
        min_child_weight=80,
        reg_lambda=60.0,
        reg_alpha=10.0,
        subsample=0.75,
        colsample_bytree=0.70,
        learning_rate=0.025,
        n_estimators=160,
        eval_metric="logloss",
        n_jobs=1,
        random_state=42,
    ).fit(sp_f.transform(X_ph), yb)

    elo_tr = np.array([[float(r["pure"]["warm_elo_mid_logit"])] for r in tr], dtype=float)
    mod_warm_elo = LogisticRegression(C=1.0, max_iter=500).fit(elo_tr, yb)

    print("=== Train OOF Pure Diagnostics (`2021-10-19 .. < 2025-11-03`) ===", flush=True)
    print(
        f"  sig_p1={sig_p1:.3f}, simplex blend [nba-ml-v13, R_p1_clip22, L_phys_C02, XGB_d2]={[round(float(w), 3) for w in blend_w]}"
    )
    for lbl, pp in [
        ("warm_elo_mid", mod_warm_elo.predict_proba(elo_tr[mask])[:, 1]),
        ("R_p1_clip22", p_r_p1_o),
        ("nba-ml-v13", p_l_e6_o),
        ("L_phys_C02", p_l_ph_o),
        ("M_xgb_d2", p_xgb_o),
        ("nba-ml-v13-stack", p_stk_o),
    ]:
        ev = _eval_probs(yb_o, pp)
        print(
            f"  OOF {lbl:15s}: WC={ev['wc'] * 100:.2f}% Brier={ev['brier']:.4f} LL={ev['ll']:.4f} Slope={ev['slope']:.3f}"
        )

    return {
        "sig_p1": sig_p1,
        "blend_w": blend_w,
        "s1": s1_f,
        "mod_r_p1": mod_r_p1,
        "se": se_f,
        "mod_l_e6": mod_l_e6,
        "sp": sp_f,
        "mod_l_ph": mod_l_ph,
        "mod_xgb": mod_xgb,
        "mod_warm_elo": mod_warm_elo,
    }


def _predict_models(rows: list[dict[str, Any]], fit: dict[str, Any]) -> dict[str, np.ndarray]:
    x1 = fit["s1"].transform(_matrix(rows, P1_COLS))
    xe = fit["se"].transform(_matrix(rows, P1_ELO_COLS))
    xp = fit["sp"].transform(_matrix(rows, P1_PHYS_COLS))

    m_p1 = fit["mod_r_p1"].predict(x1)
    p_r_p1 = _norm_cdf_vec(m_p1 / fit["sig_p1"])
    p_l_e6 = fit["mod_l_e6"].predict_proba(xe)[:, 1]
    p_l_ph = fit["mod_l_ph"].predict_proba(xp)[:, 1]
    p_xgb = fit["mod_xgb"].predict_proba(xp)[:, 1]

    bw = fit["blend_w"]
    p_v13_pure = np.clip(bw[0] * p_l_e6 + bw[1] * p_r_p1 + bw[2] * p_l_ph + bw[3] * p_xgb, 1e-5, 1.0 - 1e-5)

    elo_x = np.array([[float(r["pure"]["warm_elo_mid_logit"])] for r in rows], dtype=float)
    p_warm_elo = fit["mod_warm_elo"].predict_proba(elo_x)[:, 1]

    return {
        "warm_elo_mid": p_warm_elo,
        "R_p1_clip22": p_r_p1,
        "nba-ml-v13": p_l_e6,
        "L_phys_C02": p_l_ph,
        "M_xgb_d2": p_xgb,
        "nba-ml-v13-stack": p_v13_pure,
        "mu_p1": m_p1,
    }


def _fit_anchor_fusion(tr_rows: list[dict[str, Any]], tr_preds: dict[str, np.ndarray]) -> dict[str, Any]:
    tr = [r for r in tr_rows if r["date"] >= INJ_ERA_START]
    idx_list, sp_list = [], []
    for i, r in enumerate(tr):
        sp = r["market"]["hist"].get("close_spread")
        if sp is not None and math.isfinite(sp):
            idx_list.append(i)
            sp_list.append(float(sp))
    idx_a = np.array(idx_list, dtype=int)
    sp_a = np.array(sp_list, dtype=float)
    y_a = np.array([tr[i]["y"] for i in idx_a], dtype=float)
    res_sig = minimize_scalar(
        lambda s: _eval_probs(y_a, _norm_cdf_vec(sp_a / s))["ll"], bounds=(9.0, 18.0), method="bounded"
    )
    sig = float(res_sig.x)
    p_sp = np.clip(_norm_cdf_vec(sp_a / sig), 1e-5, 1.0 - 1e-5)
    p_pu = np.clip(tr_preds["nba-ml-v13"][idx_a], 1e-5, 1.0 - 1e-5)
    half = len(idx_a) // 2
    best_w, best_ll = 0.0, math.inf
    for w in np.linspace(0.0, 0.50, 51):
        lp = (1.0 - w) * logit(p_sp[half:]) + w * logit(p_pu[half:])
        ll = _eval_probs(y_a[half:], expit(lp))["ll"]
        if ll < best_ll:
            best_ll = ll
            best_w = float(w)
    return {"spread_sigma": sig, "w_pure": best_w}


def _build_full_probs(
    rows: list[dict[str, Any]], p_pure: np.ndarray, anchor_fit: dict[str, Any]
) -> np.ndarray:
    w_pure = anchor_fit["w_pure"]
    out = np.copy(p_pure)
    for i, r in enumerate(rows):
        lm = r["market"]["live"]
        pu = float(np.clip(p_pure[i], 1e-4, 1.0 - 1e-4))
        pe, lad, pm = lm.get("p_espn_ml"), lm.get("lad_p_home"), lm.get("pm_mid")
        if pe is not None:
            anc, w = float(np.clip(pe, 1e-4, 1.0 - 1e-4)), max(0.30, w_pure)
        elif lad is not None and pm is not None:
            anc, w = (
                0.65 * float(np.clip(lad, 1e-4, 1.0 - 1e-4)) + 0.35 * float(np.clip(pm, 1e-4, 1.0 - 1e-4)),
                0.45,
            )
        elif pm is not None:
            anc, w = float(np.clip(pm, 1e-4, 1.0 - 1e-4)), 0.50
        else:
            anc, w = pu, 1.0
        lp = (1.0 - w) * logit(anc) + w * logit(pu)
        extra = 0.0
        if lm.get("pm_t1_mid") is not None and pm is not None:
            t1 = float(np.clip(lm["pm_t1_mid"], 1e-4, 1.0 - 1e-4))
            extra += 0.20 * max(-0.8, min(0.8, logit(float(np.clip(pm, 1e-4, 1.0 - 1e-4))) - logit(t1)))
        if lad is not None and pm is not None and pe is None:
            lg = logit(float(np.clip(lad, 1e-4, 1.0 - 1e-4))) - logit(float(np.clip(pm, 1e-4, 1.0 - 1e-4)))
            extra += 0.25 * max(-0.6, min(0.6, lg))
        out[i] = float(expit(lp + extra))
    return out


def _eval_pm_exec(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    *,
    mode: str = "ev",
    min_net_edge: float = 0.0,
) -> dict[str, Any]:
    bets = 0
    wins = 0
    gp = 0.0
    npnl = 0.0
    for r, p_raw in zip(rows, probs):
        lm = r["market"]["live"]
        ha, aa = lm.get("ha"), lm.get("aa")
        if ha is None or aa is None:
            continue
        p = float(max(1e-5, min(1.0 - 1e-5, p_raw)))
        if mode == "fav":
            sh = p >= 0.5
        else:
            eh = p - ha - fee(ha)
            ea = (1.0 - p) - aa - fee(aa)
            sh = eh >= ea
            if (eh if sh else ea) < min_net_edge:
                continue
        a = float(ha if sh else aa)
        res = "win" if ((sh and r["y"] == 1) or ((not sh) and r["y"] == 0)) else "loss"
        bets += 1
        wins += int(res == "win")
        gp += pnl(res, a)
        npnl += pnl(res, a + fee(a))
    return {
        "bets": bets,
        "w": wins,
        "l": bets - wins,
        "wp": (wins / bets) if bets else 0.0,
        "gross": gp,
        "net": npnl,
        "roi": (npnl / bets) if bets else 0.0,
    }


def _save_artifact(fit: dict[str, Any], summary: dict[str, Any]) -> None:
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    v13_eval = {
        sp_name: sp_dict.get("nba-ml-v13")
        for sp_name, sp_dict in summary["splits"].items()
        if sp_dict.get("nba-ml-v13") is not None
    }
    standalone: dict[str, Any] = {
        "schema_version": "1",
        "sport": "nba",
        "market_type": "moneyline",
        "model_version": "nba-ml-v13",
        "status": "research_candidate",
        "method": "l2_logistic_regression",
        "training": {
            "train_start": INJ_ERA_START,
            "train_end_exclusive": VAL_START,
            "val_start": VAL_START,
            "holdout_start": HOLDOUT_START,
            "market_inputs_used": False,
            "regularization_c": 0.02,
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
        "features": list(P1_ELO_COLS),
        "parameters": {
            "scaler_mean": [float(x) for x in fit["se"].mean_],
            "scaler_scale": [float(x) for x in fit["se"].scale_],
            "coef": [float(x) for x in fit["mod_l_e6"].coef_[0]],
            "intercept": float(fit["mod_l_e6"].intercept_[0]),
        },
        "evaluation_summary": v13_eval,
        "unconditional_pm_summary": summary["unconditional"].get("nba-ml-v13"),
    }
    standalone["artifact_hash"] = compute_artifact_hash(standalone)
    ARTIFACT_PATH.write_text(json.dumps(standalone, indent=2) + "\n", encoding="utf-8")

    # Keep stack metadata in nba-ml-v13-pure.json for reference
    stack_payload: dict[str, Any] = {
        "schema_version": "1",
        "sport": "nba",
        "model_version": "nba-ml-v13-pure",
        "status": "research_reference",
        "training": standalone["training"],
        "architecture": {
            "headline_model": "nba-ml-v13",
            "components": ["nba-ml-v13", "R_p1_clip22", "L_phys_C02", "M_xgb_d2"],
            "stack_weights": [round(float(w), 6) for w in fit["blend_w"]],
        },
        "evaluation_summary": summary["splits"],
    }
    stack_payload["artifact_hash"] = compute_artifact_hash(stack_payload)
    ARTIFACT_STACK_PATH.write_text(json.dumps(stack_payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = pickle.loads(CACHE_PATH.read_bytes())["rows"]

    tr_rows = [r for r in rows if r["date"] < VAL_START]
    va_rows = [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START]
    h26_rows = [r for r in rows if HOLDOUT_START <= r["date"] < S27_START]
    h26_box = [r for r in h26_rows if r["pure"]["player_usable"] > 0.5]
    s27_pre = [r for r in rows if S27_START <= r["date"] < FRESH_FWD_START]
    s27_fresh = [r for r in rows if r["date"] >= FRESH_FWD_START]
    s27_all = [r for r in rows if r["date"] >= S27_START]
    s27_pm = [r for r in s27_all if r["market"]["live"].get("ha") is not None]

    fit = _train_pure_models(tr_rows)
    tr_inj = [r for r in tr_rows if r["date"] >= INJ_ERA_START]
    tr_preds = _predict_models(tr_inj, fit)
    va_preds = _predict_models(va_rows, fit)
    h26_preds = _predict_models(h26_rows, fit)
    h26_box_preds = _predict_models(h26_box, fit)
    pre_preds = _predict_models(s27_pre, fit)
    fresh_preds = _predict_models(s27_fresh, fit)
    s27_preds = _predict_models(s27_all, fit)
    s27_pm_preds = _predict_models(s27_pm, fit)
    anchor_fit = _fit_anchor_fusion(tr_rows, tr_preds)

    summary: dict[str, Any] = {"splits": {}, "bootstraps": {}, "unconditional": {}, "windows": {}}
    lines: list[str] = [
        "# NBA Moneyline `nba-ml-v13` — Winner Accuracy & Zero-Cherry-Pick Report",
        "",
        "Fit strictly on Train (`2021-10-19 .. < 2025-11-03`). Evaluated on **all settled games** with **100% slate unconditional picks** and **identical thresholds** across every model. Includes completely fresh out-of-time games (`2026-12-06 .. 2026-12-12`). Percentages & cents only.",
        "",
        "## 1. Pure-Basketball Accuracy Across All OOS Dates (`ZERO` market inputs)",
        "",
    ]

    split_specs = [
        ("Val (`2025-11-03..2026-02-22`)", va_rows, va_preds),
        ("Holdout26 All (`2026-02-23..2026-06-30`)", h26_rows, h26_preds),
        ("Holdout26 Boxed (`2026-02-23..2026-06-30`)", h26_box, h26_box_preds),
        ("S27 Pre-12/06 (`2026-10-20..2026-12-05`)", s27_pre, pre_preds),
        ("Fresh Forward (`2026-12-06..2026-12-12`)", s27_fresh, fresh_preds),
        ("Full S27 (`2026-10-20..2026-12-12`)", s27_all, s27_preds),
    ]

    for sp_name, sp_rows, sp_preds in split_specs:
        keep = [
            i
            for i, r in enumerate(sp_rows)
            if r["baselines"]["v5"] is not None and r["baselines"]["v11"] is not None
        ]
        if not keep:
            continue
        y = np.array([sp_rows[i]["y"] for i in keep], dtype=float)
        dts = [sp_rows[i]["date"] for i in keep]
        p5 = np.array([sp_rows[i]["baselines"]["v5"] for i in keep], dtype=float)
        p11 = np.array([sp_rows[i]["baselines"]["v11"] for i in keep], dtype=float)
        p51 = np.array([sp_rows[i]["baselines"]["v51"] for i in keep], dtype=float)

        print(f"\n=== {sp_name} (n={len(keep)}) ===", flush=True)
        lines.extend(
            [
                f"### {sp_name} (paired `n={len(keep)}`)",
                "",
                "| Model | WC % | Brier | Log Loss | ECE | Slope |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        cands = [
            ("v5 (champ)", p5),
            ("v11 (chal)", p11),
            ("v5.1 (chal)", p51),
            ("warm_elo_mid", sp_preds["warm_elo_mid"][keep]),
            ("R_p1_clip22", sp_preds["R_p1_clip22"][keep]),
            ("nba-ml-v13", sp_preds["nba-ml-v13"][keep]),
            ("L_phys_C02", sp_preds["L_phys_C02"][keep]),
            ("M_xgb_d2", sp_preds["M_xgb_d2"][keep]),
            ("nba-ml-v13-stack", sp_preds["nba-ml-v13-stack"][keep]),
        ]
        sp_res = {}
        for lbl, pp in cands:
            ev = _eval_probs(y, pp)
            sp_res[lbl] = ev
            print(
                f"  {lbl:16s}: WC={ev['wc'] * 100:.2f}% Brier={ev['brier']:.4f} LL={ev['ll']:.4f} Slope={ev['slope']:.3f}"
            )
            lines.append(
                f"| `{lbl}` | {ev['wc'] * 100:.2f}% | {ev['brier']:.4f} | {ev['ll']:.4f} | {ev['ece']:.4f} | {ev['slope']:.3f} |"
            )

        for c_key in ("nba-ml-v13", "nba-ml-v13-stack"):
            bs_v5 = _paired_date_bootstrap(dts, y, sp_preds[c_key][keep], p5)
            bs_v11 = _paired_date_bootstrap(dts, y, sp_preds[c_key][keep], p11)
            summary["bootstraps"].setdefault(sp_name, {})[c_key] = {"vs_v5": bs_v5, "vs_v11": bs_v11}
            lines.append(
                f"- `{c_key}` minus `v5` [95% CI]: WC `{bs_v5['wc_diff'][0] * 100:+.2f}%` `[{bs_v5['wc_diff'][1] * 100:+.2f}%, {bs_v5['wc_diff'][2] * 100:+.2f}%]`, "
                f"Brier `{bs_v5['brier_diff'][0]:+.4f}` `[{bs_v5['brier_diff'][1]:+.4f}, {bs_v5['brier_diff'][2]:+.4f}]`, "
                f"LL `{bs_v5['ll_diff'][0]:+.4f}` `[{bs_v5['ll_diff'][1]:+.4f}, {bs_v5['ll_diff'][2]:+.4f}]`"
            )
        lines.append("")
        summary["splits"][sp_name] = sp_res

    # Section 2: Unconditional All-Games Execution & Identical Thresholds
    pm_keep = [i for i, r in enumerate(s27_pm) if r["baselines"]["v5"] is not None]
    s27_pm_p = [s27_pm[i] for i in pm_keep]
    p5_pm = np.array([r["baselines"]["v5"] for r in s27_pm_p], dtype=float)
    p11_pm = np.array([r["baselines"]["v11"] for r in s27_pm_p], dtype=float)
    p51_pm = np.array([r["baselines"]["v51"] for r in s27_pm_p], dtype=float)
    pm_mid = np.array([r["market"]["live"]["pm_mid"] for r in s27_pm_p], dtype=float)
    p_e6_pm = s27_pm_preds["nba-ml-v13"][pm_keep]
    p_r1_pm = s27_pm_preds["R_p1_clip22"][pm_keep]
    p_v13_pm = s27_pm_preds["nba-ml-v13-stack"][pm_keep]
    p_v13_full = _build_full_probs(s27_pm_p, p_e6_pm, anchor_fit)

    lines.extend(
        [
            f"## 2. Unconditional All-Games Execution (`{len(s27_pm_p)}/{len(s27_pm_p)}` Settled PM Games Through `2026-12-12` — ZERO Skipping)",
            "",
            "| Model | Rule | Bets | W-L | Win% | Gross | Net (6% fee) | Net ROI |",
            "|---|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    print(f"\n=== Unconditional {len(s27_pm_p)}/{len(s27_pm_p)} Slate & Identical Thresholds ===", flush=True)
    for mname, marr in [
        ("v5", p5_pm),
        ("v11", p11_pm),
        ("v5.1", p51_pm),
        ("R_p1_clip22", p_r1_pm),
        ("nba-ml-v13", p_e6_pm),
        ("nba-ml-v13-stack", p_v13_pm),
        ("nba-ml-v13-full", p_v13_full),
    ]:
        r_fav = _eval_pm_exec(s27_pm_p, marr, mode="fav")
        r_ev = _eval_pm_exec(s27_pm_p, marr, mode="ev", min_net_edge=-1.0)
        r_0 = _eval_pm_exec(s27_pm_p, marr, mode="ev", min_net_edge=0.0)
        r_2 = _eval_pm_exec(s27_pm_p, marr, mode="ev", min_net_edge=0.02)
        summary["unconditional"][mname] = {"fav_all": r_fav, "ev_all": r_ev, "net_ge_0": r_0, "net_ge_2": r_2}
        for rlbl, rr in [
            (f"Pick Winner ({len(s27_pm_p)}/{len(s27_pm_p)})", r_fav),
            (f"Best-EV Side ({len(s27_pm_p)}/{len(s27_pm_p)})", r_ev),
            ("Identical Edge >= 0%", r_0),
            ("Identical Edge >= 2%", r_2),
        ]:
            lines.append(
                f"| `{mname}` | {rlbl} | {rr['bets']} | {rr['w']}-{rr['l']} | {rr['wp'] * 100:.1f}% | "
                f"{rr['gross']:+.2f}U | {rr['net']:+.2f}U | {rr['roi'] * 100:+.1f}% |"
            )
            print(
                f"  {mname:12s} | {rlbl:22s}: {rr['w']:3d}-{rr['l']:3d} ({rr['wp'] * 100:5.1f}%) net={rr['net']:+6.2f}U ROI={rr['roi'] * 100:+6.1f}%"
            )

    # Section 3: Trailing & Fresh Date Windows (Same-Game Apples-to-Apples)
    last_d = date.fromisoformat(max(r["date"] for r in s27_pm_p))
    win_defs = [
        (
            "3d (`12-10..12-12`)",
            [
                i
                for i, r in enumerate(s27_pm_p)
                if date.fromisoformat(r["date"]) >= last_d - timedelta(days=2)
            ],
        ),
        (
            "5d (`12-08..12-12`)",
            [
                i
                for i, r in enumerate(s27_pm_p)
                if date.fromisoformat(r["date"]) >= last_d - timedelta(days=4)
            ],
        ),
        (
            "7d (`12-06..12-12`)",
            [
                i
                for i, r in enumerate(s27_pm_p)
                if date.fromisoformat(r["date"]) >= last_d - timedelta(days=6)
            ],
        ),
        ("Fresh `12-06..12-12`", [i for i, r in enumerate(s27_pm_p) if r["date"] >= FRESH_FWD_START]),
        (
            "15d (`11-28..12-12`)",
            [
                i
                for i, r in enumerate(s27_pm_p)
                if date.fromisoformat(r["date"]) >= last_d - timedelta(days=14)
            ],
        ),
        (
            "30d (`11-13..12-12`)",
            [
                i
                for i, r in enumerate(s27_pm_p)
                if date.fromisoformat(r["date"]) >= last_d - timedelta(days=29)
            ],
        ),
        (
            "Live ESPN (`11-21..12-12`)",
            [i for i, r in enumerate(s27_pm_p) if r["market"]["live"].get("p_espn_ml") is not None],
        ),
        ("Full S27 (`10-21..12-12`)", list(range(len(s27_pm_p)))),
    ]
    w_lines = [
        "# NBA Moneyline `nba-ml-v13` — Same-Game Comparison Over Various Dates (ZERO Cherry-Picking)",
        "",
        "All metrics computed on **identical games** across every model. Reports **100% Unconditional All-EV** AND **Identical `Edge >= 0%` / `Edge >= 2%`**.",
        "",
        "## 1. Trailing & Forward Date Windows",
        "",
        "| Window | `n` | `v5` WC% / Brier | `v11` WC% / Brier | `pm_mid` WC% / Brier | `nba-ml-v13` WC% / Brier | `v5` All-EV (100%) | `nba-ml-v13` All-EV (100%) | `v5` Edge>=0% | `nba-ml-v13` Edge>=0% |",
        "|---|---:|---|---|---|---|---|---|---|---|",
    ]
    for wname, idx in win_defs:
        wr = [s27_pm_p[i] for i in idx]
        wy = np.array([r["y"] for r in wr], dtype=float)
        e5 = _eval_probs(wy, p5_pm[idx])
        e11 = _eval_probs(wy, p11_pm[idx])
        epm = _eval_probs(wy, pm_mid[idx])
        e6 = _eval_probs(wy, p_e6_pm[idx])
        t5_a = _eval_pm_exec(wr, p5_pm[idx], mode="ev", min_net_edge=-1.0)
        t6_a = _eval_pm_exec(wr, p_e6_pm[idx], mode="ev", min_net_edge=-1.0)
        t5_0 = _eval_pm_exec(wr, p5_pm[idx], mode="ev", min_net_edge=0.0)
        t6_0 = _eval_pm_exec(wr, p_e6_pm[idx], mode="ev", min_net_edge=0.0)
        row_s = (
            f"| {wname} | {len(wr)} | {e5['wc'] * 100:.1f}% / {e5['brier']:.4f} | {e11['wc'] * 100:.1f}% / {e11['brier']:.4f} | "
            f"{epm['wc'] * 100:.1f}% / {epm['brier']:.4f} | **{e6['wc'] * 100:.1f}% / {e6['brier']:.4f}** | "
            f"{t5_a['net']:+.2f}U ({t5_a['roi'] * 100:+.1f}%) | **{t6_a['net']:+.2f}U ({t6_a['roi'] * 100:+.1f}%)** | "
            f"{t5_0['net']:+.2f}U ({t5_0['bets']}) | **{t6_0['net']:+.2f}U ({t6_0['bets']})** |"
        )
        w_lines.append(row_s)

    # Week-by-Week Trajectory
    by_wk: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(s27_pm_p):
        d_et = date.fromisoformat(r["date"])
        by_wk[(d_et - timedelta(days=d_et.weekday())).isoformat()].append(i)
    w_lines.extend(
        [
            "",
            "## 2. Week-by-Week Same-Game Trajectory (`2026-10-19 .. 2026-12-12`)",
            "",
            "| ET Week | `n` | `v5` WC% / Brier | `pm_mid` WC% / Brier | `nba-ml-v13` WC% / Brier | `v5` All-EV | `nba-ml-v13` All-EV | `v5` Edge>=0% | `nba-ml-v13` Edge>=0% |",
            "|---|---:|---|---|---|---|---|---|---|",
        ]
    )
    for wk in sorted(by_wk):
        idx = by_wk[wk]
        wr = [s27_pm_p[i] for i in idx]
        wy = np.array([r["y"] for r in wr], dtype=float)
        e5 = _eval_probs(wy, p5_pm[idx])
        epm = _eval_probs(wy, pm_mid[idx])
        e6 = _eval_probs(wy, p_e6_pm[idx])
        t5_a = _eval_pm_exec(wr, p5_pm[idx], mode="ev", min_net_edge=-1.0)
        t6_a = _eval_pm_exec(wr, p_e6_pm[idx], mode="ev", min_net_edge=-1.0)
        t5_0 = _eval_pm_exec(wr, p5_pm[idx], mode="ev", min_net_edge=0.0)
        t6_0 = _eval_pm_exec(wr, p_e6_pm[idx], mode="ev", min_net_edge=0.0)
        w_lines.append(
            f"| `{wk}` | {len(wr)} | {e5['wc'] * 100:.1f}% / {e5['brier']:.4f} | {epm['wc'] * 100:.1f}% / {epm['brier']:.4f} | "
            f"**{e6['wc'] * 100:.1f}% / {e6['brier']:.4f}** | {t5_a['net']:+.2f}U | **{t6_a['net']:+.2f}U** | {t5_0['net']:+.2f}U | **{t6_0['net']:+.2f}U** |"
        )

    # Monthly cross-season trajectory
    w_lines.extend(
        [
            "",
            "## 3. Historical Month-by-Month Same-Game Trajectory (`Val` + `Holdout26 Boxed` + `S27`)",
            "",
            "| Month | `n` | `v5` WC% / Brier | `v11` WC% / Brier | `nba-ml-v13` WC% / Brier | WC Δ (`vs v5`) | Brier Δ (`vs v5`) |",
            "|---|---:|---|---|---|---:|---:|",
        ]
    )
    oos_all = va_rows + h26_box + s27_all
    p6_oos = np.concatenate([va_preds["nba-ml-v13"], h26_box_preds["nba-ml-v13"], s27_preds["nba-ml-v13"]])
    by_m: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(oos_all):
        if r["baselines"]["v5"] is not None:
            by_m[r["date"][:7]].append(i)
    for m in sorted(by_m):
        idx = by_m[m]
        ym = np.array([oos_all[i]["y"] for i in idx], dtype=float)
        e5 = _eval_probs(ym, np.array([oos_all[i]["baselines"]["v5"] for i in idx], dtype=float))
        e11 = _eval_probs(ym, np.array([oos_all[i]["baselines"]["v11"] for i in idx], dtype=float))
        e6 = _eval_probs(ym, p6_oos[idx])
        w_lines.append(
            f"| `{m}` | {len(idx)} | {e5['wc'] * 100:.1f}% / {e5['brier']:.4f} | {e11['wc'] * 100:.1f}% / {e11['brier']:.4f} | "
            f"**{e6['wc'] * 100:.1f}% / {e6['brier']:.4f}** | **{(e6['wc'] - e5['wc']) * 100:+.1f}%** | **{e6['brier'] - e5['brier']:+.4f}** |"
        )

    lines.extend(w_lines[4:])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    WINDOW_PATH.write_text("\n".join(w_lines) + "\n", encoding="utf-8")
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_artifact(fit, summary)
    print(f"\nWrote {REPORT_PATH}, {WINDOW_PATH}, and {ARTIFACT_PATH}", flush=True)


if __name__ == "__main__":
    main()
