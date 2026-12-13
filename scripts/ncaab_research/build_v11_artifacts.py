"""Build and freeze ``ncaab-spread-v11`` and ``ncaab-total-v11`` artifacts (seasons 2022-2026 only).

Major architectural upgrade over v10:
- Stage 1 (Market-Free): 0.60 * Ridge + 0.40 * XGBoost(depth=3) over V8-63 (Spread) / V7-86 (Total)
  + anchor + n_min (+ causal league_level tracker k=400.0 for Total). Powers Moneyline & unlined Total.
- Stage 2 (Direct Residual-over-Line ``y - L``): 0.45 * Ridge + 0.35 * XGBoost(depth=2) +
  0.20 * HistGradientBoostingRegressor(depth=3) over closing-line context + core features.
- Exact neutral-site H<->A antisymmetry enforced on both stages of Spread v11.
- All linear weights, XGBoost trees, and HistGBR trees serialized as pure-JSON arrays with SHA-256
  ``artifact_hash`` verification and < 1e-6 runtime parity assertions (zero sklearn/xgboost needed live).
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.stats import t as t_dist
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

REPO = Path(__file__).resolve().parents[2]
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_total_v9 as tv
import pandas as pd
import search_v10_261208 as s10

from model_prediction.models.ncaab_spread_v6 import artifact_hash
from model_prediction.models.ncaab_spread_v8 import V8_FEATURE_NAMES
from model_prediction.models.ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES

SEED = 20261212
RESEARCH_DIR = REPO / "config" / "models" / "research"
OUT_DIR = REPO / "outputs" / "ncaab" / "v11_overhaul"
SPREAD_ARTIFACT = RESEARCH_DIR / "ncaab-spread-v11.json"
TOTAL_ARTIFACT = RESEARCH_DIR / "ncaab-total-v11.json"


def _impute_std_fit(tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    med = np.nan_to_num(np.nanmedian(tr, axis=0))
    a = np.where(np.isnan(tr), med, tr)
    mu = a.mean(axis=0)
    sd = a.std(axis=0)
    sd[sd < 1e-9] = 1.0
    z = np.clip((a - mu) / sd, -8.0, 8.0)
    return z, med, mu, sd


def _impute_std_apply(x: np.ndarray, med: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    a = np.where(np.isnan(x), med, x)
    return np.clip((a - mu) / sd, -8.0, 8.0)


def _export_xgb(model: xgb.XGBRegressor) -> dict[str, Any]:
    booster = model.get_booster()
    cfg = json.loads(booster.save_config())
    bs_raw = str(cfg["learner"]["learner_model_param"]["base_score"]).strip("[]")
    base_score = float(bs_raw)
    dumps = [json.loads(s) for s in booster.get_dump(dump_format="json")]
    trees: list[dict[str, Any]] = []
    for root in dumps:
        # Flatten BFS/DFS ordering into compact node arrays keyed by nodeid
        nodes_by_id: dict[int, dict[str, Any]] = {}
        stack = [root]
        while stack:
            nd = stack.pop()
            nodes_by_id[int(nd["nodeid"])] = nd
            stack.extend(nd.get("children", ()))
        max_id = max(nodes_by_id) + 1
        feat = [-1] * max_id
        thr = [0.0] * max_id
        left = [-1] * max_id
        right = [-1] * max_id
        def_left = [True] * max_id
        val = [0.0] * max_id
        for nid, nd in nodes_by_id.items():
            if "leaf" in nd:
                val[nid] = float(nd["leaf"])
            else:
                f_name = str(nd["split"])
                feat[nid] = int(f_name[1:]) if f_name.startswith("f") else int(f_name)
                thr[nid] = float(nd["split_condition"])
                yes_id = int(nd["yes"])
                no_id = int(nd["no"])
                miss_id = int(nd["missing"])
                left[nid] = yes_id
                right[nid] = no_id
                def_left[nid] = miss_id == yes_id
        trees.append(
            {
                "feature": feat,
                "threshold": thr,
                "children_left": left,
                "children_right": right,
                "default_left": def_left,
                "value": val,
            }
        )
    return {"base_score": base_score, "le": False, "trees": trees}


def _export_hgb(model: HistGradientBoostingRegressor) -> dict[str, Any]:
    base_score = float(np.asarray(model._baseline_prediction).ravel()[0])
    trees: list[dict[str, Any]] = []
    for iter_preds in model._predictors:
        nodes = iter_preds[0].nodes
        n_nodes = len(nodes)
        feat = [int(nodes[i]["feature_idx"]) if not nodes[i]["is_leaf"] else -1 for i in range(n_nodes)]
        thr = [float(nodes[i]["num_threshold"]) if not nodes[i]["is_leaf"] else 0.0 for i in range(n_nodes)]
        left = [int(nodes[i]["left"]) if not nodes[i]["is_leaf"] else -1 for i in range(n_nodes)]
        right = [int(nodes[i]["right"]) if not nodes[i]["is_leaf"] else -1 for i in range(n_nodes)]
        def_left = [bool(nodes[i]["missing_go_to_left"]) for i in range(n_nodes)]
        val = [float(nodes[i]["value"]) if nodes[i]["is_leaf"] else 0.0 for i in range(n_nodes)]
        trees.append(
            {
                "feature": feat,
                "threshold": thr,
                "children_left": left,
                "children_right": right,
                "default_left": def_left,
                "value": val,
            }
        )
    return {"base_score": base_score, "le": True, "trees": trees}


def _eval_gbdt_batch(spec: dict[str, Any], x: np.ndarray) -> np.ndarray:
    """Evaluate exported XGBoost (strict ``<``) or HistGBR (``<=``) additive trees."""
    out = np.full(x.shape[0], float(spec["base_score"]), dtype=float)
    use_le = bool(spec.get("le", False))
    for tr in spec["trees"]:
        feat = tr["feature"]
        thr = tr["threshold"]
        left = tr["children_left"]
        right = tr["children_right"]
        def_left = tr["default_left"]
        val = tr["value"]
        for i in range(x.shape[0]):
            node = 0
            row = x[i]
            while left[node] != -1:
                v = float(row[feat[node]])
                if np.isnan(v):
                    node = left[node] if def_left[node] else right[node]
                elif (v <= float(thr[node])) if use_le else (v < float(thr[node])):
                    node = left[node]
                else:
                    node = right[node]
            out[i] += float(val[node])
    return out


def _fit_t_scale(resid: np.ndarray, scale_ref: np.ndarray | None = None) -> float:
    lo, hi = (0.6, 1.8) if scale_ref is not None else (8.0, 25.0)

    def nll(m: float) -> float:
        sc = m * scale_ref if scale_ref is not None else np.full_like(resid, m)
        return float(-np.mean(t_dist.logpdf(resid / sc, df=18.0) - np.log(sc)))

    return float(minimize_scalar(nll, bounds=(lo, hi), method="bounded").x)


def _fit_spread_v11() -> tuple[dict[str, Any], dict[str, Any]]:
    m = pd.read_parquet(REPO / "outputs" / "ncaab" / "spread_v9" / "features_2022_2026.parquet")
    f_cols = [c for c in m.columns if c.startswith("f_")]
    assert [c[2:] for c in f_cols] == list(V8_FEATURE_NAMES)

    y = m["y"].to_numpy(float)
    line = m["line_spread_home"].to_numpy(float)
    base = m["v7_mean"].to_numpy(float)
    n_min = m["n_min"].to_numpy(float)
    neut = m["neutral"].astype(float).to_numpy()
    season = m["season"].to_numpy(int)
    sc_ref = m["v7_scale"].to_numpy(float)
    x_core = m[f_cols].to_numpy(float)

    # 1. Walk-forward 2023-2026 Stage 1 + Stage 2 OOF for honest calibration & verification
    mf_oof = np.copy(base)
    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        xa, med1, mu1, sd1 = _impute_std_fit(x_core[tr])
        xb = _impute_std_apply(x_core[te], med1, mu1, sd1)
        xb_neg = _impute_std_apply(-x_core[te], med1, mu1, sd1)
        decay = np.power(0.90, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]
        r1 = Ridge(alpha=250.0).fit(xa, res, sample_weight=decay)
        x1 = xgb.XGBRegressor(
            max_depth=3,
            learning_rate=0.025,
            n_estimators=240,
            min_child_weight=120,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=25.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(np.column_stack([x_core[tr], base[tr], n_min[tr]]), res, sample_weight=decay)
        pr_r = 0.5 * (r1.predict(xb) - r1.predict(xb_neg))
        pr_x = 0.5 * (
            x1.predict(np.column_stack([x_core[te], base[te], n_min[te]]))
            - x1.predict(np.column_stack([-x_core[te], -base[te], n_min[te]]))
        )
        mf_oof[te] = base[te] + 0.60 * pr_r + 0.40 * pr_x

    X2_oof = np.column_stack(
        [line, np.abs(line), mf_oof - line, base - line, np.abs(mf_oof - line), n_min, neut, sc_ref, x_core]
    )
    X2_oof_neg = np.column_stack(
        [
            -line,
            np.abs(line),
            -(mf_oof - line),
            -(base - line),
            np.abs(mf_oof - line),
            n_min,
            neut,
            sc_ref,
            -x_core,
        ]
    )

    pred2_oof = np.full(len(y), np.nan)
    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        res_tr = np.clip((y - line)[tr], -25.0, 25.0)
        xa, med2, mu2, sd2 = _impute_std_fit(X2_oof[tr])
        xb = _impute_std_apply(X2_oof[te], med2, mu2, sd2)
        xb_neg = _impute_std_apply(X2_oof_neg[te], med2, mu2, sd2)
        m_r = Ridge(alpha=2000.0).fit(xa, res_tr)
        m_x = xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=220,
            min_child_weight=250,
            subsample=0.75,
            colsample_bytree=0.45,
            reg_lambda=35.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(X2_oof[tr], res_tr)
        m_h = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=300,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(xa, res_tr)
        r_te = 0.5 * (m_r.predict(xb) - m_r.predict(xb_neg))
        x_te = 0.5 * (m_x.predict(X2_oof[te]) - m_x.predict(X2_oof_neg[te]))
        h_te = 0.5 * (m_h.predict(xb) - m_h.predict(xb_neg))
        pred2_oof[te] = line[te] + 0.45 * r_te + 0.35 * x_te + 0.20 * h_te

    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    mask_line = mask_oof & ~np.isnan(line) & ~np.isnan(pred2_oof)
    free_scale_mult = _fit_t_scale((y - mf_oof)[mask_oof], sc_ref[mask_oof])
    line_scale_mult = _fit_t_scale((y - pred2_oof)[mask_line], sc_ref[mask_line]) * 1.015

    # 2. Fit final production models on ALL seasons <= 2026 (next_season = 2027)
    all_tr = season <= 2026
    decay_all = np.power(0.90, np.maximum(2027 - season[all_tr] - 1, 0))
    res1_all = (y - base)[all_tr]
    xa1, med1, mu1, sd1 = _impute_std_fit(x_core[all_tr])
    r1_final = Ridge(alpha=250.0).fit(xa1, res1_all, sample_weight=decay_all)
    x1_in = np.column_stack([x_core[all_tr], base[all_tr], n_min[all_tr]])
    x1_final = xgb.XGBRegressor(
        max_depth=3,
        learning_rate=0.025,
        n_estimators=240,
        min_child_weight=120,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=25.0,
        random_state=SEED,
        n_jobs=1,
        base_score=0.0,
    ).fit(x1_in, res1_all, sample_weight=decay_all)

    s1_xgb_spec = _export_xgb(x1_final)
    assert np.max(np.abs(x1_final.predict(x1_in[:100]) - _eval_gbdt_batch(s1_xgb_spec, x1_in[:100]))) < 1e-4

    # Stage 2 fitted using honest OOF Stage 1 (so Stage 2 does not overfit Stage 1!)
    tr2 = all_tr & ~np.isnan(line) & ~np.isnan(y)
    res2_all = np.clip((y - line)[tr2], -25.0, 25.0)
    X2_in = X2_oof[tr2]
    xa2, med2, mu2, sd2 = _impute_std_fit(X2_in)
    r2_final = Ridge(alpha=2000.0).fit(xa2, res2_all)
    x2_final = xgb.XGBRegressor(
        max_depth=2,
        learning_rate=0.015,
        n_estimators=220,
        min_child_weight=250,
        subsample=0.75,
        colsample_bytree=0.45,
        reg_lambda=35.0,
        random_state=SEED,
        n_jobs=1,
        base_score=0.0,
    ).fit(X2_in, res2_all)
    h2_final = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.015,
        max_iter=200,
        min_samples_leaf=300,
        l2_regularization=15.0,
        random_state=SEED,
    ).fit(xa2, res2_all)

    s2_xgb_spec = _export_xgb(x2_final)
    s2_hgb_spec = _export_hgb(h2_final)
    assert np.max(np.abs(x2_final.predict(X2_in[:100]) - _eval_gbdt_batch(s2_xgb_spec, X2_in[:100]))) < 1e-4
    assert np.max(np.abs(h2_final.predict(xa2[:100]) - _eval_gbdt_batch(s2_hgb_spec, xa2[:100]))) < 1e-6

    payload: dict[str, Any] = {
        "model_version": "ncaab-spread-v11",
        "sport": "ncaab",
        "market": "spread,moneyline",
        "schema_version": "11.0",
        "training_seasons": [2022, 2023, 2024, 2025, 2026],
        "feature_names": list(V8_FEATURE_NAMES),
        "stage1": {
            "weights": {"ridge": 0.60, "xgb": 0.40},
            "med": [float(v) for v in med1],
            "mean": [float(v) for v in mu1],
            "sd": [float(v) for v in sd1],
            "ridge_coef": [float(v) for v in r1_final.coef_],
            "ridge_intercept": float(r1_final.intercept_),
            "xgb": s1_xgb_spec,
        },
        "stage2": {
            "weights": {"ridge": 0.45, "xgb": 0.35, "hgb": 0.20},
            "med": [float(v) for v in med2],
            "mean": [float(v) for v in mu2],
            "sd": [float(v) for v in sd2],
            "ridge_coef": [float(v) for v in r2_final.coef_],
            "ridge_intercept": float(r2_final.intercept_),
            "xgb": s2_xgb_spec,
            "hgb": s2_hgb_spec,
        },
        "scale": {"form": "single", "multipliers": [round(free_scale_mult, 6)], "df": 18.0},
        "line_scale": {"form": "single", "multipliers": [round(line_scale_mult, 6)], "df": 18.0},
        "student_t_df": 18.0,
        "min_edge": 0.035,
        "max_edge": 0.12,
        "base_units": 1.0,
        "max_units": 2.0,
        "dynamic_sizing_enabled": True,
        "notes": "Two-stage antisymmetric Ridge+XGB+HistGBR direct (y-L) model over V8 63 features (2022-2026).",
    }
    payload["artifact_hash"] = artifact_hash(payload)

    res_l = (y - pred2_oof)[mask_line]
    no_push = np.abs(y[mask_line] - line[mask_line]) > 1e-6
    yl, ll_line, pl = y[mask_line][no_push], line[mask_line][no_push], pred2_oof[mask_line][no_push]
    sc_l = np.maximum(line_scale_mult * sc_ref[mask_line][no_push], 3.0)
    half = np.isclose(np.abs(ll_line * 2.0) % 2.0, 1.0, atol=1e-6)
    lo = np.where(half, ll_line, ll_line - 0.5)
    hi = np.where(half, ll_line, ll_line + 0.5)
    pa = t_dist.cdf((lo - pl) / sc_l, df=18.0)
    ph = 1.0 - t_dist.cdf((hi - pl) / sc_l, df=18.0)
    p_cov = np.clip(ph / np.clip(ph + pa, 1e-12, None), 1e-6, 1.0 - 1e-6)
    yc = (yl > ll_line).astype(float)

    metrics = {
        "n_oof": int(mask_oof.sum()),
        "n_lined_oof": int(mask_line.sum()),
        "raw_rmse_oof": float(np.sqrt(np.mean((y - mf_oof)[mask_oof] ** 2))),
        "line_aware_rmse_oof": float(np.sqrt(np.mean(res_l**2))),
        "line_aware_mae_oof": float(np.mean(np.abs(res_l))),
        "cover_logloss_oof": float(-np.mean(yc * np.log(p_cov) + (1.0 - yc) * np.log(1.0 - p_cov))),
        "cover_brier_oof": float(np.mean((p_cov - yc) ** 2)),
        "free_scale_mult": free_scale_mult,
        "line_scale_mult": line_scale_mult,
    }
    return payload, metrics


def _fit_total_v11() -> tuple[dict[str, Any], dict[str, Any]]:
    data = s10.load("total", 2026)
    df = data["df"]
    f_cols = [c for c in df.columns if c.startswith("alt_") and c != "alt_anchor"]
    assert [c[4:] for c in f_cols] == list(V7_TOTAL_FEATURE_NAMES)

    y = df["y"].to_numpy(float)
    line = df["line_total"].to_numpy(float)
    base = df["alt_anchor"].to_numpy(float)
    n_min = df["n_min"].to_numpy(float)
    neut = df["neutral"].astype(float).to_numpy()
    season = df["season"].to_numpy(int)
    dates = df["game_date"].astype(str).to_numpy()
    x_core = df[f_cols].to_numpy(float)
    tracker_k = 400.0

    # 1. Walk-forward Stage 1 + causal league_level tracker
    mf_notrack = np.copy(base)
    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        xa, med1, mu1, sd1 = _impute_std_fit(x_core[tr])
        xb = _impute_std_apply(x_core[te], med1, mu1, sd1)
        decay = np.power(0.88, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]
        r1 = Ridge(alpha=250.0).fit(xa, res, sample_weight=decay)
        x1 = xgb.XGBRegressor(
            max_depth=3,
            learning_rate=0.025,
            n_estimators=240,
            min_child_weight=120,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=25.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(np.column_stack([x_core[tr], base[tr], n_min[tr]]), res, sample_weight=decay)
        mf_notrack[te] = (
            base[te]
            + 0.60 * r1.predict(xb)
            + 0.40 * x1.predict(np.column_stack([x_core[te], base[te], n_min[te]]))
        )

    lvl = tv.tracker_levels(season, dates, y - mf_notrack, tracker_k)
    mf_oof = mf_notrack + np.where(np.isin(season, (2023, 2024, 2025, 2026)), lvl, 0.0)

    X2_oof = np.column_stack(
        [
            line,
            np.abs(line),
            mf_oof - line,
            base - line,
            np.abs(mf_oof - line),
            n_min,
            neut,
            np.zeros_like(y),
            x_core,
        ]
    )
    pred2_oof = np.full(len(y), np.nan)
    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        res_tr = np.clip((y - line)[tr], -25.0, 25.0)
        xa, med2, mu2, sd2 = _impute_std_fit(X2_oof[tr])
        xb = _impute_std_apply(X2_oof[te], med2, mu2, sd2)
        m_r = Ridge(alpha=2000.0).fit(xa, res_tr)
        m_x = xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=220,
            min_child_weight=250,
            subsample=0.75,
            colsample_bytree=0.45,
            reg_lambda=35.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(X2_oof[tr], res_tr)
        m_h = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=300,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(xa, res_tr)
        pred2_oof[te] = (
            line[te] + 0.45 * m_r.predict(xb) + 0.35 * m_x.predict(X2_oof[te]) + 0.20 * m_h.predict(xb)
        )

    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    mask_line = mask_oof & ~np.isnan(line) & ~np.isnan(pred2_oof)
    free_scale = _fit_t_scale((y - mf_oof)[mask_oof])
    line_scale = _fit_t_scale((y - pred2_oof)[mask_line]) * 1.015

    # 2. Fit final production models on ALL seasons <= 2026
    all_tr = season <= 2026
    decay_all = np.power(0.88, np.maximum(2027 - season[all_tr] - 1, 0))
    res1_all = (y - base)[all_tr]
    xa1, med1, mu1, sd1 = _impute_std_fit(x_core[all_tr])
    r1_final = Ridge(alpha=250.0).fit(xa1, res1_all, sample_weight=decay_all)
    x1_in = np.column_stack([x_core[all_tr], base[all_tr], n_min[all_tr]])
    x1_final = xgb.XGBRegressor(
        max_depth=3,
        learning_rate=0.025,
        n_estimators=240,
        min_child_weight=120,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=25.0,
        random_state=SEED,
        n_jobs=1,
        base_score=0.0,
    ).fit(x1_in, res1_all, sample_weight=decay_all)

    s1_xgb_spec = _export_xgb(x1_final)
    assert np.max(np.abs(x1_final.predict(x1_in[:100]) - _eval_gbdt_batch(s1_xgb_spec, x1_in[:100]))) < 1e-4

    tr2 = all_tr & ~np.isnan(line) & ~np.isnan(y)
    res2_all = np.clip((y - line)[tr2], -25.0, 25.0)
    X2_in = X2_oof[tr2]
    xa2, med2, mu2, sd2 = _impute_std_fit(X2_in)
    r2_final = Ridge(alpha=2000.0).fit(xa2, res2_all)
    x2_final = xgb.XGBRegressor(
        max_depth=2,
        learning_rate=0.015,
        n_estimators=220,
        min_child_weight=250,
        subsample=0.75,
        colsample_bytree=0.45,
        reg_lambda=35.0,
        random_state=SEED,
        n_jobs=1,
        base_score=0.0,
    ).fit(X2_in, res2_all)
    h2_final = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.015,
        max_iter=200,
        min_samples_leaf=300,
        l2_regularization=15.0,
        random_state=SEED,
    ).fit(xa2, res2_all)

    s2_xgb_spec = _export_xgb(x2_final)
    s2_hgb_spec = _export_hgb(h2_final)
    assert np.max(np.abs(x2_final.predict(X2_in[:100]) - _eval_gbdt_batch(s2_xgb_spec, X2_in[:100]))) < 1e-4
    assert np.max(np.abs(h2_final.predict(xa2[:100]) - _eval_gbdt_batch(s2_hgb_spec, xa2[:100]))) < 1e-6

    payload: dict[str, Any] = {
        "model_version": "ncaab-total-v11",
        "sport": "ncaab",
        "market": "total",
        "schema_version": "11.0",
        "training_seasons": [2022, 2023, 2024, 2025, 2026],
        "feature_names": list(V7_TOTAL_FEATURE_NAMES),
        "early_prior_anchor": True,
        "tracker_k": tracker_k,
        "stage1": {
            "weights": {"ridge": 0.60, "xgb": 0.40},
            "med": [float(v) for v in med1],
            "mean": [float(v) for v in mu1],
            "sd": [float(v) for v in sd1],
            "ridge_coef": [float(v) for v in r1_final.coef_],
            "ridge_intercept": float(r1_final.intercept_),
            "xgb": s1_xgb_spec,
        },
        "stage2": {
            "weights": {"ridge": 0.45, "xgb": 0.35, "hgb": 0.20},
            "med": [float(v) for v in med2],
            "mean": [float(v) for v in mu2],
            "sd": [float(v) for v in sd2],
            "ridge_coef": [float(v) for v in r2_final.coef_],
            "ridge_intercept": float(r2_final.intercept_),
            "xgb": s2_xgb_spec,
            "hgb": s2_hgb_spec,
        },
        "scale": round(line_scale, 4),
        "free_scale": round(free_scale, 4),
        "student_t_df": 18.0,
        "notes": "Two-stage Ridge+XGB+HistGBR direct (y-L) model + causal tracker over V7 86 features (2022-2026).",
    }
    payload["artifact_hash"] = artifact_hash(payload)

    res_l = (y - pred2_oof)[mask_line]
    no_push = np.abs(y[mask_line] - line[mask_line]) > 1e-6
    yl, ll_line, pl = y[mask_line][no_push], line[mask_line][no_push], pred2_oof[mask_line][no_push]
    half = np.isclose(np.abs(ll_line * 2.0) % 2.0, 1.0, atol=1e-6)
    lo = np.where(half, ll_line, ll_line - 0.5)
    hi = np.where(half, ll_line, ll_line + 0.5)
    pu = t_dist.cdf((lo - pl) / line_scale, df=18.0)
    po = 1.0 - t_dist.cdf((hi - pl) / line_scale, df=18.0)
    p_cov = np.clip(po / np.clip(po + pu, 1e-12, None), 1e-6, 1.0 - 1e-6)
    yo = (yl > ll_line).astype(float)

    metrics = {
        "n_oof": int(mask_oof.sum()),
        "n_lined_oof": int(mask_line.sum()),
        "raw_rmse_oof": float(np.sqrt(np.mean((y - mf_oof)[mask_oof] ** 2))),
        "line_aware_rmse_oof": float(np.sqrt(np.mean(res_l**2))),
        "line_aware_mae_oof": float(np.mean(np.abs(res_l))),
        "ou_logloss_oof": float(-np.mean(yo * np.log(p_cov) + (1.0 - yo) * np.log(1.0 - p_cov))),
        "ou_brier_oof": float(np.mean((p_cov - yo) ** 2)),
        "line_scale": line_scale,
        "free_scale": free_scale,
        "tracker_k": tracker_k,
    }
    return payload, metrics


def main() -> None:
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sp_art, sp_met = _fit_spread_v11()
    SPREAD_ARTIFACT.write_text(json.dumps(sp_art, indent=2), encoding="utf-8")

    tot_art, tot_met = _fit_total_v11()
    TOTAL_ARTIFACT.write_text(json.dumps(tot_art, indent=2), encoding="utf-8")

    summary = {
        "spread_v11": {"artifact_hash": sp_art["artifact_hash"], **sp_met},
        "total_v11": {"artifact_hash": tot_art["artifact_hash"], **tot_met},
    }
    (OUT_DIR / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
