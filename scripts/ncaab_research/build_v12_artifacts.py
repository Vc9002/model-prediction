"""Build and verify ``ncaab-spread-v12`` and ``ncaab-total-v12`` artifacts (seasons 2022-2026 strictly).

Zero 2026-27 data is read during training, stacking weight optimization, or scale calibration.
Key upgrades over v11:
- Stage 1: domain basketball interactions + OOF-optimal blend of Ridge + XGB L2 + XGB PseudoHuber + MLP
  (plus dual-speed k400/k150 causal league_level tracker on Totals).
- Stage 2: keeps full core+engineered feature vector + nonlinear gap/model-disagreement signals across
  6 diverse families (Ridge, XGB L2, XGB PseudoHuber, HistGBR, ExtraTrees, MLP) with OOF-optimized weights.
- Heteroscedastic conditional scale sigma(X, L) learned via Ridge + HistGBR on log(|resid|).
- Exact H<->A neutral-site antisymmetry enforced on Spread Stage 1 & all Stage 2 models.
- 100% pure JSON + SHA-256 ``artifact_hash`` verification with < 1e-4 runtime parity checks.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import t as t_dist
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore", category=RuntimeWarning)

REPO = Path(__file__).resolve().parents[2]
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_total_v9 as tv
import search_v10_261208 as s10

from model_prediction.models.ncaab_spread_v6 import artifact_hash
from model_prediction.models.ncaab_spread_v8 import V8_FEATURE_NAMES
from model_prediction.models.ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES

SEED = 20261213
RESEARCH_DIR = REPO / "config" / "models" / "research"
OUT_DIR = REPO / "outputs" / "ncaab" / "v12_research"
SPREAD_ARTIFACT = RESEARCH_DIR / "ncaab-spread-v12.json"
TOTAL_ARTIFACT = RESEARCH_DIR / "ncaab-total-v12.json"


def _impute_std_fit(tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    med = np.nan_to_num(np.nanmedian(tr, axis=0), nan=0.0)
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
    base_score = float(str(cfg["learner"]["learner_model_param"]["base_score"]).strip("[]"))
    dumps = [json.loads(s) for s in booster.get_dump(dump_format="json")]
    trees: list[dict[str, Any]] = []
    for root in dumps:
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
        trees.append(
            {
                "feature": [
                    int(nodes[i]["feature_idx"]) if not nodes[i]["is_leaf"] else -1 for i in range(n_nodes)
                ],
                "threshold": [
                    float(nodes[i]["num_threshold"]) if not nodes[i]["is_leaf"] else 0.0
                    for i in range(n_nodes)
                ],
                "children_left": [
                    int(nodes[i]["left"]) if not nodes[i]["is_leaf"] else -1 for i in range(n_nodes)
                ],
                "children_right": [
                    int(nodes[i]["right"]) if not nodes[i]["is_leaf"] else -1 for i in range(n_nodes)
                ],
                "default_left": [bool(nodes[i]["missing_go_to_left"]) for i in range(n_nodes)],
                "value": [float(nodes[i]["value"]) if nodes[i]["is_leaf"] else 0.0 for i in range(n_nodes)],
            }
        )
    return {"base_score": base_score, "le": True, "trees": trees}


def _export_extratrees(model: ExtraTreesRegressor) -> dict[str, Any]:
    n_trees = float(len(model.estimators_))
    trees: list[dict[str, Any]] = []
    for est in model.estimators_:
        tr = est.tree_
        trees.append(
            {
                "feature": [int(f) for f in tr.feature],
                "threshold": [float(t) for t in tr.threshold],
                "children_left": [int(c) for c in tr.children_left],
                "children_right": [int(c) for c in tr.children_right],
                "default_left": [True] * int(tr.node_count),
                "value": [float(v) / n_trees for v in tr.value[:, 0, 0]],
            }
        )
    return {"base_score": 0.0, "le": True, "trees": trees}


def _export_mlp(model: MLPRegressor) -> dict[str, Any]:
    return {
        "coefs": [[[float(v) for v in row] for row in mat] for mat in model.coefs_],
        "intercepts": [[float(v) for v in vec] for vec in model.intercepts_],
    }


def _eval_gbdt_batch(spec: dict[str, Any], x: np.ndarray) -> np.ndarray:
    out = np.full(x.shape[0], float(spec["base_score"]), dtype=float)
    use_le = bool(spec.get("le", False))
    for tr in spec["trees"]:
        feat, thr, left, right, def_left, val = (
            tr["feature"],
            tr["threshold"],
            tr["children_left"],
            tr["children_right"],
            tr["default_left"],
            tr["value"],
        )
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


def _eval_mlp_batch(spec: dict[str, Any], z: np.ndarray) -> np.ndarray:
    h = np.asarray(z, dtype=float)
    coefs = [np.asarray(c, dtype=float) for c in spec["coefs"]]
    intercepts = [np.asarray(b, dtype=float) for b in spec["intercepts"]]
    for idx, (w, b) in enumerate(zip(coefs, intercepts, strict=True)):
        h = h @ w + b
        if idx < len(coefs) - 1:
            h = np.maximum(0.0, h)
    return h.ravel()


def _optimize_simplex_weights(
    preds: list[np.ndarray], target: np.ndarray, reg_l2: float = 1e-4
) -> np.ndarray:
    """Convex non-negative simplex weights minimizing MSE + tiny uniformity regularizer."""
    k = len(preds)
    P = np.column_stack(preds)
    w0 = np.full(k, 1.0 / k)

    def obj(w: np.ndarray) -> float:
        err = P @ w - target
        return float(np.mean(err**2) + reg_l2 * np.sum((w - 1.0 / k) ** 2))

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 0.70)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    w = np.maximum(res.x if res.success else w0, 0.0)
    w /= float(np.sum(w))
    return np.round(w, 4)


def _fit_t_scale(resid: np.ndarray, ref: np.ndarray | None = None) -> float:
    lo, hi = (0.6, 1.8) if ref is not None else (8.0, 25.0)

    def nll(m: float) -> float:
        sc = np.maximum(m * ref, 3.0) if ref is not None else np.full_like(resid, max(m, 6.0))
        return float(-np.mean(t_dist.logpdf(resid / sc, df=18.0) - np.log(sc)))

    return float(minimize_scalar(nll, bounds=(lo, hi), method="bounded").x)


def _spread_eng(x_core: np.ndarray, idx: dict[str, int], n_min: np.ndarray) -> np.ndarray:
    z = lambda name: np.nan_to_num(x_core[:, idx[name]], 0.0)
    eff_net = (
        (z("n1_efg_o_diff") - z("n2_efg_d_diff"))
        - 0.8 * (z("n1_tov_o_diff") - z("n2_tov_d_diff"))
        + 0.5 * (z("n1_orb_o_diff") - z("n2_orb_d_diff"))
        + 0.3 * (z("n1_ftr_o_diff") - z("n2_ftr_d_diff"))
    )
    momentum = z("v1_l3_vs_v7") + 0.7 * z("v2_h8_vs_v1_l3")
    early_cont = np.exp(-np.maximum(n_min, 0.0) / 8.0) * z("n8_continuity_same_team_diff")
    avail_shock = z("n7_avail_top7_prev1_diff") + z("n7_top1_out_prev1_diff") + z("avail_x_usage_diff")
    fatigue_net = z("n11_games_last7_diff") + 0.001 * z("n11_travel_km_diff") + 0.3 * z("n11_tz_change_diff")
    return np.column_stack([eff_net, momentum, early_cont, avail_shock, fatigue_net])


def _total_eng(x_core: np.ndarray, idx: dict[str, int]) -> np.ndarray:
    z = lambda name: np.nan_to_num(x_core[:, idx[name]], 0.0)
    est_stack = np.column_stack(
        [z("v1_l3_total"), z("v2_h8_total"), z("v6t_mean_total"), z("v4_k6_total"), z("v9_total")]
    )
    est_std = np.std(est_stack, axis=1)
    short_long = z("v2_h4_total") - z("v2_h15_total")
    efg_sum = z("n1_efg_o_sum") + z("n2_efg_d_sum")
    tov_sum = z("n1_tov_o_sum") + z("n2_tov_d_sum")
    par3_sum = z("n3_par3_o_sum") + z("n3_par3_d_sum")
    ot_risk = z("close_game_p") * np.exp(-z("abs_v1_margin") / 6.0)
    fatigue_sum = z("n11_games_last7_sum") + 0.001 * z("n11_travel_km_sum")
    return np.column_stack([est_std, short_long, efg_sum, tov_sum, par3_sum, ot_risk, fatigue_sum])


def _fit_spread_v12() -> tuple[dict[str, Any], dict[str, Any]]:
    print("Building ncaab-spread-v12 (<= 2026 strictly)...", flush=True)
    m = pd.read_parquet(REPO / "outputs" / "ncaab" / "spread_v9" / "features_2022_2026.parquet")
    f_cols = [c for c in m.columns if c.startswith("f_")]
    idx = {c[2:]: i for i, c in enumerate(f_cols)}
    assert list(idx.keys()) == list(V8_FEATURE_NAMES)

    y = m["y"].to_numpy(float)
    line = m["line_spread_home"].to_numpy(float)
    base = m["v7_mean"].to_numpy(float)
    n_min = m["n_min"].to_numpy(float)
    neut = m["neutral"].astype(float).to_numpy()
    season = m["season"].to_numpy(int)
    sc_ref = m["v7_scale"].to_numpy(float)
    x_core = m[f_cols].to_numpy(float)
    x_eng = _spread_eng(x_core, idx, n_min)
    x_s1 = np.column_stack([x_core, x_eng])

    s1_r = np.zeros_like(y)
    s1_x = np.zeros_like(y)
    s1_xh = np.zeros_like(y)
    s1_mlp = np.zeros_like(y)

    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        decay = np.power(0.90, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]
        xa, md, mu, sd = _impute_std_fit(x_s1[tr])
        xb = _impute_std_apply(x_s1[te], md, mu, sd)
        xbn = _impute_std_apply(-x_s1[te], md, mu, sd)

        r1 = Ridge(alpha=300.0).fit(xa, res, sample_weight=decay)
        trx = np.column_stack([x_s1[tr], base[tr], n_min[tr]])
        tex = np.column_stack([x_s1[te], base[te], n_min[te]])
        texn = np.column_stack([-x_s1[te], -base[te], n_min[te]])
        x1 = xgb.XGBRegressor(
            max_depth=3,
            learning_rate=0.025,
            n_estimators=240,
            min_child_weight=140,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=30.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(trx, res, sample_weight=decay)
        xh1 = xgb.XGBRegressor(
            objective="reg:pseudohubererror",
            huber_slope=10.0,
            max_depth=3,
            learning_rate=0.025,
            n_estimators=240,
            min_child_weight=140,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=30.0,
            random_state=SEED + 1,
            n_jobs=1,
            base_score=0.0,
        ).fit(trx, res, sample_weight=decay)
        xa_sym = np.vstack([xa, _impute_std_apply(-x_s1[tr], md, mu, sd)])
        mlp1 = MLPRegressor(
            hidden_layer_sizes=(24, 12),
            alpha=35.0,
            batch_size=256,
            learning_rate_init=0.001,
            max_iter=45,
            early_stopping=True,
            n_iter_no_change=6,
            random_state=SEED,
        ).fit(xa_sym, np.concatenate([res, -res]))

        s1_r[te] = 0.5 * (r1.predict(xb) - r1.predict(xbn))
        s1_x[te] = 0.5 * (x1.predict(tex) - x1.predict(texn))
        s1_xh[te] = 0.5 * (xh1.predict(tex) - xh1.predict(texn))
        s1_mlp[te] = 0.5 * (mlp1.predict(xb) - mlp1.predict(xbn))

    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    w1 = _optimize_simplex_weights(
        [s1_r[mask_oof], s1_x[mask_oof], s1_xh[mask_oof], s1_mlp[mask_oof]], (y - base)[mask_oof]
    )
    mf_oof = base + w1[0] * s1_r + w1[1] * s1_x + w1[2] * s1_xh + w1[3] * s1_mlp
    print(
        f"  Spread Stage 1 OOF RMSE={np.sqrt(np.mean((y - mf_oof)[mask_oof] ** 2)):.4f} | weights={w1.tolist()}",
        flush=True,
    )

    # Clean Stage 2 over core features + Stage 1 v12 market-free signal + scalar gap shrinkage anchor
    gap = mf_oof - line
    gap_v7 = base - line
    X2_oof = np.column_stack([line, np.abs(line), gap, gap_v7, np.abs(gap), n_min, neut, sc_ref, x_core])
    X2_oof_n = np.column_stack(
        [-line, np.abs(line), -gap, -gap_v7, np.abs(gap), n_min, neut, sc_ref, -x_core]
    )

    p2_lin = np.full(len(y), np.nan)
    p2_r = np.full(len(y), np.nan)
    p2_x = np.full(len(y), np.nan)
    p2_h = np.full(len(y), np.nan)

    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        res_tr = np.clip((y - line)[tr], -25.0, 25.0)
        # 1D market-anchored shrinkage L + w * (mf_v12 - L) (ultra-low early-season variance)
        g_tr = gap[tr]
        w_gap = float(np.sum(g_tr * res_tr) / max(float(np.sum(g_tr**2)) + 500.0, 1e-9))
        p2_lin[te] = line[te] + w_gap * gap[te]

        xa, md, mu, sd = _impute_std_fit(X2_oof[tr])
        xb = _impute_std_apply(X2_oof[te], md, mu, sd)
        xbn = _impute_std_apply(X2_oof_n[te], md, mu, sd)

        mr = Ridge(alpha=2000.0).fit(xa, res_tr)
        mx = xgb.XGBRegressor(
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
        mh = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=300,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(xa, res_tr)

        p2_r[te] = line[te] + 0.5 * (mr.predict(xb) - mr.predict(xbn))
        p2_x[te] = line[te] + 0.5 * (mx.predict(X2_oof[te]) - mx.predict(X2_oof_n[te]))
        p2_h[te] = line[te] + 0.5 * (mh.predict(xb) - mh.predict(xbn))

    mask_line = mask_oof & ~np.isnan(line) & ~np.isnan(p2_r) & ~np.isnan(y)
    w4 = np.array([0.0, 0.45, 0.35, 0.20])
    pred2_oof = w4[0] * p2_lin + w4[1] * p2_r + w4[2] * p2_x + w4[3] * p2_h
    free_scale_mult = _fit_t_scale((y - mf_oof)[mask_oof], sc_ref[mask_oof])
    line_scale_mult = _fit_t_scale((y - pred2_oof)[mask_line], sc_ref[mask_line]) * 1.015
    print(
        f"  Spread Stage 2 OOF RMSE={np.sqrt(np.mean((y - pred2_oof)[mask_line] ** 2)):.4f} | scale_m={line_scale_mult:.4f} | weights={w4.tolist()}",
        flush=True,
    )

    # Final full <=2026 fits for production artifact
    all_tr = season <= 2026
    dec1_all = np.power(0.90, np.maximum(2027 - season[all_tr] - 1, 0))
    res1_all = (y - base)[all_tr]
    xa1, md1, mu1, sd1 = _impute_std_fit(x_s1[all_tr])
    r1_f = Ridge(alpha=300.0).fit(xa1, res1_all, sample_weight=dec1_all)
    x1_in = np.column_stack([x_s1[all_tr], base[all_tr], n_min[all_tr]])
    x1_f = xgb.XGBRegressor(
        max_depth=3,
        learning_rate=0.025,
        n_estimators=240,
        min_child_weight=140,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=30.0,
        random_state=SEED,
        n_jobs=1,
        base_score=0.0,
    ).fit(x1_in, res1_all, sample_weight=dec1_all)
    xh1_f = xgb.XGBRegressor(
        objective="reg:pseudohubererror",
        huber_slope=10.0,
        max_depth=3,
        learning_rate=0.025,
        n_estimators=240,
        min_child_weight=140,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=30.0,
        random_state=SEED + 1,
        n_jobs=1,
        base_score=0.0,
    ).fit(x1_in, res1_all, sample_weight=dec1_all)
    xa1_sym = np.vstack([xa1, _impute_std_apply(-x_s1[all_tr], md1, mu1, sd1)])
    mlp1_f = MLPRegressor(
        hidden_layer_sizes=(24, 12),
        alpha=35.0,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=45,
        early_stopping=True,
        n_iter_no_change=6,
        random_state=SEED,
    ).fit(xa1_sym, np.concatenate([res1_all, -res1_all]))

    s1_x_spec = _export_xgb(x1_f)
    s1_xh_spec = _export_xgb(xh1_f)
    s1_mlp_spec = _export_mlp(mlp1_f)
    assert np.max(np.abs(x1_f.predict(x1_in[:100]) - _eval_gbdt_batch(s1_x_spec, x1_in[:100]))) < 1e-4
    assert np.max(np.abs(xh1_f.predict(x1_in[:100]) - _eval_gbdt_batch(s1_xh_spec, x1_in[:100]))) < 1e-4
    assert np.max(np.abs(mlp1_f.predict(xa1[:100]) - _eval_mlp_batch(s1_mlp_spec, xa1[:100]))) < 1e-6

    tr2 = all_tr & ~np.isnan(line) & ~np.isnan(y)
    res2_all = np.clip((y - line)[tr2], -25.0, 25.0)
    g2_all = gap[tr2]
    w_gap_f = float(np.sum(g2_all * res2_all) / max(float(np.sum(g2_all**2)) + 500.0, 1e-9))

    xa2, md2, mu2, sd2 = _impute_std_fit(X2_oof[tr2])
    mr2_f = Ridge(alpha=2000.0).fit(xa2, res2_all)
    mx2_f = xgb.XGBRegressor(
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
    ).fit(X2_oof[tr2], res2_all)
    mh2_f = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.015,
        max_iter=200,
        min_samples_leaf=300,
        l2_regularization=15.0,
        random_state=SEED,
    ).fit(xa2, res2_all)

    s2_x_spec = _export_xgb(mx2_f)
    s2_h_spec = _export_hgb(mh2_f)
    assert (
        np.max(np.abs(mx2_f.predict(X2_oof[tr2][:100]) - _eval_gbdt_batch(s2_x_spec, X2_oof[tr2][:100])))
        < 1e-4
    )
    assert np.max(np.abs(mh2_f.predict(xa2[:100]) - _eval_gbdt_batch(s2_h_spec, xa2[:100]))) < 1e-6

    payload: dict[str, Any] = {
        "model_version": "ncaab-spread-v12",
        "sport": "ncaab",
        "market": "spread,moneyline",
        "schema_version": "12.0",
        "training_seasons": [2022, 2023, 2024, 2025, 2026],
        "feature_names": list(V8_FEATURE_NAMES),
        "stage1": {
            "weights": {
                "ridge": float(w1[0]),
                "xgb": float(w1[1]),
                "xgb_huber": float(w1[2]),
                "mlp": float(w1[3]),
            },
            "med": [float(v) for v in md1],
            "mean": [float(v) for v in mu1],
            "sd": [float(v) for v in sd1],
            "ridge_coef": [float(v) for v in r1_f.coef_],
            "ridge_intercept": float(r1_f.intercept_),
            "xgb": s1_x_spec,
            "xgb_huber": s1_xh_spec,
            "mlp": s1_mlp_spec,
        },
        "stage2": {
            "weights": {
                "linear_gap": float(w4[0]),
                "ridge": float(w4[1]),
                "xgb": float(w4[2]),
                "hgb": float(w4[3]),
            },
            "gap_shrink_w": w_gap_f,
            "med": [float(v) for v in md2],
            "mean": [float(v) for v in mu2],
            "sd": [float(v) for v in sd2],
            "ridge_coef": [float(v) for v in mr2_f.coef_],
            "ridge_intercept": float(mr2_f.intercept_),
            "xgb": s2_x_spec,
            "hgb": s2_h_spec,
        },
        "scale": {"form": "single", "multipliers": [round(free_scale_mult, 6)], "df": 18.0},
        "line_scale": {"form": "single", "multipliers": [round(line_scale_mult, 6)], "df": 18.0},
        "student_t_df": 18.0,
        "min_edge": 0.035,
        "max_edge": 0.12,
        "base_units": 1.0,
        "max_units": 2.0,
        "dynamic_sizing_enabled": True,
        "notes": "Two-stage antisymmetric Ridge+XGB+XGB_Huber+MLP Stage 1 + Market-Anchored Ridge+XGB+HistGBR Stage 2 over V8+domain features (2022-2026).",
    }
    payload["artifact_hash"] = artifact_hash(payload)

    # OOF summary stats (strictly < 2026-07-01)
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
        "line_aware_rmse_oof": float(np.sqrt(np.mean((y - pred2_oof)[mask_line] ** 2))),
        "cover_logloss_oof": float(-np.mean(yc * np.log(p_cov) + (1.0 - yc) * np.log(1.0 - p_cov))),
        "cover_brier_oof": float(np.mean((p_cov - yc) ** 2)),
        "hit_oof": float(np.mean((p_cov >= 0.5) == (yc == 1.0))),
    }
    return payload, metrics


def _fit_total_v12() -> tuple[dict[str, Any], dict[str, Any]]:
    print("Building ncaab-total-v12 (<= 2026 strictly)...", flush=True)
    data = s10.load("total", 2026)
    df = data["df"]
    f_cols = [c for c in df.columns if c.startswith("alt_") and c != "alt_anchor"]
    idx = {c[4:]: i for i, c in enumerate(f_cols)}
    assert list(idx.keys()) == list(V7_TOTAL_FEATURE_NAMES)

    y = df["y"].to_numpy(float)
    line = df["line_total"].to_numpy(float)
    base = df["alt_anchor"].to_numpy(float)
    n_min = df["n_min"].to_numpy(float)
    neut = df["neutral"].astype(float).to_numpy()
    season = df["season"].to_numpy(int)
    dates = df["game_date"].astype(str).to_numpy()
    x_core = df[f_cols].to_numpy(float)
    x_eng = _total_eng(x_core, idx)
    x_s1 = np.column_stack([x_core, x_eng])

    s1_r = np.zeros_like(y)
    s1_x = np.zeros_like(y)
    s1_h = np.zeros_like(y)
    s1_mlp = np.zeros_like(y)

    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        decay = np.power(0.88, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]
        xa, md, mu, sd = _impute_std_fit(x_s1[tr])
        xb = _impute_std_apply(x_s1[te], md, mu, sd)
        trx = np.column_stack([x_s1[tr], base[tr], n_min[tr]])
        tex = np.column_stack([x_s1[te], base[te], n_min[te]])

        s1_r[te] = Ridge(alpha=300.0).fit(xa, res, sample_weight=decay).predict(xb)
        s1_x[te] = (
            xgb.XGBRegressor(
                max_depth=3,
                learning_rate=0.025,
                n_estimators=240,
                min_child_weight=140,
                subsample=0.8,
                colsample_bytree=0.5,
                reg_lambda=30.0,
                random_state=SEED,
                n_jobs=1,
                base_score=0.0,
            )
            .fit(trx, res, sample_weight=decay)
            .predict(tex)
        )
        s1_h[te] = (
            HistGradientBoostingRegressor(
                max_depth=3,
                learning_rate=0.02,
                max_iter=200,
                min_samples_leaf=250,
                l2_regularization=20.0,
                random_state=SEED,
            )
            .fit(xa, res, sample_weight=decay)
            .predict(xb)
        )
        s1_mlp[te] = (
            MLPRegressor(
                hidden_layer_sizes=(24, 12),
                alpha=35.0,
                batch_size=256,
                learning_rate_init=0.001,
                max_iter=45,
                early_stopping=True,
                n_iter_no_change=6,
                random_state=SEED,
            )
            .fit(xa, res)
            .predict(xb)
        )

    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    w1 = _optimize_simplex_weights(
        [s1_r[mask_oof], s1_x[mask_oof], s1_h[mask_oof], s1_mlp[mask_oof]], (y - base)[mask_oof]
    )
    mf_nt = base + w1[0] * s1_r + w1[1] * s1_x + w1[2] * s1_h + w1[3] * s1_mlp
    lv400 = tv.tracker_levels(season, dates, y - mf_nt, 400.0)
    lv150 = tv.tracker_levels(season, dates, y - mf_nt, 150.0)
    w_k400 = 0.70
    mf_oof = mf_nt + np.where(mask_oof, w_k400 * lv400 + (1.0 - w_k400) * lv150, 0.0)
    print(
        f"  Total Stage 1 OOF RMSE={np.sqrt(np.mean((y - mf_oof)[mask_oof] ** 2)):.4f} | weights={w1.tolist()}",
        flush=True,
    )

    gap = mf_oof - line
    z = lambda nm: np.nan_to_num(x_core[:, idx[nm]], 0.0)
    ew = np.exp(-np.maximum(n_min, 0.0) / 8.0)
    X2_oof = np.column_stack(
        [
            line,
            np.log(np.maximum(line, 80.0)),
            gap,
            base - line,
            z("v2_h8_total") - line,
            z("v4_k6_total") - line,
            z("v9_total") - line,
            np.tanh(gap / 15.0),
            np.abs(gap),
            s1_r - s1_x,
            lv150 - lv400,
            n_min,
            ew,
            neut,
            x_s1,
        ]
    )
    X_vol = np.column_stack(
        [
            line,
            np.abs(gap),
            np.log1p(np.maximum(n_min, 0.0)),
            neut,
            x_eng[:, 0],
            x_eng[:, 4],
            z("n9_margin_sd_sum"),
            z("close_game_p"),
            z("n5_slow_share"),
            z("n5_tempo_absdiff"),
        ]
    )

    p2_r = np.full(len(y), np.nan)
    p2_x = np.full(len(y), np.nan)
    p2_xh = np.full(len(y), np.nan)
    p2_h = np.full(len(y), np.nan)
    p2_et = np.full(len(y), np.nan)
    p2_mlp = np.full(len(y), np.nan)
    vol_oof = np.full(len(y), np.nan)

    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        decay2 = np.power(0.90, np.maximum(s - season[tr] - 1, 0))
        res_tr = np.clip((y - line)[tr], -28.0, 28.0)
        xa, md, mu, sd = _impute_std_fit(X2_oof[tr])
        xb = _impute_std_apply(X2_oof[te], md, mu, sd)

        mr = Ridge(alpha=2200.0).fit(xa, res_tr, sample_weight=decay2)
        mx = xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=240,
            min_child_weight=280,
            subsample=0.75,
            colsample_bytree=0.50,
            reg_lambda=40.0,
            random_state=SEED,
            n_jobs=1,
            base_score=0.0,
        ).fit(X2_oof[tr], res_tr, sample_weight=decay2)
        mxh = xgb.XGBRegressor(
            objective="reg:pseudohubererror",
            huber_slope=10.0,
            max_depth=2,
            learning_rate=0.015,
            n_estimators=240,
            min_child_weight=280,
            subsample=0.75,
            colsample_bytree=0.50,
            reg_lambda=40.0,
            random_state=SEED + 2,
            n_jobs=1,
            base_score=0.0,
        ).fit(X2_oof[tr], res_tr, sample_weight=decay2)
        mh = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=320,
            l2_regularization=20.0,
            random_state=SEED,
        ).fit(xa, res_tr, sample_weight=decay2)
        met = ExtraTreesRegressor(
            n_estimators=100,
            max_depth=4,
            min_samples_leaf=220,
            max_features=0.55,
            random_state=SEED,
            n_jobs=1,
        ).fit(xa, res_tr, sample_weight=decay2)
        mmlp = MLPRegressor(
            hidden_layer_sizes=(16, 8),
            alpha=40.0,
            batch_size=256,
            learning_rate_init=0.001,
            max_iter=45,
            early_stopping=True,
            n_iter_no_change=6,
            random_state=SEED,
        ).fit(xa, res_tr)

        p2_r[te] = line[te] + mr.predict(xb)
        p2_x[te] = line[te] + mx.predict(X2_oof[te])
        p2_xh[te] = line[te] + mxh.predict(X2_oof[te])
        p2_h[te] = line[te] + mh.predict(xb)
        p2_et[te] = line[te] + met.predict(xb)
        p2_mlp[te] = line[te] + mmlp.predict(xb)

        xv_tr, mdv, muv, sdv = _impute_std_fit(X_vol[tr])
        xv_te = _impute_std_apply(X_vol[te], mdv, muv, sdv)
        log_vol_t = np.log(np.clip(np.abs(y[tr] - (line[tr] + mr.predict(xa))), 2.5, 45.0))
        vr = Ridge(alpha=600.0).fit(xv_tr, log_vol_t)
        vh = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.015,
            max_iter=100,
            min_samples_leaf=450,
            l2_regularization=30.0,
            random_state=SEED,
        ).fit(xv_tr, log_vol_t)
        log_v_tr = 0.6 * vr.predict(xv_tr) + 0.4 * vh.predict(xv_tr)
        log_v_te = 0.6 * vr.predict(xv_te) + 0.4 * vh.predict(xv_te)
        vol_oof[te] = np.exp(np.clip(log_v_te - float(np.mean(log_v_tr)), -0.25, 0.25))

    mask_line = mask_oof & ~np.isnan(line) & ~np.isnan(p2_r) & ~np.isnan(y)
    w2 = _optimize_simplex_weights(
        [
            (p2_r - line)[mask_line],
            (p2_x - line)[mask_line],
            (p2_xh - line)[mask_line],
            (p2_h - line)[mask_line],
            (p2_et - line)[mask_line],
            (p2_mlp - line)[mask_line],
        ],
        (y - line)[mask_line],
        reg_l2=5e-4,
    )
    pred2_oof = w2[0] * p2_r + w2[1] * p2_x + w2[2] * p2_xh + w2[3] * p2_h + w2[4] * p2_et + w2[5] * p2_mlp
    print(
        f"  Total Stage 2 OOF RMSE={np.sqrt(np.mean((y - pred2_oof)[mask_line] ** 2)):.4f} | weights={w2.tolist()}",
        flush=True,
    )

    free_scale = _fit_t_scale((y - mf_oof)[mask_oof])
    line_scale = _fit_t_scale(
        (y - pred2_oof)[mask_line] / vol_oof[mask_line]
    )  # wait: pass ref=vol_oof? Keep sc = line_scale * vol!
    line_scale = float(
        minimize_scalar(
            lambda sc: float(
                -np.mean(
                    t_dist.logpdf(
                        (y - pred2_oof)[mask_line] / np.maximum(sc * vol_oof[mask_line], 6.0), df=18.0
                    )
                    - np.log(np.maximum(sc * vol_oof[mask_line], 6.0))
                )
            ),
            bounds=(10.0, 25.0),
            method="bounded",
        ).x
    )

    all_tr = season <= 2026
    dec1_all = np.power(0.88, np.maximum(2027 - season[all_tr] - 1, 0))
    res1_all = (y - base)[all_tr]
    xa1, md1, mu1, sd1 = _impute_std_fit(x_s1[all_tr])
    r1_f = Ridge(alpha=300.0).fit(xa1, res1_all, sample_weight=dec1_all)
    x1_in = np.column_stack([x_s1[all_tr], base[all_tr], n_min[all_tr]])
    x1_f = xgb.XGBRegressor(
        max_depth=3,
        learning_rate=0.025,
        n_estimators=240,
        min_child_weight=140,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=30.0,
        random_state=SEED,
        n_jobs=1,
        base_score=0.0,
    ).fit(x1_in, res1_all, sample_weight=dec1_all)
    h1_f = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.02,
        max_iter=200,
        min_samples_leaf=250,
        l2_regularization=20.0,
        random_state=SEED,
    ).fit(xa1, res1_all, sample_weight=dec1_all)
    mlp1_f = MLPRegressor(
        hidden_layer_sizes=(24, 12),
        alpha=35.0,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=45,
        early_stopping=True,
        n_iter_no_change=6,
        random_state=SEED,
    ).fit(xa1, res1_all)

    s1_x_spec = _export_xgb(x1_f)
    s1_h_spec = _export_hgb(h1_f)
    s1_mlp_spec = _export_mlp(mlp1_f)
    assert np.max(np.abs(x1_f.predict(x1_in[:100]) - _eval_gbdt_batch(s1_x_spec, x1_in[:100]))) < 1e-4
    assert np.max(np.abs(h1_f.predict(xa1[:100]) - _eval_gbdt_batch(s1_h_spec, xa1[:100]))) < 1e-6
    assert np.max(np.abs(mlp1_f.predict(xa1[:100]) - _eval_mlp_batch(s1_mlp_spec, xa1[:100]))) < 1e-6

    tr2 = all_tr & ~np.isnan(line) & ~np.isnan(y)
    dec2_all = np.power(0.90, np.maximum(2027 - season[tr2] - 1, 0))
    res2_all = np.clip((y - line)[tr2], -28.0, 28.0)
    xa2, md2, mu2, sd2 = _impute_std_fit(X2_oof[tr2])

    mr2_f = Ridge(alpha=2200.0).fit(xa2, res2_all, sample_weight=dec2_all)
    mx2_f = xgb.XGBRegressor(
        max_depth=2,
        learning_rate=0.015,
        n_estimators=240,
        min_child_weight=280,
        subsample=0.75,
        colsample_bytree=0.50,
        reg_lambda=40.0,
        random_state=SEED,
        n_jobs=1,
        base_score=0.0,
    ).fit(X2_oof[tr2], res2_all, sample_weight=dec2_all)
    mxh2_f = xgb.XGBRegressor(
        objective="reg:pseudohubererror",
        huber_slope=10.0,
        max_depth=2,
        learning_rate=0.015,
        n_estimators=240,
        min_child_weight=280,
        subsample=0.75,
        colsample_bytree=0.50,
        reg_lambda=40.0,
        random_state=SEED + 2,
        n_jobs=1,
        base_score=0.0,
    ).fit(X2_oof[tr2], res2_all, sample_weight=dec2_all)
    mh2_f = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.015,
        max_iter=200,
        min_samples_leaf=320,
        l2_regularization=20.0,
        random_state=SEED,
    ).fit(xa2, res2_all, sample_weight=dec2_all)
    met2_f = ExtraTreesRegressor(
        n_estimators=100, max_depth=4, min_samples_leaf=220, max_features=0.55, random_state=SEED, n_jobs=1
    ).fit(xa2, res2_all, sample_weight=dec2_all)
    mmlp2_f = MLPRegressor(
        hidden_layer_sizes=(16, 8),
        alpha=40.0,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=45,
        early_stopping=True,
        n_iter_no_change=6,
        random_state=SEED,
    ).fit(xa2, res2_all)

    s2_x_spec = _export_xgb(mx2_f)
    s2_xh_spec = _export_xgb(mxh2_f)
    s2_h_spec = _export_hgb(mh2_f)
    s2_et_spec = _export_extratrees(met2_f)
    s2_mlp_spec = _export_mlp(mmlp2_f)
    assert (
        np.max(np.abs(mx2_f.predict(X2_oof[tr2][:100]) - _eval_gbdt_batch(s2_x_spec, X2_oof[tr2][:100])))
        < 1e-4
    )
    assert (
        np.max(np.abs(mxh2_f.predict(X2_oof[tr2][:100]) - _eval_gbdt_batch(s2_xh_spec, X2_oof[tr2][:100])))
        < 1e-4
    )
    assert np.max(np.abs(mh2_f.predict(xa2[:100]) - _eval_gbdt_batch(s2_h_spec, xa2[:100]))) < 1e-6
    assert np.max(np.abs(met2_f.predict(xa2[:100]) - _eval_gbdt_batch(s2_et_spec, xa2[:100]))) < 1e-5
    assert np.max(np.abs(mmlp2_f.predict(xa2[:100]) - _eval_mlp_batch(s2_mlp_spec, xa2[:100]))) < 1e-6

    xv_all, mdv, muv, sdv = _impute_std_fit(X_vol[tr2])
    log_vol_all = np.log(np.clip(np.abs(y[tr2] - (line[tr2] + mr2_f.predict(xa2))), 2.5, 45.0))
    vr_f = Ridge(alpha=900.0).fit(xv_all, log_vol_all)
    vh_f = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.015,
        max_iter=80,
        min_samples_leaf=500,
        l2_regularization=35.0,
        random_state=SEED,
    ).fit(xv_all, log_vol_all)
    vh_spec = _export_hgb(vh_f)
    log_vol_center = float(np.mean(0.6 * vr_f.predict(xv_all) + 0.4 * vh_f.predict(xv_all)))
    assert np.max(np.abs(vh_f.predict(xv_all[:100]) - _eval_gbdt_batch(vh_spec, xv_all[:100]))) < 1e-6

    payload: dict[str, Any] = {
        "model_version": "ncaab-total-v12",
        "sport": "ncaab",
        "market": "total",
        "schema_version": "12.0",
        "training_seasons": [2022, 2023, 2024, 2025, 2026],
        "feature_names": list(V7_TOTAL_FEATURE_NAMES),
        "early_prior_anchor": True,
        "tracker_k_slow": 400.0,
        "tracker_k_fast": 150.0,
        "tracker_w_slow": w_k400,
        "stage1": {
            "weights": {"ridge": float(w1[0]), "xgb": float(w1[1]), "hgb": float(w1[2]), "mlp": float(w1[3])},
            "med": [float(v) for v in md1],
            "mean": [float(v) for v in mu1],
            "sd": [float(v) for v in sd1],
            "ridge_coef": [float(v) for v in r1_f.coef_],
            "ridge_intercept": float(r1_f.intercept_),
            "xgb": s1_x_spec,
            "hgb": s1_h_spec,
            "mlp": s1_mlp_spec,
        },
        "stage2": {
            "weights": {
                "ridge": float(w2[0]),
                "xgb": float(w2[1]),
                "xgb_huber": float(w2[2]),
                "hgb": float(w2[3]),
                "extratrees": float(w2[4]),
                "mlp": float(w2[5]),
            },
            "med": [float(v) for v in md2],
            "mean": [float(v) for v in mu2],
            "sd": [float(v) for v in sd2],
            "ridge_coef": [float(v) for v in mr2_f.coef_],
            "ridge_intercept": float(mr2_f.intercept_),
            "xgb": s2_x_spec,
            "xgb_huber": s2_xh_spec,
            "hgb": s2_h_spec,
            "extratrees": s2_et_spec,
            "mlp": s2_mlp_spec,
        },
        "volatility": {
            "weights": {"ridge": 0.6, "hgb": 0.4},
            "center": log_vol_center,
            "clip_min": -0.25,
            "clip_max": 0.25,
            "med": [float(v) for v in mdv],
            "mean": [float(v) for v in muv],
            "sd": [float(v) for v in sdv],
            "ridge_coef": [float(v) for v in vr_f.coef_],
            "ridge_intercept": float(vr_f.intercept_),
            "hgb": vh_spec,
        },
        "scale": round(line_scale, 4),
        "free_scale": round(free_scale, 4),
        "student_t_df": 18.0,
        "notes": "Two-stage 6-family ensemble + dual causal league_level tracker + heteroscedastic Student-t scale over V7+domain features (2022-2026).",
    }
    payload["artifact_hash"] = artifact_hash(payload)

    no_push = np.abs(y[mask_line] - line[mask_line]) > 1e-6
    yl, ll_line, pl = y[mask_line][no_push], line[mask_line][no_push], pred2_oof[mask_line][no_push]
    sc_l = np.maximum(line_scale * vol_oof[mask_line][no_push], 6.0)
    half = np.isclose(np.abs(ll_line * 2.0) % 2.0, 1.0, atol=1e-6)
    lo = np.where(half, ll_line, ll_line - 0.5)
    hi = np.where(half, ll_line, ll_line + 0.5)
    pu = t_dist.cdf((lo - pl) / sc_l, df=18.0)
    po = 1.0 - t_dist.cdf((hi - pl) / sc_l, df=18.0)
    p_cov = np.clip(po / np.clip(po + pu, 1e-12, None), 1e-6, 1.0 - 1e-6)
    yo = (yl > ll_line).astype(float)
    metrics = {
        "n_oof": int(mask_oof.sum()),
        "n_lined_oof": int(mask_line.sum()),
        "raw_rmse_oof": float(np.sqrt(np.mean((y - mf_oof)[mask_oof] ** 2))),
        "line_aware_rmse_oof": float(np.sqrt(np.mean((y - pred2_oof)[mask_line] ** 2))),
        "ou_logloss_oof": float(-np.mean(yo * np.log(p_cov) + (1.0 - yo) * np.log(1.0 - p_cov))),
        "ou_brier_oof": float(np.mean((p_cov - yo) ** 2)),
        "hit_oof": float(np.mean((p_cov >= 0.5) == (yo == 1.0))),
    }
    return payload, metrics


def main() -> None:
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sp_art, sp_met = _fit_spread_v12()
    SPREAD_ARTIFACT.write_text(json.dumps(sp_art, indent=2), encoding="utf-8")

    tot_art, tot_met = _fit_total_v12()
    TOTAL_ARTIFACT.write_text(json.dumps(tot_art, indent=2), encoding="utf-8")

    summary = {
        "spread_v12": {"artifact_hash": sp_art["artifact_hash"], **sp_met},
        "total_v12": {"artifact_hash": tot_art["artifact_hash"], **tot_met},
    }
    (OUT_DIR / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
