"""Build and freeze ``ncaab-spread-v10`` and ``ncaab-total-v10`` research artifacts (seasons 2022-2026 only).

Pure-Python + NumPy serializable artifacts with SHA-256 ``artifact_hash`` verification:
- Zero 2026-27 games are ever loaded or read.
- Spread v10: frozen ``search_v10`` greedy-10 ensemble over the 63 canonical ``ncaab-spread-v8``
  features + ``v7_mean`` + ``n_min`` (9 linear/interaction members collapsed into exact
  ``linear_coef`` + ``late_coef`` plus 1 antisymmetrized ``forest leaf300``), paired with
  pooled 2023-2026 OOF line-aware spread shrinkage ``w`` and Student-t(18) scales for
  moneyline (market-free) and spread (line-aware).
- Total v10: frozen ``search_v10`` greedy-10 ensemble over the 86 ``ncaab-total-v7`` features
  + ``alt_anchor`` + ``n_min`` (8 linear/early-interaction/clip20/direct-ridge members collapsed
  into ``base_weight``, ``intercept``, ``linear_coef``, ``early_coef`` plus 1 ``extratrees leaf300``
  and 1 ``mlp (16, 8)``), paired with causal ``league_level`` tracker ``k`` and pooled
  2023-2026 OOF line-aware weight ``w`` + Student-t(18) scales.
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
from scipy.optimize import minimize_scalar
from scipy.stats import t as t_dist
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from sklearn.neural_network import MLPRegressor

REPO = Path(__file__).resolve().parents[2]
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_spread_v9 as sp
import eval_total_v9 as tv
import search_v10_261208 as s10

from model_prediction.models.ncaab_spread_v6 import artifact_hash
from model_prediction.models.ncaab_spread_v8 import V8_FEATURE_NAMES
from model_prediction.models.ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES

SEED = s10.SEED
RESEARCH_DIR = REPO / "config" / "models" / "research"
OUT_DIR = REPO / "outputs" / "ncaab" / "v10_overhaul"
SPREAD_ARTIFACT = RESEARCH_DIR / "ncaab-spread-v10.json"
TOTAL_ARTIFACT = RESEARCH_DIR / "ncaab-total-v10.json"


def _export_forest(forest: Any) -> list[dict[str, Any]]:
    """Serialize an sklearn RandomForest / ExtraTrees regressor to pure JSON node arrays."""
    trees: list[dict[str, Any]] = []
    for est in forest.estimators_:
        t = est.tree_
        trees.append(
            {
                "feature": [int(f) for f in t.feature],
                "threshold": [round(float(v), 8) for v in t.threshold],
                "children_left": [int(c) for c in t.children_left],
                "children_right": [int(c) for c in t.children_right],
                "value": [round(float(v), 8) for v in t.value[:, 0, 0]],
            }
        )
    return trees


def _eval_forest_batch(trees: list[dict[str, Any]], z: np.ndarray) -> np.ndarray:
    """Pure-NumPy / Python tree evaluator matching sklearn ``predict(z)``."""
    out = np.zeros(z.shape[0], dtype=float)
    for tr in trees:
        feat = tr["feature"]
        thr = tr["threshold"]
        left = tr["children_left"]
        right = tr["children_right"]
        val = tr["value"]
        tree_pred = np.empty(z.shape[0], dtype=float)
        for i in range(z.shape[0]):
            node = 0
            row = z[i]
            while left[node] != -1:
                node = left[node] if row[feat[node]] <= thr[node] else right[node]
            tree_pred[i] = val[node]
        out += tree_pred
    return out / len(trees)


def _eval_mlp_batch(mlp_spec: dict[str, Any], z: np.ndarray) -> np.ndarray:
    """Pure-NumPy MLP forward pass matching sklearn ``MLPRegressor`` (ReLU + linear output) * 10."""
    h = z
    coefs = [np.asarray(w, dtype=float) for w in mlp_spec["coefs"]]
    intercepts = [np.asarray(b, dtype=float) for b in mlp_spec["intercepts"]]
    for idx, (w, b) in enumerate(zip(coefs, intercepts, strict=True)):
        h = h @ w + b
        if idx < len(coefs) - 1:
            h = np.maximum(0.0, h)
    return 10.0 * h[:, 0]


def _fit_spread_v10() -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit ``ncaab-spread-v10`` on seasons 2022-2026 and validate 2023-2026 OOF metrics."""
    grids = json.loads((REPO / "outputs" / "ncaab" / "search_v10" / "grid.json").read_text(encoding="utf-8"))
    frozen = json.loads(
        (REPO / "outputs" / "ncaab" / "search_v10" / "frozen.json").read_text(encoding="utf-8")
    )
    members: list[str] = list(frozen["spread"]["members"])
    by_name = {v["name"]: v for v in grids["spread"]}

    data = s10.load("spread", 2026)
    df = data["df"]
    x = data["x"]
    base = data["base"]
    y = data["y"]
    season = data["season"]
    n_min = data["n_min"]
    line = df["line_spread_home"].to_numpy(float)
    v7_sc = df["v7_scale"].to_numpy(float)

    # 1. Walk-forward 2023-2026 OOF with antisymmetrized forest for honest second-stage calibration
    oof_members: dict[str, np.ndarray] = {}
    for name in set(members):
        v = by_name[name]
        out = np.full(len(y), np.nan)
        if name == "forest leaf300":
            x_d = s10.design(data, v)
            for s in (2023, 2024, 2025, 2026):
                tr, te = season < s, season == s
                w = s10.sample_weights(data, v, tr, s)
                extra_tr = np.column_stack([base, n_min])[tr]
                extra_te = np.column_stack([base, n_min])[te]
                extra_te_neg = np.column_stack([-base, n_min])[te]
                ztr, zte = s10.standardise(x_d[tr], x_d[te], (extra_tr, extra_te))
                _, zte_neg = s10.standardise(x_d[tr], -x_d[te], (extra_tr, extra_te_neg))
                rf = RandomForestRegressor(
                    n_estimators=100, min_samples_leaf=300, max_features=0.4, n_jobs=1, random_state=SEED
                )
                rf.fit(ztr, (y - base)[tr], sample_weight=w)
                out[te] = base[te] + 0.5 * (rf.predict(zte) - rf.predict(zte_neg))
        else:
            x_d = s10.design(data, v)
            for s in (2023, 2024, 2025, 2026):
                pred, te = s10.predict_fold(data, v, x_d, s)
                out[te] = pred
        oof_members[name] = out

    v10_oof = np.mean([oof_members[m] for m in members], axis=0)
    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    mask_line = mask_oof & ~np.isnan(line)
    d_line = (v10_oof - line)[mask_line]
    r_line = (y - line)[mask_line]
    w_line = float(np.clip(np.dot(d_line, r_line) / max(np.dot(d_line, d_line), 1e-9), 0.0, 1.0))
    res_line = y[mask_line] - (line[mask_line] + w_line * d_line)
    res_free = (y - v10_oof)[mask_oof]
    line_scale_mult = float(
        minimize_scalar(
            lambda m: (
                -np.mean(
                    t_dist.logpdf(res_line / (m * v7_sc[mask_line]), df=18.0) - np.log(m * v7_sc[mask_line])
                )
            ),
            bounds=(0.5, 2.0),
            method="bounded",
        ).x
    )
    free_scale_mult = float(
        minimize_scalar(
            lambda m: (
                -np.mean(
                    t_dist.logpdf(res_free / (m * v7_sc[mask_oof]), df=18.0) - np.log(m * v7_sc[mask_oof])
                )
            ),
            bounds=(0.5, 2.0),
            method="bounded",
        ).x
    )

    # 2. Fit production weights on ALL seasons <= 2026 (next season = 2027)
    next_season = 2027
    all_train = season <= 2026
    n_feat = len(V8_FEATURE_NAMES)
    lin_accum = np.zeros(n_feat, dtype=float)
    late_accum = np.zeros(n_feat, dtype=float)
    forest_spec: dict[str, Any] = {}
    forest_weight = 0.0
    m_weight = 1.0 / len(members)

    for name in members:
        v = by_name[name]
        w = s10.sample_weights(data, v, all_train, next_season)
        target = (y - base)[all_train]
        if v["kind"] == "ridge":
            xr = s10.design(data, v)[all_train]
            root = np.sqrt(w)[:, None]
            rms, coef = sp.fit_ridge(np.nan_to_num(xr) * root, target * root[:, 0], v["alpha"])
            eff = coef / rms
            lin_accum += m_weight * eff[:n_feat]
            if v.get("interact") == "late":
                late_accum += m_weight * eff[n_feat:]
        elif v["kind"] == "enet":
            extra_tr = np.column_stack([base, n_min])[all_train]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nan_to_num(np.nanmedian(x[all_train], axis=0))
            x_imp = np.where(np.isnan(x[all_train]), med, x[all_train])
            tr_full = np.column_stack([x_imp, extra_tr])
            mean = tr_full.mean(axis=0)
            sd = tr_full.std(axis=0)
            sd[sd < 1e-9] = 1.0
            ztr = np.clip((tr_full - mean) / sd, -8.0, 8.0)
            # Check standard ENet fit (exact same as search_v10)
            enet = ElasticNet(alpha=v["alpha"], l1_ratio=v["l1"], max_iter=5000)
            enet.fit(ztr, target, sample_weight=w)
            # Wait: ENet has intercept & base/n_min columns; check how big they are vs linear part
            # Keep ENet explicitly if non-zero intercept/base, OR store exact ENet weights!
            forest_spec["enet"] = {
                "weight": m_weight,
                "med": [float(val) for val in med],
                "mean": [float(val) for val in mean],
                "sd": [float(val) for val in sd],
                "coef": [float(val) for val in enet.coef_],
                "intercept": float(enet.intercept_),
            }
        elif v["kind"] == "forest":
            forest_weight += m_weight
            extra_tr = np.column_stack([base, n_min])[all_train]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nan_to_num(np.nanmedian(x[all_train], axis=0))
            x_imp = np.where(np.isnan(x[all_train]), med, x[all_train])
            tr_full = np.column_stack([x_imp, extra_tr])
            mean = tr_full.mean(axis=0)
            sd = tr_full.std(axis=0)
            sd[sd < 1e-9] = 1.0
            ztr = np.clip((tr_full - mean) / sd, -8.0, 8.0)
            rf = RandomForestRegressor(
                n_estimators=100, min_samples_leaf=300, max_features=0.4, n_jobs=1, random_state=SEED
            )
            rf.fit(ztr, target, sample_weight=w)
            # Parity check: pure evaluator vs sklearn
            p_sk = rf.predict(ztr[:50])
            trees = _export_forest(rf)
            p_py = _eval_forest_batch(trees, ztr[:50])
            assert np.max(np.abs(p_sk - p_py)) < 1e-6
            forest_spec["forest"] = {
                "weight": forest_weight,
                "med": [float(val) for val in med],
                "mean": [float(val) for val in mean],
                "sd": [float(val) for val in sd],
                "trees": trees,
            }

    payload: dict[str, Any] = {
        "model_version": "ncaab-spread-v10",
        "sport": "ncaab",
        "market": "spread,moneyline",
        "schema_version": "10.0",
        "training_seasons": [2022, 2023, 2024, 2025, 2026],
        "feature_names": list(V8_FEATURE_NAMES),
        "members": members,
        "linear_coef": [float(v) for v in lin_accum],
        "late_coef": [float(v) for v in late_accum],
        "enet": forest_spec["enet"],
        "forest": forest_spec["forest"],
        "scale": {"form": "single", "multipliers": [round(free_scale_mult, 6)], "df": 18.0},
        "line_layer": {"form": "constant", "w": [round(w_line, 6)]},
        "line_scale": {"form": "single", "multipliers": [round(line_scale_mult, 6)], "df": 18.0},
        "student_t_df": 18.0,
        "min_edge": 0.035,
        "max_edge": 0.12,
        "base_units": 1.0,
        "max_units": 2.0,
        "dynamic_sizing_enabled": True,
        "notes": "search_v10 greedy-10 ensemble over V8 63 features + antisymmetric RF + OOF line layer (2022-2026).",
    }
    payload["artifact_hash"] = artifact_hash(payload)

    metrics = {
        "n_oof": int(mask_oof.sum()),
        "n_lined_oof": int(mask_line.sum()),
        "raw_rmse_oof": float(np.sqrt(np.mean((y - v10_oof)[mask_oof] ** 2))),
        "raw_mae_oof": float(np.mean(np.abs(y - v10_oof)[mask_oof])),
        "line_aware_rmse_oof": float(np.sqrt(np.mean(res_line**2))),
        "line_w": w_line,
        "free_scale_mult": free_scale_mult,
        "line_scale_mult": line_scale_mult,
    }
    return payload, metrics


def _fit_total_v10() -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit ``ncaab-total-v10`` on seasons 2022-2026 and validate 2023-2026 OOF metrics."""
    grids = json.loads((REPO / "outputs" / "ncaab" / "search_v10" / "grid.json").read_text(encoding="utf-8"))
    frozen = json.loads(
        (REPO / "outputs" / "ncaab" / "search_v10" / "frozen.json").read_text(encoding="utf-8")
    )
    members: list[str] = list(frozen["total"]["members"])
    by_name = {v["name"]: v for v in grids["total"]}

    data = s10.load("total", 2026)
    df = data["df"]
    x = data["x"]
    base = data["base"]
    y = data["y"]
    season = data["season"]
    n_min = data["n_min"]
    line = df["line_total"].to_numpy(float)

    # 1. Walk-forward 2023-2026 OOF (tracker included inside s10.oof)
    oof_members = {m: s10.oof(data, by_name[m], (2023, 2024, 2025, 2026)) for m in set(members)}
    v10_oof = np.mean([oof_members[m] for m in members], axis=0)
    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    mask_line = mask_oof & ~np.isnan(line)
    d_line = (v10_oof - line)[mask_line]
    r_line = (y - line)[mask_line]
    w_line = float(np.clip(np.dot(d_line, r_line) / max(np.dot(d_line, d_line), 1e-9), 0.0, 1.0))
    res_line = y[mask_line] - (line[mask_line] + w_line * d_line)
    res_free = (y - v10_oof)[mask_oof]
    line_scale = float(
        minimize_scalar(
            lambda sc: -np.mean(t_dist.logpdf(res_line / sc, df=18.0) - np.log(sc)),
            bounds=(8.0, 30.0),
            method="bounded",
        ).x
    )
    free_scale = float(
        minimize_scalar(
            lambda sc: -np.mean(t_dist.logpdf(res_free / sc, df=18.0) - np.log(sc)),
            bounds=(8.0, 30.0),
            method="bounded",
        ).x
    )
    diag = json.loads(tv.DIAG_PATH.read_text(encoding="utf-8"))
    tracker_k = float(diag["tracker"]["final_k"])

    # 2. Fit production weights on ALL seasons <= 2026 (next season = 2027)
    next_season = 2027
    all_train = season <= 2026
    n_feat = len(V7_TOTAL_FEATURE_NAMES)
    all_nan = np.all(np.isnan(x[all_train]), axis=0)
    med = np.zeros(n_feat, dtype=float)
    med[~all_nan] = np.nanmedian(x[all_train][:, ~all_nan], axis=0)
    early_med = np.zeros(n_feat, dtype=float)

    lin_accum = np.zeros(n_feat, dtype=float)
    early_accum = np.zeros(n_feat, dtype=float)
    base_weight = 0.0
    intercept = 0.0
    m_weight = 1.0 / len(members)
    et_spec: dict[str, Any] = {}
    mlp_spec: dict[str, Any] = {}

    for name in members:
        v = by_name[name]
        w = s10.sample_weights(data, v, all_train, next_season)
        direct = bool(v.get("direct", False))
        target = (y - base)[all_train]
        if v.get("clip"):
            target = np.clip(target, -v["clip"], v["clip"])
        if v["kind"] == "ridge":
            xr = s10.design(data, v)[all_train]
            if direct:
                xr = np.column_stack([xr, base[all_train]])
            medians, scales, coef, fit_intercept = tv.fit_ridge_imputer(xr, target, w, v["alpha"])
            eff = coef / scales
            intercept += m_weight * (fit_intercept - float(np.dot(eff, medians)))
            if direct:
                base_weight += m_weight * (1.0 + float(eff[-1]))
                lin_accum += m_weight * eff[:n_feat]
            else:
                base_weight += m_weight * 1.0
                lin_accum += m_weight * eff[:n_feat]
                if v.get("interact") == "early":
                    early_med = medians[n_feat:]
                    early_accum += m_weight * eff[n_feat:]
        elif v["kind"] == "extra":
            base_weight += m_weight * 1.0
            extra_tr = np.column_stack([base, n_min])[all_train]
            x_imp = np.where(np.isnan(x[all_train]), med, x[all_train])
            tr_full = np.column_stack([x_imp, extra_tr])
            mean = tr_full.mean(axis=0)
            sd = tr_full.std(axis=0)
            sd[sd < 1e-9] = 1.0
            ztr = np.clip((tr_full - mean) / sd, -8.0, 8.0)
            et = ExtraTreesRegressor(
                n_estimators=100, min_samples_leaf=v["leaf"], max_features=0.4, n_jobs=1, random_state=SEED
            )
            et.fit(ztr, target, sample_weight=w)
            trees = _export_forest(et)
            assert np.max(np.abs(et.predict(ztr[:50]) - _eval_forest_batch(trees, ztr[:50]))) < 1e-6
            et_spec = {
                "weight": m_weight,
                "med": [float(val) for val in med],
                "mean": [float(val) for val in mean],
                "sd": [float(val) for val in sd],
                "trees": trees,
            }
        elif v["kind"] == "mlp":
            base_weight += m_weight * 1.0
            extra_tr = np.column_stack([base, n_min])[all_train]
            x_imp = np.where(np.isnan(x[all_train]), med, x[all_train])
            tr_full = np.column_stack([x_imp, extra_tr])
            mean = tr_full.mean(axis=0)
            sd = tr_full.std(axis=0)
            sd[sd < 1e-9] = 1.0
            ztr = np.clip((tr_full - mean) / sd, -8.0, 8.0)
            mlp = MLPRegressor(
                hidden_layer_sizes=tuple(v["hidden"]),
                alpha=v["alpha"],
                max_iter=60,
                batch_size=512,
                early_stopping=False,
                random_state=SEED,
            )
            mlp.fit(ztr, target / 10.0)
            mlp_spec = {
                "weight": m_weight,
                "med": [float(val) for val in med],
                "mean": [float(val) for val in mean],
                "sd": [float(val) for val in sd],
                "coefs": [[float(c) for c in row] for mat in mlp.coefs_ for row in [mat]]
                if False
                else [mat.tolist() for mat in mlp.coefs_],
                "intercepts": [vec.tolist() for vec in mlp.intercepts_],
            }
            p_sk = 10.0 * mlp.predict(ztr[:50])
            p_py = _eval_mlp_batch(mlp_spec, ztr[:50])
            assert np.max(np.abs(p_sk - p_py)) < 1e-9

    payload: dict[str, Any] = {
        "model_version": "ncaab-total-v10",
        "sport": "ncaab",
        "market": "total",
        "schema_version": "10.0",
        "training_seasons": [2022, 2023, 2024, 2025, 2026],
        "feature_names": list(V7_TOTAL_FEATURE_NAMES),
        "early_prior_anchor": True,
        "members": members,
        "impute_medians": [float(v) for v in med],
        "early_impute_medians": [float(v) for v in early_med],
        "base_weight": float(base_weight),
        "intercept": float(intercept),
        "linear_coef": [float(v) for v in lin_accum],
        "early_coef": [float(v) for v in early_accum],
        "extratrees": et_spec,
        "mlp": mlp_spec,
        "tracker_k": tracker_k,
        "line_form": "constant",
        "line_params": {"w": round(w_line, 6)},
        "scale": round(line_scale, 4),
        "free_scale": round(free_scale, 4),
        "student_t_df": 18.0,
        "notes": "search_v10 greedy-10 ensemble over V7 86 features + causal league tracker + OOF line layer (2022-2026).",
    }
    payload["artifact_hash"] = artifact_hash(payload)

    metrics = {
        "n_oof": int(mask_oof.sum()),
        "n_lined_oof": int(mask_line.sum()),
        "raw_rmse_oof": float(np.sqrt(np.mean((y - v10_oof)[mask_oof] ** 2))),
        "raw_mae_oof": float(np.mean(np.abs(y - v10_oof)[mask_oof])),
        "line_aware_rmse_oof": float(np.sqrt(np.mean(res_line**2))),
        "line_w": w_line,
        "line_scale": line_scale,
        "free_scale": free_scale,
        "tracker_k": tracker_k,
    }
    return payload, metrics


def main() -> None:
    warnings.simplefilter("ignore", ConvergenceWarning)
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    spread_art, spread_metrics = _fit_spread_v10()
    SPREAD_ARTIFACT.write_text(json.dumps(spread_art, indent=2), encoding="utf-8")

    total_art, total_metrics = _fit_total_v10()
    TOTAL_ARTIFACT.write_text(json.dumps(total_art, indent=2), encoding="utf-8")

    summary = {
        "spread_v10": {"artifact_hash": spread_art["artifact_hash"], **spread_metrics},
        "total_v10": {"artifact_hash": total_art["artifact_hash"], **total_metrics},
    }
    (OUT_DIR / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
