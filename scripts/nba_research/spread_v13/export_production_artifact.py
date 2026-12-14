"""Export hash-verified production artifacts for ``nba-spread-v13``.

Produces two artifacts from strictly Train-only (< 2025-11-03) parameters:
  1. ``config/models/research/nba-spread-v13-engine.json``:
     Frozen ``minutes_model``, ``box_prior`` (``365``, ``c10``, ``90``),
     ``elo_settings``, ``player_settings``, Ridge/Logit/Volatility parameters,
     plus exact JSON-serialized ``hg_full`` (80 depth-2 trees) and ``xg_full``
     (100 depth-2 trees) for zero-dependency pure-Python scoring of ``P_blend``.
  2. ``config/models/nba-spread-v13.json``:
     Production serving contract registered in ``config/production.yaml``
     linking ``nba-spread-v13-engine`` via ``underlying_artifact_hash``.

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/spread_v13/export_production_artifact.py
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from model_prediction.production_registry import compute_artifact_hash

RESEARCH_V13_PATH = REPO / "config" / "models" / "research" / "nba-spread-v13.json"
ML_V13_ENGINE_PATH = REPO / "config" / "models" / "research" / "nba-ml-v13-engine.json"
SPREAD_CACHE_PATH = REPO / "outputs" / "nba" / "spread_v13" / "dataset_cache.pkl"
S27_PREDS_PATH = REPO / "outputs" / "nba" / "spread_v13" / "s27_model_preds.json"
ENGINE_OUT_PATH = REPO / "config" / "models" / "research" / "nba-spread-v13-engine.json"
PRODUCTION_OUT_PATH = REPO / "config" / "models" / "nba-spread-v13.json"

VAL_START = "2025-11-03"
NORM = NormalDist()


def _write_hash_verified(path: Path, payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "artifact_hash"}
    digest = compute_artifact_hash(clean)
    clean["artifact_hash"] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return digest


def _serialize_hg_trees(hg: HistGradientBoostingRegressor) -> dict[str, Any]:
    base = float(np.asarray(hg._baseline_prediction).ravel()[0])
    trees = []
    for stage in hg._predictors:
        nodes = stage[0].nodes
        trees.append(
            [
                [
                    int(n["is_leaf"]),
                    int(n["feature_idx"]),
                    float(n["num_threshold"]),
                    int(n["left"]),
                    int(n["right"]),
                    float(n["value"]),
                ]
                for n in nodes
            ]
        )
    return {"baseline": base, "strict_lt": False, "trees": trees}


def _serialize_xgb_trees(xg: XGBRegressor) -> dict[str, Any]:
    cfg = json.loads(xg.get_booster().save_config())
    raw_bs = cfg["learner"]["learner_model_param"]["base_score"]
    base = float(json.loads(raw_bs)[0] if isinstance(raw_bs, str) and raw_bs.startswith("[") else raw_bs)

    def _walk(node: dict[str, Any], by_id: dict[int, list[Any]]) -> None:
        nid = int(node["nodeid"])
        if "leaf" in node:
            by_id[nid] = [1, 0, 0.0, 0, 0, float(node["leaf"])]
            return
        feat = int(str(node["split"])[1:])
        by_id[nid] = [
            0,
            feat,
            float(node["split_condition"]),
            int(node["yes"]),
            int(node["no"]),
            0.0,
        ]
        for ch in node["children"]:
            _walk(ch, by_id)

    trees = []
    for dump_str in xg.get_booster().get_dump(dump_format="json"):
        root = json.loads(dump_str)
        by_id: dict[int, list[Any]] = {}
        _walk(root, by_id)
        max_id = max(by_id)
        trees.append([by_id.get(i, [1, 0, 0.0, 0, 0, 0.0]) for i in range(max_id + 1)])
    return {"baseline": base, "strict_lt": True, "trees": trees}


def _eval_tree_block(block: dict[str, Any], row: np.ndarray) -> float:
    total = float(block["baseline"])
    strict_lt = bool(block["strict_lt"])
    for nodes in block["trees"]:
        idx = 0
        while not nodes[idx][0]:
            f = nodes[idx][1]
            thresh = nodes[idx][2]
            if strict_lt:
                go_left = np.float32(row[f]) < np.float32(thresh)
            else:
                go_left = float(row[f]) <= float(thresh)
            idx = nodes[idx][3] if go_left else nodes[idx][4]
        total += float(nodes[idx][5])
    return total


def export_artifacts() -> tuple[str, str]:
    research = json.loads(RESEARCH_V13_PATH.read_text(encoding="utf-8"))
    if research.get("artifact_hash") != compute_artifact_hash(research):
        raise ValueError(f"artifact_hash mismatch in {RESEARCH_V13_PATH}")

    ml_eng = json.loads(ML_V13_ENGINE_PATH.read_text(encoding="utf-8"))
    if ml_eng.get("artifact_hash") != compute_artifact_hash(ml_eng):
        raise ValueError(f"artifact_hash mismatch in {ML_V13_ENGINE_PATH}")

    cache = pickle.loads(SPREAD_CACHE_PATH.read_bytes())
    all_rows: list[dict[str, Any]] = cache["rows"]
    tr_rows = [r for r in all_rows if r["date"] < VAL_START]
    s27_pm = [r for r in all_rows if r["date"] >= "2026-10-20" and r.get("spread_mkt") is not None]

    feats6 = list(research["pure_margin_6"]["features"])
    featsF = list(research["pure_margin_full"]["features"])
    y_tr = np.array([float(r["margin"]) for r in tr_rows], float)
    X6_tr = np.array([[float(r["pure"][k]) for k in feats6] for r in tr_rows], float)
    XF_tr = np.array([[float(r["pure"][k]) for k in featsF] for r in tr_rows], float)

    sc6 = StandardScaler().fit(X6_tr)
    r6 = RidgeCV(alphas=(10.0, 50.0, 200.0, 800.0, 3000.0, 8000.0)).fit(sc6.transform(X6_tr), y_tr)
    b_tr = r6.predict(sc6.transform(X6_tr))

    hg_full = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=80,
        min_samples_leaf=140,
        l2_regularization=80.0,
        random_state=20261212,
    ).fit(XF_tr, y_tr - b_tr)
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
    ).fit(XF_tr, y_tr - b_tr)

    hg_block = _serialize_hg_trees(hg_full)
    xg_block = _serialize_xgb_trees(xg_full)

    # Verify JSON tree parity against S27 predictions bit-for-bit
    s27_preds = json.loads(S27_PREDS_PATH.read_text(encoding="utf-8"))
    p6_cfg = research["pure_margin_6"]
    pf_cfg = research["pure_margin_full"]
    sig_cfg = research["volatility_model"]
    ats_cfg = research["ats_models"]
    ew = research["ensemble_weights"]
    ortho_names = ats_cfg["features"][11:]

    max_pblend_diff = 0.0
    max_pv13_diff = 0.0
    for r in s27_pm:
        eid = str(r["event_id"])
        pure = r["pure"]
        x6 = np.array([float(pure[k]) for k in p6_cfg["features"]], float)
        m6 = float(
            ((x6 - np.array(p6_cfg["scaler_mean"])) / np.array(p6_cfg["scaler_scale"]))
            @ np.array(p6_cfg["coef"])
            + float(p6_cfg["intercept"])
        )
        xF = np.array([float(pure[k]) for k in pf_cfg["features"]], float)
        mF = float(
            ((xF - np.array(pf_cfg["scaler_mean"])) / np.array(pf_cfg["scaler_scale"]))
            @ np.array(pf_cfg["coef"])
            + float(pf_cfg["intercept"])
        )
        p_hg = m6 + _eval_tree_block(hg_block, xF)
        p_xg = m6 + _eval_tree_block(xg_block, xF)
        p_blend = 0.40 * m6 + 0.30 * mF + 0.30 * (0.5 * p_hg + 0.5 * p_xg)

        max_pblend_diff = max(max_pblend_diff, abs(p_blend - float(s27_preds[eid]["p_blend_margin"])))
        thresh = float(r["spread_mkt"]["threshold_home_margin"])
        xsig = np.array(
            [
                abs(m6),
                max(0.0, abs(m6) - 8.0),
                float(pure["pace_mean_f"]),
                float(pure["u_sum"]),
                float(pure["b2b_h"]) + float(pure["b2b_a"]),
                float(pure["repl_sum"]),
            ],
            float,
        )
        sig = float(
            np.clip(
                float(sig_cfg["scale"])
                * np.exp(
                    ((xsig - np.array(sig_cfg["scaler_mean"])) / np.array(sig_cfg["scaler_scale"]))
                    @ np.array(sig_cfg["coef"])
                    + float(sig_cfg["intercept"])
                ),
                float(sig_cfg["min_sigma"]),
                float(sig_cfg["max_sigma"]),
            )
        )
        xats = np.array(
            [
                m6 - thresh,
                mF - thresh,
                p_blend - thresh,
                float(pure["m_v10"]) - thresh,
                float(pure["m_c9"]) - thresh,
                float(pure["m_c10"]) - thresh,
                float(pure["m_90"]) - thresh,
                float(pure["m_exavail"]) - thresh,
                float(pure["warm_elo_mid_logit"]) * 6.5 - thresh,
                abs(thresh),
                1.0 if r.get("is_playoff") else 0.0,
                *[float(pure[k]) for k in ortho_names],
            ],
            float,
        )
        xz = (xats - np.array(ats_cfg["scaler_mean"])) / np.array(ats_cfg["scaler_scale"])
        res_pred = float(
            xz @ np.array(ats_cfg["res_ridge"]["coef"]) + float(ats_cfg["res_ridge"]["intercept"])
        )
        p_cls = float(
            1.0
            / (
                1.0
                + np.exp(
                    -max(
                        -50.0,
                        min(
                            50.0,
                            float(
                                xz @ np.array(ats_cfg["l2_c02"]["coef"])
                                + float(ats_cfg["l2_c02"]["intercept"])
                            ),
                        ),
                    )
                )
            )
        )
        p_v13 = (
            float(ew["p_ridge_6_dyn"]) * NORM.cdf((m6 - thresh) / sig)
            + float(ew["ats_res_ridge"]) * NORM.cdf(res_pred / sig)
            + float(ew["ats_l2_c02"]) * p_cls
        )
        max_pv13_diff = max(max_pv13_diff, abs(p_v13 - float(s27_preds[eid]["nba-spread-v13"])))

    if max(max_pblend_diff, max_pv13_diff) > 1e-6:
        raise ValueError(
            f"JSON tree parity check failed: max_pblend_diff={max_pblend_diff:.2e}, max_pv13_diff={max_pv13_diff:.2e}"
        )

    engine_payload: dict[str, Any] = {
        "schema_version": "1",
        "sport": "nba",
        "market_type": "spread",
        "model_version": "nba-spread-v13-engine",
        "status": "frozen_research_engine",
        "training": dict(research["training"]),
        "elo_settings": dict(research["elo_settings"]),
        "player_settings": dict(research["player_settings"]),
        "minutes_model": dict(ml_eng["minutes_model"]),
        "box_prior": dict(ml_eng["box_prior"]),
        "ensemble_weights": dict(research["ensemble_weights"]),
        "pure_margin_6": dict(research["pure_margin_6"]),
        "pure_margin_full": dict(research["pure_margin_full"]),
        "pure_margin_trees": {"hg_full": hg_block, "xg_full": xg_block},
        "volatility_model": dict(research["volatility_model"]),
        "ats_models": dict(research["ats_models"]),
    }
    engine_hash = _write_hash_verified(ENGINE_OUT_PATH, engine_payload)

    prod_payload: dict[str, Any] = {
        "schema_version": "1",
        "sport": "nba",
        "market_type": "spread",
        "model_version": "nba-spread-v13",
        "status": "production_operator_override",
        "engine": "model_prediction.models.nba_spread_v13",
        "training": dict(research["training"]),
        "elo_settings": dict(research["elo_settings"]),
        "player_settings": dict(research["player_settings"]),
        "ensemble_weights": dict(research["ensemble_weights"]),
        "pure_margin_6": dict(research["pure_margin_6"]),
        "pure_margin_full": dict(research["pure_margin_full"]),
        "volatility_model": dict(research["volatility_model"]),
        "ats_models": dict(research["ats_models"]),
        "evaluation_summary": dict(research["evaluation_summary"]),
        "underlying_model": {"spread": "nba-spread-v13-engine"},
        "underlying_artifact_hash": {"spread": engine_hash},
        "operator_override": {
            "basis": "operator_override",
            "decided_on": "2026-12-13",
            "evidence": (
                "Pure-basketball spread ensemble (0.20*P_ridge_6_dyn + 0.55*ATS_Res_Ridge + 0.25*ATS_L2_C02, "
                "zero market inputs in margin layer): Val n=762 ATS 51.32% (market-aligned Brier 0.2498); "
                "Holdout26 n=424 ATS 54.48% (Brier 0.2454); S27 n=308 PM execution 174-134 (56.49% ATS, "
                "+24.08U / +7.82% ROI MajAll; 236 Raw>=0% 136-100 57.63% +26.30U / +11.14% ROI) vs "
                "nba-anchor-v12-spread 157-151 (50.97%, -12.78U / -4.15% ROI)."
            ),
            "note": (
                "Explicit operator directive 2026-12-13 (Option 1): promotes nba-spread-v13 as NBA spread "
                "champion (demoting nba-anchor-v12-spread to rollback), disables live spread auto-buying, "
                "and enables nba-spread-v13 in paper auto-buyer only ([0%, 25%), buy_window_minutes=9)."
            ),
        },
        "serving": (
            "NBA spread champion by operator override 2026-12-13 (promotion_basis operator_override, "
            "evidence historical_only); served by cli/forecast.py -> models/nba_spread_v13.py. "
            "Derived from config/models/research/nba-spread-v13.json."
        ),
    }
    prod_hash = _write_hash_verified(PRODUCTION_OUT_PATH, prod_payload)
    print(f"Parity verified: max_pblend_diff={max_pblend_diff:.2e}, max_pv13_diff={max_pv13_diff:.2e}")
    return engine_hash, prod_hash


def main() -> None:
    eh, ph = export_artifacts()
    print(f"Exported {ENGINE_OUT_PATH} (hash={eh})")
    print(f"Exported {PRODUCTION_OUT_PATH} (hash={ph})")


if __name__ == "__main__":
    main()
