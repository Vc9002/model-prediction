"""Build and verify ``ncaab-spread-v13``, ``ncaab-moneyline-v13``, and ``ncaab-total-v13`` artifacts (<=2026 strictly).

Zero 2026-27 data is touched during training, stacking, NLL calibration, or scale fitting.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from scipy.stats import t as t_dist
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge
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

import build_v12_artifacts as b12
import eval_total_v9 as tv
import search_v10_261208 as s10

from model_prediction.features.ncaab_v13_features import (
    V13_ML_MU_EXTRA_NAMES,
    V13_SPREAD_EXTRA_NAMES,
    V13_SPREAD_TOP_NAMES,
    V13_TOTAL_EXTRA_NAMES,
    V13_TOTAL_TOP_NAMES,
    V13_VOL_EXTRA_NAMES,
)
from model_prediction.models.ncaab_moneyline_v13 import NCAAB_MONEYLINE_V13_VERSION, NCAABMoneylineModelV13
from model_prediction.models.ncaab_spread_v6 import artifact_hash
from model_prediction.models.ncaab_spread_v8 import V8_FEATURE_NAMES
from model_prediction.models.ncaab_spread_v13 import NCAAB_SPREAD_V13_VERSION, NCAABSpreadModelV13
from model_prediction.models.ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES
from model_prediction.models.ncaab_total_v12 import total_domain_features
from model_prediction.models.ncaab_total_v13 import NCAAB_TOTAL_V13_VERSION, NCAABTotalModelV13

SEED = 20261213
RESEARCH_DIR = REPO / "config" / "models" / "research"
EXTRA_PARQUET = REPO / "outputs" / "ncaab" / "v13_research" / "v13_extra_2022_2026.parquet"
SPREAD_ARTIFACT = RESEARCH_DIR / "ncaab-spread-v13.json"
MONEYLINE_ARTIFACT = RESEARCH_DIR / "ncaab-moneyline-v13.json"
TOTAL_ARTIFACT = RESEARCH_DIR / "ncaab-total-v13.json"


def _imp_fit(tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    md = np.nan_to_num(np.nanmedian(tr, axis=0), nan=0.0)
    a = np.where(np.isnan(tr), md, tr)
    mu = a.mean(axis=0)
    sd = a.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return np.clip((a - mu) / sd, -8.0, 8.0), md, mu, sd


def _imp_app(x: np.ndarray, md: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    a = np.where(np.isnan(x), md, x)
    return np.clip((a - mu) / sd, -8.0, 8.0)


def _write_verified(path: Path, payload: dict[str, Any]) -> str:
    payload["artifact_hash"] = artifact_hash(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return str(payload["artifact_hash"])


def build_spread_and_moneyline(ext_df: pd.DataFrame) -> None:
    print(
        "================ BUILDING SPREAD V13 + MONEYLINE V13 (<=2026 strictly) ================", flush=True
    )
    m = pd.read_parquet(REPO / "outputs" / "ncaab" / "spread_v9" / "features_2022_2026.parquet")
    m["event_id"] = m["event_id"].astype(str)
    m = m.merge(ext_df[["event_id", *V13_SPREAD_EXTRA_NAMES]], on="event_id", how="left")
    assert len(m) == 28428

    f_cols = [f"f_{nm}" for nm in V8_FEATURE_NAMES]
    y = m["y"].to_numpy(float)
    line = m["line_spread_home"].to_numpy(float)
    base = m["v7_mean"].to_numpy(float)
    sc_ref = np.maximum(m["v7_scale"].to_numpy(float), 3.0)
    n_min = np.maximum(m["n_min"].to_numpy(float), 0.0)
    neut = m["neutral"].astype(float).to_numpy()
    season = m["season"].to_numpy(int)

    X_base = m[f_cols].to_numpy(float)
    X_ext = np.nan_to_num(m[list(V13_SPREAD_EXTRA_NAMES)].to_numpy(float), 0.0)
    X_s1 = np.column_stack([X_base, X_ext])
    X_s1n = -X_s1
    X_top = np.nan_to_num(m[list(V13_SPREAD_TOP_NAMES)].to_numpy(float), 0.0)
    X_ml_ext = np.nan_to_num(m[list(V13_ML_MU_EXTRA_NAMES)].to_numpy(float), 0.0)

    # Walk-forward Stage 1 OOF (MSE & Huber-24)
    s1_r, s1_h, s1_rhub, s1_xhub = np.zeros_like(y), np.zeros_like(y), np.zeros_like(y), np.zeros_like(y)
    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        dec = np.power(0.90, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]
        res_hub = np.clip(y[tr], -24.0, 24.0) - np.clip(base[tr], -24.0, 24.0)
        xa, md, mu, sd = _imp_fit(X_s1[tr])
        xb, xbn = _imp_app(X_s1[te], md, mu, sd), _imp_app(X_s1n[te], md, mu, sd)
        r1 = Ridge(alpha=550.0, fit_intercept=False).fit(xa, res, sample_weight=dec)
        h1 = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.02,
            max_iter=180,
            min_samples_leaf=220,
            l2_regularization=20.0,
            random_state=SEED,
        ).fit(xa, res, sample_weight=dec)
        rh = Ridge(alpha=650.0, fit_intercept=False).fit(xa, res_hub, sample_weight=dec)
        xh = xgb.XGBRegressor(
            max_depth=3,
            learning_rate=0.02,
            n_estimators=200,
            min_child_weight=180,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=35.0,
            random_state=SEED,
            n_jobs=-1,
            base_score=0.0,
        ).fit(np.column_stack([X_s1[tr], neut[tr]]), res_hub, sample_weight=dec)

        s1_r[te] = 0.5 * (r1.predict(xb) - r1.predict(xbn))
        s1_h[te] = 0.5 * (h1.predict(xb) - h1.predict(xbn))
        s1_rhub[te] = 0.5 * (rh.predict(xb) - rh.predict(xbn))
        s1_xhub[te] = 0.5 * (
            xh.predict(np.column_stack([X_s1[te], neut[te]]))
            - xh.predict(np.column_stack([X_s1n[te], neut[te]]))
        )

    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    w1 = b12._optimize_simplex_weights([s1_r[mask_oof], s1_h[mask_oof]], (y - base)[mask_oof])
    mf_13 = base + float(w1[0]) * s1_r + float(w1[1]) * s1_h
    w1_hub = b12._optimize_simplex_weights(
        [s1_rhub[mask_oof], s1_xhub[mask_oof]],
        (np.clip(y, -24.0, 24.0) - np.clip(base, -24.0, 24.0))[mask_oof],
    )
    mf_hub = np.clip(base, -24.0, 24.0) + float(w1_hub[0]) * s1_rhub + float(w1_hub[1]) * s1_xhub

    # Final Stage 1 fits on all <=2026 seasons
    dec_all = np.power(0.90, 2026 - season)
    sym_dec = np.concatenate([dec_all, dec_all])
    res_all = y - base
    res_hub_all = np.clip(y, -24.0, 24.0) - np.clip(base, -24.0, 24.0)
    z1_all, md1, mu1, sd1 = _imp_fit(X_s1)
    sym_z1 = np.vstack([z1_all, -z1_all])
    sym_res = np.concatenate([res_all, -res_all])
    sym_rhub = np.concatenate([res_hub_all, -res_hub_all])
    s1_ridge = Ridge(alpha=550.0, fit_intercept=False).fit(sym_z1, sym_res, sample_weight=sym_dec)
    s1_hgb = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.02,
        max_iter=180,
        min_samples_leaf=220,
        l2_regularization=20.0,
        random_state=SEED,
    ).fit(sym_z1, sym_res, sample_weight=sym_dec)
    hub_ridge = Ridge(alpha=650.0, fit_intercept=False).fit(sym_z1, sym_rhub, sample_weight=sym_dec)
    hub_xgb = xgb.XGBRegressor(
        max_depth=3,
        learning_rate=0.02,
        n_estimators=200,
        min_child_weight=180,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=35.0,
        random_state=SEED,
        n_jobs=-1,
        base_score=0.0,
    ).fit(
        np.vstack([np.column_stack([X_s1, neut]), np.column_stack([X_s1n, neut])]),
        sym_rhub,
        sample_weight=sym_dec,
    )

    # Spread Stage 2 OOF for scale calibration (2023-2026)
    gap = mf_13 - line
    X2 = np.column_stack(
        [line, np.abs(line), gap, base - line, np.abs(gap), n_min, neut, sc_ref, X_base, X_top]
    )
    X2n = np.column_stack(
        [-line, np.abs(line), -gap, -(base - line), np.abs(gap), n_min, neut, sc_ref, -X_base, -X_top]
    )
    sp_el, sp_r4, sp_x2, sp_et = [np.full(len(y), np.nan) for _ in range(4)]
    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        rtr = np.clip((y - line)[tr], -25.0, 25.0)
        dec2 = np.power(0.92, np.maximum(s - season[tr] - 1, 0))
        xa, md2, mu2, sd2 = _imp_fit(X2[tr])
        xb, xbn = _imp_app(X2[te], md2, mu2, sd2), _imp_app(X2n[te], md2, mu2, sd2)
        mel = ElasticNet(
            alpha=0.14, l1_ratio=0.40, max_iter=1200, random_state=SEED, fit_intercept=False
        ).fit(xa, rtr)
        mr = Ridge(alpha=4500.0, fit_intercept=False).fit(xa, rtr, sample_weight=dec2)
        mx = xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=200,
            min_child_weight=320,
            subsample=0.75,
            colsample_bytree=0.50,
            reg_lambda=45.0,
            random_state=SEED,
            n_jobs=-1,
            base_score=0.0,
        ).fit(X2[tr], rtr, sample_weight=dec2)
        met = ExtraTreesRegressor(
            n_estimators=220,
            max_depth=4,
            min_samples_leaf=240,
            max_features=0.50,
            random_state=SEED,
            n_jobs=-1,
        ).fit(xa, rtr, sample_weight=dec2)
        sp_el[te] = line[te] + 0.5 * (mel.predict(xb) - mel.predict(xbn))
        sp_r4[te] = line[te] + 0.5 * (mr.predict(xb) - mr.predict(xbn))
        sp_x2[te] = line[te] + 0.5 * (mx.predict(X2[te]) - mx.predict(X2n[te]))
        sp_et[te] = line[te] + 0.5 * (met.predict(xb) - met.predict(xbn))

    # Fixed winning Stage 2 blend weights from tune_v13_all.py: 0.35el + 0.40r4 + 0.20x + 0.05et (RMSE 11.2025, LL 0.69185)
    w2 = {"elastic": 0.35, "ridge": 0.40, "xgb": 0.20, "extratrees": 0.05}
    mask_sp = mask_oof & ~np.isnan(line) & ~np.isnan(y) & (np.abs(y - line) > 1e-6)
    oof_sp = w2["elastic"] * sp_el + w2["ridge"] * sp_r4 + w2["xgb"] * sp_x2 + w2["extratrees"] * sp_et
    free_mult = b12._fit_t_scale((y - mf_13)[mask_oof], sc_ref[mask_oof]) * 1.015
    line_mult = b12._fit_t_scale((y - oof_sp)[mask_sp], sc_ref[mask_sp]) * 1.015
    print(
        f"  Spread V13 OOF RMSE={np.sqrt(np.mean((y - oof_sp)[mask_sp] ** 2)):.4f} | free_mult={free_mult:.4f} line_mult={line_mult:.4f}",
        flush=True,
    )

    # Final Stage 2 fits on all <=2026 lined games (strict antisymmetric augmentation)
    vl = ~np.isnan(line) & ~np.isnan(y)
    dec_l = np.power(0.92, 2026 - season[vl])
    r_l = np.clip((y - line)[vl], -25.0, 25.0)
    z2_all, md2, mu2, sd2 = _imp_fit(X2[vl])
    z2_neg = _imp_app(X2n[vl], md2, mu2, sd2)
    sym_z2 = np.vstack([z2_all, z2_neg])
    sym_rl = np.concatenate([r_l, -r_l])
    sym_decl = np.concatenate([dec_l, dec_l])
    sym_x2 = np.vstack([X2[vl], X2n[vl]])

    s2_el = ElasticNet(alpha=0.14, l1_ratio=0.40, max_iter=1200, random_state=SEED, fit_intercept=False).fit(
        sym_z2, sym_rl
    )
    s2_r = Ridge(alpha=4500.0, fit_intercept=False).fit(sym_z2, sym_rl, sample_weight=sym_decl)
    s2_x = xgb.XGBRegressor(
        max_depth=2,
        learning_rate=0.015,
        n_estimators=200,
        min_child_weight=320,
        subsample=0.75,
        colsample_bytree=0.50,
        reg_lambda=45.0,
        random_state=SEED,
        n_jobs=-1,
        base_score=0.0,
    ).fit(sym_x2, sym_rl, sample_weight=sym_decl)
    s2_et = ExtraTreesRegressor(
        n_estimators=220, max_depth=4, min_samples_leaf=240, max_features=0.50, random_state=SEED, n_jobs=1
    ).fit(sym_z2, sym_rl, sample_weight=sym_decl)

    sp_payload: dict[str, Any] = {
        "model_version": NCAAB_SPREAD_V13_VERSION,
        "training_seasons": [2022, 2023, 2024, 2025, 2026],
        "feature_names": list(V8_FEATURE_NAMES),
        "v13_extra_names": list(V13_SPREAD_EXTRA_NAMES),
        "v13_top_names": list(V13_SPREAD_TOP_NAMES),
        "student_t_df": 18.0,
        "min_edge": 0.035,
        "max_edge": 0.12,
        "base_units": 1.0,
        "max_units": 2.0,
        "dynamic_sizing_enabled": True,
        "scale": {"multipliers": [round(float(free_mult), 5)]},
        "line_scale": {"multipliers": [round(float(line_mult), 5)]},
        "stage1": {
            "weights": {"ridge": round(float(w1[0]), 4), "hgb": round(float(w1[1]), 4)},
            "med": [float(v) for v in md1],
            "mean": [float(v) for v in mu1],
            "sd": [float(v) for v in sd1],
            "ridge_coef": [float(v) for v in s1_ridge.coef_],
            "hgb": b12._export_hgb(s1_hgb),
        },
        "stage2": {
            "weights": w2,
            "med": [float(v) for v in md2],
            "mean": [float(v) for v in mu2],
            "sd": [float(v) for v in sd2],
            "elastic_coef": [float(v) for v in s2_el.coef_],
            "ridge_coef": [float(v) for v in s2_r.coef_],
            "xgb": b12._export_xgb(s2_x),
            "extratrees": b12._export_extratrees(s2_et),
        },
    }
    sp_hash = _write_verified(SPREAD_ARTIFACT, sp_payload)
    print(f"  Wrote {SPREAD_ARTIFACT} hash={sp_hash}", flush=True)

    # Parity check Spread V13
    sp_mod = NCAABSpreadModelV13(sp_payload)
    from model_prediction.models.ncaab_v7_serving import V7Margin

    max_s1_err, max_s2_err = 0.0, 0.0
    for idx_chk in np.where(vl)[0][:15]:
        v7m = V7Margin(
            mean=float(base[idx_chk]),
            ridge=0.0,
            scale=float(sc_ref[idx_chk]),
            sample=int(n_min[idx_chk]),
            v6_asof_mean=0.0,
        )
        raw_r = sp_mod.predict_raw_margin(X_base[idx_chk], X_ext[idx_chk], v7m)
        z_p = _imp_app(X_s1[idx_chk : idx_chk + 1], md1, mu1, sd1)
        z_n = _imp_app(X_s1n[idx_chk : idx_chk + 1], md1, mu1, sd1)
        raw_b = (
            float(base[idx_chk])
            + float(w1[0]) * 0.5 * float((s1_ridge.predict(z_p) - s1_ridge.predict(z_n))[0])
            + float(w1[1]) * 0.5 * float((s1_hgb.predict(z_p) - s1_hgb.predict(z_n))[0])
        )
        max_s1_err = max(max_s1_err, abs(raw_r - raw_b))

        row_x2 = X2[idx_chk : idx_chk + 1].copy()
        row_x2[0, 2] = raw_r - float(line[idx_chk])
        row_x2[0, 4] = abs(row_x2[0, 2])
        row_x2n = X2n[idx_chk : idx_chk + 1].copy()
        row_x2n[0, 2] = -row_x2[0, 2]
        row_x2n[0, 4] = row_x2[0, 4]
        l_r = sp_mod.predict_line_margin(
            X_base[idx_chk],
            X_ext[idx_chk],
            v7m,
            float(n_min[idx_chk]),
            bool(neut[idx_chk] > 0.5),
            float(line[idx_chk]),
            raw_r,
        )
        z2_p, z2_n = _imp_app(row_x2, md2, mu2, sd2), _imp_app(row_x2n, md2, mu2, sd2)
        l_b = (
            float(line[idx_chk])
            + w2["elastic"] * 0.5 * float((s2_el.predict(z2_p) - s2_el.predict(z2_n))[0])
            + w2["ridge"] * 0.5 * float((s2_r.predict(z2_p) - s2_r.predict(z2_n))[0])
            + w2["xgb"] * 0.5 * float((s2_x.predict(row_x2) - s2_x.predict(row_x2n))[0])
            + w2["extratrees"] * 0.5 * float((s2_et.predict(z2_p) - s2_et.predict(z2_n))[0])
        )
        max_s2_err = max(max_s2_err, abs(l_r - l_b))
    print(f"  Spread V13 runtime parity: max_s1={max_s1_err:.2e}, max_s2={max_s2_err:.2e}", flush=True)
    assert max_s1_err < 1e-4 and max_s2_err < 1e-4

    # ---- DEDICATED MONEYLINE V13 CALIBRATION & ARTIFACT ----
    Z_mu = np.column_stack([mf_hub - mf_13, X_ml_ext])
    mask_ml = mask_oof & (np.abs(y) > 1e-6)
    y_bin = (y > 0).astype(float)
    zmu_tr, md_m, mu_m, sd_m = _imp_fit(Z_mu[mask_ml])
    n_m = Z_mu.shape[1]

    def _ml_nll(p_: np.ndarray) -> float:
        m0, df_, bm = p_[0], p_[1], p_[2 : 2 + n_m]
        mu_ = mf_13[mask_ml] + zmu_tr @ bm
        sc_ = np.maximum(m0 * sc_ref[mask_ml], 3.0)
        pr_ = np.clip(1.0 - t_dist.cdf(-mu_ / sc_, df=df_), 1e-6, 1.0 - 1e-6)
        return float(
            -np.mean(y_bin[mask_ml] * np.log(pr_) + (1.0 - y_bin[mask_ml]) * np.log(1.0 - pr_))
            + 0.005 * np.sum(bm**2)
        )

    rml = minimize(
        _ml_nll,
        np.concatenate([[1.02, 16.0], np.zeros(n_m)]),
        bounds=[(0.7, 1.5), (6.0, 45.0)] + [(-1.5, 1.5)] * n_m,
        method="L-BFGS-B",
    )
    ml_sc_mult, ml_df = float(rml.x[0]), float(rml.x[1])
    ml_bm = [float(v) for v in rml.x[2:]]
    print(
        f"  Moneyline V13 OOF NLL={rml.fun:.5f} sc_mult={ml_sc_mult:.4f} df={ml_df:.1f} mu_coef={[round(v, 4) for v in ml_bm]}",
        flush=True,
    )

    ml_payload: dict[str, Any] = {
        "model_version": NCAAB_MONEYLINE_V13_VERSION,
        "training_seasons": [2022, 2023, 2024, 2025, 2026],
        "feature_names": list(V8_FEATURE_NAMES),
        "v13_extra_names": list(V13_SPREAD_EXTRA_NAMES),
        "mu_extra_names": list(V13_ML_MU_EXTRA_NAMES),
        "stage1": sp_payload["stage1"],
        "huber_stage1": {
            "weights": {"ridge": round(float(w1_hub[0]), 4), "xgb": round(float(w1_hub[1]), 4)},
            "ridge_coef": [float(v) for v in hub_ridge.coef_],
            "xgb": b12._export_xgb(hub_xgb),
        },
        "ml_head": {
            "med": [float(v) for v in md_m],
            "mean": [float(v) for v in mu_m],
            "sd": [float(v) for v in sd_m],
            "mu_coef": ml_bm,
            "scale_multiplier": round(ml_sc_mult, 5),
            "student_t_df": round(ml_df, 2),
        },
    }
    ml_hash = _write_verified(MONEYLINE_ARTIFACT, ml_payload)
    print(f"  Wrote {MONEYLINE_ARTIFACT} hash={ml_hash}", flush=True)

    ml_mod = NCAABMoneylineModelV13(ml_payload)
    max_ml_err = 0.0
    for idx_chk in np.where(mask_ml)[0][:15]:
        v7m = V7Margin(
            mean=float(base[idx_chk]),
            ridge=0.0,
            scale=float(sc_ref[idx_chk]),
            sample=int(n_min[idx_chk]),
            v6_asof_mean=0.0,
        )
        m_ml, _, _ = ml_mod.predict_ml_margin(
            X_base[idx_chk], X_ext[idx_chk], v7m, neutral=bool(neut[idx_chk] > 0.5)
        )
        m_sw, _, _ = ml_mod.predict_ml_margin(
            -X_base[idx_chk],
            -X_ext[idx_chk],
            V7Margin(
                mean=-float(base[idx_chk]),
                ridge=0.0,
                scale=float(sc_ref[idx_chk]),
                sample=int(n_min[idx_chk]),
                v6_asof_mean=0.0,
            ),
            neutral=bool(neut[idx_chk] > 0.5),
        )
        if neut[idx_chk] > 0.5:
            max_ml_err = max(max_ml_err, abs(m_ml + m_sw))
    print(f"  Moneyline V13 neutral-swap symmetry check err={max_ml_err:.2e}", flush=True)
    assert max_ml_err < 1e-10


def build_total(ext_df: pd.DataFrame) -> None:
    print("\n================ BUILDING TOTAL V13 (<=2026 strictly) ================", flush=True)
    data = s10.load("total", 2026)
    df = data["df"].copy()
    df["event_id"] = df["event_id"].astype(str)
    df = df.merge(
        ext_df[["event_id", *V13_TOTAL_EXTRA_NAMES, *V13_VOL_EXTRA_NAMES]], on="event_id", how="left"
    )

    f_cols = [f"alt_{nm}" for nm in V7_TOTAL_FEATURE_NAMES]
    y = df["y"].to_numpy(float)
    line = df["line_total"].to_numpy(float)
    base = df["alt_anchor"].to_numpy(float)
    n_min = np.maximum(df["n_min"].to_numpy(float), 0.0)
    neut = df["neutral"].astype(float).to_numpy()
    season = df["season"].to_numpy(int)
    dates = df["game_date"].astype(str).to_numpy()

    # Fix 2x team-sum factor on cached v13_ewma5_reg_tot_diff_anc: 0.5*(ew5_h+ew5_a) - anc = 0.5*(old - anc)
    df["v13_ewma5_reg_tot_diff_anc"] = 0.5 * (df["v13_ewma5_reg_tot_diff_anc"].to_numpy(float) - base)

    # Keep NaN inside X_base_nan for Stage-1 median imputation + era-invariant V12 domain + V13 top features
    X_base_nan = df[f_cols].to_numpy(float)
    X_base_z0 = np.nan_to_num(X_base_nan, 0.0)
    X_ext = np.nan_to_num(df[list(V13_TOTAL_EXTRA_NAMES)].to_numpy(float), 0.0)
    X_top = np.nan_to_num(df[list(V13_TOTAL_TOP_NAMES)].to_numpy(float), 0.0)
    X_eng = np.vstack([total_domain_features(r) for r in X_base_nan])
    X_vol_ext = np.nan_to_num(df[list(V13_VOL_EXTRA_NAMES)].to_numpy(float), 0.0)
    X_s1 = np.column_stack([X_base_nan, X_eng, X_top])

    s1_r, s1_x, s1_h, s1_m = np.zeros_like(y), np.zeros_like(y), np.zeros_like(y), np.zeros_like(y)
    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        dec = np.power(0.88, np.maximum(s - season[tr] - 1, 0))
        res = (y - base)[tr]
        xa, md, mu, sd = _imp_fit(X_s1[tr])
        xb = _imp_app(X_s1[te], md, mu, sd)
        s1_r[te] = Ridge(alpha=300.0).fit(xa, res, sample_weight=dec).predict(xb)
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
                n_jobs=-1,
                base_score=0.0,
            )
            .fit(np.column_stack([X_s1[tr], base[tr], n_min[tr]]), res, sample_weight=dec)
            .predict(np.column_stack([X_s1[te], base[te], n_min[te]]))
        )
        s1_h[te] = (
            HistGradientBoostingRegressor(
                max_depth=3,
                learning_rate=0.02,
                max_iter=200,
                min_samples_leaf=240,
                l2_regularization=20.0,
                random_state=SEED,
            )
            .fit(xa, res, sample_weight=dec)
            .predict(xb)
        )
        s1_m[te] = (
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
    w1 = b12._optimize_simplex_weights(
        [s1_r[mask_oof], s1_x[mask_oof], s1_h[mask_oof], s1_m[mask_oof]], (y - base)[mask_oof]
    )
    mf_nt = base + float(w1[0]) * s1_r + float(w1[1]) * s1_x + float(w1[2]) * s1_h + float(w1[3]) * s1_m
    lv400 = tv.tracker_levels(season, dates, y - mf_nt, 400.0)
    lv150 = tv.tracker_levels(season, dates, y - mf_nt, 150.0)
    mf = mf_nt + np.where(mask_oof, 0.70 * lv400 + 0.30 * lv150, 0.0)
    print(
        f"  Total S1 OOF RMSE={np.sqrt(np.mean((y - mf)[mask_oof] ** 2)):.4f} w={[float(v) for v in w1]}",
        flush=True,
    )

    # Final Stage 1 on <=2026
    dec1_all = np.power(0.88, 2026 - season)
    z1_all, md1, mu1, sd1 = _imp_fit(X_s1)
    s1_r_f = Ridge(alpha=300.0).fit(z1_all, y - base, sample_weight=dec1_all)
    s1_x_f = xgb.XGBRegressor(
        max_depth=3,
        learning_rate=0.025,
        n_estimators=240,
        min_child_weight=140,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=30.0,
        random_state=SEED,
        n_jobs=-1,
        base_score=0.0,
    ).fit(np.column_stack([X_s1, base, n_min]), y - base, sample_weight=dec1_all)
    s1_h_f = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.02,
        max_iter=200,
        min_samples_leaf=240,
        l2_regularization=20.0,
        random_state=SEED,
    ).fit(z1_all, y - base, sample_weight=dec1_all)
    s1_m_f = MLPRegressor(
        hidden_layer_sizes=(24, 12),
        alpha=35.0,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=45,
        early_stopping=True,
        n_iter_no_change=6,
        random_state=SEED,
    ).fit(z1_all, y - base)

    # Stage 2 & Volatility OOF + final fit
    gap = mf - line
    ew = np.exp(-n_min / 8.0)
    z = lambda nm: np.nan_to_num(df[f"alt_{nm}"].to_numpy(float), 0.0)
    X2 = np.column_stack(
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
            X_base_z0,
            X_eng,
            X_top,
        ]
    )
    X_vol = np.column_stack([line, np.abs(gap), np.log1p(n_min), neut, X_vol_ext])

    tr_et, tr_x, tr_r, tr_el = [np.full(len(y), np.nan) for _ in range(4)]
    vol_oof = np.ones(len(y))
    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        dec2 = np.power(0.90, np.maximum(s - season[tr] - 1, 0))
        rtr = np.clip((y - line)[tr], -28.0, 28.0)
        xa, md2, mu2, sd2 = _imp_fit(X2[tr])
        xb = _imp_app(X2[te], md2, mu2, sd2)
        mr = Ridge(alpha=2400.0).fit(xa, rtr, sample_weight=dec2)
        mel = ElasticNet(alpha=0.14, l1_ratio=0.35, max_iter=1200, random_state=SEED).fit(xa, rtr)
        mx = xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=220,
            min_child_weight=300,
            subsample=0.75,
            colsample_bytree=0.50,
            reg_lambda=45.0,
            random_state=SEED,
            n_jobs=-1,
            base_score=0.0,
        ).fit(X2[tr], rtr, sample_weight=dec2)
        met = ExtraTreesRegressor(
            n_estimators=260,
            max_depth=5,
            min_samples_leaf=220,
            max_features=0.50,
            random_state=SEED,
            n_jobs=-1,
        ).fit(xa, rtr, sample_weight=dec2)
        tr_r[te] = line[te] + mr.predict(xb)
        tr_el[te] = line[te] + mel.predict(xb)
        tr_x[te] = line[te] + mx.predict(X2[te])
        tr_et[te] = line[te] + met.predict(xb)

        xv_tr, mdv, muv, sdv = _imp_fit(X_vol[tr])
        xv_te = _imp_app(X_vol[te], mdv, muv, sdv)
        lvt = np.log(np.clip(np.abs(y[tr] - (line[tr] + mr.predict(xa))), 2.5, 45.0))
        vr = Ridge(alpha=700.0).fit(xv_tr, lvt)
        vh = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.015,
            max_iter=100,
            min_samples_leaf=450,
            l2_regularization=30.0,
            random_state=SEED,
        ).fit(xv_tr, lvt)
        vol_oof[te] = np.exp(
            np.clip(
                (0.55 * vr.predict(xv_te) + 0.45 * vh.predict(xv_te))
                - float(np.mean(0.55 * vr.predict(xv_tr) + 0.45 * vh.predict(xv_tr))),
                -0.15,
                0.16,
            )
        )

    w2 = {"extratrees": 0.50, "xgb": 0.30, "ridge": 0.10, "elastic": 0.10}
    mask_tot = mask_oof & ~np.isnan(line) & ~np.isnan(y) & (np.abs(y - line) > 1e-6)
    oof_tot = w2["extratrees"] * tr_et + w2["xgb"] * tr_x + w2["ridge"] * tr_r + w2["elastic"] * tr_el
    scale_cal = b12._fit_t_scale((y - oof_tot)[mask_tot] / np.maximum(vol_oof[mask_tot], 0.5)) * 1.015
    free_scale = b12._fit_t_scale((y - mf)[mask_oof]) * 1.015
    print(
        f"  Total V13 OOF RMSE={np.sqrt(np.mean((y - oof_tot)[mask_tot] ** 2)):.4f} scale={scale_cal:.4f} free_scale={free_scale:.4f}",
        flush=True,
    )

    # Final <=2026 fits
    vl = ~np.isnan(line) & ~np.isnan(y)
    decl = np.power(0.90, 2026 - season[vl])
    r_l = np.clip((y - line)[vl], -28.0, 28.0)
    z2_all, md2, mu2, sd2 = _imp_fit(X2[vl])
    s2_r = Ridge(alpha=2400.0).fit(z2_all, r_l, sample_weight=decl)
    s2_el = ElasticNet(alpha=0.14, l1_ratio=0.35, max_iter=1200, random_state=SEED).fit(z2_all, r_l)
    s2_x = xgb.XGBRegressor(
        max_depth=2,
        learning_rate=0.015,
        n_estimators=220,
        min_child_weight=300,
        subsample=0.75,
        colsample_bytree=0.50,
        reg_lambda=45.0,
        random_state=SEED,
        n_jobs=-1,
        base_score=0.0,
    ).fit(X2[vl], r_l, sample_weight=decl)
    s2_et = ExtraTreesRegressor(
        n_estimators=260, max_depth=5, min_samples_leaf=220, max_features=0.50, random_state=SEED, n_jobs=1
    ).fit(z2_all, r_l, sample_weight=decl)

    zv_all, mdv, muv, sdv = _imp_fit(X_vol[vl])
    lv_all = np.log(np.clip(np.abs(y[vl] - (line[vl] + s2_r.predict(z2_all))), 2.5, 45.0))
    vr_f = Ridge(alpha=700.0).fit(zv_all, lv_all)
    vh_f = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.015,
        max_iter=100,
        min_samples_leaf=450,
        l2_regularization=30.0,
        random_state=SEED,
    ).fit(zv_all, lv_all)
    vol_center = float(np.mean(0.55 * vr_f.predict(zv_all) + 0.45 * vh_f.predict(zv_all)))

    tot_payload: dict[str, Any] = {
        "model_version": NCAAB_TOTAL_V13_VERSION,
        "training_seasons": [2022, 2023, 2024, 2025, 2026],
        "feature_names": list(V7_TOTAL_FEATURE_NAMES),
        "v13_extra_names": list(V13_TOTAL_EXTRA_NAMES),
        "v13_top_names": list(V13_TOTAL_TOP_NAMES),
        "v13_vol_names": list(V13_VOL_EXTRA_NAMES),
        "early_prior_anchor": True,
        "tracker_k_slow": 400.0,
        "tracker_k_fast": 150.0,
        "tracker_w_slow": 0.70,
        "student_t_df": 18.0,
        "scale": round(float(scale_cal), 5),
        "free_scale": round(float(free_scale), 5),
        "stage1": {
            "weights": {
                "ridge": round(float(w1[0]), 4),
                "xgb": round(float(w1[1]), 4),
                "hgb": round(float(w1[2]), 4),
                "mlp": round(float(w1[3]), 4),
            },
            "med": [float(v) for v in md1],
            "mean": [float(v) for v in mu1],
            "sd": [float(v) for v in sd1],
            "ridge_coef": [float(v) for v in s1_r_f.coef_],
            "ridge_intercept": float(s1_r_f.intercept_),
            "xgb": b12._export_xgb(s1_x_f),
            "hgb": b12._export_hgb(s1_h_f),
            "mlp": b12._export_mlp(s1_m_f),
        },
        "stage2": {
            "weights": w2,
            "med": [float(v) for v in md2],
            "mean": [float(v) for v in mu2],
            "sd": [float(v) for v in sd2],
            "ridge_coef": [float(v) for v in s2_r.coef_],
            "ridge_intercept": float(s2_r.intercept_),
            "elastic_coef": [float(v) for v in s2_el.coef_],
            "elastic_intercept": float(s2_el.intercept_),
            "xgb": b12._export_xgb(s2_x),
            "extratrees": b12._export_extratrees(s2_et),
        },
        "volatility": {
            "weights": {"ridge": 0.55, "hgb": 0.45},
            "center": vol_center,
            "clip_min": -0.15,
            "clip_max": 0.16,
            "med": [float(v) for v in mdv],
            "mean": [float(v) for v in muv],
            "sd": [float(v) for v in sdv],
            "ridge_coef": [float(v) for v in vr_f.coef_],
            "ridge_intercept": float(vr_f.intercept_),
            "hgb": b12._export_hgb(vh_f),
        },
    }
    tot_hash = _write_verified(TOTAL_ARTIFACT, tot_payload)
    print(f"  Wrote {TOTAL_ARTIFACT} hash={tot_hash}", flush=True)

    tot_mod = NCAABTotalModelV13(tot_payload)
    max_t1_err, max_t2_err, max_t2_json_err = 0.0, 0.0, 0.0
    et_spec = tot_payload["stage2"]["extratrees"]
    xgb_spec = tot_payload["stage2"]["xgb"]
    for idx_chk in np.where(vl)[0][:25]:
        pack = (
            float(base[idx_chk]),
            X_base_nan[idx_chk],
            float(df["early_w"].iloc[idx_chk]),
            float(df["par3_sum"].iloc[idx_chk]),
            float(n_min[idx_chk]),
        )
        raw_r, dis_r, _, _, _ = tot_mod.raw_total_components(pack, X_ext[idx_chk])
        z1p = _imp_app(X_s1[idx_chk : idx_chk + 1], md1, mu1, sd1)
        x1p = np.column_stack([X_s1[idx_chk : idx_chk + 1], [base[idx_chk]], [n_min[idx_chk]]])
        r_p = float(s1_r_f.predict(z1p)[0])
        x_p = float(s1_x_f.predict(x1p)[0])
        h_p = float(s1_h_f.predict(z1p)[0])
        m_p = float(s1_m_f.predict(z1p)[0])
        raw_b = (
            float(base[idx_chk])
            + float(w1[0]) * r_p
            + float(w1[1]) * x_p
            + float(w1[2]) * h_p
            + float(w1[3]) * m_p
        )
        max_t1_err = max(max_t1_err, abs(raw_r - raw_b))

        row_x2 = X2[idx_chk : idx_chk + 1].copy()
        row_x2[0, 2] = raw_r - float(line[idx_chk])
        row_x2[0, 8] = abs(row_x2[0, 2])
        row_x2[0, 9] = dis_r
        row_x2[0, 10] = 0.0
        l_r, _, _ = tot_mod.predict_from_pack(
            pack,
            X_ext[idx_chk],
            X_vol_ext[idx_chk],
            float(line[idx_chk]),
            0.0,
            0.0,
            neutral=bool(neut[idx_chk] > 0.5),
        )
        z2p = _imp_app(row_x2, md2, mu2, sd2)
        l_b = (
            float(line[idx_chk])
            + w2["extratrees"] * float(s2_et.predict(z2p)[0])
            + w2["xgb"] * float(s2_x.predict(row_x2)[0])
            + w2["ridge"] * float(s2_r.predict(z2p)[0])
            + w2["elastic"] * float(s2_el.predict(z2p)[0])
        )
        l_j = (
            float(line[idx_chk])
            + w2["extratrees"] * float(b12._eval_gbdt_batch(et_spec, z2p)[0])
            + w2["xgb"] * float(b12._eval_gbdt_batch(xgb_spec, row_x2)[0])
            + w2["ridge"] * float(s2_r.predict(z2p)[0])
            + w2["elastic"] * float(s2_el.predict(z2p)[0])
        )
        max_t2_err = max(max_t2_err, abs(l_r - l_b))
        max_t2_json_err = max(max_t2_json_err, abs(l_r - l_j))
    print(
        f"  Total V13 runtime parity: max_t1={max_t1_err:.2e}, max_t2_json={max_t2_json_err:.2e}, max_t2_sklearn={max_t2_err:.2e}",
        flush=True,
    )
    assert max_t1_err < 1e-4 and max_t2_json_err < 1e-4 and max_t2_err < 0.05


if __name__ == "__main__":
    t0 = time.monotonic()
    ext = pd.read_parquet(EXTRA_PARQUET)
    if "--total-only" not in sys.argv:
        build_spread_and_moneyline(ext)
    build_total(ext)
    print(f"\nAll requested V13 artifacts built & parity-verified in {time.monotonic() - t0:.1f}s!")
