"""Tune and verify pure live-computable V11 Spread & Total ensembles (2023-2026 walk-forward OOF).

Zero new feature extractor dependencies: uses exact V8 (63) + V7 (86) features + causal Total tracker
+ Stage 1 market-free (Ridge + XGBoost) + Stage 2 direct (y - L) (Ridge + XGBoost + HistGBR)
+ exact neutral-site antisymmetry (Spread) / symmetry (Total) + OOF calibrated Student-t(18) scale.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.stats import t as t_dist
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

REPO = Path(__file__).resolve().parents[2]
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import discover_v11_breakthrough as d11
import eval_total_v9 as tv
import search_v10_261208 as s10

SEED = 20261212


def _fit_t_scale(resid: np.ndarray, scale_ref: np.ndarray | None = None) -> float:
    lo, hi = (0.6, 1.8) if scale_ref is not None else (8.0, 25.0)

    def nll(m: float) -> float:
        sc = m * scale_ref if scale_ref is not None else np.full_like(resid, m)
        return float(-np.mean(t_dist.logpdf(resid / sc, df=18.0) - np.log(sc)))

    return float(minimize_scalar(nll, bounds=(lo, hi), method="bounded").x)


def run_market(market: str) -> None:
    print(f"\n================ {market.upper()} V11 TUNING (ZERO NEW EXTRACTOR) ================", flush=True)
    if market == "spread":
        m = pd.read_parquet(REPO / "outputs" / "ncaab" / "spread_v9" / "features_2022_2026.parquet")
        v10_df = pd.read_csv(
            REPO / "outputs" / "ncaab" / "v10_overhaul" / "spread_game_by_game_2023_2026.csv"
        )
        f_cols = [c for c in m.columns if c.startswith("f_")]
        base_col, line_col = "v7_mean", "line_spread_home"
    else:
        m_raw = s10.load("total", 2026)
        m = m_raw["df"].copy()
        f_cols = [c for c in m.columns if c.startswith("alt_") and c != "alt_anchor"]
        v10_df = pd.read_csv(REPO / "outputs" / "ncaab" / "v10_overhaul" / "total_game_by_game_2023_2026.csv")
        base_col, line_col = "alt_anchor", "line_total"

    m["event_id"] = m["event_id"].astype(str)
    v10_df["event_id"] = v10_df["event_id"].astype(str)
    y = m["y"].to_numpy(float)
    line = m[line_col].to_numpy(float)
    base = m[base_col].to_numpy(float)
    n_min = m["n_min"].to_numpy(float)
    neut = m["neutral"].astype(float).to_numpy()
    season = m["season"].to_numpy(int)
    dates = m["game_date"].astype(str).to_numpy()
    sc_ref = m["v7_scale"].to_numpy(float) if market == "spread" else None
    x_core = m[f_cols].to_numpy(float)

    # For Total, also use search_v10 causal league_level tracker residual from Stage 1
    tracker_k = 400.0
    mf = np.copy(base)
    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        xa, xb = d11._impute_std(x_core[tr], x_core[te])
        res = (y - base)[tr]
        # Decay recent seasons slightly (0.85 per year) + extra interaction for early_w on Totals
        decay = np.power(0.88 if market == "total" else 0.90, np.maximum(s - season[tr] - 1, 0))
        pr_r = Ridge(alpha=250.0).fit(xa, res, sample_weight=decay).predict(xb)
        pr_x = (
            xgb.XGBRegressor(
                max_depth=3,
                learning_rate=0.025,
                n_estimators=240,
                min_child_weight=120,
                subsample=0.8,
                colsample_bytree=0.5,
                reg_lambda=25.0,
                random_state=SEED,
                n_jobs=1,
            )
            .fit(np.column_stack([x_core[tr], base[tr], n_min[tr]]), res, sample_weight=decay)
            .predict(np.column_stack([x_core[te], base[te], n_min[te]]))
        )
        if market == "spread":
            # Antisymmetric XGB prediction for spread
            pr_x_neg = (
                xgb.XGBRegressor(
                    max_depth=3,
                    learning_rate=0.025,
                    n_estimators=240,
                    min_child_weight=120,
                    subsample=0.8,
                    colsample_bytree=0.5,
                    reg_lambda=25.0,
                    random_state=SEED,
                    n_jobs=1,
                )
                .fit(np.column_stack([x_core[tr], base[tr], n_min[tr]]), res, sample_weight=decay)
                .predict(np.column_stack([-x_core[te], -base[te], n_min[te]]))
            )
            mf[te] = base[te] + 0.6 * pr_r + 0.4 * 0.5 * (pr_x - pr_x_neg)
        else:
            mf[te] = base[te] + 0.6 * pr_r + 0.4 * pr_x

    if market == "total":
        # Add causal same-season league_level tracker on OOF residuals
        lvl = tv.tracker_levels(season, dates, y - mf, tracker_k)
        lvl_oof = np.where(np.isin(season, (2023, 2024, 2025, 2026)), lvl, 0.0)
        mf = mf + lvl_oof

    mf_mask = np.isin(season, (2023, 2024, 2025, 2026))
    print(f"Stage 1 Market-Free RMSE 2023-26 = {np.sqrt(np.mean((y - mf)[mf_mask] ** 2)):.4f}")

    # Stage 2 features (line + model disagreement + scale + core features)
    X2 = np.column_stack(
        [
            line,
            np.abs(line),
            mf - line,
            base - line,
            np.abs(mf - line),
            n_min,
            neut,
            (sc_ref if sc_ref is not None else np.zeros_like(y)),
            x_core,
        ]
    )
    if market == "spread":
        # Flipping signs of antisymmetric columns cleanly gives exact mirror row for H<->A swap
        X2_neg = np.column_stack(
            [
                -line,
                np.abs(line),
                -(mf - line),
                -(base - line),
                np.abs(mf - line),
                n_min,
                neut,
                (sc_ref if sc_ref is not None else np.zeros_like(y)),
                -x_core,
            ]
        )
    else:
        X2_neg = X2

    configs = {
        "reg_blend_t": (0.45, 0.35, 0.20, 0.0, 1.04),
        "reg_xgb_heavy": (0.25, 0.50, 0.25, 0.0, 1.04),
        "reg_plus_clf_mix": (0.40, 0.35, 0.25, 0.35, 1.03),
        "reg_plus_logit_mix": (0.40, 0.35, 0.25, 0.25, 1.03),
    }

    oof_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {
        k: (np.full(len(y), np.nan), np.full(len(y), np.nan)) for k in configs
    }

    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        res_tr = np.clip((y - line)[tr], -25.0, 25.0)
        y_cov_tr = ((y - line)[tr] > 0.0).astype(int)
        decided = (y - line)[tr] != 0.0

        xa, xb = d11._impute_std(X2[tr], X2[te])
        _, xb_neg = d11._impute_std(X2[tr], X2_neg[te])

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
        ).fit(X2[tr], res_tr)
        m_h = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=300,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(xa, res_tr)

        m_log = LogisticRegression(C=0.0015, max_iter=1000).fit(xa[decided], y_cov_tr[decided])
        m_hclf = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.015,
            max_iter=160,
            min_samples_leaf=300,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(xa[decided], y_cov_tr[decided])

        if market == "spread":
            r_te = 0.5 * (m_r.predict(xb) - m_r.predict(xb_neg))
            x_te = 0.5 * (m_x.predict(X2[te]) - m_x.predict(X2_neg[te]))
            h_te = 0.5 * (m_h.predict(xb) - m_h.predict(xb_neg))
            p_log_te = 0.5 * (m_log.predict_proba(xb)[:, 1] + (1.0 - m_log.predict_proba(xb_neg)[:, 1]))
            p_hclf_te = 0.5 * (m_hclf.predict_proba(xb)[:, 1] + (1.0 - m_hclf.predict_proba(xb_neg)[:, 1]))
        else:
            r_te = m_r.predict(xb)
            x_te = m_x.predict(X2[te])
            h_te = m_h.predict(xb)
            p_log_te = m_log.predict_proba(xb)[:, 1]
            p_hclf_te = m_hclf.predict_proba(xb)[:, 1]

        r_tr = m_r.predict(xa)
        x_tr = m_x.predict(X2[tr])
        h_tr = m_h.predict(xa)

        for cname, (wr, wx, wh, w_clf, sc_infl) in configs.items():
            pred_tr = wr * r_tr + wx * x_tr + wh * h_tr
            pred_te = wr * r_te + wx * x_te + wh * h_te
            raw_res_tr = y[tr] - (line[tr] + pred_tr)
            if sc_ref is not None:
                mult = _fit_t_scale(raw_res_tr, sc_ref[tr]) * sc_infl
                sc_te = np.maximum(mult * sc_ref[te], 3.0)
            else:
                sc_te = np.full(int(te.sum()), _fit_t_scale(raw_res_tr) * sc_infl)
            p_t = 1.0 - t_dist.cdf(-pred_te / sc_te, df=18.0)
            p_clf = p_log_te if cname == "reg_plus_logit_mix" else 0.5 * p_log_te + 0.5 * p_hclf_te
            p_final = (1.0 - w_clf) * p_t + w_clf * p_clf
            oof_preds[cname][0][te] = line[te] + pred_te
            oof_preds[cname][1][te] = p_final

    v10_map = v10_df.set_index("event_id")
    eval_mask = np.isin(season, (2023, 2024, 2025, 2026)) & ~np.isnan(line) & ~np.isnan(y)
    idx_all = np.where(eval_mask)[0]
    ev_ids = m["event_id"].iloc[idx_all].tolist()
    ref_ok = np.array([eid in v10_map.index for eid in ev_ids])
    sub_idx = idx_all[ref_ok]
    sub_ids = [ev_ids[i] for i in range(len(ev_ids)) if ref_ok[i]]

    s26_mask = season[sub_idx] == 2026
    idx26 = sub_idx[s26_mask]
    ids26 = [sub_ids[i] for i in range(len(sub_ids)) if s26_mask[i]]

    rows23_26, rows26 = [], []
    refs = (
        (
            ("v8_champion", "v8_mu", "v8_p_home"),
            ("v9L", "v9L_mu", "v9L_p_home"),
            ("v10L_old", "v10L_mu", "v10L_p_home"),
        )
        if market == "spread"
        else (
            ("v6_champion", "v6_mu", "v6_p_over"),
            ("v7", "v7_mu", "v7_p_over"),
            ("v9", "v9_mu", "v9_p_over"),
            ("v10_old", "v10_mu", "v10_p_over"),
        )
    )
    for rk, mc, pc in refs:
        rows23_26.append(
            d11._eval_preds(
                rk,
                y[sub_idx],
                line[sub_idx],
                v10_map.loc[sub_ids, mc].to_numpy(float),
                v10_map.loc[sub_ids, pc].to_numpy(float),
                dates[sub_idx],
            )
        )
        rows26.append(
            d11._eval_preds(
                rk,
                y[idx26],
                line[idx26],
                v10_map.loc[ids26, mc].to_numpy(float),
                v10_map.loc[ids26, pc].to_numpy(float),
                dates[idx26],
            )
        )
    for cname, (mu_v, p_v) in oof_preds.items():
        rows23_26.append(
            d11._eval_preds(cname, y[sub_idx], line[sub_idx], mu_v[sub_idx], p_v[sub_idx], dates[sub_idx])
        )
        rows26.append(d11._eval_preds(cname, y[idx26], line[idx26], mu_v[idx26], p_v[idx26], dates[idx26]))

    print("\n--- Pooled 2023-2026 Walk-Forward OOF ---")
    print(pd.DataFrame(rows23_26).to_string(index=False))
    print("\n--- Blind 2025-26 Season Alone ---")
    print(pd.DataFrame(rows26).to_string(index=False))


def main() -> None:
    run_market("spread")
    run_market("total")


if __name__ == "__main__":
    main()
