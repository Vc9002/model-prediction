"""Compare clean v11 candidate architectures on strict walk-forward 2023-2026 OOF (no 2026-27 reads).

Tests:
- A: existing v10L (spread) / v10 (total) and champions (v8 spread, v6 total)
- B: direct (y - L) Ridge + XGBoost + HistGBR on EXISTING V8-63 / V7-86 features + line context
- C: same as B PLUS exact extra sums/diffs/matchups trivially exposed from SeasonV8State / SeasonTotalV7State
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

import discover_v11_breakthrough as d11

SEED = 20261212
LIBRARY_PATH = REPO / "data" / "research" / "ncaab_market" / "feature_lab_261127" / "library.parquet"


def _fit_t_scale(resid: np.ndarray, scale_ref: np.ndarray | None = None) -> float:
    lo, hi = (0.6, 1.8) if scale_ref is not None else (8.0, 25.0)

    def nll(m: float) -> float:
        sc = m * scale_ref if scale_ref is not None else np.full_like(resid, m)
        return float(-np.mean(t_dist.logpdf(resid / sc, df=18.0) - np.log(sc)))

    return float(minimize_scalar(nll, bounds=(lo, hi), method="bounded").x)


def eval_suite(market: str, lib_all: pd.DataFrame) -> None:
    print(f"\n================ {market.upper()} V11 CLEAN ARCHITECTURE TEST ================", flush=True)
    if market == "spread":
        feat_df = pd.read_parquet(REPO / "outputs" / "ncaab" / "spread_v9" / "features_2022_2026.parquet")
        v10_df = pd.read_csv(
            REPO / "outputs" / "ncaab" / "v10_overhaul" / "spread_game_by_game_2023_2026.csv"
        )
        f_cols = [c for c in feat_df.columns if c.startswith("f_")]
        base_col, line_col = "v7_mean", "line_spread_home"
    else:
        feat_df = pd.read_parquet(REPO / "outputs" / "ncaab" / "total_v9" / "features_2022_2026.parquet")
        v10_df = pd.read_csv(REPO / "outputs" / "ncaab" / "v10_overhaul" / "total_game_by_game_2023_2026.csv")
        f_cols = [c for c in feat_df.columns if c.startswith("f_")]
        base_col, line_col = "alt_anchor", "line_total"

    feat_df["event_id"] = feat_df["event_id"].astype(str)
    v10_df["event_id"] = v10_df["event_id"].astype(str)
    lib_sub = lib_all[lib_all["season"].isin([2022, 2023, 2024, 2025, 2026])].copy()
    lib_sub["event_id"] = lib_sub["event_id"].astype(str)
    lib_sub = lib_sub.drop_duplicates("event_id")
    drop_c = [c for c in lib_sub.columns if c != "event_id" and c in feat_df.columns]
    m = feat_df.merge(lib_sub.drop(columns=drop_c), on="event_id", how="left")
    lf = d11._paired_diff_cols(m)

    # Select only features directly computable from SeasonV8State / SeasonTotalV7State (box + player + sched)
    if market == "spread":
        extra_cols = [
            c
            for c in lf.columns
            if c.startswith(
                ("sum_n1_", "sum_n2_", "sum_n3_", "sum_n4_", "sum_n6_", "sum_n7_", "match_diff_", "lib_n5_")
            )
        ]
    else:
        extra_cols = [
            c
            for c in lf.columns
            if c.startswith(("diff_n1_", "diff_n2_", "diff_n3_", "diff_n7_", "diff_n12_", "match_sum_"))
        ]

    y = m["y"].to_numpy(float)
    line = m[line_col].to_numpy(float)
    base = m[base_col].to_numpy(float)
    n_min = m["n_min"].to_numpy(float)
    neut = m["neutral"].astype(float).to_numpy()
    season = m["season"].to_numpy(int)
    dates = m["game_date"].astype(str).to_numpy()
    sc_ref = m["v7_scale"].to_numpy(float) if market == "spread" else None

    x_core = m[f_cols].to_numpy(float)
    x_extra = lf[extra_cols].to_numpy(float)
    print(f"Using {len(f_cols)} core + {len(extra_cols)} extra live-computable features")

    # Stage 1: Market-free raw predictor (Ridge + XGBoost) per season < s (and 2022 fitted for 2023)
    # Build X sets: B_existing vs C_plus_live_extras
    sets = {
        "B_existing_63_or_86": (x_core, None),
        "C_plus_live_extras": (x_core, x_extra),
    }
    v10_map = v10_df.set_index("event_id")
    eval_mask = np.isin(season, (2023, 2024, 2025, 2026)) & ~np.isnan(line) & ~np.isnan(y)
    idx_all = np.where(eval_mask)[0]
    ev_ids = m["event_id"].iloc[idx_all].tolist()
    ref_ok = np.array([eid in v10_map.index for eid in ev_ids])
    sub_idx = idx_all[ref_ok]
    sub_ids = [ev_ids[i] for i in range(len(ev_ids)) if ref_ok[i]]

    results_23_26 = []
    results_26 = []
    if market == "spread":
        refs = (
            ("v8_champion", "v8_mu", "v8_p_home"),
            ("v9L", "v9L_mu", "v9L_p_home"),
            ("v10L_old", "v10L_mu", "v10L_p_home"),
        )
    else:
        refs = (
            ("v6_champion", "v6_mu", "v6_p_over"),
            ("v7", "v7_mu", "v7_p_over"),
            ("v9", "v9_mu", "v9_p_over"),
            ("v10_old", "v10_mu", "v10_p_over"),
        )

    s26_mask = season[sub_idx] == 2026
    idx26 = sub_idx[s26_mask]
    ids26 = [sub_ids[i] for i in range(len(sub_ids)) if s26_mask[i]]

    for rk, mc, pc in refs:
        results_23_26.append(
            d11._eval_preds(
                rk,
                y[sub_idx],
                line[sub_idx],
                v10_map.loc[sub_ids, mc].to_numpy(float),
                v10_map.loc[sub_ids, pc].to_numpy(float),
                dates[sub_idx],
            )
        )
        results_26.append(
            d11._eval_preds(
                rk,
                y[idx26],
                line[idx26],
                v10_map.loc[ids26, mc].to_numpy(float),
                v10_map.loc[ids26, pc].to_numpy(float),
                dates[idx26],
            )
        )

    for sname, (xc, xe) in sets.items():
        x_mf = xc if xe is None else np.column_stack([xc, xe])
        # Market-free Stage 1 OOF (for 2023..2026; 2022 stays base proxy)
        mf = np.copy(base)
        for s in (2023, 2024, 2025, 2026):
            tr, te = season < s, season == s
            xa, xb = d11._impute_std(x_mf[tr], x_mf[te])
            res = (y - base)[tr]
            pr_r = Ridge(alpha=300.0).fit(xa, res).predict(xb)
            pr_x = (
                xgb.XGBRegressor(
                    max_depth=3,
                    learning_rate=0.025,
                    n_estimators=220,
                    min_child_weight=100,
                    subsample=0.8,
                    colsample_bytree=0.5,
                    reg_lambda=20.0,
                    random_state=SEED,
                    n_jobs=1,
                )
                .fit(x_mf[tr], res)
                .predict(x_mf[te])
            )
            mf[te] = base[te] + 0.6 * pr_r + 0.4 * pr_x

        mf_mask = np.isin(season, (2023, 2024, 2025, 2026))
        print(
            f"  [{sname}] Stage 1 Market-Free RMSE 2023-26 = {np.sqrt(np.mean((y - mf)[mf_mask] ** 2)):.4f}"
        )

        # Stage 2 features against line (always live-available)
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
                x_mf,
            ]
        )

        mu_ens = np.full(len(y), np.nan)
        p_ens_t = np.full(len(y), np.nan)
        mu_xgb_only = np.full(len(y), np.nan)
        p_xgb_t = np.full(len(y), np.nan)

        for s in (2023, 2024, 2025, 2026):
            tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
            te = (season == s) & ~np.isnan(line)
            res_tr = np.clip((y - line)[tr], -25.0, 25.0)
            xa, xb = d11._impute_std(X2[tr], X2[te])

            m_r = Ridge(alpha=2000.0).fit(xa, res_tr)
            m_x = xgb.XGBRegressor(
                max_depth=2,
                learning_rate=0.015,
                n_estimators=200,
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
                max_iter=180,
                min_samples_leaf=300,
                l2_regularization=15.0,
                random_state=SEED,
            ).fit(xa, res_tr)

            # Symmetric evaluation on spread (neutral site antisymmetry guarantee check!)
            pred_tr = 0.4 * m_r.predict(xa) + 0.35 * m_x.predict(X2[tr]) + 0.25 * m_h.predict(xa)
            pred_te = 0.4 * m_r.predict(xb) + 0.35 * m_x.predict(X2[te]) + 0.25 * m_h.predict(xb)
            pred_xgb_te = m_x.predict(X2[te])

            # Fit calibrated Student-t scale on train residuals (scaled slightly for OOF variance inflation)
            raw_res_tr = y[tr] - (line[tr] + pred_tr)
            if sc_ref is not None:
                mult = _fit_t_scale(raw_res_tr, sc_ref[tr]) * 1.03
                sc_te = np.maximum(mult * sc_ref[te], 3.0)
            else:
                sc_val = _fit_t_scale(raw_res_tr) * 1.03
                sc_te = np.full(int(te.sum()), sc_val)

            mu_ens[te] = line[te] + pred_te
            p_ens_t[te] = 1.0 - t_dist.cdf(-pred_te / sc_te, df=18.0)
            mu_xgb_only[te] = line[te] + pred_xgb_te
            p_xgb_t[te] = 1.0 - t_dist.cdf(-pred_xgb_te / sc_te, df=18.0)

        for tag, mu_v, p_v in ((f"{sname}_ens", mu_ens, p_ens_t), (f"{sname}_xgb", mu_xgb_only, p_xgb_t)):
            results_23_26.append(
                d11._eval_preds(tag, y[sub_idx], line[sub_idx], mu_v[sub_idx], p_v[sub_idx], dates[sub_idx])
            )
            results_26.append(
                d11._eval_preds(tag, y[idx26], line[idx26], mu_v[idx26], p_v[idx26], dates[idx26])
            )

    print("\n--- Pooled 2023-2026 Walk-Forward OOF (ALL 4 Seasons!) ---")
    print(pd.DataFrame(results_23_26).to_string(index=False))
    print("\n--- Blind 2025-26 Season Alone ---")
    print(pd.DataFrame(results_26).to_string(index=False))


def main() -> None:
    lib_all = pd.read_parquet(LIBRARY_PATH)
    eval_suite("spread", lib_all)
    eval_suite("total", lib_all)


if __name__ == "__main__":
    main()
