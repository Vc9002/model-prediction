"""Empirical discovery & ablation for NCAAB v11 (Spread + Total) on strict 2023-2026 walk-forward OOF.

Compares:
1. Old v10 (V8/V7 features only + constant line shrinkage w)
2. Market-free upgrades using library basketball features + XGBoost/HistGBR/Ridge stacking
3. Line-aware non-linear residual models predicting (y - L) and P(cover) directly with:
   - Regime/interaction features (|L|, raw - L, n_min, v7_scale, pace/style, availability, 4-factors)
   - Line-history ratings & prior ATS/O/U misses + line movement (where available)

Zero 2026-27 data is read (< 2026-07-01 only).
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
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

import overhaul_line_261208 as ov

SEED = 20261212
LIBRARY_PATH = REPO / "data" / "research" / "ncaab_market" / "feature_lab_261127" / "library.parquet"


def _paired_diff_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Build antisymmetric home-minus-away differentials and matchup context from library.parquet."""
    cols: dict[str, np.ndarray] = {}
    paired_bases = [
        ("v1_l3_margin", "v1_l3_margin"),
        ("v1_l10_margin", "v1_l10_margin"),
        ("v4_k3_margin", "v4_k3_margin"),
        ("v4_k12_margin", "v4_k12_margin"),
        ("v7r_3p_m250_margin", "v7r_3p_m250_margin"),
        ("v7r_ft_m300_margin", "v7r_ft_m300_margin"),
        ("v6t_h60_total", "v6t_h60_total"),
        ("v9_margin", "v9_margin"),
        ("v9_total", "v9_total"),
        ("n5_tempo_absdiff", "n5_tempo_absdiff"),
        ("n5_slow_share", "n5_slow_share"),
        ("n10_conf_game", "n10_conf_game"),
    ]
    for c, _ in paired_bases:
        if c in df.columns:
            cols[f"lib_{c}"] = df[c].to_numpy(float)

    ha_pairs = [
        "n1_efg_o",
        "n2_efg_d",
        "n1_tov_o",
        "n2_tov_d",
        "n1_orb_o",
        "n2_orb_d",
        "n1_ftr_o",
        "n2_ftr_d",
        "n3_par3_o",
        "n3_par3_d",
        "n3_ftpts_o",
        "n3_ftpts_d",
        "n4_stl",
        "n4_blk",
        "n4_pf",
        "n6_bench_share",
        "n6_min_hhi",
        "n6_top_usage",
        "n6_star_dep",
        "n6_top5_min_share",
        "n7_avail_top7_prev1",
        "n7_top7_minutes_share_out_3plus",
        "n7_roster_minutes_share_out_prev1",
        "n7_top7_n_out_prev1",
        "n7_top1_out_prev1",
        "n8_continuity_same_team",
        "n8_ret_min_share_same",
        "n8_ret_gmsc_share_same",
        "n9_ewma_minus_mean",
        "n9_margin_sd",
        "n9_close_luck",
        "n9_sos5",
        "n10_homeaway_split",
        "n11_games_last7",
        "n11_travel_km",
        "n11_tz_change",
        "n11_elev_diff",
        "n12_prior_ret",
        "n12_prior_ret_tot",
        "n13_height",
        "n13_tenure",
        "n15_ap_points",
        "n15_ap_ranked",
        "rest_days",
    ]
    for b in ha_pairs:
        hc, ac = f"{b}_h", f"{b}_a"
        if hc in df.columns and ac in df.columns:
            hv = df[hc].to_numpy(float)
            av = df[ac].to_numpy(float)
            cols[f"diff_{b}"] = hv - av
            cols[f"sum_{b}"] = hv + av

    # Basketball matchup interactions (offense vs opponent defense)
    for stat in ("efg", "tov", "orb", "ftr", "par3", "ftpts"):
        pref_o = "n1" if stat in ("efg", "tov", "orb", "ftr") else "n3"
        pref_d = "n2" if stat in ("efg", "tov", "orb", "ftr") else "n3"
        oh, oa = f"{pref_o}_{stat}_o_h", f"{pref_o}_{stat}_o_a"
        dh, da = f"{pref_d}_{stat}_d_h", f"{pref_d}_{stat}_d_a"
        if all(k in df.columns for k in (oh, oa, dh, da)):
            h_edge = df[oh].to_numpy(float) - df[da].to_numpy(float)
            a_edge = df[oa].to_numpy(float) - df[dh].to_numpy(float)
            cols[f"match_diff_{stat}"] = h_edge - a_edge
            cols[f"match_sum_{stat}"] = h_edge + a_edge
    return pd.DataFrame(cols, index=df.index)


def _impute_std(tr: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nan_to_num(np.nanmedian(tr, axis=0))
    a = np.where(np.isnan(tr), med, tr)
    b = np.where(np.isnan(te), med, te)
    mu = a.mean(axis=0)
    sd = a.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return np.clip((a - mu) / sd, -8.0, 8.0), np.clip((b - mu) / sd, -8.0, 8.0)


def _eval_preds(
    name: str, y: np.ndarray, line: np.ndarray, mu: np.ndarray, p_pos: np.ndarray, df_dates: np.ndarray
) -> dict[str, Any]:
    mask = ~np.isnan(mu) & ~np.isnan(line) & ~np.isnan(y) & (np.abs(y - line) > 1e-6)
    ym, lm, mum, pm = y[mask], line[mask], mu[mask], np.clip(p_pos[mask], 1e-6, 1.0 - 1e-6)
    yc = (ym > lm).astype(float)
    rmse = float(np.sqrt(np.mean((ym - mum) ** 2)))
    mae = float(np.mean(np.abs(ym - mum)))
    ll = float(-np.mean(yc * np.log(pm) + (1.0 - yc) * np.log(1.0 - pm)))
    br = float(np.mean((pm - yc) ** 2))
    hit = 100.0 * float(np.mean((pm >= 0.5) == (yc > 0.5)))
    slope = float(np.cov(pm, yc)[0, 1] / max(float(np.var(pm)), 1e-9))
    # Edge threshold > 2% vs 52.4% Polymarket-like benchmark or 50% flat
    edge50 = np.abs(pm - 0.5) >= 0.02
    hit_e2 = 100.0 * float(np.mean(((pm >= 0.5) == (yc > 0.5))[edge50])) if edge50.any() else float("nan")
    edge35 = np.abs(pm - 0.5) >= 0.035
    hit_e35 = 100.0 * float(np.mean(((pm >= 0.5) == (yc > 0.5))[edge35])) if edge35.any() else float("nan")
    # ATS units at flat 52.4% ask (approx market vig) when edge over 52.4% > 0
    pick_home = pm >= 0.5
    win_pick = pick_home == (yc > 0.5)
    bet_vig = np.maximum(pm, 1.0 - pm) > 0.524
    pnl = np.where(win_pick, (1.0 - 0.524) / 0.524, -1.0)
    units_524 = float(pnl[bet_vig].sum()) if bet_vig.any() else 0.0
    roi_524 = 100.0 * units_524 / max(int(bet_vig.sum()), 1)
    return {
        "name": name,
        "n": int(mask.sum()),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "ll": round(ll, 5),
        "brier": round(br, 5),
        "hit%": round(hit, 2),
        "slope": round(slope, 3),
        "n_e2": int(edge50.sum()),
        "hit_e2%": round(hit_e2, 2),
        "n_e35": int(edge35.sum()),
        "hit_e35%": round(hit_e35, 2),
        "bets>52.4": int(bet_vig.sum()),
        "u@52.4": round(units_524, 1),
        "roi@52.4%": round(roi_524, 2),
    }


def run_market(market: str, lib_all: pd.DataFrame) -> None:
    print(
        f"\n================ {market.upper()} EXPERIMENT (2023-2026 Walk-Forward OOF) ================",
        flush=True,
    )
    if market == "spread":
        feat_df = pd.read_parquet(REPO / "outputs" / "ncaab" / "spread_v9" / "features_2022_2026.parquet")
        v10_df = pd.read_csv(
            REPO / "outputs" / "ncaab" / "v10_overhaul" / "spread_game_by_game_2023_2026.csv"
        )
        f_cols = [c for c in feat_df.columns if c.startswith("f_")]
        base_col = "v7_mean"
        line_col = "line_spread_home"
        open_col = "open_spread_home"
        sc_approx = 11.2
    else:
        feat_df = pd.read_parquet(REPO / "outputs" / "ncaab" / "total_v9" / "features_2022_2026.parquet")
        v10_df = pd.read_csv(REPO / "outputs" / "ncaab" / "v10_overhaul" / "total_game_by_game_2023_2026.csv")
        f_cols = [c for c in feat_df.columns if c.startswith("f_")]
        base_col = "alt_anchor"
        line_col = "line_total"
        open_col = "open_total"
        sc_approx = 15.5

    feat_df["event_id"] = feat_df["event_id"].astype(str)
    v10_df["event_id"] = v10_df["event_id"].astype(str)
    lib_sub = lib_all[lib_all["season"].isin([2022, 2023, 2024, 2025, 2026])].copy()
    lib_sub["event_id"] = lib_sub["event_id"].astype(str)
    lib_sub = lib_sub.drop_duplicates("event_id")

    drop_overlap = [c for c in lib_sub.columns if c != "event_id" and c in feat_df.columns]
    merged = feat_df.merge(lib_sub.drop(columns=drop_overlap), on="event_id", how="left")
    # Line history strictly from prior dates
    lh_in = pd.DataFrame(
        {
            "event_id": merged["event_id"],
            "season": merged["season"],
            "game_date": merged["game_date"].astype(str),
            "home_team": merged["home_team"].fillna("UNK_" + merged["event_id"]),
            "away_team": merged["away_team"].fillna("UNK2_" + merged["event_id"]),
            "neutral": merged["neutral"].astype(bool),
            "line": merged[line_col].to_numpy(float),
            "result": merged["y"].to_numpy(float),
        }
    )
    lh = ov.line_history(lh_in, market).reindex(merged["event_id"]).reset_index(drop=True)
    lib_feats = _paired_diff_cols(merged)

    y = merged["y"].to_numpy(float)
    line = merged[line_col].to_numpy(float)
    opened = merged[open_col].to_numpy(float)
    base = merged[base_col].to_numpy(float)
    n_min = merged["n_min"].to_numpy(float)
    neut = merged["neutral"].astype(float).to_numpy()
    season = merged["season"].to_numpy(int)
    dates = merged["game_date"].astype(str).to_numpy()

    x_core = merged[f_cols].to_numpy(float)
    x_lib = lib_feats.to_numpy(float)

    # Stage 1: Market-free predictions (walk-forward: season < s) -> X_core vs X_core+Lib (XGB + Ridge blend)
    mf_core = np.full(len(y), np.nan)
    mf_rich = np.full(len(y), np.nan)
    # Populate 2022 cross-fitted or 2023+ OOF
    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        # Core Ridge + XGB
        xc_tr, xc_te = _impute_std(x_core[tr], x_core[te])
        res_tr = (y - base)[tr]
        pr_r = Ridge(alpha=200.0).fit(xc_tr, res_tr).predict(xc_te)
        # Core + Library XGBoost + Ridge
        x_both_tr = np.column_stack([x_core[tr], x_lib[tr], n_min[tr], neut[tr], base[tr]])
        x_both_te = np.column_stack([x_core[te], x_lib[te], n_min[te], neut[te], base[te]])
        xb_tr, xb_te = _impute_std(x_both_tr, x_both_te)
        pr_b_ridge = Ridge(alpha=600.0).fit(xb_tr, res_tr).predict(xb_te)
        pr_b_xgb = (
            xgb.XGBRegressor(
                max_depth=3,
                learning_rate=0.025,
                n_estimators=260,
                min_child_weight=80,
                subsample=0.8,
                colsample_bytree=0.5,
                reg_lambda=15.0,
                random_state=SEED,
                n_jobs=1,
            )
            .fit(x_both_tr, res_tr)
            .predict(x_both_te)
        )
        mf_core[te] = base[te] + pr_r
        mf_rich[te] = base[te] + 0.55 * pr_b_ridge + 0.45 * pr_b_xgb

    oof_mask = np.isin(season, (2023, 2024, 2025, 2026))
    print(
        f"Stage 1 Market-Free RMSE (all 2023-26 n={oof_mask.sum()}): "
        f"base={np.sqrt(np.mean((y - base)[oof_mask] ** 2)):.4f}, "
        f"core_ridge={np.sqrt(np.mean((y - mf_core)[oof_mask] ** 2)):.4f}, "
        f"rich_ridge+xgb={np.sqrt(np.mean((y - mf_rich)[oof_mask] ** 2)):.4f}"
    )

    # Stage 2: Line-aware & direct residual models (predicting y - line, plus calibrated cover probabilities)
    line_gap_rich = mf_rich - line
    line_gap_base = base - line
    scale_arr = (
        merged["v7_scale"].to_numpy(float) if "v7_scale" in merged.columns else np.full(len(y), sc_approx)
    )
    # Group 1 (Pure live-computable from boxscores + live line): line, |line|, gaps, n_min, scale, x_core, x_lib
    x_live = np.column_stack(
        [
            line,
            np.abs(line),
            line_gap_rich,
            line_gap_base,
            np.abs(line_gap_rich),
            n_min,
            neut,
            scale_arr,
            x_core,
            x_lib,
        ]
    )
    # Group 2 (+ open line, line movement, line history ratings & misses)
    x_full = np.column_stack(
        [
            x_live,
            opened,
            line - opened,
            lh["implied"].to_numpy(float) - line,
            lh.drop(columns="implied").to_numpy(float),
        ]
    )

    # Compare 3 architectures walk-forward strictly on seasons 2023..2026 (stage 2 fits on < s; note 2023 uses 2022!)
    # Wait: for 2023 stage 2, 2022 doesn't have OOF mf_rich unless we fit fold 2022 or use base residual!
    # So use season 2022 raw proxy = base for stage 2 training, OR evaluate 2024-2026 strictly out-of-fold on Stage 1+2!
    # Let's check BOTH 2024-2026 (strictly honest 2-stage OOF!) and 2025-26 blind fold!
    mf_all = np.where(np.isnan(mf_rich), base, mf_rich)
    x_live[:, 2] = mf_all - line
    x_live[:, 4] = np.abs(mf_all - line)
    x_full[:, 2] = x_live[:, 2]
    x_full[:, 4] = x_live[:, 4]

    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for tag, X in (("live_box+line", x_live), ("full_with_linehist", x_full)):
        mu_reg = np.full(len(y), np.nan)
        mu_xgb = np.full(len(y), np.nan)
        p_clf = np.full(len(y), np.nan)
        p_blend = np.full(len(y), np.nan)
        for s in (2024, 2025, 2026):
            tr = (season < s) & (season >= 2022) & ~np.isnan(line) & ~np.isnan(y)
            te = (season == s) & ~np.isnan(line)
            res_tr = np.clip((y - line)[tr], -25.0, 25.0)
            y_cov_tr = ((y - line)[tr] > 0.0).astype(int)
            decided = (y - line)[tr] != 0.0

            xa, xb = _impute_std(X[tr], X[te])
            # Ridge regression on (y - line)
            r_hat = Ridge(alpha=1500.0).fit(xa, res_tr).predict(xb)
            # Shallow regularized XGB on (y - line)
            x_hat = (
                xgb.XGBRegressor(
                    max_depth=2,
                    learning_rate=0.015,
                    n_estimators=220,
                    min_child_weight=250,
                    subsample=0.75,
                    colsample_bytree=0.4,
                    reg_lambda=30.0,
                    random_state=SEED,
                    n_jobs=1,
                )
                .fit(X[tr], res_tr)
                .predict(X[te])
            )
            # HGB regressor
            h_hat = (
                HistGradientBoostingRegressor(
                    max_depth=3,
                    learning_rate=0.015,
                    max_iter=200,
                    min_samples_leaf=300,
                    l2_regularization=10.0,
                    random_state=SEED,
                )
                .fit(xa, res_tr)
                .predict(xb)
            )

            # Classifier ensemble for P(cover | X)
            lp = (
                LogisticRegression(C=0.002, max_iter=1000)
                .fit(xa[decided], y_cov_tr[decided])
                .predict_proba(xb)[:, 1]
            )
            xp = (
                xgb.XGBClassifier(
                    max_depth=2,
                    learning_rate=0.015,
                    n_estimators=200,
                    min_child_weight=250,
                    subsample=0.75,
                    colsample_bytree=0.4,
                    reg_lambda=30.0,
                    random_state=SEED,
                    n_jobs=1,
                )
                .fit(X[tr][decided], y_cov_tr[decided])
                .predict_proba(X[te])[:, 1]
            )
            hp = (
                HistGradientBoostingClassifier(
                    max_depth=3,
                    learning_rate=0.015,
                    max_iter=180,
                    min_samples_leaf=300,
                    l2_regularization=10.0,
                    random_state=SEED,
                )
                .fit(xa[decided], y_cov_tr[decided])
                .predict_proba(xb)[:, 1]
            )

            comb_res = 0.4 * r_hat + 0.35 * x_hat + 0.25 * h_hat
            mu_reg[te] = line[te] + r_hat
            mu_xgb[te] = line[te] + comb_res
            p_raw_clf = 0.4 * lp + 0.35 * xp + 0.25 * hp
            # Parametric Student-t(18) prob from mu_xgb using calibrated scale
            est_sc = np.std(y[tr] - (line[tr] + Ridge(alpha=1500.0).fit(xa, res_tr).predict(xa))) * 0.94
            p_t = 1.0 - t_dist.cdf(-comb_res / max(est_sc, 8.0), df=18.0)
            p_clf[te] = p_raw_clf
            p_blend[te] = 0.5 * p_t + 0.5 * p_raw_clf

        preds[f"{tag}_ridge"] = (mu_reg, 1.0 - t_dist.cdf(-(mu_reg - line) / sc_approx, df=18.0))
        preds[f"{tag}_ens"] = (mu_xgb, p_blend)
        preds[f"{tag}_clf"] = (mu_xgb, p_clf)

    # Compare on identical 2024-2026 games against existing v10, v9, v8/v6
    v10_map = v10_df.set_index("event_id")
    eval_mask = np.isin(season, (2024, 2025, 2026)) & ~np.isnan(line) & ~np.isnan(y)
    idx_eval = np.where(eval_mask)[0]
    rows = []
    # Add reference models on exact same 2024-2026 rows
    ev_ids = merged["event_id"].iloc[idx_eval].tolist()
    ref_ok = np.array([eid in v10_map.index for eid in ev_ids])
    sub_idx = idx_eval[ref_ok]
    sub_ids = [ev_ids[i] for i in range(len(ev_ids)) if ref_ok[i]]
    if market == "spread":
        for ref_k, pcol in (("v8_served", "v8_p_home"), ("v9L", "v9L_p_home"), ("v10L_old", "v10L_p_home")):
            mcol = "v8_mu" if ref_k == "v8_served" else f"{ref_k[:3]}_mu".replace("v10_", "v10L_")
            if ref_k == "v10L_old":
                mcol = "v10L_mu"
            rows.append(
                _eval_preds(
                    ref_k,
                    y[sub_idx],
                    line[sub_idx],
                    v10_map.loc[sub_ids, mcol].to_numpy(float),
                    v10_map.loc[sub_ids, pcol].to_numpy(float),
                    dates[sub_idx],
                )
            )
    else:
        for ref_k in ("v6", "v7", "v9", "v10_old"):
            rk = "v10" if ref_k == "v10_old" else ref_k
            rows.append(
                _eval_preds(
                    ref_k,
                    y[sub_idx],
                    line[sub_idx],
                    v10_map.loc[sub_ids, f"{rk}_mu"].to_numpy(float),
                    v10_map.loc[sub_ids, f"{rk}_p_over"].to_numpy(float),
                    dates[sub_idx],
                )
            )

    for k, (mu_v, p_v) in preds.items():
        rows.append(_eval_preds(k, y[sub_idx], line[sub_idx], mu_v[sub_idx], p_v[sub_idx], dates[sub_idx]))

    res_df = pd.DataFrame(rows)
    print("\n--- Pooled 2024-2026 Strictly Honest Out-of-Fold ---")
    print(res_df.to_string(index=False))

    # Also print blind 2025-26 holdout season alone
    s26_mask = season[sub_idx] == 2026
    idx26 = sub_idx[s26_mask]
    ids26 = [sub_ids[i] for i in range(len(sub_ids)) if s26_mask[i]]
    rows26 = []
    if market == "spread":
        for ref_k, pcol, mcol in (
            ("v8_served", "v8_p_home", "v8_mu"),
            ("v9L", "v9L_p_home", "v9L_mu"),
            ("v10L_old", "v10L_p_home", "v10L_mu"),
        ):
            rows26.append(
                _eval_preds(
                    ref_k,
                    y[idx26],
                    line[idx26],
                    v10_map.loc[ids26, mcol].to_numpy(float),
                    v10_map.loc[ids26, pcol].to_numpy(float),
                    dates[idx26],
                )
            )
    else:
        for ref_k in ("v6", "v7", "v9", "v10_old"):
            rk = "v10" if ref_k == "v10_old" else ref_k
            rows26.append(
                _eval_preds(
                    ref_k,
                    y[idx26],
                    line[idx26],
                    v10_map.loc[ids26, f"{rk}_mu"].to_numpy(float),
                    v10_map.loc[ids26, f"{rk}_p_over"].to_numpy(float),
                    dates[idx26],
                )
            )
    for k, (mu_v, p_v) in preds.items():
        rows26.append(_eval_preds(k, y[idx26], line[idx26], mu_v[idx26], p_v[idx26], dates[idx26]))
    print("\n--- Blind 2025-26 Season Alone ---")
    print(pd.DataFrame(rows26).to_string(index=False))


def main() -> None:
    lib_all = pd.read_parquet(LIBRARY_PATH)
    run_market("spread", lib_all)
    run_market("total", lib_all)


if __name__ == "__main__":
    main()
