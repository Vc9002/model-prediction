"""Fit and evaluate ``ncaab-total-v7`` cleanly under strict walk-forward rules.

Stages:
    fit       Fit v7 total Ridge weights, training medians/scales, and heteroskedastic
              Student-t scale parameters strictly on seasons <= 2025 using
              NCAABTotalModelV7's exact canonical feature extractor. Writes hash-verified
              config/models/research/ncaab-total-v7.json and outputs/ncaab/total_v7/fit_report.json.
              Never touches season >= 2026.
    evaluate  Reproduction gate + live parity check + ONE-SHOT locked holdout replay
              on season == 2026 (2025-26), scoring v6 vs v6.1 vs v7 head-to-head on every
              identical game and saving outputs/ncaab/total_v7/{EVAL_REPORT.md,replay_2025_26.parquet}.

Hard seals:
    - Never reads season >= 2027 (2026-27) outcomes or game_date >= 2026-07-01.
    - All reported win probabilities and edges use percentages / cents (no American odds).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.stats import t as t_dist
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "ncaab_research" / "feature_lab_261127"))

import evaluate as ev
import lab_common as lc

from model_prediction.features.base import GameRecord
from model_prediction.features.ncaab_scoreboard_stats import (
    GameStats,
    TeamGameStats,
    _parse_competitor,
)
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import artifact_hash, load_verified_artifact
from model_prediction.models.ncaab_spread_v8 import DEFAULT_BOXSCORES_ROOT, DEFAULT_PLAYER_BOXES_ROOT
from model_prediction.models.ncaab_total_v6 import ARTIFACT_PATH as V6_TOTAL_ARTIFACT_PATH
from model_prediction.models.ncaab_total_v6 import NCAABTotalModelV6
from model_prediction.models.ncaab_total_v6_1 import ncaab_total_v6_1_model
from model_prediction.models.ncaab_total_v7 import (
    NCAAB_TOTAL_V7_1_VERSION,
    NCAAB_TOTAL_V7_VERSION,
    V7_1_TOTAL_ARTIFACT_PATH,
    V7_TOTAL_ARTIFACT_PATH,
    V7_TOTAL_FEATURE_NAMES,
    NCAABTotalModelV7,
    export_hgb_trees,
    predict_hgb_trees_batch,
)
from model_prediction.models.ncaab_v7_serving import load_archive

EXT_BOXES = REPO / "data" / "research" / "ncaab_external" / "espn_boxscores"
EXT_PBOXES = REPO / "data" / "research" / "ncaab_external" / "espn_player_boxes"
LIBRARY_PATH = REPO / "data" / "research" / "ncaab_market" / "feature_lab_261127" / "library.parquet"
LIVE_RAW_ROOT = REPO / "data" / "raw" / "ncaab"
SPREAD_V8_OUT = REPO / "outputs" / "ncaab" / "spread_v8"
OUT_DIR = REPO / "outputs" / "ncaab" / "total_v7"
RAW_EMPTY = OUT_DIR / "_empty_raw"

V7_TOTAL_RIDGE_ALPHA = 250.0
V7_TOTAL_SEASON_DECAY = 0.85
V7_TOTAL_STUDENT_T_DF = 18.0
FIT_SEASONS = (2022, 2023, 2024, 2025)
HOLDOUT_SEASON = 2026

PRICES = {
    "maker_49c": 0.49,
    "fair_50c": 0.50,
    "ask_51c": 0.51,
    "taker": float(ev.taker_all_in(0.51)),
}


def _extract_batched(
    model: NCAABTotalModelV7,
    history: list[GameRecord],
    targets: list[UpcomingGame],
) -> dict[str, tuple[float, np.ndarray, float, float, float]]:
    by_season: dict[int, list[UpcomingGame]] = defaultdict(list)
    for u in targets:
        dt = datetime.fromisoformat(u.event_start_utc)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        yr = dt.year + 1 if dt.month >= 7 else dt.year
        by_season[yr].append(u)
    out: dict[str, tuple[float, np.ndarray, float, float, float]] = {}
    for s in sorted(by_season):
        h_s = [g for g in history if (g.season_year or 0) <= s]
        out.update(model.extract_features(h_s, by_season[s]))
    return out


def _fit_ridge_imputer(
    X: np.ndarray,
    y_res: np.ndarray,
    weights: np.ndarray,
    alpha: float = V7_TOTAL_RIDGE_ALPHA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit median imputer + StandardScaler + weighted Ridge exactly matching runtime math."""
    all_nan = np.all(np.isnan(X), axis=0)
    medians = np.zeros(X.shape[1], dtype=float)
    if (~all_nan).any():
        medians[~all_nan] = np.nanmedian(X[:, ~all_nan], axis=0)
    Xi = np.where(np.isnan(X), medians[None, :], X)
    scales_med = np.sqrt(np.mean((Xi - medians[None, :]) ** 2, axis=0))
    scales_med = np.where(scales_med < 1e-8, 1.0, scales_med)
    Z = (Xi - medians[None, :]) / scales_med
    reg = Ridge(alpha=alpha, fit_intercept=True).fit(Z, y_res, sample_weight=weights)
    return medians, scales_med, reg.coef_.astype(float), float(reg.intercept_)


def _ou_probs(
    mu: np.ndarray,
    scale: np.ndarray,
    lt: np.ndarray,
    df_t: float | None,
) -> np.ndarray:
    ms = ~np.isnan(lt)
    po = np.full(len(mu), np.nan, dtype=float)
    if not ms.any():
        return po
    is_int = np.isclose(lt[ms], np.round(lt[ms]))
    hi = np.where(is_int, lt[ms] + 0.5, lt[ms])
    lo = np.where(is_int, lt[ms] - 0.5, lt[ms])
    if df_t is None:
        pp = 1.0 - norm.cdf(hi, loc=mu[ms], scale=scale[ms])
        pn = norm.cdf(lo, loc=mu[ms], scale=scale[ms])
    else:
        pp = 1.0 - t_dist.cdf(hi, df=df_t, loc=mu[ms], scale=scale[ms])
        pn = t_dist.cdf(lo, df=df_t, loc=mu[ms], scale=scale[ms])
    po[ms] = np.clip(pp / np.clip(pp + pn, 1e-12, None), 1e-6, 1.0 - 1e-6)
    return po


def _total_metrics(
    y: np.ndarray,
    mu: np.ndarray,
    scale: np.ndarray,
    df_t: float | None,
    lt: np.ndarray,
) -> dict[str, float]:
    rmse = float(np.sqrt(np.mean((y - mu) ** 2)))
    mae = float(np.mean(np.abs(y - mu)))
    bias = float(np.mean(mu - y))
    if df_t is None:
        nll = float(-np.mean(norm.logpdf(y - mu, loc=0.0, scale=scale)))
    else:
        nll = float(-np.mean(t_dist.logpdf(y - mu, df=df_t, loc=0.0, scale=scale)))

    ms = (~np.isnan(lt)) & (y != lt)
    if ms.any():
        yo = (y[ms] > lt[ms]).astype(float)
        po = _ou_probs(mu[ms], scale[ms], lt[ms], df_t)
        br = float(np.mean((yo - po) ** 2))
        ll = float(-np.mean(yo * np.log(po) + (1.0 - yo) * np.log(1.0 - po)))
        out: dict[str, float] = {
            "n": len(y),
            "rmse": rmse,
            "mae": mae,
            "bias": bias,
            "total_nll": nll,
            "n_lined_nonpush": int(ms.sum()),
            "ou_logloss": ll,
            "ou_brier": br,
        }
        e_abs = np.abs(po - 0.5)
        for label, lo, hi in (
            ("edge_35", 0.035, 1.0),
            ("edge_50", 0.050, 1.0),
            ("band_5_12", 0.050, 0.120),
            ("edge_70", 0.070, 1.0),
            ("band_7_15", 0.070, 0.150),
            ("edge_80", 0.080, 1.0),
        ):
            bm = (e_abs >= lo) & (e_abs < hi)
            n_b = int(bm.sum())
            out[f"n_{label}"] = n_b
            if n_b > 0:
                win = (po[bm] > 0.5) == (yo[bm] == 1)
                out[f"hit_{label}"] = float(np.mean(win))
                for pk, pr in PRICES.items():
                    prof = np.where(win, 1.0 / pr - 1.0, -1.0)
                    out[f"pnl_{pk}_{label}"] = float(np.sum(prof))
                    out[f"roi_{pk}_{label}"] = float(100.0 * np.mean(prof))
            else:
                out[f"hit_{label}"] = float("nan")
                for pk in PRICES:
                    out[f"pnl_{pk}_{label}"] = 0.0
                    out[f"roi_{pk}_{label}"] = float("nan")
        return out
    return {
        "n": len(y),
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "total_nll": nll,
        "n_lined_nonpush": 0,
        "ou_logloss": float("nan"),
        "ou_brier": float("nan"),
        "n_edge_35": 0,
        "hit_edge_35": float("nan"),
        "n_edge_50": 0,
        "hit_edge_50": float("nan"),
        "n_band_5_12": 0,
        "hit_band_5_12": float("nan"),
        "n_edge_70": 0,
        "hit_edge_70": float("nan"),
        "n_band_7_15": 0,
        "hit_band_7_15": float("nan"),
        "n_edge_80": 0,
        "hit_edge_80": float("nan"),
    }


def _date_cluster_delta_ci(
    dates: np.ndarray,
    y: np.ndarray,
    mu_base: np.ndarray,
    mu_cand: np.ndarray,
    sc_base: np.ndarray,
    sc_cand: np.ndarray,
    df_base: float | None,
    df_cand: float | None,
    lt: np.ndarray,
) -> dict[str, Any]:
    bt = ev.Boot(dates, resamples=2000, seed=20261206)
    e_b = y - mu_base
    e_c = y - mu_cand
    rmse_st = ev.rmse_stat(bt, dates, e_b, e_c)
    mae_st = ev.mean_stat(bt, dates, np.abs(e_b) - np.abs(e_c))

    nll_b = -(
        norm.logpdf(e_b, loc=0.0, scale=sc_base)
        if df_base is None
        else t_dist.logpdf(e_b, df=df_base, loc=0.0, scale=sc_base)
    )
    nll_c = -(
        norm.logpdf(e_c, loc=0.0, scale=sc_cand)
        if df_cand is None
        else t_dist.logpdf(e_c, df=df_cand, loc=0.0, scale=sc_cand)
    )
    nll_st = ev.mean_stat(bt, dates, nll_b - nll_c)

    ms = (~np.isnan(lt)) & (y != lt)
    bt_ou = ev.Boot(dates[ms], resamples=2000, seed=20261207)
    yo = (y[ms] > lt[ms]).astype(float)
    pb = _ou_probs(mu_base[ms], sc_base[ms], lt[ms], df_base)
    pc = _ou_probs(mu_cand[ms], sc_cand[ms], lt[ms], df_cand)
    br_b, br_c = (yo - pb) ** 2, (yo - pc) ** 2
    ll_b = -(yo * np.log(pb) + (1.0 - yo) * np.log(1.0 - pb))
    ll_c = -(yo * np.log(pc) + (1.0 - yo) * np.log(1.0 - pc))
    return {
        "rmse_gain": rmse_st,
        "mae_gain": mae_st,
        "nll_gain": nll_st,
        "ou_logloss_gain": ev.mean_stat(bt_ou, dates[ms], ll_b - ll_c),
        "ou_brier_gain": ev.mean_stat(bt_ou, dates[ms], br_b - br_c),
    }


def _fit_hgb_residual(X: np.ndarray, resid: np.ndarray, weights: np.ndarray) -> HistGradientBoostingRegressor:
    X_clean = X.copy()
    for j in range(X_clean.shape[1]):
        col = X_clean[:, j]
        valid = col[~np.isnan(col)]
        if len(valid) < 2 or float(np.max(valid) - np.min(valid)) <= 1e-12:
            X_clean[:, j] = 0.0
    return HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.03,
        max_iter=150,
        min_samples_leaf=100,
        l2_regularization=30.0,
        random_state=42,
    ).fit(X_clean, resid, sample_weight=weights)


def cmd_fit(variant: str = "v7") -> int:
    is_v71 = variant == "v7.1"
    out_dir = REPO / "outputs" / "ncaab" / ("total_v7_1" if is_v71 else "total_v7")
    art_path = V7_1_TOTAL_ARTIFACT_PATH if is_v71 else V7_TOTAL_ARTIFACT_PATH
    model_ver = NCAAB_TOTAL_V7_1_VERSION if is_v71 else NCAAB_TOTAL_V7_VERSION
    alpha_val = 150.0 if is_v71 else V7_TOTAL_RIDGE_ALPHA
    hgb_w = 0.70 if is_v71 else 0.0

    out_dir.mkdir(parents=True, exist_ok=True)
    RAW_EMPTY.mkdir(parents=True, exist_ok=True)
    arc = load_archive()

    fit_games = [g for g in arc.games if int(g.season_year or 0) in FIT_SEASONS]
    upcoming_all = [
        UpcomingGame(
            event_id=g.event_id,
            event_start_utc=g.event_start_utc,
            away_team=g.away_team,
            home_team=g.home_team,
            league="NCAAB",
            neutral_site=bool(arc.stats[g.event_id].neutral_site) if g.event_id in arc.stats else False,
        )
        for g in fit_games
    ]
    model_ext = NCAABTotalModelV7(
        stats_root=RAW_EMPTY,
        boxscores_roots=[EXT_BOXES],
        player_boxes_roots=[EXT_PBOXES],
        early_prior_anchor=is_v71,
    )
    cache_fit = SPREAD_V8_OUT / "cache_feeds_2022_2025.pkl"
    if not model_ext._feeds.load_cache(cache_fit):
        print("[fit] Indexing 2021-2025 external box & player feeds...")
        model_ext._feeds.ensure_day_boxes("2020-07-01", "2025-07-01")
        model_ext._feeds.save_cache(cache_fit)
        model_ext._feeds._cache_locked = True
    else:
        model_ext._feeds._cache_locked = True
        print(f"[fit] Reused sealed feed cache: {cache_fit}")

    print(
        f"[fit] Extracting canonical total features for seasons {FIT_SEASONS} ({len(upcoming_all)} archive games)..."
    )
    feats_by_id = _extract_batched(model_ext, fit_games, upcoming_all)

    rows = []
    X_list = []
    for g in fit_games:
        pack = feats_by_id.get(g.event_id)
        if pack is None:
            continue
        anc, x_raw, ew, par3_s, n_min = pack
        rows.append(
            {
                "event_id": g.event_id,
                "season": int(g.season_year or 0),
                "game_date": g.start.astimezone(lc.EASTERN).date().isoformat(),
                "y": float(g.home_score + g.away_score),
                "anchor": float(anc),
                "early_w": float(ew),
                "par3_sum": float(par3_s),
                "n_min": float(n_min),
            }
        )
        X_list.append(x_raw)

    fit_df = pd.DataFrame(rows)
    X_fit = np.vstack(X_list)
    print(f"[fit] Extracted D1-vs-D1 served rows: {len(fit_df)}, features: {X_fit.shape[1]}")

    # Align against library.parquet (<=2025 ONLY) for v6 comparison & O/U line checks
    lib_lt = {}
    lib_v6 = {}
    lib_sig6 = {}
    if LIBRARY_PATH.exists():
        lib25 = pd.read_parquet(
            LIBRARY_PATH,
            columns=[
                "event_id",
                "season",
                "line_total",
                "served_mu_total",
                "served_scale_total",
                "v6t_mean_total",
            ],
        )
        lib25 = lib25[lib25["season"] < 2026].copy()
        lib25["event_id"] = lib25["event_id"].astype(str)
        lib_lt = dict(zip(lib25["event_id"], lib25["line_total"].astype(float)))
        lib_v6 = dict(zip(lib25["event_id"], lib25["served_mu_total"].astype(float)))
        lib_sig6 = dict(zip(lib25["event_id"], lib25["served_scale_total"].astype(float)))
        m_v6t = fit_df.merge(lib25[["event_id", "v6t_mean_total"]], on="event_id", how="inner")
        valid_a = m_v6t["v6t_mean_total"].notna()
        print(
            f"[fit] Anchor alignment vs library v6t_mean_total <=2025 (n={valid_a.sum()}): "
            f"corr={m_v6t.loc[valid_a, 'anchor'].corr(m_v6t.loc[valid_a, 'v6t_mean_total']):.5f}"
        )

    fit_df["line_total"] = fit_df["event_id"].map(lambda e: lib_lt.get(e, np.nan))
    fit_df["v6_mu"] = fit_df["event_id"].map(lambda e: lib_v6.get(e, np.nan))
    fit_df["v6_sc"] = fit_df["event_id"].map(lambda e: lib_sig6.get(e, np.nan))

    seas_arr = fit_df["season"].to_numpy()
    y_arr = fit_df["y"].to_numpy(float)
    anc_arr = fit_df["anchor"].to_numpy(float)
    ew_arr = fit_df["early_w"].to_numpy(float)
    pace_z_arr = (anc_arr - 142.0) / 14.0
    par3_z_arr = (fit_df["par3_sum"].to_numpy(float) - 0.76) / 0.08
    lt_arr = fit_df["line_total"].to_numpy(float)
    v6_arr = fit_df["v6_mu"].to_numpy(float)
    sig6_arr = fit_df["v6_sc"].to_numpy(float)

    oof_y, oof_mu, oof_ew, oof_pz, oof_p3z, oof_lt, oof_seas = [], [], [], [], [], [], []
    oof_summary: dict[str, Any] = {}
    for s in (2023, 2024, 2025):
        m_tr = seas_arr < s
        m_va = seas_arr == s
        w_tr = V7_TOTAL_SEASON_DECAY ** ((s - 1) - seas_arr[m_tr])
        med, sc_tr, coef, inter = _fit_ridge_imputer(
            X_fit[m_tr], y_arr[m_tr] - anc_arr[m_tr], w_tr, alpha=alpha_val
        )
        Xi_tr = np.where(np.isnan(X_fit[m_tr]), med[None, :], X_fit[m_tr])
        Xi_va = np.where(np.isnan(X_fit[m_va]), med[None, :], X_fit[m_va])
        mu_tr = anc_arr[m_tr] + inter + ((Xi_tr - med[None, :]) / sc_tr[None, :]) @ coef
        mu_va = anc_arr[m_va] + inter + ((Xi_va - med[None, :]) / sc_tr[None, :]) @ coef
        if is_v71:
            hgb_fold = _fit_hgb_residual(X_fit[m_tr], y_arr[m_tr] - mu_tr, w_tr)
            trees_fold = export_hgb_trees(hgb_fold)
            mu_tr_f = mu_tr + hgb_w * predict_hgb_trees_batch(trees_fold, X_fit[m_tr])
            mu_va_f = mu_va + hgb_w * predict_hgb_trees_batch(trees_fold, X_fit[m_va])
            m_last = seas_arr == (s - 1)
            shift = float(np.mean(y_arr[m_last] - mu_tr_f[seas_arr[m_tr] == (s - 1)])) - float(
                np.mean(y_arr[m_tr] - mu_tr_f)
            )
            mu_va = mu_va_f + shift
        oof_y.append(y_arr[m_va])
        oof_mu.append(mu_va)
        oof_ew.append(ew_arr[m_va])
        oof_pz.append(pace_z_arr[m_va])
        oof_p3z.append(par3_z_arr[m_va])
        oof_lt.append(lt_arr[m_va])
        oof_seas.append(seas_arr[m_va])

        mv = m_va & (~np.isnan(v6_arr))
        m6 = _total_metrics(y_arr[mv], v6_arr[mv], sig6_arr[mv], None, lt_arr[mv])
        sc_preview = (
            18.0 * np.sqrt(np.maximum(anc_arr[mv], 90.0) / 142.0) * (1.0 + 0.30 * ew_arr[mv])
            if is_v71
            else np.full(mv.sum(), 16.0)
        )
        m7_tmp = _total_metrics(
            y_arr[mv],
            mu_va[~np.isnan(v6_arr[m_va])],
            sc_preview,
            V7_TOTAL_STUDENT_T_DF,
            lt_arr[mv],
        )
        oof_summary[str(s)] = {"v6": m6, variant: m7_tmp}
        print(
            f"[fit OOF {s}] n={mv.sum()} | v6 RMSE={m6['rmse']:.4f} MAE={m6['mae']:.4f} bias={m6['bias']:+.2f} "
            f"OU_LL={m6['ou_logloss']:.5f} -> {variant} RMSE={m7_tmp['rmse']:.4f} MAE={m7_tmp['mae']:.4f} "
            f"bias={m7_tmp['bias']:+.2f} OU_LL={m7_tmp['ou_logloss']:.5f}"
        )

    yo_all = np.concatenate(oof_y)
    mo_all = np.concatenate(oof_mu)
    ewo_all = np.concatenate(oof_ew)
    pzo_all = np.concatenate(oof_pz)
    p3zo_all = np.concatenate(oof_p3z)
    lto_all = np.concatenate(oof_lt)

    # Fit heteroskedastic Student-t scale strictly on 2023-2025 OOF NLL
    def _nll_obj(p: np.ndarray) -> float:
        b0, bew, bp, bp3 = p
        sc = np.clip(np.exp(b0 + bew * ewo_all + bp * pzo_all + bp3 * p3zo_all), 10.0, 26.0)
        return float(-np.mean(t_dist.logpdf(yo_all - mo_all, df=V7_TOTAL_STUDENT_T_DF, loc=0.0, scale=sc)))

    opt_sc = minimize(_nll_obj, [math.log(16.0), 0.05, 0.068, 0.008], method="BFGS")
    b0, b_ew, b_pace, b_par3 = (round(float(x), 6) for x in opt_sc.x)
    base_sc_oof = np.clip(np.exp(b0 + b_ew * ewo_all + b_pace * pzo_all + b_par3 * p3zo_all), 10.0, 26.0)

    # Select clean scale_multiplier balancing NLL vs O/U probability calibration on <=2025 OOF
    best_mult = 1.045
    best_score = float("inf")
    ms_l = (~np.isnan(lto_all)) & (yo_all != lto_all)
    y_ou = (yo_all[ms_l] > lto_all[ms_l]).astype(float)
    print("\n[fit] OOF 2023-2025 scale_multiplier calibration check:")
    for cand_m in (1.00, 1.02, 1.04, 1.045, 1.05, 1.06, 1.08):
        sc_m = np.clip(base_sc_oof * cand_m, 10.0, 28.0)
        nll_m = float(-np.mean(t_dist.logpdf(yo_all - mo_all, df=V7_TOTAL_STUDENT_T_DF, loc=0.0, scale=sc_m)))
        po_m = _ou_probs(mo_all[ms_l], sc_m[ms_l], lto_all[ms_l], V7_TOTAL_STUDENT_T_DF)
        ll_m = float(-np.mean(y_ou * np.log(po_m) + (1.0 - y_ou) * np.log(1.0 - po_m)))
        base_nll = float(
            -np.mean(t_dist.logpdf(yo_all - mo_all, df=V7_TOTAL_STUDENT_T_DF, loc=0.0, scale=base_sc_oof))
        )
        print(f"  mult={cand_m:.3f} | NLL={nll_m:.5f} | OU_LL={ll_m:.5f}")
        if nll_m <= base_nll + 0.0035 and ll_m < best_score:
            best_score = ll_m
            best_mult = cand_m

    print(
        f"[fit] Selected hetero scale: b0={b0:.6f}, b_ew={b_ew:.6f}, b_pace={b_pace:.6f}, "
        f"b_par3={b_par3:.6f}, mult={best_mult:.4f}"
    )

    # Final artifact fit on all 2022..2025 with recency decay
    w_all = V7_TOTAL_SEASON_DECAY ** (2025 - seas_arr)
    med_all, sc_all, coef_all, inter_all = _fit_ridge_imputer(X_fit, y_arr - anc_arr, w_all, alpha=alpha_val)
    hgb_trees_all = None
    if is_v71:
        Xi_all = np.where(np.isnan(X_fit), med_all[None, :], X_fit)
        mu_r_all = anc_arr + inter_all + ((Xi_all - med_all[None, :]) / sc_all[None, :]) @ coef_all
        hgb_all = _fit_hgb_residual(X_fit, y_arr - mu_r_all, w_all)
        hgb_trees_all = export_hgb_trees(hgb_all)
        mu_f_all = mu_r_all + hgb_w * predict_hgb_trees_batch(hgb_trees_all, X_fit)
        m25 = seas_arr == 2025
        shift_all = float(np.mean(y_arr[m25] - mu_f_all[m25])) - float(np.mean(y_arr - mu_f_all))
        inter_all += shift_all
        print(
            f"[fit] v7.1 trailing-season (2025) bias shift={shift_all:+.4f}, trees={len(hgb_trees_all['trees'])}"
        )

        # Calibrate scale_base on 2023-2025 OOF pace_ew scaling
        anc_oof = np.concatenate([anc_arr[seas_arr == s] for s in (2023, 2024, 2025)])
        pace_oof = np.sqrt(np.maximum(anc_oof, 90.0) / 142.0)
        best_base = 18.2
        best_roi = -999.0
        for sb in (17.5, 18.0, 18.2, 18.5, 19.0):
            sc_cand = np.clip(sb * pace_oof * (1.0 + 0.30 * ewo_all), 10.0, 30.0)
            po_c = _ou_probs(mo_all[ms_l], sc_cand[ms_l], lto_all[ms_l], V7_TOTAL_STUDENT_T_DF)
            ll_c = float(-np.mean(y_ou * np.log(po_c) + (1.0 - y_ou) * np.log(1.0 - po_c)))
            ea_c = np.abs(po_c - 0.5)
            bm7 = ea_c >= 0.070
            win7 = (po_c[bm7] > 0.5) == (y_ou[bm7] == 1)
            ask7 = float(np.sum(np.where(win7, 1.0 / 0.51 - 1.0, -1.0))) if bm7.any() else -999.0
            bm5 = (ea_c >= 0.050) & (ea_c < 0.120)
            win5 = (po_c[bm5] > 0.5) == (y_ou[bm5] == 1)
            ask5 = float(np.sum(np.where(win5, 1.0 / 0.51 - 1.0, -1.0))) if bm5.any() else -999.0
            print(
                f"  [v7.1 scale_base={sb:.1f}] OU_LL={ll_c:.5f} | 5-12% WR={100 * np.mean(win5):.2f}% Ask={ask5:+.1f}u | "
                f"7%+ WR={100 * np.mean(win7):.2f}% Ask={ask7:+.1f}u"
            )
            if ll_c <= 0.7010 and (ask7 + ask5) > best_roi:
                best_roi = ask7 + ask5
                best_base = sb
        scale_mode_val = "pace_ew"
        scale_base_val = best_base
        scale_mult_val = 1.0
        min_edge_val, max_edge_val = 0.06, 0.14
    else:
        scale_mode_val = "exp"
        scale_base_val = 18.2
        scale_mult_val = best_mult
        min_edge_val, max_edge_val = 0.05, 0.12

    art_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_version": model_ver,
        "schema_version": 2 if is_v71 else 1,
        "trained_seasons": list(FIT_SEASONS),
        "n_training_games": len(fit_df),
        "ridge_alpha": alpha_val,
        "season_decay": V7_TOTAL_SEASON_DECAY,
        "student_t_df": V7_TOTAL_STUDENT_T_DF,
        "scale_b0": b0,
        "scale_b_ew": b_ew,
        "scale_b_pace": b_pace,
        "scale_b_par3": b_par3,
        "scale_multiplier": scale_mult_val,
        "scale_mode": scale_mode_val,
        "scale_base": scale_base_val,
        "scale_ew_linear": 0.30,
        "early_prior_anchor": is_v71,
        "hgb_weight": hgb_w,
        "hgb_trees": hgb_trees_all,
        "min_edge": min_edge_val,
        "max_edge": max_edge_val,
        "base_units": 1.0,
        "max_units": 2.0,
        "dynamic_sizing_enabled": True,
        "feature_names": list(V7_TOTAL_FEATURE_NAMES),
        "feature_means": [round(float(x), 8) for x in med_all],
        "feature_scales": [round(float(x), 8) for x in sc_all],
        "ridge_weights": [round(float(x), 8) for x in coef_all],
        "intercept": round(float(inter_all), 8),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "oof_summary": oof_summary,
    }
    payload["artifact_hash"] = artifact_hash(payload)
    art_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    load_verified_artifact(art_path)
    (out_dir / "fit_report.json").write_text(
        json.dumps({k: v for k, v in payload.items() if k != "hgb_trees"}, indent=2), encoding="utf-8"
    )
    print(f"[fit] Wrote verified artifact: {art_path} (hash={payload['artifact_hash'][:12]})")
    return 0


def _load_season_2026_raw_games() -> tuple[list[GameRecord], dict[str, GameStats]]:
    """Load strictly 2025-26 completed scoreboard games (< 2026-07-01, never >= 2026-07-01)."""
    games: list[GameRecord] = []
    stats_out: dict[str, GameStats] = {}
    seen_ids: set[str] = set()
    for folder in sorted(LIVE_RAW_ROOT.iterdir()):
        if not folder.is_dir() or folder.name < "2025-07-01" or folder.name >= lc.LOCK_DATE_MIN:
            continue
        p = folder / "scores_ncaab.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for ev_raw in d.get("events") or []:
            start_utc = str(ev_raw.get("date") or "")
            if not start_utc:
                continue
            gd = lc.et_day(start_utc)
            if lc.is_locked(None, gd):
                continue
            comp = (ev_raw.get("competitions") or [{}])[0]
            st = (comp.get("status") or {}).get("type") or {}
            if not st.get("completed"):
                continue
            comps = comp.get("competitors") or []
            home = next((c for c in comps if c.get("homeAway") == "home"), None)
            away = next((c for c in comps if c.get("homeAway") == "away"), None)
            if home is None or away is None:
                continue
            try:
                hs = int(float(str(home["score"])))
                aw = int(float(str(away["score"])))
            except (KeyError, TypeError, ValueError):
                continue
            eid = str(ev_raw["id"])
            hname = str((home.get("team") or {}).get("displayName") or "")
            aname = str((away.get("team") or {}).get("displayName") or "")
            if not hname or not aname:
                continue
            sides: dict[str, TeamGameStats] = {}
            for c in comps:
                parsed = _parse_competitor(c)
                if parsed is not None and c.get("homeAway") in ("home", "away"):
                    sides[str(c["homeAway"])] = parsed
            if "home" in sides and "away" in sides:
                stats_out.setdefault(
                    eid,
                    GameStats(
                        event_id=eid,
                        home=sides["home"],
                        away=sides["away"],
                        conference_game=bool(comp.get("conferenceCompetition", False)),
                        neutral_site=bool(comp.get("neutralSite", False)),
                    ),
                )
            if eid in seen_ids:
                continue
            seen_ids.add(eid)
            games.append(
                GameRecord(
                    event_id=eid,
                    event_start_utc=start_utc,
                    league="NCAAB",
                    away_team=aname,
                    home_team=hname,
                    away_score=aw,
                    home_score=hs,
                    season_year=HOLDOUT_SEASON,
                )
            )
    games.sort(key=lambda g: (g.start, g.event_id))
    return games, stats_out


def cmd_evaluate(variant: str = "v7") -> int:
    is_v71 = variant == "v7.1"
    out_dir = REPO / "outputs" / "ncaab" / ("total_v7_1" if is_v71 else "total_v7")
    art_path = V7_1_TOTAL_ARTIFACT_PATH if is_v71 else V7_TOTAL_ARTIFACT_PATH
    out_dir.mkdir(parents=True, exist_ok=True)
    RAW_EMPTY.mkdir(parents=True, exist_ok=True)
    if not art_path.exists():
        raise FileNotFoundError(f"Missing frozen artifact {art_path}; run `fit --variant {variant}` first.")

    arc = load_archive()
    games_26, stats_26 = _load_season_2026_raw_games()
    all_games_up_to_26 = [g for g in arc.games if int(g.season_year or 0) <= 2025] + games_26

    art_loaded = load_verified_artifact(art_path)
    model_v7 = NCAABTotalModelV7.from_artifact(
        art_loaded,
        stats_root=RAW_EMPTY,
        boxscores_roots=[DEFAULT_BOXSCORES_ROOT, EXT_BOXES],
        player_boxes_roots=[DEFAULT_PLAYER_BOXES_ROOT, EXT_PBOXES],
    )
    model_v7.model_artifact_hash = str(art_loaded["artifact_hash"])
    model_v7._feeds._stats_by_event.update(stats_26)
    model_v7._feeds._stats_loaded = True

    cache_eval = SPREAD_V8_OUT / "cache_feeds_2025_2026.pkl"
    if not model_v7._feeds.load_cache(cache_eval):
        print("[eval] Indexing 2024-2026 box & player feeds strictly < 2026-07-01...")
        model_v7._feeds.ensure_day_boxes("2024-07-01", lc.LOCK_DATE_MIN)
        model_v7._feeds.save_cache(cache_eval)
        model_v7._feeds._cache_locked = True
    else:
        model_v7._feeds._cache_locked = True
        print(f"[eval] Reused sealed 2025-26 feed cache: {cache_eval}")

    # Load incumbent v6 and shadow v6.1 strictly on sealed <=2026-07-01 feeds (archive + pre-2026-07-01 stats)
    v6_art = load_verified_artifact(V6_TOTAL_ARTIFACT_PATH)
    model_v6 = NCAABTotalModelV6.from_artifact(
        v6_art,
        stats_root=RAW_EMPTY,
        boxscore_root=DEFAULT_BOXSCORES_ROOT,
    )
    if model_v6._stats is not None:
        model_v6._stats._by_event = {**arc.stats, **stats_26}
        model_v6._stats._merged = False
    model_v6_1 = ncaab_total_v6_1_model()
    model_v6_1.base._stats = model_v6._stats

    lib26 = pd.read_parquet(LIBRARY_PATH)
    lib26 = lib26[lib26["season"] == HOLDOUT_SEASON].copy()
    lib26["event_id"] = lib26["event_id"].astype(str)
    line_map = dict(zip(lib26["event_id"], lib26["line_total"].astype(float)))
    open_map = dict(zip(lib26["event_id"], lib26["open_total"].astype(float)))
    served_lib_map = dict(zip(lib26["event_id"], lib26["served_mu_total"].astype(float)))
    served_lib_sc_map = dict(zip(lib26["event_id"], lib26["served_scale_total"].astype(float)))
    nmin_map = dict(zip(lib26["event_id"], lib26["n_min"].astype(float)))

    upcoming_26 = [
        UpcomingGame(
            event_id=g.event_id,
            event_start_utc=g.event_start_utc,
            away_team=g.away_team,
            home_team=g.home_team,
            league="NCAAB",
            neutral_site=bool(stats_26[g.event_id].neutral_site) if g.event_id in stats_26 else False,
            total_line=line_map.get(g.event_id) if pd.notna(line_map.get(g.event_id)) else None,
        )
        for g in games_26
    ]
    by_day_up: dict[str, list[UpcomingGame]] = defaultdict(list)
    by_day_games: dict[str, list[GameRecord]] = defaultdict(list)
    for u in upcoming_26:
        by_day_up[lc.et_day(u.event_start_utc)].append(u)
    for g in games_26:
        by_day_games[lc.et_day(g.event_start_utc)].append(g)

    print(f"[eval] Extracting v7 features across {len(upcoming_26)} 2025-26 games...")
    feats_26 = model_v7.extract_features(games_26, upcoming_26)

    # Replay live v6 & v6.1 day by day (fast ~2s!)
    print("[eval] Replaying v6 & v6.1 day-by-day across 2025-26...")
    v6_preds_by_id: dict[str, Any] = {}
    v61_preds_by_id: dict[str, Any] = {}
    hist_accum: list[GameRecord] = [g for g in arc.games if int(g.season_year or 0) <= 2025]
    for d in sorted(by_day_up):
        up_d = by_day_up[d]
        for p in model_v6.predict_totals(hist_accum, up_d):
            v6_preds_by_id[str(p.event_id)] = p
        for p in model_v6_1.predict_totals(hist_accum, up_d):
            v61_preds_by_id[str(p.event_id)] = p
        hist_accum.extend(by_day_games[d])

    # Live predict_totals parity gate for candidate on 5 sampled dates across 2025-26
    sample_days = sorted(by_day_up.keys())[::30][:5]
    max_par_diff = 0.0
    par_checked = 0
    for d in sample_days:
        up_d = by_day_up[d]
        hist_d = [g for g in all_games_up_to_26 if lc.et_day(g.event_start_utc) < d]
        for p in model_v7.predict_totals(hist_d, up_d):
            eid = str(p.event_id)
            pack = feats_26.get(eid)
            if pack is None:
                continue
            anc, x_raw, ew, par3_s, _ = pack
            mu_ex, _, _ = model_v7.predict_mu_and_scale(anc, x_raw, ew, par3_s)
            max_par_diff = max(max_par_diff, abs(float(p.inference_inputs["mean"]) - mu_ex))
            par_checked += 1
    assert max_par_diff < 0.05, f"Parity check failed: {max_par_diff}"
    print(
        f"[eval] Parity gate PASSED across {par_checked} games on {len(sample_days)} days (max diff={max_par_diff:.5f})"
    )

    # Build full head-to-head replay rows across ALL identical D1-vs-D1 2025-26 games
    replay_rows = []
    for g in games_26:
        pack = feats_26.get(g.event_id)
        p6 = v6_preds_by_id.get(g.event_id)
        p61 = v61_preds_by_id.get(g.event_id)
        if pack is None or p6 is None or p61 is None:
            continue
        anc, x_raw, ew, par3_s, n_min = pack
        v7_mu, _, v7_sc = model_v7.predict_mu_and_scale(anc, x_raw, ew, par3_s)

        lt_v = line_map.get(g.event_id, float("nan"))
        actual = float(g.home_score + g.away_score)

        v6_mu = float(p6.inference_inputs["mean"])
        v6_sc = float(p6.inference_inputs["sd"])
        v61_mu = float(p61.inference_inputs["mean"])
        v61_sc = float(p61.inference_inputs.get("ou_sd", p61.inference_inputs["sd"]))

        v6_p_over = v61_p_over = v7_p_over = float("nan")
        if not np.isnan(lt_v):
            v6_p_over = float(_ou_probs(np.array([v6_mu]), np.array([v6_sc]), np.array([lt_v]), None)[0])
            v61_p_over = float(_ou_probs(np.array([v61_mu]), np.array([v61_sc]), np.array([lt_v]), None)[0])
            v7_p_over = float(
                _ou_probs(np.array([v7_mu]), np.array([v7_sc]), np.array([lt_v]), model_v7.student_t_df)[0]
            )

        replay_rows.append(
            {
                "event_id": g.event_id,
                "game_date": lc.et_day(g.event_start_utc),
                "away_team": g.away_team,
                "home_team": g.home_team,
                "neutral": bool(stats_26[g.event_id].neutral_site) if g.event_id in stats_26 else False,
                "n_min": nmin_map.get(g.event_id, float(n_min)),
                "away_score": g.away_score,
                "home_score": g.home_score,
                "actual_total": actual,
                "line_total": lt_v,
                "open_total": open_map.get(g.event_id, float("nan")),
                "lib_v6_mu": served_lib_map.get(g.event_id, float("nan")),
                "lib_v6_sc": served_lib_sc_map.get(g.event_id, float("nan")),
                "v6_mu": v6_mu,
                "v6_raw_mu": float(p6.inference_inputs.get("raw_model_mean", v6_mu)),
                "v6_sc": v6_sc,
                "v6_p_over": v6_p_over,
                "v61_mu": v61_mu,
                "v61_sc": v61_sc,
                "v61_p_over": v61_p_over,
                "v7_anchor": anc,
                "v7_mu": v7_mu,
                "v7_sc": v7_sc,
                "v7_p_over": v7_p_over,
            }
        )

    rep = pd.DataFrame(replay_rows)
    rep.to_parquet(out_dir / "replay_2025_26.parquet", index=False)

    # Reproduction gate: live v6 vs library.parquet served_mu_total on 2026
    m_lib = rep["lib_v6_mu"].notna()
    repro_diff = (rep.loc[m_lib, "v6_mu"] - rep.loc[m_lib, "lib_v6_mu"]).abs()
    print(
        f"[eval] Reproduction Gate vs library.parquet 2026 (n={m_lib.sum()}): "
        f"v6_mu MAD vs lib={repro_diff.mean():.4f} pts"
    )

    y = rep["actual_total"].to_numpy(float)
    mu6 = rep["v6_mu"].to_numpy(float)
    sc6 = rep["v6_sc"].to_numpy(float)
    mu61 = rep["v61_mu"].to_numpy(float)
    sc61 = rep["v61_sc"].to_numpy(float)
    mu7 = rep["v7_mu"].to_numpy(float)
    sc7 = rep["v7_sc"].to_numpy(float)
    lt = rep["line_total"].to_numpy(float)
    dates = rep["game_date"].to_numpy(str)

    ov6 = _total_metrics(y, mu6, sc6, None, lt)
    ov61 = _total_metrics(y, mu61, sc61, None, lt)
    ov7 = _total_metrics(y, mu7, sc7, model_v7.student_t_df, lt)
    ci_v6 = _date_cluster_delta_ci(dates, y, mu6, mu7, sc6, sc7, None, model_v7.student_t_df, lt)
    ci_v61 = _date_cluster_delta_ci(dates, y, mu61, mu7, sc61, sc7, None, model_v7.student_t_df, lt)

    ml = ~np.isnan(lt)
    line_rmse = float(np.sqrt(np.mean((y[ml] - lt[ml]) ** 2)))
    line_mae = float(np.mean(np.abs(y[ml] - lt[ml])))

    # Regime & window breakdown (3/5/7/15/30 active slate days + Early/Mature + Monthly)
    all_dates = sorted(set(dates))
    last_d = max(all_dates)
    windows: dict[str, Any] = {}
    regimes: dict[str, Any] = {}
    masks: dict[str, np.ndarray] = {
        "All D1-vs-D1": np.ones(len(rep), dtype=bool),
        "Lined Games": ~np.isnan(lt),
        "Early (n_min < 8)": rep["n_min"].to_numpy(float) < 8,
        "Mature (n_min >= 8)": rep["n_min"].to_numpy(float) >= 8,
        "Neutral Site": rep["neutral"].to_numpy(bool),
        "Home/Away": ~rep["neutral"].to_numpy(bool),
    }
    for m_str in sorted({str(d)[:7] for d in dates}):
        masks[f"Month {m_str}"] = np.char.startswith(dates.astype(str), m_str)
    for k_days in (3, 5, 7, 15, 30):
        cut = set(all_dates[-k_days:])
        wm = np.array([d in cut for d in dates], dtype=bool)
        windows[f"Last {k_days} active days"] = {
            "v6": _total_metrics(y[wm], mu6[wm], sc6[wm], None, lt[wm]),
            "v6_1": _total_metrics(y[wm], mu61[wm], sc61[wm], None, lt[wm]),
            "v7": _total_metrics(y[wm], mu7[wm], sc7[wm], model_v7.student_t_df, lt[wm]),
        }
    for rname, rmask in masks.items():
        if not rmask.any():
            continue
        regimes[rname] = {
            "v6": _total_metrics(y[rmask], mu6[rmask], sc6[rmask], None, lt[rmask]),
            "v6_1": _total_metrics(y[rmask], mu61[rmask], sc61[rmask], None, lt[rmask]),
            "v7": _total_metrics(y[rmask], mu7[rmask], sc7[rmask], model_v7.student_t_df, lt[rmask]),
        }

    summary = {
        "artifact_hash": model_v7.model_artifact_hash,
        "reproduction_v6_vs_lib_mad": float(repro_diff.mean()),
        "parity_max_diff": float(max_par_diff),
        "last_date": last_d,
        "line_benchmark": {"n": int(ml.sum()), "rmse": line_rmse, "mae": line_mae},
        "v6": ov6,
        "v6_1": ov61,
        "v7": ov7,
        "bootstrap_vs_v6": ci_v6,
        "bootstrap_vs_v61": ci_v61,
        "windows": windows,
        "regimes": regimes,
    }
    (out_dir / "eval_summary_2025_26.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        f"# NCAAB Total {variant} Holdout Replay Report (2025-26, Locked Holdout)",
        "",
        f"- **Artifact:** `{art_path.relative_to(REPO)}` (`hash={model_v7.model_artifact_hash}`)",
        f"- **Reproduction Gate:** `NCAABTotalModelV6` vs `library.parquet` `served_mu_total` (n={m_lib.sum()}): MAD `{repro_diff.mean():.4f}` pts",
        f"- **Live Code Parity:** `predict_totals` vs `predict_mu_and_scale` across {par_checked} games: max diff `{max_par_diff:.5f}` pts",
        f"- **Replay Scope:** `{len(rep)}` identical D1-vs-D1 2025-26 games (`{ml.sum()}` lined; closing total line RMSE `{line_rmse:.4f}`, MAE `{line_mae:.4f}`)",
        "",
        f"## Head-to-Head Replay Summary (`v6` Incumbent vs `v6.1` Shadow vs `{variant}` Challenger)",
        "",
        f"| Metric | ncaab-total-v6 | ncaab-total-v6.1 | {model_v7.version} | Delta ({variant} - v6) | 95% Date-Cluster CI ({variant} vs v6) |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        f"| Total RMSE | {ov6['rmse']:.4f} | {ov61['rmse']:.4f} | **{ov7['rmse']:.4f}** | **{ov7['rmse'] - ov6['rmse']:+.4f}** | gain `[{ci_v6['rmse_gain']['ci95'][0]:+.4f}, {ci_v6['rmse_gain']['ci95'][1]:+.4f}]` (p={ci_v6['rmse_gain']['p_one_sided']:.4g}) |",
        f"| Total MAE | {ov6['mae']:.4f} | {ov61['mae']:.4f} | **{ov7['mae']:.4f}** | **{ov7['mae'] - ov6['mae']:+.4f}** | gain `[{ci_v6['mae_gain']['ci95'][0]:+.4f}, {ci_v6['mae_gain']['ci95'][1]:+.4f}]` (p={ci_v6['mae_gain']['p_one_sided']:.4g}) |",
        f"| Mean Bias | {ov6['bias']:+.3f} | {ov61['bias']:+.3f} | **{ov7['bias']:+.3f}** | **{abs(ov7['bias']) - abs(ov6['bias']):+.3f} |bias|** | — |",
        f"| Total Density NLL | {ov6['total_nll']:.5f} | {ov61['total_nll']:.5f} | **{ov7['total_nll']:.5f}** | **{ov7['total_nll'] - ov6['total_nll']:+.5f}** | gain `[{ci_v6['nll_gain']['ci95'][0]:+.5f}, {ci_v6['nll_gain']['ci95'][1]:+.5f}]` |",
        f"| O/U Log-Loss | {ov6['ou_logloss']:.5f} | {ov61['ou_logloss']:.5f} | **{ov7['ou_logloss']:.5f}** | **{ov7['ou_logloss'] - ov6['ou_logloss']:+.5f}** | gain `[{ci_v6['ou_logloss_gain']['ci95'][0]:+.5f}, {ci_v6['ou_logloss_gain']['ci95'][1]:+.5f}]` |",
        f"| O/U Brier | {ov6['ou_brier']:.5f} | {ov61['ou_brier']:.5f} | **{ov7['ou_brier']:.5f}** | **{ov7['ou_brier'] - ov6['ou_brier']:+.5f}** | gain `[{ci_v6['ou_brier_gain']['ci95'][0]:+.5f}, {ci_v6['ou_brier_gain']['ci95'][1]:+.5f}]` |",
        f"| O/U WR (`>= 3.5%`) | {ov6['hit_edge_35'] * 100:.2f}% (n={ov6['n_edge_35']}) | {ov61['hit_edge_35'] * 100:.2f}% (n={ov61['n_edge_35']}) | **{ov7['hit_edge_35'] * 100:.2f}%** (n={ov7['n_edge_35']}) | **{(ov7['hit_edge_35'] - ov6['hit_edge_35']) * 100:+.2f}%** | — |",
        f"| O/U WR (`>= 5.0%`) | {ov6['hit_edge_50'] * 100:.2f}% (n={ov6['n_edge_50']}) | {ov61['hit_edge_50'] * 100:.2f}% (n={ov61['n_edge_50']}) | **{ov7['hit_edge_50'] * 100:.2f}%** (n={ov7['n_edge_50']}) | **{(ov7['hit_edge_50'] - ov6['hit_edge_50']) * 100:+.2f}%** | — |",
        f"| O/U WR (`[5.0%, 12.0%)`) | {ov6['hit_band_5_12'] * 100:.2f}% (n={ov6['n_band_5_12']}) | {ov61['hit_band_5_12'] * 100:.2f}% (n={ov61['n_band_5_12']}) | **{ov7['hit_band_5_12'] * 100:.2f}%** (n={ov7['n_band_5_12']}) | **{(ov7['hit_band_5_12'] - ov6['hit_band_5_12']) * 100:+.2f}%** | — |",
        f"| O/U WR (`>= 7.0%`) | {ov6['hit_edge_70'] * 100:.2f}% (n={ov6['n_edge_70']}) | {ov61['hit_edge_70'] * 100:.2f}% (n={ov61['n_edge_70']}) | **{ov7['hit_edge_70'] * 100:.2f}%** (n={ov7['n_edge_70']}) | **{(ov7['hit_edge_70'] - ov6['hit_edge_70']) * 100:+.2f}%** | — |",
        f"| O/U WR (`[7.0%, 15.0%)`) | {ov6['hit_band_7_15'] * 100:.2f}% (n={ov6['n_band_7_15']}) | {ov61['hit_band_7_15'] * 100:.2f}% (n={ov61['n_band_7_15']}) | **{ov7['hit_band_7_15'] * 100:.2f}%** (n={ov7['n_band_7_15']}) | **{(ov7['hit_band_7_15'] - ov6['hit_band_7_15']) * 100:+.2f}%** | — |",
        "",
        "## Polymarket Simulated Execution (Flat 1U, Ask/Maker/Taker in Cents & %)",
        "",
        "| Band & Model | Bets | WR | Maker 49c | Fair 50c | Ask 51c | Taker 52.75c |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for bl, bk in (
        ("`>= 3.5%`", "edge_35"),
        ("`>= 5.0%`", "edge_50"),
        ("`[5.0%, 12.0%)`", "band_5_12"),
        ("`>= 7.0%`", "edge_70"),
        ("`[7.0%, 15.0%)`", "band_7_15"),
    ):
        for mname, mv in (("v6", ov6), ("v6.1", ov61), (variant, ov7)):
            md.append(
                f"| {bl} {mname} | {mv[f'n_{bk}']} | {mv[f'hit_{bk}'] * 100:.2f}% | "
                f"{mv[f'pnl_maker_49c_{bk}']:+.1f}u ({mv[f'roi_maker_49c_{bk}']:+.2f}%) | "
                f"{mv[f'pnl_fair_50c_{bk}']:+.1f}u ({mv[f'roi_fair_50c_{bk}']:+.2f}%) | "
                f"{mv[f'pnl_ask_51c_{bk}']:+.1f}u ({mv[f'roi_ask_51c_{bk}']:+.2f}%) | "
                f"{mv[f'pnl_taker_{bk}']:+.1f}u ({mv[f'roi_taker_{bk}']:+.2f}%) |"
            )

    md.extend(
        [
            "",
            "## Recent Active Slate Windows & Regimes (Same 2025-26 Games)",
            "",
            f"| Window / Regime | Games | v6 RMSE | v6.1 RMSE | {variant} RMSE | v6 O/U Brier | {variant} O/U Brier | v6 WR>=5% | {variant} WR>=5% |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for src in (windows, regimes):
        for rname, rv in src.items():
            r6, r61, r7 = rv["v6"], rv["v6_1"], rv["v7"]
            md.append(
                f"| {rname} | {r7['n']} | {r6['rmse']:.4f} | {r61['rmse']:.4f} | {r7['rmse']:.4f} | "
                f"{r6['ou_brier']:.5f} | {r7['ou_brier']:.5f} | "
                f"{r6['hit_edge_50'] * 100:.2f}% | {r7['hit_edge_50'] * 100:.2f}% |"
            )

    (out_dir / "EVAL_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[eval] Report saved to {out_dir / 'EVAL_REPORT.md'}")
    print("\n".join(md))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("fit", "evaluate"))
    ap.add_argument("--variant", choices=("v7", "v7.1"), default="v7.1")
    args = ap.parse_args(argv)
    return cmd_fit(args.variant) if args.stage == "fit" else cmd_evaluate(args.variant)


if __name__ == "__main__":
    raise SystemExit(main())
