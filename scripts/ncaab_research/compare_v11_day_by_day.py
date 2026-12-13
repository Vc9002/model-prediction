"""Day-by-day & game-by-game comparison: NCAAB v11 vs v10, v9, v8, v7, v6 (2023-2026 OOF).

Strictly paired on identical games and ET game dates in seasons 2023-2026 (< 2026-07-01);
zero 2026-27 games are read (respecting active A3/A4/A5/A6 sealed tests).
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
import pandas as pd
import xgboost as xgb
from scipy.stats import norm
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

import build_v11_artifacts as b11
import eval_total_v9 as tv
import search_v10_261208 as s10

from model_prediction.models.ncaab_v7_serving import load_archive

OUT_DIR = REPO / "outputs" / "ncaab" / "v11_overhaul"
SEED = 20261212


def _team_lookup() -> dict[str, tuple[str, str]]:
    arch = load_archive()
    out = {str(g.event_id): (str(g.away_team), str(g.home_team)) for g in arch.games}
    hist_path = REPO / "data" / "historical" / "ncaab_games_all.jsonl"
    if hist_path.exists():
        with hist_path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if str(row.get("event_start_utc", ""))[:10] < "2026-07-01":
                    out[str(row["event_id"])] = (str(row["away_team"]), str(row["home_team"]))
    return out


def _cover_probs_student_t(
    mean: np.ndarray, scale: np.ndarray, line: np.ndarray, df: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    half = np.isclose(np.abs(line * 2.0) % 2.0, 1.0, atol=1e-6)
    lo = np.where(half, line, line - 0.5)
    hi = np.where(half, line, line + 0.5)
    p_away = t_dist.cdf((lo - mean) / scale, df=df)
    p_home = 1.0 - t_dist.cdf((hi - mean) / scale, df=df)
    denom = np.clip(p_home + p_away, 1e-12, None)
    return p_home / denom, p_away / denom


def _ou_probs_student_t(
    mean: np.ndarray, scale: np.ndarray, line: np.ndarray, df: float
) -> tuple[np.ndarray, np.ndarray]:
    half = np.isclose(np.abs(line * 2.0) % 2.0, 1.0, atol=1e-6)
    lo = np.where(half, line, line - 0.5)
    hi = np.where(half, line, line + 0.5)
    p_under = t_dist.cdf((lo - mean) / scale, df=df)
    p_over = 1.0 - t_dist.cdf((hi - mean) / scale, df=df)
    denom = np.clip(p_over + p_under, 1e-12, None)
    return p_over / denom, p_under / denom


def _ou_probs_normal(mean: np.ndarray, sd: np.ndarray, line: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    half = np.isclose(np.abs(line * 2.0) % 2.0, 1.0, atol=1e-6)
    lo = np.where(half, line, line - 0.5)
    hi = np.where(half, line, line + 0.5)
    p_under = norm.cdf((lo - mean) / sd)
    p_over = 1.0 - norm.cdf((hi - mean) / sd)
    denom = np.clip(p_over + p_under, 1e-12, None)
    return p_over / denom, p_under / denom


def _metrics_with_edge(p: np.ndarray, err: np.ndarray, y_bin: np.ndarray) -> dict[str, Any]:
    pm = np.clip(p, 1e-6, 1.0 - 1e-6)
    ll = float(-np.mean(y_bin * np.log(pm) + (1.0 - y_bin) * np.log(1.0 - pm)))
    br = float(np.mean((pm - y_bin) ** 2))
    hit = 100.0 * float(np.mean((pm >= 0.5) == (y_bin > 0.5)))
    slope = float(np.cov(pm, y_bin)[0, 1] / max(float(np.var(pm)), 1e-9))
    e35 = np.abs(pm - 0.5) >= 0.035
    hit_e35 = 100.0 * float(np.mean(((pm >= 0.5) == (y_bin > 0.5))[e35])) if e35.any() else 0.0
    bet_vig = np.maximum(pm, 1.0 - pm) > 0.524
    win_pick = (pm >= 0.5) == (y_bin > 0.5)
    pnl = np.where(win_pick, (1.0 - 0.524) / 0.524, -1.0)
    u = float(pnl[bet_vig].sum()) if bet_vig.any() else 0.0
    roi = 100.0 * u / max(int(bet_vig.sum()), 1)
    return {
        "n": len(y_bin),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "logloss": ll,
        "brier": br,
        "hit_pct": hit,
        "cal_slope": slope,
        "n_e35": int(e35.sum()),
        "hit_e35_pct": hit_e35,
        "bets_524": int(bet_vig.sum()),
        "units_524": u,
        "roi_524": roi,
    }


def _compute_spread_v11_oof() -> pd.DataFrame:
    art = json.loads(
        (REPO / "config" / "models" / "research" / "ncaab-spread-v11.json").read_text(encoding="utf-8")
    )
    m = pd.read_parquet(REPO / "outputs" / "ncaab" / "spread_v9" / "features_2022_2026.parquet")
    f_cols = [c for c in m.columns if c.startswith("f_")]
    y = m["y"].to_numpy(float)
    line = m["line_spread_home"].to_numpy(float)
    base = m["v7_mean"].to_numpy(float)
    n_min = m["n_min"].to_numpy(float)
    neut = m["neutral"].astype(float).to_numpy()
    season = m["season"].to_numpy(int)
    sc_ref = m["v7_scale"].to_numpy(float)
    x_core = m[f_cols].to_numpy(float)

    mf = np.copy(base)
    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        xa, med1, mu1, sd1 = b11._impute_std_fit(x_core[tr])
        xb = b11._impute_std_apply(x_core[te], med1, mu1, sd1)
        xb_neg = b11._impute_std_apply(-x_core[te], med1, mu1, sd1)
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
        mf[te] = base[te] + 0.60 * pr_r + 0.40 * pr_x

    X2 = np.column_stack(
        [line, np.abs(line), mf - line, base - line, np.abs(mf - line), n_min, neut, sc_ref, x_core]
    )
    X2_neg = np.column_stack(
        [-line, np.abs(line), -(mf - line), -(base - line), np.abs(mf - line), n_min, neut, sc_ref, -x_core]
    )
    pred2 = np.full(len(y), np.nan)
    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        res_tr = np.clip((y - line)[tr], -25.0, 25.0)
        xa, med2, mu2, sd2 = b11._impute_std_fit(X2[tr])
        xb = b11._impute_std_apply(X2[te], med2, mu2, sd2)
        xb_neg = b11._impute_std_apply(X2_neg[te], med2, mu2, sd2)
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
        ).fit(X2[tr], res_tr)
        m_h = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=300,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(xa, res_tr)
        r_te = 0.5 * (m_r.predict(xb) - m_r.predict(xb_neg))
        x_te = 0.5 * (m_x.predict(X2[te]) - m_x.predict(X2_neg[te]))
        h_te = 0.5 * (m_h.predict(xb) - m_h.predict(xb_neg))
        pred2[te] = line[te] + 0.45 * r_te + 0.35 * x_te + 0.20 * h_te

    v11_df = pd.DataFrame(
        {
            "event_id": m["event_id"].astype(str),
            "v11_raw_mu": mf,
            "v11L_mu": pred2,
            "v11L_sc": np.maximum(float(art["line_scale"]["multipliers"][0]) * sc_ref, 3.0),
        }
    )
    v10 = pd.read_csv(REPO / "outputs" / "ncaab" / "v10_overhaul" / "spread_game_by_game_2023_2026.csv")
    v10["event_id"] = v10["event_id"].astype(str)
    oof = pd.read_parquet(REPO / "outputs" / "ncaab" / "spread_v9" / "oof_2023_2026.parquet")
    oof["event_id"] = oof["event_id"].astype(str)
    merged = oof.merge(v11_df, on="event_id", how="inner").merge(
        v10[["event_id", "v10L_mu", "v10L_p_home", "v10_raw_mu"]], on="event_id", how="inner"
    )
    return merged


def _compute_total_v11_oof() -> pd.DataFrame:
    art = json.loads(
        (REPO / "config" / "models" / "research" / "ncaab-total-v11.json").read_text(encoding="utf-8")
    )
    data = s10.load("total", 2026)
    df = data["df"]
    f_cols = [c for c in df.columns if c.startswith("alt_") and c != "alt_anchor"]
    y = df["y"].to_numpy(float)
    line = df["line_total"].to_numpy(float)
    base = df["alt_anchor"].to_numpy(float)
    n_min = df["n_min"].to_numpy(float)
    neut = df["neutral"].astype(float).to_numpy()
    season = df["season"].to_numpy(int)
    dates = df["game_date"].astype(str).to_numpy()
    x_core = df[f_cols].to_numpy(float)

    mf_notrack = np.copy(base)
    for s in (2023, 2024, 2025, 2026):
        tr, te = season < s, season == s
        xa, med1, mu1, sd1 = b11._impute_std_fit(x_core[tr])
        xb = b11._impute_std_apply(x_core[te], med1, mu1, sd1)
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

    lvl = tv.tracker_levels(season, dates, y - mf_notrack, float(art.get("tracker_k", 400.0)))
    mf = mf_notrack + np.where(np.isin(season, (2023, 2024, 2025, 2026)), lvl, 0.0)
    X2 = np.column_stack(
        [line, np.abs(line), mf - line, base - line, np.abs(mf - line), n_min, neut, np.zeros_like(y), x_core]
    )
    pred2 = np.full(len(y), np.nan)
    for s in (2023, 2024, 2025, 2026):
        tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
        te = (season == s) & ~np.isnan(line)
        res_tr = np.clip((y - line)[tr], -25.0, 25.0)
        xa, med2, mu2, sd2 = b11._impute_std_fit(X2[tr])
        xb = b11._impute_std_apply(X2[te], med2, mu2, sd2)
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
        ).fit(X2[tr], res_tr)
        m_h = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=300,
            l2_regularization=15.0,
            random_state=SEED,
        ).fit(xa, res_tr)
        pred2[te] = line[te] + 0.45 * m_r.predict(xb) + 0.35 * m_x.predict(X2[te]) + 0.20 * m_h.predict(xb)

    v11_df = pd.DataFrame(
        {
            "event_id": df["event_id"].astype(str),
            "v11_raw_mu": mf,
            "v11_mu": pred2,
            "v11_sc": float(art["scale"]),
        }
    )
    v10 = pd.read_csv(REPO / "outputs" / "ncaab" / "v10_overhaul" / "total_game_by_game_2023_2026.csv")
    v10["event_id"] = v10["event_id"].astype(str)
    oof = pd.read_parquet(REPO / "outputs" / "ncaab" / "total_v9" / "oof_2023_2026.parquet")
    oof["event_id"] = oof["event_id"].astype(str)
    merged = oof.merge(v11_df, on="event_id", how="inner").merge(
        v10[["event_id", "v10_mu", "v10_p_over", "v10_raw_mu"]], on="event_id", how="inner"
    )
    return merged


def run_spread(df: pd.DataFrame, teams: dict[str, tuple[str, str]]) -> dict[str, Any]:
    g = df.sort_values(["game_date", "event_id"]).reset_index(drop=True)
    y_np = g["y"].to_numpy(float)
    l_np = g["line_spread_home"].to_numpy(float)
    no_push = np.abs(y_np - l_np) > 1e-6
    g = g.loc[no_push].reset_index(drop=True)
    y_np = g["y"].to_numpy(float)
    l_np = g["line_spread_home"].to_numpy(float)
    y_cov = (y_np > l_np).astype(float)

    specs = {
        "v7": (g["v7_mean"].to_numpy(float), g["v7_scale"].to_numpy(float), 18.0, None),
        "v8": (
            g["v8_raw"].to_numpy(float),
            g["v8_raw_sc"].to_numpy(float),
            g["v8_raw_df"].to_numpy(float),
            None,
        ),
        "v9L": (g["v9L"].to_numpy(float), g["v9L_sc"].to_numpy(float), g["v9L_df"].to_numpy(float), None),
        "v10L": (g["v10L_mu"].to_numpy(float), None, 18.0, g["v10L_p_home"].to_numpy(float)),
        "v11L": (g["v11L_mu"].to_numpy(float), g["v11L_sc"].to_numpy(float), 18.0, None),
    }

    away_names = [teams.get(eid, ("Away", "Home"))[0] for eid in g["event_id"]]
    home_names = [teams.get(eid, ("Away", "Home"))[1] for eid in g["event_id"]]
    game_tbl = pd.DataFrame(
        {
            "game_date": g["game_date"],
            "season": g["season"].astype(int),
            "event_id": g["event_id"],
            "away_team": away_names,
            "home_team": home_names,
            "neutral": g["neutral"].astype(bool),
            "n_min": g["n_min"].astype(int),
            "line_spread_home": np.round(l_np, 2),
            "actual_margin": np.round(y_np, 1),
            "actual_cover": np.where(y_cov > 0.5, "home", "away"),
            "v11_raw_mu": np.round(g["v11_raw_mu"].to_numpy(float), 3),
        }
    )

    overall: dict[str, Any] = {}
    errs, briers, lls, probs = {}, {}, {}, {}
    for name, (mu, sc, df_t, pre_p) in specs.items():
        err = y_np - mu
        p_h = pre_p if pre_p is not None else _cover_probs_student_t(mu, sc, l_np, df_t)[0]
        p_c = np.clip(p_h, 1e-6, 1.0 - 1e-6)
        br = (p_c - y_cov) ** 2
        ll = -(y_cov * np.log(p_c) + (1.0 - y_cov) * np.log(1.0 - p_c))
        errs[name], briers[name], lls[name], probs[name] = err, br, ll, p_c
        overall[name] = _metrics_with_edge(p_c, err, y_cov)
        game_tbl[f"{name}_mu"] = np.round(mu, 3)
        game_tbl[f"{name}_p_home"] = np.round(p_c, 4)
        game_tbl[f"{name}_pick"] = np.where(p_c >= 0.5, "home", "away")
        game_tbl[f"{name}_correct"] = (p_c >= 0.5) == (y_cov > 0.5)
        game_tbl[f"{name}_abs_err"] = np.round(np.abs(err), 3)
        game_tbl[f"{name}_brier"] = np.round(br, 5)
        game_tbl[f"{name}_ll"] = np.round(ll, 5)

    g_h2h = {}
    for comp in ("v8", "v9L", "v10L", "v7"):
        disagree = (probs["v11L"] >= 0.5) != (probs[comp] >= 0.5)
        n_dis = int(disagree.sum())
        g_h2h[comp] = {
            "abs_err_win_pct": 100.0 * float(np.mean(np.abs(errs["v11L"]) < np.abs(errs[comp]))),
            "brier_win_pct": 100.0 * float(np.mean(briers["v11L"] < briers[comp])),
            "n_disagreements": n_dis,
            "v11_disagree_hit_pct": 100.0
            * float(np.mean(((probs["v11L"] >= 0.5) == (y_cov > 0.5))[disagree]))
            if n_dis
            else 0.0,
            "comp_disagree_hit_pct": 100.0 * float(np.mean(((probs[comp] >= 0.5) == (y_cov > 0.5))[disagree]))
            if n_dis
            else 0.0,
        }

    day_rows = []
    for day_str, idx_grp in g.groupby("game_date", sort=True).groups.items():
        idx = np.asarray(list(idx_grp), dtype=int)
        row: dict[str, Any] = {
            "game_date": day_str,
            "season": int(g["season"].iloc[idx[0]]),
            "n_games": len(idx),
        }
        rmses, brs = {}, {}
        for name in ("v7", "v8", "v9L", "v10L", "v11L"):
            r = float(np.sqrt(np.mean(errs[name][idx] ** 2)))
            b = float(np.mean(briers[name][idx]))
            l_val = float(np.mean(lls[name][idx]))
            h = 100.0 * float(np.mean((probs[name][idx] >= 0.5) == (y_cov[idx] > 0.5)))
            rmses[name], brs[name] = r, b
            row[f"{name}_rmse"] = round(r, 4)
            row[f"{name}_brier"] = round(b, 5)
            row[f"{name}_ll"] = round(l_val, 5)
            row[f"{name}_hit_pct"] = round(h, 2)
        row["rmse_winner"] = min(rmses, key=rmses.__getitem__)
        row["brier_winner"] = min(brs, key=brs.__getitem__)
        day_rows.append(row)

    day_tbl = pd.DataFrame(day_rows)
    game_tbl.to_csv(OUT_DIR / "spread_game_by_game_2023_2026.csv", index=False)
    day_tbl.to_csv(OUT_DIR / "spread_day_by_day_2023_2026.csv", index=False)

    d_h2h = {}
    for comp in ("v8", "v9L", "v10L", "v7"):
        for tag, sub_d in (("all_days", day_tbl), ("days_ge5", day_tbl[day_tbl["n_games"] >= 5])):
            d_h2h.setdefault(comp, {})[tag] = {
                "n_days": len(sub_d),
                "rmse_win_pct": 100.0 * float(np.mean(sub_d["v11L_rmse"] < sub_d[f"{comp}_rmse"])),
                "brier_win_pct": 100.0 * float(np.mean(sub_d["v11L_brier"] < sub_d[f"{comp}_brier"])),
                "ll_win_pct": 100.0 * float(np.mean(sub_d["v11L_ll"] < sub_d[f"{comp}_ll"])),
            }

    return {"overall": overall, "game_h2h": g_h2h, "day_h2h": d_h2h, "game_tbl": game_tbl, "day_tbl": day_tbl}


def run_total(df: pd.DataFrame, teams: dict[str, tuple[str, str]]) -> dict[str, Any]:
    g = df.sort_values(["game_date", "event_id"]).reset_index(drop=True)
    y_np = g["y"].to_numpy(float)
    l_np = g["line_total"].to_numpy(float)
    no_push = np.abs(y_np - l_np) > 1e-6
    g = g.loc[no_push].reset_index(drop=True)
    y_np = g["y"].to_numpy(float)
    l_np = g["line_total"].to_numpy(float)
    y_ov = (y_np > l_np).astype(float)

    specs = {
        "v6": ("normal", g["v6_mu"].to_numpy(float), g["v6_sd"].to_numpy(float), 18.0, None),
        "v7": ("t", g["v7_mu"].to_numpy(float), g["v7_sc"].to_numpy(float), 18.0, None),
        "v9": ("t", g["v9_mu"].to_numpy(float), g["v9_sc"].to_numpy(float), 18.0, None),
        "v10": ("t", g["v10_mu"].to_numpy(float), None, 18.0, g["v10_p_over"].to_numpy(float)),
        "v11": ("t", g["v11_mu"].to_numpy(float), g["v11_sc"].to_numpy(float), 18.0, None),
    }

    away_names = [teams.get(eid, ("Away", "Home"))[0] for eid in g["event_id"]]
    home_names = [teams.get(eid, ("Away", "Home"))[1] for eid in g["event_id"]]
    game_tbl = pd.DataFrame(
        {
            "game_date": g["game_date"],
            "season": g["season"].astype(int),
            "event_id": g["event_id"],
            "away_team": away_names,
            "home_team": home_names,
            "n_min": g["n_min"].astype(int),
            "line_total": np.round(l_np, 2),
            "actual_total": np.round(y_np, 1),
            "actual_ou": np.where(y_ov > 0.5, "over", "under"),
            "v11_raw_mu": np.round(g["v11_raw_mu"].to_numpy(float), 3),
        }
    )

    overall: dict[str, Any] = {}
    errs, briers, lls, probs = {}, {}, {}, {}
    for name, (kind, mu, sc, df_t, pre_p) in specs.items():
        err = y_np - mu
        if pre_p is not None:
            p_o = pre_p
        elif kind == "normal":
            p_o = _ou_probs_normal(mu, sc, l_np)[0]
        else:
            p_o = _ou_probs_student_t(mu, sc, l_np, df_t)[0]
        p_c = np.clip(p_o, 1e-6, 1.0 - 1e-6)
        br = (p_c - y_ov) ** 2
        ll = -(y_ov * np.log(p_c) + (1.0 - y_ov) * np.log(1.0 - p_c))
        errs[name], briers[name], lls[name], probs[name] = err, br, ll, p_c
        overall[name] = _metrics_with_edge(p_c, err, y_ov)
        game_tbl[f"{name}_mu"] = np.round(mu, 3)
        game_tbl[f"{name}_p_over"] = np.round(p_c, 4)
        game_tbl[f"{name}_pick"] = np.where(p_c >= 0.5, "over", "under")
        game_tbl[f"{name}_correct"] = (p_c >= 0.5) == (y_ov > 0.5)
        game_tbl[f"{name}_abs_err"] = np.round(np.abs(err), 3)
        game_tbl[f"{name}_brier"] = np.round(br, 5)
        game_tbl[f"{name}_ll"] = np.round(ll, 5)

    g_h2h = {}
    for comp in ("v6", "v7", "v9", "v10"):
        disagree = (probs["v11"] >= 0.5) != (probs[comp] >= 0.5)
        n_dis = int(disagree.sum())
        g_h2h[comp] = {
            "abs_err_win_pct": 100.0 * float(np.mean(np.abs(errs["v11"]) < np.abs(errs[comp]))),
            "brier_win_pct": 100.0 * float(np.mean(briers["v11"] < briers[comp])),
            "n_disagreements": n_dis,
            "v11_disagree_hit_pct": 100.0 * float(np.mean(((probs["v11"] >= 0.5) == (y_ov > 0.5))[disagree]))
            if n_dis
            else 0.0,
            "comp_disagree_hit_pct": 100.0 * float(np.mean(((probs[comp] >= 0.5) == (y_ov > 0.5))[disagree]))
            if n_dis
            else 0.0,
        }

    day_rows = []
    for day_str, idx_grp in g.groupby("game_date", sort=True).groups.items():
        idx = np.asarray(list(idx_grp), dtype=int)
        row: dict[str, Any] = {
            "game_date": day_str,
            "season": int(g["season"].iloc[idx[0]]),
            "n_games": len(idx),
        }
        rmses, brs = {}, {}
        for name in ("v6", "v7", "v9", "v10", "v11"):
            r = float(np.sqrt(np.mean(errs[name][idx] ** 2)))
            b = float(np.mean(briers[name][idx]))
            l_val = float(np.mean(lls[name][idx]))
            h = 100.0 * float(np.mean((probs[name][idx] >= 0.5) == (y_ov[idx] > 0.5)))
            rmses[name], brs[name] = r, b
            row[f"{name}_rmse"] = round(r, 4)
            row[f"{name}_brier"] = round(b, 5)
            row[f"{name}_ll"] = round(l_val, 5)
            row[f"{name}_hit_pct"] = round(h, 2)
        row["rmse_winner"] = min(rmses, key=rmses.__getitem__)
        row["brier_winner"] = min(brs, key=brs.__getitem__)
        day_rows.append(row)

    day_tbl = pd.DataFrame(day_rows)
    game_tbl.to_csv(OUT_DIR / "total_game_by_game_2023_2026.csv", index=False)
    day_tbl.to_csv(OUT_DIR / "total_day_by_day_2023_2026.csv", index=False)

    d_h2h = {}
    for comp in ("v6", "v7", "v9", "v10"):
        for tag, sub_d in (("all_days", day_tbl), ("days_ge5", day_tbl[day_tbl["n_games"] >= 5])):
            d_h2h.setdefault(comp, {})[tag] = {
                "n_days": len(sub_d),
                "rmse_win_pct": 100.0 * float(np.mean(sub_d["v11_rmse"] < sub_d[f"{comp}_rmse"])),
                "brier_win_pct": 100.0 * float(np.mean(sub_d["v11_brier"] < sub_d[f"{comp}_brier"])),
                "ll_win_pct": 100.0 * float(np.mean(sub_d["v11_ll"] < sub_d[f"{comp}_ll"])),
            }

    return {"overall": overall, "game_h2h": g_h2h, "day_h2h": d_h2h, "game_tbl": game_tbl, "day_tbl": day_tbl}


def _write_summary(sp: dict[str, Any], tot: dict[str, Any]) -> str:
    sp_days, tot_days = sp["day_tbl"], tot["day_tbl"]
    sp_games, tot_games = sp["game_tbl"], tot["game_tbl"]
    lines = [
        "# NCAAB v11 vs Older Models — Paired Day-by-Day & Game-by-Game Comparison",
        "",
        "Strictly paired over **exact identical games** in walk-forward 2023–2026 OOF (`< 2026-07-01`); zero post-seal 2026-27 games read.",
        "- Full game-by-game CSVs: `spread_game_by_game_2023_2026.csv` (`22,787` games) & `total_game_by_game_2023_2026.csv` (`22,873` games)",
        "- Full day-by-day CSVs: `spread_day_by_day_2023_2026.csv` (`587` days) & `total_day_by_day_2023_2026.csv` (`587` days)",
        "",
        "## 1. Executive Summary — What Performs Best?",
        "",
        "### Spread (`ncaab-spread-v11` vs `v10L`, `v9L`, `v8` champion, `v7`)",
        "| Model | RMSE | MAE | Cover LL | Cover Brier | Hit % | Hit@3.5%+ (N) | Units@52.4% (ROI) | `v11L` Game `|err|` Win | `v11L` Day RMSE Win | `v11L` Day Brier Win |",
        "|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|",
    ]
    for k in ("v7", "v8", "v9L", "v10L", "v11L"):
        m = sp["overall"][k]
        g_w = "—" if k == "v11L" else f"**{sp['game_h2h'][k]['abs_err_win_pct']:.1f}%**"
        d_rw = "—" if k == "v11L" else f"**{sp['day_h2h'][k]['all_days']['rmse_win_pct']:.1f}%**"
        d_bw = "—" if k == "v11L" else f"**{sp['day_h2h'][k]['all_days']['brier_win_pct']:.1f}%**"
        lines.append(
            f"| `{k}` | {m['rmse']:.4f} | {m['mae']:.4f} | {m['logloss']:.5f} | {m['brier']:.5f} | {m['hit_pct']:.2f}% | {m['hit_e35_pct']:.2f}% ({m['n_e35']}) | {m['units_524']:+.1f} ({m['roi_524']:+.2f}%) | {g_w} | {d_rw} | {d_bw} |"
        )
    dis_sp = sp["game_h2h"]["v8"]
    dis_sp10 = sp["game_h2h"]["v10L"]
    lines += [
        f"- **Spread disagreements (`v11L` vs `v8`):** `{dis_sp['n_disagreements']}` games where picks differ — `v11L` hits **{dis_sp['v11_disagree_hit_pct']:.2f}%** vs `v8` `{dis_sp['comp_disagree_hit_pct']:.2f}%`!",
        f"- **Spread disagreements (`v11L` vs `v10L`):** `{dis_sp10['n_disagreements']}` games where picks differ — `v11L` hits **{dis_sp10['v11_disagree_hit_pct']:.2f}%** vs `v10L` `{dis_sp10['comp_disagree_hit_pct']:.2f}%`!",
        "",
        "### Total (`ncaab-total-v11` vs `v10`, `v9`, `v7`, `v6` champion)",
        "| Model | RMSE | MAE | O/U LL | O/U Brier | Hit % | Hit@3.5%+ (N) | Units@52.4% (ROI) | `v11` Game `|err|` Win | `v11` Day RMSE Win | `v11` Day Brier Win |",
        "|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|",
    ]
    for k in ("v6", "v7", "v9", "v10", "v11"):
        m = tot["overall"][k]
        g_w = "—" if k == "v11" else f"**{tot['game_h2h'][k]['abs_err_win_pct']:.1f}%**"
        d_rw = "—" if k == "v11" else f"**{tot['day_h2h'][k]['all_days']['rmse_win_pct']:.1f}%**"
        d_bw = "—" if k == "v11" else f"**{tot['day_h2h'][k]['all_days']['brier_win_pct']:.1f}%**"
        lines.append(
            f"| `{k}` | {m['rmse']:.4f} | {m['mae']:.4f} | {m['logloss']:.5f} | {m['brier']:.5f} | {m['hit_pct']:.2f}% | {m['hit_e35_pct']:.2f}% ({m['n_e35']}) | {m['units_524']:+.1f} ({m['roi_524']:+.2f}%) | {g_w} | {d_rw} | {d_bw} |"
        )
    dis_t6 = tot["game_h2h"]["v6"]
    dis_t10 = tot["game_h2h"]["v10"]
    lines += [
        f"- **Total disagreements (`v11` vs `v6`):** `{dis_t6['n_disagreements']}` games where picks differ — `v11` hits **{dis_t6['v11_disagree_hit_pct']:.2f}%** vs `v6` `{dis_t6['comp_disagree_hit_pct']:.2f}%`!",
        f"- **Total disagreements (`v11` vs `v10`):** `{dis_t10['n_disagreements']}` games where picks differ — `v11` hits **{dis_t10['v11_disagree_hit_pct']:.2f}%** vs `v10` `{dis_t10['comp_disagree_hit_pct']:.2f}%`!",
        "",
        "## 2. Recent 2025–26 Day-by-Day Sample (Last 12 Full Slates `>= 10` Games)",
        "",
        "### Spread (Day-by-Day)",
        "| Date | Games | `v8` RMSE / Brier | `v9L` RMSE / Brier | `v10L` RMSE / Brier | `v11L` RMSE / Brier | Best Brier |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in sp_days[sp_days["n_games"] >= 10].tail(12).iterrows():
        lines.append(
            f"| {r['game_date']} | {r['n_games']} | {r['v8_rmse']:.2f} / {r['v8_brier']:.4f} | {r['v9L_rmse']:.2f} / {r['v9L_brier']:.4f} | {r['v10L_rmse']:.2f} / {r['v10L_brier']:.4f} | **{r['v11L_rmse']:.2f} / {r['v11L_brier']:.4f}** | `{r['brier_winner']}` |"
        )

    lines += [
        "",
        "### Total (Day-by-Day)",
        "| Date | Games | `v6` RMSE / Brier | `v9` RMSE / Brier | `v10` RMSE / Brier | `v11` RMSE / Brier | Best Brier |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in tot_days[tot_days["n_games"] >= 10].tail(12).iterrows():
        lines.append(
            f"| {r['game_date']} | {r['n_games']} | {r['v6_rmse']:.2f} / {r['v6_brier']:.4f} | {r['v9_rmse']:.2f} / {r['v9_brier']:.4f} | {r['v10_rmse']:.2f} / {r['v10_brier']:.4f} | **{r['v11_rmse']:.2f} / {r['v11_brier']:.4f}** | `{r['brier_winner']}` |"
        )

    big_day = str(sp_days[sp_days["n_games"] >= 20]["game_date"].iloc[-1])
    lines += [
        "",
        f"## 3. Game-by-Game Sample Slate (`{big_day}` — First 12 Games)",
        "",
        "### Spread",
        "| Game | Home Line | Actual (Cov) | `v8` (P_h / Err) | `v10L` (P_h / Err) | `v11L` (P_h / Err) |",
        "|---|---:|---:|---|---|---|",
    ]
    for _, r in sp_games[sp_games["game_date"] == big_day].head(12).iterrows():
        lines.append(
            f"| {r['away_team']} @ {r['home_team']} | {r['line_spread_home']:+.1f} | {r['actual_margin']:+.0f} ({r['actual_cover']}) | {r['v8_mu']:+.1f} ({r['v8_p_home']:.1%} / {r['v8_abs_err']:.1f}) | {r['v10L_mu']:+.1f} ({r['v10L_p_home']:.1%} / {r['v10L_abs_err']:.1f}) | **{r['v11L_mu']:+.1f} ({r['v11L_p_home']:.1%} / {r['v11L_abs_err']:.1f})** |"
        )

    lines += [
        "",
        "### Total",
        "| Game | Total Line | Actual (O/U) | `v6` (P_o / Err) | `v10` (P_o / Err) | `v11` (P_o / Err) |",
        "|---|---:|---:|---|---|---|",
    ]
    for _, r in tot_games[tot_games["game_date"] == big_day].head(12).iterrows():
        lines.append(
            f"| {r['away_team']} @ {r['home_team']} | {r['line_total']:.1f} | {r['actual_total']:.0f} ({r['actual_ou']}) | {r['v6_mu']:.1f} ({r['v6_p_over']:.1%} / {r['v6_abs_err']:.1f}) | {r['v10_mu']:.1f} ({r['v10_p_over']:.1%} / {r['v10_abs_err']:.1f}) | **{r['v11_mu']:.1f} ({r['v11_p_over']:.1%} / {r['v11_abs_err']:.1f})** |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    teams = _team_lookup()
    sp = run_spread(_compute_spread_v11_oof(), teams)
    tot = run_total(_compute_total_v11_oof(), teams)
    md = _write_summary(sp, tot)
    (OUT_DIR / "GAME_BY_DAY_SUMMARY.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
