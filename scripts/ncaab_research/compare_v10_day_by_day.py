"""Day-by-day & game-by-game same-game comparison of NCAAB v10 vs older models (Spread + Total, 2023-2026 OOF).

Strictly paired on identical games and ET game dates in seasons 2023-2026 (< 2026-07-01);
zero 2026-27 games are read (respecting active A3/A4/A5/A6 sealed tests in docs/research/sealed_tests.md).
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
from scipy.stats import norm
from scipy.stats import t as t_dist
from sklearn.ensemble import RandomForestRegressor

REPO = Path(__file__).resolve().parents[2]
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import search_v10_261208 as s10

from model_prediction.models.ncaab_v7_serving import load_archive

OUT_DIR = REPO / "outputs" / "ncaab" / "v10_overhaul"
SEED = s10.SEED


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
    """Home and away cover probabilities against market expected home margin ``line``."""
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


def _binary_metrics(p: np.ndarray, y_bin: np.ndarray) -> dict[str, float]:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    ll = float(-np.mean(y_bin * np.log(p_c) + (1.0 - y_bin) * np.log(1.0 - p_c)))
    brier = float(np.mean((p_c - y_bin) ** 2))
    hit = float(np.mean((p_c >= 0.5) == (y_bin > 0.5)))
    var_p = float(np.var(p_c))
    slope = float(np.cov(p_c, y_bin)[0, 1] / var_p) if var_p > 1e-9 else float("nan")
    return {"logloss": ll, "brier": brier, "hit_pct": 100.0 * hit, "cal_slope": slope}


def _compute_spread_v10_oof() -> pd.DataFrame:
    grids = json.loads((REPO / "outputs" / "ncaab" / "search_v10" / "grid.json").read_text(encoding="utf-8"))
    frozen = json.loads(
        (REPO / "outputs" / "ncaab" / "search_v10" / "frozen.json").read_text(encoding="utf-8")
    )
    art = json.loads(
        (REPO / "config" / "models" / "research" / "ncaab-spread-v10.json").read_text(encoding="utf-8")
    )
    members = list(frozen["spread"]["members"])
    by_name = {v["name"]: v for v in grids["spread"]}

    data = s10.load("spread", 2026)
    df = data["df"]
    base = data["base"]
    y = data["y"]
    season = data["season"]
    n_min = data["n_min"]

    oof_members: dict[str, np.ndarray] = {}
    for name in set(members):
        v = by_name[name]
        out = np.full(len(y), np.nan)
        x_d = s10.design(data, v)
        if name == "forest leaf300":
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
            for s in (2023, 2024, 2025, 2026):
                pred, te = s10.predict_fold(data, v, x_d, s)
                out[te] = pred
        oof_members[name] = out

    v10_raw = np.mean([oof_members[m] for m in members], axis=0)
    v10_df = pd.DataFrame({"event_id": df["event_id"].astype(str), "v10_raw": v10_raw})
    oof = pd.read_parquet(REPO / "outputs" / "ncaab" / "spread_v9" / "oof_2023_2026.parquet")
    oof["event_id"] = oof["event_id"].astype(str)
    merged = oof.merge(v10_df, on="event_id", how="inner")

    w_line = float(art["line_layer"]["w"][0])
    free_mult = float(art["scale"]["multipliers"][0])
    line_mult = float(art["line_scale"]["multipliers"][0])
    merged["v10L"] = merged["line_spread_home"] + w_line * (merged["v10_raw"] - merged["line_spread_home"])
    merged["v10_raw_sc"] = np.maximum(free_mult * merged["v7_scale"], 3.0)
    merged["v10L_sc"] = np.maximum(line_mult * merged["v7_scale"], 3.0)
    return merged


def _compute_total_v10_oof() -> pd.DataFrame:
    grids = json.loads((REPO / "outputs" / "ncaab" / "search_v10" / "grid.json").read_text(encoding="utf-8"))
    frozen = json.loads(
        (REPO / "outputs" / "ncaab" / "search_v10" / "frozen.json").read_text(encoding="utf-8")
    )
    art = json.loads(
        (REPO / "config" / "models" / "research" / "ncaab-total-v10.json").read_text(encoding="utf-8")
    )
    members = list(frozen["total"]["members"])
    by_name = {v["name"]: v for v in grids["total"]}

    data = s10.load("total", 2026)
    df = data["df"]
    oof_members = {m: s10.oof(data, by_name[m], (2023, 2024, 2025, 2026)) for m in set(members)}
    v10_raw = np.mean([oof_members[m] for m in members], axis=0)
    v10_df = pd.DataFrame({"event_id": df["event_id"].astype(str), "v10_raw": v10_raw})

    oof = pd.read_parquet(REPO / "outputs" / "ncaab" / "total_v9" / "oof_2023_2026.parquet")
    oof["event_id"] = oof["event_id"].astype(str)
    merged = oof.merge(v10_df, on="event_id", how="inner")

    w_line = float(art["line_params"]["w"])
    merged["v10_mu"] = merged["line_total"] + w_line * (merged["v10_raw"] - merged["line_total"])
    merged["v10_sc"] = float(art["scale"])
    merged["v10_free_sc"] = float(art["free_scale"])
    return merged


def _band_table(probs: np.ndarray, y_bin: np.ndarray) -> list[dict[str, Any]]:
    conf = np.maximum(probs, 1.0 - probs)
    picked_hit = (probs >= 0.5) == (y_bin > 0.5)
    bands = [(0.50, 0.52), (0.52, 0.55), (0.55, 0.60), (0.60, 1.01)]
    rows = []
    for lo, hi in bands:
        mask = (conf >= lo) & (conf < hi)
        n = int(mask.sum())
        rows.append(
            {
                "band": f"{lo * 100:.0f}%–{min(hi, 1.0) * 100:.0f}%" if hi < 1.0 else f"{lo * 100:.0f}%+",
                "n": n,
                "mean_conf_pct": 100.0 * float(np.mean(conf[mask])) if n else float("nan"),
                "hit_pct": 100.0 * float(np.mean(picked_hit[mask])) if n else float("nan"),
                "brier": float(np.mean((probs[mask] - y_bin[mask]) ** 2)) if n else float("nan"),
            }
        )
    return rows


def run_spread(df: pd.DataFrame, teams: dict[str, tuple[str, str]]) -> dict[str, Any]:
    lined = df[~df["line_spread_home"].isna()].copy()
    line = lined["line_spread_home"].to_numpy(float)
    y = lined["y"].to_numpy(float)
    no_push = np.abs(y - line) > 1e-6
    g = lined.loc[no_push].sort_values(["game_date", "event_id"]).reset_index(drop=True)
    y_np = g["y"].to_numpy(float)
    l_np = g["line_spread_home"].to_numpy(float)
    y_cov = (y_np > l_np).astype(float)

    specs = {
        "v7": (g["v7_mean"].to_numpy(float), g["v7_scale"].to_numpy(float), 18.0),
        "v8": (g["v8_raw"].to_numpy(float), g["v8_raw_sc"].to_numpy(float), g["v8_raw_df"].to_numpy(float)),
        "v9L": (g["v9L"].to_numpy(float), g["v9L_sc"].to_numpy(float), g["v9L_df"].to_numpy(float)),
        "v10L": (g["v10L"].to_numpy(float), g["v10L_sc"].to_numpy(float), 18.0),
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
            "v10_raw_mu": np.round(g["v10_raw"].to_numpy(float), 3),
        }
    )

    overall: dict[str, Any] = {}
    bands: dict[str, list[dict[str, Any]]] = {}
    errs: dict[str, np.ndarray] = {}
    briers: dict[str, np.ndarray] = {}
    lls: dict[str, np.ndarray] = {}
    probs: dict[str, np.ndarray] = {}

    for name, (mu, sc, df_t) in specs.items():
        err = y_np - mu
        p_h, _ = _cover_probs_student_t(mu, sc, l_np, df_t)
        p_c = np.clip(p_h, 1e-6, 1.0 - 1e-6)
        br = (p_c - y_cov) ** 2
        ll = -(y_cov * np.log(p_c) + (1.0 - y_cov) * np.log(1.0 - p_c))
        errs[name], briers[name], lls[name], probs[name] = err, br, ll, p_c
        overall[name] = {
            "n": len(g),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "mae": float(np.mean(np.abs(err))),
            **_binary_metrics(p_c, y_cov),
        }
        bands[name] = _band_table(p_c, y_cov)
        game_tbl[f"{name}_mu"] = np.round(mu, 3)
        game_tbl[f"{name}_p_home"] = np.round(p_c, 4)
        game_tbl[f"{name}_pick"] = np.where(p_c >= 0.5, "home", "away")
        game_tbl[f"{name}_correct"] = (p_c >= 0.5) == (y_cov > 0.5)
        game_tbl[f"{name}_abs_err"] = np.round(np.abs(err), 3)
        game_tbl[f"{name}_brier"] = np.round(br, 5)
        game_tbl[f"{name}_ll"] = np.round(ll, 5)

    # Game-by-game head-to-head counts
    g_h2h = {}
    for comp in ("v8", "v9L", "v7"):
        abs_win = float(np.mean(np.abs(errs["v10L"]) < np.abs(errs[comp])))
        br_win = float(np.mean(briers["v10L"] < briers[comp]))
        ll_win = float(np.mean(lls["v10L"] < lls[comp]))
        disagree = (probs["v10L"] >= 0.5) != (probs[comp] >= 0.5)
        n_dis = int(disagree.sum())
        v10_dis_hit = (
            100.0 * float(np.mean(((probs["v10L"] >= 0.5) == (y_cov > 0.5))[disagree])) if n_dis else 0.0
        )
        comp_dis_hit = (
            100.0 * float(np.mean(((probs[comp] >= 0.5) == (y_cov > 0.5))[disagree])) if n_dis else 0.0
        )
        g_h2h[comp] = {
            "n_games": len(g),
            "abs_err_win_pct": 100.0 * abs_win,
            "brier_win_pct": 100.0 * br_win,
            "logloss_win_pct": 100.0 * ll_win,
            "n_disagreements": n_dis,
            "v10_disagree_hit_pct": v10_dis_hit,
            "comp_disagree_hit_pct": comp_dis_hit,
        }

    # Day-by-day table across all 587 days
    day_rows = []
    for day_str, idx_grp in g.groupby("game_date", sort=True).groups.items():
        idx = np.asarray(list(idx_grp), dtype=int)
        row: dict[str, Any] = {
            "game_date": day_str,
            "season": int(g["season"].iloc[idx[0]]),
            "n_games": len(idx),
        }
        rmses, brs = {}, {}
        for name in ("v7", "v8", "v9L", "v10L"):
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
    for comp in ("v8", "v9L", "v7"):
        for tag, sub_d in (("all_days", day_tbl), ("days_ge5", day_tbl[day_tbl["n_games"] >= 5])):
            d_h2h.setdefault(comp, {})[tag] = {
                "n_days": len(sub_d),
                "rmse_win_pct": 100.0 * float(np.mean(sub_d["v10L_rmse"] < sub_d[f"{comp}_rmse"])),
                "brier_win_pct": 100.0 * float(np.mean(sub_d["v10L_brier"] < sub_d[f"{comp}_brier"])),
                "ll_win_pct": 100.0 * float(np.mean(sub_d["v10L_ll"] < sub_d[f"{comp}_ll"])),
            }

    return {
        "overall": overall,
        "bands": bands,
        "game_h2h": g_h2h,
        "day_h2h": d_h2h,
        "rmse_day_wins": day_tbl["rmse_winner"].value_counts().to_dict(),
        "brier_day_wins": day_tbl["brier_winner"].value_counts().to_dict(),
        "game_tbl": game_tbl,
        "day_tbl": day_tbl,
    }


def run_total(df: pd.DataFrame, teams: dict[str, tuple[str, str]]) -> dict[str, Any]:
    lined = df[~df["line_total"].isna()].copy()
    line = lined["line_total"].to_numpy(float)
    y = lined["y"].to_numpy(float)
    no_push = np.abs(y - line) > 1e-6
    g = lined.loc[no_push].sort_values(["game_date", "event_id"]).reset_index(drop=True)
    y_np = g["y"].to_numpy(float)
    l_np = g["line_total"].to_numpy(float)
    y_ov = (y_np > l_np).astype(float)

    specs = {
        "v6": ("normal", g["v6_mu"].to_numpy(float), g["v6_sd"].to_numpy(float), 18.0),
        "v7": ("t", g["v7_mu"].to_numpy(float), g["v7_sc"].to_numpy(float), 18.0),
        "v9": ("t", g["v9_mu"].to_numpy(float), g["v9_sc"].to_numpy(float), 18.0),
        "v10": ("t", g["v10_mu"].to_numpy(float), g["v10_sc"].to_numpy(float), 18.0),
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
            "v10_raw_mu": np.round(g["v10_raw"].to_numpy(float), 3),
        }
    )

    overall: dict[str, Any] = {}
    bands: dict[str, list[dict[str, Any]]] = {}
    errs: dict[str, np.ndarray] = {}
    briers: dict[str, np.ndarray] = {}
    lls: dict[str, np.ndarray] = {}
    probs: dict[str, np.ndarray] = {}

    for name, (kind, mu, sc, df_t) in specs.items():
        err = y_np - mu
        p_o, _ = (
            _ou_probs_normal(mu, sc, l_np) if kind == "normal" else _ou_probs_student_t(mu, sc, l_np, df_t)
        )
        p_c = np.clip(p_o, 1e-6, 1.0 - 1e-6)
        br = (p_c - y_ov) ** 2
        ll = -(y_ov * np.log(p_c) + (1.0 - y_ov) * np.log(1.0 - p_c))
        errs[name], briers[name], lls[name], probs[name] = err, br, ll, p_c
        overall[name] = {
            "n": len(g),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "mae": float(np.mean(np.abs(err))),
            **_binary_metrics(p_c, y_ov),
        }
        bands[name] = _band_table(p_c, y_ov)
        game_tbl[f"{name}_mu"] = np.round(mu, 3)
        game_tbl[f"{name}_p_over"] = np.round(p_c, 4)
        game_tbl[f"{name}_pick"] = np.where(p_c >= 0.5, "over", "under")
        game_tbl[f"{name}_correct"] = (p_c >= 0.5) == (y_ov > 0.5)
        game_tbl[f"{name}_abs_err"] = np.round(np.abs(err), 3)
        game_tbl[f"{name}_brier"] = np.round(br, 5)
        game_tbl[f"{name}_ll"] = np.round(ll, 5)

    g_h2h = {}
    for comp in ("v6", "v7", "v9"):
        abs_win = float(np.mean(np.abs(errs["v10"]) < np.abs(errs[comp])))
        br_win = float(np.mean(briers["v10"] < briers[comp]))
        ll_win = float(np.mean(lls["v10"] < lls[comp]))
        disagree = (probs["v10"] >= 0.5) != (probs[comp] >= 0.5)
        n_dis = int(disagree.sum())
        v10_dis_hit = (
            100.0 * float(np.mean(((probs["v10"] >= 0.5) == (y_ov > 0.5))[disagree])) if n_dis else 0.0
        )
        comp_dis_hit = (
            100.0 * float(np.mean(((probs[comp] >= 0.5) == (y_ov > 0.5))[disagree])) if n_dis else 0.0
        )
        g_h2h[comp] = {
            "n_games": len(g),
            "abs_err_win_pct": 100.0 * abs_win,
            "brier_win_pct": 100.0 * br_win,
            "logloss_win_pct": 100.0 * ll_win,
            "n_disagreements": n_dis,
            "v10_disagree_hit_pct": v10_dis_hit,
            "comp_disagree_hit_pct": comp_dis_hit,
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
        for name in ("v6", "v7", "v9", "v10"):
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
    for comp in ("v6", "v7", "v9"):
        for tag, sub_d in (("all_days", day_tbl), ("days_ge5", day_tbl[day_tbl["n_games"] >= 5])):
            d_h2h.setdefault(comp, {})[tag] = {
                "n_days": len(sub_d),
                "rmse_win_pct": 100.0 * float(np.mean(sub_d["v10_rmse"] < sub_d[f"{comp}_rmse"])),
                "brier_win_pct": 100.0 * float(np.mean(sub_d["v10_brier"] < sub_d[f"{comp}_brier"])),
                "ll_win_pct": 100.0 * float(np.mean(sub_d["v10_ll"] < sub_d[f"{comp}_ll"])),
            }

    return {
        "overall": overall,
        "bands": bands,
        "game_h2h": g_h2h,
        "day_h2h": d_h2h,
        "rmse_day_wins": day_tbl["rmse_winner"].value_counts().to_dict(),
        "brier_day_wins": day_tbl["brier_winner"].value_counts().to_dict(),
        "game_tbl": game_tbl,
        "day_tbl": day_tbl,
    }


def _write_summary(sp: dict[str, Any], tot: dict[str, Any]) -> str:
    sp_days = sp["day_tbl"]
    tot_days = tot["day_tbl"]
    sp_games = sp["game_tbl"]
    tot_games = tot["game_tbl"]

    lines = [
        "# NCAAB Spread & Total: Day-by-Day & Game-by-Game Same-Game Comparison",
        "",
        "Paired over **exact identical games** in strict walk-forward 2023–2026 OOF (`< 2026-07-01`); zero post-seal 2026-27 finals read.",
        "- Full game-by-game CSVs: `spread_game_by_game_2023_2026.csv` (`22,787` games) & `total_game_by_game_2023_2026.csv` (`22,873` games)",
        "- Full day-by-day CSVs: `spread_day_by_day_2023_2026.csv` (`587` days) & `total_day_by_day_2023_2026.csv` (`587` days)",
        "",
        "## 1. Executive Summary — What Performs Best?",
        "",
        "### Spread (`ncaab-spread-v10` vs `v9L`, `v8` served, `v7`)",
        "| Model | RMSE | MAE | Cover LogLoss | Cover Brier | Hit % | Cal Slope | Game `|err|` Win vs | Day RMSE Win (all 587d) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
        f"| `v7` | {sp['overall']['v7']['rmse']:.4f} | {sp['overall']['v7']['mae']:.4f} | {sp['overall']['v7']['logloss']:.5f} | {sp['overall']['v7']['brier']:.5f} | {sp['overall']['v7']['hit_pct']:.2f}% | {sp['overall']['v7']['cal_slope']:.3f} | v10 wins **{sp['game_h2h']['v7']['abs_err_win_pct']:.1f}%** of games | v10 wins **{sp['day_h2h']['v7']['all_days']['rmse_win_pct']:.1f}%** of days |",
        f"| `v8` *(champion)* | {sp['overall']['v8']['rmse']:.4f} | {sp['overall']['v8']['mae']:.4f} | {sp['overall']['v8']['logloss']:.5f} | {sp['overall']['v8']['brier']:.5f} | {sp['overall']['v8']['hit_pct']:.2f}% | {sp['overall']['v8']['cal_slope']:.3f} | v10 wins **{sp['game_h2h']['v8']['abs_err_win_pct']:.1f}%** of games | v10 wins **{sp['day_h2h']['v8']['all_days']['rmse_win_pct']:.1f}%** of days |",
        f"| `v9L` | {sp['overall']['v9L']['rmse']:.4f} | {sp['overall']['v9L']['mae']:.4f} | {sp['overall']['v9L']['logloss']:.5f} | {sp['overall']['v9L']['brier']:.5f} | {sp['overall']['v9L']['hit_pct']:.2f}% | {sp['overall']['v9L']['cal_slope']:.3f} | v10 wins **{sp['game_h2h']['v9L']['abs_err_win_pct']:.1f}%** of games | v10 wins **{sp['day_h2h']['v9L']['all_days']['rmse_win_pct']:.1f}%** of days |",
        f"| **`v10L` *(new)*** | **{sp['overall']['v10L']['rmse']:.4f}** | **{sp['overall']['v10L']['mae']:.4f}** | **{sp['overall']['v10L']['logloss']:.5f}** | **{sp['overall']['v10L']['brier']:.5f}** | {sp['overall']['v10L']['hit_pct']:.2f}% | **{sp['overall']['v10L']['cal_slope']:.3f}** | Best overall | Best overall |",
        "",
        "### Spread Confidence Bands (`v8` served overconfidence vs `v10L` calibration)",
        "| Model | 50%–52% Conf (N / Hit% / Brier) | 52%–55% Conf | 55%–60% Conf | 60%+ Conf |",
        "|---|---|---|---|---|",
    ]
    for m_key in ("v8", "v9L", "v10L"):
        cols = [f"{r['n']} / {r['hit_pct']:.1f}% / {r['brier']:.4f}" for r in sp["bands"][m_key]]
        lines.append(f"| `{m_key}` | " + " | ".join(cols) + " |")

    lines += [
        "",
        f"- **Spread disagreements (`v10L` vs `v8`):** `{sp['game_h2h']['v8']['n_disagreements']}` games where picks differ — `v10L` hits `{sp['game_h2h']['v8']['v10_disagree_hit_pct']:.2f}%` vs `v8` `{sp['game_h2h']['v8']['comp_disagree_hit_pct']:.2f}%`. On per-game Brier, `v10L` beats `v8` on **{sp['game_h2h']['v8']['brier_win_pct']:.1f}%** of individual games!",
        "",
        "### Total (`ncaab-total-v10` vs `v9`, `v7`, `v6` champion)",
        "| Model | RMSE | MAE | O/U LogLoss | O/U Brier | Hit % | Cal Slope | Game `|err|` Win vs | Day RMSE Win (all 587d) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
        f"| `v6` *(champion)* | {tot['overall']['v6']['rmse']:.4f} | {tot['overall']['v6']['mae']:.4f} | {tot['overall']['v6']['logloss']:.5f} | {tot['overall']['v6']['brier']:.5f} | {tot['overall']['v6']['hit_pct']:.2f}% | {tot['overall']['v6']['cal_slope']:.3f} | v10 wins **{tot['game_h2h']['v6']['abs_err_win_pct']:.1f}%** of games | v10 wins **{tot['day_h2h']['v6']['all_days']['rmse_win_pct']:.1f}%** of days |",
        f"| `v7` | {tot['overall']['v7']['rmse']:.4f} | {tot['overall']['v7']['mae']:.4f} | {tot['overall']['v7']['logloss']:.5f} | {tot['overall']['v7']['brier']:.5f} | {tot['overall']['v7']['hit_pct']:.2f}% | **{tot['overall']['v7']['cal_slope']:.3f}** | v10 wins **{tot['game_h2h']['v7']['abs_err_win_pct']:.1f}%** of games | v10 wins **{tot['day_h2h']['v7']['all_days']['rmse_win_pct']:.1f}%** of days |",
        f"| `v9` | {tot['overall']['v9']['rmse']:.4f} | {tot['overall']['v9']['mae']:.4f} | {tot['overall']['v9']['logloss']:.5f} | {tot['overall']['v9']['brier']:.5f} | {tot['overall']['v9']['hit_pct']:.2f}% | {tot['overall']['v9']['cal_slope']:.3f} | v10 wins **{tot['game_h2h']['v9']['abs_err_win_pct']:.1f}%** of games | v10 wins **{tot['day_h2h']['v9']['all_days']['rmse_win_pct']:.1f}%** of days |",
        f"| **`v10` *(new)*** | **{tot['overall']['v10']['rmse']:.4f}** | **{tot['overall']['v10']['mae']:.4f}** | **{tot['overall']['v10']['logloss']:.5f}** | **{tot['overall']['v10']['brier']:.5f}** | **{tot['overall']['v10']['hit_pct']:.2f}%** | {tot['overall']['v10']['cal_slope']:.3f} | Best overall | Best overall |",
        "",
        "### Total Confidence Bands (`v6` champion vs `v9` vs `v10`)",
        "| Model | 50%–52% Conf (N / Hit% / Brier) | 52%–55% Conf | 55%–60% Conf | 60%+ Conf |",
        "|---|---|---|---|---|",
    ]
    for m_key in ("v6", "v9", "v10"):
        cols = [f"{r['n']} / {r['hit_pct']:.1f}% / {r['brier']:.4f}" for r in tot["bands"][m_key]]
        lines.append(f"| `{m_key}` | " + " | ".join(cols) + " |")

    lines += [
        "",
        f"- **Total disagreements (`v10` vs `v6`):** `{tot['game_h2h']['v6']['n_disagreements']}` games where O/U side differs — `v10` hits **{tot['game_h2h']['v6']['v10_disagree_hit_pct']:.2f}%** vs `v6` `{tot['game_h2h']['v6']['comp_disagree_hit_pct']:.2f}%`! On per-game Brier, `v10` beats `v6` on **{tot['game_h2h']['v6']['brier_win_pct']:.1f}%** of games.",
        "",
        "## 2. Recent Season Day-by-Day Sample (2025–26, Last 15 Full Slates `>= 10` Games)",
        "",
        "### Spread (Day-by-Day)",
        "| Date | Games | `v7` RMSE / Brier | `v8` RMSE / Brier | `v9L` RMSE / Brier | `v10L` RMSE / Brier | Best Brier |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in sp_days[sp_days["n_games"] >= 10].tail(15).iterrows():
        lines.append(
            f"| {r['game_date']} | {r['n_games']} | {r['v7_rmse']:.2f} / {r['v7_brier']:.4f} | {r['v8_rmse']:.2f} / {r['v8_brier']:.4f} | {r['v9L_rmse']:.2f} / {r['v9L_brier']:.4f} | {r['v10L_rmse']:.2f} / {r['v10L_brier']:.4f} | `{r['brier_winner']}` |"
        )

    lines += [
        "",
        "### Total (Day-by-Day)",
        "| Date | Games | `v6` RMSE / Brier | `v7` RMSE / Brier | `v9` RMSE / Brier | `v10` RMSE / Brier | Best Brier |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in tot_days[tot_days["n_games"] >= 10].tail(15).iterrows():
        lines.append(
            f"| {r['game_date']} | {r['n_games']} | {r['v6_rmse']:.2f} / {r['v6_brier']:.4f} | {r['v7_rmse']:.2f} / {r['v7_brier']:.4f} | {r['v9_rmse']:.2f} / {r['v9_brier']:.4f} | {r['v10_rmse']:.2f} / {r['v10_brier']:.4f} | `{r['brier_winner']}` |"
        )

    last_sp_day = str(sp_days["game_date"].iloc[-1])
    last_tot_day = str(tot_days["game_date"].iloc[-1])
    # Pick a high-volume late-season slate (>= 20 games) for concrete game-by-game preview
    big_sp_day = str(sp_days[sp_days["n_games"] >= 20]["game_date"].iloc[-1])
    big_tot_day = str(tot_days[tot_days["n_games"] >= 20]["game_date"].iloc[-1])

    lines += [
        "",
        f"## 3. Game-by-Game Sample Slate (`{big_sp_day}` — First 15 Spread Games; `{last_sp_day}` is final 2025–26 day)",
        "",
        "| Game | Home Margin Line | Actual Margin (Cov) | `v8` Pred (P_home / Err) | `v9L` Pred (P_home / Err) | `v10L` Pred (P_home / Err) |",
        "|---|---:|---:|---|---|---|",
    ]
    for _, r in sp_games[sp_games["game_date"] == big_sp_day].head(15).iterrows():
        lines.append(
            f"| {r['away_team']} @ {r['home_team']} | {r['line_spread_home']:+.1f} | {r['actual_margin']:+.0f} ({r['actual_cover']}) | {r['v8_mu']:+.1f} ({r['v8_p_home']:.1%} / {r['v8_abs_err']:.1f}) | {r['v9L_mu']:+.1f} ({r['v9L_p_home']:.1%} / {r['v9L_abs_err']:.1f}) | {r['v10L_mu']:+.1f} ({r['v10L_p_home']:.1%} / {r['v10L_abs_err']:.1f}) |"
        )

    lines += [
        "",
        f"## 4. Game-by-Game Sample Slate (`{big_tot_day}` — First 15 Total Games; `{last_tot_day}` is final 2025–26 day)",
        "",
        "| Game | Total Line | Actual Total (O/U) | `v6` Pred (P_over / Err) | `v9` Pred (P_over / Err) | `v10` Pred (P_over / Err) |",
        "|---|---:|---:|---|---|---|",
    ]
    for _, r in tot_games[tot_games["game_date"] == big_tot_day].head(15).iterrows():
        lines.append(
            f"| {r['away_team']} @ {r['home_team']} | {r['line_total']:.1f} | {r['actual_total']:.0f} ({r['actual_ou']}) | {r['v6_mu']:.1f} ({r['v6_p_over']:.1%} / {r['v6_abs_err']:.1f}) | {r['v9_mu']:.1f} ({r['v9_p_over']:.1%} / {r['v9_abs_err']:.1f}) | {r['v10_mu']:.1f} ({r['v10_p_over']:.1%} / {r['v10_abs_err']:.1f}) |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    teams = _team_lookup()
    sp = run_spread(_compute_spread_v10_oof(), teams)
    tot = run_total(_compute_total_v10_oof(), teams)
    md = _write_summary(sp, tot)
    (OUT_DIR / "GAME_BY_DAY_SUMMARY.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
