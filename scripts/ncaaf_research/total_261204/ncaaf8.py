"""NCAAF-8: how much margin and total error could the actual starting quarterback and observed weather remove?

LEAKY BY DESIGN. Nothing here can ever serve. Prior seasons only, cached files only, no network.
Run from the worktree root: python -B scripts/ncaaf_research/total_261204/ncaaf8.py
"""

from __future__ import annotations

import json
from typing import Any

import lib
import loader as data
import numpy as np
import pandas as pd

FIRST_FIT = 2017
PRIMARY = (2023, 2024, 2025)
SECONDARY = tuple(range(2019, 2026))
PLACEBO_N = 200
USEFUL = 0.10


def walk_forward(x: np.ndarray, y: np.ndarray, base: np.ndarray, season: np.ndarray, tests: tuple[int, ...]):
    out = np.full(len(y), np.nan)
    for s in tests:
        fit = (season >= FIRST_FIT) & (season < s)
        te = season == s
        out[te] = base[te] + lib.fit_ridge(x[fit], (y - base)[fit]).predict(x[te])
    return out


def in_sample_gain(ref: np.ndarray, leak: np.ndarray, y: np.ndarray, base: np.ndarray) -> float:
    r = y - base
    full = np.column_stack([ref, leak])
    a = base + lib.fit_ridge(ref, r).predict(ref)
    b = base + lib.fit_ridge(full, r).predict(full)
    return float(np.abs(y - a).mean() - np.abs(y - b).mean())


def ceiling(
    df: pd.DataFrame,
    y: np.ndarray,
    base: np.ndarray,
    leak: np.ndarray,
    cohort: np.ndarray,
    n_all: dict[str, int],
) -> dict[str, Any]:
    """Walk-forward and in-sample gains of ``leak`` over the recalibration-only reference, on ``cohort``."""
    season = df["season"].to_numpy(int)[cohort]
    wk = df["wk"].to_numpy()[cohort]
    y, base, leak = y[cohort], base[cohort], leak[cohort]
    ref = base[:, None]
    out: dict[str, Any] = {}
    for label, tests in (("primary_2023_2025", PRIMARY), ("secondary_2019_2025", SECONDARY)):
        a = walk_forward(ref, y, base, season, tests)
        b = walk_forward(np.column_stack([ref, leak]), y, base, season, tests)
        m = np.isfinite(b)
        share = float(m.sum() / n_all[label])
        gain = lib.mae_gain(y[m], a[m], b[m], wk[m])
        out[label] = {
            "n": int(m.sum()),
            "share_of_all_games": round(share, 4),
            "mae_raw_base": round(float(np.abs(y[m] - base[m]).mean()), 4),
            "mae_reference": round(float(np.abs(y[m] - a[m]).mean()), 4),
            "mae_leaky": round(float(np.abs(y[m] - b[m]).mean()), 4),
            "mae_gain": gain,
            "mae_gain_all_games": [round(v * share, 4) for v in gain],
            "rmse_gain": lib.rmse_gain(y[m], a[m], b[m], wk[m]),
            "mae_gain_vs_raw_base": lib.mae_gain(y[m], base[m], b[m], wk[m]),
            "by_season": {
                str(s): round(float((np.abs(y - a) - np.abs(y - b))[season == s].mean()), 4) for s in tests
            },
        }
    m = np.isin(season, PRIMARY)
    real = in_sample_gain(ref[m], leak[m], y[m], base[m])
    rng = np.random.default_rng(lib.SEED)
    fake = []
    s_m = season[m]
    for _ in range(PLACEBO_N):
        order = np.arange(int(m.sum()))
        for s in PRIMARY:
            idx = np.flatnonzero(s_m == s)
            order[idx] = rng.permutation(idx)
        fake.append(in_sample_gain(ref[m], leak[m][order], y[m], base[m]))
    share = float(m.sum() / n_all["primary_2023_2025"])
    out["in_sample_cap_2023_2025"] = {
        "mae_gain": round(real, 4),
        "mae_gain_all_games": round(real * share, 4),
        "placebo_mean": round(float(np.mean(fake)), 4),
        "placebo_p97_5": round(float(np.quantile(fake, 0.975)), 4),
    }
    return out


def excess(
    df: pd.DataFrame, y: np.ndarray, base: np.ndarray, cohort: np.ndarray, flag: np.ndarray, n_all: int
) -> dict[str, Any]:
    """Descriptive: excess absolute error of flagged games (2023-2025) and the gain if all of it vanished."""
    m = cohort & np.isin(df["season"].to_numpy(int), PRIMARY)
    err = np.abs(y - base)[m]
    f = flag[m].astype(float)
    cols = np.column_stack([err * f, f, err * (1 - f), 1 - f])
    diff = lib.cluster_boot(cols, df["wk"].to_numpy()[m], lambda s: s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3])
    scale = float(f.sum() / n_all)
    return {
        "n_flagged": int(f.sum()),
        "n_cohort": int(m.sum()),
        "excess_mae": [round(v, 3) for v in diff],
        "all_games_gain_if_all_excess_vanished": [round(v * scale, 4) for v in diff],
    }


def qb_rows() -> list[dict[str, Any]]:
    return [
        r for r in lib.jsonl(lib.QB_ROWS) if lib.is_allowed(r["season"], r["kickoff_utc"]) and r.get("qb_id")
    ]


def qb_matrix(
    df: pd.DataFrame, rows: list[dict[str, Any]] | None = None
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, int]]:
    feats = lib.qb_features(qb_rows() if rows is None else rows)
    names = (*lib.QB_FEATURES, lib.QB_HINDSIGHT)
    home = np.full((len(df), len(names)), np.nan)
    away = np.full((len(df), len(names)), np.nan)
    for i, (e, h, a) in enumerate(zip(df["event_id"], df["home_id"], df["away_id"], strict=True)):
        for target, team in ((home, h), (away, a)):
            f = feats.get((e, str(team)))
            if f is not None:
                target[i] = [f[n] for n in names]
    cohort = np.isfinite(home).all(axis=1) & np.isfinite(away).all(axis=1)
    home, away = np.nan_to_num(home), np.nan_to_num(away)
    k = len(lib.QB_FEATURES)
    blocks = {
        "margin_Q1": (home - away)[:, :k],
        "margin_Q2": home - away,
        "total_Q1": (home + away)[:, :k],
        "total_Q2": home + away,
    }
    switch = [names.index(n) for n in ("backup", "changed", "offseason_new")]
    affected = (home[:, switch] + away[:, switch]).sum(axis=1) > 0
    counts = {n: int((home[cohort, i] + away[cohort, i] > 0).sum()) for i, n in enumerate(names[:4])}
    return blocks, cohort, affected, counts


def weather_frame(df: pd.DataFrame) -> pd.DataFrame:
    import cfb_weather_bound as wx  # on sys.path only after ``data`` has run

    wx.CACHE_DIR = lib.WEATHER_CACHE
    g = pd.DataFrame(
        {
            "home": df["home"],
            "game_class": df["game_class"],
            "neutral": df["neutral"].astype(bool),
            "season": df["season"].astype(int),
            "t_s": [int(lib.parse_utc(str(k)).timestamp()) for k in df["start_utc"]],
            "close_margin": 0.0,
        }
    )
    g = wx.attach_venues(g)
    hourly = wx.load_hourly("archive", wx.requirements(g, "archive"))
    means = wx.game_window_means(g, hourly, "")
    return pd.concat([g[["wx_eligible"]], means[["wind_mph", "precip_in", "cold_f"]]], axis=1)


def verdict(q: dict[str, Any], generous: dict[str, Any]) -> str:
    g = generous["primary_2023_2025"]["mae_gain_all_games"]
    c = q["primary_2023_2025"]["mae_gain_all_games"]
    if g[2] < USEFUL:
        return "NOT WORTH BUILDING"
    if c[0] >= USEFUL and c[1] > 0:
        return "WORTH CONSIDERING"
    return "UNDETERMINED"


def main() -> int:
    df, _ = data.load_games()
    season = df["season"].to_numpy(int)
    n_all = {
        "primary_2023_2025": int(np.isin(season, PRIMARY).sum()),
        "secondary_2019_2025": int(np.isin(season, SECONDARY).sum()),
    }
    blocks, qb_cohort, qb_affected, qb_counts = qb_matrix(df)
    weather = weather_frame(df)
    wind = weather["wind_mph"].to_numpy(float)
    precip = weather["precip_in"].to_numpy(float)
    cold = weather["cold_f"].to_numpy(float)
    wx_cohort = np.isfinite(wind) & np.isfinite(precip) & np.isfinite(cold)
    wind, precip, cold = (np.nan_to_num(v) for v in (wind, precip, cold))
    p = np.isin(season, PRIMARY)
    result: dict[str, Any] = {
        "label": "LEAKY UPPER BOUND: actual starter and observed weather; never servable",
        "inputs": data.input_hashes(),
        "games": n_all,
        "coverage": {
            "qb_cohort_primary": int((qb_cohort & p).sum()),
            "qb_games_with_a_flag_all_seasons": qb_counts,
            "qb_affected_primary": int((qb_cohort & qb_affected & p).sum()),
            "weather_eligible_primary": int((weather["wx_eligible"].to_numpy(bool) & p).sum()),
            "weather_cohort_primary": int((wx_cohort & p).sum()),
            "weather_cohort_by_season": {
                str(s): int((wx_cohort & (season == s)).sum()) for s in range(2017, 2026)
            },
            "windy_15mph_primary": int((wx_cohort & p & (wind >= 15)).sum()),
            "wet_primary": int((wx_cohort & p & (precip > 0.01)).sum()),
        },
        "results": {},
    }
    for target in ("margin", "total"):
        y = df[target].to_numpy(float)
        for model, column in (("v71", "mu" if target == "margin" else "tot"), ("v52", None)):
            if model == "v71":
                base = df[f"v71_{column}"].to_numpy(float)
                mu = df["v71_mu"].to_numpy(float)
            else:
                base = df["v5_mu" if target == "margin" else "v5_tot"].to_numpy(float)
                mu = df["v5_mu"].to_numpy(float)
            if target == "total":
                w = np.column_stack(
                    [wind, np.maximum(wind - 10, 0), precip, (precip > 0.01).astype(float), cold]
                )
            else:
                w = np.column_stack([wind, precip, cold, wind * mu / 10, precip * mu / 10, cold * mu / 10])
            block = {
                "qb_Q1": ceiling(df, y, base, blocks[f"{target}_Q1"], qb_cohort, n_all),
                "qb_Q2_hindsight": ceiling(df, y, base, blocks[f"{target}_Q2"], qb_cohort, n_all),
                "weather": ceiling(df, y, base, w, wx_cohort, n_all),
                "excess_qb_affected": excess(df, y, base, qb_cohort, qb_affected, n_all["primary_2023_2025"]),
                "excess_windy": excess(df, y, base, wx_cohort, wind >= 15, n_all["primary_2023_2025"]),
                "excess_wet": excess(df, y, base, wx_cohort, precip > 0.01, n_all["primary_2023_2025"]),
            }
            result["results"][f"{target}_{model}"] = block
        v = result["results"][f"{target}_v71"]
        result.setdefault("verdicts", {})[target] = {
            "quarterback": verdict(v["qb_Q1"], v["qb_Q2_hindsight"]),
            "weather": verdict(v["weather"], v["weather"]),
        }
    data.write_json("ncaaf8.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "inputs"}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
