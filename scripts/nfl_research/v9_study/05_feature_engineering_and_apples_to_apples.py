# ruff: noqa -- exploratory script from the closed NFL v9 study, kept as run (docs/research/nfl_v9_study_2026-12-06.md)
"""Fast feature expansion, distribution testing, and apples-to-apples ablation (2016-2024).

2025-2026 remains strictly untouched / locked.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.linalg import solve as spd_solve
from scipy.optimize import minimize_scalar
from scipy.stats import t as student_t
from sklearn.linear_model import ElasticNetCV, LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from model_prediction.calibration import calibration_metrics  # noqa: E402

DATA_DIR = REPO / "outputs" / "nfl_research" / "v9_study"

# Stadium coordinates (lat, lon, tz_offset_et) for travel & timezone fatigue
TEAM_LOCATIONS: dict[str, tuple[float, float, int]] = {
    "ARI": (33.5276, -112.2626, -2),
    "ATL": (33.7553, -84.4006, 0),
    "BAL": (39.2780, -76.6227, 0),
    "BUF": (42.7738, -78.7870, 0),
    "CAR": (35.2258, -80.8528, 0),
    "CHI": (41.8623, -87.6167, -1),
    "CIN": (39.0954, -84.5160, 0),
    "CLE": (41.5061, -81.6995, 0),
    "DAL": (32.7473, -97.0945, -1),
    "DEN": (39.7439, -105.0201, -2),
    "DET": (42.3400, -83.0456, 0),
    "GB": (44.5013, -88.0622, -1),
    "HOU": (29.6847, -95.4107, -1),
    "IND": (39.7601, -86.1639, 0),
    "JAX": (30.3239, -81.6373, 0),
    "KC": (39.0489, -94.4839, -1),
    "LA": (33.9535, -118.3390, -3),
    "LAC": (33.9535, -118.3390, -3),
    "LV": (36.0909, -115.1833, -3),
    "MIA": (25.9580, -80.2389, 0),
    "MIN": (44.9736, -93.2575, -1),
    "NE": (42.0909, -71.2643, 0),
    "NO": (29.9511, -90.0812, -1),
    "NYG": (40.8135, -74.0745, 0),
    "NYJ": (40.8135, -74.0745, 0),
    "PHI": (39.9008, -75.1675, 0),
    "PIT": (40.4468, -80.0158, 0),
    "SEA": (47.5952, -122.3316, -3),
    "SF": (37.4032, -121.9698, -3),
    "TB": (27.9759, -82.5033, 0),
    "TEN": (36.1665, -86.7713, -1),
    "WAS": (38.9076, -76.8645, 0),
}


def _haversine_km(t1: str, t2: str) -> float:
    if t1 not in TEAM_LOCATIONS or t2 not in TEAM_LOCATIONS:
        return 0.0
    lat1, lon1, _ = TEAM_LOCATIONS[t1]
    lat2, lon2, _ = TEAM_LOCATIONS[t2]
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * 6371.0 * math.asin(math.sqrt(a))


def _clip(p: float, eps: float = 1e-6) -> float:
    return max(eps, min(1.0 - eps, p))


def _norm_cdf(x: float, mu: float, sd: float) -> float:
    return 0.5 * (1.0 + math.erf((x - mu) / (sd * math.sqrt(2.0))))


def solve_symmetric_ridge(
    games_hist: list[dict[str, Any]],
    team_to_idx: dict[str, int],
    *,
    current_season: int,
    current_day_ord: int,
    halflife_days: float,
    season_carryover: float,
    lam: float,
    target_key: str,
    clip_val: float | None = None,
    hfa_init: float = 1.8,
) -> tuple[np.ndarray, float]:
    n_teams = len(team_to_idx)
    p = n_teams + 1
    A = np.zeros((p, p), dtype=np.float64)
    b = np.zeros(p, dtype=np.float64)
    for i in range(n_teams):
        A[i, i] = lam
    A[n_teams, n_teams] = 1.0
    b[n_teams] = hfa_init

    for g in games_hist:
        s_diff = current_season - g["season"]
        if s_diff > 2:
            continue
        dt_days = max(0, current_day_ord - g["day_ord"])
        w = math.exp(-math.log(2.0) * dt_days / halflife_days) * (season_carryover**s_diff)
        if w < 1e-4:
            continue
        hi = team_to_idx[g["home_team"]]
        ai = team_to_idx[g["away_team"]]
        y = float(g[target_key])
        if clip_val is not None:
            y = max(-clip_val, min(clip_val, y))
        ish = g["is_home"]
        A[hi, hi] += w
        A[ai, ai] += w
        A[hi, ai] -= w
        A[ai, hi] -= w
        if ish != 0.0:
            A[hi, n_teams] += w * ish
            A[n_teams, hi] += w * ish
            A[ai, n_teams] -= w * ish
            A[n_teams, ai] -= w * ish
            A[n_teams, n_teams] += w * ish * ish
            b[n_teams] += w * ish * y
        b[hi] += w * y
        b[ai] -= w * y

    sol = spd_solve(A, b, assume_a="pos")
    ratings = sol[:n_teams] - np.mean(sol[:n_teams])
    return ratings, float(sol[n_teams])


def solve_off_def_ridge(
    team_obs_hist: list[dict[str, Any]],
    team_to_idx: dict[str, int],
    *,
    current_season: int,
    current_day_ord: int,
    halflife_days: float,
    season_carryover: float,
    lam: float,
    val_key: str,
    symmetric_sum: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    n_teams = len(team_to_idx)
    p = 2 * n_teams + 2
    A = np.zeros((p, p), dtype=np.float64)
    b = np.zeros(p, dtype=np.float64)
    for i in range(2 * n_teams):
        A[i, i] = lam
    mu_idx = 2 * n_teams
    hfa_idx = 2 * n_teams + 1
    A[mu_idx, mu_idx] = 1e-3
    A[hfa_idx, hfa_idx] = 1.0
    sign_d = 1.0 if symmetric_sum else -1.0

    for r in team_obs_hist:
        s_diff = current_season - r["season"]
        if s_diff > 2:
            continue
        dt_days = max(0, current_day_ord - r["day_ord"])
        w = math.exp(-math.log(2.0) * dt_days / halflife_days) * (season_carryover**s_diff)
        if w < 1e-4:
            continue
        ti = team_to_idx[r["team"]]
        oi = n_teams + team_to_idx[r["opp"]]
        y = float(r[val_key])
        ish = r["is_home_off"]
        A[ti, ti] += w
        A[oi, oi] += w
        A[ti, oi] += w * sign_d
        A[oi, ti] += w * sign_d
        A[ti, mu_idx] += w
        A[mu_idx, ti] += w
        A[oi, mu_idx] += w * sign_d
        A[mu_idx, oi] += w * sign_d
        A[mu_idx, mu_idx] += w
        if ish != 0.0:
            A[ti, hfa_idx] += w * ish
            A[hfa_idx, ti] += w * ish
            A[oi, hfa_idx] += w * sign_d * ish
            A[hfa_idx, oi] += w * sign_d * ish
            A[mu_idx, hfa_idx] += w * ish
            A[hfa_idx, mu_idx] += w * ish
            A[hfa_idx, hfa_idx] += w * ish * ish
            b[hfa_idx] += w * ish * y
        b[ti] += w * y
        b[oi] += w * sign_d * y
        b[mu_idx] += w * y

    sol = spd_solve(A, b, assume_a="pos")
    off = sol[:n_teams]
    deff = sol[n_teams : 2 * n_teams]
    off_mean, def_mean = float(np.mean(off)), float(np.mean(deff))
    return (
        off - off_mean,
        deff - def_mean,
        float(sol[mu_idx]) + off_mean + sign_d * def_mean,
        float(sol[hfa_idx]),
    )


def build_rich_dataset(
    schedule: pl.DataFrame,
    team_games: pl.DataFrame,
    qb_games: pl.DataFrame,
    *,
    max_season: int = 2024,
) -> pl.DataFrame:
    sched = schedule.filter(pl.col("season") <= max_season).sort(["gameday", "game_id"])
    all_teams = sorted(set(sched["home_team"].to_list()) | set(sched["away_team"].to_list()))
    team_to_idx = {t: i for i, t in enumerate(all_teams)}

    t_map = {
        (r["game_id"], r["team"]): r
        for r in team_games.filter(pl.col("season") <= max_season).iter_rows(named=True)
    }
    q_primary: dict[tuple[str, str], dict[str, Any]] = {}
    for r in qb_games.filter(pl.col("season") <= max_season).iter_rows(named=True):
        key = (r["game_id"], r["team"])
        cur = q_primary.get(key)
        db = float(r.get("attempts") or 0.0) + float(r.get("sacks_suffered") or 0.0)
        if cur is None or db > cur["_db"]:
            q_primary[key] = {**r, "_db": db}

    games_hist: list[dict[str, Any]] = []
    team_obs_hist: list[dict[str, Any]] = []
    qb_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {"epa_per_db": -0.02, "cpoe": 0.0, "sack_r": 0.068, "ypa": 6.8, "db": 0.0, "games": 0.0}
    )
    team_last_qb: dict[str, str | None] = defaultdict(lambda: None)
    team_recent_qb_epa: dict[str, float] = defaultdict(lambda: 0.0)
    team_to_luck: dict[str, float] = defaultdict(lambda: 0.0)
    team_int_luck: dict[str, float] = defaultdict(lambda: 0.0)
    team_scoring_luck: dict[str, float] = defaultdict(lambda: 0.0)
    team_fg_oe: dict[str, float] = defaultdict(lambda: 0.0)
    team_pen_yds: dict[str, float] = defaultdict(lambda: 52.0)
    team_pass_ratio: dict[str, float] = defaultdict(lambda: 0.57)
    team_season_games: dict[str, int] = defaultdict(int)
    elo: dict[str, float] = defaultdict(lambda: 1500.0)
    elo_fast: dict[str, float] = defaultdict(lambda: 1500.0)

    current_season: int | None = None
    days = sched.partition_by("gameday", maintain_order=True)
    rows_out: list[dict[str, Any]] = []

    for day_df in days:
        day_rows = day_df.to_dicts()
        season = int(day_rows[0]["season"])
        day_str = str(day_rows[0]["gameday"])
        day_ord = date.fromisoformat(day_str).toordinal()

        if current_season is not None and season != current_season:
            for t in all_teams:
                elo[t] = 1500.0 + 0.67 * (elo[t] - 1500.0)
                elo_fast[t] = 1500.0 + 0.50 * (elo_fast[t] - 1500.0)
                team_to_luck[t] = 0.0
                team_int_luck[t] = 0.0
                team_scoring_luck[t] = 0.0
                team_fg_oe[t] *= 0.30
                team_pen_yds[t] = 52.0 + 0.40 * (team_pen_yds[t] - 52.0)
                team_pass_ratio[t] = 0.57 + 0.55 * (team_pass_ratio[t] - 0.57)
                team_season_games[t] = 0
        current_season = season

        if season >= 2016 and len(games_hist) >= 50:
            r_marg_slow, _ = solve_symmetric_ridge(
                games_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=140.0,
                season_carryover=0.62,
                lam=6.0,
                target_key="margin",
                clip_val=24.0,
            )
            r_marg_fast, _ = solve_symmetric_ridge(
                games_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=45.0,
                season_carryover=0.45,
                lam=10.0,
                target_key="margin",
                clip_val=24.0,
            )
            r_net_epa, _ = solve_symmetric_ridge(
                games_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=100.0,
                season_carryover=0.55,
                lam=6.0,
                target_key="net_epa_pts",
                clip_val=28.0,
            )
            r_net_nypp, _ = solve_symmetric_ridge(
                games_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=100.0,
                season_carryover=0.55,
                lam=6.0,
                target_key="net_ypp",
                clip_val=None,
            )
            r_net_sr, _ = solve_symmetric_ridge(
                games_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=100.0,
                season_carryover=0.55,
                lam=6.0,
                target_key="net_sr",
                clip_val=None,
            )

            o_pts, d_pts, mu_pts, hfa_pts = solve_off_def_ridge(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=110.0,
                season_carryover=0.55,
                lam=8.0,
                val_key="pts_clipped",
            )
            o_pass, d_pass, _, _ = solve_off_def_ridge(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.55,
                lam=8.0,
                val_key="pass_epa",
            )
            o_rush, d_rush, _, _ = solve_off_def_ridge(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.50,
                lam=10.0,
                val_key="rush_epa",
            )
            o_nypa, d_nypa, _, _ = solve_off_def_ridge(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.55,
                lam=8.0,
                val_key="nypa",
            )
            o_ypc, d_ypc, _, _ = solve_off_def_ridge(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.50,
                lam=12.0,
                val_key="ypc",
            )
            o_sr, d_sr, _, _ = solve_off_def_ridge(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.55,
                lam=8.0,
                val_key="sr",
            )
            o_exp, d_exp, _, _ = solve_off_def_ridge(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.50,
                lam=12.0,
                val_key="exp",
            )
            o_pace, d_pace, _, _ = solve_off_def_ridge(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.50,
                lam=10.0,
                val_key="plays",
                symmetric_sum=True,
            )
            o_rz, d_rz, _, _ = solve_off_def_ridge(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=100.0,
                season_carryover=0.40,
                lam=15.0,
                val_key="rz",
            )
            o_sack, d_sack, _, _ = solve_off_def_ridge(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.50,
                lam=12.0,
                val_key="sack_r",
            )
            o_hits, d_hits, _, _ = solve_off_def_ridge(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.50,
                lam=12.0,
                val_key="qb_hit_r",
            )

            recent_tot_base = float(np.mean([x["total"] for x in games_hist[-64:]]))

            for g in day_rows:
                ht, at = g["home_team"], g["away_team"]
                hi, ai = team_to_idx[ht], team_to_idx[at]
                is_neutral = 1.0 if g["location"] == "Neutral" else 0.0
                is_home = 1.0 - is_neutral
                is_dome = 1.0 if g["roof"] in ("dome", "closed") else 0.0
                is_turf_out = 1.0 if (not is_dome and "turf" in str(g.get("surface") or "")) else 0.0
                is_div = float(g.get("div_game") or 0.0)
                is_po = 0.0 if g.get("game_type") == "REG" else 1.0
                h_rest = float(min(14, max(4, g["home_rest"])))
                a_rest = float(min(14, max(4, g["away_rest"])))
                rest_diff = max(-7.0, min(7.0, h_rest - a_rest))

                # Travel & timezone
                dist_km = _haversine_km(at, ht) if is_home else 0.0
                tz_h = TEAM_LOCATIONS.get(ht, (0, 0, 0))[2]
                tz_a = TEAM_LOCATIONS.get(at, (0, 0, 0))[2]
                # Positive = away team traveled east (West->East jet lag)
                eastbound_tz = max(0.0, float(tz_h - tz_a)) if is_home else 0.0

                wind = 0.0 if is_dome else (float(g["wind"]) if g["wind"] is not None else np.nan)
                temp = 70.0 if is_dome else (float(g["temp"]) if g["temp"] is not None else np.nan)
                w_avail = 1.0 if (is_dome or (not math.isnan(wind) and not math.isnan(temp))) else 0.0
                wind_val = 0.0 if math.isnan(wind) else wind
                temp_val = 65.0 if math.isnan(temp) else temp

                hq = (
                    qb_stats[team_last_qb[ht]]
                    if team_last_qb[ht]
                    else {"epa_per_db": -0.02, "cpoe": 0.0, "sack_r": 0.068, "ypa": 6.8, "db": 0.0}
                )
                aq = (
                    qb_stats[team_last_qb[at]]
                    if team_last_qb[at]
                    else {"epa_per_db": -0.02, "cpoe": 0.0, "sack_r": 0.068, "ypa": 6.8, "db": 0.0}
                )
                hq_epa = (80.0 * (-0.02) + hq["db"] * hq["epa_per_db"]) / (80.0 + hq["db"])
                aq_epa = (80.0 * (-0.02) + aq["db"] * aq["epa_per_db"]) / (80.0 + aq["db"])
                hq_cpoe = (hq["db"] * hq["cpoe"]) / (100.0 + hq["db"])
                aq_cpoe = (aq["db"] * aq["cpoe"]) / (100.0 + aq["db"])

                h_pts_exp = mu_pts + 0.5 * hfa_pts * is_home + o_pts[hi] - d_pts[ai]
                a_pts_exp = mu_pts - 0.5 * hfa_pts * is_home + o_pts[ai] - d_pts[hi]

                h_pass_m = o_pass[hi] - d_pass[ai]
                a_pass_m = o_pass[ai] - d_pass[hi]
                h_rush_m = o_rush[hi] - d_rush[ai]
                a_rush_m = o_rush[ai] - d_rush[hi]
                h_nypa_m = o_nypa[hi] - d_nypa[ai]
                a_nypa_m = o_nypa[ai] - d_nypa[hi]
                h_ypc_m = o_ypc[hi] - d_ypc[ai]
                a_ypc_m = o_ypc[ai] - d_ypc[hi]
                h_sr_m = o_sr[hi] - d_sr[ai]
                a_sr_m = o_sr[ai] - d_sr[hi]
                h_exp_m = o_exp[hi] - d_exp[ai]
                a_exp_m = o_exp[ai] - d_exp[hi]
                h_rz_m = o_rz[hi] - d_rz[ai]
                a_rz_m = o_rz[ai] - d_rz[hi]
                h_sack_m = o_sack[hi] - d_sack[ai]
                a_sack_m = o_sack[ai] - d_sack[hi]
                h_hits_m = o_hits[hi] - d_hits[ai]
                a_hits_m = o_hits[ai] - d_hits[hi]

                # Pass-funnel interaction: team pass_ratio * (opp def pass - opp def rush)
                h_funnel = (team_pass_ratio[ht] - 0.57) * (-d_pass[ai] + d_rush[ai])
                a_funnel = (team_pass_ratio[at] - 0.57) * (-d_pass[hi] + d_rush[hi])

                rows_out.append(
                    {
                        "game_id": g["game_id"],
                        "espn": str(g.get("espn") or ""),
                        "season": season,
                        "week": int(g["week"]),
                        "gameday": day_str,
                        "home_team": ht,
                        "away_team": at,
                        "result": float(g["result"]),
                        "total": float(g["total"]),
                        "market_margin": float(g["spread_line"]),
                        "total_line": float(g["total_line"]),
                        # Spread features
                        "is_home": is_home,
                        "is_home_modern": is_home * (1.0 if season >= 2020 else 0.0),
                        "elo_diff": (elo[ht] - elo[at]) / 25.0,
                        "elo_fast_diff": (elo_fast[ht] - elo_fast[at]) / 25.0,
                        "ridge_marg_slow": r_marg_slow[hi] - r_marg_slow[ai],
                        "ridge_marg_fast": r_marg_fast[hi] - r_marg_fast[ai],
                        "ridge_net_epa": r_net_epa[hi] - r_net_epa[ai],
                        "ridge_net_nypp": r_net_nypp[hi] - r_net_nypp[ai],
                        "ridge_net_sr": r_net_sr[hi] - r_net_sr[ai],
                        "pts_off_def_diff": (o_pts[hi] - d_pts[ai]) - (o_pts[ai] - d_pts[hi]),
                        "pass_diff": h_pass_m - a_pass_m,
                        "rush_diff": h_rush_m - a_rush_m,
                        "nypa_diff": h_nypa_m - a_nypa_m,
                        "ypc_diff": h_ypc_m - a_ypc_m,
                        "sr_diff": h_sr_m - a_sr_m,
                        "exp_diff": h_exp_m - a_exp_m,
                        "rz_diff": h_rz_m - a_rz_m,
                        "sack_diff": a_sack_m - h_sack_m,
                        "hits_diff": a_hits_m - h_hits_m,
                        "funnel_diff": h_funnel - a_funnel,
                        "qb_epa_diff": hq_epa - aq_epa,
                        "qb_cpoe_diff": hq_cpoe - aq_cpoe,
                        "qb_change_diff": (hq_epa - team_recent_qb_epa[ht])
                        - (aq_epa - team_recent_qb_epa[at]),
                        "to_luck_diff": team_to_luck[at] - team_to_luck[ht],
                        "int_luck_diff": team_int_luck[at] - team_int_luck[ht],
                        "scoring_luck_diff": team_scoring_luck[at] - team_scoring_luck[ht],
                        "fg_oe_diff": team_fg_oe[ht] - team_fg_oe[at],
                        "pen_yds_diff": team_pen_yds[at] - team_pen_yds[ht],
                        "rest_diff": rest_diff,
                        "bye_diff": (1.0 if h_rest >= 12 else 0.0) - (1.0 if a_rest >= 12 else 0.0),
                        "short_week_diff": (1.0 if a_rest <= 5 else 0.0) - (1.0 if h_rest <= 5 else 0.0),
                        "travel_1000km": dist_km / 1000.0,
                        "eastbound_tz": eastbound_tz,
                        # Total features
                        "recent_tot_base": recent_tot_base - 45.0,
                        "pts_proj_sum_c": (h_pts_exp + a_pts_exp) - 45.0,
                        "pass_sum": h_pass_m + a_pass_m,
                        "rush_sum": h_rush_m + a_rush_m,
                        "nypa_sum": h_nypa_m + a_nypa_m,
                        "ypc_sum": h_ypc_m + a_ypc_m,
                        "sr_sum": h_sr_m + a_sr_m,
                        "exp_sum": h_exp_m + a_exp_m,
                        "rz_sum": h_rz_m + a_rz_m,
                        "sack_sum": h_sack_m + a_sack_m,
                        "pace_sum": o_pace[hi] + o_pace[ai],
                        "qb_epa_sum": hq_epa + aq_epa,
                        "scoring_luck_sum": team_scoring_luck[ht] + team_scoring_luck[at],
                        "abs_marg_struct": abs(r_marg_slow[hi] - r_marg_slow[ai]),
                        "abs_market_margin": abs(float(g["spread_line"])),
                        "market_total_c": float(g["total_line"]) - 45.0,
                        "is_dome": is_dome,
                        "is_turf_out": is_turf_out,
                        "is_div": is_div,
                        "is_playoffs": is_po,
                        "any_short_week": 1.0 if (h_rest <= 5 or a_rest <= 5) else 0.0,
                        "any_bye": 1.0 if (h_rest >= 12 or a_rest >= 12) else 0.0,
                        "wind_ex10": max(0.0, wind_val - 10.0) if w_avail else 0.0,
                        "wind_ex15": max(0.0, wind_val - 15.0) if w_avail else 0.0,
                        "cold_ex40": max(0.0, 40.0 - temp_val) if w_avail else 0.0,
                        "wind_x_pass": (max(0.0, wind_val - 10.0) if w_avail else 0.0)
                        * max(0.0, (team_pass_ratio[ht] + team_pass_ratio[at]) - 1.14),
                        "is_den_home": 1.0 if (ht == "DEN" and is_home) else 0.0,
                    }
                )

        # Update histories
        for g in day_rows:
            ht, at = g["home_team"], g["away_team"]
            h_score, a_score = float(g["home_score"]), float(g["away_score"])
            margin = h_score - a_score
            is_neutral = g["location"] == "Neutral"
            is_home = 0.0 if is_neutral else 1.0
            hfa_elo = 0.0 if is_neutral else 45.0

            for e_dict, k_base in ((elo, 20.0), (elo_fast, 28.0)):
                exp_h = 1.0 / (1.0 + 10.0 ** (-((e_dict[ht] + hfa_elo) - e_dict[at]) / 400.0))
                actual_h = 0.5 if margin == 0 else (1.0 if margin > 0 else 0.0)
                ed = (e_dict[ht] + hfa_elo) - e_dict[at]
                mov = math.log(abs(margin) + 1.0) * (2.2 / ((ed if margin > 0 else -ed) * 0.001 + 2.2))
                k = k_base * mov
                e_dict[ht] += k * (actual_h - exp_h)
                e_dict[at] -= k * (actual_h - exp_h)

            h_row = t_map.get((g["game_id"], ht))
            a_row = t_map.get((g["game_id"], at))
            if h_row is None or a_row is None:
                continue

            def _stats(
                row: dict[str, Any], opp_row: dict[str, Any], pts: float, opp_pts: float
            ) -> dict[str, float]:
                att = float(row.get("attempts") or 0.0)
                car = float(row.get("carries") or 0.0)
                sacks = float(row.get("sacks_suffered") or 0.0)
                sack_yds = abs(float(row.get("sack_yards_lost") or 0.0))
                p_yds = float(row.get("passing_yards") or 0.0)
                r_yds = float(row.get("rushing_yards") or 0.0)
                db = max(1.0, att + sacks)
                plays = max(1.0, att + car + sacks)
                nypa = (p_yds - sack_yds) / db
                ypc = r_yds / max(1.0, car)
                ypp = (p_yds - sack_yds + r_yds) / plays
                p_epa = float(row.get("passing_epa") or 0.0) / db
                r_epa = float(row.get("rushing_epa") or 0.0) / max(1.0, car)
                sr = (
                    float(row.get("passing_first_downs") or 0.0)
                    + float(row.get("rushing_first_downs") or 0.0)
                ) / max(1.0, att + car)
                exp = (float(row.get("passing_20") or 0.0) + float(row.get("rushing_12") or 0.0)) / max(
                    1.0, att + car
                )
                sack_r = sacks / db
                hits_r = float(opp_row.get("def_qb_hits") or 0.0) / db
                tds = float(row.get("passing_tds") or 0.0) + float(row.get("rushing_tds") or 0.0)
                fga = float(row.get("fg_att") or 0.0)
                fgm = float(row.get("fg_made") or 0.0)
                rz = tds / max(1.0, tds + fga)
                fumb_own = float(row.get("fumble_recovery_own") or 0.0)
                fumb_opp = float(row.get("fumble_recovery_opp") or 0.0)
                fumb_tot = float(row.get("fumbles_total") or 0.0) + float(
                    row.get("def_fumbles_forced") or 0.0
                )
                to_luck = max(-0.5, min(0.5, (fumb_own + fumb_opp) / fumb_tot - 0.5)) if fumb_tot > 0 else 0.0
                ints_thrown = float(row.get("passing_interceptions") or 0.0) / max(1.0, att)
                net_epa = float(row.get("passing_epa") or 0.0) + float(row.get("rushing_epa") or 0.0)
                opp_net_epa = float(opp_row.get("passing_epa") or 0.0) + float(
                    opp_row.get("rushing_epa") or 0.0
                )
                sc_luck = max(-18.0, min(18.0, (pts - opp_pts) - (net_epa - opp_net_epa)))
                return {
                    "pts_clipped": max(3.0, min(45.0, pts)),
                    "pass_epa": p_epa,
                    "rush_epa": r_epa,
                    "nypa": nypa,
                    "ypc": ypc,
                    "ypp": ypp,
                    "sr": sr,
                    "exp": exp,
                    "sack_r": sack_r,
                    "qb_hit_r": hits_r,
                    "rz": rz,
                    "plays": plays,
                    "net_epa": net_epa,
                    "pass_ratio": att / max(1.0, att + car),
                    "to_luck": to_luck,
                    "int_luck": ints_thrown - 0.023,
                    "sc_luck": sc_luck,
                    "fg_oe": fgm - 0.84 * fga,
                    "pen_yds": float(row.get("penalty_yards") or 52.0),
                }

            hs = _stats(h_row, a_row, h_score, a_score)
            as_ = _stats(a_row, h_row, a_score, h_score)
            games_hist.append(
                {
                    "season": season,
                    "day_ord": day_ord,
                    "home_team": ht,
                    "away_team": at,
                    "is_home": is_home,
                    "margin": margin,
                    "total": h_score + a_score,
                    "net_epa_pts": hs["net_epa"] - as_["net_epa"],
                    "net_ypp": (hs["ypp"] - as_["ypp"]) * 12.0,
                    "net_sr": (hs["sr"] - as_["sr"]) * 60.0,
                }
            )
            team_obs_hist.append(
                {
                    "season": season,
                    "day_ord": day_ord,
                    "team": ht,
                    "opp": at,
                    "is_home_off": 0.5 * is_home,
                    **hs,
                }
            )
            team_obs_hist.append(
                {
                    "season": season,
                    "day_ord": day_ord,
                    "team": at,
                    "opp": ht,
                    "is_home_off": -0.5 * is_home,
                    **as_,
                }
            )

            for tc, st in ((ht, hs), (at, as_)):
                team_to_luck[tc] = 0.75 * team_to_luck[tc] + 0.25 * st["to_luck"]
                team_int_luck[tc] = 0.80 * team_int_luck[tc] + 0.20 * st["int_luck"]
                team_scoring_luck[tc] = 0.75 * team_scoring_luck[tc] + 0.25 * st["sc_luck"]
                team_fg_oe[tc] = 0.85 * team_fg_oe[tc] + 0.15 * st["fg_oe"]
                team_pen_yds[tc] = 0.85 * team_pen_yds[tc] + 0.15 * st["pen_yds"]
                team_pass_ratio[tc] = 0.85 * team_pass_ratio[tc] + 0.15 * st["pass_ratio"]
                team_season_games[tc] += 1

                qrow = q_primary.get((g["game_id"], tc))
                if qrow is None:
                    continue
                qname = str(qrow.get("player_display_name") or qrow.get("player_name") or "")
                att = float(qrow.get("attempts") or 0.0)
                sacks = float(qrow.get("sacks_suffered") or 0.0)
                car_q = float(qrow.get("carries") or 0.0)
                db = att + sacks + 0.5 * car_q
                if db >= 5.0 and qname:
                    q_epa = (
                        float(qrow.get("passing_epa") or 0.0) + 0.5 * float(qrow.get("rushing_epa") or 0.0)
                    ) / db
                    q_cpoe = float(qrow.get("passing_cpoe") or 0.0)
                    qs = qb_stats[qname]
                    w_q = max(0.12, min(0.35, db / (db + max(30.0, qs["db"] * 0.25))))
                    if qs["games"] == 0:
                        qs["epa_per_db"] = q_epa
                        qs["cpoe"] = q_cpoe
                    else:
                        qs["epa_per_db"] = (1 - w_q) * qs["epa_per_db"] + w_q * q_epa
                        qs["cpoe"] = (1 - w_q) * qs["cpoe"] + w_q * q_cpoe
                    qs["db"] += db
                    qs["games"] += 1
                    q_sh = (80.0 * (-0.02) + qs["db"] * qs["epa_per_db"]) / (80.0 + qs["db"])
                    team_recent_qb_epa[tc] = 0.75 * team_recent_qb_epa[tc] + 0.25 * q_sh
                    team_last_qb[tc] = qname

    return pl.DataFrame(rows_out)


def wf_ridge(
    df: pl.DataFrame,
    cols: list[str],
    target: str,
    eval_seasons: list[int],
    *,
    fit_intercept: bool,
    alphas: tuple[float, ...] = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    preds, trues, seasons = [], [], []
    last_coefs: dict[str, float] = {}
    for s in eval_seasons:
        tr = df.filter(pl.col("season") < s)
        te = df.filter(pl.col("season") == s)
        X_tr = tr.select(cols).to_numpy()
        y_tr = tr[target].to_numpy()
        X_te = te.select(cols).to_numpy()
        y_te = te[target].to_numpy()
        sc = StandardScaler(with_mean=fit_intercept)
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)
        m = RidgeCV(alphas=alphas, fit_intercept=fit_intercept)
        m.fit(X_tr_s, y_tr)
        preds.append(m.predict(X_te_s))
        trues.append(y_te)
        seasons.extend([s] * len(y_te))
        if s == eval_seasons[-1]:
            last_coefs = {c: round(float(w), 4) for c, w in zip(cols, m.coef_, strict=True)}
    return np.concatenate(preds), np.concatenate(trues), np.array(seasons), last_coefs


def main() -> None:
    schedule = pl.read_parquet(DATA_DIR / "schedule_2015_2026.parquet")
    team_games = pl.read_parquet(DATA_DIR / "team_games_2015_2026.parquet")
    qb_games = pl.read_parquet(DATA_DIR / "qb_games_2015_2026.parquet")

    print("Building rich PIT dataset (2016-2024)...")
    df = build_rich_dataset(schedule, team_games, qb_games, max_season=2024)
    eval_seasons = list(range(2017, 2025))
    df_ev = df.filter(pl.col("season") >= 2017)
    mkt_m = df_ev["market_margin"].to_numpy()
    mkt_t = df_ev["total_line"].to_numpy()

    sp_cols = [
        "is_home",
        "is_home_modern",
        "elo_diff",
        "elo_fast_diff",
        "ridge_marg_slow",
        "ridge_marg_fast",
        "ridge_net_epa",
        "ridge_net_nypp",
        "ridge_net_sr",
        "pts_off_def_diff",
        "pass_diff",
        "rush_diff",
        "nypa_diff",
        "ypc_diff",
        "sr_diff",
        "exp_diff",
        "rz_diff",
        "sack_diff",
        "hits_diff",
        "funnel_diff",
        "qb_epa_diff",
        "qb_cpoe_diff",
        "qb_change_diff",
        "to_luck_diff",
        "int_luck_diff",
        "scoring_luck_diff",
        "fg_oe_diff",
        "pen_yds_diff",
        "rest_diff",
        "bye_diff",
        "short_week_diff",
        "travel_1000km",
        "eastbound_tz",
    ]
    p_sp_rich, y_m, s_arr, sp_coefs = wf_ridge(df, sp_cols, "result", eval_seasons, fit_intercept=False)
    print("\n=== RICH PURE STRUCTURAL MARGIN (2017-2024 & 2021-2024) ===")
    print(
        "2017-2024 (N=2209): MAE=%.4f RMSE=%.4f Bias=%+.4f"
        % (
            np.mean(np.abs(y_m - p_sp_rich)),
            np.sqrt(np.mean((y_m - p_sp_rich) ** 2)),
            np.mean(p_sp_rich - y_m),
        )
    )
    m21 = s_arr >= 2021
    print(
        "2021-2024 (N=1139): MAE=%.4f RMSE=%.4f Bias=%+.4f (Mkt Close MAE=%.4f)"
        % (
            np.mean(np.abs(y_m[m21] - p_sp_rich[m21])),
            np.sqrt(np.mean((y_m[m21] - p_sp_rich[m21]) ** 2)),
            np.mean(p_sp_rich[m21] - y_m[m21]),
            np.mean(np.abs(y_m[m21] - mkt_m[m21])),
        )
    )
    print("Top spread std coefs:", sorted(sp_coefs.items(), key=lambda x: -abs(x[1]))[:12])

    tot_cols = [
        "recent_tot_base",
        "pts_proj_sum_c",
        "pass_sum",
        "rush_sum",
        "nypa_sum",
        "ypc_sum",
        "sr_sum",
        "exp_sum",
        "rz_sum",
        "sack_sum",
        "pace_sum",
        "qb_epa_sum",
        "scoring_luck_sum",
        "abs_marg_struct",
        "is_dome",
        "is_turf_out",
        "is_div",
        "is_playoffs",
        "any_short_week",
        "any_bye",
        "wind_ex10",
        "wind_ex15",
        "cold_ex40",
        "wind_x_pass",
        "is_den_home",
    ]
    p_tot_rich, y_t, _, tot_coefs = wf_ridge(df, tot_cols, "total", eval_seasons, fit_intercept=True)
    print("\n=== RICH PURE STRUCTURAL TOTAL (2017-2024 & 2021-2024) ===")
    print(
        "2017-2024 (N=2209): MAE=%.4f RMSE=%.4f Bias=%+.4f"
        % (
            np.mean(np.abs(y_t - p_tot_rich)),
            np.sqrt(np.mean((y_t - p_tot_rich) ** 2)),
            np.mean(p_tot_rich - y_t),
        )
    )
    print(
        "2021-2024 (N=1139): MAE=%.4f RMSE=%.4f Bias=%+.4f (Mkt Close MAE=%.4f)"
        % (
            np.mean(np.abs(y_t[m21] - p_tot_rich[m21])),
            np.sqrt(np.mean((y_t[m21] - p_tot_rich[m21]) ** 2)),
            np.mean(p_tot_rich[m21] - y_t[m21]),
            np.mean(np.abs(y_t[m21] - mkt_t[m21])),
        )
    )
    print("Top total std coefs:", sorted(tot_coefs.items(), key=lambda x: -abs(x[1]))[:12])

    # Apples-to-apples 2021-2024 Market-Anchored vs v7.2 / v7.1 (v7.2 margin MAE=9.7201, cover Brier=0.24902; v7.1 total MAE=10.2384, over Brier=0.24884)
    print("\n=== APPLES-TO-APPLES 2021-2024 MARKET-ANCHORED (N=1139) ===")
    non_sp_push21 = m21 & (y_m != mkt_m)
    y_cov21 = (y_m[non_sp_push21] > mkt_m[non_sp_push21]).astype(int)
    for w in (0.85, 0.90, 0.92, 0.94):
        mu = w * mkt_m + (1 - w) * p_sp_rich
        p_n = np.array(
            [
                1.0 - _norm_cdf(float(k), float(m), 12.80)
                for k, m in zip(mkt_m[non_sp_push21], mu[non_sp_push21])
            ]
        )
        mc = calibration_metrics([_clip(p) for p in p_n], y_cov21.tolist())
        print(
            f"  Spread w={w:.2f} Normal(12.8): MAE={np.mean(np.abs(y_m[m21] - mu[m21])):.4f} | Brier={mc['brier_score']:.5f} LL={mc['log_loss']:.5f} Slope={mc['calibration_slope']:.3f} ECE={mc['expected_calibration_error']:.4f} FavHit={np.mean((p_n >= 0.5) == y_cov21):.4f}"
        )

    # Test Total Market + Wx/Dome + Struct on 2021-2024
    p_tres_wx, _, _, _ = wf_ridge(
        df.with_columns((pl.col("total") - pl.col("total_line")).alias("tres")),
        ["is_dome", "wind_ex10", "wind_ex15", "cold_ex40", "market_total_c", "is_den_home"],
        "tres",
        eval_seasons,
        fit_intercept=True,
        alphas=(30.0, 100.0, 300.0, 1000.0),
    )
    non_tot_push21 = m21 & (y_t != mkt_t)
    y_ov21 = (y_t[non_tot_push21] > mkt_t[non_tot_push21]).astype(int)
    for name, mu in (
        ("w=0.90 Rich Struct", 0.90 * mkt_t + 0.10 * p_tot_rich),
        ("w=0.93 Rich Struct", 0.93 * mkt_t + 0.07 * p_tot_rich),
        ("0.93*(Mkt+Wx)+0.07*Rich", 0.93 * (mkt_t + p_tres_wx) + 0.07 * p_tot_rich),
    ):
        p_n = np.array(
            [
                1.0 - _norm_cdf(float(k), float(m), 13.10)
                for k, m in zip(mkt_t[non_tot_push21], mu[non_tot_push21])
            ]
        )
        mc = calibration_metrics([_clip(p) for p in p_n], y_ov21.tolist())
        print(
            f"  Total {name:24s}: MAE={np.mean(np.abs(y_t[m21] - mu[m21])):.4f} | Brier={mc['brier_score']:.5f} LL={mc['log_loss']:.5f} Slope={mc['calibration_slope']:.3f} ECE={mc['expected_calibration_error']:.4f} FavHit={np.mean((p_n >= 0.5) == y_ov21):.4f}"
        )

    # Opening lines check (join via espn id!)
    openers = json.loads((REPO / "data/research/nfl_openers/openers_parsed.json").read_text(encoding="utf-8"))
    op_rows = []
    for idx, r in enumerate(df_ev.iter_rows(named=True)):
        o = openers.get(r["espn"])
        if o and o.get("spread_open") is not None and o.get("total_open") is not None:
            op_rows.append((idx, float(o["spread_open"]), float(o["total_open"])))
    if op_rows:
        idxs = np.array([x[0] for x in op_rows])
        sp_op = np.array([x[1] for x in op_rows])
        tot_op = np.array([x[2] for x in op_rows])
        if np.corrcoef(sp_op, mkt_m[idxs])[0, 1] < 0:
            sp_op = -sp_op
        print(
            f"\n=== OPENING LINES CHECK (N={len(idxs)}, 2023-2024, corr_sp={np.corrcoef(sp_op, mkt_m[idxs])[0, 1]:.3f}, corr_tot={np.corrcoef(tot_op, mkt_t[idxs])[0, 1]:.3f}) ==="
        )
        print(
            f"Opener Spread MAE={np.mean(np.abs(y_m[idxs] - sp_op)):.4f}, Close={np.mean(np.abs(y_m[idxs] - mkt_m[idxs])):.4f}, Struct={np.mean(np.abs(y_m[idxs] - p_sp_rich[idxs])):.4f}"
        )
        for w in (0.70, 0.80, 0.85, 0.90):
            mu = w * sp_op + (1 - w) * p_sp_rich[idxs]
            mk = y_m[idxs] != sp_op
            yc = (y_m[idxs][mk] > sp_op[mk]).astype(int)
            pc = np.array([1.0 - _norm_cdf(float(k), float(m), 13.0) for k, m in zip(sp_op[mk], mu[mk])])
            mc = calibration_metrics([_clip(p) for p in pc], yc.tolist())
            print(
                f"  Spread vs Open w={w:.2f}: MAE={np.mean(np.abs(y_m[idxs] - mu)):.4f} | Brier={mc['brier_score']:.5f} LL={mc['log_loss']:.5f} Slope={mc['calibration_slope']:.3f} Hit={np.mean((pc >= 0.5) == yc):.4f}"
            )
        print(
            f"Opener Total  MAE={np.mean(np.abs(y_t[idxs] - tot_op)):.4f}, Close={np.mean(np.abs(y_t[idxs] - mkt_t[idxs])):.4f}, Struct={np.mean(np.abs(y_t[idxs] - p_tot_rich[idxs])):.4f}"
        )
        for w in (0.70, 0.80, 0.85, 0.90):
            mu = w * tot_op + (1 - w) * p_tot_rich[idxs]
            mk = y_t[idxs] != tot_op
            yo = (y_t[idxs][mk] > tot_op[mk]).astype(int)
            po = np.array([1.0 - _norm_cdf(float(k), float(m), 13.3) for k, m in zip(tot_op[mk], mu[mk])])
            mc = calibration_metrics([_clip(p) for p in po], yo.tolist())
            print(
                f"  Total  vs Open w={w:.2f}: MAE={np.mean(np.abs(y_t[idxs] - mu)):.4f} | Brier={mc['brier_score']:.5f} LL={mc['log_loss']:.5f} Slope={mc['calibration_slope']:.3f} Hit={np.mean((po >= 0.5) == yo):.4f}"
            )


if __name__ == "__main__":
    main()
