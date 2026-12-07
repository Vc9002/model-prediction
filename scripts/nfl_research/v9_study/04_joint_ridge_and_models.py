# ruff: noqa -- exploratory script from the closed NFL v9 study, kept as run (docs/research/nfl_v9_study_2026-12-06.md)
"""Research Joint Ridge team/unit ratings + multi-feature Ridge/GBDT ablation (2016-2024).

Strictly point-in-time: ratings for season S, week W are solved ONLY using games
with gameday < current gameday. 2025-2026 stays locked.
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
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from model_prediction.calibration import calibration_metrics  # noqa: E402

DATA_DIR = REPO / "outputs" / "nfl_research" / "v9_study"


def _clip(p: float, eps: float = 1e-6) -> float:
    return max(eps, min(1.0 - eps, p))


def _norm_cdf(x: float, mu: float, sd: float) -> float:
    return 0.5 * (1.0 + math.erf((x - mu) / (sd * math.sqrt(2.0))))


def solve_symmetric_ridge_ratings(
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
    """Solve y_margin = hfa * is_home + theta_home - theta_away via weighted Ridge."""
    n_teams = len(team_to_idx)
    # Last param is HFA
    p = n_teams + 1
    A = np.zeros((p, p), dtype=np.float64)
    b = np.zeros(p, dtype=np.float64)
    for i in range(n_teams):
        A[i, i] = lam
    A[n_teams, n_teams] = 1.0  # weak prior around hfa_init
    b[n_teams] = 1.0 * hfa_init

    for g in games_hist:
        dt_days = max(0, current_day_ord - g["day_ord"])
        s_diff = current_season - g["season"]
        if s_diff > 2:
            continue
        w = math.exp(-math.log(2.0) * dt_days / halflife_days) * (season_carryover**s_diff)
        if w < 1e-4:
            continue
        hi = team_to_idx[g["home_team"]]
        ai = team_to_idx[g["away_team"]]
        y = float(g[target_key])
        if clip_val is not None:
            y = max(-clip_val, min(clip_val, y))
        ish = g["is_home"]
        # x has +1 at hi, -1 at ai, +ish at n_teams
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
    ratings = sol[:n_teams]
    ratings = ratings - np.mean(ratings)
    return ratings, float(sol[n_teams])


def solve_off_def_ridge_ratings(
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
    """Solve y_team_vs_opp = mu + hfa*is_home_off + O_team (+ or -) D_opp."""
    n_teams = len(team_to_idx)
    # Params: [O_0..O_{n-1}, D_0..D_{n-1}, mu, hfa]
    p = 2 * n_teams + 2
    A = np.zeros((p, p), dtype=np.float64)
    b = np.zeros(p, dtype=np.float64)
    for i in range(2 * n_teams):
        A[i, i] = lam
    A[2 * n_teams, 2 * n_teams] = 1e-3
    A[2 * n_teams + 1, 2 * n_teams + 1] = 1.0

    sign_d = 1.0 if symmetric_sum else -1.0
    mu_idx = 2 * n_teams
    hfa_idx = 2 * n_teams + 1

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
        ish = r["is_home_off"]  # +0.5 home, -0.5 away, 0 neutral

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
    off_mean = float(np.mean(off))
    def_mean = float(np.mean(deff))
    off = off - off_mean
    deff = deff - def_mean
    mu = float(sol[mu_idx]) + off_mean + sign_d * def_mean
    return off, deff, mu, float(sol[hfa_idx])


def build_joint_ridge_dataset(
    schedule: pl.DataFrame,
    team_games: pl.DataFrame,
    qb_games: pl.DataFrame,
    *,
    max_season: int = 2024,
) -> pl.DataFrame:
    """Build strictly PIT features combining Joint Ridge ratings, QB ratings, luck, and context."""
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

    # Per-team & per-QB chronological trackers
    qb_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {"epa_per_db": -0.02, "cpoe": 0.0, "sack_r": 0.068, "db": 0.0, "games": 0.0}
    )
    team_last_qb: dict[str, str | None] = defaultdict(lambda: None)
    team_recent_qb_epa: dict[str, float] = defaultdict(lambda: 0.0)
    team_to_luck: dict[str, float] = defaultdict(lambda: 0.0)
    team_fg_oe: dict[str, float] = defaultdict(lambda: 0.0)
    team_pen_yds: dict[str, float] = defaultdict(lambda: 52.0)
    team_season_games: dict[str, int] = defaultdict(int)
    elo: dict[str, float] = defaultdict(lambda: 1500.0)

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
                team_to_luck[t] = 0.0
                team_fg_oe[t] *= 0.30
                team_pen_yds[t] = 52.0 + 0.40 * (team_pen_yds[t] - 52.0)
                team_season_games[t] = 0
        current_season = season

        # Solve Joint Ridge ratings ONCE per gameday (only if season >= 2016)
        if season >= 2016 and len(games_hist) >= 50:
            r_marg_slow, hfa_marg = solve_symmetric_ridge_ratings(
                games_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=120.0,
                season_carryover=0.60,
                lam=6.0,
                target_key="margin",
                clip_val=24.0,
            )
            r_marg_fast, _ = solve_symmetric_ridge_ratings(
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
            r_net_epa, _ = solve_symmetric_ridge_ratings(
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
            r_net_sr, _ = solve_symmetric_ridge_ratings(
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

            # Off/Def decomposed ratings (note: here D > 0 means GOOD defense that SUPPRESSES opponent!)
            o_pts, d_pts, mu_pts, hfa_pts = solve_off_def_ridge_ratings(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=110.0,
                season_carryover=0.55,
                lam=8.0,
                val_key="pts_clipped",
            )
            o_pass, d_pass, mu_pass, _ = solve_off_def_ridge_ratings(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.55,
                lam=8.0,
                val_key="pass_epa",
            )
            o_rush, d_rush, mu_rush, _ = solve_off_def_ridge_ratings(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.50,
                lam=10.0,
                val_key="rush_epa",
            )
            o_sr, d_sr, mu_sr, _ = solve_off_def_ridge_ratings(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.55,
                lam=8.0,
                val_key="sr",
            )
            o_exp, d_exp, mu_exp, _ = solve_off_def_ridge_ratings(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.50,
                lam=12.0,
                val_key="exp",
            )
            o_pace, d_pace, mu_pace, _ = solve_off_def_ridge_ratings(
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
            o_rz, d_rz, mu_rz, _ = solve_off_def_ridge_ratings(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=100.0,
                season_carryover=0.40,
                lam=15.0,
                val_key="rz",
            )
            o_sack, d_sack, mu_sack, _ = solve_off_def_ridge_ratings(
                team_obs_hist,
                team_to_idx,
                current_season=season,
                current_day_ord=day_ord,
                halflife_days=90.0,
                season_carryover=0.50,
                lam=12.0,
                val_key="sack_r",
            )

            for g in day_rows:
                ht, at = g["home_team"], g["away_team"]
                hi, ai = team_to_idx[ht], team_to_idx[at]
                is_neutral = 1.0 if g["location"] == "Neutral" else 0.0
                is_home = 1.0 - is_neutral
                is_dome = 1.0 if g["roof"] in ("dome", "closed") else 0.0
                is_div = float(g.get("div_game") or 0.0)
                is_po = 0.0 if g.get("game_type") == "REG" else 1.0
                h_rest = float(min(14, max(4, g["home_rest"])))
                a_rest = float(min(14, max(4, g["away_rest"])))
                rest_diff = max(-7.0, min(7.0, h_rest - a_rest))

                wind = 0.0 if is_dome else (float(g["wind"]) if g["wind"] is not None else np.nan)
                temp = 70.0 if is_dome else (float(g["temp"]) if g["temp"] is not None else np.nan)
                w_avail = 1.0 if (is_dome or (not math.isnan(wind) and not math.isnan(temp))) else 0.0
                wind_val = 0.0 if math.isnan(wind) else wind
                temp_val = 65.0 if math.isnan(temp) else temp

                hq = (
                    qb_stats[team_last_qb[ht]]
                    if team_last_qb[ht]
                    else {"epa_per_db": -0.02, "cpoe": 0.0, "sack_r": 0.068, "db": 0.0}
                )
                aq = (
                    qb_stats[team_last_qb[at]]
                    if team_last_qb[at]
                    else {"epa_per_db": -0.02, "cpoe": 0.0, "sack_r": 0.068, "db": 0.0}
                )
                hq_epa = (80.0 * (-0.02) + hq["db"] * hq["epa_per_db"]) / (80.0 + hq["db"])
                aq_epa = (80.0 * (-0.02) + aq["db"] * aq["epa_per_db"]) / (80.0 + aq["db"])
                hq_cpoe = (hq["db"] * hq["cpoe"]) / (100.0 + hq["db"])
                aq_cpoe = (aq["db"] * aq["cpoe"]) / (100.0 + aq["db"])

                # Expected points from decomposed off/def Ridge (D > 0 suppresses scoring)
                h_pts_exp = mu_pts + 0.5 * hfa_pts * is_home + o_pts[hi] - d_pts[ai]
                a_pts_exp = mu_pts - 0.5 * hfa_pts * is_home + o_pts[ai] - d_pts[hi]

                h_pass_m = o_pass[hi] - d_pass[ai]
                a_pass_m = o_pass[ai] - d_pass[hi]
                h_rush_m = o_rush[hi] - d_rush[ai]
                a_rush_m = o_rush[ai] - d_rush[hi]
                h_sr_m = o_sr[hi] - d_sr[ai]
                a_sr_m = o_sr[ai] - d_sr[hi]
                h_exp_m = o_exp[hi] - d_exp[ai]
                a_exp_m = o_exp[ai] - d_exp[hi]
                h_rz_m = o_rz[hi] - d_rz[ai]
                a_rz_m = o_rz[ai] - d_rz[hi]
                h_sack_m = o_sack[hi] - d_sack[ai]
                a_sack_m = o_sack[ai] - d_sack[hi]

                # Rolling recent scoring baseline (trailing 64 games ~ 4 weeks)
                recent_tot_base = float(np.mean([x["total"] for x in games_hist[-64:]]))

                rows_out.append(
                    {
                        "game_id": g["game_id"],
                        "season": season,
                        "week": int(g["week"]),
                        "gameday": day_str,
                        "home_team": ht,
                        "away_team": at,
                        "result": float(g["result"]),
                        "total": float(g["total"]),
                        "market_margin": float(g["spread_line"]),
                        "total_line": float(g["total_line"]),
                        # Spread features (strictly antisymmetric under H<->A + is_home=0)
                        "is_home": is_home,
                        "is_home_modern": is_home * (1.0 if season >= 2020 else 0.0),
                        "elo_diff": (elo[ht] - elo[at]) / 25.0,
                        "ridge_marg_slow": r_marg_slow[hi] - r_marg_slow[ai],
                        "ridge_marg_fast": r_marg_fast[hi] - r_marg_fast[ai],
                        "ridge_net_epa": r_net_epa[hi] - r_net_epa[ai],
                        "ridge_net_sr": r_net_sr[hi] - r_net_sr[ai],
                        "pts_off_def_diff": (o_pts[hi] - d_pts[ai]) - (o_pts[ai] - d_pts[hi]),
                        "pass_diff": h_pass_m - a_pass_m,
                        "rush_diff": h_rush_m - a_rush_m,
                        "sr_diff": h_sr_m - a_sr_m,
                        "exp_diff": h_exp_m - a_exp_m,
                        "rz_diff": h_rz_m - a_rz_m,
                        "sack_diff": a_sack_m
                        - h_sack_m,  # positive = home has better pass protection / pass rush
                        "qb_epa_diff": hq_epa - aq_epa,
                        "qb_cpoe_diff": hq_cpoe - aq_cpoe,
                        "qb_change_diff": (hq_epa - team_recent_qb_epa[ht])
                        - (aq_epa - team_recent_qb_epa[at]),
                        "to_luck_diff": team_to_luck[at] - team_to_luck[ht],
                        "fg_oe_diff": team_fg_oe[ht] - team_fg_oe[at],
                        "pen_yds_diff": team_pen_yds[at] - team_pen_yds[ht],
                        "rest_diff": rest_diff,
                        "bye_diff": (1.0 if h_rest >= 12 else 0.0) - (1.0 if a_rest >= 12 else 0.0),
                        "short_week_diff": (1.0 if a_rest <= 5 else 0.0) - (1.0 if h_rest <= 5 else 0.0),
                        # Total features (strictly symmetric under H<->A)
                        "recent_tot_base": recent_tot_base - 45.0,
                        "pts_proj_sum_c": (h_pts_exp + a_pts_exp) - 45.0,
                        "pass_sum": h_pass_m + a_pass_m,
                        "rush_sum": h_rush_m + a_rush_m,
                        "sr_sum": h_sr_m + a_sr_m,
                        "exp_sum": h_exp_m + a_exp_m,
                        "rz_sum": h_rz_m + a_rz_m,
                        "sack_sum": h_sack_m + a_sack_m,
                        "pace_sum": o_pace[hi] + o_pace[ai],
                        "qb_epa_sum": hq_epa + aq_epa,
                        "abs_marg_struct": abs(r_marg_slow[hi] - r_marg_slow[ai]),
                        "abs_market_margin": abs(float(g["spread_line"])),
                        "market_total_c": float(g["total_line"]) - 45.0,
                        "is_dome": is_dome,
                        "is_div": is_div,
                        "is_playoffs": is_po,
                        "any_short_week": 1.0 if (h_rest <= 5 or a_rest <= 5) else 0.0,
                        "any_bye": 1.0 if (h_rest >= 12 or a_rest >= 12) else 0.0,
                        "wind_ex10": max(0.0, wind_val - 10.0) if w_avail else 0.0,
                        "wind_ex15": max(0.0, wind_val - 15.0) if w_avail else 0.0,
                        "cold_ex40": max(0.0, 40.0 - temp_val) if w_avail else 0.0,
                        "early_w": 0.5
                        * (
                            max(0.0, 1.0 - team_season_games[ht] / 5.0)
                            + max(0.0, 1.0 - team_season_games[at] / 5.0)
                        ),
                    }
                )

        # Update histories after emitting day_rows
        for g in day_rows:
            ht, at = g["home_team"], g["away_team"]
            h_score, a_score = float(g["home_score"]), float(g["away_score"])
            margin = h_score - a_score
            is_neutral = g["location"] == "Neutral"
            is_home = 0.0 if is_neutral else 1.0
            hfa_elo = 0.0 if is_neutral else 45.0

            exp_h = 1.0 / (1.0 + 10.0 ** (-((elo[ht] + hfa_elo) - elo[at]) / 400.0))
            actual_h = 0.5 if margin == 0 else (1.0 if margin > 0 else 0.0)
            elo_diff_signed = (elo[ht] + hfa_elo) - elo[at]
            mov_mult = math.log(abs(margin) + 1.0) * (
                2.2 / ((elo_diff_signed if margin > 0 else -elo_diff_signed) * 0.001 + 2.2)
            )
            k = 20.0 * mov_mult
            elo[ht] += k * (actual_h - exp_h)
            elo[at] -= k * (actual_h - exp_h)

            h_row = t_map.get((g["game_id"], ht))
            a_row = t_map.get((g["game_id"], at))
            if h_row is None or a_row is None:
                continue

            def _stats(row: dict[str, Any], pts: float) -> dict[str, float]:
                att = float(row.get("attempts") or 0.0)
                car = float(row.get("carries") or 0.0)
                sacks = float(row.get("sacks_suffered") or 0.0)
                db = max(1.0, att + sacks)
                plays = att + car + sacks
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
                net_epa = float(row.get("passing_epa") or 0.0) + float(row.get("rushing_epa") or 0.0)
                return {
                    "pts_clipped": max(3.0, min(45.0, pts)),
                    "pass_epa": p_epa,
                    "rush_epa": r_epa,
                    "sr": sr,
                    "exp": exp,
                    "sack_r": sack_r,
                    "rz": rz,
                    "plays": plays,
                    "net_epa": net_epa,
                    "to_luck": to_luck,
                    "fg_oe": fgm - 0.84 * fga,
                    "pen_yds": float(row.get("penalty_yards") or 52.0),
                }

            hs = _stats(h_row, h_score)
            as_ = _stats(a_row, a_score)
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
                team_fg_oe[tc] = 0.85 * team_fg_oe[tc] + 0.15 * st["fg_oe"]
                team_pen_yds[tc] = 0.85 * team_pen_yds[tc] + 0.15 * st["pen_yds"]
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


def walk_forward_eval(
    df: pl.DataFrame,
    cols: list[str],
    target: str,
    eval_seasons: list[int],
    *,
    fit_intercept: bool,
    alphas: tuple[float, ...] = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
    model_type: str = "ridge",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    preds, trues, seasons = [], [], []
    for s in eval_seasons:
        tr = df.filter(pl.col("season") < s)
        te = df.filter(pl.col("season") == s)
        X_tr = tr.select(cols).to_numpy()
        y_tr = tr[target].to_numpy()
        X_te = te.select(cols).to_numpy()
        y_te = te[target].to_numpy()
        if model_type == "ridge":
            sc = StandardScaler(with_mean=fit_intercept)
            X_tr_s = sc.fit_transform(X_tr)
            X_te_s = sc.transform(X_te)
            m = RidgeCV(alphas=alphas, fit_intercept=fit_intercept)
            m.fit(X_tr_s, y_tr)
            p_te = m.predict(X_te_s)
        else:
            m = HistGradientBoostingRegressor(
                max_depth=2,
                max_iter=80,
                learning_rate=0.05,
                min_samples_leaf=40,
                l2_regularization=10.0,
                random_state=42,
            )
            m.fit(X_tr, y_tr)
            p_te = m.predict(X_te)
        preds.append(p_te)
        trues.append(y_te)
        seasons.extend([s] * len(y_te))
    return np.concatenate(preds), np.concatenate(trues), np.array(seasons)


def reg_str(y: np.ndarray, p: np.ndarray) -> str:
    err = y - p
    return f"MAE={np.mean(np.abs(err)):.4f}, RMSE={np.sqrt(np.mean(err**2)):.4f}, Bias={np.mean(p - y):+.4f}"


def main() -> None:
    schedule = pl.read_parquet(DATA_DIR / "schedule_2015_2026.parquet")
    team_games = pl.read_parquet(DATA_DIR / "team_games_2015_2026.parquet")
    qb_games = pl.read_parquet(DATA_DIR / "qb_games_2015_2026.parquet")

    print("Building Joint Ridge PIT dataset (2016-2024)...")
    df = build_joint_ridge_dataset(schedule, team_games, qb_games, max_season=2024)
    print(f"Dataset shape: {df.shape}")

    eval_seasons = list(range(2017, 2025))
    df_ev = df.filter(pl.col("season") >= 2017)
    mkt_m = df_ev["market_margin"].to_numpy()
    mkt_t = df_ev["total_line"].to_numpy()

    # 1. Pure Structural Margin
    cols_sp_core = [
        "is_home",
        "is_home_modern",
        "elo_diff",
        "ridge_marg_slow",
        "ridge_marg_fast",
        "ridge_net_epa",
        "ridge_net_sr",
    ]
    cols_sp_full = cols_sp_core + [
        "pts_off_def_diff",
        "pass_diff",
        "rush_diff",
        "sr_diff",
        "exp_diff",
        "rz_diff",
        "sack_diff",
        "qb_epa_diff",
        "qb_cpoe_diff",
        "qb_change_diff",
        "to_luck_diff",
        "fg_oe_diff",
        "pen_yds_diff",
        "rest_diff",
        "bye_diff",
        "short_week_diff",
    ]
    p_sp_core, y_m, s_arr = walk_forward_eval(df, cols_sp_core, "result", eval_seasons, fit_intercept=False)
    p_sp_full, _, _ = walk_forward_eval(df, cols_sp_full, "result", eval_seasons, fit_intercept=False)
    p_sp_hgb, _, _ = walk_forward_eval(
        df, cols_sp_full, "result", eval_seasons, fit_intercept=False, model_type="hgb"
    )
    p_sp_elo, _, _ = walk_forward_eval(
        df, ["is_home", "is_home_modern", "elo_diff"], "result", eval_seasons, fit_intercept=False
    )

    print("\n=== PURE STRUCTURAL MARGIN (2017-2024 Walk-Forward, N=%d) ===" % len(y_m))
    print("Elo-only         :", reg_str(y_m, p_sp_elo))
    print("JointRidge Core  :", reg_str(y_m, p_sp_core))
    print("JointRidge Full  :", reg_str(y_m, p_sp_full))
    print("HGB Full         :", reg_str(y_m, p_sp_hgb))
    print("50/50 JR + HGB   :", reg_str(y_m, 0.5 * p_sp_full + 0.5 * p_sp_hgb))
    print("Market Close     :", reg_str(y_m, mkt_m))

    # 2021-2024 slice specifically
    m21 = s_arr >= 2021
    print("\n--- Pure Structural Margin (2021-2024 slice, N=%d) ---" % np.sum(m21))
    print("Elo-only         :", reg_str(y_m[m21], p_sp_elo[m21]))
    print("JointRidge Full  :", reg_str(y_m[m21], p_sp_full[m21]))
    print("Market Close     :", reg_str(y_m[m21], mkt_m[m21]))

    # 2. Pure Structural Total
    cols_tot_core = ["recent_tot_base", "pts_proj_sum_c", "is_dome", "wind_ex10", "wind_ex15", "cold_ex40"]
    cols_tot_full = cols_tot_core + [
        "pass_sum",
        "rush_sum",
        "sr_sum",
        "exp_sum",
        "rz_sum",
        "sack_sum",
        "pace_sum",
        "qb_epa_sum",
        "abs_marg_struct",
        "is_div",
        "is_playoffs",
        "any_short_week",
        "any_bye",
    ]
    p_tot_core, y_t, _ = walk_forward_eval(df, cols_tot_core, "total", eval_seasons, fit_intercept=True)
    p_tot_full, _, _ = walk_forward_eval(df, cols_tot_full, "total", eval_seasons, fit_intercept=True)
    p_tot_hgb, _, _ = walk_forward_eval(
        df, cols_tot_full, "total", eval_seasons, fit_intercept=True, model_type="hgb"
    )

    print("\n=== PURE STRUCTURAL TOTAL (2017-2024 Walk-Forward, N=%d) ===" % len(y_t))
    print("JointRidge Core  :", reg_str(y_t, p_tot_core))
    print("JointRidge Full  :", reg_str(y_t, p_tot_full))
    print("HGB Full         :", reg_str(y_t, p_tot_hgb))
    print("Market Close     :", reg_str(y_t, mkt_t))

    # 3. Winner accuracy (2018-2024)
    non_tie = y_m != 0
    y_w = (y_m > 0).astype(int)
    print("\n=== WINNER ACCURACY (2018-2024 Walk-Forward, non-ties) ===")
    for name, p_arr in (
        ("Elo", p_sp_elo),
        ("JR Core", p_sp_core),
        ("JR Full", p_sp_full),
        ("Market Close", mkt_m),
    ):
        pw, yw = [], []
        for s in range(2018, 2025):
            tr = (s_arr < s) & non_tie
            te = (s_arr == s) & non_tie
            lr = LogisticRegression(C=10.0)
            lr.fit(p_arr[tr].reshape(-1, 1), y_w[tr])
            pw.append(lr.predict_proba(p_arr[te].reshape(-1, 1))[:, 1])
            yw.append(y_w[te])
        pw_a, yw_a = np.concatenate(pw), np.concatenate(yw)
        m = calibration_metrics([_clip(p) for p in pw_a], yw_a.tolist())
        print(
            f"  {name:14s}: Brier={m['brier_score']:.5f}, LogLoss={m['log_loss']:.5f}, Slope={m['calibration_slope']:.3f}, Hit={np.mean((pw_a >= 0.5) == yw_a):.4f}"
        )

    # 4. Market-Anchored Margin & Cover Probability (2018-2024, both closing & opening lines!)
    # Check market blend weights w_mkt in [0.85, 0.90, 0.92, 0.95] AND Normal vs Student-t vs Empirical PMF
    print("\n=== MARKET-ANCHORED SPREAD COVER (2018-2024, non-push) ===")
    non_sp_push = y_m != mkt_m
    y_cov = (y_m > mkt_m).astype(int)
    m18 = (s_arr >= 2018) & non_sp_push

    # Empirical margin PMF from 2015-2016 (frozen pre-eval!)
    sched_pre = schedule.filter(pl.col("season") <= 2016)
    abs_m = sched_pre["result"].abs().to_list()
    # Symmetric empirical PMF over [-55, 55]
    counts: dict[int, float] = {m: 0.25 for m in range(-55, 56)}
    for val in abs_m:
        iv = int(round(abs(float(val))))
        if iv == 0:
            counts[0] += 1.0
        elif iv <= 55:
            counts[iv] += 0.5
            counts[-iv] += 0.5
    tot_c = sum(counts.values())
    sym_pmf = {m: c / tot_c for m, c in counts.items()}
    from model_prediction.models.nfl_structural_v5 import _tilt_distribution

    for w_mkt in (0.80, 0.88, 0.90, 0.93, 0.95):
        mu_blend = w_mkt * mkt_m + (1.0 - w_mkt) * p_sp_full
        # Normal with sd=12.85 (empirical residual sd)
        p_norm = np.array(
            [1.0 - _norm_cdf(float(k), float(mu), 12.85) for k, mu in zip(mkt_m[m18], mu_blend[m18])]
        )
        m_n = calibration_metrics([_clip(p) for p in p_norm], y_cov[m18].tolist())
        # Empirical PMF tilted to mu_blend (excluding push mass!)
        p_pmf = []
        for k, mu in zip(mkt_m[m18], mu_blend[m18]):
            tilted = _tilt_distribution(sym_pmf, float(mu))
            hc = sum(p for margin, p in tilted.items() if margin > float(k))
            ac = sum(p for margin, p in tilted.items() if margin < float(k))
            p_pmf.append(hc / (hc + ac) if (hc + ac) > 0 else 0.5)
        p_pmf_a = np.array(p_pmf)
        m_p = calibration_metrics([_clip(p) for p in p_pmf_a], y_cov[m18].tolist())
        print(
            f"  w={w_mkt:.2f} Normal(12.85): MAE={np.mean(np.abs(y_m[s_arr >= 2018] - mu_blend[s_arr >= 2018])):.4f} | Brier={m_n['brier_score']:.5f} LL={m_n['log_loss']:.5f} Slope={m_n['calibration_slope']:.3f} Hit={np.mean((p_norm >= 0.5) == y_cov[m18]):.4f}"
        )
        print(
            f"  w={w_mkt:.2f} EmpiricPMF   : MAE={np.mean(np.abs(y_m[s_arr >= 2018] - mu_blend[s_arr >= 2018])):.4f} | Brier={m_p['brier_score']:.5f} LL={m_p['log_loss']:.5f} Slope={m_p['calibration_slope']:.3f} Hit={np.mean((p_pmf_a >= 0.5) == y_cov[m18]):.4f}"
        )

    # 5. Market-Anchored Total & O/U (2018-2024)
    print("\n=== MARKET-ANCHORED TOTAL O/U (2018-2024, non-push) ===")
    non_tot_push = y_t != mkt_t
    y_ov = (y_t > mkt_t).astype(int)
    m18t = (s_arr >= 2018) & non_tot_push
    # Also test market + weather-only residual vs market + full structural blend
    p_tot_res_wx, _, _ = walk_forward_eval(
        df.with_columns((pl.col("total") - pl.col("total_line")).alias("tres")),
        ["is_dome", "wind_ex10", "wind_ex15", "cold_ex40", "market_total_c"],
        "tres",
        eval_seasons,
        fit_intercept=True,
        alphas=(30.0, 100.0, 300.0, 1000.0),
    )
    p_tot_wx = mkt_t + p_tot_res_wx

    for name, mu_arr in (
        ("w=0.90 JR Full", 0.90 * mkt_t + 0.10 * p_tot_full),
        ("w=0.93 JR Full", 0.93 * mkt_t + 0.07 * p_tot_full),
        ("w=0.95 JR Full", 0.95 * mkt_t + 0.05 * p_tot_full),
        ("Mkt + Wx/Dome Ridge", p_tot_wx),
        ("0.93*(Mkt+Wx)+0.07*JR", 0.93 * p_tot_wx + 0.07 * p_tot_full),
    ):
        p_norm = np.array(
            [1.0 - _norm_cdf(float(k), float(mu), 13.2) for k, mu in zip(mkt_t[m18t], mu_arr[m18t])]
        )
        m_n = calibration_metrics([_clip(p) for p in p_norm], y_ov[m18t].tolist())
        print(
            f"  {name:24s}: MAE={np.mean(np.abs(y_t[s_arr >= 2018] - mu_arr[s_arr >= 2018])):.4f} | Brier={m_n['brier_score']:.5f} LL={m_n['log_loss']:.5f} Slope={m_n['calibration_slope']:.3f} Hit={np.mean((p_norm >= 0.5) == y_ov[m18t]):.4f}"
        )

    # 6. Check opening lines (2023-2024)!
    openers = json.loads((REPO / "data/research/nfl_openers/openers_parsed.json").read_text(encoding="utf-8"))
    op_rows = []
    for idx, r in enumerate(df_ev.iter_rows(named=True)):
        o = openers.get(r["game_id"])
        if o and o.get("spread_open") is not None and o.get("total_open") is not None:
            op_rows.append((idx, float(o["spread_open"]), float(o["total_open"])))
    if op_rows:
        idxs = np.array([x[0] for x in op_rows])
        # Verify sign of spread_open vs market_margin!
        sp_op = np.array([x[1] for x in op_rows])
        tot_op = np.array([x[2] for x in op_rows])
        corr_same = np.corrcoef(sp_op, mkt_m[idxs])[0, 1]
        if corr_same < 0:
            sp_op = -sp_op
        print(
            f"\n=== OPENING LINES CHECK (N={len(idxs)}, 2023-2024, corr(open,close)={np.corrcoef(sp_op, mkt_m[idxs])[0, 1]:.3f}) ==="
        )
        print(
            "Opener Spread MAE:",
            np.mean(np.abs(y_m[idxs] - sp_op)),
            "Close MAE:",
            np.mean(np.abs(y_m[idxs] - mkt_m[idxs])),
        )
        print("JR Full Struct MAE:", np.mean(np.abs(y_m[idxs] - p_sp_full[idxs])))
        for w in (0.75, 0.80, 0.85, 0.90):
            mu_op = w * sp_op + (1.0 - w) * p_sp_full[idxs]
            mask_op = y_m[idxs] != sp_op
            y_c_op = (y_m[idxs][mask_op] > sp_op[mask_op]).astype(int)
            p_c_op = np.array(
                [1.0 - _norm_cdf(float(k), float(mu), 13.0) for k, mu in zip(sp_op[mask_op], mu_op[mask_op])]
            )
            m_op = calibration_metrics([_clip(p) for p in p_c_op], y_c_op.tolist())
            print(
                f"  Spread vs Open w={w:.2f}: MAE={np.mean(np.abs(y_m[idxs] - mu_op)):.4f} | Brier={m_op['brier_score']:.5f} LL={m_op['log_loss']:.5f} Slope={m_op['calibration_slope']:.3f} Hit={np.mean((p_c_op >= 0.5) == y_c_op):.4f}"
            )
        print(
            "Opener Total  MAE:",
            np.mean(np.abs(y_t[idxs] - tot_op)),
            "Close MAE:",
            np.mean(np.abs(y_t[idxs] - mkt_t[idxs])),
        )
        print("JR Full Total MAE:", np.mean(np.abs(y_t[idxs] - p_tot_full[idxs])))
        for w in (0.75, 0.80, 0.85, 0.90):
            mu_op = w * tot_op + (1.0 - w) * p_tot_full[idxs]
            mask_op = y_t[idxs] != tot_op
            y_o_op = (y_t[idxs][mask_op] > tot_op[mask_op]).astype(int)
            p_o_op = np.array(
                [1.0 - _norm_cdf(float(k), float(mu), 13.4) for k, mu in zip(tot_op[mask_op], mu_op[mask_op])]
            )
            m_op = calibration_metrics([_clip(p) for p in p_o_op], y_o_op.tolist())
            print(
                f"  Total  vs Open w={w:.2f}: MAE={np.mean(np.abs(y_t[idxs] - mu_op)):.4f} | Brier={m_op['brier_score']:.5f} LL={m_op['log_loss']:.5f} Slope={m_op['calibration_slope']:.3f} Hit={np.mean((p_o_op >= 0.5) == y_o_op):.4f}"
            )


if __name__ == "__main__":
    main()
