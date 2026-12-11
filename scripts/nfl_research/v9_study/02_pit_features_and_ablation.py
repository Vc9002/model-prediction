# ruff: noqa -- exploratory script from the closed NFL v9 study, kept as run (docs/research/nfl_v9_study_2026-12-06.md)
"""Strictly point-in-time NFL feature engine & walk-forward ablation study (2016-2024).

2015 is warm-up. 2016-2024 is used for expanding-season walk-forward ablation
(each season S >= 2017 is predicted by models fit ONLY on seasons < S).
2025-2026 is STRICTLY EXCLUDED (locked holdout) during feature & architecture design.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from model_prediction.calibration import calibration_metrics  # noqa: E402

DATA_DIR = REPO / "outputs" / "nfl_research" / "v9_study"


def _normal_cdf(x: float, mean: float, sd: float) -> float:
    return 0.5 * (1.0 + math.erf((x - mean) / (sd * math.sqrt(2.0))))


def _clip_prob(p: float, eps: float = 1e-6) -> float:
    return max(eps, min(1.0 - eps, p))


def _logit(p: float) -> float:
    p = _clip_prob(p, 1e-6)
    return math.log(p / (1.0 - p))


def _sigmoid(z: float) -> float:
    if z >= 30.0:
        return 1.0 - 1e-13
    if z <= -30.0:
        return 1e-13
    return 1.0 / (1.0 + math.exp(-z))


@dataclass
class TeamState:
    elo: float = 1500.0
    off_pass_epa: float = 0.0
    def_pass_epa: float = 0.0
    off_rush_epa: float = 0.0
    def_rush_epa: float = 0.0
    off_sr: float = 0.40
    def_sr: float = 0.40
    off_exp: float = 0.08
    def_exp: float = 0.08
    off_sack: float = 0.065
    def_sack: float = 0.065
    off_rz_td: float = 0.58
    def_rz_td: float = 0.58
    off_margin_adj: float = 0.0
    pts_for_adj: float = 22.5
    pts_against_adj: float = 22.5
    pace_adj: float = 63.0
    pass_ratio: float = 0.57
    to_luck_ema: float = 0.0
    scoring_luck_ema: float = 0.0
    fg_oe_ema: float = 0.0
    pen_yds_ema: float = 52.0
    recent_qb_epa: float = 0.0
    last_qb_name: str | None = None
    last_gameday: str | None = None
    season_games: int = 0
    total_games: int = 0


@dataclass
class QBState:
    epa_per_db: float = -0.04
    cpoe: float = 0.0
    sack_rate: float = 0.068
    dropbacks: float = 0.0
    games: int = 0


def compute_pit_feature_table(
    schedule: pl.DataFrame,
    team_games: pl.DataFrame,
    qb_games: pl.DataFrame,
    *,
    max_season: int = 2024,
) -> list[dict[str, Any]]:
    """Compute strictly chronological PIT features per game (updated after each gameday)."""
    sched = schedule.filter(pl.col("season") <= max_season).sort(["gameday", "game_id"])
    t_map: dict[tuple[str, str], dict[str, Any]] = {}
    for r in team_games.filter(pl.col("season") <= max_season).iter_rows(named=True):
        t_map[(r["game_id"], r["team"])] = r

    # Primary QB per (game_id, team): highest attempts+carries in qb_games
    q_primary: dict[tuple[str, str], dict[str, Any]] = {}
    for r in qb_games.filter(pl.col("season") <= max_season).iter_rows(named=True):
        key = (r["game_id"], r["team"])
        cur = q_primary.get(key)
        db = float(r.get("attempts") or 0.0) + float(r.get("sacks_suffered") or 0.0)
        if cur is None or db > cur["_db"]:
            q_primary[key] = {**r, "_db": db}

    teams: dict[str, TeamState] = defaultdict(TeamState)
    qbs: dict[str, QBState] = defaultdict(QBState)
    league_pts_ema = 22.5
    current_season: int | None = None

    # Group by gameday so all games on the same date see identical pre-date ratings
    days = sched.partition_by("gameday", maintain_order=True)
    rows_out: list[dict[str, Any]] = []

    for day_df in days:
        day_rows = day_df.to_dicts()
        season = int(day_rows[0]["season"])

        # Season carryover regression at the start of a new season
        if current_season is not None and season != current_season:
            for st in teams.values():
                st.elo = 1500.0 + 0.67 * (st.elo - 1500.0)
                st.off_pass_epa *= 0.55
                st.def_pass_epa *= 0.55
                st.off_rush_epa *= 0.50
                st.def_rush_epa *= 0.50
                st.off_sr = 0.40 + 0.55 * (st.off_sr - 0.40)
                st.def_sr = 0.40 + 0.55 * (st.def_sr - 0.40)
                st.off_exp = 0.08 + 0.50 * (st.off_exp - 0.08)
                st.def_exp = 0.08 + 0.50 * (st.def_exp - 0.08)
                st.off_sack = 0.065 + 0.50 * (st.off_sack - 0.065)
                st.def_sack = 0.065 + 0.50 * (st.def_sack - 0.065)
                st.off_rz_td = 0.58 + 0.40 * (st.off_rz_td - 0.58)
                st.def_rz_td = 0.58 + 0.40 * (st.def_rz_td - 0.58)
                st.off_margin_adj *= 0.55
                st.pts_for_adj = league_pts_ema + 0.55 * (st.pts_for_adj - league_pts_ema)
                st.pts_against_adj = league_pts_ema + 0.55 * (st.pts_against_adj - league_pts_ema)
                st.pace_adj = 63.0 + 0.55 * (st.pace_adj - 63.0)
                st.pass_ratio = 0.57 + 0.60 * (st.pass_ratio - 0.57)
                st.to_luck_ema = 0.0
                st.scoring_luck_ema = 0.0
                st.fg_oe_ema *= 0.30
                st.pen_yds_ema = 52.0 + 0.40 * (st.pen_yds_ema - 52.0)
                st.season_games = 0
        current_season = season

        # 1. Emit strictly pre-game features for every game on this gameday
        for g in day_rows:
            ht, at = g["home_team"], g["away_team"]
            hs, as_ = teams[ht], teams[at]

            # PIT QB: most recent game's primary QB for each team (zero leakage)
            hq_state = qbs[hs.last_qb_name] if hs.last_qb_name else QBState()
            aq_state = qbs[as_.last_qb_name] if as_.last_qb_name else QBState()

            # Shrunk QB EPA/db toward rookie/backup baseline (-0.04)
            hq_shrunk_epa = (80.0 * (-0.02) + hq_state.dropbacks * hq_state.epa_per_db) / (
                80.0 + hq_state.dropbacks
            )
            aq_shrunk_epa = (80.0 * (-0.02) + aq_state.dropbacks * aq_state.epa_per_db) / (
                80.0 + aq_state.dropbacks
            )
            hq_shrunk_cpoe = (hq_state.dropbacks * hq_state.cpoe) / (100.0 + hq_state.dropbacks)
            aq_shrunk_cpoe = (aq_state.dropbacks * aq_state.cpoe) / (100.0 + aq_state.dropbacks)

            is_neutral = 1.0 if g["location"] == "Neutral" else 0.0
            is_dome = 1.0 if g["roof"] in ("dome", "closed") else 0.0
            is_div = float(g.get("div_game") or 0.0)
            is_po = 0.0 if g.get("game_type") == "REG" else 1.0

            h_rest = float(min(14, max(4, g["home_rest"])))
            a_rest = float(min(14, max(4, g["away_rest"])))
            rest_diff = max(-7.0, min(7.0, h_rest - a_rest))

            wind = 0.0 if is_dome else (float(g["wind"]) if g["wind"] is not None else np.nan)
            temp = 70.0 if is_dome else (float(g["temp"]) if g["temp"] is not None else np.nan)
            weather_avail = 1.0 if (is_dome or (not math.isnan(wind) and not math.isnan(temp))) else 0.0
            wind_val = 0.0 if math.isnan(wind) else wind
            temp_val = 65.0 if math.isnan(temp) else temp

            # Matchup expectations (symmetric between H & A when neutral)
            h_pass_match = 0.65 * hs.off_pass_epa + 0.35 * as_.def_pass_epa
            a_pass_match = 0.65 * as_.off_pass_epa + 0.35 * hs.def_pass_epa
            h_rush_match = 0.65 * hs.off_rush_epa + 0.35 * as_.def_rush_epa
            a_rush_match = 0.65 * as_.off_rush_epa + 0.35 * hs.def_rush_epa

            h_sr_match = 0.60 * hs.off_sr + 0.40 * as_.def_sr
            a_sr_match = 0.60 * as_.off_sr + 0.40 * hs.def_sr
            h_exp_match = 0.60 * hs.off_exp + 0.40 * as_.def_exp
            a_exp_match = 0.60 * as_.off_exp + 0.40 * hs.def_exp
            h_rz_match = 0.60 * hs.off_rz_td + 0.40 * as_.def_rz_td
            a_rz_match = 0.60 * as_.off_rz_td + 0.40 * hs.def_rz_td

            h_sack_pres = as_.def_sack - hs.off_sack
            a_sack_pres = hs.def_sack - as_.off_sack

            # Elo diff (raw, without HFA; HFA enters via is_home indicator!)
            elo_diff = (hs.elo - as_.elo) / 25.0

            # Projected points from pts_for/against ratings (neutralized)
            h_pts_proj = 0.5 * hs.pts_for_adj + 0.5 * as_.pts_against_adj
            a_pts_proj = 0.5 * as_.pts_for_adj + 0.5 * hs.pts_against_adj

            early_w = 0.5 * (max(0.0, 1.0 - hs.season_games / 5.0) + max(0.0, 1.0 - as_.season_games / 5.0))

            feat = {
                "game_id": g["game_id"],
                "season": season,
                "week": int(g["week"]),
                "gameday": str(g["gameday"]),
                "home_team": ht,
                "away_team": at,
                "result": float(g["result"]),
                "total": float(g["total"]),
                "market_margin": float(g["spread_line"]),  # positive = home favored
                "total_line": float(g["total_line"]),
                "home_prior_total": hs.total_games,
                "away_prior_total": as_.total_games,
                # Spread / margin antisymmetric features (flip sign under H<->A + is_home=0)
                "is_home": 1.0 - is_neutral,
                "is_home_modern": (1.0 - is_neutral) * (1.0 if season >= 2020 else 0.0),
                "elo_diff": elo_diff,
                "margin_adj_diff": hs.off_margin_adj - as_.off_margin_adj,
                "pts_proj_diff": h_pts_proj - a_pts_proj,
                "pass_epa_diff": h_pass_match - a_pass_match,
                "rush_epa_diff": h_rush_match - a_rush_match,
                "sr_diff": h_sr_match - a_sr_match,
                "exp_diff": h_exp_match - a_exp_match,
                "rz_diff": h_rz_match - a_rz_match,
                "pressure_diff": h_sack_pres - a_sack_pres,
                "qb_epa_diff": hq_shrunk_epa - aq_shrunk_epa,
                "qb_cpoe_diff": hq_shrunk_cpoe - aq_shrunk_cpoe,
                "qb_change_diff": (hq_shrunk_epa - hs.recent_qb_epa) - (aq_shrunk_epa - as_.recent_qb_epa),
                "to_luck_diff": as_.to_luck_ema
                - hs.to_luck_ema,  # positive = away was luckier -> regresses -> helps home
                "scoring_luck_diff": as_.scoring_luck_ema - hs.scoring_luck_ema,
                "fg_oe_diff": hs.fg_oe_ema - as_.fg_oe_ema,
                "pen_yds_diff": as_.pen_yds_ema - hs.pen_yds_ema,
                "rest_diff": rest_diff,
                "bye_diff": (1.0 if h_rest >= 12 else 0.0) - (1.0 if a_rest >= 12 else 0.0),
                "short_week_diff": (1.0 if a_rest <= 5 else 0.0) - (1.0 if h_rest <= 5 else 0.0),
                # Total symmetric features (invariant under H<->A)
                "pts_proj_sum": h_pts_proj + a_pts_proj,
                "league_pts_baseline": 2.0 * league_pts_ema,
                "pass_epa_sum": h_pass_match + a_pass_match,
                "rush_epa_sum": h_rush_match + a_rush_match,
                "sr_sum": (h_sr_match - 0.40) + (a_sr_match - 0.40),
                "exp_sum": (h_exp_match - 0.08) + (a_exp_match - 0.08),
                "rz_sum": (h_rz_match - 0.58) + (a_rz_match - 0.58),
                "qb_epa_sum": hq_shrunk_epa + aq_shrunk_epa,
                "pace_sum": (hs.pace_adj - 63.0) + (as_.pace_adj - 63.0),
                "pass_ratio_sum": (hs.pass_ratio - 0.57) + (as_.pass_ratio - 0.57),
                "sack_sum": (hs.off_sack - 0.065)
                + (as_.off_sack - 0.065)
                + (hs.def_sack - 0.065)
                + (as_.def_sack - 0.065),
                "pen_yds_sum": (hs.pen_yds_ema - 52.0) + (as_.pen_yds_ema - 52.0),
                "scoring_luck_sum": hs.scoring_luck_ema + as_.scoring_luck_ema,
                "abs_elo_diff": abs(elo_diff),
                "is_dome": is_dome,
                "is_div": is_div,
                "is_playoffs": is_po,
                "any_short_week": 1.0 if (h_rest <= 5 or a_rest <= 5) else 0.0,
                "any_bye": 1.0 if (h_rest >= 12 or a_rest >= 12) else 0.0,
                "wind_excess_10": max(0.0, wind_val - 10.0) if weather_avail else 0.0,
                "wind_excess_15": max(0.0, wind_val - 15.0) if weather_avail else 0.0,
                "cold_excess_40": max(0.0, 40.0 - temp_val) if weather_avail else 0.0,
                "weather_avail": weather_avail,
                "early_w": early_w,
                "abs_market_margin": abs(float(g["spread_line"])),
                "market_total_centered": float(g["total_line"]) - 45.0,
                "wind_x_pass": (max(0.0, wind_val - 10.0) if weather_avail else 0.0)
                * max(0.0, (hs.pass_ratio + as_.pass_ratio) - 1.14),
            }
            rows_out.append(feat)

        # 2. Strictly AFTER emitting features for this day, update ratings from completed games
        for g in day_rows:
            ht, at = g["home_team"], g["away_team"]
            hs, as_ = teams[ht], teams[at]
            h_score = float(g["home_score"])
            a_score = float(g["away_score"])
            margin = h_score - a_score
            is_neutral = g["location"] == "Neutral"
            hfa_elo = 0.0 if is_neutral else 45.0  # ~1.8 pts

            # Update Elo with FiveThirtyEight MOV multiplier
            exp_h = 1.0 / (1.0 + 10.0 ** (-((hs.elo + hfa_elo) - as_.elo) / 400.0))
            actual_h = 0.5 if margin == 0 else (1.0 if margin > 0 else 0.0)
            elo_diff_signed = (hs.elo + hfa_elo) - as_.elo
            mov_mult = math.log(abs(margin) + 1.0) * (
                2.2 / ((elo_diff_signed if margin > 0 else -elo_diff_signed) * 0.001 + 2.2)
            )
            k = 20.0 * mov_mult
            hs.elo += k * (actual_h - exp_h)
            as_.elo -= k * (actual_h - exp_h)

            # Update league pts baseline gently
            league_pts_ema = 0.995 * league_pts_ema + 0.005 * (0.5 * (h_score + a_score))

            h_row = t_map.get((g["game_id"], ht))
            a_row = t_map.get((g["game_id"], at))
            if h_row is None or a_row is None:
                continue

            # Pre-game snapshots for simultaneous opponent adjustment
            h_pre = (
                hs.off_pass_epa,
                hs.def_pass_epa,
                hs.off_rush_epa,
                hs.def_rush_epa,
                hs.off_sr,
                hs.def_sr,
                hs.off_exp,
                hs.def_exp,
                hs.off_margin_adj,
                hs.pts_for_adj,
                hs.pts_against_adj,
                hs.pace_adj,
            )
            a_pre = (
                as_.off_pass_epa,
                as_.def_pass_epa,
                as_.off_rush_epa,
                as_.def_rush_epa,
                as_.off_sr,
                as_.def_sr,
                as_.off_exp,
                as_.def_exp,
                as_.off_margin_adj,
                as_.pts_for_adj,
                as_.pts_against_adj,
                as_.pace_adj,
            )

            def _game_rates(row: dict[str, Any], pts_for: float, pts_against: float) -> dict[str, float]:
                att = float(row.get("attempts") or 0.0)
                car = float(row.get("carries") or 0.0)
                sacks = float(row.get("sacks_suffered") or 0.0)
                db = max(1.0, att + sacks)
                plays = max(1.0, att + car + sacks)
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
                # Expected points proxy from total EPA (~22.5 + net_epa)
                net_epa = float(row.get("passing_epa") or 0.0) + float(row.get("rushing_epa") or 0.0)
                pen_yds = float(row.get("penalty_yards") or 52.0)
                fg_oe = fgm - 0.84 * fga
                return {
                    "p_epa": p_epa,
                    "r_epa": r_epa,
                    "sr": sr,
                    "exp": exp,
                    "sack_r": sack_r,
                    "rz": rz,
                    "to_luck": to_luck,
                    "net_epa": net_epa,
                    "plays": plays,
                    "pass_ratio": att / max(1.0, att + car),
                    "pen_yds": pen_yds,
                    "fg_oe": fg_oe,
                    "pts_for": pts_for,
                    "pts_against": pts_against,
                }

            hr = _game_rates(h_row, h_score, a_score)
            ar = _game_rates(a_row, a_score, h_score)

            # Opponent-adjusted observations
            h_clipped_margin = max(-24.0, min(24.0, margin)) - (0.0 if is_neutral else 1.8)
            a_clipped_margin = -h_clipped_margin

            alpha_epa = 0.16
            alpha_sr = 0.14
            alpha_pts = 0.15
            alpha_luck = 0.25

            def _upd(
                st: TeamState,
                r: dict[str, float],
                opp_r: dict[str, float],
                opp_pre: tuple,
                clipped_m: float,
                hfa_pts: float,
            ) -> None:
                o_p, o_dp, o_r, o_dr, o_sr, o_dsr, o_exp, o_dexp, o_m, o_pf, o_pa, o_pace = opp_pre
                st.off_pass_epa = (1 - alpha_epa) * st.off_pass_epa + alpha_epa * (r["p_epa"] - o_dp)
                st.def_pass_epa = (1 - alpha_epa) * st.def_pass_epa + alpha_epa * (opp_r["p_epa"] - o_p)
                st.off_rush_epa = (1 - alpha_epa) * st.off_rush_epa + alpha_epa * (r["r_epa"] - o_dr)
                st.def_rush_epa = (1 - alpha_epa) * st.def_rush_epa + alpha_epa * (opp_r["r_epa"] - o_r)
                st.off_sr = (1 - alpha_sr) * st.off_sr + alpha_sr * (r["sr"] - (o_dsr - 0.40))
                st.def_sr = (1 - alpha_sr) * st.def_sr + alpha_sr * (opp_r["sr"] - (o_sr - 0.40))
                st.off_exp = (1 - alpha_sr) * st.off_exp + alpha_sr * (r["exp"] - (o_dexp - 0.08))
                st.def_exp = (1 - alpha_sr) * st.def_exp + alpha_sr * (opp_r["exp"] - (o_exp - 0.08))
                st.off_sack = (1 - alpha_sr) * st.off_sack + alpha_sr * r["sack_r"]
                st.def_sack = (1 - alpha_sr) * st.def_sack + alpha_sr * opp_r["sack_r"]
                st.off_rz_td = (1 - 0.10) * st.off_rz_td + 0.10 * r["rz"]
                st.def_rz_td = (1 - 0.10) * st.def_rz_td + 0.10 * opp_r["rz"]
                st.off_margin_adj = (1 - alpha_pts) * st.off_margin_adj + alpha_pts * (clipped_m + o_m)
                st.pts_for_adj = (1 - alpha_pts) * st.pts_for_adj + alpha_pts * (
                    r["pts_for"] - hfa_pts - (o_pa - league_pts_ema)
                )
                st.pts_against_adj = (1 - alpha_pts) * st.pts_against_adj + alpha_pts * (
                    r["pts_against"] + hfa_pts - (o_pf - league_pts_ema)
                )
                st.pace_adj = (1 - 0.15) * st.pace_adj + 0.15 * (
                    0.5 * (r["plays"] + opp_r["plays"]) - (o_pace - 63.0)
                )
                st.pass_ratio = (1 - 0.15) * st.pass_ratio + 0.15 * r["pass_ratio"]
                st.to_luck_ema = (1 - alpha_luck) * st.to_luck_ema + alpha_luck * r["to_luck"]
                # Scoring luck: actual margin minus net-EPA implied margin
                epa_implied_m = r["net_epa"] - opp_r["net_epa"]
                sc_luck = max(-18.0, min(18.0, (r["pts_for"] - r["pts_against"]) - epa_implied_m))
                st.scoring_luck_ema = (1 - alpha_luck) * st.scoring_luck_ema + alpha_luck * sc_luck
                st.fg_oe_ema = (1 - 0.15) * st.fg_oe_ema + 0.15 * r["fg_oe"]
                st.pen_yds_ema = (1 - 0.15) * st.pen_yds_ema + 0.15 * r["pen_yds"]
                st.season_games += 1
                st.total_games += 1

            hfa_side = 0.0 if is_neutral else 0.9
            _upd(hs, hr, ar, a_pre, h_clipped_margin, hfa_side)
            _upd(as_, ar, hr, h_pre, a_clipped_margin, -hfa_side)

            # Update QBs & team's recent QB baseline
            for team_code, st in ((ht, hs), (at, as_)):
                qrow = q_primary.get((g["game_id"], team_code))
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
                    q_sack = sacks / max(1.0, att + sacks)
                    qs = qbs[qname]
                    # Adaptive learning rate: fast early in career, steady EWMA later
                    w_q = max(0.12, min(0.35, db / (db + max(30.0, qs.dropbacks * 0.25))))
                    if qs.games == 0:
                        qs.epa_per_db = q_epa
                        qs.cpoe = q_cpoe
                        qs.sack_rate = q_sack
                    else:
                        qs.epa_per_db = (1 - w_q) * qs.epa_per_db + w_q * q_epa
                        qs.cpoe = (1 - w_q) * qs.cpoe + w_q * q_cpoe
                        qs.sack_rate = (1 - w_q) * qs.sack_rate + w_q * q_sack
                    qs.dropbacks += db
                    qs.games += 1

                    # Track team's trailing QB rating and most recent starter
                    q_shrunk = (80.0 * (-0.02) + qs.dropbacks * qs.epa_per_db) / (80.0 + qs.dropbacks)
                    st.recent_qb_epa = 0.75 * st.recent_qb_epa + 0.25 * q_shrunk
                    st.last_qb_name = qname

    return rows_out


def eval_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    return {
        "n": int(len(y_true)),
        "mae": round(float(np.mean(np.abs(err))), 4),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
        "bias": round(float(np.mean(y_pred - y_true)), 4),
    }


def eval_prob_metrics(probs: np.ndarray, outs: np.ndarray) -> dict[str, Any]:
    p_list = [float(_clip_prob(p, 1e-6)) for p in probs]
    y_list = [int(y) for y in outs]
    m = calibration_metrics(p_list, y_list)
    fav_hit = sum(1 for p, y in zip(p_list, y_list, strict=True) if (p >= 0.5) == bool(y)) / len(y_list)
    return {
        "n": len(y_list),
        "brier": round(float(m["brier_score"]), 5),
        "log_loss": round(float(m["log_loss"]), 5),
        "ece": round(float(m["expected_calibration_error"]), 4),
        "slope": round(float(m["calibration_slope"]), 3) if m["calibration_slope"] is not None else None,
        "intercept": round(float(m["calibration_intercept"]), 3)
        if m["calibration_intercept"] is not None
        else None,
        "fav_hit": round(float(fav_hit), 4),
    }


def walk_forward_ridge(
    df: pl.DataFrame,
    feature_cols: list[str],
    target_col: str,
    *,
    eval_seasons: list[int],
    fit_intercept: bool = True,
    alphas: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Expanding-season walk-forward RidgeCV predictions (fit on seasons < S, predict season S)."""
    preds = []
    trues = []
    seasons_out = []
    for s in eval_seasons:
        tr = df.filter(pl.col("season") < s)
        te = df.filter(pl.col("season") == s)
        X_tr = tr.select(feature_cols).to_numpy()
        y_tr = tr[target_col].to_numpy()
        X_te = te.select(feature_cols).to_numpy()
        y_te = te[target_col].to_numpy()
        scaler = StandardScaler(with_mean=fit_intercept)
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        model = RidgeCV(alphas=alphas, fit_intercept=fit_intercept)
        model.fit(X_tr_s, y_tr)
        p_te = model.predict(X_te_s)
        preds.append(p_te)
        trues.append(y_te)
        seasons_out.extend([s] * len(y_te))
    return np.concatenate(preds), np.concatenate(trues), seasons_out


def main() -> None:
    schedule = pl.read_parquet(DATA_DIR / "schedule_2015_2026.parquet")
    team_games = pl.read_parquet(DATA_DIR / "team_games_2015_2026.parquet")
    qb_games = pl.read_parquet(DATA_DIR / "qb_games_2015_2026.parquet")

    print("Building PIT features for 2015-2024 (2025-2026 locked)...")
    rows = compute_pit_feature_table(schedule, team_games, qb_games, max_season=2024)
    df = pl.DataFrame(rows)
    df_eval = df.filter(pl.col("season") >= 2016)
    print(f"Rows 2016-2024: {df_eval.height}")

    eval_seasons = list(range(2017, 2025))

    # =========================================================================
    # PART 1: PURE STRUCTURAL (MARKET-FREE) MODELS (2017-2024 walk-forward)
    # =========================================================================
    spread_struct_cols = [
        "is_home",
        "is_home_modern",
        "elo_diff",
        "margin_adj_diff",
        "pts_proj_diff",
        "pass_epa_diff",
        "rush_epa_diff",
        "sr_diff",
        "exp_diff",
        "rz_diff",
        "pressure_diff",
        "qb_epa_diff",
        "qb_cpoe_diff",
        "qb_change_diff",
        "to_luck_diff",
        "scoring_luck_diff",
        "fg_oe_diff",
        "pen_yds_diff",
        "rest_diff",
        "bye_diff",
        "short_week_diff",
    ]
    # Note: zero-intercept Ridge for pure H<->A antisymmetry (is_home carries HFA!)
    p_margin_struct, y_margin, s_list = walk_forward_ridge(
        df_eval, spread_struct_cols, "result", eval_seasons=eval_seasons, fit_intercept=False
    )
    p_margin_elo, _, _ = walk_forward_ridge(
        df_eval,
        ["is_home", "is_home_modern", "elo_diff"],
        "result",
        eval_seasons=eval_seasons,
        fit_intercept=False,
    )
    df_17_24 = df_eval.filter(pl.col("season") >= 2017)
    mkt_margin = df_17_24["market_margin"].to_numpy()

    print("\n=== PURE STRUCTURAL MARGIN (2017-2024 Walk-Forward, N=2196) ===")
    print("Elo-only structural:", eval_regression_metrics(y_margin, p_margin_elo))
    print("Full v9 structural :", eval_regression_metrics(y_margin, p_margin_struct))
    print("Market closing line:", eval_regression_metrics(y_margin, mkt_margin))

    # Winner probability from structural margin (walk-forward logistic on predicted margin)
    non_tie = y_margin != 0
    y_win = (y_margin > 0).astype(int)
    p_win_struct = []
    p_win_elo = []
    p_win_mkt = []
    y_win_eval = []
    for s in eval_seasons:
        if s == 2017:
            continue  # need 2017 OOF margin predictions to calibrate logistic win map for 2018+
        s_arr = np.array(s_list)
        tr_m = (s_arr < s) & non_tie
        te_m = (s_arr == s) & non_tie
        for p_arr, out_list in (
            (p_margin_struct, p_win_struct),
            (p_margin_elo, p_win_elo),
            (mkt_margin, p_win_mkt),
        ):
            lr = LogisticRegression(C=10.0)
            lr.fit(p_arr[tr_m].reshape(-1, 1), y_win[tr_m])
            out_list.append(lr.predict_proba(p_arr[te_m].reshape(-1, 1))[:, 1])
        y_win_eval.append(y_win[te_m])
    print("\n=== WINNER ACCURACY (2018-2024 Walk-Forward, non-ties) ===")
    y_w = np.concatenate(y_win_eval)
    print("Elo-only structural:", eval_prob_metrics(np.concatenate(p_win_elo), y_w))
    print("Full v9 structural :", eval_prob_metrics(np.concatenate(p_win_struct), y_w))
    print("Market closing line:", eval_prob_metrics(np.concatenate(p_win_mkt), y_w))

    # Pure structural total
    total_struct_cols = [
        "league_pts_baseline",
        "pts_proj_sum",
        "pass_epa_sum",
        "rush_epa_sum",
        "sr_sum",
        "exp_sum",
        "rz_sum",
        "qb_epa_sum",
        "pace_sum",
        "pass_ratio_sum",
        "sack_sum",
        "pen_yds_sum",
        "scoring_luck_sum",
        "abs_elo_diff",
        "is_dome",
        "is_div",
        "is_playoffs",
        "any_short_week",
        "any_bye",
        "wind_excess_10",
        "wind_excess_15",
        "cold_excess_40",
        "wind_x_pass",
    ]
    p_tot_struct, y_tot, _ = walk_forward_ridge(
        df_eval, total_struct_cols, "total", eval_seasons=eval_seasons, fit_intercept=True
    )
    p_tot_pts, _, _ = walk_forward_ridge(
        df_eval,
        ["league_pts_baseline", "pts_proj_sum", "is_dome"],
        "total",
        eval_seasons=eval_seasons,
        fit_intercept=True,
    )
    mkt_tot = df_17_24["total_line"].to_numpy()
    print("\n=== PURE STRUCTURAL TOTAL (2017-2024 Walk-Forward, N=2196) ===")
    print("Pts-only structural:", eval_regression_metrics(y_tot, p_tot_pts))
    print("Full v9 structural :", eval_regression_metrics(y_tot, p_tot_struct))
    print("Market closing line:", eval_regression_metrics(y_tot, mkt_tot))

    # =========================================================================
    # PART 2: MARKET-ANCHORED RESIDUAL & PROBABILITY MODELS (2017-2024)
    # =========================================================================
    # Target: residual = actual - market_line
    df_eval = df_eval.with_columns(
        (pl.col("result") - pl.col("market_margin")).alias("margin_res"),
        (pl.col("total") - pl.col("total_line")).alias("total_res"),
    )
    # Also add structural_minus_market from expanding OOF? Let's test raw features + market_margin!
    p_mres, y_mres, _ = walk_forward_ridge(
        df_eval,
        ["market_margin", *spread_struct_cols],
        "margin_res",
        eval_seasons=eval_seasons,
        fit_intercept=False,
        alphas=(10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
    )
    p_margin_anchored = mkt_margin + p_mres
    p_margin_blend90 = 0.90 * mkt_margin + 0.10 * p_margin_struct
    p_margin_blend80 = 0.80 * mkt_margin + 0.20 * p_margin_struct

    print("\n=== MARKET-ANCHORED MARGIN (2017-2024 Walk-Forward) ===")
    print("Market closing line   :", eval_regression_metrics(y_margin, mkt_margin))
    print("90/10 Market+Struct   :", eval_regression_metrics(y_margin, p_margin_blend90))
    print("80/20 Market+Struct   :", eval_regression_metrics(y_margin, p_margin_blend80))
    print("Anchored ResidualRidge:", eval_regression_metrics(y_margin, p_margin_anchored))

    # Total residual
    tot_res_cols = [
        "market_total_centered",
        "pts_proj_sum",
        "pass_epa_sum",
        "rush_epa_sum",
        "sr_sum",
        "exp_sum",
        "rz_sum",
        "qb_epa_sum",
        "pace_sum",
        "pass_ratio_sum",
        "sack_sum",
        "pen_yds_sum",
        "scoring_luck_sum",
        "abs_elo_diff",
        "abs_market_margin",
        "is_dome",
        "is_div",
        "is_playoffs",
        "any_short_week",
        "any_bye",
        "wind_excess_10",
        "wind_excess_15",
        "cold_excess_40",
        "wind_x_pass",
    ]
    p_tres, y_tres, _ = walk_forward_ridge(
        df_eval,
        tot_res_cols,
        "total_res",
        eval_seasons=eval_seasons,
        fit_intercept=True,
        alphas=(10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
    )
    p_tot_anchored = mkt_tot + p_tres
    p_tot_blend90 = 0.90 * mkt_tot + 0.10 * p_tot_struct
    p_tot_blend80 = 0.80 * mkt_tot + 0.20 * p_tot_struct

    print("\n=== MARKET-ANCHORED TOTAL (2017-2024 Walk-Forward) ===")
    print("Market closing line   :", eval_regression_metrics(y_tot, mkt_tot))
    print("90/10 Market+Struct   :", eval_regression_metrics(y_tot, p_tot_blend90))
    print("80/20 Market+Struct   :", eval_regression_metrics(y_tot, p_tot_blend80))
    print("Anchored ResidualRidge:", eval_regression_metrics(y_tot, p_tot_anchored))

    # Compare Spread Cover Probability (push-excluded) for 2018-2024
    non_sp_push = y_margin != mkt_margin
    y_cov = (y_margin > mkt_margin).astype(int)
    print("\n=== SPREAD COVER PROBABILITY vs CLOSING LINE (2018-2024, non-push) ===")
    s_arr = np.array(s_list)
    mask_18 = (s_arr >= 2018) & non_sp_push
    sd_sp = float(np.std(y_margin[s_arr < 2018] - mkt_margin[s_arr < 2018]))
    print(f"Pre-2018 empirical residual margin SD: {sd_sp:.3f}")
    for name, mu_arr in (
        ("Market 50%", mkt_margin),
        ("90/10 Normal", p_margin_blend90),
        ("80/20 Normal", p_margin_blend80),
        ("ResidualRidge Normal", p_margin_anchored),
    ):
        probs = np.array(
            [
                1.0 - _normal_cdf(float(k), float(mu), 13.0)
                for k, mu in zip(mkt_margin[mask_18], mu_arr[mask_18])
            ]
        )
        print(f"  {name:22s}:", eval_prob_metrics(probs, y_cov[mask_18]))

    # Compare Total O/U Probability (push-excluded) for 2018-2024
    non_tot_push = y_tot != mkt_tot
    y_over = (y_tot > mkt_tot).astype(int)
    print("\n=== TOTAL O/U PROBABILITY vs CLOSING LINE (2018-2024, non-push) ===")
    mask_tot_18 = (s_arr >= 2018) & non_tot_push
    sd_tot = float(np.std(y_tot[s_arr < 2018] - mkt_tot[s_arr < 2018]))
    print(f"Pre-2018 empirical residual total SD: {sd_tot:.3f}")
    for name, mu_arr in (
        ("Market 50%", mkt_tot),
        ("90/10 Normal", p_tot_blend90),
        ("80/20 Normal", p_tot_blend80),
        ("ResidualRidge Normal", p_tot_anchored),
    ):
        probs = np.array(
            [
                1.0 - _normal_cdf(float(k), float(mu), 13.2)
                for k, mu in zip(mkt_tot[mask_tot_18], mu_arr[mask_tot_18])
            ]
        )
        print(f"  {name:22s}:", eval_prob_metrics(probs, y_over[mask_tot_18]))


if __name__ == "__main__":
    main()
