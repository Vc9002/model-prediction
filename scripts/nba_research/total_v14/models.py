"""NBA Total v14 Pure Basketball Matchup, Opponent-Adjusted Efficiency, & Player Feature Engine.

Zero market/sportsbook/Polymarket inputs anywhere in this module. Every feature for date `D`
uses strictly games completed on dates `< D` plus pre-tip injury availability (`DECISION_LEAD`).
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

import numpy as np

from model_prediction.features.nba_player_ratings import STAT_KEYS, GameBox

ALTITUDE_TEAMS = frozenset({"Denver Nuggets", "Utah Jazz"})
_IDX = {k: i for i, k in enumerate(STAT_KEYS)}

# Feature order for opponent-adjusted EWM team profiles
_TEAM_STAT_KEYS = (
    "ortg",
    "drtg",
    "adj_ortg",
    "adj_drtg",
    "pace",
    "ts_off",
    "ts_def",
    "fg3_off",
    "fg3_def",
    "oreb_off",
    "oreb_def",
    "tov_off",
    "tov_def",
    "ft_off",
    "ft_def",
    "pf_rate",
    "ast_rate",
    "disrupt_rate",
)


class _EwmBucket:
    """Maintains multi-half-life EWM moments strictly prior to query date."""

    def __init__(self, halflives: Sequence[float] = (8.0, 22.0)) -> None:
        self.halflives = tuple(float(h) for h in halflives)
        self.decays = tuple(0.5 ** (1.0 / h) for h in self.halflives)
        # (n_hl, n_stats) weight & sum buffers per (team_id, season_or_all)
        self.w: dict[tuple[str, int], np.ndarray] = defaultdict(
            lambda: np.zeros(len(self.halflives), dtype=float)
        )
        self.s: dict[tuple[str, int], np.ndarray] = defaultdict(
            lambda: np.zeros((len(self.halflives), len(_TEAM_STAT_KEYS)), dtype=float)
        )
        self.games_played: dict[str, int] = defaultdict(int)
        self.season_games: dict[tuple[str, int], int] = defaultdict(int)
        self.recent_dates: dict[str, deque[date]] = defaultdict(lambda: deque(maxlen=15))
        self.road_streak: dict[str, int] = defaultdict(int)

    def get(self, team_id: str, season_year: int, priors: np.ndarray, *, pseudo_w: float = 4.0) -> np.ndarray:
        """Return `(n_hl, n_stats)` shrunk EWM profiles (`season_year == 0` for all-season)."""
        key = (team_id, season_year)
        w = self.w[key]
        s = self.s[key]
        out = np.empty((len(self.halflives), len(_TEAM_STAT_KEYS)), dtype=float)
        for hi in range(len(self.halflives)):
            den = w[hi] + pseudo_w
            out[hi] = (s[hi] + pseudo_w * priors) / den
        return out

    def update(self, team_id: str, season_year: int, vec: np.ndarray, gdate: date, is_home: bool) -> None:
        for key in ((team_id, 0), (team_id, season_year)):
            w = self.w[key]
            s = self.s[key]
            for hi, dec in enumerate(self.decays):
                w[hi] = dec * w[hi] + 1.0
                s[hi] = dec * s[hi] + vec
        self.games_played[team_id] += 1
        self.season_games[(team_id, season_year)] += 1
        self.recent_dates[team_id].append(gdate)
        if is_home:
            self.road_streak[team_id] = 0
        else:
            self.road_streak[team_id] += 1


class MatchupBoxTracker:
    """Point-in-time NBA basketball team/matchup Four-Factors + pace + opponent-adjusted tracker."""

    def __init__(self, *, box_games: Sequence[GameBox] = ()) -> None:
        self._ewm = _EwmBucket(halflives=(8.0, 22.0))
        self._lg_prev_total: deque[float] = deque(maxlen=150)
        self._lg_prev_pace: deque[float] = deque(maxlen=150)
        self._lg_prev_ortg: deque[float] = deque(maxlen=150)
        self._lg_sea_total: dict[int, list[float]] = defaultdict(list)
        self._lg_sea_pace: dict[int, list[float]] = defaultdict(list)
        self._lg_sea_ortg: dict[int, list[float]] = defaultdict(list)
        self._cur_season: int | None = None
        # Trailing mean stats for opponent adjustment priors
        self._prior_vec = np.array(
            [
                112.0,
                112.0,
                0.0,
                0.0,
                99.0,
                0.57,
                0.57,
                0.14,
                0.14,
                0.24,
                0.24,
                0.14,
                0.14,
                0.25,
                0.25,
                0.20,
                0.28,
                0.13,
            ],
            dtype=float,
        )
        self._by_date: dict[str, list[GameBox]] = defaultdict(list)
        for g in box_games:
            self._by_date[g.date].append(g)

    def _league_priors(self, season_year: int) -> tuple[float, float, float, np.ndarray]:
        t_cur = self._lg_sea_total.get(season_year, [])
        p_cur = self._lg_sea_pace.get(season_year, [])
        o_cur = self._lg_sea_ortg.get(season_year, [])
        # Pad early season (< 120 games) with trailing prior regular-season games, then switch to 100% current season
        if len(t_cur) >= 120:
            t_vals, p_vals, o_vals = t_cur[-220:], p_cur[-220:], o_cur[-220:]
        else:
            pad_n = 120 - len(t_cur)
            t_vals = list(self._lg_prev_total)[-pad_n:] + t_cur
            p_vals = list(self._lg_prev_pace)[-pad_n:] + p_cur
            o_vals = list(self._lg_prev_ortg)[-pad_n:] + o_cur
        lg_tot = float(np.mean(t_vals)) if len(t_vals) >= 20 else 224.0
        lg_pace = float(np.mean(p_vals)) if len(p_vals) >= 20 else 99.0
        lg_ortg = float(np.mean(o_vals)) if len(o_vals) >= 20 else 113.0
        pvec = self._prior_vec.copy()
        pvec[0] = lg_ortg
        pvec[1] = lg_ortg
        pvec[4] = lg_pace
        return lg_tot, lg_pace, lg_ortg, pvec

    @staticmethod
    def _team_box_totals(g: GameBox, home: bool) -> dict[str, float]:
        sums = {k: 0.0 for k in STAT_KEYS}
        for p in g.side(home):
            for k, i in _IDX.items():
                sums[k] += float(p.stats[i])
        return sums

    @staticmethod
    def _rest_context(dates: deque[date], today_d: date) -> tuple[float, float, float]:
        if not dates:
            return 4.0, 0.0, 0.0
        last_d = dates[-1]
        rest = float(min(7, max(1, (today_d - last_d).days)))
        b2b = 1.0 if (today_d - last_d).days == 1 else 0.0
        in_7d = float(sum(1 for d in dates if 1 <= (today_d - d).days <= 7))
        return rest, b2b, in_7d

    def extract_game_features(self, g: GameBox) -> dict[str, float]:
        """Extract strictly pre-game basketball features for `g` (call BEFORE `advance_day`)."""
        sy = int(g.season_year)
        lg_tot, lg_pace, lg_ortg, pvec = self._league_priors(sy)
        # All-season EWM (hl=8, hl=22) + current-season isolated fast profile (hl=8)
        h_all = self._ewm.get(g.home_id, 0, pvec, pseudo_w=4.0)
        a_all = self._ewm.get(g.away_id, 0, pvec, pseudo_w=4.0)
        h_sea = self._ewm.get(g.home_id, sy, pvec, pseudo_w=6.0)
        a_sea = self._ewm.get(g.away_id, sy, pvec, pseudo_w=6.0)

        idx = {k: i for i, k in enumerate(_TEAM_STAT_KEYS)}
        # Blend 50% all-season hl8 + 50% current-season hl8 for fast form, keep hl22 for stability
        h_fast = 0.5 * h_all[0] + 0.5 * h_sea[0]
        a_fast = 0.5 * a_all[0] + 0.5 * a_sea[0]
        h_slow = h_all[1]
        a_slow = a_all[1]

        pace_h_f, pace_a_f = float(h_fast[idx["pace"]]), float(a_fast[idx["pace"]])
        pace_h_s, pace_a_s = float(h_slow[idx["pace"]]), float(a_slow[idx["pace"]])
        pace_mean_f = 0.5 * (pace_h_f + pace_a_f)
        pace_mean_s = 0.5 * (pace_h_s + pace_a_s)
        pace_min_f = min(pace_h_f, pace_a_f)
        pace_max_f = max(pace_h_f, pace_a_f)
        pace_geo_f = math.sqrt(max(60.0, pace_h_f) * max(60.0, pace_a_f))

        # Opponent-adjusted efficiency matchup: Home ORtg vs Away DRtg and vice versa
        h_ortg_f, h_drtg_f = float(h_fast[idx["ortg"]]), float(h_fast[idx["drtg"]])
        a_ortg_f, a_drtg_f = float(a_fast[idx["ortg"]]), float(a_fast[idx["drtg"]])
        h_adj_o_f, h_adj_d_f = float(h_fast[idx["adj_ortg"]]), float(h_fast[idx["adj_drtg"]])
        a_adj_o_f, a_adj_d_f = float(a_fast[idx["adj_ortg"]]), float(a_fast[idx["adj_drtg"]])
        h_adj_o_s, h_adj_d_s = float(h_slow[idx["adj_ortg"]]), float(h_slow[idx["adj_drtg"]])
        a_adj_o_s, a_adj_d_s = float(a_slow[idx["adj_ortg"]]), float(a_slow[idx["adj_drtg"]])

        exp_h_ortg_f = lg_ortg + 0.5 * (h_adj_o_f + a_adj_d_f)
        exp_a_ortg_f = lg_ortg + 0.5 * (a_adj_o_f + h_adj_d_f)
        exp_h_ortg_s = lg_ortg + 0.5 * (h_adj_o_s + a_adj_d_s)
        exp_a_ortg_s = lg_ortg + 0.5 * (a_adj_o_s + h_adj_d_s)

        mult_total_fast = (pace_geo_f / 100.0) * (exp_h_ortg_f + exp_a_ortg_f)
        mult_total_slow = (pace_mean_s / 100.0) * (exp_h_ortg_s + exp_a_ortg_s)
        raw_ortg_sum_f = 0.5 * ((h_ortg_f + a_drtg_f) + (a_ortg_f + h_drtg_f))
        mult_total_raw = (pace_mean_f / 100.0) * raw_ortg_sum_f

        # Four-factor stylistic collision terms
        shoot_3_collision = float(
            h_fast[idx["fg3_off"]] * a_fast[idx["fg3_def"]] + a_fast[idx["fg3_off"]] * h_fast[idx["fg3_def"]]
        )
        efg_collision = float(
            (h_fast[idx["ts_off"]] - a_fast[idx["ts_def"]]) + (a_fast[idx["ts_off"]] - h_fast[idx["ts_def"]])
        )
        oreb_collision = float(
            h_fast[idx["oreb_off"]] * a_fast[idx["oreb_def"]]
            + a_fast[idx["oreb_off"]] * h_fast[idx["oreb_def"]]
        )
        ft_foul_collision = float(
            h_fast[idx["ft_off"]] * a_fast[idx["pf_rate"]] + a_fast[idx["ft_off"]] * h_fast[idx["pf_rate"]]
        )
        tov_collision = float(
            h_fast[idx["tov_off"]] * a_fast[idx["tov_def"]] + a_fast[idx["tov_off"]] * h_fast[idx["tov_def"]]
        )
        combined_pf_rate = float(h_fast[idx["pf_rate"]] + a_fast[idx["pf_rate"]])
        combined_disrupt = float(h_fast[idx["disrupt_rate"]] + a_fast[idx["disrupt_rate"]])
        combined_ast_rate = float(h_fast[idx["ast_rate"]] + a_fast[idx["ast_rate"]])

        # Schedule / Travel / Altitude
        today_d = date.fromisoformat(g.date)
        rest_h, b2b_h, g7_h = self._rest_context(self._ewm.recent_dates[g.home_id], today_d)
        rest_a, b2b_a, g7_a = self._rest_context(self._ewm.recent_dates[g.away_id], today_d)
        road_streak_a = float(min(7, self._ewm.road_streak[g.away_id]))
        alt_away_tired = 1.0 if (g.home_name in ALTITUDE_TEAMS and (b2b_a > 0 or road_streak_a >= 2)) else 0.0
        sea_progress = min(
            1.0,
            0.5 * (self._ewm.season_games[(g.home_id, sy)] + self._ewm.season_games[(g.away_id, sy)]) / 25.0,
        )

        return {
            "lg_tot_45": lg_tot,
            "lg_pace_45": lg_pace,
            "lg_ortg_45": lg_ortg,
            "mult_total_fast": float(mult_total_fast),
            "mult_total_slow": float(mult_total_slow),
            "mult_total_raw": float(mult_total_raw),
            "pace_mean_f": float(pace_mean_f),
            "pace_mean_s": float(pace_mean_s),
            "pace_min_f": float(pace_min_f),
            "pace_max_f": float(pace_max_f),
            "pace_diff_f": float(pace_max_f - pace_min_f),
            "pace_geo_f": float(pace_geo_f),
            "exp_ortg_sum_f": float(exp_h_ortg_f + exp_a_ortg_f),
            "exp_ortg_sum_s": float(exp_h_ortg_s + exp_a_ortg_s),
            "adj_margin_f": float((exp_h_ortg_f - exp_a_ortg_f) * (pace_geo_f / 100.0)),
            "shoot_3_collision": shoot_3_collision,
            "efg_collision": efg_collision,
            "oreb_collision": oreb_collision,
            "ft_foul_collision": ft_foul_collision,
            "tov_collision": tov_collision,
            "combined_pf_rate": combined_pf_rate,
            "combined_disrupt": combined_disrupt,
            "combined_ast_rate": combined_ast_rate,
            "rest_h": rest_h,
            "rest_a": rest_a,
            "b2b_h": b2b_h,
            "b2b_a": b2b_a,
            "both_b2b": b2b_h * b2b_a,
            "g7_h": g7_h,
            "g7_a": g7_a,
            "road_streak_a": road_streak_a,
            "alt_away_tired": alt_away_tired,
            "sea_progress": float(sea_progress),
            "is_playoff": 1.0 if g.playoff else 0.0,
        }

    def advance_game(self, g: GameBox) -> None:
        """Update tracker AFTER extracting features for date `g.date`."""
        poss = g.possessions()
        if poss is None or poss <= 50.0 or not g.players:
            return
        gdate = date.fromisoformat(g.date)
        hs = float(g.home_score)
        as_ = float(g.away_score)
        ortg_h = 100.0 * hs / poss
        ortg_a = 100.0 * as_ / poss

        # Prior opposing ratings strictly BEFORE updating
        sy = int(g.season_year)
        if self._cur_season is not None and sy != self._cur_season:
            prev_t = self._lg_sea_total.get(self._cur_season, [])
            prev_p = self._lg_sea_pace.get(self._cur_season, [])
            prev_o = self._lg_sea_ortg.get(self._cur_season, [])
            self._lg_prev_total.extend(prev_t[-150:])
            self._lg_prev_pace.extend(prev_p[-150:])
            self._lg_prev_ortg.extend(prev_o[-150:])
        self._cur_season = sy

        _, _, lg_ortg, pvec = self._league_priors(sy)
        idx = {k: i for i, k in enumerate(_TEAM_STAT_KEYS)}
        opp_a_drtg = float(self._ewm.get(g.away_id, 0, pvec)[1, idx["drtg"]])
        opp_h_drtg = float(self._ewm.get(g.home_id, 0, pvec)[1, idx["drtg"]])
        opp_a_ortg = float(self._ewm.get(g.away_id, 0, pvec)[1, idx["ortg"]])
        opp_h_ortg = float(self._ewm.get(g.home_id, 0, pvec)[1, idx["ortg"]])

        hb = self._team_box_totals(g, home=True)
        ab = self._team_box_totals(g, home=False)

        def _vec(
            own_pts: float,
            opp_pts: float,
            own_ortg: float,
            opp_ortg: float,
            b_own: dict[str, float],
            b_opp: dict[str, float],
            opp_d_prior: float,
            opp_o_prior: float,
        ) -> np.ndarray:
            fga_o = max(1.0, b_own["fga"])
            fga_d = max(1.0, b_opp["fga"])
            ts_o = own_pts / (2.0 * (fga_o + 0.44 * b_own["fta"]))
            ts_d = opp_pts / (2.0 * (fga_d + 0.44 * b_opp["fta"]))
            reb_o_den = max(1.0, b_own["oreb"] + b_opp["dreb"])
            reb_d_den = max(1.0, b_opp["oreb"] + b_own["dreb"])
            return np.array(
                [
                    own_ortg,
                    opp_ortg,
                    own_ortg - opp_d_prior,
                    opp_ortg - opp_o_prior,
                    poss,
                    ts_o,
                    ts_d,
                    b_own["fg3m"] / fga_o,
                    b_opp["fg3m"] / fga_d,
                    b_own["oreb"] / reb_o_den,
                    b_opp["oreb"] / reb_d_den,
                    b_own["tov"] / poss,
                    b_opp["tov"] / poss,
                    b_own["fta"] / fga_o,
                    b_opp["fta"] / fga_d,
                    b_own["pf"] / poss,
                    b_own["ast"] / fga_o,
                    (b_own["stl"] + b_own["blk"]) / poss,
                ],
                dtype=float,
            )

        hv = _vec(hs, as_, ortg_h, ortg_a, hb, ab, opp_a_drtg, opp_a_ortg)
        av = _vec(as_, hs, ortg_a, ortg_h, ab, hb, opp_h_drtg, opp_h_ortg)
        self._ewm.update(g.home_id, int(g.season_year), hv, gdate, is_home=True)
        self._ewm.update(g.away_id, int(g.season_year), av, gdate, is_home=False)

        if not g.playoff:
            self._lg_sea_total[sy].append(hs + as_)
            self._lg_sea_pace[sy].append(poss)
            self._lg_sea_ortg[sy].append(0.5 * (ortg_h + ortg_a))
        _ = lg_ortg


def extract_player_matchup_extras(state: Any, game: Any, v13_row: Mapping[str, Any]) -> dict[str, float]:
    """Extract enhanced player availability + close-game spread + defense/offense style features."""
    var = (v13_row.get("variants") or {}).get("v10_avail") or {}
    ex_var = (v13_row.get("variants") or {}).get("v10_exavail") or {}
    c9_var = (v13_row.get("variants") or {}).get("c9_avail") or {}

    s_home = float(var.get("S_home") or 0.0)
    s_away = float(var.get("S_away") or 0.0)
    s_margin = s_home - s_away
    s_margin_ex = float(ex_var.get("S_home") or 0.0) - float(ex_var.get("S_away") or 0.0)
    c9_u_sum = float(c9_var.get("U_home") or 0.0) + float(c9_var.get("U_away") or 0.0)
    c9_margin = float(c9_var.get("S_home") or 0.0) - float(c9_var.get("S_away") or 0.0)
    repl_tot = float(var.get("repl_home") or 0.0) + float(var.get("repl_away") or 0.0)
    repl_c9 = float(c9_var.get("repl_home") or 0.0) + float(c9_var.get("repl_away") or 0.0)

    # Minute-weighted box rate decomposition across ALL 11 box stats (not just 4!)
    sums = [0.0] * len(STAT_KEYS)
    star_top_pts = 0.0
    for tid in (game.home_id, game.away_id):
        proj = state.project_team(tid, game.season_year)
        if proj.reason is not None:
            continue
        pts_contribs: list[float] = []
        for pid, mins in proj.minutes.items():
            if mins <= 0:
                continue
            r = state.box_rates_of(pid)  # STAT_KEYS order
            w = mins / 48.0
            for i in range(len(STAT_KEYS)):
                sums[i] += w * float(r[i])
            pts_contribs.append(w * float(r[0]))
        pts_contribs.sort(reverse=True)
        star_top_pts += sum(pts_contribs[:2])

    fga_sum = max(1.0, sums[_IDX["fga"]])
    return {
        "p_s_margin": s_margin,
        "p_abs_margin": abs(s_margin),
        "p_close_game_ot": math.exp(-((s_margin / 7.5) ** 2)),
        "p_blowout_risk": max(0.0, abs(s_margin) - 8.0),
        "p_margin_inj_shift": abs(s_margin) - abs(s_margin_ex),
        "p_c9_u_sum": c9_u_sum,
        "p_c9_abs_margin": abs(c9_margin),
        "p_repl_tot": repl_tot,
        "p_repl_c9": repl_c9,
        "p_star_top2_pts": star_top_pts,
        "p_box_pts_raw": float(sums[_IDX["pts"]]),
        "p_box_oreb": float(sums[_IDX["oreb"]]),
        "p_box_dreb": float(sums[_IDX["dreb"]]),
        "p_box_ast": float(sums[_IDX["ast"]]),
        "p_box_stl": float(sums[_IDX["stl"]]),
        "p_box_blk": float(sums[_IDX["blk"]]),
        "p_box_pf": float(sums[_IDX["pf"]]),
        "p_box_tov": float(sums[_IDX["tov"]]),
        "p_box_ts": float(sums[_IDX["pts"]] / (2.0 * (fga_sum + 0.44 * sums[_IDX["fta"]]))),
    }
