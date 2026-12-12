"""Production engine and pricing scorer for ``nba-total-v14`` (v14_full).

Pure-Python + numpy runtime implementation consuming frozen Train-only parameters from
``config/models/research/nba-total-v14-engine.json`` and ``config/models/nba-total-v14.json``:
  1. 4-layer pure-basketball total baseline (`0.20*iso90 + 0.35*iso180 + 0.30*v10_avail + 0.15*hl_blend`)
  2. Pure-basketball L2 logistic O/U classifier over 32 orthogonal matchup/player/fatigue
     features + 5 model-minus-line deltas (`v14_logit`)
  3. Anchor + classifier 80/20 blend (`p_anchor_over` at ``sigma=18.27`` with ``p_cls_over``)
  4. Pre-tip Polymarket orderbook drift override (``>= 2.0%`` on live ESPN consensus, any
     non-zero drift when anchored to Polymarket mid fallback)
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import pickle
import threading
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

from ..config import PROJECT_ROOT
from ..data_sources import nba_injury_live
from ..data_sources.nba_injury_report import TEAM_TRICODES
from ..domain import EASTERN, League, parse_utc, utc_now
from ..features.base import GameRecord
from ..features.elo_ratings import build_elo
from ..features.nba_player_ratings import (
    MIN_CANDIDATES,
    NO_CALL_INJURY_NAME_AMBIGUOUS,
    STAT_KEYS,
    TEAM_MINUTES,
    BoxPrior,
    GameBox,
    MinutesModel,
    PlayerLayerState,
    RatingParams,
    TeamProjection,
    TeamReport,
    by_date,
    load_box_games,
    match_report,
    season_year_of,
)
from ..features.nba_player_ratings import (
    decision_time as injury_decision_time,
)
from ..nba_v10_forward import (
    ForwardConfig,
    _AtTime,
    _capture_boxes,
    _game_box,
    _schedule_after_holdout,
    input_fingerprint,
    live_injury_index,
)
from ..runtime_paths import RuntimePaths, rerouted_data_root
from .base import GamePrediction
from .nba_v91 import POSTSEASON_TYPES, NBAStructuralV91Engine

_logger = logging.getLogger(__name__)
_NORM = NormalDist()
_IDX = {k: i for i, k in enumerate(STAT_KEYS)}
# Both spellings: historical boxes carry full names (what training saw), the serving engine builds its box with
# tricodes. Full names alone left alt_away_tired at 0 for every live game (found 2026-12-07).
ALTITUDE_TEAMS = frozenset({"Denver Nuggets", "Utah Jazz", "DEN", "UTA"})
TEAM_ALIASES = {"Los Angeles Clippers": "LA Clippers"}

ORTHO_KEYS: tuple[str, ...] = (
    "inj_delta",
    "p90_minus_p180",
    "pts_hl3_25_diff",
    "fatigue_total",
    "p_abs_margin",
    "p_close_game_ot",
    "p_blowout_risk",
    "p_margin_inj_shift",
    "p_repl_c9",
    "p_box_ts",
    "p_box_oreb",
    "p_box_pf",
    "pace_diff_f",
    "adj_margin_f",
    "shoot_3_collision",
    "efg_collision",
    "oreb_collision",
    "ft_foul_collision",
    "tov_collision",
    "combined_pf_rate",
    "combined_disrupt",
    "combined_ast_rate",
    "rest_h",
    "rest_a",
    "b2b_h",
    "b2b_a",
    "both_b2b",
    "g7_h",
    "g7_a",
    "road_streak_a",
    "alt_away_tired",
    "sea_progress",
)

_TEAM_STAT_KEYS: tuple[str, ...] = (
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
_TEAM_IDX = {k: i for i, k in enumerate(_TEAM_STAT_KEYS)}


class _AdaptiveV14PlayerState(PlayerLayerState):
    """Season-adaptive league baselines + optional season-isolated pace tracking (PIT)."""

    def __init__(
        self,
        params: RatingParams,
        prior: BoxPrior | None,
        minutes_model: MinutesModel,
        *,
        fringe_rates: Sequence[float] | None = None,
        rolling_games: int = 300,
        prior_games: float = 30.0,
        pace_decay: float = 0.90,
        pace_pseudo: float = 5.0,
        isolate_pace_by_season: bool = True,
    ) -> None:
        super().__init__(params, prior, minutes_model, fringe_rates=fringe_rates)
        self.baseline_rolling_games = rolling_games
        self.baseline_prior_games = prior_games
        self.pace_decay = float(pace_decay)
        self.pace_pseudo = float(pace_pseudo)
        self.isolate_pace_by_season = bool(isolate_pace_by_season)
        self._season_pace: dict[tuple[str, int], list[float]] = defaultdict(list)

    def _baselines(self, day: str) -> tuple[float, float]:
        if not self.league:
            return 0.0, 0.0
        season = season_year_of(day)
        current_rows = [(s, p, e) for (s, p, e) in self.league if s == season][-self.baseline_rolling_games :]
        prev_rows = [(s, p, e) for (s, p, e) in self.league if s != season][-self.baseline_rolling_games :]
        if not prev_rows:
            return float(np.mean([r[2] for r in current_rows])), float(np.mean([r[1] for r in current_rows]))
        prev_eff = float(np.mean([r[2] for r in prev_rows]))
        prev_pace = float(np.mean([r[1] for r in prev_rows]))
        if not current_rows:
            return prev_eff, prev_pace
        cur_eff = float(np.mean([r[2] for r in current_rows]))
        cur_pace = float(np.mean([r[1] for r in current_rows]))
        w = len(current_rows) / (len(current_rows) + float(self.baseline_prior_games))
        return w * cur_eff + (1.0 - w) * prev_eff, w * cur_pace + (1.0 - w) * prev_pace

    def _add_game(self, g: Any, growth: float, prior_z: np.ndarray | None) -> None:
        super()._add_game(g, growth, prior_z)
        if not g.players:
            return
        poss = g.possessions()
        if poss is not None:
            dev = poss - self.pace_base
            self._season_pace[(g.home_id, g.season_year)].append(dev)
            self._season_pace[(g.away_id, g.season_year)].append(dev)

    def pace_dev_for(self, team_id: str, season_year: int) -> float:
        if not self.isolate_pace_by_season:
            hist = list(self.team_pace.get(team_id, ()))
        else:
            hist = list(self._season_pace.get((team_id, season_year), ()))
            if len(hist) < 8:
                prev = list(self._season_pace.get((team_id, season_year - 1), ()))[-15:]
                hist = [0.5 * x for x in prev] + hist
        if not hist:
            return 0.0
        w = np.array([self.pace_decay**k for k in range(len(hist))])[::-1]
        return float(np.sum(w * np.array(hist)) / (np.sum(w) + self.pace_pseudo))


class _MatchupBoxTracker:
    """Point-in-time Four-Factors, pace, schedule, and opponent-adjusted EWM tracker."""

    def __init__(self) -> None:
        self.halflives = (8.0, 22.0)
        self.decays = tuple(0.5 ** (1.0 / h) for h in self.halflives)
        self._w: dict[tuple[str, int], np.ndarray] = {}
        self._s: dict[tuple[str, int], np.ndarray] = {}
        self._games_played: dict[str, int] = defaultdict(int)
        self._season_games: dict[tuple[str, int], int] = defaultdict(int)
        self._recent_dates: dict[str, deque[date]] = {}
        self._road_streak: dict[str, int] = defaultdict(int)
        self._lg_prev_total: deque[float] = deque(maxlen=150)
        self._lg_prev_pace: deque[float] = deque(maxlen=150)
        self._lg_prev_ortg: deque[float] = deque(maxlen=150)
        self._lg_sea_total: dict[int, list[float]] = defaultdict(list)
        self._lg_sea_pace: dict[int, list[float]] = defaultdict(list)
        self._lg_sea_ortg: dict[int, list[float]] = defaultdict(list)
        self._cur_season: int | None = None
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

    def _ewm_get(self, team_id: str, season_year: int, priors: np.ndarray, *, pseudo_w: float) -> np.ndarray:
        key = (team_id, season_year)
        w = self._w.get(key)
        s = self._s.get(key)
        if w is None or s is None:
            return np.tile(priors, (len(self.halflives), 1))
        out = np.empty((len(self.halflives), len(_TEAM_STAT_KEYS)), dtype=float)
        for hi in range(len(self.halflives)):
            out[hi] = (s[hi] + pseudo_w * priors) / (w[hi] + pseudo_w)
        return out

    def _ewm_update(
        self, team_id: str, season_year: int, vec: np.ndarray, gdate: date, is_home: bool
    ) -> None:
        for key in ((team_id, 0), (team_id, season_year)):
            w = self._w.setdefault(key, np.zeros(len(self.halflives), dtype=float))
            s = self._s.setdefault(key, np.zeros((len(self.halflives), len(_TEAM_STAT_KEYS)), dtype=float))
            for hi, dec in enumerate(self.decays):
                w[hi] = dec * w[hi] + 1.0
                s[hi] = dec * s[hi] + vec
        self._games_played[team_id] += 1
        self._season_games[(team_id, season_year)] += 1
        dq = self._recent_dates.get(team_id)
        if dq is None:
            dq = deque(maxlen=15)
            self._recent_dates[team_id] = dq
        dq.append(gdate)
        self._road_streak[team_id] = 0 if is_home else (self._road_streak[team_id] + 1)

    def _league_priors(self, season_year: int) -> tuple[float, float, float, np.ndarray]:
        t_cur = self._lg_sea_total.get(season_year, [])
        p_cur = self._lg_sea_pace.get(season_year, [])
        o_cur = self._lg_sea_ortg.get(season_year, [])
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
    def _rest_context(dates: deque[date] | None, today_d: date) -> tuple[float, float, float]:
        if not dates:
            return 4.0, 0.0, 0.0
        last_d = dates[-1]
        rest = float(min(7, max(1, (today_d - last_d).days)))
        b2b = 1.0 if (today_d - last_d).days == 1 else 0.0
        in_7d = float(sum(1 for d in dates if 1 <= (today_d - d).days <= 7))
        return rest, b2b, in_7d

    def extract_game_features(self, g: GameBox) -> dict[str, float]:
        sy = int(g.season_year)
        lg_tot, lg_pace, lg_ortg, pvec = self._league_priors(sy)
        h_all = self._ewm_get(g.home_id, 0, pvec, pseudo_w=4.0)
        a_all = self._ewm_get(g.away_id, 0, pvec, pseudo_w=4.0)
        h_sea = self._ewm_get(g.home_id, sy, pvec, pseudo_w=6.0)
        a_sea = self._ewm_get(g.away_id, sy, pvec, pseudo_w=6.0)

        h_fast = 0.5 * h_all[0] + 0.5 * h_sea[0]
        a_fast = 0.5 * a_all[0] + 0.5 * a_sea[0]
        pace_h_f, pace_a_f = float(h_fast[_TEAM_IDX["pace"]]), float(a_fast[_TEAM_IDX["pace"]])
        pace_geo_f = math.sqrt(max(60.0, pace_h_f) * max(60.0, pace_a_f))
        exp_h_ortg_f = lg_ortg + 0.5 * (
            float(h_fast[_TEAM_IDX["adj_ortg"]]) + float(a_fast[_TEAM_IDX["adj_drtg"]])
        )
        exp_a_ortg_f = lg_ortg + 0.5 * (
            float(a_fast[_TEAM_IDX["adj_ortg"]]) + float(h_fast[_TEAM_IDX["adj_drtg"]])
        )

        today_d = date.fromisoformat(g.date)
        rest_h, b2b_h, g7_h = self._rest_context(self._recent_dates.get(g.home_id), today_d)
        rest_a, b2b_a, g7_a = self._rest_context(self._recent_dates.get(g.away_id), today_d)
        road_streak_a = float(min(7, self._road_streak[g.away_id]))
        alt_away_tired = 1.0 if (g.home_name in ALTITUDE_TEAMS and (b2b_a > 0 or road_streak_a >= 2)) else 0.0
        sea_progress = min(
            1.0,
            0.5 * (self._season_games[(g.home_id, sy)] + self._season_games[(g.away_id, sy)]) / 25.0,
        )
        return {
            "lg_tot_45": lg_tot,
            "lg_pace_45": lg_pace,
            "pace_diff_f": float(max(pace_h_f, pace_a_f) - min(pace_h_f, pace_a_f)),
            "adj_margin_f": float((exp_h_ortg_f - exp_a_ortg_f) * (pace_geo_f / 100.0)),
            "shoot_3_collision": float(
                h_fast[_TEAM_IDX["fg3_off"]] * a_fast[_TEAM_IDX["fg3_def"]]
                + a_fast[_TEAM_IDX["fg3_off"]] * h_fast[_TEAM_IDX["fg3_def"]]
            ),
            "efg_collision": float(
                (h_fast[_TEAM_IDX["ts_off"]] - a_fast[_TEAM_IDX["ts_def"]])
                + (a_fast[_TEAM_IDX["ts_off"]] - h_fast[_TEAM_IDX["ts_def"]])
            ),
            "oreb_collision": float(
                h_fast[_TEAM_IDX["oreb_off"]] * a_fast[_TEAM_IDX["oreb_def"]]
                + a_fast[_TEAM_IDX["oreb_off"]] * h_fast[_TEAM_IDX["oreb_def"]]
            ),
            "ft_foul_collision": float(
                h_fast[_TEAM_IDX["ft_off"]] * a_fast[_TEAM_IDX["pf_rate"]]
                + a_fast[_TEAM_IDX["ft_off"]] * h_fast[_TEAM_IDX["pf_rate"]]
            ),
            "tov_collision": float(
                h_fast[_TEAM_IDX["tov_off"]] * a_fast[_TEAM_IDX["tov_def"]]
                + a_fast[_TEAM_IDX["tov_off"]] * h_fast[_TEAM_IDX["tov_def"]]
            ),
            "combined_pf_rate": float(h_fast[_TEAM_IDX["pf_rate"]] + a_fast[_TEAM_IDX["pf_rate"]]),
            "combined_disrupt": float(h_fast[_TEAM_IDX["disrupt_rate"]] + a_fast[_TEAM_IDX["disrupt_rate"]]),
            "combined_ast_rate": float(h_fast[_TEAM_IDX["ast_rate"]] + a_fast[_TEAM_IDX["ast_rate"]]),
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
        }

    def advance_game(self, g: GameBox) -> None:
        poss = g.possessions()
        if poss is None or poss <= 50.0 or not g.players:
            return
        gdate = date.fromisoformat(g.date)
        hs = float(g.home_score)
        as_ = float(g.away_score)
        ortg_h = 100.0 * hs / poss
        ortg_a = 100.0 * as_ / poss
        sy = int(g.season_year)
        if self._cur_season is not None and sy != self._cur_season:
            self._lg_prev_total.extend(self._lg_sea_total.get(self._cur_season, [])[-150:])
            self._lg_prev_pace.extend(self._lg_sea_pace.get(self._cur_season, [])[-150:])
            self._lg_prev_ortg.extend(self._lg_sea_ortg.get(self._cur_season, [])[-150:])
        self._cur_season = sy

        _, _, _, pvec = self._league_priors(sy)
        opp_a_drtg = float(self._ewm_get(g.away_id, 0, pvec, pseudo_w=4.0)[1, _TEAM_IDX["drtg"]])
        opp_h_drtg = float(self._ewm_get(g.home_id, 0, pvec, pseudo_w=4.0)[1, _TEAM_IDX["drtg"]])
        opp_a_ortg = float(self._ewm_get(g.away_id, 0, pvec, pseudo_w=4.0)[1, _TEAM_IDX["ortg"]])
        opp_h_ortg = float(self._ewm_get(g.home_id, 0, pvec, pseudo_w=4.0)[1, _TEAM_IDX["ortg"]])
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

        self._ewm_update(
            g.home_id, sy, _vec(hs, as_, ortg_h, ortg_a, hb, ab, opp_a_drtg, opp_a_ortg), gdate, True
        )
        self._ewm_update(
            g.away_id, sy, _vec(as_, hs, ortg_a, ortg_h, ab, hb, opp_h_drtg, opp_h_ortg), gdate, False
        )
        if not g.playoff:
            self._lg_sea_total[sy].append(hs + as_)
            self._lg_sea_pace[sy].append(poss)
            self._lg_sea_ortg[sy].append(0.5 * (ortg_h + ortg_a))


def _redistribute_minutes_c9(
    mpg_map: Mapping[str, float],
    p_play_map: Mapping[str, float],
    starter_rate_map: Mapping[str, float],
    c9: Mapping[str, float],
) -> tuple[dict[str, float], float]:
    expected = {pid: p_play_map[pid] * mpg_map[pid] for pid in mpg_map}
    total = sum(expected.values())
    if total <= 0.0:
        return {pid: 0.0 for pid in mpg_map}, TEAM_MINUTES
    if total > TEAM_MINUTES:
        factor = TEAM_MINUTES / total
        return {pid: e * factor for pid, e in expected.items()}, 0.0
    deficit = TEAM_MINUTES - total
    headroom: dict[str, float] = {}
    weights: dict[str, float] = {}
    max_player = float(c9.get("max_player_min", 39.0))
    max_upscale = float(c9.get("max_upscale", 1.55))
    rot_w = float(c9.get("rot_weight", 1.8))
    starter_w = float(c9.get("starter_weight", 1.0))
    deep_w = float(c9.get("deep_weight", 0.4))
    repl_scale = float(c9.get("replacement_scale", 1.0))
    for pid, mpg in mpg_map.items():
        if mpg <= 0.0 or p_play_map[pid] <= 0.0:
            headroom[pid] = 0.0
            weights[pid] = 0.0
            continue
        cap = min(max_player, max_upscale * mpg)
        room = max(0.0, p_play_map[pid] * max(0.0, cap - mpg))
        headroom[pid] = room
        sr = starter_rate_map.get(pid, 0.0)
        tier_w = starter_w if sr >= 0.50 else (rot_w if mpg >= 12.0 else deep_w)
        weights[pid] = room * tier_w
    minutes = dict(expected)
    remaining = deficit
    for _ in range(4):
        if remaining <= 1e-9:
            break
        active = [pid for pid in mpg_map if headroom[pid] > 1e-9 and weights[pid] > 0.0]
        if not active:
            break
        w_sum = sum(weights[pid] for pid in active)
        if w_sum <= 0.0:
            break
        added_total = 0.0
        for pid in active:
            add = min(headroom[pid], remaining * (weights[pid] / w_sum))
            minutes[pid] += add
            headroom[pid] -= add
            added_total += add
        remaining -= added_total
        if added_total <= 1e-9:
            break
    replacement = max(0.0, TEAM_MINUTES - sum(minutes.values())) * repl_scale
    return minutes, replacement


def _project_team_c9(
    state: PlayerLayerState,
    team_id: str,
    season_year: int,
    report: TeamReport | None,
    c9: Mapping[str, float],
) -> TeamProjection:
    assert state.minutes_model is not None
    reason = state.team_status_reason(team_id, season_year)
    if reason is not None:
        return TeamProjection(reason)
    cands = state.candidates(team_id, season_year)
    if sum(1 for c in cands if c.mpg > 0) < MIN_CANDIDATES:
        return TeamProjection("NO_CALL_ROSTER_THIN")
    statuses: dict[str, str] = {}
    unmatched = 0
    if report is not None:
        if report.players is None:
            return TeamProjection(report.reason)
        matched, unmatched = match_report({c.player_id: c.name for c in cands}, report.players)
        if matched is None:
            return TeamProjection(NO_CALL_INJURY_NAME_AMBIGUOUS)
        statuses = matched
    default = "unknown" if report is None else "unlisted"
    mpg_map = {c.player_id: c.mpg for c in cands}
    p_play_map = {
        c.player_id: state.minutes_model.play_probability(statuses.get(c.player_id, default), c.bucket)
        for c in cands
    }
    sr_map = {
        c.player_id: (
            sum(1 for _, st in tr.recent if st) / len(tr.recent)
            if (tr := state.tracks.get(c.player_id)) and tr.recent
            else 0.0
        )
        for c in cands
    }
    minutes, replacement = _redistribute_minutes_c9(mpg_map, p_play_map, sr_map, c9)
    strength = sum(
        m / 48.0 * state.rating(pid, "m", 0) for pid, m in minutes.items()
    ) + replacement / 48.0 * state.replacement_rating("m")
    impact = sum(
        m / 48.0 * state.rating(pid, "t", 0) for pid, m in minutes.items()
    ) + replacement / 48.0 * state.replacement_rating("t")
    return TeamProjection(None, strength, impact, replacement, len(cands), unmatched, minutes)


def _linear_total(row: Mapping[str, Any], variant: str, coef: Sequence[float]) -> float | None:
    v = (row.get("variants") or {}).get(variant)
    if v is None or v.get("reason") is not None:
        return None
    raw = (
        float(row["poss_hat"])
        * (2.0 * float(row["eff_base"]) + float(row["total_const"]) + float(v["U_home"]) + float(v["U_away"]))
        / 100.0
    )
    x = (
        1.0,
        raw,
        float(int(bool(row["home_b2b"])) + int(bool(row["away_b2b"]))),
        float(int(bool(row["home_3in4"])) + int(bool(row["away_3in4"]))),
        1.0 if row["playoff"] else 0.0,
    )
    return float(sum(float(b) * float(xi) for b, xi in zip(coef, x, strict=True)))


def _v91_history_parts(engine: NBAStructuralV91Engine, history: Sequence[GameRecord]) -> tuple[Any, Any]:
    """The v9-1 trend engine and Elo ratings: functions of the history alone, not of the game priced."""
    trend = engine._trend(history)
    elo = build_elo(
        history,
        "nba",
        offseason_gap_days=int(engine.offseason_gap_days),
        home_advantage=engine.elo_home_advantage,
    )
    return trend, elo


class _V91Shared:
    """``_v91_history_parts`` for one ``predict_games`` call, built when the first game needs it.

    Every game used to rebuild both from the same history (about 0.1 s each); a slate with no game
    still builds nothing.
    """

    __slots__ = ("_engine", "_history", "_parts")

    def __init__(self, engine: NBAStructuralV91Engine, history: Sequence[GameRecord]) -> None:
        self._engine = engine
        self._history = history
        self._parts: tuple[Any, Any] | None = None

    def parts(self) -> tuple[Any, Any]:
        if self._parts is None:
            self._parts = _v91_history_parts(self._engine, self._history)
        return self._parts


def _v91_game_components(
    engine: NBAStructuralV91Engine,
    history: Sequence[GameRecord],
    g: Any,
    shared: _V91Shared | None = None,
) -> dict[str, float]:
    """Extract PIT v9-1 structural subcomponents (`hl3/hl10/hl25`, `fatigue_total`, `v91_exact`)."""
    trend, elo = shared.parts() if shared is not None else _v91_history_parts(engine, history)
    baseline = trend.league_baseline or engine.baseline_points_per_team
    at = trend.team_trend(g.away_team)
    ht = trend.team_trend(g.home_team)
    elo_margin = ((elo.rating(g.home_team) + elo.home_advantage) - elo.rating(g.away_team)) / 28.0
    start_dt = parse_utc(str(g.event_start_utc))
    h_prev = sorted(
        [
            p
            for p in history
            if p.start < start_dt and (p.home_team == g.home_team or p.away_team == g.home_team)
        ],
        key=lambda p: p.start,
    )
    a_prev = sorted(
        [
            p
            for p in history
            if p.start < start_dt and (p.home_team == g.away_team or p.away_team == g.away_team)
        ],
        key=lambda p: p.start,
    )
    h_rest = (start_dt - h_prev[-1].start).total_seconds() / 86400.0 if h_prev else 3.0
    a_rest = (start_dt - a_prev[-1].start).total_seconds() / 86400.0 if a_prev else 3.0
    rest_diff = min(5.0, max(-5.0, h_rest - a_rest))
    ht_b2b, at_b2b = float(h_rest <= 1.25), float(a_rest <= 1.25)
    ht_34 = float(
        len([p for p in h_prev if 0 < (start_dt - p.start).total_seconds() <= 4.2 * 86400]) >= 2
        and ht_b2b == 0.0
    )
    at_34 = float(
        len([p for p in a_prev if 0 < (start_dt - p.start).total_seconds() <= 4.2 * 86400]) >= 2
        and at_b2b == 0.0
    )

    pts_hl: dict[str, float] = {}
    poss_hl: dict[str, float] = {}
    for hl in ("hl3", "hl10", "hl25"):
        ao = at.offense[hl] if at.games_played > 0 else baseline
        ho = ht.offense[hl] if ht.games_played > 0 else baseline
        ad = at.defense[hl] if at.games_played > 0 else baseline
        hd = ht.defense[hl] if ht.games_played > 0 else baseline
        pts_hl[hl] = ((ao + hd) / 2.0) + ((ho + ad) / 2.0)
        pf_a = (1.0 + 0.50 * (((ao + ad) / (2.0 * baseline)) - 1.0)) if at.games_played > 0 else 1.0
        pf_h = (1.0 + 0.50 * (((ho + hd) / (2.0 * baseline)) - 1.0)) if ht.games_played > 0 else 1.0
        poss_hl[hl] = max(80.0, engine.league_pace * pf_a * pf_h)

    hp_10 = (
        (ht.offense["hl10"] if ht.games_played > 0 else baseline)
        + (at.defense["hl10"] if at.games_played > 0 else baseline)
    ) / 2.0
    ap_10 = (
        (at.offense["hl10"] if at.games_played > 0 else baseline)
        + (ht.defense["hl10"] if at.games_played > 0 else baseline)
    ) / 2.0
    exp_margin = (
        engine.elo_weight * elo_margin
        + engine.trend_weight * ((hp_10 - ap_10) + engine.home_court_points)
        + engine.rest_weight * rest_diff
    )
    h_delta = (
        -engine.b2b_offense_penalty * ht_b2b
        + engine.b2b_defense_penalty * at_b2b
        - engine.three_in_four_offense_penalty * ht_34
        + engine.three_in_four_defense_penalty * at_34
    )
    a_delta = (
        -engine.b2b_offense_penalty * at_b2b
        + engine.b2b_defense_penalty * ht_b2b
        - engine.three_in_four_offense_penalty * at_34
        + engine.three_in_four_defense_penalty * ht_34
    )
    fat_total = h_delta + a_delta
    exp_margin += h_delta - a_delta
    cg_min = (
        min(at.current_season_games_played, ht.current_season_games_played)
        if engine.current_season_sample
        else min(at.games_played, ht.games_played)
    )
    mat = min(1.0, max(0.0, cg_min / 15.0)) if engine.sample_scaled_overtime else 1.0
    ot_bump = (1.20 if abs(exp_margin) <= 3.5 else (0.60 if abs(exp_margin) <= 6.5 else 0.0)) * mat
    po_off = engine.playoff_total_offset if getattr(g, "season_type", "") in POSTSEASON_TYPES else 0.0
    v91_exact = pts_hl["hl10"] + (poss_hl["hl10"] - engine.league_pace) * 0.55 + fat_total + ot_bump + po_off
    hl_blend = (
        (0.10 * pts_hl["hl3"] + 0.45 * pts_hl["hl10"] + 0.45 * pts_hl["hl25"])
        + ((0.10 * poss_hl["hl3"] + 0.45 * poss_hl["hl10"] + 0.45 * poss_hl["hl25"]) - engine.league_pace)
        * 0.55
        + fat_total
        + po_off
    )
    return {
        "pts_hl3_25_diff": float(pts_hl["hl3"] - pts_hl["hl25"]),
        "fatigue_total": float(fat_total),
        "hl_blend": float(hl_blend),
        "v91_exact": float(v91_exact),
    }


@dataclass
class _V14DayState:
    day: str
    artifact_hash: str
    fingerprint: str
    matchup: _MatchupBoxTracker
    st_v10: _AdaptiveV14PlayerState
    st_180: _AdaptiveV14PlayerState
    st_90: _AdaptiveV14PlayerState
    team_ids: dict[str, str]
    last_game: dict[str, tuple[str, bool]]


def _freeze_state(ds: _V14DayState) -> _V14DayState:
    for st in (ds.st_v10, ds.st_180, ds.st_90):
        st._S = {}
        st._b = {}
        st._warm = {}
        st.team_pace = dict(st.team_pace)  # type: ignore[assignment]
        st._season_pace = dict(st._season_pace)  # type: ignore[assignment]
    return ds


def _load_or_build_day_state(cfg: ForwardConfig, day: str, engine_art: Mapping[str, Any]) -> _V14DayState:
    fp = hashlib.sha256(f"{input_fingerprint(cfg, day)}|{engine_art['artifact_hash']}".encode()).hexdigest()
    cache_path = cfg.runtime_root / "research" / "nba_total_v14" / "state_cache" / f"{day}.pkl"
    try:
        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        if getattr(cached, "fingerprint", None) == fp:
            return cached
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, KeyError, TypeError):
        pass

    games = load_box_games(cfg.repo_data / "research" / "nba_v10" / "player" / "box_games.jsonl")
    schedule = _schedule_after_holdout(cfg.repo_data, day)
    boxes = _capture_boxes(cfg.repo_data, cfg.out_root, schedule)
    games.extend(_game_box(row, boxes.get(row["event_id"])) for row in schedule)
    games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    mm = MinutesModel.from_dict(engine_art["minutes_model"])
    bp_all = engine_art["box_prior"]
    fr = [float(x) for x in bp_all["365"]["fringe_rates"]]
    st_v10 = _AdaptiveV14PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        BoxPrior.from_dict(bp_all["365"]),
        mm,
        fringe_rates=fr,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    st_180 = _AdaptiveV14PlayerState(
        RatingParams(180.0, (30.0,), (45.0,), prior_minutes=250.0),
        BoxPrior.from_dict(bp_all["180"]),
        mm,
        fringe_rates=fr,
        pace_decay=0.82,
        isolate_pace_by_season=True,
    )
    st_90 = _AdaptiveV14PlayerState(
        RatingParams(90.0, (30.0,), (45.0,), prior_minutes=250.0),
        BoxPrior.from_dict(bp_all["90"]),
        mm,
        fringe_rates=fr,
        pace_decay=0.78,
        isolate_pace_by_season=True,
    )
    matchup = _MatchupBoxTracker()

    for d, day_games in by_date(games):
        if d >= day:
            break
        for st in (st_v10, st_180, st_90):
            st.begin_day(d, solve=False)
            st.add_games(day_games)
        for g in day_games:
            matchup.advance_game(g)
    for st in (st_v10, st_180, st_90):
        st.begin_day(day, solve=True)

    team_ids: dict[str, str] = {}
    last_game: dict[str, tuple[str, bool]] = {}
    for g in games:
        if g.date >= day:
            break
        team_ids[g.home_name] = g.home_id
        team_ids[g.away_name] = g.away_id
        last_game[g.home_id] = (g.date, g.players is not None)
        last_game[g.away_id] = (g.date, g.players is not None)
    for alias, canon in TEAM_ALIASES.items():
        if canon in team_ids and alias not in team_ids:
            team_ids[alias] = team_ids[canon]

    ds = _freeze_state(
        _V14DayState(
            day=day,
            artifact_hash=str(engine_art["artifact_hash"]),
            fingerprint=fp,
            matchup=matchup,
            st_v10=st_v10,
            st_180=st_180,
            st_90=st_90,
            team_ids=team_ids,
            last_game=last_game,
        )
    )
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        for old in cache_path.parent.glob("*.pkl"):
            if old.name != cache_path.name:
                old.unlink(missing_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        with tmp.open("wb") as handle:
            pickle.dump(ds, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, cache_path)
    except OSError:
        _logger.warning("nba-total-v14 state cache write failed", exc_info=True)
    return ds


def score_v14_cls_over(
    engine_art: Mapping[str, Any], ortho: Mapping[str, float], line_diffs: Mapping[str, float]
) -> float:
    """Compute pure-Python ``P_cls(over)`` from frozen scaler + L2 logistic weights."""
    cls = engine_art["classifier"]
    fnames: list[str] = list(cls["feature_names"])
    means: list[float] = list(cls["scaler_mean"])
    scales: list[float] = list(cls["scaler_scale"])
    coefs: list[float] = list(cls["coef"])
    z = float(cls["intercept"])
    combined = {**ortho, **line_diffs}
    for idx, name in enumerate(fnames):
        s = float(scales[idx])
        if s <= 0.0:
            continue
        val = float(combined[name])
        if not math.isfinite(val):
            raise ValueError(f"non-finite classifier feature {name}")
        z += ((val - float(means[idx])) / s) * float(coefs[idx])
    if not math.isfinite(z):
        raise ValueError("non-finite classifier logit")
    z = max(-50.0, min(50.0, z))
    return float(1.0 / (1.0 + math.exp(-z)))


_PmQuote = tuple[datetime, float, str, str, float, float]
_PM_QUOTES_CACHE: dict[str, tuple[tuple[int, int], list[_PmQuote]]] = {}
_PM_QUOTES_LOCK = threading.Lock()
_PM_QUOTES_CACHE_MAX = 6


def _parse_pm_total_quotes(path: Path) -> list[_PmQuote]:
    """Every two-sided total quote of one day file that does not depend on the game asked about.

    (observed_at, line, market_slug, event_slug, long ask, short ask), in file order. A row is dropped
    when it does not parse or its asks are not two real prices; whether it belongs to a given game and
    is early enough is decided per call in ``compute_pm_drift``.
    """
    out: list[_PmQuote] = []
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
                obs = parse_utc(str(rec.get("observed_at_utc") or ""))
                if rec.get("market_type") not in ("total", "over_under"):
                    continue
                q_line = float(rec["line"])
                r_ms = str(rec.get("market_slug") or "")
                r_es = str(rec.get("event_slug") or "")
                ao = float((rec.get("long") or {}).get("ask"))
                au = float((rec.get("short") or {}).get("ask"))
                if not (0.0 < ao < 1.0 and 0.0 < au < 1.0):
                    continue
                if not 0.90 <= ao + au <= 1.20:  # two real asks sum to about 1.00-1.06; placeholders do not
                    continue
                out.append((obs, q_line, r_ms, r_es, ao, au))
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
    return out


def _pm_total_quotes(path: Path) -> list[_PmQuote]:
    """``_parse_pm_total_quotes`` re-run only when the file's (size, mtime_ns) changed since the last call.

    The daily asks once per priced game, and each ask re-read and re-parsed the whole day file (several
    MB). A capture appending between two asks changes the signature, so every call still sees the file
    as it is at that moment.
    """
    try:
        stat = path.stat()
    except OSError:
        return _parse_pm_total_quotes(path)
    signature = (stat.st_size, stat.st_mtime_ns)
    key = str(path)
    with _PM_QUOTES_LOCK:
        cached = _PM_QUOTES_CACHE.get(key)
        if cached is not None and cached[0] == signature:
            return cached[1]
    parsed = _parse_pm_total_quotes(path)
    with _PM_QUOTES_LOCK:
        _PM_QUOTES_CACHE[key] = (signature, parsed)
        while len(_PM_QUOTES_CACHE) > _PM_QUOTES_CACHE_MAX:
            _PM_QUOTES_CACHE.pop(next(iter(_PM_QUOTES_CACHE)))
    return parsed


# Quotes this soon after a game's first total quote are its opening prices (one capture spans a few seconds).
_PM_OPEN_WINDOW = timedelta(minutes=10)
# Totals are listed 1-2 points apart; across a wider hole a price in between is a guess.
_PM_OPEN_MAX_LINE_GAP = 4.0


def _interpolated_open(game: Sequence[_PmQuote], contract_line: float) -> tuple[datetime, float] | None:
    """(opening time, opening over probability) of a line that was not listed when the game opened.

    When the main total moves to a new number, that number has no history of its own, so its drift read 0.0
    however far the market had moved (found 2026-12-11). Its opening price is read off the lines either side
    of it. ``game`` is one game's quotes in time order; None when the line was there at the open, or has no
    close neighbour on each side.
    """
    if not game:  # the day file was replaced between the two reads
        return None
    opened = game[0][0]
    prices: dict[float, float] = {}
    for obs, line, _, _, ao, au in game:
        if obs > opened + _PM_OPEN_WINDOW:
            break
        prices.setdefault(line, ao / (ao + au))
    if any(abs(line - contract_line) <= 1e-6 for line in prices):
        return None
    below = max((line for line in prices if line < contract_line), default=None)
    above = min((line for line in prices if line > contract_line), default=None)
    if below is None or above is None or above - below > _PM_OPEN_MAX_LINE_GAP:
        return None
    weight = (contract_line - below) / (above - below)
    return opened, prices[below] + weight * (prices[above] - prices[below])


def compute_pm_drift(
    data_root: Path | str,
    dates: Sequence[str],
    *,
    market_slug: str | None,
    contract_line: float,
    decision_time: datetime,
) -> tuple[float, dict[str, Any]]:
    """Compute pre-tip Polymarket orderbook drift ``p_now - p_open`` up to ``decision_time``."""
    target_slug = str(market_slug or "").strip()
    target_prefix = target_slug.split("-total-")[0] if "-total-" in target_slug else ""
    quotes: list[tuple[datetime, float, float]] = []
    events: set[str] = set()
    # The daily passes the checkout's legacy data/ root, but live Polymarket snapshots sit under the runtime root
    # (since 2026-11-04). Reading the legacy root silently gave every game drift 0.0 and the override never fired.
    root = rerouted_data_root(data_root)
    paths = [root / "odds" / "nba" / day / "polymarket_snapshots.jsonl" for day in sorted(set(dates))]
    paths = [path for path in paths if path.is_file()]
    for path in paths:
        for obs, q_line, r_ms, r_es, ao, au in _pm_total_quotes(path):
            try:
                if obs > decision_time:
                    continue
                if abs(q_line - float(contract_line)) > 1e-6:
                    continue
                if target_slug and r_ms != target_slug and not (target_prefix and r_es == target_prefix):
                    continue
                quotes.append((obs, ao, au))
                if r_es:
                    events.add(r_es)
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
    quotes.sort(key=lambda t: t[0])
    # Without a slug the quotes can span games, and no one game's ladder is the right one to read.
    if target_slug and quotes and len(events) == 1:
        game = sorted(
            (q for path in paths for q in _pm_total_quotes(path) if q[3] in events and q[0] <= decision_time),
            key=lambda q: q[0],
        )
        opening = _interpolated_open(game, float(contract_line))
        if opening is not None:
            opened, p_open = opening
            last_obs, ao1, au1 = quotes[-1]
            return float(ao1 / (ao1 + au1) - p_open), {
                "n_quotes": len(quotes),
                "open_observed_at_utc": opened.isoformat(),
                "latest_observed_at_utc": last_obs.isoformat(),
                "open_interpolated": True,
            }
    if len(quotes) < 2:
        return 0.0, {"n_quotes": len(quotes)}
    _, ao0, au0 = quotes[0]
    _, ao1, au1 = quotes[-1]
    p0 = ao0 / (ao0 + au0)
    p1 = ao1 / (ao1 + au1)
    drift = float(p1 - p0)
    return drift, {
        "n_quotes": len(quotes),
        "open_observed_at_utc": quotes[0][0].isoformat(),
        "latest_observed_at_utc": quotes[-1][0].isoformat(),
    }


def price_v14_total_decision(
    *,
    contract_line: float,
    anchor_line: float,
    anchor_source: str,
    sigma: float,
    logit_weight: float,
    live_override_drift: float,
    fallback_override_drift: float,
    p_cls_over: float,
    pm_drift: float,
    model_mean: float,
    open_interpolated: bool = False,
) -> dict[str, Any]:
    """Compute exact ``nba-total-v14`` decision side and probability."""
    is_live_espn = anchor_source == "espn_consensus_devig"
    # An opening price estimated from neighbouring lines is good to about a cent, so on any anchor its
    # drift has to clear the full threshold, or that error alone picks the side.
    threshold = live_override_drift if is_live_espn or open_interpolated else fallback_override_drift
    pm_drift_triggered = abs(pm_drift) >= threshold
    if pm_drift_triggered:
        p_over = max(0.01, min(0.99, 0.5 + float(pm_drift)))
        side = "over" if pm_drift > 0.0 else "under"
    else:
        p_anchor_over = 1.0 - _NORM.cdf((float(contract_line) - float(anchor_line)) / float(sigma))
        p_over = (1.0 - float(logit_weight)) * p_anchor_over + float(logit_weight) * float(p_cls_over)
        if abs(p_over - 0.5) < 1e-12:
            side = "over" if model_mean >= contract_line else "under"
        else:
            side = "over" if p_over > 0.5 else "under"
    probability = p_over if side == "over" else (1.0 - p_over)
    return {
        "side": side,
        "probability": float(probability),
        "p_over": float(p_over),
        "pm_drift_triggered": bool(pm_drift_triggered),
    }


class TotalV14ProductionEngine:
    """Slate engine adapter producing ``GamePrediction`` objects with ``v14_cls_context``."""

    def __init__(self, engine_art: dict[str, Any], *, v91_art: dict[str, Any] | None = None) -> None:
        self.engine_art = engine_art
        self.model_version = str(engine_art.get("model_version") or "nba-total-v14-engine")
        self.artifact_hash = str(engine_art["artifact_hash"])
        if v91_art is None:
            v91_path = PROJECT_ROOT / str(
                engine_art.get("v91_artifact_path", "config/models/research/nba-total-margin-v9-1.json")
            )
            v91_art = json.loads(v91_path.read_text(encoding="utf-8"))
        self.v91_engine = NBAStructuralV91Engine.from_artifact(v91_art)

    def predict_games(
        self,
        history: Sequence[GameRecord],
        upcoming: Sequence[Any],
        *,
        season_types: dict[str, str] | None = None,
    ) -> list[GamePrediction]:
        if not upcoming:
            return []
        paths = RuntimePaths.resolve(repo_root=PROJECT_ROOT)
        cfg = ForwardConfig.default(paths.runtime_root, PROJECT_ROOT, paths.research_root)
        by_day_games: dict[str, list[Any]] = defaultdict(list)
        for g in upcoming:
            try:
                day = parse_utc(str(g.event_start_utc)).astimezone(EASTERN).date().isoformat()
            except ValueError:
                continue
            by_day_games[day].append(g)

        now = utc_now()
        v91_shared = _V91Shared(self.v91_engine, history)
        c9 = self.engine_art.get("c9_params") or {}
        lf = self.engine_art["linear_fits"]
        coef_v10, coef_180, coef_90 = lf["v10"], lf["iso180"], lf["iso90"]
        out: list[GamePrediction] = []
        for day, day_games in by_day_games.items():
            try:
                ds = _load_or_build_day_state(cfg, day, self.engine_art)
            except OSError:
                _logger.warning("nba-total-v14 state unavailable for %s", day, exc_info=True)
                ds = None

            report_dates = sorted({day, (date.fromisoformat(day) - timedelta(days=1)).isoformat()})
            injuries = (
                _AtTime(
                    live_injury_index(
                        nba_injury_live.load_reports(cfg.injury_root, report_dates),
                        nba_injury_live.load_rows(cfg.injury_root, report_dates),
                        now,
                    ),
                    now,
                )
                if ds is not None
                else None
            )

            for g in day_games:
                eid = str(g.event_id)
                comp = _v91_game_components(
                    self.v91_engine,
                    history,
                    type(
                        "_G",
                        (),
                        {
                            "away_team": g.away_team,
                            "home_team": g.home_team,
                            "event_start_utc": g.event_start_utc,
                            "season_type": (season_types or {}).get(eid, "regular-season"),
                        },
                    )(),
                    v91_shared,
                )
                hl_blend = comp["hl_blend"]
                v91_val = comp["v91_exact"]
                t_line = float(getattr(g, "total_line", None) or hl_blend)
                model_mean = hl_blend
                p_cls_over = 1.0 - _NORM.cdf((t_line - hl_blend) / 18.27)
                v14_ctx: dict[str, Any] = {"fallback": True, "v91": v91_val, "hl_blend": hl_blend}

                try:
                    if ds is not None:
                        home_id = ds.team_ids.get(g.home_team)
                        away_id = ds.team_ids.get(g.away_team)
                        home_tc = TEAM_TRICODES.get(g.home_team)
                        away_tc = TEAM_TRICODES.get(g.away_team)
                        box_stale = bool(
                            (home_id and not (ds.last_game.get(home_id) or (day, True))[1])
                            or (away_id and not (ds.last_game.get(away_id) or (day, True))[1])
                        )
                        # No report covering the game date: project_team(..., None) would treat every player as unknown and
                        # return a valid-looking avail projection, so the classifier would score off-distribution features.
                        inj_ok = injuries is not None and injuries.covers(day)
                        if home_id and away_id and home_tc and away_tc and not box_stale and inj_ok:
                            gbox = GameBox(
                                event_id=eid,
                                date=day,
                                start_utc=str(g.event_start_utc),
                                season_year=season_year_of(day),
                                season_type=(season_types or {}).get(eid, "regular-season"),
                                home_id=home_id,
                                away_id=away_id,
                                home_name=home_tc,
                                away_name=away_tc,
                                home_score=0,
                                away_score=0,
                                players=None,
                            )
                            feat_by_st: dict[str, dict[str, Any]] = {}
                            for name, st in (("v10", ds.st_v10), ("iso180", ds.st_180), ("iso90", ds.st_90)):
                                h_b2b, h_34 = st.rest_flags(home_id, day)
                                a_b2b, a_34 = st.rest_flags(away_id, day)
                                when = injury_decision_time(gbox)
                                rep_h = (
                                    injuries.team_report(day, away_tc, home_tc, home_tc, when)
                                    if injuries and injuries.covers(day)
                                    else None
                                )
                                rep_a = (
                                    injuries.team_report(day, away_tc, home_tc, away_tc, when)
                                    if injuries and injuries.covers(day)
                                    else None
                                )
                                row = {
                                    "eff_base": st.eff_base,
                                    "total_const": st.prior.total_const if st.prior else 0.0,
                                    "poss_hat": (st.pace_base + st.pace_dev(home_id) + st.pace_dev(away_id))
                                    if name == "v10"
                                    else (
                                        st.pace_base
                                        + st.pace_dev_for(home_id, gbox.season_year)
                                        + st.pace_dev_for(away_id, gbox.season_year)
                                    ),
                                    "home_b2b": h_b2b,
                                    "away_b2b": a_b2b,
                                    "home_3in4": h_34,
                                    "away_3in4": a_34,
                                    "playoff": gbox.playoff,
                                    "variants": {},
                                }
                                ph_ex = st.project_team(home_id, gbox.season_year)
                                pa_ex = st.project_team(away_id, gbox.season_year)
                                ph_av = st.project_team(home_id, gbox.season_year, rep_h)
                                pa_av = st.project_team(away_id, gbox.season_year, rep_a)
                                ph_c9 = _project_team_c9(st, home_id, gbox.season_year, rep_h, c9)
                                pa_c9 = _project_team_c9(st, away_id, gbox.season_year, rep_a, c9)
                                for vname, (ph, pa) in (
                                    ("v10_exavail", (ph_ex, pa_ex)),
                                    ("v10_avail", (ph_av, pa_av)),
                                    ("c9_avail", (ph_c9, pa_c9)),
                                ):
                                    reason = ph.reason or pa.reason
                                    row["variants"][vname] = (
                                        {"reason": reason}
                                        if reason
                                        else {
                                            "reason": None,
                                            "S_home": ph.strength,
                                            "S_away": pa.strength,
                                            "U_home": ph.total_impact,
                                            "U_away": pa.total_impact,
                                            "repl_home": ph.replacement_minutes,
                                            "repl_away": pa.replacement_minutes,
                                        }
                                    )
                                feat_by_st[name] = row

                            pv10 = _linear_total(feat_by_st["v10"], "v10_avail", coef_v10)
                            p_ex = _linear_total(feat_by_st["v10"], "v10_exavail", coef_v10)
                            p180 = _linear_total(feat_by_st["iso180"], "v10_avail", coef_180)
                            p90 = _linear_total(feat_by_st["iso90"], "v10_avail", coef_90)
                            if None not in (pv10, p_ex, p180, p90):
                                m = ds.matchup.extract_game_features(gbox)
                                v180 = feat_by_st["iso180"]["variants"]
                                av = v180["v10_avail"]
                                ex = v180["v10_exavail"]
                                c9v = v180["c9_avail"]
                                s_margin = float(av["S_home"]) - float(av["S_away"])
                                s_margin_ex = float(ex["S_home"]) - float(ex["S_away"])

                                sums = [0.0] * len(STAT_KEYS)
                                for tid in (home_id, away_id):
                                    proj = ds.st_180.project_team(tid, gbox.season_year)
                                    if proj.reason is not None:
                                        continue
                                    for pid, mins in proj.minutes.items():
                                        if mins <= 0:
                                            continue
                                        r = ds.st_180.box_rates_of(pid)
                                        w = mins / 48.0
                                        for i in range(len(STAT_KEYS)):
                                            sums[i] += w * float(r[i])
                                fga_sum = max(1.0, sums[_IDX["fga"]])
                                ortho = {
                                    **m,
                                    "inj_delta": float(p180) - float(p_ex),
                                    "p90_minus_p180": float(p90) - float(p180),
                                    "pts_hl3_25_diff": comp["pts_hl3_25_diff"],
                                    "fatigue_total": comp["fatigue_total"],
                                    "p_abs_margin": abs(s_margin),
                                    "p_close_game_ot": math.exp(-((s_margin / 7.5) ** 2)),
                                    "p_blowout_risk": max(0.0, abs(s_margin) - 8.0),
                                    "p_margin_inj_shift": abs(s_margin) - abs(s_margin_ex),
                                    "p_repl_c9": float(c9v["repl_home"]) + float(c9v["repl_away"]),
                                    "p_box_ts": float(
                                        sums[_IDX["pts"]] / (2.0 * (fga_sum + 0.44 * sums[_IDX["fta"]]))
                                    ),
                                    "p_box_oreb": float(sums[_IDX["oreb"]]),
                                    "p_box_pf": float(sums[_IDX["pf"]]),
                                }
                                line_diffs = {
                                    "iso90_minus_line": float(p90) - t_line,
                                    "iso180_minus_line": float(p180) - t_line,
                                    "v10_minus_line": float(pv10) - t_line,
                                    "hl_blend_minus_line": hl_blend - t_line,
                                    "v91_minus_line": v91_val - t_line,
                                }
                                p_cls_over = score_v14_cls_over(self.engine_art, ortho, line_diffs)
                                model_mean = (
                                    0.20 * float(p90)
                                    + 0.35 * float(p180)
                                    + 0.30 * float(pv10)
                                    + 0.15 * hl_blend
                                )
                                v14_ctx = {
                                    "fallback": False,
                                    "ortho": ortho,
                                    "p90": float(p90),
                                    "p180": float(p180),
                                    "pv10": float(pv10),
                                    "hl_blend": hl_blend,
                                    "v91": v91_val,
                                }
                except Exception:
                    _logger.warning(
                        "nba-total-v14 feature build failed for %s; structural fallback", eid, exc_info=True
                    )
                    model_mean = hl_blend
                    p_cls_over = 1.0 - _NORM.cdf((t_line - hl_blend) / 18.27)
                    v14_ctx = {"fallback": True, "v91": v91_val, "hl_blend": hl_blend}

                p_over = 1.0 - _NORM.cdf((t_line - model_mean) / 18.27)
                out.append(
                    GamePrediction(
                        event_id=eid,
                        event_start_utc=str(g.event_start_utc),
                        league=League.NBA,
                        away_team=g.away_team,
                        home_team=g.home_team,
                        market_type="total",
                        line=t_line,
                        probabilities={"over": p_over, "under": 1.0 - p_over},
                        uncertainty=18.27,
                        model_version=self.model_version,
                        feature_basis={"variant": "v14_full", "source": self.model_version},
                        rationale=f"nba-total-v14 base mean {model_mean:.2f}, P_cls(over)={p_cls_over * 100:.1f}%",
                        inference_inputs={
                            "mean": float(model_mean),
                            "sd": 18.27,
                            "v9_mean": float(v91_val),
                            "p_cls_over": float(p_cls_over),
                            "v14_ctx": v14_ctx,
                        },
                    )
                )
        return out
