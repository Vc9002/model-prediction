"""Upgraded PIT NBA basketball features for NBA Moneyline v13 research.

Reuses `ml_v12.features` sequential trackers while closing four key gaps discovered in v12:
  1. `MLPlayerState`: fixes `ROSTER_WINDOW` indexing over *boxed* games only so unboxed
     playoff games no longer erase active rosters on opening night (`NO_CALL_ROSTER_THIN`),
     plus computes PIT `roster_continuity` (fraction of minutes returning from `season - 1`).
  2. `NBA_ARENAS` + `ArenaTravelTracker`: Haversine flight miles traveled since previous
     game (`1g` & `3g`), eastward circadian timezone shift (`West -> East`), homestand length,
     and team-specific Home vs Away venue-split EWM net rating (`hl=20`).
  3. `MLV13MatchupTracker`: extends `MLMatchupTracker` with venue-split ORtg/DRtg, 3P% hot-hand
     luck regression (`hl=8` minus `hl=22`), and Pythagorean net rating vs opponent quality.
  4. `extract_skill_injury_deltas`: decomposes injury shock (`exavail - avail`) into lost
     scoring, playmaking (`ast`), rim/perimeter defense (`stl + blk`), and shooting efficiency.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any

import numpy as np
from ml_v12.features import MLMatchupTracker
from total_v13.models import AdaptiveV13PlayerState
from total_v14.models import _IDX, _TEAM_STAT_KEYS

from model_prediction.features.nba_player_ratings import (
    ROSTER_WINDOW,
    SHARE_WINDOW,
    STAT_KEYS,
    Candidate,
    GameBox,
    _role_mpg,
)

# Canonical 30 NBA franchise arena coordinates: (latitude, longitude, standard_utc_offset)
NBA_ARENAS: dict[str, tuple[float, float, float]] = {
    "Atlanta Hawks": (33.7573, -84.3963, -5.0),
    "Boston Celtics": (42.3662, -71.0621, -5.0),
    "Brooklyn Nets": (40.6826, -73.9754, -5.0),
    "Charlotte Hornets": (35.2251, -80.8392, -5.0),
    "Chicago Bulls": (41.8807, -87.6742, -6.0),
    "Cleveland Cavaliers": (41.4965, -81.6882, -5.0),
    "Dallas Mavericks": (32.7905, -96.8103, -6.0),
    "Denver Nuggets": (39.7487, -105.0077, -7.0),
    "Detroit Pistons": (42.3411, -83.0552, -5.0),
    "Golden State Warriors": (37.7680, -122.3877, -8.0),
    "Houston Rockets": (29.7508, -95.3621, -6.0),
    "Indiana Pacers": (39.7639, -86.1555, -5.0),
    "LA Clippers": (33.9451, -118.3422, -8.0),
    "Los Angeles Lakers": (34.0430, -118.2673, -8.0),
    "Memphis Grizzlies": (35.1382, -90.0505, -6.0),
    "Miami Heat": (25.7814, -80.1870, -5.0),
    "Milwaukee Bucks": (43.0451, -87.9172, -6.0),
    "Minnesota Timberwolves": (44.9795, -93.2760, -6.0),
    "New Orleans Pelicans": (29.9490, -90.0821, -6.0),
    "New York Knicks": (40.7505, -73.9934, -5.0),
    "Oklahoma City Thunder": (35.4634, -97.5151, -6.0),
    "Orlando Magic": (28.5392, -81.3839, -5.0),
    "Philadelphia 76ers": (39.9012, -75.1720, -5.0),
    "Phoenix Suns": (33.4457, -112.0712, -7.0),
    "Portland Trail Blazers": (45.5316, -122.6668, -8.0),
    "Sacramento Kings": (38.5802, -121.4997, -8.0),
    "San Antonio Spurs": (29.4270, -98.4375, -6.0),
    "Toronto Raptors": (43.6435, -79.3791, -5.0),
    "Utah Jazz": (40.7683, -111.9011, -7.0),
    "Washington Wizards": (38.8981, -77.0209, -5.0),
}


def _haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


class MLPlayerState(AdaptiveV13PlayerState):
    """PlayerLayerState subclass preserving rosters across unboxed games & computing continuity."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._team_seasons: dict[tuple[str, str], set[int]] = defaultdict(set)

    def _add_game(self, g: Any, growth: float, prior_z: np.ndarray | None) -> None:
        if g.players:
            sy = int(g.season_year)
            for p in g.side(True):
                if p.minutes > 0:
                    self._team_seasons[(p.player_id, g.home_id)].add(sy)
            for p in g.side(False):
                if p.minutes > 0:
                    self._team_seasons[(p.player_id, g.away_id)].add(sy)
        super()._add_game(g, growth, prior_z)

    def candidates(self, team_id: str, season_year: int) -> list[Candidate]:
        """Use boxed-game indices for ROSTER_WINDOW so unboxed playoff games never wipe opening rosters."""
        log = self.team_log.get(team_id, [])
        boxed_positions = [i for i, e in enumerate(log) if e.has_box]
        if not boxed_positions:
            return []
        cutoff_idx = boxed_positions[-ROSTER_WINDOW] if len(boxed_positions) > ROSTER_WINDOW else 0
        share_cut = boxed_positions[-SHARE_WINDOW] if len(boxed_positions) > SHARE_WINDOW else 0
        current_boxed = sum(1 for e in log if e.has_box and e.season_year == season_year)
        n = len(log)

        out: list[Candidate] = []
        for pid in sorted(self.team_members.get(team_id, ())):
            tr = self.tracks[pid]
            if tr.team_index < cutoff_idx:
                continue
            if current_boxed >= 3 and tr.season_year != season_year:
                continue
            w_start = max(share_cut, tr.stint_start)
            boxed_in_w = [i for i in range(w_start, n) if log[i].has_box]
            if not boxed_in_w:
                continue
            played_set = set(tr.played_idx or ())
            played = sum(1 for i in boxed_in_w if i in played_set)
            share = played / len(boxed_in_w)
            mpg = _role_mpg(list(tr.recent or ()))
            out.append(Candidate(pid, tr.name, mpg, share))
        return out

    def roster_continuity(self, team_id: str, season_year: int, proj_minutes: Any | None) -> float:
        """Fraction of projected tonight minutes belonging to players who played on this team in `season_year - 1`."""
        if not proj_minutes:
            cands = self.candidates(team_id, season_year)
            tot = sum(c.mpg * c.share for c in cands)
            if tot <= 0:
                return 0.5
            ret = sum(
                c.mpg * c.share
                for c in cands
                if (season_year - 1) in self._team_seasons.get((c.player_id, team_id), ())
            )
            return float(ret / tot)
        tot = sum(float(m) for m in proj_minutes.values() if m > 0)
        if tot <= 0:
            return 0.5
        ret = sum(
            float(m)
            for pid, m in proj_minutes.items()
            if m > 0 and (season_year - 1) in self._team_seasons.get((pid, team_id), ())
        )
        return float(ret / tot)


class ArenaTravelTracker:
    """Tracks PIT flight miles, West->East jet lag, homestands, and Home/Road net-rating splits."""

    def __init__(self, split_halflife: float = 18.0) -> None:
        self._last_loc: dict[str, str] = {}
        self._recent_miles: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=3))
        self._homestand: dict[str, int] = defaultdict(int)
        self._decay = 0.5 ** (1.0 / split_halflife)
        self._w_h: dict[str, float] = defaultdict(float)
        self._s_h: dict[str, float] = defaultdict(float)
        self._w_a: dict[str, float] = defaultdict(float)
        self._s_a: dict[str, float] = defaultdict(float)

    def _travel_for(self, team: str, venue_team: str) -> tuple[float, float, float]:
        cur = NBA_ARENAS.get(venue_team)
        prev_name = self._last_loc.get(team)
        prev = NBA_ARENAS.get(prev_name) if prev_name else None
        if cur is None or prev is None:
            return 0.0, float(sum(self._recent_miles[team])), 0.0
        miles = _haversine_miles(prev[0], prev[1], cur[0], cur[1])
        tz_east = max(0.0, cur[2] - prev[2])  # positive when flying West -> East
        return miles, float(sum(self._recent_miles[team]) + miles), tz_east

    def pregame_features(self, g: GameBox, rest_h: float, rest_a: float) -> dict[str, float]:
        venue = g.home_name
        mh, m3h, ezh = self._travel_for(g.home_name, venue)
        ma, m3a, eza = self._travel_for(g.away_name, venue)

        # Venue-split margins (home team's home performance vs away team's road performance)
        h_home_m = self._s_h[g.home_name] / max(1.0, self._w_h[g.home_name] + 5.0)
        a_away_m = self._s_a[g.away_name] / max(1.0, self._w_a[g.away_name] + 5.0)
        hs_h = float(min(7, self._homestand[g.home_name]))

        # Tired travel flag: heavy distance + short rest or Eastward jump
        jet_h = ezh / max(1.0, rest_h)
        jet_a = eza / max(1.0, rest_a)

        return {
            "travel_miles_1g_diff": float((ma - mh) / 1000.0),
            "travel_miles_3g_diff": float((m3a - m3h) / 1000.0),
            "tz_east_diff": float(eza - ezh),
            "jet_lag_diff": float(jet_a - jet_h),
            "homestand_h": hs_h,
            "venue_split_margin": float(h_home_m - a_away_m),
        }

    def update_game(self, g: GameBox) -> None:
        venue = g.home_name
        mh, _, _ = self._travel_for(g.home_name, venue)
        ma, _, _ = self._travel_for(g.away_name, venue)
        self._last_loc[g.home_name] = venue
        self._last_loc[g.away_name] = venue
        self._recent_miles[g.home_name].append(mh)
        self._recent_miles[g.away_name].append(ma)
        self._homestand[g.home_name] += 1
        self._homestand[g.away_name] = 0

        m = float(g.home_score - g.away_score)
        self._w_h[g.home_name] = self._decay * self._w_h[g.home_name] + 1.0
        self._s_h[g.home_name] = self._decay * self._s_h[g.home_name] + m
        self._w_a[g.away_name] = self._decay * self._w_a[g.away_name] + 1.0
        self._s_a[g.away_name] = self._decay * self._s_a[g.away_name] - m


class MLV13MatchupTracker(MLMatchupTracker):
    """Extends `MLMatchupTracker` with 3P% hot-hand regression & schedule asymmetry terms."""

    def extract_v13_features(self, g: GameBox) -> dict[str, float]:
        out = self.extract_ml_features(g)
        sy = int(g.season_year)
        _, _, _, pvec = self._league_priors(sy)
        h_all = self._ewm.get(g.home_id, 0, pvec, pseudo_w=4.0)
        a_all = self._ewm.get(g.away_id, 0, pvec, pseudo_w=4.0)
        h_sea = self._ewm.get(g.home_id, sy, pvec, pseudo_w=6.0)
        a_sea = self._ewm.get(g.away_id, sy, pvec, pseudo_w=6.0)
        idx = {k: i for i, k in enumerate(_TEAM_STAT_KEYS)}

        h_fast = 0.5 * h_all[0] + 0.5 * h_sea[0]
        a_fast = 0.5 * a_all[0] + 0.5 * a_sea[0]
        h_slow = h_all[1]
        a_slow = a_all[1]

        # Shooting hot-hand variance (fast hl=8 ts/fg3 minus slow hl=22) -> positive tends to mean-revert slightly
        fg3_hot_h = float(h_fast[idx["fg3_off"]] - h_slow[idx["fg3_off"]])
        fg3_hot_a = float(a_fast[idx["fg3_off"]] - a_slow[idx["fg3_off"]])
        ts_hot_h = float(h_fast[idx["ts_off"]] - h_slow[idx["ts_off"]])
        ts_hot_a = float(a_fast[idx["ts_off"]] - a_slow[idx["ts_off"]])

        rest_h, rest_a = out["rest_h"], out["rest_a"]
        b2b_h, b2b_a = out["b2b_h"], out["b2b_a"]
        out.update(
            {
                "fg3_hot_hand_diff": fg3_hot_h - fg3_hot_a,
                "ts_hot_hand_diff": ts_hot_h - ts_hot_a,
                "rested_vs_b2b": float(
                    (1.0 if rest_h >= 2.0 and b2b_a > 0.5 else 0.0)
                    - (1.0 if rest_a >= 2.0 and b2b_h > 0.5 else 0.0)
                ),
                "b2b_away_road": float(b2b_a * (1.0 if out["road_streak_a"] >= 1.0 else 0.0)),
                "sea_games_min": float(
                    min(
                        self._ewm.season_games[(g.home_id, sy)],
                        self._ewm.season_games[(g.away_id, sy)],
                    )
                ),
            }
        )
        return out


def extract_skill_injury_deltas(
    state: Any,
    game: GameBox,
    ex_h: Any,
    ex_a: Any,
    av_h: Any,
    av_a: Any,
) -> dict[str, float]:
    """Decompose injury shock (`exavail - avail`) into scoring, playmaking, and defensive impact."""

    def _team_rates(tid: str, proj: Any) -> tuple[float, float, float, float]:
        if proj is None or proj.reason is not None or not proj.minutes:
            return 0.0, 0.0, 0.0, 0.55
        sums = [0.0] * len(STAT_KEYS)
        for pid, mins in proj.minutes.items():
            if mins <= 0:
                continue
            r = state.box_rates_of(pid)
            w = float(mins) / 48.0
            for i in range(len(STAT_KEYS)):
                sums[i] += w * float(r[i])
        fga = max(1.0, sums[_IDX["fga"]])
        ts = sums[_IDX["pts"]] / (2.0 * (fga + 0.44 * sums[_IDX["fta"]]))
        return (
            float(sums[_IDX["pts"]]),
            float(sums[_IDX["ast"]]),
            float(sums[_IDX["stl"]] + sums[_IDX["blk"]]),
            float(ts),
        )

    eh = _team_rates(game.home_id, ex_h)
    ea = _team_rates(game.away_id, ex_a)
    ah = _team_rates(game.home_id, av_h)
    aa = _team_rates(game.away_id, av_a)
    return {
        "inj_lost_pts_diff": float((eh[0] - ah[0]) - (ea[0] - aa[0])),
        "inj_lost_ast_diff": float((eh[1] - ah[1]) - (ea[1] - aa[1])),
        "inj_lost_def_diff": float((eh[2] - ah[2]) - (ea[2] - aa[2])),
        "inj_lost_ts_diff": float((eh[3] - ah[3]) - (ea[3] - aa[3])),
    }
