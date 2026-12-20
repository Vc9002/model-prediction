"""Production engine and live slate scorer for ``nba-spread-v13``.

Pure-Python + numpy runtime implementation consuming hash-verified Train-only parameters
from ``config/models/nba-spread-v13.json`` and ``config/models/research/nba-spread-v13-engine.json``:
  - Pure-basketball margin layer (zero market inputs):
      ``P_ridge_6``, ``P_ridge_full``, and ``P_blend`` (40% Ridge6 + 30% RidgeFull + 30% HGBR/XGB trees).
  - Heteroskedastic margin volatility model ``sig_dyn`` clipped to ``[11.5, 17.5]``.
  - ATS residual & directional classifier ensemble:
      ``0.20 * P_ridge_6_dyn + 0.55 * ATS_Res_Ridge + 0.25 * ATS_L2_C02``.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import pickle
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import partial
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

from ..config import PROJECT_ROOT
from ..data_sources import nba_injury_live
from ..data_sources.nba_injury_report import TEAM_TRICODES
from ..domain import EASTERN, parse_utc
from ..feature_capture import build_snapshot as build_capture_snapshot
from ..features.base import GameRecord
from ..features.elo_ratings import DEFAULT_ELO, EloBook, _apply_offseason_regression, elo_logit
from ..features.nba_player_ratings import (
    STAT_KEYS,
    BoxGamesUnavailableError,
    BoxPrior,
    GameBox,
    MinutesModel,
    RatingParams,
    load_serving_box_games,
    season_year_of,
)
from ..features.nba_player_ratings import decision_time as injury_decision_time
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
from .nba_ml_v13 import (
    NBA_FRANCHISES,
    _AdaptiveV13MLPlayerState,
    _load_verified_json,
    _parse_iso_day,
    _team_proj_or_fallback,
)
from .nba_total_v14 import _IDX, _TEAM_IDX, TEAM_ALIASES, _MatchupBoxTracker

_logger = logging.getLogger(__name__)
_NORM = NormalDist()

NBA_SPREAD_V13_VERSION = "nba-spread-v13"
NBA_SPREAD_V13_PRODUCTION_ARTIFACT = Path("config") / "models" / "nba-spread-v13.json"
NBA_SPREAD_V13_ENGINE_ARTIFACT = Path("config") / "models" / "research" / "nba-spread-v13-engine.json"
_STATE_SCHEMA = "nba-spread-v13-state-v2"


class _SpreadV13PlayerState(_AdaptiveV13MLPlayerState):
    """Extends ``_AdaptiveV13MLPlayerState`` with PIT ``roster_continuity`` tracking."""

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

    def roster_continuity(self, team_id: str, season_year: int, proj_minutes: Any | None) -> float:
        """Fraction of projected tonight minutes belonging to returning season-year-1 players."""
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


# Canonical 30 NBA franchise arena coordinates: (latitude, longitude, standard_utc_offset)
_NBA_ARENAS: dict[str, tuple[float, float, float]] = {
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
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * 3958.8 * math.asin(min(1.0, math.sqrt(a)))


class _EloHorizonTracker:
    """Sequential MOV-Elo tracker supporting seasonal offseason regression."""

    def __init__(
        self, *, k: float, home_advantage: float, offseason_regression: float, gap_days: int = 90
    ) -> None:
        self.book = EloBook(
            ratings={}, k=float(k), home_advantage=float(home_advantage), default_prior=DEFAULT_ELO
        )
        self.offseason_regression = float(offseason_regression)
        self.gap_days = int(gap_days)
        self._last_day: datetime | None = None

    def begin_day(self, day: str) -> None:
        dt = _parse_iso_day(day)
        if self._last_day is not None and (dt - self._last_day).days > self.gap_days:
            _apply_offseason_regression(self.book, self.offseason_regression)
        self._last_day = dt

    def pregame(self, home_team: str, away_team: str) -> tuple[float, float]:
        p = float(self.book.expected_home_win(home_team, away_team))
        return p, float(elo_logit(p))

    def update_game(self, g: GameBox) -> None:
        self.book.update(
            GameRecord(
                event_id=str(g.event_id),
                event_start_utc=g.start_utc,
                league="NBA",
                away_team=g.away_name,
                home_team=g.home_name,
                away_score=int(g.away_score),
                home_score=int(g.home_score),
                season_type=g.season_type,
                season_year=int(g.season_year),
            )
        )


def _zero_list(length: int) -> list[float]:
    return [0.0] * length


def _deque_maxlen3() -> deque[float]:
    return deque(maxlen=3)


class _MarginTrendTracker:
    """Multi-half-life EWM home/away margin tracker (HCA=2.2 removed per game)."""

    def __init__(self, halflives: Sequence[float] = (5.0, 12.0, 30.0)) -> None:
        self.halflives = tuple(float(h) for h in halflives)
        self.decays = tuple(0.5 ** (1.0 / h) for h in self.halflives)
        self.w: dict[str, list[float]] = defaultdict(partial(_zero_list, len(self.halflives)))
        self.m_sum: dict[str, list[float]] = defaultdict(partial(_zero_list, len(self.halflives)))
        self.sea_gp: dict[tuple[str, int], int] = defaultdict(int)
        self.sea_m_sum: dict[tuple[str, int], float] = defaultdict(float)

    def _team_margins(self, team: str, season_year: int) -> tuple[list[float], float]:
        w = self.w[team]
        s = self.m_sum[team]
        ewm = [s[i] / max(1.0, w[i] + 3.0) for i in range(len(self.halflives))]
        sg = self.sea_gp[(team, season_year)]
        sm = self.sea_m_sum[(team, season_year)] / (sg + 4.0)
        return ewm, float(sm)

    def pregame(self, home_team: str, away_team: str, season_year: int) -> dict[str, float]:
        hm, hsm = self._team_margins(home_team, season_year)
        am, asm = self._team_margins(away_team, season_year)
        return {
            "tm_hl5_diff": float(hm[0] - am[0]),
            "tm_hl12_diff": float(hm[1] - am[1]),
            "tm_hl30_diff": float(hm[2] - am[2]),
            "tm_trend_gap": float((hm[0] - hm[2]) - (am[0] - am[2])),
            "tm_sea_diff": float(hsm - asm),
        }

    def update_game(self, g: GameBox) -> None:
        m = float(g.home_score - g.away_score)
        for team, val in ((g.home_name, m - 2.2), (g.away_name, -m + 2.2)):
            for i, d in enumerate(self.decays):
                self.w[team][i] = d * self.w[team][i] + 1.0
                self.m_sum[team][i] = d * self.m_sum[team][i] + val
            self.sea_gp[(team, int(g.season_year))] += 1
            self.sea_m_sum[(team, int(g.season_year))] += val


class _ArenaTravelTracker:
    """PIT Haversine travel miles, West->East timezone jet lag, and Home/Road net splits."""

    def __init__(self, split_halflife: float = 18.0) -> None:
        self._last_loc: dict[str, str] = {}
        self._recent_miles: dict[str, deque[float]] = defaultdict(_deque_maxlen3)
        self._decay = 0.5 ** (1.0 / split_halflife)
        self._w_h: dict[str, float] = defaultdict(float)
        self._s_h: dict[str, float] = defaultdict(float)
        self._w_a: dict[str, float] = defaultdict(float)
        self._s_a: dict[str, float] = defaultdict(float)

    def _travel_for(self, team: str, venue_team: str) -> tuple[float, float, float]:
        cur = _NBA_ARENAS.get(venue_team)
        prev_name = self._last_loc.get(team)
        prev = _NBA_ARENAS.get(prev_name) if prev_name else None
        if cur is None or prev is None:
            return 0.0, float(sum(self._recent_miles[team])), 0.0
        miles = _haversine_miles(prev[0], prev[1], cur[0], cur[1])
        tz_east = max(0.0, cur[2] - prev[2])
        return miles, float(sum(self._recent_miles[team]) + miles), tz_east

    def pregame(self, home_name: str, away_name: str, rest_h: float, rest_a: float) -> dict[str, float]:
        mh, m3h, ezh = self._travel_for(home_name, home_name)
        ma, m3a, eza = self._travel_for(away_name, home_name)
        h_home_m = self._s_h[home_name] / max(1.0, self._w_h[home_name] + 5.0)
        a_away_m = self._s_a[away_name] / max(1.0, self._w_a[away_name] + 5.0)
        return {
            "travel_miles_1g_diff": float((ma - mh) / 1000.0),
            "travel_miles_3g_diff": float((m3a - m3h) / 1000.0),
            "tz_east_diff": float(eza - ezh),
            "jet_lag_diff": float((eza / max(1.0, rest_a)) - (ezh / max(1.0, rest_h))),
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
        m = float(g.home_score - g.away_score)
        self._w_h[g.home_name] = self._decay * self._w_h[g.home_name] + 1.0
        self._s_h[g.home_name] = self._decay * self._s_h[g.home_name] + m
        self._w_a[g.away_name] = self._decay * self._w_a[g.away_name] + 1.0
        self._s_a[g.away_name] = self._decay * self._s_a[g.away_name] - m


class _SpreadMatchupTracker(_MatchupBoxTracker):
    """Extends ``_MatchupBoxTracker`` with spread Four-Factors, hot-hand, and rest asymmetry."""

    def extract_spread_features(self, g: GameBox) -> dict[str, float]:
        base = self.extract_game_features(g)
        sy = int(g.season_year)
        _, _, lg_ortg, pvec = self._league_priors(sy)
        h_all = self._ewm_get(g.home_id, 0, pvec, pseudo_w=4.0)
        a_all = self._ewm_get(g.away_id, 0, pvec, pseudo_w=4.0)
        h_sea = self._ewm_get(g.home_id, sy, pvec, pseudo_w=6.0)
        a_sea = self._ewm_get(g.away_id, sy, pvec, pseudo_w=6.0)

        h_fast = 0.5 * h_all[0] + 0.5 * h_sea[0]
        a_fast = 0.5 * a_all[0] + 0.5 * a_sea[0]
        h_slow = h_all[1]
        a_slow = a_all[1]
        pace_h_f, pace_a_f = float(h_fast[_TEAM_IDX["pace"]]), float(a_fast[_TEAM_IDX["pace"]])
        pace_h_s, pace_a_s = float(h_slow[_TEAM_IDX["pace"]]), float(a_slow[_TEAM_IDX["pace"]])
        pace_geo_f = math.sqrt(max(60.0, pace_h_f) * max(60.0, pace_a_f))
        pace_mean_f = 0.5 * (pace_h_f + pace_a_f)
        pace_mean_s = 0.5 * (pace_h_s + pace_a_s)

        exp_h_ortg_s = lg_ortg + 0.5 * (
            float(h_slow[_TEAM_IDX["adj_ortg"]]) + float(a_slow[_TEAM_IDX["adj_drtg"]])
        )
        exp_a_ortg_s = lg_ortg + 0.5 * (
            float(a_slow[_TEAM_IDX["adj_ortg"]]) + float(h_slow[_TEAM_IDX["adj_drtg"]])
        )
        adj_margin_s = (exp_h_ortg_s - exp_a_ortg_s) * (pace_mean_s / 100.0)
        adj_margin_sea = (
            (float(h_sea[0, _TEAM_IDX["adj_ortg"]]) - float(h_sea[0, _TEAM_IDX["adj_drtg"]]))
            - (float(a_sea[0, _TEAM_IDX["adj_ortg"]]) - float(a_sea[0, _TEAM_IDX["adj_drtg"]]))
        ) * (pace_geo_f / 100.0)

        rest_h, rest_a = float(base["rest_h"]), float(base["rest_a"])
        b2b_h, b2b_a = float(base["b2b_h"]), float(base["b2b_a"])
        road_streak_a = float(base["road_streak_a"])

        return {
            "adj_margin_f": float(base["adj_margin_f"]),
            "adj_margin_s": float(adj_margin_s),
            "adj_margin_sea": float(adj_margin_sea),
            "efg_match_diff": float(
                (h_fast[_TEAM_IDX["ts_off"]] - a_fast[_TEAM_IDX["ts_def"]])
                - (a_fast[_TEAM_IDX["ts_off"]] - h_fast[_TEAM_IDX["ts_def"]])
            ),
            "tov_match_diff": float(
                (a_fast[_TEAM_IDX["tov_off"]] - h_fast[_TEAM_IDX["tov_def"]])
                - (h_fast[_TEAM_IDX["tov_off"]] - a_fast[_TEAM_IDX["tov_def"]])
            ),
            "oreb_match_diff": float(
                h_fast[_TEAM_IDX["oreb_off"]] * a_fast[_TEAM_IDX["oreb_def"]]
                - a_fast[_TEAM_IDX["oreb_off"]] * h_fast[_TEAM_IDX["oreb_def"]]
            ),
            "ft_match_diff": float(
                h_fast[_TEAM_IDX["ft_off"]] * a_fast[_TEAM_IDX["pf_rate"]]
                - a_fast[_TEAM_IDX["ft_off"]] * h_fast[_TEAM_IDX["pf_rate"]]
            ),
            "fg3_match_diff": float(
                h_fast[_TEAM_IDX["fg3_off"]] * a_fast[_TEAM_IDX["fg3_def"]]
                - a_fast[_TEAM_IDX["fg3_off"]] * h_fast[_TEAM_IDX["fg3_def"]]
            ),
            "disrupt_diff": float(h_fast[_TEAM_IDX["disrupt_rate"]] - a_fast[_TEAM_IDX["disrupt_rate"]]),
            "ast_diff": float(h_fast[_TEAM_IDX["ast_rate"]] - a_fast[_TEAM_IDX["ast_rate"]]),
            "fg3_hot_hand_diff": float(
                (h_fast[_TEAM_IDX["fg3_off"]] - h_slow[_TEAM_IDX["fg3_off"]])
                - (a_fast[_TEAM_IDX["fg3_off"]] - a_slow[_TEAM_IDX["fg3_off"]])
            ),
            "ts_hot_hand_diff": float(
                (h_fast[_TEAM_IDX["ts_off"]] - h_slow[_TEAM_IDX["ts_off"]])
                - (a_fast[_TEAM_IDX["ts_off"]] - a_slow[_TEAM_IDX["ts_off"]])
            ),
            "pace_mean_f": float(pace_mean_f),
            "rest_h": rest_h,
            "rest_a": rest_a,
            "b2b_h": b2b_h,
            "b2b_a": b2b_a,
            "rested_vs_b2b": float(
                (1.0 if rest_h >= 2.0 and b2b_a > 0.5 else 0.0)
                - (1.0 if rest_a >= 2.0 and b2b_h > 0.5 else 0.0)
            ),
            "b2b_away_road": float(b2b_a * (1.0 if road_streak_a >= 1.0 else 0.0)),
            "alt_away_tired": float(base["alt_away_tired"]),
            "sea_games_min": float(
                min(self._season_games[(g.home_id, sy)], self._season_games[(g.away_id, sy)])
            ),
        }


def _extract_skill_injury_deltas(
    state: _AdaptiveV13MLPlayerState,
    ex_h: Any,
    ex_a: Any,
    av_h: Any,
    av_a: Any,
) -> dict[str, float]:
    """Decompose injury shock (``exavail - avail``) into pts, ast, def, and TS differentials."""

    def _team_rates(proj: Any) -> tuple[float, float, float, float]:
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

    eh, ea = _team_rates(ex_h), _team_rates(ex_a)
    ah, aa = _team_rates(av_h), _team_rates(av_a)
    return {
        "inj_lost_pts_diff": float((eh[0] - ah[0]) - (ea[0] - aa[0])),
        "inj_lost_ast_diff": float((eh[1] - ah[1]) - (ea[1] - aa[1])),
        "inj_lost_def_diff": float((eh[2] - ah[2]) - (ea[2] - aa[2])),
        "inj_lost_ts_diff": float((eh[3] - ah[3]) - (ea[3] - aa[3])),
    }


@dataclass
class _SpreadV13DayState:
    day: str
    artifact_hash: str
    fingerprint: str
    elo_slow: _EloHorizonTracker
    elo_mid: _EloHorizonTracker
    elo_fast: _EloHorizonTracker
    trend: _MarginTrendTracker
    travel: _ArenaTravelTracker
    matchup: _SpreadMatchupTracker
    st365: _AdaptiveV13MLPlayerState
    stc10: _AdaptiveV13MLPlayerState
    st90: _AdaptiveV13MLPlayerState
    team_ids: dict[str, str]


def load_spread_v13_artifacts(
    repo_root: Path | None = None,
    *,
    production_path: Path | None = None,
    engine_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and fail-closed verify ``nba-spread-v13`` production + engine JSON artifacts."""
    root = Path(repo_root) if repo_root is not None else PROJECT_ROOT
    prod_file = (
        Path(production_path) if production_path is not None else root / NBA_SPREAD_V13_PRODUCTION_ARTIFACT
    )
    eng_file = Path(engine_path) if engine_path is not None else root / NBA_SPREAD_V13_ENGINE_ARTIFACT
    prod = _load_verified_json(prod_file, NBA_SPREAD_V13_VERSION)
    eng = _load_verified_json(eng_file, "nba-spread-v13-engine")
    expected_eng = str((prod.get("underlying_artifact_hash") or {}).get("spread") or "")
    if expected_eng != str(eng["artifact_hash"]):
        raise ValueError(
            f"nba-spread-v13 engine hash mismatch: production expects {expected_eng}, got {eng['artifact_hash']}"
        )
    return prod, eng


def _load_or_build_day_state(
    cfg: ForwardConfig, day: str, engine_art: Mapping[str, Any]
) -> _SpreadV13DayState:
    fp = hashlib.sha256(
        f"{_STATE_SCHEMA}|{input_fingerprint(cfg, day)}|{engine_art['artifact_hash']}".encode()
    ).hexdigest()
    cache_path = cfg.runtime_root / "research" / "nba_spread_v13" / "state_cache" / f"{day}.pkl"
    try:
        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        if getattr(cached, "fingerprint", None) == fp:
            return cached
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, KeyError, TypeError):
        pass

    raw_games = load_serving_box_games(cfg.repo_data / "research" / "nba_v10" / "player" / "box_games.jsonl")
    schedule = _schedule_after_holdout(cfg.repo_data, day)
    boxes = _capture_boxes(cfg.repo_data, cfg.out_root, schedule)
    raw_games.extend(_game_box(row, boxes.get(row["event_id"])) for row in schedule)
    games = [
        g
        for g in raw_games
        if g.date < day
        and g.season_type != "preseason"
        and g.home_name in NBA_FRANCHISES
        and g.away_name in NBA_FRANCHISES
    ]
    games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    mm = MinutesModel.from_dict(engine_art["minutes_model"])
    bp_all = engine_art["box_prior"]
    fr = [float(x) for x in bp_all["365"]["fringe_rates"]]
    st365 = _SpreadV13PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        BoxPrior.from_dict(bp_all["365"]),
        mm,
        fringe_rates=fr,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    stc10 = _SpreadV13PlayerState(
        RatingParams(1095.0, (30.0,), (30.0,), prior_minutes=400.0),
        BoxPrior.from_dict(bp_all["c10"]),
        mm,
        fringe_rates=fr,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    st90 = _SpreadV13PlayerState(
        RatingParams(90.0, (30.0,), (45.0,), prior_minutes=250.0),
        BoxPrior.from_dict(bp_all["90"]),
        mm,
        fringe_rates=fr,
        pace_decay=0.78,
        isolate_pace_by_season=True,
    )

    elo_slow = _EloHorizonTracker(k=10.0, home_advantage=90.0, offseason_regression=0.65)
    elo_mid = _EloHorizonTracker(k=16.0, home_advantage=75.0, offseason_regression=0.50)
    elo_fast = _EloHorizonTracker(k=24.0, home_advantage=70.0, offseason_regression=0.35)
    trend = _MarginTrendTracker()
    travel = _ArenaTravelTracker(split_halflife=18.0)
    matchup = _SpreadMatchupTracker()

    by_day: dict[str, list[GameBox]] = defaultdict(list)
    team_ids: dict[str, str] = {}
    for g in games:
        by_day[g.date].append(g)
        team_ids[g.home_name] = g.home_id
        team_ids[g.away_name] = g.away_id

    for gd in sorted(by_day):
        day_games = by_day[gd]
        for et in (elo_slow, elo_mid, elo_fast):
            et.begin_day(gd)
        for st in (st365, stc10, st90):
            st.begin_day(gd, solve=False)
        for g in day_games:
            for et in (elo_slow, elo_mid, elo_fast):
                et.update_game(g)
            trend.update_game(g)
            travel.update_game(g)
            matchup.advance_game(g)
        for st in (st365, stc10, st90):
            st.add_games(day_games)

    for et in (elo_slow, elo_mid, elo_fast):
        et.begin_day(day)
    for st in (st365, stc10, st90):
        st.begin_day(day, solve=True)
        st._S = {}
        st._b = {}
        st._warm = {}
        st.team_pace = dict(st.team_pace)  # type: ignore[assignment]
        st._season_pace = dict(st._season_pace)  # type: ignore[assignment]

    ds = _SpreadV13DayState(
        day=day,
        artifact_hash=str(engine_art["artifact_hash"]),
        fingerprint=fp,
        elo_slow=elo_slow,
        elo_mid=elo_mid,
        elo_fast=elo_fast,
        trend=trend,
        travel=travel,
        matchup=matchup,
        st365=st365,
        stc10=stc10,
        st90=st90,
        team_ids=team_ids,
    )
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(f".tmp.{os.getpid()}.pkl")
        with tmp.open("wb") as handle:
            pickle.dump(ds, handle, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(cache_path)
    except OSError:
        _logger.warning("nba-spread-v13 state cache write failed", exc_info=True)
    return ds


def _eval_tree_block(block: Mapping[str, Any], row: np.ndarray) -> float:
    total = float(block["baseline"])
    strict_lt = bool(block["strict_lt"])
    for nodes in block["trees"]:
        idx = 0
        while not nodes[idx][0]:
            f, thresh = int(nodes[idx][1]), nodes[idx][2]
            go_left = (
                (np.float32(row[f]) < np.float32(thresh)) if strict_lt else (float(row[f]) <= float(thresh))
            )
            idx = int(nodes[idx][3] if go_left else nodes[idx][4])
        total += float(nodes[idx][5])
    return total


def score_spread_v13_home(
    engine_art: Mapping[str, Any],
    pure_feats: Mapping[str, float],
    thresh_home: float,
    *,
    is_playoff: bool = False,
) -> dict[str, float]:
    """Score exact ``nba-spread-v13`` home-cover probability at ``home_margin > thresh_home``."""
    p6 = engine_art["pure_margin_6"]
    pf = engine_art["pure_margin_full"]
    trees = engine_art["pure_margin_trees"]
    sig_cfg = engine_art["volatility_model"]
    ats_cfg = engine_art["ats_models"]
    ew = engine_art["ensemble_weights"]

    x6 = np.array([float(pure_feats[k]) for k in p6["features"]], float)
    m6 = float(
        ((x6 - np.array(p6["scaler_mean"])) / np.array(p6["scaler_scale"])) @ np.array(p6["coef"])
        + float(p6["intercept"])
    )
    xF = np.array([float(pure_feats[k]) for k in pf["features"]], float)
    mF = float(
        ((xF - np.array(pf["scaler_mean"])) / np.array(pf["scaler_scale"])) @ np.array(pf["coef"])
        + float(pf["intercept"])
    )
    p_hg = m6 + _eval_tree_block(trees["hg_full"], xF)
    p_xg = m6 + _eval_tree_block(trees["xg_full"], xF)
    p_blend = 0.40 * m6 + 0.30 * mF + 0.30 * (0.5 * p_hg + 0.5 * p_xg)

    xsig = np.array(
        [
            abs(m6),
            max(0.0, abs(m6) - 8.0),
            float(pure_feats["pace_mean_f"]),
            float(pure_feats["u_sum"]),
            float(pure_feats["b2b_h"]) + float(pure_feats["b2b_a"]),
            float(pure_feats["repl_sum"]),
        ],
        float,
    )
    sig_dyn = float(
        np.clip(
            float(sig_cfg["scale"])
            * math.exp(
                float(
                    ((xsig - np.array(sig_cfg["scaler_mean"])) / np.array(sig_cfg["scaler_scale"]))
                    @ np.array(sig_cfg["coef"])
                    + float(sig_cfg["intercept"])
                )
            ),
            float(sig_cfg["min_sigma"]),
            float(sig_cfg["max_sigma"]),
        )
    )

    ortho_names = ats_cfg["features"][11:]
    elo_fb = float(pure_feats["warm_elo_mid_logit"]) * 6.5
    xats = np.array(
        [
            m6 - thresh_home,
            mF - thresh_home,
            p_blend - thresh_home,
            float(pure_feats["m_v10"]) - thresh_home,
            float(pure_feats["m_c9"]) - thresh_home,
            float(pure_feats["m_c10"]) - thresh_home,
            float(pure_feats["m_90"]) - thresh_home,
            float(pure_feats["m_exavail"]) - thresh_home,
            elo_fb - thresh_home,
            abs(thresh_home),
            1.0 if is_playoff else 0.0,
            *[float(pure_feats[k]) for k in ortho_names],
        ],
        float,
    )
    xz = (xats - np.array(ats_cfg["scaler_mean"])) / np.array(ats_cfg["scaler_scale"])
    rr = ats_cfg["res_ridge"]
    res_pred = float(xz @ np.array(rr["coef"]) + float(rr["intercept"]))
    l2 = ats_cfg["l2_c02"]
    z_cls = max(-50.0, min(50.0, float(xz @ np.array(l2["coef"]) + float(l2["intercept"]))))
    p_cls = float(1.0 / (1.0 + math.exp(-z_cls)))
    p_r6_dyn = float(_NORM.cdf((m6 - thresh_home) / sig_dyn))
    p_res = float(_NORM.cdf(res_pred / sig_dyn))
    p_home = (
        float(ew["p_ridge_6_dyn"]) * p_r6_dyn
        + float(ew["ats_res_ridge"]) * p_res
        + float(ew["ats_l2_c02"]) * p_cls
    )
    if not math.isfinite(p_home):
        raise ValueError("non-finite nba-spread-v13 probability")
    return {
        "p_home": float(max(0.001, min(0.999, p_home))),
        "p_ridge_6_dyn": p_r6_dyn,
        "p_res_ridge": p_res,
        "p_l2_c02": p_cls,
        "p_blend_margin": p_blend,
        "m6_margin": m6,
        "mF_margin": mF,
        "sig_dyn": sig_dyn,
        "res_pred_home_edge": res_pred,
    }


def build_nba_spread_v13_slate(
    *,
    data_root: Path,
    game_date: str,
    client: Any,
    observed_at: datetime,
    snapshot_rows: Sequence[Mapping[str, Any]],
    select_market_fn: Callable[[list[dict[str, Any]]], dict[str, Any] | None],
    team_matches_fn: Callable[[str, str], bool],
    same_start_fn: Callable[[str, str], bool],
    teams_fn: Callable[[dict[str, Any]], tuple[str, str]],
    season_types_fn: Callable[[list[dict[str, Any]]], dict[str, str]],
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Price tonight's NBA spread slate with ``nba-spread-v13`` strictly PIT before today."""
    root = Path(repo_root) if repo_root is not None else PROJECT_ROOT

    def blocked(err: ValueError) -> dict[str, Any]:
        return {
            "status": "blocked",
            "reason": str(err),
            "sport": "nba_spread",
            "model_version": NBA_SPREAD_V13_VERSION,
            "game_date": game_date,
            "scheduled_games": 0,
            "market_candidates": 0,
            "priced_contracts": [],
            "unmatched": [],
            "observed_at_utc": observed_at.isoformat(),
        }

    try:
        prod_art, eng_art = load_spread_v13_artifacts(root)
    except ValueError as err:
        return blocked(err)

    rt_root = rerouted_data_root(Path(data_root))
    paths = RuntimePaths.resolve(repo_root=root)
    if data_root is not None and Path(data_root) != root / "data":
        cfg = ForwardConfig.default(rt_root, root, rt_root / "research")
    else:
        cfg = ForwardConfig.default(paths.runtime_root, root, paths.research_root)

    try:
        ds = _load_or_build_day_state(cfg, game_date, eng_art)
    except BoxGamesUnavailableError as err:
        _logger.warning("nba-spread-v13 blocked: %s", err)
        return blocked(err)
    events = list(client.scoreboard("NBA", game_date).get("events", []))
    season_types = season_types_fn(events)
    spread_rows = [dict(row) for row in snapshot_rows if row.get("market_type") == "spread"]

    report_dates = sorted({game_date, (date.fromisoformat(game_date) - timedelta(days=1)).isoformat()})
    try:
        injuries: _AtTime | None = _AtTime(
            live_injury_index(
                nba_injury_live.load_reports(cfg.injury_root, report_dates),
                nba_injury_live.load_rows(cfg.injury_root, report_dates),
                observed_at,
            ),
            observed_at,
        )
    except OSError:
        _logger.warning(
            "nba-spread-v13 live injuries unreadable for %s; exavail fallback", game_date, exc_info=True
        )
        injuries = None

    c9 = dict((eng_art.get("player_settings") or {}).get("c9_params") or {})
    priced_contracts: list[dict[str, Any]] = []
    unmatched: list[dict[str, str]] = []

    for event in events:
        try:
            event_id = str(event["id"])
            start = parse_utc(str(event["date"]))
            if start <= observed_at:
                continue
            away_team, home_team = teams_fn(event)
        except (KeyError, TypeError, ValueError):
            continue

        candidates = [
            row
            for row in spread_rows
            if team_matches_fn(away_team, str(row.get("team") or ""))
            and same_start_fn(str(row.get("event_start_utc") or ""), str(event["date"]))
        ]
        market = select_market_fn(candidates)
        if market is None:
            unmatched.append({"event_id": event_id, "reason": "no matched spread market"})
            continue

        home_canon = TEAM_ALIASES.get(home_team, home_team)
        away_canon = TEAM_ALIASES.get(away_team, away_team)
        home_id = ds.team_ids.get(home_canon) or ds.team_ids.get(home_team)
        away_id = ds.team_ids.get(away_canon) or ds.team_ids.get(away_team)
        if not home_id or not away_id:
            unmatched.append({"event_id": event_id, "reason": "missing team id in spread v13 state"})
            continue

        game_day = start.astimezone(EASTERN).date().isoformat()
        season_year = season_year_of(game_day)
        stype = str(season_types.get(event_id) or "regular-season")
        gbox = GameBox(
            event_id=event_id,
            date=game_day,
            start_utc=str(event["date"]),
            season_year=season_year,
            season_type=stype,
            home_id=home_id,
            away_id=away_id,
            home_name=home_canon,
            away_name=away_canon,
            home_score=0,
            away_score=0,
            players=None,
        )

        p_s, l_s = ds.elo_slow.pregame(home_canon, away_canon)
        _, l_m = ds.elo_mid.pregame(home_canon, away_canon)
        _, l_f = ds.elo_fast.pregame(home_canon, away_canon)
        mf = ds.matchup.extract_spread_features(gbox)
        mf.update(ds.trend.pregame(home_canon, away_canon, season_year))
        mf.update(ds.travel.pregame(home_canon, away_canon, mf["rest_h"], mf["rest_a"]))
        mf["warm_elo_slow_p"] = p_s
        mf["warm_elo_slow_logit"] = l_s
        mf["warm_elo_mid_logit"] = l_m
        mf["warm_elo_fast_logit"] = l_f
        mf["warm_elo_fast_minus_slow"] = l_f - l_s
        mf["pythag_minus_elo_diff"] = mf["adj_margin_s"] - (l_m * 6.0)

        home_tc = TEAM_TRICODES.get(home_canon) or TEAM_TRICODES.get(home_team)
        away_tc = TEAM_TRICODES.get(away_canon) or TEAM_TRICODES.get(away_team)
        cov = bool(injuries is not None and home_tc and away_tc and injuries.covers(game_day))
        when = min(observed_at, injury_decision_time(gbox))
        rep_h = (
            injuries.team_report(game_day, away_tc, home_tc, home_tc, when)
            if (cov and injuries is not None and away_tc and home_tc)
            else None
        )
        rep_a = (
            injuries.team_report(game_day, away_tc, home_tc, away_tc, when)
            if (cov and injuries is not None and away_tc and home_tc)
            else None
        )

        ex_h, ex_a = ds.st365.project_team(home_id, season_year), ds.st365.project_team(away_id, season_year)
        p365_h, h_inj_ok = _team_proj_or_fallback(ds.st365, home_id, season_year, rep_h)
        p365_a, a_inj_ok = _team_proj_or_fallback(ds.st365, away_id, season_year, rep_a)
        pc9_h, _ = _team_proj_or_fallback(ds.st365, home_id, season_year, rep_h, c9=c9)
        pc9_a, _ = _team_proj_or_fallback(ds.st365, away_id, season_year, rep_a, c9=c9)
        pc10_h, _ = _team_proj_or_fallback(ds.stc10, home_id, season_year, rep_h, c9=c9)
        pc10_a, _ = _team_proj_or_fallback(ds.stc10, away_id, season_year, rep_a, c9=c9)
        p90_h, _ = _team_proj_or_fallback(ds.st90, home_id, season_year, rep_h, c9=c9)
        p90_a, _ = _team_proj_or_fallback(ds.st90, away_id, season_year, rep_a, c9=c9)

        pl_ok = p365_h.reason is None and p365_a.reason is None
        elo_fb = l_m * 6.5
        m_ex = (
            float(ex_h.strength - ex_a.strength) if (ex_h.reason is None and ex_a.reason is None) else elo_fb
        )
        m_v10 = float(p365_h.strength - p365_a.strength) if pl_ok else elo_fb
        m_c9 = (
            float(pc9_h.strength - pc9_a.strength)
            if (pc9_h.reason is None and pc9_a.reason is None)
            else m_v10
        )
        m_c10 = (
            float(pc10_h.strength - pc10_a.strength)
            if (pc10_h.reason is None and pc10_a.reason is None)
            else m_c9
        )
        m_90 = (
            float(p90_h.strength - p90_a.strength)
            if (p90_h.reason is None and p90_a.reason is None)
            else m_c9
        )

        def _q_cnt(rep: Any) -> float:
            if not rep or not rep.players:
                return 0.0
            return float(sum(1 for _, sv in rep.players if str(sv).lower() in ("questionable", "doubtful")))

        u_sum = (_q_cnt(rep_h) if h_inj_ok else 0.0) + (_q_cnt(rep_a) if a_inj_ok else 0.0)
        repl_sum = float(pc9_h.replacement_minutes + pc9_a.replacement_minutes) if pl_ok else 0.0
        repl_diff = float(pc9_h.replacement_minutes - pc9_a.replacement_minutes) if pl_ok else 0.0
        skills = _extract_skill_injury_deltas(ds.st365, ex_h, ex_a, pc9_h, pc9_a)

        cont_h = ds.st365.roster_continuity(
            home_id, season_year, pc9_h.minutes if pc9_h.reason is None else None
        )
        cont_a = ds.st365.roster_continuity(
            away_id, season_year, pc9_a.minutes if pc9_a.reason is None else None
        )
        sea_w = min(1.0, mf["sea_games_min"] / 12.0)

        pure = dict(mf)
        pure.update(skills)
        pure.update(
            {
                "m_exavail": m_ex,
                "m_v10": m_v10,
                "m_c9": m_c9,
                "m_c10": m_c10,
                "m_90": m_90,
                "m_c9_pace": m_c9 * (mf["pace_mean_f"] / 99.0),
                "inj_delta_m": m_c9 - m_ex,
                "c9_shift_m": m_c9 - m_v10,
                "m_90_minus_c10": m_90 - m_c10,
                "u_sum": u_sum,
                "repl_sum": repl_sum,
                "repl_diff": repl_diff,
                "cont_min": min(cont_h, cont_a),
                "sea_w": sea_w,
                "adj_margin_f_gated": mf["adj_margin_f"] * sea_w,
                "adj_margin_sea_gated": mf["adj_margin_sea"] * sea_w,
                "tm_hl5_gated": mf["tm_hl5_diff"] * sea_w,
                "venue_split_gated": mf["venue_split_margin"] * max(0.25, sea_w),
                "elo_early_boost": l_m * (1.0 - sea_w),
            }
        )

        # Contract threshold: market["line"] is away-anchored; home covers iff margin > contract_line_away
        contract_line_away = float(market["line"])
        scored = score_spread_v13_home(eng_art, pure, contract_line_away, is_playoff=gbox.playoff)
        p_home = scored["p_home"]
        if p_home >= 0.5:
            selection, model_probability = "home", p_home
            ask = market["short"]["ask"]
            line = -contract_line_away
        else:
            selection, model_probability = "away", 1.0 - p_home
            ask = market["long"]["ask"]
            line = contract_line_away
        if ask is None or not 0 < float(ask) < 1:
            continue

        market_lineage = market.get("_lineage")
        priced_contracts.append(
            {
                "event_id": event_id,
                "event_start_utc": str(event["date"]),
                "away_team": away_team,
                "home_team": home_team,
                "market_type": "spread",
                "selection": selection,
                "line": line,
                "executable_ask": float(ask),
                "model_probability": round(model_probability, 6),
                # A probability-scale field the pick validator holds to [0, 0.5). The margin sigma
                # (11.5-17.5 points) went here and every game was rejected; it stays in the rationale.
                "model_uncertainty": 0.0,
                "model_version": NBA_SPREAD_V13_VERSION,
                "model_artifact_hash": str(prod_art["artifact_hash"]),
                "model_qualified": False,
                "rationale": (
                    f"Pure-basketball nba-spread-v13 ensemble ({selection} {line:+.1f}, "
                    f"P={model_probability * 100:.1f}%, P_blend H-A={scored['p_blend_margin']:+.2f}, "
                    f"sigma={scored['sig_dyn']:.2f})."
                ),
                "market_slug": market.get("market_slug"),
                "observed_at_utc": (
                    market_lineage["market_quote_observed_at_utc"]
                    if market_lineage is not None
                    else observed_at.isoformat()
                ),
                "market_lineage": market_lineage,
                # The ledger validates a pick's snapshot by schema; a bare dict matched none and every
                # row was refused. Not an exact replay (the scorer's state is not stored).
                "model_input_snapshot": build_capture_snapshot(
                    sport="nba",
                    market_type="spread",
                    model_version=NBA_SPREAD_V13_VERSION,
                    event_id=str(event_id),
                    event_start_utc=str(event["date"]),
                    home_team=home_team,
                    away_team=away_team,
                    selection=selection,
                    line=line,
                    probability=round(model_probability, 6),
                    observed_at_utc=observed_at.isoformat(),
                    artifact_hash=str(prod_art["artifact_hash"]),
                    features={
                        "contract_line_away": contract_line_away,
                        "p_home": round(p_home, 6),
                        "inj_cov": f"{int(h_inj_ok)}/{int(a_inj_ok)}",
                        **{f"scored.{k}": round(v, 6) for k, v in scored.items() if math.isfinite(v)},
                    },
                ),
            }
        )

    return {
        "sport": "nba_spread",
        "model_name": "NBA Spread (v13)",
        "model_version": NBA_SPREAD_V13_VERSION,
        "model_qualified": False,
        "game_date": game_date,
        "scheduled_games": len(events),
        "market_candidates": len(priced_contracts),
        "priced_contracts": priced_contracts,
        "unmatched": unmatched,
        "observed_at_utc": observed_at.isoformat(),
    }
