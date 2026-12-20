"""College Football (NCAAF) Comprehensive Feature Extraction Engine.

Implements research-grounded point-in-time features for College Football:
1. Native opponent-adjusted offensive/defensive ratings (EPA/PPA, Points Per Drive, Success Rates, Havoc, Line Yards)
2. Pace and possession modeling (neutral pace, expected possessions per game)
3. Granular preseason priors and transfer portal translation decay
4. Quarterback model with starter status, career starts, and probabilistic availability mixture
5. Multi-channel home-field advantage, travel distance (Haversine), timezone shifts, altitude/elevation, and bye-week rest disparities
6. Conditional weather mechanisms (wind x passing/explosiveness, precipitation x efficiency/turnovers, dome overrides)
7. FBS vs FCS classification and epistemic uncertainty quantification
"""

from __future__ import annotations

import bisect
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from typing import Any

from ..data_sources.cfb_data import (
    CFBTeam,
    calculate_haversine_distance,
    calculate_timezone_difference,
    resolve_team,
)
from ..domain import parse_utc
from ..features.base import GameRecord
from .cfb_team_identity import FBS, UNKNOWN, CFBTeamClasses, CFBTeamIdentity, row_season, row_start

_logger = logging.getLogger(__name__)

# (row, home team key, away team key) for one history row before the decision time
KeyedRow = tuple[Any, str, str]

# Baseline Constants (Calibrated to 2026 Empirical Reality)
CFB_BASELINE_TOTAL = 52.8
CFB_BASELINE_MARGIN_SD = 16.2
CFB_BASELINE_TOTAL_SD = 16.0
CFB_DEFAULT_HOME_ADVANTAGE_POINTS = 2.5
CFB_UNCERTAINTY_FLOOR = 0.04
CFB_UNCERTAINTY_CEILING = 0.25


@dataclass(frozen=True)
class CFBGameRecord(GameRecord):
    """Point-in-time completed CFB game with granular EPA, pace, and weather metadata."""

    possessions: float | None = None
    # ESPN team ids and the scoreboard feed groups that listed the event (80 = FBS, 81 = FCS); None on legacy rows
    home_team_id: str | None = None
    away_team_id: str | None = None
    feed_groups: tuple[int, ...] | None = None
    home_epa_per_play: float | None = None
    away_epa_per_play: float | None = None
    home_success_rate: float | None = None
    away_success_rate: float | None = None
    travel_distance_miles: float | None = None
    timezone_diff_hours: float | None = None
    home_returning_production: float | None = None
    away_returning_production: float | None = None
    home_transfer_index: float | None = None
    away_transfer_index: float | None = None
    home_qb_experience_starts: int | None = None
    away_qb_experience_starts: int | None = None
    elevation_ft: int | None = None
    is_dome: bool | None = None
    temperature_f: float | None = None
    wind_mph: float | None = None


CFB_UNCERTAINTY_FLOOR = 0.04
CFB_UNCERTAINTY_CEILING = 0.25

# Conference Tier Baseline Offsets (Points relative to FBS average)
CONFERENCE_TIER_OFFSETS: dict[str, float] = {
    "SEC": 8.5,
    "Big Ten": 7.5,
    "Big 12": 3.5,
    "ACC": 3.0,
    "Pac-12": 2.0,
    "FBS Independents": 2.0,
    "American Athletic": -1.0,
    "Mountain West": -2.5,
    "Sun Belt": -3.0,
    "Mid-American": -6.5,
    "Conference USA": -7.0,
    "FCS": -18.0,
}

# Conference Pace Offsets (Possessions per game delta relative to 12.4 baseline)
CONFERENCE_PACE_OFFSETS: dict[str, float] = {
    "Big 12": 0.6,
    "American Athletic": 0.5,
    "Sun Belt": 0.4,
    "SEC": 0.2,
    "ACC": 0.1,
    "Pac-12": 0.0,
    "Conference USA": 0.0,
    "Mid-American": -0.2,
    "Mountain West": -0.3,
    "Big Ten": -0.5,
    "FBS Independents": -0.4,
    "FCS": -0.3,
}

CLOCK_CONTROL_TEAMS: set[str] = {
    "Army Black Knights",
    "Navy Midshipmen",
    "Air Force Falcons",
    "Army",
    "Navy",
    "Air Force",
    "Iowa Hawkeyes",
    "Iowa",
}
FAST_TEMPO_TEAMS: set[str] = {
    "Tennessee Volunteers",
    "Ole Miss Rebels",
    "USF Bulls",
    "TCU Horned Frogs",
    "Tennessee",
    "Ole Miss",
    "USF",
    "TCU",
}

# Empirical Preseason Decay Schedule (Week 0 to Week 14)
# Prior weight decays exponentially as in-season sample accumulates
PRESEASON_DECAY_WEIGHTS: dict[int, float] = {
    0: 1.00,
    1: 0.90,
    2: 0.78,
    3: 0.65,
    4: 0.52,
    5: 0.40,
    6: 0.30,
    7: 0.22,
    8: 0.15,
    9: 0.10,
    10: 0.07,
    11: 0.05,
    12: 0.03,
    13: 0.02,
    14: 0.01,
}


def _get_val(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _keyed_past_rows(history: Sequence[Any], as_of_dt: datetime) -> tuple[CFBTeamIdentity, list[KeyedRow]]:
    """History rows that started strictly before ``as_of_dt``, keyed by canonical team identity.

    The identity is built from these rows only, so nothing after the decision time shapes it.
    """
    past = []
    for g in history:
        g_dt = row_start(g)
        if g_dt is not None and g_dt < as_of_dt:
            past.append(g)
    identity = CFBTeamIdentity.from_rows(past)
    return identity, [(g, *identity.row_keys(g)) for g in past]


# (home value, away value) of a history row's "EPA" channel; None = no value for that row
EpaReader = Callable[[Any], tuple[float | None, float | None]]


def _stored_epa(row: Any) -> tuple[float | None, float | None]:
    """The per-row ``*_epa_per_play`` fields the 2016-2026 backfill wrote (v2-v5). A row whose two values are both
    exactly 0.0 is the backfill's no-prior-game default and counts as missing."""
    h_epa = _get_val(row, "home_epa_per_play")
    a_epa = _get_val(row, "away_epa_per_play")
    if h_epa is None or a_epa is None or (h_epa == 0.0 and a_epa == 0.0):
        return None, None
    return h_epa, a_epa


def _class_conference(classes: CFBTeamClasses, key: str, season: int, team: CFBTeam | None) -> str:
    """Conference whose tier offset prices a team in ``season``: one rule for the team, its Elo opponents and
    its efficiency opponents.

    The three call sites used to disagree on an unresolved team (Mid-American, Mid-American, FBS Independents
    +2.0), so one FCS opponent was priced three ways. FCS or UNKNOWN class => FCS; an FBS team the static
    table misses (or lists as FCS) => Mid-American, the long-standing team-side fallback.
    """
    label, _ = classes.classify(key, season)
    if label != FBS:
        return "FCS"
    if team is not None and team.tier != "FCS":
        return team.conference
    return "Mid-American"


def _normal_cdf(x: float, mean: float, sd: float) -> float:
    """Standard Gaussian cumulative distribution function."""
    if sd <= 0:
        return 0.5 if x == mean else (1.0 if x > mean else 0.0)
    return 0.5 * (1.0 + math.erf((x - mean) / (sd * math.sqrt(2.0))))


@dataclass(frozen=True)
class CFBTeamState:
    team_name: str
    conference: str
    tier: str  # "P4", "G6", "FCS"
    games_played: int
    raw_offense_ppg: float
    raw_defense_ppg: float
    adj_offense_ppp: float
    adj_defense_ppp: float
    adj_offense_epa: float
    adj_defense_epa: float
    success_rate_off: float
    success_rate_def: float
    havoc_rate: float
    line_yards_per_rush: float
    pace_seconds_per_play: float
    possessions_per_game: float
    elo_rating: float
    returning_production: float
    transfer_index: float
    qb_career_starts: int
    qb_is_starter: bool


@dataclass(frozen=True)
class CFBMatchupFeatures:
    event_id: str
    game_start_utc: str
    away_team: str
    home_team: str
    is_neutral_site: bool

    # Team Latent Ratings & Win Probabilities
    elo_away: float
    elo_home: float
    elo_home_win_prob: float

    # Efficiency & Opponent Adjustment
    away_offense_ppp: float
    away_defense_ppp: float
    home_offense_ppp: float
    home_defense_ppp: float
    away_epa_net: float
    home_epa_net: float
    efficiency_gap: float

    # Pace & Possessions
    projected_possessions: float
    away_pace_sec: float
    home_pace_sec: float

    # Environment, Travel, Altitude & Rest
    travel_distance_miles: float
    timezones_crossed: float
    stadium_elevation_ft: float
    altitude_fatigue_penalty: float
    away_rest_days: float
    home_rest_days: float
    rest_disparity: float
    home_bye_advantage: float
    home_field_advantage_points: float

    # Weather Conditional Adjustments
    temperature_f: float
    wind_mph: float
    precipitation_in: float
    is_dome: bool
    weather_total_adjustment: float

    # Projections
    projected_away_points: float
    projected_home_points: float
    projected_margin_home: float  # Home minus Away
    projected_total: float  # Home plus Away

    # Preseason / QB / Availability Priors
    away_preseason_prior_weight: float
    home_preseason_prior_weight: float
    away_qb_value_adjustment: float
    home_qb_value_adjustment: float

    # Uncertainty Quantification
    uncertainty: float
    sample_games: int
    is_fbs_vs_fcs: bool
    is_conference_matchup: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "game_start_utc": self.game_start_utc,
            "away_team": self.away_team,
            "home_team": self.home_team,
            "is_neutral_site": self.is_neutral_site,
            "elo_away": round(self.elo_away, 1),
            "elo_home": round(self.elo_home, 1),
            "elo_home_win_prob": round(self.elo_home_win_prob, 4),
            "projected_possessions": round(self.projected_possessions, 1),
            "projected_away_points": round(self.projected_away_points, 1),
            "projected_home_points": round(self.projected_home_points, 1),
            "projected_margin_home": round(self.projected_margin_home, 1),
            "projected_total": round(self.projected_total, 1),
            "efficiency_gap": round(self.efficiency_gap, 3),
            # The v4 artifact declares these by name; a serving dict that omits them makes
            # the artifact's feature list unverifiable against what production recorded.
            "away_offense_ppp": round(self.away_offense_ppp, 4),
            "home_offense_ppp": round(self.home_offense_ppp, 4),
            "away_defense_ppp": round(self.away_defense_ppp, 4),
            "home_defense_ppp": round(self.home_defense_ppp, 4),
            "away_preseason_prior_weight": round(self.away_preseason_prior_weight, 3),
            "home_preseason_prior_weight": round(self.home_preseason_prior_weight, 3),
            "away_qb_value_adjustment": round(self.away_qb_value_adjustment, 3),
            "home_qb_value_adjustment": round(self.home_qb_value_adjustment, 3),
            "sample_games": self.sample_games,
            "travel_distance_miles": round(self.travel_distance_miles, 0),
            "stadium_elevation_ft": round(self.stadium_elevation_ft, 0),
            "altitude_fatigue_penalty": round(self.altitude_fatigue_penalty, 2),
            "home_field_advantage_points": round(self.home_field_advantage_points, 2),
            "weather_total_adjustment": round(self.weather_total_adjustment, 2),
            "is_dome": self.is_dome,
            "uncertainty": round(self.uncertainty, 4),
            "is_fbs_vs_fcs": self.is_fbs_vs_fcs,
            "is_conference_matchup": self.is_conference_matchup,
        }


class CFBFeatureExtractor:
    """Extracts point-in-time features from strictly past games only."""

    def __init__(
        self,
        home_advantage_points: float = CFB_DEFAULT_HOME_ADVANTAGE_POINTS,
        margin_sd: float = CFB_BASELINE_MARGIN_SD,
        total_sd: float = CFB_BASELINE_TOTAL_SD,
    ) -> None:
        self.home_advantage_points = home_advantage_points
        self.margin_sd = margin_sd
        self.total_sd = total_sd
        # Per-instance snapshot of one history list: its row start times and the identity/keyed rows/classes
        # built for each strict past prefix. A slate asks for the same history once per game; without this,
        # every game rebuilt the team identity, keyed rows and division classes for all ~16k history rows.
        self._history_contexts: dict[int, tuple[Sequence[Any], int, list[datetime | None], bool, dict[Any, tuple[Any, list[KeyedRow], CFBTeamClasses]]]] = {}
        self._epa_reader_cache: tuple[list[KeyedRow], EpaReader | None] | None = None

    def _past_context(
        self, history: Sequence[Any], start_dt: datetime
    ) -> tuple[CFBTeamIdentity, list[KeyedRow], CFBTeamClasses]:
        """Identity, keyed rows and classes for rows strictly before ``start_dt`` (cached per past prefix)."""
        entry = self._history_contexts.get(id(history))
        if entry is None or entry[0] is not history or entry[1] != len(history):
            starts = [row_start(g) for g in history]
            monotonic = all(start is not None for start in starts) and all(
                left <= right for left, right in pairwise(starts)
            )
            entry = (history, len(history), starts, monotonic, {})
            self._history_contexts[id(history)] = entry
        _, _, starts, monotonic, cache = entry
        if monotonic:
            key: Any = ("prefix", bisect.bisect_left(starts, start_dt))
            if key not in cache:
                past = list(history[: key[1]])
                identity = CFBTeamIdentity.from_rows(past)
                keyed_rows = [(g, *identity.row_keys(g)) for g in past]
                cache[key] = (identity, keyed_rows, CFBTeamClasses.from_keyed_rows(keyed_rows))
        else:
            key = ("as_of", start_dt)
            if key not in cache:
                past = [g for g in history if (dt := row_start(g)) is not None and dt < start_dt]
                identity = CFBTeamIdentity.from_rows(past)
                keyed_rows = [(g, *identity.row_keys(g)) for g in past]
                cache[key] = (identity, keyed_rows, CFBTeamClasses.from_keyed_rows(keyed_rows))
        return cache[key]

    def _cached_epa_reader(self, keyed_rows: list[KeyedRow]) -> EpaReader | None:
        cached = self._epa_reader_cache
        if cached is not None and cached[0] is keyed_rows:
            return cached[1]
        reader = self._epa_reader(keyed_rows)
        self._epa_reader_cache = (keyed_rows, reader)
        return reader

    # Seams for cfb-structural-v5.1 (features/cfb_features_v51.py). The defaults are v2-v5's behaviour and must
    # stay bit-identical: the static team table for the conference flag, the stored per-row "EPA" fields.
    def _is_conference_matchup(
        self,
        season: int,
        *,
        away_team: str,
        home_team: str,
        away_obj: CFBTeam | None,
        home_obj: CFBTeam | None,
        away_team_id: str | None,
        home_team_id: str | None,
    ) -> bool:
        return bool(
            away_obj
            and home_obj
            and away_obj.conference == home_obj.conference
            and away_obj.conference not in ("FBS Independents", "FCS")
        )

    def _epa_reader(self, keyed_rows: Sequence[KeyedRow]) -> EpaReader | None:
        return None

    def _compute_team_state(
        self,
        history: Sequence[Any],
        team_name: str,
        as_of_dt: datetime,
        season_year: int,
        week: int,
        *,
        team_key: str | None = None,
        keyed_rows: Sequence[KeyedRow] | None = None,
        classes: CFBTeamClasses | None = None,
        epa_of: EpaReader | None = None,
    ) -> CFBTeamState:
        """Compute point-in-time team state using only games before as_of_dt.

        History rows are matched on the canonical team key, not the display name: ESPN renamed teams mid-2026
        (App State / Appalachian State, Hawai'i / Hawaii, San José / San Jose) and an exact-name match split each
        into two partial histories.
        """
        if keyed_rows is None or team_key is None:
            identity, keyed_rows = _keyed_past_rows(history, as_of_dt)
            team_key = identity.key(team_name)
        if classes is None:
            classes = CFBTeamClasses.from_keyed_rows(keyed_rows)
        team_obj = resolve_team(team_name)
        # Tier follows the season's division class; the static table only says which FBS tier. A team with no
        # class evidence is not-FBS (fail closed), so an unknown opponent cannot pass as an FBS-vs-FBS game.
        team_class, _ = classes.classify(team_key, season_year)
        if team_class == FBS:
            tier = team_obj.tier if team_obj and team_obj.tier != "FCS" else "G6"
        else:
            tier = "FCS"
        conf = _class_conference(classes, team_key, season_year, team_obj)

        # Prior power level from conference tier and historical baseline
        conf_offset = CONFERENCE_TIER_OFFSETS.get(conf, 0.0)
        base_elo = 1500.0 + (conf_offset * 25.0)

        # Strictly past games of this team (keyed_rows holds only rows before as_of_dt), in history order.
        # Each entry is (row, is_home, opponent display name, opponent key).
        past_games: list[tuple[Any, bool, str, str]] = []
        for g, h_key, a_key in keyed_rows:
            if h_key == team_key:
                past_games.append((g, True, _get_val(g, "away_team", ""), a_key))
            elif a_key == team_key:
                past_games.append((g, False, _get_val(g, "home_team", ""), h_key))

        # Current season games: resolve from attribute or timestamp to prevent cross-season leakage
        _resolve_game_season = row_season

        curr_season_games = [p for p in past_games if _resolve_game_season(p[0]) == season_year]

        n_games = len(curr_season_games)
        decay_w = PRESEASON_DECAY_WEIGHTS.get(min(week, 14), 0.10)

        # Elo rating calculation with opponent adjustment and 35% offseason reversion
        current_elo = base_elo
        last_season = None
        for g, is_home, opp_name, opp_key in past_games[-20:]:  # Rolling 20 games
            g_season = _resolve_game_season(g)
            if last_season is not None and g_season != last_season:
                # 35% offseason regression toward conference baseline (reflects roster/portal turnover)
                current_elo = 0.65 * current_elo + 0.35 * base_elo
            last_season = g_season

            team_score = _get_val(g, "home_score", 0) if is_home else _get_val(g, "away_score", 0)
            opp_score = _get_val(g, "away_score", 0) if is_home else _get_val(g, "home_score", 0)
            won = team_score > opp_score
            margin = abs(team_score - opp_score)

            # Opponent-aware strength baseline
            opp_conf = _class_conference(
                classes, opp_key, g_season if g_season is not None else season_year, resolve_team(opp_name)
            )
            opp_base_elo = 1500.0 + (CONFERENCE_TIER_OFFSETS.get(opp_conf, 0.0) * 25.0)

            # Margin of victory multiplier for CFB
            mov_mult = math.log(max(1.0, float(margin)) + 1.0) * (
                2.2 / (1.0 + 0.001 * abs(current_elo - opp_base_elo))
            )
            k_factor = 25.0 * mov_mult

            # Expected win probability against opponent's baseline rating
            exp_win = 1.0 / (1.0 + 10.0 ** (-(current_elo - opp_base_elo) / 400.0))
            actual_res = 1.0 if won else (0.5 if team_score == opp_score else 0.0)
            current_elo += k_factor * (actual_res - exp_win)

        # Apply offseason reversion for current season if last past game was from a prior season
        if last_season is not None and season_year is not None and season_year != last_season:
            current_elo = 0.65 * current_elo + 0.35 * base_elo

        # Estimate dynamic team pace & expected possessions
        base_team_possessions = 12.4 + CONFERENCE_PACE_OFFSETS.get(conf, 0.0)
        if team_name in CLOCK_CONTROL_TEAMS:
            base_team_possessions -= 1.8  # ~10.6 possessions (Army/Navy/Air Force/Iowa)
        elif team_name in FAST_TEMPO_TEAMS:
            base_team_possessions += 1.6  # ~14.0 possessions (Tennessee/Ole Miss/USF)

        # Efficiency calculation with opponent defensive adjustment
        if curr_season_games:
            pts_scored = []
            pts_allowed = []
            adj_scored = []
            adj_allowed = []
            for g, is_home, opp_name, opp_key in curr_season_games:
                opp_conf = _class_conference(classes, opp_key, season_year, resolve_team(opp_name))
                opp_offset = CONFERENCE_TIER_OFFSETS.get(opp_conf, 0.0)

                s_pts = float(_get_val(g, "home_score", 0) if is_home else _get_val(g, "away_score", 0))
                a_pts = float(_get_val(g, "away_score", 0) if is_home else _get_val(g, "home_score", 0))
                pts_scored.append(s_pts)
                pts_allowed.append(a_pts)

                # Ridge-regularized opponent strength adjustment:
                # Scoring against a top defense (e.g. SEC +8.5) is scaled up;
                # Scoring against FCS (-18.0) is shrunk down to avoid soft-schedule inflation.
                # The signs were inverted until 2026-11-21 (FCS opponents credited +6.3 scored per game).
                adj_scored.append(s_pts + (opp_offset * 0.35))
                adj_allowed.append(a_pts - (opp_offset * 0.35))

            raw_off_ppg = float(sum(pts_scored)) / float(n_games)
            raw_def_ppg = float(sum(pts_allowed)) / float(n_games)
            adj_off_ppg = float(sum(adj_scored)) / float(n_games)
            adj_def_ppg = float(sum(adj_allowed)) / float(n_games)

            # In-season pace adjustment from realized game scoring
            pace_dev = ((raw_off_ppg + raw_def_ppg) - 54.0) / 25.0
            team_possessions = max(9.8, min(15.2, base_team_possessions + 0.3 * pace_dev))
        else:
            raw_off_ppg = 27.0 + (conf_offset * 0.5)
            raw_def_ppg = 27.0 - (conf_offset * 0.5)
            adj_off_ppg = raw_off_ppg
            adj_def_ppg = raw_def_ppg
            team_possessions = max(9.8, min(15.2, base_team_possessions))

        # Dynamic seconds per play
        team_pace_seconds = max(19.0, min(30.0, 720.0 / team_possessions / 2.4))

        # Prior PPP (Points Per Possession, baseline ~2.25)
        prior_off_ppp = max(1.0, 2.25 + (conf_offset * 0.08))
        prior_def_ppp = max(1.0, 2.25 - (conf_offset * 0.08))

        # Sample PPP using opponent-adjusted PPG and team possessions
        sample_off_ppp = max(0.8, adj_off_ppg / team_possessions)
        sample_def_ppp = max(0.8, adj_def_ppg / team_possessions)

        # Blended with learned preseason decay
        adj_off_ppp = decay_w * prior_off_ppp + (1.0 - decay_w) * sample_off_ppp
        adj_def_ppp = decay_w * prior_def_ppp + (1.0 - decay_w) * sample_def_ppp

        # Rolling opponent-adjusted EPA from past games
        epas_off: list[float] = []
        epas_def: list[float] = []
        read_epa = epa_of if epa_of is not None else _stored_epa
        for g, is_h, _opp, _opp_key in curr_season_games:
            h_epa, a_epa = read_epa(g)
            if h_epa is not None and a_epa is not None:
                epas_off.append(float(h_epa if is_h else a_epa))
                epas_def.append(float(a_epa if is_h else h_epa))

        if epas_off:
            sample_off_epa = float(sum(epas_off) / len(epas_off))
            sample_def_epa = float(sum(epas_def) / len(epas_def))
            prior_off_epa = conf_offset * 0.015
            prior_def_epa = -conf_offset * 0.015
            adj_off_epa = decay_w * prior_off_epa + (1.0 - decay_w) * sample_off_epa
            adj_def_epa = decay_w * prior_def_epa + (1.0 - decay_w) * sample_def_epa
        else:
            adj_off_epa = (adj_off_ppp - 2.25) * 0.12
            adj_def_epa = (2.25 - adj_def_ppp) * 0.12

        return CFBTeamState(
            team_name=team_name,
            conference=conf,
            tier=tier,
            games_played=n_games,
            raw_offense_ppg=raw_off_ppg,
            raw_defense_ppg=raw_def_ppg,
            adj_offense_ppp=adj_off_ppp,
            adj_defense_ppp=adj_def_ppp,
            adj_offense_epa=adj_off_epa,
            adj_defense_epa=adj_def_epa,
            success_rate_off=0.42 + adj_off_epa * 0.4,
            success_rate_def=0.42 - adj_def_epa * 0.4,
            havoc_rate=0.15 + adj_def_epa * 0.2,
            line_yards_per_rush=2.8 + adj_off_epa * 0.5,
            pace_seconds_per_play=round(team_pace_seconds, 1),
            possessions_per_game=round(team_possessions, 2),
            elo_rating=current_elo,
            returning_production=0.65,
            transfer_index=0.15,
            qb_career_starts=12,
            qb_is_starter=True,
        )

    def extract_features(
        self,
        history: Sequence[Any],
        away_team: str,
        home_team: str,
        event_id: str,
        game_start_utc: str,
        season_year: int | None = None,
        week: int = 1,
        wind_mph: float | None = None,
        temperature_f: float | None = None,
        precipitation_in: float | None = None,
        is_neutral_site: bool = False,
        qb_starter_prob_away: float = 1.0,
        qb_starter_prob_home: float = 1.0,
        away_team_id: str | None = None,
        home_team_id: str | None = None,
    ) -> CFBMatchupFeatures:
        start_dt = parse_utc(game_start_utc)
        # CFB bowl and CFP games are played in January and early February.
        # If season_year was passed as the calendar year of January/February, or not passed,
        # it refers to the fall season that started the previous calendar year.
        if season_year is not None:
            if start_dt.month in (1, 2) and season_year == start_dt.year:
                resolved_season_year = season_year - 1
            else:
                resolved_season_year = season_year
        else:
            resolved_season_year = start_dt.year - 1 if start_dt.month in (1, 2) else start_dt.year

        away_obj = resolve_team(away_team)
        home_obj = resolve_team(home_team)
        is_conf_matchup = self._is_conference_matchup(
            resolved_season_year,
            away_team=away_team,
            home_team=home_team,
            away_obj=away_obj,
            home_obj=home_obj,
            away_team_id=away_team_id,
            home_team_id=home_team_id,
        )

        # 1. State Computation. Identity is built from rows before kickoff only; a slate team resolves by name,
        # else by the event's ESPN team id.
        identity, keyed_rows, classes = self._past_context(history, start_dt)
        epa_of = self._cached_epa_reader(keyed_rows)
        away_key = identity.key(away_team, str(away_team_id) if away_team_id else None)
        home_key = identity.key(home_team, str(home_team_id) if home_team_id else None)
        for name, key in ((away_team, away_key), (home_team, home_key)):
            label, source = classes.classify(key, resolved_season_year)
            if label == UNKNOWN:
                _logger.warning(
                    "NCAAF %s: %r (key %s) has no FBS/FCS class evidence for season %s (%s); "
                    "treated as not-FBS, so is_fbs_vs_fcs is set (fail closed)",
                    event_id,
                    name,
                    key,
                    resolved_season_year,
                    source,
                )
        away_state = self._compute_team_state(
            history,
            away_team,
            start_dt,
            resolved_season_year,
            week,
            team_key=away_key,
            keyed_rows=keyed_rows,
            classes=classes,
            epa_of=epa_of,
        )
        home_state = self._compute_team_state(
            history,
            home_team,
            start_dt,
            resolved_season_year,
            week,
            team_key=home_key,
            keyed_rows=keyed_rows,
            classes=classes,
            epa_of=epa_of,
        )

        is_fbs_fcs = away_state.tier == "FCS" or home_state.tier == "FCS"

        # 2. Geography, Travel & Altitude
        if home_obj and away_obj and not is_neutral_site:
            travel_dist = calculate_haversine_distance(
                away_obj.latitude,
                away_obj.longitude,
                home_obj.latitude,
                home_obj.longitude,
            )
            tz_crossed = abs(calculate_timezone_difference(away_obj.longitude, home_obj.longitude))
            stadium_elev = home_obj.elevation_ft
            is_dome = home_obj.is_dome
        else:
            travel_dist = 0.0
            tz_crossed = 0.0
            stadium_elev = 500.0
            is_dome = False

        # Altitude fatigue penalty for away teams traveling >500 miles to venues >4000ft
        altitude_penalty = 0.0
        if stadium_elev > 4000.0 and travel_dist > 400.0:
            # Calibrated empirical residual (max 1.5 pts, avoiding extreme 2.5 pt over-inflation)
            altitude_penalty = min(1.5, 0.35 * ((stadium_elev - 3500.0) / 1000.0))

        # Rest & Bye-Week Modeling
        # keyed_rows holds only rows with a start before kickoff, so every row_start here is a datetime.
        away_dts = [d for g, h, a in keyed_rows if away_key in (h, a) and (d := row_start(g)) is not None]
        home_dts = [d for g, h, a in keyed_rows if home_key in (h, a) and (d := row_start(g)) is not None]
        away_last_dt = max(away_dts) if away_dts else None
        home_last_dt = max(home_dts) if home_dts else None

        away_rest = (
            (start_dt - away_last_dt).total_seconds() / 86400.0
            if (away_last_dt and (start_dt - away_last_dt).total_seconds() / 86400.0 <= 28.0)
            else 7.0
        )
        home_rest = (
            (start_dt - home_last_dt).total_seconds() / 86400.0
            if (home_last_dt and (start_dt - home_last_dt).total_seconds() / 86400.0 <= 28.0)
            else 7.0
        )

        away_rest = min(21.0, max(4.0, away_rest))
        home_rest = min(21.0, max(4.0, home_rest))
        rest_disp = home_rest - away_rest
        bye_adv = (
            1.5
            if (home_rest >= 12.0 and away_rest < 10.0)
            else (-1.5 if (away_rest >= 12.0 and home_rest < 10.0) else 0.0)
        )

        # Multi-Channel Home Advantage
        if is_neutral_site:
            hfa_pts = 0.0
            hfa_off = 0.0
            hfa_def = 0.0
        else:
            hfa_pts = self.home_advantage_points
            hfa_off = 0.65 * hfa_pts  # Offensive channel (~+1.8 pts)
            hfa_def = 0.35 * hfa_pts  # Defensive channel (~+1.0 pts)

        # Travel Fatigue Decay
        travel_fatigue = min(1.5, 0.0008 * travel_dist + 0.25 * tz_crossed)

        # Weather Mechanics (conditional on dome status)
        effective_temp = temperature_f if temperature_f is not None else 70.0
        effective_wind = wind_mph if wind_mph is not None else 5.0
        effective_precip = precipitation_in if precipitation_in is not None else 0.0

        weather_total_adj = 0.0
        if not is_dome:
            if effective_wind > 14.0:
                weather_total_adj -= 0.28 * (effective_wind - 14.0)
            if effective_precip > 0.05:
                weather_total_adj -= 1.8
            if effective_temp < 32.0:
                weather_total_adj -= 0.05 * (32.0 - effective_temp)

        # Pace & Expected Possessions
        base_possessions = (away_state.possessions_per_game + home_state.possessions_per_game) / 2.0
        # Pace adjustment: high wind or low temp slightly slows game
        pace_weather_factor = max(0.92, 1.0 + (weather_total_adj / 100.0))
        proj_possessions = max(9.5, min(16.0, base_possessions * pace_weather_factor))

        # Expected Scoring Efficiency (PPP)
        # Away offense against Home defense
        exp_away_ppp = max(
            0.5,
            (away_state.adj_offense_ppp + home_state.adj_defense_ppp) / 2.0
            - (hfa_def / proj_possessions)
            - (altitude_penalty / proj_possessions)
            - (travel_fatigue / proj_possessions)
            + (weather_total_adj / (2.0 * proj_possessions)),
        )

        # Home offense against Away defense
        exp_home_ppp = max(
            0.5,
            (home_state.adj_offense_ppp + away_state.adj_defense_ppp) / 2.0
            + (hfa_off / proj_possessions)
            + (bye_adv / proj_possessions)
            + (weather_total_adj / (2.0 * proj_possessions)),
        )

        # QB Starter Probability Adjustment (active when injury report indicates non-starter)
        away_qb_adj = (1.0 - qb_starter_prob_away) * -4.5 if qb_starter_prob_away < 0.99 else 0.0
        home_qb_adj = (1.0 - qb_starter_prob_home) * -4.5 if qb_starter_prob_home < 0.99 else 0.0

        # Elo Win Probability (aligned with structural HFA to prevent double-counting)
        elo_hfa = 0.0 if is_neutral_site else (self.home_advantage_points * 24.5)
        elo_diff = home_state.elo_rating - away_state.elo_rating + elo_hfa
        elo_home_prob = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))

        # Expected Margin & Total Projections
        # 1. Base margin from Elo (24.5 rating points per point of spread)
        elo_margin = elo_diff / 24.5

        # 2. Structural efficiency margin (PPP differential adjusted for situational factors and net EPA)
        net_epa_gap = (home_state.adj_offense_epa - home_state.adj_defense_epa) - (
            away_state.adj_offense_epa - away_state.adj_defense_epa
        )
        raw_eff_margin = (
            proj_possessions * (exp_home_ppp - exp_away_ppp)
            + (net_epa_gap * 15.0)
            + home_qb_adj
            - away_qb_adj
        )

        # 3. Dynamic shrinkage between Elo prior and in-season sample efficiency
        n_games_min = min(away_state.games_played, home_state.games_played)
        eff_weight = min(0.70, 0.07 * n_games_min)
        proj_margin = (
            (1.0 - eff_weight) * elo_margin
            + eff_weight * raw_eff_margin
            + (home_qb_adj - away_qb_adj) * (1.0 - eff_weight)
        )

        # Non-linear talent disparity shrinkage for extreme blowouts (>28.0 pt margins)
        # Relaxed threshold to preserve favorite margins against over-compression in mismatches
        if abs(proj_margin) > 28.0:
            excess = abs(proj_margin) - 28.0
            sign = 1.0 if proj_margin > 0 else -1.0
            proj_margin = sign * (28.0 + excess * 0.85)

        # 4. Total points expectation: blend structural bottom-up PPP total with macro baseline
        epa_total_adj = (home_state.adj_offense_epa + away_state.adj_offense_epa) * 12.0
        structural_total = proj_possessions * (exp_home_ppp + exp_away_ppp) + epa_total_adj
        sample_games = min(away_state.games_played, home_state.games_played)
        macro_weight = max(0.05, 0.60 - 0.06 * sample_games)
        if sample_games >= 5:
            team_scoring_avg = (
                (home_state.raw_offense_ppg + home_state.raw_defense_ppg)
                + (away_state.raw_offense_ppg + away_state.raw_defense_ppg)
            ) / 2.0
            conf_macro_base = (
                (0.4 * 49.5 + 0.6 * team_scoring_avg)
                if is_conf_matchup
                else (0.4 * 54.0 + 0.6 * team_scoring_avg)
            )
        else:
            conf_macro_base = 49.5 if is_conf_matchup else 54.0
        macro_baseline = conf_macro_base + weather_total_adj + (proj_possessions - 11.2) * 1.8
        proj_total = max(
            24.0,
            macro_weight * macro_baseline + (1.0 - macro_weight) * structural_total,
        )

        proj_home_pts = max(3.0, (proj_total + proj_margin) / 2.0)
        proj_away_pts = max(3.0, (proj_total - proj_margin) / 2.0)
        proj_margin = proj_home_pts - proj_away_pts
        proj_total = proj_home_pts + proj_away_pts

        # Uncertainty quantification
        sample_games = min(away_state.games_played, home_state.games_played)
        base_unc = 0.18 - min(0.12, 0.015 * sample_games)
        if is_fbs_fcs:
            base_unc += 0.08
        if qb_starter_prob_away < 0.9 or qb_starter_prob_home < 0.9:
            base_unc += 0.04
        uncertainty = max(CFB_UNCERTAINTY_FLOOR, min(CFB_UNCERTAINTY_CEILING, base_unc))

        eff_gap = (home_state.adj_offense_ppp - home_state.adj_defense_ppp) - (
            away_state.adj_offense_ppp - away_state.adj_defense_ppp
        )

        return CFBMatchupFeatures(
            event_id=event_id,
            game_start_utc=game_start_utc,
            away_team=away_team,
            home_team=home_team,
            is_neutral_site=is_neutral_site,
            is_conference_matchup=is_conf_matchup,
            elo_away=away_state.elo_rating,
            elo_home=home_state.elo_rating,
            elo_home_win_prob=elo_home_prob,
            away_offense_ppp=exp_away_ppp,
            away_defense_ppp=away_state.adj_defense_ppp,
            home_offense_ppp=exp_home_ppp,
            home_defense_ppp=home_state.adj_defense_ppp,
            away_epa_net=away_state.adj_offense_epa - away_state.adj_defense_epa,
            home_epa_net=home_state.adj_offense_epa - home_state.adj_defense_epa,
            efficiency_gap=eff_gap,
            projected_possessions=proj_possessions,
            away_pace_sec=away_state.pace_seconds_per_play,
            home_pace_sec=home_state.pace_seconds_per_play,
            travel_distance_miles=travel_dist,
            timezones_crossed=tz_crossed,
            stadium_elevation_ft=stadium_elev,
            altitude_fatigue_penalty=altitude_penalty,
            away_rest_days=round(away_rest, 1),
            home_rest_days=round(home_rest, 1),
            rest_disparity=round(rest_disp, 1),
            home_bye_advantage=bye_adv,
            home_field_advantage_points=hfa_pts,
            temperature_f=effective_temp,
            wind_mph=effective_wind,
            precipitation_in=effective_precip,
            is_dome=is_dome,
            weather_total_adjustment=weather_total_adj,
            projected_away_points=round(proj_away_pts, 1),
            projected_home_points=round(proj_home_pts, 1),
            projected_margin_home=round(proj_margin, 1),
            projected_total=round(proj_total, 1),
            away_preseason_prior_weight=PRESEASON_DECAY_WEIGHTS.get(min(week, 14), 0.10),
            home_preseason_prior_weight=PRESEASON_DECAY_WEIGHTS.get(min(week, 14), 0.10),
            away_qb_value_adjustment=away_qb_adj,
            home_qb_value_adjustment=home_qb_adj,
            uncertainty=uncertainty,
            sample_games=sample_games,
            is_fbs_vs_fcs=is_fbs_fcs,
        )
