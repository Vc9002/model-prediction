"""Dedicated NCAAB Point Spread and Coherent Moneyline Model v8.

Overhauls ``ncaab-spread-v7`` with a single-code-path, 100% locally-servable point-in-time
residual and uncertainty model calibrated on walk-forward seasons <= 2025:

1. **Multivariate Orthogonal Feature Stack (63 strict antisymmetric features)** layered as a
   regularized residual over ``ncaab-spread-v7``:
   - ``V7r``: Empirical-Bayes 3P% and FT% shooting-luck expected-points regression margins.
   - ``N1-N4``: Opponent-adjusted four-factor efficiency, 3PA rate, FT points share, and
     opponent player-box defensive tendencies (steals, blocks, personal fouls).
   - ``N5``: Tempo mismatch (slow-pace share & pace gap interacted with margin sign).
   - ``V8/N11``: Rest-day buckets, games in last 7 days, arena haversine travel distance,
     timezone shifts, and elevation difference.
   - ``V9/N8/N12``: Prior-season returning minutes & Hollinger Game Score continuity,
     transfers-in production, and early-season decayed prior carryover computed directly from
     local ``player_boxes`` + ``ncaab_v7_prior_seasons`` / prior history.
   - ``N7/N6``: Point-in-time top-7 rotation availability, long absences (3+ games),
     top-1 scorer absence, and usage-weighted impact directly from ``player_boxes``.
   - ``V1/V2/V3/V5``: Short-window recency momentum, blowout distortion (raw vs winsor-15),
     venue-gated team HCA deviation, and conference-game interaction.
2. **Exact Neutral-Site Antisymmetry**: Every feature is paired or venue-gated with zero mean
   centering so swapping ``(home, away)`` on a neutral court negates the predicted margin.
3. **Calibrated Student-t Uncertainty**: Scaled margin uncertainty (fit strictly on OOF residuals)
   with heavy tails (``student_t_df = 18.0``) and coherent integer/half-point spread cover and
   tie-free moneyline probabilities.
4. **Hash-Verified Research Artifact**: ``config/models/research/ncaab-spread-v8.json``
   verified via ``artifact_hash`` on load; graceful ``v6`` fallback on non-D1/unmapped games.
"""

from __future__ import annotations

import bisect
import json
import logging
import math
import pickle
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from scipy.linalg import solve as _spd_solve

from ..domain import parse_utc
from ..features.base import GameRecord
from ..features.ncaab_player_availability import box_quality, ncaab_season_year
from ..features.ncaab_possessions import FREE_THROW_POSSESSION_WEIGHT
from ..features.ncaab_scoreboard_stats import GameStats, NCAABScoreboardStats
from .base import GamePrediction, GamePredictionBase
from .basketball import UpcomingGame
from .ncaab_spread_v6 import ARTIFACT_PATH as V6_ARTIFACT_PATH
from .ncaab_spread_v6 import (
    NCAABSpreadModelV6,
    _is_integer_line,
    _student_t_cdf,
    load_verified_artifact,
)
from .ncaab_v7_serving import Archive, NCAABV7Serving, V7Margin, load_archive

NCAAB_SPREAD_V8_VERSION = "ncaab-spread-v8"
_LOGGER = logging.getLogger(__name__)
_EASTERN = ZoneInfo("America/New_York")
_REPO = Path(__file__).resolve().parents[3]

V8_ARTIFACT_PATH = _REPO / "config" / "models" / "ncaab-spread-v8.json"
DEFAULT_BOXSCORES_ROOT = _REPO / "data" / "features" / "ncaab" / "boxscores"
DEFAULT_PLAYER_BOXES_ROOT = _REPO / "data" / "features" / "ncaab" / "player_boxes"
DEFAULT_ARENAS_PATH = (
    _REPO / "data" / "research" / "ncaab_external" / "cbbdata" / "data__teams" / "all_44136fa355b3.parquet"
)

# Historical ESPN display name rebrands -> arena parquet espn_display
ARENA_TEAM_ALIASES: dict[str, str] = {
    "App State Mountaineers": "Appalachian State Mountaineers",
    "East Texas A&M Lions": "Texas A&M-Commerce Lions",
    "IU Indianapolis Jaguars": "IUPUI Jaguars",
    "LSU New Orleans Privateers": "New Orleans Privateers",
    "Maryland Eastern Shore Hawks": "Maryland-Eastern Shore Hawks",
    "Saint Francis Red Wolves": "St. Francis (PA) Red Flash",
    "Saint Francis Red Flash": "St. Francis (PA) Red Flash",
    "St. Thomas Tommies": "St. Thomas-Minnesota Tommies",
}

EARTH_RADIUS_KM = 6371.0088
D1_MIN_GAMES = 8
POSS_MIN, POSS_MAX = 45.0, 110.0
LAM_BASE = 3.0
HL_V2 = 8.0
WINSOR_CAP = 15.0
MU_LAMBDA = 1e-6
HCA_LAMBDA = 20.0
H0_DEFAULT = 3.5
PTS_MU_DEFAULT = 70.0
V5_K20 = 20.0
V7_M3 = (100.0, 250.0, 500.0)
V7_MFT = (100.0, 300.0)
V9_G0 = 10.0
REST_CUTS = (2.0, 3.0, 4.0, 7.0)
TRAVEL_CUTS = (300.0, 1000.0, 2000.0)
TOP_ROTATION = 7
MIN_ROTATION_GAMES = 3
MIN_PRIOR_TEAM_GAMES = 10
LONG_ABSENCE_GAMES = 3
DEFAULT_LEAGUE_3P = 0.34
DEFAULT_LEAGUE_FT = 0.71
DEFAULT_BOX_MU = np.array([100.0, 0.50, 0.18, 0.28, 0.30, 0.36, 0.20], dtype=float)
DEFAULT_TEMPO_MU = 68.0
DEFAULT_PLAYER_MU = np.array([6.5, 3.5, 17.0], dtype=float)

# Canonical ordered 63 strictly antisymmetric / venue-gated features.
V8_FEATURE_NAMES: tuple[str, ...] = (
    # V7r shooting luck regression (5)
    "v7r_3p_m100_margin",
    "v7r_3p_m250_margin",
    "v7r_3p_m500_margin",
    "v7r_ft_m100_margin",
    "v7r_ft_m300_margin",
    # N1-N4 opponent-adjusted four factors, style & player defensive tendencies (15)
    "n1_efg_o_diff",
    "n2_efg_d_diff",
    "n1_tov_o_diff",
    "n2_tov_d_diff",
    "n1_orb_o_diff",
    "n2_orb_d_diff",
    "n1_ftr_o_diff",
    "n2_ftr_d_diff",
    "n3_par3_o_diff",
    "n3_par3_d_diff",
    "n3_ftpts_o_diff",
    "n3_ftpts_d_diff",
    "n4_stl_diff",
    "n4_blk_diff",
    "n4_pf_diff",
    # N5 pace mismatch interacted with v7 sign (2)
    "n5_slow_x_v7",
    "n5_absdiff_x_v7",
    # V8 / N11 schedule, rest buckets, travel, timezone, elevation (14)
    "v8_rest_b0_diff",
    "v8_rest_b1_diff",
    "v8_rest_b2_diff",
    "v8_rest_b3_diff",
    "v8_rest_b4_diff",
    "v8_travel_b0_diff",
    "v8_travel_b1_diff",
    "v8_travel_b2_diff",
    "v8_travel_b3_diff",
    "rest_days_diff",
    "n11_games_last7_diff",
    "n11_travel_km_diff",
    "n11_tz_change_diff",
    "n11_elev_diff_diff",
    # V9 / N8 / N12 returning continuity & early-season prior carryover (11)
    "n8_continuity_same_team_diff",
    "n8_ret_min_share_same_diff",
    "n8_ret_min_share_transfer_in_diff",
    "n8_ret_gmsc_share_same_diff",
    "n8_ret_gmsc_share_transfer_in_diff",
    "n12_prior_ret_diff",
    "v9_margin_vs_v7",
    "early_x_v9_vs_v7",
    "early_x_n12_diff",
    "early_x_ret_gmsc_diff",
    "early_x_n8_same_diff",
    # N7 / N6 P1 rotation availability & star usage impact (6)
    "n7_avail_top7_prev1_diff",
    "n7_top7_minutes_share_out_3plus_diff",
    "n7_roster_minutes_share_out_prev1_diff",
    "n7_top7_n_out_prev1_diff",
    "n7_top1_out_prev1_diff",
    "avail_x_usage_diff",
    # V1 / V2 / V3 / v7 & venue-gated HCA context (10)
    "v1_l3_vs_v7",
    "v2_h8_vs_v1_l3",
    "blowout_bias",
    "n10_neutral_x_v1",
    "served_mu_margin",
    "non_neutral",
    "non_neut_x_v5k20",
    "non_neut_x_conf",
    "non_neut_x_early",
    "non_neut_x_slow",
)


# --------------------------------------------------------------------------- data structs & pure math


@dataclass(frozen=True)
class BoxComponents:
    home_orb: float
    home_tov: float
    away_orb: float
    away_tov: float
    home_fga: float
    home_fta: float
    home_pts: float
    away_fga: float
    away_fta: float
    away_pts: float


@dataclass(frozen=True)
class PlayerBoxTeamSide:
    event_id: str
    team_name: str
    season_year: int
    game_date: str
    played: dict[str, float]  # athlete_id -> minutes (> 0)
    gmsc: dict[str, float]  # athlete_id -> Hollinger GmSc
    usage: dict[str, float]  # athlete_id -> FGA + 0.44*FTA + TOV
    stl: float | None
    blk: float | None
    pf: float | None
    orb: float | None
    tov: float | None
    fgm: float | None
    fga: float | None
    tpm: float | None
    tpa: float | None
    ftm: float | None
    fta: float | None
    reb: float | None
    pts: float | None


@dataclass
class PriorPlayerSeason:
    season: int
    athlete_team_minutes: dict[str, dict[str, float]] = field(default_factory=dict)
    athlete_team_gmsc: dict[str, dict[str, float]] = field(default_factory=dict)
    team_minutes: dict[str, float] = field(default_factory=dict)
    team_gmsc: dict[str, float] = field(default_factory=dict)
    team_games: dict[str, int] = field(default_factory=dict)


def _et_day_str(start: datetime | str) -> str:
    dt = parse_utc(start) if isinstance(start, str) else start
    return dt.astimezone(_EASTERN).date().isoformat()


def _days_between(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def _bucket_index(value: float, cuts: Sequence[float]) -> int:
    return int(bisect.bisect_right(list(cuts), value))


def _game_score(p: Mapping[str, Any]) -> float:
    def v(name: str) -> float:
        val = p.get(name)
        return float(val) if val is not None else 0.0

    return (
        v("points")
        + 0.4 * v("fgm")
        - 0.7 * v("fga")
        - 0.4 * (v("fta") - v("ftm"))
        + 0.7 * v("oreb")
        + 0.3 * v("dreb")
        + v("stl")
        + 0.7 * v("ast")
        + 0.7 * v("blk")
        - 0.4 * v("pf")
        - v("tov")
    )


def _sparse_normal_equations(
    cols: np.ndarray, vals: np.ndarray, w: np.ndarray, Y: np.ndarray, m: int
) -> tuple[np.ndarray, np.ndarray]:
    p = cols.shape[1]
    k = Y.shape[1]
    G = np.zeros((m * m,), dtype=float)
    B = np.zeros((m, k), dtype=float)
    for j in range(p):
        cj = cols[:, j]
        wv = w * vals[:, j]
        for yi in range(k):
            B[:, yi] += np.bincount(cj, weights=wv * Y[:, yi], minlength=m)
        base = cj * m
        for q in range(p):
            # Only the cells a row touches can be non-zero. A dense bincount over m*m cells (500,000+ for a
            # 365-team season) plus a dense add of it cost 19 ms a call, ~1,100 calls per NCAAB slate. The
            # per-cell sums here add the same weights in the same row order as that bincount, and the cells
            # it left at +0.0 would only have had 0.0 added, so G is bit-for-bit the same.
            cells, slot = np.unique(base + cols[:, q], return_inverse=True)
            G[cells] += np.bincount(slot, weights=wv * vals[:, q], minlength=len(cells))
    return G.reshape(m, m), B


def _side_normal_equations(
    off_idx: np.ndarray, def_idx: np.ndarray, venue_sign: np.ndarray, w: np.ndarray, Y: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    k = len(off_idx)
    cols = np.stack([off_idx, n + def_idx, np.full(k, 2 * n), np.full(k, 2 * n + 1)], 1).astype(int)
    vals = np.stack([np.ones(k), -np.ones(k), venue_sign, np.ones(k)], 1)
    return _sparse_normal_equations(cols, vals, w, Y, 2 * n + 2)


def _solve_side_ridge(
    G: np.ndarray, B: np.ndarray, n: int, lam: float, h0: np.ndarray, mu0: np.ndarray
) -> np.ndarray:
    reg = np.concatenate([np.full(2 * n, lam), [HCA_LAMBDA, MU_LAMBDA]])
    target = np.zeros((2 * n + 2, B.shape[1]), dtype=float)
    target[2 * n] = h0
    target[2 * n + 1] = mu0
    A = G.copy()
    A[np.diag_indices_from(A)] += reg
    return _spd_solve(A, B + reg[:, None] * target, assume_a="pos", overwrite_a=True)


def _solve_margin_ridge(
    hi: np.ndarray, ai: np.ndarray, ven: np.ndarray, Ym: np.ndarray, n: int, lam: float, h0: float
) -> np.ndarray:
    k = len(hi)
    cols = np.stack([hi, ai, np.full(k, n)], 1).astype(int)
    vals = np.stack([np.ones(k), -np.ones(k), ven], 1)
    G, B = _sparse_normal_equations(cols, vals, np.ones(k), Ym, n + 1)
    reg = np.concatenate([np.full(n, lam), [HCA_LAMBDA]])
    target = np.zeros(n + 1, dtype=float)
    target[n] = h0
    G[np.diag_indices_from(G)] += reg
    return _spd_solve(G, B + (reg * target)[:, None], assume_a="pos", overwrite_a=True)


def _solve_tempo_ridge(
    hi: np.ndarray, ai: np.ndarray, poss: np.ndarray, n: int, lam: float, mu0: float
) -> np.ndarray:
    k = len(hi)
    cols = np.stack([hi, ai, np.full(k, n)], 1).astype(int)
    vals = np.ones((k, 3), dtype=float)
    G, B = _sparse_normal_equations(cols, vals, np.ones(k), poss[:, None], n + 1)
    reg = np.concatenate([np.full(n, lam), [MU_LAMBDA]])
    target = np.zeros(n + 1, dtype=float)
    target[n] = mu0
    G[np.diag_indices_from(G)] += reg
    return _spd_solve(G, B[:, 0] + reg * target, assume_a="pos", overwrite_a=True)


# --------------------------------------------------------------------------- local data stores


class LocalFeedCache:
    """Lazy cache for local boxscores, player_boxes, scoreboard stats, and arena coordinates.

    Folder scans stay strictly bounded below ``max_day`` when ``max_day`` is provided, so sealed
    future dates are never even opened during historical walk-forward replay.
    """

    def __init__(
        self,
        archive: Archive,
        stats_root: Path | str | None = None,
        boxscores_roots: Sequence[Path | str] | None = None,
        player_boxes_roots: Sequence[Path | str] | None = None,
        arenas_path: Path | str | None = None,
    ) -> None:
        self.archive = archive
        self._sb_stats = NCAABScoreboardStats(stats_root)
        self._stats_loaded = False
        self._stats_by_event: dict[str, GameStats] = dict(archive.stats)

        self._box_roots = (
            [Path(p) for p in boxscores_roots] if boxscores_roots is not None else [DEFAULT_BOXSCORES_ROOT]
        )
        self._pb_roots = (
            [Path(p) for p in player_boxes_roots]
            if player_boxes_roots is not None
            else [DEFAULT_PLAYER_BOXES_ROOT]
        )
        self._arenas_path = Path(arenas_path) if arenas_path is not None else DEFAULT_ARENAS_PATH

        self._loaded_box_dirs: set[tuple[Path, str]] = set()
        self._boxes: dict[str, BoxComponents] = {}

        self._loaded_pb_dirs: set[tuple[Path, str]] = set()
        self._player_boxes: dict[str, tuple[PlayerBoxTeamSide, PlayerBoxTeamSide]] = {}
        self._pb_by_season_team: dict[int, dict[str, list[PlayerBoxTeamSide]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self._prior_player_cache: dict[int, PriorPlayerSeason] = {}
        self._arenas: dict[str, tuple[float, float, float | None]] | None = None
        self._cache_locked = False

    def get_stats(self, event_id: str) -> GameStats | None:
        if not self._stats_loaded:
            try:
                live = self._sb_stats._load()
            except OSError:
                live = {}
            self._stats_by_event.update(live)
            self._stats_loaded = True
        return self._stats_by_event.get(event_id)

    @staticmethod
    def _read_json_file(path: Path) -> dict[str, Any] | None:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def ensure_day_boxes(self, min_day: str, max_day: str) -> None:
        """Load boxscore & player-box folders strictly in ``[min_day, max_day)``."""
        if self._cache_locked:
            return
        box_paths: list[Path] = []
        for root in self._box_roots:
            if not root.exists():
                continue
            for folder in sorted(root.iterdir()):
                if not folder.is_dir() or folder.name < min_day or folder.name >= max_day:
                    continue
                key = (root, folder.name)
                if key in self._loaded_box_dirs:
                    continue
                self._loaded_box_dirs.add(key)
                box_paths.extend(folder.glob("*.json"))

        pb_paths: list[Path] = []
        for root in self._pb_roots:
            if not root.exists():
                continue
            for folder in sorted(root.iterdir()):
                if not folder.is_dir() or folder.name < min_day or folder.name >= max_day:
                    continue
                key = (root, folder.name)
                if key in self._loaded_pb_dirs:
                    continue
                self._loaded_pb_dirs.add(key)
                pb_paths.extend(folder.glob("*.json"))

        if box_paths:
            with ThreadPoolExecutor(max_workers=12) as pool:
                for payload in pool.map(self._read_json_file, box_paths):
                    if payload is not None:
                        self._ingest_box_dict(payload)

        if pb_paths:
            with ThreadPoolExecutor(max_workers=12) as pool:
                for payload in pool.map(self._read_json_file, pb_paths):
                    if payload is not None:
                        self._ingest_player_box_dict(payload)

    def save_cache(self, path: Path) -> None:
        """Persist parsed box/player feeds for repeatable offline backtest runs."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({"boxes": self._boxes, "player_boxes": self._player_boxes}))

    def load_cache(self, path: Path) -> bool:
        """Load pre-parsed box/player feeds from an offline backtest cache."""
        if not path.exists():
            return False
        payload = pickle.loads(path.read_bytes())
        self._boxes.update(payload["boxes"])
        for eid, pair in payload["player_boxes"].items():
            if eid in self._player_boxes:
                continue
            self._player_boxes[eid] = pair
            for side_obj in pair:
                self._pb_by_season_team[side_obj.season_year][side_obj.team_name].append(side_obj)
        self._cache_locked = True
        return True

    def _ingest_box_dict(self, d: Mapping[str, Any]) -> None:
        try:
            eid = str(d["event_id"])
            if eid in self._boxes:
                return
            h, a = d["home"], d["away"]
            self._boxes[eid] = BoxComponents(
                home_orb=float(h["offensive_rebounds"]),
                home_tov=float(h["turnovers"]),
                away_orb=float(a["offensive_rebounds"]),
                away_tov=float(a["turnovers"]),
                home_fga=float(h["field_goal_attempts"]),
                home_fta=float(h["free_throw_attempts"]),
                home_pts=float(h["points"]),
                away_fga=float(a["field_goal_attempts"]),
                away_fta=float(a["free_throw_attempts"]),
                away_pts=float(a["points"]),
            )
        except (ValueError, KeyError, TypeError):
            return

    def _ingest_player_box_dict(self, d: Mapping[str, Any]) -> None:
        try:
            eid = str(d["event_id"])
            if eid in self._player_boxes:
                return
            sy = int(d["season_year"])
            gdate = str(d["game_date"])
            sides: list[PlayerBoxTeamSide] = []
            for sk, ok in (("home", "away"), ("away", "home")):
                td, od = d[sk], d[ok]
                tname = str(td["team_name"])
                qual = box_quality(td, od)
                played: dict[str, float] = {}
                gmsc: dict[str, float] = {}
                usage: dict[str, float] = {}
                if qual is None:
                    for p in td.get("players") or []:
                        aid = p.get("athlete_id")
                        if aid is None:
                            continue
                        mn = float(p.get("minutes") or 0.0)
                        if mn > 0.0:
                            asid = str(aid)
                            played[asid] = mn
                            gmsc[asid] = _game_score(p)
                            fga_p = float(p.get("fga") or 0.0)
                            fta_p = float(p.get("fta") or 0.0)
                            tov_p = float(p.get("tov") or 0.0)
                            usage[asid] = fga_p + FREE_THROW_POSSESSION_WEIGHT * fta_p + tov_p
                tot = td.get("totals") or {}

                def _f(k: str, _t: Mapping[str, Any] = tot) -> float | None:
                    val = _t.get(k)
                    return None if val is None else float(val)

                side_obj = PlayerBoxTeamSide(
                    event_id=eid,
                    team_name=tname,
                    season_year=sy,
                    game_date=gdate,
                    played=played,
                    gmsc=gmsc,
                    usage=usage,
                    stl=_f("stl"),
                    blk=_f("blk"),
                    pf=_f("pf"),
                    orb=_f("oreb"),
                    tov=_f("tov"),
                    fgm=_f("fgm"),
                    fga=_f("fga"),
                    tpm=_f("fg3m"),
                    tpa=_f("fg3a"),
                    ftm=_f("ftm"),
                    fta=_f("fta"),
                    reb=_f("reb"),
                    pts=_f("points"),
                )
                sides.append(side_obj)
            self._player_boxes[eid] = (sides[0], sides[1])
            for side_obj in sides:
                self._pb_by_season_team[sy][side_obj.team_name].append(side_obj)
        except (ValueError, KeyError, TypeError):
            return

    def get_box(self, event_id: str) -> BoxComponents | None:
        return self._boxes.get(event_id)

    def get_player_box(self, event_id: str) -> tuple[PlayerBoxTeamSide, PlayerBoxTeamSide] | None:
        return self._player_boxes.get(event_id)

    def prior_player_season(self, prior_season: int) -> PriorPlayerSeason | None:
        if prior_season in self._prior_player_cache:
            return self._prior_player_cache[prior_season]
        self.ensure_day_boxes(f"{prior_season - 1}-07-01", f"{prior_season}-07-01")
        teams = self._pb_by_season_team.get(prior_season)
        if not teams:
            return None
        prior = PriorPlayerSeason(season=prior_season)
        for team_name, entries in teams.items():
            # Deduplicate by event_id
            seen_eids: set[str] = set()
            for g in entries:
                if g.event_id in seen_eids or not g.played:
                    continue
                seen_eids.add(g.event_id)
                prior.team_games[team_name] = prior.team_games.get(team_name, 0) + 1
                for aid, mn in g.played.items():
                    prior.athlete_team_minutes.setdefault(aid, {})[team_name] = (
                        prior.athlete_team_minutes.get(aid, {}).get(team_name, 0.0) + mn
                    )
                    gm = g.gmsc.get(aid, 0.0)
                    prior.athlete_team_gmsc.setdefault(aid, {})[team_name] = (
                        prior.athlete_team_gmsc.get(aid, {}).get(team_name, 0.0) + gm
                    )
                    prior.team_minutes[team_name] = prior.team_minutes.get(team_name, 0.0) + mn
                    prior.team_gmsc[team_name] = prior.team_gmsc.get(team_name, 0.0) + gm
        self._prior_player_cache[prior_season] = prior
        return prior

    def arenas(self) -> dict[str, tuple[float, float, float | None]]:
        if self._arenas is not None:
            return self._arenas
        out: dict[str, tuple[float, float, float | None]] = {}
        if self._arenas_path.exists():
            try:
                # Function-local: pandas is the heaviest import and only this lookup needs it, so `cli` start-up skips it.
                import pandas as pd

                adf = pd.read_parquet(self._arenas_path)
                by_disp: dict[str, tuple[float, float, float | None]] = {}
                for r in adf.itertuples():
                    disp = getattr(r, "espn_display", None)
                    lat, lon = getattr(r, "arena_lat", None), getattr(r, "arena_lon", None)
                    if not disp or pd.isna(lat) or pd.isna(lon):
                        continue
                    elev_raw = getattr(r, "arena_elevation", None)
                    elev = None if elev_raw is None or pd.isna(elev_raw) else float(elev_raw)
                    loc = (float(lat), float(lon), elev)
                    by_disp[str(disp)] = loc
                    out[str(disp)] = loc
                for alias, canonical in ARENA_TEAM_ALIASES.items():
                    if canonical in by_disp:
                        out[alias] = by_disp[canonical]
            except (OSError, ValueError):
                out = {}
        self._arenas = out
        return out


# --------------------------------------------------------------------------- season engine & PIT features


def _is_neutral(g: GameRecord, st: GameStats | None) -> bool:
    return bool(st.neutral_site) if st is not None else bool(getattr(g, "neutral_site", False))


def _compute_prior_finals(
    prior_games: Sequence[GameRecord], feeds: LocalFeedCache, prev_finals: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Compute end-of-season margin ridge + shooting priors from a completed prior season."""
    if not prior_games:
        return prev_finals
    counts: Counter[str] = Counter()
    for g in prior_games:
        counts[g.home_team] += 1
        counts[g.away_team] += 1
    d1 = sorted(t for t, c in counts.items() if c >= D1_MIN_GAMES)
    idx = {t: i for i, t in enumerate(d1)}
    n = len(d1)
    d1_games = [g for g in prior_games if g.home_team in idx and g.away_team in idx]
    if not d1_games or n == 0:
        return prev_finals

    hi = np.array([idx[g.home_team] for g in d1_games], dtype=int)
    ai = np.array([idx[g.away_team] for g in d1_games], dtype=int)
    ven = np.array(
        [0.0 if _is_neutral(g, feeds.get_stats(g.event_id)) else 1.0 for g in d1_games],
        dtype=float,
    )
    marg = np.array([float(g.home_score - g.away_score) for g in d1_games], dtype=float)
    h0 = prev_finals["h_margin"] if prev_finals else H0_DEFAULT
    beta_r = _solve_margin_ridge(hi, ai, ven, marg[:, None], n, LAM_BASE, h0)[:, 0]

    # Box & tempo priors (if boxes available) + shooting baseline
    y_h_list, y_a_list, p_h_list, p_a_list = [], [], [], []
    bhi, bai, bven, bposs = [], [], [], []
    phi, pai, pven = [], [], []
    tpm = tpa = ftm = fta = 0.0
    for g in d1_games:
        st = feeds.get_stats(g.event_id)
        pb = feeds.get_player_box(g.event_id)
        bx = feeds.get_box(g.event_id)
        v_g = 0.0 if _is_neutral(g, st) else 1.0
        # Shooting extraction
        vals = _extract_side_shooting(g, st, pb)
        if vals is not None:
            hs, aws = vals
            tpm += hs["tpm"] + aws["tpm"]
            tpa += hs["tpa"] + aws["tpa"]
            ftm += hs["ftm"] + aws["ftm"]
            fta += hs["fta"] + aws["fta"]
            # Full box vectors (eff, efg, tov, orb, ftr, par3, ftpts)
            vec = _extract_box_vectors(g, hs, aws, bx, pb)
            if vec is not None:
                poss_val, yh_v, ya_v = vec
                bhi.append(idx[g.home_team])
                bai.append(idx[g.away_team])
                bven.append(v_g)
                bposs.append(poss_val)
                y_h_list.append(yh_v)
                y_a_list.append(ya_v)
                if pb is not None and pb[0].stl is not None and pb[1].stl is not None:
                    # pb sides match by team name
                    hp, ap = (pb[0], pb[1]) if pb[0].team_name == g.home_team else (pb[1], pb[0])
                    if None not in (hp.stl, hp.blk, hp.pf, ap.stl, ap.blk, ap.pf):
                        phi.append(idx[g.home_team])
                        pai.append(idx[g.away_team])
                        pven.append(v_g)
                        p_h_list.append(
                            [
                                100.0 * float(hp.stl) / poss_val,
                                100.0 * float(hp.blk) / poss_val,
                                100.0 * float(hp.pf) / poss_val,
                            ]
                        )
                        p_a_list.append(
                            [
                                100.0 * float(ap.stl) / poss_val,
                                100.0 * float(ap.blk) / poss_val,
                                100.0 * float(ap.pf) / poss_val,
                            ]
                        )

    # Home residual history for V5
    home_resid: dict[str, list[float]] = defaultdict(list)
    for j, g in enumerate(d1_games):
        if ven[j] > 0.0:
            home_resid[g.home_team].append(float(marg[j] - (beta_r[hi[j]] - beta_r[ai[j]])))

    fin: dict[str, Any] = {
        "R": {t: float(beta_r[i]) for t, i in idx.items()},
        "h_margin": float(beta_r[n]),
        "home_resid": dict(home_resid),
        "league_3p": float(tpm / tpa)
        if tpa > 0
        else (prev_finals["league_3p"] if prev_finals else DEFAULT_LEAGUE_3P),
        "league_ft": float(ftm / fta)
        if fta > 0
        else (prev_finals["league_ft"] if prev_finals else DEFAULT_LEAGUE_FT),
        "box_h": prev_finals["box_h"].copy() if prev_finals else np.zeros(7, dtype=float),
        "box_mu": prev_finals["box_mu"].copy() if prev_finals else DEFAULT_BOX_MU.copy(),
        "tempo_mu": prev_finals["tempo_mu"] if prev_finals else DEFAULT_TEMPO_MU,
        "player_h": prev_finals["player_h"].copy() if prev_finals else np.zeros(3, dtype=float),
        "player_mu": prev_finals["player_mu"].copy() if prev_finals else DEFAULT_PLAYER_MU.copy(),
    }

    if y_h_list:
        bhi_a = np.asarray(bhi, dtype=int)
        bai_a = np.asarray(bai, dtype=int)
        bven_a = np.asarray(bven, dtype=float)
        off = np.concatenate([bhi_a, bai_a])
        dfn = np.concatenate([bai_a, bhi_a])
        vs = np.concatenate([0.5 * bven_a, -0.5 * bven_a])
        Y = np.vstack([np.asarray(y_h_list), np.asarray(y_a_list)])
        G, B = _side_normal_equations(off, dfn, vs, np.ones(len(off)), Y, n)
        b_sol = _solve_side_ridge(G, B, n, LAM_BASE, fin["box_h"], fin["box_mu"])
        fin["box_h"] = b_sol[2 * n].copy()
        fin["box_mu"] = b_sol[2 * n + 1].copy()
        t_sol = _solve_tempo_ridge(bhi_a, bai_a, np.asarray(bposs, dtype=float), n, LAM_BASE, fin["tempo_mu"])
        fin["tempo_mu"] = float(t_sol[n])

    if p_h_list:
        phi_a = np.asarray(phi, dtype=int)
        pai_a = np.asarray(pai, dtype=int)
        pven_a = np.asarray(pven, dtype=float)
        off = np.concatenate([phi_a, pai_a])
        dfn = np.concatenate([pai_a, phi_a])
        vs = np.concatenate([0.5 * pven_a, -0.5 * pven_a])
        Yp = np.vstack([np.asarray(p_h_list), np.asarray(p_a_list)])
        Gp, Bp = _side_normal_equations(off, dfn, vs, np.ones(len(off)), Yp, n)
        p_sol = _solve_side_ridge(Gp, Bp, n, LAM_BASE, fin["player_h"], fin["player_mu"])
        fin["player_h"] = p_sol[2 * n].copy()
        fin["player_mu"] = p_sol[2 * n + 1].copy()

    return fin


def _extract_side_shooting(
    g: GameRecord, st: GameStats | None, pb: tuple[PlayerBoxTeamSide, PlayerBoxTeamSide] | None
) -> tuple[dict[str, float], dict[str, float]] | None:
    if st is not None:
        return (
            {
                "fgm": float(st.home.fgm),
                "fga": float(st.home.fga),
                "tpm": float(st.home.tpm),
                "tpa": float(st.home.tpa),
                "ftm": float(st.home.ftm),
                "fta": float(st.home.fta),
                "reb": float(st.home.reb),
                "pts": float(g.home_score),
            },
            {
                "fgm": float(st.away.fgm),
                "fga": float(st.away.fga),
                "tpm": float(st.away.tpm),
                "tpa": float(st.away.tpa),
                "ftm": float(st.away.ftm),
                "fta": float(st.away.fta),
                "reb": float(st.away.reb),
                "pts": float(g.away_score),
            },
        )
    if pb is not None:
        hp, ap = (pb[0], pb[1]) if pb[0].team_name == g.home_team else (pb[1], pb[0])
        req = (
            hp.fgm,
            hp.fga,
            hp.tpm,
            hp.tpa,
            hp.ftm,
            hp.fta,
            hp.reb,
            ap.fgm,
            ap.fga,
            ap.tpm,
            ap.tpa,
            ap.ftm,
            ap.fta,
            ap.reb,
        )
        if any(v is None for v in req):
            return None
        return (
            {
                "fgm": float(hp.fgm),
                "fga": float(hp.fga),
                "tpm": float(hp.tpm),
                "tpa": float(hp.tpa),
                "ftm": float(hp.ftm),
                "fta": float(hp.fta),
                "reb": float(hp.reb),
                "pts": float(g.home_score),
            },
            {
                "fgm": float(ap.fgm),
                "fga": float(ap.fga),
                "tpm": float(ap.tpm),
                "tpa": float(ap.tpa),
                "ftm": float(ap.ftm),
                "fta": float(ap.fta),
                "reb": float(ap.reb),
                "pts": float(g.away_score),
            },
        )
    return None


def _extract_box_vectors(
    g: GameRecord,
    hs: dict[str, float],
    aws: dict[str, float],
    bx: BoxComponents | None,
    pb: tuple[PlayerBoxTeamSide, PlayerBoxTeamSide] | None,
) -> tuple[float, list[float], list[float]] | None:
    if bx is not None:
        h_orb, h_tov = bx.home_orb, bx.home_tov
        a_orb, a_tov = bx.away_orb, bx.away_tov
    elif pb is not None:
        hp, ap = (pb[0], pb[1]) if pb[0].team_name == g.home_team else (pb[1], pb[0])
        if None in (hp.orb, hp.tov, ap.orb, ap.tov):
            return None
        h_orb, h_tov = float(hp.orb), float(hp.tov)
        a_orb, a_tov = float(ap.orb), float(ap.tov)
    else:
        return None
    if min(hs["fga"], aws["fga"]) <= 0:
        return None
    p_h = hs["fga"] - h_orb + h_tov + FREE_THROW_POSSESSION_WEIGHT * hs["fta"]
    p_a = aws["fga"] - a_orb + a_tov + FREE_THROW_POSSESSION_WEIGHT * aws["fta"]
    poss = 0.5 * (p_h + p_a)
    if not (POSS_MIN <= poss <= POSS_MAX):
        return None
    h_vec = {**hs, "orb": h_orb, "tov": h_tov}
    a_vec = {**aws, "orb": a_orb, "tov": a_tov}

    def vec(o: dict[str, float], d: dict[str, float]) -> list[float]:
        drb_opp = max(d["reb"] - d["orb"], 0.0)
        return [
            100.0 * o["pts"] / poss,
            (o["fgm"] + 0.5 * o["tpm"]) / o["fga"],
            o["tov"] / poss,
            o["orb"] / max(o["orb"] + drb_opp, 1.0),
            o["fta"] / o["fga"],
            o["tpa"] / o["fga"],
            o["ftm"] / max(o["pts"], 1.0),
        ]

    return poss, vec(h_vec, a_vec), vec(a_vec, h_vec)


class SeasonV8State:
    """Chronological D1 game arrays + incremental PIT feature builder for one season."""

    def __init__(
        self,
        season: int,
        season_games: Sequence[GameRecord],
        known_d1: set[str],
        feeds: LocalFeedCache,
        fin1: dict[str, Any] | None,
        fin2: dict[str, Any] | None,
        prior_pb: PriorPlayerSeason | None,
        conferences: Mapping[str, str],
    ) -> None:
        self.season = season
        self.feeds = feeds
        self.fin1 = fin1
        self.fin2 = fin2
        self.prior_pb = prior_pb
        self.conferences = conferences
        self.h0 = float(fin1["h_margin"]) if fin1 else H0_DEFAULT
        self.league_3p = float(fin1["league_3p"]) if fin1 else DEFAULT_LEAGUE_3P
        self.league_ft = float(fin1["league_ft"]) if fin1 else DEFAULT_LEAGUE_FT
        self.box_h = fin1["box_h"] if fin1 else np.zeros(7, dtype=float)
        self.box_mu = fin1["box_mu"] if fin1 else DEFAULT_BOX_MU.copy()
        self.tempo_mu = float(fin1["tempo_mu"]) if fin1 else DEFAULT_TEMPO_MU
        self.player_h = fin1["player_h"] if fin1 else np.zeros(3, dtype=float)
        self.player_mu = fin1["player_mu"] if fin1 else DEFAULT_PLAYER_MU.copy()

        # Prior conference mean R for V9 shrinkage
        self.conf_r_prior: dict[str, float] = {}
        if fin1:
            by_c: dict[str, list[float]] = defaultdict(list)
            for t, c in conferences.items():
                if t in fin1["R"]:
                    by_c[c].append(fin1["R"][t])
            self.conf_r_prior = {c: float(np.mean(vs)) for c, vs in by_c.items() if vs}

        # V5 team home residuals over prior 2 seasons
        self.league_h_v5 = (
            float(np.mean([f["h_margin"] for f in (fin1, fin2) if f is not None])) if fin1 else H0_DEFAULT
        )
        self.hres: dict[str, list[float]] = defaultdict(list)
        for f in (fin1, fin2):
            if f is not None:
                for t, vs in f["home_resid"].items():
                    self.hres[t].extend(vs)

        # All season games sorted by (day, start, event_id); full schedule includes any opponent
        ordered = sorted(season_games, key=lambda g: (_et_day_str(g.start), g.start, g.event_id))
        self.sched: dict[str, list[str]] = defaultdict(list)
        for g in ordered:
            d = _et_day_str(g.start)
            self.sched[g.home_team].append(d)
            self.sched[g.away_team].append(d)

        # Strictly causal D1 universe: prior known D1 teams + season conference map (never future game counts)
        d1_set = set(known_d1) | set(conferences.keys())
        self.d1 = sorted(d1_set)
        self.idx = {t: i for i, t in enumerate(self.d1)}
        self.n = len(self.d1)

        self.games = [g for g in ordered if g.home_team in self.idx and g.away_team in self.idx]
        self.days = [_et_day_str(g.start) for g in self.games]
        k = len(self.games)
        self.hidx = np.array([self.idx[g.home_team] for g in self.games], dtype=int)
        self.aidx = np.array([self.idx[g.away_team] for g in self.games], dtype=int)
        self.venue = np.array(
            [0.0 if _is_neutral(g, feeds.get_stats(g.event_id)) else 1.0 for g in self.games],
            dtype=float,
        )
        self.margin = np.array([float(g.home_score - g.away_score) for g in self.games], dtype=float)

        seen: Counter[str] = Counter()
        self.rank_h = np.zeros(k, dtype=int)
        self.rank_a = np.zeros(k, dtype=int)
        for i, g in enumerate(self.games):
            self.rank_h[i] = seen[g.home_team]
            seen[g.home_team] += 1
            self.rank_a[i] = seen[g.away_team]
            seen[g.away_team] += 1

        # Pre-extract box / shooting / player vectors for completed games
        self.box_ok = np.zeros(k, dtype=bool)
        self.player_ok = np.zeros(k, dtype=bool)
        self.Y_h = np.full((k, 7), np.nan, dtype=float)
        self.Y_a = np.full((k, 7), np.nan, dtype=float)
        self.P_h = np.full((k, 3), np.nan, dtype=float)
        self.P_a = np.full((k, 3), np.nan, dtype=float)
        self.poss = np.full(k, np.nan, dtype=float)
        self.sh3 = np.full((k, 4), np.nan, dtype=float)
        self.sa3 = np.full((k, 4), np.nan, dtype=float)
        self.pb_sides: list[tuple[PlayerBoxTeamSide, PlayerBoxTeamSide] | None] = [None] * k

        for i, g in enumerate(self.games):
            st = feeds.get_stats(g.event_id)
            pb = feeds.get_player_box(g.event_id)
            bx = feeds.get_box(g.event_id)
            sides = _extract_side_shooting(g, st, pb)
            if sides is not None:
                hs, aws = sides
                self.sh3[i] = [hs["tpm"], hs["tpa"], hs["ftm"], hs["fta"]]
                self.sa3[i] = [aws["tpm"], aws["tpa"], aws["ftm"], aws["fta"]]
                vec = _extract_box_vectors(g, hs, aws, bx, pb)
                if vec is not None:
                    poss_val, yh_v, ya_v = vec
                    self.box_ok[i] = True
                    self.poss[i] = poss_val
                    self.Y_h[i] = yh_v
                    self.Y_a[i] = ya_v
                    if pb is not None:
                        hp, ap = (pb[0], pb[1]) if pb[0].team_name == g.home_team else (pb[1], pb[0])
                        self.pb_sides[i] = (hp, ap)
                        if None not in (hp.stl, hp.blk, hp.pf, ap.stl, ap.blk, ap.pf):
                            self.player_ok[i] = True
                            self.P_h[i] = [
                                100.0 * float(hp.stl) / poss_val,
                                100.0 * float(hp.blk) / poss_val,
                                100.0 * float(hp.pf) / poss_val,
                            ]
                            self.P_a[i] = [
                                100.0 * float(ap.stl) / poss_val,
                                100.0 * float(ap.blk) / poss_val,
                                100.0 * float(ap.pf) / poss_val,
                            ]

        self.team_games: dict[str, list[int]] = defaultdict(list)
        for i, g in enumerate(self.games):
            self.team_games[g.home_team].append(i)
            self.team_games[g.away_team].append(i)

        # Incremental shooting & player-box trackers advanced monotonically in day order
        self._cursor = 0
        self._tp: dict[str, list[float]] = defaultdict(lambda: [0.0] * 8)  # 3m,3a,3mo,3ao,ftm,fta,ftmo,ftao
        self._ng: Counter[str] = Counter()
        self._pb_hist: dict[str, list[PlayerBoxTeamSide]] = defaultdict(list)
        self._pb_mins: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._pb_usage: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._day_pm_cache: dict[str, dict[str, float]] = {}

    def advance_to(self, k: int) -> None:
        if self._cursor < k:
            self._day_pm_cache.clear()
        while self._cursor < k:
            i = self._cursor
            g = self.games[i]
            self._ng[g.home_team] += 1
            self._ng[g.away_team] += 1
            if not np.isnan(self.sh3[i, 0]):
                h3, a3 = self.sh3[i], self.sa3[i]
                th = self._tp[g.home_team]
                ta = self._tp[g.away_team]
                for idx_s in range(4):
                    th[idx_s] += float(h3[idx_s])
                    th[idx_s + 4] += float(a3[idx_s])
                    ta[idx_s] += float(a3[idx_s])
                    ta[idx_s + 4] += float(h3[idx_s])
            if self.pb_sides[i] is not None:
                hp, ap = self.pb_sides[i]
                for tname, side_pb in ((g.home_team, hp), (g.away_team, ap)):
                    if side_pb.played:
                        self._pb_hist[tname].append(side_pb)
                        pm = self._pb_mins[tname]
                        pu = self._pb_usage[tname]
                        for aid, mn in side_pb.played.items():
                            pm[aid] += mn
                        for aid, us in side_pb.usage.items():
                            pu[aid] += us
            self._cursor += 1

    def solve_day_state(self, k: int) -> dict[str, Any]:
        """Solve all ridge systems from games ``[0:k]`` (strictly before target Eastern day)."""
        n = self.n
        hi, ai, ven, marg = self.hidx[:k], self.aidx[:k], self.venue[:k], self.margin[:k]
        if k > 0 and n > 0:
            Ym = np.column_stack([marg, np.clip(marg, -WINSOR_CAP, WINSOR_CAP)])
            R_mat = _solve_margin_ridge(hi, ai, ven, Ym, n, LAM_BASE, self.h0)
            R_raw, R_w15 = R_mat[:, 0], R_mat[:, 1]
        else:
            z = np.zeros(n + 1, dtype=float)
            z[n] = self.h0
            R_raw = R_w15 = z

        bm = self.box_ok[:k]
        bi = np.flatnonzero(bm)
        box = None
        box_hl8 = None
        T = None
        player = None
        if len(bi) > 0 and n > 0:
            off = np.concatenate([self.hidx[bi], self.aidx[bi]])
            dfn = np.concatenate([self.aidx[bi], self.hidx[bi]])
            vs = np.concatenate([0.5 * self.venue[bi], -0.5 * self.venue[bi]])
            Y = np.vstack([self.Y_h[bi], self.Y_a[bi]])
            G, B = _side_normal_equations(off, dfn, vs, np.ones(len(off)), Y, n)
            box = _solve_side_ridge(G, B, n, LAM_BASE, self.box_h, self.box_mu)

            n_before = np.bincount(np.concatenate([hi, ai]), minlength=n)
            age = 0.5 * (
                (n_before[self.hidx[bi]] - 1 - self.rank_h[bi])
                + (n_before[self.aidx[bi]] - 1 - self.rank_a[bi])
            )
            w_hl = np.tile(0.5 ** (np.maximum(age, 0.0) / HL_V2), 2)
            Gw, Bw = _side_normal_equations(off, dfn, vs, w_hl, Y[:, :1], n)
            box_hl8 = _solve_side_ridge(Gw, Bw, n, LAM_BASE, self.box_h[:1], self.box_mu[:1])[:, 0]

            T = _solve_tempo_ridge(self.hidx[bi], self.aidx[bi], self.poss[bi], n, LAM_BASE, self.tempo_mu)

            pi = bi[self.player_ok[bi]]
            if len(pi) > 0:
                p_off = np.concatenate([self.hidx[pi], self.aidx[pi]])
                p_dfn = np.concatenate([self.aidx[pi], self.hidx[pi]])
                p_vs = np.concatenate([0.5 * self.venue[pi], -0.5 * self.venue[pi]])
                Yp = np.vstack([self.P_h[pi], self.P_a[pi]])
                Gp, Bp = _side_normal_equations(p_off, p_dfn, p_vs, np.ones(len(p_off)), Yp, n)
                player = _solve_side_ridge(Gp, Bp, n, LAM_BASE, self.player_h, self.player_mu)

        return {
            "k": k,
            "n_games": np.bincount(np.concatenate([hi, ai]), minlength=n)
            if k > 0
            else np.zeros(n, dtype=int),
            "box_counts": (
                np.bincount(np.concatenate([self.hidx[bi], self.aidx[bi]]), minlength=n)
                if len(bi) > 0
                else np.zeros(n, dtype=int)
            ),
            "R_raw": R_raw,
            "R_w15": R_w15,
            "box": box,
            "box_hl8": box_hl8,
            "T": T,
            "player": player,
        }

    def _luck_margin(self, th: str, ta: str, m: float, league_p: float, pts: float, is_ft: bool) -> float:
        nh, na = self._ng[th], self._ng[ta]
        if not nh or not na:
            return 0.0
        tp_h, tp_a = self._tp[th], self._tp[ta]

        def luck(made: float, att: float, ng: int) -> float:
            eb = (made + m * league_p) / (att + m)
            return (made - att * eb) * pts / ng

        # tp = [3m, 3a, ftm, fta, 3mo, 3ao, ftmo, ftao]
        if is_ft:
            lo_h = luck(tp_h[2], tp_h[3], nh)
            ld_h = luck(tp_h[6], tp_h[7], nh)
            lo_a = luck(tp_a[2], tp_a[3], na)
            ld_a = luck(tp_a[6], tp_a[7], na)
        else:
            lo_h = luck(tp_h[0], tp_h[1], nh)
            ld_h = luck(tp_h[4], tp_h[5], nh)
            lo_a = luck(tp_a[0], tp_a[1], na)
            ld_a = luck(tp_a[4], tp_a[5], na)
        c_h = -lo_h - ld_a
        c_a = -lo_a - ld_h
        return float(c_h - c_a)

    def _team_player_metrics(self, team: str) -> dict[str, float]:
        cached = self._day_pm_cache.get(team)
        if cached is not None:
            return cached
        hist = self._pb_hist.get(team, ())
        avail = {
            "avail_top7_prev1": 0.0,
            "top7_minutes_share_out_3plus": 0.0,
            "roster_minutes_share_out_prev1": 0.0,
            "top7_n_out_prev1": 0.0,
            "top1_out_prev1": 0.0,
            "top_usage": 0.0,
            "continuity_same_team": 0.0,
            "ret_min_share_same": 0.0,
            "ret_min_share_transfer_in": 0.0,
            "ret_gmsc_share_same": 0.0,
            "ret_gmsc_share_transfer_in": 0.0,
            "has_avail": 0.0,
            "has_prior": 0.0,
        }
        if not hist:
            self._day_pm_cache[team] = avail
            return avail

        season_mins = self._pb_mins[team]
        usage_tot = self._pb_usage[team]
        total_mn = sum(season_mins.values())
        tu = sum(usage_tot.values())
        if tu > 0.0:
            avail["top_usage"] = max(usage_tot.values()) / tu

        if len(hist) >= MIN_ROTATION_GAMES and total_mn > 0.0:
            ranked = sorted(season_mins.items(), key=lambda kv: (-kv[1], kv[0]))
            top = ranked[:TOP_ROTATION]
            top_tot = sum(m for _, m in top)
            played1 = hist[-1].played
            streaks = {}
            for a, _ in top:
                st = 0
                for g in reversed(hist):
                    if a in g.played:
                        break
                    st += 1
                streaks[a] = st
            avail["avail_top7_prev1"] = sum(m for a, m in top if a in played1) / top_tot
            avail["top7_minutes_share_out_3plus"] = (
                sum(m for a, m in top if streaks[a] >= LONG_ABSENCE_GAMES) / top_tot
            )
            avail["roster_minutes_share_out_prev1"] = (
                sum(m for a, m in season_mins.items() if a not in played1) / total_mn
            )
            avail["top7_n_out_prev1"] = float(sum(1 for a, _ in top if a not in played1))
            avail["top1_out_prev1"] = 1.0 if top[0][0] not in played1 else 0.0
            avail["has_avail"] = 1.0

        prior = self.prior_pb
        if (
            prior is not None
            and total_mn > 0.0
            and prior.team_games.get(team, 0) >= MIN_PRIOR_TEAM_GAMES
            and prior.team_minutes.get(team, 0.0) > 0.0
            and prior.team_gmsc.get(team, 0.0) > 0.0
        ):

            def _elig(t_old: str) -> bool:
                return (
                    prior.team_games.get(t_old, 0) >= MIN_PRIOR_TEAM_GAMES
                    and prior.team_minutes.get(t_old, 0.0) > 0.0
                    and prior.team_gmsc.get(t_old, 0.0) > 0.0
                )

            stints = {
                a: {t_o: m for t_o, m in prior.athlete_team_minutes.get(a, {}).items() if _elig(t_o)}
                for a in season_mins
            }
            same_team = {a for a in season_mins if stints[a].get(team, 0.0) > 0.0}
            any_team = {a for a in season_mins if stints[a]}
            avail["continuity_same_team"] = sum(season_mins[a] for a in same_team) / total_mn
            avail["ret_min_share_same"] = (
                sum(prior.athlete_team_minutes[a][team] for a in same_team) / prior.team_minutes[team]
            )
            avail["ret_gmsc_share_same"] = (
                sum(prior.athlete_team_gmsc[a][team] for a in same_team) / prior.team_gmsc[team]
            )
            t_min = 0.0
            t_gmsc = 0.0
            for a in any_team:
                for old_t, mn in stints[a].items():
                    if old_t == team:
                        continue
                    t_min += mn / prior.team_minutes[old_t]
                    t_gmsc += prior.athlete_team_gmsc[a][old_t] / prior.team_gmsc[old_t]
            avail["ret_min_share_transfer_in"] = t_min
            avail["ret_gmsc_share_transfer_in"] = t_gmsc
            avail["has_prior"] = 1.0
        self._day_pm_cache[team] = avail
        return avail

    def feature_vector(
        self,
        upcoming: UpcomingGame,
        day: str,
        st: dict[str, Any],
        v7_mean: float,
        arenas: Mapping[str, tuple[float, float, float | None]],
    ) -> np.ndarray:
        """Compute exact ordered 63-element float feature vector matching ``V8_FEATURE_NAMES``."""
        th, ta = upcoming.home_team, upcoming.away_team
        ih, ia = self.idx.get(th), self.idx.get(ta)
        if ih is None or ia is None:
            self.last_n_min = 0.0
            return np.zeros(len(V8_FEATURE_NAMES), dtype=float)

        n = self.n
        nh, na = int(st["n_games"][ih]), int(st["n_games"][ia])
        n_min = float(min(nh, na))
        self.last_n_min = n_min
        early_w = 1.0 / (1.0 + max(n_min, 0.0) / 8.0)
        neut = bool(upcoming.neutral_site)
        v = 0.0 if neut else 1.0
        non_neut = 1.0 - (1.0 if neut else 0.0)
        have = nh > 0 and na > 0

        # 1. V7r shooting luck regression (5)
        if have:
            v7r_3_100 = self._luck_margin(th, ta, V7_M3[0], self.league_3p, 3.0, False)
            v7r_3_250 = self._luck_margin(th, ta, V7_M3[1], self.league_3p, 3.0, False)
            v7r_3_500 = self._luck_margin(th, ta, V7_M3[2], self.league_3p, 3.0, False)
            v7r_ft_100 = self._luck_margin(th, ta, V7_MFT[0], self.league_ft, 1.0, True)
            v7r_ft_300 = self._luck_margin(th, ta, V7_MFT[1], self.league_ft, 1.0, True)
        else:
            v7r_3_100 = v7r_3_250 = v7r_3_500 = v7r_ft_100 = v7r_ft_300 = 0.0

        # 2. N1-N4 & V1/V2/N5 box-ridge diffs
        bh = int(st["box_counts"][ih])
        ba = int(st["box_counts"][ia])
        box_have = st["box"] is not None and bh > 0 and ba > 0
        box_diffs = [0.0] * 12
        pl_diffs = [0.0] * 3
        slow_c = 0.0
        absd_c = 0.0
        v1_l3_margin = 0.0
        v2_h8_margin = 0.0
        has_v1 = False
        has_v2 = False

        if box_have:
            box = st["box"]
            T = st["T"]
            poss = float(T[n] + T[ih] + T[ia])
            # col 0=eff, 1=efg, 2=tov, 3=orb, 4=ftr, 5=par3, 6=ftpts
            e = box[:, 0]
            eh = float(e[2 * n + 1] + e[ih] - e[n + ia] + 0.5 * v * e[2 * n])
            ea = float(e[2 * n + 1] + e[ia] - e[n + ih] - 0.5 * v * e[2 * n])
            v1_l3_margin = (eh - ea) * poss / 100.0
            has_v1 = True

            e8 = st["box_hl8"]
            eh8 = float(e8[2 * n + 1] + e8[ih] - e8[n + ia] + 0.5 * v * e8[2 * n])
            ea8 = float(e8[2 * n + 1] + e8[ia] - e8[n + ih] - 0.5 * v * e8[2 * n])
            v2_h8_margin = (eh8 - ea8) * poss / 100.0
            has_v2 = True

            idx_map = 0
            for j in range(1, 7):
                col = box[:, j]
                box_diffs[idx_map] = float(col[ih] - col[ia])
                box_diffs[idx_map + 1] = float(col[n + ih] - col[n + ia])
                idx_map += 2

            lh_t = float(T[n] / 2.0 + T[ih])
            la_t = float(T[n] / 2.0 + T[ia])
            if lh_t + la_t > 0:
                slow_c = min(lh_t, la_t) / (lh_t + la_t) - 0.5
                absd_c = abs(lh_t - la_t) - 3.0

            pl = st["player"]
            if pl is not None:
                for pj in range(3):
                    pl_diffs[pj] = float(-pl[n + ih, pj] - (-pl[n + ia, pj]))

        # 3. Schedule & arenas (V8/N11)
        rest_b_h, rest_b_a = [0.0] * 5, [0.0] * 5
        trav_b_h, trav_b_a = [0.0] * 4, [0.0] * 4
        rest_d_h = rest_d_a = 0.0
        has_rd_h = has_rd_a = False
        g7_h = g7_a = 0.0
        km_h = km_a = tz_h = tz_a = el_h = el_a = 0.0
        has_tr_h = has_tr_a = False
        has_el_h = has_el_a = False
        game_loc = None if neut else arenas.get(th)

        for is_home, t in ((True, th), (False, ta)):
            sc = self.sched.get(t, ())
            j = bisect.bisect_left(sc, day)
            prev_day = sc[j - 1] if j > 0 else None
            rest = float(_days_between(prev_day, day)) if prev_day else None
            b_r = _bucket_index(rest if rest is not None else 99.0, REST_CUTS)
            g7 = float(sum(1 for d in sc[:j] if _days_between(d, day) <= 7))
            own = arenas.get(t)
            km = tz = el = None
            if own is not None and game_loc is not None:
                km = _haversine_km(own[0], own[1], game_loc[0], game_loc[1])
                tz = float(abs(round(game_loc[1] / 15.0) - round(own[1] / 15.0)))
                if own[2] is not None and game_loc[2] is not None:
                    el = float(game_loc[2] - own[2])
            if is_home:
                rest_b_h[b_r] = 1.0
                if rest is not None:
                    rest_d_h, has_rd_h = rest, True
                g7_h = g7
                if km is not None:
                    km_h, tz_h, has_tr_h = km, tz, True
                    trav_b_h[_bucket_index(km, TRAVEL_CUTS)] = 1.0
                if el is not None:
                    el_h, has_el_h = el, True
            else:
                rest_b_a[b_r] = 1.0
                if rest is not None:
                    rest_d_a, has_rd_a = rest, True
                g7_a = g7
                if km is not None:
                    km_a, tz_a, has_tr_a = km, tz, True
                    trav_b_a[_bucket_index(km, TRAVEL_CUTS)] = 1.0
                if el is not None:
                    el_a, has_el_a = el, True

        rest_days_diff = (rest_d_h - rest_d_a) if (has_rd_h and has_rd_a) else 0.0
        g7_diff = g7_h - g7_a
        trav_b_diff = [trav_b_h[b] - trav_b_a[b] for b in range(4)] if (has_tr_h and has_tr_a) else [0.0] * 4
        km_diff = (km_h - km_a) if (has_tr_h and has_tr_a) else 0.0
        tz_diff = (tz_h - tz_a) if (has_tr_h and has_tr_a) else 0.0
        el_diff = (el_h - el_a) if (has_el_h and has_el_a) else 0.0
        rest_b_diff = [rest_b_h[b] - rest_b_a[b] for b in range(5)]

        # 4. Player availability (N7/N6) & Continuity / Prior (N8/N12/V9)
        pm_h = self._team_player_metrics(th)
        pm_a = self._team_player_metrics(ta)

        both_prior = pm_h["has_prior"] > 0 and pm_a["has_prior"] > 0 and self.fin1 is not None
        if both_prior:
            n8_cont_diff = pm_h["continuity_same_team"] - pm_a["continuity_same_team"]
            n8_rmin_diff = pm_h["ret_min_share_same"] - pm_a["ret_min_share_same"]
            n8_trmin_diff = pm_h["ret_min_share_transfer_in"] - pm_a["ret_min_share_transfer_in"]
            n8_rgmsc_diff = pm_h["ret_gmsc_share_same"] - pm_a["ret_gmsc_share_same"]
            n8_trgmsc_diff = pm_h["ret_gmsc_share_transfer_in"] - pm_a["ret_gmsc_share_transfer_in"]

            pr_h = self.fin1["R"].get(th)
            pr_a = self.fin1["R"].get(ta)
            n12_diff = (
                (pr_h * pm_h["ret_min_share_same"] - pr_a * pm_a["ret_min_share_same"])
                if (pr_h is not None and pr_a is not None)
                else 0.0
            )
            ret_h = min(max(pm_h["ret_min_share_same"] + pm_h["ret_min_share_transfer_in"], 0.0), 1.0)
            ret_a = min(max(pm_a["ret_min_share_same"] + pm_a["ret_min_share_transfer_in"], 0.0), 1.0)
            cr_h = self.conf_r_prior.get(self.conferences.get(th, ""), 0.0)
            cr_a = self.conf_r_prior.get(self.conferences.get(ta, ""), 0.0)
            p_h = ret_h * (pr_h if pr_h is not None else cr_h) + (1.0 - ret_h) * cr_h
            p_a = ret_a * (pr_a if pr_a is not None else cr_a) + (1.0 - ret_a) * cr_a
            Rcur = st["R_raw"]
            v9_h = (nh * float(Rcur[ih]) + V9_G0 * p_h) / (nh + V9_G0)
            v9_a = (na * float(Rcur[ia]) + V9_G0 * p_a) / (na + V9_G0)
            v9_vs_v7 = (v9_h - v9_a + v * float(Rcur[n])) - v7_mean
        else:
            n8_cont_diff = n8_rmin_diff = n8_trmin_diff = n8_rgmsc_diff = n8_trgmsc_diff = 0.0
            n12_diff = v9_vs_v7 = 0.0

        both_avail = pm_h["has_avail"] > 0 and pm_a["has_avail"] > 0
        if both_avail:
            n7_av = pm_h["avail_top7_prev1"] - pm_a["avail_top7_prev1"]
            n7_out3 = pm_h["top7_minutes_share_out_3plus"] - pm_a["top7_minutes_share_out_3plus"]
            n7_ros = pm_h["roster_minutes_share_out_prev1"] - pm_a["roster_minutes_share_out_prev1"]
            n7_nout = pm_h["top7_n_out_prev1"] - pm_a["top7_n_out_prev1"]
            n7_top1 = pm_h["top1_out_prev1"] - pm_a["top1_out_prev1"]
            avail_usage_diff = (1.0 - pm_h["avail_top7_prev1"]) * pm_h["top_usage"] - (
                1.0 - pm_a["avail_top7_prev1"]
            ) * pm_a["top_usage"]
        else:
            n7_av = n7_out3 = n7_ros = n7_nout = n7_top1 = avail_usage_diff = 0.0

        # 5. V1/V2/V3/V5 summary diffs & venue-gated terms
        v1_l3_vs_v7 = (v1_l3_margin - v7_mean) if has_v1 else 0.0
        v2_h8_vs_v1_l3 = (v2_h8_margin - v1_l3_margin) if (has_v1 and has_v2) else 0.0
        if have:
            r_raw, r_w15 = st["R_raw"], st["R_w15"]
            m_raw = float(r_raw[ih] - r_raw[ia] + v * r_raw[n])
            m_w15 = float(r_w15[ih] - r_w15[ia] + v * r_w15[n])
            blowout_bias = m_raw - m_w15
        else:
            blowout_bias = 0.0

        n10_neutral_x_v1 = v1_l3_margin * (1.0 if neut else 0.0) if has_v1 else 0.0
        res_h = self.hres.get(th, ())
        hca_t = (
            (len(res_h) * float(np.mean(res_h)) + V5_K20 * self.league_h_v5) / (len(res_h) + V5_K20)
            if res_h
            else self.league_h_v5
        )
        v5_k20_dev = (hca_t - self.league_h_v5) * v if self.fin1 else 0.0

        ch, ca = self.conferences.get(th, ""), self.conferences.get(ta, "")
        conf_game = 1.0 if (ch and ca and ch == ca) else 0.0

        return np.array(
            [
                v7r_3_100,
                v7r_3_250,
                v7r_3_500,
                v7r_ft_100,
                v7r_ft_300,
                box_diffs[0],
                box_diffs[1],
                box_diffs[2],
                box_diffs[3],
                box_diffs[4],
                box_diffs[5],
                box_diffs[6],
                box_diffs[7],
                box_diffs[8],
                box_diffs[9],
                box_diffs[10],
                box_diffs[11],
                pl_diffs[0],
                pl_diffs[1],
                pl_diffs[2],
                slow_c * v7_mean,
                absd_c * v7_mean,
                rest_b_diff[0],
                rest_b_diff[1],
                rest_b_diff[2],
                rest_b_diff[3],
                rest_b_diff[4],
                trav_b_diff[0],
                trav_b_diff[1],
                trav_b_diff[2],
                trav_b_diff[3],
                rest_days_diff,
                g7_diff,
                km_diff,
                tz_diff,
                el_diff,
                n8_cont_diff,
                n8_rmin_diff,
                n8_trmin_diff,
                n8_rgmsc_diff,
                n8_trgmsc_diff,
                n12_diff,
                v9_vs_v7,
                early_w * v9_vs_v7,
                early_w * n12_diff,
                early_w * n8_rgmsc_diff,
                early_w * n8_rmin_diff,
                n7_av,
                n7_out3,
                n7_ros,
                n7_nout,
                n7_top1,
                avail_usage_diff,
                v1_l3_vs_v7,
                v2_h8_vs_v1_l3,
                blowout_bias,
                n10_neutral_x_v1,
                v7_mean,
                non_neut,
                non_neut * v5_k20_dev,
                non_neut * conf_game,
                non_neut * early_w,
                non_neut * slow_c,
            ],
            dtype=float,
        )


# --------------------------------------------------------------------------- predictor model


class NCAABSpreadModelV8:
    """NCAAB Spread & Coherent Moneyline Model v8 (residual ridge + calibrated Student-t scale)."""

    FEATURE_VARIANT = "v8_base"

    def __init__(
        self,
        *,
        feature_names: Sequence[str] = V8_FEATURE_NAMES,
        feature_rms: Sequence[float] | None = None,
        ridge_weights: Sequence[float] | None = None,
        scale_multiplier: float = 1.045,
        student_t_df: float = 18.0,
        min_edge: float = 0.035,
        max_edge: float = 0.08,
        base_units: float = 1.0,
        max_units: float = 2.0,
        dynamic_sizing_enabled: bool = True,
        version: str = NCAAB_SPREAD_V8_VERSION,
        archive_path: Path | str | None = None,
        stats_root: Path | str | None = None,
        boxscores_roots: Sequence[Path | str] | None = None,
        player_boxes_roots: Sequence[Path | str] | None = None,
        arenas_path: Path | str | None = None,
        fallback_v6: NCAABSpreadModelV6 | None = None,
        v7_serving: NCAABV7Serving | None = None,
    ) -> None:
        if tuple(feature_names) != V8_FEATURE_NAMES:
            raise ValueError("feature_names mismatch against canonical V8_FEATURE_NAMES")
        n_feat = len(V8_FEATURE_NAMES)
        rms = np.ones(n_feat, dtype=float) if feature_rms is None else np.asarray(feature_rms, dtype=float)
        wts = (
            np.zeros(n_feat, dtype=float) if ridge_weights is None else np.asarray(ridge_weights, dtype=float)
        )
        if rms.shape != (n_feat,) or wts.shape != (n_feat,):
            raise ValueError(f"expected shape ({n_feat},), got rms={rms.shape}, wts={wts.shape}")
        if np.any(rms <= 0.0):
            raise ValueError("feature_rms must be strictly positive")

        self.version = version
        self.league = "NCAAB"
        self.sport = "ncaab"
        self.feature_names = tuple(feature_names)
        self.feature_rms = rms
        self.ridge_weights = wts
        self.effective_coef = wts / rms
        self.scale_multiplier = float(scale_multiplier)
        self.student_t_df = float(student_t_df)
        self.use_student_t_spreads = True
        self.min_edge = float(min_edge)
        self.max_edge = float(max_edge)
        self.base_units = float(base_units)
        self.max_units = float(max_units)
        self.dynamic_sizing_enabled = bool(dynamic_sizing_enabled)
        self.model_artifact_hash: str | None = None

        self._archive = load_archive(archive_path) if archive_path is not None else load_archive()
        self._v7_serving = (
            v7_serving
            if v7_serving is not None
            else NCAABV7Serving(self._archive, live_stats_root=stats_root)
        )
        self._feeds = LocalFeedCache(
            self._archive,
            stats_root=stats_root,
            boxscores_roots=boxscores_roots,
            player_boxes_roots=player_boxes_roots,
            arenas_path=arenas_path,
        )
        self._fallback = fallback_v6 or self._build_fallback_v6(stats_root)
        self.team_priors = self._fallback.team_priors
        self.last_margin_engine_summary: dict[str, Any] = {}
        self._finals_cache: dict[int, dict[str, Any] | None] = {}
        self._last_n_min_by_id: dict[str, float] = {}

    @staticmethod
    def _build_fallback_v6(stats_root: Path | str | None) -> NCAABSpreadModelV6:
        if V6_ARTIFACT_PATH.exists():
            art = load_verified_artifact(V6_ARTIFACT_PATH)
            v6 = NCAABSpreadModelV6.from_artifact(art, version=NCAAB_SPREAD_V8_VERSION, margin_engine="v6")
            if stats_root is not None:
                v6._stats = NCAABScoreboardStats(stats_root)
            return v6
        return NCAABSpreadModelV6(version=NCAAB_SPREAD_V8_VERSION, stats_root=stats_root)

    @classmethod
    def from_artifact(cls, artifact: Mapping[str, Any], **kwargs: Any) -> NCAABSpreadModelV8:
        model = cls(
            feature_names=artifact["feature_names"],
            feature_rms=artifact["feature_rms"],
            ridge_weights=artifact["ridge_weights"],
            scale_multiplier=float(artifact["scale_multiplier"]),
            student_t_df=float(artifact["student_t_df"]),
            min_edge=float(artifact.get("min_edge", 0.035)),
            max_edge=float(artifact.get("max_edge", 0.08)),
            base_units=float(artifact.get("base_units", 1.0)),
            max_units=float(artifact.get("max_units", 2.0)),
            dynamic_sizing_enabled=bool(artifact.get("dynamic_sizing_enabled", True)),
            version=str(artifact.get("model_version", NCAAB_SPREAD_V8_VERSION)),
            **kwargs,
        )
        if "artifact_hash" in artifact:
            model.model_artifact_hash = str(artifact["artifact_hash"])
        return model

    def compute_dynamic_units(
        self, edge: float, min_edge: float = 0.02, max_edge: float | None = None
    ) -> float:
        if not self.dynamic_sizing_enabled:
            return round(self.base_units, 2)
        top = self.max_edge if max_edge is None else max_edge
        if edge <= min_edge or top <= min_edge:
            return round(self.base_units, 2)
        scaled = self.base_units + (edge - min_edge) * (self.max_units - self.base_units) / (top - min_edge)
        return round(min(self.max_units, max(self.base_units, scaled)), 2)

    def _prior_finals_up_to(
        self, merged_by_season: Mapping[int, list[GameRecord]], target_season: int
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Chronological end-of-season priors strictly from seasons < target_season."""
        fin_prev: dict[str, Any] | None = None
        fin_prev2: dict[str, Any] | None = None
        min_s = min((s for s in merged_by_season if s < target_season), default=target_season)
        for s in range(min_s, target_season):
            if s in self._finals_cache:
                fin_prev2 = fin_prev
                fin_prev = self._finals_cache[s]
                continue
            self._feeds.ensure_day_boxes(f"{s - 1}-07-01", f"{s}-07-01")
            fin_s = _compute_prior_finals(merged_by_season.get(s, ()), self._feeds, fin_prev)
            self._finals_cache[s] = fin_s
            fin_prev2 = fin_prev
            fin_prev = fin_s
        return fin_prev, fin_prev2

    def extract_features(
        self,
        history: Sequence[GameRecord],
        upcoming: Sequence[UpcomingGame],
        *,
        v7_overrides: Mapping[str, V7Margin] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, V7Margin]]:
        """Extract canonical PIT feature vectors and Stage-1 v7 predictions per ``event_id``."""
        if not upcoming:
            return {}, {}

        # Merge archive + passed history once, deduplicating by event_id
        seen_ids = {g.event_id for g in self._archive.games}
        merged_all: list[GameRecord] = list(self._archive.games) + [
            g for g in history if g.event_id not in seen_ids
        ]

        # Group upcoming by Eastern calendar day for strict calendar-day PIT cutoffs
        by_day: dict[str, list[UpcomingGame]] = defaultdict(list)
        for u in upcoming:
            by_day[_et_day_str(u.event_start_utc)].append(u)

        v7_all: dict[str, V7Margin] = {}
        feats_out: dict[str, np.ndarray] = {}
        self._last_n_min_by_id = {}
        arenas = self._feeds.arenas()

        # Partition merged history by NCAAB season
        merged_by_season: dict[int, list[GameRecord]] = defaultdict(list)
        for g in merged_all:
            merged_by_season[ncaab_season_year(g.start)].append(g)

        # Group target days by season so we build SeasonV8State once per season
        days_by_season: dict[int, list[str]] = defaultdict(list)
        for day in sorted(by_day):
            sy = ncaab_season_year(parse_utc(by_day[day][0].event_start_utc))
            days_by_season[sy].append(day)

        known_d1 = set(self.team_priors.keys())
        for sy, s_days in sorted(days_by_season.items()):
            max_day = max(s_days)
            cutoff_max = max(by_day[max_day], key=lambda u: parse_utc(u.event_start_utc)).event_start_utc
            # Strictly pre-day PIT cut for box & player folders
            self._feeds.ensure_day_boxes(f"{sy - 1}-07-01", max_day)
            prior_pb = self._feeds.prior_player_season(sy - 1)
            fin1, fin2 = self._prior_finals_up_to(merged_by_season, sy)
            confs = self._v7_serving._model._conf_ids.get(sy, {})
            # Only games in this season strictly before max_day enter SeasonV8State (each day slices k)
            s_games = [
                g
                for g in merged_by_season.get(sy, ())
                if _et_day_str(g.start) < max_day and g.start < parse_utc(cutoff_max)
            ]
            state = SeasonV8State(sy, s_games, known_d1, self._feeds, fin1, fin2, prior_pb, confs)

            for day in s_days:
                games_day = by_day[day]
                if v7_overrides is not None:
                    v7_day = {
                        str(u.event_id): v7_overrides[str(u.event_id)]
                        for u in games_day
                        if str(u.event_id) in v7_overrides
                    }
                else:
                    try:
                        v7_day = self._v7_serving.margins(history, games_day)
                    except ValueError:
                        v7_day = {}
                v7_all.update(v7_day)
                k = bisect.bisect_left(state.days, day)
                state.advance_to(k)
                st = state.solve_day_state(k)
                for u in games_day:
                    vm = v7_day.get(str(u.event_id))
                    if vm is None:
                        continue
                    feats_out[str(u.event_id)] = state.feature_vector(u, day, st, vm.mean, arenas)
                    self._last_n_min_by_id[str(u.event_id)] = float(getattr(state, "last_n_min", 0.0))

        return feats_out, v7_all

    def _margin_cdf(self, x: float, mean: float, scale: float) -> float:
        return _student_t_cdf(x, mean, scale, df=self.student_t_df)

    def predict_spreads(
        self,
        history: Sequence[GameRecord],
        upcoming: Sequence[UpcomingGame],
        *,
        precomputed: tuple[Mapping[str, Any], Mapping[str, Any]] | None = None,
    ) -> list[GamePrediction]:
        if not upcoming:
            self.last_margin_engine_summary = {"configured_engine": "v8", "games": 0, "v8_served": 0}
            return []

        if precomputed is not None:
            feats_by_id, v7_by_id = precomputed
        else:
            feats_by_id, v7_by_id = self.extract_features(history, upcoming)
        missing_games = [g for g in upcoming if str(g.event_id) not in v7_by_id]
        fallback_preds = self._fallback.predict_spreads(history, missing_games) if missing_games else []
        fb_by_key = {(p.event_id, p.market_type): p for p in fallback_preds}

        predictions: list[GamePrediction] = []
        v8_served = 0

        for game in upcoming:
            eid = str(game.event_id)
            v7m = v7_by_id.get(eid)
            x = feats_by_id.get(eid)
            if v7m is None or x is None:
                for mtype in ("moneyline", "spread"):
                    if mtype == "spread" and game.spread_away_line is None:
                        continue
                    fb = fb_by_key.get((game.event_id, mtype))
                    if fb is not None:
                        predictions.append(fb)
                continue

            v8_served += 1
            delta = float(np.dot(self.effective_coef, x))
            expected_margin = float(v7m.mean + delta)
            scale = float(v7m.scale * self.scale_multiplier)
            effective_sd = scale * math.sqrt(self.student_t_df / (self.student_t_df - 2.0))
            sample = int(v7m.sample)
            uncertainty = max(0.03, min(0.20, 0.20 - 0.025 * sample))

            base: GamePredictionBase = {
                "event_id": game.event_id,
                "event_start_utc": game.event_start_utc,
                "league": self.league,
                "away_team": game.away_team,
                "home_team": game.home_team,
                "uncertainty": round(uncertainty, 4),
                "model_version": self.version,
                "feature_basis": {
                    "v7_mean": round(v7m.mean, 3),
                    "v8_residual": round(delta, 3),
                    "expected_margin": round(expected_margin, 3),
                    "effective_margin_sd": round(effective_sd, 3),
                    "margin_scale": round(scale, 4),
                    "student_t_df": self.student_t_df,
                    "neutral_site": bool(getattr(game, "neutral_site", False)),
                    "current_season_sample": sample,
                    "history_games": len(history),
                    "margin_engine": "v8",
                },
            }

            p_pos = 1.0 - self._margin_cdf(0.5, expected_margin, scale)
            p_neg = self._margin_cdf(-0.5, expected_margin, scale)
            p_home = p_pos / max(p_pos + p_neg, 1e-12)
            p_h_clamped = max(0.0001, min(0.9999, p_home))
            p_a_clamped = max(0.0001, min(0.9999, 1.0 - p_home))

            predictions.append(
                GamePrediction(
                    market_type="moneyline",
                    line=None,
                    inference_inputs={
                        "mean": round(expected_margin, 3),
                        "sd": round(effective_sd, 3),
                        "scale": round(scale, 4),
                    },
                    probabilities={"home": round(p_h_clamped, 6), "away": round(p_a_clamped, 6)},
                    rationale=f"v8 proj margin {expected_margin:+.2f} (v7 {v7m.mean:+.2f} + {delta:+.2f})",
                    **base,
                )
            )

            if game.spread_away_line is not None:
                line = float(game.spread_away_line)
                if _is_integer_line(line):
                    away_cover = self._margin_cdf(line - 0.5, expected_margin, scale)
                    home_cover = 1.0 - self._margin_cdf(line + 0.5, expected_margin, scale)
                else:
                    away_cover = self._margin_cdf(line, expected_margin, scale)
                    home_cover = 1.0 - away_cover
                push = max(0.0, 1.0 - away_cover - home_cover)

                predictions.append(
                    GamePrediction(
                        market_type="spread",
                        line=game.spread_away_line,
                        inference_inputs={
                            "mean": expected_margin,
                            "sd": effective_sd,
                            "scale": scale,
                            "line": game.spread_away_line,
                        },
                        probabilities={
                            "away": round(away_cover, 6),
                            "home": round(home_cover, 6),
                            "away_cover": round(away_cover, 6),
                            "home_cover": round(home_cover, 6),
                            "push": round(push, 6),
                        },
                        rationale=f"v8 proj margin {expected_margin:+.2f} (home), scale {scale:.2f}.",
                        **base,
                    )
                )

        self.last_margin_engine_summary = {
            "configured_engine": "v8",
            "games": len(upcoming),
            "v8_served": v8_served,
            "v6_fallback_served": len(upcoming) - v8_served,
        }
        return predictions

    predict_games = predict_spreads


def ncaab_spread_v8_model(artifact_path: Path | str | None = None) -> NCAABSpreadModelV8:
    """Factory loading hash-verified ``ncaab-spread-v8`` parameters from disk."""
    path = Path(artifact_path) if artifact_path is not None else V8_ARTIFACT_PATH
    artifact = load_verified_artifact(path)
    return NCAABSpreadModelV8.from_artifact(artifact)
