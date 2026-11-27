"""Point-in-time NBA feature library for the feature lab (quick-261127-3kr T2). RESEARCH ONLY.

Every feature for a game on ET date D is computed from state built on games with ET date strictly before D;
the whole of D is scored before any D game updates the state (``build_library``). Officials of game D are the
only same-game input (N12, flagged PIT_UNVERIFIED). Library rows never carry a target-game outcome: past-game
points come from one guarded ``lab_common.join_outcomes`` call over prior-season games, and its audit is
written into library_manifest.json.

    python scripts/nba_research/lab_261127/features.py build     # library.parquet + library_manifest.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_common as lc

REPO = lc.REPO
BASE = REPO / "data/research/nba_lab_261127/base"
LIBRARY_DIR = REPO / "data/research/nba_lab_261127/library"
LIBRARY_PATH = LIBRARY_DIR / "library.parquet"
OUT = REPO / "outputs/nba/lab_261127"
SCOREBOARD = REPO / "data/research/nba_v10/games/scoreboard_index.jsonl"
INJURY_ROWS = REPO / "data/research/nba_v10/injury_reports/rows"

OUTCOME_COLUMNS = frozenset(
    {"away_score", "home_score", "actual_margin", "actual_total", "result", "pts", "margin", "total"}
)
KEY_COLUMNS = ["event_id", "season_year", "et_date", "home_team_id", "away_team_id", "days_from_opener"]

# ------------------------------------------------------------------ pinned grids and constants

GRIDS: dict[str, dict[str, list[Any]]] = {
    "V1": {"lambda": [1, 3, 10, 30]},
    "V2": {"half_life_games": ["flat", 40, 20, 10]},
    "V3": {"margin": ["w15", "w20", "w25", "huber10", "gt"]},
    "V4": {"k": [5, 10, 20]},
    "V5": {"k": [41, 82, 164]},
    "V6": {"blend": ["mean", "harmonic", "served"]},
    "V7": {"m3": [250, 750, 1500], "mft": [100, 300]},
    "V8": {"set": ["buckets"]},
    "V9": {"retention": [0.2, 0.4, 0.6]},
    "V10": {"method": ["isotonic", "beta", "logit_slope"]},
}
B0 = {"lambda": 10, "half_life_games": "flat", "k": 10, "retention": 0.4}
DAYS_PER_TEAM_GAME = 2.1  # PROXY: converts a half-life in team games into ET days for the date decay
STAT_SHRINK_GAMES = 5  # season-to-date box rates shrink toward the league rate by 5 games of evidence
REF_SHRINK_GAMES = 30
EARLY_WINDOW_DAYS = 20
DEFAULT_RETURNING_SHARE = 0.75  # PROXY fill when no game of the season has been played yet
TOV_INVALID_SEASONS = frozenset({2018})  # 2017-18 team box: tov / stl / blk / pf keys misaligned (T2 D6)
TOV_IMPUTE = 14.0
INJURY_LEAD_MIN = 60
INJURY_SEASON_MIN = 2022

EAST = frozenset({"1", "2", "17", "30", "4", "5", "8", "11", "14", "15", "18", "19", "20", "28", "27"})
TZ_OFFSET = {  # hours relative to ET, by ESPN team id (static team identity)
    **{t: 0 for t in ("1", "2", "17", "30", "5", "8", "11", "14", "18", "19", "20", "28", "27")},
    **{t: -1 for t in ("4", "10", "15", "16", "3", "24", "25", "29", "6")},
    **{t: -2 for t in ("7", "26", "21")},
    **{t: -3 for t in ("12", "13", "9", "22", "23")},
}
ALTITUDE = frozenset({"7", "26"})
TEAMS = [str(i) for i in range(1, 31)]
TIDX = {t: i for i, t in enumerate(TEAMS)}

# ------------------------------------------------------------------ pure helpers (tested)


def eb_rate(num: float, den: float, prior_rate: float, m: float) -> float:
    """Empirical-Bayes rate: (num + m * prior) / (den + m). m is pseudo-denominator (e.g. attempts)."""
    return (float(num) + m * float(prior_rate)) / (float(den) + m)


def huber_clip(actual: float, pred: float, delta: float) -> float:
    """Online Huber PROXY: the observation is the pre-game prediction plus the residual clipped at delta."""
    return pred + max(-delta, min(delta, actual - pred))


def transform_margin(margin: float, how: str, pred: float, gt_margin: float | None) -> float:
    if how.startswith("w"):
        cap = float(how[1:])
        return max(-cap, min(cap, margin))
    if how == "huber10":
        return huber_clip(margin, pred, 10.0)
    if how == "gt":
        return margin if gt_margin is None or not math.isfinite(gt_margin) else gt_margin
    return margin


def garbage_filter_segments(segments: Sequence[Mapping[str, float]]) -> list[Mapping[str, float]]:
    """Keep play segments outside garbage time (lab_common.is_garbage_time, the pinned rule)."""
    return [
        s
        for s in segments
        if not lc.is_garbage_time(int(s["period"]), float(s["seconds_left"]), float(s["score_diff"]))
    ]


def injury_rows_before_tip(rows: Iterable[Mapping[str, Any]], tip_utc: str, lead_min: int = INJURY_LEAD_MIN):
    """Report rows observed at or before tip - lead_min; the latest report time wins per player."""
    cutoff = lc.parse_utc(tip_utc) - timedelta(minutes=lead_min)
    latest: dict[str, tuple[datetime, Mapping[str, Any]]] = {}
    for row in rows:
        seen = lc.parse_utc(str(row["observed_at_utc"]))
        if seen > cutoff:
            continue
        key = str(row["player_name"])
        if key not in latest or seen >= latest[key][0]:
            latest[key] = (seen, row)
    return [r for _, r in latest.values()]


def rest_bucket(rest_days: int | None) -> int:
    if rest_days is None:
        return 3
    return int(max(0, min(3, rest_days)))


# ------------------------------------------------------------------ ridge rating engines


class RidgeEB:
    """Ridge team ratings with a date decay, then an empirical-Bayes blend toward a regressed prior.

    ``blocks`` team-parameter blocks of 30 (efficiency: off, def; net: rating) plus two free terms
    (level, home). Solving: (A + P) theta = b + P theta0 with P = lambda on team terms and 1e-3 on the
    free terms (so an empty season returns the carried level / home). The EB step then blends each team
    term toward retention x share x last-season final value with weight k games.
    """

    def __init__(
        self,
        blocks: int,
        lam: float,
        k: float,
        retention: float,
        half_life_games: Any,
        use_share: bool = False,
        level0: float = 0.0,
        home0: float = 0.0,
    ) -> None:
        self.blocks, self.lam, self.k, self.retention, self.use_share = blocks, lam, k, retention, use_share
        self.hl_days = None if half_life_games == "flat" else float(half_life_games) * DAYS_PER_TEAM_GAME
        self.p = 30 * blocks + 2
        self.level0, self.home0 = level0, home0
        self.last_final = np.zeros(30 * blocks)
        self._reset()
        self._day: int | None = None
        self._cache: np.ndarray | None = None

    def _reset(self) -> None:
        self.A = np.zeros((self.p, self.p))
        self.b = np.zeros(self.p)
        self.n = np.zeros(30 * self.blocks)

    def decay_to(self, day: int) -> None:
        if self.hl_days is not None and self._day is not None and day > self._day:
            f = 0.5 ** ((day - self._day) / self.hl_days)
            self.A *= f
            self.b *= f
            self.n *= f
        self._day = day

    def add(self, idx: Sequence[int], vals: Sequence[float], y: float, team_slots: Sequence[int]) -> None:
        v = np.asarray(vals, float)
        ix = np.asarray(idx)
        self.A[np.ix_(ix, ix)] += np.outer(v, v)
        self.b[ix] += v * y
        for s in team_slots:
            self.n[s] += 1.0
        self._cache = None

    def new_season(self) -> None:
        theta = self.solve({})
        self.last_final = theta[: 30 * self.blocks].copy()
        self.level0, self.home0 = float(theta[-2]), float(theta[-1])
        self._reset()
        self._cache = None

    def solve(self, share: Mapping[str, float]) -> np.ndarray:
        if self._cache is not None and not self.use_share:
            return self._cache
        nt = 30 * self.blocks
        pen = np.full(self.p, 1e-3)
        pen[:nt] = self.lam
        theta0 = np.zeros(self.p)
        theta0[-2], theta0[-1] = self.level0, self.home0
        ridge = np.linalg.solve(self.A + np.diag(pen), self.b + pen * theta0)
        mult = np.full(nt, self.retention)
        if self.use_share:
            per_team = np.array([share.get(t, DEFAULT_RETURNING_SHARE) for t in TEAMS])
            mult = self.retention * np.tile(per_team, self.blocks)
        prior = mult * self.last_final
        out = ridge.copy()
        out[:nt] = (self.n * ridge[:nt] + self.k * prior) / (self.n + self.k)
        if not self.use_share:
            self._cache = out
        return out


def eff_engine(lam: float, k: float, retention: float, hl: Any, use_share: bool = False) -> RidgeEB:
    return RidgeEB(2, lam, k, retention, hl, use_share, level0=106.0, home0=1.5)


def eff_obs(team: str, opp: str, is_home: bool) -> tuple[list[int], list[float]]:
    return [TIDX[team], 30 + TIDX[opp], 60, 61], [1.0, -1.0, 1.0, 1.0 if is_home else 0.0]


def eff_ratings(theta: np.ndarray, home: str, away: str) -> tuple[float, float]:
    off, dfn, level, hca = theta[:30], theta[30:60], theta[60], theta[61]
    h, a = TIDX[home], TIDX[away]
    return level + off[h] - dfn[a] + hca, level + off[a] - dfn[h]


def net_engine() -> RidgeEB:
    return RidgeEB(1, B0["lambda"], B0["k"], B0["retention"], "flat", level0=0.0, home0=2.5)


# ------------------------------------------------------------------ season-to-date box state

RATE_STATS = {
    # name: (numerator, denominator) over the team's own row ("o_") or the opponent's row ("d_")
    "efg": ("o_efg_num", "o_fga"),
    "tovp": ("o_tov", "o_poss"),
    "orbp": ("o_orb", "o_orb_chance"),
    "ftr": ("o_ftm", "o_fga"),
    "d_efg": ("d_efg_num", "d_fga"),
    "d_tovp": ("d_tov", "d_poss"),
    "d_orbp": ("d_orb", "d_orb_chance"),
    "d_ftr": ("d_ftm", "d_fga"),
    "rim_share": ("o_rim_fga", "o_shot_fga"),
    "mid_share": ("o_mid_fga", "o_shot_fga"),
    "three_share": ("o_three_fga", "o_shot_fga"),
    "d_rim_fgp": ("d_rim_fgm", "d_rim_fga"),
    "blk_rate": ("o_blk", "d_fga"),
    "stl_rate": ("o_stl", "d_poss"),
    "foul_rate": ("o_pf", "d_poss"),
    "d_fta_rate": ("d_fta", "d_poss"),
    "pace": ("o_poss", "o_games"),
    "ng_net": ("ng_diff", "ng_poss"),
    "clutch_net": ("clutch_diff", "o_games"),
}
TOV_STATS = frozenset({"tovp", "d_tovp", "blk_rate", "stl_rate", "foul_rate"})


def team_game_terms(own: Mapping[str, Any], opp: Mapping[str, Any]) -> dict[str, float]:
    """Additive numerator / denominator terms of one team-game; NaN where the box field is invalid."""
    nan = float("nan")

    def g(row: Mapping[str, Any], key: str) -> float:
        value = row.get(key)
        return float(value) if value is not None and np.isfinite(value) else nan

    terms = {
        "o_efg_num": g(own, "fgm") + 0.5 * g(own, "fg3m"),
        "o_fga": g(own, "fga"),
        "o_tov": g(own, "tov"),
        "o_poss": g(own, "poss_lab"),
        "o_orb": g(own, "orb"),
        "o_orb_chance": g(own, "orb") + g(opp, "drb"),
        "o_ftm": g(own, "ftm"),
        "d_efg_num": g(opp, "fgm") + 0.5 * g(opp, "fg3m"),
        "d_fga": g(opp, "fga"),
        "d_tov": g(opp, "tov"),
        "d_poss": g(opp, "poss_lab"),
        "d_orb": g(opp, "orb"),
        "d_orb_chance": g(opp, "orb") + g(own, "drb"),
        "d_ftm": g(opp, "ftm"),
        "d_fta": g(opp, "fta"),
        "o_rim_fga": g(own, "rim_fga"),
        "o_mid_fga": g(own, "mid_fga"),
        "o_three_fga": g(own, "three_fga"),
        "o_shot_fga": g(own, "rim_fga") + g(own, "mid_fga") + g(own, "three_fga"),
        "d_rim_fgm": g(opp, "rim_fgm"),
        "d_rim_fga": g(opp, "rim_fga"),
        "o_blk": g(own, "blk"),
        "o_stl": g(own, "stl"),
        "o_pf": g(own, "pf"),
        "o_games": 1.0,
        "ng_diff": 100.0 * (g(own, "ng_pts") - g(opp, "ng_pts")),
        "ng_poss": g(own, "ng_poss"),
        "clutch_diff": g(own, "clutch_pts") - g(opp, "clutch_pts"),
        "fg3m": g(own, "fg3m"),
        "fg3a": g(own, "fg3a"),
        "d_fg3m": g(opp, "fg3m"),
        "d_fg3a": g(opp, "fg3a"),
        "ftm": g(own, "ftm"),
        "fta": g(own, "fta"),
    }
    return terms


class BoxState:
    """Per-team season-to-date sums of rate terms; a term pair is added only when both halves are finite."""

    def __init__(self) -> None:
        self.team: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.league: dict[str, float] = defaultdict(float)
        self.last_league: dict[str, float] = {}

    def add(self, team: str, terms: Mapping[str, float]) -> None:
        pairs = list(RATE_STATS.values()) + [("fg3m", "fg3a"), ("d_fg3m", "d_fg3a"), ("ftm", "fta")]
        for num, den in pairs:
            a, b = terms.get(num, float("nan")), terms.get(den, float("nan"))
            if np.isfinite(a) and np.isfinite(b) and b > 0:
                self.team[team][num + "|" + den] += a
                self.team[team][den + "|" + num] += b
                self.league[num + "|" + den] += a
                self.league[den + "|" + num] += b

    def new_season(self) -> None:
        self.last_league = {k: v for k, v in self.league.items()} if self.league else self.last_league
        self.team.clear()
        self.league = defaultdict(float)

    def league_rate(self, num: str, den: str) -> float:
        for src in (self.league, self.last_league):
            d = src.get(den + "|" + num, 0.0)
            if d > 0:
                return src.get(num + "|" + den, 0.0) / d
        return float("nan")

    def rate(self, team: str, num: str, den: str, m: float | None = None) -> float:
        prior = self.league_rate(num, den)
        if not np.isfinite(prior):
            return float("nan")
        t = self.team.get(team, {})
        n, d = t.get(num + "|" + den, 0.0), t.get(den + "|" + num, 0.0)
        games = t.get("o_games|o_poss", 0.0) or 0.0
        if d <= 0 and games > 0:  # the team has played but this stat was never valid: unavailable
            return float("nan")
        if m is None:  # STAT_SHRINK_GAMES games of league-average denominator
            m = STAT_SHRINK_GAMES * self._league_per_game(num, den)
        if d + m <= 0:
            return float("nan")
        return eb_rate(n, d, prior, m)

    def _league_per_game(self, num: str, den: str) -> float:
        for src in (self.league, self.last_league):
            games = src.get("o_games|o_poss", 0.0)
            if games > 0:
                return src.get(den + "|" + num, 0.0) / games
        return 1.0

    def games(self, team: str) -> float:
        return self.team.get(team, {}).get("o_games|o_poss", 0.0)


# ------------------------------------------------------------------ input loading (outcome-free + one guarded join)


def assert_prior_frame(frame: pd.DataFrame, name: str) -> None:
    if "season_year" in frame and len(frame) and int(frame["season_year"].max()) > lc.MAX_PRIOR_SEASON_YEAR:
        raise lc.CurrentSeasonOutcomeError(f"{name} holds a season_year above {lc.MAX_PRIOR_SEASON_YEAR}")
    if "et_date" in frame and len(frame) and str(frame["et_date"].max()) >= lc.OUTCOME_DATE_CUTOFF_ET:
        raise lc.CurrentSeasonOutcomeError(f"{name} holds an ET date on/after {lc.OUTCOME_DATE_CUTOFF_ET}")


def past_game_scores(team_games: pd.DataFrame) -> tuple[dict[str, tuple[int, int]], dict[str, Any]]:
    """Final scores of past games (feature history) through the single guarded join."""
    home = team_games[team_games["home_away"] == "home"][["event_id", "season_year", "et_date"]]
    rows = home.drop_duplicates("event_id").to_dict("records")
    scoreboard = (r for r in lc.load_jsonl(SCOREBOARD))
    joined, audit = lc.join_outcomes(rows, scoreboard)
    return {str(r["event_id"]): (int(r["home_score"]), int(r["away_score"])) for r in joined}, audit


def load_inputs() -> dict[str, Any]:
    cohort = pd.read_parquet(BASE / "cohort.parquet")
    team_games = pd.read_parquet(BASE / "team_games.parquet")
    player_games = pd.read_parquet(BASE / "player_games.parquet")
    served = pd.read_parquet(BASE / "served_rows.parquet", columns=["event_id", "v9_est_possessions"])
    for name, frame in (("cohort", cohort), ("team_games", team_games), ("player_games", player_games)):
        assert_prior_frame(frame, name)
    return {"cohort": cohort, "team_games": team_games, "player_games": player_games, "served": served}


def clean_team_games(team_games: pd.DataFrame) -> pd.DataFrame:
    """Regular season and play-in only; invalid box fields set to NaN (T2 decision D6)."""
    tg = team_games[team_games["season_type"].isin(["regular-season", "play-in-season"])].copy()
    box_cols = ["fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "orb", "drb", "tov", "stl", "blk", "pf"]
    invalid = (tg["box_source"] == "player_sum") | (tg["fga"] <= 0)
    tg.loc[invalid, box_cols] = np.nan
    tov_bad = tg["season_year"].isin(TOV_INVALID_SEASONS)
    tg.loc[tov_bad, ["tov", "stl", "blk", "pf"]] = np.nan
    tov = tg["tov"].where(~tov_bad, TOV_IMPUTE)
    tg["poss_lab"] = tg["fga"] - tg["orb"] + tov + 0.44 * tg["fta"]
    no_pbp = ~tg["has_pbp"].astype(bool)
    tg.loc[
        no_pbp,
        [
            "rim_fga",
            "rim_fgm",
            "mid_fga",
            "mid_fgm",
            "three_fga",
            "three_fgm",
            "ng_pts",
            "ng_poss",
            "clutch_pts",
        ],
    ] = np.nan
    return tg


# ------------------------------------------------------------------ roster helpers


class RosterState:
    def __init__(self, player_games: pd.DataFrame) -> None:
        pg = player_games[player_games["minutes"].fillna(0) > 0]
        self.by_team_season: dict[tuple[str, int], set[str]] = defaultdict(set)
        for (team, season), grp in pg.groupby(["team_id", "season_year"]):
            self.by_team_season[(str(team), int(season))] = set(grp["player_id"].astype(str))
        self.by_event: dict[str, dict[str, list[tuple[str, float]]]] = defaultdict(lambda: defaultdict(list))
        for row in pg[["event_id", "team_id", "player_id", "minutes"]].itertuples(index=False):
            self.by_event[str(row.event_id)][str(row.team_id)].append(
                (str(row.player_id), float(row.minutes))
            )
        self.history: dict[str, deque] = defaultdict(lambda: deque(maxlen=20))
        self.season_minutes: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.first_seen: dict[str, dict[str, int]] = defaultdict(dict)
        self.game_no: dict[str, int] = defaultdict(int)
        self.season = 0

    def new_season(self, season: int) -> None:
        self.season = season
        self.history.clear()
        self.season_minutes.clear()
        self.first_seen.clear()
        self.game_no.clear()

    def returning_share(self, team: str) -> float:
        total, ret = self.season_minutes.get(team, [0.0, 0.0])
        return ret / total if total > 0 else float("nan")

    def features(self, team: str) -> dict[str, float]:
        hist = list(self.history.get(team, []))
        out = {"ret_share": self.returning_share(team), "hhi_change": float("nan"), "new_share": float("nan")}
        if hist:
            last10 = hist[-10:]
            out["hhi_change"] = _hhi(last10) - _hhi(hist[-20:-10]) if len(hist) > 10 else 0.0
            g0 = self.game_no[team] - len(last10) + 1
            prev = self.by_team_season.get((team, self.season - 1), set())
            mins = defaultdict(float)
            for game in last10:
                for pid, m in game:
                    mins[pid] += m
            tot = sum(mins.values())
            new = sum(
                m for pid, m in mins.items() if pid not in prev and self.first_seen[team].get(pid, 0) >= g0
            )
            out["new_share"] = new / tot if tot > 0 else float("nan")
        return out

    def availability(self, team: str, listed: Sequence[Sequence[Any]] | None) -> tuple[float, float]:
        """N11: Out starters (top-5 minutes over the last 10 games) and status-weighted minutes share lost.

        ``listed`` = [(player_id, p_miss, status)] from reports at or before tip - 60 min; None = no report.
        """
        if listed is None:
            return float("nan"), float("nan")
        mins: dict[str, float] = defaultdict(float)
        for game in list(self.history.get(team, []))[-10:]:
            for pid, m in game:
                mins[pid] += m
        tot = sum(mins.values())
        if tot <= 0:
            return float("nan"), float("nan")
        starters = set(sorted(mins, key=lambda k: -mins[k])[:5])
        out = sum(1.0 for pid, _, status in listed if status == "Out" and pid in starters)
        lost = sum(float(p) * mins.get(pid, 0.0) for pid, p, _ in listed) / tot
        return out, lost

    def update(self, event_id: str, team: str) -> None:
        rows = self.by_event.get(event_id, {}).get(team, [])
        if not rows:
            return
        self.game_no[team] += 1
        prev = self.by_team_season.get((team, self.season - 1), set())
        for pid, m in rows:
            self.first_seen[team].setdefault(pid, self.game_no[team])
            self.season_minutes[team][0] += m
            if pid in prev:
                self.season_minutes[team][1] += m
        self.history[team].append(rows)


def _hhi(games: Sequence[Sequence[tuple[str, float]]]) -> float:
    mins: dict[str, float] = defaultdict(float)
    for game in games:
        for pid, m in game:
            mins[pid] += m
    tot = sum(mins.values())
    return float(sum((m / tot) ** 2 for m in mins.values())) if tot > 0 else float("nan")


# ------------------------------------------------------------------ the library builder


def all_star_break_starts(dates_by_season: Mapping[int, Sequence[str]]) -> dict[int, str]:
    """Per season, the first game date after the longest 3-10 day gap starting Feb 1 .. Mar 10 (schedule)."""
    out = {}
    for season, dates in dates_by_season.items():
        days = sorted({date.fromisoformat(d) for d in dates})
        best = None
        for a, b in pairwise(days):
            gap = (b - a).days
            in_window = 3 <= gap <= 10 and date(a.year, 2, 1) <= a <= date(a.year, 3, 10)
            if in_window and (best is None or gap > best[0]):
                best = (gap, b)
        if best:
            out[season] = best[1].isoformat()
    return out


def build_library(
    inputs: Mapping[str, Any],
    scores: Mapping[str, tuple[int, int]],
    injury: Mapping[str, Mapping[str, float]] | None = None,
) -> pd.DataFrame:
    cohort = inputs["cohort"].copy()
    tg = clean_team_games(inputs["team_games"])
    roster = RosterState(inputs["player_games"])
    served_poss = dict(
        zip(inputs["served"]["event_id"].astype(str), inputs["served"]["v9_est_possessions"], strict=False)
    )
    by_event = {eid: grp for eid, grp in tg.groupby("event_id")}
    games = []  # one record per regular-season game (home perspective)
    for eid, grp in by_event.items():
        if len(grp) != 2 or set(grp["home_away"]) != {"home", "away"}:
            continue
        h = grp[grp["home_away"] == "home"].iloc[0].to_dict()
        a = grp[grp["home_away"] == "away"].iloc[0].to_dict()
        games.append(
            {
                "event_id": str(eid),
                "et_date": h["et_date"],
                "season_year": int(h["season_year"]),
                "home": str(h["team_id"]),
                "away": str(a["team_id"]),
                "h": h,
                "a": a,
                "officials": h.get("officials"),
            }
        )
    cohort_ids = set(cohort["event_id"].astype(str))
    cohort_meta = {str(r["event_id"]): r for r in cohort.to_dict("records")}
    known = {g["event_id"] for g in games}
    for eid in cohort_ids - known:  # cohort games without a team_games pair still need feature rows
        r = cohort_meta[eid]
        games.append(
            {
                "event_id": eid,
                "et_date": r["et_date"],
                "season_year": int(r["season_year"]),
                "home": str(r["home_team_id"]),
                "away": str(r["away_team_id"]),
                "h": None,
                "a": None,
                "officials": None,
            }
        )
    games = [g for g in games if g["home"] in TIDX and g["away"] in TIDX]
    games.sort(key=lambda g: (g["et_date"], g["event_id"]))
    by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dates_by_season: dict[int, list[str]] = defaultdict(list)
    for g in games:
        by_date[g["et_date"]].append(g)
        dates_by_season[g["season_year"]].append(g["et_date"])
    asb = all_star_break_starts(dates_by_season)
    openers = {s: min(d) for s, d in dates_by_season.items()}

    eff = {
        **{f"V1_l{lam}": eff_engine(lam, B0["k"], B0["retention"], "flat") for lam in GRIDS["V1"]["lambda"]},
        **{
            f"V2_h{hl}": eff_engine(B0["lambda"], B0["k"], B0["retention"], hl)
            for hl in GRIDS["V2"]["half_life_games"]
            if hl != "flat"
        },
        **{
            f"V4_k{k}": eff_engine(B0["lambda"], k, B0["retention"], "flat")
            for k in GRIDS["V4"]["k"]
            if k != B0["k"]
        },
        **{
            f"V9_r{r}": eff_engine(B0["lambda"], B0["k"], r, "flat", use_share=True)
            for r in GRIDS["V9"]["retention"]
        },
    }
    eff_alias = {"b0": "V1_l10", "V2_hflat": "V1_l10", "V4_k10": "V1_l10"}
    net = {m: net_engine() for m in GRIDS["V3"]["margin"]}
    box = BoxState()
    pace_last: dict[str, float] = {}
    home_res: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    ref_hist: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])  # n_res, sum_res, n, sum_fta
    ref_foul: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    ref_league = [0.0, 0.0]
    last_game: dict[str, dict[str, Any]] = {}
    recent_dates: dict[str, deque] = defaultdict(lambda: deque(maxlen=4))
    road_run: dict[str, int] = defaultdict(int)
    standings: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    last_meeting: dict[frozenset, tuple[str, int]] = {}
    lines = {str(r["event_id"]): r for r in cohort.to_dict("records")}
    current_season = None
    out_rows: list[dict[str, Any]] = []

    for day in sorted(by_date):
        day_games = by_date[day]
        season = day_games[0]["season_year"]
        ordinal = date.fromisoformat(day).toordinal()
        if season != current_season:
            if current_season is not None:
                for eng in (*eff.values(), *net.values()):
                    eng.new_season()
                pace_last = {t: box.rate(t, "o_poss", "o_games") for t in TEAMS}
                box.new_season()
                standings.clear()
                road_run.clear()
            roster.new_season(season)
            current_season = season
        for eng in eff.values():
            eng.decay_to(ordinal)
        shares = {t: roster.returning_share(t) for t in TEAMS}
        shares = {t: (v if np.isfinite(v) else DEFAULT_RETURNING_SHARE) for t, v in shares.items()}
        thetas = {name: eng.solve(shares) for name, eng in eff.items()}
        net_theta = {m: eng.solve({}) for m, eng in net.items()}
        ranks = _standing_ranks(standings, season)
        pre_preds: dict[str, dict[str, float]] = {}
        # ---- score every game of the day from state strictly before the day
        for g in day_games:
            home, away, eid = g["home"], g["away"], g["event_id"]
            pace = {t: box.rate(t, "o_poss", "o_games") for t in (home, away)}
            for t in (home, away):
                if not np.isfinite(pace[t]):
                    pace[t] = pace_last.get(t, 100.0) if np.isfinite(pace_last.get(t, np.nan)) else 100.0
            poss_mean = (pace[home] + pace[away]) / 2.0
            row: dict[str, Any] = {
                "event_id": eid,
                "season_year": season,
                "et_date": day,
                "home_team_id": home,
                "away_team_id": away,
                "days_from_opener": (ordinal - date.fromisoformat(openers[season]).toordinal()),
            }
            for name, theta in thetas.items():
                oh, oa = eff_ratings(theta, home, away)
                row[f"{name}__pmargin"] = poss_mean * (oh - oa) / 100.0
                row[f"{name}__ptotal"] = poss_mean * (oh + oa) / 100.0
            for alias, src in eff_alias.items():
                row[f"{alias}__pmargin"], row[f"{alias}__ptotal"] = (
                    row[f"{src}__pmargin"],
                    row[f"{src}__ptotal"],
                )
            oh, oa = eff_ratings(thetas["V1_l10"], home, away)
            harm = 2.0 / (1.0 / pace[home] + 1.0 / pace[away])
            sp = served_poss.get(eid, float("nan"))
            row["V6_mean__ptotal"] = row["b0__ptotal"]
            row["V6_harmonic__ptotal"] = harm * (oh + oa) / 100.0
            row["V6_served__ptotal"] = sp * (oh + oa) / 100.0 if np.isfinite(sp) else float("nan")
            for m, theta in net_theta.items():
                row[f"V3_{m}__pmargin"] = theta[TIDX[home]] - theta[TIDX[away]] + theta[-1]
            for k in GRIDS["V5"]["k"]:
                s, n = home_res[home]
                row[f"V5_k{k}__home_edge"] = s / (n + k)
            # schedule (V8, N7, N8)
            sched = {}
            for side, t in (("h", home), ("a", away)):
                prev = last_game.get(t)
                rest = None if prev is None or prev["season"] != season else (ordinal - prev["ordinal"] - 1)
                dq = [d for d in recent_dates[t] if ordinal - d <= 5]
                in4 = sum(1 for d in dq if ordinal - d <= 3) + 1
                in6 = len(dq) + 1
                is_home = side == "h"
                trip = road_run[t] + 1 if not is_home else 0
                loc_prev = prev["loc"] if prev is not None and prev["season"] == season else t
                sched[side] = {
                    "rest": rest,
                    "b2b": 1.0 if rest == 0 else 0.0,
                    "in4": float(in4 >= 3),
                    "in6": float(in6 >= 4),
                    "trip": float(trip),
                    "first_home": float(is_home and road_run[t] >= 2),
                    "tz_shift": abs(TZ_OFFSET[home] - TZ_OFFSET[loc_prev]),
                    "altitude": float(home in ALTITUDE and t != home),
                }
                for b in (0, 1, 2):
                    row[f"V8__{side}_rest{b}"] = float(rest_bucket(rest) == b)
                row[f"V8__{side}_3in4"] = sched[side]["in4"]
                row[f"V8__{side}_4in6"] = sched[side]["in6"]
                row[f"V8__{side}_trip_idx"] = sched[side]["trip"]
                row[f"N7__{side}_tz_shift"] = float(sched[side]["tz_shift"])
                row[f"N7__{side}_road_run"] = sched[side]["trip"]
            row["N7__a_altitude"] = sched["a"]["altitude"]
            rest_h = rest_bucket(sched["h"]["rest"])
            rest_a = rest_bucket(sched["a"]["rest"])
            row["b0__rest_diff"] = float(rest_h - rest_a)
            row["b0__home_b2b"], row["b0__away_b2b"] = sched["h"]["b2b"], sched["a"]["b2b"]
            diff = rest_h - rest_a
            for lab, cond in (
                ("le_m2", diff <= -2),
                ("m1", diff == -1),
                ("p1", diff == 1),
                ("ge_p2", diff >= 2),
            ):
                row[f"N8__restadv_{lab}"] = float(cond)
            meet = last_meeting.get(frozenset((home, away)))
            for side, t in (("h", home), ("a", away)):
                row[f"N8__{side}_revenge"] = float(meet is not None and meet[0] != t and meet[1] >= 15)
            post = season in asb and day >= asb[season]
            row["N8__post_asb"] = float(post)
            for side, t in (("h", home), ("a", away)):
                info = ranks.get(t, {})
                clinched = float(post and info.get("clinched", False))
                elim = float(post and info.get("eliminated", False))
                row[f"N8__{side}_clinched"] = clinched
                row[f"N8__{side}_eliminated"] = elim
                row[f"N8__{side}_load_mgmt"] = float(post and (clinched or elim))
                row[f"N8__{side}_tank"] = float(post and info.get("bottom5", False))
                row[f"N8__{side}_first_home"] = sched[side]["first_home"]
            # box rates (V7, N1-N6)
            for side, t in (("h", home), ("a", away)):
                for m3 in GRIDS["V7"]["m3"]:
                    row[f"V7__{side}_3p_off_m{m3}"] = box.rate(t, "fg3m", "fg3a", m3)
                    row[f"V7__{side}_3p_def_m{m3}"] = box.rate(t, "d_fg3m", "d_fg3a", m3)
                for mft in GRIDS["V7"]["mft"]:
                    row[f"V7__{side}_ft_m{mft}"] = box.rate(t, "ftm", "fta", mft)
                for grp_name, stats in (
                    ("N1", ("efg", "tovp", "orbp", "ftr")),
                    ("N2", ("d_efg", "d_tovp", "d_orbp", "d_ftr")),
                    ("N3", ("rim_share", "mid_share", "three_share", "d_rim_fgp", "blk_rate")),
                    ("N4", ("stl_rate", "d_tovp", "foul_rate", "d_fta_rate")),
                ):
                    for st in stats:
                        num, den = RATE_STATS[st]
                        row[f"{grp_name}__{side}_{st}"] = box.rate(t, num, den)
                row[f"N6__{side}_ng_net"] = box.rate(t, "ng_diff", "ng_poss")
                row[f"N6__{side}_clutch_net"] = box.rate(t, "clutch_diff", "o_games")
                w, losses = standings.get(t, [0, 0])
                pts_for, pts_against, close_w, close_n = _luck_terms(box, t)
                row[f"N6__{side}_pyth_luck"] = _pyth_luck(w, losses, pts_for, pts_against)
                row[f"N6__{side}_close_luck"] = (close_w - close_n / 2.0) / (close_n + 10.0)
            ph, pa = pace[home], pace[away]
            row["N5__pace_absdiff"] = abs(ph - pa)
            row["N5__slow_share"] = min(ph, pa) / (ph + pa)
            row["N5__pace_x_net"] = poss_mean * ((oh - oa) / 100.0)
            row["N5__pace_x_sum"] = poss_mean * ((oh + oa) / 100.0)
            # roster (N9, N10)
            for side, t in (("h", home), ("a", away)):
                feats = roster.features(t)
                row[f"N9__{side}_ret_share"] = feats["ret_share"]
                row[f"N9__{side}_hhi_change"] = feats["hhi_change"]
                row[f"N9__{side}_new_share"] = feats["new_share"]
            early = row["days_from_opener"] <= EARLY_WINDOW_DAYS
            last = eff["V1_l10"].last_final
            for side, t in (("h", home), ("a", away)):
                share = shares[t]
                prior_net = 0.4 * (last[TIDX[t]] - last[30 + TIDX[t]]) * share
                row[f"N10__{side}_prior_net"] = prior_net if early else 0.0
            row["N10__early"] = float(early)
            # referees (N12, PIT_UNVERIFIED: same-game officials)
            refs = [r for r in str(g.get("officials") or "").split("|") if r]
            lg_fta = ref_league[1] / ref_league[0] if ref_league[0] > 0 else float("nan")
            res_vals, fta_vals, foul_vals = [], [], []
            for r in refs:
                n_res, s_res, n, s_fta = ref_hist[r]
                res_vals.append(s_res / (n_res + REF_SHRINK_GAMES))
                if np.isfinite(lg_fta):
                    fta_vals.append((s_fta - n * lg_fta) / (n + REF_SHRINK_GAMES))
                fn, fs = ref_foul[r]
                foul_vals.append(fs / (fn + REF_SHRINK_GAMES))
            row["N12__crew_total_res"] = float(np.mean(res_vals)) if res_vals else float("nan")
            row["N12__crew_fta"] = float(np.mean(fta_vals)) if fta_vals else float("nan")
            row["N12__crew_home_foul"] = float(np.mean(foul_vals)) if foul_vals else float("nan")
            if injury is not None:
                listed = injury.get(eid)
                for side, t in (("h", home), ("a", away)):
                    feats = roster.availability(t, listed.get(t, []) if listed else None)
                    row[f"N11__{side}_starters_out"] = feats[0]
                    row[f"N11__{side}_min_share_lost"] = feats[1]
            pre_preds[eid] = {
                "b0": row["b0__pmargin"],
                **{m: row[f"V3_{m}__pmargin"] for m in GRIDS["V3"]["margin"]},
            }
            if eid in cohort_ids:
                out_rows.append(row)
        # ---- then update state with the day's games (past facts only from here on)
        for g in day_games:
            home, away, eid = g["home"], g["away"], g["event_id"]
            for t, loc in ((home, home), (away, home)):
                last_game[t] = {"ordinal": ordinal, "season": season, "loc": loc}
                recent_dates[t].append(ordinal)
            road_run[home] = 0
            road_run[away] += 1
            roster.update(eid, home)
            roster.update(eid, away)
            sc = scores.get(eid)
            h, a = g["h"], g["a"]
            if sc is None:
                continue
            hs, as_ = sc
            margin = hs - as_
            standings[home][0 if margin > 0 else 1] += 1
            standings[away][0 if margin < 0 else 1] += 1
            last_meeting[frozenset((home, away))] = (home if margin > 0 else away, abs(margin))
            pre = pre_preds[eid]
            home_res[home][0] += margin - pre["b0"]
            home_res[home][1] += 1.0
            if h is None or a is None:
                continue
            valid = [
                float(v)
                for v in (h.get("poss_lab"), a.get("poss_lab"))
                if v is not None and np.isfinite(v) and v > 0
            ]
            poss = (
                float(np.mean(valid))
                if valid
                else float(np.nan_to_num(pace_last.get(home, 100.0), nan=100.0))
            )
            for eng in eff.values():
                idx, vals = eff_obs(home, away, True)
                eng.add(idx, vals, 100.0 * hs / poss, [TIDX[home], 30 + TIDX[away]])
                idx, vals = eff_obs(away, home, False)
                eng.add(idx, vals, 100.0 * as_ / poss, [TIDX[away], 30 + TIDX[home]])
            gt = None
            if np.isfinite(h.get("ng_pts", np.nan)) and np.isfinite(a.get("ng_pts", np.nan)):
                gt = float(h["ng_pts"] - a["ng_pts"])
            for m, eng in net.items():
                y = transform_margin(margin, m, pre[m], gt)
                eng.add([TIDX[home], TIDX[away], 30, 31], [1.0, -1.0, 0.0, 1.0], y, [TIDX[home], TIDX[away]])
            hrow = {**h, "pts": hs}
            arow = {**a, "pts": as_}
            box.add(home, {**team_game_terms(hrow, arow), "pts_for": hs, "pts_against": as_})
            box.add(away, {**team_game_terms(arow, hrow), "pts_for": as_, "pts_against": hs})
            _luck_add(box, home, hs, as_)
            _luck_add(box, away, as_, hs)
            refs = [r for r in str(g.get("officials") or "").split("|") if r]
            fta_game = (h.get("fta") or np.nan) + (a.get("fta") or np.nan)
            fta_rate = 100.0 * fta_game / poss if np.isfinite(fta_game) else float("nan")
            line = lines.get(eid)
            for r in refs:
                if line is not None:
                    ref_hist[r][0] += 1.0
                    ref_hist[r][1] += (hs + as_) - float(line["line_total"])
                if np.isfinite(fta_rate):
                    ref_hist[r][2] += 1.0
                    ref_hist[r][3] += fta_rate
                hpf, apf = h.get("pf"), a.get("pf")
                if hpf is not None and apf is not None and np.isfinite(hpf) and np.isfinite(apf):
                    ref_foul[r][0] += 1.0
                    ref_foul[r][1] += float(hpf - apf)
            if np.isfinite(fta_rate):
                ref_league[0] += 1.0
                ref_league[1] += fta_rate
    lib = pd.DataFrame(out_rows)
    leaked = OUTCOME_COLUMNS & set(lib.columns)
    if leaked:
        raise AssertionError(f"outcome columns in the library: {sorted(leaked)}")
    return lib.sort_values(["et_date", "event_id"]).reset_index(drop=True)


def _luck_add(box: BoxState, team: str, pf: int, pa: int) -> None:
    t = box.team[team]
    t["luck|pf"] += pf
    t["luck|pa"] += pa
    if abs(pf - pa) <= 5:
        t["luck|close_n"] += 1
        t["luck|close_w"] += 1 if pf > pa else 0


def _luck_terms(box: BoxState, team: str) -> tuple[float, float, float, float]:
    t = box.team.get(team, {})
    return (
        t.get("luck|pf", 0.0),
        t.get("luck|pa", 0.0),
        t.get("luck|close_w", 0.0),
        t.get("luck|close_n", 0.0),
    )


def _pyth_luck(wins: int, losses: int, pf: float, pa: float) -> float:
    n = wins + losses
    if n == 0 or pf <= 0 or pa <= 0:
        return 0.0
    exp = pf**14 / (pf**14 + pa**14)
    return (wins - n * exp) / (n + 10.0)


def _standing_ranks(standings: Mapping[str, Sequence[int]], season: int) -> dict[str, dict[str, Any]]:
    """PROXY clinch / elimination by conference from past results; schedule length 82 (72 in 2020-21)."""
    if not standings:
        return {}
    total = 72 if season == 2021 else 82
    seeds_in = 10 if season >= 2021 else 8
    out: dict[str, dict[str, Any]] = {}
    league = sorted(TEAMS, key=lambda t: _pct(standings.get(t, (0, 0))))
    bottom5 = set(league[:5])
    for conf in (EAST, frozenset(TEAMS) - EAST):
        teams = sorted(conf, key=lambda t: -standings.get(t, (0, 0))[0])
        wins = {t: standings.get(t, (0, 0))[0] for t in teams}
        maxw = {t: wins[t] + max(0, total - sum(standings.get(t, (0, 0)))) for t in teams}
        cut_w = sorted(wins.values(), reverse=True)[seeds_in - 1]
        out_max = sorted(maxw.values(), reverse=True)[seeds_in] if len(teams) > seeds_in else 0
        for t in teams:
            out[t] = {"eliminated": maxw[t] < cut_w, "clinched": wins[t] > out_max, "bottom5": t in bottom5}
    return out


def _pct(rec: Sequence[int]) -> float:
    n = rec[0] + rec[1]
    return rec[0] / n if n else 0.5


# ------------------------------------------------------------------ manifest + CLI


GROUP_ORDER = [
    "b0",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
    "V7",
    "V8",
    "V9",
    "V10",
    "N1",
    "N2",
    "N3",
    "N4",
    "N5",
    "N6",
    "N7",
    "N8",
    "N9",
    "N10",
    "N11",
    "N12",
]


def group_of(column: str) -> str | None:
    if "__" not in column:
        return None
    return column.split("__")[0].split("_")[0]


def coverage(lib: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    seasons = sorted(lib["season_year"].unique())
    for grp in GROUP_ORDER:
        cols = [c for c in lib.columns if group_of(c) == grp]
        if not cols:
            continue
        per = {int(s): float(lib.loc[lib.season_year == s, cols].notna().all(axis=1).mean()) for s in seasons}
        passing = [s for s, v in per.items() if v >= 0.9]
        decision = (
            "all seasons"
            if len(passing) == len(per)
            else (f"restricted to seasons {passing}" if len(passing) >= 3 else "dropped (coverage)")
        )
        out[grp] = {
            "columns": len(cols),
            "non_null_share_per_season": per,
            "passing_seasons": passing,
            "decision": decision,
        }
    return out


RULE_PATH = Path(__file__).resolve().parent / "rule_feature_lab_261127.json"
SHA_PATH = Path(__file__).resolve().parent / "rule_feature_lab_261127.sha256"
B0_COLS = {
    "spread": ["b0__pmargin", "b0__rest_diff", "b0__home_b2b", "b0__away_b2b"],
    "total": ["b0__ptotal", "b0__home_b2b", "b0__away_b2b"],
}
PRED_COL = {"spread": "pmargin", "total": "ptotal"}
PRIOR_READS = {
    "V1": ["G1 v9 baseline (Elo ratings; worse than the close)", "player-v10 G1 RAPM ridge (FAIL)"],
    "V2": ["V91 ablation B5 rolling baseline (kept)"],
    "V3": ["V91 ablation B1 OT sample (dropped)"],
    "V4": ["G1 v9 baseline (early-season Elo weight)"],
    "V5": ["v9 hand-set HCA 1.75 (undocumented history)"],
    "V6": ["V91 ablation pace term 0.55 pts per possession"],
    "V8": ["V91 ablation B6 fitted b2b / 3-in-4 (kept for totals): charged for totals"],
    "V9": ["v9 offseason retention 0.4 (undocumented history)"],
    "V10": [
        "v92_total_shrink (fit 2025-11-03 .. 2026-02-22, inside the holdout)",
        "ML margin-weight refit (worse)",
    ],
    "N11": ["x3p ablation v2 (no arm beat zero)", "player-v10 G1 with availability (FAIL)"],
}
JOINT_GROUPS = ["V5", "V7", "V8", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9", "N10", "N12"]


def _group_cols(columns: Sequence[str], prefix: str) -> list[str]:
    return [c for c in columns if c.startswith(prefix + "__")]


def _rating_options(fam: str) -> dict[str, str]:
    if fam == "V3":
        return {m: f"V3_{m}" for m in GRIDS["V3"]["margin"]}
    if fam == "V6":
        return {b: f"V6_{b}" for b in GRIDS["V6"]["blend"]}
    key = {"V1": "lambda", "V2": "half_life_games", "V4": "k", "V9": "retention"}[fam]
    tag = {"V1": "l", "V2": "h", "V4": "k", "V9": "r"}[fam]
    return {f"{tag}{v}": f"{fam}_{tag}{v}" for v in GRIDS[fam][key]}


def _additive_options(fam: str, columns: Sequence[str]) -> dict[str, list[str]]:
    if fam == "V5":
        return {f"k{k}": [f"V5_k{k}__home_edge"] for k in GRIDS["V5"]["k"]}
    if fam == "V7":
        return {
            f"m3_{m3}_mft_{mft}": [
                f"V7__{s}_{st}" for s in ("h", "a") for st in (f"3p_off_m{m3}", f"3p_def_m{m3}", f"ft_m{mft}")
            ]
            for m3 in GRIDS["V7"]["m3"]
            for mft in GRIDS["V7"]["mft"]
        }
    return {"buckets": _group_cols(columns, "V8")}


def candidate_specs(columns: Sequence[str], cov: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every screened candidate with its exact option grid (columns), primary metric and row restrictions."""
    specs: list[dict[str, Any]] = []

    def seasons(groups: Iterable[str]) -> list[int] | None:
        sets = [
            set(cov[g]["passing_seasons"]) for g in groups if g in cov and cov[g]["decision"] != "all seasons"
        ]
        return sorted(set.intersection(*sets)) if sets else None

    def add(target, market, family, kind, options, primary, groups, subset=None):
        specs.append(
            {
                "id": f"{target}|{market}|{family}",
                "target": target,
                "market": market,
                "family": family,
                "kind": kind,
                "options": options,
                "primary": primary,
                "subset": subset,
                "seasons": seasons(groups),
                "prior_reads_charged": PRIOR_READS.get(family, []),
                "pit_unverified": family == "N12",
            }
        )

    for target in ("a", "b"):
        primary = "mae" if target == "a" else "mse"
        for fam in ("V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9"):
            for market in ("spread", "total"):
                if (fam in ("V3", "V5") and market == "total") or (fam == "V6" and market == "spread"):
                    continue
                if fam in ("V1", "V2", "V3", "V4", "V6", "V9"):
                    col, rest = PRED_COL[market], B0_COLS[market][1:]
                    options = {
                        k: (
                            {"cols": [f"{v}__{col}", *rest]}
                            if target == "a"
                            else {"gap_cols": [f"{v}__{col}"]}
                        )
                        for k, v in _rating_options(fam).items()
                    }
                else:
                    options = {
                        k: ({"cols": [*B0_COLS[market], *v]} if target == "a" else {"cols": v})
                        for k, v in _additive_options(fam, columns).items()
                    }
                add(target, market, fam, "ladder", options, primary, [fam, "b0"])
        if target == "a":
            for market in ("cover", "over", "moneyline"):
                options = {m: {"method": m} for m in GRIDS["V10"]["method"]}
                add("a", market, "V10", "calibration", options, "brier", ["b0"])
        for grp in ("N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9", "N10", "N11", "N12"):
            cols = _group_cols(columns, grp)
            for market in ("spread", "total"):
                options = {"group": {"cols": [*B0_COLS[market], *cols]} if target == "a" else {"cols": cols}}
                subset = "early" if grp == "N10" else None
                add(target, market, grp, "new", options, primary, [grp, "b0"], subset=subset)
        for market in ("spread", "total"):
            reps = ["V1_l3", "V2_h20", "V4_k20", "V9_r0.4", "V3_gt" if market == "spread" else "V6_harmonic"]
            extra = [
                "V5_k82__home_edge",
                *[c for c in _group_cols(columns, "V7") if "m750" in c or "m300" in c],
            ]
            for g in JOINT_GROUPS[2:]:
                extra += _group_cols(columns, g)
            col = PRED_COL[market]
            if target == "a":
                design = {"cols": [*B0_COLS[market], *[f"{r}__{col}" for r in reps], *extra]}
            else:
                design = {"cols": extra, "gap_cols": [f"b0__{col}", *[f"{r}__{col}" for r in reps]]}
            for fam, est in (("J1", "ridge"), ("J2", "hgb")):
                options = {"all": {**design, "estimator": est}}
                add(target, market, fam, "joint", options, primary, [*JOINT_GROUPS, "b0"])
        if target == "a":
            for fam, est in (("J1", "ridge"), ("J2", "hgb")):
                options = {"all": {"from": f"a|spread|{fam}", "estimator": est}}
                add("a", "moneyline", fam, "joint_coherent_ml", options, "brier", [*JOINT_GROUPS, "b0"])
    return specs


def build_rule() -> dict[str, Any]:
    base = json.loads((OUT / "base_manifest.json").read_text(encoding="utf-8"))
    lib_manifest = json.loads((OUT / "library_manifest.json").read_text(encoding="utf-8"))
    specs = candidate_specs(lib_manifest["columns"], lib_manifest["coverage"])
    k_a = sum(1 for s in specs if s["target"] == "a")
    k_b = sum(1 for s in specs if s["target"] == "b")
    statement = (
        "OPERATOR HARD RULE (2026-11-27): no outcome of any 2026-27 game (ESPN season_year 2027, or ET date on "
        "or after 2026-07-01) reaches any fit, screen, holdout or outcome-based statistic. Every outcome join "
        "goes through lab_common.join_outcomes."
    )
    return {
        "id": "nba-feature-lab-rule-1",
        "task": "quick-261127-3kr T2",
        "current_season_ban": {
            **base["current_season_rule"],
            "statement": statement,
            "first_sighting_roi_2026_27": "NOT RUN (forbidden by the operator hard rule)",
        },
        "cohort": base["cohort"]["definition"],
        "cohort_n": base["cohort"]["n"],
        "split": base["split"],
        "target_a_branch": base["target_a_branch"],
        "target_a": {
            "definition": "fallback branch: full lab models (B0 + group) fit on train cohort rows, compared with "
            "served on identical served_prod rows (in_cohort, et_date >= 2024-01-29) at the archive close",
            "served": {
                "spread": "v9_model_margin (sd 14)",
                "total": "v91t_model_total; v9.2 P(over) = sigmoid(0.105 * logit(1 - Phi((L - T) / 18)))",
                "moneyline": "lr5_p_home",
            },
            "line_pricing": "archive (cohort) close for served and candidate alike; on the 13 SOURCE-MISMATCH "
            "rows served probabilities are recomputed at the archive line from the served mean",
            "validation_rows": "served_prod in_cohort rows with 2024-01-29 <= et_date < holdout_start",
            "v10_train_predictions": "deep-replay served_rows (labelled parity-FAIL) on train dates",
            "cover_probability": "Phi((pred - line) / 14) home cover; over 1 - Phi((line - pred) / 18)",
            "coherent_moneyline": "Phi(pred_margin / sd) with sd = train residual SD of the J spread model",
            "attribution": "every verdict row also reports the increment over the same-pipeline B0 (descriptive)",
        },
        "target_b": {
            "definition": "actual - close (margin - line_margin; total - line_total), all cohort rows by split",
            "baseline": "line-only: train mean residual",
            "side_rule": "bet home cover / over when pred >= threshold, away / under when pred <= -threshold; "
            "pushes excluded",
            "threshold_grid": [0.5, 1.0, 1.5, 2.0],
            "threshold_selection": "max validation taker ROI point estimate among thresholds with >= 200 bets; "
            "ties -> more bets; none with 200 -> 0.5",
            "cover_brier": "Phi(pred / 14) home cover (spread), Phi(pred / 18) over (total)",
        },
        "estimators": {
            "ridge_alpha_grid": [1, 10, 100, 1000],
            "hgb": {
                "max_depth": 3,
                "max_iter": 200,
                "learning_rate": 0.05,
                "min_samples_leaf": 200,
                "l2_regularization": 1.0,
                "random_state": 17,
            },
            "preprocessing": "z-score on train mean / SD (SD 0 -> 1); missing -> train mean plus a missing "
            "indicator",
            "gap_cols": "column minus the close line (target b rating families and joint models)",
            "option_and_alpha_selection": "best validation point estimate of the primary metric; ties -> first",
            "v10_methods": {
                "isotonic": "sklearn IsotonicRegression(out_of_bounds='clip')",
                "beta": "logistic on [ln p, -ln(1 - p)]",
                "logit_slope": "logistic on logit(p)",
            },
        },
        "primary_metrics": {
            "mae": "MAE(served) - MAE(candidate) on identical rows (target a spread / total)",
            "brier": "Brier(served) - Brier(candidate) (V10 cover / over / moneyline; coherent moneyline)",
            "mse": "MSE(line-only) - MSE(candidate) on actual - close (target b)",
        },
        "secondary_reported": [
            "RMSE delta",
            "cover / over Brier and log loss at the close",
            "OLS slope (b)",
            "side record and fee-netted ROI at the chosen threshold (b, PROXY: no capture time)",
            "per validation season",
            "first 20 days of a season",
            "b2b games",
        ],
        "n10_subset": "rows with days_from_opener <= 20 (fit and scored on that subset)",
        "groups": {
            "built": GROUP_ORDER[1:],
            "dropped_before_pin": {
                "N13": "stints NOT-BUILT in Task 1 (gate fails closed)",
                "N14": "DATA-GAP: Basketball-Reference terms unreadable, nothing fetched",
            },
            "coverage": lib_manifest["coverage"],
            "n11_mapping": lib_manifest.get("n11_injury_mapping"),
            "grids": GRIDS,
            "b0": B0,
            "definitions_proxy": {
                "V2": "half-life in team games converted to ET days at 2.1 days per team game",
                "V3_huber10": "online clip of the margin residual vs the pre-game prediction at +-10",
                "N7": "time zones from team identity; arena km DATA-GAP; neutral sites treated as the home arena",
                "N8": "clinch / elimination by conference from past results only (82 games, 72 in 2020-21); "
                "All-Star break = longest 3-10 day schedule gap starting Feb 1 .. Mar 10; trade deadline PROXY",
                "N9": "returning-minutes share from this season's games before D; first game NaN",
                "N11": "official report rows at or before tip - 60 min; P(miss) Out 1, Doubtful 0.9, "
                "Questionable 0.5, Probable 0.05; starters = top-5 minutes over the last 10 games; 2021-22 on",
                "N12": "officials of game D (post-game record, PIT_UNVERIFIED-HISTORICAL); never carries a GO alone",
                "box_2017_18": "player_sum box rows are zero (Task 1 D14) and the 2017-18 tov / stl / blk / pf "
                "keys are misaligned: set to NaN; 2017-18 possessions use tov 14.0 (PROXY)",
                "joint": "J1 / J2 use B0 + one middle-grid representative per ladder family + V5 k82 + V7 m750 / "
                "m300 + V8 + N1-N10 + N12; N11 excluded (2022+ only); rows restricted to passing seasons",
            },
        },
        "candidates": specs,
        "k": {
            "screen_target_a": k_a,
            "screen_target_b": k_b,
            "screen_total": k_a + k_b,
            "arithmetic": "a: ladder 18 + N1-N11 22 + N12 2 + joint 6 = 48; b: ladder 15 + N1-N11 22 + N12 2 + "
            "joint 4 = 43; N13 and N14 (4 per target) dropped before the pin",
            "holdout_k_h": 15,
        },
        "shortlist": "per (target, market) at most 3, ranked by validation point improvement among candidates "
        "whose plain 95% validation lower bound of the primary metric is above 0",
        "holm": "Holm-adjusted one-sided bootstrap p over the whole screen (p = (#draws <= 0 + 1) / (draws + 1))",
        "holdout": {
            "reads": "exactly one, logged in read_log.jsonl (rule sha, shortlist, timestamp) before scoring",
            "bound": "one-sided at 0.05 / 15 (two-sided percentile alpha 2 * 0.05 / 15)",
            "ablations": "drop-one-group refits of J1 per (target, market), descriptive only",
            "empty_shortlist": "read_log still gets exactly one line; holdout.json records no scores and NO-GO / "
            "NO-IMPROVEMENT verdicts",
        },
        "plumbing": {
            "permute": "outcomes permuted within ET date, 5 seeds (101..105), full refit and validation screen",
            "draws": 1000,
            "reference": "target a margin / total candidates vs the same-pipeline B0; probability candidates vs "
            "the train base rate; target b vs line-only",
            "leak_suspect": "more than 10% of candidates with a plain 95% lower bound above 0 in any seed",
        },
        "bootstrap": {"draws": lc.BOOTSTRAP_DRAWS, "seed": lc.BOOTSTRAP_SEED, "cluster": "ET date"},
        "price": lc.PINNED_PRICE,
        "no_go_conditions": [
            (
                "Target (b) is NO-GO unless a shortlisted candidate's holdout K_h-adjusted lower bound is above 0 "
                "for BOTH the MSE delta vs line-only AND the fee-netted ROI at the pinned taker cost; even then "
                "GO-PROVISIONAL, never GO."
            ),
            (
                "Target (a) is NO-IMPROVEMENT unless the holdout K_h-adjusted lower bound of the primary "
                "improvement (MAE for margin / total models, Brier for probability models) vs served is above 0."
            ),
            (
                "Never claimable: a positive point estimate, a validation-only pass, a subgroup-only pass, a pass "
                "on a re-read after any rule edit, an ALREADY-TESTED group without its prior read charged, a "
                "referee-only pass, any result whose coverage rule changed after outcomes were seen."
            ),
            (
                "Every GO is PROVISIONAL: the holdout windows were read by earlier NBA work, the close has no "
                "capture time, and no forward window exists under the current-season ban."
            ),
        ],
        "library_sha256": lib_manifest["library_sha256"],
        "library_columns": len(lib_manifest["columns"]),
    }


def write_rule() -> str:
    rule = build_rule()
    RULE_PATH.write_text(
        json.dumps(rule, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    sha = lc.canonical_sha256(rule)
    SHA_PATH.write_text(f"{sha}  rule_feature_lab_261127.json\n", encoding="utf-8")
    return sha


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["build", "rule"])
    parser.add_argument("--injury", action="store_true", help="build N11 from the held official reports")
    args = parser.parse_args(argv)
    if args.cmd == "rule":
        print(write_rule())
        return 0
    t0 = time.time()
    inputs = load_inputs()
    scores, audit = past_game_scores(clean_team_games(inputs["team_games"]))
    injury, injury_stats = None, {"verdict": "not built"}
    if args.injury:
        injury, injury_stats = build_injury_assignments(inputs["cohort"], inputs["player_games"])
    lib = build_library(inputs, scores, injury)
    assert_prior_frame(lib, "library")
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    lib.to_parquet(LIBRARY_PATH, index=False)
    manifest = {
        "task": "quick-261127-3kr T2",
        "library": str(LIBRARY_PATH.relative_to(REPO)).replace("\\", "/"),
        "library_sha256": lc.file_sha256(LIBRARY_PATH),
        "rows": len(lib),
        "rows_per_season": {int(k): int(v) for k, v in lib.groupby("season_year").size().items()},
        "columns": list(lib.columns),
        "code_sha256": {
            p: lc.file_sha256(REPO / p)
            for p in (
                "scripts/nba_research/lab_261127/features.py",
                "scripts/nba_research/lab_261127/lab_common.py",
            )
        },
        "input_sha256": {
            **{
                f"base/{n}": lc.file_sha256(BASE / n)
                for n in (
                    "cohort.parquet",
                    "team_games.parquet",
                    "player_games.parquet",
                    "served_rows.parquet",
                )
            },
            "scoreboard_index.jsonl": lc.file_sha256(SCOREBOARD),
        },
        "past_game_score_join_audit": audit,
        "n11_injury_mapping": injury_stats,
        "null_rate": {c: float(lib[c].isna().mean()) for c in lib.columns if lib[c].isna().any()},
        "coverage": coverage(lib),
        "build_seconds": round(time.time() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "library_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "rows": manifest["rows"],
                "sha": manifest["library_sha256"][:12],
                "seconds": manifest["build_seconds"],
                "audit_max": audit["max_et_date"],
            }
        )
    )
    return 0


P_MISS = {"Out": 1.0, "Doubtful": 0.9, "Questionable": 0.5, "Probable": 0.05, "Available": 0.0}
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def norm_name(name: str) -> str:
    """'Last, First' or 'First Last' -> 'first last' without punctuation or generational suffix."""
    text = str(name)
    if "," in text:
        last, _, first = text.partition(",")
        text = f"{first} {last}"
    tokens = ["".join(ch for ch in tok.lower() if ch.isalnum()) for tok in text.split()]
    return " ".join(t for t in tokens if t and t not in _SUFFIXES)


def player_name_index(event_ids: Iterable[str]) -> dict[str, str]:
    """player_id -> normalised name from held box files (research player box, then allowlisted live captures)."""
    names: dict[str, str] = {}
    with (REPO / "data/research/nba_v10/games/player_box.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            if rec.get("name"):
                names.setdefault(str(rec["player_id"]), norm_name(rec["name"]))
    live = REPO / "data/availability/nba/espn_boxscores"
    for eid in sorted(set(event_ids)):
        path = live / f"{eid}.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8")).get("payload") or {}
        for team in (payload.get("boxscore") or {}).get("players") or []:
            for block in team.get("statistics") or []:
                for ath in block.get("athletes") or []:
                    a = ath.get("athlete") or {}
                    if a.get("id") and a.get("displayName"):
                        names.setdefault(str(a["id"]), norm_name(a["displayName"]))
    return names


def build_injury_assignments(cohort: pd.DataFrame, player_games: pd.DataFrame) -> tuple[dict, dict]:
    """event_id -> team_id -> [(player_id, p_miss, status)] from official reports at or before tip - 60 min."""
    games = cohort[cohort["season_year"] >= INJURY_SEASON_MIN]
    pg = player_games[player_games["season_year"] >= INJURY_SEASON_MIN - 1]
    names = player_name_index(pg["event_id"].astype(str))
    by_team_season: dict[tuple[str, int], dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for team, season, pid in pg[["team_id", "season_year", "player_id"]].astype(str).itertuples(index=False):
        if pid in names:
            by_team_season[(team, int(season))][names[pid]].add(pid)
    name_to_id = {
        str(n).lower(): str(t) for t, n in zip(cohort["home_team_id"], cohort["home"], strict=False)
    }
    months = sorted({d[:7] for d in games["et_date"]})
    rows = [r for r in load_injury_rows(months) if str(r.get("game_date", "")) < lc.OUTCOME_DATE_CUTOFF_ET]
    by_game: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        tid = name_to_id.get(str(r.get("team", "")).lower())
        if tid is not None:
            by_game[(str(r["game_date"]), tid)].append(r)
    out: dict[str, dict[str, list[tuple[str, float, str]]]] = {}
    stats = {"games": 0, "games_with_report": 0, "rows": 0, "rows_matched": 0, "unmatched_team_names": 0}
    stats["unmatched_team_names"] = sum(
        1 for r in rows if name_to_id.get(str(r.get("team", "")).lower()) is None
    )
    for g in games.to_dict("records"):
        stats["games"] += 1
        eid, season = str(g["event_id"]), int(g["season_year"])
        per_team: dict[str, list[tuple[str, float, str]]] = {}
        seen = False
        for tid in (str(g["home_team_id"]), str(g["away_team_id"])):
            cands = by_game.get((str(g["et_date"]), tid), [])
            if cands:
                seen = True
            kept = injury_rows_before_tip(cands, str(g["event_start_utc"]))
            listed = []
            for r in kept:
                stats["rows"] += 1
                ids = by_team_season[(tid, season)].get(norm_name(r["player_name"]), set())
                if len(ids) == 1:
                    stats["rows_matched"] += 1
                    listed.append(
                        (next(iter(ids)), P_MISS.get(str(r.get("status")), 0.0), str(r.get("status")))
                    )
            per_team[tid] = listed
        if seen:
            stats["games_with_report"] += 1
            out[eid] = per_team
    stats["match_rate"] = stats["rows_matched"] / stats["rows"] if stats["rows"] else 0.0
    return out, stats


def load_injury_rows(months: Iterable[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for month in months:
        path = INJURY_ROWS / f"{month}.jsonl.gz"
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
