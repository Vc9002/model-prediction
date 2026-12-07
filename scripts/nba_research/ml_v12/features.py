"""Point-in-time feature extraction helpers for NBA Moneyline v12 research.

Combines four zero-market basketball pillars strictly before game tip/date:
  1. Sequential warm MOV-Elo ratings (`slow` K=10/HA=90/reg=0.65 & `fast` K=24/HA=70/reg=0.35)
     and multi-horizon scoring margin trends (`hl=5, 12, 30`).
  2. Opponent-adjusted matchup efficiency, pace, and Four-Factors differentials
     (`MLMatchupTracker`, extending `total_v14.models.MatchupBoxTracker`).
  3. Multi-half-life player + C9 injury availability margins & minute uncertainty
     (`v10_365`, `c9_365`, `c10_1095`, `iso180`, `iso90`, `exavail`, star concentration,
     directional box-rate differentials, projected game total for heteroskedastic variance).
  4. Unified PIT injury index covering both 2026-02-23..2026-06-30 (`Holdout26`) and
     2026-10-20..2026-12-05 (`2026-27`).
"""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from total_v14.models import _IDX, _TEAM_STAT_KEYS, MatchupBoxTracker

from model_prediction.data_sources.nba_injury_report import NOT_SUBMITTED, TEAM_TRICODES
from model_prediction.domain import EASTERN, parse_utc
from model_prediction.features.base import GameRecord
from model_prediction.features.elo_ratings import (
    DEFAULT_ELO,
    EloBook,
    _apply_offseason_regression,
    elo_logit,
)
from model_prediction.features.nba_player_ratings import STAT_KEYS, GameBox, InjuryReportIndex
from model_prediction.nba_v10_forward import _valid_reports


def _parse_iso_day(day: str) -> datetime:
    return parse_utc(f"{day}T12:00:00Z")


class SequentialEloTracker:
    """O(N) chronological Elo tracker matching `model_prediction.features.elo_ratings.build_elo`.

    Call `begin_day(date_str)` before reading features for date `D`, then `update_game(...)`
    only after all games on date `D` have had their pre-game features extracted.
    """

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

    def pregame_features(self, home_team: str, away_team: str) -> tuple[float, float]:
        """Return `(p_elo_home, elo_logit_home)` strictly prior to games on `day`."""
        p = self.book.expected_home_win(home_team, away_team)
        return float(p), float(elo_logit(p))

    def update_game(self, g: GameBox) -> None:
        rec = GameRecord(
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
        self.book.update(rec)


class SequentialMarginTrendTracker:
    """O(N) multi-half-life EWM home/away margin & scoring differential tracker."""

    def __init__(self, halflives: Sequence[float] = (5.0, 12.0, 30.0)) -> None:
        self.halflives = tuple(float(h) for h in halflives)
        self.decays = tuple(0.5 ** (1.0 / h) for h in self.halflives)
        self.w: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(self.halflives), dtype=float))
        self.m_sum: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(self.halflives), dtype=float))
        self.gp: dict[str, int] = defaultdict(int)
        self.sea_gp: dict[tuple[str, int], int] = defaultdict(int)
        self.sea_m_sum: dict[tuple[str, int], float] = defaultdict(float)

    def team_margins(self, team: str, season_year: int) -> tuple[np.ndarray, float]:
        w = self.w[team]
        s = self.m_sum[team]
        ewm = s / np.maximum(1.0, w + 3.0)
        sg = self.sea_gp[(team, season_year)]
        sm = self.sea_m_sum[(team, season_year)] / (sg + 4.0)
        return ewm, float(sm)

    def pregame_features(self, home_team: str, away_team: str, season_year: int) -> dict[str, float]:
        hm, hsm = self.team_margins(home_team, season_year)
        am, asm = self.team_margins(away_team, season_year)
        return {
            "tm_hl5_diff": float(hm[0] - am[0]),
            "tm_hl12_diff": float(hm[1] - am[1]),
            "tm_hl30_diff": float(hm[2] - am[2]),
            "tm_trend_gap": float((hm[0] - hm[2]) - (am[0] - am[2])),
            "tm_sea_diff": float(hsm - asm),
        }

    def update_game(self, g: GameBox) -> None:
        m = float(g.home_score - g.away_score)
        # Subtract approximate 2.2-pt home-court advantage so team strength estimates stay neutral
        mh = m - 2.2
        ma = -m + 2.2
        for team, val in ((g.home_name, mh), (g.away_name, ma)):
            for i, d in enumerate(self.decays):
                self.w[team][i] = d * self.w[team][i] + 1.0
                self.m_sum[team][i] = d * self.m_sum[team][i] + val
            self.gp[team] += 1
            self.sea_gp[(team, int(g.season_year))] += 1
            self.sea_m_sum[(team, int(g.season_year))] += val


class MLMatchupTracker(MatchupBoxTracker):
    """Extends `MatchupBoxTracker` with Home-vs-Away directional Four-Factors & net efficiency."""

    def extract_ml_features(self, g: GameBox) -> dict[str, float]:
        base = self.extract_game_features(g)
        sy = int(g.season_year)
        _, lg_pace, lg_ortg, pvec = self._league_priors(sy)
        h_all = self._ewm.get(g.home_id, 0, pvec, pseudo_w=4.0)
        a_all = self._ewm.get(g.away_id, 0, pvec, pseudo_w=4.0)
        h_sea = self._ewm.get(g.home_id, sy, pvec, pseudo_w=6.0)
        a_sea = self._ewm.get(g.away_id, sy, pvec, pseudo_w=6.0)
        idx = {k: i for i, k in enumerate(_TEAM_STAT_KEYS)}

        h_fast = 0.5 * h_all[0] + 0.5 * h_sea[0]
        a_fast = 0.5 * a_all[0] + 0.5 * a_sea[0]
        h_slow = h_all[1]
        a_slow = a_all[1]

        pace_h_f, pace_a_f = float(h_fast[idx["pace"]]), float(a_fast[idx["pace"]])
        pace_geo_f = math.sqrt(max(60.0, pace_h_f) * max(60.0, pace_a_f))
        pace_mean_s = float(base["pace_mean_s"])

        # Slow opponent-adjusted margin (fast `adj_margin_f` comes from `base`)
        exp_h_ortg_s = lg_ortg + 0.5 * (float(h_slow[idx["adj_ortg"]]) + float(a_slow[idx["adj_drtg"]]))
        exp_a_ortg_s = lg_ortg + 0.5 * (float(a_slow[idx["adj_ortg"]]) + float(h_slow[idx["adj_drtg"]]))

        adj_margin_s = (exp_h_ortg_s - exp_a_ortg_s) * (pace_mean_s / 100.0)
        adj_margin_sea = (
            (float(h_sea[0, idx["adj_ortg"]]) - float(h_sea[0, idx["adj_drtg"]]))
            - (float(a_sea[0, idx["adj_ortg"]]) - float(a_sea[0, idx["adj_drtg"]]))
        ) * (pace_geo_f / 100.0)
        raw_margin_f = (
            0.5
            * (
                (float(h_fast[idx["ortg"]]) + float(a_fast[idx["drtg"]]))
                - (float(a_fast[idx["ortg"]]) + float(h_fast[idx["drtg"]]))
            )
            * (pace_geo_f / 100.0)
        )

        # Directional Four-Factors matchup advantages (positive => favors home)
        efg_match_diff = float(
            (h_fast[idx["ts_off"]] - a_fast[idx["ts_def"]]) - (a_fast[idx["ts_off"]] - h_fast[idx["ts_def"]])
        )
        tov_match_diff = float(
            (a_fast[idx["tov_off"]] - h_fast[idx["tov_def"]])
            - (h_fast[idx["tov_off"]] - a_fast[idx["tov_def"]])
        )
        oreb_match_diff = float(
            h_fast[idx["oreb_off"]] * a_fast[idx["oreb_def"]]
            - a_fast[idx["oreb_off"]] * h_fast[idx["oreb_def"]]
        )
        ft_match_diff = float(
            h_fast[idx["ft_off"]] * a_fast[idx["pf_rate"]] - a_fast[idx["ft_off"]] * h_fast[idx["pf_rate"]]
        )
        fg3_match_diff = float(
            h_fast[idx["fg3_off"]] * a_fast[idx["fg3_def"]] - a_fast[idx["fg3_off"]] * h_fast[idx["fg3_def"]]
        )
        disrupt_diff = float(h_fast[idx["disrupt_rate"]] - a_fast[idx["disrupt_rate"]])
        ast_diff = float(h_fast[idx["ast_rate"]] - a_fast[idx["ast_rate"]])
        fg3_total_rate = float(h_fast[idx["fg3_off"]] + a_fast[idx["fg3_off"]])

        h_road = float(min(7, self._ewm.road_streak[g.home_id]))
        a_road = float(base["road_streak_a"])

        out = {
            "adj_margin_f": float(base["adj_margin_f"]),
            "adj_margin_s": float(adj_margin_s),
            "adj_margin_sea": float(adj_margin_sea),
            "raw_margin_f": float(raw_margin_f),
            "efg_match_diff": efg_match_diff,
            "tov_match_diff": tov_match_diff,
            "oreb_match_diff": oreb_match_diff,
            "ft_match_diff": ft_match_diff,
            "fg3_match_diff": fg3_match_diff,
            "disrupt_diff": disrupt_diff,
            "ast_diff": ast_diff,
            "fg3_total_rate": fg3_total_rate,
            "pace_mean_f": float(base["pace_mean_f"]),
            "pace_mean_s": pace_mean_s,
            "mult_total_fast": float(base["mult_total_fast"]),
            "rest_h": float(base["rest_h"]),
            "rest_a": float(base["rest_a"]),
            "rest_diff": float(base["rest_h"] - base["rest_a"]),
            "b2b_h": float(base["b2b_h"]),
            "b2b_a": float(base["b2b_a"]),
            "b2b_diff": float(base["b2b_a"] - base["b2b_h"]),
            "both_b2b": float(base["both_b2b"]),
            "g7_h": float(base["g7_h"]),
            "g7_a": float(base["g7_a"]),
            "g7_diff": float(base["g7_a"] - base["g7_h"]),
            "road_streak_h": h_road,
            "road_streak_a": a_road,
            "road_streak_diff": a_road - h_road,
            "alt_away_tired": float(base["alt_away_tired"]),
            "sea_progress": float(base["sea_progress"]),
            "is_playoff": float(base["is_playoff"]),
            "lg_pace": float(lg_pace),
        }
        return out


def extract_player_ml_features(
    state: Any,
    game: GameBox,
    proj_h: Any,
    proj_a: Any,
) -> dict[str, float]:
    """Extract directional (home - away) player box-rate & star concentration ML features."""
    sums_h = [0.0] * len(STAT_KEYS)
    sums_a = [0.0] * len(STAT_KEYS)
    stars_h: list[float] = []
    stars_a: list[float] = []
    for tid, proj, sums, stars in (
        (game.home_id, proj_h, sums_h, stars_h),
        (game.away_id, proj_a, sums_a, stars_a),
    ):
        if proj is None or proj.reason is not None:
            p_fb = state.project_team(tid, game.season_year)
            mins_map = p_fb.minutes if p_fb.reason is None else {}
        else:
            mins_map = proj.minutes
        for pid, mins in mins_map.items():
            if mins <= 0:
                continue
            r = state.box_rates_of(pid)
            w = float(mins) / 48.0
            for i in range(len(STAT_KEYS)):
                sums[i] += w * float(r[i])
            stars.append(w * float(r[0]))
    stars_h.sort(reverse=True)
    stars_a.sort(reverse=True)
    fga_h = max(1.0, sums_h[_IDX["fga"]])
    fga_a = max(1.0, sums_a[_IDX["fga"]])
    ts_h = sums_h[_IDX["pts"]] / (2.0 * (fga_h + 0.44 * sums_h[_IDX["fta"]]))
    ts_a = sums_a[_IDX["pts"]] / (2.0 * (fga_a + 0.44 * sums_a[_IDX["fta"]]))
    top1_h = stars_h[0] if stars_h else 0.0
    top1_a = stars_a[0] if stars_a else 0.0
    top2_h = sum(stars_h[:2])
    top2_a = sum(stars_a[:2])
    return {
        "p_box_ts_diff": float(ts_h - ts_a),
        "p_box_oreb_diff": float(sums_h[_IDX["oreb"]] - sums_a[_IDX["oreb"]]),
        "p_box_dreb_diff": float(sums_h[_IDX["dreb"]] - sums_a[_IDX["dreb"]]),
        "p_box_ast_diff": float(sums_h[_IDX["ast"]] - sums_a[_IDX["ast"]]),
        "p_box_stl_blk_diff": float(
            (sums_h[_IDX["stl"]] + sums_h[_IDX["blk"]]) - (sums_a[_IDX["stl"]] + sums_a[_IDX["blk"]])
        ),
        "p_box_tov_diff": float(sums_a[_IDX["tov"]] - sums_h[_IDX["tov"]]),
        "p_box_pf_diff": float(sums_a[_IDX["pf"]] - sums_h[_IDX["pf"]]),
        "p_star_top1_diff": float(top1_h - top1_a),
        "p_star_top2_diff": float(top2_h - top2_a),
        "p_star_top2_sum": float(top2_h + top2_a),
    }


def build_post_val_injury_index(
    rows_dir: Path,
    runtime_injury_root: Path,
    *,
    start_date: str = "2026-02-23",
    end_date_exclusive: str = "2026-12-06",
) -> InjuryReportIndex:
    """Unified PIT InjuryReportIndex from `start_date` to `< end_date_exclusive`.

    Covers both 2025-26 Holdout (`2026-02..06.jsonl.gz`) and 2026-27 (`2026-10..11.jsonl.gz`
    plus live runtime `injury_reports/nba/<date>/`).
    """
    reports_map: dict[str, dict[str, set[tuple[str, str]]]] = defaultdict(lambda: defaultdict(set))
    content: dict[tuple[str, str, str], list[list[str]] | None] = {}
    tricode_names: dict[str, str] = {k: v for k, v in TEAM_TRICODES.items()}

    def _canon(name: str) -> str:
        return {"Los Angeles Clippers": "LA Clippers"}.get(name, name)

    for p in sorted(rows_dir.glob("2026-*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as handle:
            for raw in handle:
                if not raw.strip():
                    continue
                r = json.loads(raw)
                gd = str(r.get("game_date") or "")
                obs = str(r.get("observed_at_utc") or "")
                if not gd or not obs or gd < start_date or gd >= end_date_exclusive:
                    continue
                if not r.get("team_tricode") or not r.get("away_tricode") or not r.get("home_tricode"):
                    continue
                t_name = _canon(str(r["team"]))
                tricode_names[str(r["team_tricode"])] = t_name
                reports_map[gd][obs].add((str(r["away_tricode"]), str(r["home_tricode"])))
                key = (gd, obs, t_name)
                if key not in content:
                    content[key] = []
                if r.get("status") == NOT_SUBMITTED:
                    content[key] = None
                elif content[key] is not None:
                    content[key].append([str(r["player_name"]), str(r["status"])])

    if runtime_injury_root.exists():
        for day_dir in sorted(runtime_injury_root.iterdir()):
            if not day_dir.is_dir() or day_dir.name >= end_date_exclusive or day_dir.name < "2026-11-21":
                continue
            rep_path = day_dir / "reports.jsonl"
            row_path = day_dir / "rows.jsonl"
            if not rep_path.exists() or not row_path.exists():
                continue
            rep_objs = [json.loads(x) for x in rep_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            end_dt = parse_utc(f"{end_date_exclusive}T00:00:00Z")
            valid = _valid_reports(rep_objs, end_dt)
            with row_path.open(encoding="utf-8") as handle:
                for raw in handle:
                    if not raw.strip():
                        continue
                    r = json.loads(raw)
                    key_rep = (str(r.get("report_filename")), str(r.get("fetched_at_utc")))
                    if key_rep not in valid:
                        continue
                    gd = str(r.get("game_date") or "")
                    if not gd or gd < start_date or gd >= end_date_exclusive:
                        continue
                    if not r.get("team_tricode") or not r.get("away_tricode") or not r.get("home_tricode"):
                        continue
                    obs = key_rep[1]
                    t_name = _canon(str(r.get("team") or tricode_names.get(str(r["team_tricode"]), "")))
                    tricode_names[str(r["team_tricode"])] = t_name
                    reports_map[gd][obs].add((str(r["away_tricode"]), str(r["home_tricode"])))
                    ckey = (gd, obs, t_name)
                    if ckey not in content:
                        content[ckey] = []
                    if r.get("status") == NOT_SUBMITTED:
                        content[ckey] = None
                    elif content[ckey] is not None:
                        content[ckey].append([str(r["player_name"]), str(r["status"])])

    by_date_team: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    for (gd, obs, team), players in sorted(
        content.items(), key=lambda kv: (kv[0][0], parse_utc(kv[0][1]), kv[0][2])
    ):
        entry = None if players is None else sorted(players)
        history = by_date_team[gd][team]
        if history and history[-1][1] == entry:
            continue
        history.append([obs, entry])

    def _matchup(away: str, home: str) -> str:
        return f"{tricode_names.get(away, away)}@{tricode_names.get(home, home)}"

    index_rows = [
        {
            "game_date": gd,
            "reports": [
                [obs, sorted(_matchup(a, h) for a, h in games)]
                for obs, games in sorted(reports_map[gd].items())
            ],
            "teams": dict(by_date_team[gd]),
        }
        for gd in sorted(reports_map)
    ]
    return InjuryReportIndex(index_rows)


def iter_walk_multi(
    games: Sequence[GameBox],
    states: Sequence[Any],
    *,
    start: str,
    end: str,
    on_day: Any,
) -> None:
    """Simultaneously step multiple `PlayerLayerState`-like objects strictly PIT by date."""
    by_day_map: dict[str, list[GameBox]] = defaultdict(list)
    for g in games:
        by_day_map[g.date].append(g)
    for day in sorted(by_day_map):
        if day >= end:
            break
        day_games = by_day_map[day]
        for st in states:
            st.begin_day(day, solve=(day >= start))
        if day >= start:
            on_day(day, day_games)
        for st in states:
            st.add_games(day_games)


def et_day(dt_utc: str) -> str:
    return parse_utc(dt_utc).astimezone(EASTERN).date().isoformat()
