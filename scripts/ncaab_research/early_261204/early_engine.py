"""NCAAB-7 carry-over ridge: v7's day-by-day ridge under other season-to-season priors and strengths.

Point in time: a game day uses only games that tipped before Eastern midnight of that day. The prior forms are
those of ``candidates/d1_prior_regression.py`` (imported, not copied). Stats files are not written: the rule the
served replay applied through them (neutral flag and AP rank only for games with complete box totals) is
reproduced in memory and checked against the stored v7 ridge (gate G3).
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable, Sequence
from datetime import UTC, date, datetime
from datetime import time as dtime
from typing import Any

import numpy as np
from candidates.d1_prior_regression import conference_targets, regressed_prior, solve_many
from early_core import CARRY_GRID, LAMBDA_GRID, R_GRID, variant

from model_prediction.domain import EASTERN
from model_prediction.models.ncaab_spread_v6 import ELO_POINTS_PER_MARGIN_POINT
from model_prediction.models.ncaab_v7_multiseason import (
    MIN_FIT_GAMES,
    OFFSEASON_GAP_DAYS,
    accumulate_normal_equations,
    build_asof_conferences,
    geometric_season_weights,
    tier_for,
)
from model_prediction.models.ncaab_v7_shadow import HCA_PRIOR_POINTS

KAPPA = 1.4
RANK_PER_SLOT = 8.0
SERVED_CARRY = 0.10
SERVED_LAMBDA = 2
MIN_HISTORY = 20
MIN_PREV_GAMES = 10
BOX_NAMES = (
    "fieldGoalsAttempted",
    "fieldGoalsMade",
    "threePointFieldGoalsAttempted",
    "threePointFieldGoalsMade",
    "freeThrowsAttempted",
    "freeThrowsMade",
    "rebounds",
    "assists",
)


def has_box(event: dict[str, Any]) -> bool:
    """Whether the served replay's stats table holds this game (all box totals for both sides)."""
    return all(event.get(f"{side}_{n}") is not None for side in ("home", "away") for n in BOX_NAMES)


def start_of(event: dict[str, Any]) -> datetime:
    return datetime.strptime(event["start_utc"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC)


class CarryEngine:
    def __init__(self, events: Sequence[dict[str, Any]]) -> None:
        self.events = sorted(events, key=lambda e: (start_of(e), e["event_id"]))
        self.starts = [start_of(e) for e in self.events]
        self.conf = build_asof_conferences(self.events)
        self.seasons = sorted(self.conf)
        self.tiers = {s: {t: tier_for(c, s) for t, c in teams.items()} for s, teams in self.conf.items()}
        teams = sorted({t for m in self.conf.values() for t in m})
        self.index = {t: i for i, t in enumerate(teams)}
        self.names = teams
        self.n = len(teams)
        ev = self.events
        self.season = np.array([int(e["season_year"]) for e in ev])
        self.h = np.array([self.index.get(e["home_team"], -1) for e in ev])
        self.a = np.array([self.index.get(e["away_team"], -1) for e in ev])
        self.margin = np.array([float(e["home_score"]) - float(e["away_score"]) for e in ev])
        neutral = [bool(e["neutral"]) if has_box(e) else e["competition_type"] == "TRNMNT" for e in ev]
        self.venue = np.where(neutral, 0.0, 1.0)
        self.d1 = np.array(
            [
                e["home_team"] in self.conf.get(int(e["season_year"]), {})
                and e["away_team"] in self.conf.get(int(e["season_year"]), {})
                for e in ev
            ]
        )
        self._prev: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    @staticmethod
    def add_ranks(event: dict[str, Any], start: datetime, ranks: dict, latest: dict) -> None:
        """One step of ``NCAABScoreboardStats.last_known_ranks``."""
        if not has_box(event):
            return
        for side in ("home", "away"):
            team = str(event[f"{side}_team"])
            if team not in latest or start > latest[team]:
                latest[team] = start
                rank = event.get(f"{side}_ap_rank")
                if rank is not None and 1 <= int(float(rank)) <= 25:
                    ranks[team] = int(float(rank))
                else:
                    ranks.pop(team, None)

    def base_tier(self, season: int, ranks: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
        """v7's tier-plus-rank prior in margin points before kappa, and the rank part alone."""
        base, rank_part = np.zeros(self.n), np.zeros(self.n)
        now = self.tiers.get(season, {})
        for team, i in self.index.items():
            tier = now.get(team)
            if tier is None:
                for s in reversed(self.seasons):
                    if s < season and team in self.tiers[s]:
                        tier = self.tiers[s][team]
                        break
            if tier is None:
                tier = 1500.0
            if team in ranks:
                bonus = RANK_PER_SLOT * (26 - ranks[team])
                tier += bonus
                rank_part[i] = bonus / ELO_POINTS_PER_MARGIN_POINT
            base[i] = (tier - 1500.0) / ELO_POINTS_PER_MARGIN_POINT
        return base, rank_part

    def gram(self, k: int, season: int, carry: float) -> tuple[np.ndarray, np.ndarray] | None:
        w = geometric_season_weights(self.season[:k], season, carry) * self.d1[:k]
        keep = w > 0
        if int(keep.sum()) < MIN_FIT_GAMES:
            return None
        return accumulate_normal_equations(
            self.h[:k][keep],
            self.a[:k][keep],
            self.margin[:k][keep],
            w[keep],
            self.venue[:k][keep],
            self.n,
        )

    def solve(self, gram: Any, priors: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
        if gram is None:
            return priors, np.full(priors.shape[1], HCA_PRIOR_POINTS)
        return solve_many(gram, priors, lam)

    def previous_final(self, season: int) -> tuple[np.ndarray, np.ndarray]:
        """Served v7 ratings at the end of season s-1 and whether each team has a usable one."""
        if season not in self._prev:
            k = int(np.count_nonzero(self.season < season))
            if (self.season[:k] >= season).any():
                raise AssertionError("seasons interleave: the earlier seasons are not a prefix")
            ranks: dict[str, int] = {}
            latest: dict[str, datetime] = {}
            for e, start in zip(self.events[:k], self.starts[:k], strict=True):
                self.add_ranks(e, start, ranks, latest)
            base, _ = self.base_tier(season - 1, ranks)
            priors = (KAPPA * base)[:, None]
            ratings, _ = self.solve(self.gram(k, season - 1, SERVED_CARRY), priors, SERVED_LAMBDA)
            cur = (self.season[:k] == season - 1) & self.d1[:k]
            counts = np.bincount(self.h[:k][cur], minlength=self.n) + np.bincount(
                self.a[:k][cur], minlength=self.n
            )
            prev_map = self.conf.get(season - 1, {})
            has = np.array([t in prev_map for t in self.names]) & (counts >= MIN_PREV_GAMES)
            self._prev[season] = (ratings[:, 0], has)
        return self._prev[season]

    def components(self, seasons: Iterable[int], limit_days: int | None = None) -> list[dict[str, Any]]:
        """One row per D1-vs-D1 game of ``seasons``: every grid ridge margin and the previous-rating deviations.

        No row carries a result of its own game.
        """
        wanted = set(seasons)
        by_day: dict[str, list[int]] = {}
        for i, start in enumerate(self.starts):
            if int(self.season[i]) in wanted:
                by_day.setdefault(start.astimezone(EASTERN).date().isoformat(), []).append(i)
        ranks: dict[str, int] = {}
        latest: dict[str, datetime] = {}
        seen = 0
        rows: list[dict[str, Any]] = []
        for day in sorted(by_day)[:limit_days]:
            cutoff = datetime.combine(date.fromisoformat(day), dtime.min, tzinfo=EASTERN)
            k = bisect.bisect_left(self.starts, cutoff)
            while seen < k:
                self.add_ranks(self.events[seen], self.starts[seen], ranks, latest)
                seen += 1
            if k < MIN_HISTORY:
                continue
            gap = (self.starts[by_day[day][0]] - self.starts[k - 1]).total_seconds() / 86400.0
            season = int(self.season[k - 1]) + (1 if gap > OFFSEASON_GAP_DAYS else 0)
            conf = self.conf.get(season, {})
            todays = [
                i
                for i in by_day[day]
                if self.events[i]["home_team"] in conf and self.events[i]["away_team"] in conf
            ]
            if not todays:
                continue
            base, rank_part = self.base_tier(season, ranks)
            tier_prior = KAPPA * base
            final_prev, has_prev = self.previous_final(season)
            cm, valid = conference_targets(final_prev, has_prev, [conf.get(t) for t in self.names])
            priors = np.column_stack(
                [
                    tier_prior
                    if r is None
                    else regressed_prior(final_prev, cm, valid, KAPPA * rank_part, tier_prior, r)
                    for r in R_GRID
                ]
            )
            fits = {}
            for carry in CARRY_GRID:
                gram = self.gram(k, season, carry)
                for lam in LAMBDA_GRID:
                    fits[carry, lam] = self.solve(gram, priors, lam)
            dev = np.where(valid, final_prev - np.nan_to_num(cm), np.nan)
            for i in todays:
                e = self.events[i]
                h, a = int(self.h[i]), int(self.a[i])
                court = 0.0 if e["neutral"] else 1.0
                row: dict[str, Any] = {
                    "event_id": str(e["event_id"]),
                    "season": int(self.season[i]),
                    "date": day,
                    "D_h": float(dev[h]),
                    "D_a": float(dev[a]),
                }
                for (carry, lam), (ratings, hca) in fits.items():
                    margins = ratings[h] - ratings[a] + court * hca
                    for j, r in enumerate(R_GRID):
                        row[variant(carry, lam, r)] = float(margins[j])
                rows.append(row)
        return rows
