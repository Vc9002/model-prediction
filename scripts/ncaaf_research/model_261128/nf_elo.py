"""Plain margin Elo baseline (quick 261128-64i, tracer).

Two paths that must agree bit-for-bit on any game:
* ``predict_direct``: ``history_as_of(G, T)`` -> replay admitted games -> predict (the reference path);
* ``walk``: one chronological pass over admission-day batches (the bulk path).

Both call the same ``apply_batch`` / ``predict``. Updates inside a batch are simultaneous (every game reads the
batch-start ratings, deltas are summed in (kickoff, event_id) order), so the batch is order-independent and the
admitted set at T_G (= all games with admission_day <= et_date(G)) is reproduced exactly by either path.

Every frame-wide quantity (team set, team class, class means, trailing total) is derived from admitted games only.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from itertools import groupby
from typing import Any

from nf_frame import Admit, Frame, Game, Query, admitted

FBS_START = 1500.0  # burn-in start of the rating scale (2016 is burn-in and never fitted or scored)
FCS_FALLBACK_GAP = 300.0  # FCS start below FBS only while no FCS team has been rated yet (2016 week 1)
TOTAL_WINDOW_DAYS = 365

GRID_K = (20.0, 30.0, 40.0)
GRID_HOME = (40.0, 55.0, 70.0)
GRID_REGRESS = (0.25, 0.40)  # share of last season's deviation from the class mean that is given back


@dataclass(frozen=True, slots=True)
class EloParams:
    k: float
    home: float  # home edge in Elo points, zeroed on neutral sites
    regress: float  # season carryover: r <- mean + (1 - regress) * (r - mean)


class EloState:
    __slots__ = ("_means", "_tot_cache", "cls", "gp", "max_kick", "n_admitted", "ratings", "season", "totals")

    def __init__(self) -> None:
        self.ratings: dict[str, float] = {}
        self.cls: dict[str, str] = {}
        self.gp: dict[str, int] = {}  # admitted games played this season
        self.season: int | None = None
        self.totals: dict[str, list[int]] = {}  # ET date -> [sum of totals, count] of admitted games
        self.n_admitted = 0
        self.max_kick = ""
        self._means: dict[str, float] | None = None
        self._tot_cache: dict[str, tuple[int, int]] = {}

    def copy(self) -> EloState:
        s = EloState()
        s.ratings, s.cls, s.gp = dict(self.ratings), dict(self.cls), dict(self.gp)
        s.season, s.n_admitted, s.max_kick = self.season, self.n_admitted, self.max_kick
        s.totals = {k: list(v) for k, v in self.totals.items()}
        return s

    def dirty(self) -> None:
        self._means = None
        self._tot_cache = {}


def class_means(state: EloState) -> dict[str, float]:
    """Mean rating per class over rated teams, summed in sorted team-id order (path independent)."""
    if state._means is not None:
        return state._means
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for team in sorted(state.ratings):
        c = state.cls[team]
        sums[c] += state.ratings[team]
        counts[c] += 1
    fbs = sums["FBS"] / counts["FBS"] if counts["FBS"] else FBS_START
    fcs = sums["FCS"] / counts["FCS"] if counts["FCS"] else fbs - FCS_FALLBACK_GAP
    state._means = {"FBS": fbs, "FCS": fcs}
    return state._means


def team_classes(game_class: str, home_id: str, away_id: str, cls: dict[str, str]) -> tuple[str, str]:
    """(home class, away class). FBS-FBS and FCS-FCS are unambiguous; the FBS-FCS label is unordered, so a partner
    of known class decides and otherwise home is FBS (50 of 1,073 history games are ambiguous, 1 is reversed)."""
    if game_class == "FBS-FBS":
        return "FBS", "FBS"
    if game_class == "FCS-FCS":
        return "FCS", "FCS"
    ch, ca = cls.get(home_id), cls.get(away_id)
    if ch == "FBS" and ca != "FBS":
        return "FBS", "FCS"
    if ca == "FBS" and ch != "FBS":
        return "FCS", "FBS"
    if ch == "FCS" and ca is None:
        return "FCS", "FBS"
    if ca == "FCS" and ch is None:
        return "FBS", "FCS"
    return "FBS", "FCS"


def regress_to_season(state: EloState, season: int, params: EloParams) -> None:
    means = class_means(state)
    for team in sorted(state.ratings):
        m = means[state.cls[team]]
        state.ratings[team] = m + (1.0 - params.regress) * (state.ratings[team] - m)
        state.gp[team] = 0
    state.season = season
    state.dirty()


def _expected(diff: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def apply_batch(state: EloState, batch: Sequence[Game], params: EloParams) -> None:
    """Simultaneous update of one admission-day batch (games already in (kickoff, event_id) order)."""
    if not batch:
        return
    season = max(g.season for g in batch)
    if state.season is None:
        state.season = season
    elif season > state.season:
        regress_to_season(state, season, params)
    means = class_means(state)
    cls0 = dict(state.cls)  # batch-start classes
    new_teams: dict[str, str] = {}
    cls_updates: list[tuple[str, str, bool]] = []
    for g in batch:
        ch, ca = team_classes(g.game_class, g.home_id, g.away_id, cls0)
        for team, c in ((g.home_id, ch), (g.away_id, ca)):
            if team not in state.ratings and team not in new_teams:
                new_teams[team] = c
        sure = g.game_class != "FBS-FCS"
        cls_updates.append((g.home_id, ch, sure))
        cls_updates.append((g.away_id, ca, sure))
    for team in sorted(new_teams):
        state.ratings[team] = means[new_teams[team]]
        state.gp[team] = 0
    delta: dict[str, float] = {}
    for g in batch:
        assert g.home_score is not None and g.away_score is not None
        diff = state.ratings[g.home_id] - state.ratings[g.away_id] + (0.0 if g.neutral else params.home)
        e = _expected(diff)
        margin = g.home_score - g.away_score
        s = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
        winner_adv = diff if margin > 0 else -diff
        mult = math.log(abs(margin) + 1.0) * 2.2 / max(winner_adv * 0.001 + 2.2, 0.2)
        d = params.k * mult * (s - e)
        delta[g.home_id] = delta.get(g.home_id, 0.0) + d
        delta[g.away_id] = delta.get(g.away_id, 0.0) - d
    for team in sorted(delta):
        state.ratings[team] += delta[team]
    for g in batch:
        state.gp[g.home_id] += 1
        state.gp[g.away_id] += 1
        slot = state.totals.setdefault(g.et, [0, 0])
        slot[0] += g.total
        slot[1] += 1
        state.max_kick = max(state.max_kick, g.kickoff_iso)
    for team, c, sure in cls_updates:
        if sure or team not in state.cls:
            state.cls[team] = c
    state.n_admitted += len(batch)
    state.dirty()


def trailing_total(state: EloState, et_day: str) -> float | None:
    """Mean total of every admitted game in the trailing 365 days (integer sums, so order independent)."""
    if et_day not in state._tot_cache:
        d0 = date.fromisoformat(et_day)
        s = n = 0
        for back in range(1, TOTAL_WINDOW_DAYS + 1):
            slot = state.totals.get((d0 - timedelta(days=back)).isoformat())
            if slot is not None:
                s += slot[0]
                n += slot[1]
        state._tot_cache[et_day] = (s, n)
    s, n = state._tot_cache[et_day]
    return s / n if n else None


def predict(state: EloState, q: Query, params: EloParams) -> dict[str, Any]:
    view = state
    if state.season is not None and q.season > state.season:
        view = state.copy()
        regress_to_season(view, q.season, params)
    means = class_means(view)
    ch, ca = team_classes(q.game_class, q.home_id, q.away_id, view.cls)
    rh = view.ratings[q.home_id] if q.home_id in view.ratings else means[ch]
    ra = view.ratings[q.away_id] if q.away_id in view.ratings else means[ca]
    gh, ga = view.gp.get(q.home_id, 0), view.gp.get(q.away_id, 0)
    diff = rh - ra + (0.0 if q.neutral else params.home)
    return {
        "event_id": q.event_id,
        "diff": diff,
        "p_home": _expected(diff),
        "r_home": rh,
        "r_away": ra,
        "gp_home": gh,
        "gp_away": ga,
        "min_gp": min(gh, ga),
        "total_base": trailing_total(view, q.et),
        "n_admitted": view.n_admitted,
        "max_admitted_kickoff": view.max_kick,
    }


def replay(hist: Iterable[Game], params: EloParams) -> EloState:
    """State from an admitted history: batches by admission day, days ascending."""
    state = EloState()
    by_day: dict[str, list[Game]] = defaultdict(list)
    for g in hist:
        by_day[g.adm_day].append(g)
    for day in sorted(by_day):
        apply_batch(state, by_day[day], params)
    return state


def predict_direct(
    frame: Frame, q: Query, t: datetime, params: EloParams, admit: Admit = admitted
) -> dict[str, Any]:
    return predict(replay(frame.history_as_of(q, t, admit), params), q, params)


def walk(frame: Frame, params: EloParams, queries: Sequence[Game] | None = None) -> dict[str, dict[str, Any]]:
    """Predictions at T_G for every query game from one chronological pass."""
    qs = sorted(frame.games if queries is None else queries, key=lambda g: (g.et, g.kickoff, g.event_id))
    batches = frame.admission_batches()
    state, bi = EloState(), 0
    out: dict[str, dict[str, Any]] = {}
    for et_day, group in groupby(qs, key=lambda g: g.et):
        while bi < len(batches) and batches[bi][0] <= et_day:
            apply_batch(state, batches[bi][1], params)
            bi += 1
        for g in group:
            out[g.event_id] = predict(state, g.query(), params)
    return out


def fit_scale(diffs: Sequence[float], margins: Sequence[float]) -> float:
    """Points per Elo point, least squares through the origin."""
    num = sum(d * m for d, m in zip(diffs, margins, strict=True))
    den = sum(d * d for d in diffs)
    return num / den if den else 0.0


def project_margin(pred: dict[str, Any], scale: float) -> float:
    return scale * pred["diff"]
