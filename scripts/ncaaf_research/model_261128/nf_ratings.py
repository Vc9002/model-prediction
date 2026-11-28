"""Opponent-adjusted weighted ridge ratings with season-to-season priors (quick 261128-64i, T2).

Per metric m and team-game observation (team i on offense against team j on defense)

    y = mu + eta * h + cO * fcs(i) + o_i - cD * fcs(j) - d_j + e

h = +1 for the home side of a non-neutral game, -1 for the away side, 0 on neutral sites. The class terms cO, cD
(FBS is the reference) exist only with ``class_intercepts``. The penalty ``lambda * (o_i - kappa * o_prev_i)^2`` (same
for d) pulls a team toward its previous-season final rating; the prior precision is constant while the data precision
grows with games, so the prior weight decays with games played and never reaches zero.

Hard rules inherited from nf_frame (the PIT contract):
* every solve reads only the games it is handed (an admitted list) plus the previous-season FINAL solve, which is
  itself a function of that season's games only; ``RatingEngine.final`` refuses a season that is not fully admitted at
  the query day (``PITError``);
* the team set, class view and recency weights are functions of the admitted rows only;
* inputs are put in one canonical order ((kickoff, event_id) games, home row then away row) before assembly, so two
  paths that reach the same admitted set produce bit-identical matrices and solutions.

Metrics are standardised by FIXED scales (hand-set constants, not frame-derived) so one ridge strength serves every
metric and one Cholesky factor serves a whole group (pts | efficiency | turnovers).
"""

from __future__ import annotations

import bisect
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import nf_common  # noqa: F401  (sets OPENBLAS_NUM_THREADS before numpy loads)
import numpy as np
from nf_elo import team_classes
from nf_frame import Frame, Game
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

# Fixed standardisation constants (typical team-game spread of each metric; hyper-parameters, never fitted).
METRIC_SCALE: dict[str, float] = {
    "pts": 10.0,
    "sr": 0.07,
    "ypp": 1.3,
    "expl": 0.035,
    "ppd": 1.4,
    "plays": 9.0,
    "ppp": 0.12,
    "to": 1.2,
}
EFF_METRICS = ("sr", "ypp", "expl", "ppd", "plays", "ppp")
_EFF_FIELD = {
    "sr": "success_rate",
    "ypp": "yards_per_play",
    "expl": "explosive_rate",
    "ppd": "points_per_drive",
}
GROUPS: dict[str, tuple[str, ...]] = {"pts": ("pts",), "eff": EFF_METRICS, "to": ("to",)}
ALL_METRICS = tuple(m for g in GROUPS.values() for m in g)
_EPS = 1e-6  # keeps unused columns (class terms with no FCS rows yet) non-singular
LATEST = "9999-12-31"


class PITError(RuntimeError):
    """A solve would read a game that is not admitted (fail closed)."""


@dataclass(frozen=True, slots=True)
class RatingConfig:
    """Everything that changes a rating solve. ``key()`` is the cache identity."""

    kappa: float = 1.0  # carry of last season's deviation (1.0 = full carry, shrunk by lambda only)
    lambda_p: float = 4.0  # ridge strength toward the prior, in game-equivalents
    lambda_to: float = 16.0  # heavier shrink for turnovers (luck regresses)
    lambda_g: float = 2.0  # pull of mu, eta and class terms toward last season's final values
    half_life: float | None = None  # days; None = flat weights
    cap: tuple[str, float] | None = None  # ("hard", 28.0) or ("soft", 35.0): margin diminishing returns
    garbage: bool = False  # use the _ng (garbage-time filtered) inputs
    class_intercepts: bool = False  # separate FBS/FCS offense and defense levels
    exclude_fcs_fcs: bool = False  # FCS-FCS games are not rating inputs
    # T2b declared fairness rule for half-life arms: recency weights below 1 weaken the data against a constant
    # prior, so the team-level prior strengths (lambda_p, lambda_to; not lambda_g) are multiplied by the mean recency
    # weight of the rows in that group's solve (season-final solves included). Prior-to-data precision then keeps its
    # flat-weight value. Only acts when half_life is set.
    prior_by_mean_weight: bool = True

    def key(self) -> dict[str, Any]:
        return {
            "kappa": self.kappa,
            "lambda_p": self.lambda_p,
            "lambda_to": self.lambda_to,
            "lambda_g": self.lambda_g,
            "half_life": self.half_life,
            "cap": list(self.cap) if self.cap else None,
            "garbage": self.garbage,
            "class_intercepts": self.class_intercepts,
            "exclude_fcs_fcs": self.exclude_fcs_fcs,
            "prior_by_mean_weight": self.prior_by_mean_weight,
        }


# ================================================================================================ classes
class ClassTrack:
    """Team class (FBS/FCS) as a causal step function of admission day.

    Built by applying admission-day batches in order with the T1 rule (``nf_elo.team_classes``): FBS-FBS and FCS-FCS rows
    set a class unambiguously, an FBS-FCS row decides from a partner of known class and never overrides a known class.
    A lookup at day D reads only entries created by batches with admission day <= D.
    """

    def __init__(self) -> None:
        self._cur: dict[str, str] = {}
        self._days: dict[str, list[str]] = {}
        self._vals: dict[str, list[str]] = {}

    def apply(self, day: str, batch: Sequence[Game]) -> None:
        updates: list[tuple[str, str, bool]] = []
        for g in batch:
            ch, ca = team_classes(g.game_class, g.home_id, g.away_id, self._cur)
            sure = g.game_class != "FBS-FCS"
            updates.append((g.home_id, ch, sure))
            updates.append((g.away_id, ca, sure))
        for team, c, sure in updates:
            if (sure or team not in self._cur) and self._cur.get(team) != c:
                self._cur[team] = c
                self._days.setdefault(team, []).append(day)
                self._vals.setdefault(team, []).append(c)

    @classmethod
    def from_batches(cls, batches: Iterable[tuple[str, Sequence[Game]]]) -> ClassTrack:
        track = cls()
        for day, batch in batches:
            track.apply(day, batch)
        return track

    @classmethod
    def from_games(cls, games: Iterable[Game]) -> ClassTrack:
        by_day: dict[str, list[Game]] = defaultdict(list)
        for g in games:
            by_day[g.adm_day].append(g)
        return cls.from_batches(
            (d, sorted(by_day[d], key=lambda g: (g.kickoff, g.event_id))) for d in sorted(by_day)
        )

    def at(self, team: str, day: str) -> str | None:
        days = self._days.get(team)
        if not days:
            return None
        k = bisect.bisect_right(days, day)
        return self._vals[team][k - 1] if k else None

    def view(self, day: str) -> ClassView:
        return ClassView(self, day)


class ClassView:
    """Mapping-like read of a ClassTrack at one day (what ``team_classes`` expects of its ``cls`` argument)."""

    __slots__ = ("day", "track")

    def __init__(self, track: ClassTrack, day: str) -> None:
        self.track, self.day = track, day

    def get(self, team: str, default: str | None = None) -> str | None:
        v = self.track.at(team, self.day)
        return default if v is None else v


# ================================================================================================ observations
def cap_points(ph: float, pa: float, cap: tuple[str, float] | None) -> tuple[float, float]:
    """Diminishing returns on the margin; the total is preserved (the excess is moved off both sides evenly)."""
    if cap is None:
        return ph, pa
    kind, c = cap
    m = ph - pa
    m2 = max(-c, min(c, m)) if kind == "hard" else c * math.tanh(m / c)
    shift = (m - m2) / 2.0
    return ph - shift, pa + shift


@dataclass(frozen=True, slots=True)
class GameObs:
    home: str
    away: str
    neutral: bool
    ordinal: int  # ET date ordinal (recency weights)
    pts: tuple[float, float]
    eff: tuple[tuple[float, ...], tuple[float, ...]] | None  # EFF_METRICS order, (home side, away side)
    to: tuple[float, float] | None


def _num(row: dict[str, Any], key: str) -> float | None:
    v = row.get(key)
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) else None


def build_obs(frame: Frame, g: Game, cfg: RatingConfig) -> GameObs:
    suf = "_ng" if cfg.garbage else ""
    prow = frame.pbp.get(g.event_id, {})
    rh, ra = prow.get(g.home_id), prow.get(g.away_id)
    assert g.home_score is not None and g.away_score is not None
    ph, pa = float(g.home_score), float(g.away_score)
    eff = to = None
    if rh is not None and ra is not None:
        if cfg.garbage:  # filtered points only when both sides carry them, else the raw score
            nh, na = _num(rh, "off_points_ng"), _num(ra, "off_points_ng")
            if nh is not None and na is not None:
                ph, pa = nh, na
        sides: list[tuple[float, ...] | None] = []
        for r in (rh, ra):
            vals = [_num(r, f"off_{_EFF_FIELD[m]}{suf}") for m in ("sr", "ypp", "expl", "ppd")]
            plays, points = _num(r, f"off_plays{suf}"), _num(r, f"off_points{suf}")
            if plays is None or points is None or plays <= 0 or any(v is None for v in vals):
                sides.append(None)
            else:
                sides.append((*vals, plays, points / plays))  # type: ignore[arg-type]
        if sides[0] is not None and sides[1] is not None:
            eff = (sides[0], sides[1])
        th, ta = _num(rh, f"off_turnovers{suf}"), _num(ra, f"off_turnovers{suf}")
        if th is not None and ta is not None:
            to = (th, ta)
    ph, pa = cap_points(ph, pa, cfg.cap)
    return GameObs(g.home_id, g.away_id, g.neutral, date.fromisoformat(g.et).toordinal(), (ph, pa), eff, to)


# ================================================================================================ solutions
@dataclass(slots=True)
class MetricSol:
    mu: float
    eta: float
    cO: float
    cD: float
    o: np.ndarray
    d: np.ndarray


@dataclass(slots=True)
class RatingSet:
    ids: dict[str, int]
    sol: dict[str, MetricSol]
    n_rows: dict[str, int]

    def pred(self, m: str, i: str, j: str, fcs_i: int, fcs_j: int) -> float:
        """Expected value of metric m for team i's offense against team j's defense (no home term)."""
        s = self.sol[m]
        ki, kj = self.ids.get(i), self.ids.get(j)
        oi = float(s.o[ki]) if ki is not None else 0.0
        dj = float(s.d[kj]) if kj is not None else 0.0
        return s.mu + s.cO * fcs_i + oi - s.cD * fcs_j - dj


@dataclass(slots=True)
class FinalSet:
    rs: RatingSet
    end_day: str


def _solve_group(
    metrics: Sequence[str],
    rows: dict[str, np.ndarray],
    y: np.ndarray,
    ids: dict[str, int],
    lam: float,
    lam_g: float,
    prev: RatingSet | None,
    kappa: float,
) -> dict[str, MetricSol]:
    """One factorisation, one right-hand side per metric (all share the design and the weights)."""
    n = len(ids)
    k = 4 + 2 * n
    r = len(rows["w"])
    pen = np.full(k, lam)
    pen[:4] = [_EPS, lam_g, lam_g, lam_g]
    pen[0] = lam_g  # mu is pulled toward last season's level so week 1 totals are meaningful
    m_count = len(metrics)
    prior = np.zeros((k, m_count))
    if prev is not None:
        pids = prev.ids
        src = np.array([pids.get(t, -1) for t in sorted(ids, key=ids.__getitem__)], dtype=np.int64)
        have = src >= 0
        for col, m in enumerate(metrics):
            ps = prev.sol[m]
            sc = METRIC_SCALE[m]
            prior[0, col], prior[1, col] = ps.mu / sc, ps.eta / sc
            prior[2, col], prior[3, col] = ps.cO / sc, ps.cD / sc
            po = np.zeros(n)
            pd_ = np.zeros(n)
            po[have] = ps.o[src[have]] / sc
            pd_[have] = ps.d[src[have]] / sc
            prior[4 : 4 + n, col] = kappa * po
            prior[4 + n :, col] = kappa * pd_
    if r:
        cols = np.stack(
            [
                np.zeros(r, dtype=np.int64),
                np.ones(r, dtype=np.int64),
                np.full(r, 2, dtype=np.int64),
                np.full(r, 3, dtype=np.int64),
                4 + rows["i"],
                4 + n + rows["j"],
            ],
            axis=1,
        )
        vals = np.stack(
            [np.ones(r), rows["h"], rows["fi"], -rows["fj"], np.ones(r), -np.ones(r)],
            axis=1,
        )
        x = sparse.csr_matrix((vals.ravel(), cols.ravel(), np.arange(0, 6 * r + 1, 6)), shape=(r, k))
        w = rows["w"]
        a = (x.T @ sparse.diags(w) @ x).toarray()
        b = np.asarray(x.T @ (w[:, None] * y))
    else:
        a = np.zeros((k, k))
        b = np.zeros((k, m_count))
    a[np.diag_indices(k)] += pen
    b += pen[:, None] * prior
    theta = cho_solve(cho_factor(a, lower=True, check_finite=False), b, check_finite=False)
    out: dict[str, MetricSol] = {}
    for col, m in enumerate(metrics):
        sc = METRIC_SCALE[m]
        t = theta[:, col] * sc
        out[m] = MetricSol(
            float(t[0]), float(t[1]), float(t[2]), float(t[3]), t[4 : 4 + n].copy(), t[4 + n :].copy()
        )
    return out


# ================================================================================================ engine
class RatingEngine:
    """Rating solves over one frame for one RatingConfig. Memory only: no disk cache is ever read."""

    def __init__(self, frame: Frame, cfg: RatingConfig) -> None:
        self.frame, self.cfg = frame, cfg
        self.track = ClassTrack.from_batches(frame.admission_batches())
        self._obs: dict[str, GameObs] = {}
        self._final: dict[int, FinalSet | None] = {}
        self._season_games: dict[int, list[Game]] = defaultdict(list)
        for g in frame.games:
            if g.final and not (cfg.exclude_fcs_fcs and g.game_class == "FCS-FCS"):
                self._season_games[g.season].append(g)  # frame.games is (kickoff, event_id) ordered
        self._end_day: dict[int, str] = {
            s: max(g.adm_day for g in gs) for s, gs in self._season_games.items()
        }

    def obs(self, g: Game) -> GameObs:
        o = self._obs.get(g.event_id)
        if o is None:
            o = self._obs[g.event_id] = build_obs(self.frame, g, self.cfg)
        return o

    def season_end_day(self, season: int) -> str | None:
        return self._end_day.get(season)

    def final(self, season: int) -> FinalSet | None:
        if season not in self._final:
            games = self._season_games.get(season)
            if not games:
                self._final[season] = None
            else:
                end = self._end_day[season]
                prev = self.final(season - 1)
                rs = self.solve_set(season, end, games, self.track.view(end), prev)
                self._final[season] = FinalSet(rs, end)
        return self._final[season]

    def prior_for(self, season: int, day: str) -> FinalSet | None:
        """The previous-season final solve, refused unless that season is fully admitted by ``day``."""
        prev = self.final(season - 1)
        if prev is not None and prev.end_day > day:
            raise PITError(f"season {season - 1} is not fully admitted at {day} (ends {prev.end_day})")
        return prev

    def solve_set(
        self,
        season: int,
        day: str,
        games: Sequence[Game],
        view: ClassView | ClassTrack,
        prev: FinalSet | None,
    ) -> RatingSet:
        """Solve from ``games`` (the admitted current-season games, any order) as of ET date ``day``."""
        cfg = self.cfg
        ordered = sorted(
            (g for g in games if not (cfg.exclude_fcs_fcs and g.game_class == "FCS-FCS")),
            key=lambda g: (g.kickoff, g.event_id),
        )
        cur_ids = {t for g in ordered for t in (g.home_id, g.away_id)}
        prev_ids: set[str] = set()
        if prev is not None:
            prev_ids = {t for g in self._season_games.get(season - 1, ()) for t in (g.home_id, g.away_id)}
        ids = {t: k for k, t in enumerate(sorted(cur_ids | prev_ids))}
        d0 = date.fromisoformat(day).toordinal()
        vw = view if isinstance(view, ClassView) else view.view(day)
        base: list[tuple[GameObs, int, int]] = []
        for g in ordered:
            ch, ca = team_classes(g.game_class, g.home_id, g.away_id, vw)  # type: ignore[arg-type]
            base.append((self.obs(g), int(ch == "FCS"), int(ca == "FCS")))

        def weight(o: GameObs) -> float:
            if cfg.half_life is None:
                return 1.0
            return 0.5 ** (max(0, d0 - o.ordinal) / cfg.half_life)

        sol: dict[str, MetricSol] = {}
        n_rows: dict[str, int] = {}
        prev_rs = prev.rs if prev is not None else None
        for gname, metrics in GROUPS.items():
            cols_i: list[int] = []
            cols_j: list[int] = []
            hs: list[float] = []
            fi: list[float] = []
            fj: list[float] = []
            ws: list[float] = []
            ys: list[list[float]] = []
            for o, fh, fa in base:
                wt = weight(o)
                hh = 0.0 if o.neutral else 1.0
                if gname == "pts":
                    vh: Sequence[float] = (o.pts[0],)
                    va: Sequence[float] = (o.pts[1],)
                elif gname == "eff":
                    if o.eff is None:
                        continue
                    vh, va = o.eff
                else:
                    if o.to is None:
                        continue
                    vh, va = (o.to[0],), (o.to[1],)
                sc = [METRIC_SCALE[m] for m in metrics]
                cols_i.append(ids[o.home])
                cols_j.append(ids[o.away])
                hs.append(hh)
                fi.append(float(fh))
                fj.append(float(fa))
                ws.append(wt)
                ys.append([v / s for v, s in zip(vh, sc, strict=True)])
                cols_i.append(ids[o.away])
                cols_j.append(ids[o.home])
                hs.append(-hh)
                fi.append(float(fa))
                fj.append(float(fh))
                ws.append(wt)
                ys.append([v / s for v, s in zip(va, sc, strict=True)])
            rows = {
                "i": np.array(cols_i, dtype=np.int64),
                "j": np.array(cols_j, dtype=np.int64),
                "h": np.array(hs),
                "fi": np.array(fi) if cfg.class_intercepts else np.zeros(len(fi)),
                "fj": np.array(fj) if cfg.class_intercepts else np.zeros(len(fj)),
                "w": np.array(ws),
            }
            y = np.array(ys).reshape(len(ws), len(metrics))
            lam = cfg.lambda_to if gname == "to" else cfg.lambda_p
            if cfg.half_life is not None and cfg.prior_by_mean_weight and ws:
                lam *= float(np.mean(ws))
            sol.update(_solve_group(metrics, rows, y, ids, lam, cfg.lambda_g, prev_rs, cfg.kappa))
            for m in metrics:
                n_rows[m] = len(ws)
        return RatingSet(ids, sol, n_rows)
