"""Team-rating engines for the NCAAB ratings / early-season-prior / recency investigation (quick 261127-inv).

Research only, pure functions over event dicts in the ``build_library.load_events`` shape. Nothing here reads
a target-game outcome: an engine sees only games on Eastern days strictly before the query day.

Three engines, each run as a season chain (season s is seeded by season s-1's end-of-season state):

``ridge_margin_chain``  Massey margin ridge per season. Every team is shrunk toward its own prior mean
    m_t = rho * R_prev[t] + (1 - rho) * conf_mean_prev[conf_t] with strength ``lam0`` (games-equivalent), so the
    weight on this season's evidence grows as n / (n + lam0) with games played (empirical-Bayes shrinkage).
    Options: recency half-life ``half_life`` in days (exponential decay of game weights), margin cap ``cap``.
    The home edge is one league term shrunk toward last season's value (``LAM_H``); neutral floors carry none.
``kalman_margin_chain``  Per-team Kalman (Glicko-like) rating with process noise ``q`` per day and season-start
    variance ``p0`` around the same prior mean: the faster / slower update alternative.
``points_chain``  Offense/defense points ridge (y_side = mu + O[off] - D[def] +- h/2) with the same carry-over
    prior on O and D; gives a total (2 mu + O_h - D_a + O_a - D_h) and a margin.

Only D1-vs-D1 games are used (both sides carry an ESPN conference id), in discovery and forward alike.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

LAM_H = 20.0  # home-edge term shrunk toward last season's value (games-equivalent)
LAM_MU = 20.0  # points engine: league scoring level shrunk toward last season's (side-observations)
H_INIT = 3.0  # home edge before any season has been fitted
MU_INIT = 70.0
LOW_PRIOR_QUANTILE = 0.2  # a team with no prior rating and no rated conference starts at this quantile
SIGMA_OBS = 10.5  # Kalman observation noise (points of margin)
KALMAN_H_GAIN = 0.003  # Kalman home-edge learning rate per home game residual


@dataclass(frozen=True)
class Game:
    day: str
    home: str
    away: str
    venue: float  # 1 = home floor for ``home``, 0 = neutral
    hp: float
    ap: float


@dataclass(frozen=True)
class Query:
    key: str
    day: str  # history cut: only games with day < this are visible
    home: str
    away: str
    venue: float  # +1 home floor of ``home``, -1 home floor of ``away`` (reversed), 0 neutral


def days_between(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def season_games(events: Iterable[dict], season: int) -> tuple[list[Game], dict[str, str]]:
    """D1-vs-D1 completed games of one season, sorted by (start, eid), and the season's team -> conference map."""
    rows = sorted(
        (e for e in events if int(e["season"]) == season and e["home"]["conf"] and e["away"]["conf"]),
        key=lambda e: (e["start"], e["eid"]),
    )
    conf: dict[str, str] = {}
    games = []
    for e in rows:
        conf[e["home"]["team"]] = e["home"]["conf"]
        conf[e["away"]["team"]] = e["away"]["conf"]
        games.append(
            Game(
                e["day"],
                e["home"]["team"],
                e["away"]["team"],
                0.0 if e["neutral"] else 1.0,
                float(e["home"]["pts"]),
                float(e["away"]["pts"]),
            )
        )
    return games, conf


def games_played(games: Sequence[Game]) -> dict[str, list[str]]:
    """team -> sorted list of game days (for PIT games-played counts)."""
    out: dict[str, list[str]] = defaultdict(list)
    for g in games:
        out[g.home].append(g.day)
        out[g.away].append(g.day)
    return {t: sorted(v) for t, v in out.items()}


def n_before(played: dict[str, list[str]], team: str, day: str) -> int:
    return bisect.bisect_left(played.get(team, []), day)


def prior_means(
    prev: dict[str, float] | None, conf: dict[str, str], teams: Sequence[str], rho: float
) -> np.ndarray:
    """m_t = rho * R_prev[t] + (1 - rho) * mean_{u in conf_t now} R_prev[u]; zeros with no previous season.

    Conference means use the CURRENT season's membership (public before tip-off) over last season's ratings,
    so a realigned team is pulled toward its new league. No prior and no rated conference -> low quantile."""
    if not prev:
        return np.zeros(len(teams))
    acc: dict[str, list[float]] = defaultdict(list)
    for t, c in conf.items():
        if t in prev:
            acc[c].append(prev[t])
    cmean = {c: float(np.mean(v)) for c, v in acc.items()}
    low = float(np.quantile(list(prev.values()), LOW_PRIOR_QUANTILE))
    out = np.empty(len(teams))
    for i, t in enumerate(teams):
        c = cmean.get(conf.get(t, ""), low)
        out[i] = rho * prev[t] + (1.0 - rho) * c if t in prev else c
    return out


class _DecayState:
    """Normal equations of all games before the current day, game weights 0.5 ** (age_days / half_life)."""

    def __init__(self, dim: int, half_life: float | None) -> None:
        self.G = np.zeros((dim, dim))
        self.b = np.zeros(dim)
        self.half_life = half_life
        self.day: str | None = None

    def decay_to(self, day: str) -> None:
        if self.day is not None and self.half_life:
            f = 0.5 ** (days_between(self.day, day) / self.half_life)
            self.G *= f
            self.b *= f
        self.day = day


def _query_days(queries: Sequence[Query]) -> list[str]:
    return sorted({q.day for q in queries})


def _walk(games: Sequence[Game], qdays: Sequence[str]):
    """Yield ('solve', day) for each query day (state = games before day) and ('add', [games]) per game day."""
    by_day: dict[str, list[Game]] = defaultdict(list)
    for g in games:
        by_day[g.day].append(g)
    gdays = sorted(by_day)
    events = [(d, 0) for d in qdays] + [(d, 1) for d in gdays]
    for d, kind in sorted(events):  # solve before adding the same day's games
        if kind == 0:
            yield "solve", d, None
        else:
            yield "add", d, by_day[d]


def _solve(st: _DecayState, reg: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Ridge toward the prior means: (G + diag(reg)) x = b + reg * M (one column per rho)."""
    return np.linalg.solve(st.G + np.diag(reg), st.b[:, None] + reg[:, None] * M)


def _end_day(games: Sequence[Game]) -> str:
    last = max(g.day for g in games)
    return date.fromordinal(date.fromisoformat(last).toordinal() + 1).isoformat()


# ============================================================================================ margin ridge
@dataclass(frozen=True)
class RidgeSpec:
    lam0: float
    rhos: tuple[float, ...]
    half_life: float | None = None
    cap: float | None = None


def ridge_margin_chain(
    seasons: dict[int, tuple[list[Game], dict[str, str]]],
    queries: dict[int, list[Query]],
    spec: RidgeSpec,
) -> dict[float, dict[str, float]]:
    """Season-chained Massey ridge. Returns rho -> query key -> predicted home margin (NaN if unrated)."""
    prev: dict[float, tuple[dict[str, float], float] | None] = {r: None for r in spec.rhos}
    out: dict[float, dict[str, float]] = {r: {} for r in spec.rhos}
    for s in sorted(seasons):
        games, conf = seasons[s]
        teams = sorted(conf)
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        M = np.zeros((n + 1, len(spec.rhos)))
        for j, r in enumerate(spec.rhos):
            p = prev[r]
            M[:n, j] = prior_means(p[0] if p else None, conf, teams, r)
            M[n, j] = p[1] if p else H_INIT
        reg = np.concatenate([np.full(n, spec.lam0), [LAM_H]])
        st = _DecayState(n + 1, spec.half_life)
        sq = queries.get(s, [])
        by_day_q: dict[str, list[Query]] = defaultdict(list)
        for q in sq:
            by_day_q[q.day].append(q)

        for kind, d, gl in _walk(games, _query_days(sq)):
            st.decay_to(d)
            if kind == "solve":
                X = _solve(st, reg, M)
                for q in by_day_q[d]:
                    hi, ai = idx.get(q.home), idx.get(q.away)
                    for j, r in enumerate(spec.rhos):
                        out[r][q.key] = (
                            float(X[hi, j] - X[ai, j] + q.venue * X[n, j])
                            if hi is not None and ai is not None
                            else float("nan")
                        )
                continue
            for g in gl:
                y = g.hp - g.ap
                if spec.cap is not None:
                    y = max(-spec.cap, min(spec.cap, y))
                h, a = idx[g.home], idx[g.away]
                cols = (h, a, n)
                vals = (1.0, -1.0, g.venue)
                for ci, vi in zip(cols, vals, strict=True):
                    st.b[ci] += vi * y
                    for cj, vj in zip(cols, vals, strict=True):
                        st.G[ci, cj] += vi * vj
        if games:
            st.decay_to(_end_day(games))
            X = _solve(st, reg, M)
            for j, r in enumerate(spec.rhos):
                prev[r] = ({t: float(X[i, j]) for t, i in idx.items()}, float(X[n, j]))
    return out


# ============================================================================================ Kalman
@dataclass(frozen=True)
class KalmanSpec:
    p0: float
    q: float  # process variance per day
    rho: float = 0.7
    cap: float | None = None


def kalman_margin_chain(
    seasons: dict[int, tuple[list[Game], dict[str, str]]],
    queries: dict[int, list[Query]],
    spec: KalmanSpec,
) -> dict[str, float]:
    prev: dict[str, float] | None = None
    h = H_INIT
    out: dict[str, float] = {}
    for s in sorted(seasons):
        games, conf = seasons[s]
        teams = sorted(conf)
        idx = {t: i for i, t in enumerate(teams)}
        r = prior_means(prev, conf, teams, spec.rho)
        P = np.full(len(teams), spec.p0)
        sq = queries.get(s, [])
        by_day_q: dict[str, list[Query]] = defaultdict(list)
        for qq in sq:
            by_day_q[qq.day].append(qq)
        last: str | None = None
        for kind, d, gl in _walk(games, _query_days(sq)):
            if last is not None and d != last:
                P += spec.q * days_between(last, d)
            last = d
            if kind == "solve":
                for qq in by_day_q[d]:
                    hi, ai = idx.get(qq.home), idx.get(qq.away)
                    out[qq.key] = (
                        float(r[hi] - r[ai] + qq.venue * h)
                        if hi is not None and ai is not None
                        else float("nan")
                    )
                continue
            for g in gl:
                hi, ai = idx[g.home], idx[g.away]
                y = g.hp - g.ap
                if spec.cap is not None:
                    y = max(-spec.cap, min(spec.cap, y))
                e = y - (r[hi] - r[ai] + g.venue * h)
                S = P[hi] + P[ai] + SIGMA_OBS**2
                kh, ka = P[hi] / S, P[ai] / S
                r[hi] += kh * e
                r[ai] -= ka * e
                P[hi] *= 1.0 - kh
                P[ai] *= 1.0 - ka
                if g.venue:
                    h += KALMAN_H_GAIN * e
        prev = {t: float(r[i]) for t, i in idx.items()}
    return out


# ============================================================================================ points O/D
@dataclass(frozen=True)
class PointsSpec:
    lam0: float
    rhos: tuple[float, ...]
    half_life: float | None = None
    lam_mu: float = LAM_MU  # a huge value freezes the league scoring level at last season's (decomposition)


def points_chain(
    seasons: dict[int, tuple[list[Game], dict[str, str]]],
    queries: dict[int, list[Query]],
    spec: PointsSpec,
) -> dict[float, dict[str, tuple[float, float]]]:
    """rho -> key -> (predicted total, predicted home margin)."""
    prev: dict[float, dict | None] = {r: None for r in spec.rhos}
    out: dict[float, dict[str, tuple[float, float]]] = {r: {} for r in spec.rhos}
    for s in sorted(seasons):
        games, conf = seasons[s]
        teams = sorted(conf)
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        dim = 2 * n + 2
        M = np.zeros((dim, len(spec.rhos)))
        for j, r in enumerate(spec.rhos):
            p = prev[r]
            M[:n, j] = prior_means(p["O"] if p else None, conf, teams, r)
            M[n : 2 * n, j] = prior_means(p["D"] if p else None, conf, teams, r)
            M[2 * n, j] = p["h"] if p else H_INIT
            M[2 * n + 1, j] = p["mu"] if p else MU_INIT
        reg = np.concatenate([np.full(2 * n, spec.lam0), [LAM_H, spec.lam_mu]])
        st = _DecayState(dim, spec.half_life)
        sq = queries.get(s, [])
        by_day_q: dict[str, list[Query]] = defaultdict(list)
        for q in sq:
            by_day_q[q.day].append(q)

        for kind, d, gl in _walk(games, _query_days(sq)):
            st.decay_to(d)
            if kind == "solve":
                X = _solve(st, reg, M)
                for q in by_day_q[d]:
                    hi, ai = idx.get(q.home), idx.get(q.away)
                    for j, r in enumerate(spec.rhos):
                        if hi is None or ai is None:
                            out[r][q.key] = (float("nan"), float("nan"))
                            continue
                        O, D, hh, mu = X[:n, j], X[n : 2 * n, j], X[2 * n, j], X[2 * n + 1, j]
                        ph = mu + O[hi] - D[ai] + 0.5 * q.venue * hh
                        pa = mu + O[ai] - D[hi] - 0.5 * q.venue * hh
                        out[r][q.key] = (float(ph + pa), float(ph - pa))
                continue
            for g in gl:
                h, a = idx[g.home], idx[g.away]
                for off, dfn, vs, y in ((h, a, 0.5 * g.venue, g.hp), (a, h, -0.5 * g.venue, g.ap)):
                    cols = (off, n + dfn, 2 * n, 2 * n + 1)
                    vals = (1.0, -1.0, vs, 1.0)
                    for ci, vi in zip(cols, vals, strict=True):
                        st.b[ci] += vi * y
                        for cj, vj in zip(cols, vals, strict=True):
                            st.G[ci, cj] += vi * vj
        if games:
            st.decay_to(_end_day(games))
            # the season-end state always re-estimates the league level freely, so a frozen-level arm carries
            # last season's REALISED level forward (not the chain's starting value)
            reg[2 * n + 1] = LAM_MU
            X = _solve(st, reg, M)
            for j, r in enumerate(spec.rhos):
                prev[r] = {
                    "O": {t: float(X[i, j]) for t, i in idx.items()},
                    "D": {t: float(X[n + i, j]) for t, i in idx.items()},
                    "h": float(X[2 * n, j]),
                    "mu": float(X[2 * n + 1, j]),
                }
    return out


# ============================================================================================ blends
BUCKETS = (4, 8, 16)  # games-played buckets 0-3 | 4-7 | 8-15 | 16+ (min over the two teams)


def bucket_of(n_min: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.array(BUCKETS), np.asarray(n_min, float), side="right")


def fit_bucket_betas(
    served: np.ndarray, engine: np.ndarray, actual: np.ndarray, n_min: np.ndarray
) -> list[float]:
    """No-intercept least squares of (actual - served) on (engine - served) per games-played bucket, clipped to
    [0, 1]: candidate = served + beta[bucket] * (engine - served). No intercept, so a season-level bias fix
    cannot be credited to the ratings."""
    b = bucket_of(n_min)
    d, r = engine - served, actual - served
    out = []
    for k in range(len(BUCKETS) + 1):
        m = (b == k) & ~np.isnan(d) & ~np.isnan(r)
        den = float((d[m] ** 2).sum())
        out.append(float(np.clip((d[m] * r[m]).sum() / den, 0.0, 1.0)) if den > 0 else 0.0)
    return out


def apply_bucket_betas(
    served: np.ndarray, engine: np.ndarray, n_min: np.ndarray, betas: Sequence[float]
) -> np.ndarray:
    beta = np.asarray(betas)[bucket_of(n_min)]
    return served + beta * (engine - served)
