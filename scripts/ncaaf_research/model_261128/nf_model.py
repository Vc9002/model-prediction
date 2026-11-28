"""Stage-2 margin and total heads, adaptive walk-forward terms, integer pmfs and probabilities (quick 261128-64i, T2).

Pipeline for one game G with decision time T (T_G = 09:00Z of its ET date unless a ledger row forces an earlier T):

    admitted games (nf_frame.admitted) -> rating solves (nf_ratings) -> GameFeat (antisymmetric net differentials)
    -> base margin / total heads (fixed coefficients, fitted on 2017-2023) -> adaptive walk-forward terms computed from
    the BASE projections of admitted games -> distribution parameters -> integer pmfs -> probabilities.

Every quantity is a function of the admitted set only. The engine keeps memory caches and nothing else: a truncation
test rebuilds an engine from a truncated snapshot and compares predictions with ``==``.

Orientation: margins are home minus away; all margin regressors are antisymmetric under a home/away swap, the only
non-antisymmetric term is the home edge multiplied by (1 - neutral), so a neutral game has no nominal-home edge.

Ablation switches live in ``ModelConfig`` (head side) and ``nf_ratings.RatingConfig`` (rating side); ``ARM_SWITCHES``
lists them with their B0 defaults.
"""

from __future__ import annotations

import bisect
import gzip
import itertools
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

import nf_common  # noqa: F401  (sets OPENBLAS_NUM_THREADS before numpy loads)
import numpy as np
from nf_calib import Calibrator, calibrator_from_dict
from nf_common import canonical_sha256, clean, guard_seasons
from nf_elo import team_classes
from nf_frame import Admit, Frame, Game, Query, admitted, decision_time
from nf_ratings import (
    LATEST,
    ClassTrack,
    ClassView,
    FinalSet,
    PITError,
    RatingConfig,
    RatingEngine,
    RatingSet,
)
from scipy.optimize import minimize
from scipy.special import gammaln, ndtr, stdtr

WINDOW_SEASONS = 3  # admitted games of the current and the three previous seasons feed levels and residuals
KEYS = (3, 7, 10, 14)  # margin key numbers
K_MAX = 100  # margin pmf support [-100, 100]
T_MAX = 160  # total pmf support [0, 160]
EARLY_GP = 3  # early: min games played by either team this season < 3
KEY_OFFSET = K_MAX  # index of margin 0 in the pmf arrays
FEATURE_VERSION = "1"
CAL_SUFFIX = (
    "_cal_close_anchored"  # calibrated probability fields carry this suffix; unsuffixed p_* fields are RAW
)
_MODEL_UIDS = itertools.count()  # one token per Model instance (adaptive-term cache identity)

# Every ablation switch with its B0 (pinned base) default; T2b arms flip these one at a time.
ARM_SWITCHES: dict[str, dict[str, Any]] = {
    "rating": {
        "kappa": 1.0,
        "lambda_p": 4.0,
        "lambda_to": 16.0,
        "lambda_g": 2.0,
        "half_life": None,
        "cap": None,
        "garbage": False,
        "class_intercepts": False,
        "exclude_fcs_fcs": False,
    },
    "head": {
        "m_eff": False,
        "m_to": False,
        "fcs_block": False,
        "fcs_k": 1,
        "fcs_tau": 20.0,
        "thin": False,
        "home_adaptive": False,
        "home_tau": 60.0,
        "ridge_alpha": 0.001,
        "t_pace": False,
        "t_level": None,
        "total_loss": "l2",
        "dist_family": "normal",
        "cond_scale": False,
        "key_numbers": False,
    },
}


class NoCall(ValueError):
    """The game cannot be predicted from admitted information (fail closed, with a reason code)."""


@dataclass(frozen=True, slots=True)
class ModelConfig:
    m_eff: bool = False  # M5 efficiency differentials in the margin head
    m_to: bool = False  # M7 turnover rating differential (heavily shrunk upstream)
    fcs_block: bool = False  # M8 FBS-vs-FCS stage-2 intercept and slope + adaptive residual mean
    fcs_k: int = 1  # seasons (including the current one) of admitted FBS-FCS residuals
    fcs_tau: float = 20.0  # shrink count of the adaptive FBS-FCS residual mean
    thin: bool = False  # M9 differentials x 1 / (1 + min games played)
    home_adaptive: bool = False  # M10 season-varying home edge (shrunk residual of admitted home games)
    home_tau: float = 60.0
    ridge_alpha: float = 0.001  # stage-2 ridge strength relative to the second moment of each feature
    t_pace: bool = False  # T1 pace x efficiency regressor in the total head
    t_level: float | None = None  # T2 recent scoring level, season half-life (1 or 2); None = off
    total_loss: str = "l2"  # T3 "l2" mean or "l1" median target
    dist_family: str = "normal"  # D1 "normal" | "t"
    cond_scale: bool = False  # D1 conditional (log-linear) scale
    key_numbers: bool = False  # D2 key-number multipliers at |3|, |7|, |10|, |14|

    def __post_init__(self) -> None:
        if self.t_level not in (None, 1.0, 2.0):
            raise ValueError(f"t_level must be None, 1 or 2 seasons, got {self.t_level!r}")
        if self.total_loss not in ("l1", "l2"):
            raise ValueError(f"total_loss must be l1 or l2, got {self.total_loss!r}")
        if self.dist_family not in ("normal", "t"):
            raise ValueError(f"dist_family must be normal or t, got {self.dist_family!r}")
        if self.fcs_k < 1:
            raise ValueError("fcs_k must be at least 1 season")

    def key(self) -> dict[str, Any]:
        return asdict(self)


# ================================================================================================ features
@dataclass(frozen=True, slots=True)
class GameFeat:
    event_id: str
    season: int
    et: str
    game_class: str
    neutral: bool
    sgn: int  # +1 FBS home vs FCS away, -1 reverse, 0 otherwise
    min_gp: int
    gp_home: int
    gp_away: int
    d: dict[str, float]  # home minus away expected metric, per metric
    tot_pts: float
    pace_eff: float
    plays_sum: float
    level_1: float | None
    level_2: float | None


class DayState:
    """Everything shared by the games of one decision day: the admitted window, class view and (lazy) rating set."""

    def __init__(
        self,
        engine: FeatureEngine,
        season: int,
        day: str,
        window: list[Game],
        view: ClassView,
        n_admitted: int,
        max_kick: str,
    ) -> None:
        self.engine, self.season, self.day = engine, season, day
        self.window, self.view = window, view
        self.n_admitted, self.max_kick = n_admitted, max_kick
        self._rs: RatingSet | None = None
        self._gp: dict[str, int] | None = None
        self._levels: dict[float, float | None] = {}
        self._adapt: dict[Any, Any] = {}

    @property
    def rs(self) -> RatingSet:
        if self._rs is None:
            prev: FinalSet | None = self.engine.re.prior_for(self.season, self.day)
            cur = [g for g in self.window if g.season == self.season]
            self._rs = self.engine.re.solve_set(self.season, self.day, cur, self.view, prev)
        return self._rs

    @property
    def gp(self) -> dict[str, int]:
        if self._gp is None:
            gp: dict[str, int] = {}
            for g in self.window:
                if g.season == self.season:
                    gp[g.home_id] = gp.get(g.home_id, 0) + 1
                    gp[g.away_id] = gp.get(g.away_id, 0) + 1
            self._gp = gp
        return self._gp

    def level(self, half_life_seasons: float) -> float | None:
        """Exponentially weighted mean total of admitted evaluation-universe games (weights by days back)."""
        if half_life_seasons not in self._levels:
            d0 = date.fromisoformat(self.day).toordinal()
            s = w = 0.0
            for g in self.window:
                if not g.in_universe:
                    continue
                wt = 0.5 ** ((d0 - date.fromisoformat(g.et).toordinal()) / (365.25 * half_life_seasons))
                s += wt * g.total
                w += wt
            self._levels[half_life_seasons] = s / w if w > 0 else None
        return self._levels[half_life_seasons]


class FeatureEngine:
    """Rating-based features for any query at any admission set. Memory caches only."""

    def __init__(self, frame: Frame, rcfg: RatingConfig) -> None:
        self.frame, self.rcfg = frame, rcfg
        self.re = RatingEngine(frame, rcfg)
        by_season: dict[int, list[tuple[str, Game]]] = {}
        for day, batch in frame.admission_batches():
            for g in batch:
                by_season.setdefault(g.season, []).append((day, g))
        # per season: admission days (ascending), games in (day, kickoff, event_id) order, running max kickoff
        self._idx: dict[int, tuple[list[str], list[Game], list[str]]] = {}
        for s, items in by_season.items():
            items.sort(key=lambda it: (it[0], it[1].kickoff, it[1].event_id))
            days = [d for d, _ in items]
            games = [g for _, g in items]
            run: list[str] = []
            cur = ""
            for g in games:
                cur = max(cur, g.kickoff_iso)
                run.append(cur)
            self._idx[s] = (days, games, run)
        self._state: dict[tuple[int, str], DayState] = {}
        self._feat: dict[Query, GameFeat | None] = {}

    # ------------------------------------------------------------------------------------ contexts
    def _shared_state(self, season: int, day: str) -> DayState:
        key = (season, day)
        st = self._state.get(key)
        if st is None:
            window: list[Game] = []
            n_adm, max_kick = 0, ""
            for s, (days, games, run) in self._idx.items():
                k = bisect.bisect_right(days, day)
                if k:
                    n_adm += k
                    max_kick = max(max_kick, run[k - 1])
                    if season - WINDOW_SEASONS <= s <= season:
                        window.extend(games[:k])
            window.sort(key=lambda g: (g.kickoff, g.event_id))
            st = self._state[key] = DayState(
                self, season, day, window, self.re.track.view(day), n_adm, max_kick
            )
        return st

    def context(self, q: Query, t: Any = None, admit: Admit = admitted) -> DayState:
        """Shared (cached per day) when the admitted set is the standard one at T_G, else rebuilt from history.

        ``t`` is a timezone-aware datetime no later than T_G (09:00Z of the game's ET date): a row's T is
        min(created_at, T_G), so a later ``t`` would admit games finished after the game's decision day.
        """
        if t is not None and t > decision_time(q.et):
            raise PITError(
                f"decision time {t.isoformat()} is after T_G {decision_time(q.et).isoformat()} ({q.event_id})"
            )
        if admit is admitted and (t is None or t == decision_time(q.et)):
            return self._shared_state(q.season, q.et)
        when = decision_time(q.et) if t is None else t
        hist = self.frame.history_as_of(q, when, admit)
        window = [g for g in hist if q.season - WINDOW_SEASONS <= g.season <= q.season]
        track = ClassTrack.from_games(hist)
        max_kick = max((g.kickoff_iso for g in hist), default="")
        return DayState(self, q.season, q.et, window, track.view(LATEST), len(hist), max_kick)

    # ------------------------------------------------------------------------------------ features
    def features(self, q: Query, t: Any = None, admit: Admit = admitted) -> GameFeat | None:
        shared = admit is admitted and (t is None or t == decision_time(q.et))
        if shared and q in self._feat:
            return self._feat[q]
        feat = self._compute(q, self.context(q, t, admit))
        if shared:
            self._feat[q] = feat
        return feat

    def preload(self, feats: dict[Query, GameFeat | None]) -> None:
        """Seed the shared-path cache (checkpoint resume). Never used by the truncation tests."""
        self._feat.update(feats)

    def _compute(self, q: Query, ds: DayState) -> GameFeat | None:
        rs = ds.rs
        ch, ca = team_classes(q.game_class, q.home_id, q.away_id, ds.view)  # type: ignore[arg-type]
        fh, fa = int(ch == "FCS"), int(ca == "FCS")
        h, a = q.home_id, q.away_id
        d = {m: rs.pred(m, h, a, fh, fa) - rs.pred(m, a, h, fa, fh) for m in rs.sol}
        tot_pts = rs.pred("pts", h, a, fh, fa) + rs.pred("pts", a, h, fa, fh)
        ph, pa = rs.pred("plays", h, a, fh, fa), rs.pred("plays", a, h, fa, fh)
        pace_eff = ph * rs.pred("ppp", h, a, fh, fa) + pa * rs.pred("ppp", a, h, fa, fh)
        gh, ga = ds.gp.get(h, 0), ds.gp.get(a, 0)
        sgn = 1 if (ch == "FBS" and ca == "FCS") else -1 if (ch == "FCS" and ca == "FBS") else 0
        return GameFeat(
            q.event_id,
            q.season,
            q.et,
            q.game_class,
            q.neutral,
            sgn,
            min(gh, ga),
            gh,
            ga,
            d,
            tot_pts,
            pace_eff,
            ph + pa,
            ds.level(1.0),
            ds.level(2.0),
        )


# ================================================================================================ head design
def margin_names(c: ModelConfig) -> list[str]:
    names = ["d_pts"]
    if c.m_eff:
        names += ["d_sr", "d_ypp", "d_expl", "d_ppd"]
    if c.m_to:
        names += ["d_to"]
    if c.fcs_block:
        names += ["sgn", "sgn_slope"]
    if c.thin:
        names += [f"thin_{n}" for n in list(names) if n.startswith("d_")]
    names += ["home"]
    return names


def margin_row(f: GameFeat, c: ModelConfig) -> list[float]:
    base = {"d_pts": f.d["pts"]}
    if c.m_eff:
        base.update({"d_sr": f.d["sr"], "d_ypp": f.d["ypp"], "d_expl": f.d["expl"], "d_ppd": f.d["ppd"]})
    if c.m_to:
        base["d_to"] = -f.d["to"]  # fewer turnovers is better for the home side
    vals = dict(base)
    if c.fcs_block:
        vals["sgn"] = float(f.sgn)
        vals["sgn_slope"] = f.d["pts"] * abs(f.sgn)
    if c.thin:
        shrink = 1.0 / (1.0 + f.min_gp)
        for n, v in base.items():
            vals[f"thin_{n}"] = v * shrink
    vals["home"] = 0.0 if f.neutral else 1.0
    return [vals[n] for n in margin_names(c)]


def total_names(c: ModelConfig) -> list[str]:
    names = ["const", "tot_pts"]
    if c.t_pace:
        names.append("pace_eff")
    if c.t_level is not None:
        names.append("level")
    return names


def total_row(f: GameFeat, c: ModelConfig) -> list[float] | None:
    vals = [1.0, f.tot_pts]
    if c.t_pace:
        vals.append(f.pace_eff)
    if c.t_level is not None:
        lv = f.level_1 if c.t_level == 1.0 else f.level_2
        if lv is None:
            return None
        vals.append(lv)
    return vals


def _penalty(x: np.ndarray, alpha: float, free: Sequence[int], centered: bool) -> np.ndarray:
    """n * alpha * (second moment, or centred variance when a free intercept exists) per column; ``free`` unpenalised.

    Features of the total head sit near 50 next to a free intercept, so an uncentred second moment would turn a
    tiny alpha into a strong pull on collinear near-constant columns; the centred variance does not.
    """
    scale = x.var(axis=0) if centered else (x * x).mean(axis=0)
    pen = alpha * len(x) * scale
    for k in free:
        pen[k] = 0.0
    return pen


def ridge(
    x: np.ndarray, y: np.ndarray, alpha: float, free: Sequence[int] = (), centered: bool = False
) -> np.ndarray:
    """Ridge through a design with no implicit intercept (a free column plays the intercept when one is wanted)."""
    pen = _penalty(x, alpha, free, centered)
    return np.linalg.solve(x.T @ x + np.diag(pen), x.T @ y)


def l1_fit(
    x: np.ndarray, y: np.ndarray, alpha: float, free: Sequence[int] = (), centered: bool = False
) -> np.ndarray:
    """Median regression by iteratively reweighted ridge (fixed iteration count: deterministic).

    The penalty is scaled by the mean IRLS weight so alpha means the same relative strength as in ``ridge``.
    """
    beta = ridge(x, y, alpha, free, centered)
    pen = _penalty(x, alpha, free, centered)
    for _ in range(60):
        w = 1.0 / np.maximum(np.abs(y - x @ beta), 1e-3)
        xw = x * w[:, None]
        beta = np.linalg.solve(x.T @ xw + np.diag(pen * float(w.mean())), xw.T @ y)
    return beta


@dataclass(slots=True)
class HeadFit:
    margin_names: list[str]
    beta_margin: list[float]
    total_names: list[str]
    beta_total: list[float]
    n_margin: int
    n_total: int


def fit_heads(rows: Sequence[tuple[GameFeat, int, int]], c: ModelConfig) -> HeadFit:
    """rows: (features, actual home margin, actual total) of the fit seasons."""
    xm = np.array([margin_row(f, c) for f, _, _ in rows])
    ym = np.array([float(m) for _, m, _ in rows])
    names = margin_names(c)
    bm = ridge(xm, ym, c.ridge_alpha, free=[names.index("home")])
    trows = [(total_row(f, c), t) for f, _, t in rows]
    trows = [(r, t) for r, t in trows if r is not None]
    xt = np.array([r for r, _ in trows])
    yt = np.array([float(t) for _, t in trows])
    fit_t = l1_fit if c.total_loss == "l1" else ridge
    bt = fit_t(xt, yt, c.ridge_alpha, free=[0], centered=True)
    return HeadFit(names, [float(v) for v in bm], total_names(c), [float(v) for v in bt], len(ym), len(yt))


# ================================================================================================ distribution
def _cdf(family: str, nu: float, z: np.ndarray) -> np.ndarray:
    return stdtr(nu, z) if family == "t" else ndtr(z)


def _nll(family: str, nu: float, z: np.ndarray, log_s: np.ndarray) -> float:
    if family == "t":
        const = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * math.log(nu * math.pi)
        return float(-(const - log_s - (nu + 1) / 2 * np.log1p(z * z / nu)).sum())
    return float((log_s + 0.5 * z * z + 0.5 * math.log(2 * math.pi)).sum())


def fit_scale_model(resid: np.ndarray, cov: np.ndarray, family: str) -> tuple[np.ndarray, float]:
    """Maximum likelihood log-linear scale ``log s = cov @ gamma`` (and nu for the t) of a zero-centred residual."""
    k = cov.shape[1]
    start = np.zeros(k)
    start[0] = math.log(max(float(np.sqrt(np.mean(resid**2))), 1e-3))

    def obj(p: np.ndarray) -> float:
        log_s = cov @ p[:k]
        nu = 2.0 + math.exp(p[k]) if family == "t" else 0.0
        return _nll(family, nu, resid / np.exp(log_s), log_s)

    if family == "t":
        x0 = np.append(start, math.log(6.0))
        bounds = [(-6.0, 6.0)] * k + [(math.log(0.2), math.log(198.0))]
    else:
        x0 = start
        bounds = [(-6.0, 6.0)] * k
    res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
    gamma = np.asarray(res.x[:k], dtype=float)
    nu = 2.0 + math.exp(float(res.x[k])) if family == "t" else 0.0
    return gamma, nu


def month_flags(et: str) -> tuple[float, float]:
    """(October, November-or-later) indicators from the ET date (Aug/Sep is the reference)."""
    m = int(et[5:7])
    return (1.0 if m == 10 else 0.0, 1.0 if (m >= 11 or m <= 2) else 0.0)


def margin_cov(abs_mu: float, fcs: bool, early: bool, et: str, cond: bool) -> list[float]:
    if not cond:
        return [1.0]
    octo, nov = month_flags(et)
    return [1.0, abs_mu / 10.0, float(fcs), float(early), octo, nov]


def total_cov(mu_t: float, fcs: bool, early: bool, cond: bool) -> list[float]:
    if not cond:
        return [1.0]
    return [1.0, (mu_t - 50.0) / 10.0, float(early), float(fcs)]


def _mult_vector(mult: dict[int, float] | None) -> np.ndarray | None:
    if not mult:
        return None
    v = np.ones(2 * K_MAX + 1)
    for k, m in mult.items():
        v[KEY_OFFSET + k] = m
        v[KEY_OFFSET - k] = m
    return v


def margin_pmf_matrix(
    mu: np.ndarray, scale: np.ndarray, family: str, nu: float, mult: dict[int, float] | None
) -> np.ndarray:
    """(n, 201) integer pmf of the home margin on [-100, 100]: zero at 0 (no ties), key-number multipliers, normalised."""
    k = np.arange(-K_MAX, K_MAX + 1, dtype=float)
    hi = _cdf(family, nu, (k[None, :] + 0.5 - mu[:, None]) / scale[:, None])
    lo = _cdf(family, nu, (k[None, :] - 0.5 - mu[:, None]) / scale[:, None])
    p = hi - lo
    p[:, KEY_OFFSET] = 0.0
    mv = _mult_vector(mult)
    if mv is not None:
        p = p * mv[None, :]
    return p / p.sum(axis=1, keepdims=True)


def total_pmf_matrix(mu: np.ndarray, scale: np.ndarray, family: str, nu: float) -> np.ndarray:
    """(n, 161) integer pmf of the game total on [0, 160], normalised."""
    k = np.arange(0, T_MAX + 1, dtype=float)
    p = _cdf(family, nu, (k[None, :] + 0.5 - mu[:, None]) / scale[:, None]) - _cdf(
        family, nu, (k[None, :] - 0.5 - mu[:, None]) / scale[:, None]
    )
    return p / p.sum(axis=1, keepdims=True)


def fit_key_multipliers(base_pmf: np.ndarray, margins: np.ndarray, iters: int = 12) -> dict[int, float]:
    """Multipliers at |3|, |7|, |10|, |14| so the model's mass there matches the empirical frequency (fixed-point)."""
    mult = {k: 1.0 for k in KEYS}
    emp = {k: float(np.sum(np.abs(margins) == k)) for k in KEYS}
    for _ in range(iters):
        p = base_pmf.copy()
        mv = _mult_vector(mult)
        assert mv is not None
        p = p * mv[None, :]
        p /= p.sum(axis=1, keepdims=True)
        for k in KEYS:
            exp_k = float(p[:, KEY_OFFSET + k].sum() + p[:, KEY_OFFSET - k].sum())
            if exp_k > 0 and emp[k] > 0:
                mult[k] *= emp[k] / exp_k
    return {k: float(v) for k, v in mult.items()}


@dataclass(slots=True)
class DistFit:
    family: str
    cond_scale: bool
    gamma_margin: list[float]
    nu_margin: float
    key_mult: dict[int, float] | None
    gamma_total: list[float]
    nu_total: float


@dataclass(frozen=True, slots=True)
class Point:
    """Outcome-free point prediction of one game (no distribution yet)."""

    event_id: str
    season: int
    et: str
    game_class: str
    neutral: bool
    min_gp: int
    base_margin: float
    adj_fcs: float
    adj_home: float
    mu_margin: float
    mu_total: float
    sgn: int
    n_admitted: int
    max_admitted_kickoff: str


def point_covariates(p: Point, cond: bool) -> tuple[list[float], list[float]]:
    fcs = p.game_class == "FBS-FCS"
    early = p.min_gp < EARLY_GP
    return (
        margin_cov(abs(p.mu_margin), fcs, early, p.et, cond),
        total_cov(p.mu_total, fcs, early, cond),
    )


def fit_dist(
    points: Sequence[Point], margins: Sequence[int], totals: Sequence[int], c: ModelConfig
) -> DistFit:
    """Distribution parameters from 2017-2023 residuals of the point predictions."""
    rm = np.array([float(m) - p.mu_margin for p, m in zip(points, margins, strict=True)])
    rt = np.array([float(t) - p.mu_total for p, t in zip(points, totals, strict=True)])
    cm = np.array([point_covariates(p, c.cond_scale)[0] for p in points])
    ct = np.array([point_covariates(p, c.cond_scale)[1] for p in points])
    gm, nu_m = fit_scale_model(rm, cm, c.dist_family)
    gt, nu_t = fit_scale_model(rt, ct, c.dist_family)
    mult = None
    if c.key_numbers:
        mu = np.array([p.mu_margin for p in points])
        scale = np.exp(cm @ gm)
        base = margin_pmf_matrix(mu, scale, c.dist_family, nu_m, None)
        mult = fit_key_multipliers(base, np.array(margins, dtype=float))
    return DistFit(
        c.dist_family, c.cond_scale, [float(v) for v in gm], nu_m, mult, [float(v) for v in gt], nu_t
    )


# ================================================================================================ prediction
@dataclass(slots=True)
class Prediction:
    """Distribution parameters plus the integer pmfs; every line is recomputable from ``params``."""

    point: Point
    params: dict[str, Any]
    margin_pmf: np.ndarray
    total_pmf: np.ndarray
    calib: dict[str, Calibrator]

    def p_home_win(self, calibrated: bool = False) -> float:
        p = float(self.margin_pmf[KEY_OFFSET + 1 :].sum())
        if calibrated and "ml" in self.calib:
            return float(self.calib["ml"].apply(np.array([p]))[0])
        return p

    def p_spread(self, selection: str, line: float, calibrated: bool = False) -> dict[str, float | bool]:
        """Ledger convention: the selected side wins when its margin + line > 0, pushes when it equals 0."""
        if selection not in ("home", "away"):
            raise ValueError(f"spread selection must be 'home' or 'away', got {selection!r}")
        k = np.arange(-K_MAX, K_MAX + 1, dtype=float)
        sel = k if selection == "home" else -k
        win = float(self.margin_pmf[sel + line > 1e-9].sum())
        push = float(self.margin_pmf[np.abs(sel + line) <= 1e-9].sum())
        return self._split(win, push, calibrated, "cover", selection == "home")

    def p_total(self, side: str, line: float, calibrated: bool = False) -> dict[str, float | bool]:
        """Over wins when total > line, under when total < line, push at equality."""
        if side not in ("over", "under"):
            raise ValueError(f"total side must be 'over' or 'under', got {side!r}")
        k = np.arange(0, T_MAX + 1, dtype=float)
        over = float(self.total_pmf[k > line + 1e-9].sum())
        push = float(self.total_pmf[np.abs(k - line) <= 1e-9].sum())
        win = over if side == "over" else float(self.total_pmf[k < line - 1e-9].sum())
        return self._split(win, push, calibrated, "over", side == "over")

    def _split(
        self, win: float, push: float, calibrated: bool, head: str, primary: bool
    ) -> dict[str, float | bool]:
        """Raw probabilities are the primary output. The calibrated value is secondary: its calibrator was fitted at
        the ESPN consensus close only, so it is labelled ``_cal_close_anchored`` and flagged when the raw probability
        lies outside the range it was fitted on."""
        nopush = win / (1.0 - push) if push < 1.0 else 0.5
        out: dict[str, float | bool] = {"p_win": win, "p_push": push, "p_nopush": nopush}
        if calibrated and head in self.calib:
            # The calibrator is fitted on the home / over no-push value; the other side is its complement.
            raw_primary = nopush if primary else 1.0 - nopush
            cal = float(self.calib[head].apply(np.array([raw_primary]))[0])
            out[f"p_nopush{CAL_SUFFIX}"] = cal if primary else 1.0 - cal
            out[f"cal_in_fitted_range{CAL_SUFFIX}"] = bool(self.calib[head].in_fitted_range(raw_primary))
        return out

    def row(self) -> dict[str, Any]:
        """Outcome-free serialisable row (no outcome key, enough parameters to recompute any line).

        ``p_home_win`` is the RAW probability (the primary output). The calibrated value, when a moneyline calibrator
        exists, is ``p_home_win_cal_close_anchored`` and is secondary.
        """
        pt = self.point
        return {
            "event_id": pt.event_id,
            "mu_margin": pt.mu_margin,
            "mu_total": pt.mu_total,
            "base_margin": pt.base_margin,
            "adj_fcs": pt.adj_fcs,
            "adj_home": pt.adj_home,
            "min_gp": pt.min_gp,
            "n_admitted": pt.n_admitted,
            "max_admitted_kickoff": pt.max_admitted_kickoff,
            "p_home_win": self.p_home_win(False),
            f"p_home_win{CAL_SUFFIX}": self.p_home_win(True),
            **self.params,
        }


@dataclass(slots=True)
class Fit:
    """All fitted parameters of one model (JSON round-trippable; this is what the spec pins)."""

    mcfg: ModelConfig
    rcfg: RatingConfig
    heads: HeadFit
    dist: DistFit
    calib: dict[str, Calibrator] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return clean(
            {
                "model_config": self.mcfg.key(),
                "rating_config": self.rcfg.key(),
                "heads": asdict(self.heads),
                "dist": {
                    **asdict(self.dist),
                    "key_mult": {str(k): v for k, v in (self.dist.key_mult or {}).items()} or None,
                },
                "calibrators": {k: v.to_dict() for k, v in self.calib.items()},
            }
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Fit:
        rc = dict(d["rating_config"])
        rc["cap"] = tuple(rc["cap"]) if rc.get("cap") else None
        dist = dict(d["dist"])
        km = dist.get("key_mult")
        dist["key_mult"] = {int(k): float(v) for k, v in km.items()} if km else None
        return cls(
            ModelConfig(**d["model_config"]),
            RatingConfig(**rc),
            HeadFit(**d["heads"]),
            DistFit(**dist),
            {k: calibrator_from_dict(v) for k, v in d.get("calibrators", {}).items()},
        )

    def sha(self) -> str:
        return canonical_sha256(self.to_dict())


class Model:
    """Fixed coefficients + a feature engine. ``point`` and ``predict`` are pure functions of (query, admitted set)."""

    def __init__(self, engine: FeatureEngine, fit: Fit) -> None:
        self.fe, self.fit = engine, fit
        self._bm = np.array(fit.heads.beta_margin)
        self._bt = np.array(fit.heads.beta_total)
        self._base: dict[str, float | None] = {}
        self._uid = next(
            _MODEL_UIDS
        )  # DayStates are shared by every Model on one engine; this keys our cache entries

    # ------------------------------------------------------------------------------------ base heads
    def _base_margin(self, f: GameFeat) -> float:
        return float(np.dot(np.array(margin_row(f, self.fit.mcfg)), self._bm))

    def _base_total(self, f: GameFeat) -> float | None:
        row = total_row(f, self.fit.mcfg)
        return None if row is None else float(np.dot(np.array(row), self._bt))

    def base_margin_of(self, g: Game) -> float | None:
        """Base projection of an already-played game at ITS OWN decision time (never uses adaptive terms)."""
        if g.event_id not in self._base:
            f = self.fe.features(g.query())
            self._base[g.event_id] = None if f is None else self._base_margin(f)
        return self._base[g.event_id]

    # ------------------------------------------------------------------------------------ adaptive terms
    def adaptive(self, ds: DayState) -> tuple[float, float]:
        """(FBS-FCS residual term from the FBS side's view, season home-edge residual term) from admitted games."""
        c = self.fit.mcfg
        # The value depends on this Model's head coefficients (base projections) as well as on the config switches,
        # and a DayState is shared by every Model built on one FeatureEngine: key by Model instance, never by the
        # config alone (two arms with the same switches but different heads would read each other's terms).
        key = (self._uid, c.fcs_block, c.fcs_k, c.fcs_tau, c.home_adaptive, c.home_tau)
        if key in ds._adapt:
            return ds._adapt[key]
        fcs_sum = home_sum = 0.0
        fcs_n = home_n = 0
        for g in ds.window:
            if not g.in_universe:
                continue
            fcs_row = c.fcs_block and g.game_class == "FBS-FCS" and g.season > ds.season - c.fcs_k
            home_row = (
                c.home_adaptive and g.game_class == "FBS-FBS" and not g.neutral and g.season == ds.season
            )
            if not (fcs_row or home_row):
                continue
            base = self.base_margin_of(g)
            if base is None:
                continue
            assert g.home_score is not None and g.away_score is not None
            r = float(g.home_score - g.away_score) - base
            if fcs_row:
                f = self.fe.features(g.query())
                assert f is not None
                fcs_sum += f.sgn * r  # residual from the FBS side's view
                fcs_n += 1
            if home_row:
                home_sum += r
                home_n += 1
        out = (fcs_sum / (fcs_n + c.fcs_tau), home_sum / (home_n + c.home_tau))
        ds._adapt[key] = out
        return out

    # ------------------------------------------------------------------------------------ predictions
    def point(self, q: Query, t: Any = None, admit: Admit = admitted) -> Point:
        ds = self.fe.context(q, t, admit)
        f = self.fe.features(q, t, admit)
        if f is None:
            raise NoCall("NO_CALL_NO_FEATURES")
        c = self.fit.mcfg
        base = self._base_margin(f)
        mu_t = self._base_total(f)
        if mu_t is None:
            raise NoCall("NO_CALL_NO_LEVEL")
        adj_fcs = adj_home = 0.0
        if c.fcs_block or c.home_adaptive:
            fcs_term, home_term = self.adaptive(ds)
            if c.fcs_block:
                adj_fcs = f.sgn * fcs_term
            if c.home_adaptive and q.game_class == "FBS-FBS" and not q.neutral:
                adj_home = home_term
        return Point(
            q.event_id,
            q.season,
            q.et,
            q.game_class,
            q.neutral,
            f.min_gp,
            base,
            adj_fcs,
            adj_home,
            base + adj_fcs + adj_home,
            mu_t,
            f.sgn,
            ds.n_admitted,
            ds.max_kick,
        )

    def predict(self, q: Query, t: Any = None, admit: Admit = admitted) -> Prediction:
        return self.finish(self.point(q, t, admit))

    def finish(self, p: Point) -> Prediction:
        d = self.fit.dist
        cm, ct = point_covariates(p, d.cond_scale)
        s_m = float(np.exp(np.dot(cm, d.gamma_margin)))
        s_t = float(np.exp(np.dot(ct, d.gamma_total)))
        mpmf = margin_pmf_matrix(np.array([p.mu_margin]), np.array([s_m]), d.family, d.nu_margin, d.key_mult)[
            0
        ]
        tpmf = total_pmf_matrix(np.array([p.mu_total]), np.array([s_t]), d.family, d.nu_total)[0]
        params = {
            "dist_family": d.family,
            "scale_margin": s_m,
            "nu_margin": d.nu_margin,
            "scale_total": s_t,
            "nu_total": d.nu_total,
            "key_mult": None if not d.key_mult else {str(k): v for k, v in d.key_mult.items()},
        }
        return Prediction(p, params, mpmf, tpmf, self.fit.calib)


# ================================================================================================ pipeline
@dataclass(slots=True)
class PipelineResult:
    fit: Fit
    points: dict[str, Point]  # every evaluation-universe game of the requested seasons
    model: Model


def universe_games(frame: Frame, seasons: Iterable[int], token: object | None = None) -> list[Game]:
    """Final evaluation-universe games WITH their scores: sealed seasons need the pin token (``guard_seasons``).

    This is the outcome-carrying accessor. Frame-level access (``frame.games``, ``frame.by_id``) is not guarded; a
    sealed-season outcome read through those is only caught by review (accepted tripwire-only limitation, see
    ``nf_common.guard_seasons``). A caller that needs sealed-season games to PREDICT uses ``universe_queries``.
    """
    keep = set(seasons)
    guard_seasons(keep, token)
    return [g for g in frame.games if g.final and g.in_universe and g.season in keep]


def universe_queries(frame: Frame, seasons: Iterable[int]) -> list[Query]:
    """Outcome-free queries of every evaluation-universe game of ``seasons`` (final or not), any season."""
    keep = set(seasons)
    return [g.query() for g in frame.games if g.in_universe and g.season in keep]


def chronological(games: Iterable[Game]) -> list[Game]:
    return sorted(games, key=lambda g: (g.et, g.kickoff, g.event_id))


def fit_pipeline(
    engine: FeatureEngine,
    mcfg: ModelConfig,
    fit_seasons: Sequence[int] = tuple(range(2017, 2024)),
    predict_seasons: Sequence[int] = (2016, *range(2017, 2025)),
    calib: dict[str, Calibrator] | None = None,
) -> PipelineResult:
    """Fit the heads on ``fit_seasons`` (outcomes of those seasons only), then walk ``predict_seasons`` in order.

    The caller keeps 2025 and 2026 out of both lists; outcomes are read for ``fit_seasons`` only.
    """
    guard_seasons(
        [*fit_seasons, *predict_seasons], None
    )  # sealed seasons are refused before any outcome is read
    fit_set = set(fit_seasons)
    games = chronological(universe_games(engine.frame, set(fit_set) | set(predict_seasons)))
    rows: list[tuple[GameFeat, int, int]] = []
    for g in games:
        if g.season in fit_set:
            f = engine.features(g.query())
            if f is None or (mcfg.t_level is not None and total_row(f, mcfg) is None):
                continue
            assert g.home_score is not None and g.away_score is not None
            rows.append((f, g.home_score - g.away_score, g.total))
    heads = fit_heads(rows, mcfg)
    placeholder = DistFit(mcfg.dist_family, mcfg.cond_scale, [0.0], 1.0, None, [0.0], 1.0)
    model = Model(engine, Fit(mcfg, engine.rcfg, heads, placeholder, calib or {}))
    points: dict[str, Point] = {}
    for g in games:
        try:
            points[g.event_id] = model.point(g.query())
        except NoCall:
            continue
    fit_games = [g for g in games if g.season in fit_set and g.event_id in points]
    dist = fit_dist(
        [points[g.event_id] for g in fit_games],
        [g.home_score - g.away_score for g in fit_games],  # type: ignore[operator]
        [g.total for g in fit_games],
        mcfg,
    )
    model.fit.dist = dist
    return PipelineResult(model.fit, points, model)


def batch_probabilities(model: Model, pts: Sequence[Point]) -> dict[str, np.ndarray]:
    """Vectorised P(home win), mu and scales for many points (uncalibrated)."""
    d = model.fit.dist
    cov = [point_covariates(p, d.cond_scale) for p in pts]
    mu = np.array([p.mu_margin for p in pts])
    scale = np.exp(np.array([c[0] for c in cov]) @ np.array(d.gamma_margin))
    pmf = margin_pmf_matrix(mu, scale, d.family, d.nu_margin, d.key_mult)
    return {"p_home": pmf[:, KEY_OFFSET + 1 :].sum(axis=1), "scale_margin": scale}


# ================================================================================================ checkpoint
def feature_cache_key(snapshot_sha: str, rcfg: RatingConfig, code_sha: str) -> str:
    return canonical_sha256(
        {"v": FEATURE_VERSION, "snapshot": snapshot_sha, "rating": rcfg.key(), "code": code_sha}
    )[:24]


def dump_features(path: Any, feats: dict[Query, GameFeat | None]) -> None:
    """Gzip JSON-lines of {event_id, feature dict} for a feature checkpoint (resume only)."""
    lines = []
    for q, f in sorted(feats.items(), key=lambda kv: kv[0].event_id):
        lines.append(
            json.dumps(
                clean({"event_id": q.event_id, "feat": None if f is None else asdict(f)}), sort_keys=True
            )
        )
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def load_features(path: Any, queries: dict[str, Query]) -> dict[Query, GameFeat | None]:
    out: dict[Query, GameFeat | None] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            q = queries.get(r["event_id"])
            if q is not None:
                out[q] = None if r["feat"] is None else GameFeat(**r["feat"])
    return out
