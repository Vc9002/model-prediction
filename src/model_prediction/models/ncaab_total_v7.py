"""Dedicated NCAAB Game Total (Over/Under) Model v7.

Overhauls ``ncaab-total-v6`` with a 100% locally-servable, market-free, exact-symmetric
point-in-time total and heteroskedastic Student-t uncertainty model calibrated on
walk-forward seasons <= 2025:

1. **Pure Market-Free Total Mean (84 strict H<->A symmetric features)** anchored on
   opponent-adjusted efficiency * projected possessions (``v6t_mean_total``) plus a
   regularized Ridge residual over:
   - Multi-scale scoring & pace-efficiency projections (``V1/V2/V4/V6t/V9``).
   - ``V7r``: Empirical-Bayes 3P% and FT% shooting-luck total regression (team offense +
     defense allowed).
   - ``N1-N4``: Opponent-adjusted four-factor efficiency, 3PA rate, FT points share, and
     player-box foul/steal/block environment sums.
   - ``N6-N8, N12``: Rotation concentration, top-7 injury availability, returning minutes &
     Hollinger Game Score continuity, and continuity-blended prior total rating.
   - ``V8/N11/N5/N9/N10``: Rest buckets, back-to-back x pace fatigue, 7-day workload,
     haversine travel, tempo mismatch, conference-game & neutral-site context.
   - Domain physics interactions: close-game overtime/intentional-foul bump, blowout
     deceleration (``abs(margin)^2``), foul-rate x FTR synergy, and turnover x steal chaos.
2. **Exact Neutral-Site Home/Away Symmetry**: Swapping ``(home, away)`` on a neutral
   court produces the exact same ``expected_total``, ``scale``, and ``over/under``
   probabilities. Zero ``total_line`` dependence in ``expected_total``.
3. **Heteroskedastic Student-t Uncertainty**: Log-linear variance model over early-season
   uncertainty (``early_w``), pace scale, and 3PA perimeter volume with heavy tails
   (``student_t_df = 18.0``) and exact integer-line push exclusion.
4. **Hash-Verified Research Artifact**: ``config/models/research/ncaab-total-v7.json``
   verified via ``artifact_hash`` on load; graceful ``v6`` fallback on non-D1 games.
"""

from __future__ import annotations

import bisect
import logging
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import solve as _spd_solve

from ..domain import parse_utc
from ..features.base import GameRecord
from ..features.ncaab_player_availability import ncaab_season_year
from .base import GamePrediction, GamePredictionBase
from .basketball import UpcomingGame
from .ncaab_spread_v6 import _is_integer_line, _student_t_cdf, load_verified_artifact
from .ncaab_spread_v8 import (
    D1_MIN_GAMES,
    DEFAULT_ARENAS_PATH,
    DEFAULT_BOXSCORES_ROOT,
    DEFAULT_PLAYER_BOXES_ROOT,
    LAM_BASE,
    MU_LAMBDA,
    REST_CUTS,
    LocalFeedCache,
    PriorPlayerSeason,
    SeasonV8State,
    _bucket_index,
    _compute_prior_finals,
    _days_between,
    _et_day_str,
    _haversine_km,
    _side_normal_equations,
    _solve_side_ridge,
    _sparse_normal_equations,
)
from .ncaab_total_v6 import ARTIFACT_PATH as V6_TOTAL_ARTIFACT_PATH
from .ncaab_total_v6 import NCAABTotalModelV6
from .ncaab_v7_serving import load_archive

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
V7_TOTAL_ARTIFACT_PATH = _REPO_ROOT / "config" / "models" / "research" / "ncaab-total-v7.json"
V7_1_TOTAL_ARTIFACT_PATH = _REPO_ROOT / "config" / "models" / "research" / "ncaab-total-v7.1.json"
DEFAULT_STATS_ROOT = _REPO_ROOT / "data" / "raw" / "ncaab"
DEFAULT_BOXSCORES_ROOTS = (DEFAULT_BOXSCORES_ROOT,)
DEFAULT_PLAYER_BOXES_ROOTS = (DEFAULT_PLAYER_BOXES_ROOT,)

NCAAB_TOTAL_V7_VERSION = "ncaab-total-v7"
NCAAB_TOTAL_V7_1_VERSION = "ncaab-total-v7.1"

DEFAULT_TOTAL_MU = 142.0
HL_V2_FAST = 4.0
HL_V2_SLOW = 15.0
HL_V6T_LONG = 60.0
EWMA_N9_ALPHA = 0.25
V9_TOT_G0 = 6.0
V7_M3 = (100.0, 250.0, 500.0)
V7_MFT = (100.0, 300.0)

# Canonical 84-feature order matching eval_total_v7 & frozen JSON artifact
V7_TOTAL_FEATURE_NAMES: tuple[str, ...] = (
    # 1. Core scoring & pace-efficiency totals (25)
    "v1_l1_total",
    "v1_l1_total_diff_anc",
    "v1_l3_total",
    "v1_l3_total_diff_anc",
    "v1_l10_total",
    "v1_l10_total_diff_anc",
    "v2_h15_total",
    "v2_h15_total_diff_anc",
    "v2_h8_total",
    "v2_h8_total_diff_anc",
    "v2_h4_total",
    "v2_h4_total_diff_anc",
    "v6t_mean_total",
    "v6t_h60_total",
    "v6t_h60_total_diff_anc",
    "raw_avg_total",
    "raw_avg_total_diff_anc",
    "v4_k3_total",
    "v4_k3_total_diff_anc",
    "v4_k6_total",
    "v4_k6_total_diff_anc",
    "v4_k12_total",
    "v4_k12_total_diff_anc",
    "v9_total",
    "v9_total_diff_anc",
    # Wait: include trend slopes too (2) -> 27 core
    "v2_trend_slope",
    "v6t_recency_gap",
    # 2. V7r shooting luck total regression (5)
    "v7r_3p_m100_total",
    "v7r_3p_m250_total",
    "v7r_3p_m500_total",
    "v7r_ft_m100_total",
    "v7r_ft_m300_total",
    # 3. N1-N4 box efficiency & player foul/steal/block sums (15)
    "n1_efg_o_sum",
    "n2_efg_d_sum",
    "n1_tov_o_sum",
    "n2_tov_d_sum",
    "n1_orb_o_sum",
    "n2_orb_d_sum",
    "n1_ftr_o_sum",
    "n2_ftr_d_sum",
    "n3_par3_o_sum",
    "n3_par3_d_sum",
    "n3_ftpts_o_sum",
    "n3_ftpts_d_sum",
    "n4_stl_sum",
    "n4_blk_sum",
    "n4_pf_sum",
    # 4. N6-N8, N12 rotation/availability/continuity sums (10)
    "n6_bench_share_sum",
    "n6_min_hhi_sum",
    "n6_top_usage_sum",
    "n6_top5_min_share_sum",
    "n7_avail_top7_prev1_sum",
    "n7_top7_minutes_share_out_3plus_sum",
    "n8_continuity_same_team_sum",
    "n8_ret_min_share_same_sum",
    "n8_ret_gmsc_share_same_sum",
    "n12_prior_ret_tot_sum",
    # 5. V8 / N11 schedule, rest & travel sums (9)
    "rest_days_sum",
    "n11_games_last7_sum",
    "n11_travel_km_sum",
    "n11_tz_change_sum",
    "v8_rest_b0_sum",
    "v8_rest_b1_sum",
    "v8_rest_b2_sum",
    "v8_rest_b3_sum",
    "v8_rest_b4_sum",
    # 6. Form / tempo mismatch / context (13)
    "n9_margin_sd_sum",
    "n9_ewma_minus_mean_sum",
    "n5_tempo_absdiff",
    "n5_slow_share",
    "neutral",
    "n10_conf_game",
    "early_w",
    "n_min",
    "abs_v1_margin",
    "abs_v3_margin",
    "early_x_v9",
    "early_x_v4k12",
    "conf_x_slow",
    # 7. Total physics interactions (7)
    "close_game_p",
    "blowout_sq",
    "pf_x_ftr",
    "tov_x_stl",
    "par3_x_efg",
    "b2b_x_fast",
    "early_x_n12",
)


def _solve_total_ridge_matrix(
    hi: np.ndarray,
    ai: np.ndarray,
    tot: np.ndarray,
    weights: np.ndarray,
    n: int,
    lams: Sequence[float],
    mu0: float,
) -> dict[float, np.ndarray]:
    """Solve ``tot_g ~ mu + S_h + S_a`` across one or more ridge penalties reusing normal eqs."""
    k = len(hi)
    cols = np.stack([hi, ai, np.full(k, n)], 1).astype(int)
    vals = np.ones((k, 3), dtype=float)
    G, B = _sparse_normal_equations(cols, vals, weights, tot[:, None], n + 1)
    rhs0 = B[:, 0]
    out: dict[float, np.ndarray] = {}
    for lam in lams:
        reg = np.concatenate([np.full(n, float(lam)), [MU_LAMBDA]])
        target = np.zeros(n + 1, dtype=float)
        target[n] = mu0
        A = G.copy()
        A[np.diag_indices_from(A)] += reg
        out[float(lam)] = _spd_solve(A, rhs0 + reg * target, assume_a="pos", overwrite_a=True)
    return out


def compute_prior_total_finals(
    prior_games: Sequence[GameRecord],
    prev_tot: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute end-of-season team total rating priors from a completed prior season."""
    if not prior_games:
        return prev_tot
    counts: Counter[str] = Counter()
    for g in prior_games:
        counts[g.home_team] += 1
        counts[g.away_team] += 1
    d1 = sorted(t for t, c in counts.items() if c >= D1_MIN_GAMES)
    idx = {t: i for i, t in enumerate(d1)}
    n = len(d1)
    d1_games = [g for g in prior_games if g.home_team in idx and g.away_team in idx]
    if not d1_games or n == 0:
        return prev_tot

    hi = np.array([idx[g.home_team] for g in d1_games], dtype=int)
    ai = np.array([idx[g.away_team] for g in d1_games], dtype=int)
    tot = np.array([float(g.home_score + g.away_score) for g in d1_games], dtype=float)
    mu0 = float(prev_tot["total_mu"]) if prev_tot else DEFAULT_TOTAL_MU
    sol = _solve_total_ridge_ridge_one(hi, ai, tot, np.ones(len(d1_games)), n, 12.0, mu0)
    return {
        "S_tot": {t: float(sol[i]) for t, i in idx.items()},
        "total_mu": float(sol[n]),
    }


def _solve_total_ridge_ridge_one(
    hi: np.ndarray,
    ai: np.ndarray,
    tot: np.ndarray,
    weights: np.ndarray,
    n: int,
    lam: float,
    mu0: float,
) -> np.ndarray:
    return _solve_total_ridge_matrix(hi, ai, tot, weights, n, (lam,), mu0)[float(lam)]


def export_hgb_trees(hgb_model: Any) -> dict[str, Any]:
    """Serialize a fitted ``HistGradientBoostingRegressor`` to pure JSON trees."""
    trees: list[list[dict[str, Any]]] = []
    for pred_row in hgb_model._predictors:
        nodes = [
            {
                "v": float(nd["value"]),
                "f": int(nd["feature_idx"]),
                "th": float(nd["num_threshold"]),
                "mgl": bool(nd["missing_go_to_left"]),
                "l": int(nd["left"]),
                "r": int(nd["right"]),
                "leaf": bool(nd["is_leaf"]),
            }
            for nd in pred_row[0].nodes
        ]
        trees.append(nodes)
    return {"baseline": float(hgb_model._baseline_prediction[0, 0]), "trees": trees}


def predict_hgb_trees_batch(trees_payload: Mapping[str, Any], Xmat: np.ndarray) -> np.ndarray:
    """Evaluate JSON-serialized GBDT residual trees across a batch with exact sklearn NaN parity."""
    out = np.full(Xmat.shape[0], float(trees_payload["baseline"]), dtype=float)
    for nodes in trees_payload["trees"]:
        idx = np.zeros(Xmat.shape[0], dtype=int)
        while True:
            leaves = np.array([nodes[i]["leaf"] for i in idx], dtype=bool)
            if leaves.all():
                out += np.array([nodes[i]["v"] for i in idx], dtype=float)
                break
            for row_i in np.flatnonzero(~leaves):
                nd = nodes[idx[row_i]]
                val = Xmat[row_i, nd["f"]]
                if math.isnan(val):
                    idx[row_i] = nd["l"] if nd["mgl"] else nd["r"]
                elif val <= nd["th"]:
                    idx[row_i] = nd["l"]
                else:
                    idx[row_i] = nd["r"]
    return out


def predict_hgb_trees_one(trees_payload: Mapping[str, Any], x_raw: np.ndarray) -> float:
    """Fast single-game traversal over pure-JSON residual trees."""
    tot = float(trees_payload["baseline"])
    for nodes in trees_payload["trees"]:
        idx = 0
        while not nodes[idx]["leaf"]:
            nd = nodes[idx]
            val = float(x_raw[nd["f"]])
            if math.isnan(val):
                idx = nd["l"] if nd["mgl"] else nd["r"]
            elif val <= nd["th"]:
                idx = nd["l"]
            else:
                idx = nd["r"]
        tot += float(nodes[idx]["v"])
    return tot


class SeasonTotalV7State(SeasonV8State):
    """Extends ``SeasonV8State`` with causal multi-scale total solvers & rotation stats."""

    def __init__(
        self,
        season: int,
        season_games: Sequence[GameRecord],
        known_d1: set[str],
        feeds: LocalFeedCache,
        fin1: dict[str, Any] | None,
        fin2: dict[str, Any] | None,
        tot_fin1: dict[str, Any] | None,
        prior_pb: PriorPlayerSeason | None,
        conferences: Mapping[str, str],
    ) -> None:
        super().__init__(season, season_games, known_d1, feeds, fin1, fin2, prior_pb, conferences)
        self.tot_fin1 = tot_fin1
        self.tot_mu = float(tot_fin1["total_mu"]) if tot_fin1 else DEFAULT_TOTAL_MU
        self.conf_tot_prior: dict[str, float] = {}
        if tot_fin1:
            by_c: dict[str, list[float]] = defaultdict(list)
            for t, c in conferences.items():
                if t in tot_fin1["S_tot"]:
                    by_c[c].append(tot_fin1["S_tot"][t])
            self.conf_tot_prior = {c: float(np.mean(vs)) for c, vs in by_c.items() if vs}

        self.game_total = np.array([float(g.home_score + g.away_score) for g in self.games], dtype=float)
        self._t_totals: dict[str, list[float]] = defaultdict(list)
        self._t_margins: dict[str, list[float]] = defaultdict(list)

    def advance_to(self, k: int) -> None:
        prev = self._cursor
        super().advance_to(k)
        for i in range(prev, self._cursor):
            g = self.games[i]
            tot = float(g.home_score + g.away_score)
            m = float(g.home_score - g.away_score)
            self._t_totals[g.home_team].append(tot)
            self._t_totals[g.away_team].append(tot)
            self._t_margins[g.home_team].append(m)
            self._t_margins[g.away_team].append(-m)

    def solve_total_day_state(self, k: int) -> dict[str, Any]:
        """Solve ``SeasonV8State`` day state plus total-specific multi-scale ridge systems."""
        st = super().solve_day_state(k)
        n = self.n
        hi, ai, tot = self.hidx[:k], self.aidx[:k], self.game_total[:k]
        if k > 0 and n > 0:
            t_sols = _solve_total_ridge_matrix(hi, ai, tot, np.ones(k), n, (3.0, 6.0, 12.0), self.tot_mu)
            tot_k3, tot_k6, tot_k12 = t_sols[3.0], t_sols[6.0], t_sols[12.0]

            n_before = st["n_games"]
            age_all = 0.5 * ((n_before[hi] - 1 - self.rank_h[:k]) + (n_before[ai] - 1 - self.rank_a[:k]))
            age_pos = np.maximum(age_all, 0.0)
            tot_h4 = _solve_total_ridge_ridge_one(
                hi, ai, tot, 0.5 ** (age_pos / HL_V2_FAST), n, LAM_BASE, self.tot_mu
            )
            tot_h15 = _solve_total_ridge_ridge_one(
                hi, ai, tot, 0.5 ** (age_pos / HL_V2_SLOW), n, LAM_BASE, self.tot_mu
            )
        else:
            z = np.zeros(n + 1, dtype=float)
            z[n] = self.tot_mu
            tot_k3 = tot_k6 = tot_k12 = tot_h4 = tot_h15 = z

        bi = np.flatnonzero(self.box_ok[:k])
        box_hl60 = None
        if len(bi) > 0 and n > 0:
            off = np.concatenate([self.hidx[bi], self.aidx[bi]])
            dfn = np.concatenate([self.aidx[bi], self.hidx[bi]])
            vs = np.concatenate([0.5 * self.venue[bi], -0.5 * self.venue[bi]])
            Y0 = np.vstack([self.Y_h[bi, :1], self.Y_a[bi, :1]])
            n_before = st["n_games"]
            age_b = 0.5 * (
                (n_before[self.hidx[bi]] - 1 - self.rank_h[bi])
                + (n_before[self.aidx[bi]] - 1 - self.rank_a[bi])
            )
            w60 = np.tile(0.5 ** (np.maximum(age_b, 0.0) / HL_V6T_LONG), 2)
            Gw, Bw = _side_normal_equations(off, dfn, vs, w60, Y0, n)
            box_hl60 = _solve_side_ridge(Gw, Bw, n, LAM_BASE, self.box_h[:1], self.box_mu[:1])[:, 0]

        st.update(
            {
                "tot_k3": tot_k3,
                "tot_k6": tot_k6,
                "tot_k12": tot_k12,
                "tot_h4": tot_h4,
                "tot_h15": tot_h15,
                "box_hl60": box_hl60,
            }
        )
        return st

    def _luck_total(self, th: str, ta: str, m: float, lg: float, pts: float, is_ft: bool) -> float:
        """Exact home/away symmetric 3P/FT shooting luck regression signal for combined scoring."""
        off = 4 if is_ft else 0
        s_val = 0.0
        for t in (th, ta):
            st = self._tp[t]
            tm, tat, om, oat = st[off], st[off + 1], st[off + 2], st[off + 3]
            if is_ft and (tat < 30.0 or oat < 30.0):
                return float("nan")
            if (not is_ft) and (tat < 40.0 or oat < 40.0):
                return float("nan")
            s_val += ((tm + m * lg) / (tat + m) - lg) * pts + ((om + m * lg) / (oat + m) - lg) * pts
        return float(s_val)

    def _team_rotation_conc(self, team: str) -> tuple[float, float, float]:
        """Compute (bench_share, min_hhi, top5_min_share) strictly from accumulated player mins."""
        mins = self._pb_mins.get(team)
        if not mins:
            return float("nan"), float("nan"), float("nan")
        tot = sum(mins.values())
        if tot <= 0.0:
            return float("nan"), float("nan"), float("nan")
        s = sorted(mins.values(), reverse=True)
        top5 = sum(s[:5]) / tot
        bench = 1.0 - top5
        hhi = sum((v / tot) ** 2 for v in s)
        return float(bench), float(hhi), float(top5)

    def _team_form(self, team: str) -> tuple[float, float, float, float, float, float]:
        """Compute (l1_tot, l3_tot, l10_tot, raw_tot, margin_sd, ewma_minus_mean)."""
        tots = self._t_totals.get(team)
        margs = self._t_margins.get(team)
        if not tots:
            return (float("nan"),) * 6
        l1 = float(tots[-1])
        l3 = float(np.mean(tots[-3:]))
        l10 = float(np.mean(tots[-10:]))
        raw_t = float(np.mean(tots))
        if margs and len(margs) >= 3:
            m_arr = np.asarray(margs, dtype=float)
            sd = float(np.std(m_arr, ddof=1))
            w = (1.0 - EWMA_N9_ALPHA) ** np.arange(len(m_arr) - 1, -1, -1, dtype=float)
            ewma = float(np.sum(w * m_arr) / np.sum(w))
            em_diff = ewma - float(np.mean(m_arr))
        else:
            sd = float("nan")
            em_diff = float("nan")
        return l1, l3, l10, raw_t, sd, em_diff

    def total_feature_vector(
        self,
        upcoming: UpcomingGame,
        day: str,
        st: dict[str, Any],
        arenas: Mapping[str, tuple[float, float, float | None]],
    ) -> tuple[float, np.ndarray, float, float, float] | None:
        """Return ``(anchor, raw_features_84, early_w, par3_sum, n_min)`` or ``None`` if non-D1."""
        th, ta = upcoming.home_team, upcoming.away_team
        ih, ia = self.idx.get(th), self.idx.get(ta)
        if ih is None or ia is None:
            return None

        n = self.n
        nh, na = int(st["n_games"][ih]), int(st["n_games"][ia])
        n_min = float(min(nh, na))
        early_w = 1.0 / (1.0 + max(n_min, 0.0) / 8.0)
        neut = bool(upcoming.neutral_site)
        v = 0.0 if neut else 1.0
        have = nh > 0 and na > 0

        # Rolling score windows (exact symmetric averages over H & A recent games)
        fh = self._team_form(th)
        fa = self._team_form(ta)
        if have:
            v1_l1 = 0.5 * (fh[0] + fa[0])
            v1_l3 = 0.5 * (fh[1] + fa[1])
            v1_l10 = 0.5 * (fh[2] + fa[2])
            raw_avg = 0.5 * (fh[3] + fa[3])
            n9_msd = fh[4] + fa[4] if not (math.isnan(fh[4]) or math.isnan(fa[4])) else float("nan")
            n9_em = fh[5] + fa[5] if not (math.isnan(fh[5]) or math.isnan(fa[5])) else float("nan")
        else:
            v1_l1 = v1_l3 = v1_l10 = raw_avg = n9_msd = n9_em = float("nan")

        # Multi-scale game-total ridge predictions
        def _pred_tot(vec: np.ndarray) -> float:
            return float(vec[n] + vec[ih] + vec[ia])

        v4_k3 = _pred_tot(st["tot_k3"]) if have else float("nan")
        v4_k6 = _pred_tot(st["tot_k6"]) if have else float("nan")
        v4_k12 = _pred_tot(st["tot_k12"]) if have else float("nan")
        v2_h4 = _pred_tot(st["tot_h4"]) if have else float("nan")
        v2_h15 = _pred_tot(st["tot_h15"]) if have else float("nan")

        # Box & tempo predictions (exact neutral-centered H <-> A symmetric totals!)
        bh = int(st["box_counts"][ih])
        ba = int(st["box_counts"][ia])
        box_have = st["box"] is not None and bh > 0 and ba > 0
        v6t_mean = v6t_h60 = v2_h8 = float("nan")
        v1_l3_margin = 0.0
        slow_c = absd_c = float("nan")
        box_o_sum = [float("nan")] * 6
        box_d_sum = [float("nan")] * 6
        pl_sum = [float("nan")] * 3
        par3_sum = 0.76

        if box_have:
            box = st["box"]
            T = st["T"]
            poss = float(T[n] + T[ih] + T[ia])
            e = box[:, 0]
            # Note: +0.5*v*e[2n] and -0.5*v*e[2n] cancel exactly in (eh + ea) -> symmetric!
            eh_m = float(e[2 * n + 1] + e[ih] - e[n + ia] + 0.5 * v * e[2 * n])
            ea_m = float(e[2 * n + 1] + e[ia] - e[n + ih] - 0.5 * v * e[2 * n])
            v1_l3_margin = (eh_m - ea_m) * poss / 100.0
            v6t_mean = (2.0 * e[2 * n + 1] + e[ih] + e[ia] - e[n + ia] - e[n + ih]) * poss / 100.0

            e8 = st["box_hl8"]
            v2_h8 = (2.0 * e8[2 * n + 1] + e8[ih] + e8[ia] - e8[n + ia] - e8[n + ih]) * poss / 100.0

            e60 = st["box_hl60"]
            if e60 is not None:
                v6t_h60 = (
                    (2.0 * e60[2 * n + 1] + e60[ih] + e60[ia] - e60[n + ia] - e60[n + ih]) * poss / 100.0
                )

            for idx_b, j in enumerate(range(1, 7)):
                col = box[:, j]
                # Center around 2 * col_mu so values are comparable to library O/D sums
                box_o_sum[idx_b] = float(2.0 * col[2 * n + 1] + col[ih] + col[ia])
                box_d_sum[idx_b] = float(2.0 * col[2 * n + 1] - col[n + ih] - col[n + ia])
            if not math.isnan(box_o_sum[4]):
                par3_sum = box_o_sum[4]

            lh_t = float(T[n] / 2.0 + T[ih])
            la_t = float(T[n] / 2.0 + T[ia])
            if lh_t + la_t > 0.0:
                slow_c = min(lh_t, la_t) / (lh_t + la_t)
                absd_c = abs(lh_t - la_t)

            pl = st["player"]
            if pl is not None:
                for pj in range(3):
                    pcol = pl[:, pj]
                    pl_sum[pj] = float(2.0 * pcol[2 * n + 1] + pcol[ih] + pcol[ia])

        # Raw margin magnitude for OT/blowout closeness (100% H<->A symmetric at neutral=True)
        R_raw = st["R_raw"]
        v3_raw_margin = float(R_raw[ih] - R_raw[ia] + v * R_raw[n])
        if not box_have:
            v1_l3_margin = v3_raw_margin

        # Player availability & continuity
        pm_h = self._team_player_metrics(th)
        pm_a = self._team_player_metrics(ta)

        # Prior total carryover (N12_tot & V9_total) and clean prior_anchor
        prior_anchor = self.tot_mu
        if self.tot_fin1 is not None:
            s_tot_prev = self.tot_fin1["S_tot"]
            pt_h = s_tot_prev.get(th)
            pt_a = s_tot_prev.get(ta)
            ch_c = self.conferences.get(th, "")
            ca_c = self.conferences.get(ta, "")
            ct_h = self.conf_tot_prior.get(ch_c, 0.0)
            ct_a = self.conf_tot_prior.get(ca_c, 0.0)
            p_base_h = pt_h if pt_h is not None else ct_h
            p_base_a = pt_a if pt_a is not None else ct_a
            if pm_h["has_prior"] > 0 and pm_a["has_prior"] > 0:
                ret_h = min(max(pm_h["ret_min_share_same"] + pm_h["ret_min_share_transfer_in"], 0.0), 1.0)
                ret_a = min(max(pm_a["ret_min_share_same"] + pm_a["ret_min_share_transfer_in"], 0.0), 1.0)
                p_h = ret_h * p_base_h + (1.0 - ret_h) * ct_h
                p_a = ret_a * p_base_a + (1.0 - ret_a) * ct_a
            else:
                p_h = 0.6 * p_base_h + 0.4 * ct_h
                p_a = 0.6 * p_base_a + 0.4 * ct_a
            prior_anchor = float(self.tot_mu + p_h + p_a)

        # Anchor cascade (smooth prior carryover when n_min is tiny or box data absent)
        if getattr(self, "early_prior_anchor", False):
            raw_anc = prior_anchor
            for cand in (v6t_mean, v1_l3, raw_avg, v4_k6):
                if not math.isnan(cand):
                    raw_anc = float(cand)
                    break
            w_curr = min(max(n_min / 6.0, 0.0), 1.0) if have else 0.0
            anchor = float(w_curr * raw_anc + (1.0 - w_curr) * prior_anchor)
        else:
            anchor = self.tot_mu
            for cand in (v6t_mean, v1_l3, raw_avg, v4_k6):
                if not math.isnan(cand):
                    anchor = float(cand)
                    break

        # Shooting luck total
        if have:
            v7r_3_100 = self._luck_total(th, ta, V7_M3[0], self.league_3p, 3.0, False)
            v7r_3_250 = self._luck_total(th, ta, V7_M3[1], self.league_3p, 3.0, False)
            v7r_3_500 = self._luck_total(th, ta, V7_M3[2], self.league_3p, 3.0, False)
            v7r_ft_100 = self._luck_total(th, ta, V7_MFT[0], self.league_ft, 1.0, True)
            v7r_ft_300 = self._luck_total(th, ta, V7_MFT[1], self.league_ft, 1.0, True)
        else:
            v7r_3_100 = v7r_3_250 = v7r_3_500 = v7r_ft_100 = v7r_ft_300 = float("nan")

        # Schedule & arena travel (exact symmetric sum for H + A!)
        rest_b_sum = [0.0] * 5
        rest_d_h = rest_d_a = float("nan")
        g7_sum = 0.0
        km_h = km_a = tz_h = tz_a = 0.0
        has_tr_h = has_tr_a = False
        game_loc = None if neut else arenas.get(th)

        for is_home, t in ((True, th), (False, ta)):
            sc = self.sched.get(t, ())
            j = bisect.bisect_left(sc, day)
            prev_day = sc[j - 1] if j > 0 else None
            rest = float(_days_between(prev_day, day)) if prev_day else None
            b_r = _bucket_index(rest if rest is not None else 99.0, REST_CUTS)
            rest_b_sum[b_r] += 1.0
            g7_sum += float(sum(1 for d in sc[:j] if _days_between(d, day) <= 7))
            own = arenas.get(t)
            if own is not None and game_loc is not None:
                km = _haversine_km(own[0], own[1], game_loc[0], game_loc[1])
                tz = float(abs(round(game_loc[1] / 15.0) - round(own[1] / 15.0)))
                if is_home:
                    km_h, tz_h, has_tr_h = km, tz, True
                else:
                    km_a, tz_a, has_tr_a = km, tz, True
            if rest is not None:
                if is_home:
                    rest_d_h = rest
                else:
                    rest_d_a = rest

        rest_days_sum = (
            rest_d_h + rest_d_a if not (math.isnan(rest_d_h) or math.isnan(rest_d_a)) else float("nan")
        )
        both_tr = has_tr_h and has_tr_a
        km_sum = (km_h + km_a) if (neut or both_tr) else float("nan")
        tz_sum = (tz_h + tz_a) if (neut or both_tr) else float("nan")

        # Player rotation concentration & carryover
        rc_h = self._team_rotation_conc(th)
        rc_a = self._team_rotation_conc(ta)

        def _sum_valid(vh: float, va: float, active: bool) -> float:
            return float(vh + va) if active else float("nan")

        avail_ok = pm_h["has_avail"] > 0 and pm_a["has_avail"] > 0
        prior_ok = pm_h["has_prior"] > 0 and pm_a["has_prior"] > 0 and self.tot_fin1 is not None
        rot_ok = not (math.isnan(rc_h[0]) or math.isnan(rc_a[0]))
        usage_ok = len(self._pb_hist.get(th, ())) > 0 and len(self._pb_hist.get(ta, ())) > 0

        bench_sum = (rc_h[0] + rc_a[0]) if rot_ok else float("nan")
        hhi_sum = (rc_h[1] + rc_a[1]) if rot_ok else float("nan")
        top5_sum = (rc_h[2] + rc_a[2]) if rot_ok else float("nan")
        usage_sum = _sum_valid(pm_h["top_usage"], pm_a["top_usage"], usage_ok)
        avail_sum = _sum_valid(pm_h["avail_top7_prev1"], pm_a["avail_top7_prev1"], avail_ok)
        out3_sum = _sum_valid(
            pm_h["top7_minutes_share_out_3plus"], pm_a["top7_minutes_share_out_3plus"], avail_ok
        )
        cont_sum = _sum_valid(pm_h["continuity_same_team"], pm_a["continuity_same_team"], prior_ok)
        rmin_sum = _sum_valid(pm_h["ret_min_share_same"], pm_a["ret_min_share_same"], prior_ok)
        rgmsc_sum = _sum_valid(pm_h["ret_gmsc_share_same"], pm_a["ret_gmsc_share_same"], prior_ok)

        # Prior total carryover (N12_tot & V9_total)
        if prior_ok and self.tot_fin1 is not None:
            s_tot_prev = self.tot_fin1["S_tot"]
            pt_h = s_tot_prev.get(th)
            pt_a = s_tot_prev.get(ta)
            ch_c = self.conferences.get(th, "")
            ca_c = self.conferences.get(ta, "")
            ct_h = self.conf_tot_prior.get(ch_c, 0.0)
            ct_a = self.conf_tot_prior.get(ca_c, 0.0)
            ret_h = min(max(pm_h["ret_min_share_same"] + pm_h["ret_min_share_transfer_in"], 0.0), 1.0)
            ret_a = min(max(pm_a["ret_min_share_same"] + pm_a["ret_min_share_transfer_in"], 0.0), 1.0)
            p_h = ret_h * (pt_h if pt_h is not None else ct_h) + (1.0 - ret_h) * ct_h
            p_a = ret_a * (pt_a if pt_a is not None else ct_a) + (1.0 - ret_a) * ct_a
            n12_tot_sum = (
                float(pt_h * pm_h["ret_min_share_same"] + pt_a * pm_a["ret_min_share_same"])
                if (pt_h is not None and pt_a is not None)
                else float("nan")
            )
            k12 = st["tot_k12"]
            v9_h = (nh * float(k12[ih]) + V9_TOT_G0 * p_h) / (nh + V9_TOT_G0)
            v9_a = (na * float(k12[ia]) + V9_TOT_G0 * p_a) / (na + V9_TOT_G0)
            v9_total = float(float(k12[n]) + v9_h + v9_a)
        else:
            n12_tot_sum = float("nan")
            v9_total = float("nan")

        ch = self.conferences.get(th, "")
        ca = self.conferences.get(ta, "")
        conf_game = 1.0 if (ch and ca and ch == ca) else 0.0
        neutral_f = 1.0 if neut else 0.0

        # Domain physics interactions
        abs_m1 = abs(v1_l3_margin)
        abs_m3 = abs(v3_raw_margin)
        close_game_p = math.exp(-0.5 * (abs_m1 / 6.0) ** 2)
        blowout_sq = min(abs_m1, 25.0) ** 2
        pf_sum_v = pl_sum[2] if not math.isnan(pl_sum[2]) else 50.1
        ftr_sum_v = box_o_sum[3] if not math.isnan(box_o_sum[3]) else 0.65
        tov_sum_v = box_o_sum[1] if not math.isnan(box_o_sum[1]) else 0.36
        stl_sum_v = pl_sum[0] if not math.isnan(pl_sum[0]) else 19.2
        efg_sum_v = box_o_sum[0] if not math.isnan(box_o_sum[0]) else 1.0
        slow_v = slow_c if not math.isnan(slow_c) else 0.5

        def _danc(val: float) -> float:
            return (val - anchor) if not math.isnan(val) else float("nan")

        v2_slope = (v2_h4 - v2_h15) if not (math.isnan(v2_h4) or math.isnan(v2_h15)) else float("nan")
        v6t_gap = (v6t_h60 - v6t_mean) if not (math.isnan(v6t_h60) or math.isnan(v6t_mean)) else float("nan")
        early_x_v9 = early_w * ((v9_total - anchor) if not math.isnan(v9_total) else 0.0)
        early_x_v4k12 = early_w * ((v4_k12 - anchor) if not math.isnan(v4_k12) else 0.0)
        conf_x_slow = conf_game * (slow_v - 0.5)
        early_x_n12 = early_w * n12_tot_sum if not math.isnan(n12_tot_sum) else 0.0

        feats = np.array(
            [
                v1_l1,
                _danc(v1_l1),
                v1_l3,
                _danc(v1_l3),
                v1_l10,
                _danc(v1_l10),
                v2_h15,
                _danc(v2_h15),
                v2_h8,
                _danc(v2_h8),
                v2_h4,
                _danc(v2_h4),
                v6t_mean,
                v6t_h60,
                _danc(v6t_h60),
                raw_avg,
                _danc(raw_avg),
                v4_k3,
                _danc(v4_k3),
                v4_k6,
                _danc(v4_k6),
                v4_k12,
                _danc(v4_k12),
                v9_total,
                _danc(v9_total),
                v2_slope,
                v6t_gap,
                v7r_3_100,
                v7r_3_250,
                v7r_3_500,
                v7r_ft_100,
                v7r_ft_300,
                box_o_sum[0],
                box_d_sum[0],
                box_o_sum[1],
                box_d_sum[1],
                box_o_sum[2],
                box_d_sum[2],
                box_o_sum[3],
                box_d_sum[3],
                box_o_sum[4],
                box_d_sum[4],
                box_o_sum[5],
                box_d_sum[5],
                pl_sum[0],
                pl_sum[1],
                pl_sum[2],
                bench_sum,
                hhi_sum,
                usage_sum,
                top5_sum,
                avail_sum,
                out3_sum,
                cont_sum,
                rmin_sum,
                rgmsc_sum,
                n12_tot_sum,
                rest_days_sum,
                g7_sum,
                km_sum,
                tz_sum,
                rest_b_sum[0],
                rest_b_sum[1],
                rest_b_sum[2],
                rest_b_sum[3],
                rest_b_sum[4],
                n9_msd,
                n9_em,
                absd_c,
                slow_c,
                neutral_f,
                conf_game,
                early_w,
                n_min,
                abs_m1,
                abs_m3,
                early_x_v9,
                early_x_v4k12,
                conf_x_slow,
                close_game_p,
                blowout_sq,
                pf_sum_v * ftr_sum_v,
                tov_sum_v * stl_sum_v,
                par3_sum * efg_sum_v,
                rest_b_sum[0] * (1.0 - slow_v),
                early_x_n12,
            ],
            dtype=float,
        )
        return anchor, feats, early_w, par3_sum, n_min


class NCAABTotalModelV7:
    """NCAAB Over/Under Total Model v7 (market-free residual ridge + heteroskedastic Student-t)."""

    def __init__(
        self,
        *,
        feature_names: Sequence[str] = V7_TOTAL_FEATURE_NAMES,
        feature_means: Sequence[float] | None = None,
        feature_scales: Sequence[float] | None = None,
        ridge_weights: Sequence[float] | None = None,
        intercept: float = 0.0,
        scale_b0: float = math.log(16.0),
        scale_b_ew: float = 0.05,
        scale_b_pace: float = 0.068,
        scale_b_par3: float = 0.008,
        scale_multiplier: float = 1.045,
        scale_mode: str = "exp",
        scale_base: float = 18.2,
        scale_ew_linear: float = 0.30,
        early_prior_anchor: bool = False,
        hgb_trees: Mapping[str, Any] | None = None,
        hgb_weight: float = 0.0,
        student_t_df: float = 18.0,
        min_edge: float = 0.05,
        max_edge: float = 0.12,
        base_units: float = 1.0,
        max_units: float = 2.0,
        dynamic_sizing_enabled: bool = True,
        version: str = NCAAB_TOTAL_V7_VERSION,
        archive_path: Path | str | None = None,
        stats_root: Path | str | None = None,
        boxscores_roots: Sequence[Path | str] | None = None,
        player_boxes_roots: Sequence[Path | str] | None = None,
        arenas_path: Path | str | None = None,
        conference_paths: Sequence[Path | str] | None = None,
        fallback_v6: NCAABTotalModelV6 | None = None,
    ) -> None:
        if tuple(feature_names) != V7_TOTAL_FEATURE_NAMES:
            raise ValueError("feature_names mismatch against canonical V7_TOTAL_FEATURE_NAMES")
        n_feat = len(V7_TOTAL_FEATURE_NAMES)
        means = (
            np.zeros(n_feat, dtype=float) if feature_means is None else np.asarray(feature_means, dtype=float)
        )
        scales = (
            np.ones(n_feat, dtype=float)
            if feature_scales is None
            else np.asarray(feature_scales, dtype=float)
        )
        wts = (
            np.zeros(n_feat, dtype=float) if ridge_weights is None else np.asarray(ridge_weights, dtype=float)
        )
        if means.shape != (n_feat,) or scales.shape != (n_feat,) or wts.shape != (n_feat,):
            raise ValueError(
                f"expected shape ({n_feat},), got means={means.shape}, scales={scales.shape}, wts={wts.shape}"
            )
        if np.any(scales <= 0.0):
            raise ValueError("feature_scales must be strictly positive")

        self.version = version
        self.league = "NCAAB"
        self.sport = "ncaab"
        self.feature_names = tuple(feature_names)
        self.feature_means = means
        self.feature_scales = scales
        self.ridge_weights = wts
        self.effective_coef = wts / scales
        self.intercept = float(intercept)
        self.scale_b0 = float(scale_b0)
        self.scale_b_ew = float(scale_b_ew)
        self.scale_b_pace = float(scale_b_pace)
        self.scale_b_par3 = float(scale_b_par3)
        self.scale_multiplier = float(scale_multiplier)
        self.scale_mode = str(scale_mode)
        self.scale_base = float(scale_base)
        self.scale_ew_linear = float(scale_ew_linear)
        self.early_prior_anchor = bool(early_prior_anchor)
        self.hgb_trees = hgb_trees
        self.hgb_weight = float(hgb_weight)
        self.student_t_df = float(student_t_df)
        self.min_edge = float(min_edge)
        self.max_edge = float(max_edge)
        self.base_units = float(base_units)
        self.max_units = float(max_units)
        self.dynamic_sizing_enabled = bool(dynamic_sizing_enabled)
        self.model_artifact_hash: str | None = None

        self._archive = load_archive(archive_path) if archive_path is not None else load_archive()
        self._conferences_by_season = dict(self._archive.conferences)
        self._team_confs_fallback = self._get_fallback().team_conferences if fallback_v6 is not None else None
        self._feeds = LocalFeedCache(
            archive=self._archive,
            stats_root=Path(stats_root) if stats_root is not None else DEFAULT_STATS_ROOT,
            boxscores_roots=tuple(Path(p) for p in (boxscores_roots or DEFAULT_BOXSCORES_ROOTS)),
            player_boxes_roots=tuple(Path(p) for p in (player_boxes_roots or DEFAULT_PLAYER_BOXES_ROOTS)),
            arenas_path=Path(arenas_path) if arenas_path is not None else DEFAULT_ARENAS_PATH,
        )
        self._fallback = fallback_v6
        self._prior_finals_cache: dict[int, dict[str, Any] | None] = {}
        self._prior_total_cache: dict[int, dict[str, Any] | None] = {}

    @classmethod
    def from_artifact(
        cls,
        artifact: Mapping[str, Any],
        *,
        archive_path: Path | str | None = None,
        stats_root: Path | str | None = None,
        boxscores_roots: Sequence[Path | str] | None = None,
        player_boxes_roots: Sequence[Path | str] | None = None,
        arenas_path: Path | str | None = None,
        conference_paths: Sequence[Path | str] | None = None,
        fallback_v6: NCAABTotalModelV6 | None = None,
    ) -> NCAABTotalModelV7:
        params = artifact.get("parameters", artifact)
        return cls(
            feature_names=params["feature_names"],
            feature_means=params["feature_means"],
            feature_scales=params["feature_scales"],
            ridge_weights=params["ridge_weights"],
            intercept=float(params["intercept"]),
            scale_b0=float(params["scale_b0"]),
            scale_b_ew=float(params["scale_b_ew"]),
            scale_b_pace=float(params["scale_b_pace"]),
            scale_b_par3=float(params["scale_b_par3"]),
            scale_multiplier=float(params["scale_multiplier"]),
            scale_mode=str(params.get("scale_mode", "exp")),
            scale_base=float(params.get("scale_base", 18.2)),
            scale_ew_linear=float(params.get("scale_ew_linear", 0.30)),
            early_prior_anchor=bool(params.get("early_prior_anchor", False)),
            hgb_trees=params.get("hgb_trees"),
            hgb_weight=float(params.get("hgb_weight", 0.0)),
            student_t_df=float(params.get("student_t_df", 18.0)),
            min_edge=float(params.get("min_edge", 0.05)),
            max_edge=float(params.get("max_edge", 0.12)),
            base_units=float(params.get("base_units", 1.0)),
            max_units=float(params.get("max_units", 2.0)),
            dynamic_sizing_enabled=bool(params.get("dynamic_sizing_enabled", True)),
            version=str(artifact.get("model_version", NCAAB_TOTAL_V7_VERSION)),
            archive_path=archive_path,
            stats_root=stats_root,
            boxscores_roots=boxscores_roots,
            player_boxes_roots=player_boxes_roots,
            arenas_path=arenas_path,
            conference_paths=conference_paths,
            fallback_v6=fallback_v6,
        )

    def _get_fallback(self) -> NCAABTotalModelV6:
        if self._fallback is None:
            self._fallback = NCAABTotalModelV6.from_artifact(load_verified_artifact(V6_TOTAL_ARTIFACT_PATH))
        return self._fallback

    def _prior_finals_up_to(
        self, merged_by_season: Mapping[int, Sequence[GameRecord]], target_season: int
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
        prev: dict[str, Any] | None = None
        prev_prev: dict[str, Any] | None = None
        prev_tot: dict[str, Any] | None = None
        min_s = min((s for s in merged_by_season if s < target_season), default=target_season)
        for sy in range(min_s, target_season):
            if sy in self._prior_finals_cache:
                prev_prev = prev
                prev = self._prior_finals_cache[sy]
            else:
                self._feeds.ensure_day_boxes(f"{sy - 1}-07-01", f"{sy}-07-01")
                fin_s = _compute_prior_finals(merged_by_season.get(sy, ()), self._feeds, prev)
                self._prior_finals_cache[sy] = fin_s
                prev_prev = prev
                prev = fin_s
            if sy in self._prior_total_cache:
                prev_tot = self._prior_total_cache[sy]
            else:
                prev_tot = compute_prior_total_finals(merged_by_season.get(sy, ()), prev_tot)
                self._prior_total_cache[sy] = prev_tot
        return prev, prev_prev, prev_tot

    def extract_features(
        self,
        history: Sequence[GameRecord],
        upcoming: Sequence[UpcomingGame],
    ) -> dict[str, tuple[float, np.ndarray, float, float, float]]:
        """Extract strictly pre-day PIT total features keyed by ``event_id``."""
        if not upcoming:
            return {}

        seen_ids = {g.event_id for g in self._archive.games}
        merged_all: list[GameRecord] = list(self._archive.games) + [
            g for g in history if g.event_id not in seen_ids
        ]

        merged_by_season: dict[int, list[GameRecord]] = defaultdict(list)
        for g in merged_all:
            merged_by_season[ncaab_season_year(g.start)].append(g)

        groups: dict[tuple[int, str], list[UpcomingGame]] = defaultdict(list)
        for u in upcoming:
            dt = parse_utc(u.event_start_utc)
            groups[(ncaab_season_year(dt), _et_day_str(dt))].append(u)

        arenas = self._feeds.arenas()
        d1_union: set[str] = set()
        for cmap in self._conferences_by_season.values():
            d1_union.update(cmap.keys())
        if self._team_confs_fallback is not None:
            d1_union.update(self._team_confs_fallback.keys())
        elif V6_TOTAL_ARTIFACT_PATH.exists():
            d1_union.update(self._get_fallback().team_conferences.keys())
        feats_out: dict[str, tuple[float, np.ndarray, float, float, float]] = {}

        seasons_needed = sorted({sy for sy, _ in groups})
        for sy in seasons_needed:
            s_days = sorted({d for s_y, d in groups if s_y == sy})
            max_day = max(s_days)
            cutoff_max = max(
                (u for d in s_days for u in groups[(sy, d)]),
                key=lambda u: parse_utc(u.event_start_utc),
            ).event_start_utc
            self._feeds.ensure_day_boxes(f"{sy - 1}-07-01", max_day)
            prior_pb = self._feeds.prior_player_season(sy - 1)
            fin1, fin2, tot_fin1 = self._prior_finals_up_to(merged_by_season, sy)
            confs = self._conferences_by_season.get(sy) or (self._get_fallback().team_conferences)
            s_games = [
                g
                for g in merged_by_season.get(sy, ())
                if _et_day_str(g.start) < max_day and g.start < parse_utc(cutoff_max)
            ]
            state = SeasonTotalV7State(
                sy, s_games, d1_union, self._feeds, fin1, fin2, tot_fin1, prior_pb, confs
            )
            state.early_prior_anchor = self.early_prior_anchor
            for day in s_days:
                k = bisect.bisect_left(state.days, day)
                state.advance_to(k)
                st = state.solve_total_day_state(k)
                for u in groups[(sy, day)]:
                    fv = state.total_feature_vector(u, day, st, arenas)
                    if fv is not None:
                        feats_out[str(u.event_id)] = fv

        return feats_out

    def _compute_scale(self, anchor: float, early_w: float, par3_sum: float) -> float:
        if self.scale_mode == "pace_ew":
            pace_factor = math.sqrt(max(anchor, 90.0) / 142.0)
            raw_s = self.scale_base * pace_factor * (1.0 + self.scale_ew_linear * early_w)
            return min(30.0, max(10.0, raw_s * self.scale_multiplier))
        pace_z = (anchor - 142.0) / 14.0
        par3_z = (par3_sum - 0.76) / 0.08
        log_s = (
            self.scale_b0
            + self.scale_b_ew * early_w
            + self.scale_b_pace * pace_z
            + self.scale_b_par3 * par3_z
        )
        raw_s = math.exp(log_s) * self.scale_multiplier
        return min(28.0, max(10.0, raw_s))

    def predict_mu_and_scale(
        self, anchor: float, x_raw: np.ndarray, early_w: float, par3_sum: float
    ) -> tuple[float, float, float]:
        """Compute ``(expected_total, residual, scale)`` identically for live & batch paths."""
        x_filled = np.where(np.isnan(x_raw), self.feature_means, x_raw)
        residual = self.intercept + float(np.dot(self.effective_coef, x_filled - self.feature_means))
        if self.hgb_trees is not None and self.hgb_weight != 0.0:
            residual += self.hgb_weight * predict_hgb_trees_one(self.hgb_trees, x_raw)
        expected_total = float(anchor + residual)
        scale = self._compute_scale(anchor, early_w, par3_sum)
        return expected_total, residual, scale

    def predict_totals(
        self,
        history: Sequence[GameRecord],
        upcoming: Sequence[UpcomingGame],
    ) -> list[GamePrediction]:
        if not upcoming:
            return []

        feats_by_id = self.extract_features(history, upcoming)
        missing_games = [g for g in upcoming if str(g.event_id) not in feats_by_id]
        fallback_preds = self._get_fallback().predict_totals(history, missing_games) if missing_games else []
        fb_by_id = {str(p.event_id): p for p in fallback_preds}

        predictions: list[GamePrediction] = []
        for game in upcoming:
            eid = str(game.event_id)
            pack = feats_by_id.get(eid)
            if pack is None:
                fb = fb_by_id.get(eid)
                if fb is not None:
                    predictions.append(fb)
                continue

            anchor, x_raw, early_w, par3_sum, n_min = pack
            expected_total, residual, scale = self.predict_mu_and_scale(anchor, x_raw, early_w, par3_sum)
            effective_sd = scale * math.sqrt(self.student_t_df / (self.student_t_df - 2.0))
            sample = int(n_min)
            uncertainty = max(0.03, min(0.20, 0.20 - 0.02 * sample))

            target_line = game.total_line if game.total_line is not None else expected_total
            if game.total_line is not None and _is_integer_line(game.total_line):
                over_prob = 1.0 - _student_t_cdf(
                    float(target_line) + 0.5, expected_total, scale, df=self.student_t_df
                )
                under_prob = _student_t_cdf(
                    float(target_line) - 0.5, expected_total, scale, df=self.student_t_df
                )
            else:
                over_prob = 1.0 - _student_t_cdf(
                    float(target_line), expected_total, scale, df=self.student_t_df
                )
                under_prob = 1.0 - over_prob
            push_prob = max(0.0, 1.0 - over_prob - under_prob)

            base: GamePredictionBase = {
                "event_id": game.event_id,
                "event_start_utc": game.event_start_utc,
                "league": self.league,
                "away_team": game.away_team,
                "home_team": game.home_team,
                "uncertainty": round(uncertainty, 4),
                "model_version": self.version,
                "feature_basis": {
                    "anchor_total": round(anchor, 2),
                    "residual": round(residual, 2),
                    "expected_total": round(expected_total, 2),
                    "effective_total_sd": round(effective_sd, 2),
                    "scale": round(scale, 3),
                    "student_t_df": self.student_t_df,
                    "early_w": round(early_w, 4),
                    "par3_sum": round(par3_sum, 4),
                    "current_season_sample": sample,
                    "neutral_site": bool(game.neutral_site),
                    "history_games": len(history),
                },
            }

            predictions.append(
                GamePrediction(
                    market_type="total",
                    line=game.total_line,
                    inference_inputs={
                        "mean": round(expected_total, 2),
                        "sd": round(effective_sd, 2),
                        "scale": round(scale, 3),
                        "student_t_df": self.student_t_df,
                        "line": game.total_line,
                        "raw_model_mean": round(expected_total, 2),
                    },
                    probabilities={
                        "over": round(max(0.0001, min(0.9999, over_prob)), 6),
                        "under": round(max(0.0001, min(0.9999, under_prob)), 6),
                        "push": round(push_prob, 6),
                    },
                    rationale=(
                        f"Total {expected_total:.1f} (anc {anchor:.1f}{residual:+.1f}, "
                        f"t-df={self.student_t_df:.0f}, sc {scale:.1f}, sd {effective_sd:.1f})."
                    ),
                    **base,
                )
            )

        return predictions

    predict_games = predict_totals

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


def ncaab_total_v7_model() -> NCAABTotalModelV7:
    """Factory loading the hash-verified ``ncaab-total-v7`` research artifact."""
    artifact = load_verified_artifact(V7_TOTAL_ARTIFACT_PATH)
    model = NCAABTotalModelV7.from_artifact(artifact)
    model.model_artifact_hash = str(artifact["artifact_hash"])
    return model


def ncaab_total_v7_1_model() -> NCAABTotalModelV7:
    """Factory loading the hash-verified ``ncaab-total-v7.1`` research artifact."""
    artifact = load_verified_artifact(V7_1_TOTAL_ARTIFACT_PATH)
    model = NCAABTotalModelV7.from_artifact(artifact)
    model.model_artifact_hash = str(artifact["artifact_hash"])
    return model
