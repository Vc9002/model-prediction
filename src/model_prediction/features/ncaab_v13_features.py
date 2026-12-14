"""Point-in-time causal feature add-on engine for NCAAB v13 (Spread, Total, and Moneyline).

Computes strictly pre-day causal team, matchup, rotation, overtime-normalized, and volatility features
directly from ``SeasonV8State`` / ``SeasonTotalV7State`` local data (zero future peeking, exact
neutral-site H<->A antisymmetry for spread/moneyline diffs and exact symmetry for totals/volatility).
"""

from __future__ import annotations

import bisect
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..domain import parse_utc
from ..models.ncaab_spread_v8 import (
    DEFAULT_TEMPO_MU,
    H0_DEFAULT,
    HCA_LAMBDA,
    LAM_BASE,
    SeasonV8State,
    _days_between,
    _et_day_str,
    _side_normal_equations,
    _solve_side_ridge,
    _solve_tempo_ridge,
    _sparse_normal_equations,
)
from ..models.ncaab_total_v7 import SeasonTotalV7State, _solve_total_ridge_ridge_one
from .ncaab_player_availability import ncaab_season_year

DEFAULT_TWOP_MU = 0.505
DEFAULT_DREB_MU = 0.715
DEFAULT_INT_MU = 0.510
DEFAULT_GMSC_MU = 68.0
DEFAULT_REG_TOT_MU = 142.0

MIN_ROT_GAMES = 3
LONG_ABSENCE = 3
HL_FAST = 5.0

V13_SPREAD_EXTRA_NAMES: tuple[str, ...] = (
    # 1. Two-point / interior / defensive-rebounding / GmSc box decomposition (8)
    "v13_twop_o_diff",
    "v13_twop_d_diff",
    "v13_dreb_o_diff",
    "v13_dreb_d_diff",
    "v13_int_pts_o_diff",
    "v13_int_pts_d_diff",
    "v13_gmsc_rate_o_diff",
    "v13_gmsc_rate_d_diff",
    # 2. Fast hl=5 recency box shifts vs full-season box ratings (6)
    "v13_eff5_shift_o_diff",
    "v13_eff5_shift_d_diff",
    "v13_efg5_shift_o_diff",
    "v13_efg5_shift_d_diff",
    "v13_tov5_shift_o_diff",
    "v13_orb5_shift_o_diff",
    # 3. Offense x Opponent Defense nonlinear clashes (5)
    "v13_clash_efg_diff",
    "v13_clash_tov_diff",
    "v13_clash_orb_diff",
    "v13_clash_ftr_diff",
    "v13_clash_par3_diff",
    # 4. Pythagorean luck, close-game luck, streak, & margin volatility (4)
    "v13_pyth_luck_diff",
    "v13_close_luck_diff",
    "v13_streak_diff",
    "v13_margin_sd_diff",
    # 5. True Home/Road venue splits & EWMA form (5)
    "v13_home_away_gap_diff",
    "v13_away_resil_diff",
    "v13_non_neut_venue_split",
    "v13_ewma_margin_resid_diff",
    "v13_pace_centered_x_v7",
    # 6. Overtime fatigue & conference strength (3)
    "v13_prev_ot_diff",
    "v13_ot_short_rest_diff",
    "v13_conf_prior_diff",
    # 7. Player-box rotation concentration & GmSc-weighted star shock/return (8)
    "v13_min_hhi_diff",
    "v13_top5_min_share_diff",
    "v13_bench_share_diff",
    "v13_top1_gmsc_share_diff",
    "v13_gmsc_avail_prev1_diff",
    "v13_gmsc_out3_diff",
    "v13_star_gmsc_shock_diff",
    "v13_star_return_prev1_diff",
)

V13_TOTAL_EXTRA_NAMES: tuple[str, ...] = (
    # 1. OT normalization & fatigue (5)
    "v13_tot_reg40_k8",
    "v13_tot_reg40_diff_anc",
    "v13_ot_infl_sum",
    "v13_pace40_sum",
    "v13_ot_short_rest_sum",
    # 2. Two-point / interior / dreb / GmSc box sums (8)
    "v13_twop_o_sum",
    "v13_twop_d_sum",
    "v13_dreb_o_sum",
    "v13_dreb_d_sum",
    "v13_int_pts_o_sum",
    "v13_int_pts_d_sum",
    "v13_gmsc_rate_o_sum",
    "v13_gmsc_rate_d_sum",
    # 3. Fast hl=5 recency box efficiency & shooting surge (4)
    "v13_eff5_shift_sum",
    "v13_efg5_shift_sum",
    "v13_tov5_shift_sum",
    "v13_ewma5_reg_tot_diff_anc",
    # 4. Offense x Opponent Defense scoring clashes (5)
    "v13_clash_efg_sum",
    "v13_clash_tov_sum",
    "v13_clash_orb_sum",
    "v13_clash_ftr_sum",
    "v13_clash_par3_sum",
    # 5. Pace/Scoring volatility, close-game foul zone, & GmSc star shock (7)
    "v13_poss_sd_sum",
    "v13_pts_sd_sum",
    "v13_tot_sd_sum",
    "v13_close_foul_band",
    "v13_non_neut_tot_venue_split",
    "v13_gmsc_avail_prev1_sum",
    "v13_star_gmsc_shock_sum",
    "v13_top1_gmsc_share_sum",
)

V13_VOL_EXTRA_NAMES: tuple[str, ...] = (
    "v13_vol_margin_sd_sum",
    "v13_vol_poss_sd_sum",
    "v13_vol_pts_sd_sum",
    "v13_vol_tot_sd_sum",
    "v13_vol_efg_o_sum",
    "v13_vol_par3_sum",
    "v13_vol_tov_o_sum",
    "v13_vol_ftr_o_sum",
    "v13_vol_top1_gmsc_sum",
    "v13_vol_pace40_sum",
)

V13_SPREAD_TOP_NAMES: tuple[str, ...] = (
    "v13_star_gmsc_shock_diff",
    "v13_gmsc_avail_prev1_diff",
    "v13_gmsc_out3_diff",
    "v13_star_return_prev1_diff",
    "v13_dreb_d_diff",
    "v13_dreb_o_diff",
    "v13_twop_d_diff",
    "v13_int_pts_d_diff",
    "v13_tov5_shift_o_diff",
    "v13_conf_prior_diff",
    "v13_pyth_luck_diff",
    "v13_close_luck_diff",
    "v13_streak_diff",
    "v13_top1_gmsc_share_diff",
    "v13_pace_centered_x_v7",
)

V13_TOTAL_TOP_NAMES: tuple[str, ...] = (
    "v13_ot_infl_sum",
    "v13_tot_reg40_diff_anc",
    "v13_ewma5_reg_tot_diff_anc",
    "v13_pace40_sum",
    "v13_ot_short_rest_sum",
    "v13_twop_o_sum",
    "v13_twop_d_sum",
    "v13_eff5_shift_sum",
    "v13_efg5_shift_sum",
    "v13_tov5_shift_sum",
    "v13_clash_efg_sum",
    "v13_clash_orb_sum",
    "v13_clash_ftr_sum",
    "v13_star_gmsc_shock_sum",
    "v13_tot_sd_sum",
    "v13_pts_sd_sum",
    "v13_poss_sd_sum",
)

V13_ML_MU_EXTRA_NAMES: tuple[str, ...] = (
    "v13_star_gmsc_shock_diff",
    "v13_gmsc_avail_prev1_diff",
    "v13_pyth_luck_diff",
    "v13_close_luck_diff",
    "v13_conf_prior_diff",
    "v13_dreb_d_diff",
)


def _shrunk_sd(vals: Sequence[float], prior_sd: float, k_prior: float = 4.0) -> float:
    m = len(vals)
    if m == 0:
        return prior_sd
    arr = np.asarray(vals, dtype=float)
    var = float(np.var(arr)) if m > 1 else 0.0
    return math.sqrt((m * var + k_prior * (prior_sd**2)) / (m + k_prior))


class SeasonV13Addon:
    """Strictly causal companion extractor attached to an initialized ``SeasonV8State``."""

    def __init__(self, base_state: SeasonV8State) -> None:
        self.base = base_state
        n = base_state.n
        k = len(base_state.games)
        self.n = n
        self.k = k

        self.ot_periods = np.zeros(k, dtype=float)
        self.game_mins = np.full(k, 40.0, dtype=float)
        self.reg_tot_40 = np.zeros(k, dtype=float)
        self.ot_infl = np.zeros(k, dtype=float)
        self.poss_40 = np.full(k, np.nan, dtype=float)
        self.ext_ok = np.zeros(k, dtype=bool)
        self.Y_ext_h = np.full((k, 4), np.nan, dtype=float)
        self.Y_ext_a = np.full((k, 4), np.nan, dtype=float)

        ext_mu_default = np.array(
            [DEFAULT_TWOP_MU, DEFAULT_DREB_MU, DEFAULT_INT_MU, DEFAULT_GMSC_MU], dtype=float
        )
        fin1 = base_state.fin1 or {}
        self.ext_mu = np.asarray(fin1.get("v13_ext_mu", ext_mu_default), dtype=float)
        self.ext_h = np.asarray(fin1.get("v13_ext_h", np.zeros(4, dtype=float)), dtype=float)
        self.tempo40_mu = float(fin1.get("v13_tempo40_mu", getattr(base_state, "tempo_mu", DEFAULT_TEMPO_MU)))
        self.reg_tot_mu = float(fin1.get("v13_reg_tot_mu", DEFAULT_REG_TOT_MU))

        feeds = base_state.feeds
        for i, g in enumerate(base_state.games):
            pb = base_state.pb_sides[i]
            tot_raw = float(g.home_score + g.away_score)
            mins_samples = []
            if pb is not None:
                for side in pb:
                    if side.played:
                        s_mn = float(sum(side.played.values()))
                        if s_mn >= 175.0:
                            mins_samples.append(s_mn)
            if mins_samples:
                avg_pm = float(np.mean(mins_samples))
                ot = float(max(0, min(4, round((avg_pm - 200.0) / 25.0)))) if avg_pm >= 212.5 else 0.0
            else:
                ot = 0.0
            self.ot_periods[i] = ot
            gmins = 40.0 + 5.0 * ot
            self.game_mins[i] = gmins
            scale40 = 40.0 / gmins
            self.reg_tot_40[i] = tot_raw * scale40
            self.ot_infl[i] = tot_raw - self.reg_tot_40[i]

            if base_state.box_ok[i] and not np.isnan(base_state.poss[i]):
                p40 = float(base_state.poss[i]) * scale40
                self.poss_40[i] = p40
                if not np.isnan(base_state.sh3[i, 0]) and pb is not None:
                    hp, ap = (pb[0], pb[1]) if pb[0].team_name == g.home_team else (pb[1], pb[0])
                    st = feeds.get_stats(g.event_id)
                    if st is not None:
                        h_fgm, h_fga = float(st.home.fgm), float(st.home.fga)
                        a_fgm, a_fga = float(st.away.fgm), float(st.away.fga)
                        h_reb, a_reb = float(st.home.reb), float(st.away.reb)
                    elif None not in (hp.fgm, hp.fga, ap.fgm, ap.fga, hp.reb, ap.reb):
                        h_fgm, h_fga, h_reb = float(hp.fgm), float(hp.fga), float(hp.reb)
                        a_fgm, a_fga, a_reb = float(ap.fgm), float(ap.fga), float(ap.reb)
                    else:
                        continue
                    h_tpm, h_tpa = float(base_state.sh3[i, 0]), float(base_state.sh3[i, 1])
                    a_tpm, a_tpa = float(base_state.sa3[i, 0]), float(base_state.sa3[i, 1])
                    h_orb = float(hp.orb) if hp.orb is not None else 9.5
                    a_orb = float(ap.orb) if ap.orb is not None else 9.5
                    h_drb = max(h_reb - h_orb, 0.0)
                    a_drb = max(a_reb - a_orb, 0.0)
                    h_gm = float(sum(hp.gmsc.values())) if hp.gmsc else 50.0
                    a_gm = float(sum(ap.gmsc.values())) if ap.gmsc else 50.0
                    h_2pa = max(h_fga - h_tpa, 1.0)
                    a_2pa = max(a_fga - a_tpa, 1.0)
                    h_2pm = max(h_fgm - h_tpm, 0.0)
                    a_2pm = max(a_fgm - a_tpm, 0.0)
                    self.ext_ok[i] = True
                    self.Y_ext_h[i] = [
                        h_2pm / h_2pa,
                        h_drb / max(h_drb + a_orb, 1.0),
                        2.0 * h_2pm / max(float(g.home_score), 1.0),
                        100.0 * (h_gm * scale40) / max(p40, 30.0),
                    ]
                    self.Y_ext_a[i] = [
                        a_2pm / a_2pa,
                        a_drb / max(a_drb + h_orb, 1.0),
                        2.0 * a_2pm / max(float(g.away_score), 1.0),
                        100.0 * (a_gm * scale40) / max(p40, 30.0),
                    ]

        # Pre-day team trackers advanced monotonically in day order
        self._cursor = 0
        self._ng: Counter[str] = Counter()
        self._wins: Counter[str] = Counter()
        self._pf: dict[str, float] = defaultdict(float)
        self._pa: dict[str, float] = defaultdict(float)
        self._close_w: Counter[str] = Counter()
        self._close_l: Counter[str] = Counter()
        self._streak: dict[str, int] = defaultdict(int)
        self._last_ot: dict[str, float] = defaultdict(float)
        self._ot_infl_sum: dict[str, float] = defaultdict(float)
        self._ewma_reg_tot: dict[str, float] = {}
        self._ewma_margin: dict[str, float] = {}
        self._pts_list: dict[str, list[float]] = defaultdict(list)
        self._tot_list: dict[str, list[float]] = defaultdict(list)
        self._marg_list: dict[str, list[float]] = defaultdict(list)
        self._poss_list: dict[str, list[float]] = defaultdict(list)

        self._pb_gmsc_cum: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._day_ext_pm_cache: dict[str, dict[str, float]] = {}

    def advance_to(self, k: int) -> None:
        if self._cursor < k:
            self._day_ext_pm_cache.clear()
        alpha_tot = 1.0 - 0.5 ** (1.0 / 5.0)
        while self._cursor < k:
            i = self._cursor
            g = self.base.games[i]
            th, ta = g.home_team, g.away_team
            hs, aws = float(g.home_score), float(g.away_score)
            m = hs - aws
            tot = hs + aws
            rt = float(self.reg_tot_40[i])
            oi = float(self.ot_infl[i])
            ot = float(self.ot_periods[i])
            close = abs(m) <= 5.0 or ot > 0.0

            self._ng[th] += 1
            self._ng[ta] += 1
            self._pf[th] += hs
            self._pa[th] += aws
            self._pf[ta] += aws
            self._pa[ta] += hs
            self._last_ot[th] = ot
            self._last_ot[ta] = ot
            self._ot_infl_sum[th] += oi
            self._ot_infl_sum[ta] += oi

            self._pts_list[th].append(hs)
            self._pts_list[ta].append(aws)
            self._tot_list[th].append(tot)
            self._tot_list[ta].append(tot)
            self._marg_list[th].append(m)
            self._marg_list[ta].append(-m)
            if not np.isnan(self.poss_40[i]):
                self._poss_list[th].append(float(self.poss_40[i]))
                self._poss_list[ta].append(float(self.poss_40[i]))

            if th in self._ewma_reg_tot:
                self._ewma_reg_tot[th] = (1.0 - alpha_tot) * self._ewma_reg_tot[th] + alpha_tot * rt
                self._ewma_margin[th] = (1.0 - alpha_tot) * self._ewma_margin[th] + alpha_tot * m
            else:
                self._ewma_reg_tot[th] = rt
                self._ewma_margin[th] = m
            if ta in self._ewma_reg_tot:
                self._ewma_reg_tot[ta] = (1.0 - alpha_tot) * self._ewma_reg_tot[ta] + alpha_tot * rt
                self._ewma_margin[ta] = (1.0 - alpha_tot) * self._ewma_margin[ta] - alpha_tot * m
            else:
                self._ewma_reg_tot[ta] = rt
                self._ewma_margin[ta] = -m

            if m > 0:
                self._wins[th] += 1
                if close:
                    self._close_w[th] += 1
                    self._close_l[ta] += 1
                self._streak[th] = max(1, self._streak[th] + 1)
                self._streak[ta] = min(-1, self._streak[ta] - 1)
            elif m < 0:
                self._wins[ta] += 1
                if close:
                    self._close_w[ta] += 1
                    self._close_l[th] += 1
                self._streak[ta] = max(1, self._streak[ta] + 1)
                self._streak[th] = min(-1, self._streak[th] - 1)

            pb = self.base.pb_sides[i]
            if pb is not None:
                hp, ap = (pb[0], pb[1]) if pb[0].team_name == th else (pb[1], pb[0])
                for tname, side_pb in ((th, hp), (ta, ap)):
                    if side_pb.gmsc:
                        pg = self._pb_gmsc_cum[tname]
                        for aid, val in side_pb.gmsc.items():
                            pg[aid] += float(val)
            self._cursor += 1

    def solve_day_addon(self, k: int, v8_st: Mapping[str, Any]) -> dict[str, Any]:
        base = self.base
        n = self.n
        hi, ai = base.hidx[:k], base.aidx[:k]
        ven, marg = base.venue[:k], base.margin[:k]

        ext_box = None
        box_hl5 = None
        T_40 = None
        ei = np.flatnonzero(self.ext_ok[:k])
        bi = np.flatnonzero(base.box_ok[:k])
        if len(ei) > 0 and n > 0:
            off = np.concatenate([base.hidx[ei], base.aidx[ei]])
            dfn = np.concatenate([base.aidx[ei], base.hidx[ei]])
            vs = np.concatenate([0.5 * base.venue[ei], -0.5 * base.venue[ei]])
            Ye = np.vstack([self.Y_ext_h[ei], self.Y_ext_a[ei]])
            Ge, Be = _side_normal_equations(off, dfn, vs, np.ones(len(off)), Ye, n)
            ext_box = _solve_side_ridge(Ge, Be, n, LAM_BASE, self.ext_h, self.ext_mu)

        if len(bi) > 0 and n > 0:
            n_before = v8_st["n_games"]
            age = 0.5 * (
                (n_before[base.hidx[bi]] - 1 - base.rank_h[bi])
                + (n_before[base.aidx[bi]] - 1 - base.rank_a[bi])
            )
            w5 = np.tile(0.5 ** (np.maximum(age, 0.0) / HL_FAST), 2)
            off_b = np.concatenate([base.hidx[bi], base.aidx[bi]])
            dfn_b = np.concatenate([base.aidx[bi], base.hidx[bi]])
            vs_b = np.concatenate([0.5 * base.venue[bi], -0.5 * base.venue[bi]])
            Yb4 = np.vstack([base.Y_h[bi, :4], base.Y_a[bi, :4]])
            G5, B5 = _side_normal_equations(off_b, dfn_b, vs_b, w5, Yb4, n)
            box_hl5 = _solve_side_ridge(G5, B5, n, LAM_BASE, base.box_h[:4], base.box_mu[:4])

            T_40 = _solve_tempo_ridge(
                base.hidx[bi], base.aidx[bi], self.poss_40[bi], n, LAM_BASE, self.tempo40_mu
            )

        # Regulation-40 Total ridge (k=8) and True Home vs Away venue residual splits
        if k > 0 and n > 0:
            tot_reg_k8 = _solve_total_ridge_ridge_one(
                hi, ai, self.reg_tot_40[:k], np.ones(k), n, 8.0, self.reg_tot_mu
            )
            R_raw = v8_st["R_raw"]
            resid = marg - (R_raw[hi] - R_raw[ai] + ven * R_raw[n])
            v_mask = ven > 0.5
            h_res = np.zeros(n, dtype=float)
            a_res = np.zeros(n, dtype=float)
            if np.any(v_mask):
                hv = hi[v_mask]
                av = ai[v_mask]
                rv = resid[v_mask]
                h_sum = np.bincount(hv, weights=rv, minlength=n)
                h_cnt = np.bincount(hv, minlength=n)
                a_sum = np.bincount(av, weights=-rv, minlength=n)
                a_cnt = np.bincount(av, minlength=n)
                h_res = h_sum / (h_cnt + 6.0)
                a_res = a_sum / (a_cnt + 6.0)

            tot_reg40_k8_pred = tot_reg_k8[hi] + tot_reg_k8[ai] + tot_reg_k8[n]
            tot_res_v = self.reg_tot_40[:k] - tot_reg40_k8_pred
            n_before_m = v8_st["n_games"]
            age_m = np.maximum(
                0.5 * ((n_before_m[hi] - 1 - base.rank_h[:k]) + (n_before_m[ai] - 1 - base.rank_a[:k])),
                0.0,
            )
            wm5 = 0.5 ** (age_m / HL_FAST)
            cols_m = np.stack([hi, ai, np.full(k, n)], 1).astype(int)
            vals_m = np.stack([np.ones(k), -np.ones(k), ven], 1)
            G_m, B_m = _sparse_normal_equations(cols_m, vals_m, wm5, marg[:, None], n + 1)
            reg_m = np.concatenate([np.full(n, LAM_BASE), [HCA_LAMBDA]])
            tgt_m = np.zeros(n + 1, dtype=float)
            tgt_m[n] = float(getattr(base, "h0", H0_DEFAULT))
            G_m[np.diag_indices_from(G_m)] += reg_m
            R_hl5 = np.linalg.solve(G_m, B_m[:, 0] + reg_m * tgt_m)
            tot_h_res = np.zeros(n, dtype=float)
            tot_a_res = np.zeros(n, dtype=float)
            if np.any(v_mask):
                th_sum = np.bincount(hi[v_mask], weights=tot_res_v[v_mask], minlength=n)
                th_cnt = np.bincount(hi[v_mask], minlength=n)
                ta_sum = np.bincount(ai[v_mask], weights=tot_res_v[v_mask], minlength=n)
                ta_cnt = np.bincount(ai[v_mask], minlength=n)
                tot_h_res = th_sum / (th_cnt + 8.0)
                tot_a_res = ta_sum / (ta_cnt + 8.0)
        else:
            tot_reg_k8 = np.zeros(n + 1, dtype=float)
            tot_reg_k8[n] = self.reg_tot_mu
            R_hl5 = np.zeros(n + 1, dtype=float)
            R_hl5[n] = float(getattr(base, "h0", H0_DEFAULT))
            h_res = np.zeros(n, dtype=float)
            a_res = np.zeros(n, dtype=float)
            tot_h_res = np.zeros(n, dtype=float)
            tot_a_res = np.zeros(n, dtype=float)

        return {
            "ext_box": ext_box,
            "box_hl5": box_hl5,
            "T_40": T_40,
            "tot_reg_k8": tot_reg_k8,
            "R_hl5": R_hl5,
            "h_res": h_res,
            "a_res": a_res,
            "tot_h_res": tot_h_res,
            "tot_a_res": tot_a_res,
        }

    def _team_ext_pm(self, team: str) -> dict[str, float]:
        cached = self._day_ext_pm_cache.get(team)
        if cached is not None:
            return cached
        out = {
            "min_hhi": 0.16,
            "top5_min_share": 0.72,
            "bench_share": 0.28,
            "top1_gmsc_share": 0.22,
            "gmsc_avail_prev1": 1.0,
            "gmsc_out3": 0.0,
            "star_gmsc_shock": 0.0,
            "star_return_prev1": 0.0,
        }
        hist = self.base._pb_hist.get(team, ())
        if not hist:
            self._day_ext_pm_cache[team] = out
            return out

        mins_tot = self.base._pb_mins.get(team, {})
        gmsc_tot = self._pb_gmsc_cum.get(team, {})
        tot_mn = sum(mins_tot.values())
        if tot_mn > 0.0:
            shares = sorted((m / tot_mn for m in mins_tot.values() if m > 0.0), reverse=True)
            top5 = sum(shares[:5])
            out["top5_min_share"] = float(top5)
            out["bench_share"] = float(max(0.0, 1.0 - top5))
            out["min_hhi"] = float(sum(s * s for s in shares))

        pos_gmsc = {a: max(v, 0.0) for a, v in gmsc_tot.items() if v > 0.0}
        tot_g = sum(pos_gmsc.values())
        if tot_g > 0.0:
            ranked_g = sorted(pos_gmsc.items(), key=lambda kv: (-kv[1], kv[0]))
            out["top1_gmsc_share"] = float(ranked_g[0][1] / tot_g)

        if len(hist) >= MIN_ROT_GAMES and tot_mn > 0.0:
            # Weight top-7 by positive average GmSc * minutes share (or fallback 1.0)
            played1 = hist[-1].played
            ranked_m = sorted(mins_tot.items(), key=lambda kv: (-kv[1], kv[0]))
            top7 = ranked_m[:7]
            w_top7 = {a: max(pos_gmsc.get(a, 0.0), 0.1 * m) for a, m in top7}
            w_sum = sum(w_top7.values())
            if w_sum > 0.0:
                out["gmsc_avail_prev1"] = float(
                    sum(w_top7[a] for a in top7_iter(top7) if a in played1) / w_sum
                )
                out3_w = 0.0
                for a, _ in top7:
                    st = 0
                    for pg in reversed(hist):
                        if a in pg.played:
                            break
                        st += 1
                    if st >= LONG_ABSENCE:
                        out3_w += w_top7[a]
                out["gmsc_out3"] = float(out3_w / w_sum)

            if tot_g > 0.0:
                active_g = sum(pos_gmsc.get(a, 0.0) for a in played1)
                out["star_gmsc_shock"] = float(min(max(1.0 - active_g / tot_g, 0.0), 0.85))
                if len(hist) >= 4:
                    top3_g = [a for a, _ in sorted(pos_gmsc.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
                    p2, p3 = hist[-2].played, hist[-3].played
                    ret = 0.0
                    for a in top3_g:
                        if a in played1 and a not in p2 and a not in p3:
                            ret += pos_gmsc[a] / tot_g
                    out["star_return_prev1"] = float(min(ret, 0.6))

        self._day_ext_pm_cache[team] = out
        return out

    def extract_pair(
        self,
        th: str,
        ta: str,
        day: str,
        neut: bool,
        v8_st: Mapping[str, Any],
        addon_st: Mapping[str, Any],
        v7_mean: float,
        tot_anchor: float,
    ) -> dict[str, np.ndarray]:
        """Compute strictly causal ``spread``, ``total``, and ``vol`` v13 extra vectors."""
        base = self.base
        ih, ia = base.idx.get(th), base.idx.get(ta)
        if ih is None or ia is None:
            return {
                "spread": np.zeros(len(V13_SPREAD_EXTRA_NAMES), dtype=float),
                "total": np.zeros(len(V13_TOTAL_EXTRA_NAMES), dtype=float),
                "vol": np.zeros(len(V13_VOL_EXTRA_NAMES), dtype=float),
            }

        n = self.n
        nh, na = int(v8_st["n_games"][ih]), int(v8_st["n_games"][ia])
        bh, ba = int(v8_st["box_counts"][ih]), int(v8_st["box_counts"][ia])
        v = 0.0 if neut else 1.0
        box = v8_st.get("box")
        ext_box = addon_st.get("ext_box")
        box_hl5 = addon_st.get("box_hl5")
        T = v8_st.get("T")
        T40 = addon_st.get("T_40")

        # 1. Ext box (twop, dreb, int_pts, gmsc_rate) + Fast hl5 shift + Clashes
        ext_d = [0.0] * 8
        ext_s = [
            2.0 * float(self.ext_mu[0]),
            2.0 * float(self.ext_mu[0]),
            2.0 * float(self.ext_mu[1]),
            2.0 * float(self.ext_mu[1]),
            2.0 * float(self.ext_mu[2]),
            2.0 * float(self.ext_mu[2]),
            2.0 * float(self.ext_mu[3]),
            2.0 * float(self.ext_mu[3]),
        ]
        sh5_d = [0.0] * 6
        sh5_s = [0.0] * 3
        clash_d = [0.0] * 5
        clash_s = [0.0] * 5
        pace_x_v7 = 0.0
        pace40_sum = 2.0 * self.tempo40_mu
        efg_o_s = 1.0
        par3_s = 0.72
        tov_o_s = 0.36
        ftr_o_s = 0.65

        if box is not None and bh > 0 and ba > 0:
            if ext_box is not None:
                for j in range(4):
                    col = ext_box[:, j]
                    ext_d[2 * j] = float(col[ih] - col[ia])
                    ext_d[2 * j + 1] = float(col[n + ih] - col[n + ia])
                    ext_s[2 * j] = float(2.0 * col[2 * n + 1] + col[ih] + col[ia])
                    ext_s[2 * j + 1] = float(2.0 * col[2 * n + 1] - col[n + ih] - col[n + ia])
            if box_hl5 is not None:
                for j in range(4):
                    col5, colb = box_hl5[:, j], box[:, j]
                    dh = float(col5[ih] - colb[ih])
                    da = float(col5[ia] - colb[ia])
                    ddh = float(col5[n + ih] - colb[n + ih])
                    dda = float(col5[n + ia] - colb[n + ia])
                    if j == 0:
                        sh5_d[0], sh5_d[1] = dh - da, ddh - dda
                        sh5_s[0] = (dh + da) - (ddh + dda)
                    elif j == 1:
                        sh5_d[2], sh5_d[3] = dh - da, ddh - dda
                        sh5_s[1] = (dh + da) - (ddh + dda)
                    elif j == 2:
                        sh5_d[4] = dh - da
                        sh5_s[2] = (dh + da) - (ddh + dda)
                    elif j == 3:
                        sh5_d[5] = dh - da

            # Offense x Defense Clashes (allow = -box[n+def])
            for c_idx, bcol in enumerate((1, 2, 3, 4, 5)):
                cb = box[:, bcol]
                oh, oa = float(cb[ih]), float(cb[ia])
                alh, ala = float(-cb[n + ih]), float(-cb[n + ia])
                if bcol == 2:  # higher tov_o bad; negative so positive helps H
                    clash_d[c_idx] = -(oh * ala - oa * alh)
                else:
                    clash_d[c_idx] = oh * ala - oa * alh
                clash_s[c_idx] = oh * ala + oa * alh

            efg_o_s = float(2.0 * box[2 * n + 1, 1] + box[ih, 1] + box[ia, 1])
            tov_o_s = float(2.0 * box[2 * n + 1, 2] + box[ih, 2] + box[ia, 2])
            ftr_o_s = float(2.0 * box[2 * n + 1, 4] + box[ih, 4] + box[ia, 4])
            par3_s = float(2.0 * box[2 * n + 1, 5] + box[ih, 5] + box[ia, 5])

            if T is not None:
                poss_est = float(T[n] + T[ih] + T[ia])
                pace_x_v7 = (poss_est - self.tempo40_mu) * v7_mean / 10.0
            if T40 is not None:
                pace40_sum = float(T40[n] + T40[ih] + T40[ia])

        # 2. Record, Pythagorean luck, close-game luck, streak, SDs, & OT fatigue
        def _team_rec(t: str) -> tuple[float, float, float, float, float, float]:
            ng = self._ng[t]
            if ng <= 0:
                return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            pf, pa = max(self._pf[t], 1.0), max(self._pa[t], 1.0)
            p_win = (pf**11.5) / (pf**11.5 + pa**11.5)
            pyth_l = ((self._wins[t] / ng) - p_win) * min(ng, 12.0) / 12.0
            close_l = (self._close_w[t] - self._close_l[t]) / max(ng, 8.0)
            stk = float(max(-6, min(6, self._streak[t]))) / 6.0
            ot_l = float(self._last_ot.get(t, 0.0))
            ot_inf = float(self._ot_infl_sum.get(t, 0.0)) / max(ng, 6.0)
            sc = base.sched.get(t, ())
            j = bisect.bisect_left(sc, day)
            rest = float(_days_between(sc[j - 1], day)) if j > 0 else 99.0
            ot_sr = ot_l * (1.0 if rest <= 2.0 else 0.30)
            return pyth_l, close_l, stk, ot_l, ot_sr, ot_inf

        rh, ra = _team_rec(th), _team_rec(ta)
        pyth_diff = rh[0] - ra[0]
        close_diff = rh[1] - ra[1]
        streak_diff = rh[2] - ra[2]
        prev_ot_diff = rh[3] - ra[3]
        ot_sr_diff = rh[4] - ra[4]
        ot_sr_sum = rh[4] + ra[4]
        ot_infl_sum = rh[5] + ra[5]

        marg_sd_h = _shrunk_sd(self._marg_list.get(th, ()), 13.5)
        marg_sd_a = _shrunk_sd(self._marg_list.get(ta, ()), 13.5)
        pts_sd_h = _shrunk_sd(self._pts_list.get(th, ()), 11.5)
        pts_sd_a = _shrunk_sd(self._pts_list.get(ta, ()), 11.5)
        tot_sd_h = _shrunk_sd(self._tot_list.get(th, ()), 17.5)
        tot_sd_a = _shrunk_sd(self._tot_list.get(ta, ()), 17.5)
        poss_sd_h = _shrunk_sd(self._poss_list.get(th, ()), 5.5)
        poss_sd_a = _shrunk_sd(self._poss_list.get(ta, ()), 5.5)

        marg_sd_diff = marg_sd_h - marg_sd_a
        marg_sd_sum = marg_sd_h + marg_sd_a
        pts_sd_sum = pts_sd_h + pts_sd_a
        tot_sd_sum = tot_sd_h + tot_sd_a
        poss_sd_sum = poss_sd_h + poss_sd_a

        # 3. True Home/Road Venue Split & EWMA form & Reg-40 Total
        hr, ar = addon_st["h_res"], addon_st["a_res"]
        gap_h = float(hr[ih] - ar[ih])
        gap_a = float(hr[ia] - ar[ia])
        home_away_gap_diff = gap_h - gap_a
        away_resil_diff = float(ar[ih] - ar[ia])
        non_neut_split = v * float(hr[ih] - ar[ia])

        R_raw = v8_st["R_raw"]
        R_hl5 = addon_st["R_hl5"]
        m_hl5 = float(R_hl5[ih] - R_hl5[ia] + v * R_hl5[n])
        m_raw = float(R_raw[ih] - R_raw[ia] + v * R_raw[n])
        ewma_margin_resid_diff = (m_hl5 - m_raw) if (nh > 0 and na > 0) else 0.0

        tot_k8 = addon_st["tot_reg_k8"]
        tot_reg40 = float(tot_k8[n] + tot_k8[ih] + tot_k8[ia])
        tot_reg40_diff = tot_reg40 - tot_anchor
        ew5_h = self._ewma_reg_tot.get(th, self.reg_tot_mu)
        ew5_a = self._ewma_reg_tot.get(ta, self.reg_tot_mu)
        # Average each team's recent regulation-40 game total relative to anchor
        ew5_reg_tot_diff = (0.5 * (ew5_h + ew5_a) - tot_anchor) if (nh > 0 and na > 0) else 0.0

        thr, tar = addon_st["tot_h_res"], addon_st["tot_a_res"]
        non_neut_tot_split = v * float(thr[ih] + tar[ia])
        close_foul_band = math.exp(-0.5 * ((abs(v7_mean) - 4.0) / 3.5) ** 2)

        ch, ca = base.conferences.get(th, ""), base.conferences.get(ta, "")
        conf_prior_diff = base.conf_r_prior.get(ch, 0.0) - base.conf_r_prior.get(ca, 0.0)

        # 4. Rich Player-Box Rotation & GmSc-weighted Availability/Shock
        ep_h = self._team_ext_pm(th)
        ep_a = self._team_ext_pm(ta)

        spread_vec = np.array(
            [
                *ext_d,
                *sh5_d,
                *clash_d,
                pyth_diff,
                close_diff,
                streak_diff,
                marg_sd_diff,
                home_away_gap_diff,
                away_resil_diff,
                non_neut_split,
                ewma_margin_resid_diff,
                pace_x_v7,
                prev_ot_diff,
                ot_sr_diff,
                conf_prior_diff,
                ep_h["min_hhi"] - ep_a["min_hhi"],
                ep_h["top5_min_share"] - ep_a["top5_min_share"],
                ep_h["bench_share"] - ep_a["bench_share"],
                ep_h["top1_gmsc_share"] - ep_a["top1_gmsc_share"],
                ep_h["gmsc_avail_prev1"] - ep_a["gmsc_avail_prev1"],
                ep_h["gmsc_out3"] - ep_a["gmsc_out3"],
                ep_h["star_gmsc_shock"] - ep_a["star_gmsc_shock"],
                ep_h["star_return_prev1"] - ep_a["star_return_prev1"],
            ],
            dtype=float,
        )
        total_vec = np.array(
            [
                tot_reg40,
                tot_reg40_diff,
                ot_infl_sum,
                pace40_sum,
                ot_sr_sum,
                *ext_s,
                *sh5_s,
                ew5_reg_tot_diff,
                *clash_s,
                poss_sd_sum,
                pts_sd_sum,
                tot_sd_sum,
                close_foul_band,
                non_neut_tot_split,
                ep_h["gmsc_avail_prev1"] + ep_a["gmsc_avail_prev1"],
                ep_h["star_gmsc_shock"] + ep_a["star_gmsc_shock"],
                ep_h["top1_gmsc_share"] + ep_a["top1_gmsc_share"],
            ],
            dtype=float,
        )
        vol_vec = np.array(
            [
                marg_sd_sum,
                poss_sd_sum,
                pts_sd_sum,
                tot_sd_sum,
                efg_o_s,
                par3_s,
                tov_o_s,
                ftr_o_s,
                ep_h["top1_gmsc_share"] + ep_a["top1_gmsc_share"],
                pace40_sum,
            ],
            dtype=float,
        )
        return {"spread": spread_vec, "total": total_vec, "vol": vol_vec}


def top7_iter(top7: Sequence[tuple[str, float]]) -> Sequence[str]:
    return [a for a, _ in top7]


def compute_v13_prior_ext_finals(
    prior_games: Sequence[Any],
    feeds: Any,
    known_d1: set[str],
    confs: Mapping[str, str],
    fin1: dict[str, Any] | None,
) -> dict[str, float | np.ndarray]:
    """Optional season-end means for smooth year-over-year V13 anchor priors."""
    dummy_state = SeasonV8State(0, list(prior_games), known_d1, feeds, fin1, None, None, confs)
    addon = SeasonV13Addon(dummy_state)
    ei = np.flatnonzero(addon.ext_ok)
    if len(ei) == 0:
        return {}
    ext_mu = np.nanmean(np.vstack([addon.Y_ext_h[ei], addon.Y_ext_a[ei]]), axis=0)
    return {
        "v13_ext_mu": ext_mu,
        "v13_tempo40_mu": float(np.nanmean(addon.poss_40[ei])),
        "v13_reg_tot_mu": float(np.mean(addon.reg_tot_40)),
    }


def _enrich_fin1_ext(
    fin1: dict[str, Any] | None,
    prior_games: Sequence[Any],
    feeds: Any,
    known_d1: set[str],
    confs: Mapping[str, str],
    fin2: dict[str, Any] | None,
    cache: dict[int, dict[str, Any]],
    prior_season: int,
) -> dict[str, Any] | None:
    if fin1 is None or "v13_ext_mu" in fin1:
        return fin1
    if prior_season not in cache and prior_games:
        cache[prior_season] = compute_v13_prior_ext_finals(prior_games, feeds, known_d1, confs, fin2)
    extra = cache.get(prior_season)
    if not extra:
        return fin1
    return {**fin1, **extra}


def extract_v13_spread_addon(
    v8_model: Any,
    history: Sequence[Any],
    upcoming: Sequence[Any],
    *,
    v7_overrides: Mapping[str, Any] | None = None,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], dict[str, Any], dict[str, float]]:
    """Extract canonical V8 + V13 extra spread/vol features and Stage-1 V7 margins per ``event_id``."""
    if not upcoming:
        return {}, {}, {}

    seen_ids = {g.event_id for g in v8_model._archive.games}
    merged_all = list(v8_model._archive.games) + [g for g in history if g.event_id not in seen_ids]
    by_day: dict[str, list[Any]] = defaultdict(list)
    for u in upcoming:
        by_day[_et_day_str(u.event_start_utc)].append(u)

    merged_by_season: dict[int, list[Any]] = defaultdict(list)
    for g in merged_all:
        merged_by_season[ncaab_season_year(g.start)].append(g)

    days_by_season: dict[int, list[str]] = defaultdict(list)
    for day in sorted(by_day):
        days_by_season[ncaab_season_year(parse_utc(by_day[day][0].event_start_utc))].append(day)

    known_d1 = set(v8_model.team_priors.keys())
    arenas = v8_model._feeds.arenas()
    ext_cache = getattr(v8_model, "_v13_ext_cache", None)
    if ext_cache is None:
        ext_cache = {}
        v8_model._v13_ext_cache = ext_cache

    feats_out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    v7_all: dict[str, Any] = {}
    n_min_out: dict[str, float] = {}

    for sy, s_days in sorted(days_by_season.items()):
        max_day = max(s_days)
        cutoff_max = max(by_day[max_day], key=lambda u: parse_utc(u.event_start_utc)).event_start_utc
        v8_model._feeds.ensure_day_boxes(f"{sy - 1}-07-01", max_day)
        prior_pb = v8_model._feeds.prior_player_season(sy - 1)
        fin1, fin2 = v8_model._prior_finals_up_to(merged_by_season, sy)
        confs = v8_model._v7_serving._model._conf_ids.get(sy, {})
        fin1_e = _enrich_fin1_ext(
            fin1,
            merged_by_season.get(sy - 1, ()),
            v8_model._feeds,
            known_d1,
            v8_model._v7_serving._model._conf_ids.get(sy - 1, {}),
            fin2,
            ext_cache,
            sy - 1,
        )
        s_games = [
            g
            for g in merged_by_season.get(sy, ())
            if _et_day_str(g.start) < max_day and g.start < parse_utc(cutoff_max)
        ]
        state = SeasonV8State(sy, s_games, known_d1, v8_model._feeds, fin1_e, fin2, prior_pb, confs)
        addon = SeasonV13Addon(state)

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
                    v7_day = v8_model._v7_serving.margins(history, games_day)
                except ValueError:
                    v7_day = {}
            v7_all.update(v7_day)
            k = bisect.bisect_left(state.days, day)
            state.advance_to(k)
            addon.advance_to(k)
            st = state.solve_day_state(k)
            ad_st = addon.solve_day_addon(k, st)
            for u in games_day:
                eid = str(u.event_id)
                vm = v7_day.get(eid)
                if vm is None:
                    continue
                x_v8 = state.feature_vector(u, day, st, vm.mean, arenas)
                n_min_val = float(getattr(state, "last_n_min", float(vm.sample)))
                n_min_out[eid] = n_min_val
                v8_model._last_n_min_by_id[eid] = n_min_val
                vecs = addon.extract_pair(
                    u.home_team, u.away_team, day, bool(u.neutral_site), st, ad_st, float(vm.mean), 142.0
                )
                feats_out[eid] = (x_v8, vecs["spread"], vecs["vol"])

    return feats_out, v7_all, n_min_out


def extract_v13_total_addon(
    core_model: Any,
    history: Sequence[Any],
    upcoming: Sequence[Any],
) -> dict[str, tuple[tuple[float, np.ndarray, float, float, float], np.ndarray, np.ndarray]]:
    """Extract canonical V7-total pack + V13 extra total/vol vectors keyed by ``event_id``."""
    if not upcoming:
        return {}

    seen_ids = {g.event_id for g in core_model._archive.games}
    merged_all = list(core_model._archive.games) + [g for g in history if g.event_id not in seen_ids]
    merged_by_season: dict[int, list[Any]] = defaultdict(list)
    for g in merged_all:
        merged_by_season[ncaab_season_year(g.start)].append(g)

    groups: dict[tuple[int, str], list[Any]] = defaultdict(list)
    for u in upcoming:
        dt = parse_utc(u.event_start_utc)
        groups[(ncaab_season_year(dt), _et_day_str(dt))].append(u)

    arenas = core_model._feeds.arenas()
    d1_union: set[str] = set()
    for cmap in core_model._conferences_by_season.values():
        d1_union.update(cmap.keys())
    if core_model._team_confs_fallback is not None:
        d1_union.update(core_model._team_confs_fallback.keys())
    else:
        d1_union.update(core_model._get_fallback().team_conferences.keys())

    ext_cache = getattr(core_model, "_v13_ext_cache", None)
    if ext_cache is None:
        ext_cache = {}
        core_model._v13_ext_cache = ext_cache

    out: dict[str, tuple[tuple[float, np.ndarray, float, float, float], np.ndarray, np.ndarray]] = {}
    for sy in sorted({s for s, _ in groups}):
        s_days = sorted({d for s_y, d in groups if s_y == sy})
        max_day = max(s_days)
        cutoff_max = max(
            (u for d in s_days for u in groups[(sy, d)]),
            key=lambda u: parse_utc(u.event_start_utc),
        ).event_start_utc
        core_model._feeds.ensure_day_boxes(f"{sy - 1}-07-01", max_day)
        prior_pb = core_model._feeds.prior_player_season(sy - 1)
        fin1, fin2, tot_fin1 = core_model._prior_finals_up_to(merged_by_season, sy)
        confs = core_model._conferences_by_season.get(sy) or core_model._get_fallback().team_conferences
        confs_prev = (
            core_model._conferences_by_season.get(sy - 1) or core_model._get_fallback().team_conferences
        )
        fin1_e = _enrich_fin1_ext(
            fin1,
            merged_by_season.get(sy - 1, ()),
            core_model._feeds,
            d1_union,
            confs_prev,
            fin2,
            ext_cache,
            sy - 1,
        )
        s_games = [
            g
            for g in merged_by_season.get(sy, ())
            if _et_day_str(g.start) < max_day and g.start < parse_utc(cutoff_max)
        ]
        state = SeasonTotalV7State(
            sy, s_games, d1_union, core_model._feeds, fin1_e, fin2, tot_fin1, prior_pb, confs
        )
        state.early_prior_anchor = core_model.early_prior_anchor
        addon = SeasonV13Addon(state)
        for day in s_days:
            k = bisect.bisect_left(state.days, day)
            state.advance_to(k)
            addon.advance_to(k)
            st = state.solve_total_day_state(k)
            ad_st = addon.solve_day_addon(k, st)
            for u in groups[(sy, day)]:
                fv = state.total_feature_vector(u, day, st, arenas)
                if fv is None:
                    continue
                anchor = float(fv[0])
                vecs = addon.extract_pair(
                    u.home_team, u.away_team, day, bool(u.neutral_site), st, ad_st, 0.0, anchor
                )
                out[str(u.event_id)] = (fv, vecs["total"], vecs["vol"])
    return out
