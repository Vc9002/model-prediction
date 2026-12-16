"""Strictly PIT Deep NBA Basketball Feature Extractor (2018-10 .. 2026-12-12).

Zero market/odds/ESPN/Polymarket inputs anywhere. Every feature for game-date `D`
uses ONLY games completed strictly before `D` (`date < D`), static schedule geometry,
and pre-tip injury availability (`exavail` vs `avail` minutes from `AdaptiveV13PlayerState`).

Feature Families Built:
  1. Online Exponential Ridge SOS-Adjusted Matrix Systems (`sos_*`):
     - Fast (`HL=18d`) & Med (`HL=45d`) opponent-adjusted Net Margin (capped +/-20),
       Non-Blowout Net, Offensive & Defensive Rating per 100 poss, and Pace.
     - Opponent-adjusted Four Factors + Shot Diet (`oefg, defg, otov, dtov, oorb, dorb,
       oftr, dftr, o3pr, d3pr`), all solved via exact `(X^T W X + lam I)^-1 X^T W y`.
  2. Regulation-Cleaned League Scoring Regime & Variance (`reg_lg_*`, `vol_*`):
     - OT-normalized (`240 / team_min`) league ORtg, Pace, Total at fast/med decays.
     - Rolling scoring & margin volatility (`std_pts_12`, `std_tot_12`, `std_margin_12`).
  3. 3PT/FT Shooting & Opponent-3PT-Defense Luck Regression (`luck_*`, `V7`/`N6`):
     - Team offensive `3P%` hot/cold vs baseline, Opponent `3P%` allowed luck vs league,
       2P% regression, Pythagorean & Close-game (`|m| <= 5`) win luck.
  4. Player On/Off, Rotation Churn, & Usage-Absorption Shock (`churn_*`, `onoff_*`):
     - L1 rotation churn (`av.minutes` vs trailing 8-game minutes distribution),
       missing primary creator absorption penalty vs opponent ball pressure,
       game-level shrunk player on/off net & pace delta.
  5. Schedule Spot & Standings Motivation (`sched_*`, `N8`):
     - `3-in-4`, `4-in-6`, first-home-after-3+-road-trip letdown, revenge spot,
       win% gap, late-season tanking/load-management asymmetry.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence
from datetime import date
from typing import Any

import numpy as np
from spread_c9_c10.models import C9Params, project_team_c9

from model_prediction.features.nba_player_ratings import (
    HOLDOUT_START,
    STAT_KEYS,
    GameBox,
    InjuryReportIndex,
    decision_time,
)

_IDX = {k: i for i, k in enumerate(STAT_KEYS)}


class _OnlineRidge30:
    """Online exponentially decayed 31-param (30 teams + 1 HCA) or 30-param Ridge solver."""

    def __init__(self, halflife_days: float, reg_lam: float, *, with_hca: bool = True) -> None:
        self.hl = float(halflife_days)
        self.lam = float(reg_lam)
        self.with_hca = bool(with_hca)
        self.t2i: dict[str, int] = {}
        self.dim = 31 if with_hca else 30
        self.XTX = np.zeros((self.dim, self.dim), dtype=float)
        self.XTy = np.zeros(self.dim, dtype=float)
        self.last_day: date | None = None
        self.last_season: int | None = None
        self.coef = np.zeros(self.dim, dtype=float)

    def _idx(self, tid: str) -> int | None:
        # A 31st id gets no slot: `hash(tid) % 30` differed per process and aliased it onto a
        # real team, so the same replay could give different ratings on two runs.
        i = self.t2i.get(tid)
        if i is None and len(self.t2i) < 30:
            i = self.t2i[tid] = len(self.t2i)
        return i

    def decay_to(self, today: date, season_year: int, *, season_retain: float = 0.40) -> None:
        if self.last_day is not None:
            dt = max(0, (today - self.last_day).days)
            if dt > 0:
                fac = 0.5 ** (float(dt) / self.hl)
                self.XTX *= fac
                self.XTy *= fac
        if self.last_season is not None and season_year != self.last_season:
            # Keep HCA well-anchored across seasons while shrinking team priors
            if self.with_hca:
                hca_diag = self.XTX[-1, -1]
                hca_rhs = self.XTy[-1]
                self.XTX *= season_retain
                self.XTy *= season_retain
                self.XTX[-1, -1] = 0.85 * hca_diag
                self.XTy[-1] = 0.85 * hca_rhs
            else:
                self.XTX *= season_retain
                self.XTy *= season_retain
        self.last_day = today
        self.last_season = season_year

    def solve(self) -> None:
        reg = np.eye(self.dim, dtype=float) * self.lam
        if self.with_hca:
            reg[-1, -1] = min(self.lam, 2.0)
        self.coef = np.linalg.solve(self.XTX + reg, self.XTy)

    def add_diff_obs(self, hid: str, aid: str, y: float, weight: float = 1.0) -> None:
        ih, ia = self._idx(hid), self._idx(aid)
        if ih is None or ia is None:
            return
        x = np.zeros(self.dim, dtype=float)
        x[ih] = 1.0
        x[ia] = -1.0
        if self.with_hca:
            x[-1] = 1.0
        self.XTX += weight * np.outer(x, x)
        self.XTy += weight * y * x

    def add_sum_obs(self, hid: str, aid: str, y: float, weight: float = 1.0) -> None:
        ih, ia = self._idx(hid), self._idx(aid)
        if ih is None or ia is None:
            return
        x = np.zeros(self.dim, dtype=float)
        x[ih] = 1.0
        x[ia] = 1.0
        if self.with_hca:
            x[-1] = 1.0
        self.XTX += weight * np.outer(x, x)
        self.XTy += weight * y * x

    def pred_diff(self, hid: str, aid: str) -> float:
        ih, ia = self.t2i.get(hid), self.t2i.get(aid)
        vh = float(self.coef[ih]) if ih is not None else 0.0
        va = float(self.coef[ia]) if ia is not None else 0.0
        hca = float(self.coef[-1]) if self.with_hca else 0.0
        return vh - va + hca

    def team_val(self, tid: str) -> float:
        i = self.t2i.get(tid)
        return float(self.coef[i]) if i is not None else 0.0

    def pred_sum(self, hid: str, aid: str) -> float:
        ih, ia = self.t2i.get(hid), self.t2i.get(aid)
        vh = float(self.coef[ih]) if ih is not None else 0.0
        va = float(self.coef[ia]) if ia is not None else 0.0
        hca = float(self.coef[-1]) if self.with_hca else 0.0
        return vh + va + hca


class _OnlineRidgeOffDef:
    """Online exponentially decayed 61-param (30 Off + 30 Def + 1 HCA) Ridge solver."""

    def __init__(self, halflife_days: float, reg_lam: float) -> None:
        self.hl = float(halflife_days)
        self.lam = float(reg_lam)
        self.t2i: dict[str, int] = {}
        self.dim = 61
        self.XTX = np.zeros((self.dim, self.dim), dtype=float)
        self.XTy = np.zeros(self.dim, dtype=float)
        self.last_day: date | None = None
        self.last_season: int | None = None
        self.coef = np.zeros(self.dim, dtype=float)

    def _idx(self, tid: str) -> int | None:
        # A 31st id gets no slot: `hash(tid) % 30` differed per process and aliased it onto a
        # real team, so the same replay could give different ratings on two runs.
        i = self.t2i.get(tid)
        if i is None and len(self.t2i) < 30:
            i = self.t2i[tid] = len(self.t2i)
        return i

    def decay_to(self, today: date, season_year: int, *, season_retain: float = 0.40) -> None:
        if self.last_day is not None:
            dt = max(0, (today - self.last_day).days)
            if dt > 0:
                fac = 0.5 ** (float(dt) / self.hl)
                self.XTX *= fac
                self.XTy *= fac
        if self.last_season is not None and season_year != self.last_season:
            hca_d, hca_r = self.XTX[-1, -1], self.XTy[-1]
            self.XTX *= season_retain
            self.XTy *= season_retain
            self.XTX[-1, -1] = 0.85 * hca_d
            self.XTy[-1] = 0.85 * hca_r
        self.last_day = today
        self.last_season = season_year

    def solve(self) -> None:
        reg = np.eye(self.dim, dtype=float) * self.lam
        reg[-1, -1] = min(self.lam, 2.0)
        self.coef = np.linalg.solve(self.XTX + reg, self.XTy)

    def add_matchup(self, off_id: str, def_id: str, is_home_off: bool, y: float, weight: float = 1.0) -> None:
        io, idf = self._idx(off_id), self._idx(def_id)
        if io is None or idf is None:
            return
        x = np.zeros(self.dim, dtype=float)
        x[io] = 1.0
        x[30 + idf] = 1.0
        x[-1] = 1.0 if is_home_off else -1.0
        self.XTX += weight * np.outer(x, x)
        self.XTy += weight * y * x

    def get_od(self, tid: str) -> tuple[float, float]:
        i = self.t2i.get(tid)
        if i is None:
            return 0.0, 0.0
        return float(self.coef[i]), float(self.coef[30 + i])

    def pred(self, off_id: str, def_id: str, is_home_off: bool) -> float:
        o, _ = self.get_od(off_id)
        _, d = self.get_od(def_id)
        h = float(self.coef[-1]) * (1.0 if is_home_off else -1.0)
        return o + d + h


def _team_box_dict(g: GameBox, home: bool) -> dict[str, float]:
    s = {k: 0.0 for k in STAT_KEYS}
    tm = 0.0
    for p in g.side(home):
        tm += float(p.minutes)
        for k, i in _IDX.items():
            s[k] += float(p.stats[i])
    s["team_min"] = tm
    return s


def extract_pit_deep_features(
    all_games: Sequence[GameBox],
    st_365: Any,
    inj_hist: InjuryReportIndex,
    inj_post: InjuryReportIndex,
    c9: C9Params,
    *,
    start_date: str = "2018-10-16",
    end_date_excl: str = "2026-12-13",
) -> dict[str, dict[str, float]]:
    """Compute all strictly PIT deep features across `all_games` aligned by `event_id`."""
    # Group sorted games by date
    by_day: dict[str, list[GameBox]] = defaultdict(list)
    for g in all_games:
        if g.date < end_date_excl:
            by_day[g.date].append(g)

    # 1. Online Exponential Ridge Systems
    r_net_f = _OnlineRidge30(halflife_days=18.0, reg_lam=7.0, with_hca=True)
    r_net_m = _OnlineRidge30(halflife_days=45.0, reg_lam=14.0, with_hca=True)
    r_ng_f = _OnlineRidge30(halflife_days=22.0, reg_lam=9.0, with_hca=True)
    r_pace_f = _OnlineRidge30(halflife_days=18.0, reg_lam=8.0, with_hca=True)
    r_pace_m = _OnlineRidge30(halflife_days=45.0, reg_lam=16.0, with_hca=True)

    r_od_f = _OnlineRidgeOffDef(halflife_days=18.0, reg_lam=10.0)
    r_od_m = _OnlineRidgeOffDef(halflife_days=45.0, reg_lam=18.0)
    r_efg = _OnlineRidgeOffDef(halflife_days=28.0, reg_lam=14.0)
    r_tov = _OnlineRidgeOffDef(halflife_days=28.0, reg_lam=14.0)
    r_orb = _OnlineRidgeOffDef(halflife_days=30.0, reg_lam=16.0)
    r_ftr = _OnlineRidgeOffDef(halflife_days=28.0, reg_lam=16.0)
    r_3pr = _OnlineRidgeOffDef(halflife_days=28.0, reg_lam=14.0)
    r_2pp = _OnlineRidgeOffDef(halflife_days=30.0, reg_lam=16.0)

    # 2. League Scoring Regimes (OT-cleaned regulation baselines!)
    lg_ortg_f, lg_ortg_m, lg_w_f, lg_w_m = 113.0, 113.0, 0.0, 0.0
    lg_pace_f, lg_pace_m = 99.0, 99.0
    lg_efg_m, lg_tov_m, lg_orb_m, lg_ftr_m, lg_3pr_m, lg_2pp_m = 0.57, 0.135, 0.24, 0.25, 0.145, 0.36
    lg_3pp_m, lg_ft_m = 0.145, 0.57
    sea_ortg: dict[int, list[float]] = defaultdict(list)
    sea_pace: dict[int, list[float]] = defaultdict(list)
    sea_tot: dict[int, list[float]] = defaultdict(list)
    prev_sea_ortg: deque[float] = deque(maxlen=200)
    prev_sea_pace: deque[float] = deque(maxlen=200)
    prev_sea_tot: deque[float] = deque(maxlen=200)
    cur_season: int | None = None

    # 3. Shooting & Defense Luck EWM (V7-inspired)
    fg3_att_o_f: dict[str, float] = defaultdict(float)
    fg3_made_o_f: dict[str, float] = defaultdict(float)
    fg3_att_o_s: dict[str, float] = defaultdict(float)
    fg3_made_o_s: dict[str, float] = defaultdict(float)
    fg3_att_d_f: dict[str, float] = defaultdict(float)
    fg3_made_d_f: dict[str, float] = defaultdict(float)
    ft_att_o_f: dict[str, float] = defaultdict(float)
    ft_made_o_f: dict[str, float] = defaultdict(float)
    fg2_att_d_f: dict[str, float] = defaultdict(float)
    fg2_made_d_f: dict[str, float] = defaultdict(float)

    # 4. Rolling Volatility, Close Luck, Pythagorean Luck, & Rotation Churn
    pts_hist: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=12))
    tot_hist: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=12))
    margin_hist: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=12))
    starter_min_hist: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=10))
    team_dates: dict[str, deque[date]] = defaultdict(lambda: deque(maxlen=12))
    team_road: dict[str, int] = defaultdict(int)
    team_last_was_road3: dict[str, float] = defaultdict(float)
    team_sea_wins: dict[tuple[str, int], int] = defaultdict(int)
    team_sea_games: dict[tuple[str, int], int] = defaultdict(int)
    team_sea_pts_f: dict[tuple[str, int], float] = defaultdict(float)
    team_sea_pts_a: dict[tuple[str, int], float] = defaultdict(float)
    close_games_n: dict[str, float] = defaultdict(float)
    close_wins_n: dict[str, float] = defaultdict(float)
    last_h2h_margin: dict[tuple[str, str], tuple[date, float]] = {}

    # Trailing team player minute-shares & Player Game On/Off trackers
    rot_shares: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    rot_w: dict[str, float] = defaultdict(float)
    tm_ewm_m: dict[str, float] = defaultdict(float)
    tm_ewm_p: dict[str, float] = defaultdict(float)
    tm_ewm_w: dict[str, float] = defaultdict(float)
    on_w: dict[str, float] = defaultdict(float)
    on_m: dict[str, float] = defaultdict(float)
    on_p: dict[str, float] = defaultdict(float)
    off_w: dict[str, float] = defaultdict(float)
    off_m: dict[str, float] = defaultdict(float)
    off_p: dict[str, float] = defaultdict(float)

    out: dict[str, dict[str, float]] = {}

    # Wait: st_365 starts fresh inside its own state if passed cleanly; let's iterate st_365 via day loop!
    # Check st_365's team/player state is walked identically using iter_walk_custom logic:
    from spread_c9_c10.models import iter_walk_custom

    def _season_baselines(sy: int) -> tuple[float, float, float]:
        so = sea_ortg.get(sy, [])
        sp = sea_pace.get(sy, [])
        st_l = sea_tot.get(sy, [])
        if len(so) >= 60:
            # Blend current season fast (last 45 games) and full current season so early shift isn't stale!
            return (
                float(0.55 * np.mean(so[-45:]) + 0.45 * np.mean(so[-180:])),
                float(0.55 * np.mean(sp[-45:]) + 0.45 * np.mean(sp[-180:])),
                float(0.55 * np.mean(st_l[-45:]) + 0.45 * np.mean(st_l[-180:])),
            )
        w_cur = len(so) / 60.0
        cur_o = float(np.mean(so)) if so else lg_ortg_f
        cur_p = float(np.mean(sp)) if sp else lg_pace_f
        cur_t = float(np.mean(st_l)) if st_l else (2.0 * lg_ortg_f * lg_pace_f / 100.0)
        prv_o = float(np.mean(list(prev_sea_ortg))) if prev_sea_ortg else lg_ortg_m
        prv_p = float(np.mean(list(prev_sea_pace))) if prev_sea_pace else lg_pace_m
        prv_t = float(np.mean(list(prev_sea_tot))) if prev_sea_tot else (2.0 * lg_ortg_m * lg_pace_m / 100.0)
        return (
            w_cur * cur_o + (1.0 - w_cur) * prv_o,
            w_cur * cur_p + (1.0 - w_cur) * prv_p,
            w_cur * cur_t + (1.0 - w_cur) * prv_t,
        )

    def _on_day(day: str, dgames: list[GameBox], st: Any) -> None:
        nonlocal cur_season, lg_ortg_f, lg_ortg_m, lg_w_f, lg_w_m, lg_pace_f, lg_pace_m
        nonlocal lg_efg_m, lg_tov_m, lg_orb_m, lg_ftr_m, lg_3pr_m, lg_2pp_m, lg_3pp_m, lg_ft_m

        today_d = date.fromisoformat(day)
        sy = dgames[0].season_year
        if cur_season is not None and sy != cur_season:
            prev_sea_ortg.extend(sea_ortg.get(cur_season, [])[-200:])
            prev_sea_pace.extend(sea_pace.get(cur_season, [])[-200:])
            prev_sea_tot.extend(sea_tot.get(cur_season, [])[-200:])
        cur_season = sy

        for mod in (
            r_net_f,
            r_net_m,
            r_ng_f,
            r_pace_f,
            r_pace_m,
            r_od_f,
            r_od_m,
            r_efg,
            r_tov,
            r_orb,
            r_ftr,
            r_3pr,
            r_2pp,
        ):
            mod.decay_to(today_d, sy)
            mod.solve()

        base_ortg, base_pace, base_tot = _season_baselines(sy)
        inj = inj_hist if day < HOLDOUT_START else inj_post
        cov = inj.covers(day)

        if day >= start_date:
            for g in dgames:
                eid = str(g.event_id)
                hid, aid = g.home_id, g.away_id

                # 1. SOS Predictions
                sp_f = r_net_f.pred_diff(hid, aid)
                sp_m = r_net_m.pred_diff(hid, aid)
                sp_ng = r_ng_f.pred_diff(hid, aid)
                pace_f = base_pace + r_pace_f.pred_sum(hid, aid)
                pace_m = base_pace + r_pace_m.pred_sum(hid, aid)
                ortg_h_f = base_ortg + r_od_f.pred(hid, aid, True)
                ortg_a_f = base_ortg + r_od_f.pred(aid, hid, False)
                ortg_h_m = base_ortg + r_od_m.pred(hid, aid, True)
                ortg_a_m = base_ortg + r_od_m.pred(aid, hid, False)

                sos_tot_f = (pace_f / 100.0) * (ortg_h_f + ortg_a_f)
                sos_tot_m = (pace_m / 100.0) * (ortg_h_m + ortg_a_m)
                sos_sp_od_f = (pace_f / 100.0) * (ortg_h_f - ortg_a_f)
                sos_sp_od_m = (pace_m / 100.0) * (ortg_h_m - ortg_a_m)

                # Four Factors & Shot Diet Matchups (relative to league baseline)
                efg_h = r_efg.pred(hid, aid, True)
                efg_a = r_efg.pred(aid, hid, False)
                tov_h = r_tov.pred(hid, aid, True)
                tov_a = r_tov.pred(aid, hid, False)
                orb_h = r_orb.pred(hid, aid, True)
                orb_a = r_orb.pred(aid, hid, False)
                ftr_h = r_ftr.pred(hid, aid, True)
                ftr_a = r_ftr.pred(aid, hid, False)
                p3r_h = r_3pr.pred(hid, aid, True)
                p3r_a = r_3pr.pred(aid, hid, False)
                p2p_h = r_2pp.pred(hid, aid, True)
                p2p_a = r_2pp.pred(aid, hid, False)

                # Asymmetric 3PT Defense * Opponent 3PT Volume collision
                oh_3pr, dh_3pr = r_3pr.get_od(hid)
                oa_3pr, da_3pr = r_3pr.get_od(aid)
                oh_ftr, dh_ftr = r_ftr.get_od(hid)
                oa_ftr, da_ftr = r_ftr.get_od(aid)

                # 2. Shooting & Defense Luck (regressed over exact STAT_KEYS: fg3m/fga and TS%)
                def _luck(tid: str) -> tuple[float, float, float, float]:
                    fg3_o_f = (fg3_made_o_f[tid] + 150.0 * lg_3pp_m) / (fg3_att_o_f[tid] + 150.0)
                    fg3_o_s = (fg3_made_o_s[tid] + 450.0 * lg_3pp_m) / (fg3_att_o_s[tid] + 450.0)
                    fg3_d_luck = (
                        (fg3_made_d_f[tid] + 180.0 * lg_3pp_m) / (fg3_att_d_f[tid] + 180.0)
                    ) - lg_3pp_m
                    ts_o_luck = ((ft_made_o_f[tid] + 600.0 * lg_ft_m) / (ft_att_o_f[tid] + 600.0)) - lg_ft_m
                    ts_d_luck = ((fg2_made_d_f[tid] + 700.0 * lg_ft_m) / (fg2_att_d_f[tid] + 700.0)) - lg_ft_m
                    return float(fg3_o_f - fg3_o_s), float(fg3_d_luck), float(ts_o_luck), float(ts_d_luck)

                lk_h = _luck(hid)
                lk_a = _luck(aid)

                # 3. Volatility & Close-Game Luck
                def _vol(tid: str) -> tuple[float, float, float, float, float, float]:
                    ph = pts_hist[tid]
                    th = tot_hist[tid]
                    mh = margin_hist[tid]
                    sm = starter_min_hist[tid]
                    pts_sd = float(np.std(ph)) if len(ph) >= 4 else 11.5
                    tot_sd = float(np.std(th)) if len(th) >= 4 else 17.5
                    mar_sd = float(np.std(mh)) if len(mh) >= 4 else 13.5
                    st_min = float(np.mean(sm)) if sm else 155.0
                    # Pythagorean win% vs actual win%
                    ng = team_sea_games[(tid, sy)]
                    wp = float(team_sea_wins[(tid, sy)] + 2.0) / float(ng + 4.0)
                    pf = max(1.0, team_sea_pts_f[(tid, sy)] + 440.0)
                    pa = max(1.0, team_sea_pts_a[(tid, sy)] + 440.0)
                    pyth = (pf**13.91) / ((pf**13.91) + (pa**13.91))
                    pyth_luck = wp - pyth
                    c_luck = ((close_wins_n[tid] + 2.5) / (close_games_n[tid] + 5.0)) - pyth
                    return pts_sd, tot_sd, mar_sd, st_min, float(pyth_luck), float(c_luck)

                vh = _vol(hid)
                va = _vol(aid)

                # 4. Player Rotation Churn, Usage Absorption & On/Off Impact
                when = decision_time(g)
                rep_h = inj.team_report(day, g.away_name, g.home_name, g.home_name, when) if cov else None
                rep_a = inj.team_report(day, g.away_name, g.home_name, g.away_name, when) if cov else None
                ex_h = st.project_team(hid, sy)
                ex_a = st.project_team(aid, sy)
                av_h = project_team_c9(st, hid, sy, rep_h, c9) if (rep_h and rep_h.players) else ex_h
                av_a = project_team_c9(st, aid, sy, rep_a, c9) if (rep_a and rep_a.players) else ex_a
                if av_h.reason is not None:
                    av_h = ex_h
                if av_a.reason is not None:
                    av_a = ex_a

                def _lineup_shock(tid: str, ex_p: Any, av_p: Any) -> tuple[float, float, float, float, float]:
                    # Returns (rot_churn, lost_usg, usg_conc_rem, onoff_net, onoff_pace)
                    if av_p is None or av_p.reason is not None or not getattr(av_p, "minutes", None):
                        return 0.0, 0.0, 0.0, 0.0, 0.0
                    av_m = av_p.minutes
                    tot_m = max(1.0, sum(float(v) for v in av_m.values()))
                    rw = rot_w[tid]
                    churn = 0.0
                    if rw > 1.0:
                        hist_m = rot_shares[tid]
                        keys = set(av_m.keys()) | set(hist_m.keys())
                        l1 = sum(
                            abs(float(av_m.get(k, 0.0)) / tot_m - (float(hist_m.get(k, 0.0)) / rw))
                            for k in keys
                        )
                        churn = 0.5 * l1

                    ex_m = getattr(ex_p, "minutes", None) or {}
                    lost_usg = 0.0
                    oo_net = 0.0
                    oo_pace = 0.0
                    rem_pts: list[float] = []
                    for pid, am in av_m.items():
                        r = st.box_rates_of(pid)
                        rem_pts.append((float(am) / 48.0) * float(r[_IDX["pts"]]))
                    rem_pts.sort(reverse=True)
                    top1_share = float(rem_pts[0] / max(1.0, sum(rem_pts))) if rem_pts else 0.25

                    for pid, em in ex_m.items():
                        lost_frac = max(0.0, float(em) - float(av_m.get(pid, 0.0))) / 48.0
                        if lost_frac <= 0.02:
                            continue
                        r = st.box_rates_of(pid)
                        lost_usg += lost_frac * (float(r[_IDX["pts"]]) + 0.8 * float(r[_IDX["ast"]]))
                        # Shrunk Player On/Off delta
                        nw, fw = on_w[pid], off_w[pid]
                        if nw >= 4.0 and fw >= 1.5:
                            sh = (fw / (fw + 10.0)) * (nw / (nw + 10.0))
                            oo_net += lost_frac * sh * ((on_m[pid] / nw) - (off_m[pid] / fw))
                            oo_pace += lost_frac * sh * ((on_p[pid] / nw) - (off_p[pid] / fw))
                    return float(churn), float(lost_usg), float(top1_share), float(oo_net), float(oo_pace)

                lsh = _lineup_shock(hid, ex_h, av_h)
                lsa = _lineup_shock(aid, ex_a, av_a)

                # 5. Schedule Spots & Standings Pressure
                def _sched(tid: str) -> tuple[float, float, float, float]:
                    ds = team_dates[tid]
                    is_3in4 = 1.0 if sum(1 for d in ds if 1 <= (today_d - d).days <= 3) >= 2 else 0.0
                    is_4in6 = 1.0 if sum(1 for d in ds if 1 <= (today_d - d).days <= 5) >= 3 else 0.0
                    ng = team_sea_games[(tid, sy)]
                    wp = float(team_sea_wins[(tid, sy)] + 2.0) / float(ng + 4.0)
                    tank = (0.40 - wp) if (ng >= 50 and wp < 0.38) else 0.0
                    return is_3in4, is_4in6, float(wp), float(tank)

                sch_h = _sched(hid)
                sch_a = _sched(aid)
                first_home_trip_h = float(team_last_was_road3[hid])
                h2h_key = (min(hid, aid), max(hid, aid))
                rev_diff = 0.0
                if h2h_key in last_h2h_margin:
                    pd, pm_ha = last_h2h_margin[h2h_key]
                    if (today_d - pd).days <= 35:
                        # pm_ha is from min_id perspective; convert to hid - aid
                        pm_h = pm_ha if hid == h2h_key[0] else -pm_ha
                        if pm_h <= -15.0:
                            rev_diff = 1.0
                        elif pm_h >= 15.0:
                            rev_diff = -1.0

                out[eid] = {
                    # SOS Spread & Total core
                    "sos_sp_f": float(sp_f),
                    "sos_sp_m": float(sp_m),
                    "sos_sp_f_minus_m": float(sp_f - sp_m),
                    "sos_ng_sp_f": float(sp_ng),
                    "sos_sp_od_f": float(sos_sp_od_f),
                    "sos_sp_od_m": float(sos_sp_od_m),
                    "sos_pace_f": float(pace_f),
                    "sos_pace_m": float(pace_m),
                    "sos_tot_f": float(sos_tot_f),
                    "sos_tot_m": float(sos_tot_m),
                    "sos_tot_f_minus_m": float(sos_tot_f - sos_tot_m),
                    "reg_lg_tot": float(base_tot),
                    "reg_lg_pace": float(base_pace),
                    "reg_lg_ortg": float(base_ortg),
                    "reg_lg_ortg_trend": float(lg_ortg_f - lg_ortg_m),
                    "reg_lg_pace_trend": float(lg_pace_f - lg_pace_m),
                    # SOS Four-Factors asymmetries (Spread) & collisions (Totals)
                    "sos_efg_diff": float(efg_h - efg_a),
                    "sos_efg_sum": float(efg_h + efg_a),
                    "sos_tov_diff": float(tov_h - tov_a),
                    "sos_tov_sum": float(tov_h + tov_a),
                    "sos_orb_diff": float(orb_h - orb_a),
                    "sos_orb_sum": float(orb_h + orb_a),
                    "sos_ftr_diff": float(ftr_h - ftr_a),
                    "sos_ftr_sum": float(ftr_h + ftr_a),
                    "sos_3pr_diff": float(p3r_h - p3r_a),
                    "sos_3pr_sum": float(p3r_h + p3r_a),
                    "sos_2pp_diff": float(p2p_h - p2p_a),
                    "sos_2pp_sum": float(p2p_h + p2p_a),
                    "sos_3pr_collision_sum": float(
                        (oh_3pr + da_3pr) ** 2
                        - (oh_3pr - da_3pr) ** 2
                        + (oa_3pr + dh_3pr) ** 2
                        - (oa_3pr - dh_3pr) ** 2
                    ),
                    "sos_ftr_collision_sum": float(oh_ftr * da_ftr + oa_ftr * dh_ftr),
                    # Shooting & Close-Game Luck Regression
                    "lk_3p_off_diff": float(lk_h[0] - lk_a[0]),
                    "lk_3p_off_sum": float(lk_h[0] + lk_a[0]),
                    "lk_3p_def_luck_diff": float(lk_h[1] - lk_a[1]),
                    "lk_3p_def_luck_sum": float(lk_h[1] + lk_a[1]),
                    "lk_ft_diff": float(lk_h[2] - lk_a[2]),
                    "lk_ft_sum": float(lk_h[2] + lk_a[2]),
                    "lk_2p_def_luck_diff": float(lk_h[3] - lk_a[3]),
                    "lk_2p_def_luck_sum": float(lk_h[3] + lk_a[3]),
                    "pyth_luck_diff": float(vh[4] - va[4]),
                    "close_luck_diff": float(vh[5] - va[5]),
                    # Scoring & Margin Volatility (critical for Totals/Spread sigma!)
                    "pts_sd_sum": float(vh[0] + va[0]),
                    "tot_sd_mean": float(0.5 * (vh[1] + va[1])),
                    "mar_sd_mean": float(0.5 * (vh[2] + va[2])),
                    "starter_min_sum": float(vh[3] + va[3]),
                    "starter_min_diff": float(vh[3] - va[3]),
                    # Lineup Churn, Usage Shock & On/Off
                    "rot_churn_diff": float(lsh[0] - lsa[0]),
                    "rot_churn_sum": float(lsh[0] + lsa[0]),
                    "lost_usg_diff": float(lsh[1] - lsa[1]),
                    "lost_usg_sum": float(lsh[1] + lsa[1]),
                    "lost_usg_x_dtov_diff": float((lsh[1] * max(0.0, tov_h)) - (lsa[1] * max(0.0, tov_a))),
                    "rem_top1_share_diff": float(lsh[2] - lsa[2]),
                    "rem_top1_share_sum": float(lsh[2] + lsa[2]),
                    "onoff_net_diff": float(
                        -lsh[3] + lsa[3]
                    ),  # positive means home lost less/away lost more positive on-off!
                    "onoff_pace_sum": float(-(lsh[4] + lsa[4])),
                    # Schedule Spot & Motivation
                    "is_3in4_h": float(sch_h[0]),
                    "is_3in4_a": float(sch_a[0]),
                    "is_3in4_diff": float(sch_a[0] - sch_h[0]),
                    "is_4in6_sum": float(sch_h[1] + sch_a[1]),
                    "is_4in6_diff": float(sch_a[1] - sch_h[1]),
                    "first_home_trip_h": float(first_home_trip_h),
                    "wp_diff": float(sch_h[2] - sch_a[2]),
                    "tank_diff": float(sch_a[3] - sch_h[3]),
                    "revenge_spot": float(rev_diff),
                }

        # Advance state AFTER day's games settle!
        d_lg_f = 0.5 ** (1.0 / 90.0)
        d_lg_m = 0.5 ** (1.0 / 300.0)
        d_shoot_f = 0.5 ** (1.0 / 12.0)
        d_shoot_s = 0.5 ** (1.0 / 45.0)
        d_rot = 0.5 ** (1.0 / 8.0)

        for g in dgames:
            poss = g.possessions()
            if poss is None or poss <= 50.0 or not g.players:
                continue
            hb = _team_box_dict(g, True)
            ab = _team_box_dict(g, False)
            if hb["fga"] < 30.0 or ab["fga"] < 30.0:
                continue

            hid, aid = g.home_id, g.away_id
            ot_m = (240.0 / hb["team_min"]) if hb["team_min"] > 244.0 else 1.0
            ot_a = (240.0 / ab["team_min"]) if ab["team_min"] > 244.0 else 1.0
            poss_reg = poss * 0.5 * (ot_m + ot_a)

            hp_reg = float(g.home_score) * ot_m
            ap_reg = float(g.away_score) * ot_a
            tot_reg = hp_reg + ap_reg
            margin_raw = float(g.home_score - g.away_score)
            margin_cap = float(np.clip(margin_raw, -20.0, 20.0))
            ng_wt = 1.0 if abs(margin_raw) < 18.0 else 0.55

            h_ortg = 100.0 * hp_reg / max(60.0, poss_reg)
            a_ortg = 100.0 * ap_reg / max(60.0, poss_reg)

            # Update league averages
            lg_w_f = d_lg_f * lg_w_f + 1.0
            lg_w_m = d_lg_m * lg_w_m + 1.0
            lg_ortg_f += (0.5 * (h_ortg + a_ortg) - lg_ortg_f) * (1.0 / max(1.0, min(lg_w_f, 90.0)))
            lg_ortg_m += (0.5 * (h_ortg + a_ortg) - lg_ortg_m) * (1.0 / max(1.0, min(lg_w_m, 300.0)))
            lg_pace_f += (poss_reg - lg_pace_f) * (1.0 / max(1.0, min(lg_w_f, 90.0)))
            lg_pace_m += (poss_reg - lg_pace_m) * (1.0 / max(1.0, min(lg_w_m, 300.0)))

            sea_ortg[sy].append(0.5 * (h_ortg + a_ortg))
            sea_pace[sy].append(poss_reg)
            sea_tot[sy].append(tot_reg)

            # Update Online Ridge systems
            r_net_f.add_diff_obs(hid, aid, margin_cap)
            r_net_m.add_diff_obs(hid, aid, margin_cap)
            r_ng_f.add_diff_obs(hid, aid, margin_cap, weight=ng_wt)
            r_pace_f.add_sum_obs(hid, aid, poss_reg - lg_pace_f)
            r_pace_m.add_sum_obs(hid, aid, poss_reg - lg_pace_m)

            r_od_f.add_matchup(hid, aid, True, h_ortg - lg_ortg_f)
            r_od_f.add_matchup(aid, hid, False, a_ortg - lg_ortg_f)
            r_od_m.add_matchup(hid, aid, True, h_ortg - lg_ortg_m)
            r_od_m.add_matchup(aid, hid, False, a_ortg - lg_ortg_m)

            def _ff(
                b: dict[str, float], g_poss: float = poss
            ) -> tuple[float, float, float, float, float, float]:
                fga = max(1.0, b["fga"])
                tsa = max(1.0, 2.0 * (fga + 0.44 * b["fta"]))
                ts = b["pts"] / tsa
                tovp = b["tov"] / max(60.0, g_poss)
                ftr = b["fta"] / fga
                p3r = b["fg3m"] / fga
                rim_ts = max(0.0, b["pts"] - 3.0 * b["fg3m"]) / tsa
                return ts, tovp, ftr, p3r, rim_ts, b["oreb"]

            hf = _ff(hb)
            af = _ff(ab)
            h_orb = hb["oreb"] / max(1.0, hb["oreb"] + ab["dreb"])
            a_orb = ab["oreb"] / max(1.0, ab["oreb"] + hb["dreb"])

            w_lr = 1.0 / max(1.0, min(lg_w_m, 250.0))
            lg_efg_m += (0.5 * (hf[0] + af[0]) - lg_efg_m) * w_lr
            lg_tov_m += (0.5 * (hf[1] + af[1]) - lg_tov_m) * w_lr
            lg_orb_m += (0.5 * (h_orb + a_orb) - lg_orb_m) * w_lr
            lg_ftr_m += (0.5 * (hf[2] + af[2]) - lg_ftr_m) * w_lr
            lg_3pr_m += (0.5 * (hf[3] + af[3]) - lg_3pr_m) * w_lr
            lg_2pp_m += (0.5 * (hf[4] + af[4]) - lg_2pp_m) * w_lr
            lg_3pp_m = lg_3pr_m
            lg_ft_m = lg_efg_m

            r_efg.add_matchup(hid, aid, True, (hf[0] - lg_efg_m) * 100.0)
            r_efg.add_matchup(aid, hid, False, (af[0] - lg_efg_m) * 100.0)
            r_tov.add_matchup(hid, aid, True, (hf[1] - lg_tov_m) * 100.0)
            r_tov.add_matchup(aid, hid, False, (af[1] - lg_tov_m) * 100.0)
            r_orb.add_matchup(hid, aid, True, (h_orb - lg_orb_m) * 100.0)
            r_orb.add_matchup(aid, hid, False, (a_orb - lg_orb_m) * 100.0)
            r_ftr.add_matchup(hid, aid, True, (hf[2] - lg_ftr_m) * 100.0)
            r_ftr.add_matchup(aid, hid, False, (af[2] - lg_ftr_m) * 100.0)
            r_3pr.add_matchup(hid, aid, True, (hf[3] - lg_3pr_m) * 100.0)
            r_3pr.add_matchup(aid, hid, False, (af[3] - lg_3pr_m) * 100.0)
            r_2pp.add_matchup(hid, aid, True, (hf[4] - lg_2pp_m) * 100.0)
            r_2pp.add_matchup(aid, hid, False, (af[4] - lg_2pp_m) * 100.0)

            # Update Shooting Luck, Volatility, Schedule, Rotation & Player On/Off
            for tid, opp_b, own_b, is_h, p_reg, m_val in (
                (hid, ab, hb, True, hp_reg, margin_cap),
                (aid, hb, ab, False, ap_reg, -margin_cap),
            ):
                fg3_att_o_f[tid] = d_shoot_f * fg3_att_o_f[tid] + own_b["fga"]
                fg3_made_o_f[tid] = d_shoot_f * fg3_made_o_f[tid] + own_b["fg3m"]
                fg3_att_o_s[tid] = d_shoot_s * fg3_att_o_s[tid] + own_b["fga"]
                fg3_made_o_s[tid] = d_shoot_s * fg3_made_o_s[tid] + own_b["fg3m"]
                fg3_att_d_f[tid] = d_shoot_f * fg3_att_d_f[tid] + opp_b["fga"]
                fg3_made_d_f[tid] = d_shoot_f * fg3_made_d_f[tid] + opp_b["fg3m"]
                tsa_own = 2.0 * (own_b["fga"] + 0.44 * own_b["fta"])
                tsa_opp = 2.0 * (opp_b["fga"] + 0.44 * opp_b["fta"])
                ft_att_o_f[tid] = d_shoot_f * ft_att_o_f[tid] + tsa_own
                ft_made_o_f[tid] = d_shoot_f * ft_made_o_f[tid] + own_b["pts"]
                fg2_att_d_f[tid] = d_shoot_f * fg2_att_d_f[tid] + tsa_opp
                fg2_made_d_f[tid] = d_shoot_f * fg2_made_d_f[tid] + opp_b["pts"]

                pts_hist[tid].append(p_reg)
                tot_hist[tid].append(tot_reg)
                margin_hist[tid].append(m_val)
                st_min = sum(float(p.minutes) for p in g.side(is_h) if p.starter)
                starter_min_hist[tid].append(st_min)
                team_dates[tid].append(today_d)

                if is_h:
                    team_last_was_road3[tid] = 1.0 if team_road[tid] >= 3 else 0.0
                    team_road[tid] = 0
                else:
                    team_last_was_road3[tid] = 0.0
                    team_road[tid] += 1

                team_sea_games[(tid, sy)] += 1
                won = (g.home_score > g.away_score) if is_h else (g.away_score > g.home_score)
                if won:
                    team_sea_wins[(tid, sy)] += 1
                team_sea_pts_f[(tid, sy)] += float(g.home_score if is_h else g.away_score)
                team_sea_pts_a[(tid, sy)] += float(g.away_score if is_h else g.home_score)
                if abs(margin_raw) <= 5.0:
                    close_games_n[tid] = 0.992 * close_games_n[tid] + 1.0
                    close_wins_n[tid] = 0.992 * close_wins_n[tid] + (1.0 if won else 0.0)

                # Update Rotation Shares & Player On/Off residuals
                pls = g.side(is_h)
                tm_m = max(1.0, sum(float(p.minutes) for p in pls))
                rot_w[tid] = d_rot * rot_w[tid] + 1.0
                for pid in list(rot_shares[tid].keys()):
                    rot_shares[tid][pid] *= d_rot
                played_mins: dict[str, float] = {}
                for p in pls:
                    rot_shares[tid][p.player_id] += float(p.minutes) / tm_m
                    played_mins[p.player_id] = float(p.minutes)

                # Baseline residual vs trailing team margin & pace
                tw = tm_ewm_w[tid]
                base_m = (tm_ewm_m[tid] / tw) if tw > 1.0 else 0.0
                base_p = (tm_ewm_p[tid] / tw) if tw > 1.0 else poss_reg
                res_m = m_val - base_m
                res_p = poss_reg - base_p
                if tw > 3.0:
                    for pid, rw_val in rot_shares[tid].items():
                        if rw_val / max(1.0, rot_w[tid]) < 0.04:
                            continue  # only track rotation guys
                        pm = played_mins.get(pid, 0.0)
                        if pm >= 12.0:
                            on_w[pid] = 0.985 * on_w[pid] + 1.0
                            on_m[pid] = 0.985 * on_m[pid] + res_m
                            on_p[pid] = 0.985 * on_p[pid] + res_p
                        elif pm < 6.0:
                            off_w[pid] = 0.985 * off_w[pid] + 1.0
                            off_m[pid] = 0.985 * off_m[pid] + res_m
                            off_p[pid] = 0.985 * off_p[pid] + res_p

                tm_ewm_w[tid] = d_rot * tm_ewm_w[tid] + 1.0
                tm_ewm_m[tid] = d_rot * tm_ewm_m[tid] + m_val
                tm_ewm_p[tid] = d_rot * tm_ewm_p[tid] + poss_reg

            h2h_key = (min(hid, aid), max(hid, aid))
            last_h2h_margin[h2h_key] = (today_d, margin_raw if hid == h2h_key[0] else -margin_raw)

    iter_walk_custom(all_games, st_365, start="2017-10-01", end=end_date_excl, on_day=_on_day)
    return out


DEEP_PIT_KEYS: tuple[str, ...] = (
    "sos_sp_f",
    "sos_sp_m",
    "sos_sp_f_minus_m",
    "sos_ng_sp_f",
    "sos_sp_od_f",
    "sos_sp_od_m",
    "sos_pace_f",
    "sos_pace_m",
    "sos_tot_f",
    "sos_tot_m",
    "sos_tot_f_minus_m",
    "reg_lg_tot",
    "reg_lg_pace",
    "reg_lg_ortg",
    "reg_lg_ortg_trend",
    "reg_lg_pace_trend",
    "sos_efg_diff",
    "sos_efg_sum",
    "sos_tov_diff",
    "sos_tov_sum",
    "sos_orb_diff",
    "sos_orb_sum",
    "sos_ftr_diff",
    "sos_ftr_sum",
    "sos_3pr_diff",
    "sos_3pr_sum",
    "sos_2pp_diff",
    "sos_2pp_sum",
    "sos_3pr_collision_sum",
    "sos_ftr_collision_sum",
    "lk_3p_off_diff",
    "lk_3p_off_sum",
    "lk_3p_def_luck_diff",
    "lk_3p_def_luck_sum",
    "lk_ft_diff",
    "lk_ft_sum",
    "lk_2p_def_luck_diff",
    "lk_2p_def_luck_sum",
    "pyth_luck_diff",
    "close_luck_diff",
    "pts_sd_sum",
    "tot_sd_mean",
    "mar_sd_mean",
    "starter_min_sum",
    "starter_min_diff",
    "rot_churn_diff",
    "rot_churn_sum",
    "lost_usg_diff",
    "lost_usg_sum",
    "lost_usg_x_dtov_diff",
    "rem_top1_share_diff",
    "rem_top1_share_sum",
    "onoff_net_diff",
    "onoff_pace_sum",
    "is_3in4_h",
    "is_3in4_a",
    "is_3in4_diff",
    "is_4in6_sum",
    "is_4in6_diff",
    "first_home_trip_h",
    "wp_diff",
    "tank_diff",
    "revenge_spot",
)
