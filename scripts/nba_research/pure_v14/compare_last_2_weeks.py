"""Complete Last-2-Week (`2026-11-30 .. 2026-12-13`) Day-by-Day & Game-by-Game Comparison.

Combines:
  - `2026-11-30 .. 2026-12-11` from `unified_deep_cache.pkl`
  - `2026-12-12` (8 settled games built strictly PIT < 2026-12-12 in memory)
  - `2026-12-13` (today's 6 games from pre-tip runtime state caches + live/final ESPN scores)

Evaluates identically across ALL models:
  - Spread (5): `v12_anchor`, `v13_champ`, `v14_0L_old`, `v14_0L_deep`, `v14_ens_deep`
  - Totals (4): `v14_anchor`, `v15_old`, `v15_blind_old`, `v15_deep`

Percentages and probability cents (`¢`) ONLY — never American odds.
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from ml_v12.features import build_post_val_injury_index
from pure_v14.compare_day_by_day import _game_outcome
from pure_v14.lineup_features import LINEUP_ARCHETYPE_KEYS, extract_lineup_archetype_features
from pure_v14.run_pure_v14_v15_study import (
    PURE_CORE_6,
    TOTAL_LINEUP_SUMS,
    TOTAL_ORTHO_BASE,
    VAL_START,
    _cdf_vec,
    _mat_dict,
)
from pure_v14.score_today_dec13 import (
    _fetch_dec13_espn_live,
    _norm_team,
    _parse_utc,
    _pretip_dec13_markets,
)
from pure_v14.test_market_beaters import SPREAD_BLINDSPOT_FEATS, TOTAL_BLINDSPOT_FEATS, _load_hist_closes
from pure_v14.train_and_eval_v14_v15_deep import _mat
from total_v13.models import structural_total_from_components
from total_v14.models import extract_player_matchup_extras

from model_prediction.features.nba_player_ratings import (
    HOLDOUT_START,
    BoxPrior,
    GameBox,
    InjuryReportIndex,
    MinutesModel,
    RatingParams,
    by_date,
    decision_time,
    load_box_games,
)
from model_prediction.models.nba_spread_v13 import (
    NBA_FRANCHISES,
    _ArenaTravelTracker,
    _EloHorizonTracker,
    _extract_skill_injury_deltas,
    _MarginTrendTracker,
    _SpreadMatchupTracker,
    _SpreadV13DayState,
    _SpreadV13PlayerState,
    _team_proj_or_fallback,
    load_spread_v13_artifacts,
    score_spread_v13_home,
)
from model_prediction.models.nba_total_v14 import (
    _AdaptiveV14PlayerState,
    _linear_total,
    _MatchupBoxTracker,
    _project_team_c9,
    _V14DayState,
)
from model_prediction.nba_v10_forward import _capture_boxes, _game_box, _schedule_after_holdout

DATA = REPO / "data" / "research" / "nba_v10"
RUNTIME_ROOT = Path("E:/model-prediction-runtime")
CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_deep_cache.pkl"
DEC13_PIT_CACHE = REPO / "outputs" / "nba" / "pure_v14" / "dec13_pit_cache.pkl"
DEC12_ROWS_CACHE = REPO / "outputs" / "nba" / "pure_v14" / "dec12_13_rows_cache.pkl"
SP_PKL = REPO / "outputs" / "nba" / "pure_v14" / "nba_spread_v14_deep_bundle.pkl"
TOT_PKL = REPO / "outputs" / "nba" / "pure_v14" / "nba_total_v15_deep_bundle.pkl"
SP_SC13 = RUNTIME_ROOT / "research" / "nba_spread_v13" / "state_cache" / "2026-12-13.pkl"
TOT_SC13 = RUNTIME_ROOT / "research" / "nba_total_v14" / "state_cache" / "2026-12-13.pkl"
TOTAL_V14_ART = REPO / "config" / "models" / "research" / "nba-total-v14-engine.json"
OUT_MD = REPO / "outputs" / "nba" / "pure_v14" / "LAST_2_WEEKS_ALL_MODELS.md"
NORM = NormalDist()
TWO_WEEKS_START = "2026-11-30"


def _build_inmem_states_before(
    day: str, all_hist_games: list[GameBox], sp_art: Any, tot_art: Any
) -> tuple[Any, Any]:
    """Build exact `_SpreadV13DayState` and `_V14DayState` strictly `< day` in memory."""
    games = [
        g
        for g in all_hist_games
        if g.date < day
        and g.season_type != "preseason"
        and g.home_name in NBA_FRANCHISES
        and g.away_name in NBA_FRANCHISES
    ]
    games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    mm_sp = MinutesModel.from_dict(sp_art["minutes_model"])
    bp_sp = sp_art["box_prior"]
    fr_sp = [float(x) for x in bp_sp["365"]["fringe_rates"]]
    st365 = _SpreadV13PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        BoxPrior.from_dict(bp_sp["365"]),
        mm_sp,
        fringe_rates=fr_sp,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    stc10 = _SpreadV13PlayerState(
        RatingParams(1095.0, (30.0,), (30.0,), prior_minutes=400.0),
        BoxPrior.from_dict(bp_sp["c10"]),
        mm_sp,
        fringe_rates=fr_sp,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    st90 = _SpreadV13PlayerState(
        RatingParams(90.0, (30.0,), (45.0,), prior_minutes=250.0),
        BoxPrior.from_dict(bp_sp["90"]),
        mm_sp,
        fringe_rates=fr_sp,
        pace_decay=0.78,
        isolate_pace_by_season=True,
    )
    elo_slow = _EloHorizonTracker(k=10.0, home_advantage=90.0, offseason_regression=0.65)
    elo_mid = _EloHorizonTracker(k=16.0, home_advantage=75.0, offseason_regression=0.50)
    elo_fast = _EloHorizonTracker(k=24.0, home_advantage=70.0, offseason_regression=0.35)
    trend = _MarginTrendTracker()
    travel = _ArenaTravelTracker(split_halflife=18.0)
    matchup_sp = _SpreadMatchupTracker()

    mm_t = MinutesModel.from_dict(tot_art["minutes_model"])
    bp_t = tot_art["box_prior"]
    fr_t = [float(x) for x in bp_t["365"]["fringe_rates"]]
    st_v10 = _AdaptiveV14PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        BoxPrior.from_dict(bp_t["365"]),
        mm_t,
        fringe_rates=fr_t,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    st_180 = _AdaptiveV14PlayerState(
        RatingParams(180.0, (30.0,), (45.0,), prior_minutes=250.0),
        BoxPrior.from_dict(bp_t["180"]),
        mm_t,
        fringe_rates=fr_t,
        pace_decay=0.82,
        isolate_pace_by_season=True,
    )
    st_90t = _AdaptiveV14PlayerState(
        RatingParams(90.0, (30.0,), (45.0,), prior_minutes=250.0),
        BoxPrior.from_dict(bp_t["90"]),
        mm_t,
        fringe_rates=fr_t,
        pace_decay=0.78,
        isolate_pace_by_season=True,
    )
    matchup_tot = _MatchupBoxTracker()

    team_ids: dict[str, str] = {}
    last_game: dict[str, tuple[str, bool]] = {}
    for gd, dgames in by_date(games):
        for et in (elo_slow, elo_mid, elo_fast):
            et.begin_day(gd)
        for st in (st365, stc10, st90, st_v10, st_180, st_90t):
            st.begin_day(gd, solve=False)
        for g in dgames:
            team_ids[g.home_name] = g.home_id
            team_ids[g.away_name] = g.away_id
            last_game[g.home_id] = (gd, g.players is not None)
            last_game[g.away_id] = (gd, g.players is not None)
            for et in (elo_slow, elo_mid, elo_fast):
                et.update_game(g)
            trend.update_game(g)
            travel.update_game(g)
            matchup_sp.advance_game(g)
            matchup_tot.advance_game(g)
        for st in (st365, stc10, st90, st_v10, st_180, st_90t):
            st.add_games(dgames)

    for et in (elo_slow, elo_mid, elo_fast):
        et.begin_day(day)
    for st in (st365, stc10, st90, st_v10, st_180, st_90t):
        st.begin_day(day, solve=True)

    ds_sp = _SpreadV13DayState(
        day=day,
        artifact_hash=str(sp_art["artifact_hash"]),
        fingerprint="",
        elo_slow=elo_slow,
        elo_mid=elo_mid,
        elo_fast=elo_fast,
        trend=trend,
        travel=travel,
        matchup=matchup_sp,
        st365=st365,
        stc10=stc10,
        st90=st90,
        team_ids=team_ids,
    )
    ds_tot = _V14DayState(
        day=day,
        artifact_hash=str(tot_art["artifact_hash"]),
        fingerprint="",
        matchup=matchup_tot,
        st_v10=st_v10,
        st_180=st_180,
        st_90=st_90t,
        team_ids=team_ids,
        last_game=last_game,
    )
    return ds_sp, ds_tot


def _pretip_dec12_markets(gboxes: list[GameBox]) -> dict[str, dict[str, Any]]:
    snaps = [
        json.loads(ln)
        for ln in (RUNTIME_ROOT / "odds" / "nba" / "2026-12-12" / "polymarket_snapshots.jsonl").open(
            encoding="utf-8"
        )
        if ln.strip()
    ]
    espn_recs = [
        json.loads(ln)
        for ln in (RUNTIME_ROOT / "odds" / "nba" / "2026-12-12" / "espn_odds.jsonl").open(encoding="utf-8")
        if ln.strip()
    ]
    out: dict[str, dict[str, Any]] = {}
    for g in gboxes:
        eid = str(g.event_id)
        tip = _parse_utc(g.start_utc)
        cutoff = tip - timedelta(minutes=8)
        home_n, away_n = _norm_team(g.home_name), _norm_team(g.away_name)
        e_pre = [
            e
            for e in espn_recs
            if str(e.get("event_id")) == eid
            and e.get("observed_at_utc")
            and _parse_utc(e["observed_at_utc"]) <= cutoff
        ]
        e_lat = max(e_pre, key=lambda x: _parse_utc(x["observed_at_utc"])) if e_pre else None
        sp_cons = ((e_lat or {}).get("consensus") or {}).get("spread") or {}
        tot_cons = ((e_lat or {}).get("consensus") or {}).get("total") or {}
        espn_hl = float(sp_cons["home_line"]) if sp_cons.get("home_line") is not None else None
        espn_hp = float(sp_cons["home"]) if sp_cons.get("home") is not None else 0.5
        espn_tl = float(tot_cons["line"]) if tot_cons.get("line") is not None else None
        espn_op = float(tot_cons["over"]) if tot_cons.get("over") is not None else 0.5

        cand_sp: dict[str, dict[str, Any]] = {}
        cand_tot: dict[str, dict[str, Any]] = {}
        for s in snaps:
            obs_s = s.get("observed_at_utc")
            if not obs_s:
                continue
            obs = _parse_utc(obs_s)
            if obs > cutoff or tip - obs > timedelta(hours=6):
                continue
            title = _norm_team(str(s.get("event_title") or ""))
            if home_n.split()[-1] not in title or away_n.split()[-1] not in title:
                continue
            mslug = str(s.get("market_slug") or "")
            if any(tok in mslug.lower() for tok in ("-1h-", "-2h-", "-1q-", "-2q-", "-3q-", "-4q-", "-tt-")):
                continue
            la, sa = (s.get("long") or {}).get("ask"), (s.get("short") or {}).get("ask")
            if (
                la is None
                or sa is None
                or s.get("line") is None
                or not (0.02 < float(la) < 0.98 and 0.02 < float(sa) < 0.98)
            ):
                continue
            if s.get("market_type") == "spread" and (
                mslug not in cand_sp or obs > _parse_utc(cand_sp[mslug]["observed_at_utc"])
            ):
                cand_sp[mslug] = s
            elif s.get("market_type") == "total" and (
                mslug not in cand_tot or obs > _parse_utc(cand_tot[mslug]["observed_at_utc"])
            ):
                cand_tot[mslug] = s

        def _hl(q: dict[str, Any], hn: str = home_n) -> float:
            tm = _norm_team(str(q.get("team") or ""))
            ln = float(q["line"])
            return ln if tm.split()[-1] == hn.split()[-1] else -ln

        sp_pick = None
        if cand_sp:
            sp_list = list(cand_sp.values())
            q = (
                min(sp_list, key=lambda x: (abs(_hl(x) - espn_hl), abs(float(x["long"]["ask"]) - 0.5)))
                if espn_hl is not None
                else min(sp_list, key=lambda x: abs(float(x["long"]["ask"]) - 0.5))
            )
            hl = _hl(q)
            lih = _norm_team(str(q.get("team") or "")).split()[-1] == home_n.split()[-1]
            al, a_s = float(q["long"]["ask"]), float(q["short"]["ask"])
            sp_pick = {
                "threshold_home_margin": -hl,
                "home_line": hl,
                "ask_home": al if lih else a_s,
                "ask_away": a_s if lih else al,
                "anchor_margin": (-espn_hl + 13.792 * NORM.inv_cdf(min(0.95, max(0.05, espn_hp))))
                if espn_hl is not None
                else -hl,
            }
        tot_pick = None
        if cand_tot:
            t_list = list(cand_tot.values())
            q = (
                min(
                    t_list,
                    key=lambda x: (abs(float(x["line"]) - espn_tl), abs(float(x["long"]["ask"]) - 0.5)),
                )
                if espn_tl is not None
                else min(t_list, key=lambda x: abs(float(x["long"]["ask"]) - 0.5))
            )
            tot_pick = {
                "line": float(q["line"]),
                "ask_over": float(q["long"]["ask"]),
                "ask_under": float(q["short"]["ask"]),
                "anchor_total": (espn_tl + 18.27 * NORM.inv_cdf(min(0.95, max(0.05, espn_op))))
                if espn_tl is not None
                else float(q["line"]),
            }
        out[eid] = {"spread_mkt": sp_pick, "pm_tot_mkt": tot_pick}
    return out


def _extract_day_rows(
    gboxes: list[GameBox],
    ds_sp: Any,
    ds_tot: Any,
    inj_post: InjuryReportIndex,
    tot_art: dict[str, Any],
    deep_map: dict[str, dict[str, float]],
    comp_all: dict[str, dict[str, Any]],
    mkts: dict[str, dict[str, Any]],
    scores_override: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    c9_dict = {
        "rot_weight": 1.0,
        "starter_weight": 0.7,
        "deep_weight": 0.7,
        "max_upscale": 1.65,
        "max_player_min": 39.0,
        "replacement_scale": 1.0,
    }
    c9_tot = tot_art.get("c9_params") or {}
    lf = tot_art["linear_fits"]
    out: list[dict[str, Any]] = []
    for gb in gboxes:
        eid, day, sy = gb.event_id, gb.date, gb.season_year
        hid = ds_sp.team_ids.get(gb.home_name) or gb.home_id
        aid = ds_sp.team_ids.get(gb.away_name) or gb.away_id
        p_s, l_s = ds_sp.elo_slow.pregame(gb.home_name, gb.away_name)
        _, l_m = ds_sp.elo_mid.pregame(gb.home_name, gb.away_name)
        _, l_f = ds_sp.elo_fast.pregame(gb.home_name, gb.away_name)
        mf = ds_sp.matchup.extract_spread_features(gb)
        mf.update(ds_sp.trend.pregame(gb.home_name, gb.away_name, sy))
        mf.update(ds_sp.travel.pregame(gb.home_name, gb.away_name, mf["rest_h"], mf["rest_a"]))
        mf["warm_elo_slow_p"] = p_s
        mf["warm_elo_slow_logit"] = l_s
        mf["warm_elo_mid_logit"] = l_m
        mf["warm_elo_fast_logit"] = l_f
        mf["warm_elo_fast_minus_slow"] = l_f - l_s
        mf["pythag_minus_elo_diff"] = mf["adj_margin_s"] - (l_m * 6.0)

        cov = inj_post.covers(day)
        when = decision_time(gb)
        rep_h = inj_post.team_report(day, gb.away_name, gb.home_name, gb.home_name, when) if cov else None
        rep_a = inj_post.team_report(day, gb.away_name, gb.home_name, gb.away_name, when) if cov else None
        ex_h, ex_a = ds_sp.st365.project_team(hid, sy), ds_sp.st365.project_team(aid, sy)
        p365_h, h_ok = _team_proj_or_fallback(ds_sp.st365, hid, sy, rep_h)
        p365_a, a_ok = _team_proj_or_fallback(ds_sp.st365, aid, sy, rep_a)
        pc9_h, _ = _team_proj_or_fallback(ds_sp.st365, hid, sy, rep_h, c9=c9_dict)
        pc9_a, _ = _team_proj_or_fallback(ds_sp.st365, aid, sy, rep_a, c9=c9_dict)
        pc10_h, _ = _team_proj_or_fallback(ds_sp.stc10, hid, sy, rep_h, c9=c9_dict)
        pc10_a, _ = _team_proj_or_fallback(ds_sp.stc10, aid, sy, rep_a, c9=c9_dict)
        p90_h, _ = _team_proj_or_fallback(ds_sp.st90, hid, sy, rep_h, c9=c9_dict)
        p90_a, _ = _team_proj_or_fallback(ds_sp.st90, aid, sy, rep_a, c9=c9_dict)
        pl_ok = p365_h.reason is None and p365_a.reason is None
        elo_fb = l_m * 6.5
        m_ex = (
            float(ex_h.strength - ex_a.strength) if (ex_h.reason is None and ex_a.reason is None) else elo_fb
        )
        m_v10 = float(p365_h.strength - p365_a.strength) if pl_ok else elo_fb
        m_c9 = (
            float(pc9_h.strength - pc9_a.strength)
            if (pc9_h.reason is None and pc9_a.reason is None)
            else m_v10
        )
        m_c10 = (
            float(pc10_h.strength - pc10_a.strength)
            if (pc10_h.reason is None and pc10_a.reason is None)
            else m_c9
        )
        m_90 = (
            float(p90_h.strength - p90_a.strength)
            if (p90_h.reason is None and p90_a.reason is None)
            else m_c9
        )

        def _qcnt(rep: Any) -> float:
            return (
                float(sum(1 for _, sv in rep.players if str(sv).lower() in ("questionable", "doubtful")))
                if (rep and rep.players)
                else 0.0
            )

        u_sum = (_qcnt(rep_h) if h_ok else 0.0) + (_qcnt(rep_a) if a_ok else 0.0)
        repl_sum = float(pc9_h.replacement_minutes + pc9_a.replacement_minutes) if pl_ok else 0.0
        repl_diff = float(pc9_h.replacement_minutes - pc9_a.replacement_minutes) if pl_ok else 0.0
        skills = _extract_skill_injury_deltas(ds_sp.st365, ex_h, ex_a, pc9_h, pc9_a)
        cont_h = ds_sp.st365.roster_continuity(hid, sy, pc9_h.minutes if pc9_h.reason is None else None)
        cont_a = ds_sp.st365.roster_continuity(aid, sy, pc9_a.minutes if pc9_a.reason is None else None)
        sea_w = min(1.0, mf["sea_games_min"] / 12.0)
        pure = {
            **mf,
            **skills,
            **extract_lineup_archetype_features(ds_sp.st365, ex_h, ex_a, pc9_h, pc9_a),
            "m_exavail": m_ex,
            "m_v10": m_v10,
            "m_c9": m_c9,
            "m_c10": m_c10,
            "m_90": m_90,
            "m_c9_pace": m_c9 * (mf["pace_mean_f"] / 99.0),
            "inj_delta_m": m_c9 - m_ex,
            "c9_shift_m": m_c9 - m_v10,
            "m_90_minus_c10": m_90 - m_c10,
            "u_sum": u_sum,
            "repl_sum": repl_sum,
            "repl_diff": repl_diff,
            "cont_min": min(cont_h, cont_a),
            "sea_w": sea_w,
            "adj_margin_f_gated": mf["adj_margin_f"] * sea_w,
            "adj_margin_sea_gated": mf["adj_margin_sea"] * sea_w,
            "tm_hl5_gated": mf["tm_hl5_diff"] * sea_w,
            "venue_split_gated": mf["venue_split_margin"] * max(0.25, sea_w),
            "elo_early_boost": l_m * (1.0 - sea_w),
            "is_playoff": 0.0,
        }

        tid_h, tid_a = ds_tot.team_ids[gb.home_name], ds_tot.team_ids[gb.away_name]
        c = comp_all[eid]
        m_tot = ds_tot.matchup.extract_game_features(gb)
        feat_by_st: dict[str, dict[str, Any]] = {}

        def _tp(s: Any, tid: str, r: Any, c9d: dict[str, Any] | None = None, s_yr: int = sy) -> Any:
            p = (
                (_project_team_c9(s, tid, s_yr, r, c9d) if c9d is not None else s.project_team(tid, s_yr, r))
                if r is not None
                else None
            )
            if p is not None and p.reason is None:
                return p
            return _project_team_c9(s, tid, s_yr, None, c9d) if c9d is not None else s.project_team(tid, s_yr)

        for nm_s, st in (("v10", ds_tot.st_v10), ("iso180", ds_tot.st_180), ("iso90", ds_tot.st_90)):
            hb2b, h34 = st.rest_flags(tid_h, day)
            ab2b, a34 = st.rest_flags(tid_a, day)
            rw: dict[str, Any] = {
                "eff_base": st.eff_base,
                "total_const": st.prior.total_const if st.prior else 0.0,
                "poss_hat": (st.pace_base + st.pace_dev(tid_h) + st.pace_dev(tid_a))
                if nm_s == "v10"
                else (st.pace_base + st.pace_dev_for(tid_h, sy) + st.pace_dev_for(tid_a, sy)),
                "home_b2b": hb2b,
                "away_b2b": ab2b,
                "home_3in4": h34,
                "away_3in4": a34,
                "playoff": False,
                "variants": {},
            }
            for vn, ph, pa in (
                ("v10_exavail", st.project_team(tid_h, sy), st.project_team(tid_a, sy)),
                ("v10_avail", _tp(st, tid_h, rep_h), _tp(st, tid_a, rep_a)),
                ("c9_avail", _tp(st, tid_h, rep_h, c9_tot), _tp(st, tid_a, rep_a, c9_tot)),
            ):
                rw["variants"][vn] = (
                    {"reason": ph.reason or pa.reason}
                    if (ph.reason or pa.reason)
                    else {
                        "reason": None,
                        "S_home": ph.strength,
                        "S_away": pa.strength,
                        "U_home": ph.total_impact,
                        "U_away": pa.total_impact,
                        "repl_home": ph.replacement_minutes,
                        "repl_away": pa.replacement_minutes,
                    }
                )
            feat_by_st[nm_s] = rw
        pv10 = _linear_total(feat_by_st["v10"], "v10_avail", lf["v10"])
        p_ex = _linear_total(feat_by_st["v10"], "v10_exavail", lf["v10"])
        p180 = _linear_total(feat_by_st["iso180"], "v10_avail", lf["iso180"])
        p90 = _linear_total(feat_by_st["iso90"], "v10_avail", lf["iso90"])
        hl_blend = structural_total_from_components(c, w3=0.10, w10=0.45, w25=0.45, ot_scale=0.0)
        pe = extract_player_matchup_extras(ds_tot.st_180, gb, feat_by_st["iso180"])
        tf = {
            **mf,
            **m_tot,
            **pe,
            "p180_rel": float(p180) - float(m_tot["lg_tot_45"]),
            "p90_rel": float(p90) - float(m_tot["lg_tot_45"]),
            "pv10_rel": float(pv10) - float(m_tot["lg_tot_45"]),
            "inj_delta": float(p180) - float(p_ex),
            "p90_minus_p180": float(p90) - float(p180),
            "hl_blend_rel": hl_blend - float(m_tot["lg_tot_45"]),
            "pts_hl3_25_diff": float(c["pts_hl3"]) - float(c["pts_hl25"]),
            "fatigue_total": float(c["fatigue_total"]),
            "poss_iso_rel": float(feat_by_st["iso180"]["poss_hat"]) - float(m_tot["lg_pace_45"]),
            "poss_hl10_rel": float(c["poss_hl10"]) - float(c["league_pace"]),
        }
        for k in LINEUP_ARCHETYPE_KEYS:
            tf[k] = float(pure[k])

        b4 = float(0.20 * float(p90) + 0.35 * float(p180) + 0.30 * float(pv10) + 0.15 * float(hl_blend))
        lv = (scores_override or {}).get(eid)
        hscore = int(lv["home_score"]) if lv else int(gb.home_score)
        ascore = int(lv["away_score"]) if lv else int(gb.away_score)
        fin = True if scores_override is None else (lv or {}).get("status_name") == "STATUS_FINAL"
        status_str = "Final" if fin else str((lv or {}).get("status_detail") or "Live")
        mkt = mkts[eid]
        out.append(
            {
                "event_id": eid,
                "date": day,
                "start_utc": gb.start_utc,
                "home_team": gb.home_name,
                "away_team": gb.away_name,
                "home_score": hscore,
                "away_score": ascore,
                "margin": float(hscore - ascore),
                "actual_total": float(hscore + ascore),
                "is_final": fin,
                "status_str": status_str,
                "pure": pure,
                "tot_pure": {"base_4layer": b4, "feats": tf},
                "deep": deep_map[eid],
                "spread_mkt": mkt["spread_mkt"],
                "pm_tot_mkt": mkt["pm_tot_mkt"],
                "espn_tot_27": {"anchor_total": mkt["pm_tot_mkt"]["anchor_total"]}
                if mkt.get("pm_tot_mkt")
                else None,
            }
        )
    return out


def main() -> None:
    rows_hist = pickle.loads(CACHE_PATH.read_bytes())["rows"]
    _, sp_art = load_spread_v13_artifacts(REPO)
    tot_art = json.loads(TOTAL_V14_ART.read_text(encoding="utf-8"))
    pit_cached = pickle.loads(DEC13_PIT_CACHE.read_bytes())
    deep_map, comp_all = pit_cached["deep_map"], pit_cached["comp_all"]

    if DEC12_ROWS_CACHE.exists():
        dec12_rows = pickle.loads(DEC12_ROWS_CACHE.read_bytes())
    else:
        print("Building strictly PIT 2026-12-12 slate in memory...", flush=True)
        box_hist = load_box_games(DATA / "player" / "box_games.jsonl")
        sched_post = _schedule_after_holdout(REPO / "data", "2026-12-13")
        boxes_post = _capture_boxes(REPO / "data", RUNTIME_ROOT / "research" / "nba_v10_forward", sched_post)
        inj_post = build_post_val_injury_index(
            DATA / "injury_reports" / "rows",
            RUNTIME_ROOT / "injury_reports" / "nba",
            start_date=HOLDOUT_START,
            end_date_exclusive="2026-12-14",
        )
        all_games_pre13 = list(box_hist) + [
            _game_box(row, boxes_post.get(row["event_id"])) for row in sched_post
        ]
        dec12_gboxes = sorted(
            [g for g in all_games_pre13 if g.date == "2026-12-12"], key=lambda g: (g.start_utc, g.event_id)
        )
        ds_sp_12, ds_tot_12 = _build_inmem_states_before("2026-12-12", all_games_pre13, sp_art, tot_art)
        mkts12 = _pretip_dec12_markets(dec12_gboxes)
        dec12_rows = _extract_day_rows(
            dec12_gboxes, ds_sp_12, ds_tot_12, inj_post, tot_art, deep_map, comp_all, mkts12
        )
        DEC12_ROWS_CACHE.write_bytes(pickle.dumps(dec12_rows, protocol=pickle.HIGHEST_PROTOCOL))

    # Build fresh Dec 13 rows using live ESPN scoreboard right now + pre-tip runtime state caches
    sc13 = json.loads(
        (REPO / "data" / "raw" / "nba" / "2026-12-13" / "scores_nba.json").read_text(encoding="utf-8")
    )
    live13 = _fetch_dec13_espn_live()
    ds_sp_13 = pickle.loads(SP_SC13.read_bytes())
    ds_tot_13 = pickle.loads(TOT_SC13.read_bytes())
    inj_post13 = build_post_val_injury_index(
        DATA / "injury_reports" / "rows",
        RUNTIME_ROOT / "injury_reports" / "nba",
        start_date="2026-12-12",
        end_date_exclusive="2026-12-14",
    )
    dec13_gboxes: list[GameBox] = []
    today_raw: list[dict[str, Any]] = []
    for ev in sc13.get("events", []):
        comp = ev["competitions"][0]
        h = next(c for c in comp["competitors"] if c["homeAway"] == "home")
        a = next(c for c in comp["competitors"] if c["homeAway"] == "away")
        hn, an = h["team"]["displayName"], a["team"]["displayName"]
        hid, aid = (
            ds_sp_13.team_ids.get(hn) or str(h["team"]["id"]),
            ds_sp_13.team_ids.get(an) or str(a["team"]["id"]),
        )
        eid = str(ev["id"])
        gb = GameBox(eid, "2026-12-13", str(ev["date"]), 2027, "regular-season", hid, aid, hn, an, 0, 0, None)
        dec13_gboxes.append(gb)
        today_raw.append(
            {
                "event_id": eid,
                "date": "2026-12-13",
                "start_utc": str(ev["date"]),
                "home_name": hn,
                "away_name": an,
            }
        )
    mkts13 = _pretip_dec13_markets(today_raw)
    dec13_rows = _extract_day_rows(
        dec13_gboxes,
        ds_sp_13,
        ds_tot_13,
        inj_post13,
        tot_art,
        deep_map,
        comp_all,
        mkts13,
        scores_override=live13,
    )

    # Assemble all games >= 2026-11-30
    past_2w = [
        {**r, "is_final": True, "status_str": "Final"}
        for r in rows_hist
        if TWO_WEEKS_START <= r["date"] <= "2026-12-11" and r.get("spread_mkt") is not None
    ]
    all_2w = sorted(
        past_2w + dec12_rows + dec13_rows,
        key=lambda r: (r["date"], str(r.get("start_utc") or ""), str(r["event_id"])),
    )

    # Score ALL Spread & Totals Models cleanly from strictly Train-fit bundles!
    hist_cl = _load_hist_closes()
    tr_s = [r for r in rows_hist if r["date"] < VAL_START]
    tscv = TimeSeriesSplit(n_splits=5)

    # Spread scoring
    spb = pickle.loads(SP_PKL.read_bytes())
    X6, XF, XBD = (
        _mat(all_2w, spb["core6_cols"]),
        _mat(all_2w, spb["full_cols"]),
        _mat(all_2w, spb["blind_cols"]),
    )
    b_s = spb["r6"].predict(spb["sc6"].transform(X6))
    pb_s = (
        0.40 * b_s
        + 0.30 * spb["rF"].predict(spb["scF"].transform(XF))
        + 0.30 * 0.5 * ((b_s + spb["hg"].predict(XF)) + (b_s + spb["xg"].predict(XF)))
    )
    pmix_s = 0.5 * b_s + 0.5 * pb_s
    sbd_s = 0.70 * spb["sb_r"].predict(spb["sc_sb"].transform(XBD)) + 0.30 * spb["sb_x"].predict(XBD)
    sig_in = np.column_stack(
        [np.abs(pmix_s), np.maximum(0.0, np.abs(pmix_s) - 8.0), _mat(all_2w, spb["sig_cols"])]
    )
    sig_sp_deep = np.clip(
        spb["sig_mult"]
        * spb["k_sig"]
        * np.exp(np.clip(spb["mod_sig"].predict(spb["sc_sig"].transform(sig_in)), 1.2, 3.2)),
        11.5,
        18.5,
    )

    ys_tr = np.array([float(r["margin"]) for r in tr_s], float)
    X6_tr = _mat_dict(tr_s, "pure", PURE_CORE_6)
    XB_tr, XB_2w = (_mat_dict(rs, "pure", SPREAD_BLINDSPOT_FEATS) for rs in (tr_s, all_2w))
    tr_spi = [
        i
        for i, r in enumerate(tr_s)
        if r["date"] >= "2021-10-19"
        and str(r["event_id"]) in hist_cl
        and "close_thresh_home" in hist_cl[str(r["event_id"])]
    ]
    sc_sbo = StandardScaler().fit(XB_tr[tr_spi])
    sb_old = (
        RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0), cv=tscv)
        .fit(
            sc_sbo.transform(XB_tr[tr_spi]),
            np.array(
                [ys_tr[i] - hist_cl[str(tr_s[i]["event_id"])]["close_thresh_home"] for i in tr_spi], float
            ),
        )
        .predict(sc_sbo.transform(XB_2w))
    )
    oof_r6 = np.zeros(len(tr_s))
    oof_m = np.zeros(len(tr_s), dtype=bool)
    for ti, vi in tscv.split(X6_tr):
        oof_m[vi] = True
        s6 = StandardScaler().fit(X6_tr[ti])
        oof_r6[vi] = (
            RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0))
            .fit(s6.transform(X6_tr[ti]), ys_tr[ti])
            .predict(s6.transform(X6_tr[vi]))
        )
    tr_oof = [r for i, r in enumerate(tr_s) if oof_m[i]]

    def _sfo(rs: list[dict[str, Any]], m: np.ndarray) -> np.ndarray:
        return np.array(
            [
                [
                    abs(float(m[i])),
                    max(0.0, abs(float(m[i])) - 8.0),
                    float(r["pure"]["pace_mean_f"]),
                    float(r["pure"]["u_sum"]),
                    float(r["pure"]["b2b_h"]) + float(r["pure"]["b2b_a"]),
                    float(r["pure"]["repl_sum"]),
                ]
                for i, r in enumerate(rs)
            ],
            float,
        )

    sc_so = StandardScaler().fit(_sfo(tr_oof, oof_r6[oof_m]))
    mod_so = RidgeCV(alphas=(50.0, 200.0, 800.0, 2000.0)).fit(
        sc_so.transform(_sfo(tr_oof, oof_r6[oof_m])),
        np.log(np.maximum(1.0, np.abs(ys_tr[oof_m] - oof_r6[oof_m]))),
    )
    k_so = float(np.std(ys_tr[oof_m] - oof_r6[oof_m], ddof=1)) / float(
        np.mean(np.exp(mod_so.predict(sc_so.transform(_sfo(tr_oof, oof_r6[oof_m])))))
    )
    sig_sp_old = np.clip(
        1.08
        * k_so
        * np.exp(np.clip(mod_so.predict(sc_so.transform(_sfo(all_2w, pmix_s + sb_old))), -3.0, 3.0)),
        11.5,
        18.0,
    )

    _, eng_v13 = load_spread_v13_artifacts(REPO)
    L_sp = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in all_2w], float)
    anch_sp = np.array([float(r["spread_mkt"]["anchor_margin"]) for r in all_2w], float)
    sp_mods = {
        "v12_anchor": _cdf_vec((anch_sp - L_sp) / 13.792),
        "v13_champ": np.array(
            [
                score_spread_v13_home(
                    eng_v13, r["pure"], float(L_sp[i]), is_playoff=bool(r.get("is_playoff"))
                )["p_home"]
                for i, r in enumerate(all_2w)
            ],
            float,
        ),
        "v14_0L_old": _cdf_vec(((pmix_s + sb_old) - L_sp) / sig_sp_old),
        "v14_0L_deep": _cdf_vec(((pmix_s + spb["blind_alpha"] * sbd_s) - L_sp) / sig_sp_deep),
    }
    sp_mods["v14_ens_deep"] = 0.5 * sp_mods["v13_champ"] + 0.5 * sp_mods["v14_0L_deep"]

    # Totals scoring (keep rows with pm_tot_mkt + tot_pure)
    tot_idx = [
        i for i, r in enumerate(all_2w) if r.get("tot_pure") is not None and r.get("pm_tot_mkt") is not None
    ]
    tot_2w = [all_2w[i] for i in tot_idx]
    tb = pickle.loads(TOT_PKL.read_bytes())
    ab_t = np.array(
        [0.55 * float(r["tot_pure"]["base_4layer"]) + 0.45 * float(r["deep"]["sos_tot_f"]) for r in tot_2w],
        float,
    )
    XT, XTB, XS = (
        _mat(tot_2w, tb["tot_cols"], is_total=True),
        _mat(tot_2w, tb["blind_cols"], is_total=True),
        _mat(tot_2w, tb["sig_cols"], is_total=True),
    )
    mu_t_deep = (
        ab_t
        + 0.30 * tb["hg_tl1"].predict(XT)
        + 0.30 * tb["hg_tn"].predict(XT)
        + 0.25 * tb["xg_tn"].predict(XT)
        + 0.15 * tb["r_tn"].predict(tb["sc_tn"].transform(XT))
    )
    blind_t_deep = 0.65 * tb["tb_r"].predict(tb["sc_tb"].transform(XTB)) + 0.35 * tb["tb_x"].predict(XTB)
    sig_t_deep = np.clip(
        tb["sig_mult"]
        * tb["k_sig"]
        * np.exp(np.clip(tb["mod_sig"].predict(tb["sc_sig"].transform(XS)), 1.5, 3.3)),
        18.0,
        26.5,
    )

    tr_t = [r for r in rows_hist if r.get("tot_pure") is not None and r["date"] < VAL_START]
    yt_tr = np.array([float(r["actual_total"]) for r in tr_t], float)
    bt_tr = np.array([float(r["tot_pure"]["base_4layer"]) for r in tr_t], float)
    FEATS_LU = TOTAL_ORTHO_BASE + TOTAL_LINEUP_SUMS
    XOL_tr, XOL_t = (_mat_dict(rs, "tot_pure", FEATS_LU) for rs in (tr_t, tot_2w))
    XBO_tr, XBO_t = (_mat_dict(rs, "tot_pure", TOTAL_BLINDSPOT_FEATS) for rs in (tr_t, tot_2w))
    sc_ol = StandardScaler().fit(XOL_tr)
    r_ol = RidgeCV(alphas=(200.0, 800.0, 2500.0, 8000.0), cv=tscv).fit(sc_ol.transform(XOL_tr), yt_tr - bt_tr)
    hg_ol = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.03,
        max_iter=110,
        min_samples_leaf=75,
        l2_regularization=40.0,
        random_state=42,
    ).fit(XOL_tr, yt_tr - bt_tr)
    xg_ol = XGBRegressor(
        n_estimators=140,
        max_depth=3,
        learning_rate=0.03,
        min_child_weight=55,
        subsample=0.80,
        colsample_bytree=0.75,
        reg_lambda=40.0,
        reg_alpha=5.0,
        random_state=42,
        n_jobs=2,
    ).fit(XOL_tr, yt_tr - bt_tr)
    bt_t = np.array([float(r["tot_pure"]["base_4layer"]) for r in tot_2w], float)
    mu_t_old = (
        bt_t
        + 0.45 * hg_ol.predict(XOL_t)
        + 0.45 * xg_ol.predict(XOL_t)
        + 0.10 * r_ol.predict(sc_ol.transform(XOL_t))
    )
    tr_tcl = [
        i
        for i, r in enumerate(tr_t)
        if str(r["event_id"]) in hist_cl and "close_total" in hist_cl[str(r["event_id"])]
    ]
    sc_tbo = StandardScaler().fit(XBO_tr[tr_tcl])
    tb_ro = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0), cv=tscv).fit(
        sc_tbo.transform(XBO_tr[tr_tcl]),
        np.array([yt_tr[i] - hist_cl[str(tr_t[i]["event_id"])]["close_total"] for i in tr_tcl], float),
    )
    tb_xo = XGBRegressor(
        n_estimators=80,
        max_depth=2,
        learning_rate=0.02,
        min_child_weight=120,
        subsample=0.75,
        colsample_bytree=0.7,
        reg_lambda=100.0,
        reg_alpha=20.0,
        random_state=42,
        n_jobs=2,
    ).fit(
        XBO_tr[tr_tcl],
        np.array([yt_tr[i] - hist_cl[str(tr_t[i]["event_id"])]["close_total"] for i in tr_tcl], float),
    )
    blind_t_old = 0.6 * tb_ro.predict(sc_tbo.transform(XBO_t)) + 0.4 * tb_xo.predict(XBO_t)

    L_tot = np.array([float(r["pm_tot_mkt"]["line"]) for r in tot_2w], float)
    anch_tot = np.array(
        [float((r.get("espn_tot_27") or {}).get("anchor_total") or L_tot[i]) for i, r in enumerate(tot_2w)],
        float,
    )
    tot_mods = {
        "v14_anchor": _cdf_vec((anch_tot - L_tot) / 18.27),
        "v15_old": _cdf_vec((mu_t_old - L_tot) / 19.5),
        "v15_blind_old": _cdf_vec(((mu_t_old + blind_t_old) - L_tot) / 19.5),
        "v15_deep": _cdf_vec(((mu_t_deep + tb["blind_alpha"] * blind_t_deep) - L_tot) / sig_t_deep),
    }

    # Aggregate 2-Week Summary + Day-by-Day + Game-by-Game!
    sp_keys = ("v12_anchor", "v13_champ", "v14_0L_old", "v14_0L_deep", "v14_ens_deep")
    tot_keys = ("v14_anchor", "v15_old", "v15_blind_old", "v15_deep")

    def _agg(
        rs: list[dict[str, Any]], mods: dict[str, np.ndarray], keys: tuple[str, ...], is_sp: bool
    ) -> tuple[dict[str, dict[str, Any]], list[str]]:
        by_day: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rs):
            by_day[r["date"]].append(i)
        day_out: dict[str, dict[str, Any]] = {}
        game_lines: list[str] = []
        for d in sorted(by_day):
            idxs = by_day[d]
            rec: dict[str, Any] = {"settled": 0, "total_g": len(idxs), "models": {}}
            for k in keys:
                mw = ml = gw = gl = g2w = g2l = 0
                mn = gn = g2n = 0.0
                for idx in idxs:
                    r = rs[idx]
                    if not r.get("is_final", True):
                        continue
                    if is_sp:
                        yl = (
                            1.0
                            if float(r["margin"]) > float(r["spread_mkt"]["threshold_home_margin"])
                            else 0.0
                        )
                        g = _game_outcome(
                            float(mods[k][idx]),
                            float(r["spread_mkt"]["ask_home"]),
                            float(r["spread_mkt"]["ask_away"]),
                            yl,
                            ("H", "A"),
                        )
                    else:
                        ln = float(r["pm_tot_mkt"]["line"])
                        act = float(r["actual_total"])
                        yl = (
                            1.0
                            if abs(act - ln) > 1e-9 and act > ln
                            else (0.0 if abs(act - ln) > 1e-9 else None)
                        )
                        g = _game_outcome(
                            float(mods[k][idx]),
                            float(r["pm_tot_mkt"]["ask_over"]),
                            float(r["pm_tot_mkt"]["ask_under"]),
                            yl,
                            ("O", "U"),
                        )
                    if g["win"] is None:
                        continue
                    mw += int(g["win"])
                    ml += int(not g["win"])
                    mn += g["pnl"]
                    if g["edge"] >= 0.0:
                        gw += int(g["win"])
                        gl += int(not g["win"])
                        gn += g["pnl"]
                    if g["edge"] >= 0.02:
                        g2w += int(g["win"])
                        g2l += int(not g["win"])
                        g2n += g["pnl"]
                rec["models"][k] = {"maj": (mw, ml, mn), "g0": (gw, gl, gn), "g2": (g2w, g2l, g2n)}
            rec["settled"] = sum(1 for idx in idxs if rs[idx].get("is_final", True))
            day_out[d] = rec

            for idx in idxs:
                r = rs[idx]
                fin = r.get("is_final", True)
                if is_sp:
                    sm = r["spread_mkt"]
                    L = float(sm["threshold_home_margin"])
                    act = float(r["margin"])
                    yl = (1.0 if act > L else 0.0) if fin else None
                    cov = ("HOME" if yl > 0.5 else "AWAY") if fin else "LIVE"
                    sc_txt = (
                        f"{r['away_score']}-{r['home_score']} ({act:+.0f})"
                        if fin
                        else f"{r.get('status_str', 'Live')} {r['away_score']}-{r['home_score']}"
                    )
                    cs = []
                    for k in keys:
                        g = _game_outcome(
                            float(mods[k][idx]), float(sm["ask_home"]), float(sm["ask_away"]), yl, ("H", "A")
                        )
                        tg = "LIVE" if g["win"] is None else (f"W{g['pnl']:+.2f}U" if g["win"] else "L-1.00U")
                        cs.append(
                            f"{g['side']} {g['p'] * 100:.1f}%/{g['ask'] * 100:.0f}¢ ({g['edge'] * 100:+.1f}%) {tg}"
                        )
                    game_lines.append(
                        f"| {d} | {r['away_team']} @ {r['home_team']} | {sc_txt} | {-L:+.1f} | {cov} | "
                        + " | ".join(cs)
                        + " |"
                    )
                else:
                    pm = r["pm_tot_mkt"]
                    L = float(pm["line"])
                    act = float(r["actual_total"])
                    yl = (
                        (1.0 if abs(act - L) > 1e-9 and act > L else (0.0 if abs(act - L) > 1e-9 else None))
                        if fin
                        else None
                    )
                    res = "LIVE" if not fin else ("PUSH" if yl is None else ("OVER" if yl > 0.5 else "UNDER"))
                    sc_txt = f"{int(act)}" if fin else f"{r.get('status_str', 'Live')} ({int(act)})"
                    cs = []
                    for k in keys:
                        g = _game_outcome(
                            float(mods[k][idx]), float(pm["ask_over"]), float(pm["ask_under"]), yl, ("O", "U")
                        )
                        tg = (
                            "LIVE"
                            if not fin
                            else (
                                "P" if g["win"] is None else (f"W{g['pnl']:+.2f}U" if g["win"] else "L-1.00U")
                            )
                        )
                        cs.append(
                            f"{g['side']} {g['p'] * 100:.1f}%/{g['ask'] * 100:.0f}¢ ({g['edge'] * 100:+.1f}%) {tg}"
                        )
                    game_lines.append(
                        f"| {d} | {r['away_team']} @ {r['home_team']} | {sc_txt} | {L:.1f} | {res} | "
                        + " | ".join(cs)
                        + " |"
                    )
        return day_out, game_lines

    sp_days, sp_games = _agg(all_2w, sp_mods, sp_keys, True)
    tot_days, tot_games = _agg(tot_2w, tot_mods, tot_keys, False)

    def _sum_line(days: dict[str, dict[str, Any]], label: str, k: str) -> str:
        mw = sum(v["models"][k]["maj"][0] for v in days.values())
        ml = sum(v["models"][k]["maj"][1] for v in days.values())
        mn = sum(v["models"][k]["maj"][2] for v in days.values())
        gw = sum(v["models"][k]["g0"][0] for v in days.values())
        gl = sum(v["models"][k]["g0"][1] for v in days.values())
        gn = sum(v["models"][k]["g0"][2] for v in days.values())
        g2w = sum(v["models"][k]["g2"][0] for v in days.values())
        g2l = sum(v["models"][k]["g2"][1] for v in days.values())
        g2n = sum(v["models"][k]["g2"][2] for v in days.values())
        return f"| {label} | {mw}-{ml} ({mw / max(1, mw + ml) * 100:.1f}%) `{mn:+.2f}U` | {gw}-{gl} ({gw / max(1, gw + gl) * 100:.1f}%) `{gn:+.2f}U` | {g2w}-{g2l} ({g2w / max(1, g2w + g2l) * 100:.1f}%) `{g2n:+.2f}U` |"

    def _fcell(m: dict[str, Any], k: str) -> str:
        w, l, net = m[k]["maj"]
        gw, gl, gnet = m[k]["g0"]
        return f"{w}-{l} ({net:+.2f}U) / {gw}-{gl} ({gnet:+.2f}U)"

    md: list[str] = [
        "# Last 2 Weeks (`2026-11-30 .. 2026-12-13`) — All-Model Paired Breakdown",
        "",
        "Percentages and probability cents (`¢`) ONLY. (`NOP @ SAC` on `2026-12-13` excluded from settled totals while live.)",
        "",
        "## 1. 2-Week Settled Summary (`2026-11-30 .. 2026-12-13`)",
        "",
        "| Market & Model | Maj (`100%`) | `Edge >= 0%` | `Edge >= 2%` |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k in sp_keys:
        md.append(_sum_line(sp_days, f"Spread `{k}`", k))
    for k in tot_keys:
        md.append(_sum_line(tot_days, f"Total `{k}`", k))

    md.extend(
        [
            "",
            "## 2. Spread Day-by-Day (`2026-11-30 .. 2026-12-13`, Maj / `Edge>=0%`)",
            "",
            "| Date | g | `v12_anchor` | `v13_champ` | `v14_0L_old` | `v14_0L_deep` | **`v14_ens_deep`** |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    sp_day_rows = []
    for d, rec in sp_days.items():
        m = rec["models"]
        ln = (
            f"| {d} | {rec['settled']}/{rec['total_g']} | " + " | ".join(_fcell(m, k) for k in sp_keys) + " |"
        )
        md.append(ln)
        sp_day_rows.append(ln)

    md.extend(
        [
            "",
            "## 3. Totals Day-by-Day (`2026-11-30 .. 2026-12-13`, Maj / `Edge>=0%`)",
            "",
            "| Date | g | `v14_anchor` | `v15_old` | `v15_blind_old` | **`v15_deep`** |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    tot_day_rows = []
    for d, rec in tot_days.items():
        m = rec["models"]
        ln = (
            f"| {d} | {rec['settled']}/{rec['total_g']} | "
            + " | ".join(_fcell(m, k) for k in tot_keys)
            + " |"
        )
        md.append(ln)
        tot_day_rows.append(ln)

    md.extend(
        [
            "",
            "## 4. Spread Game-by-Game (`2026-11-30 .. 2026-12-13`)",
            "",
            "| Date | Matchup | Score | Line (H) | Cover | `v12_anchor` | `v13_champ` | `v14_0L_old` | `v14_0L_deep` | **`v14_ens_deep`** |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- |",
            *sp_games,
            "",
            "## 5. Totals Game-by-Game (`2026-11-30 .. 2026-12-13`)",
            "",
            "| Date | Matchup | Tot | Line | Result | `v14_anchor` | `v15_old` | `v15_blind_old` | **`v15_deep`** |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |",
            *tot_games,
        ]
    )

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(md)} lines)\n")
    print("\n".join(md[:22]))
    print("\n=== SPREAD DAY-BY-DAY (11-30 .. 12-13) ===")
    print("\n".join(sp_day_rows))
    print("\n=== TOTALS DAY-BY-DAY (11-30 .. 12-13) ===")
    print("\n".join(tot_day_rows))


if __name__ == "__main__":
    main()
