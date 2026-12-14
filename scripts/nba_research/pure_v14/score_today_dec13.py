"""Score Today (`2026-12-13`) Slate Across All Spread & Total Models (Strictly PIT).

Uses runtime pre-tip `state_cache/2026-12-13.pkl` (`nba_spread_v13` + `nba_total_v14`),
pre-tip `2026-12-13` injury reports (`build_post_val_injury_index`), strictly PIT
`extract_pit_deep_features`, pre-tip Polymarket decision snapshots (`obs <= tip - 8m`),
and ESPN live/final scores (`2026-12-13`) to show every model side, probability,
market price, edge, and settled outcome on today's 6 games.

Percentages and probability cents (`¢`) ONLY — never American odds.
"""

from __future__ import annotations

import json
import pickle
import sys
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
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
from pure_v14.pit_deep_features import extract_pit_deep_features
from pure_v14.run_pure_v14_v15_study import (
    PURE_CORE_6,
    TOTAL_LINEUP_SUMS,
    TOTAL_ORTHO_BASE,
    VAL_START,
    _cdf_vec,
    _mat_dict,
)
from pure_v14.test_market_beaters import SPREAD_BLINDSPOT_FEATS, TOTAL_BLINDSPOT_FEATS, _load_hist_closes
from pure_v14.train_and_eval_v14_v15_deep import _mat
from spread_c9_c10.models import C9Params
from total_v13.models import extract_v91_components, structural_total_from_components
from total_v14.models import extract_player_matchup_extras

from model_prediction.features.base import GameRecord
from model_prediction.features.nba_player_ratings import (
    HOLDOUT_START,
    STAT_KEYS,
    GameBox,
    InjuryReportIndex,
    decision_time,
    load_box_games,
)
from model_prediction.models.nba_spread_v13 import (
    _extract_skill_injury_deltas,
    _team_proj_or_fallback,
    load_spread_v13_artifacts,
    score_spread_v13_home,
)
from model_prediction.models.nba_total_v14 import _linear_total, _project_team_c9
from model_prediction.nba_v10_forward import _capture_boxes, _game_box, _schedule_after_holdout

DATA = REPO / "data" / "research" / "nba_v10"
RUNTIME_ROOT = Path("E:/model-prediction-runtime")
CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_deep_cache.pkl"
SP_PKL = REPO / "outputs" / "nba" / "pure_v14" / "nba_spread_v14_deep_bundle.pkl"
TOT_PKL = REPO / "outputs" / "nba" / "pure_v14" / "nba_total_v15_deep_bundle.pkl"
SP_SC = RUNTIME_ROOT / "research" / "nba_spread_v13" / "state_cache" / "2026-12-13.pkl"
TOT_SC = RUNTIME_ROOT / "research" / "nba_total_v14" / "state_cache" / "2026-12-13.pkl"
TOTAL_V14_ART = REPO / "config" / "models" / "research" / "nba-total-v14-engine.json"
V91_ART = REPO / "config" / "models" / "research" / "nba-total-margin-v9-1.json"
DEC13_PIT_CACHE = REPO / "outputs" / "nba" / "pure_v14" / "dec13_pit_cache.pkl"
OUT_MD = REPO / "outputs" / "nba" / "pure_v14" / "TODAY_DEC13_ALL_MODELS.md"

_IDX = {k: i for i, k in enumerate(STAT_KEYS)}
TEAM_ALIAS = {"Los Angeles Clippers": "LA Clippers"}


def _parse_utc(s: str) -> datetime:
    t = s.strip()
    if t.endswith("Z"):
        t = t[:-1] + "+00:00"
    dt = datetime.fromisoformat(t)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _norm_team(name: str) -> str:
    s = name
    for k, v in TEAM_ALIAS.items():
        s = s.replace(k, v)
    return s


def _fetch_dec13_espn_live() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates=20261213"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            sc = json.loads(resp.read().decode("utf-8"))
        for ev in sc.get("events", []):
            eid = str(ev.get("id"))
            comp = (ev.get("competitions") or [{}])[0]
            st = comp.get("status", {}).get("type", {})
            cs = {c.get("homeAway"): c for c in comp.get("competitors", [])}
            out[eid] = {
                "status_name": st.get("name"),
                "status_detail": st.get("shortDetail"),
                "away_score": int(cs["away"]["score"]) if cs["away"].get("score") else 0,
                "home_score": int(cs["home"]["score"]) if cs["home"].get("score") else 0,
            }
    except OSError:
        pass
    return out


def _pretip_dec13_markets(raw_games: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    snaps = [
        json.loads(ln)
        for ln in (RUNTIME_ROOT / "odds" / "nba" / "2026-12-13" / "polymarket_snapshots.jsonl").open(
            encoding="utf-8"
        )
        if ln.strip()
    ]
    espn_recs = [
        json.loads(ln)
        for ln in (RUNTIME_ROOT / "odds" / "nba" / "2026-12-13" / "espn_odds.jsonl").open(encoding="utf-8")
        if ln.strip()
    ]
    out: dict[str, dict[str, Any]] = {}
    for g in raw_games:
        eid = str(g["event_id"])
        tip = _parse_utc(g["start_utc"])
        cutoff = tip - timedelta(minutes=8)
        home_n, away_n = g["home_name"], g["away_name"]

        # Latest pre-tip ESPN consensus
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
        from statistics import NormalDist

        nd = NormalDist()
        espn_home_line = float(sp_cons["home_line"]) if sp_cons.get("home_line") is not None else None
        espn_home_p = float(sp_cons["home"]) if sp_cons.get("home") is not None else 0.5
        espn_tot_line = float(tot_cons["line"]) if tot_cons.get("line") is not None else None
        espn_over_p = float(tot_cons["over"]) if tot_cons.get("over") is not None else 0.5

        # Pre-tip PM quotes matched by team pair inside event_title or team names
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
            mt = s.get("market_type")
            mslug = str(s.get("market_slug") or "")
            if any(tok in mslug.lower() for tok in ("-1h-", "-2h-", "-1q-", "-2q-", "-3q-", "-4q-", "-tt-")):
                continue
            la, sa = (s.get("long") or {}).get("ask"), (s.get("short") or {}).get("ask")
            if la is None or sa is None or s.get("line") is None:
                continue
            if not (0.02 < float(la) < 0.98 and 0.02 < float(sa) < 0.98):
                continue
            if mt == "spread" and (
                mslug not in cand_sp or obs > _parse_utc(cand_sp[mslug]["observed_at_utc"])
            ):
                cand_sp[mslug] = s
            elif mt == "total" and (
                mslug not in cand_tot or obs > _parse_utc(cand_tot[mslug]["observed_at_utc"])
            ):
                cand_tot[mslug] = s

        def _home_line(q: dict[str, Any], hn: str = home_n) -> float:
            tm = _norm_team(str(q.get("team") or ""))
            ln = float(q["line"])
            return ln if tm == hn else -ln

        sp_list = list(cand_sp.values())
        sp_pick = None
        if sp_list:
            if espn_home_line is not None:
                q = min(
                    sp_list,
                    key=lambda x: (abs(_home_line(x) - espn_home_line), abs(float(x["long"]["ask"]) - 0.5)),
                )
            else:
                q = min(sp_list, key=lambda x: abs(float(x["long"]["ask"]) - 0.5))
            hl = _home_line(q)
            lih = _norm_team(str(q.get("team") or "")) == home_n
            al, a_s = float(q["long"]["ask"]), float(q["short"]["ask"])
            sp_pick = {
                "threshold_home_margin": -hl,
                "home_line": hl,
                "ask_home": al if lih else a_s,
                "ask_away": a_s if lih else al,
                "anchor_margin": (-espn_home_line + 13.792 * nd.inv_cdf(min(0.95, max(0.05, espn_home_p))))
                if espn_home_line is not None
                else -hl,
            }

        tot_list = list(cand_tot.values())
        tot_pick = None
        if tot_list:
            if espn_tot_line is not None:
                q = min(
                    tot_list,
                    key=lambda x: (abs(float(x["line"]) - espn_tot_line), abs(float(x["long"]["ask"]) - 0.5)),
                )
            else:
                q = min(tot_list, key=lambda x: abs(float(x["long"]["ask"]) - 0.5))
            tot_pick = {
                "line": float(q["line"]),
                "ask_over": float(q["long"]["ask"]),
                "ask_under": float(q["short"]["ask"]),
                "anchor_total": (espn_tot_line + 18.27 * nd.inv_cdf(min(0.95, max(0.05, espn_over_p))))
                if espn_tot_line is not None
                else float(q["line"]),
            }

        out[eid] = {"spread_mkt": sp_pick, "pm_tot_mkt": tot_pick}
    return out


def main() -> None:
    sc13 = json.loads(
        (REPO / "data" / "raw" / "nba" / "2026-12-13" / "scores_nba.json").read_text(encoding="utf-8")
    )
    live13 = _fetch_dec13_espn_live()

    # Load all completed games < 2026-12-13 (includes 2026-12-12!) + today's 6 GameBox stubs
    box_hist = load_box_games(DATA / "player" / "box_games.jsonl")
    inj_hist = InjuryReportIndex.from_jsonl(DATA / "player" / "injury_index.jsonl")
    sched_post = _schedule_after_holdout(REPO / "data", "2026-12-13")
    boxes_post = _capture_boxes(REPO / "data", RUNTIME_ROOT / "research" / "nba_v10_forward", sched_post)
    inj_post = build_post_val_injury_index(
        DATA / "injury_reports" / "rows",
        RUNTIME_ROOT / "injury_reports" / "nba",
        start_date=HOLDOUT_START,
        end_date_exclusive="2026-12-14",
    )
    all_games = list(box_hist) + [_game_box(row, boxes_post.get(row["event_id"])) for row in sched_post]

    ds_sp = pickle.loads(SP_SC.read_bytes())
    ds_tot = pickle.loads(TOT_SC.read_bytes())
    tot_art = json.loads(TOTAL_V14_ART.read_text(encoding="utf-8"))

    today_raw: list[dict[str, Any]] = []
    for ev in sc13.get("events", []):
        comp = ev["competitions"][0]
        h = next(c for c in comp["competitors"] if c["homeAway"] == "home")
        a = next(c for c in comp["competitors"] if c["homeAway"] == "away")
        hn, an = h["team"]["displayName"], a["team"]["displayName"]
        hid = ds_sp.team_ids.get(hn) or str(h["team"]["id"])
        aid = ds_sp.team_ids.get(an) or str(a["team"]["id"])
        eid = str(ev["id"])
        gb = GameBox(
            event_id=eid,
            date="2026-12-13",
            start_utc=str(ev["date"]),
            season_year=2027,
            season_type="regular-season",
            home_id=hid,
            away_id=aid,
            home_name=hn,
            away_name=an,
            home_score=0,
            away_score=0,
            players=None,
        )
        all_games.append(gb)
        today_raw.append(
            {
                "event_id": eid,
                "date": "2026-12-13",
                "start_utc": str(ev["date"]),
                "home_name": hn,
                "away_name": an,
                "gbox": gb,
            }
        )
    all_games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    # Build strictly PIT deep features through 2026-12-13 (cached once for fast iteration)
    c9_sp = C9Params(
        rot_weight=1.0,
        starter_weight=0.7,
        deep_weight=0.7,
        max_upscale=1.65,
        max_player_min=39.0,
        replacement_scale=1.0,
    )
    c9_dict = {
        "rot_weight": 1.0,
        "starter_weight": 0.7,
        "deep_weight": 0.7,
        "max_upscale": 1.65,
        "max_player_min": 39.0,
        "replacement_scale": 1.0,
    }
    if DEC13_PIT_CACHE.exists():
        pit_cached = pickle.loads(DEC13_PIT_CACHE.read_bytes())
        deep_map, comp_all = pit_cached["deep_map"], pit_cached["comp_all"]
    else:
        deep_map, comp_all = {}, {}

    if "401910098" not in deep_map:
        artifact = json.loads(
            (REPO / "config" / "models" / "research" / "nba-player-v10.json").read_text(encoding="utf-8")
        )
        from total_v13.models import AdaptiveV13PlayerState

        from model_prediction.features.nba_player_ratings import BoxPrior, MinutesModel, RatingParams

        st_365_fresh = AdaptiveV13PlayerState(
            RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
            BoxPrior.from_dict(artifact["box_prior"]["365"]),
            MinutesModel.from_dict(artifact["minutes_model"]),
            fringe_rates=[float(x) for x in artifact["box_prior"]["365"]["fringe_rates"]],
            pace_decay=0.90,
            isolate_pace_by_season=False,
        )
        print("Extracting PIT deep features for 2026-12-13...", flush=True)
        deep_map = extract_pit_deep_features(
            all_games,
            st_365_fresh,
            inj_hist,
            inj_post,
            c9_sp,
            start_date="2026-12-12",
            end_date_excl="2026-12-14",
        )
    if "401910098" not in comp_all:
        extra_recs = [
            GameRecord(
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
            for g in all_games
            if g.date >= "2026-12-12"
        ]
        comp_all = extract_v91_components(
            REPO / "data", V91_ART, "2026-12-12", "2026-12-14", box_games=all_games, extra_games=extra_recs
        )
        DEC13_PIT_CACHE.write_bytes(
            pickle.dumps({"deep_map": deep_map, "comp_all": comp_all}, protocol=pickle.HIGHEST_PROTOCOL)
        )

    mkts13 = _pretip_dec13_markets(today_raw)
    c9_tot = tot_art.get("c9_params") or {}
    lf = tot_art["linear_fits"]

    dec13_rows: list[dict[str, Any]] = []
    cov13 = inj_post.covers("2026-12-13")
    for item in today_raw:
        gb: GameBox = item["gbox"]
        eid = gb.event_id
        hid, aid = gb.home_id, gb.away_id
        day, sy = gb.date, gb.season_year

        # 1. Pure Spread features from pre-warmed 2026-12-13 _SpreadV13DayState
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

        when = decision_time(gb)
        rep_h = inj_post.team_report(day, gb.away_name, gb.home_name, gb.home_name, when) if cov13 else None
        rep_a = inj_post.team_report(day, gb.away_name, gb.home_name, gb.away_name, when) if cov13 else None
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

        # 2. Pure Totals features from pre-warmed 2026-12-13 _V14DayState
        tid_h = ds_tot.team_ids[gb.home_name]
        tid_a = ds_tot.team_ids[gb.away_name]
        c = comp_all[eid]
        m_tot = ds_tot.matchup.extract_game_features(gb)
        feat_by_st: dict[str, dict[str, Any]] = {}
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

            def _tp(s: Any, tid: str, r: Any, c9d: dict[str, Any] | None = None, s_yr: int = sy) -> Any:
                p = (
                    (
                        _project_team_c9(s, tid, s_yr, r, c9d)
                        if c9d is not None
                        else s.project_team(tid, s_yr, r)
                    )
                    if r is not None
                    else None
                )
                if p is not None and p.reason is None:
                    return p
                return (
                    _project_team_c9(s, tid, s_yr, None, c9d)
                    if c9d is not None
                    else s.project_team(tid, s_yr)
                )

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
        dec13_rows.append(
            {
                "event_id": eid,
                "date": day,
                "start_utc": gb.start_utc,
                "home_team": gb.home_name,
                "away_team": gb.away_name,
                "pure": pure,
                "tot_pure": {"base_4layer": b4, "feats": tf},
                "deep": deep_map[eid],
                **mkts13[eid],
                "live": live13.get(eid) or {},
            }
        )

    # Score ALL Spread & Total Models on Today's 6 games!
    rows_hist = pickle.loads(CACHE_PATH.read_bytes())["rows"]
    hist_cl = _load_hist_closes()
    tr_s = [r for r in rows_hist if r["date"] < VAL_START]
    spb = pickle.loads(SP_PKL.read_bytes())
    X6_d, XF_d, XBD_d = (
        _mat(dec13_rows, spb["core6_cols"]),
        _mat(dec13_rows, spb["full_cols"]),
        _mat(dec13_rows, spb["blind_cols"]),
    )
    b_d = spb["r6"].predict(spb["sc6"].transform(X6_d))
    pb_d = (
        0.40 * b_d
        + 0.30 * spb["rF"].predict(spb["scF"].transform(XF_d))
        + 0.30 * 0.5 * ((b_d + spb["hg"].predict(XF_d)) + (b_d + spb["xg"].predict(XF_d)))
    )
    pmix_d = 0.5 * b_d + 0.5 * pb_d
    sbd_d = 0.70 * spb["sb_r"].predict(spb["sc_sb"].transform(XBD_d)) + 0.30 * spb["sb_x"].predict(XBD_d)
    sig_in = np.column_stack(
        [np.abs(pmix_d), np.maximum(0.0, np.abs(pmix_d) - 8.0), _mat(dec13_rows, spb["sig_cols"])]
    )
    sig_sp_deep = np.clip(
        spb["sig_mult"]
        * spb["k_sig"]
        * np.exp(np.clip(spb["mod_sig"].predict(spb["sc_sig"].transform(sig_in)), 1.2, 3.2)),
        11.5,
        18.5,
    )

    # Old spread v14_0L_old
    ys_tr = np.array([float(r["margin"]) for r in tr_s], float)
    X6_tr = _mat_dict(tr_s, "pure", PURE_CORE_6)
    XB_tr, XB_d = (_mat_dict(rs, "pure", SPREAD_BLINDSPOT_FEATS) for rs in (tr_s, dec13_rows))
    tscv = TimeSeriesSplit(n_splits=5)
    tr_sp_i = [
        i
        for i, r in enumerate(tr_s)
        if r["date"] >= "2021-10-19"
        and str(r["event_id"]) in hist_cl
        and "close_thresh_home" in hist_cl[str(r["event_id"])]
    ]
    sc_sbo = StandardScaler().fit(XB_tr[tr_sp_i])
    sb_old = (
        RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0), cv=tscv)
        .fit(
            sc_sbo.transform(XB_tr[tr_sp_i]),
            np.array(
                [ys_tr[i] - hist_cl[str(tr_s[i]["event_id"])]["close_thresh_home"] for i in tr_sp_i], float
            ),
        )
        .predict(sc_sbo.transform(XB_d))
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
        * np.exp(np.clip(mod_so.predict(sc_so.transform(_sfo(dec13_rows, pmix_d + sb_old))), -3.0, 3.0)),
        11.5,
        18.0,
    )

    _, eng_v13 = load_spread_v13_artifacts(REPO)
    L_sp = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in dec13_rows], float)
    anch_sp = np.array([float(r["spread_mkt"]["anchor_margin"]) for r in dec13_rows], float)
    sp_preds = {
        "v12_anchor": _cdf_vec((anch_sp - L_sp) / 13.792),
        "v13_champ": np.array(
            [
                score_spread_v13_home(eng_v13, r["pure"], float(L_sp[i]), is_playoff=False)["p_home"]
                for i, r in enumerate(dec13_rows)
            ],
            float,
        ),
        "v14_0L_old": _cdf_vec(((pmix_d + sb_old) - L_sp) / sig_sp_old),
        "v14_0L_deep": _cdf_vec(((pmix_d + spb["blind_alpha"] * sbd_d) - L_sp) / sig_sp_deep),
    }
    sp_preds["v14_ens_deep"] = 0.5 * sp_preds["v13_champ"] + 0.5 * sp_preds["v14_0L_deep"]

    # Totals models on Today's 6 games
    tb = pickle.loads(TOT_PKL.read_bytes())
    ab_d = np.array(
        [
            0.55 * float(r["tot_pure"]["base_4layer"]) + 0.45 * float(r["deep"]["sos_tot_f"])
            for r in dec13_rows
        ],
        float,
    )
    XT_d, XTB_d, XS_d = (
        _mat(dec13_rows, tb["tot_cols"], is_total=True),
        _mat(dec13_rows, tb["blind_cols"], is_total=True),
        _mat(dec13_rows, tb["sig_cols"], is_total=True),
    )
    mu_t_deep = (
        ab_d
        + 0.30 * tb["hg_tl1"].predict(XT_d)
        + 0.30 * tb["hg_tn"].predict(XT_d)
        + 0.25 * tb["xg_tn"].predict(XT_d)
        + 0.15 * tb["r_tn"].predict(tb["sc_tn"].transform(XT_d))
    )
    blind_t_deep = 0.65 * tb["tb_r"].predict(tb["sc_tb"].transform(XTB_d)) + 0.35 * tb["tb_x"].predict(XTB_d)
    sig_t_deep = np.clip(
        tb["sig_mult"]
        * tb["k_sig"]
        * np.exp(np.clip(tb["mod_sig"].predict(tb["sc_sig"].transform(XS_d)), 1.5, 3.3)),
        18.0,
        26.5,
    )

    tr_t = [r for r in rows_hist if r.get("tot_pure") is not None and r["date"] < VAL_START]
    yt_tr = np.array([float(r["actual_total"]) for r in tr_t], float)
    bt_tr = np.array([float(r["tot_pure"]["base_4layer"]) for r in tr_t], float)
    FEATS_LU = TOTAL_ORTHO_BASE + TOTAL_LINEUP_SUMS
    XOL_tr, XOL_d = (_mat_dict(rs, "tot_pure", FEATS_LU) for rs in (tr_t, dec13_rows))
    XBO_tr, XBO_d = (_mat_dict(rs, "tot_pure", TOTAL_BLINDSPOT_FEATS) for rs in (tr_t, dec13_rows))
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
    bt_d = np.array([float(r["tot_pure"]["base_4layer"]) for r in dec13_rows], float)
    mu_t_old = (
        bt_d
        + 0.45 * hg_ol.predict(XOL_d)
        + 0.45 * xg_ol.predict(XOL_d)
        + 0.10 * r_ol.predict(sc_ol.transform(XOL_d))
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
    blind_t_old = 0.6 * tb_ro.predict(sc_tbo.transform(XBO_d)) + 0.4 * tb_xo.predict(XBO_d)

    L_tot = np.array([float(r["pm_tot_mkt"]["line"]) for r in dec13_rows], float)
    anch_tot = np.array([float(r["pm_tot_mkt"]["anchor_total"]) for r in dec13_rows], float)
    tot_preds = {
        "v14_anchor": _cdf_vec((anch_tot - L_tot) / 18.27),
        "v15_old": _cdf_vec((mu_t_old - L_tot) / 19.5),
        "v15_blind_old": _cdf_vec(((mu_t_old + blind_t_old) - L_tot) / 19.5),
        "v15_deep": _cdf_vec(((mu_t_deep + tb["blind_alpha"] * blind_t_deep) - L_tot) / sig_t_deep),
    }

    # Format output & write TODAY_DEC13_ALL_MODELS.md
    md: list[str] = [
        "# Today (`2026-12-13`) All-Model Picks & Live Results",
        "",
        "Percentages and probability cents (`¢`) ONLY.",
        "",
        "## 1. Spread Picks (`v12_anchor` vs `v13_champ` vs `v14_0L_old` vs `v14_0L_deep` vs **`v14_ens_deep`**)",
        "",
        "| Matchup | Status / Score | Line (H) | Cover | `v12_anchor` | `v13_champ` | `v14_0L_old` | `v14_0L_deep` | **`v14_ens_deep`** |",
        "| --- | --- | ---: | --- | --- | --- | --- | --- | --- |",
    ]
    sp_keys = ("v12_anchor", "v13_champ", "v14_0L_old", "v14_0L_deep", "v14_ens_deep")
    for i, r in enumerate(dec13_rows):
        lv = r["live"]
        fin = lv.get("status_name") == "STATUS_FINAL"
        sc_str = f"{'Final' if fin else lv.get('status_detail', 'Live')} {lv.get('away_score', 0)}-{lv.get('home_score', 0)}"
        sm = r["spread_mkt"]
        L = float(sm["threshold_home_margin"])
        act = float(lv.get("home_score", 0) - lv.get("away_score", 0))
        yl = (1.0 if act > L else 0.0) if fin else None
        cov = ("HOME" if yl > 0.5 else "AWAY") if yl is not None else "LIVE"
        cells = []
        for k in sp_keys:
            g = _game_outcome(
                float(sp_preds[k][i]), float(sm["ask_home"]), float(sm["ask_away"]), yl, ("H", "A")
            )
            tag = "LIVE" if g["win"] is None else (f"W {g['pnl']:+.2f}U" if g["win"] else "L -1.00U")
            cells.append(
                f"{g['side']} {g['p'] * 100:.1f}%/{g['ask'] * 100:.0f}¢ ({g['edge'] * 100:+.1f}%) {tag}"
            )
        md.append(
            f"| {r['away_team']} @ {r['home_team']} | {sc_str} | {sm['home_line']:+.1f} | {cov} | "
            + " | ".join(cells)
            + " |"
        )

    md.extend(
        [
            "",
            "## 2. Totals Picks (`v14_anchor` vs `v15_old` vs `v15_blind_old` vs **`v15_deep`**)",
            "",
            "| Matchup | Status / Tot | Line | Result | `v14_anchor` | `v15_old` | `v15_blind_old` | **`v15_deep`** (mu / sig) |",
            "| --- | --- | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    tot_keys = ("v14_anchor", "v15_old", "v15_blind_old", "v15_deep")
    for i, r in enumerate(dec13_rows):
        lv = r["live"]
        fin = lv.get("status_name") == "STATUS_FINAL"
        act_t = float(lv.get("away_score", 0) + lv.get("home_score", 0))
        sc_str = f"{'Final' if fin else lv.get('status_detail', 'Live')} ({int(act_t)})"
        pm = r["pm_tot_mkt"]
        L = float(pm["line"])
        yl = (None if abs(act_t - L) < 1e-9 else (1.0 if act_t > L else 0.0)) if fin else None
        res_s = "LIVE" if not fin else ("PUSH" if yl is None else ("OVER" if yl > 0.5 else "UNDER"))
        cells = []
        for k in tot_keys:
            g = _game_outcome(
                float(tot_preds[k][i]), float(pm["ask_over"]), float(pm["ask_under"]), yl, ("O", "U")
            )
            tag = (
                "LIVE"
                if not fin
                else ("P" if g["win"] is None else (f"W {g['pnl']:+.2f}U" if g["win"] else "L -1.00U"))
            )
            extra = (
                f" [{mu_t_deep[i] + tb['blind_alpha'] * blind_t_deep[i]:.1f}/{sig_t_deep[i]:.1f}]"
                if k == "v15_deep"
                else ""
            )
            cells.append(
                f"{g['side']} {g['p'] * 100:.1f}%/{g['ask'] * 100:.0f}¢ ({g['edge'] * 100:+.1f}%) {tag}{extra}"
            )
        md.append(
            f"| {r['away_team']} @ {r['home_team']} | {sc_str} | {L:.1f} | {res_s} | "
            + " | ".join(cells)
            + " |"
        )

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
