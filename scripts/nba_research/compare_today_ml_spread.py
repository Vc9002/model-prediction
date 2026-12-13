"""Compare old vs new NBA ML & Spread models on today's live slate.

Generates side-by-side live comparisons for a target ET date (`--date`, default today):
  - Moneyline: Old (`nba-elo-trend-lr-v5`) vs New (`nba-ml-v13`) vs Market (`pm_mid`)
  - Spread:    Old (`nba-anchor-v12-spread` & `v10_avail`) vs New (`nba-spread-v13` & `ATS_Res_Ridge`) vs Market (`pm_mid`)

All prices, probabilities, and edges are in percentages (`%`) and cents (`¢`) ONLY.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from ml_v12.features import (
    SequentialEloTracker,
    SequentialMarginTrendTracker,
    iter_walk_multi,
)
from ml_v13.features import (
    NBA_ARENAS,
    ArenaTravelTracker,
    MLPlayerState,
    MLV13MatchupTracker,
    extract_skill_injury_deltas,
)
from spread_c9_c10.models import C9Params, project_team_c9

from model_prediction.cli.forecast import (
    _forecast_nba_spread_slate,
    _nba_ml_v13_routed,
)
from model_prediction.cli.forecast_nba_anchor_v10 import (
    ANCHOR_MAX_AGE,
    SERVING_ARTIFACTS,
    _consensus_quotes,
    _load_verified,
    _polymarket_mid_quotes,
)
from model_prediction.data_sources import nba_injury_live
from model_prediction.data_sources.espn import ESPNClient
from model_prediction.data_sources.nba_injury_report import TEAM_TRICODES
from model_prediction.domain import EASTERN, parse_utc, utc_now
from model_prediction.features.base import FeatureStore
from model_prediction.features.nba_player_ratings import (
    BoxPrior,
    GameBox,
    MinutesModel,
    RatingParams,
    decision_time,
    load_box_games,
)
from model_prediction.learned_forward import (
    build_learned_moneyline_slate,
    match_executable_quote,
)
from model_prediction.models.nba_anchor_v10 import (
    AnchorParams,
    CapturedAnchorSource,
    ContractQuote,
    FallbackAnchorSource,
    price_game,
)
from model_prediction.models.nba_ml_v13 import (
    TEAM_ALIASES,
    _AtTime,
    build_nba_ml_v13_slate,
    live_injury_index,
    season_year_of,
)
from model_prediction.nba_v10_forward import (
    _capture_boxes,
    _game_box,
    _schedule_after_holdout,
)
from model_prediction.runtime_paths import RuntimePaths

FEE_COEFF = 0.06
NORM = NormalDist()
VAL_START = "2025-11-03"

PLAYER_ARTIFACT = REPO / "config" / "models" / "research" / "nba-player-v10.json"
ML_V13_ENG = REPO / "config" / "models" / "research" / "nba-ml-v13-engine.json"
BOX_PATH = REPO / "data" / "research" / "nba_v10" / "player" / "box_games.jsonl"
INJ_PATH = REPO / "data" / "research" / "nba_v10" / "player" / "injury_index.jsonl"
SP_V13_ART = REPO / "config" / "models" / "research" / "nba-spread-v13.json"
SP_CACHE = REPO / "outputs" / "nba" / "spread_v13" / "dataset_cache.pkl"
V5_ART = REPO / "config" / "models" / "nba-elo-trend-lr-v5.json"


def _net_edge(prob: float, ask: float) -> tuple[float, float, float]:
    """Return `(limit_price, raw_edge, net_edge)` using exact auto_executor rounding."""
    lp = max(0.01, min(0.99, round(ask, 2)))
    raw = prob - lp
    fee = FEE_COEFF * lp * (1.0 - lp)
    return lp, raw, raw - fee


def _extract_event_outcome(event: dict[str, Any]) -> dict[str, Any]:
    """Extract live/final status, ET tip label, and scores (if settled) from ESPN scoreboard event."""
    comp = (event.get("competitions") or [{}])[0]
    st_type = (comp.get("status") or {}).get("type") or {}
    completed = bool(st_type.get("completed"))
    state_name = str(st_type.get("name") or "")
    home_score: int | None = None
    away_score: int | None = None
    home_team = ""
    away_team = ""
    for cm in comp.get("competitors", []):
        disp = str((cm.get("team") or {}).get("displayName") or "")
        sc = cm.get("score")
        val = int(sc) if completed and sc is not None and str(sc).strip() != "" else None
        if cm.get("homeAway") == "home":
            home_team = disp
            home_score = val
        elif cm.get("homeAway") == "away":
            away_team = disp
            away_score = val
    tip_et = parse_utc(str(event["date"])).astimezone(EASTERN).strftime("%I:%M %p ET").lstrip("0")
    return {
        "completed": completed and home_score is not None and away_score is not None,
        "state_name": state_name,
        "tip_et": tip_et,
        "home_team": home_team,
        "away_team": away_team,
        "home_score": home_score,
        "away_score": away_score,
    }


def _grade_trade(
    pick_side: str,
    ask: float,
    home_score: int,
    away_score: int,
    *,
    threshold_home: float = 0.0,
) -> tuple[str, float]:
    """Return `('W'|'L'|'P', net_pnl)` net of Polymarket fee at rounded limit price."""
    margin = float(home_score - away_score)
    if abs(margin - threshold_home) < 1e-9:
        return "P", 0.0
    home_won = margin > threshold_home
    won = (pick_side == "home" and home_won) or (pick_side == "away" and not home_won)
    lp = max(0.01, min(0.99, round(ask, 2)))
    nc = min(0.999, lp + FEE_COEFF * lp * (1.0 - lp))
    return ("W", (1.0 - nc) / nc) if won else ("L", -1.0)


def _best_ev_side(
    p_home: float,
    ask_home: float,
    ask_away: float,
) -> dict[str, Any]:
    """Pick side with higher net expected value (or raw edge) given asks."""
    lp_h, raw_h, net_h = _net_edge(p_home, ask_home)
    lp_a, raw_a, net_a = _net_edge(1.0 - p_home, ask_away)
    if net_h >= net_a:
        return {
            "side": "home",
            "p_sel": p_home,
            "ask": ask_home,
            "lp": lp_h,
            "raw_edge": raw_h,
            "net_edge": net_h,
        }
    return {
        "side": "away",
        "p_sel": 1.0 - p_home,
        "ask": ask_away,
        "lp": lp_a,
        "raw_edge": raw_a,
        "net_edge": net_a,
    }


def _team_proj_or_fallback(
    st: MLPlayerState,
    team_id: str,
    season_year: int,
    rep: Any | None,
    c9_params: C9Params | None = None,
) -> tuple[Any, bool]:
    if rep is not None and rep.players is not None:
        p_av = (
            project_team_c9(st, team_id, season_year, rep, c9_params)
            if c9_params is not None
            else st.project_team(team_id, season_year, rep)
        )
        if p_av.reason is None:
            return p_av, True
    p_ex = (
        project_team_c9(st, team_id, season_year, None, c9_params)
        if c9_params is not None
        else st.project_team(team_id, season_year)
    )
    return p_ex, False


def _score_spread_v13_today(
    target_day: str,
    anchor_inputs: list[dict[str, Any]],
    events_by_id: dict[str, dict[str, Any]],
    rt_root: Path,
    observed_at: Any,
) -> dict[str, dict[str, Any]]:
    """Compute exact `nba-spread-v13` predictions on today's slate strictly PIT < target_day."""
    art = json.loads(SP_V13_ART.read_text(encoding="utf-8"))
    pl_art = json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8"))
    minutes_model = MinutesModel.from_dict(pl_art["minutes_model"])
    fringe_rates = [float(x) for x in pl_art["box_prior"]["365"]["fringe_rates"]]
    c9_params = C9Params(
        rot_weight=1.0,
        starter_weight=0.7,
        deep_weight=0.7,
        max_upscale=1.65,
        max_player_min=39.0,
        replacement_scale=1.0,
    )

    # Fit exact Train (< 2025-11-03) P_blend margin trees from spread_v13 cache
    sp_cache = pickle.loads(SP_CACHE.read_bytes())
    tr_rows = [r for r in sp_cache["rows"] if r["date"] < VAL_START]
    p6_cfg = art["pure_margin_6"]
    pf_cfg = art["pure_margin_full"]
    y_tr = np.array([float(r["margin"]) for r in tr_rows], float)
    X6_tr = np.array([[float(r["pure"][k]) for k in p6_cfg["features"]] for r in tr_rows], float)
    XF_tr = np.array([[float(r["pure"][k]) for k in pf_cfg["features"]] for r in tr_rows], float)
    sc6 = StandardScaler().fit(X6_tr)
    r6 = RidgeCV(alphas=(10.0, 50.0, 200.0, 800.0, 3000.0, 8000.0)).fit(sc6.transform(X6_tr), y_tr)
    b_tr = r6.predict(sc6.transform(X6_tr))
    hg_full = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=80,
        min_samples_leaf=140,
        l2_regularization=80.0,
        random_state=20261212,
    ).fit(XF_tr, y_tr - b_tr)
    xg_full = XGBRegressor(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.02,
        min_child_weight=120,
        subsample=0.75,
        colsample_bytree=0.70,
        reg_lambda=80.0,
        reg_alpha=15.0,
        random_state=20261212,
        n_jobs=2,
    ).fit(XF_tr, y_tr - b_tr)

    # Walk settled history strictly before `target_day`
    box_hist = load_box_games(BOX_PATH)
    sched_post = _schedule_after_holdout(REPO / "data", target_day)
    boxes_post = _capture_boxes(REPO / "data", rt_root / "research" / "nba_v10_forward", sched_post)
    raw_games = list(box_hist) + [_game_box(row, boxes_post.get(row["event_id"])) for row in sched_post]
    all_games = [
        g
        for g in raw_games
        if g.date < target_day
        and g.season_type != "preseason"
        and g.home_name in NBA_ARENAS
        and g.away_name in NBA_ARENAS
    ]
    all_games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    matchup_tracker = MLV13MatchupTracker()
    travel_tracker = ArenaTravelTracker(split_halflife=18.0)
    elo_slow = SequentialEloTracker(k=10.0, home_advantage=90.0, offseason_regression=0.65)
    elo_mid = SequentialEloTracker(k=16.0, home_advantage=75.0, offseason_regression=0.50)
    elo_fast = SequentialEloTracker(k=24.0, home_advantage=70.0, offseason_regression=0.35)
    trend_tracker = SequentialMarginTrendTracker()

    eng_art = json.loads(ML_V13_ENG.read_text(encoding="utf-8"))
    bp_all = eng_art["box_prior"]
    prior_365 = BoxPrior.from_dict(bp_all["365"])
    prior_c10 = BoxPrior.from_dict(bp_all["c10"])
    prior_90 = BoxPrior.from_dict(bp_all["90"])
    st365 = MLPlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        prior_365,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    stc10 = MLPlayerState(
        RatingParams(1095.0, (30.0,), (30.0,), prior_minutes=400.0),
        prior_c10,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    st90 = MLPlayerState(
        RatingParams(90.0, (30.0,), (45.0,), prior_minutes=250.0),
        prior_90,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.78,
        isolate_pace_by_season=True,
    )

    team_ids: dict[str, str] = {}
    by_day: dict[str, list[GameBox]] = defaultdict(list)
    for g in all_games:
        by_day[g.date].append(g)
        team_ids[g.home_name] = g.home_id
        team_ids[g.away_name] = g.away_id

    for day in sorted(by_day):
        elo_slow.begin_day(day)
        elo_mid.begin_day(day)
        elo_fast.begin_day(day)
        for g in by_day[day]:
            elo_slow.update_game(g)
            elo_mid.update_game(g)
            elo_fast.update_game(g)
            trend_tracker.update_game(g)
            travel_tracker.update_game(g)
            matchup_tracker.advance_game(g)

    iter_walk_multi(
        all_games,
        (st365, stc10, st90),
        start="2026-12-01",
        end=target_day,
        on_day=lambda _d, _gs: None,
    )
    for st in (st365, stc10, st90):
        st.begin_day(target_day, solve=True)

    elo_slow.begin_day(target_day)
    elo_mid.begin_day(target_day)
    elo_fast.begin_day(target_day)

    inj_root = rt_root / "injury_reports" / "nba"
    report_dates = sorted({target_day, (date.fromisoformat(target_day) - timedelta(days=1)).isoformat()})
    try:
        injuries = _AtTime(
            live_injury_index(
                nba_injury_live.load_reports(inj_root, report_dates),
                nba_injury_live.load_rows(inj_root, report_dates),
                observed_at,
            ),
            observed_at,
        )
    except OSError:
        injuries = None

    sig_cfg = art["volatility_model"]
    ats_cfg = art["ats_models"]
    rr = ats_cfg["res_ridge"]
    l2 = ats_cfg["l2_c02"]
    ew = art["ensemble_weights"]
    ortho_names = ats_cfg["features"][11:]

    out: dict[str, dict[str, Any]] = {}
    for entry in anchor_inputs:
        eid = str(entry["event_id"])
        ev = events_by_id[eid]
        start_utc = str(ev["date"])
        game_day = parse_utc(start_utc).astimezone(EASTERN).date().isoformat()
        home_raw = str(entry["home_team"])
        away_raw = str(entry["away_team"])
        home_canon = TEAM_ALIASES.get(home_raw, home_raw)
        away_canon = TEAM_ALIASES.get(away_raw, away_raw)
        home_id = team_ids.get(home_canon) or team_ids.get(home_raw) or ""
        away_id = team_ids.get(away_canon) or team_ids.get(away_raw) or ""
        season_year = season_year_of(game_day)

        g_up = GameBox(
            event_id=eid,
            date=game_day,
            start_utc=start_utc,
            season_year=season_year,
            season_type=str(entry.get("season_type") or "regular-season"),
            home_id=home_id,
            away_id=away_id,
            home_name=home_canon,
            away_name=away_canon,
            home_score=0,
            away_score=0,
            players=None,
        )
        p_s, l_s = elo_slow.pregame_features(home_canon, away_canon)
        _, l_m = elo_mid.pregame_features(home_canon, away_canon)
        _, l_f = elo_fast.pregame_features(home_canon, away_canon)
        mf = matchup_tracker.extract_v13_features(g_up)
        tf = trend_tracker.pregame_features(home_canon, away_canon, season_year)
        tv = travel_tracker.pregame_features(g_up, mf["rest_h"], mf["rest_a"])
        mf.update(tf)
        mf.update(tv)
        mf["warm_elo_slow_p"] = p_s
        mf["warm_elo_slow_logit"] = l_s
        mf["warm_elo_mid_logit"] = l_m
        mf["warm_elo_fast_logit"] = l_f
        mf["warm_elo_fast_minus_slow"] = l_f - l_s
        mf["pythag_minus_elo_diff"] = mf["adj_margin_s"] - (l_m * 6.0)

        home_tc = TEAM_TRICODES.get(home_canon) or TEAM_TRICODES.get(home_raw)
        away_tc = TEAM_TRICODES.get(away_canon) or TEAM_TRICODES.get(away_raw)
        cov = bool(injuries is not None and injuries.covers(game_day) and home_tc and away_tc)
        when = min(observed_at, decision_time(g_up))
        rep_h = (
            injuries.team_report(game_day, away_tc, home_tc, home_tc, when)
            if (cov and injuries is not None and away_tc and home_tc)
            else None
        )
        rep_a = (
            injuries.team_report(game_day, away_tc, home_tc, away_tc, when)
            if (cov and injuries is not None and away_tc and home_tc)
            else None
        )

        ex_h = st365.project_team(home_id, season_year)
        ex_a = st365.project_team(away_id, season_year)
        p365_h, h_inj_ok = _team_proj_or_fallback(st365, home_id, season_year, rep_h)
        p365_a, a_inj_ok = _team_proj_or_fallback(st365, away_id, season_year, rep_a)
        pc9_h, _ = _team_proj_or_fallback(st365, home_id, season_year, rep_h, c9_params=c9_params)
        pc9_a, _ = _team_proj_or_fallback(st365, away_id, season_year, rep_a, c9_params=c9_params)
        pc10_h, _ = _team_proj_or_fallback(stc10, home_id, season_year, rep_h, c9_params=c9_params)
        pc10_a, _ = _team_proj_or_fallback(stc10, away_id, season_year, rep_a, c9_params=c9_params)
        p90_h, _ = _team_proj_or_fallback(st90, home_id, season_year, rep_h, c9_params=c9_params)
        p90_a, _ = _team_proj_or_fallback(st90, away_id, season_year, rep_a, c9_params=c9_params)

        pl_ok = p365_h.reason is None and p365_a.reason is None
        elo_fb = float(l_m * 6.5)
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

        def _q_cnt(rep: Any) -> float:
            if not rep or not rep.players:
                return 0.0
            return float(sum(1 for _, sv in rep.players if str(sv).lower() in ("questionable", "doubtful")))

        u_h = _q_cnt(rep_h) if h_inj_ok else 0.0
        u_a = _q_cnt(rep_a) if a_inj_ok else 0.0
        repl_sum = float(pc9_h.replacement_minutes + pc9_a.replacement_minutes) if pl_ok else 0.0
        repl_diff = float(pc9_h.replacement_minutes - pc9_a.replacement_minutes) if pl_ok else 0.0
        skills = extract_skill_injury_deltas(st365, g_up, ex_h, ex_a, pc9_h, pc9_a)

        cont_h = st365.roster_continuity(
            home_id, season_year, pc9_h.minutes if pc9_h.reason is None else None
        )
        cont_a = st365.roster_continuity(
            away_id, season_year, pc9_a.minutes if pc9_a.reason is None else None
        )
        sea_w = min(1.0, mf["sea_games_min"] / 12.0)

        pure = dict(mf)
        pure.update(skills)
        pure.update(
            {
                "m_exavail": m_ex,
                "m_v10": m_v10,
                "m_c9": m_c9,
                "m_c10": m_c10,
                "m_90": m_90,
                "m_c9_pace": m_c9 * (mf["pace_mean_f"] / 99.0),
                "inj_delta_m": m_c9 - m_ex,
                "c9_shift_m": m_c9 - m_v10,
                "m_90_minus_c10": m_90 - m_c10,
                "u_sum": u_h + u_a,
                "repl_sum": repl_sum,
                "repl_diff": repl_diff,
                "cont_min": min(cont_h, cont_a),
                "sea_w": sea_w,
                "adj_margin_f_gated": mf["adj_margin_f"] * sea_w,
                "adj_margin_sea_gated": mf["adj_margin_sea"] * sea_w,
                "tm_hl5_gated": mf["tm_hl5_diff"] * sea_w,
                "venue_split_gated": mf["venue_split_margin"] * max(0.25, sea_w),
                "elo_early_boost": mf["warm_elo_mid_logit"] * (1.0 - sea_w),
            }
        )

        x6 = np.array([float(pure[k]) for k in p6_cfg["features"]], float)
        m6 = float(
            ((x6 - np.array(p6_cfg["scaler_mean"])) / np.array(p6_cfg["scaler_scale"]))
            @ np.array(p6_cfg["coef"])
            + float(p6_cfg["intercept"])
        )
        xF = np.array([float(pure[k]) for k in pf_cfg["features"]], float)
        mF = float(
            ((xF - np.array(pf_cfg["scaler_mean"])) / np.array(pf_cfg["scaler_scale"]))
            @ np.array(pf_cfg["coef"])
            + float(pf_cfg["intercept"])
        )
        p_hg = m6 + float(hg_full.predict(xF.reshape(1, -1))[0])
        p_xg = m6 + float(xg_full.predict(xF.reshape(1, -1))[0])
        p_blend = 0.40 * m6 + 0.30 * mF + 0.30 * (0.5 * p_hg + 0.5 * p_xg)

        xsig = np.array(
            [
                abs(m6),
                max(0.0, abs(m6) - 8.0),
                float(pure["pace_mean_f"]),
                float(pure["u_sum"]),
                float(pure["b2b_h"]) + float(pure["b2b_a"]),
                float(pure["repl_sum"]),
            ],
            float,
        )
        sig_dyn = float(
            np.clip(
                float(sig_cfg["scale"])
                * np.exp(
                    ((xsig - np.array(sig_cfg["scaler_mean"])) / np.array(sig_cfg["scaler_scale"]))
                    @ np.array(sig_cfg["coef"])
                    + float(sig_cfg["intercept"])
                ),
                float(sig_cfg["min_sigma"]),
                float(sig_cfg["max_sigma"]),
            )
        )

        # Contract threshold: home covers iff (home_score - away_score) > contract_line(away)
        thresh_home = float(entry["contract_line"])
        xats = np.array(
            [
                m6 - thresh_home,
                mF - thresh_home,
                p_blend - thresh_home,
                float(pure["m_v10"]) - thresh_home,
                float(pure["m_c9"]) - thresh_home,
                float(pure["m_c10"]) - thresh_home,
                float(pure["m_90"]) - thresh_home,
                float(pure["m_exavail"]) - thresh_home,
                elo_fb - thresh_home,
                abs(thresh_home),
                1.0 if g_up.playoff else 0.0,
                *[float(pure[k]) for k in ortho_names],
            ],
            float,
        )
        xats_z = (xats - np.array(ats_cfg["scaler_mean"])) / np.array(ats_cfg["scaler_scale"])
        res_pred = float(xats_z @ np.array(rr["coef"]) + float(rr["intercept"]))
        p_cls = float(
            1.0
            / (
                1.0
                + np.exp(
                    -max(-50.0, min(50.0, float(xats_z @ np.array(l2["coef"]) + float(l2["intercept"]))))
                )
            )
        )
        p_r6_dyn = float(NORM.cdf((m6 - thresh_home) / sig_dyn))
        p_res = float(NORM.cdf(res_pred / sig_dyn))
        p_v13_home = (
            float(ew["p_ridge_6_dyn"]) * p_r6_dyn
            + float(ew["ats_res_ridge"]) * p_res
            + float(ew["ats_l2_c02"]) * p_cls
        )
        out[eid] = {
            "p_v13_home": p_v13_home,
            "p_res_home": p_res,
            "m6": m6,
            "mF": mF,
            "p_blend": p_blend,
            "res_pred_home_edge": res_pred,
            "sig_dyn": sig_dyn,
            "inj_cov": f"{int(h_inj_ok)}/{int(a_inj_ok)}",
        }
    return out


def _collect_pretip_ml_and_spread(
    target_day: str,
    events: list[dict[str, Any]],
    rt_root: Path,
    client: ESPNClient,
    now: Any,
) -> tuple[list[Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run ML & Spread collectors using `min(now, tip - 60s)` per event so settled slates use exact pre-tip data."""
    v13_by_id: dict[str, Any] = {}
    v5_by_id: dict[str, Any] = {}
    anchor_by_id: dict[str, dict[str, Any]] = {}
    as_of_by_id: dict[str, Any] = {}

    by_obs: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for ev in events:
        tip = parse_utc(str(ev["date"]))
        obs = now if tip > now else tip - timedelta(seconds=60)
        as_of_by_id[str(ev["id"])] = obs
        by_obs[obs].append(ev)

    store = FeatureStore(REPO / "data")
    for obs in sorted(by_obs):
        c13, _, _ = build_nba_ml_v13_slate(game_date=target_day, client=client, observed_at=obs)
        for c in c13:
            if c.event_id not in v13_by_id:
                v13_by_id[c.event_id] = c
        c5, _, _ = build_learned_moneyline_slate(
            sport="nba",
            game_date=target_day,
            store=store,
            client=client,
            artifact_path=V5_ART,
            observed_at=obs,
            minimum_team_history_games=10,
        )
        for c in c5:
            if c.event_id not in v5_by_id:
                v5_by_id[c.event_id] = c
        with patch("model_prediction.cli.forecast.utc_now", return_value=obs):
            res_sp = _forecast_nba_spread_slate(rt_root, target_day, client)
        for entry in res_sp.get("anchor_v10_inputs") or []:
            eid = str(entry["event_id"])
            if eid not in anchor_by_id:
                anchor_by_id[eid] = entry

    ordered_eids = [str(ev["id"]) for ev in events]
    v13_list = [v13_by_id[eid] for eid in ordered_eids if eid in v13_by_id]
    anchor_list = [anchor_by_id[eid] for eid in ordered_eids if eid in anchor_by_id]
    return v13_list, v5_by_id, anchor_list, as_of_by_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare old vs new NBA ML & Spread models today.")
    parser.add_argument("--date", default="2026-12-13", help="Target ET date (YYYY-MM-DD).")
    args = parser.parse_args()
    target_day = args.date

    rt_root = RuntimePaths.resolve(repo_root=REPO).runtime_root
    client = ESPNClient()
    now = utc_now()
    events = list(client.scoreboard("NBA", target_day).get("events", []))
    events_by_id = {str(e["id"]): e for e in events}
    outcomes_by_id = {str(e["id"]): _extract_event_outcome(e) for e in events}

    # --- 1. Collect pre-tip ML & Spread inputs ---
    c_v13, v5_by_id, anchor_inputs, as_of_by_id = _collect_pretip_ml_and_spread(
        target_day, events, rt_root, client, now
    )

    ml_rows: list[dict[str, Any]] = []
    for c in c_v13:
        q = match_executable_quote(rt_root, "nba", target_day, c)
        if q is None:
            continue
        rec = q["_archive_record"]
        # In PM snapshot `q["side"]` is explicitly matched to `c.selection` ("away" vs "home")
        long_is_away = (q["side"] == "long") if c.selection == "away" else (q["side"] != "long")
        ask_a = float(rec["long"]["ask"] if long_is_away else rec["short"]["ask"])
        ask_h = float(rec["short"]["ask"] if long_is_away else rec["long"]["ask"])
        mid_h = float(rec["short"]["midpoint"] if long_is_away else rec["long"]["midpoint"])

        v5_c = v5_by_id.get(c.event_id)
        p13_h = float(c.home_probability)
        p5_h = float(v5_c.home_probability) if v5_c is not None else 0.5
        ev13 = _best_ev_side(p13_h, ask_h, ask_a)
        ev5 = _best_ev_side(p5_h, ask_h, ask_a)
        outc = outcomes_by_id[c.event_id]
        if outc["completed"]:
            hs, as_ = int(outc["home_score"]), int(outc["away_score"])
            win_side = "home" if hs > as_ else "away"
            for ev_d in (ev5, ev13):
                mk, pnl = _grade_trade(ev_d["side"], ev_d["ask"], hs, as_, threshold_home=0.0)
                ev_d["mark"], ev_d["net_pnl"] = mk, pnl
            maj13_won = ((p13_h >= 0.5) and (win_side == "home")) or ((p13_h < 0.5) and (win_side == "away"))
            maj5_won = ((p5_h >= 0.5) and (win_side == "home")) or ((p5_h < 0.5) and (win_side == "away"))
        else:
            win_side, maj13_won, maj5_won = None, None, None
        ml_rows.append(
            {
                "event_id": c.event_id,
                "tip": str(c.event_start_utc),
                "away": c.away_team,
                "home": c.home_team,
                "ask_a": ask_a,
                "ask_h": ask_h,
                "mid_h": mid_h,
                "p5_h": p5_h,
                "p13_h": p13_h,
                "ev5": ev5,
                "ev13": ev13,
                "outcome": outc,
                "win_side": win_side,
                "maj5_won": maj5_won,
                "maj13_won": maj13_won,
                "paper_buy_v13": 0.015 <= ev13["raw_edge"] < 0.25,
                "old_paper_5pct": 0.05 <= ev13["raw_edge"] < 0.25,
            }
        )

    # --- 2. SPREAD: nba-spread-v13 (new) & ATS_Res_Ridge vs nba-anchor-v12-spread (old) & v10_avail ---
    art_v12 = _load_verified(SERVING_ARTIFACTS["nba-anchor-v12-spread"])
    params_v12 = AnchorParams.from_artifact(art_v12)
    sigmas = {"spread": params_v12.markets["spread"].sigma}
    consensus, _ = _consensus_quotes(
        rt_root,
        {target_day, (date.fromisoformat(target_day) + timedelta(days=1)).isoformat()},
        sigmas,
    )
    mids, _ = _polymarket_mid_quotes(anchor_inputs, sigmas)
    source = FallbackAnchorSource(
        [CapturedAnchorSource(consensus, max_age=ANCHOR_MAX_AGE), CapturedAnchorSource(mids)]
    )
    sp13 = _score_spread_v13_today(target_day, anchor_inputs, events_by_id, rt_root, now)

    sp_rows: list[dict[str, Any]] = []
    for e in anchor_inputs:
        eid = str(e["event_id"])
        asks = e["asks"]
        ask_a, ask_h = float(asks["away"]), float(asks["home"])
        mid_h = float(e["mids"]["home"])
        line_away = float(e["contract_line"])
        line_home = -line_away
        calls = price_game(
            eid,
            {"spread": e["model_mean"]},
            {"spread": ContractQuote(line=line_away, asks=asks)},
            source,
            params_v12,
            decision_time=as_of_by_id.get(eid, now),
            serving=True,
        )
        c12 = calls[0]
        ev12 = {
            "side": c12.side,
            "p_sel": float(c12.probability),
            "ask": float(c12.ask),
            "raw_edge": float(c12.probability - round(float(c12.ask), 2)),
            "net_edge": float(c12.edge),
            "anchor_src": c12.anchor_source,
        }
        p_v10_h = float(NORM.cdf((float(e["model_mean"]) - line_away) / 13.542))
        ev10 = _best_ev_side(p_v10_h, ask_h, ask_a)
        r13 = sp13[eid]
        ev13 = _best_ev_side(r13["p_v13_home"], ask_h, ask_a)
        ev_res = _best_ev_side(r13["p_res_home"], ask_h, ask_a)
        outc = outcomes_by_id[eid]
        if outc["completed"]:
            hs, as_ = int(outc["home_score"]), int(outc["away_score"])
            margin = hs - as_
            ats_side = "home" if margin > line_away else ("away" if margin < line_away else "push")
            for ev_d in (ev12, ev10, ev13, ev_res):
                mk, pnl = _grade_trade(ev_d["side"], ev_d["ask"], hs, as_, threshold_home=line_away)
                ev_d["mark"], ev_d["net_pnl"] = mk, pnl
        else:
            ats_side = None
        sp_rows.append(
            {
                "event_id": eid,
                "tip": str(e["event_start_utc"]),
                "away": str(e["away_team"]),
                "home": str(e["home_team"]),
                "line_away": line_away,
                "line_home": line_home,
                "ask_a": ask_a,
                "ask_h": ask_h,
                "mid_h": mid_h,
                "v10_mean_home": float(e["model_mean"]),
                "v13_blend_home": float(r13["p_blend"]),
                "v13_sig": float(r13["sig_dyn"]),
                "inj_cov": r13["inj_cov"],
                "ev12": ev12,
                "ev10": ev10,
                "ev13": ev13,
                "ev_res": ev_res,
                "outcome": outc,
                "ats_side": ats_side,
            }
        )

    def _lbl_ml(game: dict[str, Any], side: str) -> str:
        return game["home"].split()[-1] if side == "home" else game["away"].split()[-1]

    def _lbl_sp(game: dict[str, Any], side: str) -> str:
        if side == "home":
            return f"{game['home'].split()[-1]} ({game['line_home']:+.1f})"
        return f"{game['away'].split()[-1]} ({game['line_away']:+.1f})"

    def _ml_res_col(game: dict[str, Any]) -> str:
        oc = game["outcome"]
        if not oc["completed"]:
            return f"Pending ({oc['tip_et']})"
        win_lbl = _lbl_ml(game, str(game["win_side"]))
        return f"{oc['away_score']}-{oc['home_score']} (**{win_lbl} W**)"

    def _sp_res_col(game: dict[str, Any]) -> str:
        oc = game["outcome"]
        if not oc["completed"]:
            return f"Pending ({oc['tip_et']})"
        m = int(oc["home_score"]) - int(oc["away_score"])
        ats = str(game["ats_side"])
        ats_lbl = "PUSH" if ats == "push" else _lbl_sp(game, ats)
        return f"{oc['away_score']}-{oc['home_score']} (`H{m:+d}` / **{ats_lbl}**)"

    def _res_tag(d: dict[str, Any]) -> str:
        if "mark" not in d:
            return ""
        return f", **{d['mark']} {d['net_pnl']:+.2f}U**"

    lines = [
        f"# NBA {target_day} Slate — Old vs New Model Comparison (ML & Spread)",
        "",
        f"Generated `{now.isoformat()}` | ML live champion routed `nba-ml-v13`: `{_nba_ml_v13_routed()}` | Paper ML floor `[1.5%, 25%)`",
        "Percentages (`%`) and cents (`¢`) ONLY. Net edge/P&L includes `6% * p * (1 - p)` taker fee at rounded limit price.",
        "",
        f"## 1. Moneyline (`n={len(ml_rows)}`): Old `v5` (`nba-elo-trend-lr-v5`) vs New `nba-ml-v13`",
        "",
        "| Matchup | Result (Winner) | Ask (A/H) | Old `v5` P(H) / Best-EV Pick | **New `nba-ml-v13` P(H) / Best-EV Pick** | Paper Buy (`[1.5%,25%)`) |",
        "|---|---|---|---|---|---|",
    ]
    for g in ml_rows:
        e5, e13 = g["ev5"], g["ev13"]
        tag = (
            "YES (NEW band)"
            if g["paper_buy_v13"] and not g["old_paper_5pct"]
            else ("YES" if g["paper_buy_v13"] else "NO")
        )
        lines.append(
            f"| {g['away']} @ {g['home']} | {_ml_res_col(g)} | {g['ask_a'] * 100:.0f}¢ / {g['ask_h'] * 100:.0f}¢ "
            f"| {g['p5_h'] * 100:.1f}% / {_lbl_ml(g, e5['side'])} @ {e5['ask'] * 100:.0f}¢ (net {e5['net_edge'] * 100:+.1f}%{_res_tag(e5)}) "
            f"| **{g['p13_h'] * 100:.1f}% / {_lbl_ml(g, e13['side'])} @ {e13['ask'] * 100:.0f}¢ (raw {e13['raw_edge'] * 100:+.1f}%, net {e13['net_edge'] * 100:+.1f}%{_res_tag(e13)})** "
            f"| **{tag}** |"
        )

    settled_ml = [g for g in ml_rows if g["outcome"]["completed"]]
    if settled_ml:

        def _ml_tot(key: str, filt: Any = None) -> str:
            sub = [g[key] for g in settled_ml if (filt is None or filt(g))]
            w = sum(1 for t in sub if t.get("mark") == "W")
            lo = sum(1 for t in sub if t.get("mark") == "L")
            net = sum(float(t.get("net_pnl", 0.0)) for t in sub)
            roi = (net / len(sub) * 100.0) if sub else 0.0
            return f"{w}-{lo} (`{net:+.2f}U`, `{roi:+.1f}%`)"

        m5_w = sum(1 for g in settled_ml if g["maj5_won"])
        m13_w = sum(1 for g in settled_ml if g["maj13_won"])
        lines += [
            "",
            f"- **ML Totals (`{len(settled_ml)}` settled):** Winner Accuracy `v5={m5_w}/{len(settled_ml)} ({m5_w / len(settled_ml) * 100:.1f}%)` vs **`nba-ml-v13={m13_w}/{len(settled_ml)} ({m13_w / len(settled_ml) * 100:.1f}%)`** | Best-EV: `v5` {_ml_tot('ev5')} vs **`nba-ml-v13` {_ml_tot('ev13')}** | Paper `[1.5%,25%)`: {_ml_tot('ev13', lambda g: g['paper_buy_v13'])}",
        ]

    lines += [
        "",
        f"## 2. Spread (`n={len(sp_rows)}`): Old `v12` (`nba-anchor-v12-spread`) vs `v10_avail` vs New `nba-spread-v13`",
        "",
        "| Matchup | Result (H-A / ATS Winner) | Spread (A / H) | Ask (A/H) | Proj (`v10` / `v13`) | Old `v12` Side | `v10_avail` Side | **`nba-spread-v13` Side** | `ATS_Res` Side |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for g in sp_rows:
        e12, e10, e13, eres = g["ev12"], g["ev10"], g["ev13"], g["ev_res"]
        lines.append(
            f"| {g['away']} @ {g['home']} | {_sp_res_col(g)} | {g['line_away']:+.1f} / {g['line_home']:+.1f} "
            f"| {g['ask_a'] * 100:.0f}¢ / {g['ask_h'] * 100:.0f}¢ "
            f"| {g['v10_mean_home']:+.1f} / {g['v13_blend_home']:+.1f} "
            f"| {_lbl_sp(g, e12['side'])} ({e12['p_sel'] * 100:.1f}%, net {e12['net_edge'] * 100:+.1f}%{_res_tag(e12)}) "
            f"| {_lbl_sp(g, e10['side'])} ({e10['p_sel'] * 100:.1f}%, net {e10['net_edge'] * 100:+.1f}%{_res_tag(e10)}) "
            f"| **{_lbl_sp(g, e13['side'])} ({e13['p_sel'] * 100:.1f}%, raw {e13['raw_edge'] * 100:+.1f}%, net {e13['net_edge'] * 100:+.1f}%{_res_tag(e13)})** "
            f"| {_lbl_sp(g, eres['side'])} ({eres['p_sel'] * 100:.1f}%, net {eres['net_edge'] * 100:+.1f}%{_res_tag(eres)}) |"
        )

    settled_sp = [g for g in sp_rows if g["outcome"]["completed"]]
    if settled_sp:

        def _sp_tot(key: str) -> str:
            sub = [g[key] for g in settled_sp]
            w = sum(1 for t in sub if t.get("mark") == "W")
            lo = sum(1 for t in sub if t.get("mark") == "L")
            net = sum(float(t.get("net_pnl", 0.0)) for t in sub)
            return f"{w}-{lo} (`{net:+.2f}U`, `{net / len(sub) * 100:+.1f}%`)"

        lines += [
            "",
            f"- **Spread Totals (`{len(settled_sp)}` settled):** `v12` {_sp_tot('ev12')} | `v10_avail` {_sp_tot('ev10')} | **`nba-spread-v13` {_sp_tot('ev13')}** | `ATS_Res_Ridge` {_sp_tot('ev_res')}",
        ]

    out_md = REPO / "outputs" / "nba" / f"TODAY_{target_day}_ML_SPREAD_COMPARISON.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved {out_md}")


if __name__ == "__main__":
    main()
