"""Build expanded 2018-2026 PIT dataset cache for NBA Moneyline v13 research.

Improvements over `ml_v12/build_dataset.py`:
  - Expanded training span (`2018-10-16 .. < 2025-11-03`, ~9,000+ games) while keeping
    Elo/Matchup/Arena warmed since `2016-10-25`.
  - Uses `MLPlayerState` (boxed-only `ROSTER_WINDOW`) fixing all `NO_CALL_ROSTER_THIN`
    open-night zeros after unboxed playoff games, plus `roster_continuity` tracking.
  - Adds Haversine flight miles, West->East jet lag, homestands, and Home/Away venue splits.
  - Decomposes skill-specific injury shocks (`pts`, `ast`, `stl+blk`, `ts`) and keeps
    single-team injury availability when the opponent's report is missing (`asymmetric` fallback).

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/ml_v13/build_dataset.py
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from ml_v12.build_dataset import _load_baselines, _load_market_context
from ml_v12.features import (
    SequentialEloTracker,
    SequentialMarginTrendTracker,
    build_post_val_injury_index,
    iter_walk_multi,
)
from spread_c9_c10.models import C9Params, fit_box_prior, project_team_c9

from ml_v13.features import (
    NBA_ARENAS,
    ArenaTravelTracker,
    MLPlayerState,
    MLV13MatchupTracker,
    extract_skill_injury_deltas,
)
from model_prediction.features.nba_player_ratings import (
    HOLDOUT_START,
    BoxPrior,
    InjuryReportIndex,
    MinutesModel,
    RatingParams,
    decision_time,
    load_box_games,
)
from model_prediction.nba_v10_forward import _capture_boxes, _game_box, _schedule_after_holdout

DATA = REPO / "data" / "research" / "nba_v10"
PLAYER_DIR = DATA / "player"
BOX_PATH = PLAYER_DIR / "box_games.jsonl"
INJ_PATH = PLAYER_DIR / "injury_index.jsonl"
PLAYER_ARTIFACT = REPO / "config" / "models" / "research" / "nba-player-v10.json"
RUNTIME_ROOT = Path("E:/model-prediction-runtime")
OUT_DIR = REPO / "outputs" / "nba" / "ml_v13"
STAGE3_CACHE_PATH = OUT_DIR / "stage3_rows_cache.pkl"
CACHE_PATH = OUT_DIR / "dataset_cache.pkl"

TRAIN_START = "2018-10-16"
VAL_START = "2025-11-03"
S27_START = "2026-10-20"
END_DATE_EXCL = "2026-12-06"


def _team_proj_or_fallback(
    st: MLPlayerState,
    team_id: str,
    season_year: int,
    rep: Any | None,
    c9_params: C9Params | None = None,
) -> tuple[Any, bool]:
    """Return `(TeamProjection, used_rep)` with clean asymmetric exavail fallback if report failed."""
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


def _build_stage3_rows() -> list[dict[str, Any]]:
    artifact = json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8"))
    minutes_model = MinutesModel.from_dict(artifact["minutes_model"])
    fringe_rates = [float(x) for x in artifact["box_prior"]["365"]["fringe_rates"]]
    c9_params = C9Params(
        rot_weight=1.0,
        starter_weight=0.7,
        deep_weight=0.7,
        max_upscale=1.65,
        max_player_min=39.0,
        replacement_scale=1.0,
    )

    print("=== Stage 1: Load games, box scores, and PIT injury indexes ===", flush=True)
    box_hist = load_box_games(BOX_PATH)
    inj_hist = InjuryReportIndex.from_jsonl(INJ_PATH)
    sched_post = _schedule_after_holdout(REPO / "data", END_DATE_EXCL)
    boxes_post = _capture_boxes(REPO / "data", RUNTIME_ROOT / "research" / "nba_v10_forward", sched_post)
    inj_post = build_post_val_injury_index(
        DATA / "injury_reports" / "rows",
        RUNTIME_ROOT / "injury_reports" / "nba",
        start_date=HOLDOUT_START,
        end_date_exclusive=END_DATE_EXCL,
    )

    raw_games = list(box_hist) + [_game_box(row, boxes_post.get(row["event_id"])) for row in sched_post]
    # Keep strictly NBA franchise matchups (reg + post + playin)
    all_games = [
        g
        for g in raw_games
        if g.date < END_DATE_EXCL
        and g.season_type != "preseason"
        and g.home_name in NBA_ARENAS
        and g.away_name in NBA_ARENAS
    ]
    all_games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    print(
        "=== Stage 2: Sequential Matchup, Travel/Venue Split, Warm Elo, & Margin Trends (2016..2026-12) ===",
        flush=True,
    )
    matchup_tracker = MLV13MatchupTracker()
    travel_tracker = ArenaTravelTracker(split_halflife=18.0)
    elo_slow = SequentialEloTracker(k=10.0, home_advantage=90.0, offseason_regression=0.65)
    elo_mid = SequentialEloTracker(k=16.0, home_advantage=75.0, offseason_regression=0.50)
    elo_fast = SequentialEloTracker(k=24.0, home_advantage=70.0, offseason_regression=0.35)
    trend_tracker = SequentialMarginTrendTracker()

    by_day_all: dict[str, list[Any]] = defaultdict(list)
    for g in all_games:
        by_day_all[g.date].append(g)

    team_ctx: dict[str, dict[str, float]] = {}
    for day in sorted(by_day_all):
        elo_slow.begin_day(day)
        elo_mid.begin_day(day)
        elo_fast.begin_day(day)
        day_games = by_day_all[day]
        if day >= TRAIN_START:
            for g in day_games:
                p_s, l_s = elo_slow.pregame_features(g.home_name, g.away_name)
                _, l_m = elo_mid.pregame_features(g.home_name, g.away_name)
                _, l_f = elo_fast.pregame_features(g.home_name, g.away_name)
                mf = matchup_tracker.extract_v13_features(g)
                tf = trend_tracker.pregame_features(g.home_name, g.away_name, int(g.season_year))
                tv = travel_tracker.pregame_features(g, mf["rest_h"], mf["rest_a"])
                mf.update(tf)
                mf.update(tv)
                mf["warm_elo_slow_p"] = p_s
                mf["warm_elo_slow_logit"] = l_s
                mf["warm_elo_mid_logit"] = l_m
                mf["warm_elo_fast_logit"] = l_f
                mf["warm_elo_fast_minus_slow"] = l_f - l_s
                # Pythag/efficiency vs Elo luck discrepancy (positive => efficiency likes home more than W-L Elo)
                mf["pythag_minus_elo_diff"] = mf["adj_margin_s"] - (l_m * 6.0)
                team_ctx[str(g.event_id)] = mf
        for g in day_games:
            elo_slow.update_game(g)
            elo_mid.update_game(g)
            elo_fast.update_game(g)
            trend_tracker.update_game(g)
            travel_tracker.update_game(g)
            matchup_tracker.advance_game(g)

    print(
        "=== Stage 3: Fit BoxPriors (< 2025-11-03) & Walk Fixed MLPlayerState (`v10/c9`, `c10`, `iso90`) ===",
        flush=True,
    )
    train_box_games = [g for g in box_hist if g.date < VAL_START]
    prior_365 = BoxPrior.from_dict(artifact["box_prior"]["365"])
    prior_c10 = fit_box_prior(
        train_box_games, 1095.0, minutes_model, fringe_rates, 400.0, "2017-10-01", VAL_START
    )
    prior_90 = fit_box_prior(
        train_box_games, 90.0, minutes_model, fringe_rates, 250.0, "2017-10-01", VAL_START
    )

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

    rows: list[dict[str, Any]] = []

    def _on_day(day: str, day_games: list[Any]) -> None:
        inj_idx = inj_hist if day < HOLDOUT_START else inj_post
        cov = inj_idx.covers(day)
        for g in day_games:
            eid = str(g.event_id)
            if eid not in team_ctx:
                continue
            if g.home_score is None or g.away_score is None or g.home_score == g.away_score:
                continue
            when = decision_time(g)
            rep_h = inj_idx.team_report(day, g.away_name, g.home_name, g.home_name, when) if cov else None
            rep_a = inj_idx.team_report(day, g.away_name, g.home_name, g.away_name, when) if cov else None

            # Base exavail + asymmetric partial injury fallback
            ex_h = st365.project_team(g.home_id, g.season_year)
            ex_a = st365.project_team(g.away_id, g.season_year)
            p365_h, h_inj_ok = _team_proj_or_fallback(st365, g.home_id, g.season_year, rep_h)
            p365_a, a_inj_ok = _team_proj_or_fallback(st365, g.away_id, g.season_year, rep_a)
            pc9_h, _ = _team_proj_or_fallback(st365, g.home_id, g.season_year, rep_h, c9_params=c9_params)
            pc9_a, _ = _team_proj_or_fallback(st365, g.away_id, g.season_year, rep_a, c9_params=c9_params)
            pc10_h, _ = _team_proj_or_fallback(stc10, g.home_id, g.season_year, rep_h, c9_params=c9_params)
            pc10_a, _ = _team_proj_or_fallback(stc10, g.away_id, g.season_year, rep_a, c9_params=c9_params)
            p90_h, _ = _team_proj_or_fallback(st90, g.home_id, g.season_year, rep_h, c9_params=c9_params)
            p90_a, _ = _team_proj_or_fallback(st90, g.away_id, g.season_year, rep_a, c9_params=c9_params)

            # Elo fallback equivalent in case one side truly has zero historical box candidates
            tc = team_ctx[eid]
            elo_margin_fb = float(tc["warm_elo_mid_logit"] * 6.5)

            pl_ok = (p365_h.reason is None) and (p365_a.reason is None)
            m_ex = (
                float(ex_h.strength - ex_a.strength)
                if (ex_h.reason is None and ex_a.reason is None)
                else elo_margin_fb
            )
            m_v10 = float(p365_h.strength - p365_a.strength) if pl_ok else elo_margin_fb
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

            # Questionable / Doubtful GTD uncertainty count (for heteroskedastic variance)
            def _q_cnt(rep: Any) -> float:
                if not rep or not rep.players:
                    return 0.0
                return float(
                    sum(1 for _, sv in rep.players if str(sv).lower() in ("questionable", "doubtful"))
                )

            u_h = _q_cnt(rep_h) if h_inj_ok else 0.0
            u_a = _q_cnt(rep_a) if a_inj_ok else 0.0
            repl_sum = float(pc9_h.replacement_minutes + pc9_a.replacement_minutes) if pl_ok else 0.0
            repl_diff = float(pc9_h.replacement_minutes - pc9_a.replacement_minutes) if pl_ok else 0.0

            # Skill-specific injury availability losses
            skills = extract_skill_injury_deltas(st365, g, ex_h, ex_a, pc9_h, pc9_a)

            # Roster continuity & season gating (`0` on opening day, `1` when rotation stabilizes)
            cont_h = st365.roster_continuity(
                g.home_id, int(g.season_year), pc9_h.minutes if pc9_h.reason is None else None
            )
            cont_a = st365.roster_continuity(
                g.away_id, int(g.season_year), pc9_a.minutes if pc9_a.reason is None else None
            )
            cont_min = min(cont_h, cont_a)
            sea_w = min(1.0, tc["sea_games_min"] / 12.0)

            pure = dict(tc)
            pure.update(skills)
            pure.update(
                {
                    "m_exavail": m_ex,
                    "m_v10": m_v10,
                    "m_c9": m_c9,
                    "m_c10": m_c10,
                    "m_90": m_90,
                    "m_c9_pace": m_c9 * (tc["pace_mean_f"] / 99.0),
                    "inj_delta_m": m_c9 - m_ex,
                    "c9_shift_m": m_c9 - m_v10,
                    "m_90_minus_c10": m_90 - m_c10,
                    "u_sum": u_h + u_a,
                    "u_diff": u_h - u_a,
                    "repl_sum": repl_sum,
                    "repl_diff": repl_diff,
                    "cont_h": cont_h,
                    "cont_a": cont_a,
                    "cont_min": cont_min,
                    "sea_w": sea_w,
                    # Season-gated interactions: suppress early-season team-box noise, lean on Elo+roster continuity early
                    "adj_margin_f_gated": tc["adj_margin_f"] * sea_w,
                    "adj_margin_sea_gated": tc["adj_margin_sea"] * sea_w,
                    "tm_hl5_gated": tc["tm_hl5_diff"] * sea_w,
                    "venue_split_gated": tc["venue_split_margin"] * max(0.25, sea_w),
                    "elo_early_boost": tc["warm_elo_mid_logit"] * (1.0 - sea_w),
                    "inj_cov_sides": 0.5 * (int(h_inj_ok) + int(a_inj_ok)),
                    "inj_covered": 1.0 if (h_inj_ok and a_inj_ok) else 0.0,
                    "player_usable": 1.0 if pl_ok else 0.0,
                }
            )
            margin = float(g.home_score - g.away_score)
            rows.append(
                {
                    "event_id": eid,
                    "date": day,
                    "start_utc": g.start_utc,
                    "season_year": int(g.season_year),
                    "season_type": g.season_type,
                    "is_playoff": bool(g.playoff),
                    "home_team": g.home_name,
                    "away_team": g.away_name,
                    "home_score": int(g.home_score),
                    "away_score": int(g.away_score),
                    "margin": margin,
                    "y": 1 if margin > 0 else 0,
                    "pure": pure,
                }
            )

    iter_walk_multi(all_games, (st365, stc10, st90), start=TRAIN_START, end=END_DATE_EXCL, on_day=_on_day)
    return rows


def build_cache() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if STAGE3_CACHE_PATH.exists():
        print(f"Loading Stage 3 cache -> {STAGE3_CACHE_PATH}", flush=True)
        rows = pickle.loads(STAGE3_CACHE_PATH.read_bytes())
    else:
        rows = _build_stage3_rows()
        with STAGE3_CACHE_PATH.open("wb") as handle:
            pickle.dump(rows, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved Stage 3 cache -> {STAGE3_CACHE_PATH}", flush=True)

    print(f"=== Stage 4: Attach served baselines & market context ({len(rows)} rows) ===", flush=True)
    p_v5, p_v11, p_v51 = _load_baselines()
    hist_mkt, live_mkt = _load_market_context()
    for r in rows:
        eid = r["event_id"]
        r["baselines"] = {
            "v5": p_v5.get(eid),
            "v11": p_v11.get(eid),
            "v51": p_v51.get(eid),
        }
        r["market"] = {
            "hist": hist_mkt.get(eid, {}),
            "live": live_mkt.get(eid, {}),
        }

    splits = {
        "train": [r for r in rows if r["date"] < VAL_START],
        "val": [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START],
        "holdout26": [r for r in rows if HOLDOUT_START <= r["date"] < S27_START],
        "s27": [r for r in rows if r["date"] >= S27_START],
    }
    for k, grp in splits.items():
        cov_b = sum(1 for r in grp if r["baselines"]["v5"] is not None)
        cov_any_i = sum(1 for r in grp if r["pure"]["inj_cov_sides"] > 0.0)
        cov_p = sum(1 for r in grp if r["pure"]["player_usable"] > 0.5)
        cov_lm = sum(1 for r in grp if r["market"]["live"].get("ha") is not None)
        print(
            f"  split={k:10s} n={len(grp):4d} player_usable={cov_p:4d} inj_any={cov_any_i:4d} v5_cov={cov_b:4d} pm_ml={cov_lm:3d}"
        )

    payload = {"rows": rows, "splits": {k: len(v) for k, v in splits.items()}}
    with CACHE_PATH.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved v13 dataset cache -> {CACHE_PATH} ({CACHE_PATH.stat().st_size / 1e6:.2f} MB)", flush=True)
    return payload


if __name__ == "__main__":
    build_cache()
