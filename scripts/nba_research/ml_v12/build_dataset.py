"""Build and cache unified PIT dataset for NBA Moneyline v12 research.

Strictly enforces date-level & timestamp-level PIT causality:
  - Team/Player/Matchup features on date `D` see ONLY completed games strictly `< D`.
  - Injury availability uses ONLY reports observed strictly before `decision_time(game)`.
  - Pure-basketball features (`row["pure"]`) contain ZERO market/odds/Polymarket inputs.
  - Benchmark & Market/Execution quotes (`row["market"]`) are stored cleanly apart for
    fair baseline comparisons and Tier-2 anchored/orderbook evaluation.

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/ml_v12/build_dataset.py
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from ladder_empirical_replay import fit_mean, history_shapes, ladder_rungs
from settled_common import attach, decision_book, load_sport
from spread_c9_c10.models import C9Params, fit_box_prior, project_team_c9
from tb_settled_replay import ask, finite, parse_utc
from total_v13.models import AdaptiveV13PlayerState

from ml_v12.features import (
    MLMatchupTracker,
    SequentialEloTracker,
    SequentialMarginTrendTracker,
    build_post_val_injury_index,
    extract_player_ml_features,
    iter_walk_multi,
)
from model_prediction.features.base import FeatureStore
from model_prediction.features.nba_player_ratings import (
    HOLDOUT_START,
    BoxPrior,
    InjuryReportIndex,
    MinutesModel,
    PlayerLayerState,
    RatingParams,
    decision_time,
    load_box_games,
)
from model_prediction.models.learned_market import LearnedMarketArtifact
from model_prediction.nba_v10_forward import _capture_boxes, _game_box, _schedule_after_holdout
from model_prediction.validation import build_walk_forward_rows

DATA = REPO / "data" / "research" / "nba_v10"
PLAYER_DIR = DATA / "player"
BOX_PATH = PLAYER_DIR / "box_games.jsonl"
INJ_PATH = PLAYER_DIR / "injury_index.jsonl"
CLOSING_PATH = DATA / "closing_lines" / "nba_closing_lines_2007_2026.jsonl"
OPEN_CLOSE_2526_PATH = DATA / "closing_lines" / "nba_open_close_2025_26.jsonl"
PLAYER_ARTIFACT = REPO / "config" / "models" / "research" / "nba-player-v10.json"
ANCHOR_V12_SPREAD_ARTIFACT = REPO / "config" / "models" / "nba-anchor-v12-spread.json"
RUNTIME_ROOT = Path("E:/model-prediction-runtime")
OUT_DIR = REPO / "outputs" / "nba" / "ml_v12"
STAGE3_CACHE_PATH = OUT_DIR / "stage3_rows_cache.pkl"
CACHE_PATH = OUT_DIR / "dataset_cache.pkl"

TRAIN_START = "2021-10-19"
VAL_START = "2025-11-03"
S27_START = "2026-10-20"
END_DATE_EXCL = "2026-12-06"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(raw) for raw in handle if raw.strip()]


def _signed_variant(
    st: PlayerLayerState, game: Any, proj_h: Any, proj_a: Any, rep_h: Any = None, rep_a: Any = None
) -> dict[str, Any]:
    if proj_h.reason is not None or proj_a.reason is not None:
        return {
            "reason": proj_h.reason or proj_a.reason,
            "s_diff": 0.0,
            "u_sum": 0.0,
            "u_diff": 0.0,
            "repl_sum": 0.0,
            "repl_diff": 0.0,
            "t_sum": 0.0,
        }
    s_diff = float(proj_h.strength - proj_a.strength)

    def _q_cnt(rep: Any) -> float:
        if not rep or not rep.players:
            return 0.0
        return float(
            sum(1 for _, st_val in rep.players if str(st_val).lower() in ("questionable", "doubtful"))
        )

    qh = _q_cnt(rep_h)
    qa = _q_cnt(rep_a)
    return {
        "reason": None,
        "s_diff": s_diff,
        "s_home": float(proj_h.strength),
        "s_away": float(proj_a.strength),
        "u_sum": qh + qa,
        "u_diff": qh - qa,
        "repl_sum": float(proj_h.replacement_minutes + proj_a.replacement_minutes),
        "repl_diff": float(proj_h.replacement_minutes - proj_a.replacement_minutes),
        "t_sum": float(proj_h.total_impact + proj_a.total_impact),
        "n_listed_out": int(len(rep_h.players) if (rep_h and rep_h.players) else 0)
        + int(len(rep_a.players) if (rep_a and rep_a.players) else 0),
    }


def _load_baselines() -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Exact replayed `nba-elo-trend-lr-v5`, `nba-elo-logit-v11`, and `nba-elo-topband-v5.1`."""
    store = FeatureStore(REPO / "data")
    la_v5 = LearnedMarketArtifact.load(REPO / "config" / "models" / "nba-elo-trend-lr-v5.json")
    la_v11 = LearnedMarketArtifact.load(REPO / "config" / "models" / "nba-elo-logit-v11.json")
    la_v51 = LearnedMarketArtifact.load(REPO / "config" / "models" / "nba-elo-topband-v5.1.json")

    def _prob(art: LearnedMarketArtifact, row: Any) -> float:
        names = art.raw["market_models"]["moneyline"]["feature_names"]
        return float(art.probability("moneyline", {n: getattr(row, n) for n in names}))

    v5_wf = build_walk_forward_rows(store, "nba")
    v11_wf = build_walk_forward_rows(
        store,
        "nba",
        elo_k=la_v11.raw["elo_k"],
        elo_home_advantage=la_v11.raw["home_advantage"],
        elo_offseason_regression=la_v11.raw["offseason_regression"],
    )
    p_v5 = {str(r.event_id): _prob(la_v5, r) for r in v5_wf}
    p_v51 = {str(r.event_id): _prob(la_v51, r) for r in v5_wf}
    p_v11 = {str(r.event_id): _prob(la_v11, r) for r in v11_wf}
    return p_v5, p_v11, p_v51


def _load_market_context() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load historical odds (Train/Val/Holdout26) and live 2026-27 PIT Polymarket + ESPN quotes."""
    hist_mkt: dict[str, dict[str, Any]] = {}
    for r in _read_jsonl(CLOSING_PATH):
        eid = str(r.get("event_id") or "")
        if not eid:
            continue
        hist_mkt[eid] = {
            "close_spread": -float(r["home_spread"]) if r.get("home_spread") is not None else None,
            "close_ml_prob": float(r["ml_devig_prob_home"])
            if r.get("ml_devig_prob_home") is not None
            else None,
            "close_total": float(r["total_line"]) if r.get("total_line") is not None else None,
        }
    for r in _read_jsonl(OPEN_CLOSE_2526_PATH):
        eid = str(r.get("event_id") or "")
        if not eid:
            continue
        rec = hist_mkt.setdefault(eid, {})
        if r.get("open_home_spread") is not None:
            rec["open_spread"] = -float(r["open_home_spread"])
        if r.get("open_home_win_prob") is not None:
            rec["open_ml_prob"] = float(r["open_home_win_prob"])
        if r.get("close_home_spread") is not None:
            rec["close_spread"] = -float(r["close_home_spread"])
        if r.get("close_home_win_prob") is not None:
            rec["close_ml_prob"] = float(r["close_home_win_prob"])
        if r.get("close_total") is not None:
            rec["close_total"] = float(r["close_total"])

    # Live 2026-27 PIT Polymarket ML, spread-ladder, T1->T2 drift, and ESPN live ML/spread
    games, snaps = load_sport(RUNTIME_ROOT, "nba")
    attach(games, snaps)
    surv = history_shapes()["spread"]

    espn_by_eid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    odds_dir = RUNTIME_ROOT / "odds" / "nba"
    if odds_dir.exists():
        for day_dir in sorted(odds_dir.glob("2026-*")):
            ep = day_dir / "espn_odds.jsonl"
            if not ep.exists():
                continue
            for raw in ep.open(encoding="utf-8"):
                if not raw.strip():
                    continue
                rec = json.loads(raw)
                eid = str(rec.get("event_id") or "")
                if eid:
                    espn_by_eid[eid].append(rec)

    live_mkt: dict[str, dict[str, Any]] = {}
    for eid, g in sorted(games.items(), key=lambda kv: kv[1]["tip"]):
        if not g["slug"]:
            continue
        book = decision_book(snaps[g["slug"]], g["tip"])
        ml = next(
            (r for r in book if r["market_type"] == "moneyline" and r.get("team") in (g["home"], g["away"])),
            None,
        )
        if ml is None:
            continue
        long_home = ml["team"] == g["home"]
        h_side = ml["long"] if long_home else ml["short"]
        a_side = ml["short"] if long_home else ml["long"]
        ha, aa = ask(h_side), ask(a_side)
        hb, ab = finite(h_side.get("bid")), finite(a_side.get("bid"))
        if ha is None or aa is None:
            continue
        h_mid = 0.5 * (ha + hb) if hb is not None else ha
        a_mid = 0.5 * (aa + ab) if ab is not None else aa
        pm_mid = h_mid / (h_mid + a_mid) if (h_mid + a_mid) > 0 else ha
        t2 = ml["_obs"]

        # T1 earlier snapshot (>= 3h before decision time) for Polymarket ML drift/momentum
        t1_cands = [
            r
            for r in snaps[g["slug"]]
            if r["market_type"] == "moneyline"
            and r.get("market_slug") == ml.get("market_slug")
            and r["_obs"] <= t2 - timedelta(hours=3)
            and r["_obs"] >= t2 - timedelta(hours=24)
        ]
        pm_t1_mid = None
        if t1_cands:
            t1_rec = max(t1_cands, key=lambda r: r["_obs"])
            ts = t1_rec["long"] if long_home else t1_rec["short"]
            tb, ta = finite(ts.get("bid")), ask(ts)
            if tb is not None and ta is not None:
                pm_t1_mid = 0.5 * (tb + ta)

        # Spread ladder implied win probability at decision_book (excluding ML!)
        rungs = [r for r in ladder_rungs(book, g, "spread") if r["trade"]]
        lad_mu = fit_mean(rungs, surv) if len(rungs) >= 2 else None
        lad_p_home = float(surv(-lad_mu)) if lad_mu is not None else None

        # PIT Live ESPN ML & Spread consensus strictly observed <= t2 and <= 90m old
        espn_recs = [
            r
            for r in espn_by_eid.get(eid, [])
            if r.get("observed_at_utc")
            and t2 - timedelta(minutes=90) <= parse_utc(r["observed_at_utc"]) <= t2
        ]
        p_espn_ml = None
        espn_spread = None
        espn_ml_books = 0
        if espn_recs:
            latest_e = max(espn_recs, key=lambda r: parse_utc(r["observed_at_utc"]))
            cons = latest_e.get("consensus") or {}
            em = cons.get("moneyline") or {}
            es = cons.get("spread") or {}
            if em.get("home") is not None:
                p_espn_ml = float(em["home"])
                espn_ml_books = int(em.get("n_books") or 1)
            if es.get("home_line") is not None:
                espn_spread = -float(es["home_line"])

        # Backfill/close ESPN spread for offline coverage diagnostic (marked non-PIT if no live ESPN)
        live_mkt[eid] = {
            "t2_utc": t2.isoformat(),
            "ha": float(ha),
            "aa": float(aa),
            "hb": float(hb) if hb is not None else None,
            "ab": float(ab) if ab is not None else None,
            "width": float(ha - hb) if hb is not None else None,
            "ask_size_h": finite(h_side.get("ask_size")),
            "ask_size_a": finite(a_side.get("ask_size")),
            "pm_mid": float(pm_mid),
            "pm_t1_mid": float(pm_t1_mid) if pm_t1_mid is not None else None,
            "pm_drift": float(pm_mid - pm_t1_mid) if pm_t1_mid is not None else None,
            "lad_mu": float(lad_mu) if lad_mu is not None else None,
            "lad_p_home": lad_p_home,
            "p_espn_ml": p_espn_ml,
            "espn_ml_books": espn_ml_books,
            "espn_spread": espn_spread,
        }
    return hist_mkt, live_mkt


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

    all_games = list(box_hist) + [_game_box(row, boxes_post.get(row["event_id"])) for row in sched_post]
    all_games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    print("=== Stage 2: Sequential Matchup, Warm MOV-Elo, & Margin Trends (2016..2026-12) ===", flush=True)
    matchup_tracker = MLMatchupTracker()
    elo_slow = SequentialEloTracker(k=10.0, home_advantage=90.0, offseason_regression=0.65)
    elo_fast = SequentialEloTracker(k=24.0, home_advantage=70.0, offseason_regression=0.35)
    elo_mid = SequentialEloTracker(k=16.0, home_advantage=75.0, offseason_regression=0.50)
    trend_tracker = SequentialMarginTrendTracker()

    by_day_all: dict[str, list[Any]] = defaultdict(list)
    for g in all_games:
        if g.date < END_DATE_EXCL:
            by_day_all[g.date].append(g)

    team_ctx: dict[str, dict[str, float]] = {}
    for day in sorted(by_day_all):
        elo_slow.begin_day(day)
        elo_fast.begin_day(day)
        elo_mid.begin_day(day)
        day_games = by_day_all[day]
        if day >= TRAIN_START:
            for g in day_games:
                p_s, l_s = elo_slow.pregame_features(g.home_name, g.away_name)
                _, l_f = elo_fast.pregame_features(g.home_name, g.away_name)
                _, l_m = elo_mid.pregame_features(g.home_name, g.away_name)
                mf = matchup_tracker.extract_ml_features(g)
                tf = trend_tracker.pregame_features(g.home_name, g.away_name, int(g.season_year))
                mf.update(tf)
                mf["warm_elo_slow_p"] = p_s
                mf["warm_elo_slow_logit"] = l_s
                mf["warm_elo_fast_logit"] = l_f
                mf["warm_elo_mid_logit"] = l_m
                mf["warm_elo_fast_minus_slow"] = l_f - l_s
                team_ctx[str(g.event_id)] = mf
        for g in day_games:
            elo_slow.update_game(g)
            elo_fast.update_game(g)
            elo_mid.update_game(g)
            trend_tracker.update_game(g)
            matchup_tracker.advance_game(g)

    print("=== Stage 3: Fit BoxPriors on Train (< 2025-11-03) & Walk Player + C9 States ===", flush=True)
    train_box_games = [g for g in box_hist if g.date < VAL_START]
    prior_365 = BoxPrior.from_dict(artifact["box_prior"]["365"])
    prior_c10 = fit_box_prior(
        train_box_games, 1095.0, minutes_model, fringe_rates, 400.0, "2017-10-01", VAL_START
    )
    prior_180 = fit_box_prior(
        train_box_games, 180.0, minutes_model, fringe_rates, 250.0, "2017-10-01", VAL_START
    )
    prior_90 = fit_box_prior(
        train_box_games, 90.0, minutes_model, fringe_rates, 250.0, "2017-10-01", VAL_START
    )

    def _make_states() -> tuple[
        AdaptiveV13PlayerState, PlayerLayerState, AdaptiveV13PlayerState, AdaptiveV13PlayerState
    ]:
        st_365 = AdaptiveV13PlayerState(
            RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
            prior_365,
            minutes_model,
            fringe_rates=fringe_rates,
            pace_decay=0.90,
            isolate_pace_by_season=False,
        )
        st_c10 = PlayerLayerState(
            RatingParams(1095.0, (30.0,), (30.0,), prior_minutes=400.0),
            prior_c10,
            minutes_model,
            fringe_rates=fringe_rates,
        )
        st_180 = AdaptiveV13PlayerState(
            RatingParams(180.0, (30.0,), (45.0,), prior_minutes=250.0),
            prior_180,
            minutes_model,
            fringe_rates=fringe_rates,
            pace_decay=0.82,
            isolate_pace_by_season=True,
        )
        st_90 = AdaptiveV13PlayerState(
            RatingParams(90.0, (30.0,), (45.0,), prior_minutes=250.0),
            prior_90,
            minutes_model,
            fringe_rates=fringe_rates,
            pace_decay=0.78,
            isolate_pace_by_season=True,
        )
        return st_365, st_c10, st_180, st_90

    rows: list[dict[str, Any]] = []
    st365, stc10, st180, st90 = _make_states()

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

            ex_h = st365.project_team(g.home_id, g.season_year)
            ex_a = st365.project_team(g.away_id, g.season_year)
            v_ex = _signed_variant(st365, g, ex_h, ex_a)

            p365_h = st365.project_team(g.home_id, g.season_year, rep_h) if cov else ex_h
            p365_a = st365.project_team(g.away_id, g.season_year, rep_a) if cov else ex_a
            v365 = _signed_variant(st365, g, p365_h, p365_a, rep_h, rep_a)

            pc9_h = project_team_c9(st365, g.home_id, g.season_year, rep_h if cov else None, c9_params)
            pc9_a = project_team_c9(st365, g.away_id, g.season_year, rep_a if cov else None, c9_params)
            vc9 = _signed_variant(st365, g, pc9_h, pc9_a, rep_h, rep_a)

            pc10_h = (
                stc10.project_team(g.home_id, g.season_year, rep_h)
                if cov
                else stc10.project_team(g.home_id, g.season_year)
            )
            pc10_a = (
                stc10.project_team(g.away_id, g.season_year, rep_a)
                if cov
                else stc10.project_team(g.away_id, g.season_year)
            )
            vc10 = _signed_variant(stc10, g, pc10_h, pc10_a, rep_h, rep_a)

            p180_h = (
                st180.project_team(g.home_id, g.season_year, rep_h)
                if cov
                else st180.project_team(g.home_id, g.season_year)
            )
            p180_a = (
                st180.project_team(g.away_id, g.season_year, rep_a)
                if cov
                else st180.project_team(g.away_id, g.season_year)
            )
            v180 = _signed_variant(st180, g, p180_h, p180_a, rep_h, rep_a)

            p90_h = (
                st90.project_team(g.home_id, g.season_year, rep_h)
                if cov
                else st90.project_team(g.home_id, g.season_year)
            )
            p90_a = (
                st90.project_team(g.away_id, g.season_year, rep_a)
                if cov
                else st90.project_team(g.away_id, g.season_year)
            )
            v90 = _signed_variant(st90, g, p90_h, p90_a, rep_h, rep_a)

            inj_usable = cov and (v365["reason"] is None)
            m_v10 = v365["s_diff"] if v365["reason"] is None else v_ex["s_diff"]
            m_c9 = vc9["s_diff"] if vc9["reason"] is None else m_v10
            m_c10 = vc10["s_diff"] if vc10["reason"] is None else m_v10
            m_180 = v180["s_diff"] if v180["reason"] is None else m_v10
            m_90 = v90["s_diff"] if v90["reason"] is None else m_v10
            m_ex = v_ex["s_diff"]

            px = extract_player_ml_features(st365, g, pc9_h, pc9_a)
            pure = dict(team_ctx[eid])
            pure.update(px)
            pure.update(
                {
                    "m_exavail": float(m_ex),
                    "m_v10": float(m_v10),
                    "m_c9": float(m_c9),
                    "m_c10": float(m_c10),
                    "m_iso180": float(m_180),
                    "m_iso90": float(m_90),
                    "inj_delta_m": float(m_v10 - m_ex),
                    "inj_delta_abs": float(abs(m_v10) - abs(m_ex)),
                    "c9_shift_m": float(m_c9 - m_v10),
                    "m_90_minus_365": float(m_90 - m_v10),
                    "m_180_minus_1095": float(m_180 - m_c10),
                    "u_sum": float(vc9["u_sum"] if vc9["reason"] is None else v365["u_sum"]),
                    "u_diff": float(vc9["u_diff"] if vc9["reason"] is None else v365["u_diff"]),
                    "repl_sum": float(vc9["repl_sum"] if vc9["reason"] is None else v365["repl_sum"]),
                    "repl_diff": float(vc9["repl_diff"] if vc9["reason"] is None else v365["repl_diff"]),
                    "p_tot_sum": float(v365["t_sum"] if v365["reason"] is None else v_ex["t_sum"]),
                    "inj_covered": 1.0 if inj_usable else 0.0,
                    "player_usable": 1.0 if v_ex["reason"] is None else 0.0,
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

    iter_walk_multi(
        all_games, (st365, stc10, st180, st90), start=TRAIN_START, end=END_DATE_EXCL, on_day=_on_day
    )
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

    print(
        f"=== Stage 4: Attach served baselines (v5/v11/v5.1) & market context ({len(rows)} rows) ===",
        flush=True,
    )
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

    # Partition summary
    splits = {
        "train": [r for r in rows if r["date"] < VAL_START],
        "val": [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START],
        "holdout26": [r for r in rows if HOLDOUT_START <= r["date"] < S27_START],
        "s27": [r for r in rows if r["date"] >= S27_START],
    }
    for k, grp in splits.items():
        cov_b = sum(1 for r in grp if r["baselines"]["v5"] is not None)
        cov_i = sum(1 for r in grp if r["pure"]["inj_covered"] > 0.5)
        cov_p = sum(1 for r in grp if r["pure"]["player_usable"] > 0.5)
        cov_lm = sum(1 for r in grp if r["market"]["live"].get("ha") is not None)
        print(
            f"  split={k:10s} n={len(grp):4d} player={cov_p:4d} inj={cov_i:4d} v5_cov={cov_b:4d} pm_ml={cov_lm:3d}"
        )

    payload = {"rows": rows, "splits": {k: len(v) for k, v in splits.items()}}
    with CACHE_PATH.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved dataset cache -> {CACHE_PATH} ({CACHE_PATH.stat().st_size / 1e6:.2f} MB)", flush=True)
    return payload


if __name__ == "__main__":
    build_cache()
