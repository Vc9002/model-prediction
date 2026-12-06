"""NBA Total v12 study: train (< 2025-11-03), validation (2025-11-03..2026-02-22),
and same-game pre-freeze Polymarket replay (2026-10-21..2026-12-03, < 2026-12-04T00:00Z).

Usage:
    .venv/Scripts/python.exe scripts/nba_research/total_v12/run_study.py
    .venv/Scripts/python.exe scripts/nba_research/total_v12/run_study.py --skip-cv-grid
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from settled_common import attach, decision_book
from spread_c9_c10.models import (
    C9Params,
    _redistribute_minutes,
    _starter_rate,
    build_2026_27_injury_index,
    fit_box_prior,
    iter_walk_custom,
)
from tb_settled_replay import ask, finite, grade, load_games, load_snapshots, parse_utc, pnl

from model_prediction.domain import EASTERN
from model_prediction.features.base import FeatureStore
from model_prediction.features.nba_player_ratings import (
    HOLDOUT_START,
    BoxPrior,
    GameBox,
    InjuryReportIndex,
    MinutesModel,
    PlayerLayerState,
    RatingParams,
    decision_time,
    load_box_games,
    match_report,
)
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.nba_v91 import NBAStructuralV91Engine
from model_prediction.nba_v10_forward import _capture_boxes, _game_box, _schedule_after_holdout
from total_v12.models import (
    AdaptiveBaselinePlayerState,
    TotalModelFit,
    collect_walk_rows,
    date_cluster_lambda_ci,
    fit_total_linear,
    select_max_net_edge_side,
)

DATA = REPO / "data" / "research" / "nba_v10"
PLAYER_DIR = DATA / "player"
BOX_PATH = PLAYER_DIR / "box_games.jsonl"
INJ_PATH = PLAYER_DIR / "injury_index.jsonl"
CLOSING_PATH = DATA / "closing_lines" / "nba_closing_lines_2007_2026.jsonl"
HARNESS_V91_TOTAL = DATA / "harness" / "v91_total_final.jsonl"
ESPN_BACKFILL_PATH = DATA / "espn_odds" / "espn_lines.jsonl"
PLAYER_ARTIFACT = REPO / "config" / "models" / "research" / "nba-player-v10.json"
V91_TOTAL_ARTIFACT = REPO / "config" / "models" / "research" / "nba-total-margin-v9-1.json"
ANCHOR_V10_ARTIFACT = REPO / "config" / "models" / "nba-anchor-v10.json"
ANCHOR_V11_TOTAL_ARTIFACT = REPO / "config" / "models" / "research" / "nba-anchor-v11-total.json"
RUNTIME_ROOT = Path("E:/model-prediction-runtime")
OUT_DIR = REPO / "outputs" / "nba" / "total_v12"

MODEL_START = "2017-10-01"
CV_START = "2018-10-01"
INJ_TRAIN_START = "2021-10-01"
VAL_START = "2025-11-03"
V91_START = "2024-01-29"
S27_START = "2026-10-20"
FREEZE_CUTOFF_DATE = "2026-12-04"
FREEZE_CUTOFF_UTC = parse_utc("2026-12-04T00:00:00Z")
FEE_COEFF = 0.06
NORM = NormalDist()


def _norm_cdf(x: float) -> float:
    return NORM.cdf(x)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(raw) for raw in handle if raw.strip()]


def _load_closing_totals() -> dict[str, float]:
    out: dict[str, float] = {}
    for r in _read_jsonl(CLOSING_PATH):
        if r.get("total") is not None and r["date"] < HOLDOUT_START:
            out[str(r["event_id"])] = float(r["total"])
    return out


# --------------------------------------------------------------------------- Stage 1A: C10-Total CV


def fit_c10_total_on_train(
    games: Sequence[GameBox],
    minutes_model: MinutesModel,
    fringe_rates: Sequence[float],
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    """Grid search (half_life, prior_minutes, ridge_total, adaptive_baseline) strictly < VAL_START."""
    train_games = [g for g in games if g.date < VAL_START]
    ridges_t = (15.0, 30.0, 60.0, 120.0, 250.0)
    half_lives = (180.0, 365.0, 730.0, 1095.0)
    priors_cache: dict[tuple[float, float], BoxPrior] = {}

    def _get_prior(h: float, pm: float) -> BoxPrior:
        key = (h, pm)
        if key not in priors_cache:
            if pm == 250.0 and str(int(h)) in artifact["box_prior"]:
                priors_cache[key] = BoxPrior.from_dict(artifact["box_prior"][str(int(h))])
            else:
                priors_cache[key] = fit_box_prior(
                    train_games, h, minutes_model, fringe_rates, pm, MODEL_START, VAL_START
                )
        return priors_cache[key]

    def _eval_walk(h: float, pm: float, adaptive: bool = False) -> list[dict[str, Any]]:
        prior = _get_prior(h, pm)
        cls = AdaptiveBaselinePlayerState if adaptive else PlayerLayerState
        state = cls(
            RatingParams(h, (math.inf,), ridges_t, prior_minutes=pm),
            prior,
            minutes_model,
            fringe_rates=fringe_rates,
        )
        sse_eff = np.zeros(len(ridges_t))
        sse_pts = np.zeros(len(ridges_t))
        count = [0]

        def on_day(day: str, day_games: list[GameBox], st: PlayerLayerState) -> None:
            for g in day_games:
                poss = g.possessions()
                if not g.players or poss is None:
                    continue
                count[0] += 1
                actual_t = float(g.home_score + g.away_score)
                actual_eff = 100.0 * actual_t / poss
                poss_hat = st.pace_base + st.pace_dev(g.home_id) + st.pace_dev(g.away_id)
                for i in range(len(ridges_t)):
                    uh = st.oracle_strength(g, True, "t", i)
                    ua = st.oracle_strength(g, False, "t", i)
                    pred_eff = 2.0 * st.eff_base + prior.total_const + uh + ua
                    pred_pts = poss_hat * pred_eff / 100.0
                    sse_eff[i] += (actual_eff - pred_eff) ** 2
                    sse_pts[i] += (actual_t - pred_pts) ** 2

        iter_walk_custom(train_games, state, start=CV_START, end=VAL_START, on_day=on_day)
        n = count[0]
        return [
            {
                "half_life_days": h,
                "prior_minutes": pm,
                "ridge_total": r,
                "adaptive_baseline": adaptive,
                "n": n,
                "rmse_eff": float(math.sqrt(sse_eff[i] / n)),
                "rmse_pts": float(math.sqrt(sse_pts[i] / n)),
            }
            for i, r in enumerate(ridges_t)
        ]

    table: list[dict[str, Any]] = []
    for h in half_lives:
        rows = _eval_walk(h, 250.0, adaptive=False)
        table.extend(rows)
        best_h = min(rows, key=lambda x: x["rmse_pts"])
        print(
            f"[C10-Total stepA] h={h:.0f}, pm=250 -> best ridge={best_h['ridge_total']}, "
            f"rmse_eff={best_h['rmse_eff']:.4f}, rmse_pts={best_h['rmse_pts']:.4f}",
            flush=True,
        )

    best_step_a = min(table, key=lambda x: x["rmse_pts"])
    best_h_val = float(best_step_a["half_life_days"])

    for pm in (100.0, 450.0, 700.0):
        rows = _eval_walk(best_h_val, pm, adaptive=False)
        table.extend(rows)
        best_pm = min(rows, key=lambda x: x["rmse_pts"])
        print(
            f"[C10-Total stepB] h={best_h_val:.0f}, pm={pm:.0f} -> best ridge={best_pm['ridge_total']}, "
            f"rmse_pts={best_pm['rmse_pts']:.4f}",
            flush=True,
        )

    best_non_adapt = min(
        table, key=lambda r: (round(r["rmse_pts"], 6), -r["ridge_total"], -r["prior_minutes"])
    )
    # Also evaluate Adaptive B5 baseline at baseline (365/250) and at best non-adaptive (h, pm)
    adapt_base = _eval_walk(365.0, 250.0, adaptive=True)
    table.extend(adapt_base)
    if (float(best_non_adapt["half_life_days"]), float(best_non_adapt["prior_minutes"])) != (365.0, 250.0):
        adapt_best = _eval_walk(
            float(best_non_adapt["half_life_days"]),
            float(best_non_adapt["prior_minutes"]),
            adaptive=True,
        )
        table.extend(adapt_best)
    best_adapt = min([r for r in table if r["adaptive_baseline"]], key=lambda r: r["rmse_pts"])
    print(
        f"[C10-Total stepC] Adaptive B5 baseline best: h={best_adapt['half_life_days']:.0f}, "
        f"pm={best_adapt['prior_minutes']:.0f}, ridge={best_adapt['ridge_total']}, "
        f"rmse_pts={best_adapt['rmse_pts']:.4f}",
        flush=True,
    )

    baseline = next(
        r
        for r in table
        if not r["adaptive_baseline"]
        and r["half_life_days"] == 365.0
        and r["prior_minutes"] == 250.0
        and r["ridge_total"] == 30.0
    )
    best_overall = min(table, key=lambda r: (round(r["rmse_pts"], 6), -r["ridge_total"], -r["prior_minutes"]))
    return {
        "best_overall": best_overall,
        "best_non_adaptive": best_non_adapt,
        "best_adaptive": best_adapt,
        "baseline": baseline,
        "prior_best": _get_prior(
            float(best_overall["half_life_days"]), float(best_overall["prior_minutes"])
        ).to_dict(),
        "table": table,
    }


def fit_c9_total_on_train(
    games: Sequence[GameBox],
    injuries: InjuryReportIndex,
    minutes_model: MinutesModel,
    fringe_rates: Sequence[float],
    prior: BoxPrior,
    half_life_days: float,
    ridge_total: float,
    prior_minutes: float,
) -> dict[str, Any]:
    """Fit C9Params on train injury dates minimizing (U_h + U_a) vs oracle (U_oracle_h + U_oracle_a)."""
    train_games = [g for g in games if g.date < VAL_START]
    state = PlayerLayerState(
        RatingParams(half_life_days, (math.inf,), (ridge_total,), prior_minutes=prior_minutes),
        prior,
        minutes_model,
        fringe_rates=fringe_rates,
    )
    samples: list[dict[str, Any]] = []

    def on_day(day: str, day_games: list[GameBox], st: PlayerLayerState) -> None:
        if not injuries.covers(day):
            return
        for g in day_games:
            if not g.players:
                continue
            when = decision_time(g)
            side_data: list[dict[str, Any]] = []
            ok = True
            for home in (True, False):
                tid = g.home_id if home else g.away_id
                if st.team_status_reason(tid, g.season_year) is not None:
                    ok = False
                    break
                cands = st.candidates(tid, g.season_year)
                if sum(1 for c in cands if c.mpg > 0) < 5:
                    ok = False
                    break
                tname = g.home_name if home else g.away_name
                rep = injuries.team_report(day, g.away_name, g.home_name, tname, when)
                if rep.players is None:
                    ok = False
                    break
                matched, _ = match_report({c.player_id: c.name for c in cands}, rep.players)
                if matched is None:
                    ok = False
                    break
                mpg_map = {c.player_id: c.mpg for c in cands}
                p_play_map = {
                    c.player_id: minutes_model.play_probability(
                        matched.get(c.player_id, "unlisted"), c.bucket
                    )
                    for c in cands
                }
                sr_map = {c.player_id: _starter_rate(st, c.player_id) for c in cands}
                rat_map = {c.player_id: st.rating(c.player_id, "t", 0) for c in cands}
                v10_proj = st.project_team(tid, g.season_year, rep)
                side_data.append(
                    {
                        "mpg": mpg_map,
                        "p_play": p_play_map,
                        "sr": sr_map,
                        "rat": rat_map,
                        "repl_rat": st.replacement_rating("t"),
                        "v10_u": v10_proj.total_impact,
                        "oracle_u": st.oracle_strength(g, home, "t", 0),
                    }
                )
            if ok and len(side_data) == 2:
                samples.append({"h": side_data[0], "a": side_data[1]})

    iter_walk_custom(train_games, state, start=INJ_TRAIN_START, end=VAL_START, on_day=on_day)
    base_errs = [
        (s["h"]["v10_u"] + s["a"]["v10_u"]) - (s["h"]["oracle_u"] + s["a"]["oracle_u"]) for s in samples
    ]
    base_rmse = float(np.sqrt(np.mean(np.square(base_errs))))

    grid: list[C9Params] = []
    for rw in (1.0, 1.5, 2.0, 2.5):
        for sw in (0.7, 1.0, 1.3):
            for dw in (0.2, 0.4, 0.7):
                for mu in (1.25, 1.45, 1.65):
                    for rs in (0.85, 1.0):
                        grid.append(
                            C9Params(
                                rot_weight=rw,
                                starter_weight=sw,
                                deep_weight=dw,
                                max_upscale=mu,
                                max_player_min=39.0,
                                replacement_scale=rs,
                            )
                        )
    best_params = C9Params()
    best_rmse = math.inf
    for gp in grid:
        errs = []
        for s in samples:
            mh, rh = _redistribute_minutes(s["h"]["mpg"], s["h"]["p_play"], s["h"]["sr"], gp)
            ma, ra = _redistribute_minutes(s["a"]["mpg"], s["a"]["p_play"], s["a"]["sr"], gp)
            uh = sum(m / 48.0 * s["h"]["rat"][pid] for pid, m in mh.items()) + rh / 48.0 * s["h"]["repl_rat"]
            ua = sum(m / 48.0 * s["a"]["rat"][pid] for pid, m in ma.items()) + ra / 48.0 * s["a"]["repl_rat"]
            errs.append((uh + ua) - (s["h"]["oracle_u"] + s["a"]["oracle_u"]))
        rmse = float(np.sqrt(np.mean(np.square(errs))))
        if rmse < best_rmse:
            best_rmse = rmse
            best_params = gp

    print(
        f"[C9-Total fit] U_sum vs oracle RMSE: v10={base_rmse:.4f} -> c9_tot={best_rmse:.4f} | params={best_params.to_dict()}",
        flush=True,
    )
    return {
        "n_train_injury_games": len(samples),
        "baseline_usum_rmse_vs_oracle": base_rmse,
        "c9_usum_rmse_vs_oracle": best_rmse,
        "params": best_params.to_dict(),
    }


# --------------------------------------------------------------------------- Stage 1C: v9-1 PIT replay (< FREEZE)


def replay_v91_totals(start_date: str, end_date_exclusive: str) -> dict[str, dict[str, Any]]:
    """Run NBAStructuralV91Engine PIT day by day on FeatureStore and return event_id -> info."""
    store = FeatureStore(REPO / "data")
    art = json.loads(V91_TOTAL_ARTIFACT.read_text(encoding="utf-8"))
    engine = NBAStructuralV91Engine.from_artifact(art)

    all_games = store.load_games("nba")
    by_day: dict[str, list[Any]] = defaultdict(list)
    for g in all_games:
        if g.season_type == "preseason":
            continue
        day = g.start.astimezone(EASTERN).date().isoformat()
        if start_date <= day < end_date_exclusive:
            by_day[day].append(g)

    out: dict[str, dict[str, Any]] = {}
    for day in sorted(by_day):
        day_games = by_day[day]
        history = store.games_before("nba", day)
        if len(history) < 200:
            continue
        upcoming = [
            UpcomingGame(
                event_id=g.event_id,
                event_start_utc=g.event_start_utc,
                away_team=g.away_team,
                home_team=g.home_team,
                spread_away_line=0.0,
                total_line=225.0,
            )
            for g in day_games
        ]
        preds = engine.predict_games(
            history,
            upcoming,
            season_types={g.event_id: g.season_type for g in day_games},
        )
        by_eid = {p.event_id: p for p in preds if p.market_type == "total"}
        for g in day_games:
            p = by_eid.get(g.event_id)
            if p is None or not p.inference_inputs:
                continue
            mean = finite(p.inference_inputs.get("mean"))
            if mean is None:
                continue
            fb = p.feature_basis or {}
            out[str(g.event_id)] = {
                "event_id": str(g.event_id),
                "date": day,
                "v91_mean": float(mean),
                "v91_sd": finite(p.inference_inputs.get("sd")),
                "est_possessions": finite(fb.get("est_possessions")),
                "league_baseline": finite(fb.get("league_baseline")),
            }
    return out


# --------------------------------------------------------------------------- Stage 2: 2026-27 Market Helpers


def _load_2026_27_total_lines(
    runtime: Path, s27_ids: set[str], sigma_ref: float = 17.615
) -> dict[str, dict[str, Any]]:
    """Load pre-tip ESPN consensus total lines from runtime captures (preferred) or backfill open/close."""
    live_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in sorted((runtime / "odds" / "nba").glob("*/espn_odds.jsonl")):
        with p.open(encoding="utf-8") as handle:
            for raw in handle:
                if not raw.strip():
                    continue
                try:
                    d = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                eid = str(d.get("event_id") or "")
                if eid in s27_ids:
                    live_rows[eid].append(d)

    backfill: dict[str, dict[str, Any]] = {}
    if ESPN_BACKFILL_PATH.exists():
        with ESPN_BACKFILL_PATH.open(encoding="utf-8") as handle:
            for raw in handle:
                if not raw.strip():
                    continue
                d = json.loads(raw)
                eid = str(d.get("event_id") or "")
                if eid in s27_ids:
                    backfill[eid] = d

    out: dict[str, dict[str, Any]] = {}
    for eid in s27_ids:
        chosen_live = None
        if eid in live_rows:
            best_obs = None
            for d in live_rows[eid]:
                tot = (d.get("consensus") or {}).get("total") or {}
                tl = finite(tot.get("line"))
                if tl is None or not d.get("observed_at_utc") or not d.get("event_start_utc"):
                    continue
                obs = parse_utc(d["observed_at_utc"])
                tip = parse_utc(d["event_start_utc"])
                if obs <= tip - timedelta(minutes=5) and (best_obs is None or obs > best_obs):
                    best_obs = obs
                    p_under = finite(tot.get("under"))
                    p_over = finite(tot.get("over"))
                    mean_t = tl
                    if p_under is not None and 0.01 < p_under < 0.99:
                        mean_t = tl - sigma_ref * NORM.inv_cdf(p_under)
                    chosen_live = {
                        "source": "espn_pretip_consensus",
                        "pit": True,
                        "total_line": tl,
                        "anchor_total": mean_t,
                        "p_over_fair": p_over if p_over is not None else 0.5,
                    }
        if chosen_live is not None:
            out[eid] = chosen_live
            continue
        bf = backfill.get(eid)
        if bf is not None:
            sel = bf.get("selected") or {}
            open_tl = finite(sel.get("open_total_books"))
            close_tl = finite(sel.get("close_total"))
            tl = open_tl if open_tl is not None else close_tl
            if tl is not None:
                out[eid] = {
                    "source": "espn_open_backfill" if open_tl is not None else "espn_close_backfill",
                    "pit": open_tl is not None,
                    "total_line": tl,
                    "anchor_total": tl,
                    "close_total_line": close_tl,
                    "p_over_fair": 0.5,
                }
    return out


def _score_total_metrics(rows: Sequence[Mapping[str, Any]], pred_key: str) -> dict[str, Any]:
    sub = [r for r in rows if r.get(pred_key) is not None]
    if not sub:
        return {"n": 0}
    act = np.array([r["actual_total"] for r in sub], float)
    pred = np.array([r[pred_key] for r in sub], float)
    err = pred - act
    abs_err = np.abs(err)
    return {
        "n": len(sub),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(abs_err)),
        "bias": float(np.mean(err)),  # pred - actual
        "median_abs_err": float(np.median(abs_err)),
        "p90_abs_err": float(np.percentile(abs_err, 90)),
    }


def _score_pm_total_betting(
    rows: Sequence[Mapping[str, Any]],
    mean_key: str,
    sigma: float,
    min_net_edge: float,
    *,
    min_gross_edge: float = -1.0,
    selection_mode: str = "majority",  # "majority" (price_market exact parity) or "max_net_edge"
    tie_break_key: str | None = None,
) -> dict[str, Any]:
    """Evaluate Polymarket total Over/Under win rate, Brier, log loss, and flat 1U PnL."""
    wins = losses = pushes = 0
    gross_pnls: list[float] = []
    net_pnls: list[float] = []
    briers: list[float] = []
    loglosses: list[float] = []
    edges: list[float] = []
    over_count = 0
    exact_ties = 0
    tie_wins = tie_losses = 0

    for r in rows:
        pred_t = r.get(mean_key)
        q = r.get("pm_total_contract")
        if pred_t is None or q is None:
            continue
        c_line = float(q["line"])
        # P(under) = Phi((line - pred_t) / sigma), matching nba_anchor_v10.py
        p_under = _norm_cdf((c_line - float(pred_t)) / sigma)
        p_over = 1.0 - p_under
        is_tie = abs(p_over - 0.5) < 1e-12
        if is_tie:
            exact_ties += 1
        tie_p_over = None
        if tie_break_key and r.get(tie_break_key) is not None:
            tb_under = _norm_cdf((c_line - float(r[tie_break_key])) / sigma)
            tie_p_over = 1.0 - tb_under

        if selection_mode == "max_net_edge":
            pick_over, chosen_p, chosen_ask, chosen_fee, chosen_edge = select_max_net_edge_side(
                p_over, q["ask_over"], q["ask_under"], fee_coeff=FEE_COEFF, tie_p_over=tie_p_over
            )
        else:
            # Exact parity with nba_anchor_v10.price_market: > 50% side, tie broken via model_mean
            if is_tie:
                ref = p_over if tie_p_over is None else tie_p_over
                pick_over = ref >= 0.5
            else:
                pick_over = p_over > 0.5
            if pick_over:
                chosen_p = p_over
                chosen_ask = float(q["ask_over"])
            else:
                chosen_p = p_under
                chosen_ask = float(q["ask_under"])
            chosen_fee = FEE_COEFF * chosen_ask * (1.0 - chosen_ask)
            chosen_edge = chosen_p - chosen_ask - chosen_fee

        if chosen_edge < min_net_edge or (chosen_p - chosen_ask) < min_gross_edge:
            continue

        chosen_side = {"team": "over" if pick_over else "under", "line": c_line}
        res = grade(r["game_dict"], "total", chosen_side)
        if pick_over:
            over_count += 1
        if res == "win":
            wins += 1
            if is_tie:
                tie_wins += 1
        elif res == "loss":
            losses += 1
            if is_tie:
                tie_losses += 1
        else:
            pushes += 1

        gross_pnls.append(pnl(res, chosen_ask))
        net_pnls.append(pnl(res, min(0.999, chosen_ask + chosen_fee)))
        edges.append(chosen_edge)
        if res != "push":
            y = 1.0 if res == "win" else 0.0
            p_clamped = min(max(chosen_p, 1e-6), 1.0 - 1e-6)
            briers.append((chosen_p - y) ** 2)
            loglosses.append(-(y * math.log(p_clamped) + (1.0 - y) * math.log(1.0 - p_clamped)))

    decided = wins + losses
    total_bets = decided + pushes
    return {
        "bets": total_bets,
        "decided": decided,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "win_rate": (wins / decided) if decided else None,
        "gross_pnl_u": float(sum(gross_pnls)),
        "net_pnl_u": float(sum(net_pnls)),
        "gross_roi": (float(sum(gross_pnls)) / total_bets) if total_bets else None,
        "net_roi": (float(sum(net_pnls)) / total_bets) if total_bets else None,
        "brier": float(np.mean(briers)) if briers else None,
        "log_loss": float(np.mean(loglosses)) if loglosses else None,
        "mean_net_edge": float(np.mean(edges)) if edges else None,
        "over_share": (over_count / total_bets) if total_bets else None,
        "exact_ties": exact_ties,
        "tie_wins": tie_wins,
        "tie_losses": tie_losses,
    }


def _fit_hybrid_models(
    train_rows: Sequence[Mapping[str, Any]],
    v91_map: Mapping[str, Mapping[str, Any]],
    closes: Mapping[str, float],
    models_map: Mapping[str, tuple[str, TotalModelFit]],
) -> dict[str, dict[str, Any]]:
    """Fit blend & injury-delta combinations strictly on overlapping train (< VAL_START)."""
    aligned: list[dict[str, Any]] = []
    for r in train_rows:
        if r["date"] < V91_START or r["date"] >= VAL_START:
            continue
        eid = str(r["event_id"])
        v91_r = v91_map.get(eid)
        if v91_r is None:
            continue
        preds: dict[str, float] = {}
        ok = True
        for name, (variant, fit_obj) in models_map.items():
            val = fit_obj.predict(r, variant)
            if val is None:
                ok = False
                break
            preds[name] = val
        if not ok:
            continue
        aligned.append(
            {
                "event_id": eid,
                "date": r["date"],
                "actual": float(r["home_score"] + r["away_score"]),
                "close": closes.get(eid),
                "v91": float(v91_r["v91_mean"]),
                **preds,
            }
        )

    y = np.array([a["actual"] for a in aligned], float)
    v91 = np.array([a["v91"] for a in aligned], float)
    out: dict[str, dict[str, Any]] = {"n_overlap_train": len(aligned)}

    def _finish(name: str, pred_arr: np.ndarray, extra: dict[str, Any]) -> None:
        close_idx = [i for i, a in enumerate(aligned) if a["close"] is not None]
        dm = np.array([pred_arr[i] - aligned[i]["close"] for i in close_idx], float)
        da = np.array([y[i] - aligned[i]["close"] for i in close_idx], float)
        denom = float(np.dot(dm, dm))
        lam_raw = float(np.dot(dm, da) / denom) if denom > 0 else 0.0
        sig_train = float(np.sqrt(np.mean((y - pred_arr) ** 2)))
        sig_close = float(np.sqrt(np.mean(da**2)))
        out[name] = {
            **extra,
            "rmse_train": sig_train,
            "sigma_close_train": sig_close,
            "lambda_train_raw": lam_raw,
            "lambda_train_clipped": max(0.0, lam_raw),
            "n_close_train": len(close_idx),
        }

    _finish("v9_1", v91, {})

    for pname in list(models_map.keys()):
        if pname.endswith("_exavail"):
            continue
        p = np.array([a[pname] for a in aligned], float)
        _finish(pname, p, {})

        # Blend: y ~ b0 + w1 * v91 + w2 * p
        X_ens = np.column_stack([np.ones(len(aligned)), v91, p])
        b_ens, *_ = np.linalg.lstsq(X_ens, y, rcond=None)
        _finish(
            f"ens_v91_{pname}",
            X_ens @ b_ens,
            {"b0": float(b_ens[0]), "w_v91": float(b_ens[1]), "w_player": float(b_ens[2])},
        )

        # Simplex convex blend minimizing train MSE (no intercept bias risk)
        best_w = 0.5
        best_mse = math.inf
        for grid_w in np.linspace(0.0, 1.0, 41):
            mix = grid_w * v91 + (1.0 - grid_w) * p
            mse = float(np.mean((y - mix) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_w = float(grid_w)
        _finish(
            f"cvx_v91_{pname}", best_w * v91 + (1.0 - best_w) * p, {"w_v91": best_w, "w_player": 1.0 - best_w}
        )

    # Injury shock: v9_1 + alpha * (avail - exavail) + b0
    if "v10_avail" in aligned[0] and "v10_exavail" in aligned[0]:
        av_delta = np.array([a["v10_avail"] - a["v10_exavail"] for a in aligned], float)
        X_inj = np.column_stack([np.ones(len(aligned)), av_delta])
        b_inj, *_ = np.linalg.lstsq(X_inj, y - v91, rcond=None)
        alpha_raw = float(b_inj[1])
        b0_inj = float(b_inj[0])
        _finish("v91_plus_av_fit", v91 + b0_inj + alpha_raw * av_delta, {"b0": b0_inj, "alpha": alpha_raw})
        _finish("v91_plus_av_1x", v91 + av_delta, {"b0": 0.0, "alpha": 1.0})

    if "b5c10_avail" in aligned[0] and "b5c10_exavail" in aligned[0]:
        av_b5 = np.array([a["b5c10_avail"] - a["b5c10_exavail"] for a in aligned], float)
        X_inj2 = np.column_stack([np.ones(len(aligned)), av_b5])
        b_inj2, *_ = np.linalg.lstsq(X_inj2, y - v91, rcond=None)
        _finish(
            "v91_plus_b5av_fit",
            v91 + float(b_inj2[0]) + float(b_inj2[1]) * av_b5,
            {"b0": float(b_inj2[0]), "alpha": float(b_inj2[1])},
        )
        _finish("v91_plus_b5av_1x", v91 + av_b5, {"b0": 0.0, "alpha": 1.0})

    return out


def _apply_hybrid(
    name: str,
    fit_info: Mapping[str, Any],
    v91_val: float | None,
    p_vals: Mapping[str, float | None],
) -> float | None:
    if name == "v9_1":
        return v91_val
    if name in p_vals:
        return p_vals[name]
    if name.startswith("ens_v91_"):
        sub = name[len("ens_v91_") :]
        pv = p_vals.get(sub)
        if v91_val is None or pv is None:
            return None
        return float(fit_info["b0"]) + float(fit_info["w_v91"]) * v91_val + float(fit_info["w_player"]) * pv
    if name.startswith("cvx_v91_"):
        sub = name[len("cvx_v91_") :]
        pv = p_vals.get(sub)
        if v91_val is None or pv is None:
            return None
        return float(fit_info["w_v91"]) * v91_val + float(fit_info["w_player"]) * pv
    if name in ("mix_85_15", "mix_70_30"):
        pb = p_vals.get("b5_avail")
        if v91_val is None or pb is None:
            return None
        w = 0.85 if name == "mix_85_15" else 0.70
        return w * v91_val + (1.0 - w) * pb
    if name in ("v91_plus_av_fit", "v91_plus_av_1x", "v91_plus_025av", "v91_plus_050av"):
        va = p_vals.get("v10_avail")
        ve = p_vals.get("v10_exavail")
        if v91_val is None or va is None or ve is None:
            return None
        return v91_val + float(fit_info["b0"]) + float(fit_info["alpha"]) * (va - ve)
    if name in ("v91_plus_b5av_fit", "v91_plus_b5av_1x"):
        va = p_vals.get("b5c10_avail")
        ve = p_vals.get("b5c10_exavail")
        if v91_val is None or va is None or ve is None:
            return None
        return v91_val + float(fit_info["b0"]) + float(fit_info["alpha"]) * (va - ve)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-cv-grid", action="store_true", help="Reuse stage1_cache.json if present.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    artifact = json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8"))
    minutes_model = MinutesModel.from_dict(artifact["minutes_model"])
    fringe_rates = [float(x) for x in artifact["box_prior"]["365"]["fringe_rates"]]
    closes = _load_closing_totals()

    print("Loading box_games (< 2026-02-23) & train injury_index...", flush=True)
    box_hist = load_box_games(BOX_PATH)
    inj_hist = InjuryReportIndex.from_jsonl(INJ_PATH)

    cache_path = OUT_DIR / "stage1_cache.json"
    if args.skip_cv_grid and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        c10_fit = cached["c10_fit"]
        c9_tot_fit = cached["c9_tot_fit"]
    else:
        print("=== Stage 1A: C10-Total train CV (< 2025-11-03) ===", flush=True)
        c10_fit = fit_c10_total_on_train(box_hist, minutes_model, fringe_rates, artifact)
        best_non = c10_fit["best_non_adaptive"]
        print("=== Stage 1B: C9-Total train fit (< 2025-11-03) ===", flush=True)
        v10_prior_365 = BoxPrior.from_dict(artifact["box_prior"]["365"])
        c9_tot_fit = fit_c9_total_on_train(
            box_hist,
            inj_hist,
            minutes_model,
            fringe_rates,
            v10_prior_365,
            365.0,
            float(best_non["ridge_total"]),
            250.0,
        )
        cache_path.write_text(
            json.dumps({"c10_fit": c10_fit, "c9_tot_fit": c9_tot_fit}, indent=2) + "\n", encoding="utf-8"
        )

    best_overall = c10_fit["best_overall"]
    c10_h = float(best_overall["half_life_days"])
    c10_pm = float(best_overall["prior_minutes"])
    c10_ridge = float(best_overall["ridge_total"])
    c10_prior = BoxPrior.from_dict(c10_fit["prior_best"])
    c9_params = C9Params.from_dict(c9_tot_fit["params"])

    v10_h = 365.0
    v10_pm = 250.0
    v10_ridge = 30.0
    v10_prior = BoxPrior.from_dict(artifact["box_prior"]["365"])

    print("=== Stage 1C: Replaying v9-1 PIT (< 2026-12-04) & verifying harness parity ===", flush=True)
    v91_all = replay_v91_totals(V91_START, FREEZE_CUTOFF_DATE)
    cached_v91_rows = {str(r["event_id"]): float(r["model_total"]) for r in _read_jsonl(HARNESS_V91_TOTAL)}
    max_diff = max(
        abs(v91_all[eid]["v91_mean"] - cached_val)
        for eid, cached_val in cached_v91_rows.items()
        if eid in v91_all
    )
    print(f"v9-1 PIT parity max |mean diff| vs v91_total_final.jsonl = {max_diff:.2e}", flush=True)

    print("=== Stage 1D: Walking < 2026-02-23 (v10, B5-v10, B5+C10) ===", flush=True)
    hist_v10 = collect_walk_rows(
        box_hist,
        PlayerLayerState(
            RatingParams(v10_h, (30.0,), (v10_ridge,), prior_minutes=v10_pm),
            v10_prior,
            minutes_model,
            fringe_rates=fringe_rates,
        ),
        inj_hist,
        c9_params,
        start=MODEL_START,
        end=HOLDOUT_START,
    )
    hist_b5v10 = collect_walk_rows(
        box_hist,
        AdaptiveBaselinePlayerState(
            RatingParams(v10_h, (30.0,), (v10_ridge,), prior_minutes=v10_pm),
            v10_prior,
            minutes_model,
            fringe_rates=fringe_rates,
        ),
        inj_hist,
        c9_params,
        start=MODEL_START,
        end=HOLDOUT_START,
    )
    hist_b5c10 = collect_walk_rows(
        box_hist,
        AdaptiveBaselinePlayerState(
            RatingParams(c10_h, (30.0,), (c10_ridge,), prior_minutes=c10_pm),
            c10_prior,
            minutes_model,
            fringe_rates=fringe_rates,
        ),
        inj_hist,
        c9_params,
        start=MODEL_START,
        end=HOLDOUT_START,
    )

    tr_v10 = [r for r in hist_v10 if r["date"] < VAL_START]
    tr_b5v10 = [r for r in hist_b5v10 if r["date"] < VAL_START]
    tr_b5c10 = [r for r in hist_b5c10 if r["date"] < VAL_START]

    fit_v10_ex = fit_total_linear(tr_v10, "v10_exavail", closes)
    fit_v10_av = fit_total_linear(tr_v10, "v10_avail", closes)
    fit_b5_av = fit_total_linear(tr_b5v10, "v10_avail", closes)
    fit_b5c10_ex = fit_total_linear(tr_b5c10, "v10_exavail", closes)
    fit_b5c10_av = fit_total_linear(tr_b5c10, "v10_avail", closes)
    fit_b5c9c10_av = fit_total_linear(tr_b5c10, "c9_avail", closes)

    # Index train & val rows by event_id across all 3 states using one unified structure
    by_eid_v10 = {str(r["event_id"]): r for r in hist_v10}
    by_eid_b5v10 = {str(r["event_id"]): r for r in hist_b5v10}
    by_eid_b5c10 = {str(r["event_id"]): r for r in hist_b5c10}

    def _fit_hybrid_aligned() -> dict[str, dict[str, Any]]:
        aligned = []
        for eid, rv in sorted(by_eid_v10.items()):
            if rv["date"] < V91_START or rv["date"] >= VAL_START or eid not in v91_all:
                continue
            rb5 = by_eid_b5v10[eid]
            rc = by_eid_b5c10[eid]
            p_map = {
                "v10_exavail": fit_v10_ex.predict(rv, "v10_exavail"),
                "v10_avail": fit_v10_av.predict(rv, "v10_avail"),
                "b5_avail": fit_b5_av.predict(rb5, "v10_avail"),
                "b5c10_exavail": fit_b5c10_ex.predict(rc, "v10_exavail"),
                "b5c10_avail": fit_b5c10_av.predict(rc, "v10_avail"),
                "b5c9c10_avail": fit_b5c9c10_av.predict(rc, "c9_avail"),
            }
            if any(v is None for v in p_map.values()):
                continue
            aligned.append(
                {
                    "event_id": eid,
                    "date": rv["date"],
                    "actual": float(rv["home_score"] + rv["away_score"]),
                    "close": closes.get(eid),
                    "v91": float(v91_all[eid]["v91_mean"]),
                    **{k: float(v) for k, v in p_map.items()},
                }
            )
        y = np.array([a["actual"] for a in aligned], float)
        v91 = np.array([a["v91"] for a in aligned], float)
        out: dict[str, dict[str, Any]] = {"n_overlap_train": len(aligned)}

        def _finish(name: str, pred_arr: np.ndarray, extra: dict[str, Any]) -> None:
            close_idx = [i for i, a in enumerate(aligned) if a["close"] is not None]
            dm = np.array([pred_arr[i] - aligned[i]["close"] for i in close_idx], float)
            da = np.array([y[i] - aligned[i]["close"] for i in close_idx], float)
            denom = float(np.dot(dm, dm))
            lam_raw = float(np.dot(dm, da) / denom) if denom > 0 else 0.0
            ci_tr = date_cluster_lambda_ci(
                [aligned[i]["date"] for i in close_idx],
                [float(pred_arr[i]) for i in close_idx],
                [float(aligned[i]["close"]) for i in close_idx],
                [float(y[i]) for i in close_idx],
            )
            out[name] = {
                **extra,
                "rmse_train": float(np.sqrt(np.mean((y - pred_arr) ** 2))),
                "sigma_close_train": float(np.sqrt(np.mean(da**2))),
                "lambda_train_raw": lam_raw,
                "lambda_train_clipped": max(0.0, lam_raw),
                "g1_train": ci_tr,
            }

        _finish("v9_1", v91, {})
        for pname in ("v10_avail", "b5_avail", "b5c10_avail", "b5c9c10_avail"):
            p = np.array([a[pname] for a in aligned], float)
            _finish(pname, p, {})
            X_ens = np.column_stack([np.ones(len(aligned)), v91, p])
            b_ens, *_ = np.linalg.lstsq(X_ens, y, rcond=None)
            _finish(
                f"ens_v91_{pname}",
                X_ens @ b_ens,
                {"b0": float(b_ens[0]), "w_v91": float(b_ens[1]), "w_player": float(b_ens[2])},
            )
            best_w = 0.5
            best_mse = math.inf
            for grid_w in np.linspace(0.0, 1.0, 41):
                mix = grid_w * v91 + (1.0 - grid_w) * p
                mse = float(np.mean((y - mix) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_w = float(grid_w)
            _finish(
                f"cvx_v91_{pname}",
                best_w * v91 + (1.0 - best_w) * p,
                {"w_v91": best_w, "w_player": 1.0 - best_w},
            )

        av_delta = np.array([a["v10_avail"] - a["v10_exavail"] for a in aligned], float)
        b5_arr = np.array([a["b5_avail"] for a in aligned], float)
        _finish("mix_85_15", 0.85 * v91 + 0.15 * b5_arr, {"w_v91": 0.85, "w_player": 0.15})
        _finish("mix_70_30", 0.70 * v91 + 0.30 * b5_arr, {"w_v91": 0.70, "w_player": 0.30})
        X_inj = np.column_stack([np.ones(len(aligned)), av_delta])
        b_inj, *_ = np.linalg.lstsq(X_inj, y - v91, rcond=None)
        _finish(
            "v91_plus_av_fit",
            v91 + float(b_inj[0]) + float(b_inj[1]) * av_delta,
            {"b0": float(b_inj[0]), "alpha": float(b_inj[1])},
        )
        _finish("v91_plus_025av", v91 + 0.25 * av_delta, {"b0": 0.0, "alpha": 0.25})
        _finish("v91_plus_050av", v91 + 0.50 * av_delta, {"b0": 0.0, "alpha": 0.50})
        _finish("v91_plus_av_1x", v91 + av_delta, {"b0": 0.0, "alpha": 1.0})

        av_b5 = np.array([a["b5c10_avail"] - a["b5c10_exavail"] for a in aligned], float)
        X_inj2 = np.column_stack([np.ones(len(aligned)), av_b5])
        b_inj2, *_ = np.linalg.lstsq(X_inj2, y - v91, rcond=None)
        _finish(
            "v91_plus_b5av_fit",
            v91 + float(b_inj2[0]) + float(b_inj2[1]) * av_b5,
            {"b0": float(b_inj2[0]), "alpha": float(b_inj2[1])},
        )
        _finish("v91_plus_b5av_1x", v91 + av_b5, {"b0": 0.0, "alpha": 1.0})
        return out

    hybrids = _fit_hybrid_aligned()

    candidate_names = [k for k in hybrids if k != "n_overlap_train"]

    # Validation check (2025-11-03 .. 2026-02-22)
    val_rows: list[dict[str, Any]] = []
    for eid, rv in sorted(by_eid_v10.items()):
        if not (VAL_START <= rv["date"] < HOLDOUT_START):
            continue
        rb5 = by_eid_b5v10[eid]
        rc = by_eid_b5c10[eid]
        if rv["variants"].get("v10_avail", {}).get("reason") is not None or eid not in v91_all:
            continue
        p_vals = {
            "v10_exavail": fit_v10_ex.predict(rv, "v10_exavail"),
            "v10_avail": fit_v10_av.predict(rv, "v10_avail"),
            "b5_avail": fit_b5_av.predict(rb5, "v10_avail"),
            "b5c10_exavail": fit_b5c10_ex.predict(rc, "v10_exavail"),
            "b5c10_avail": fit_b5c10_av.predict(rc, "v10_avail"),
            "b5c9c10_avail": fit_b5c9c10_av.predict(rc, "c9_avail"),
        }
        v91_m = float(v91_all[eid]["v91_mean"])
        row = {
            "event_id": eid,
            "date": rv["date"],
            "actual_total": float(rv["home_score"] + rv["away_score"]),
            "close": closes.get(eid),
        }
        for cname in candidate_names:
            row[cname] = _apply_hybrid(cname, hybrids[cname], v91_m, p_vals)
        val_rows.append(row)

    val_summary: dict[str, Any] = {"close": _score_total_metrics(val_rows, "close")}
    for cname in candidate_names:
        m = _score_total_metrics(val_rows, cname)
        sub = [r for r in val_rows if r.get(cname) is not None and r.get("close") is not None]
        g1 = date_cluster_lambda_ci(
            [r["date"] for r in sub],
            [float(r[cname]) for r in sub],
            [float(r["close"]) for r in sub],
            [float(r["actual_total"]) for r in sub],
        )
        m["g1_val"] = g1
        dec_sub = [r for r in sub if float(r["actual_total"]) != float(r["close"])]
        tb_w = sum(
            1
            for r in dec_sub
            if (float(r[cname]) >= float(r["close"])) == (float(r["actual_total"]) > float(r["close"]))
        )
        m["val_tb_acc"] = (tb_w / len(dec_sub)) if dec_sub else None
        m["val_tb_wins"] = tb_w
        m["val_tb_decided"] = len(dec_sub)
        val_summary[cname] = m

    # ---------------- Stage 2: 2026-27 Pre-freeze replay (2026-10-20 .. 2026-12-03, < 2026-12-04T00:00Z)
    print("=== Stage 2: 2026-27 Pre-freeze replay (< 2026-12-04T00:00Z) ===", flush=True)
    inj_27 = build_2026_27_injury_index(
        DATA / "injury_reports" / "rows",
        RUNTIME_ROOT / "injury_reports" / "nba",
        end_date_exclusive=FREEZE_CUTOFF_DATE,
    )
    sched = _schedule_after_holdout(REPO / "data", FREEZE_CUTOFF_DATE)
    boxes_post = _capture_boxes(REPO / "data", RUNTIME_ROOT / "research" / "nba_v10_forward", sched)
    all_games = list(box_hist) + [_game_box(row, boxes_post.get(row["event_id"])) for row in sched]
    all_games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    s27_v10 = {
        str(r["event_id"]): r
        for r in collect_walk_rows(
            all_games,
            PlayerLayerState(
                RatingParams(v10_h, (30.0,), (v10_ridge,), prior_minutes=v10_pm),
                v10_prior,
                minutes_model,
                fringe_rates=fringe_rates,
            ),
            inj_27,
            c9_params,
            start=S27_START,
            end=FREEZE_CUTOFF_DATE,
        )
        if r["season_year"] == 2027 and parse_utc(r["start_utc"]) < FREEZE_CUTOFF_UTC
    }
    s27_b5v10 = {
        str(r["event_id"]): r
        for r in collect_walk_rows(
            all_games,
            AdaptiveBaselinePlayerState(
                RatingParams(v10_h, (30.0,), (v10_ridge,), prior_minutes=v10_pm),
                v10_prior,
                minutes_model,
                fringe_rates=fringe_rates,
            ),
            inj_27,
            c9_params,
            start=S27_START,
            end=FREEZE_CUTOFF_DATE,
        )
        if r["season_year"] == 2027 and parse_utc(r["start_utc"]) < FREEZE_CUTOFF_UTC
    }
    s27_b5c10 = {
        str(r["event_id"]): r
        for r in collect_walk_rows(
            all_games,
            AdaptiveBaselinePlayerState(
                RatingParams(c10_h, (30.0,), (c10_ridge,), prior_minutes=c10_pm),
                c10_prior,
                minutes_model,
                fringe_rates=fringe_rates,
            ),
            inj_27,
            c9_params,
            start=S27_START,
            end=FREEZE_CUTOFF_DATE,
        )
        if r["season_year"] == 2027 and parse_utc(r["start_utc"]) < FREEZE_CUTOFF_UTC
    }

    s27_ids = set(s27_v10.keys())
    v10_anch_art = json.loads(ANCHOR_V10_ARTIFACT.read_text(encoding="utf-8"))
    v11_anch_art = json.loads(ANCHOR_V11_TOTAL_ARTIFACT.read_text(encoding="utf-8"))
    sig_v10 = float(v10_anch_art["markets"]["total"]["sigma"])  # 17.615
    sig_v11 = float(v11_anch_art["markets"]["total"]["sigma"])  # 17.844

    espn_lines = _load_2026_27_total_lines(RUNTIME_ROOT, s27_ids, sigma_ref=sig_v10)
    ledger_games = load_games(RUNTIME_ROOT / "ledgers" / "ledgers.db")
    snaps = load_snapshots(RUNTIME_ROOT)
    attach(ledger_games, snaps)

    replay_rows: list[dict[str, Any]] = []
    for eid in sorted(s27_ids):
        rv = s27_v10[eid]
        rb5 = s27_b5v10[eid]
        rc = s27_b5c10[eid]
        act_t = float(rv["home_score"] + rv["away_score"])
        el = espn_lines.get(eid)
        v91_r = v91_all.get(eid)
        v91_m = float(v91_r["v91_mean"]) if v91_r else None

        p_vals = {
            "v10_exavail": fit_v10_ex.predict(rv, "v10_exavail"),
            "v10_avail": fit_v10_av.predict(rv, "v10_avail"),
            "b5_avail": fit_b5_av.predict(rb5, "v10_avail"),
            "b5c10_exavail": fit_b5c10_ex.predict(rc, "v10_exavail"),
            "b5c10_avail": fit_b5c10_av.predict(rc, "v10_avail"),
            "b5c9c10_avail": fit_b5c9c10_av.predict(rc, "c9_avail"),
        }

        lg = ledger_games.get(eid)
        pm_contract = None
        is_live_espn = bool(el and el["source"] == "espn_pretip_consensus")
        prod_anchor_t = el["anchor_total"] if is_live_espn else None
        if lg is not None and lg.get("slug") in snaps:
            book = decision_book(snaps[lg["slug"]], lg["tip"])
            tot_q = [q for q in book if q.get("market_type") == "total" and finite(q.get("line")) is not None]
            if tot_q:
                if is_live_espn:
                    ref_l = float(el["total_line"])
                    q = min(tot_q, key=lambda r: (abs(float(r["line"]) - ref_l), abs(ask(r["long"]) - 0.5)))
                    line_gap = abs(float(q["line"]) - ref_l)
                else:
                    # 100% PIT-clean PM rung selection: pick the most balanced (50/50) executable PM line
                    q = min(tot_q, key=lambda r: abs(ask(r["long"]) - 0.5))
                    line_gap = 0.0
                c_l = float(q["line"])
                ask_o, ask_u = ask(q["long"]), ask(q["short"])
                bid_o = finite((q.get("long") or {}).get("bid")) or ask_o
                bid_u = finite((q.get("short") or {}).get("bid")) or ask_u
                pm_mo = 0.5 * (bid_o + ask_o)
                pm_mu = 0.5 * (bid_u + ask_u)
                pm_fair_o = (pm_mo / (pm_mo + pm_mu)) if (pm_mo + pm_mu) > 0 else 0.5
                if prod_anchor_t is None:
                    # FallbackAnchorSource parity: live PM mid when ESPN consensus wasn't captured pre-tip
                    prod_anchor_t = c_l - sig_v10 * NORM.inv_cdf(max(0.01, min(0.99, 1.0 - pm_fair_o)))
                pm_contract = {
                    "line": c_l,
                    "ask_over": ask_o,
                    "ask_under": ask_u,
                    "pm_fair_over": pm_fair_o,
                    "quote_age_min": (lg["tip"] - q["_obs"]).total_seconds() / 60.0,
                    "line_gap": line_gap,
                }

        anchor_t = el["anchor_total"] if el else None
        if prod_anchor_t is None:
            prod_anchor_t = anchor_t
        row: dict[str, Any] = {
            "event_id": eid,
            "date": rv["date"],
            "actual_total": act_t,
            "espn_source": el["source"] if el else None,
            "anchor_line": prod_anchor_t,
            "open_or_live_anchor": anchor_t,
            "espn_total_line": el["total_line"] if el else None,
            "v10_exavail": p_vals["v10_exavail"],
            "game_dict": lg,
            "pm_total_contract": pm_contract,
            "inj_reason": rv["variants"].get("v10_avail", {}).get("reason", "MISSING"),
        }
        for cname in candidate_names:
            mval = _apply_hybrid(cname, hybrids[cname], v91_m, p_vals)
            row[cname] = mval
            lam_c = float(hybrids[cname]["lambda_train_clipped"])
            row[f"anch_lam_{cname}"] = (
                (prod_anchor_t + lam_c * (mval - prod_anchor_t))
                if (prod_anchor_t is not None and mval is not None)
                else None
            )
            row[f"anch_015_{cname}"] = (
                (prod_anchor_t + 0.15 * (mval - prod_anchor_t))
                if (prod_anchor_t is not None and mval is not None)
                else None
            )
            row[f"anch_030_{cname}"] = (
                (prod_anchor_t + 0.30 * (mval - prod_anchor_t))
                if (prod_anchor_t is not None and mval is not None)
                else None
            )
        replay_rows.append(row)

    paired_avail = [
        r
        for r in replay_rows
        if r["game_dict"] is not None
        and r["v9_1"] is not None
        and r["v10_avail"] is not None
        and r["b5c10_avail"] is not None
        and r["anchor_line"] is not None
    ]
    paired_pm = [r for r in paired_avail if r["pm_total_contract"] is not None]

    # Raw mean accuracy on paired_avail
    accuracy_27: dict[str, Any] = {"anchor_line": _score_total_metrics(paired_avail, "anchor_line")}
    for cname in candidate_names:
        accuracy_27[cname] = _score_total_metrics(paired_avail, cname)
        if hybrids[cname]["lambda_train_clipped"] > 0.0:
            accuracy_27[f"anch_lam_{cname}"] = _score_total_metrics(paired_avail, f"anch_lam_{cname}")

    # Betting comparisons across Full + 30d/15d/7d/5d windows
    windows = (
        ("full", "2026-10-20"),
        ("30d", "2026-11-04"),
        ("15d", "2026-11-19"),
        ("live_espn", "2026-11-21"),
        ("7d", "2026-11-27"),
        ("5d", "2026-11-29"),
    )

    betting_strategies: list[tuple[str, str, float, float, float, str, str | None]] = [
        # (label, key, sigma, min_net_edge, min_gross_edge, selection_mode, tie_break_key)
        ("inc_v10_tot (L + v9-1 tb, sig 17.615)", "anchor_line", sig_v10, -1.0, -1.0, "majority", "v9_1"),
        (
            "inc_v11_tot (L + v10_avail tb, sig 17.844)",
            "anchor_line",
            sig_v11,
            -1.0,
            -1.0,
            "majority",
            "v10_avail",
        ),
        ("inc_v10_avail_only (lam=1, sig 17.844)", "v10_avail", sig_v11, -1.0, -1.0, "majority", None),
        (
            "v12_b5_avail (L + b5_avail tb, sig 18.08)",
            "anchor_line",
            18.08,
            -1.0,
            -1.0,
            "majority",
            "b5_avail",
        ),
        (
            "v12_b5c10_avail (L + b5c10 tb, sig 18.08)",
            "anchor_line",
            18.08,
            -1.0,
            -1.0,
            "majority",
            "b5c10_avail",
        ),
        (
            "v12_mix85_15 (L + 0.85*v91+0.15*b5, sig 18.08)",
            "anchor_line",
            18.08,
            -1.0,
            -1.0,
            "majority",
            "mix_85_15",
        ),
        (
            "v12_mix70_30 (L + 0.70*v91+0.30*b5, sig 18.08)",
            "anchor_line",
            18.08,
            -1.0,
            -1.0,
            "majority",
            "mix_70_30",
        ),
        (
            "v12_v91_025av (L + v91+0.25av, sig 18.08)",
            "anchor_line",
            18.08,
            -1.0,
            -1.0,
            "majority",
            "v91_plus_025av",
        ),
        (
            "v12_v91_050av (L + v91+0.50av, sig 18.08)",
            "anchor_line",
            18.08,
            -1.0,
            -1.0,
            "majority",
            "v91_plus_050av",
        ),
        ("v12_v91_sig18 (L + v9-1 tb, sig 18.08)", "anchor_line", 18.08, -1.0, -1.0, "majority", "v9_1"),
        ("standalone_v9_1 (lam=1)", "v9_1", 18.08, -1.0, -1.0, "majority", None),
        ("standalone_mix70_30 (lam=1)", "mix_70_30", 18.08, -1.0, -1.0, "majority", None),
        (
            "v12_edge_gross_ge0 (L+mix85, sig 18.08, P>=ask)",
            "anchor_line",
            18.08,
            -1.0,
            0.0,
            "majority",
            "mix_85_15",
        ),
        (
            "v12_edge_net_ge0 (L+mix85, sig 18.08, net>=0%)",
            "anchor_line",
            18.08,
            0.0,
            -1.0,
            "majority",
            "mix_85_15",
        ),
        ("maxedge_L_mix85 (all)", "anchor_line", 18.08, -1.0, -1.0, "max_net_edge", "mix_85_15"),
    ]

    betting_27: dict[str, dict[str, Any]] = {}
    for wlabel, wstart in windows:
        if wlabel == "live_espn":
            sub_pm = [r for r in paired_pm if r["espn_source"] == "espn_pretip_consensus"]
        else:
            sub_pm = [r for r in paired_pm if r["date"] >= wstart]
        betting_27[wlabel] = {"n": len(sub_pm), "models": {}}
        for slabel, key, sig, min_e, min_ge, mode, tb in betting_strategies:
            betting_27[wlabel]["models"][slabel] = _score_pm_total_betting(
                sub_pm, key, sig, min_e, min_gross_edge=min_ge, selection_mode=mode, tie_break_key=tb
            )

    summary = {
        "c10_fit": c10_fit,
        "c9_tot_fit": c9_tot_fit,
        "v91_parity_max_diff": max_diff,
        "linear_fits": {
            "v10_exavail": fit_v10_ex.__dict__,
            "v10_avail": fit_v10_av.__dict__,
            "b5_avail": fit_b5_av.__dict__,
            "b5c10_avail": fit_b5c10_av.__dict__,
            "b5c9c10_avail": fit_b5c9c10_av.__dict__,
        },
        "hybrids_train": hybrids,
        "validation_2025_11_03_to_2026_02_22": val_summary,
        "counts_2026_27": {
            "schedule_games": len(s27_ids),
            "paired_avail": len(paired_avail),
            "paired_pm": len(paired_pm),
            "inj_reasons": {
                str(k): sum(1 for r in replay_rows if (r["inj_reason"] or "OK") == k)
                for k in sorted({str(r["inj_reason"] or "OK") for r in replay_rows})
            },
        },
        "accuracy_2026_27_paired": accuracy_27,
        "betting_2026_27_paired_pm": betting_27,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    csv_cols = [
        "event_id",
        "date",
        "actual_total",
        "espn_source",
        "anchor_line",
        "espn_total_line",
        "v9_1",
        "v10_exavail",
        "v10_avail",
        "b5_avail",
        "b5c10_avail",
        "mix_85_15",
        "mix_70_30",
        "v91_plus_025av",
        "v91_plus_050av",
        "v91_plus_av_fit",
        "ens_v91_v10_avail",
        "ens_v91_b5c10_avail",
        "cvx_v91_b5c10_avail",
        "inj_reason",
    ]
    with (OUT_DIR / "replay_rows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in replay_rows:
            w.writerow({k: r.get(k) for k in csv_cols})

    # Render clean concise markdown report
    md = [
        "# NBA Total v12 Research & Same-Game Comparison",
        "",
        f"Window: `2026-10-20` .. `2026-12-03` (strictly `< {FREEZE_CUTOFF_DATE}T00:00Z`, sealed test A2 untouched). Percentages only.",
        "",
        "## 1. Train Fits (`< 2025-11-03`)",
        f"- **C10-Total best overall**: `{best_overall}` (vs v10 baseline `{c10_fit['baseline']}`)",
        f"- **C10-Total best non-adaptive**: `{c10_fit['best_non_adaptive']}`",
        f"- **C9-Total best**: U_sum vs oracle `{c9_tot_fit['baseline_usum_rmse_vs_oracle']:.4f} -> {c9_tot_fit['c9_usum_rmse_vs_oracle']:.4f}`, params `{c9_params.to_dict()}`",
        "",
        "### Overlapping Train (`2024-01-29 .. 2025-11-02`, n={})".format(hybrids["n_overlap_train"]),
        "| Model | Train RMSE | Train Close Sigma | Lambda Train | Lambda CI | G1 Train+ | Params |",
        "|---|---|---|---|---|---|---|",
    ]
    for cname in candidate_names:
        h = hybrids[cname]
        g1t = h["g1_train"]
        ci = g1t.get("lambda_ci", [0.0, 0.0])
        pstr = ", ".join(f"{k}={h[k]:.3f}" for k in ("b0", "w_v91", "w_player", "alpha") if k in h)
        md.append(
            f"| {cname} | {h['rmse_train']:.3f} | {h['sigma_close_train']:.3f} | "
            f"{h['lambda_train_raw']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {g1t.get('g1_ci_positive')} | {pstr} |"
        )

    md += [
        "",
        f"## 2. Out-of-Sample Validation (`2025-11-03 .. 2026-02-22`, paired n={len(val_rows)})",
        "| Model | RMSE | MAE | Bias (pred-act) | Val Tie-Break | Val Lambda [CI] | Val Corr [CI] | G1 Val+ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k in ("close", *candidate_names):
        m = val_summary[k]
        g1v = m.get("g1_val") or {}
        if g1v:
            lci = g1v["lambda_ci"]
            cci = g1v["corr_ci"]
            lstr = f"{g1v['lambda']:+.3f} [{lci[0]:+.3f}, {lci[1]:+.3f}]"
            cstr = f"{g1v['corr']:+.3f} [{cci[0]:+.3f}, {cci[1]:+.3f}]"
            pos = str(g1v["g1_ci_positive"])
            tb_s = f"{100.0 * m['val_tb_acc']:.2f}%" if m.get("val_tb_acc") is not None else "-"
        else:
            lstr = cstr = pos = tb_s = "-"
        md.append(
            f"| {k} | {m['rmse']:.3f} | {m['mae']:.3f} | {m['bias']:+.2f} | {tb_s} | {lstr} | {cstr} | {pos} |"
        )

    md += [
        "",
        f"## 3. 2026-27 Pre-Freeze Total Accuracy (paired n={len(paired_avail)})",
        "| Model | RMSE | MAE | Bias | Median |err| | P90 |err| |",
        "|---|---|---|---|---|---|",
    ]
    for k, m in accuracy_27.items():
        if m.get("n"):
            md.append(
                f"| {k} | {m['rmse']:.3f} | {m['mae']:.3f} | {m['bias']:+.2f} | {m['median_abs_err']:.2f} | {m['p90_abs_err']:.2f} |"
            )

    md += [
        "",
        f"## 4. 2026-27 Same-Game Polymarket Total Comparison (paired n={len(paired_pm)})",
    ]
    for wlabel, wstart in windows:
        wb = betting_27[wlabel]
        md += [
            "",
            f"### Window: {wlabel} (`>= {wstart}`, n={wb['n']})",
            "| Strategy | Bets | W-L-P | Cover % | Gross PnL | Net PnL | Net ROI | Brier | Log Loss | Over % |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for slabel, *_ in betting_strategies:
            b = wb["models"][slabel]
            wr = f"{100.0 * b['win_rate']:.1f}%" if b["win_rate"] is not None else "-"
            nroi = f"{100.0 * b['net_roi']:+.1f}%" if b["net_roi"] is not None else "-"
            br = f"{b['brier']:.4f}" if b["brier"] is not None else "-"
            ll = f"{b['log_loss']:.4f}" if b["log_loss"] is not None else "-"
            ov = f"{100.0 * b['over_share']:.1f}%" if b["over_share"] is not None else "-"
            md.append(
                f"| {slabel} | {b['bets']} | {b['wins']}-{b['losses']}-{b['pushes']} | {wr} | "
                f"{b['gross_pnl_u']:+.2f}U | {b['net_pnl_u']:+.2f}U | {nroi} | {br} | {ll} | {ov} |"
            )

    (OUT_DIR / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'REPORT.md'} and {OUT_DIR / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
