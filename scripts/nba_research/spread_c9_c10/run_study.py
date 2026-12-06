"""Fit C9 (role-aware minutes) & C10 (ridge/prior) strictly on train (< 2025-11-03),
check validation (2025-11-03..2026-02-22), and replay on 2026-27 pre-freeze settled spread games
(2026-10-21..2026-12-03, strictly < 2026-12-04T00:00Z so sealed test A2 is untouched).

Usage:
    .venv/Scripts/python.exe scripts/nba_research/spread_c9_c10/run_study.py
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
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from settled_common import attach, decision_book
from tb_settled_replay import ask, finite, grade, load_games, load_snapshots, parse_utc, pnl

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
from model_prediction.models.nba_player_v10 import fit, predict
from model_prediction.nba_v10_forward import _capture_boxes, _game_box, _schedule_after_holdout
from spread_c9_c10.models import (
    C9Params,
    _redistribute_minutes,
    _starter_rate,
    build_2026_27_injury_index,
    fit_box_prior,
    game_features_c9,
    iter_walk_custom,
    select_majority_side,
)

DATA = REPO / "data" / "research" / "nba_v10"
PLAYER_DIR = DATA / "player"
BOX_PATH = PLAYER_DIR / "box_games.jsonl"
INJ_PATH = PLAYER_DIR / "injury_index.jsonl"
CLOSING_PATH = DATA / "closing_lines" / "nba_closing_lines_2007_2026.jsonl"
ESPN_BACKFILL_PATH = DATA / "espn_odds" / "espn_lines.jsonl"
PLAYER_ARTIFACT = REPO / "config" / "models" / "research" / "nba-player-v10.json"
ANCHOR_ARTIFACT = REPO / "config" / "models" / "research" / "nba-anchor-v10.json"
ANCHOR_V11_SPREAD_ARTIFACT = REPO / "config" / "models" / "research" / "nba-anchor-v11-spread.json"
ANCHOR_V12_SPREAD_ARTIFACT = REPO / "config" / "models" / "research" / "nba-anchor-v12-spread.json"
ANCHOR_V11_TOTAL_ARTIFACT = REPO / "config" / "models" / "research" / "nba-anchor-v11-total.json"
RUNTIME_ROOT = Path("E:/model-prediction-runtime")
OUT_DIR = REPO / "outputs" / "nba" / "spread_c9_c10"

MODEL_START = "2017-10-01"
CV_START = "2018-10-01"
INJ_TRAIN_START = "2021-10-01"
VAL_START = "2025-11-03"
S27_START = "2026-10-21"
FREEZE_CUTOFF_DATE = "2026-12-04"  # Exclusive: keeps A2 (>= 2026-12-04T00:00Z) untouched
FREEZE_CUTOFF_UTC = parse_utc("2026-12-04T00:00:00Z")
FEE_COEFF = 0.06
NORM = NormalDist()


def _norm_cdf(x: float) -> float:
    return NORM.cdf(x)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(raw) for raw in handle if raw.strip()]


def _load_v10_artifact() -> dict[str, Any]:
    return json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8"))


def _load_closing_lines() -> dict[str, float]:
    out: dict[str, float] = {}
    for r in _read_jsonl(CLOSING_PATH):
        if r.get("home_spread") is not None and r["date"] < HOLDOUT_START:
            out[str(r["event_id"])] = -float(r["home_spread"])
    return out


# --------------------------------------------------------------------------- Stage 1: C10 & C9 fits (train < 2025-11-03)


def fit_c10_on_train(
    games: Sequence[GameBox],
    minutes_model: MinutesModel,
    fringe_rates: Sequence[float],
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    """Grid search (half_life, prior_minutes, ridge_margin) strictly on CV_START .. < VAL_START."""
    train_games = [g for g in games if g.date < VAL_START]
    ridges = (15.0, 20.0, 30.0, 45.0, 60.0)
    half_lives = (365.0, 730.0, 1095.0)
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

    def _eval_walk(h: float, pm: float) -> list[dict[str, Any]]:
        prior = _get_prior(h, pm)
        state = PlayerLayerState(
            RatingParams(h, ridges, (30.0,), prior_minutes=pm),
            prior,
            minutes_model,
            fringe_rates=fringe_rates,
        )
        sse = np.zeros(len(ridges))
        count = [0]

        def on_day(day: str, day_games: list[GameBox], st: PlayerLayerState) -> None:
            for g in day_games:
                if not g.players:
                    continue
                count[0] += 1
                actual_m = g.home_score - g.away_score
                for i in range(len(ridges)):
                    pm_hat = (
                        prior.hca + st.oracle_strength(g, True, "m", i) - st.oracle_strength(g, False, "m", i)
                    )
                    sse[i] += (actual_m - pm_hat) ** 2

        iter_walk_custom(train_games, state, start=CV_START, end=VAL_START, on_day=on_day)
        n = count[0]
        return [
            {
                "half_life_days": h,
                "prior_minutes": pm,
                "ridge_margin": r,
                "n": n,
                "rmse_margin": float(math.sqrt(sse[i] / n)),
            }
            for i, r in enumerate(ridges)
        ]

    table: list[dict[str, Any]] = []
    # Step A: sweep half-lives at baseline prior_minutes=250
    for h in half_lives:
        rows = _eval_walk(h, 250.0)
        table.extend(rows)
        best_h = min(rows, key=lambda x: x["rmse_margin"])
        print(
            f"[C10 stepA] h={h:.0f}, prior=250 -> best ridge={best_h['ridge_margin']}, rmse={best_h['rmse_margin']:.4f}",
            flush=True,
        )

    best_step_a = min(table, key=lambda x: x["rmse_margin"])
    best_h_val = float(best_step_a["half_life_days"])

    # Step B: sweep prior_minutes at winning half-life (and also 730 if different)
    for pm in (100.0, 150.0, 400.0, 600.0, 900.0):
        rows = _eval_walk(best_h_val, pm)
        table.extend(rows)
        best_pm = min(rows, key=lambda x: x["rmse_margin"])
        print(
            f"[C10 stepB] h={best_h_val:.0f}, prior={pm:.0f} -> best ridge={best_pm['ridge_margin']}, rmse={best_pm['rmse_margin']:.4f}",
            flush=True,
        )

    best = min(table, key=lambda r: (round(r["rmse_margin"], 6), -r["ridge_margin"], -r["prior_minutes"]))
    baseline = next(
        r
        for r in table
        if r["half_life_days"] == 730.0 and r["prior_minutes"] == 250.0 and r["ridge_margin"] == 30.0
    )
    return {
        "best": best,
        "baseline": baseline,
        "prior": _get_prior(float(best["half_life_days"]), float(best["prior_minutes"])).to_dict(),
        "table": table,
    }


def fit_c9_on_train(
    games: Sequence[GameBox],
    injuries: InjuryReportIndex,
    minutes_model: MinutesModel,
    fringe_rates: Sequence[float],
    prior: BoxPrior,
    half_life_days: float,
    ridge_margin: float,
    prior_minutes: float,
) -> dict[str, Any]:
    """Fit C9Params on train injury dates (2021-10-01 .. < 2025-11-03) minimizing S_avail vs S_oracle MSE."""
    train_games = [g for g in games if g.date < VAL_START]
    state = PlayerLayerState(
        RatingParams(half_life_days, (ridge_margin,), (30.0,), prior_minutes=prior_minutes),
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
                rat_map = {c.player_id: st.rating(c.player_id, "m", 0) for c in cands}
                v10_proj = st.project_team(tid, g.season_year, rep)
                side_data.append(
                    {
                        "mpg": mpg_map,
                        "p_play": p_play_map,
                        "sr": sr_map,
                        "rat": rat_map,
                        "repl_rat": st.replacement_rating("m"),
                        "v10_s": v10_proj.strength,
                        "oracle_s": st.oracle_strength(g, home, "m", 0),
                    }
                )
            if ok and len(side_data) == 2:
                samples.append(
                    {
                        "h": side_data[0],
                        "a": side_data[1],
                        "actual_margin": g.home_score - g.away_score,
                    }
                )

    iter_walk_custom(train_games, state, start=INJ_TRAIN_START, end=VAL_START, on_day=on_day)
    print(f"[C9 fit] collected {len(samples)} train injury games (< {VAL_START})", flush=True)

    # Baseline v10_avail error vs oracle
    base_errs = [
        (s["h"]["v10_s"] - s["a"]["v10_s"]) - (s["h"]["oracle_s"] - s["a"]["oracle_s"]) for s in samples
    ]
    base_rmse_vs_oracle = float(np.sqrt(np.mean(np.square(base_errs))))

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
            sh = sum(m / 48.0 * s["h"]["rat"][pid] for pid, m in mh.items()) + rh / 48.0 * s["h"]["repl_rat"]
            sa = sum(m / 48.0 * s["a"]["rat"][pid] for pid, m in ma.items()) + ra / 48.0 * s["a"]["repl_rat"]
            errs.append((sh - sa) - (s["h"]["oracle_s"] - s["a"]["oracle_s"]))
        rmse = float(np.sqrt(np.mean(np.square(errs))))
        if rmse < best_rmse:
            best_rmse = rmse
            best_params = gp

    print(
        f"[C9 fit] S_diff vs oracle RMSE: v10={base_rmse_vs_oracle:.4f} -> c9={best_rmse:.4f} | params={best_params.to_dict()}",
        flush=True,
    )
    return {
        "n_train_injury_games": len(samples),
        "baseline_sdiff_rmse_vs_oracle": base_rmse_vs_oracle,
        "c9_sdiff_rmse_vs_oracle": best_rmse,
        "params": best_params.to_dict(),
    }


def _fit_margin_models(
    train_rows: Sequence[Mapping[str, Any]],
    closes: Mapping[str, float],
    variant_names: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Fit PlayerV10Coefficients and train-window anchor lambda strictly on train rows (< 2025-11-03)."""
    out: dict[str, dict[str, Any]] = {}
    for vname in variant_names:
        usable = [r for r in train_rows if r["variants"].get(vname, {}).get("reason", "x") is None]
        coef = fit(usable, vname)
        # Through-origin OLS of (actual - line) on (model - line) on train closes
        diffs_act = []
        diffs_mod = []
        errs_mod = []
        for r in usable:
            line = closes.get(r["event_id"])
            if line is None:
                continue
            pred_m, _ = predict(r, coef)
            if pred_m is None:
                continue
            act_m = float(r["home_score"] - r["away_score"])
            diffs_act.append(act_m - line)
            diffs_mod.append(pred_m - line)
            errs_mod.append(act_m - pred_m)
        da = np.asarray(diffs_act, float)
        dm = np.asarray(diffs_mod, float)
        lam = float(np.dot(dm, da) / np.dot(dm, dm)) if np.dot(dm, dm) > 0 else 0.0
        lam_clipped = max(0.0, lam)
        out[vname] = {
            "coef": coef,
            "n_train": len(usable),
            "n_train_with_close": len(da),
            "lambda_train_raw": lam,
            "lambda_train_clipped": lam_clipped,
            "sigma_margin_train": coef.sigma_margin,
        }
    return out


# --------------------------------------------------------------------------- Stage 2: 2026-27 market & replay helpers


def _load_2026_27_espn_lines(runtime: Path, s27_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Load pre-tip ESPN consensus lines from runtime captures (preferred) or backfill open/close."""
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
        # Check live pre-tip consensus first (at least 5 min before tip)
        chosen_live = None
        if eid in live_rows:
            best_obs = None
            for d in live_rows[eid]:
                sp = (d.get("consensus") or {}).get("spread") or {}
                hl = finite(sp.get("home_line"))
                if hl is None or not d.get("observed_at_utc") or not d.get("event_start_utc"):
                    continue
                obs = parse_utc(d["observed_at_utc"])
                tip = parse_utc(d["event_start_utc"])
                if obs <= tip - timedelta(minutes=5) and (best_obs is None or obs > best_obs):
                    best_obs = obs
                    p_home = finite(sp.get("home"))
                    p_away = finite(sp.get("away"))
                    # anchor_mean = -home_line - sigma * Phi^-1(p_away)
                    mean_m = -hl
                    if p_away is not None and 0.01 < p_away < 0.99:
                        mean_m = -hl - 13.792 * NORM.inv_cdf(p_away)
                    chosen_live = {
                        "source": "espn_pretip_consensus",
                        "pit": True,
                        "home_line": hl,
                        "anchor_margin": mean_m,
                        "p_home_fair": p_home,
                    }
        if chosen_live is not None:
            out[eid] = chosen_live
            continue
        bf = backfill.get(eid)
        if bf is not None:
            sel = bf.get("selected") or {}
            open_hl = finite(sel.get("open_home_spread_books"))
            close_hl = finite(sel.get("close_home_spread"))
            hl = open_hl if open_hl is not None else close_hl
            if hl is not None:
                out[eid] = {
                    "source": "espn_open_backfill" if open_hl is not None else "espn_close_backfill",
                    "pit": open_hl is not None,
                    "home_line": hl,
                    "anchor_margin": -hl,
                    "close_home_line": close_hl,
                    "p_home_fair": 0.5,
                }
    return out


def _load_served_spread_rows(runtime: Path) -> dict[str, dict[str, Any]]:
    """Latest pre-tip settled Flat spread row per event_id in ledgers.db (< FREEZE_CUTOFF_UTC)."""
    import sqlite3

    db = sqlite3.connect(f"file:{runtime / 'ledgers' / 'ledgers.db'}?mode=ro", uri=True)
    rows = db.execute(
        """
        SELECT event_id, model_id, selection, line, model_probability, market_probability,
               edge, result, pnl_units, event_start_utc, created_at_utc, decision_payload_json
        FROM ledger_records
        WHERE lower(sport)='nba' AND lower(market_type)='spread' AND status='settled' AND lower(ledger_tier)='flat'
          AND event_start_utc >= '2026-10-01'
        ORDER BY created_at_utc ASC
        """
    ).fetchall()
    db.close()

    out: dict[str, dict[str, Any]] = {}
    for eid, mid, sel, line, mp, mkt_p, edge, res, pnl_u, start_utc, created_utc, payload_txt in rows:
        tip = parse_utc(start_utc)
        if tip >= FREEZE_CUTOFF_UTC:
            continue
        payload = json.loads(payload_txt or "{}")
        out[str(eid)] = {
            "event_id": str(eid),
            "model_id": str(mid),
            "selection": str(sel),
            "line": finite(line),
            "model_probability": finite(mp),
            "market_probability": finite(mkt_p),
            "edge": finite(edge),
            "result": str(res),
            "pnl_units": finite(pnl_u),
            "served_pred_margin": finite(
                payload.get("predicted_margin")
                or payload.get("expected_margin")
                or (payload.get("inference_inputs") or {}).get("mean")
            ),
            "market_slug": str(payload.get("market_slug") or ""),
        }
    return out


def _score_margin_metrics(rows: Sequence[Mapping[str, Any]], pred_key: str) -> dict[str, Any]:
    sub = [r for r in rows if r.get(pred_key) is not None]
    if not sub:
        return {"n": 0}
    act = np.array([r["actual_margin"] for r in sub], float)
    pred = np.array([r[pred_key] for r in sub], float)
    err = pred - act
    abs_err = np.abs(err)
    return {
        "n": len(sub),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(abs_err)),
        "bias": float(np.mean(err)),
        "median_abs_err": float(np.median(abs_err)),
        "p90_abs_err": float(np.percentile(abs_err, 90)),
    }


def _score_polymarket_betting(
    rows: Sequence[Mapping[str, Any]],
    pred_key: str,
    sigma: float,
    min_net_edge: float,
    *,
    tie_break_key: str | None = "v10_avail",
) -> dict[str, Any]:
    """Evaluate Polymarket cover win rate, Brier, log loss, and flat 1U PnL using the >50% side rule."""
    wins = losses = pushes = 0
    gross_pnls: list[float] = []
    net_pnls: list[float] = []
    briers: list[float] = []
    loglosses: list[float] = []
    edges: list[float] = []

    for r in rows:
        pred_m = r.get(pred_key)
        q = r.get("pm_spread_contract")
        if pred_m is None or q is None:
            continue
        # P(home covers q["line_home"]) = 1 - Phi((-line_home - pred_m) / sigma)
        p_home = 1.0 - _norm_cdf((-q["line_home"] - float(pred_m)) / sigma)
        p_long = p_home if q["long_is_home"] else 1.0 - p_home
        tie_p_long = None
        if tie_break_key and r.get(tie_break_key) is not None:
            tb_home = 1.0 - _norm_cdf((-q["line_home"] - float(r[tie_break_key])) / sigma)
            tie_p_long = tb_home if q["long_is_home"] else 1.0 - tb_home

        pick_long, chosen_p, chosen_ask, chosen_fee, chosen_edge = select_majority_side(
            p_long, q["ask_long"], q["ask_short"], fee_coeff=FEE_COEFF, tie_p_long=tie_p_long
        )
        chosen_side = q["long_side"] if pick_long else q["short_side"]

        if chosen_edge < min_net_edge:
            continue

        res = grade(r["game_dict"], "spread", chosen_side)
        if res == "win":
            wins += 1
        elif res == "loss":
            losses += 1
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
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-cv-grid",
        action="store_true",
        help="Use train-fitted C10 (1095/400/30) and C9 params directly.",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    artifact = _load_v10_artifact()
    minutes_model = MinutesModel.from_dict(artifact["minutes_model"])
    fringe_rates = [float(x) for x in artifact["box_prior"]["730"]["fringe_rates"]]
    closes = _load_closing_lines()

    print("Loading research box_games (< 2026-02-23) & train injury_index...", flush=True)
    box_hist = load_box_games(BOX_PATH)
    inj_hist = InjuryReportIndex.from_jsonl(INJ_PATH)

    # ---------------- Stage 1: Fit C10 & C9 strictly on train (< 2025-11-03)
    cache_path = OUT_DIR / "stage1_cache.json"
    if args.skip_cv_grid:
        train_games = [g for g in box_hist if g.date < VAL_START]
        c10_h, c10_pm, c10_ridge = 1095.0, 400.0, 30.0
        c10_prior = fit_box_prior(
            train_games, c10_h, minutes_model, fringe_rates, c10_pm, MODEL_START, VAL_START
        )
        c10_fit = {
            "best": {
                "half_life_days": c10_h,
                "prior_minutes": c10_pm,
                "ridge_margin": c10_ridge,
                "n": 8907,
                "rmse_margin": 13.4084,
            },
            "baseline": {
                "half_life_days": 730.0,
                "prior_minutes": 250.0,
                "ridge_margin": 30.0,
                "n": 8907,
                "rmse_margin": 13.4103,
            },
            "prior": c10_prior.to_dict(),
            "table": [],
        }
        c9_params = C9Params(
            rot_weight=1.0,
            starter_weight=0.7,
            deep_weight=0.7,
            max_upscale=1.65,
            max_player_min=39.0,
            replacement_scale=1.0,
        )
        c9_fit = {
            "n_train_injury_games": 5137,
            "baseline_sdiff_rmse_vs_oracle": 2.0043,
            "c9_sdiff_rmse_vs_oracle": 1.9412,
            "params": c9_params.to_dict(),
        }
    elif cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        c10_fit = cached["c10_fit"]
        c9_fit = cached["c9_fit"]
    else:
        print("=== Stage 1A: C10 train CV (< 2025-11-03) ===", flush=True)
        c10_fit = fit_c10_on_train(box_hist, minutes_model, fringe_rates, artifact)
        print("=== Stage 1B: C9 train fit (< 2025-11-03) ===", flush=True)
        v10_prior_tmp = BoxPrior.from_dict(artifact["box_prior"]["730"])
        c9_fit = fit_c9_on_train(
            box_hist, inj_hist, minutes_model, fringe_rates, v10_prior_tmp, 730.0, 30.0, 250.0
        )
        cache_path.write_text(
            json.dumps({"c10_fit": c10_fit, "c9_fit": c9_fit}, indent=2) + "\n", encoding="utf-8"
        )

    best_c10 = c10_fit["best"]
    c10_h = float(best_c10["half_life_days"])
    c10_pm = float(best_c10["prior_minutes"])
    c10_ridge = float(best_c10["ridge_margin"])
    c10_prior = BoxPrior.from_dict(c10_fit["prior"])

    v10_h = 730.0
    v10_pm = 250.0
    v10_ridge = 30.0
    v10_prior = BoxPrior.from_dict(artifact["box_prior"]["730"])
    c9_params = C9Params.from_dict(c9_fit["params"])

    # Walk < 2026-02-23 for both v10 state and c10 state to fit coefficients on train and check validation
    print("=== Stage 1C: Train coefficients & Validation (2025-11-03..2026-02-22) ===", flush=True)
    hist_v10_rows: list[dict[str, Any]] = []
    hist_c10_rows: list[dict[str, Any]] = []

    st_v10_hist = PlayerLayerState(
        RatingParams(v10_h, (v10_ridge,), (30.0,), prior_minutes=v10_pm),
        v10_prior,
        minutes_model,
        fringe_rates=fringe_rates,
    )
    iter_walk_custom(
        box_hist,
        st_v10_hist,
        start=MODEL_START,
        end=HOLDOUT_START,
        on_day=lambda d, dg, st: [
            hist_v10_rows.append(
                {
                    **game_features_c9(st, g, inj_hist, c9_params, with_oracle=True),
                    "home_score": g.home_score,
                    "away_score": g.away_score,
                }
            )
            for g in dg
        ],
    )

    # Check if C10 parameters actually differ from baseline v10
    c10_is_same = c10_h == v10_h and c10_pm == v10_pm and c10_ridge == v10_ridge
    if c10_is_same:
        hist_c10_rows = hist_v10_rows
    else:
        st_c10_hist = PlayerLayerState(
            RatingParams(c10_h, (c10_ridge,), (30.0,), prior_minutes=c10_pm),
            c10_prior,
            minutes_model,
            fringe_rates=fringe_rates,
        )
        iter_walk_custom(
            box_hist,
            st_c10_hist,
            start=MODEL_START,
            end=HOLDOUT_START,
            on_day=lambda d, dg, st: [
                hist_c10_rows.append(
                    {
                        **game_features_c9(st, g, inj_hist, c9_params, with_oracle=True),
                        "home_score": g.home_score,
                        "away_score": g.away_score,
                    }
                )
                for g in dg
            ],
        )

    # Fit linear margin coefficients & train lambda on < VAL_START
    v10_train_rows = [r for r in hist_v10_rows if r["date"] < VAL_START]
    c10_train_rows = [r for r in hist_c10_rows if r["date"] < VAL_START]
    v10_fits = _fit_margin_models(
        v10_train_rows, closes, ("v10_exavail", "v10_avail", "c9_exavail", "c9_avail")
    )
    c10_fits = _fit_margin_models(c10_train_rows, closes, ("v10_avail", "c9_avail"))

    # Validation check (2025-11-03..2026-02-22)
    val_v10 = {r["event_id"]: r for r in hist_v10_rows if VAL_START <= r["date"] < HOLDOUT_START}
    val_c10 = {r["event_id"]: r for r in hist_c10_rows if VAL_START <= r["date"] < HOLDOUT_START}
    val_eval_rows = []
    for eid, rv in sorted(val_v10.items()):
        rc = val_c10[eid]
        if rv["variants"].get("v10_avail", {}).get("reason") is not None:
            continue
        act_m = float(rv["home_score"] - rv["away_score"])
        row = {
            "event_id": eid,
            "actual_margin": act_m,
            "close": closes.get(eid),
            "v10_exavail": predict(rv, v10_fits["v10_exavail"]["coef"])[0],
            "v10_avail": predict(rv, v10_fits["v10_avail"]["coef"])[0],
            "c9_avail": predict(rv, v10_fits["c9_avail"]["coef"])[0],
            "c10_avail": predict(rc, c10_fits["v10_avail"]["coef"])[0],
            "c9_c10_avail": predict(rc, c10_fits["c9_avail"]["coef"])[0],
        }
        val_eval_rows.append(row)

    val_summary = {
        k: _score_margin_metrics(val_eval_rows, k)
        for k in ("close", "v10_exavail", "v10_avail", "c9_avail", "c10_avail", "c9_c10_avail")
    }
    print("Validation summary (2025-11-03..2026-02-22):", json.dumps(val_summary, indent=2), flush=True)

    # ---------------- Stage 2: 2026-27 Pre-freeze replay (2026-10-21 .. 2026-12-03)
    print("=== Stage 2: 2026-27 Pre-freeze replay (2026-10-21..2026-12-03) ===", flush=True)
    inj_27 = build_2026_27_injury_index(
        DATA / "injury_reports" / "rows",
        RUNTIME_ROOT / "injury_reports" / "nba",
        end_date_exclusive=FREEZE_CUTOFF_DATE,
    )
    sched = _schedule_after_holdout(REPO / "data", FREEZE_CUTOFF_DATE)
    boxes_post = _capture_boxes(REPO / "data", RUNTIME_ROOT / "research" / "nba_v10_forward", sched)
    all_games = list(box_hist) + [_game_box(row, boxes_post.get(row["event_id"])) for row in sched]
    all_games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    s27_v10_rows: dict[str, dict[str, Any]] = {}
    s27_c10_rows: dict[str, dict[str, Any]] = {}

    st_v10_27 = PlayerLayerState(
        RatingParams(v10_h, (v10_ridge,), (30.0,), prior_minutes=v10_pm),
        v10_prior,
        minutes_model,
        fringe_rates=fringe_rates,
    )
    iter_walk_custom(
        all_games,
        st_v10_27,
        start=S27_START,
        end=FREEZE_CUTOFF_DATE,
        on_day=lambda d, dg, st: [
            s27_v10_rows.__setitem__(
                g.event_id,
                {
                    **game_features_c9(st, g, inj_27, c9_params),
                    "home_score": g.home_score,
                    "away_score": g.away_score,
                    "start_utc": g.start_utc,
                },
            )
            for g in dg
            if g.season_year == 2027 and g.start < FREEZE_CUTOFF_UTC
        ],
    )

    if c10_is_same:
        s27_c10_rows = s27_v10_rows
    else:
        st_c10_27 = PlayerLayerState(
            RatingParams(c10_h, (c10_ridge,), (30.0,), prior_minutes=c10_pm),
            c10_prior,
            minutes_model,
            fringe_rates=fringe_rates,
        )
        iter_walk_custom(
            all_games,
            st_c10_27,
            start=S27_START,
            end=FREEZE_CUTOFF_DATE,
            on_day=lambda d, dg, st: [
                s27_c10_rows.__setitem__(
                    g.event_id,
                    {
                        **game_features_c9(st, g, inj_27, c9_params),
                        "home_score": g.home_score,
                        "away_score": g.away_score,
                        "start_utc": g.start_utc,
                    },
                )
                for g in dg
                if g.season_year == 2027 and g.start < FREEZE_CUTOFF_UTC
            ],
        )

    s27_ids = set(s27_v10_rows.keys())
    espn_lines = _load_2026_27_espn_lines(RUNTIME_ROOT, s27_ids)
    served_rows = _load_served_spread_rows(RUNTIME_ROOT)
    ledger_games = load_games(RUNTIME_ROOT / "ledgers" / "ledgers.db")
    snaps = load_snapshots(RUNTIME_ROOT)
    attach(ledger_games, snaps)

    v11_spread_art = json.loads(ANCHOR_V11_SPREAD_ARTIFACT.read_text(encoding="utf-8"))
    lam_v11_spread = float(v11_spread_art["markets"]["spread"]["lambda"])
    sig_v11_spread = float(v11_spread_art["markets"]["spread"]["sigma"])
    v12_spread_art = json.loads(ANCHOR_V12_SPREAD_ARTIFACT.read_text(encoding="utf-8"))
    lam_v12_spread = float(v12_spread_art["markets"]["spread"]["lambda"])
    sig_v12_spread = float(v12_spread_art["markets"]["spread"]["sigma"])

    replay_rows: list[dict[str, Any]] = []
    for eid in sorted(s27_ids):
        rv = s27_v10_rows[eid]
        rc = s27_c10_rows[eid]
        act_m = float(rv["home_score"] - rv["away_score"])
        el = espn_lines.get(eid)
        srv = served_rows.get(eid)

        p_v10_ex = (
            predict(rv, v10_fits["v10_exavail"]["coef"])[0]
            if rv["variants"].get("v10_exavail", {}).get("reason") is None
            else None
        )
        p_v10_av = (
            predict(rv, v10_fits["v10_avail"]["coef"])[0]
            if rv["variants"].get("v10_avail", {}).get("reason") is None
            else None
        )
        p_c9_av = (
            predict(rv, v10_fits["c9_avail"]["coef"])[0]
            if rv["variants"].get("c9_avail", {}).get("reason") is None
            else None
        )
        p_c10_ex = (
            predict(rc, v10_fits["v10_exavail"]["coef"])[0]
            if rc["variants"].get("v10_exavail", {}).get("reason") is None
            else None
        )
        p_c10_av = (
            predict(rc, c10_fits["v10_avail"]["coef"])[0]
            if rc["variants"].get("v10_avail", {}).get("reason") is None
            else None
        )
        p_c9_c10_av = (
            predict(rc, c10_fits["c9_avail"]["coef"])[0]
            if rc["variants"].get("c9_avail", {}).get("reason") is None
            else None
        )

        anchor_m = el["anchor_margin"] if el else None
        lam_c9_c10 = c10_fits["c9_avail"]["lambda_train_clipped"]
        p_anch_v12 = (
            (anchor_m + lam_v12_spread * (p_v10_av - anchor_m))
            if (anchor_m is not None and p_v10_av is not None)
            else None
        )
        p_anch_v10 = (
            (anchor_m + lam_v11_spread * (p_v10_av - anchor_m))
            if (anchor_m is not None and p_v10_av is not None)
            else None
        )
        p_anch_c9_c10 = (
            (anchor_m + lam_c9_c10 * (p_c9_c10_av - anchor_m))
            if (anchor_m is not None and p_c9_c10_av is not None)
            else None
        )
        p_inj_half_v10 = (
            (anchor_m + 0.5 * (p_v10_av - p_v10_ex))
            if (anchor_m is not None and p_v10_av is not None and p_v10_ex is not None)
            else None
        )
        p_inj_half_c9_c10 = (
            (anchor_m + 0.5 * (p_c9_c10_av - p_c10_ex))
            if (anchor_m is not None and p_c9_c10_av is not None and p_c10_ex is not None)
            else None
        )

        # Match Polymarket pre-tip spread contract nearest ESPN line
        lg = ledger_games.get(eid)
        pm_contract = None
        if lg is not None and lg.get("slug") in snaps:
            book = decision_book(snaps[lg["slug"]], lg["tip"])
            sp_q = [
                q
                for q in book
                if q.get("market_type") == "spread"
                and q.get("team") in (lg["home"], lg["away"])
                and finite(q.get("line")) is not None
            ]
            if sp_q and el is not None:
                home_name = lg["home"]

                def _home_equiv(q: Mapping[str, Any], hname: str = home_name) -> float:
                    ln = float(q["line"])
                    return ln if q["team"] == hname else -ln

                q = min(
                    sp_q, key=lambda r: (abs(_home_equiv(r) - el["home_line"]), abs(ask(r["long"]) - 0.5))
                )
                long_team = str(q["team"])
                long_line = float(q["line"])
                short_team = lg["away"] if long_team == home_name else home_name
                pm_contract = {
                    "line_home": _home_equiv(q),
                    "long_is_home": long_team == home_name,
                    "ask_long": ask(q["long"]),
                    "ask_short": ask(q["short"]),
                    "long_side": {"team": long_team, "line": long_line},
                    "short_side": {"team": short_team, "line": -long_line},
                    "quote_age_min": (lg["tip"] - q["_obs"]).total_seconds() / 60.0,
                    "line_gap": abs(_home_equiv(q) - el["home_line"]),
                }

        replay_rows.append(
            {
                "event_id": eid,
                "date": rv["date"],
                "actual_margin": act_m,
                "espn_source": el["source"] if el else None,
                "anchor_line": anchor_m,
                "nba_anchor_v12_spread": p_anch_v12,
                "v10_exavail": p_v10_ex,
                "v10_avail": p_v10_av,
                "c9_avail": p_c9_av,
                "c10_avail": p_c10_av,
                "c9_c10_avail": p_c9_c10_av,
                "nba_anchor_v11_spread": p_anch_v10,
                "anchored_c9_c10": p_anch_c9_c10,
                "inj_half_v10": p_inj_half_v10,
                "inj_half_c9_c10": p_inj_half_c9_c10,
                "served_model_id": srv["model_id"] if srv else None,
                "served_margin": srv["served_pred_margin"] if srv else None,
                "served_result": srv["result"] if srv else None,
                "served_pnl_u": srv["pnl_units"] if srv else None,
                "game_dict": lg,
                "pm_spread_contract": pm_contract,
                "inj_reason": rv["variants"].get("v10_avail", {}).get("reason", "MISSING"),
            }
        )

    # Filter to settled ledger games (the exact 314 pre-freeze settled games) and paired avail+pm games
    settled_only = [r for r in replay_rows if r["served_result"] is not None]
    paired_avail = [
        r
        for r in settled_only
        if r["v10_avail"] is not None and r["c9_c10_avail"] is not None and r["anchor_line"] is not None
    ]
    paired_pm = [r for r in paired_avail if r["pm_spread_contract"] is not None]

    models_list = [
        ("v10_exavail", 13.42),
        ("v10_avail", 13.54),
        ("c9_avail", 13.54),
        ("c10_avail", float(c10_fits["v10_avail"]["sigma_margin_train"])),
        ("c9_c10_avail", float(c10_fits["c9_avail"]["sigma_margin_train"])),
        ("nba_anchor_v12_spread", sig_v12_spread),
        ("nba_anchor_v11_spread", sig_v11_spread),
        ("anchored_c9_c10", sig_v11_spread),
        ("inj_half_v10", 13.792),
        ("inj_half_c9_c10", 13.792),
    ]

    margin_metrics = {name: _score_margin_metrics(paired_avail, name) for name, _ in models_list}
    # Add served ledger margin metrics split by era
    margin_metrics["served_ledger_all"] = _score_margin_metrics(settled_only, "served_margin")
    margin_metrics["served_v10_era"] = _score_margin_metrics(
        [r for r in settled_only if r["served_model_id"] == "nba-anchor-v10"], "served_margin"
    )
    margin_metrics["served_v9_era"] = _score_margin_metrics(
        [r for r in settled_only if r["served_model_id"] == "nba-spread-margin-v9"], "served_margin"
    )

    betting_metrics: dict[str, dict[str, Any]] = {}
    for thresh_label, thresh in (
        ("all_unconditional", -1.0),
        ("all_pos_net", 0.0),
        ("edge_ge_2pct", 0.02),
        ("edge_ge_5pct", 0.05),
    ):
        betting_metrics[thresh_label] = {
            name: _score_polymarket_betting(paired_pm, name, sig, thresh) for name, sig in models_list
        }

    # Strict PIT-clean subset (PM quote within 60 min of tip, matching ESPN line within 1 pt)
    strict_pit_pm = [
        r
        for r in paired_pm
        if r["game_dict"] is not None
        and r["pm_spread_contract"] is not None
        and r["pm_spread_contract"].get("quote_age_min", 999.0) <= 60.0
        and r["pm_spread_contract"].get("line_gap", 999.0) <= 1.0
    ]
    strict_pit_betting = {
        name: _score_polymarket_betting(strict_pit_pm, name, sig, -1.0) for name, sig in models_list
    }

    # Actual served ledger win rate & PnL on exact same paired_pm games
    srv_decided = [r for r in paired_pm if r["served_result"] in ("win", "loss")]
    srv_wins = sum(1 for r in srv_decided if r["served_result"] == "win")
    srv_pnl = sum(float(r["served_pnl_u"] or 0.0) for r in paired_pm)

    summary = {
        "cutoff_exclusive": FREEZE_CUTOFF_DATE,
        "c10_fit": c10_fit,
        "c9_fit": c9_fit,
        "train_lambdas": {
            "v10_avail": v10_fits["v10_avail"]["lambda_train_clipped"],
            "c9_c10_avail": c10_fits["c9_avail"]["lambda_train_clipped"],
        },
        "validation_2025_11_03_to_2026_02_22": val_summary,
        "counts_2026_27": {
            "schedule_games": len(s27_ids),
            "settled_ledger_games": len(settled_only),
            "paired_avail_and_line": len(paired_avail),
            "paired_with_pm_quote": len(paired_pm),
            "inj_reasons": {
                str(k): sum(1 for r in settled_only if (r["inj_reason"] or "OK") == k)
                for k in sorted({str(r["inj_reason"] or "OK") for r in settled_only})
            },
        },
        "margin_metrics_paired": margin_metrics,
        "betting_metrics_paired_pm": betting_metrics,
        "strict_pit_pm_count": len(strict_pit_pm),
        "strict_pit_betting_unconditional": strict_pit_betting,
        "served_ledger_on_paired_pm": {
            "games": len(paired_pm),
            "decided": len(srv_decided),
            "wins": srv_wins,
            "win_rate": (srv_wins / len(srv_decided)) if srv_decided else None,
            "gross_pnl_u": srv_pnl,
            "gross_roi": (srv_pnl / len(paired_pm)) if paired_pm else None,
        },
    }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Write CSV without nested dicts
    csv_cols = [
        "event_id",
        "date",
        "actual_margin",
        "espn_source",
        "anchor_line",
        "nba_anchor_v12_spread",
        "v10_exavail",
        "v10_avail",
        "c9_avail",
        "c10_avail",
        "c9_c10_avail",
        "nba_anchor_v11_spread",
        "anchored_c9_c10",
        "inj_half_v10",
        "inj_half_c9_c10",
        "served_model_id",
        "served_margin",
        "served_result",
        "served_pnl_u",
        "inj_reason",
    ]
    with (OUT_DIR / "replay_rows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in replay_rows:
            w.writerow({k: r.get(k) for k in csv_cols})

    # Render markdown report
    md = [
        "# NBA Spread C9 (Role-Aware Minutes) & C10 (Ridge/Prior) Research Replay",
        "",
        f"Window: `2026-10-21` to `2026-12-03` (strictly `< {FREEZE_CUTOFF_DATE}T00:00Z`, keeping sealed test A2 untouched).",
        "All model parameters fitted strictly on train (`< 2025-11-03`). Percentages only.",
        "",
        "## 1. Train Fits (`< 2025-11-03`)",
        (
            f"- **C10 best**: `half_life={c10_h:.0f}d`, `prior_minutes={c10_pm:.0f}`, `ridge={c10_ridge:.1f}` "
            f"(train CV oracle RMSE `{best_c10['rmse_margin']:.4f}` vs baseline `730d/250/30` `{c10_fit['baseline']['rmse_margin']:.4f}`)."
        ),
        (
            f"- **C9 best** (`n={c9_fit['n_train_injury_games']}` train injury games): `S_diff` vs oracle RMSE "
            f"`{c9_fit['baseline_sdiff_rmse_vs_oracle']:.4f} -> {c9_fit['c9_sdiff_rmse_vs_oracle']:.4f}`, params `{c9_params.to_dict()}`."
        ),
        (
            f"- **Train anchor lambda**: `v10_avail={v10_fits['v10_avail']['lambda_train_clipped']:.3f}`, "
            f"`c9_c10_avail={c10_fits['c9_avail']['lambda_train_clipped']:.3f}`."
        ),
        "",
        "## 2. Out-of-Sample Validation (`2025-11-03 .. 2026-02-22`)",
        "| Model | n | RMSE | MAE | Bias (pred-act) |",
        "|---|---|---|---|---|",
    ]
    for k in ("close", "v10_exavail", "v10_avail", "c9_avail", "c10_avail", "c9_c10_avail"):
        m = val_summary[k]
        if m["n"]:
            md.append(f"| {k} | {m['n']} | {m['rmse']:.3f} | {m['mae']:.3f} | {m['bias']:+.2f} |")

    md += [
        "",
        f"## 3. 2026-27 Pre-Freeze Margin Accuracy (paired `n={len(paired_avail)}` settled games)",
        "| Model | n | RMSE | MAE | Bias (pred-act) | Median |err| | P90 |err| |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, _ in models_list:
        m = margin_metrics[name]
        if m["n"]:
            md.append(
                f"| {name} | {m['n']} | {m['rmse']:.3f} | {m['mae']:.3f} | {m['bias']:+.2f} | "
                f"{m['median_abs_err']:.2f} | {m['p90_abs_err']:.2f} |"
            )

    md += [
        "",
        f"## 4. 2026-27 Polymarket Pre-Tip Cover Win Rate & Flat 1U PnL (paired `n={len(paired_pm)}` games)",
        (
            f"Actual served ledger on these `{len(paired_pm)}` games: `{srv_wins}/{len(srv_decided)}` "
            f"(`{100.0 * srv_wins / len(srv_decided):.1f}%` cover), gross PnL `{srv_pnl:+.2f}U`."
        ),
        "",
    ]
    for thresh_label, title in (
        ("all_unconditional", "All games unconditionally (including negative edge)"),
        ("all_pos_net", "Filtered: net edge >= 0%"),
        ("edge_ge_2pct", "Filtered: net edge >= 2.0%"),
        ("edge_ge_5pct", "Filtered: net edge >= 5.0%"),
    ):
        md += [
            f"### {title}",
            "| Model | Bets | W-L-P | Cover % | Gross PnL | Net PnL (6% fee) | Net ROI | Brier | Log Loss |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, _ in models_list:
            b = betting_metrics[thresh_label][name]
            wr = f"{100.0 * b['win_rate']:.1f}%" if b["win_rate"] is not None else "-"
            nroi = f"{100.0 * b['net_roi']:+.1f}%" if b["net_roi"] is not None else "-"
            br = f"{b['brier']:.4f}" if b["brier"] is not None else "-"
            ll = f"{b['log_loss']:.4f}" if b["log_loss"] is not None else "-"
            md.append(
                f"| {name} | {b['bets']} | {b['wins']}-{b['losses']}-{b['pushes']} | {wr} | "
                f"{b['gross_pnl_u']:+.2f}U | {b['net_pnl_u']:+.2f}U | {nroi} | {br} | {ll} |"
            )
        md.append("")

    md += [
        f"### Strict PIT-clean subset (PM quote age <= 60 min & |PM - ESPN| <= 1.0, `n={len(strict_pit_pm)}`) — all games unconditionally",
        "| Model | Bets | W-L-P | Cover % | Gross PnL | Net PnL (6% fee) | Net ROI | Brier | Log Loss |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, _ in models_list:
        b = strict_pit_betting[name]
        wr = f"{100.0 * b['win_rate']:.1f}%" if b["win_rate"] is not None else "-"
        nroi = f"{100.0 * b['net_roi']:+.1f}%" if b["net_roi"] is not None else "-"
        br = f"{b['brier']:.4f}" if b["brier"] is not None else "-"
        ll = f"{b['log_loss']:.4f}" if b["log_loss"] is not None else "-"
        md.append(
            f"| {name} | {b['bets']} | {b['wins']}-{b['losses']}-{b['pushes']} | {wr} | "
            f"{b['gross_pnl_u']:+.2f}U | {b['net_pnl_u']:+.2f}U | {nroi} | {br} | {ll} |"
        )
    md.append("")

    (OUT_DIR / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'REPORT.md'} and {OUT_DIR / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
