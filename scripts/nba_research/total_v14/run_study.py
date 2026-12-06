"""NBA Total v14 Pure Basketball Predictability & Accuracy Study.

Zero market/sportsbook/Polymarket features enter ANY v14 model.
Trained strictly on Train (< 2025-11-03) with 5-fold TimeSeriesSplit CV.
Evaluated purely out-of-sample on:
  - Validation: 2025-11-03 .. 2026-02-22 (n=759)
  - 2026-27 Pre-Freeze: 2026-10-20 .. 2026-12-03 (< 2026-12-04T00:00Z, n=250)

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/total_v14/run_study.py
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from spread_c9_c10.models import C9Params, build_2026_27_injury_index, fit_box_prior, iter_walk_custom
from tb_settled_replay import parse_utc
from total_v12.models import fit_total_linear
from total_v12.run_study import _load_2026_27_total_lines, _load_closing_totals
from total_v13.models import AdaptiveV13PlayerState, extract_v91_components, structural_total_from_components
from total_v13.run_study import _walk_v13_features

from model_prediction.features.nba_player_ratings import (
    HOLDOUT_START,
    BoxPrior,
    InjuryReportIndex,
    MinutesModel,
    RatingParams,
    load_box_games,
)
from model_prediction.nba_v10_forward import _capture_boxes, _game_box, _schedule_after_holdout
from total_v14.models import MatchupBoxTracker, extract_player_matchup_extras

DATA = REPO / "data" / "research" / "nba_v10"
PLAYER_DIR = DATA / "player"
BOX_PATH = PLAYER_DIR / "box_games.jsonl"
INJ_PATH = PLAYER_DIR / "injury_index.jsonl"
PLAYER_ARTIFACT = REPO / "config" / "models" / "research" / "nba-player-v10.json"
V91_TOTAL_ARTIFACT = REPO / "config" / "models" / "research" / "nba-total-margin-v9-1.json"
RUNTIME_ROOT = Path("E:/model-prediction-runtime")
OUT_DIR = REPO / "outputs" / "nba" / "total_v14"

MATCHUP_TRAIN_START = "2018-10-16"
V14_TRAIN_START = "2021-10-01"
VAL_START = "2025-11-03"
S27_START = "2026-10-20"
FREEZE_CUTOFF_DATE = "2026-12-04"
FREEZE_CUTOFF_UTC = parse_utc("2026-12-04T00:00:00Z")


def _walk_matchup_pit(
    games: list[Any], *, start_date: str, end_date_exclusive: str
) -> dict[str, dict[str, float]]:
    """Advance MatchupBoxTracker day-by-day (strict < date cutoff before updating)."""
    tracker = MatchupBoxTracker()
    by_day: dict[str, list[Any]] = defaultdict(list)
    for g in sorted(games, key=lambda x: (x.date, x.start_utc, x.event_id)):
        if g.date < end_date_exclusive:
            by_day[g.date].append(g)

    out: dict[str, dict[str, float]] = {}
    for day in sorted(by_day):
        day_games = by_day[day]
        if day >= start_date:
            for g in day_games:
                out[str(g.event_id)] = tracker.extract_game_features(g)
        for g in day_games:
            tracker.advance_game(g)
    return out


def _walk_v14_player(
    games: list[Any],
    state: AdaptiveV13PlayerState,
    injuries: InjuryReportIndex | None,
    c9_params: C9Params,
    *,
    start: str,
    end: str,
) -> dict[str, dict[str, Any]]:
    from spread_c9_c10.models import game_features_c9

    out: dict[str, dict[str, Any]] = {}

    def on_day(day: str, day_games: list[Any], st: AdaptiveV13PlayerState) -> None:
        _ = day
        for g in day_games:
            feats = game_features_c9(st, g, injuries, c9_params, with_oracle=False)
            feats["home_score"] = g.home_score
            feats["away_score"] = g.away_score
            feats["start_utc"] = g.start_utc
            feats["season_year"] = g.season_year
            feats["poss_hat_iso"] = (
                st.pace_base
                + st.pace_dev_for(g.home_id, g.season_year)
                + st.pace_dev_for(g.away_id, g.season_year)
            )
            feats["p_extras"] = extract_player_matchup_extras(st, g, feats)
            out[str(g.event_id)] = feats

    iter_walk_custom(games, state, start=start, end=end, on_day=on_day)
    return out


def _metrics(preds: np.ndarray, actuals: np.ndarray, baseline_mean: float) -> dict[str, float]:
    err = preds - actuals
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    tss = float(np.sum((actuals - baseline_mean) ** 2))
    r2 = 1.0 - float(np.sum(err**2)) / tss if tss > 0 else 0.0
    sd = float(np.std(err, ddof=1)) if len(err) > 1 else rmse
    nll = float(
        np.mean(0.5 * ((err / max(sd, 1.0)) ** 2) + math.log(max(sd, 1.0)) + 0.5 * math.log(2.0 * math.pi))
    )
    return {"rmse": rmse, "mae": mae, "bias": bias, "r2": r2, "nll": nll}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    artifact = json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8"))
    minutes_model = MinutesModel.from_dict(artifact["minutes_model"])
    fringe_rates = [float(x) for x in artifact["box_prior"]["365"]["fringe_rates"]]
    closes_hist = _load_closing_totals()
    box_hist = load_box_games(BOX_PATH)
    inj_hist = InjuryReportIndex.from_jsonl(INJ_PATH)

    print("=== Stage 1: Load 2026-27 PIT schedule/boxes & extract Matchup + v9-1 components ===", flush=True)
    inj_27 = build_2026_27_injury_index(
        DATA / "injury_reports" / "rows",
        RUNTIME_ROOT / "injury_reports" / "nba",
        end_date_exclusive=FREEZE_CUTOFF_DATE,
    )
    sched = _schedule_after_holdout(REPO / "data", FREEZE_CUTOFF_DATE)
    boxes_post = _capture_boxes(REPO / "data", RUNTIME_ROOT / "research" / "nba_v10_forward", sched)
    all_games = list(box_hist) + [_game_box(row, boxes_post.get(row["event_id"])) for row in sched]
    all_games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    matchup_all = _walk_matchup_pit(
        all_games, start_date=MATCHUP_TRAIN_START, end_date_exclusive=FREEZE_CUTOFF_DATE
    )
    comp_all = extract_v91_components(
        REPO / "data", V91_TOTAL_ARTIFACT, V14_TRAIN_START, FREEZE_CUTOFF_DATE, box_games=box_hist
    )
    print(f"Matchup features: {len(matchup_all)} games | v9-1 components: {len(comp_all)} games", flush=True)

    print("=== Stage 2: Walk Player States (v10_365, iso180, iso90) ===", flush=True)
    train_games = [g for g in box_hist if g.date < VAL_START]
    prior_365 = BoxPrior.from_dict(artifact["box_prior"]["365"])
    prior_180 = fit_box_prior(train_games, 180.0, minutes_model, fringe_rates, 250.0, "2017-10-01", VAL_START)
    prior_90 = fit_box_prior(train_games, 90.0, minutes_model, fringe_rates, 250.0, "2017-10-01", VAL_START)
    c9_params = C9Params()

    st_v10_hist = AdaptiveV13PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        prior_365,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    st_iso180_hist = AdaptiveV13PlayerState(
        RatingParams(180.0, (30.0,), (45.0,), prior_minutes=250.0),
        prior_180,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.82,
        isolate_pace_by_season=True,
    )
    st_iso90_hist = AdaptiveV13PlayerState(
        RatingParams(90.0, (30.0,), (45.0,), prior_minutes=250.0),
        prior_90,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.78,
        isolate_pace_by_season=True,
    )

    hist_v10 = _walk_v13_features(
        box_hist, st_v10_hist, inj_hist, c9_params, start=V14_TRAIN_START, end=HOLDOUT_START
    )
    hist_iso180 = _walk_v14_player(
        box_hist, st_iso180_hist, inj_hist, c9_params, start=V14_TRAIN_START, end=HOLDOUT_START
    )
    hist_iso90 = _walk_v14_player(
        box_hist, st_iso90_hist, inj_hist, c9_params, start=V14_TRAIN_START, end=HOLDOUT_START
    )

    # Fresh 26-27 walks using identical states reset/advanced through all_games
    st_v10_27 = AdaptiveV13PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        prior_365,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    st_iso180_27 = AdaptiveV13PlayerState(
        RatingParams(180.0, (30.0,), (45.0,), prior_minutes=250.0),
        prior_180,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.82,
        isolate_pace_by_season=True,
    )
    st_iso90_27 = AdaptiveV13PlayerState(
        RatingParams(90.0, (30.0,), (45.0,), prior_minutes=250.0),
        prior_90,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.78,
        isolate_pace_by_season=True,
    )

    s27_v10 = {
        k: v
        for k, v in _walk_v13_features(
            all_games, st_v10_27, inj_27, c9_params, start=S27_START, end=FREEZE_CUTOFF_DATE
        ).items()
        if v["season_year"] == 2027 and parse_utc(v["start_utc"]) < FREEZE_CUTOFF_UTC
    }
    s27_iso180 = {
        k: v
        for k, v in _walk_v14_player(
            all_games, st_iso180_27, inj_27, c9_params, start=S27_START, end=FREEZE_CUTOFF_DATE
        ).items()
        if v["season_year"] == 2027 and parse_utc(v["start_utc"]) < FREEZE_CUTOFF_UTC
    }
    s27_iso90 = {
        k: v
        for k, v in _walk_v14_player(
            all_games, st_iso90_27, inj_27, c9_params, start=S27_START, end=FREEZE_CUTOFF_DATE
        ).items()
        if v["season_year"] == 2027 and parse_utc(v["start_utc"]) < FREEZE_CUTOFF_UTC
    }

    for dmap in (hist_iso180, hist_iso90, s27_iso180, s27_iso90):
        for r in dmap.values():
            r["poss_hat"] = r["poss_hat_iso"]

    tr_v10 = [r for r in hist_v10.values() if r["date"] < VAL_START]
    tr_180 = [r for r in hist_iso180.values() if r["date"] < VAL_START]
    tr_90 = [r for r in hist_iso90.values() if r["date"] < VAL_START]

    fit_v10_av = fit_total_linear(tr_v10, "v10_avail", closes_hist)
    fit_180_av = fit_total_linear(tr_180, "v10_avail", closes_hist)
    fit_90_av = fit_total_linear(tr_90, "v10_avail", closes_hist)

    # --- Stage 3A: Long-history Pure Matchup Ridge (2018-10..2025-11-02, ~8,800 games, zero injury needed!) ---
    m_keys = (
        "lg_tot_45",
        "mult_total_fast",
        "mult_total_slow",
        "mult_total_raw",
        "pace_mean_f",
        "pace_mean_s",
        "pace_min_f",
        "pace_max_f",
        "pace_diff_f",
        "pace_geo_f",
        "exp_ortg_sum_f",
        "exp_ortg_sum_s",
        "adj_margin_f",
        "shoot_3_collision",
        "efg_collision",
        "oreb_collision",
        "ft_foul_collision",
        "tov_collision",
        "combined_pf_rate",
        "combined_disrupt",
        "combined_ast_rate",
        "rest_h",
        "rest_a",
        "b2b_h",
        "b2b_a",
        "both_b2b",
        "g7_h",
        "g7_a",
        "road_streak_a",
        "alt_away_tired",
        "sea_progress",
        "is_playoff",
    )
    m_tr_rows = [
        g for g in box_hist if MATCHUP_TRAIN_START <= g.date < VAL_START and str(g.event_id) in matchup_all
    ]
    X_m_tr = np.array([[matchup_all[str(g.event_id)][k] for k in m_keys] for g in m_tr_rows], float)
    y_m_tr_res = np.array(
        [float(g.home_score + g.away_score) - matchup_all[str(g.event_id)]["lg_tot_45"] for g in m_tr_rows],
        float,
    )
    sc_m = StandardScaler().fit(X_m_tr)
    ridge_matchup = RidgeCV(alphas=(50.0, 150.0, 400.0, 1000.0, 2500.0, 6000.0)).fit(
        sc_m.transform(X_m_tr), y_m_tr_res
    )
    print(
        f"Long-history Matchup Ridge trained on n={len(m_tr_rows)} games (alpha={ridge_matchup.alpha_})",
        flush=True,
    )

    # --- Stage 3B: Full Pure-Basketball Dataset (Player + Matchup + Structural) ---
    p_ex_keys = (
        "p_s_margin",
        "p_abs_margin",
        "p_close_game_ot",
        "p_blowout_risk",
        "p_margin_inj_shift",
        "p_c9_u_sum",
        "p_c9_abs_margin",
        "p_repl_tot",
        "p_repl_c9",
        "p_star_top2_pts",
        "p_box_pts_raw",
        "p_box_oreb",
        "p_box_dreb",
        "p_box_ast",
        "p_box_stl",
        "p_box_blk",
        "p_box_pf",
        "p_box_tov",
        "p_box_ts",
    )

    def build_rows(
        eids: list[str], hv10: dict, h180: dict, h90: dict, is_27: bool = False
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for eid in sorted(eids):
            c = comp_all.get(eid)
            m = matchup_all.get(eid)
            rv = hv10.get(eid)
            r180 = h180.get(eid)
            r90 = h90.get(eid)
            if None in (c, m, rv, r180, r90):
                continue
            pv10 = fit_v10_av.predict(rv, "v10_avail")
            p180 = fit_180_av.predict(r180, "v10_avail")
            p90 = fit_90_av.predict(r90, "v10_avail")
            p_ex = fit_v10_av.predict(rv, "v10_exavail")
            if None in (pv10, p180, p90, p_ex):
                continue
            mf_vec = np.array([[m[k] for k in m_keys]], float)
            matchup_pred = float(m["lg_tot_45"]) + float(ridge_matchup.predict(sc_m.transform(mf_vec))[0])
            hl_blend = structural_total_from_components(c, w3=0.10, w10=0.45, w25=0.45, ot_scale=0.0)
            # Clean anchor-free base total anchored on season-isolated player ratings
            base_anchor = 0.50 * float(p180) + 0.50 * float(pv10)
            pe = r180["p_extras"]
            fv = [
                float(p180) - float(m["lg_tot_45"]),
                float(p90) - float(m["lg_tot_45"]),
                float(pv10) - float(m["lg_tot_45"]),
                float(p180) - float(p_ex),
                float(p90) - float(p180),
                matchup_pred - float(m["lg_tot_45"]),
                hl_blend - float(m["lg_tot_45"]),
                float(c["pts_hl3"]) - float(c["pts_hl25"]),
                float(c["fatigue_total"]),
                float(r180["poss_hat"]) - float(m["lg_pace_45"]),
                float(c["poss_hl10"]) - float(c["league_pace"]),
                float(r180["poss_hat"]) * (1.0 + 0.01 * float(pe["p_c9_u_sum"])) - float(m["lg_tot_45"]),
                *[float(pe[k]) for k in p_ex_keys],
                *[float(m[k]) for k in m_keys],
            ]
            out.append(
                {
                    "event_id": eid,
                    "date": rv["date"],
                    "actual": float(rv["home_score"] + rv["away_score"]),
                    "v9_1": float(c["v91_exact"]),
                    "v9_1_hl_blend": hl_blend,
                    "v10_avail": float(pv10),
                    "iso180_avail": float(p180),
                    "iso90_avail": float(p90),
                    "matchup_ridge": matchup_pred,
                    "base_anchor": base_anchor,
                    "lg_tot_45": float(m["lg_tot_45"]),
                    "abs_margin": float(pe["p_abs_margin"]),
                    "pace_geo": float(m["pace_geo_f"]),
                    "shoot3": float(m["shoot_3_collision"]),
                    "feat": fv,
                }
            )
        return out

    tr_eids = [e for e, r in hist_v10.items() if V14_TRAIN_START <= r["date"] < VAL_START]
    va_eids = [e for e, r in hist_v10.items() if VAL_START <= r["date"] < HOLDOUT_START]
    tr_rows = build_rows(tr_eids, hist_v10, hist_iso180, hist_iso90)
    va_rows = build_rows(va_eids, hist_v10, hist_iso180, hist_iso90)
    s27_rows = build_rows(list(s27_v10.keys()), s27_v10, s27_iso180, s27_iso90, is_27=True)

    X_tr = np.array([r["feat"] for r in tr_rows], float)
    y_tr = np.array([r["actual"] for r in tr_rows], float)
    b_tr = np.array([r["base_anchor"] for r in tr_rows], float)
    res_tr = y_tr - b_tr  # Normalized residual target centered near 0

    X_va = np.array([r["feat"] for r in va_rows], float)
    y_va = np.array([r["actual"] for r in va_rows], float)
    b_va = np.array([r["base_anchor"] for r in va_rows], float)

    X_27 = np.array([r["feat"] for r in s27_rows], float)
    y_27 = np.array([r["actual"] for r in s27_rows], float)
    b_27 = np.array([r["base_anchor"] for r in s27_rows], float)

    print(
        f"Pure-Basketball Datasets: Train={len(tr_rows)} Val={len(va_rows)} 26-27={len(s27_rows)} (p={X_tr.shape[1]} feats)",
        flush=True,
    )

    # Time-series OOF stacking strictly INSIDE Train (< 2025-11-03) -> ZERO Val/26-27 leakage!
    tscv = TimeSeriesSplit(n_splits=5)
    oof_mask = np.zeros(len(tr_rows), dtype=bool)
    oof_preds = np.zeros((len(tr_rows), 5), dtype=float)  # (matchup, res_ridge, res_enet, res_hgbr, res_xgb)

    def _fit_fold(Xt: np.ndarray, rt: np.ndarray):
        sc = StandardScaler().fit(Xt)
        Z = sc.transform(Xt)
        m_r = RidgeCV(alphas=(100.0, 300.0, 800.0, 2000.0, 5000.0, 12000.0)).fit(Z, rt)
        m_en = ElasticNetCV(
            l1_ratio=(0.15, 0.5, 0.85),
            alphas=np.logspace(-2.0, 1.5, 25),
            cv=3,
            max_iter=4000,
            random_state=20261206,
        ).fit(Z, rt)
        m_hg = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.025,
            max_iter=100,
            min_samples_leaf=100,
            l2_regularization=40.0,
            random_state=20261206,
        ).fit(Xt, rt)
        m_xg = XGBRegressor(
            n_estimators=120,
            max_depth=2,
            learning_rate=0.025,
            min_child_weight=90,
            subsample=0.75,
            colsample_bytree=0.70,
            reg_lambda=40.0,
            reg_alpha=5.0,
            random_state=20261206,
            n_jobs=2,
        ).fit(Xt, rt)
        return sc, m_r, m_en, m_hg, m_xg

    for tr_idx, va_idx in tscv.split(X_tr):
        sc_f, mr_f, men_f, mhg_f, mxg_f = _fit_fold(X_tr[tr_idx], res_tr[tr_idx])
        Z_f = sc_f.transform(X_tr[va_idx])
        bv = b_tr[va_idx]
        oof_mask[va_idx] = True
        oof_preds[va_idx, 0] = np.array([tr_rows[i]["matchup_ridge"] for i in va_idx], float)
        oof_preds[va_idx, 1] = bv + mr_f.predict(Z_f)
        oof_preds[va_idx, 2] = bv + men_f.predict(Z_f)
        oof_preds[va_idx, 3] = bv + mhg_f.predict(X_tr[va_idx])
        oof_preds[va_idx, 4] = bv + mxg_f.predict(X_tr[va_idx])

    # Include iso180_avail as anchor component in Train OOF NNLS stack
    oof_iso180 = np.array([r["iso180_avail"] for r in tr_rows], float)[oof_mask]
    oof_mat = np.column_stack([oof_iso180, oof_preds[oof_mask]])
    w_raw, _ = nnls(oof_mat, y_tr[oof_mask])
    w_stack = w_raw / np.sum(w_raw) if np.sum(w_raw) > 0 else np.ones(6) / 6.0
    print(
        f"Train OOF NNLS Weights [iso180, matchup_ridge, res_ridge, res_enet, res_hgbr, res_xgb]: {[round(float(x), 3) for x in w_stack]}",
        flush=True,
    )

    # Fit final models on FULL Train (< 2025-11-03)
    sc_full, mr_full, men_full, mhg_full, mxg_full = _fit_fold(X_tr, res_tr)

    def _predict_all(
        rows_list: list[dict[str, Any]], X_m: np.ndarray, b_vec: np.ndarray
    ) -> dict[str, np.ndarray]:
        Zm = sc_full.transform(X_m)
        p_iso = np.array([r["iso180_avail"] for r in rows_list], float)
        p_mr = np.array([r["matchup_ridge"] for r in rows_list], float)
        p_rr = b_vec + mr_full.predict(Zm)
        p_en = b_vec + men_full.predict(Zm)
        p_hg = b_vec + mhg_full.predict(X_m)
        p_xg = b_vec + mxg_full.predict(X_m)
        p_stack = (
            w_stack[0] * p_iso
            + w_stack[1] * p_mr
            + w_stack[2] * p_rr
            + w_stack[3] * p_en
            + w_stack[4] * p_hg
            + w_stack[5] * p_xg
        )
        p_equal = 0.25 * p_rr + 0.25 * p_en + 0.25 * p_hg + 0.25 * p_xg
        return {
            "v9_1": np.array([r["v9_1"] for r in rows_list], float),
            "v9_1_hl_blend": np.array([r["v9_1_hl_blend"] for r in rows_list], float),
            "v10_avail": np.array([r["v10_avail"] for r in rows_list], float),
            "iso180_avail": p_iso,
            "iso90_avail": np.array([r["iso90_avail"] for r in rows_list], float),
            "matchup_ridge": p_mr,
            "base_anchor": b_vec,
            "v14_res_ridge": p_rr,
            "v14_res_enet": p_en,
            "v14_res_hgbr": p_hg,
            "v14_res_xgb": p_xg,
            "v14_equal_ml": p_equal,
            "v14_stack": p_stack,
        }

    va_preds = _predict_all(va_rows, X_va, b_va)
    s27_preds = _predict_all(s27_rows, X_27, b_27)

    # Benchmark closing line RMSE purely as external scorecard reference (never model input)
    va_cl = np.array([closes_hist.get(r["event_id"]) for r in va_rows], float)
    espn_27 = _load_2026_27_total_lines(RUNTIME_ROOT, {r["event_id"] for r in s27_rows}, sigma_ref=17.615)
    s27_cl_vals = [espn_27.get(r["event_id"], {}).get("total_line") for r in s27_rows]

    tr_mean = float(np.mean(y_tr))
    print("\n=== Pure Basketball Model Accuracy Comparison ===")
    print(
        f"{'Model':18s} | {'Val RMSE':>8s} | {'Val MAE':>7s} | {'Val Bias':>8s} | {'Val R2':>7s} | {'26-27 RMSE':>10s} | {'26-27 MAE':>9s} | {'26-27 Bias':>10s} | {'vs v9_1 Win%':>12s}"
    )
    report_rows = []
    for mname in va_preds:
        mv = _metrics(va_preds[mname], y_va, tr_mean)
        m27 = _metrics(s27_preds[mname], y_27, tr_mean)
        # Paired % closer to actual than v9_1 on combined OOS (Val + 26-27)
        err_m = np.abs(np.concatenate([va_preds[mname] - y_va, s27_preds[mname] - y_27]))
        err_9 = np.abs(np.concatenate([va_preds["v9_1"] - y_va, s27_preds["v9_1"] - y_27]))
        tie_w = float(np.mean(err_m < err_9))
        print(
            f"{mname:18s} | {mv['rmse']:8.3f} | {mv['mae']:7.3f} | {mv['bias']:+8.2f} | {mv['r2']:+7.4f} | {m27['rmse']:10.3f} | {m27['mae']:9.3f} | {m27['bias']:+10.2f} | {100 * tie_w:11.1f}%"
        )
        report_rows.append({"model": mname, "val": mv, "s27": m27, "closer_than_v9_1": tie_w})

    # Also print close line benchmark + Val directional vs close cleanly
    valid_cl = ~np.isnan(va_cl)
    if np.any(valid_cl):
        cl_mv = _metrics(va_cl[valid_cl], y_va[valid_cl], tr_mean)
        print(
            f"{'close_benchmark':18s} | {cl_mv['rmse']:8.3f} | {cl_mv['mae']:7.3f} | {cl_mv['bias']:+8.2f} | {cl_mv['r2']:+7.4f} |          - |         - |          - |           -"
        )
    # Check 26-27 close benchmark where total_line exists
    valid_27_idx = [i for i, v in enumerate(s27_cl_vals) if v is not None]
    if valid_27_idx:
        cl27 = np.array([s27_cl_vals[i] for i in valid_27_idx], float)
        y27v = y_27[valid_27_idx]
        c27m = _metrics(cl27, y27v, tr_mean)
        print(
            f"26-27 close ref (n={len(valid_27_idx)}): RMSE={c27m['rmse']:.3f} MAE={c27m['mae']:.3f} Bias={c27m['bias']:+.2f}"
        )

    # Directional tie-break O-U accuracy vs close line (when close != actual)
    print("\n=== Pure Basketball Directional Accuracy vs Closing Line (OOS Val n=759 + 26-27) ===")
    for mname in (
        "v9_1",
        "v9_1_hl_blend",
        "v10_avail",
        "iso180_avail",
        "matchup_ridge",
        "v14_res_ridge",
        "v14_res_xgb",
        "v14_equal_ml",
        "v14_stack",
    ):
        dec_va = [i for i in range(len(va_rows)) if not math.isnan(va_cl[i]) and y_va[i] != va_cl[i]]
        acc_va = sum(1 for i in dec_va if (va_preds[mname][i] >= va_cl[i]) == (y_va[i] > va_cl[i])) / len(
            dec_va
        )
        dec_27 = [i for i in valid_27_idx if y_27[i] != s27_cl_vals[i]]
        acc_27 = sum(
            1 for i in dec_27 if (s27_preds[mname][i] >= s27_cl_vals[i]) == (y_27[i] > s27_cl_vals[i])
        ) / len(dec_27)
        print(
            f"  {mname:18s}: Val={100 * acc_va:5.2f}% (n={len(dec_va)}) | 26-27={100 * acc_27:5.2f}% (n={len(dec_27)})"
        )

    # Print top 10 Train Ridge residual coefficients for interpretability
    feat_names = [
        "p180_rel",
        "p90_rel",
        "pv10_rel",
        "inj_delta",
        "p90_minus_p180",
        "matchup_rel",
        "hl_blend_rel",
        "pts_hl3_25_diff",
        "fatigue_total",
        "poss_iso_rel",
        "poss_hl10_rel",
        "poss_c9_mult_rel",
        *p_ex_keys,
        *m_keys,
    ]
    coefs = sorted(zip(feat_names, mr_full.coef_, strict=True), key=lambda kv: abs(kv[1]), reverse=True)
    print("\n=== Top 12 Pure-Basketball Train Ridge Residual Features ===")
    for fn, w in coefs[:12]:
        print(f"  {fn:22s}: {w:+.4f}")

    # Heteroskedastic Pure-Basketball Dispersion Model (Gaussian NLL on OOS Val & 26-27)
    # Predict log(abs(err)) strictly on Train OOF residuals from pure basketball variance drivers
    sig_feats_idx = [
        feat_names.index(k)
        for k in (
            "pace_geo_f",
            "p_abs_margin",
            "p_blowout_risk",
            "shoot_3_collision",
            "combined_pf_rate",
            "b2b_h",
            "b2b_a",
        )
    ]
    oof_p_stack = oof_preds[oof_mask] @ (w_stack[1:] / max(1e-9, np.sum(w_stack[1:])))
    tr_res_oof = np.abs(y_tr[oof_mask] - oof_p_stack)
    sig_sc = StandardScaler().fit(X_tr[oof_mask][:, sig_feats_idx])
    sig_ridge = RidgeCV(alphas=(50.0, 200.0, 800.0, 2000.0)).fit(
        sig_sc.transform(X_tr[oof_mask][:, sig_feats_idx]),
        np.log(np.maximum(1.0, tr_res_oof)),
    )
    const_sd = float(np.std(y_tr[oof_mask] - oof_p_stack, ddof=1))
    # Calibrate scale factor on Train OOF so mean predicted sigma matches Train OOF empirical RMS residual
    raw_tr_sig = np.exp(sig_ridge.predict(sig_sc.transform(X_tr[oof_mask][:, sig_feats_idx])))
    sig_scale = const_sd / float(np.mean(raw_tr_sig))

    def _nll_het(errs: np.ndarray, X_mat: np.ndarray) -> tuple[float, float]:
        nll_const = float(
            np.mean(0.5 * ((errs / const_sd) ** 2) + math.log(const_sd) + 0.5 * math.log(2.0 * math.pi))
        )
        pred_sd = np.clip(
            sig_scale * np.exp(sig_ridge.predict(sig_sc.transform(X_mat[:, sig_feats_idx]))), 13.0, 25.0
        )
        nll_het = float(
            np.mean(0.5 * ((errs / pred_sd) ** 2) + np.log(pred_sd) + 0.5 * math.log(2.0 * math.pi))
        )
        return nll_const, nll_het

    va_nll_c, va_nll_h = _nll_het(va_preds["v14_res_ridge"] - y_va, X_va)
    s27_nll_c, s27_nll_h = _nll_het(s27_preds["v14_res_ridge"] - y_27, X_27)
    print(f"\n=== Pure-Basketball Dispersion NLL (Const SD={const_sd:.2f} vs Dynamic Sigma) ===")
    print(f"  Val NLL   : const={va_nll_c:.5f} -> het={va_nll_h:.5f}")
    print(f"  26-27 NLL : const={s27_nll_c:.5f} -> het={s27_nll_h:.5f}")

    # Save clean Train/Val/26-27 feature cache for instant subsequent pure-basketball experimentation
    (OUT_DIR / "dataset_cache.json").write_text(
        json.dumps(
            {
                "feat_names": feat_names,
                "tr_rows": [{k: r[k] for k in r} for r in tr_rows],
                "va_rows": [{k: r[k] for k in r} for r in va_rows],
                "s27_rows": [{k: r[k] for k in r} for r in s27_rows],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = {
        "counts": {
            "matchup_train": len(m_tr_rows),
            "train": len(tr_rows),
            "val": len(va_rows),
            "s27": len(s27_rows),
        },
        "stack_weights": [float(x) for x in w_stack],
        "nll": {
            "const_sd": const_sd,
            "val_const": va_nll_c,
            "val_het": va_nll_h,
            "s27_const": s27_nll_c,
            "s27_het": s27_nll_h,
        },
        "top_ridge_coefs": [[fn, float(w)] for fn, w in coefs[:15]],
        "models": report_rows,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# NBA Total v14 Pure Basketball Predictability & Accuracy Report",
        "",
        "Zero market/Vegas/ESPN/Polymarket inputs used in any model. Trained strictly `< 2025-11-03`.",
        "",
        f"Counts: Matchup Ridge train `n={len(m_tr_rows)}`, Ensemble train `n={len(tr_rows)}`, OOS Val `n={len(va_rows)}`, OOS 26-27 `n={len(s27_rows)}`.",
        "",
        "| Model | Val RMSE | Val MAE | Val Bias | Val R2 | 26-27 RMSE | 26-27 MAE | 26-27 Bias | Closer than `v9-1` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report_rows:
        mv, m27 = r["val"], r["s27"]
        md.append(
            f"| `{r['model']}` | {mv['rmse']:.3f} | {mv['mae']:.3f} | {mv['bias']:+.2f} | {mv['r2']:+.4f} | "
            f"{m27['rmse']:.3f} | {m27['mae']:.3f} | {m27['bias']:+.2f} | {100 * r['closer_than_v9_1']:.1f}% |"
        )
    (OUT_DIR / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'REPORT.md'} and {OUT_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
