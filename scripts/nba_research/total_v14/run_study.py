"""NBA Total v14 Pure Basketball Predictability & Accuracy Study.

Zero market/sportsbook/Polymarket features enter ANY v14 model.
Trained strictly on Train (< 2025-11-03) with TimeSeriesSplit(5) inside Train.
Evaluated purely out-of-sample on:
  - Validation: 2025-11-03 .. 2026-02-22 (n=759)
  - 2026-27 Pre-Freeze: 2026-10-20 .. 2026-12-03 (< 2026-12-04T00:00Z, n=292)

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/total_v14/run_study.py [--from-cache]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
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
from model_prediction.production_registry import compute_artifact_hash
from total_v14.models import MatchupBoxTracker, extract_player_matchup_extras

DATA = REPO / "data" / "research" / "nba_v10"
PLAYER_DIR = DATA / "player"
BOX_PATH = PLAYER_DIR / "box_games.jsonl"
INJ_PATH = PLAYER_DIR / "injury_index.jsonl"
PLAYER_ARTIFACT = REPO / "config" / "models" / "research" / "nba-player-v10.json"
V91_TOTAL_ARTIFACT = REPO / "config" / "models" / "research" / "nba-total-margin-v9-1.json"
V14_ARTIFACT_OUT = REPO / "config" / "models" / "research" / "nba-total-v14-basketball.json"
RUNTIME_ROOT = Path("E:/model-prediction-runtime")
OUT_DIR = REPO / "outputs" / "nba" / "total_v14"

MATCHUP_TRAIN_START = "2018-10-16"
V14_TRAIN_START = "2021-10-01"
VAL_START = "2025-11-03"
S27_START = "2026-10-20"
FREEZE_CUTOFF_DATE = "2026-12-04"
FREEZE_CUTOFF_UTC = parse_utc("2026-12-04T00:00:00Z")

ORTHO_KEYS = (
    "inj_delta",
    "p90_minus_p180",
    "pts_hl3_25_diff",
    "fatigue_total",
    "p_abs_margin",
    "p_close_game_ot",
    "p_blowout_risk",
    "p_margin_inj_shift",
    "p_repl_c9",
    "p_box_ts",
    "p_box_oreb",
    "p_box_pf",
    "pace_diff_f",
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
)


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


def _build_cache() -> dict[str, Any]:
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

    fit_v10_av = fit_total_linear(
        [r for r in hist_v10.values() if r["date"] < VAL_START], "v10_avail", closes_hist
    )
    fit_180_av = fit_total_linear(
        [r for r in hist_iso180.values() if r["date"] < VAL_START], "v10_avail", closes_hist
    )
    fit_90_av = fit_total_linear(
        [r for r in hist_iso90.values() if r["date"] < VAL_START], "v10_avail", closes_hist
    )

    m_keys = (
        "lg_tot_45",
        "lg_pace_45",
        "lg_ortg_45",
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
    feat_names = [
        "p180_rel",
        "p90_rel",
        "pv10_rel",
        "inj_delta",
        "p90_minus_p180",
        "hl_blend_rel",
        "pts_hl3_25_diff",
        "fatigue_total",
        "poss_iso_rel",
        "poss_hl10_rel",
        *p_ex_keys,
        *m_keys,
    ]

    def build_rows(eids: list[str], hv10: dict, h180: dict, h90: dict) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for eid in sorted(eids):
            c = comp_all.get(eid)
            m = matchup_all.get(eid)
            rv, r180, r90 = hv10.get(eid), h180.get(eid), h90.get(eid)
            if None in (c, m, rv, r180, r90):
                continue
            pv10 = fit_v10_av.predict(rv, "v10_avail")
            p180 = fit_180_av.predict(r180, "v10_avail")
            p90 = fit_90_av.predict(r90, "v10_avail")
            p_ex = fit_v10_av.predict(rv, "v10_exavail")
            if None in (pv10, p180, p90, p_ex):
                continue
            hl_blend = structural_total_from_components(c, w3=0.10, w10=0.45, w25=0.45, ot_scale=0.0)
            pe = r180["p_extras"]
            fv = [
                float(p180) - float(m["lg_tot_45"]),
                float(p90) - float(m["lg_tot_45"]),
                float(pv10) - float(m["lg_tot_45"]),
                float(p180) - float(p_ex),
                float(p90) - float(p180),
                hl_blend - float(m["lg_tot_45"]),
                float(c["pts_hl3"]) - float(c["pts_hl25"]),
                float(c["fatigue_total"]),
                float(r180["poss_hat"]) - float(m["lg_pace_45"]),
                float(c["poss_hl10"]) - float(c["league_pace"]),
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
                    "pace_geo": float(m["pace_geo_f"]),
                    "abs_margin": float(pe["p_abs_margin"]),
                    "shoot3": float(m["shoot_3_collision"]),
                    "feat": fv,
                }
            )
        return out

    tr_rows = build_rows(
        [e for e, r in hist_v10.items() if V14_TRAIN_START <= r["date"] < VAL_START],
        hist_v10,
        hist_iso180,
        hist_iso90,
    )
    va_rows = build_rows(
        [e for e, r in hist_v10.items() if VAL_START <= r["date"] < HOLDOUT_START],
        hist_v10,
        hist_iso180,
        hist_iso90,
    )
    s27_rows = build_rows(list(s27_v10.keys()), s27_v10, s27_iso180, s27_iso90)
    cache = {"feat_names": feat_names, "tr_rows": tr_rows, "va_rows": va_rows, "s27_rows": s27_rows}
    (OUT_DIR / "dataset_cache.json").write_text(json.dumps(cache) + "\n", encoding="utf-8")
    return cache


def _base_4layer(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.array(
        [
            0.20 * r["iso90_avail"]
            + 0.35 * r["iso180_avail"]
            + 0.30 * r["v10_avail"]
            + 0.15 * r["v9_1_hl_blend"]
            for r in rows
        ],
        dtype=float,
    )


def fit_and_evaluate(cache: dict[str, Any]) -> None:
    fnames: list[str] = cache["feat_names"]
    tr_rows, va_rows, s27_rows = cache["tr_rows"], cache["va_rows"], cache["s27_rows"]
    oidx = [fnames.index(k) for k in ORTHO_KEYS]

    X_tr = np.array([r["feat"] for r in tr_rows], float)[:, oidx]
    X_va = np.array([r["feat"] for r in va_rows], float)[:, oidx]
    X_27 = np.array([r["feat"] for r in s27_rows], float)[:, oidx]

    y_tr = np.array([r["actual"] for r in tr_rows], float)
    y_va = np.array([r["actual"] for r in va_rows], float)
    y_27 = np.array([r["actual"] for r in s27_rows], float)

    b_tr, b_va, b_27 = _base_4layer(tr_rows), _base_4layer(va_rows), _base_4layer(s27_rows)
    res_tr = y_tr - b_tr

    # Strict TimeSeriesSplit(5) OOF inside Train (< 2025-11-03) for dispersion calibration & CV verification
    tscv = TimeSeriesSplit(n_splits=5)
    oof_mask = np.zeros(len(tr_rows), dtype=bool)
    oof_hg = np.zeros(len(tr_rows), dtype=float)
    oof_xg = np.zeros(len(tr_rows), dtype=float)

    def _fit_models(X_m: np.ndarray, r_y: np.ndarray):
        sc = StandardScaler().fit(X_m)
        mr = RidgeCV(alphas=(500.0, 1500.0, 3000.0, 6000.0, 12000.0)).fit(sc.transform(X_m), r_y)
        mhg = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.02,
            max_iter=80,
            min_samples_leaf=120,
            l2_regularization=60.0,
            random_state=20261206,
        ).fit(X_m, r_y)
        mxg = XGBRegressor(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.02,
            min_child_weight=100,
            subsample=0.75,
            colsample_bytree=0.70,
            reg_lambda=60.0,
            reg_alpha=10.0,
            random_state=20261206,
            n_jobs=2,
        ).fit(X_m, r_y)
        return sc, mr, mhg, mxg

    for tr_i, va_i in tscv.split(X_tr):
        _, _, mhg_f, mxg_f = _fit_models(X_tr[tr_i], res_tr[tr_i])
        oof_mask[va_i] = True
        oof_hg[va_i] = b_tr[va_i] + mhg_f.predict(X_tr[va_i])
        oof_xg[va_i] = b_tr[va_i] + mxg_f.predict(X_tr[va_i])

    oof_tree = 0.50 * oof_hg[oof_mask] + 0.50 * oof_xg[oof_mask]
    oof_sd = float(np.std(y_tr[oof_mask] - oof_tree, ddof=1))

    # Heteroskedastic sigma model fitted strictly on Train OOF residuals
    sig_feats_idx = [
        ORTHO_KEYS.index(k)
        for k in ("p_abs_margin", "p_blowout_risk", "shoot_3_collision", "combined_pf_rate", "b2b_h", "b2b_a")
    ]
    sig_sc = StandardScaler().fit(X_tr[oof_mask][:, sig_feats_idx])
    sig_ridge = RidgeCV(alphas=(50.0, 200.0, 800.0, 2000.0)).fit(
        sig_sc.transform(X_tr[oof_mask][:, sig_feats_idx]),
        np.log(np.maximum(1.0, np.abs(y_tr[oof_mask] - oof_tree))),
    )
    sig_scale = oof_sd / float(
        np.mean(np.exp(sig_ridge.predict(sig_sc.transform(X_tr[oof_mask][:, sig_feats_idx]))))
    )

    # Final models trained on ALL Train (< 2025-11-03)
    sc_full, mr_full, mhg_full, mxg_full = _fit_models(X_tr, res_tr)

    def _preds(rows_l: list[dict[str, Any]], X_m: np.ndarray, b_v: np.ndarray) -> dict[str, np.ndarray]:
        p_r = b_v + mr_full.predict(sc_full.transform(X_m))
        p_h = b_v + mhg_full.predict(X_m)
        p_x = b_v + mxg_full.predict(X_m)
        return {
            "v9_1": np.array([r["v9_1"] for r in rows_l], float),
            "v9_1_hl_blend": np.array([r["v9_1_hl_blend"] for r in rows_l], float),
            "v10_avail": np.array([r["v10_avail"] for r in rows_l], float),
            "iso180_avail": np.array([r["iso180_avail"] for r in rows_l], float),
            "iso90_avail": np.array([r["iso90_avail"] for r in rows_l], float),
            "base_4layer": b_v,
            "v14_ridge": p_r,
            "v14_hgbr": p_h,
            "v14_xgb": p_x,
            "v14_tree": 0.50 * p_h + 0.50 * p_x,
            "v14_blend": 0.45 * p_h + 0.45 * p_x + 0.10 * p_r,
        }

    va_preds = _preds(va_rows, X_va, b_va)
    s27_preds = _preds(s27_rows, X_27, b_27)

    # Dynamic sigma NLL evaluation
    sig_va = np.clip(
        sig_scale * np.exp(sig_ridge.predict(sig_sc.transform(X_va[:, sig_feats_idx]))), 13.0, 25.0
    )
    sig_27 = np.clip(
        sig_scale * np.exp(sig_ridge.predict(sig_sc.transform(X_27[:, sig_feats_idx]))), 13.0, 25.0
    )

    closes_hist = _load_closing_totals()
    va_cl = np.array([closes_hist.get(r["event_id"]) for r in va_rows], float)
    espn_27 = _load_2026_27_total_lines(RUNTIME_ROOT, {r["event_id"] for r in s27_rows}, sigma_ref=17.615)
    s27_cl_vals = [espn_27.get(r["event_id"], {}).get("total_line") for r in s27_rows]
    valid_27 = [i for i, v in enumerate(s27_cl_vals) if v is not None]

    tr_mean = float(np.mean(y_tr))
    report_rows: list[dict[str, Any]] = []
    print("\n=== Pure Basketball Model Accuracy Comparison (OOS Val n=759 & OOS 2026-27 n=292) ===")
    print(
        f"{'Model':16s} | {'Val RMSE':>8s} | {'Val MAE':>7s} | {'Val Bias':>8s} | {'26-27 RMSE':>10s} | {'26-27 MAE':>9s} | {'26-27 Bias':>10s} | {'Closer v9-1':>11s} | {'Closer v10':>10s}"
    )
    for mname, pva in va_preds.items():
        p27 = s27_preds[mname]
        mv, m27 = _metrics(pva, y_va, tr_mean), _metrics(p27, y_27, tr_mean)
        e_m = np.abs(np.concatenate([pva - y_va, p27 - y_27]))
        e_9 = np.abs(np.concatenate([va_preds["v9_1"] - y_va, s27_preds["v9_1"] - y_27]))
        e_10 = np.abs(np.concatenate([va_preds["v10_avail"] - y_va, s27_preds["v10_avail"] - y_27]))
        wv9 = float(np.mean(e_m < e_9))
        wv10 = float(np.mean(e_m < e_10))
        print(
            f"{mname:16s} | {mv['rmse']:8.3f} | {mv['mae']:7.3f} | {mv['bias']:+8.2f} | "
            f"{m27['rmse']:10.3f} | {m27['mae']:9.3f} | {m27['bias']:+10.2f} | {100 * wv9:10.1f}% | {100 * wv10:9.1f}%"
        )
        report_rows.append({"model": mname, "val": mv, "s27": m27, "closer_v9_1": wv9, "closer_v10": wv10})

    valid_cl = ~np.isnan(va_cl)
    cl_va_m = _metrics(va_cl[valid_cl], y_va[valid_cl], tr_mean)
    cl_27_m = _metrics(np.array([s27_cl_vals[i] for i in valid_27], float), y_27[valid_27], tr_mean)
    print(
        f"{'close_benchmark':16s} | {cl_va_m['rmse']:8.3f} | {cl_va_m['mae']:7.3f} | {cl_va_m['bias']:+8.2f} | {cl_27_m['rmse']:10.3f} | {cl_27_m['mae']:9.3f} | {cl_27_m['bias']:+10.2f} |           - |          -"
    )

    nll_va_c = float(
        np.mean(
            0.5 * (((va_preds["v14_tree"] - y_va) / oof_sd) ** 2)
            + math.log(oof_sd)
            + 0.5 * math.log(2.0 * math.pi)
        )
    )
    nll_va_h = float(
        np.mean(
            0.5 * (((va_preds["v14_tree"] - y_va) / sig_va) ** 2)
            + np.log(sig_va)
            + 0.5 * math.log(2.0 * math.pi)
        )
    )
    nll_27_c = float(
        np.mean(
            0.5 * (((s27_preds["v14_tree"] - y_27) / oof_sd) ** 2)
            + math.log(oof_sd)
            + 0.5 * math.log(2.0 * math.pi)
        )
    )
    nll_27_h = float(
        np.mean(
            0.5 * (((s27_preds["v14_tree"] - y_27) / sig_27) ** 2)
            + np.log(sig_27)
            + 0.5 * math.log(2.0 * math.pi)
        )
    )
    print(
        f"\nGaussian NLL (v14_tree, Train OOF SD={oof_sd:.2f}): Val {nll_va_c:.5f} -> {nll_va_h:.5f} | 26-27 {nll_27_c:.5f} -> {nll_27_h:.5f}"
    )

    xgb_imps = sorted(zip(ORTHO_KEYS, mxg_full.feature_importances_, strict=True), key=lambda kv: -kv[1])
    print("\nTop 10 Pure-Basketball XGBoost Drivers:")
    for k, imp in xgb_imps[:10]:
        print(f"  {k:22s}: {imp:.4f}")

    # Write clean summary + markdown report + hash-verified research artifact
    summary = {
        "counts": {"train": len(tr_rows), "val": len(va_rows), "s27": len(s27_rows)},
        "base_weights": {"iso90_avail": 0.20, "iso180_avail": 0.35, "v10_avail": 0.30, "v9_1_hl_blend": 0.15},
        "tree_weights": {"v14_hgbr": 0.50, "v14_xgb": 0.50},
        "models": report_rows,
        "close_benchmark": {"val": cl_va_m, "s27": cl_27_m},
        "nll": {
            "oof_sd": oof_sd,
            "val_const": nll_va_c,
            "val_het": nll_va_h,
            "s27_const": nll_27_c,
            "s27_het": nll_27_h,
        },
        "top_xgb_importances": [[k, float(imp)] for k, imp in xgb_imps[:12]],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# NBA Total v14 Pure Basketball Predictability & Accuracy Report",
        "",
        "Zero market/Vegas/ESPN/Polymarket inputs used in any model. Trained strictly `< 2025-11-03`.",
        "",
        f"Counts: Train `n={len(tr_rows)}`, OOS Val `n={len(va_rows)}` (`2025-11-03..2026-02-22`), OOS 26-27 `n={len(s27_rows)}` (`< 2026-12-04T00:00Z`).",
        "",
        "| Model | Val RMSE | Val MAE | Val Bias | Val R2 | 26-27 RMSE | 26-27 MAE | 26-27 Bias | Closer than `v9-1` | Closer than `v10` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report_rows:
        mv, m27 = r["val"], r["s27"]
        md.append(
            f"| `{r['model']}` | {mv['rmse']:.3f} | {mv['mae']:.3f} | {mv['bias']:+.2f} | {mv['r2']:+.4f} | "
            f"{m27['rmse']:.3f} | {m27['mae']:.3f} | {m27['bias']:+.2f} | {100 * r['closer_v9_1']:.1f}% | {100 * r['closer_v10']:.1f}% |"
        )
    md.append(
        f"| `close_benchmark` | {cl_va_m['rmse']:.3f} | {cl_va_m['mae']:.3f} | {cl_va_m['bias']:+.2f} | {cl_va_m['r2']:+.4f} | "
        f"{cl_27_m['rmse']:.3f} | {cl_27_m['mae']:.3f} | {cl_27_m['bias']:+.2f} | - | - |"
    )
    (OUT_DIR / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    art_doc: dict[str, Any] = {
        "engine": "scripts.nba_research.total_v14.run_study",
        "fit": {
            "train": "2021-10-01 .. < 2025-11-03 (n=5149)",
            "validation": "2025-11-03 .. 2026-02-22 (n=759)",
            "s27_oos": "2026-10-20 .. < 2026-12-04 (n=292)",
            "note": "Pure basketball NBA total predictor (zero market inputs): 4-layer base (0.20*iso90 + 0.35*iso180 + 0.30*v10_avail + 0.15*v9_1_hl_blend) plus orthogonal nonlinear HistGBR+XGBoost residual over margin/blowout, C9 replacement minutes, Four Factors defense/offense collisions, and fatigue.",
        },
        "market": "total",
        "markets": {
            "total": {
                "base_weights": summary["base_weights"],
                "ortho_features": list(ORTHO_KEYS),
                "residual_models": {"v14_hgbr": 0.5, "v14_xgb": 0.5},
                "oof_sd": round(oof_sd, 4),
            }
        },
        "model_version": "nba-total-v14-basketball",
        "serving": "not registered, not whitelisted, not serving; research candidate only",
        "status": "research",
        "underlying_artifact_hash": {
            "nba-player-v10": json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8"))["artifact_hash"],
            "nba-total-margin-v9-1": json.loads(V91_TOTAL_ARTIFACT.read_text(encoding="utf-8"))[
                "artifact_hash"
            ],
        },
    }
    art_doc["artifact_hash"] = compute_artifact_hash(art_doc)
    V14_ARTIFACT_OUT.write_text(json.dumps(art_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'REPORT.md'}, {OUT_DIR / 'summary.json'}, and {V14_ARTIFACT_OUT}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Reuse cached Train/Val/26-27 features in outputs/nba/total_v14/dataset_cache.json",
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = OUT_DIR / "dataset_cache.json"
    if args.from_cache and cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        cache = _build_cache()
    fit_and_evaluate(cache)


if __name__ == "__main__":
    main()
