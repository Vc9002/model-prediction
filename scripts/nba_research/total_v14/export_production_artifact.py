"""Extract all frozen Train-only (< 2025-11-03) parameters for ``nba-total-v14``,
write the hash-verified production & research JSON artifacts, and evaluate 12/4, 12/5, and 12/6.
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from datetime import timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from settled_common import decision_book
from spread_c9_c10.models import C9Params, build_2026_27_injury_index, fit_box_prior, game_features_c9
from tb_settled_replay import ask, finite, grade, load_snapshots, parse_utc, pnl
from total_v12.models import fit_total_linear
from total_v12.run_study import _load_2026_27_total_lines, _load_closing_totals
from total_v13.models import (
    AdaptiveV13PlayerState,
    compute_pm_drift_from_quotes,
    extract_v91_components,
    structural_total_from_components,
)

from model_prediction.features.base import GameRecord
from model_prediction.features.nba_player_ratings import (
    BoxPrior,
    GameBox,
    InjuryReportIndex,
    MinutesModel,
    PlayerLine,
    RatingParams,
    by_date,
    load_box_games,
)
from model_prediction.nba_v10_forward import _capture_boxes, _game_box, _schedule_after_holdout
from model_prediction.production_registry import compute_artifact_hash
from total_v14.models import extract_player_matchup_extras
from total_v14.run_study import (
    BOX_PATH,
    DATA,
    INJ_PATH,
    ORTHO_KEYS,
    OUT_DIR,
    PLAYER_ARTIFACT,
    RUNTIME_ROOT,
    V14_TRAIN_START,
    VAL_START,
    _walk_matchup_pit,
)

NORM = NormalDist()
ET = ZoneInfo("America/New_York")
ENGINE_OUT = REPO / "config" / "models" / "research" / "nba-total-v14-engine.json"
RESEARCH_OUT = REPO / "config" / "models" / "research" / "nba-total-v14.json"
PROD_OUT = REPO / "config" / "models" / "nba-total-v14.json"

M_KEYS = (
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
P_EX_KEYS = (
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


def _walk_v14_fast(
    games: list[GameBox],
    state: AdaptiveV13PlayerState,
    injuries: InjuryReportIndex | None,
    c9_params: C9Params,
    *,
    start: str,
    end: str,
) -> dict[str, dict[str, Any]]:
    """Identical to _walk_v14_player, skipping expensive matrix solves before ``start``."""
    out: dict[str, dict[str, Any]] = {}
    for day, day_games in by_date(games):
        if day >= end:
            break
        in_window = day >= start
        state.begin_day(day, solve=in_window)
        if in_window:
            for g in day_games:
                feats = game_features_c9(state, g, injuries, c9_params, with_oracle=False)
                feats["home_score"] = g.home_score
                feats["away_score"] = g.away_score
                feats["start_utc"] = g.start_utc
                feats["season_year"] = g.season_year
                feats["poss_hat_iso"] = (
                    state.pace_base
                    + state.pace_dev_for(g.home_id, g.season_year)
                    + state.pace_dev_for(g.away_id, g.season_year)
                )
                feats["p_extras"] = extract_player_matchup_extras(state, g, feats)
                out[str(g.event_id)] = feats
        state.add_games(day_games)
    return out


def _players_tuple(raw_rows: list[Any] | None) -> tuple[PlayerLine, ...] | None:
    if not raw_rows:
        return None
    return tuple(
        PlayerLine(str(p[0]), str(p[1]), bool(p[2]), float(p[3]), bool(p[4]), tuple(float(x) for x in p[5:]))
        for p in raw_rows
    )


def _load_dec_games_from_ledger(eids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Load game records + scoreboards for settled 12/4 and 12/5 games."""
    conn = sqlite3.connect(f"file:{RUNTIME_ROOT / 'ledgers/ledgers.db'}?mode=ro", uri=True)
    rows = conn.execute(
        f"SELECT event_id, event_start_utc, decision_payload_json, feature_payload_json, settlement_payload_json "
        f"FROM ledger_records WHERE sport='nba' AND market_type='total' AND model_id='nba-anchor-v10' "
        f"AND event_id IN ({','.join('?' * len(eids))}) ORDER BY created_at_utc DESC",
        eids,
    ).fetchall()
    conn.close()

    # Load actual final scores from schedule captures under data/
    sched = _schedule_after_holdout(REPO / "data", "2026-12-08")
    scores = {str(r["event_id"]): (int(r["home_score"]), int(r["away_score"])) for r in sched}

    slug_map: dict[str, str] = {}
    for d in ("2026-12-04", "2026-12-05", "2026-12-06"):
        pm_p = RUNTIME_ROOT / f"odds/nba/{d}/polymarket_snapshots.jsonl"
        if pm_p.exists():
            for raw in pm_p.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                rec = json.loads(raw)
                sl = str(rec.get("event_slug") or rec.get("slug") or "")
                aw, hm = str(rec.get("away_team") or ""), str(rec.get("home_team") or "")
                if sl and aw and hm:
                    slug_map[f"{aw}@{hm}"] = sl

    by_eid: dict[str, dict[str, Any]] = {}
    for eid, st, pj_s, fj_s, sj_s in rows:
        if eid in by_eid:
            continue
        pj = json.loads(pj_s or "{}")
        fj = json.loads(fj_s or "{}")
        feats = fj.get("features") or {}
        aw, hm = str(pj.get("away_team") or ""), str(pj.get("home_team") or "")
        sc = scores.get(str(eid), (0, 0))
        sl = slug_map.get(f"{aw}@{hm}", "")
        if not sl:
            for k_sl, v_sl in slug_map.items():
                if aw.split()[-1].lower() in k_sl.lower() and hm.split()[-1].lower() in k_sl.lower():
                    sl = v_sl
                    break
        by_eid[str(eid)] = {
            "event_id": str(eid),
            "tip": parse_utc(st),
            "date": parse_utc(st).astimezone(ET).date().isoformat(),
            "start_utc": st,
            "away": aw,
            "home": hm,
            "home_score": sc[0],
            "away_score": sc[1],
            "slug": sl,
            "ledger_anch": finite(feats.get("anchor_mean")),
            "ledger_line": finite(feats.get("contract_line")),
            "ledger_v91": finite(feats.get("model_mean")),
        }
    return by_eid


def main() -> None:
    cache = json.loads((OUT_DIR / "dataset_cache.json").read_text(encoding="utf-8"))
    fnames: list[str] = cache["feat_names"]
    tr_rows, va_rows = cache["tr_rows"], cache["va_rows"]
    oidx = [fnames.index(k) for k in ORTHO_KEYS]
    closes = _load_closing_totals()

    # 1. Fit v14_logit purely on Train (< 2025-11-03)
    cls_feature_names = list(ORTHO_KEYS) + [
        "iso90_minus_line",
        "iso180_minus_line",
        "v10_minus_line",
        "hl_blend_minus_line",
        "v91_minus_line",
    ]
    Xc_tr, yc_tr = [], []
    for r in tr_rows:
        cl = closes.get(r["event_id"])
        if cl is None or r["actual"] == cl:
            continue
        Xc_tr.append(
            [r["feat"][j] for j in oidx]
            + [
                r["iso90_avail"] - cl,
                r["iso180_avail"] - cl,
                r["v10_avail"] - cl,
                r["v9_1_hl_blend"] - cl,
                r["v9_1"] - cl,
            ]
        )
        yc_tr.append(1 if r["actual"] > cl else 0)
    Xc_tr_arr = np.array(Xc_tr, float)
    sc_cls = StandardScaler().fit(Xc_tr_arr)
    logit_cls = LogisticRegression(C=0.01, max_iter=1000).fit(
        sc_cls.transform(Xc_tr_arr), np.array(yc_tr, int)
    )

    # Assert exact pure-Python parity against sklearn on Val
    Xc_va = np.array(
        [
            [r["feat"][j] for j in oidx]
            + [
                r["iso90_avail"] - closes[r["event_id"]],
                r["iso180_avail"] - closes[r["event_id"]],
                r["v10_avail"] - closes[r["event_id"]],
                r["v9_1_hl_blend"] - closes[r["event_id"]],
                r["v9_1"] - closes[r["event_id"]],
            ]
            for r in va_rows
            if r["event_id"] in closes and r["actual"] != closes[r["event_id"]]
        ],
        float,
    )
    sk_p = logit_cls.predict_proba(sc_cls.transform(Xc_va))[:, 1]
    w_vec = logit_cls.coef_[0]
    b0 = float(logit_cls.intercept_[0])
    z_pure = b0 + ((Xc_va - sc_cls.mean_) / sc_cls.scale_) @ w_vec
    pure_p = 1.0 / (1.0 + np.exp(-z_pure))
    max_diff = float(np.max(np.abs(sk_p - pure_p)))
    assert max_diff < 1e-12, f"pure-Python logit mismatch: {max_diff}"
    print(f"Verified pure-Python logit parity on Val (n={len(Xc_va)}): max_diff={max_diff:.2e}", flush=True)

    # 2. Extract Train priors (< 2025-11-03) and 5-param linear total coefs
    player_art = json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8"))
    v91_art = json.loads(
        (REPO / "config/models/research/nba-total-margin-v9-1.json").read_text(encoding="utf-8")
    )
    minutes_model = MinutesModel.from_dict(player_art["minutes_model"])
    fringe_rates = [float(x) for x in player_art["box_prior"]["365"]["fringe_rates"]]
    box_hist = load_box_games(BOX_PATH)
    inj_hist = InjuryReportIndex.from_jsonl(INJ_PATH)
    train_games = [g for g in box_hist if g.date < VAL_START]
    prior_365 = BoxPrior.from_dict(player_art["box_prior"]["365"])
    prior_180 = fit_box_prior(train_games, 180.0, minutes_model, fringe_rates, 250.0, "2017-10-01", VAL_START)
    prior_90 = fit_box_prior(train_games, 90.0, minutes_model, fringe_rates, 250.0, "2017-10-01", VAL_START)
    c9_params = C9Params()

    hv10_tr = _walk_v14_fast(
        box_hist,
        AdaptiveV13PlayerState(
            RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
            prior_365,
            minutes_model,
            fringe_rates=fringe_rates,
            pace_decay=0.90,
            isolate_pace_by_season=False,
        ),
        inj_hist,
        c9_params,
        start=V14_TRAIN_START,
        end=VAL_START,
    )
    h180_tr = _walk_v14_fast(
        box_hist,
        AdaptiveV13PlayerState(
            RatingParams(180.0, (30.0,), (45.0,), prior_minutes=250.0),
            prior_180,
            minutes_model,
            fringe_rates=fringe_rates,
            pace_decay=0.82,
            isolate_pace_by_season=True,
        ),
        inj_hist,
        c9_params,
        start=V14_TRAIN_START,
        end=VAL_START,
    )
    h90_tr = _walk_v14_fast(
        box_hist,
        AdaptiveV13PlayerState(
            RatingParams(90.0, (30.0,), (45.0,), prior_minutes=250.0),
            prior_90,
            minutes_model,
            fringe_rates=fringe_rates,
            pace_decay=0.78,
            isolate_pace_by_season=True,
        ),
        inj_hist,
        c9_params,
        start=V14_TRAIN_START,
        end=VAL_START,
    )
    for dm in (h180_tr, h90_tr):
        for r in dm.values():
            r["poss_hat"] = r["poss_hat_iso"]

    fit_v10 = fit_total_linear(list(hv10_tr.values()), "v10_avail", closes)
    fit_180 = fit_total_linear(list(h180_tr.values()), "v10_avail", closes)
    fit_90 = fit_total_linear(list(h90_tr.values()), "v10_avail", closes)

    # 3. Write self-contained JSON artifacts with verified hashes
    def _prior_dict(bp: BoxPrior) -> dict[str, Any]:
        return {
            "gamma": [float(x) for x in bp.gamma],
            "delta": [float(x) for x in bp.delta],
            "hca": float(bp.hca),
            "total_const": float(bp.total_const),
            "fringe_rates": [float(x) for x in bp.fringe_rates],
        }

    engine_payload: dict[str, Any] = {
        "model_version": "nba-total-v14-engine",
        "fit": {
            "train": f"{V14_TRAIN_START} .. < {VAL_START}",
            "validation": f"{VAL_START} .. 2026-02-22",
            "note": "Frozen Train-only parameters for nba-total-v14 pure-basketball O/U logit + 4-layer base total mean.",
        },
        "base_weights": {
            "iso90_avail": 0.20,
            "iso180_avail": 0.35,
            "v10_avail": 0.30,
            "v9_1_hl_blend": 0.15,
        },
        "minutes_model": player_art["minutes_model"],
        "box_prior": {
            "90": _prior_dict(prior_90),
            "180": _prior_dict(prior_180),
            "365": _prior_dict(prior_365),
        },
        "c9_params": c9_params.to_dict(),
        "linear_fits": {
            "v10": list(fit_v10.coef),
            "iso180": list(fit_180.coef),
            "iso90": list(fit_90.coef),
        },
        "classifier": {
            "type": "logistic_regression_l2",
            "C": 0.01,
            "n_train": len(Xc_tr_arr),
            "feature_names": cls_feature_names,
            "scaler_mean": [float(x) for x in sc_cls.mean_],
            "scaler_scale": [float(x) for x in sc_cls.scale_],
            "coef": [float(x) for x in w_vec],
            "intercept": b0,
        },
        "v91_artifact_path": "config/models/research/nba-total-margin-v9-1.json",
        "v91_artifact_hash": str(v91_art["artifact_hash"]),
        "player_artifact_hash": str(player_art["artifact_hash"]),
    }
    engine_payload["artifact_hash"] = compute_artifact_hash(engine_payload)
    ENGINE_OUT.write_text(json.dumps(engine_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    research_payload: dict[str, Any] = {
        "model_version": "nba-total-v14",
        "engine": "model_prediction.models.nba_total_v14",
        "market": "total",
        "fee_coefficient": 0.06,
        "fee_source": "research_incumbent_evaluation.POLICY (Polymarket US taker fee c * p * (1 - p))",
        "fit": {
            "train": f"{V14_TRAIN_START} .. < {VAL_START}",
            "validation": f"{VAL_START} .. 2026-02-22",
            "note": (
                "Pure-basketball v14 O/U classifier (20%) + anchor normal (80%) fused with pre-tip PM "
                "orderbook drift (open -> decision): >= 2.0% override on live ESPN consensus, any non-zero "
                "drift when falling back to Polymarket mid."
            ),
        },
        "markets": {
            "total": {
                "corr_val": 0.0656,
                "corr_val_ci": [-0.0039, 0.1318],
                "fallback_override_drift": 1e-6,
                "g1": "BORDERLINE",
                "lambda": 0.0,
                "live_override_drift": 0.02,
                "logit_weight": 0.20,
                "main_min_edge": None,
                "sigma": 18.27,
            }
        },
        "status": "research",
        "serving": "not registered, not whitelisted, not serving; research candidate matching production nba-total-v14.",
        "underlying_model": {"total": "nba-total-v14-engine"},
        "underlying_artifact_hash": {"total": engine_payload["artifact_hash"]},
    }
    research_payload["artifact_hash"] = compute_artifact_hash(research_payload)
    RESEARCH_OUT.write_text(json.dumps(research_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    prod_payload = {
        **{k: v for k, v in research_payload.items() if k != "artifact_hash"},
        "markets": {
            "total": {
                **research_payload["markets"]["total"],
                "main_min_edge": -1.0,
            }
        },
        "operator_override": {
            "basis": "operator_override",
            "decided_on": "2026-12-06",
            "g1": "BORDERLINE on OOS Val (n=750): Acc 54.00%, Brier 0.2481, G1 corr +0.0656 CI [-0.0039, +0.1318]; 2026-27 PIT pre-freeze n=250: 57.6% Win (144-106), +24.83U net (+9.9% ROI).",
            "main_threshold": "none (main_min_edge -1.0)",
            "note": "Explicit operator command 2026-12-06: promotes v14_full as nba-total-v14 for NBA total (superseding nba-anchor-v10) with live auto-buyer cohort enabled.",
        },
        "serving": (
            "NBA total champion by operator override 2026-12-06 (promotion_basis operator_override, "
            "evidence historical_only); served by cli/forecast_nba_anchor_v10.py. Derived from "
            "config/models/research/nba-total-v14.json: only status, serving, main_min_edge, and operator_override differ."
        ),
        "status": "production_operator_override",
    }
    prod_payload["artifact_hash"] = compute_artifact_hash(prod_payload)
    PROD_OUT.write_text(json.dumps(prod_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {ENGINE_OUT.name}, {RESEARCH_OUT.name}, {PROD_OUT.name} cleanly.", flush=True)

    # 4. Evaluate 12/4 (n=2), 12/5 (n=2), 12/6 (n=7) AND pinpoint any feature with |z| > 3
    team_ids: dict[str, str] = {}
    for g in box_hist:
        team_ids[g.home_name] = g.home_id
        team_ids[g.away_name] = g.away_id
    team_ids["Los Angeles Clippers"] = team_ids["LA Clippers"]

    sched = _schedule_after_holdout(REPO / "data", "2026-12-08")
    boxes_post = _capture_boxes(REPO / "data", RUNTIME_ROOT / "research" / "nba_v10_forward", sched)
    rt_box_cache = {
        str(r["event_id"]): r.get("players")
        for r in (
            json.loads(l)
            for l in (RUNTIME_ROOT / "research/nba_v10_forward/box_cache.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if l.strip()
        )
    }
    all_games: list[GameBox] = list(box_hist)
    seen = {g.event_id for g in all_games}
    for row in sched:
        eid = str(row["event_id"])
        if eid in seen:
            continue
        seen.add(eid)
        pls = boxes_post.get(eid) or rt_box_cache.get(eid)
        all_games.append(_game_box(row, pls))

    dec_info = _load_dec_games_from_ledger(
        (
            "401909450",
            "401909451",
            "401909452",
            "401909453",
            "401937096",
            "401937097",
            "401937098",
            "401937099",
            "401937100",
            "401937101",
            "401937102",
        )
    )
    for eid, row in dec_info.items():
        if eid not in seen:
            seen.add(eid)
            all_games.append(
                GameBox(
                    event_id=eid,
                    date=row["date"],
                    start_utc=row["start_utc"],
                    season_year=2027,
                    season_type="regular-season",
                    home_id=team_ids[row["home"]],
                    away_id=team_ids[row["away"]],
                    home_name=row["home"],
                    away_name=row["away"],
                    home_score=int(row["home_score"]),
                    away_score=int(row["away_score"]),
                    players=_players_tuple(rt_box_cache.get(eid)),
                )
            )
    all_games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    inj_27 = build_2026_27_injury_index(
        DATA / "injury_reports/rows", RUNTIME_ROOT / "injury_reports/nba", end_date_exclusive="2026-12-07"
    )
    mf = _walk_matchup_pit(all_games, start_date="2026-12-04", end_date_exclusive="2026-12-07")
    extra_rec = [
        GameRecord(
            g.event_id,
            g.start_utc,
            "NBA",
            g.away_name,
            g.home_name,
            g.away_score,
            g.home_score,
            "regular",
            2027,
        )
        for g in all_games
        if g.date >= "2026-12-01"
    ]
    cf = extract_v91_components(
        REPO / "data",
        REPO / "config/models/research/nba-total-margin-v9-1.json",
        "2026-12-04",
        "2026-12-07",
        extra_games=extra_rec,
    )

    pv = _walk_v14_fast(
        all_games,
        AdaptiveV13PlayerState(
            RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
            prior_365,
            minutes_model,
            fringe_rates=fringe_rates,
            pace_decay=0.90,
            isolate_pace_by_season=False,
        ),
        inj_27,
        c9_params,
        start="2026-12-04",
        end="2026-12-07",
    )
    p180 = _walk_v14_fast(
        all_games,
        AdaptiveV13PlayerState(
            RatingParams(180.0, (30.0,), (45.0,), prior_minutes=250.0),
            prior_180,
            minutes_model,
            fringe_rates=fringe_rates,
            pace_decay=0.82,
            isolate_pace_by_season=True,
        ),
        inj_27,
        c9_params,
        start="2026-12-04",
        end="2026-12-07",
    )
    p90 = _walk_v14_fast(
        all_games,
        AdaptiveV13PlayerState(
            RatingParams(90.0, (30.0,), (45.0,), prior_minutes=250.0),
            prior_90,
            minutes_model,
            fringe_rates=fringe_rates,
            pace_decay=0.78,
            isolate_pace_by_season=True,
        ),
        inj_27,
        c9_params,
        start="2026-12-04",
        end="2026-12-07",
    )
    for dm in (p180, p90):
        for r in dm.values():
            r["poss_hat"] = r["poss_hat_iso"]

    snaps = load_snapshots(RUNTIME_ROOT)
    espn_all = _load_2026_27_total_lines(RUNTIME_ROOT, set(dec_info.keys()), sigma_ref=17.615)

    for label, eids in (
        ("12/4 (Settled n=2)", ("401909450", "401909451")),
        ("12/5 (Settled n=2)", ("401909452", "401909453")),
        (
            "12/6 (Upcoming n=7)",
            ("401937096", "401937097", "401937098", "401937099", "401937100", "401937101", "401937102"),
        ),
    ):
        print(f"\n================ {label} ================", flush=True)
        for eid in eids:
            info = dec_info[eid]
            tip = info["tip"]
            slug = info["slug"]
            el = espn_all.get(eid)
            is_live = (
                bool(el and el["source"] == "espn_pretip_consensus") if info["date"] != "2026-12-06" else True
            )
            anch = (
                float(el["anchor_total"])
                if el
                else float(info["ledger_anch"] or info["ledger_line"] or 220.0)
            )
            ref_l = float(el["total_line"]) if el else float(info["ledger_line"] or 220.0)

            all_tot = [
                x
                for x in snaps.get(slug, [])
                if x.get("market_type") == "total"
                and finite(x.get("line")) is not None
                and x.get("_obs") <= tip - timedelta(minutes=5)
            ]
            tot_q = (
                [q for q in all_tot if q.get("_obs") == max(x["_obs"] for x in all_tot)]
                if info["date"] == "2026-12-06"
                else [
                    q
                    for q in decision_book(snaps[slug], tip)
                    if q.get("market_type") == "total" and finite(q.get("line")) is not None
                ]
            )
            q = min(tot_q, key=lambda rw: (abs(float(rw["line"]) - ref_l), abs(ask(rw["long"]) - 0.5)))
            c_l = float(q["line"])
            ao, au = ask(q["long"]), ask(q["short"])
            same_l = sorted(
                [
                    x
                    for x in all_tot
                    if abs(float(x["line"]) - c_l) < 1e-6
                    and finite(ask(x["long"])) is not None
                    and finite(ask(x["short"])) is not None
                ],
                key=lambda x: x["_obs"],
            )
            pm_drift = (
                compute_pm_drift_from_quotes(ask(same_l[0]["long"]), ask(same_l[0]["short"]), ao, au, 18.27)[
                    0
                ]
                if len(same_l) >= 2
                else 0.0
            )

            c, m, rv, r180, r90 = cf[eid], mf[eid], pv[eid], p180[eid], p90[eid]
            pv10 = fit_v10.predict(rv, "v10_avail")
            p180_v = fit_180.predict(r180, "v10_avail")
            p90_v = fit_90.predict(r90, "v10_avail")
            p_ex = fit_v10.predict(rv, "v10_exavail")
            hl_blend = structural_total_from_components(c, w3=0.10, w10=0.45, w25=0.45, ot_scale=0.0)
            v91_val = float(c["v91_exact"])

            if None in (pv10, p180_v, p90_v, p_ex):
                b4 = hl_blend
                po_cls = 1.0 - NORM.cdf((c_l - hl_blend) / 18.27)
                top_str = f"fallback({rv['variants']['v10_avail'].get('reason')})"
            else:
                b4 = 0.20 * float(p90_v) + 0.35 * float(p180_v) + 0.30 * float(pv10) + 0.15 * hl_blend
                pe = r180["p_extras"]
                fv_full = [
                    float(p180_v) - float(m["lg_tot_45"]),
                    float(p90_v) - float(m["lg_tot_45"]),
                    float(pv10) - float(m["lg_tot_45"]),
                    float(p180_v) - float(p_ex),
                    float(p90_v) - float(p180_v),
                    hl_blend - float(m["lg_tot_45"]),
                    float(c["pts_hl3"]) - float(c["pts_hl25"]),
                    float(c["fatigue_total"]),
                    float(r180["poss_hat"]) - float(m["lg_pace_45"]),
                    float(c["poss_hl10"]) - float(c["league_pace"]),
                    *[float(pe[k]) for k in P_EX_KEYS],
                    *[float(m[k]) for k in M_KEYS],
                ]
                xd = np.array(
                    [fv_full[fnames.index(k)] for k in ORTHO_KEYS]
                    + [
                        float(p90_v) - c_l,
                        float(p180_v) - c_l,
                        float(pv10) - c_l,
                        hl_blend - c_l,
                        v91_val - c_l,
                    ],
                    float,
                )
                z_terms = ((xd - sc_cls.mean_) / sc_cls.scale_) * w_vec
                z_sum = float(b0 + np.sum(z_terms))
                po_cls = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z_sum))))
                top_idx = int(np.argmax(np.abs(z_terms)))
                top_str = f"z={z_sum:+.3f} top={cls_feature_names[top_idx]}({xd[top_idx]:.3f},z={z_terms[top_idx]:+.3f})"

            po_a10 = 1.0 - NORM.cdf((c_l - anch) / 17.615)
            po_v10 = (
                (v91_val >= c_l) if (abs(po_a10 - 0.5) < 1e-9 and abs(c_l - ref_l) < 1e-6) else (po_a10 > 0.5)
            )
            po_a14 = 1.0 - NORM.cdf((c_l - anch) / 18.27)
            if (is_live and abs(pm_drift) >= 0.020) or (not is_live and abs(pm_drift) >= 1e-6):
                po_full = pm_drift > 0.0
                p_full = max(0.01, min(0.99, 0.5 + pm_drift))
                drv = f"PM_drift({100 * pm_drift:+.2f}%)"
            else:
                p_full = 0.80 * po_a14 + 0.20 * po_cls
                po_full = p_full > 0.5
                drv = f"80/20({100 * p_full:.1f}%)"

            if info["date"] != "2026-12-06":
                act = int(info["away_score"] + info["home_score"])
                g_v10 = grade(
                    {"away_score": info["away_score"], "home_score": info["home_score"]},
                    "total",
                    {"team": "over" if po_v10 else "under", "line": c_l},
                )
                g_full = grade(
                    {"away_score": info["away_score"], "home_score": info["home_score"]},
                    "total",
                    {"team": "over" if po_full else "under", "line": c_l},
                )
                a10 = ao if po_v10 else au
                a14 = ao if po_full else au
                n10 = pnl(g_v10, min(0.999, a10 + 0.06 * a10 * (1 - a10)))
                n14 = pnl(g_full, min(0.999, a14 + 0.06 * a14 * (1 - a14)))
                print(
                    f"  {info['away']} @ {info['home']} | Final={info['away_score']}-{info['home_score']} ({act}) | Line={c_l} Anch={anch:.1f} | b4={b4:.1f} v91={v91_val:.1f} | "
                    f"P_clsO={100 * po_cls:.1f}% [{top_str}] | v10={'O' if po_v10 else 'U'}({g_v10.upper()} @{100 * a10:.0f}c {n10:+.2f}U) | "
                    f"v14_full={'O' if po_full else 'U'}({g_full.upper()} @{100 * a14:.0f}c {n14:+.2f}U) [{drv}]",
                    flush=True,
                )
            else:
                a10 = ao if po_v10 else au
                a14 = ao if po_full else au
                print(
                    f"  {info['away']:22s} @ {info['home']:22s} | Line={c_l} Anch={anch:.1f} b4={b4:.1f} | "
                    f"P_clsO={100 * po_cls:.1f}% [{top_str}] | v10={'O' if po_v10 else 'U'}(@{100 * a10:.0f}c) | v14_full={'O' if po_full else 'U'}(@{100 * a14:.0f}c) [{drv}]",
                    flush=True,
                )


if __name__ == "__main__":
    main()
