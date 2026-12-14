"""Rebuild Dec12-13 parity rows, merge strictly-PIT NBA Referee features, and screen signal."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from ml_v12.features import build_post_val_injury_index
from pure_v14.compare_last_2_weeks import (
    DATA,
    DEC12_ROWS_CACHE,
    DEC13_PIT_CACHE,
    RUNTIME_ROOT,
    SP_SC13,
    TOT_SC13,
    TOTAL_V14_ART,
    _build_inmem_states_before,
    _extract_day_rows,
    _pretip_dec12_markets,
)
from pure_v14.pit_referee_features import PIT_REF_KEYS, extract_pit_referee_features
from pure_v14.run_pure_v14_v15_study import HOLDOUT_START, S27_START, VAL_START, _load_open_close_2025_26
from pure_v14.score_today_dec13 import _fetch_dec13_espn_live, _pretip_dec13_markets
from pure_v14.test_market_beaters import _load_hist_closes
from pure_v14.train_and_eval_v14_v15_deep import _close_spread, _close_total
from total_v14.models import MatchupBoxTracker

from model_prediction.features.nba_player_ratings import GameBox, load_box_games
from model_prediction.models.nba_spread_v13 import NBA_FRANCHISES, load_spread_v13_artifacts
from model_prediction.nba_v10_forward import _capture_boxes, _game_box, _schedule_after_holdout

CACHE_IN = REPO / "outputs" / "nba" / "pure_v14" / "unified_deep_cache.pkl"
CACHE_OUT = REPO / "outputs" / "nba" / "pure_v14" / "unified_deep_ref_cache.pkl"


def _add_ref_interactions(r: dict[str, Any], rf: dict[str, float]) -> dict[str, float]:
    d = dict(rf)
    dp = r["deep"]
    pu = r["pure"]
    ftr_sum = float(pu.get("combined_pf_rate") or dp.get("sos_ftr_f_sum") or 0.0)
    pace_c = float(dp.get("sos_pace_f") or 100.0) - 99.5
    pr3 = float(dp.get("sos_3pr_sum") or 0.78) - 0.78
    ftr_diff = float(dp.get("sos_ftr_diff") or 0.0)
    d["ref_fta_x_ftr"] = float(rf["ref_fta_ex_f"]) * ftr_sum
    d["ref_pf_x_ftr"] = float(rf["ref_pf_ex_f"]) * ftr_sum
    d["ref_pace_x_pace"] = float(rf["ref_poss_ex_f"]) * pace_c
    d["ref_tot_x_3pr"] = float(rf["ref_tot_ex_f"]) * pr3
    d["ref_hw_x_ftr_diff"] = (float(rf["ref_home_fta_ex"]) + float(rf["ref_home_pf_ex"])) * ftr_diff
    d["ref_home_whistle"] = 0.5 * float(rf["ref_home_fta_ex"]) + 0.5 * float(rf["ref_home_pf_ex"])
    return d


def main() -> None:
    rows_hist = [
        {**r, "is_final": True, "status_str": "Final"} for r in pickle.loads(CACHE_IN.read_bytes())["rows"]
    ]
    _, eng_v13 = load_spread_v13_artifacts(REPO)
    tot_art = json.loads(TOTAL_V14_ART.read_text(encoding="utf-8"))
    pit_cached = pickle.loads(DEC13_PIT_CACHE.read_bytes())
    deep_map, comp_all = pit_cached["deep_map"], pit_cached["comp_all"]

    # Force rebuild of dec12_rows with fixed tf parity
    if DEC12_ROWS_CACHE.exists():
        DEC12_ROWS_CACHE.unlink()
    print("Rebuilding strictly PIT 2026-12-12 slate with full tot_pure parity...", flush=True)
    box_hist = load_box_games(DATA / "player" / "box_games.jsonl")
    sched_post = _schedule_after_holdout(REPO / "data", "2026-12-13")
    boxes_post = _capture_boxes(REPO / "data", RUNTIME_ROOT / "research" / "nba_v10_forward", sched_post)
    inj_post = build_post_val_injury_index(
        DATA / "injury_reports" / "rows",
        RUNTIME_ROOT / "injury_reports" / "nba",
        start_date=HOLDOUT_START,
        end_date_exclusive="2026-12-14",
    )
    all_games_pre13 = list(box_hist) + [_game_box(row, boxes_post.get(row["event_id"])) for row in sched_post]
    dec12_gboxes = sorted(
        [g for g in all_games_pre13 if g.date == "2026-12-12"], key=lambda g: (g.start_utc, g.event_id)
    )
    ds_sp_12, ds_tot_12 = _build_inmem_states_before("2026-12-12", all_games_pre13, eng_v13, tot_art)
    mkts12 = _pretip_dec12_markets(dec12_gboxes)
    dec12_rows = _extract_day_rows(
        dec12_gboxes, ds_sp_12, ds_tot_12, inj_post, tot_art, deep_map, comp_all, mkts12
    )
    DEC12_ROWS_CACHE.write_bytes(pickle.dumps(dec12_rows, protocol=pickle.HIGHEST_PROTOCOL))

    print("Rebuilding 2026-12-13 slate with fixed tot_pure parity & fresh ESPN scores...", flush=True)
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
        dec13_gboxes.append(
            GameBox(eid, "2026-12-13", str(ev["date"]), 2027, "regular-season", hid, aid, hn, an, 0, 0, None)
        )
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

    # Patch full total_v14.models.MatchupBoxTracker parity (exp_ortg_sum_f, lg_ortg_45, pace_mean_f/s, etc.) onto dec12 & dec13
    mb = MatchupBoxTracker()
    sorted_g = sorted(
        [
            g
            for g in all_games_pre13
            if g.season_type != "preseason"
            and g.home_name in NBA_FRANCHISES
            and g.away_name in NBA_FRANCHISES
        ],
        key=lambda g: (g.date, g.start_utc, g.event_id),
    )
    g12_map: dict[str, dict[str, float]] = {}
    g13_map: dict[str, dict[str, float]] = {}
    advanced_12 = False
    for g in sorted_g:
        if g.date >= "2026-12-12" and not g12_map:
            for g12 in dec12_gboxes:
                gb_t = GameBox(
                    g12.event_id,
                    g12.date,
                    g12.start_utc,
                    g12.season_year,
                    g12.season_type,
                    ds_tot_12.team_ids[g12.home_name],
                    ds_tot_12.team_ids[g12.away_name],
                    g12.home_name,
                    g12.away_name,
                    0,
                    0,
                    None,
                )
                g12_map[g12.event_id] = mb.extract_game_features(gb_t)
        if g.date >= "2026-12-13":
            advanced_12 = True
            for g13 in dec13_gboxes:
                gb_t = GameBox(
                    g13.event_id,
                    g13.date,
                    g13.start_utc,
                    g13.season_year,
                    g13.season_type,
                    ds_tot_13.team_ids[g13.home_name],
                    ds_tot_13.team_ids[g13.away_name],
                    g13.home_name,
                    g13.away_name,
                    0,
                    0,
                    None,
                )
                g13_map[g13.event_id] = mb.extract_game_features(gb_t)
            break
        mb.advance_game(g)
    if not advanced_12:
        for g13 in dec13_gboxes:
            gb_t = GameBox(
                g13.event_id,
                g13.date,
                g13.start_utc,
                g13.season_year,
                g13.season_type,
                ds_tot_13.team_ids[g13.home_name],
                ds_tot_13.team_ids[g13.away_name],
                g13.home_name,
                g13.away_name,
                0,
                0,
                None,
            )
            g13_map[g13.event_id] = mb.extract_game_features(gb_t)

    for r in dec12_rows:
        if r.get("tot_pure") and r["event_id"] in g12_map:
            r["tot_pure"]["feats"].update(g12_map[r["event_id"]])
    DEC12_ROWS_CACHE.write_bytes(pickle.dumps(dec12_rows, protocol=pickle.HIGHEST_PROTOCOL))
    for r in dec13_rows:
        if r.get("tot_pure") and r["event_id"] in g13_map:
            r["tot_pure"]["feats"].update(g13_map[r["event_id"]])

    all_rows = sorted(
        rows_hist + dec12_rows + dec13_rows,
        key=lambda r: (r["date"], str(r.get("start_utc") or ""), str(r["event_id"])),
    )
    print(
        f"Running strictly-PIT Referee extraction over {len(all_rows)} games (2018-10-16 .. 2026-12-13)...",
        flush=True,
    )
    ref_map = extract_pit_referee_features(all_rows, fetch_missing=True)
    for r in all_rows:
        r["ref"] = _add_ref_interactions(r, ref_map[str(r["event_id"])])

    CACHE_OUT.write_bytes(pickle.dumps({"rows": all_rows}, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"Saved enriched cache: {CACHE_OUT} (n={len(all_rows)})", flush=True)

    # 1. Verify Dec 12 & Dec 13 feature parity
    s27_ref = [r for r in all_rows if S27_START <= r["date"] <= "2026-12-11" and r.get("tot_pure")]
    d13_ref = [r for r in all_rows if r["date"] == "2026-12-13"]
    for ck in ("exp_ortg_sum_f", "pace_mean_f", "lg_ortg_45", "inj_delta", "ref_tot_ex_f", "ref_fta_ex_f"):
        src1 = [float(r["ref"][ck] if ck.startswith("ref_") else r["tot_pure"]["feats"][ck]) for r in s27_ref]
        src2 = [float(r["ref"][ck] if ck.startswith("ref_") else r["tot_pure"]["feats"][ck]) for r in d13_ref]
        print(f"  Parity check {ck:18s}: S27={np.mean(src1):7.3f} | Dec13={np.mean(src2):7.3f}")

    # 2. Screen PIT Referee univariate signal on Train (< 2025-11-03) and Val (2025-11-03..2026-02-22)
    hist_cl = _load_hist_closes()
    oc25 = _load_open_close_2025_26()
    tr = [
        r for r in all_rows if r["date"] < VAL_START and r.get("tot_pure") and r["ref"]["ref_has_crew"] > 0.5
    ]
    va = [
        r
        for r in all_rows
        if VAL_START <= r["date"] < HOLDOUT_START and r.get("tot_pure") and r["ref"]["ref_has_crew"] > 0.5
    ]

    print("\n--- PIT REFEREE SIGNAL SCREEN (Train r / Val r) ---")
    ref_keys_all = list(PIT_REF_KEYS) + [
        "ref_fta_x_ftr",
        "ref_pf_x_ftr",
        "ref_pace_x_pace",
        "ref_tot_x_3pr",
        "ref_hw_x_ftr_diff",
        "ref_home_whistle",
    ]
    for label, sub in [("Train", tr), ("Val", va)]:
        yt = np.array([float(r["actual_total"]) - float(r["tot_pure"]["base_4layer"]) for r in sub], float)
        ym = np.array([float(r["margin"]) - float(r["pure"]["m_c9"]) for r in sub], float)
        tcl = [_close_total(r, hist_cl, oc25) for r in sub]
        scl = [_close_spread(r, hist_cl, oc25) for r in sub]
        ti = [i for i, v in enumerate(tcl) if v is not None]
        si = [i for i, v in enumerate(scl) if v is not None]
        yt_mkt = np.array([float(sub[i]["actual_total"]) - float(tcl[i]) for i in ti], float)
        ym_mkt = np.array([float(sub[i]["margin"]) - float(scl[i]) for i in si], float)
        print(f"  [{label} n={len(sub)}, n_cl_tot={len(ti)}, n_cl_sp={len(si)}]")
        for k in ref_keys_all:
            x = np.array([float(r["ref"][k]) for r in sub], float)
            if np.std(x) < 1e-9:
                continue
            r_tb = float(np.corrcoef(x, yt)[0, 1])
            r_tm = float(np.corrcoef(x[ti], yt_mkt)[0, 1]) if len(ti) > 20 else 0.0
            r_sb = float(np.corrcoef(x, ym)[0, 1])
            r_sm = float(np.corrcoef(x[si], ym_mkt)[0, 1]) if len(si) > 20 else 0.0
            if max(abs(r_tb), abs(r_tm), abs(r_sb), abs(r_sm)) >= 0.025:
                print(
                    f"    {k:20s} | Tot-B4: {r_tb:+.4f} | Tot-Mkt: {r_tm:+.4f} | Mar-C9: {r_sb:+.4f} | Mar-Mkt: {r_sm:+.4f}"
                )


if __name__ == "__main__":
    main()
