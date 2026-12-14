"""Build Unified 2018-2026-12-12 PIT Dataset for Pure Spread (v14) & Pure Total (v15).

Reuses cached Spread/ML pure features (``outputs/nba/spread_v13/dataset_cache.pkl``)
and extends:
  1. New PIT availability-weighted Lineup Archetype, Rim-Protection, 3PT-Spacing,
     Rebound-Collision & Star-Creator-Shock features across ALL 10,587 games.
  2. Full Totals pure basketball pipeline (`base_4layer`, `iso180`, `iso90`, `v10_avail`,
     `v9_1_hl_blend`, `MatchupBoxTracker` total collisions) extended cleanly across
     Train (< 2025-11-03), Val (2025-11-03..2026-02-22), Holdout26 (2026-02-23..2026-06-30),
     and FULL S27 (2026-10-20..2026-12-12).
  3. Post-hoc-only market evaluation attachments (Vegas closing totals & spreads,
     S27 Polymarket Total & Spread contracts, and S27 ESPN total consensus) stored
     strictly under ``market_eval`` and NEVER fed to any pure prediction model.

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/pure_v14/build_pure_dataset.py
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

from ml_v12.features import build_post_val_injury_index
from pure_v14.lineup_features import LINEUP_ARCHETYPE_KEYS, extract_lineup_archetype_features
from settled_common import attach, decision_book, load_sport
from spread_c9_c10.models import C9Params, fit_box_prior, game_features_c9, iter_walk_custom, project_team_c9
from tb_settled_replay import ask, finite
from total_v12.models import fit_total_linear
from total_v12.run_study import _load_2026_27_total_lines, _load_closing_totals
from total_v13.models import AdaptiveV13PlayerState, extract_v91_components, structural_total_from_components
from total_v13.run_study import _walk_v13_features
from total_v14.models import MatchupBoxTracker, extract_player_matchup_extras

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
BOX_PATH = DATA / "player" / "box_games.jsonl"
INJ_PATH = DATA / "player" / "injury_index.jsonl"
PLAYER_ARTIFACT = REPO / "config" / "models" / "research" / "nba-player-v10.json"
V91_TOTAL_ARTIFACT = REPO / "config" / "models" / "research" / "nba-total-margin-v9-1.json"
SPREAD_CACHE = REPO / "outputs" / "nba" / "spread_v13" / "dataset_cache.pkl"
RUNTIME_ROOT = Path("E:/model-prediction-runtime")
OUT_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_cache.pkl"

TRAIN_START = "2018-10-16"
V14_TRAIN_START = "2021-10-01"
VAL_START = "2025-11-03"
S27_START = "2026-10-20"
END_DATE_EXCL = "2026-12-13"


def _proj_or_fallback(
    st: AdaptiveV13PlayerState, team_id: str, sy: int, rep: Any | None, c9: C9Params | None = None
) -> Any:
    if rep is not None and rep.players is not None:
        pav = (
            project_team_c9(st, team_id, sy, rep, c9) if c9 is not None else st.project_team(team_id, sy, rep)
        )
        if pav.reason is None:
            return pav
    return project_team_c9(st, team_id, sy, None, c9) if c9 is not None else st.project_team(team_id, sy)


def _select_s27_pm_totals(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    games, snaps = load_sport(RUNTIME_ROOT, "nba")
    attach(games, snaps)
    partial_tokens = ("-1h-", "-2h-", "-1q-", "-2q-", "-3q-", "-4q-", "-tt-", "-tt1h-", "-tt2h-")
    pm_tot: dict[str, dict[str, Any]] = {}
    s27_ids = {str(r["event_id"]) for r in rows if r["date"] >= S27_START}
    for eid in s27_ids:
        lg = games.get(eid)
        if lg is None or lg.get("slug") not in snaps:
            continue
        book = decision_book(snaps[lg["slug"]], lg["tip"])
        cands = []
        for q in book:
            if q.get("market_type") != "total":
                continue
            slug = str(q.get("market_slug") or "").lower()
            if any(tok in slug for tok in partial_tokens):
                continue
            line = finite(q.get("line"))
            if line is None:
                continue
            ao, au = ask(q.get("long")), ask(q.get("short"))
            if ao is None or au is None or not (0.01 < ao < 0.99 and 0.01 < au < 0.99):
                continue
            cands.append((q, float(line), float(ao), float(au)))
        if not cands:
            continue
        best_q, line, ao, au = min(cands, key=lambda t: abs(t[2] - 0.5))
        pm_tot[eid] = {
            "line": line,
            "ask_over": ao,
            "ask_under": au,
            "market_slug": best_q.get("market_slug"),
        }
    espn_27 = _load_2026_27_total_lines(RUNTIME_ROOT, s27_ids, sigma_ref=17.615)
    return pm_tot, espn_27


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sp_cache = pickle.loads(SPREAD_CACHE.read_bytes())
    sp_rows: list[dict[str, Any]] = sp_cache["rows"]
    print(f"Loaded spread_v13 rows: {len(sp_rows)}", flush=True)

    artifact = json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8"))
    minutes_model = MinutesModel.from_dict(artifact["minutes_model"])
    fringe_rates = [float(x) for x in artifact["box_prior"]["365"]["fringe_rates"]]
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

    # 1. Total MatchupBoxTracker + v9.1 components across 2018..2026-12-12
    print("=== Step 1: Extract MatchupBoxTracker & v9.1 Total Components ===", flush=True)
    tracker = MatchupBoxTracker()
    by_day: dict[str, list[Any]] = defaultdict(list)
    for g in all_games:
        if g.date < END_DATE_EXCL:
            by_day[g.date].append(g)
    tot_matchup: dict[str, dict[str, float]] = {}
    for day in sorted(by_day):
        dgames = by_day[day]
        if day >= TRAIN_START:
            for g in dgames:
                tot_matchup[str(g.event_id)] = tracker.extract_game_features(g)
        for g in dgames:
            tracker.advance_game(g)

    comp_all = extract_v91_components(
        REPO / "data", V91_TOTAL_ARTIFACT, V14_TRAIN_START, END_DATE_EXCL, box_games=all_games
    )

    # 2. Walk 365 player state (2016..2026-12-12) for PIT Lineup Archetype features + 180/90 for Totals
    print("=== Step 2: Walk Player States (365 lineup archetypes + 180/90 totals) ===", flush=True)
    train_games = [g for g in box_hist if g.date < VAL_START]
    prior_365 = BoxPrior.from_dict(artifact["box_prior"]["365"])
    prior_180 = fit_box_prior(train_games, 180.0, minutes_model, fringe_rates, 250.0, "2017-10-01", VAL_START)
    prior_90 = fit_box_prior(train_games, 90.0, minutes_model, fringe_rates, 250.0, "2017-10-01", VAL_START)
    c9 = C9Params(
        rot_weight=1.0,
        starter_weight=0.7,
        deep_weight=0.7,
        max_upscale=1.65,
        max_player_min=39.0,
        replacement_scale=1.0,
    )

    st_365 = AdaptiveV13PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        prior_365,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    st_v10 = AdaptiveV13PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        prior_365,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.90,
        isolate_pace_by_season=False,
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

    lineup_all: dict[str, dict[str, float]] = {}

    def _on_day_365(day: str, day_games: list[Any], st: AdaptiveV13PlayerState) -> None:
        if day < TRAIN_START:
            return
        inj = inj_hist if day < HOLDOUT_START else inj_post
        cov = inj.covers(day)
        for g in day_games:
            eid = str(g.event_id)
            when = decision_time(g)
            rep_h = inj.team_report(day, g.away_name, g.home_name, g.home_name, when) if cov else None
            rep_a = inj.team_report(day, g.away_name, g.home_name, g.away_name, when) if cov else None
            ex_h = st.project_team(g.home_id, g.season_year)
            ex_a = st.project_team(g.away_id, g.season_year)
            av_h = _proj_or_fallback(st, g.home_id, g.season_year, rep_h, c9=c9)
            av_a = _proj_or_fallback(st, g.away_id, g.season_year, rep_a, c9=c9)
            lineup_all[eid] = extract_lineup_archetype_features(st, ex_h, ex_a, av_h, av_a)

    iter_walk_custom(all_games, st_365, start=TRAIN_START, end=END_DATE_EXCL, on_day=_on_day_365)

    def _walk_with_split_inj(st: AdaptiveV13PlayerState, label: str) -> dict[str, dict[str, Any]]:
        res: dict[str, dict[str, Any]] = {}

        def _od(day: str, dgames: list[Any], s: AdaptiveV13PlayerState) -> None:
            if day < V14_TRAIN_START:
                return
            inj = inj_hist if day < HOLDOUT_START else inj_post
            for g in dgames:
                f = game_features_c9(s, g, inj, c9, with_oracle=False)
                f["home_score"] = g.home_score
                f["away_score"] = g.away_score
                f["start_utc"] = g.start_utc
                f["season_year"] = g.season_year
                f["poss_hat_iso"] = (
                    s.pace_base
                    + s.pace_dev_for(g.home_id, g.season_year)
                    + s.pace_dev_for(g.away_id, g.season_year)
                )
                f["p_extras"] = extract_player_matchup_extras(s, g, f)
                res[str(g.event_id)] = f

        iter_walk_custom(all_games, st, start=V14_TRAIN_START, end=END_DATE_EXCL, on_day=_od)
        print(f"  walked {label}: {len(res)} games", flush=True)
        return res

    # Re-use _walk_v13_features for v10 (< Holdout + >= Holdout split cleanly using merged injury lookup)
    class _MergedInj:
        def covers(self, day: str) -> bool:
            return (inj_hist if day < HOLDOUT_START else inj_post).covers(day)

        def team_report(self, day: str, away: str, home: str, team: str, when: Any) -> Any:
            return (inj_hist if day < HOLDOUT_START else inj_post).team_report(day, away, home, team, when)

    merged_inj = _MergedInj()
    tot_v10 = _walk_v13_features(all_games, st_v10, merged_inj, c9, start=V14_TRAIN_START, end=END_DATE_EXCL)
    tot_180 = _walk_with_split_inj(st_180, "iso180")
    tot_90 = _walk_with_split_inj(st_90, "iso90")
    for r in tot_180.values():
        r["poss_hat"] = r["poss_hat_iso"]
    for r in tot_90.values():
        r["poss_hat"] = r["poss_hat_iso"]

    closes_hist = _load_closing_totals()
    fit_v10_av = fit_total_linear(
        [r for r in tot_v10.values() if r["date"] < VAL_START], "v10_avail", closes_hist
    )
    fit_180_av = fit_total_linear(
        [r for r in tot_180.values() if r["date"] < VAL_START], "v10_avail", closes_hist
    )
    fit_90_av = fit_total_linear(
        [r for r in tot_90.values() if r["date"] < VAL_START], "v10_avail", closes_hist
    )

    # 3. Enrich unified rows & attach Total features + post-hoc markets
    print("=== Step 3: Enrich rows & attach PM Total + Vegas Closing Lines ===", flush=True)
    pm_tot_27, espn_tot_27 = _select_s27_pm_totals(sp_rows)
    print(
        f"S27 PM total contracts matched: {len(pm_tot_27)}, ESPN total lines: {len(espn_tot_27)}", flush=True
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
    tot_feat_names = (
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
    )

    enriched = 0
    tot_ok = 0
    for r in sp_rows:
        eid = str(r["event_id"])
        lu = lineup_all.get(eid)
        if lu:
            r["pure"].update(lu)
            enriched += 1
        else:
            for k in LINEUP_ARCHETYPE_KEYS:
                r["pure"][k] = 0.0

        # Totals block (strictly >= 2021-10-19)
        r["actual_total"] = float(r["home_score"] + r["away_score"])
        r["tot_pure"] = None
        c, m, rv, r180, r90 = (
            comp_all.get(eid),
            tot_matchup.get(eid),
            tot_v10.get(eid),
            tot_180.get(eid),
            tot_90.get(eid),
        )
        if None not in (c, m, rv, r180, r90):
            pv10 = fit_v10_av.predict(rv, "v10_avail")
            p180 = fit_180_av.predict(r180, "v10_avail")
            p90 = fit_90_av.predict(r90, "v10_avail")
            p_ex = fit_v10_av.predict(rv, "v10_exavail")
            if None not in (pv10, p180, p90, p_ex):
                hl_blend = structural_total_from_components(c, w3=0.10, w10=0.45, w25=0.45, ot_scale=0.0)
                pe = r180["p_extras"]
                tf = {
                    "p180_rel": float(p180) - float(m["lg_tot_45"]),
                    "p90_rel": float(p90) - float(m["lg_tot_45"]),
                    "pv10_rel": float(pv10) - float(m["lg_tot_45"]),
                    "inj_delta": float(p180) - float(p_ex),
                    "p90_minus_p180": float(p90) - float(p180),
                    "hl_blend_rel": hl_blend - float(m["lg_tot_45"]),
                    "pts_hl3_25_diff": float(c["pts_hl3"]) - float(c["pts_hl25"]),
                    "fatigue_total": float(c["fatigue_total"]),
                    "poss_iso_rel": float(r180["poss_hat"]) - float(m["lg_pace_45"]),
                    "poss_hl10_rel": float(c["poss_hl10"]) - float(c["league_pace"]),
                }
                for k in p_ex_keys:
                    tf[k] = float(pe[k])
                for k in m_keys:
                    tf[k] = float(m[k])
                # Also expose the 16 new availability-weighted lineup features here!
                for k in LINEUP_ARCHETYPE_KEYS:
                    tf[k] = float(r["pure"][k])
                r["tot_pure"] = {
                    "v9_1": float(c["v91_exact"]),
                    "v9_1_hl_blend": float(hl_blend),
                    "v10_avail": float(pv10),
                    "iso180_avail": float(p180),
                    "iso90_avail": float(p90),
                    "base_4layer": float(
                        0.20 * float(p90) + 0.35 * float(p180) + 0.30 * float(pv10) + 0.15 * float(hl_blend)
                    ),
                    "feats": tf,
                }
                tot_ok += 1

        r["tot_close_hist"] = closes_hist.get(eid)
        r["pm_tot_mkt"] = pm_tot_27.get(eid)
        r["espn_tot_27"] = espn_tot_27.get(eid)

    payload = {
        "rows": sp_rows,
        "lineup_keys": LINEUP_ARCHETYPE_KEYS,
        "tot_feat_names": tot_feat_names,
        "stats": {
            "total": len(sp_rows),
            "lineup_enriched": enriched,
            "totals_ready": tot_ok,
            "pm_tot_s27": len(pm_tot_27),
        },
    }
    OUT_PATH.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"Saved {OUT_PATH}: {payload['stats']}", flush=True)


if __name__ == "__main__":
    main()
