"""Run v10, v14_hgbr, v14_logit, and v14_full strictly read-only on Yesterday (12/5) and Today (12/6).

Zero retraining or parameter edits: loads all Train (< 2025-11-03) model fits cleanly,
walks state forward PIT through 12/5 settled games (`box_cache.jsonl`), and evaluates:
  - Yesterday (2026-12-05 ET, n=2 settled games)
  - Today (2026-12-06 ET, n=7 live morning slate games using latest snapshots up to now)
"""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from settled_common import attach, decision_book
from spread_c9_c10.models import C9Params, build_2026_27_injury_index, fit_box_prior
from tb_settled_replay import ask, finite, grade, load_snapshots, parse_utc, pnl
from total_v12.models import fit_total_linear
from total_v12.run_study import _load_2026_27_total_lines, _load_closing_totals
from total_v13.compare_recent_days import _load_dec_games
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
    MinutesModel,
    PlayerLine,
    RatingParams,
    load_box_games,
)
from model_prediction.nba_v10_forward import _capture_boxes, _game_box, _schedule_after_holdout
from total_v14.run_study import (
    BOX_PATH,
    DATA,
    INJ_PATH,
    ORTHO_KEYS,
    OUT_DIR,
    PLAYER_ARTIFACT,
    RUNTIME_ROOT,
    VAL_START,
    _base_4layer,
    _walk_matchup_pit,
    _walk_v14_player,
)

NORM = NormalDist()
ET = ZoneInfo("America/New_York")


def _load_today_1206_games(team_ids: dict[str, str]) -> list[dict[str, Any]]:
    """Read-only fetch of today's 2026-12-06 7 NBA games from ledgers.db + 2026-12-06 snapshots."""
    conn = sqlite3.connect(f"file:{RUNTIME_ROOT / 'ledgers/ledgers.db'}?mode=ro", uri=True)
    rows = conn.execute(
        "SELECT DISTINCT event_id, event_start_utc, decision_payload_json, feature_payload_json "
        "FROM ledger_records WHERE sport='nba' AND event_start_utc >= '2026-12-06T12:00Z' AND market_type='total' AND model_id='nba-anchor-v10' "
        "ORDER BY created_at_utc DESC"
    ).fetchall()
    conn.close()

    # Map slug directly from 2026-12-06 polymarket_snapshots.jsonl
    slug_map: dict[str, str] = {}
    pm_p = RUNTIME_ROOT / "odds/nba/2026-12-06/polymarket_snapshots.jsonl"
    if pm_p.exists():
        for line in pm_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            sl = str(d.get("event_slug") or d.get("slug") or "")
            aw, hm = str(d.get("away_team") or ""), str(d.get("home_team") or "")
            if sl and aw and hm:
                slug_map[f"{aw}@{hm}"] = sl

    by_eid: dict[str, dict[str, Any]] = {}
    for eid, st, pj_s, fj_s in rows:
        if eid in by_eid:
            continue
        pj = json.loads(pj_s or "{}")
        fj = json.loads(fj_s or "{}")
        feats = fj.get("features") or {}
        aw, hm = str(pj.get("away_team") or ""), str(pj.get("home_team") or "")
        by_eid[eid] = {
            "event_id": str(eid),
            "tip": parse_utc(st),
            "date": parse_utc(st).astimezone(ET).date().isoformat(),
            "start_utc": st,
            "away": aw,
            "home": hm,
            "away_id": team_ids[aw],
            "home_id": team_ids[hm],
            "ledger_anch": finite(feats.get("anchor_mean")),
            "ledger_line": finite(feats.get("contract_line")),
            "ledger_v91": finite(feats.get("model_mean")),
            "ledger_sel": pj.get("selection"),
            "slug": slug_map.get(f"{aw}@{hm}", ""),
        }
    return sorted(by_eid.values(), key=lambda r: r["tip"])


def _players_tuple(raw_rows: list[Any] | None) -> tuple[PlayerLine, ...] | None:
    if not raw_rows:
        return None
    return tuple(
        PlayerLine(str(p[0]), str(p[1]), bool(p[2]), float(p[3]), bool(p[4]), tuple(float(x) for x in p[5:]))
        for p in raw_rows
    )


def main() -> None:
    # 1. Fit v14_hgbr and v14_logit strictly on Train (< 2025-11-03) from cached dataset
    cache = json.loads((OUT_DIR / "dataset_cache.json").read_text(encoding="utf-8"))
    fnames: list[str] = cache["feat_names"]
    tr_rows = cache["tr_rows"]
    oidx = [fnames.index(k) for k in ORTHO_KEYS]
    closes = _load_closing_totals()

    X_tr_o = np.array([r["feat"] for r in tr_rows], float)[:, oidx]
    y_tr_act = np.array([r["actual"] for r in tr_rows], float)
    b_tr = _base_4layer(tr_rows)
    hg_v14 = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=80,
        min_samples_leaf=120,
        l2_regularization=60.0,
        random_state=20261206,
    ).fit(X_tr_o, y_tr_act - b_tr)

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

    # 2. Build GameBox stream seamlessly through Yesterday (12/5) + Today (12/6) placeholders
    box_hist = load_box_games(BOX_PATH)
    team_ids: dict[str, str] = {}
    for g in box_hist:
        team_ids[g.home_name] = g.home_id
        team_ids[g.away_name] = g.away_id
    if "LA Clippers" in team_ids and "Los Angeles Clippers" not in team_ids:
        team_ids["Los Angeles Clippers"] = team_ids["LA Clippers"]
    elif "Los Angeles Clippers" in team_ids and "LA Clippers" not in team_ids:
        team_ids["LA Clippers"] = team_ids["Los Angeles Clippers"]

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

    dec_lgames = _load_dec_games()
    today_1206 = _load_today_1206_games(team_ids)
    # Match 12/6 slugs directly from 2026-12-06 snapshots using mascot match + event_start_utc
    snaps = load_snapshots(RUNTIME_ROOT)
    title_by_slug: dict[str, str] = {}
    pm_p = RUNTIME_ROOT / "odds/nba/2026-12-06/polymarket_snapshots.jsonl"
    if pm_p.exists():
        for line in pm_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            sl = str(d.get("event_slug") or "")
            if sl and sl not in title_by_slug:
                title_by_slug[sl] = str(d.get("event_title") or "")
    for tg in today_1206:
        if not tg["slug"]:
            aw_mascot = tg["away"].split()[-1].lower()
            hm_mascot = tg["home"].split()[-1].lower()
            for sl, title in title_by_slug.items():
                tl = title.lower()
                if aw_mascot in tl and hm_mascot in tl:
                    tg["slug"] = sl
                    break

    all_games: list[GameBox] = list(box_hist)
    seen_eids = {g.event_id for g in all_games}
    for row in sched:
        eid = str(row["event_id"])
        if eid in seen_eids:
            continue
        seen_eids.add(eid)
        pls = boxes_post.get(eid) or rt_box_cache.get(eid)
        all_games.append(_game_box(row, pls))

    # Add 12/5 settled games if absent from sched
    for eid in ("401909452", "401909453"):
        if eid not in seen_eids and eid in dec_lgames:
            lg = dec_lgames[eid]
            seen_eids.add(eid)
            all_games.append(
                GameBox(
                    event_id=eid,
                    date=lg["tip"].astimezone(ET).date().isoformat(),
                    start_utc=lg["tip"].isoformat(),
                    season_year=2027,
                    season_type="regular",
                    home_id=team_ids[lg["home"]],
                    away_id=team_ids[lg["away"]],
                    home_name=lg["home"],
                    away_name=lg["away"],
                    home_score=int(lg["home_score"]),
                    away_score=int(lg["away_score"]),
                    players=_players_tuple(rt_box_cache.get(eid)),
                )
            )

    # Add 12/6 upcoming games (score=0, players=None -> walked ONLY up to BEFORE 12/6)
    for tg in today_1206:
        if tg["event_id"] not in seen_eids:
            seen_eids.add(tg["event_id"])
            all_games.append(
                GameBox(
                    event_id=tg["event_id"],
                    date="2026-12-06",
                    start_utc=tg["start_utc"],
                    season_year=2027,
                    season_type="regular",
                    home_id=tg["home_id"],
                    away_id=tg["away_id"],
                    home_name=tg["home"],
                    away_name=tg["away"],
                    home_score=0,
                    away_score=0,
                    players=None,
                )
            )
    all_games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    # 3. Walk PIT features cleanly through 2026-12-06
    artifact = json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8"))
    minutes_model = MinutesModel.from_dict(artifact["minutes_model"])
    fringe_rates = [float(x) for x in artifact["box_prior"]["365"]["fringe_rates"]]
    train_games = [g for g in box_hist if g.date < VAL_START]
    prior_365 = BoxPrior.from_dict(artifact["box_prior"]["365"])
    prior_180 = fit_box_prior(train_games, 180.0, minutes_model, fringe_rates, 250.0, "2017-10-01", VAL_START)
    prior_90 = fit_box_prior(train_games, 90.0, minutes_model, fringe_rates, 250.0, "2017-10-01", VAL_START)
    c9_params = C9Params()
    inj_27 = build_2026_27_injury_index(
        DATA / "injury_reports/rows", RUNTIME_ROOT / "injury_reports/nba", end_date_exclusive="2026-12-07"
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

    matchup_f = _walk_matchup_pit(all_games, start_date="2026-12-05", end_date_exclusive="2026-12-07")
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
        if g.date >= "2026-12-03"
    ]
    comp_f = extract_v91_components(
        REPO / "data",
        REPO / "config/models/research/nba-total-margin-v9-1.json",
        "2026-12-05",
        "2026-12-07",
        extra_games=extra_rec,
    )
    p_v10_map = _walk_v14_player(all_games, st_v10, inj_27, c9_params, start="2026-12-05", end="2026-12-07")
    p_180_map = _walk_v14_player(all_games, st_180, inj_27, c9_params, start="2026-12-05", end="2026-12-07")
    p_90_map = _walk_v14_player(all_games, st_90, inj_27, c9_params, start="2026-12-05", end="2026-12-07")

    from model_prediction.features.nba_player_ratings import InjuryReportIndex

    inj_hist = InjuryReportIndex.from_jsonl(INJ_PATH)
    hv10_tr = _walk_v14_player(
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
        start="2021-10-01",
        end=VAL_START,
    )
    h180_tr = _walk_v14_player(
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
        start="2021-10-01",
        end=VAL_START,
    )
    h90_tr = _walk_v14_player(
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
        start="2021-10-01",
        end=VAL_START,
    )
    for dm in (h180_tr, h90_tr, p_180_map, p_90_map):
        for r in dm.values():
            r["poss_hat"] = r["poss_hat_iso"]
    fit_v10 = fit_total_linear(list(hv10_tr.values()), "v10_avail", closes)
    fit_180 = fit_total_linear(list(h180_tr.values()), "v10_avail", closes)
    fit_90 = fit_total_linear(list(h90_tr.values()), "v10_avail", closes)

    # 4. Score 12/5 (Yesterday) and 12/6 (Today)
    espn_05 = _load_2026_27_total_lines(RUNTIME_ROOT, {"401909452", "401909453"}, sigma_ref=17.615)
    attach(dec_lgames, snaps)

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

    def _score_event(
        eid: str,
        tip: Any,
        slug: str,
        anch: float,
        ref_l: float,
        is_live: bool,
        fallback_v91: float | None = None,
        lg_obj: dict | None = None,
    ) -> dict[str, Any]:
        c = comp_f[eid]
        m = matchup_f[eid]
        rv, r180, r90 = p_v10_map[eid], p_180_map[eid], p_90_map[eid]
        pv10 = fit_v10.predict(rv, "v10_avail")
        p180 = fit_180.predict(r180, "v10_avail")
        p90 = fit_90.predict(r90, "v10_avail")
        p_ex = fit_v10.predict(rv, "v10_exavail")
        hl_blend = structural_total_from_components(c, w3=0.10, w10=0.45, w25=0.45, ot_scale=0.0)
        pe = r180["p_extras"]
        # Fallback cleanly to structural hl_blend if 2026-12-06 early injury report isn't submitted yet
        use_struct = None in (pv10, p180, p90, p_ex)
        inj_reason = rv["variants"]["v10_avail"].get("reason") if rv else "MISSING"
        if use_struct:
            v14_pt = hl_blend
            p90_v = p180_v = pv10_v = hl_blend
            b4 = hl_blend
            fv_full = None
        else:
            p90_v, p180_v, pv10_v = float(p90), float(p180), float(pv10)
            b4 = 0.20 * p90_v + 0.35 * p180_v + 0.30 * pv10_v + 0.15 * hl_blend
            fv_full = [
                p180_v - float(m["lg_tot_45"]),
                p90_v - float(m["lg_tot_45"]),
                pv10_v - float(m["lg_tot_45"]),
                p180_v - float(p_ex),
                p90_v - p180_v,
                hl_blend - float(m["lg_tot_45"]),
                float(c["pts_hl3"]) - float(c["pts_hl25"]),
                float(c["fatigue_total"]),
                float(r180["poss_hat"]) - float(m["lg_pace_45"]),
                float(c["poss_hl10"]) - float(c["league_pace"]),
                *[float(pe[k]) for k in p_ex_keys],
                *[float(m[k]) for k in m_keys],
            ]
            fv_o = np.array([[fv_full[fnames.index(k)] for k in ORTHO_KEYS]], float)
            v14_pt = float(b4 + hg_v14.predict(fv_o)[0])

        # Quote & PM orderbook drift
        all_tot = [
            x
            for x in snaps.get(slug, [])
            if x.get("market_type") == "total"
            and finite(x.get("line")) is not None
            and x.get("_obs") <= tip - timedelta(minutes=5)
        ]
        tot_q = (
            [q for q in all_tot if q.get("_obs") == max(x["_obs"] for x in all_tot)]
            if lg_obj is None
            else [
                q
                for q in decision_book(snaps[slug], tip)
                if q.get("market_type") == "total" and finite(q.get("line")) is not None
            ]
        )
        q = min(tot_q, key=lambda rw: (abs(float(rw["line"]) - ref_l), abs(ask(rw["long"]) - 0.5)))
        c_l = float(q["line"])
        ao, au = ask(q["long"]), ask(q["short"])
        szo = finite((q.get("long") or {}).get("ask_size")) or 0.0
        szu = finite((q.get("short") or {}).get("ask_size")) or 0.0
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
            compute_pm_drift_from_quotes(ask(same_l[0]["long"]), ask(same_l[0]["short"]), ao, au, 18.27)[0]
            if len(same_l) >= 2
            else 0.0
        )

        # v10 decision
        v91_val = fallback_v91 if fallback_v91 is not None else float(c["v91_exact"])
        po_a10 = 1.0 - NORM.cdf((c_l - anch) / 17.615)
        po_v10 = (
            (v91_val >= c_l) if (abs(po_a10 - 0.5) < 1e-9 and abs(c_l - ref_l) < 1e-6) else (po_a10 > 0.5)
        )

        # v14_logit + v14_full
        if fv_full is not None:
            xd = np.array(
                [
                    [fv_full[fnames.index(k)] for k in ORTHO_KEYS]
                    + [p90_v - c_l, p180_v - c_l, pv10_v - c_l, hl_blend - c_l, v91_val - c_l]
                ],
                float,
            )
            po_cls = float(logit_cls.predict_proba(sc_cls.transform(xd))[0, 1])
        else:
            po_cls = 1.0 - NORM.cdf((c_l - v14_pt) / 18.27)
        po_logit = po_cls >= 0.5

        po_a14 = 1.0 - NORM.cdf((c_l - anch) / 18.27)
        if (is_live and abs(pm_drift) >= 0.020) or (not is_live and abs(pm_drift) >= 1e-6):
            po_full = pm_drift > 0.0
            p_full = max(0.01, min(0.99, 0.5 + pm_drift))
            driver = f"PM_drift ({100 * pm_drift:+.1f}%)"
        else:
            p_full = 0.80 * po_a14 + 0.20 * po_cls
            po_full = p_full > 0.5
            driver = f"80/20 Anchor+v14Logit ({100 * p_full:.1f}%)"

        return {
            "line": c_l,
            "anch": anch,
            "ao": ao,
            "au": au,
            "szo": szo,
            "szu": szu,
            "v91": v91_val,
            "v14_pt": v14_pt,
            "inj_reason": inj_reason or "OK",
            "pm_drift": pm_drift,
            "po_cls": po_cls,
            "driver": driver,
            "v10_po": po_v10,
            "logit_po": po_logit,
            "full_po": po_full,
        }

    print("\n================ YESTERDAY 12/5 (Settled n=2) ================")
    for eid in ("401909452", "401909453"):
        lg = dec_lgames[eid]
        el = espn_05[eid]
        res = _score_event(
            eid,
            lg["tip"],
            lg["slug"],
            float(el["anchor_total"]),
            float(el["total_line"]),
            el["source"] == "espn_pretip_consensus",
            lg_obj=lg,
        )
        act = int(lg["away_score"] + lg["home_score"])

        def _fmt(po: bool, *, r: dict[str, Any] = res, game: dict[str, Any] = lg) -> str:
            a = r["ao"] if po else r["au"]
            g = grade(game, "total", {"team": "over" if po else "under", "line": r["line"]})
            return f"{'OVER' if po else 'UNDER'} ({g.upper()} @{100 * a:.0f}c, net={pnl(g, min(0.999, a + 0.06 * a * (1 - a))):+.2f}U)"

        print(
            f"  {lg['away']} @ {lg['home']} | Final={int(lg['away_score'])}-{int(lg['home_score'])} ({act}) | Line={res['line']} | Anch={res['anch']:.1f} | v91={res['v91']:.1f} | v14_pt={res['v14_pt']:.1f} | Drift={100 * res['pm_drift']:+.1f}% | P_logitO={100 * res['po_cls']:.1f}%"
        )
        print(
            f"     v10={_fmt(res['v10_po'])} | v14_logit={_fmt(res['logit_po'])} | v14_full={_fmt(res['full_po'])} [{res['driver']}]"
        )

    print("\n================ TODAY 12/6 Morning Slate (Upcoming n=7) ================")
    for tg in today_1206:
        anch = tg["ledger_anch"] if tg["ledger_anch"] is not None else tg["ledger_line"]
        ref_l = tg["ledger_line"]
        # Use PM quotes up to now; morning ledger already has ESPN/anchor_mean!
        res = _score_event(
            tg["event_id"],
            tg["tip"],
            tg["slug"],
            float(anch),
            float(ref_l),
            True,
            fallback_v91=tg["ledger_v91"],
        )
        print(
            f"  {tg['away']:30s} @ {tg['home']:22s} | Line={res['line']:5.1f} Anch={res['anch']:5.1f} | "
            f"v91={res['v91']:5.1f} v14_pt={res['v14_pt']:5.1f} | Inj={res['inj_reason']:12s} | Drift={100 * res['pm_drift']:+5.1f}% | "
            f"P_logitO={100 * res['po_cls']:4.1f}% | v10={'O' if res['v10_po'] else 'U'} (@{100 * (res['ao'] if res['v10_po'] else res['au']):.0f}c) | "
            f"v14_logit={'O' if res['logit_po'] else 'U'} | v14_full={'O' if res['full_po'] else 'U'} (@{100 * (res['ao'] if res['full_po'] else res['au']):.0f}c) [{res['driver']}]"
        )


if __name__ == "__main__":
    main()
