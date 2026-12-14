"""Strict same-game comparison across ALL active NCAAB models for a single slate (default: today 2026-12-13 ET).

Matches live pre-tip Polymarket markets & ledger events against completed ESPN scoreboard
finals, runs strictly causal pre-day inference across all models:
- Spread:    ncaab-spread-v8, v10, v11, v12, v13
- Moneyline: ncaab-spread-v8, v10, v11, v12, v13, ncaab-moneyline-v13
- Total:     ncaab-total-v6,  v10, v11, v12, v13

Outputs:
- Exact same-game summary tables (percentages only, zero American odds)
- Pairwise disagreement records on today's slate
- Full game-by-game tables for Spread, Moneyline, and Total + CSV export
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
import time
from datetime import UTC, date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "src", REPO / "scripts" / "ncaab_research"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_current_season_v12 as e12

from model_prediction.cli.forecast_ncaab_total_challengers import (
    _core_of,
    _extraction_engine,
    _serve_packs,
    extract_variants,
)
from model_prediction.config import PROJECT_ROOT
from model_prediction.data_sources.espn import ESPNClient
from model_prediction.domain import parse_utc
from model_prediction.features.base import FeatureStore
from model_prediction.features.ncaab_v13_features import extract_v13_spread_addon
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_moneyline_v13 import V13_MONEYLINE_ARTIFACT_PATH, NCAABMoneylineModelV13
from model_prediction.models.ncaab_spread_v6 import load_verified_artifact
from model_prediction.models.ncaab_spread_v8 import NCAABSpreadModelV8, _et_day_str
from model_prediction.models.ncaab_spread_v10 import V10_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV10
from model_prediction.models.ncaab_spread_v11 import V11_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV11
from model_prediction.models.ncaab_spread_v12 import V12_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV12
from model_prediction.models.ncaab_spread_v13 import V13_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV13
from model_prediction.models.ncaab_total_v6 import ARTIFACT_PATH as V6_TOTAL_ARTIFACT_PATH
from model_prediction.models.ncaab_total_v6 import NCAABTotalModelV6
from model_prediction.models.ncaab_total_v10 import V10_TOTAL_ARTIFACT_PATH, NCAABTotalModelV10
from model_prediction.models.ncaab_total_v11 import V11_TOTAL_ARTIFACT_PATH, NCAABTotalModelV11
from model_prediction.models.ncaab_total_v12 import V12_TOTAL_ARTIFACT_PATH, NCAABTotalModelV12
from model_prediction.models.ncaab_total_v13 import V13_TOTAL_ARTIFACT_PATH, NCAABTotalModelV13
from model_prediction.runtime_paths import RuntimePaths

EASTERN = ZoneInfo("America/New_York")
OUT_DIR = PROJECT_ROOT / "outputs" / "ncaab" / "v13_research"


def _norm(s: str | None) -> str:
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


def _fmt_pnl(w: int, n: int, pnl: float) -> str:
    if n == 0:
        return "0-0 (`+0.00u`)"
    return f"`{w}-{n - w}` ({w / n * 100:.1f}%, `{pnl:+.2f}u`)"


def _et_day_utc_bounds(day_str: str) -> tuple[str, str]:
    d = date.fromisoformat(day_str)
    s_et = datetime.combine(d, dt_time(0, 0), tzinfo=EASTERN).astimezone(UTC)
    e_et = datetime.combine(d + timedelta(days=1), dt_time(0, 0), tzinfo=EASTERN).astimezone(UTC)
    return s_et.strftime("%Y-%m-%dT%H:%M:%SZ"), e_et.strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_espn_finals(day_str: str) -> dict[tuple[str, str], tuple[int, int, bool]]:
    sb = ESPNClient().scoreboard("NCAAB", day_str)
    finals: dict[tuple[str, str], tuple[int, int, bool]] = {}
    for ev in sb.get("events") or []:
        comp = (ev.get("competitions") or [{}])[0]
        st = (comp.get("status") or {}).get("type") or {}
        if not st.get("completed"):
            continue
        away_nm = home_nm = None
        away_sc = home_sc = None
        for c in comp.get("competitors") or []:
            nm = (c.get("team") or {}).get("displayName")
            sc = c.get("score")
            if sc is None:
                continue
            if c.get("homeAway") == "home":
                home_nm, home_sc = nm, int(sc)
            else:
                away_nm, away_sc = nm, int(sc)
        if away_nm and home_nm and away_sc is not None and home_sc is not None:
            finals[(_norm(away_nm), _norm(home_nm))] = (
                away_sc,
                home_sc,
                bool(comp.get("neutralSite", False)),
            )
    return finals


def _match_espn_final(
    away: str, home: str, finals: dict[tuple[str, str], tuple[int, int, bool]]
) -> tuple[int, int, bool] | None:
    ka, kh = _norm(away), _norm(home)
    if (ka, kh) in finals:
        return finals[(ka, kh)]
    for (fa, fh), val in finals.items():
        if (fa in ka or ka in fa) and (fh in kh or kh in fh):
            return val
    return None


def _load_day_snapshots(
    odds_root: Path, day_str: str, needed_slugs: set[tuple[str, str]], event_ids: set[str]
) -> dict[tuple[str, str], dict[str, Any]]:
    best: dict[tuple[str, str], dict[str, Any]] = {}
    d = date.fromisoformat(day_str)
    cand_dirs = [
        odds_root / (d - timedelta(days=1)).isoformat(),
        odds_root / d.isoformat(),
        odds_root / (d + timedelta(days=1)).isoformat(),
    ]
    for day_dir in cand_dirs:
        p = day_dir / "polymarket_snapshots.jsonl"
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for raw in fh:
                if not raw.strip():
                    continue
                rec = json.loads(raw)
                ev = str(rec.get("event_id") or "")
                if ev not in event_ids:
                    continue
                if not bool(rec.get("timestamp_valid", True)):
                    continue
                start_ts = str(rec.get("event_start_utc") or "")
                obs_ts = str(rec.get("observed_at_utc") or "")
                if start_ts and obs_ts > start_ts:
                    continue
                slug = str(rec.get("market_slug") or "")
                mkt = str(rec.get("market_type") or "")
                keys: list[tuple[str, str]] = []
                if (ev, slug) in needed_slugs:
                    keys.append((ev, slug))
                if mkt == "moneyline":
                    keys.append((ev, "__ml__"))
                for k in keys:
                    prev = best.get(k)
                    if prev is None or obs_ts >= str(prev.get("observed_at_utc") or ""):
                        best[k] = rec
    return best


def _load_day_games(day_str: str, db_path: Path, odds_root: Path) -> tuple[list[e12.SeasonGame], list[str]]:
    start_utc, end_utc = _et_day_utc_bounds(day_str)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT event_id, event_start_utc, market_type, selection, line, model_id,
                   model_probability, market_probability, status, created_at_utc, decision_payload_json
            FROM ledger_records
            WHERE ledger_tier='flat' AND upper(sport)='NCAAB'
              AND event_start_utc >= ? AND event_start_utc < ?
            ORDER BY CASE WHEN status='superseded' THEN 0 ELSE 1 END ASC, created_at_utc ASC
            """,
            (start_utc, end_utc),
        ).fetchall()
    finally:
        conn.close()

    by_ev_mkt_mid: dict[tuple[str, str, str], sqlite3.Row] = {}
    ev_meta: dict[str, dict[str, Any]] = {}
    needed_slugs: set[tuple[str, str]] = set()

    for row in rows:
        ev = str(row["event_id"])
        mkt = str(row["market_type"])
        mid = str(row["model_id"])
        by_ev_mkt_mid[(ev, mkt, mid)] = row
        payload = json.loads(row["decision_payload_json"])
        mis = (
            json.loads(payload["model_input_snapshot_json"])
            if payload.get("model_input_snapshot_json")
            else {}
        )
        feats = mis.get("features") or {}
        slug = feats.get("research_quote_join.market_slug") or payload.get("market_slug")
        if slug:
            needed_slugs.add((ev, str(slug)))
        if ev not in ev_meta:
            ev_meta[ev] = {
                "event_id": ev,
                "event_start_utc": str(row["event_start_utc"]),
                "et_day": _et_day_str(parse_utc(str(row["event_start_utc"]))),
                "away_team": str(payload["away_team"]),
                "home_team": str(payload["home_team"]),
                "neutral_site": bool(feats.get("neutral_site", False)),
                "away_score": payload.get("away_score"),
                "home_score": payload.get("home_score"),
            }
        elif "neutral_site" in feats:
            ev_meta[ev]["neutral_site"] = bool(feats["neutral_site"])

    finals = _load_espn_finals(day_str)
    snaps = _load_day_snapshots(odds_root, day_str, needed_slugs, set(ev_meta.keys()))

    games: list[e12.SeasonGame] = []
    unsettled_msgs: list[str] = []
    for ev, meta in sorted(ev_meta.items(), key=lambda kv: (kv[1]["event_start_utc"], kv[0])):
        away, home = meta["away_team"], meta["home_team"]
        as_raw, hs_raw = meta["away_score"], meta["home_score"]
        if as_raw not in (None, "") and hs_raw not in (None, ""):
            a_sc, h_sc = int(as_raw), int(hs_raw)
        else:
            hit = _match_espn_final(away, home, finals)
            if hit is None:
                unsettled_msgs.append(f"{ev}: {away} @ {home} (no completed ESPN final yet)")
                continue
            a_sc, h_sc, espn_neu = hit
            meta["neutral_site"] = bool(meta["neutral_site"] or espn_neu)

        sp_row = (
            by_ev_mkt_mid.get((ev, "spread", "ncaab-spread-v10"))
            or by_ev_mkt_mid.get((ev, "spread", "ncaab-spread-v11"))
            or by_ev_mkt_mid.get((ev, "spread", "ncaab-spread-v12"))
            or by_ev_mkt_mid.get((ev, "spread", "ncaab-spread-v8"))
        )
        sp_line = sp_a_ask = sp_h_ask = None
        if sp_row is not None and sp_row["line"] is not None:
            sel = str(sp_row["selection"])
            lv = float(sp_row["line"])
            sp_line = lv if sel == "away" else -lv
            p_sp = json.loads(sp_row["decision_payload_json"])
            mis_sp = (
                json.loads(p_sp["model_input_snapshot_json"]) if p_sp.get("model_input_snapshot_json") else {}
            )
            sp_slug = (mis_sp.get("features") or {}).get("research_quote_join.market_slug") or p_sp.get(
                "market_slug"
            )
            snap_sp = snaps.get((ev, str(sp_slug or "")))
            if snap_sp is not None:
                sp_a_ask, sp_h_ask = e12._extract_sides(snap_sp, "spread", away, home)
                if snap_sp.get("line") is not None and snap_sp.get("team"):
                    sl = float(snap_sp["line"])
                    if e12._same_team(snap_sp.get("team"), away):
                        sp_line = sl
                    elif e12._same_team(snap_sp.get("team"), home):
                        sp_line = -sl
            if sp_a_ask is None and sp_row["market_probability"] is not None:
                mp = float(sp_row["market_probability"])
                if sel == "away":
                    sp_a_ask = mp
                else:
                    sp_h_ask = mp

        tot_row = (
            by_ev_mkt_mid.get((ev, "total", "ncaab-total-v10"))
            or by_ev_mkt_mid.get((ev, "total", "ncaab-total-v11"))
            or by_ev_mkt_mid.get((ev, "total", "ncaab-total-v12"))
            or by_ev_mkt_mid.get((ev, "total", "ncaab-total-v6"))
        )
        tot_line = tot_o_ask = tot_u_ask = None
        if tot_row is not None and tot_row["line"] is not None:
            tot_line = float(tot_row["line"])
            p_t = json.loads(tot_row["decision_payload_json"])
            mis_t = (
                json.loads(p_t["model_input_snapshot_json"]) if p_t.get("model_input_snapshot_json") else {}
            )
            t_slug = (mis_t.get("features") or {}).get("research_quote_join.market_slug") or p_t.get(
                "market_slug"
            )
            snap_t = snaps.get((ev, str(t_slug or "")))
            if snap_t is not None:
                tot_o_ask, tot_u_ask = e12._extract_sides(snap_t, "total", away, home)
            if tot_o_ask is None and tot_row["market_probability"] is not None:
                mp = float(tot_row["market_probability"])
                if str(tot_row["selection"]) == "over":
                    tot_o_ask = mp
                else:
                    tot_u_ask = mp

        ml_a_ask = ml_h_ask = None
        snap_ml = snaps.get((ev, "__ml__"))
        if snap_ml is not None:
            ml_a_ask, ml_h_ask = e12._extract_sides(snap_ml, "moneyline", away, home)

        games.append(
            e12.SeasonGame(
                event_id=ev,
                et_day=meta["et_day"],
                event_start_utc=meta["event_start_utc"],
                away_team=away,
                home_team=home,
                away_score=a_sc,
                home_score=h_sc,
                neutral_site=meta["neutral_site"],
                spread_away_line=sp_line,
                spread_away_ask=sp_a_ask,
                spread_home_ask=sp_h_ask,
                ml_away_ask=ml_a_ask,
                ml_home_ask=ml_h_ask,
                total_line=tot_line,
                total_over_ask=tot_o_ask,
                total_under_ask=tot_u_ask,
            )
        )
    return games, unsettled_msgs


def _col_tag(mid: str) -> str:
    return "ml-v13" if mid == "ncaab-moneyline-v13" else mid.split("-")[-1]


def _pairwise_disagreements(
    ids: list[str],
    prob_a_by_mid: dict[str, dict[str, float]],
    y_by_id: dict[str, float],
    order: tuple[str, ...],
    lbl_pos: str,
) -> list[str]:
    lines: list[str] = []
    hdr = "| Row \\ Col | " + " | ".join(f"`{_col_tag(m)}`" for m in order) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in order) + " |"
    lines.extend([hdr, sep])
    for m1 in order:
        cells = []
        for m2 in order:
            if m1 == m2:
                cells.append("—")
                continue
            w1 = n_dis = 0
            for eid in ids:
                p1 = prob_a_by_mid[m1][eid] >= 0.5
                p2 = prob_a_by_mid[m2][eid] >= 0.5
                if p1 != p2:
                    n_dis += 1
                    if (p1 and y_by_id[eid] == 1.0) or (not p1 and y_by_id[eid] == 0.0):
                        w1 += 1
            cells.append("`0-0`" if n_dis == 0 else f"`{w1}-{n_dis - w1}` ({w1 / n_dis * 100:.1f}%)")
        lines.append(f"| `{m1}` ({lbl_pos}) | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Same-game comparison of all NCAAB models on a single ET slate."
    )
    parser.add_argument("--date", default="2026-12-13", help="ET date YYYY-MM-DD (default: 2026-12-13)")
    args = parser.parse_args()
    day_str = str(args.date)
    day_tag = day_str.replace("-", "_")

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rt = RuntimePaths.resolve().runtime_root

    games, unsettled_msgs = _load_day_games(day_str, rt / "ledgers" / "ledgers.db", rt / "odds" / "ncaab")
    store = FeatureStore(PROJECT_ROOT / "data")
    next_day = (date.fromisoformat(day_str) + timedelta(days=1)).isoformat()
    full_history = store.games_before("ncaab", next_day)
    # Safeguard: strip any game on or after day_str 05:00Z if FeatureStore has already synced today
    start_bound = parse_utc(_et_day_utc_bounds(day_str)[0])
    full_history = [g for g in full_history if g.start < start_bound]

    upcoming = [
        UpcomingGame(
            event_id=gc.event_id,
            event_start_utc=gc.event_start_utc,
            away_team=gc.away_team,
            home_team=gc.home_team,
            spread_away_line=gc.spread_away_line,
            total_line=gc.total_line,
            league="NCAAB",
            neutral_site=gc.neutral_site,
        )
        for gc in games
    ]

    v13s = NCAABSpreadModelV13(load_verified_artifact(V13_SPREAD_ARTIFACT_PATH))
    v13ml = NCAABMoneylineModelV13(load_verified_artifact(V13_MONEYLINE_ARTIFACT_PATH))
    v12s = NCAABSpreadModelV12(load_verified_artifact(V12_SPREAD_ARTIFACT_PATH))
    v11s = NCAABSpreadModelV11(load_verified_artifact(V11_SPREAD_ARTIFACT_PATH))
    v10s = NCAABSpreadModelV10(load_verified_artifact(V10_SPREAD_ARTIFACT_PATH))
    v8s = NCAABSpreadModelV8()
    for m in (v13ml, v12s, v11s, v10s, v8s):
        inner = getattr(m, "_v8", m)
        if inner is not v13s._v8:
            inner._feeds = v13s._v8._feeds
            inner._finals_cache = v13s._v8._finals_cache

    v7_overrides = e12._compute_day_causal_v7(v13s._v8._v7_serving, full_history, upcoming)
    feats_ext, v7_shared, n_min_shared = extract_v13_spread_addon(
        v13s._v8, full_history, upcoming, v7_overrides=v7_overrides
    )
    feats_v8 = {eid: tup[0] for eid, tup in feats_ext.items()}
    v13s.extract_features = lambda _h, _u, v7_overrides=None: (  # type: ignore[method-assign]
        v13s._v8._last_n_min_by_id.update(n_min_shared) or (feats_ext, v7_shared)
    )
    v13ml.extract_features = lambda _h, _u, v7_overrides=None: (  # type: ignore[method-assign]
        v13ml._v8._last_n_min_by_id.update(n_min_shared) or (feats_ext, v7_shared)
    )
    for m in (v12s, v11s, v10s, v8s):
        inner = getattr(m, "_v8", m)
        inner.extract_features = lambda _h, _u, v7_overrides=None, _inn=inner: (
            _inn._last_n_min_by_id.update(n_min_shared) or (feats_v8, v7_shared)
        )

    sp_order = (
        "ncaab-spread-v8",
        "ncaab-spread-v10",
        "ncaab-spread-v11",
        "ncaab-spread-v12",
        "ncaab-spread-v13",
    )
    ml_order = (*sp_order, "ncaab-moneyline-v13")
    sp_ml_models: dict[str, Any] = {
        "ncaab-spread-v8": v8s,
        "ncaab-spread-v10": v10s,
        "ncaab-spread-v11": v11s,
        "ncaab-spread-v12": v12s,
        "ncaab-spread-v13": v13s,
        "ncaab-moneyline-v13": v13ml,
    }
    sp_ml_preds = {
        mid: {(str(p.event_id), str(p.market_type)): p for p in m.predict_spreads(full_history, upcoming)}
        for mid, m in sp_ml_models.items()
    }

    v13t = NCAABTotalModelV13(load_verified_artifact(V13_TOTAL_ARTIFACT_PATH))
    v12t = NCAABTotalModelV12(load_verified_artifact(V12_TOTAL_ARTIFACT_PATH))
    v11t = NCAABTotalModelV11(load_verified_artifact(V11_TOTAL_ARTIFACT_PATH))
    v10t = NCAABTotalModelV10(load_verified_artifact(V10_TOTAL_ARTIFACT_PATH))
    v6t = NCAABTotalModelV6.from_artifact(load_verified_artifact(V6_TOTAL_ARTIFACT_PATH))

    tot_upcoming = [u for u, gc in zip(upcoming, games) if gc.total_line is not None]
    engine = _extraction_engine()
    engine._feeds = v13s._v8._feeds
    engine._prior_finals_cache = v13s._v8._finals_cache
    packs = extract_variants(engine, full_history, tot_upcoming)
    slate_ids = frozenset(str(u.event_id) for u in tot_upcoming)
    v13t._core._feeds = engine._feeds
    v13t._core._prior_finals_cache = engine._prior_finals_cache

    tot_order = ("ncaab-total-v6", "ncaab-total-v10", "ncaab-total-v11", "ncaab-total-v12", "ncaab-total-v13")
    tot_preds: dict[str, dict[str, Any]] = {}
    for mid, m in zip(tot_order, (v6t, v10t, v11t, v12t, v13t), strict=True):
        if mid in ("ncaab-total-v6", "ncaab-total-v13"):
            preds = m.predict_totals(full_history, tot_upcoming)
        else:
            core = _core_of(m)
            core._feeds = engine._feeds
            variant = packs[bool(core.early_prior_anchor)]
            _serve_packs(core, engine, variant, slate_ids)
            preds = m.predict_totals(full_history, [u for u in tot_upcoming if str(u.event_id) in variant])
        tot_preds[mid] = {str(p.event_id): p for p in preds}

    sp_same_games = [
        gc
        for gc in games
        if gc.spread_away_line is not None
        and abs(float(gc.away_score) + float(gc.spread_away_line) - float(gc.home_score)) > 1e-9
        and all((gc.event_id, "spread") in sp_ml_preds[mid] for mid in sp_order)
        and all(
            sp_ml_preds[mid][(gc.event_id, "spread")].feature_basis.get("margin_engine") != "v6"
            for mid in sp_order
        )
    ]
    sp_excluded = [f"{gc.away_team} @ {gc.home_team}" for gc in games if gc not in sp_same_games]

    ml_same_games = [
        gc
        for gc in games
        if gc.away_score != gc.home_score
        and all((gc.event_id, "moneyline") in sp_ml_preds[mid] for mid in ml_order)
        and all(
            sp_ml_preds[mid][(gc.event_id, "moneyline")].feature_basis.get("margin_engine") != "v6"
            for mid in ml_order
        )
    ]

    tot_same_games = [
        gc
        for gc in games
        if gc.total_line is not None
        and abs(float(gc.away_score + gc.home_score) - float(gc.total_line)) > 1e-9
        and all(gc.event_id in tot_preds[mid] for mid in tot_order)
        and all(tot_preds[mid][gc.event_id].model_version == mid for mid in tot_order)
    ]

    sp_sum, _ = e12._score_spread_ml(sp_same_games, sp_ml_preds, sp_order)
    _, ml_sum_sub = e12._score_spread_ml(ml_same_games, sp_ml_preds, sp_order)
    ml_sum = dict(ml_sum_sub)

    m_sq, m_ll, m_br, m_hit, m_e5, m_e12 = [], [], [], [], [], []
    for gc in ml_same_games:
        p = sp_ml_preds["ncaab-moneyline-v13"][(gc.event_id, "moneyline")]
        hm = float(gc.home_score - gc.away_score)
        ya = 1.0 if gc.away_score > gc.home_score else 0.0
        pa, ph = float(p.probabilities["away"]), float(p.probabilities["home"])
        m_sq.append((float(p.feature_basis["expected_margin"]) - hm) ** 2)
        m_ll.append(e12._logloss(pa, ya))
        m_br.append(e12._brier(pa, ya))
        m_hit.append(int((pa >= ph and ya == 1.0) or (pa < ph and ya == 0.0)))
        if gc.ml_away_ask is not None and gc.ml_home_ask is not None:
            ea, eh = pa - gc.ml_away_ask, ph - gc.ml_home_ask
            side = "away" if ea >= eh else "home"
            edge = ea if side == "away" else eh
            ask_q = gc.ml_away_ask if side == "away" else gc.ml_home_ask
            won = (side == "away" and ya == 1.0) or (side == "home" and ya == 0.0)
            if edge >= 0.05:
                m_e5.append(e12._binary_pnl(won, ask_q))
            if edge >= 0.12:
                m_e12.append(e12._binary_pnl(won, ask_q))
    ml_sum["ncaab-moneyline-v13"] = {
        "n": len(m_hit),
        "hits": sum(m_hit),
        "hit": sum(m_hit) / len(m_hit) if m_hit else 0.0,
        "rmse": math.sqrt(sum(m_sq) / len(m_sq)) if m_sq else 0.0,
        "ll": sum(m_ll) / len(m_ll) if m_ll else 0.0,
        "brier": sum(m_br) / len(m_br) if m_br else 0.0,
        "e5_n": len(m_e5),
        "e5_w": sum(1 for x in m_e5 if x > 0),
        "e5_pnl": sum(m_e5),
        "coh_n": len(m_e12),
        "coh_w": sum(1 for x in m_e12 if x > 0),
        "coh_pnl": sum(m_e12),
    }

    tot_sum = e12._score_totals(tot_same_games, tot_preds, tot_order)

    # Save game-by-game CSV
    csv_path = OUT_DIR / f"today_{day_tag}_comparison.csv"
    md_path = OUT_DIR / f"TODAY_{day_tag}_COMPARISON.md"

    csv_rows: list[dict[str, Any]] = []
    for gc in games:
        row: dict[str, Any] = {
            "et_day": gc.et_day,
            "event_id": gc.event_id,
            "away_team": gc.away_team,
            "home_team": gc.home_team,
            "away_score": gc.away_score,
            "home_score": gc.home_score,
            "actual_margin_home": gc.home_score - gc.away_score,
            "actual_total": gc.away_score + gc.home_score,
            "spread_away_line": gc.spread_away_line,
            "spread_away_ask_pct": round(gc.spread_away_ask * 100, 1) if gc.spread_away_ask else None,
            "spread_home_ask_pct": round(gc.spread_home_ask * 100, 1) if gc.spread_home_ask else None,
            "ml_away_ask_pct": round(gc.ml_away_ask * 100, 1) if gc.ml_away_ask else None,
            "ml_home_ask_pct": round(gc.ml_home_ask * 100, 1) if gc.ml_home_ask else None,
            "total_line": gc.total_line,
            "total_over_ask_pct": round(gc.total_over_ask * 100, 1) if gc.total_over_ask else None,
            "total_under_ask_pct": round(gc.total_under_ask * 100, 1) if gc.total_under_ask else None,
            "sp_d1_included": gc in sp_same_games,
            "ml_d1_included": gc in ml_same_games,
            "tot_d1_included": gc in tot_same_games,
        }
        for mid in sp_order:
            tag = mid.split("-")[-1]
            ps = sp_ml_preds[mid].get((gc.event_id, "spread"))
            row[f"sp_{tag}_margin"] = round(float(ps.feature_basis["expected_margin"]), 2) if ps else None
            row[f"sp_{tag}_away_pct"] = round(float(ps.probabilities["away"]) * 100, 2) if ps else None
        for mid in ml_order:
            tag = "ml_" + mid.replace("ncaab-", "").replace("spread-", "")
            pm = sp_ml_preds[mid].get((gc.event_id, "moneyline"))
            row[f"{tag}_away_pct"] = round(float(pm.probabilities["away"]) * 100, 2) if pm else None
        for mid in tot_order:
            tag = mid.split("-")[-1]
            pt = tot_preds[mid].get(gc.event_id)
            row[f"tot_{tag}_mean"] = round(float(pt.feature_basis["expected_total"]), 2) if pt else None
            row[f"tot_{tag}_over_pct"] = round(float(pt.probabilities["over"]) * 100, 2) if pt else None
        csv_rows.append(row)

    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    sp_ids = [g.event_id for g in sp_same_games]
    sp_ya = {
        g.event_id: (
            1.0 if float(g.away_score) + float(g.spread_away_line or 0.0) > float(g.home_score) else 0.0
        )
        for g in sp_same_games
    }
    sp_pa = {
        mid: {eid: float(sp_ml_preds[mid][(eid, "spread")].probabilities["away"]) for eid in sp_ids}
        for mid in sp_order
    }

    ml_ids = [g.event_id for g in ml_same_games]
    ml_ya = {g.event_id: (1.0 if g.away_score > g.home_score else 0.0) for g in ml_same_games}
    ml_pa = {
        mid: {eid: float(sp_ml_preds[mid][(eid, "moneyline")].probabilities["away"]) for eid in ml_ids}
        for mid in ml_order
    }

    tot_ids = [g.event_id for g in tot_same_games]
    tot_yo = {
        g.event_id: (1.0 if float(g.away_score + g.home_score) > float(g.total_line or 0.0) else 0.0)
        for g in tot_same_games
    }
    tot_po = {
        mid: {eid: float(tot_preds[mid][eid].probabilities["over"]) for eid in tot_ids} for mid in tot_order
    }

    lines = [
        f"# NCAAB Today's Slate Comparison Across All Models (`{day_str}` ET)",
        "",
        f"- **Matched Completed Games on `{day_str}` ET:** `{len(games)}` games (unresolved: `{len(unsettled_msgs)}`).",
        f"- **Exact Shared Non-Push D1 Intersections (Zero Fallback):** Spread = **`{len(sp_same_games)}`**, Moneyline = **`{len(ml_same_games)}`**, Total = **`{len(tot_same_games)}`**.",
    ]
    if sp_excluded:
        lines.append(
            f"- **Excluded from Strict D1 Spread/Total Intersection (non-D1 fallback):** {', '.join(sp_excluded)}"
        )
    lines.extend(
        [
            "- **Percentages / probabilities exclusively (zero American odds).** Real Polymarket ask P&L uses 1u risk per trade.",
            "",
        ]
    )

    lines.extend(
        [
            f"## 1. Spread Summary (`N = {len(sp_same_games)}` Common D1 Games)",
            "",
            "| Model | Margin RMSE | MAE | Cover LogLoss | Cover Brier | All Hit% | `>=3.5%` Ask Trades | Paper `[3.5%, 12%)` Ask | `>=3.5%` @ `52.4%` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in sp_order:
        s = sp_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['mae']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | "
            f"{s['hit'] * 100:.2f}% (`{s['hits']}/{s['n_nonpush']}`) | {_fmt_pnl(s['e35_w'], s['e35_n'], s['e35_pnl'])} | "
            f"{_fmt_pnl(s['coh_w'], s['coh_n'], s['coh_pnl'])} | {_fmt_pnl(s['p524_w'], s['p524_n'], s['p524_pnl'])} |"
        )
    lines.extend(["", "### Spread Pairwise Disagreements", ""])
    lines.extend(_pairwise_disagreements(sp_ids, sp_pa, sp_ya, sp_order, "SP"))

    lines.extend(
        [
            "",
            f"## 2. Moneyline Summary (`N = {len(ml_same_games)}` Common D1 Games)",
            "",
            "| Model | Raw RMSE | ML LogLoss | ML Brier | Winner Hit% | `>=5%` Ask Trades | Cohort `>=12%` Ask |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in ml_order:
        s = ml_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | "
            f"{s['hit'] * 100:.2f}% (`{s['hits']}/{s['n']}`) | {_fmt_pnl(s['e5_w'], s['e5_n'], s['e5_pnl'])} | "
            f"{_fmt_pnl(s['coh_w'], s['coh_n'], s['coh_pnl'])} |"
        )
    lines.extend(["", "### Moneyline Pairwise Disagreements", ""])
    lines.extend(_pairwise_disagreements(ml_ids, ml_pa, ml_ya, ml_order, "ML"))

    lines.extend(
        [
            "",
            f"## 3. Total Summary (`N = {len(tot_same_games)}` Common D1 Games)",
            "",
            "| Model | Total RMSE | MAE | O/U LogLoss | O/U Brier | All Hit% | `>0%` Ask Trades | `>=2.0%` Ask Trades | Paper `[0%, 12%)` Ask |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in tot_order:
        s = tot_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['mae']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | "
            f"{s['hit'] * 100:.2f}% (`{s['hits']}/{s['n_nonpush']}`) | {_fmt_pnl(s['e0_w'], s['e0_n'], s['e0_pnl'])} | "
            f"{_fmt_pnl(s['e2_w'], s['e2_n'], s['e2_pnl'])} | {_fmt_pnl(s['c12_w'], s['c12_n'], s['c12_pnl'])} |"
        )
    lines.extend(["", "### Total Pairwise Disagreements", ""])
    lines.extend(_pairwise_disagreements(tot_ids, tot_po, tot_yo, tot_order, "TOT"))

    # Game-by-game tables
    lines.extend(
        [
            "",
            f"## 4. Game-by-Game Spread (`N = {len(sp_same_games)}` Common D1 Games)",
            "",
            "| Matchup (Away @ Home) | Final (A-H) | Away Line | Winner | `v8` | `v10` | `v11` | `v12` | `v13` |",
            "| :--- | :---: | :---: | :---: | --- | --- | --- | --- | --- |",
        ]
    )
    for gc in sp_same_games:
        cov_a = float(gc.away_score) + float(gc.spread_away_line or 0.0) > float(gc.home_score)
        win_lbl = "AWAY" if cov_a else "HOME"
        cells = []
        for mid in sp_order:
            p = sp_ml_preds[mid][(gc.event_id, "spread")]
            pa, ph = float(p.probabilities["away"]), float(p.probabilities["home"])
            em = float(p.feature_basis["expected_margin"])
            pick = "A" if pa >= ph else "H"
            pct = (pa if pick == "A" else ph) * 100.0
            ok = (pick == "A" and cov_a) or (pick == "H" and not cov_a)
            mark = "W" if ok else "L"
            edge_tag = ""
            if gc.spread_away_ask is not None and gc.spread_home_ask is not None:
                ea, eh = pa - gc.spread_away_ask, ph - gc.spread_home_ask
                bsd = "A" if ea >= eh else "H"
                bedg = (ea if bsd == "A" else eh) * 100.0
                if bedg >= 3.5:
                    bwon = (bsd == "A" and cov_a) or (bsd == "H" and not cov_a)
                    edge_tag = f" [*{bsd} +{bedg:.1f}% {'W' if bwon else 'L'}*]"
            cells.append(f"{pick} {pct:.1f}% (m={em:+.1f}) {mark}{edge_tag}")
        lines.append(
            f"| {gc.away_team} @ {gc.home_team} | `{gc.away_score}-{gc.home_score}` | `{gc.spread_away_line:+.1f}` | **{win_lbl}** | "
            + " | ".join(cells)
            + " |"
        )

    lines.extend(
        [
            "",
            f"## 5. Game-by-Game Moneyline (`N = {len(ml_same_games)}` Common D1 Games)",
            "",
            "| Matchup (Away @ Home) | Final (A-H) | Winner | Ask (A / H) | `sp-v8` | `sp-v10` | `sp-v11` | `sp-v12` | `sp-v13` | `ml-v13` |",
            "| :--- | :---: | :---: | :---: | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for gc in ml_same_games:
        awon = gc.away_score > gc.home_score
        win_lbl = "AWAY" if awon else "HOME"
        ask_s = (
            f"{gc.ml_away_ask * 100:.0f}% / {gc.ml_home_ask * 100:.0f}%"
            if gc.ml_away_ask is not None and gc.ml_home_ask is not None
            else "—"
        )
        cells = []
        for mid in ml_order:
            p = sp_ml_preds[mid][(gc.event_id, "moneyline")]
            pa, ph = float(p.probabilities["away"]), float(p.probabilities["home"])
            pick = "A" if pa >= ph else "H"
            pct = (pa if pick == "A" else ph) * 100.0
            ok = (pick == "A" and awon) or (pick == "H" and not awon)
            edge_tag = ""
            if gc.ml_away_ask is not None and gc.ml_home_ask is not None:
                ea, eh = pa - gc.ml_away_ask, ph - gc.ml_home_ask
                bsd = "A" if ea >= eh else "H"
                bedg = (ea if bsd == "A" else eh) * 100.0
                if bedg >= 5.0:
                    bwon = (bsd == "A" and awon) or (bsd == "H" and not awon)
                    edge_tag = f" [*{bsd} +{bedg:.1f}% {'W' if bwon else 'L'}*]"
            cells.append(f"{pick} {pct:.1f}% {'W' if ok else 'L'}{edge_tag}")
        lines.append(
            f"| {gc.away_team} @ {gc.home_team} | `{gc.away_score}-{gc.home_score}` | **{win_lbl}** | {ask_s} | "
            + " | ".join(cells)
            + " |"
        )

    lines.extend(
        [
            "",
            f"## 6. Game-by-Game Total (`N = {len(tot_same_games)}` Common D1 Games)",
            "",
            "| Matchup (Away @ Home) | Total (Line) | Result | `v6` | `v10` | `v11` | `v12` | `v13` |",
            "| :--- | :---: | :---: | --- | --- | --- | --- | --- |",
        ]
    )
    for gc in tot_same_games:
        act = gc.away_score + gc.home_score
        over_won = float(act) > float(gc.total_line or 0.0)
        res_lbl = "OVER" if over_won else "UNDER"
        cells = []
        for mid in tot_order:
            p = tot_preds[mid][gc.event_id]
            po, pu = float(p.probabilities["over"]), float(p.probabilities["under"])
            etot = float(p.feature_basis["expected_total"])
            pick = "O" if po >= pu else "U"
            pct = (po if pick == "O" else pu) * 100.0
            ok = (pick == "O" and over_won) or (pick == "U" and not over_won)
            edge_tag = ""
            if gc.total_over_ask is not None and gc.total_under_ask is not None:
                eo, eu = po - gc.total_over_ask, pu - gc.total_under_ask
                bsd = "O" if eo >= eu else "U"
                bedg = (eo if bsd == "O" else eu) * 100.0
                if bedg >= 2.0:
                    bwon = (bsd == "O" and over_won) or (bsd == "U" and not over_won)
                    edge_tag = f" [*{bsd} +{bedg:.1f}% {'W' if bwon else 'L'}*]"
            cells.append(f"{pick} {pct:.1f}% ({etot:.1f}) {'W' if ok else 'L'}{edge_tag}")
        lines.append(
            f"| {gc.away_team} @ {gc.home_team} | `{act}` (`{gc.total_line:.1f}`) | **{res_lbl}** | "
            + " | ".join(cells)
            + " |"
        )

    report = "\n".join(lines) + "\n"
    md_path.write_text(report, encoding="utf-8")
    print(f"[+{time.monotonic() - t0:.1f}s] Saved {md_path} & {csv_path}", flush=True)


if __name__ == "__main__":
    main()
