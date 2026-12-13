"""Strict out-of-sample test of NCAAB v12 vs v11, v10, and v8/v6 ONLY ON CURRENT 2026-27 SEASON GAMES.

Covers every settled Polymarket-quoted NCAAB game in the 2026-27 season (2026-11-02 .. 2026-12-12 ET)
using strictly causal pre-day features (per-day V7 margins + strictly prior-day SeasonV8/V7 states) and
real two-sided Polymarket executable ask quotes from `E:/model-prediction-runtime/odds/ncaab/<date>/polymarket_snapshots.jsonl`.

Percentages / probabilities are used exclusively (zero American odds).
"""

from __future__ import annotations

import csv
import json
import math
import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from model_prediction.cli.forecast_ncaab_total_challengers import (
    _core_of,
    _extraction_engine,
    _serve_packs,
    extract_variants,
)
from model_prediction.config import PROJECT_ROOT
from model_prediction.domain import parse_utc
from model_prediction.features.base import FeatureStore
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import load_verified_artifact
from model_prediction.models.ncaab_spread_v8 import NCAABSpreadModelV8, _et_day_str
from model_prediction.models.ncaab_spread_v10 import V10_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV10
from model_prediction.models.ncaab_spread_v11 import V11_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV11
from model_prediction.models.ncaab_spread_v12 import V12_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV12
from model_prediction.models.ncaab_total_v6 import ARTIFACT_PATH as V6_TOTAL_ARTIFACT_PATH
from model_prediction.models.ncaab_total_v6 import NCAABTotalModelV6
from model_prediction.models.ncaab_total_v10 import V10_TOTAL_ARTIFACT_PATH, NCAABTotalModelV10
from model_prediction.models.ncaab_total_v11 import V11_TOTAL_ARTIFACT_PATH, NCAABTotalModelV11
from model_prediction.models.ncaab_total_v12 import V12_TOTAL_ARTIFACT_PATH, NCAABTotalModelV12
from model_prediction.runtime_paths import RuntimePaths

OUT_DIR = PROJECT_ROOT / "outputs" / "ncaab" / "v12_research"
MD_PATH = OUT_DIR / "CURRENT_SEASON_2026_27_TEST.md"
CSV_PATH = OUT_DIR / "current_season_2026_27_games.csv"

SEASON_START_UTC = "2026-11-01T10:00:00Z"
SEASON_END_UTC = "2026-12-13T10:00:00Z"


@dataclass
class SeasonGame:
    event_id: str
    et_day: str
    event_start_utc: str
    away_team: str
    home_team: str
    away_score: int
    home_score: int
    neutral_site: bool
    spread_away_line: float | None = None
    spread_away_ask: float | None = None
    spread_home_ask: float | None = None
    ml_away_ask: float | None = None
    ml_home_ask: float | None = None
    total_line: float | None = None
    total_over_ask: float | None = None
    total_under_ask: float | None = None
    v8_ledger_sp_prob: tuple[str, float] | None = None


def _clip_prob(p: float) -> float:
    return min(max(float(p), 1e-6), 1.0 - 1e-6)


def _logloss(p: float, y: float) -> float:
    pc = _clip_prob(p)
    return -(y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc))


def _brier(p: float, y: float) -> float:
    return (float(p) - float(y)) ** 2


def _binary_pnl(won: bool, ask: float) -> float:
    q = min(max(float(ask), 0.01), 0.99)
    return (1.0 - q) / q if won else -1.0


def _same_team(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    na = "".join(ch for ch in a.lower() if ch.isalnum())
    nb = "".join(ch for ch in b.lower() if ch.isalnum())
    return bool(na and nb and (na in nb or nb in na))


def _extract_sides(
    rec: dict[str, Any], market_type: str, away: str, home: str
) -> tuple[float | None, float | None]:
    la = (rec.get("long") or {}).get("ask")
    sa = (rec.get("short") or {}).get("ask")
    lf = float(la) if la is not None else None
    sf = float(sa) if sa is not None else None
    if market_type == "total":
        return lf, sf
    t = str(rec.get("team") or "")
    if t and _same_team(t, home) and not _same_team(t, away):
        return sf, lf
    return lf, sf


def _load_all_snapshots(
    odds_root: Path, needed_keys: set[tuple[str, str]]
) -> dict[tuple[str, str], dict[str, Any]]:
    """Scan all 2026-27 polymarket snapshot files keeping latest valid pre-tip/exact record per (ev, slug)."""
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for day_dir in sorted(odds_root.iterdir()):
        if not day_dir.is_dir() or day_dir.name < "2026-11-01":
            continue
        p = day_dir / "polymarket_snapshots.jsonl"
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for raw in fh:
                if not raw.strip():
                    continue
                rec = json.loads(raw)
                ev = str(rec.get("event_id") or "")
                slug = str(rec.get("market_slug") or "")
                mkt = str(rec.get("market_type") or "")
                if (ev, slug) in needed_keys:
                    k = (ev, slug)
                elif mkt == "moneyline" and (ev, "__ml__") in needed_keys:
                    k = (ev, "__ml__")
                else:
                    continue
                if not bool(rec.get("timestamp_valid", True)):
                    continue
                start_ts = str(rec.get("event_start_utc") or "")
                obs_ts = str(rec.get("observed_at_utc") or "")
                if start_ts and obs_ts > start_ts:
                    continue
                prev = best.get(k)
                if prev is None or obs_ts >= str(prev.get("observed_at_utc") or ""):
                    best[k] = rec
    return best


def _load_current_season_games(db_path: Path, odds_root: Path) -> list[SeasonGame]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT event_id, event_start_utc, market_type, selection, line, model_id,
                   model_probability, market_probability, created_at_utc, decision_payload_json
            FROM ledger_records
            WHERE ledger_tier='flat' AND upper(sport)='NCAAB'
              AND status='settled'
              AND event_start_utc >= ? AND event_start_utc < ?
            ORDER BY created_at_utc ASC
            """,
            (SEASON_START_UTC, SEASON_END_UTC),
        ).fetchall()
    finally:
        conn.close()

    by_ev_mkt_mid: dict[tuple[str, str, str], sqlite3.Row] = {}
    ev_meta: dict[str, dict[str, Any]] = {}
    needed_keys: set[tuple[str, str]] = set()

    for row in rows:
        ev = str(row["event_id"])
        mkt = str(row["market_type"])
        mid = str(row["model_id"])
        by_ev_mkt_mid[(ev, mkt, mid)] = row
        payload = json.loads(row["decision_payload_json"])
        if payload.get("away_score") in (None, "") or payload.get("home_score") in (None, ""):
            continue
        mis = (
            json.loads(payload["model_input_snapshot_json"])
            if payload.get("model_input_snapshot_json")
            else {}
        )
        feats = mis.get("features") or {}
        slug = feats.get("research_quote_join.market_slug") or payload.get("market_slug")
        if slug:
            needed_keys.add((ev, str(slug)))
        needed_keys.add((ev, "__ml__"))

        start_utc = str(row["event_start_utc"])
        if ev not in ev_meta:
            ev_meta[ev] = {
                "event_id": ev,
                "event_start_utc": start_utc,
                "et_day": _et_day_str(parse_utc(start_utc)),
                "away_team": str(payload["away_team"]),
                "home_team": str(payload["home_team"]),
                "away_score": int(payload["away_score"]),
                "home_score": int(payload["home_score"]),
                "neutral_site": bool(feats.get("neutral_site", False)),
            }
        elif "neutral_site" in feats:
            ev_meta[ev]["neutral_site"] = bool(feats["neutral_site"])

    snaps = _load_all_snapshots(odds_root, needed_keys)

    games: list[SeasonGame] = []
    for ev, meta in sorted(ev_meta.items(), key=lambda kv: (kv[1]["event_start_utc"], kv[0])):
        away, home = meta["away_team"], meta["home_team"]

        # Spread
        sp_row = (
            by_ev_mkt_mid.get((ev, "spread", "ncaab-spread-v8"))
            or by_ev_mkt_mid.get((ev, "spread", "ncaab-spread-v7"))
            or by_ev_mkt_mid.get((ev, "spread", "ncaab-spread-v10"))
            or by_ev_mkt_mid.get((ev, "spread", "ncaab-spread-v11"))
        )
        sp_line = sp_a_ask = sp_h_ask = v8_prob = None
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
                sp_a_ask, sp_h_ask = _extract_sides(snap_sp, "spread", away, home)
                if snap_sp.get("line") is not None and snap_sp.get("team"):
                    sl = float(snap_sp["line"])
                    if _same_team(snap_sp.get("team"), away):
                        sp_line = sl
                    elif _same_team(snap_sp.get("team"), home):
                        sp_line = -sl
            if sp_a_ask is None and sp_row["market_probability"] is not None:
                mp = float(sp_row["market_probability"])
                if sel == "away":
                    sp_a_ask = mp
                else:
                    sp_h_ask = mp
            if sp_row["model_id"] == "ncaab-spread-v8":
                v8_prob = (sel, float(sp_row["model_probability"]))

        # Total
        tot_row = (
            by_ev_mkt_mid.get((ev, "total", "ncaab-total-v9"))
            or by_ev_mkt_mid.get((ev, "total", "ncaab-total-v8"))
            or by_ev_mkt_mid.get((ev, "total", "ncaab-total-v7"))
            or by_ev_mkt_mid.get((ev, "total", "ncaab-total-v6"))
            or by_ev_mkt_mid.get((ev, "total", "ncaab-total-v10"))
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
                tot_o_ask, tot_u_ask = _extract_sides(snap_t, "total", away, home)

        # Moneyline
        snap_ml = snaps.get((ev, "__ml__"))
        ml_a_ask = ml_h_ask = None
        if snap_ml is not None:
            ml_a_ask, ml_h_ask = _extract_sides(snap_ml, "moneyline", away, home)

        games.append(
            SeasonGame(
                event_id=ev,
                et_day=meta["et_day"],
                event_start_utc=meta["event_start_utc"],
                away_team=away,
                home_team=home,
                away_score=meta["away_score"],
                home_score=meta["home_score"],
                neutral_site=meta["neutral_site"],
                spread_away_line=sp_line,
                spread_away_ask=sp_a_ask,
                spread_home_ask=sp_h_ask,
                ml_away_ask=ml_a_ask,
                ml_home_ask=ml_h_ask,
                total_line=tot_line,
                total_over_ask=tot_o_ask,
                total_under_ask=tot_u_ask,
                v8_ledger_sp_prob=v8_prob,
            )
        )
    return games


def _compute_day_causal_v7(
    v7_serving: Any, full_history: list[Any], upcoming: list[UpcomingGame]
) -> dict[str, Any]:
    """Compute strictly pre-day V7 margins day-by-day so no future-day games enter V7."""
    by_day: dict[str, list[UpcomingGame]] = defaultdict(list)
    for u in upcoming:
        by_day[_et_day_str(parse_utc(u.event_start_utc))].append(u)
    out: dict[str, Any] = {}
    for day in sorted(by_day):
        games_day = by_day[day]
        min_start = min(parse_utc(g.event_start_utc) for g in games_day)
        hist_day = [g for g in full_history if g.start < min_start]
        try:
            out.update(v7_serving.margins(hist_day, games_day))
        except ValueError:
            pass
    return out


def _score_spread_ml(
    games: list[SeasonGame],
    preds_by_model: dict[str, dict[tuple[str, str], Any]],
    models: tuple[str, ...],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    sp_out: dict[str, dict[str, Any]] = {}
    ml_out: dict[str, dict[str, Any]] = {}

    for mid in models:
        sp_sq: list[float] = []
        sp_ae: list[float] = []
        sp_ll: list[float] = []
        sp_br: list[float] = []
        sp_hits: list[int] = []
        sp_e35_ask: list[float] = []
        sp_coh_ask: list[float] = []
        sp_e35_524: list[float] = []
        sp_day_brier: dict[str, list[float]] = defaultdict(list)
        sp_day_err: dict[str, list[float]] = defaultdict(list)

        ml_sq: list[float] = []
        ml_ll: list[float] = []
        ml_br: list[float] = []
        ml_hits: list[int] = []
        ml_e5_ask: list[float] = []
        ml_coh_ask: list[float] = []

        for gc in games:
            actual_hm = float(gc.home_score - gc.away_score)

            if gc.spread_away_line is not None:
                p_sp = preds_by_model[mid].get((gc.event_id, "spread"))
                if p_sp is not None:
                    exp_hm = float(p_sp.feature_basis["expected_margin"])
                    sp_sq.append((exp_hm - actual_hm) ** 2)
                    sp_ae.append(abs(exp_hm - actual_hm))
                    sp_day_err[gc.et_day].append((exp_hm - actual_hm) ** 2)
                    cov = float(gc.away_score) + float(gc.spread_away_line) - float(gc.home_score)
                    if abs(cov) > 1e-9:
                        ya = 1.0 if cov > 0 else 0.0
                        pa = float(p_sp.probabilities["away"])
                        ph = float(p_sp.probabilities["home"])
                        sp_ll.append(_logloss(pa, ya))
                        br = _brier(pa, ya)
                        sp_br.append(br)
                        sp_day_brier[gc.et_day].append(br)
                        pick_a = pa >= ph
                        won_lean = (pick_a and ya == 1.0) or (not pick_a and ya == 0.0)
                        sp_hits.append(int(won_lean))
                        p_side = max(pa, ph)
                        if p_side - 0.524 >= 0.035:
                            sp_e35_524.append(_binary_pnl(won_lean, 0.524))
                        if gc.spread_away_ask is not None and gc.spread_home_ask is not None:
                            ea = pa - gc.spread_away_ask
                            eh = ph - gc.spread_home_ask
                            side = "away" if ea >= eh else "home"
                            edge = ea if side == "away" else eh
                            ask_q = gc.spread_away_ask if side == "away" else gc.spread_home_ask
                            won = (side == "away" and ya == 1.0) or (side == "home" and ya == 0.0)
                            if edge >= 0.035:
                                sp_e35_ask.append(_binary_pnl(won, ask_q))
                            if 0.035 <= edge < 0.12:
                                sp_coh_ask.append(_binary_pnl(won, ask_q))

            p_ml = preds_by_model[mid].get((gc.event_id, "moneyline"))
            if p_ml is not None and gc.away_score != gc.home_score:
                raw_hm = float(p_ml.feature_basis["expected_margin"])
                ya_ml = 1.0 if gc.away_score > gc.home_score else 0.0
                pa_ml = float(p_ml.probabilities["away"])
                ph_ml = float(p_ml.probabilities["home"])
                ml_sq.append((raw_hm - actual_hm) ** 2)
                ml_ll.append(_logloss(pa_ml, ya_ml))
                ml_br.append(_brier(pa_ml, ya_ml))
                ml_hits.append(int((pa_ml >= ph_ml and ya_ml == 1.0) or (pa_ml < ph_ml and ya_ml == 0.0)))
                if gc.ml_away_ask is not None and gc.ml_home_ask is not None:
                    ea = pa_ml - gc.ml_away_ask
                    eh = ph_ml - gc.ml_home_ask
                    side = "away" if ea >= eh else "home"
                    edge = ea if side == "away" else eh
                    ask_q = gc.ml_away_ask if side == "away" else gc.ml_home_ask
                    won = (side == "away" and ya_ml == 1.0) or (side == "home" and ya_ml == 0.0)
                    if edge >= 0.05:
                        ml_e5_ask.append(_binary_pnl(won, ask_q))
                    if edge >= 0.12:
                        ml_coh_ask.append(_binary_pnl(won, ask_q))

        sp_out[mid] = {
            "n_rmse": len(sp_sq),
            "n_nonpush": len(sp_hits),
            "rmse": math.sqrt(sum(sp_sq) / len(sp_sq)),
            "mae": sum(sp_ae) / len(sp_ae),
            "ll": sum(sp_ll) / len(sp_ll),
            "brier": sum(sp_br) / len(sp_br),
            "hit": sum(sp_hits) / len(sp_hits),
            "hits": sum(sp_hits),
            "e35_n": len(sp_e35_ask),
            "e35_w": sum(1 for x in sp_e35_ask if x > 0),
            "e35_pnl": sum(sp_e35_ask),
            "coh_n": len(sp_coh_ask),
            "coh_w": sum(1 for x in sp_coh_ask if x > 0),
            "coh_pnl": sum(sp_coh_ask),
            "p524_n": len(sp_e35_524),
            "p524_w": sum(1 for x in sp_e35_524 if x > 0),
            "p524_pnl": sum(sp_e35_524),
            "day_brier": {d: sum(v) / len(v) for d, v in sp_day_brier.items()},
            "day_rmse": {d: math.sqrt(sum(v) / len(v)) for d, v in sp_day_err.items()},
        }
        ml_out[mid] = {
            "n": len(ml_hits),
            "hits": sum(ml_hits),
            "hit": sum(ml_hits) / len(ml_hits),
            "rmse": math.sqrt(sum(ml_sq) / len(ml_sq)),
            "ll": sum(ml_ll) / len(ml_ll),
            "brier": sum(ml_br) / len(ml_br),
            "e5_n": len(ml_e5_ask),
            "e5_w": sum(1 for x in ml_e5_ask if x > 0),
            "e5_pnl": sum(ml_e5_ask),
            "coh_n": len(ml_coh_ask),
            "coh_w": sum(1 for x in ml_coh_ask if x > 0),
            "coh_pnl": sum(ml_coh_ask),
        }
    return sp_out, ml_out


def _score_totals(
    games: list[SeasonGame],
    preds_by_model: dict[str, dict[str, Any]],
    models: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for mid in models:
        sq: list[float] = []
        ae: list[float] = []
        ll: list[float] = []
        br: list[float] = []
        hits: list[int] = []
        e0_ask: list[float] = []
        e2_ask: list[float] = []
        e35_ask: list[float] = []
        c12_ask: list[float] = []
        p524_e2: list[float] = []
        day_brier: dict[str, list[float]] = defaultdict(list)
        day_err: dict[str, list[float]] = defaultdict(list)

        for gc in games:
            if gc.total_line is None:
                continue
            pt = preds_by_model[mid].get(gc.event_id)
            if pt is None:
                continue
            act_tot = float(gc.away_score + gc.home_score)
            exp_tot = float(pt.feature_basis["expected_total"])
            sq.append((exp_tot - act_tot) ** 2)
            ae.append(abs(exp_tot - act_tot))
            day_err[gc.et_day].append((exp_tot - act_tot) ** 2)
            diff = act_tot - float(gc.total_line)
            if abs(diff) > 1e-9:
                yo = 1.0 if diff > 0 else 0.0
                po = float(pt.probabilities["over"])
                pu = float(pt.probabilities["under"])
                ll.append(_logloss(po, yo))
                b = _brier(po, yo)
                br.append(b)
                day_brier[gc.et_day].append(b)
                pick_o = po >= pu
                won_lean = (pick_o and yo == 1.0) or (not pick_o and yo == 0.0)
                hits.append(int(won_lean))
                if max(po, pu) - 0.524 >= 0.02:
                    p524_e2.append(_binary_pnl(won_lean, 0.524))
                if gc.total_over_ask is not None and gc.total_under_ask is not None:
                    eo = po - gc.total_over_ask
                    eu = pu - gc.total_under_ask
                    side = "over" if eo >= eu else "under"
                    edge = eo if side == "over" else eu
                    ask_q = gc.total_over_ask if side == "over" else gc.total_under_ask
                    won = (side == "over" and yo == 1.0) or (side == "under" and yo == 0.0)
                    pnl = _binary_pnl(won, ask_q)
                    if edge > 0.0:
                        e0_ask.append(pnl)
                    if edge >= 0.02:
                        e2_ask.append(pnl)
                    if edge >= 0.035:
                        e35_ask.append(pnl)
                    if 0.0 <= edge < 0.12:
                        c12_ask.append(pnl)

        out[mid] = {
            "n_rmse": len(sq),
            "n_nonpush": len(hits),
            "rmse": math.sqrt(sum(sq) / len(sq)),
            "mae": sum(ae) / len(ae),
            "ll": sum(ll) / len(ll),
            "brier": sum(br) / len(br),
            "hit": sum(hits) / len(hits),
            "hits": sum(hits),
            "e0_n": len(e0_ask),
            "e0_w": sum(1 for x in e0_ask if x > 0),
            "e0_pnl": sum(e0_ask),
            "e2_n": len(e2_ask),
            "e2_w": sum(1 for x in e2_ask if x > 0),
            "e2_pnl": sum(e2_ask),
            "e35_n": len(e35_ask),
            "e35_w": sum(1 for x in e35_ask if x > 0),
            "e35_pnl": sum(e35_ask),
            "c12_n": len(c12_ask),
            "c12_w": sum(1 for x in c12_ask if x > 0),
            "c12_pnl": sum(c12_ask),
            "p524_n": len(p524_e2),
            "p524_w": sum(1 for x in p524_e2 if x > 0),
            "p524_pnl": sum(p524_e2),
            "day_brier": {d: sum(v) / len(v) for d, v in day_brier.items()},
            "day_rmse": {d: math.sqrt(sum(v) / len(v)) for d, v in day_err.items()},
        }
    return out


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rt = RuntimePaths.resolve().runtime_root
    db_path = rt / "ledgers" / "ledgers.db"
    odds_root = rt / "odds" / "ncaab"

    games = _load_current_season_games(db_path, odds_root)
    sp_n = sum(1 for g in games if g.spread_away_line is not None)
    tot_n = sum(1 for g in games if g.total_line is not None)
    print(
        f"[+{time.monotonic() - t0:.1f}s] Loaded {len(games)} current 2026-27 settled events ({sp_n} spread, {tot_n} total) across {len({g.et_day for g in games})} days",
        flush=True,
    )

    store = FeatureStore(PROJECT_ROOT / "data")
    full_history = store.games_before("ncaab", "2026-12-14")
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

    # Instantiate Spread models sharing ONE _v8 container
    v12s = NCAABSpreadModelV12(load_verified_artifact(V12_SPREAD_ARTIFACT_PATH))
    v11s = NCAABSpreadModelV11(load_verified_artifact(V11_SPREAD_ARTIFACT_PATH))
    v10s = NCAABSpreadModelV10(load_verified_artifact(V10_SPREAD_ARTIFACT_PATH))
    v8s = NCAABSpreadModelV8()
    for m in (v11s, v10s, v8s):
        inner = getattr(m, "_v8", m)
        if inner is not v12s._v8:
            inner._feeds = v12s._v8._feeds
            inner._finals_cache = v12s._v8._finals_cache

    # Strictly pre-day V7 margins + single-pass causal SeasonV8State feature extraction!
    v7_overrides = _compute_day_causal_v7(v12s._v8._v7_serving, full_history, upcoming)
    feats_shared, v7_shared = v12s._v8.extract_features(full_history, upcoming, v7_overrides=v7_overrides)
    n_min_shared = dict(v12s._v8._last_n_min_by_id)
    for m in (v12s, v11s, v10s, v8s):
        inner = getattr(m, "_v8", m)
        inner.extract_features = (
            lambda _h, _u, v7_overrides=None, _f=feats_shared, _v=v7_shared, _nm=n_min_shared, _inn=inner: (
                _inn._last_n_min_by_id.update(_nm) or (_f, _v)
            )
        )

    print(
        f"[+{time.monotonic() - t0:.1f}s] Shared causal V8 features extracted ({len(feats_shared)} D1 games)",
        flush=True,
    )
    spread_models = {
        "ncaab-spread-v8": v8s,
        "ncaab-spread-v10": v10s,
        "ncaab-spread-v11": v11s,
        "ncaab-spread-v12": v12s,
    }
    spread_preds = {
        mid: {(str(p.event_id), str(p.market_type)): p for p in m.predict_spreads(full_history, upcoming)}
        for mid, m in spread_models.items()
    }
    print(f"[+{time.monotonic() - t0:.1f}s] All 4 spread models scored", flush=True)

    # Verify v8 probability parity across settled v8 rows in 2026-27
    diffs = []
    for gc in games:
        if gc.v8_ledger_sp_prob is not None:
            sel, lp = gc.v8_ledger_sp_prob
            p = spread_preds["ncaab-spread-v8"].get((gc.event_id, "spread"))
            if p is not None:
                diffs.append(abs(float(p.probabilities[sel]) - lp))
    print(
        f"Parity check vs ledgers.db ncaab-spread-v8 (n={len(diffs)}): median diff={sorted(diffs)[len(diffs) // 2]:.6f}, max diff={max(diffs):.6f}",
        flush=True,
    )

    # Totals: share extracted V7 packs across v10, v11, v12 (+ run v6 directly)
    v12t = NCAABTotalModelV12(load_verified_artifact(V12_TOTAL_ARTIFACT_PATH))
    v11t = NCAABTotalModelV11(load_verified_artifact(V11_TOTAL_ARTIFACT_PATH))
    v10t = NCAABTotalModelV10(load_verified_artifact(V10_TOTAL_ARTIFACT_PATH))
    v6t = NCAABTotalModelV6.from_artifact(load_verified_artifact(V6_TOTAL_ARTIFACT_PATH))

    tot_upcoming = [u for u, gc in zip(upcoming, games) if gc.total_line is not None]
    engine = _extraction_engine()
    engine._feeds = v12s._v8._feeds
    engine._prior_finals_cache = v12s._v8._finals_cache
    packs = extract_variants(engine, full_history, tot_upcoming)
    slate_ids = frozenset(str(u.event_id) for u in tot_upcoming)
    print(f"[+{time.monotonic() - t0:.1f}s] Shared causal V7 total packs extracted", flush=True)

    total_models = {
        "ncaab-total-v6": v6t,
        "ncaab-total-v10": v10t,
        "ncaab-total-v11": v11t,
        "ncaab-total-v12": v12t,
    }
    total_preds: dict[str, dict[str, Any]] = {}
    for mid, m in total_models.items():
        if mid == "ncaab-total-v6":
            by_day_tot: dict[str, list[UpcomingGame]] = defaultdict(list)
            for u in tot_upcoming:
                by_day_tot[_et_day_str(parse_utc(u.event_start_utc))].append(u)
            preds = []
            for day in sorted(by_day_tot):
                g_day = by_day_tot[day]
                min_s = min(parse_utc(u.event_start_utc) for u in g_day)
                hist_day = [g for g in full_history if g.start < min_s]
                preds.extend(m.predict_totals(hist_day, g_day))
        else:
            core = _core_of(m)
            core._feeds = engine._feeds
            variant = packs[bool(core.early_prior_anchor)]
            _serve_packs(core, engine, variant, slate_ids)
            eligible = [u for u in tot_upcoming if str(u.event_id) in variant]
            preds = m.predict_totals(full_history, eligible)
        total_preds[mid] = {str(p.event_id): p for p in preds}
        print(f"[+{time.monotonic() - t0:.1f}s] {mid} scored ({len(preds)} preds)", flush=True)

    sp_order = ("ncaab-spread-v8", "ncaab-spread-v10", "ncaab-spread-v11", "ncaab-spread-v12")
    tot_order = ("ncaab-total-v6", "ncaab-total-v10", "ncaab-total-v11", "ncaab-total-v12")
    sp_sum, ml_sum = _score_spread_ml(games, spread_preds, sp_order)
    tot_sum = _score_totals(games, total_preds, tot_order)

    # Save game-by-game CSV
    csv_rows: list[dict[str, Any]] = []
    for gc in games:
        p12s = spread_preds["ncaab-spread-v12"].get((gc.event_id, "spread"))
        p11s = spread_preds["ncaab-spread-v11"].get((gc.event_id, "spread"))
        p8s = spread_preds["ncaab-spread-v8"].get((gc.event_id, "spread"))
        p12t = total_preds["ncaab-total-v12"].get(gc.event_id)
        p11t = total_preds["ncaab-total-v11"].get(gc.event_id)
        p6t = total_preds["ncaab-total-v6"].get(gc.event_id)
        csv_rows.append(
            {
                "et_day": gc.et_day,
                "event_id": gc.event_id,
                "away_team": gc.away_team,
                "home_team": gc.home_team,
                "away_score": gc.away_score,
                "home_score": gc.home_score,
                "spread_away_line": gc.spread_away_line,
                "v8_sp_away_pct": round(float(p8s.probabilities["away"]) * 100, 2) if p8s else None,
                "v11_sp_away_pct": round(float(p11s.probabilities["away"]) * 100, 2) if p11s else None,
                "v12_sp_away_pct": round(float(p12s.probabilities["away"]) * 100, 2) if p12s else None,
                "total_line": gc.total_line,
                "v6_tot_over_pct": round(float(p6t.probabilities["over"]) * 100, 2) if p6t else None,
                "v11_tot_over_pct": round(float(p11t.probabilities["over"]) * 100, 2) if p11t else None,
                "v12_tot_over_pct": round(float(p12t.probabilities["over"]) * 100, 2) if p12t else None,
            }
        )
    with CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    def _fmt_pnl(w_cnt: int, n_cnt: int, pnl: float) -> str:
        if n_cnt == 0:
            return "0-0 (+0.00u)"
        return f"{w_cnt}-{n_cnt - w_cnt} ({w_cnt / n_cnt * 100:.1f}%, {pnl:+.2f}u)"

    # Daily head-to-head v12 vs v11
    sp_days = sorted(sp_sum["ncaab-spread-v12"]["day_brier"].keys())
    sp_v12_day_br = sum(
        1
        for d in sp_days
        if sp_sum["ncaab-spread-v12"]["day_brier"][d] < sp_sum["ncaab-spread-v11"]["day_brier"][d]
    )
    sp_v12_day_rm = sum(
        1
        for d in sp_days
        if sp_sum["ncaab-spread-v12"]["day_rmse"][d] < sp_sum["ncaab-spread-v11"]["day_rmse"][d]
    )
    tot_days = sorted(tot_sum["ncaab-total-v12"]["day_brier"].keys())
    tot_v12_day_br = sum(
        1
        for d in tot_days
        if tot_sum["ncaab-total-v12"]["day_brier"][d] < tot_sum["ncaab-total-v11"]["day_brier"][d]
    )
    tot_v12_day_rm = sum(
        1
        for d in tot_days
        if tot_sum["ncaab-total-v12"]["day_rmse"][d] < tot_sum["ncaab-total-v11"]["day_rmse"][d]
    )

    lines = [
        "# NCAAB v12 vs v11/v10/v8/v6 — Strict Out-of-Sample Current Season (2026-27) Test",
        "",
        f"- **Test Scope:** Strictly current 2026-27 season (`2026-11-02` .. `2026-12-12` ET, `{len(sp_days)}` spread slates, `{len(tot_days)}` total slates). `v12` models were trained exclusively on `<= 2026` (`< 2026-07-01`) with zero access to 2026-27 games.",
        f"- **Ledger Parity Verification (`ncaab-spread-v8`, n={len(diffs)}):** median abs diff = `{sorted(diffs)[len(diffs) // 2]:.6f}`",
        "- **All prices & probabilities expressed in percentages only (never American odds).** Real Polymarket ask P&L uses 1u risk per trade.",
        "",
        f"## 1. Spread — Current 2026-27 Season (`{sp_sum['ncaab-spread-v12']['n_nonpush']}` Non-Push Games)",
        "",
        "| Model | Margin RMSE | MAE | Cover LogLoss | Cover Brier | **All Games Hit%** | `>=3.5%` Ask Trades | Paper `[3.5%, 12%)` Ask | `>=3.5%` @ `52.4%` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mid in sp_order:
        s = sp_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['mae']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | "
            f"{s['hit'] * 100:.2f}% ({s['hits']}/{s['n_nonpush']}) | {_fmt_pnl(s['e35_w'], s['e35_n'], s['e35_pnl'])} | "
            f"{_fmt_pnl(s['coh_w'], s['coh_n'], s['coh_pnl'])} | {_fmt_pnl(s['p524_w'], s['p524_n'], s['p524_pnl'])} |"
        )
    lines.extend(
        [
            "",
            f"- **Spread Daily Head-to-Head (`v12` vs `v11` over `{len(sp_days)}` days):** `v12` wins RMSE on **`{sp_v12_day_rm}/{len(sp_days)}`** days (`{sp_v12_day_rm / len(sp_days) * 100:.1f}%`) and Brier on **`{sp_v12_day_br}/{len(sp_days)}`** days (`{sp_v12_day_br / len(sp_days) * 100:.1f}%`).",
            "",
            f"## 2. Moneyline — Current 2026-27 Season (`{ml_sum['ncaab-spread-v12']['n']}` Quoted Games)",
            "",
            "| Model | Raw RMSE | ML LogLoss | ML Brier | **Winner Hit%** | `>=5%` Ask Trades | Cohort `>=12%` Ask |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in sp_order:
        s = ml_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | "
            f"{s['hit'] * 100:.2f}% ({s['hits']}/{s['n']}) | {_fmt_pnl(s['e5_w'], s['e5_n'], s['e5_pnl'])} | "
            f"{_fmt_pnl(s['coh_w'], s['coh_n'], s['coh_pnl'])} |"
        )
    lines.extend(
        [
            "",
            f"## 3. Total — Current 2026-27 Season (`{tot_sum['ncaab-total-v12']['n_nonpush']}` Non-Push Games)",
            "",
            "| Model | Total RMSE | MAE | O/U LogLoss | O/U Brier | **All Games Hit%** | `>0%` Ask Trades | `>=2.0%` Ask Trades | Paper `[0%, 12%)` Ask |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in tot_order:
        s = tot_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['mae']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | "
            f"{s['hit'] * 100:.2f}% ({s['hits']}/{s['n_nonpush']}) | {_fmt_pnl(s['e0_w'], s['e0_n'], s['e0_pnl'])} | "
            f"{_fmt_pnl(s['e2_w'], s['e2_n'], s['e2_pnl'])} | {_fmt_pnl(s['c12_w'], s['c12_n'], s['c12_pnl'])} |"
        )
    lines.extend(
        [
            "",
            f"- **Total Daily Head-to-Head (`v12` vs `v11` over `{len(tot_days)}` days):** `v12` wins RMSE on **`{tot_v12_day_rm}/{len(tot_days)}`** days (`{tot_v12_day_rm / len(tot_days) * 100:.1f}%`) and Brier on **`{tot_v12_day_br}/{len(tot_days)}`** days (`{tot_v12_day_br / len(tot_days) * 100:.1f}%`).",
        ]
    )
    report_text = "\n".join(lines) + "\n"
    MD_PATH.write_text(report_text, encoding="utf-8")
    print("\n" + report_text, flush=True)


if __name__ == "__main__":
    main()
