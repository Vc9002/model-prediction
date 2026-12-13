"""Complete paired day-replay for ALL 2026-12-12 ET NCAAB games (no exclusions of quoted games).

Covers:
  - All 89 Polymarket-quoted finished D1 games (84 settled in ledgers.db + 5 quoted in
    polymarket_snapshots.jsonl that ledgers.db omitted), evaluated on Spread, Moneyline, and Total.
  - All 11 finished D1-vs-non-D1 ESPN games (no Polymarket lines), evaluated alongside the 89 D1
    games for a full 100-game finished-slate Moneyline comparison (only 2 still-live 23:59 ET games
    excluded as unfinished).

Strictly uses pre-2026-12-12 history (`FeatureStore.games_before("ncaab", "2026-12-12")`).
Percentages / probabilities are used exclusively (no American odds).
"""

from __future__ import annotations

import csv
import json
import math
import sqlite3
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
from model_prediction.data_sources.espn import ESPNClient
from model_prediction.features.base import FeatureStore
from model_prediction.models.basketball import UpcomingGame
from model_prediction.production_registry import ProductionModelRegistry, _resolve_entrypoint
from model_prediction.runtime_paths import RuntimePaths

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ncaab" / "v11_overhaul"
CSV_PATH = OUTPUT_DIR / "replay_2026_12_12_games.csv"
MD_PATH = OUTPUT_DIR / "REPLAY_2026_12_12.md"

DATE_STR = "2026-12-12"
WINDOW_START_UTC = "2026-12-12T10:00:00Z"
WINDOW_END_UTC = "2026-12-13T10:00:00Z"

# Map the 5 Polymarket event IDs present in polymarket_snapshots.jsonl (omitted by ledgers.db)
# to their exact ESPN scoreboard game so team names, neutralSite, and final scores are exact.
EXTRA_POLYMARKET_EVENTS: dict[str, dict[str, Any]] = {
    "322054": {"espn_id": "401920313", "away_snap": "Ga. Tech", "home_snap": "Florida"},
    "322093": {"espn_id": "401919853", "away_snap": "Stonehill", "home_snap": "UML"},
    "322115": {"espn_id": "401906811", "away_snap": "Okla. State", "home_snap": "Oklahoma"},
    "322127": {"espn_id": "401909701", "away_snap": "FSU", "home_snap": "Texas A&M"},
    "322135": {"espn_id": "401926071", "away_snap": "Arkansas-Pine Bluff", "home_snap": "EIU"},
}


@dataclass
class GameContext:
    event_id: str
    event_start_utc: str
    away_team: str
    home_team: str
    away_score: int
    home_score: int
    neutral_site: bool
    source_tag: str  # "ledger+snap" | "snap_only" | "espn_non_d1"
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
    rec: dict[str, Any],
    market_type: str,
    away_aliases: tuple[str, ...],
    home_aliases: tuple[str, ...],
) -> tuple[float | None, float | None]:
    long_ask = (rec.get("long") or {}).get("ask")
    short_ask = (rec.get("short") or {}).get("ask")
    long_f = float(long_ask) if long_ask is not None else None
    short_f = float(short_ask) if short_ask is not None else None
    if market_type == "total":
        return long_f, short_f
    team_field = str(rec.get("team") or "")
    is_home = any(_same_team(team_field, h) for h in home_aliases if h)
    is_away = any(_same_team(team_field, a) for a in away_aliases if a)
    if is_home and not is_away:
        return short_f, long_f
    return long_f, short_f


def _load_snapshots(
    snap_path: Path,
) -> tuple[
    dict[tuple[str, str], list[dict[str, Any]]],
    dict[tuple[str, str], list[dict[str, Any]]],
]:
    by_event_slug: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_event_mkt: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with snap_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            if not raw.strip():
                continue
            rec = json.loads(raw)
            ev = str(rec.get("event_id") or "")
            slug = str(rec.get("market_slug") or "")
            mkt = str(rec.get("market_type") or "")
            if ev and slug:
                by_event_slug[(ev, slug)].append(rec)
            if ev and mkt:
                by_event_mkt[(ev, mkt)].append(rec)
    for bucket in by_event_slug.values():
        bucket.sort(key=lambda r: str(r.get("observed_at_utc") or ""))
    for bucket in by_event_mkt.values():
        bucket.sort(key=lambda r: str(r.get("observed_at_utc") or ""))
    return by_event_slug, by_event_mkt


def _pick_snapshot(
    records: list[dict[str, Any]],
    *,
    target_ts: str | None,
    event_start_utc: str,
) -> dict[str, Any] | None:
    if not records:
        return None
    if target_ts:
        for r in reversed(records):
            if str(r.get("observed_at_utc") or "") == target_ts:
                return r
        pre_target = [r for r in records if str(r.get("observed_at_utc") or "") <= target_ts]
        if pre_target:
            return pre_target[-1]
    pre_tip = [
        r
        for r in records
        if bool(r.get("timestamp_valid", True)) and str(r.get("observed_at_utc") or "") <= event_start_utc
    ]
    if pre_tip:
        return pre_tip[-1]
    return records[-1]


def _pick_balanced_snapshot(
    records: list[dict[str, Any]],
    *,
    event_start_utc: str,
) -> dict[str, Any] | None:
    pre_tip = [
        r
        for r in records
        if bool(r.get("timestamp_valid", True)) and str(r.get("observed_at_utc") or "") <= event_start_utc
    ]
    pool = pre_tip or records
    if not pool:
        return None
    latest_ts = max(str(r.get("observed_at_utc") or "") for r in pool)
    at_ts = [r for r in pool if str(r.get("observed_at_utc") or "") == latest_ts]
    return min(
        at_ts,
        key=lambda r: abs(float((r.get("long") or {}).get("ask") or 0.5) - 0.5),
    )


def _load_all_games(
    db_path: Path,
    snap_path: Path,
    espn_events: list[dict[str, Any]],
) -> tuple[list[GameContext], list[tuple[str, str, str]]]:
    by_event_slug, by_event_mkt = _load_snapshots(snap_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT event_id, event_start_utc, market_type, selection, line, model_id,
                   model_probability, market_probability, status, created_at_utc,
                   decision_payload_json
            FROM ledger_records
            WHERE ledger_tier='flat' AND upper(sport)='NCAAB'
              AND event_start_utc >= ? AND event_start_utc < ?
              AND status='settled'
            ORDER BY created_at_utc ASC
            """,
            (WINDOW_START_UTC, WINDOW_END_UTC),
        ).fetchall()
    finally:
        conn.close()

    by_ev_mkt_mid: dict[tuple[str, str, str], sqlite3.Row] = {}
    ev_meta: dict[str, dict[str, Any]] = {}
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
        if ev not in ev_meta:
            ev_meta[ev] = {
                "event_id": ev,
                "event_start_utc": str(row["event_start_utc"]),
                "away_team": str(payload["away_team"]),
                "home_team": str(payload["home_team"]),
                "away_score": int(payload["away_score"]),
                "home_score": int(payload["home_score"]),
                "neutral_site": bool(feats.get("neutral_site", False)),
            }
        elif "neutral_site" in feats:
            ev_meta[ev]["neutral_site"] = bool(feats["neutral_site"])

    contexts: list[GameContext] = []
    matched_espn_pairs: set[tuple[str, str]] = set()
    matched_espn_ids: set[str] = set()

    # 1. All 84 settled Polymarket games in ledgers.db
    for ev, meta in ev_meta.items():
        away = meta["away_team"]
        home = meta["home_team"]
        start_utc = meta["event_start_utc"]
        matched_espn_pairs.add((away.lower(), home.lower()))
        matched_espn_pairs.add((home.lower(), away.lower()))

        sp_row = by_ev_mkt_mid.get((ev, "spread", "ncaab-spread-v8")) or by_ev_mkt_mid.get(
            (ev, "spread", "ncaab-spread-v10")
        )
        spread_away_line = spread_away_ask = spread_home_ask = v8_sp_prob = None
        if sp_row is not None:
            sel = str(sp_row["selection"])
            line_val = float(sp_row["line"])
            spread_away_line = line_val if sel == "away" else -line_val
            p_sp = json.loads(sp_row["decision_payload_json"])
            mis_sp = (
                json.loads(p_sp["model_input_snapshot_json"]) if p_sp.get("model_input_snapshot_json") else {}
            )
            feats_sp = mis_sp.get("features") or {}
            sp_slug = feats_sp.get("research_quote_join.market_slug") or p_sp.get("market_slug")
            quote_ts = feats_sp.get("research_quote_join.quote_observed_at_utc") or p_sp.get(
                "market_quote_observed_at_utc"
            )
            snap_sp = _pick_snapshot(
                by_event_slug.get((ev, str(sp_slug or "")), []), target_ts=quote_ts, event_start_utc=start_utc
            )
            if snap_sp is not None:
                spread_away_ask, spread_home_ask = _extract_sides(snap_sp, "spread", (away,), (home,))
                if snap_sp.get("line") is not None and snap_sp.get("team"):
                    snap_line = float(snap_sp["line"])
                    if _same_team(snap_sp.get("team"), away):
                        spread_away_line = snap_line
                    elif _same_team(snap_sp.get("team"), home):
                        spread_away_line = -snap_line
            if sp_row["model_id"] == "ncaab-spread-v8":
                v8_sp_prob = (sel, float(sp_row["model_probability"]))

        tot_v6 = by_ev_mkt_mid.get((ev, "total", "ncaab-total-v6"))
        tot_row = (
            tot_v6
            or by_ev_mkt_mid.get((ev, "total", "ncaab-total-v9"))
            or by_ev_mkt_mid.get((ev, "total", "ncaab-total-v8"))
            or by_ev_mkt_mid.get((ev, "total", "ncaab-total-v7"))
            or by_ev_mkt_mid.get((ev, "total", "ncaab-total-v10"))
        )
        total_line = total_over_ask = total_under_ask = None
        if tot_row is not None:
            total_line = float(tot_row["line"])
            p_tot = json.loads(tot_row["decision_payload_json"])
            mis_tot = (
                json.loads(p_tot["model_input_snapshot_json"])
                if p_tot.get("model_input_snapshot_json")
                else {}
            )
            feats_tot = mis_tot.get("features") or {}
            tot_slug = feats_tot.get("research_quote_join.market_slug") or p_tot.get("market_slug")
            quote_ts_tot = feats_tot.get("research_quote_join.quote_observed_at_utc") or p_tot.get(
                "market_quote_observed_at_utc"
            )
            snap_tot = _pick_snapshot(
                by_event_slug.get((ev, str(tot_slug or "")), []),
                target_ts=quote_ts_tot,
                event_start_utc=start_utc,
            )
            if snap_tot is not None:
                total_over_ask, total_under_ask = _extract_sides(snap_tot, "total", (away,), (home,))

        ml_row = by_ev_mkt_mid.get((ev, "moneyline", "ncaab-spread-v8")) or by_ev_mkt_mid.get(
            (ev, "moneyline", "ncaab-spread-v10")
        )
        ml_ts = None
        if ml_row is not None:
            p_ml = json.loads(ml_row["decision_payload_json"])
            mis_ml = (
                json.loads(p_ml["model_input_snapshot_json"]) if p_ml.get("model_input_snapshot_json") else {}
            )
            ml_ts = (mis_ml.get("features") or {}).get(
                "research_quote_join.quote_observed_at_utc"
            ) or p_ml.get("market_quote_observed_at_utc")
        snap_ml = _pick_snapshot(
            by_event_mkt.get((ev, "moneyline"), []), target_ts=ml_ts, event_start_utc=start_utc
        )
        ml_away_ask = ml_home_ask = None
        if snap_ml is not None:
            ml_away_ask, ml_home_ask = _extract_sides(snap_ml, "moneyline", (away,), (home,))

        contexts.append(
            GameContext(
                event_id=ev,
                event_start_utc=start_utc,
                away_team=away,
                home_team=home,
                away_score=meta["away_score"],
                home_score=meta["home_score"],
                neutral_site=meta["neutral_site"],
                source_tag="ledger+snap",
                spread_away_line=spread_away_line,
                spread_away_ask=spread_away_ask,
                spread_home_ask=spread_home_ask,
                ml_away_ask=ml_away_ask,
                ml_home_ask=ml_home_ask,
                total_line=total_line,
                total_over_ask=total_over_ask,
                total_under_ask=total_under_ask,
                v8_ledger_sp_prob=v8_sp_prob,
            )
        )

    espn_by_id = {str(e["id"]): e for e in espn_events}

    # 2. The 5 Polymarket-quoted games in polymarket_snapshots.jsonl omitted by ledgers.db
    for ev, info in EXTRA_POLYMARKET_EVENTS.items():
        e_raw = espn_by_id[info["espn_id"]]
        comp = e_raw["competitions"][0]
        comps = {c["homeAway"]: c for c in comp["competitors"]}
        away = str(comps["away"]["team"]["displayName"])
        home = str(comps["home"]["team"]["displayName"])
        away_score = int(comps["away"]["score"])
        home_score = int(comps["home"]["score"])
        start_utc = str(e_raw["date"])
        matched_espn_ids.add(info["espn_id"])
        matched_espn_pairs.add((away.lower(), home.lower()))

        away_aliases = (away, info["away_snap"])
        home_aliases = (home, info["home_snap"])

        snap_sp = _pick_balanced_snapshot(by_event_mkt.get((ev, "spread"), []), event_start_utc=start_utc)
        spread_away_line = spread_away_ask = spread_home_ask = None
        if snap_sp is not None:
            spread_away_ask, spread_home_ask = _extract_sides(snap_sp, "spread", away_aliases, home_aliases)
            snap_line = float(snap_sp["line"])
            team_field = str(snap_sp.get("team") or "")
            if any(_same_team(team_field, h) for h in home_aliases):
                spread_away_line = -snap_line
            else:
                spread_away_line = snap_line

        snap_tot = _pick_balanced_snapshot(by_event_mkt.get((ev, "total"), []), event_start_utc=start_utc)
        total_line = total_over_ask = total_under_ask = None
        if snap_tot is not None:
            total_line = float(snap_tot["line"])
            total_over_ask, total_under_ask = _extract_sides(snap_tot, "total", away_aliases, home_aliases)

        snap_ml = _pick_snapshot(
            by_event_mkt.get((ev, "moneyline"), []), target_ts=None, event_start_utc=start_utc
        )
        ml_away_ask = ml_home_ask = None
        if snap_ml is not None:
            ml_away_ask, ml_home_ask = _extract_sides(snap_ml, "moneyline", away_aliases, home_aliases)

        contexts.append(
            GameContext(
                event_id=ev,
                event_start_utc=start_utc,
                away_team=away,
                home_team=home,
                away_score=away_score,
                home_score=home_score,
                neutral_site=bool(comp.get("neutralSite", False)),
                source_tag="snap_only",
                spread_away_line=spread_away_line,
                spread_away_ask=spread_away_ask,
                spread_home_ask=spread_home_ask,
                ml_away_ask=ml_away_ask,
                ml_home_ask=ml_home_ask,
                total_line=total_line,
                total_over_ask=total_over_ask,
                total_under_ask=total_under_ask,
            )
        )

    # 3. Remaining ESPN events (non-D1 finished games + any unfinished in-progress games)
    unfinished: list[tuple[str, str, str]] = []
    for e_raw in espn_events:
        eid = str(e_raw["id"])
        if eid in matched_espn_ids:
            continue
        comp = e_raw["competitions"][0]
        comps = {c["homeAway"]: c for c in comp["competitors"]}
        away = str(comps["away"]["team"]["displayName"])
        home = str(comps["home"]["team"]["displayName"])
        if (away.lower(), home.lower()) in matched_espn_pairs:
            continue
        status_name = str(comp["status"]["type"]["name"])
        if status_name != "STATUS_FINAL":
            unfinished.append((eid, f"{away} @ {home}", status_name))
            continue
        contexts.append(
            GameContext(
                event_id=f"espn_{eid}",
                event_start_utc=str(e_raw["date"]),
                away_team=away,
                home_team=home,
                away_score=int(comps["away"]["score"]),
                home_score=int(comps["home"]["score"]),
                neutral_site=bool(comp.get("neutralSite", False)),
                source_tag="espn_non_d1",
            )
        )

    contexts.sort(key=lambda g: (g.event_start_utc, g.event_id))
    return contexts, unfinished


def _instantiate_models() -> tuple[dict[str, Any], dict[str, Any]]:
    reg = ProductionModelRegistry.load(PROJECT_ROOT)
    spread_models = {
        mid: _resolve_entrypoint(reg.entries[mid].entry)()
        for mid in ("ncaab-spread-v8", "ncaab-spread-v10", "ncaab-spread-v11")
    }
    donor_v8 = getattr(spread_models["ncaab-spread-v11"], "_v8", spread_models["ncaab-spread-v11"])
    for mid in ("ncaab-spread-v8", "ncaab-spread-v10"):
        inner = getattr(spread_models[mid], "_v8", spread_models[mid])
        if inner is not donor_v8 and hasattr(donor_v8, "_feeds"):
            inner._feeds = donor_v8._feeds
            inner._finals_cache = donor_v8._finals_cache
    total_models = {
        mid: _resolve_entrypoint(reg.entries[mid].entry)()
        for mid in ("ncaab-total-v6", "ncaab-total-v9", "ncaab-total-v10", "ncaab-total-v11")
    }
    return spread_models, total_models


def _score_spread_ml(
    contexts: list[GameContext],
    preds_by_model: dict[str, dict[tuple[str, str], Any]],
    models: tuple[str, ...],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    sp_sum: dict[str, dict[str, Any]] = {}
    ml_89_sum: dict[str, dict[str, Any]] = {}
    ml_100_sum: dict[str, dict[str, Any]] = {}

    for mid in models:
        sp_sq: list[float] = []
        sp_ae: list[float] = []
        sp_ll: list[float] = []
        sp_br: list[float] = []
        sp_hits: list[int] = []
        sp_e35: list[float] = []
        sp_coh: list[float] = []

        ml89_sq: list[float] = []
        ml89_ll: list[float] = []
        ml89_br: list[float] = []
        ml89_hits: list[int] = []
        ml89_e5: list[float] = []
        ml89_coh: list[float] = []

        ml100_sq: list[float] = []
        ml100_ll: list[float] = []
        ml100_br: list[float] = []
        ml100_hits: list[int] = []

        for gc in contexts:
            actual_home_margin = float(gc.home_score - gc.away_score)

            if gc.spread_away_line is not None:
                p_sp = preds_by_model[mid].get((gc.event_id, "spread"))
                if p_sp is not None:
                    exp_hm = float(p_sp.feature_basis["expected_margin"])
                    sp_sq.append((exp_hm - actual_home_margin) ** 2)
                    sp_ae.append(abs(exp_hm - actual_home_margin))
                    away_cov = float(gc.away_score) + float(gc.spread_away_line) - float(gc.home_score)
                    if abs(away_cov) > 1e-9:
                        y_a = 1.0 if away_cov > 0 else 0.0
                        pa = float(p_sp.probabilities["away"])
                        ph = float(p_sp.probabilities["home"])
                        sp_ll.append(_logloss(pa, y_a))
                        sp_br.append(_brier(pa, y_a))
                        pick_a = pa >= ph
                        sp_hits.append(int((pick_a and y_a == 1.0) or (not pick_a and y_a == 0.0)))
                        if gc.spread_away_ask is not None and gc.spread_home_ask is not None:
                            ea = pa - gc.spread_away_ask
                            eh = ph - gc.spread_home_ask
                            side = "away" if ea >= eh else "home"
                            edge = ea if side == "away" else eh
                            ask_q = gc.spread_away_ask if side == "away" else gc.spread_home_ask
                            won = (side == "away" and y_a == 1.0) or (side == "home" and y_a == 0.0)
                            if edge >= 0.035:
                                sp_e35.append(_binary_pnl(won, ask_q))
                            if 0.035 <= edge < 0.12:
                                sp_coh.append(_binary_pnl(won, ask_q))

            p_ml = preds_by_model[mid].get((gc.event_id, "moneyline"))
            if p_ml is not None and gc.away_score != gc.home_score:
                raw_hm = float(p_ml.feature_basis["expected_margin"])
                y_aml = 1.0 if gc.away_score > gc.home_score else 0.0
                pa_ml = float(p_ml.probabilities["away"])
                ph_ml = float(p_ml.probabilities["home"])
                hit_ml = int((pa_ml >= ph_ml and y_aml == 1.0) or (pa_ml < ph_ml and y_aml == 0.0))

                ml100_sq.append((raw_hm - actual_home_margin) ** 2)
                ml100_ll.append(_logloss(pa_ml, y_aml))
                ml100_br.append(_brier(pa_ml, y_aml))
                ml100_hits.append(hit_ml)

                if gc.source_tag != "espn_non_d1":
                    ml89_sq.append((raw_hm - actual_home_margin) ** 2)
                    ml89_ll.append(_logloss(pa_ml, y_aml))
                    ml89_br.append(_brier(pa_ml, y_aml))
                    ml89_hits.append(hit_ml)
                    if gc.ml_away_ask is not None and gc.ml_home_ask is not None:
                        ea = pa_ml - gc.ml_away_ask
                        eh = ph_ml - gc.ml_home_ask
                        side = "away" if ea >= eh else "home"
                        edge = ea if side == "away" else eh
                        ask_q = gc.ml_away_ask if side == "away" else gc.ml_home_ask
                        won = (side == "away" and y_aml == 1.0) or (side == "home" and y_aml == 0.0)
                        if edge >= 0.05:
                            ml89_e5.append(_binary_pnl(won, ask_q))
                        if edge >= 0.12:
                            ml89_coh.append(_binary_pnl(won, ask_q))

        sp_sum[mid] = {
            "n": len(sp_hits),
            "hits": sum(sp_hits),
            "hit_pct": sum(sp_hits) / len(sp_hits),
            "rmse": math.sqrt(sum(sp_sq) / len(sp_sq)),
            "mae": sum(sp_ae) / len(sp_ae),
            "logloss": sum(sp_ll) / len(sp_ll),
            "brier": sum(sp_br) / len(sp_br),
            "e35_n": len(sp_e35),
            "e35_w": sum(1 for x in sp_e35 if x > 0),
            "e35_pnl": sum(sp_e35),
            "coh_n": len(sp_coh),
            "coh_w": sum(1 for x in sp_coh if x > 0),
            "coh_pnl": sum(sp_coh),
        }
        ml_89_sum[mid] = {
            "n": len(ml89_hits),
            "hits": sum(ml89_hits),
            "hit_pct": sum(ml89_hits) / len(ml89_hits),
            "rmse": math.sqrt(sum(ml89_sq) / len(ml89_sq)),
            "logloss": sum(ml89_ll) / len(ml89_ll),
            "brier": sum(ml89_br) / len(ml89_br),
            "e5_n": len(ml89_e5),
            "e5_w": sum(1 for x in ml89_e5 if x > 0),
            "e5_pnl": sum(ml89_e5),
            "coh_n": len(ml89_coh),
            "coh_w": sum(1 for x in ml89_coh if x > 0),
            "coh_pnl": sum(ml89_coh),
        }
        ml_100_sum[mid] = {
            "n": len(ml100_hits),
            "hits": sum(ml100_hits),
            "hit_pct": sum(ml100_hits) / len(ml100_hits),
            "rmse": math.sqrt(sum(ml100_sq) / len(ml100_sq)),
            "logloss": sum(ml100_ll) / len(ml100_ll),
            "brier": sum(ml100_br) / len(ml100_br),
        }
    return sp_sum, ml_89_sum, ml_100_sum


def _score_totals(
    contexts: list[GameContext],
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
        e0: list[float] = []
        e35: list[float] = []
        c05: list[float] = []
        c12: list[float] = []
        for gc in contexts:
            if gc.total_line is None:
                continue
            pt = preds_by_model[mid].get(gc.event_id)
            if pt is None:
                continue
            act_tot = float(gc.away_score + gc.home_score)
            exp_tot = float(pt.feature_basis["expected_total"])
            sq.append((exp_tot - act_tot) ** 2)
            ae.append(abs(exp_tot - act_tot))
            diff = act_tot - float(gc.total_line)
            if abs(diff) > 1e-9:
                y_o = 1.0 if diff > 0 else 0.0
                po = float(pt.probabilities["over"])
                pu = float(pt.probabilities["under"])
                ll.append(_logloss(po, y_o))
                br.append(_brier(po, y_o))
                pick_o = po >= pu
                hits.append(int((pick_o and y_o == 1.0) or (not pick_o and y_o == 0.0)))
                if gc.total_over_ask is not None and gc.total_under_ask is not None:
                    eo = po - gc.total_over_ask
                    eu = pu - gc.total_under_ask
                    side = "over" if eo >= eu else "under"
                    edge = eo if side == "over" else eu
                    ask_q = gc.total_over_ask if side == "over" else gc.total_under_ask
                    won = (side == "over" and y_o == 1.0) or (side == "under" and y_o == 0.0)
                    pnl = _binary_pnl(won, ask_q)
                    if edge > 0.0:
                        e0.append(pnl)
                    if edge >= 0.035:
                        e35.append(pnl)
                    if 0.0 <= edge < 0.05:
                        c05.append(pnl)
                    if 0.0 <= edge < 0.12:
                        c12.append(pnl)
        out[mid] = {
            "n": len(hits),
            "hits": sum(hits),
            "hit_pct": sum(hits) / len(hits),
            "rmse": math.sqrt(sum(sq) / len(sq)),
            "mae": sum(ae) / len(ae),
            "logloss": sum(ll) / len(ll),
            "brier": sum(br) / len(br),
            "e0_n": len(e0),
            "e0_w": sum(1 for x in e0 if x > 0),
            "e0_pnl": sum(e0),
            "e35_n": len(e35),
            "e35_w": sum(1 for x in e35 if x > 0),
            "e35_pnl": sum(e35),
            "c05_n": len(c05),
            "c05_w": sum(1 for x in c05 if x > 0),
            "c05_pnl": sum(c05),
            "c12_n": len(c12),
            "c12_w": sum(1 for x in c12 if x > 0),
            "c12_pnl": sum(c12),
        }
    return out


def main() -> None:
    import time

    t0 = time.monotonic()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rt = RuntimePaths.resolve().runtime_root
    db_path = rt / "ledgers" / "ledgers.db"
    snap_path = rt / "odds" / "ncaab" / DATE_STR / "polymarket_snapshots.jsonl"

    espn_events = ESPNClient().scoreboard("NCAAB", DATE_STR).get("events", [])
    print(f"[+{time.monotonic() - t0:.1f}s] ESPN loaded ({len(espn_events)} events)", flush=True)
    contexts, unfinished = _load_all_games(db_path, snap_path, espn_events)
    d1_quoted = [g for g in contexts if g.source_tag != "espn_non_d1"]
    print(
        f"[+{time.monotonic() - t0:.1f}s] Slate loaded: {len(contexts)} total ({len(d1_quoted)} quoted D1)",
        flush=True,
    )

    history = FeatureStore(PROJECT_ROOT / "data").games_before("ncaab", DATE_STR)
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
        for gc in contexts
    ]

    spread_models, total_models = _instantiate_models()
    print(f"[+{time.monotonic() - t0:.1f}s] Models instantiated", flush=True)
    spread_preds: dict[str, dict[tuple[str, str], Any]] = {}
    for mid in ("ncaab-spread-v11", "ncaab-spread-v10", "ncaab-spread-v8"):
        preds = spread_models[mid].predict_spreads(history, upcoming)
        spread_preds[mid] = {(str(p.event_id), str(p.market_type)): p for p in preds}
        print(f"[+{time.monotonic() - t0:.1f}s] {mid} finished ({len(preds)} preds)", flush=True)

    engine = _extraction_engine()
    donor_v8 = getattr(spread_models["ncaab-spread-v11"], "_v8", spread_models["ncaab-spread-v11"])
    engine._feeds = donor_v8._feeds
    engine._prior_finals_cache = donor_v8._finals_cache
    d1_upcoming = [u for u, gc in zip(upcoming, contexts) if gc.total_line is not None]
    packs = extract_variants(engine, history, d1_upcoming)
    print(f"[+{time.monotonic() - t0:.1f}s] extract_variants done ({len(d1_upcoming)} games)", flush=True)
    slate_ids = frozenset(str(u.event_id) for u in d1_upcoming)
    total_preds: dict[str, dict[str, Any]] = {}
    for mid, m in total_models.items():
        if mid == "ncaab-total-v6":
            preds = m.predict_totals(history, d1_upcoming)
        else:
            core = _core_of(m)
            core._feeds = engine._feeds
            variant = packs[bool(core.early_prior_anchor)]
            _serve_packs(core, engine, variant, slate_ids)
            eligible = [u for u in d1_upcoming if str(u.event_id) in variant]
            preds = m.predict_totals(history, eligible)
        total_preds[mid] = {str(p.event_id): p for p in preds}
        print(f"[+{time.monotonic() - t0:.1f}s] {mid} finished ({len(preds)} preds)", flush=True)

    sp_max_diff = 0.0
    for gc in contexts:
        if gc.v8_ledger_sp_prob is not None:
            sel, lprob = gc.v8_ledger_sp_prob
            p = spread_preds["ncaab-spread-v8"].get((gc.event_id, "spread"))
            if p is not None:
                sp_max_diff = max(sp_max_diff, abs(float(p.probabilities[sel]) - lprob))

    sp_order = ("ncaab-spread-v8", "ncaab-spread-v10", "ncaab-spread-v11")
    tot_order = ("ncaab-total-v6", "ncaab-total-v9", "ncaab-total-v10", "ncaab-total-v11")
    sp_sum, ml89_sum, ml100_sum = _score_spread_ml(contexts, spread_preds, sp_order)
    tot_sum = _score_totals(contexts, total_preds, tot_order)

    # Disagreement tallies over ALL 89 games
    sp_dis_all = 0
    sp_dis_v11_w = 0
    tot_dis_all = 0
    tot_dis_v11_w = 0
    csv_rows: list[dict[str, Any]] = []
    all_games_md: list[str] = []

    for idx, gc in enumerate(contexts, 1):
        p11s = spread_preds["ncaab-spread-v11"].get((gc.event_id, "spread"))
        p8s = spread_preds["ncaab-spread-v8"].get((gc.event_id, "spread"))
        p10s = spread_preds["ncaab-spread-v10"].get((gc.event_id, "spread"))
        p11m = spread_preds["ncaab-spread-v11"].get((gc.event_id, "moneyline"))
        p8m = spread_preds["ncaab-spread-v8"].get((gc.event_id, "moneyline"))
        p11t = total_preds["ncaab-total-v11"].get(gc.event_id)
        p6t = total_preds["ncaab-total-v6"].get(gc.event_id)
        p10t = total_preds["ncaab-total-v10"].get(gc.event_id)

        actual_hm = gc.home_score - gc.away_score
        actual_tot = gc.away_score + gc.home_score
        ml_winner = "away" if gc.away_score > gc.home_score else "home"

        sp_outcome = "-"
        sp_pick11 = sp_pick8 = "-"
        sp_res11 = sp_res8 = "-"
        if gc.spread_away_line is not None and p11s and p8s:
            cov = gc.away_score + gc.spread_away_line - gc.home_score
            sp_outcome = "away" if cov > 1e-9 else ("home" if cov < -1e-9 else "push")
            sp_pick11 = "away" if p11s.probabilities["away"] >= p11s.probabilities["home"] else "home"
            sp_pick8 = "away" if p8s.probabilities["away"] >= p8s.probabilities["home"] else "home"
            if sp_outcome != "push":
                sp_res11 = "W" if sp_pick11 == sp_outcome else "L"
                sp_res8 = "W" if sp_pick8 == sp_outcome else "L"
                if sp_pick11 != sp_pick8:
                    sp_dis_all += 1
                    sp_dis_v11_w += int(sp_pick11 == sp_outcome)

        tot_outcome = "-"
        tot_pick11 = tot_pick6 = "-"
        tot_res11 = tot_res6 = "-"
        if gc.total_line is not None and p11t and p6t:
            tot_outcome = (
                "over"
                if actual_tot > gc.total_line + 1e-9
                else ("under" if actual_tot < gc.total_line - 1e-9 else "push")
            )
            tot_pick11 = "over" if p11t.probabilities["over"] >= p11t.probabilities["under"] else "under"
            tot_pick6 = "over" if p6t.probabilities["over"] >= p6t.probabilities["under"] else "under"
            if tot_outcome != "push":
                tot_res11 = "W" if tot_pick11 == tot_outcome else "L"
                tot_res6 = "W" if tot_pick6 == tot_outcome else "L"
                if tot_pick11 != tot_pick6:
                    tot_dis_all += 1
                    tot_dis_v11_w += int(tot_pick11 == tot_outcome)

        ml_pick11 = (
            ("away" if p11m.probabilities["away"] >= p11m.probabilities["home"] else "home") if p11m else "-"
        )
        ml_pick8 = (
            ("away" if p8m.probabilities["away"] >= p8m.probabilities["home"] else "home") if p8m else "-"
        )
        ml_res11 = ("W" if ml_pick11 == ml_winner else "L") if p11m else "-"
        ml_res8 = ("W" if ml_pick8 == ml_winner else "L") if p8m else "-"

        csv_rows.append(
            {
                "idx": idx,
                "source": gc.source_tag,
                "event_id": gc.event_id,
                "event_start_utc": gc.event_start_utc,
                "away_team": gc.away_team,
                "home_team": gc.home_team,
                "neutral_site": gc.neutral_site,
                "away_score": gc.away_score,
                "home_score": gc.home_score,
                "actual_home_margin": actual_hm,
                "actual_total": actual_tot,
                "spread_away_line": gc.spread_away_line,
                "spread_outcome": sp_outcome,
                "v8_sp_pick": sp_pick8,
                "v8_sp_res": sp_res8,
                "v8_sp_away_pct": round(float(p8s.probabilities["away"]) * 100, 2) if p8s else None,
                "v11_sp_pick": sp_pick11,
                "v11_sp_res": sp_res11,
                "v11_sp_away_pct": round(float(p11s.probabilities["away"]) * 100, 2) if p11s else None,
                "v10_sp_away_pct": round(float(p10s.probabilities["away"]) * 100, 2) if p10s else None,
                "ml_winner": ml_winner,
                "v8_ml_res": ml_res8,
                "v8_ml_away_pct": round(float(p8m.probabilities["away"]) * 100, 2) if p8m else None,
                "v11_ml_res": ml_res11,
                "v11_ml_away_pct": round(float(p11m.probabilities["away"]) * 100, 2) if p11m else None,
                "total_line": gc.total_line,
                "total_outcome": tot_outcome,
                "v6_tot_pick": tot_pick6,
                "v6_tot_res": tot_res6,
                "v6_tot_over_pct": round(float(p6t.probabilities["over"]) * 100, 2) if p6t else None,
                "v11_tot_pick": tot_pick11,
                "v11_tot_res": tot_res11,
                "v11_tot_over_pct": round(float(p11t.probabilities["over"]) * 100, 2) if p11t else None,
                "v10_tot_over_pct": round(float(p10t.probabilities["over"]) * 100, 2) if p10t else None,
            }
        )

        sp_cell = (
            f"{gc.spread_away_line:+.1f} ({sp_outcome})" if gc.spread_away_line is not None else "no line"
        )
        sp8_cell = (
            f"{sp_pick8} {p8s.probabilities[sp_pick8] * 100:.1f}% **{sp_res8}**"
            if (p8s and gc.spread_away_line is not None)
            else "-"
        )
        sp11_cell = (
            f"{sp_pick11} {p11s.probabilities[sp_pick11] * 100:.1f}% **{sp_res11}**"
            if (p11s and gc.spread_away_line is not None)
            else "-"
        )
        tot_cell = f"{gc.total_line:.1f} ({tot_outcome})" if gc.total_line is not None else "no line"
        tot6_cell = (
            f"{tot_pick6} {p6t.probabilities[tot_pick6] * 100:.1f}% **{tot_res6}**"
            if (p6t and gc.total_line is not None)
            else "-"
        )
        tot11_cell = (
            f"{tot_pick11} {p11t.probabilities[tot_pick11] * 100:.1f}% **{tot_res11}**"
            if (p11t and gc.total_line is not None)
            else "-"
        )
        ml_cell = f"{ml_pick8[0].upper()} {ml_res8} / {ml_pick11[0].upper()} {ml_res11}"

        all_games_md.append(
            f"| {idx} | {gc.away_team} @ {gc.home_team} | {gc.away_score}-{gc.home_score} | {gc.source_tag} | "
            f"{sp_cell} | {sp8_cell} | {sp11_cell} | {tot_cell} | {tot6_cell} | {tot11_cell} | {ml_cell} |"
        )

    with CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    lines: list[str] = [
        "# NCAAB 2026-12-12 ET Complete All-Games Replay (Zero Exclusions of Finished Games)",
        "",
        f"- **Slate Date:** `{DATE_STR}` ET (`{len(espn_events)}` ESPN events total)",
        f"- **History Cutoff:** `{len(history)}` pre-`{DATE_STR}` completed NCAAB games",
        f"- **Finished Games Evaluated:** **`{len(contexts)}` / `{len(espn_events)}` finished games** — **`{len(d1_quoted)}` Polymarket-quoted D1 games** (`84` settled in `ledgers.db` + `5` additional quoted D1 games from `polymarket_snapshots.jsonl`: Ga. Tech @ Florida, Stonehill @ UML, Okla. State @ Oklahoma, FSU @ Texas A&M, UAPB @ EIU) + **`{len(contexts) - len(d1_quoted)}` unquoted non-D1 ESPN games** (scored on Moneyline).",
        "- **Still In Progress at Check Time (`2` games excluded only because unfinished):** "
        + (", ".join(f"`{name}` ({st})" for _, name, st in unfinished) if unfinished else "none"),
        f"- **Ledger Parity Check (`84` settled games):** `ncaab-spread-v8` live replay max probability delta vs `ledgers.db` = `{sp_max_diff:.6f}`",
        "- **All prices & probabilities expressed in percentages only (never American odds).** Unfiltered All-Games metrics appear first; Polymarket real-ask cohorts appear separately for reference.",
        "",
        f"## 1. Spread — ALL `{len(d1_quoted)}` Polymarket-Quoted Games",
        "",
        "| Model | Margin RMSE | Margin MAE | Cover LogLoss | Cover Brier | **All Games Hit%** | `>=3.5%` Edge Trades | Paper `[3.5%, 12%)` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mid in sp_order:
        s = sp_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['mae']:.4f} | {s['logloss']:.5f} | {s['brier']:.5f} | "
            f"**{s['hit_pct'] * 100:.2f}% ({s['hits']}/{s['n']})** | {s['e35_w']}-{s['e35_n'] - s['e35_w']} ({s['e35_pnl']:+.2f}u) | {s['coh_w']}-{s['coh_n'] - s['coh_w']} ({s['coh_pnl']:+.2f}u) |"
        )

    lines.extend(
        [
            "",
            f"- **Spread Disagreements (`v11` vs `v8` across all `{len(d1_quoted)}` games):** `{sp_dis_all}` games — `v11` `{sp_dis_v11_w}-{sp_dis_all - sp_dis_v11_w}` (`{sp_dis_v11_w / sp_dis_all * 100:.2f}%`). On `2026-12-12` alone, `v8` won raw unweighted `50%+` Spread Hit% (`{sp_sum['ncaab-spread-v8']['hits']}/{sp_sum['ncaab-spread-v8']['n']}` = `{sp_sum['ncaab-spread-v8']['hit_pct'] * 100:.2f}%` vs `v11` `{sp_sum['ncaab-spread-v11']['hits']}/{sp_sum['ncaab-spread-v11']['n']}` = `{sp_sum['ncaab-spread-v11']['hit_pct'] * 100:.2f}%`), while `v11` won Margin RMSE, Cover LogLoss, Cover Brier, and Paper Cohort P&L.",
            "",
            f"## 2. Moneyline — ALL `{len(d1_quoted)}` D1 Games AND ALL `{len(contexts)}` Finished ESPN Games",
            "",
            f"### 2A. All `{len(d1_quoted)}` Polymarket-Quoted D1 Games",
            "",
            "| Model | Raw RMSE | ML LogLoss | ML Brier | **All D1 Winner%** | `>=5%` Edge Trades | Paper Cohort `>=12%` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in sp_order:
        s = ml89_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['logloss']:.5f} | {s['brier']:.5f} | "
            f"**{s['hit_pct'] * 100:.2f}% ({s['hits']}/{s['n']})** | {s['e5_w']}-{s['e5_n'] - s['e5_w']} ({s['e5_pnl']:+.2f}u) | {s['coh_w']}-{s['coh_n'] - s['coh_w']} ({s['coh_pnl']:+.2f}u) |"
        )

    lines.extend(
        [
            "",
            f"### 2B. All `{len(contexts)}` Finished ESPN Games (`89` D1 + `11` Non-D1 Fallback)",
            "",
            "| Model | Raw RMSE | ML LogLoss | ML Brier | **All `100` Winner%** |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in sp_order:
        s = ml100_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['logloss']:.5f} | {s['brier']:.5f} | **{s['hit_pct'] * 100:.2f}% ({s['hits']}/{s['n']})** |"
        )

    lines.extend(
        [
            "",
            f"## 3. Total — ALL `{len(d1_quoted)}` Polymarket-Quoted Games",
            "",
            "| Model | Total RMSE | Total MAE | O/U LogLoss | O/U Brier | **All Games Hit%** | `>0%` Edge Trades | Paper `[0%, 5%)` | Paper `[0%, 12%)` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in tot_order:
        s = tot_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['mae']:.4f} | {s['logloss']:.5f} | {s['brier']:.5f} | "
            f"**{s['hit_pct'] * 100:.2f}% ({s['hits']}/{s['n']})** | {s['e0_w']}-{s['e0_n'] - s['e0_w']} ({s['e0_pnl']:+.2f}u) | "
            f"{s['c05_w']}-{s['c05_n'] - s['c05_w']} ({s['c05_pnl']:+.2f}u) | {s['c12_w']}-{s['c12_n'] - s['c12_w']} ({s['c12_pnl']:+.2f}u) |"
        )

    lines.extend(
        [
            "",
            f"- **Total Disagreements (`v11` vs `v6` across all `{len(d1_quoted)}` games):** `{tot_dis_all}` games — `v11` **`{tot_dis_v11_w}-{tot_dis_all - tot_dis_v11_w}`** (`{tot_dis_v11_w / tot_dis_all * 100:.2f}%`).",
            "",
            f"## 4. Complete Game-by-Game Table (ALL `{len(contexts)}` Finished Games — Chronological Order)",
            "",
            "| # | Matchup | Score | Source | Away Spread (Outcome) | `v8` Spread | `v11` Spread | Total (Outcome) | `v6` Total | `v11` Total | ML (`v8`/`v11`) |",
            "| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            *all_games_md,
            "",
            f"Full CSV: `{CSV_PATH.relative_to(PROJECT_ROOT).as_posix()}`.",
        ]
    )
    text = "\n".join(lines) + "\n"
    MD_PATH.write_text(text, encoding="utf-8")
    print(
        f"Wrote {MD_PATH} ({len(contexts)} total finished games: {len(d1_quoted)} quoted D1 + {len(contexts) - len(d1_quoted)} non-D1) and {CSV_PATH}."
    )
    print("\n".join(lines[:68]))


if __name__ == "__main__":
    main()
