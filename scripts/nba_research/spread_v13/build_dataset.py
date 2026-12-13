"""Build PIT dataset cache for NBA Spread v13 research.

Reuses ``outputs/nba/ml_v13/dataset_cache.pkl`` (10,587 games, 2018-10-16 .. 2026-12-12,
zero look-ahead pure-basketball features + historical closing/opening spreads) and enriches
all S27 games with exact PIT Polymarket spread rungs, pre-tip spread orderbook drift,
and PIT live ESPN consensus spreads.

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/spread_v13/build_dataset.py
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from settled_common import attach, decision_book, load_sport
from tb_settled_replay import ask, finite, parse_utc

ML_V13_CACHE = REPO / "outputs" / "nba" / "ml_v13" / "dataset_cache.pkl"
PLAYER_ARTIFACT = REPO / "config" / "models" / "research" / "nba-player-v10.json"
RUNTIME_ROOT = Path("E:/model-prediction-runtime")
OUT_DIR = REPO / "outputs" / "nba" / "spread_v13"
CACHE_PATH = OUT_DIR / "dataset_cache.pkl"

ANCHOR_SIGMA = 13.792
NORM = NormalDist()


def _home_mid(q: dict[str, Any], home_name: str) -> float | None:
    long_is_home = q.get("team") == home_name
    h_side = q["long"] if long_is_home else q["short"]
    a_side = q["short"] if long_is_home else q["long"]
    ha, aa = ask(h_side), ask(a_side)
    hb, ab = finite(h_side.get("bid")), finite(a_side.get("bid"))
    if ha is None or aa is None:
        return None
    h_mid = 0.5 * (ha + hb) if hb is not None else ha
    a_mid = 0.5 * (aa + ab) if ab is not None else aa
    denom = h_mid + a_mid
    return float(h_mid / denom) if denom > 0 else float(ha)


def _load_espn_live_records() -> dict[str, list[dict[str, Any]]]:
    by_eid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    odds_dir = RUNTIME_ROOT / "odds" / "nba"
    if not odds_dir.exists():
        return by_eid
    for day_dir in sorted(odds_dir.glob("2026-*")):
        ep = day_dir / "espn_odds.jsonl"
        if not ep.exists():
            continue
        for raw in ep.open(encoding="utf-8"):
            if not raw.strip():
                continue
            rec = json.loads(raw)
            eid = str(rec.get("event_id") or "")
            if eid:
                by_eid[eid].append(rec)
    return by_eid


def _attach_s27_spread_quotes(rows: list[dict[str, Any]]) -> dict[str, int]:
    games, snaps = load_sport(RUNTIME_ROOT, "nba")
    attach(games, snaps)
    espn_by_eid = _load_espn_live_records()

    counts = {"pm_spread": 0, "live_espn": 0, "pm_drift_15m": 0, "pm_drift_60m": 0}
    for r in rows:
        if r["date"] < "2026-10-20":
            continue
        eid = str(r["event_id"])
        lg = games.get(eid)
        if lg is None or lg.get("slug") not in snaps:
            continue
        home_name = str(lg["home"])
        away_name = str(lg["away"])
        book = decision_book(snaps[lg["slug"]], lg["tip"])
        sp_quotes = [
            q
            for q in book
            if q.get("market_type") == "spread"
            and q.get("team") in (home_name, away_name)
            and finite(q.get("line")) is not None
            and ask(q.get("long")) is not None
            and ask(q.get("short")) is not None
        ]
        if not sp_quotes:
            continue

        t2 = max(q["_obs"] for q in sp_quotes)
        espn_recs = [
            rec
            for rec in espn_by_eid.get(eid, [])
            if rec.get("observed_at_utc")
            and t2 - timedelta(minutes=90) <= parse_utc(rec["observed_at_utc"]) <= t2
            and ((rec.get("consensus") or {}).get("spread") or {}).get("home_line") is not None
        ]
        espn_home_line = None
        espn_anchor_margin = None
        if espn_recs:
            latest_e = max(espn_recs, key=lambda rec: parse_utc(rec["observed_at_utc"]))
            es = (latest_e.get("consensus") or {}).get("spread") or {}
            if es.get("home_line") is not None:
                espn_home_line = float(es["home_line"])
                # Standard consensus margin expected by home: -home_line (e.g. home_line=-7.5 -> +7.5)
                espn_anchor_margin = -espn_home_line
                # If no-vig home cover prob at home_line differs from 50%, adjust anchor margin slightly
                hp = finite(es.get("home_no_vig_prob") or es.get("home_implied_prob"))
                if hp is not None and 0.05 < hp < 0.95:
                    espn_anchor_margin = -espn_home_line + ANCHOR_SIGMA * NORM.inv_cdf(hp)
                counts["live_espn"] += 1

        def _home_line_of(q: dict[str, Any], hname: str = home_name) -> float:
            ln = float(q["line"])
            return ln if q.get("team") == hname else -ln

        if espn_home_line is not None:
            q = min(
                sp_quotes,
                key=lambda rec: (
                    abs(_home_line_of(rec) - espn_home_line),
                    abs((_home_mid(rec, home_name) or 0.5) - 0.5),
                ),
            )
        else:
            q = min(
                sp_quotes,
                key=lambda rec: (
                    abs((_home_mid(rec, home_name) or 0.5) - 0.5),
                    abs(float(ask(rec["long"]) or 0.5) - 0.5),
                ),
            )

        line_home = _home_line_of(q)  # negative when home favored: e.g. -7.5
        long_is_home = q.get("team") == home_name
        ask_long = float(ask(q["long"]))
        ask_short = float(ask(q["short"]))
        ask_home = ask_long if long_is_home else ask_short
        ask_away = ask_short if long_is_home else ask_long
        mid_home = _home_mid(q, home_name)
        if mid_home is None:
            continue

        # Pre-tip spread orderbook drift strictly on the EXACT same spread rung slug
        slug_snaps = [
            s
            for s in snaps[lg["slug"]]
            if s.get("market_slug") == q.get("market_slug") and s["_obs"] <= q["_obs"]
        ]
        drift_open = None
        drift_60m = None
        if len(slug_snaps) >= 2:
            early_15 = [s for s in slug_snaps if s["_obs"] <= q["_obs"] - timedelta(minutes=15)]
            if early_15:
                m_open = _home_mid(min(early_15, key=lambda s: s["_obs"]), home_name)
                if m_open is not None:
                    drift_open = float(mid_home - m_open)
                    counts["pm_drift_15m"] += 1
            early_60 = [s for s in slug_snaps if s["_obs"] <= q["_obs"] - timedelta(minutes=60)]
            if early_60:
                m_60 = _home_mid(min(early_60, key=lambda s: s["_obs"]), home_name)
                if m_60 is not None:
                    drift_60m = float(mid_home - m_60)
                    counts["pm_drift_60m"] += 1

        # Implied home margin from anchor: if live ESPN exists use ESPN anchor, else PM mid implied
        pm_implied_margin = float(-line_home + ANCHOR_SIGMA * NORM.inv_cdf(min(0.95, max(0.05, mid_home))))
        anchor_margin = espn_anchor_margin if espn_anchor_margin is not None else pm_implied_margin

        r["spread_mkt"] = {
            "line_home": float(line_home),
            "threshold_home_margin": float(-line_home),  # home covers iff actual_margin > -line_home
            "ask_home": float(ask_home),
            "ask_away": float(ask_away),
            "mid_home": float(mid_home),
            "pm_implied_margin": float(pm_implied_margin),
            "espn_home_line": espn_home_line,
            "espn_anchor_margin": espn_anchor_margin,
            "anchor_margin": float(anchor_margin),
            "lad_mu": (r.get("market") or {}).get("live", {}).get("lad_mu"),
            "drift_open": drift_open,
            "drift_60m": drift_60m,
            "quote_age_min": float((lg["tip"] - q["_obs"]).total_seconds() / 60.0),
            "market_slug": str(q.get("market_slug") or ""),
        }
        counts["pm_spread"] += 1
    return counts


def build_cache() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ml_cache = pickle.loads(ML_V13_CACHE.read_bytes())
    rows: list[dict[str, Any]] = ml_cache["rows"]

    player_art = json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8"))
    v10_c = player_art["coefficients"]["avail"]["margin"]
    v10_ex_c = player_art["coefficients"]["exavail"]["margin"]

    # Attach exact linear player-v10 margin baselines on every row
    for r in rows:
        p = r["pure"]
        b2b_diff = float(p["b2b_a"] - p["b2b_h"])
        r["v10_avail_m"] = float(
            v10_c["home_court"] + v10_c["strength_diff"] * p["m_v10"] + v10_c["b2b_diff"] * b2b_diff
        )
        r["v10_exavail_m"] = float(
            v10_ex_c["home_court"]
            + v10_ex_c["strength_diff"] * p["m_exavail"]
            + v10_ex_c["b2b_diff"] * b2b_diff
        )

    counts = _attach_s27_spread_quotes(rows)
    payload = {"rows": rows, "s27_counts": counts}
    with CACHE_PATH.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved spread_v13 cache -> {CACHE_PATH} ({len(rows)} rows, s27={counts})", flush=True)
    return payload


if __name__ == "__main__":
    build_cache()
