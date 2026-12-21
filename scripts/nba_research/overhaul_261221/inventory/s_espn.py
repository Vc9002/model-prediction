"""Inventory C (ESPN line archive) and D (teamrankings movement stamps inside it). Read-only, one streamed pass.

Run: PYTHONPATH="src;." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/overhaul_261221/inventory/s_espn.py
"""

from __future__ import annotations

import collections
import copy
import json
import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, SealedCounter, is_sealed, parse_utc, season_of_tip, write_part

SAMPLE_SEASONS = {"2016-17": "early", "2021-22": "middle", "2025-26": "late"}
SELECTED_FIELDS = {
    "open_spread": "open_home_spread_books",
    "open_total": "open_total_books",
    "close_spread": "close_home_spread",
    "close_total": "close_total",
    "close_moneyline_devig_home": "close_ml_devig_home",
}


def trimmed(rec):
    """Raw record with teamrankings movement lists cut to 2 items so the sample stays readable."""
    out = copy.deepcopy(rec)
    for k in list(out.keys()):
        if k.startswith("tr_") and k.endswith("_movement") and isinstance(out[k], list):
            out[k] = out[k][:2] + ([f"...{len(out[k]) - 2} more"] if len(out[k]) > 2 else [])
    return out


def main():
    path = ROOT / "data/research/nba_v10/espn_odds/espn_lines.jsonl"
    keys = collections.Counter()
    providers = collections.Counter()
    provider_ids = collections.Counter()
    season_type = collections.Counter()
    tr_keys = collections.Counter()
    tr_status = collections.Counter()
    sc = SealedCounter()
    samples = {}
    n = 0
    bad_ts = 0
    shifted_or_unverified = collections.Counter()
    tip_min = tip_max = None
    fetch_min = fetch_max = None
    tr_items_seen = collections.Counter()
    t60 = {
        m: collections.defaultdict(
            lambda: {"events": 0, "stamped_any": 0, "stamped_T60": 0, "stamped_T60_priced": 0}
        )
        for m in ("spread", "total")
    }
    for line in path.open(encoding="utf-8"):
        rec = json.loads(line)
        n += 1
        keys.update(rec.keys())
        tip = parse_utc(rec.get("event_start_utc"))
        if tip is None:
            bad_ts += 1
            season = "UNPARSED"
        else:
            season = season_of_tip(tip)
        sealed = is_sealed(tip)
        sc.add(season, sealed)
        if tip is not None:
            tip_min = tip if tip_min is None or tip < tip_min else tip_min
            tip_max = tip if tip_max is None or tip > tip_max else tip_max
        fa = parse_utc(rec.get("fetched_at_utc"))
        if fa is not None:
            fetch_min = fa if fetch_min is None or fa < fetch_min else fetch_min
            fetch_max = fa if fetch_max is None or fa > fetch_max else fetch_max
        season_type[rec.get("season_type")] += 1
        for p in rec.get("providers") or []:
            providers[p.get("provider_name")] += 1
            provider_ids[(p.get("provider_id"), p.get("provider_name"))] += 1
        tr_status[(rec.get("tr_spread_movement_status"), rec.get("tr_total_movement_status"))] += 1
        for k in rec:
            if k.startswith("tr_"):
                tr_keys[k] += 1
        if season in SAMPLE_SEASONS.values():
            pass
        if season in SAMPLE_SEASONS and season not in samples:
            samples[season] = trimmed(rec)
        sel = rec.get("selected") or {}
        if not sealed and tip is not None:
            for field, src in SELECTED_FIELDS.items():
                sc.add(season, False, field, 0 if sel.get(src) is None else 1)
            sc.add(season, False, "http_200", 1 if rec.get("http_status") == 200 else 0)
            for market, field in (("spread", "tr_spread_movement"), ("total", "tr_total_movement")):
                items = rec.get(field) or []
                tr_items_seen[(season, market)] += len(items)
                entry = t60[market][season]
                entry["events"] += 1
                stamps = []
                for it in items:
                    if it.get("line_date_utc") is None:
                        shifted_or_unverified[(season, market, "unverified_clock")] += 1
                    st = parse_utc(it.get("line_date_utc")) if it.get("line_date_utc") else None
                    priced = (
                        it.get("home_implied") is not None or it.get("away_implied") is not None
                        if market == "spread"
                        else (it.get("over_implied") is not None or it.get("under_implied") is not None)
                    )
                    stamps.append((st, priced))
                if any(s is not None for s, _ in stamps):
                    entry["stamped_any"] += 1
                good = [p for s, p in stamps if s is not None and tip - s >= timedelta(minutes=60)]
                if good:
                    entry["stamped_T60"] += 1
                    if any(good):
                        entry["stamped_T60_priced"] += 1
        elif sealed:
            pass  # counted only, no values read into any statistic

    out = {
        "file": str(path),
        "rows": n,
        "keys": dict(keys),
        "unparsed_event_start": bad_ts,
        "tip_range_utc": [tip_min.isoformat() if tip_min else None, tip_max.isoformat() if tip_max else None],
        "fetched_range_utc": [
            fetch_min.isoformat() if fetch_min else None,
            fetch_max.isoformat() if fetch_max else None,
        ],
        "season_type_counts": dict(season_type),
        "provider_name_counts_all_records": dict(providers.most_common()),
        "provider_id_name_pairs": {f"{k[0]}|{k[1]}": v for k, v in provider_ids.most_common(30)},
        "tr_status_pairs_spread_total": {f"{k[0]}|{k[1]}": v for k, v in tr_status.items()},
        "tr_keys_counts": dict(tr_keys),
        "unverified_clock_items": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in shifted_or_unverified.items()},
        "t60_by_season": {m: {s: dict(v) for s, v in sorted(d.items())} for m, d in t60.items()},
        "per_season": sc.dump(),
        "samples_trimmed": samples,
        "samples_season_role": SAMPLE_SEASONS,
    }
    write_part("C_D_espn_lines", out)
    print("rows", n, "tip", out["tip_range_utc"])


if __name__ == "__main__":
    main()
