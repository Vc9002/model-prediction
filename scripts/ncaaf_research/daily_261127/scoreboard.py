"""quick-261127-daily-ncaaf: READ-ONLY forward scoreboard for the pinned NCAAF daily rules. Not scheduled.

Run (any time after games settle):  ``.venv\\Scripts\\python scripts\\ncaaf_research\\daily_261127\\scoreboard.py``
Add ``--dry`` to print without appending.

What it does, each run:
* builds the all-model first-sighting keys with verified Polymarket asks (the same code as ``daily.py build``)
  for Eastern game days AFTER the frozen read set (after 2026-11-26), read-only on the runtime ledger and
  snapshots;
* prices each key with what is trackable from live ledger rows, point-in-time (latest row created at or before
  the quote + 15 min): v7.1 = the served ``cfb-structural-v7.1`` Flat rows (the research v7.1 reproduces them within
  1.8e-6); S = the Main-tier champion's rows for the event;
* scores the pinned rules (``pinned_rules_261127.json``, both sizings) and two fixed comparators (served as served
  on the Main and Flat tiers with stored units; the buyer's NCAAF gate on S) on games final in the local finals
  file (``data/processed/ncaaf/games.jsonl``);
* appends one line per (day, rule, sizing) to ``outputs/ncaaf/daily_scoreboard_261127.jsonl`` for days whose
  keyed games are ALL final and that are not already in the file. Nothing is re-tuned; nothing else is written.

The pinned rule (C|moneyline|e0.00|35-65|game) needs only v7.1's moneyline probability, so it is fully trackable.
Rules on C's spread (V6) or total (V7 head) would need the research rows and are not tracked here.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import daily as dl
import daily_core as dc

fc, nc, pnl, cmp = dl.fc, dl.nc, dl.pnl, dl.cmp
SCOREBOARD = dl.REPO / "outputs" / "ncaaf" / "daily_scoreboard_261127.jsonl"
FROZEN_LAST_DAY = "2026-11-26"
V71 = "cfb-structural-v7.1"


def ledger_rows(db: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str], dict[str, float]]:
    import sqlite3

    conn = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        rows = conn.execute(
            "SELECT model_id, event_id, market_type, selection, line, model_probability, created_at_utc, "
            "ledger_tier, pick_id, units FROM ledger_records WHERE sport = 'ncaaf' AND created_at_utc >= ?",
            ("2026-11-20",),
        ).fetchall()
    finally:
        conn.close()
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    champ: dict[str, tuple[str, str]] = {}
    units: dict[str, float] = {}
    for m, e, mt, sel, line, p, ts, tier, pid, u in rows:
        e = str(e)
        if u is not None:
            units[pid] = float(u)
        if tier == "main" and (e not in champ or str(ts) < champ[e][1]):
            champ[e] = (m, str(ts))
        if p is None:
            continue
        mt = str(mt).lower()
        by_event[e].append(
            {
                "model": m,
                "market": mt,
                "sel": str(sel).lower(),
                "line": None if line is None or mt == "moneyline" else float(line),
                "p": float(p),
                "created": str(ts),
            }
        )
    return by_event, {e: v[0] for e, v in champ.items()}, units


def prob_at(rows: Sequence[Mapping[str, Any]], model: str, k: Mapping[str, Any]) -> float | None:
    """Latest ``model`` row at or before quote + 15 min for the key's contract (or its complement)."""
    limit = dl._t(k["created_at_utc"]) + timedelta(minutes=dl.SERVED_TOL_MIN)
    mk, sel, line = k["market"], k["sel"], k["cline"]
    best = None
    for r in rows:
        if r["model"] != model or r["market"] != mk or dl._t(r["created"]) > limit:
            continue
        if mk == "moneyline":
            p = r["p"] if r["sel"] == sel else (1 - r["p"] if r["sel"] == dl.OTHER[sel] else None)
        elif r["sel"] == sel and r["line"] == line:
            p = r["p"]
        elif r["sel"] == dl.OTHER[sel] and r["line"] == (-line if mk == "spread" else line):
            p = 1 - r["p"]
        else:
            p = None
        if p is not None and (best is None or r["created"] > best[0]):
            best = (r["created"], p)
    return None if best is None else best[1]


def finals() -> dict[str, dict[str, float]]:
    out = {}
    for g in fc._jsonl(fc.SCORES):
        st = str(g.get("status") or g.get("state") or "").lower()
        hs, as_ = g.get("home_score"), g.get("away_score")
        if st == "completed" and hs is not None and as_ is not None:
            out[str(g["event_id"])] = {"margin": float(hs) - float(as_), "total": float(hs) + float(as_)}
    return out


def build_keys() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rp = fc.runtime_paths()
    db = rp.ledgers_db
    led = fc.first_sightings(db)
    fc.recover_asks(led, Path(rp.runtime_root))
    by_event, champ, units = ledger_rows(db)
    frozen = {k["event_id"] for k in dl.load_keys()}
    keys = []
    for k in pnl.key_rows(cmp._Shim(led), per_model=False):
        e = str(k["event_id"])
        if k["date"] <= FROZEN_LAST_DAY or e in frozen:
            continue
        ask = float(k["ask"])
        rows = by_event.get(e, [])
        keys.append(
            {
                "key": k["key"],
                "event_id": e,
                "market": k["market"],
                "sel": k["sel"],
                "cline": k["cline"],
                "ask": ask,
                "hurdle": ask + dc.fee(ask),
                "quote_utc": k["created_at_utc"],
                "date": k["date"],
                "week": k["week"],
                "p": {
                    "R": prob_at(rows, V71, k),
                    "C": prob_at(rows, V71, k) if k["market"] == "moneyline" else None,
                    "S": prob_at(rows, champ[e], k) if e in champ else None,
                },
            }
        )
    served = {}
    for k in pnl.key_rows(cmp._Shim(led), per_model=True):
        e = str(k["event_id"])
        if k["date"] <= FROZEN_LAST_DAY or e in frozen or champ.get(e) != k["model_id"]:
            continue
        g = (k["ledger_tier"], k["model_id"], e, k["market"])
        if g in served and served[g]["quote_utc"] <= k["created_at_utc"]:
            continue
        served[g] = {
            "key": k["key"],
            "contract_key": f"{e}|{k['market']}|{k['sel']}",
            "tier": k["ledger_tier"],
            "model": k["model_id"],
            "event_id": e,
            "market": k["market"],
            "sel": k["sel"],
            "cline": k["cline"],
            "ask": float(k["ask"]),
            "quote_utc": k["created_at_utc"],
            "date": k["date"],
            "week": k["week"],
            "ledger_units": units.get(k["pick_id"]),
        }
    return keys, sorted(served.values(), key=lambda x: (x["quote_utc"], x["key"]))


def complete_days(keys: Sequence[Mapping[str, Any]], done: Mapping[str, Any], today: str) -> list[str]:
    by: dict[str, set[str]] = defaultdict(set)
    for k in keys:
        by[k["date"]].add(k["event_id"])
    return sorted(d for d, ev in by.items() if d < today and all(e in done for e in ev))


def main(argv: Sequence[str] | None = None) -> int:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry", action="store_true", help="print, do not append")
    args = ap.parse_args(argv)
    pin = json.loads(dl.PINNED.read_text(encoding="utf-8"))
    if not dl.pinned_sha_ok():
        print("pinned rules do not verify", file=sys.stderr)
        return 2
    today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    keys, served = build_keys()
    done = finals()
    days = complete_days(keys, done, today)
    have = set()
    if SCOREBOARD.is_file():
        for line in SCOREBOARD.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                have.add((r["date"], r["rule"], r["sizing"]))
    won = dl.won_map([k for k in keys if k["date"] in set(days)], done)
    won_c = dl.served_won([s for s in served if s["date"] in set(days)], done)
    out = []
    for sizing in dc.SIZINGS:
        rules = {f"pinned:{pin['pinned'][sizing]['rule_id']}": pin["pinned"][sizing]["rule"]}
        for name, rule in rules.items():
            _bets, series = dl.eval_rule([k for k in keys if k["date"] in set(days)], rule, sizing, won, days)
            out += [{**s, "rule": name, "sizing": sizing} for s in series]
        bb = dc.settle(dc.size_buyer(dc.buyer_bets([k for k in keys if k["date"] in set(days)]), sizing), won)
        out += [{**s, "rule": "buyer_gate", "sizing": sizing} for s in dc.daily_series(bb, days)]
        for tier in ("main", "flat"):
            b = dl.served_bets([s for s in served if s["date"] in set(days)], tier, sizing, won_c)
            out += [
                {**s, "rule": f"served_as_served_{tier}", "sizing": sizing} for s in dc.daily_series(b, days)
            ]
    new = [
        {**r, "scored_utc": dl.fw.now_iso(), "pinned_sha256": nc.canonical_sha256(pin)}
        for r in out
        if (r["date"], r["rule"], r["sizing"]) not in have
    ]
    cov = defaultdict(lambda: defaultdict(int))
    for k in keys:
        cov[k["date"]]["keys"] += 1
        for m in ("R", "S"):
            cov[k["date"]][f"p_{m}"] += k["p"][m] is not None
        cov[k["date"]]["final"] += k["event_id"] in done
    summary = {
        "coverage": {d: dict(c) for d, c in sorted(cov.items())},
        "complete_new_days": sorted({r["date"] for r in new}),
    }
    print(json.dumps(summary | {"lines": len(new)}, indent=1))
    for r in new:
        print(json.dumps({k: r[k] for k in ("date", "rule", "sizing", "bets", "staked", "pnl")}))
    if not args.dry and new:
        SCOREBOARD.parent.mkdir(parents=True, exist_ok=True)
        with SCOREBOARD.open("a", encoding="utf-8", newline="\n") as f:
            for r in new:
                f.write(json.dumps(r, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
