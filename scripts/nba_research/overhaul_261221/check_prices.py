"""Prices-only check of the trade-to-price rule (plan section 5). No score is read.

For the 151 games of 2026-10-21 to 11-21 whose one-minute mid prices are on disk, compare the price
built from trades by `prices_t60.py` with the mid price standing at the same decision time, contract by
contract, then compare ways of turning a game's quotes into one margin and one total centre.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

from scripts.nba_research.overhaul_261221.data import PM_TABLE, REPO
from scripts.nba_research.overhaul_261221.prices_t60 import oriented, quote_at

INTL = REPO / "data/research/nba_v10/polymarket_intl"
MAX_MID_AGE_SECONDS = 600
KINDS = {"moneyline": "ml", "spreads": "spread", "totals": "total"}
NORMAL = NormalDist()


def history_index() -> dict[str, list[Path]]:
    """Price-history files by the token prefix that starts their name; one listing of a large folder."""
    index: dict[str, list[Path]] = defaultdict(list)
    for path in (INTL / "history").iterdir():
        index[path.name[:40]].append(path)
    return index


def mids_at(
    event: dict[str, Any], home: str, away: str, decision: float, files: dict[str, list[Path]]
) -> dict[tuple[str, float], float]:
    """{(kind, x): P(home margin or total > x)} from the last one-minute mid at or before `decision`."""
    out: dict[tuple[str, float], float] = {}
    for market in event["markets"]:
        if market.get("sportsMarketType") not in KINDS:
            continue
        token = json.loads(market["clobTokenIds"])[0]
        side = oriented(
            {
                "outcomes": json.loads(market["outcomes"]),
                "line": None if market["sportsMarketType"] == "moneyline" else market.get("line"),
                "question": market["question"],
            },
            home,
            away,
        )
        if side is None:
            continue
        points: list[dict[str, float]] = []
        for path in files.get(token[:40], []):
            payload = json.loads(path.read_text(encoding="utf-8"))
            points += payload["history"] if isinstance(payload, dict) else payload
        known = [q for q in points if q["t"] <= decision]
        if not known:
            continue
        last = max(known, key=lambda q: q["t"])
        if decision - last["t"] > MAX_MID_AGE_SECONDS:
            continue
        kind, x, sign = side
        out[(kind, x)] = float(last["p"]) if sign > 0 else 1.0 - float(last["p"])
    return out


def rms(values: list[float]) -> float:
    return math.sqrt(float(np.mean(np.square(values)))) if values else math.nan


def centres(quotes: dict[float, tuple[float, float]], sigma: float) -> tuple[list[float], list[float]]:
    """Implied centres and draft weights for the rungs priced 15% to 85%. `quotes`: x -> (p, age)."""
    use = [(x, p, age) for x, (p, age) in quotes.items() if 0.15 <= p <= 0.85]
    mu = [x + sigma * NORMAL.inv_cdf(p) for x, p, _ in use]
    weight = [(1 / (1 + age / 30)) * p * (1 - p) / 0.25 for _, p, age in use]
    return mu, weight


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fills", type=Path, required=True)
    args = parser.parse_args()
    raw: dict[str, dict[str, Any]] = {}
    with args.fills.open(encoding="utf-8") as handle:
        for text in handle:
            if '"status":"ok"' in text.replace(" ", ""):
                r = json.loads(text)
                if r["tip"] >= "2026-10-20":
                    raw[r["slug"]] = r
    table = {r["event_id"]: r for r in map(json.loads, PM_TABLE.open(encoding="utf-8"))}
    gaps: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    newest: dict[str, list[float]] = defaultdict(list)
    game_rows: list[dict[str, Any]] = []
    files = history_index()
    for path in sorted((INTL / "events").glob("*.json")):
        event = json.loads(path.read_text(encoding="utf-8"))
        event = event[0] if isinstance(event, list) else event
        record = raw.get(event["slug"])
        if record is None:
            continue
        row = table[str(record["event_id"])]
        decision = datetime.fromisoformat(row["decision_utc"]).timestamp()
        mids = mids_at(event, record["home"], record["away"], decision, files)
        fills: dict[str, dict[float, tuple[float, float]]] = {
            k: {q[0]: (q[1], q[2]) for q in row[k]} for k in ("ml", "spread", "total")
        }
        for (kind, x), mid in mids.items():
            if x in fills[kind] and 0.15 <= mid <= 0.85:
                p, age = fills[kind][x]
                gaps[kind].append((p - mid, age, mid, x))
        for market in record["markets"]:
            side = oriented(market, record["home"], record["away"])
            if side is None or side[:2] not in mids or not 0.15 <= mids[side[:2]] <= 0.85:
                continue
            quote = quote_at([f for f in market["fills"] if f[0] <= decision][:1], decision)
            if quote:
                p = quote["p"] if side[2] > 0 else 1 - quote["p"]
                newest[side[0]].append(p - mids[side[:2]])
        game_rows.append(
            {
                "mids": {k: {x: (p, 0.0) for (kk, x), p in mids.items() if kk == k} for k in fills},
                "fills": fills,
            }
        )
    print("games", len(game_rows))
    print("\ncontract by contract, price gap to the mid in cents (mid 15-85%)")
    for kind, rows in gaps.items():
        g = np.array(rows)
        print(
            f"  {kind:7s} n {len(g):4d}  rms {100 * rms(list(g[:, 0])):.2f}  mean {100 * g[:, 0].mean():+.2f}"
            f"  | newest fill alone rms {100 * rms(newest[kind]):.2f}"
        )
        for low, high in ((0, 10), (10, 30), (30, 60), (60, 180), (180, 1e9)):
            part = g[(g[:, 1] >= low) & (g[:, 1] < high)]
            if len(part) >= 10:
                print(
                    f"      age {low:3.0f}-{high:<6.0f} n {len(part):4d} rms {100 * rms(list(part[:, 0])):.2f}"
                )

    for kind, sigma, ml_sigma in (("spread", 13.2, 12.48), ("total", 18.0, math.nan)):
        print(f"\n{kind}: distance in points from the centre of the mids (weighted rungs)")
        out: dict[str, list[float]] = defaultdict(list)
        for g in game_rows:
            mu, w = centres(g["mids"][kind], sigma)
            if len(mu) < 2:
                continue
            target = float(np.average(mu, weights=w))
            f_mu, f_w = centres(g["fills"][kind], sigma)
            if kind == "spread" and g["mids"]["ml"]:
                out["mids: moneyline alone"].append(
                    ml_sigma * NORMAL.inv_cdf(g["mids"]["ml"][0.0][0]) - target
                )
            if f_mu:
                out["fills: nearest rung to 50%"].append(
                    min(
                        (
                            (abs(p - 0.5), x + sigma * NORMAL.inv_cdf(p))
                            for x, (p, _) in g["fills"][kind].items()
                        )
                    )[1]
                    - target
                )
                rung = float(np.average(f_mu, weights=f_w))
                out["fills: weighted rungs"].append(rung - target)
                out["fills: newest rung"].append(f_mu[int(np.argmax(f_w))] - target)
                if kind == "spread" and g["fills"]["ml"]:
                    p, age = g["fills"]["ml"][0.0]
                    ml = ml_sigma * NORMAL.inv_cdf(p)
                    out["fills: moneyline alone"].append(ml - target)
                    out["fills: half and half"].append(0.5 * (ml + rung) - target)
                    for share in (0.5, 1.0, 2.0):
                        w_ml = share * (1 / (1 + age / 30))
                        total = sum(f_w)
                        out[f"fills: rungs + moneyline weight {share}"].append(
                            (rung * total + ml * w_ml) / (total + w_ml) - target
                        )
        for name, values in out.items():
            print(f"  {name:38s} n {len(values):3d} rms {rms(values):.3f} mean {np.mean(values):+.3f}")


if __name__ == "__main__":
    main()
