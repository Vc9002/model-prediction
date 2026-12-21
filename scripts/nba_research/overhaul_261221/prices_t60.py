"""Reduce the collected Polymarket fills to one 60-minute quote per contract. Prices only.

Input is the raw file from `fetch_intl_prices.py` (about 65 MB, kept outside the repo). Output is one
small row per game in `outputs/nba/overhaul_261221/t60_polymarket.jsonl`. No score is read here.

Decision time T is one hour before the earlier of the ESPN tip and the venue's own start time, so a
game that one of the two sources has at the wrong hour can only make the price older, never later.

The price of a contract is the average of the newest fill on its ask side and the newest on its bid
side at or before T. If one of them is more than 60 minutes older than the other, the newer one is
used alone. Each quote is stored as [x, p, newest fill age, other side's age or null, fills in the last
hour], ages in minutes, where p is

* `ml`     P(home wins), x = 0
* `spread` P(home margin > x)
* `total`  P(total points > x)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.nba_research.overhaul_261221.data import LEAD_SECONDS, PM_TABLE, parse

MAX_SIDE_GAP_MIN = 60.0
MAX_START_GAP_SECONDS = 12 * 3600  # further apart than this and the event is a different game
# The venue's own `line` field lost its minus sign until late 2025, so the title is the only safe source.
TITLE_LINE = re.compile(r"\(([-+]?\d+(?:\.\d+)?)\)\s*$")


def first_outcome_price(fill: list[Any]) -> float:
    """Price of outcome 0 implied by a fill on either outcome."""
    return float(fill[2]) if fill[1] == 0 else 1.0 - float(fill[2])


def quote_at(fills: list[list[Any]], decision_ts: float) -> dict[str, Any] | None:
    """Price of outcome 0 from the newest fill on each side at or before `decision_ts`."""
    known = sorted((f for f in fills if f[0] <= decision_ts and 0 < f[2] < 1), key=lambda f: -f[0])
    if not known:
        return None
    # Buying outcome 0 or selling outcome 1 both lift outcome 0's ask; the reverse hits its bid.
    ask = next((f for f in known if (f[1] == 0) == (f[4] == "BUY")), None)
    bid = next((f for f in known if (f[1] == 0) != (f[4] == "BUY")), None)
    sides = sorted((f for f in (ask, bid) if f is not None), key=lambda f: -f[0])
    ages = [(decision_ts - f[0]) / 60 for f in sides]
    use = sides if len(sides) == 2 and ages[1] - ages[0] <= MAX_SIDE_GAP_MIN else sides[:1]
    return {
        "p": sum(first_outcome_price(f) for f in use) / len(use),
        "age": ages[0],
        "other_age": ages[1] if len(use) == 2 else None,
        "n60": sum(1 for f in known if decision_ts - f[0] <= 3600),
    }


def oriented(market: dict[str, Any], home: str, away: str) -> tuple[str, float, int] | None:
    """(kind, x, sign): sign is +1 when outcome 0 wins if the home margin (or total) exceeds x."""
    first, second = market["outcomes"]
    line = market["line"]
    if first == "Over" and line is not None:
        return "total", float(line), 1
    home_first = home.endswith(first) or away.endswith(second)
    away_first = away.endswith(first) or home.endswith(second)
    if home_first == away_first:
        return None
    if line is None:  # the 2024-25 Thunder moneylines were filed as totals: "Th-under"
        return "ml", 0.0, 1 if home_first else -1
    title = TITLE_LINE.search(market["question"])
    if title is None or abs(float(title[1])) != abs(float(line)):
        return None
    # "Spread: X (l)": X covers when its margin is above -l.
    signed = float(title[1])
    return ("spread", -signed, 1) if home_first else ("spread", signed, -1)


def reduce_game(record: dict[str, Any]) -> dict[str, Any] | None:
    tip = parse(record["tip"]).timestamp()
    starts = {parse(m["game_start"]).timestamp() for m in record["markets"] if m.get("game_start")}
    if any(abs(s - tip) > MAX_START_GAP_SECONDS for s in starts):
        return None
    decision = min([tip, *starts]) - LEAD_SECONDS
    quotes: dict[str, list[list[Any]]] = {"ml": [], "spread": [], "total": []}
    for market in record["markets"]:
        side = oriented(market, record["home"], record["away"])
        quote = quote_at(market["fills"], decision)
        if side is None or quote is None:
            continue
        kind, x, sign = side
        p = quote["p"] if sign > 0 else 1.0 - quote["p"]
        other = None if quote["other_age"] is None else round(quote["other_age"], 1)
        quotes[kind].append([x, round(p, 4), round(quote["age"], 1), other, quote["n60"]])
    return {
        "event_id": str(record["event_id"]),
        "decision_utc": datetime.fromtimestamp(decision, UTC).isoformat(),
        **{kind: sorted(rows) for kind, rows in quotes.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fills", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PM_TABLE)
    args = parser.parse_args()
    records: dict[str, dict[str, Any]] = {}
    with args.fills.open(encoding="utf-8") as handle:
        for text in handle:
            record = json.loads(text)
            if record["status"] == "ok":
                records[str(record["event_id"])] = record
    counts: Counter[str] = Counter()
    with args.out.open("w", encoding="utf-8", newline="\n") as out:
        for record in sorted(records.values(), key=lambda r: (r["tip"], str(r["event_id"]))):
            row = reduce_game(record)
            if row is None:
                counts["start time too far from tip"] += 1
                continue
            counts["games"] += 1
            for kind in ("ml", "spread", "total"):
                counts[f"with {kind}"] += bool(row[kind])
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(dict(counts))


if __name__ == "__main__":
    main()
