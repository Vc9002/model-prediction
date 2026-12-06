"""Compare bulk-list, /bbo, /book and event-detail quotes on near-even markets."""

import time
from datetime import datetime, timezone

import httpx

BASE = "https://gateway.polymarket.us"


def q(x):
    return float(x["value"]) if isinstance(x, dict) and x.get("value") is not None else None


with httpx.Client(timeout=30) as c:
    picked = []
    for league in ("nba", "cbb", "nfl"):
        r = c.get(
            BASE + f"/v2/leagues/{league}/events",
            params={"limit": 100, "section": "general", "type": "sport"},
        )
        if r.status_code != 200:
            print(league, r.status_code)
            continue
        now = datetime.now(timezone.utc)
        upcoming = sorted(
            (
                e
                for e in r.json().get("events", [])
                if e.get("startTime") and datetime.fromisoformat(e["startTime"].replace("Z", "+00:00")) > now
            ),
            key=lambda e: e["startTime"],
        )
        if not upcoming:
            continue
        e = upcoming[0]
        d = c.get(BASE + f"/v1/events/slug/{e['slug']}")
        markets = d.json()["event"]["markets"]
        near = [
            m
            for m in markets
            if m.get("active")
            and not m.get("closed")
            and q(m.get("bestAskQuote")) is not None
            and 0.35 <= q(m.get("bestAskQuote")) <= 0.65
        ]
        near.sort(key=lambda m: abs(q(m["bestAskQuote"]) - 0.5))
        print(
            f"{league}: {e['slug']} start {e['startTime']} near-even markets {len(near)} detail age={d.headers.get('Age')}"
        )
        picked += [
            (m["slug"], q(m.get("bestBidQuote")), q(m.get("bestAskQuote")), d.headers.get("Age"))
            for m in near[:4]
        ]
        time.sleep(0.5)

    r = c.get(BASE + "/v1/markets", params=[("slug", p[0]) for p in picked] + [("limit", len(picked))])
    rows = {x["slug"]: x for x in r.json()["markets"]}
    list_at = datetime.now(timezone.utc)
    print(
        f"list age={r.headers.get('Age')} cf={r.headers.get('cf-cache-status')} slugs match: {set(rows) == {p[0] for p in picked}} at {list_at:%H:%M:%S}"
    )
    for slug, dbid, dask, dage in picked:
        b = c.get(BASE + f"/v1/markets/{slug}/book")
        book = b.json()["marketData"]
        bids = book.get("bids", [])
        offers = book.get("offers", [])
        top = lambda side, fn: fn(side, key=lambda lv: float(lv["px"]["value"])) if side else None
        bb, ba = top(bids, max), top(offers, min)
        bbo = c.get(BASE + f"/v1/markets/{slug}/bbo")
        bd = bbo.json()["marketData"]
        row = rows.get(slug, {})
        print(slug)
        print(f"  detail {dbid}/{dask} (age {dage})")
        print(
            f"  list   {q(row.get('bestBidQuote'))}/{q(row.get('bestAskQuote'))} updatedAt {row.get('updatedAt')}"
        )
        print(
            f"  bbo    {q(bd.get('bestBid'))}/{q(bd.get('bestAsk'))} (age {bbo.headers.get('Age')}) extra keys {sorted(set(bd) - {'bestBid', 'bestAsk', 'marketSlug', 'state'})[:8]}"
        )
        print(
            f"  book   {bb and bb['px']['value']}x{bb and bb.get('qty')} / {ba and ba['px']['value']}x{ba and ba.get('qty')} transactTime {book.get('transactTime')} (age {b.headers.get('Age')})"
        )
        time.sleep(0.6)
