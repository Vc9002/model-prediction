"""Read-only: subscribe to the markets WebSocket for ~45 s and summarise what arrives.

Credentials come from the project's own loader and are never printed.
"""

import asyncio
import json
import time
from collections import Counter

import httpx
import websockets

from model_prediction.data_sources.polymarket_execute import PolymarketExecutor

URL = "wss://api.polymarket.us/v1/ws/markets"
SECONDS = 45


def near_even_slugs() -> list[str]:
    slugs: list[str] = []
    with httpx.Client(timeout=30) as c:
        for event in ("nba-mem-det-2026-12-02", "nfl-kc-lar-2026-12-03"):
            r = c.get(f"https://gateway.polymarket.us/v1/events/slug/{event}")
            r.raise_for_status()
            markets = [
                m
                for m in r.json()["event"]["markets"]
                if m.get("active") and not m.get("closed") and m.get("bestAskQuote")
            ]
            markets.sort(key=lambda m: abs(float(m["bestAskQuote"]["value"]) - 0.5))
            slugs += [m["slug"] for m in markets[:100]]
            time.sleep(1.0)
    return slugs


async def main() -> None:
    slugs = near_even_slugs()
    executor = PolymarketExecutor(audit=None)  # type: ignore[arg-type]  # signing only
    headers = executor._auth_headers("GET", "/v1/ws/markets")
    start = time.perf_counter()
    async with websockets.connect(URL, additional_headers=headers, max_size=None, open_timeout=15) as ws:
        print(f"connected in {(time.perf_counter() - start) * 1000:.0f} ms; markets requested {len(slugs)}")
        for n, chunk in enumerate((slugs[:100], slugs[100:200]), 1):
            if chunk:
                await ws.send(
                    json.dumps(
                        {
                            "subscribe": {
                                "requestId": f"probe-{n}",
                                "subscriptionType": "SUBSCRIPTION_TYPE_MARKET_DATA_LITE",
                                "marketSlugs": chunk,
                            }
                        }
                    )
                )
        sent = time.perf_counter()
        kinds: Counter[str] = Counter()
        per_slug: Counter[str] = Counter()
        first_all = {}
        samples: dict[str, str] = {}
        total = 0
        while time.perf_counter() - sent < SECONDS:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=SECONDS - (time.perf_counter() - sent) + 0.1)
            except asyncio.TimeoutError:
                break
            total += 1
            msg = json.loads(raw)
            kind = ",".join(sorted(k for k in msg if k not in ("requestId", "subscriptionType")))
            kinds[kind] += 1
            samples.setdefault(kind, raw[:900])
            body = msg.get("marketDataLite") or msg.get("marketData") or {}
            slug = body.get("marketSlug")
            if slug:
                per_slug[slug] += 1
                first_all.setdefault(slug, time.perf_counter() - sent)
        print(f"messages {total} in {SECONDS}s; markets heard from {len(per_slug)}/{len(slugs)}")
        if first_all:
            waits = sorted(first_all.values())
            print(f"first update per market: median {waits[len(waits) // 2]:.2f}s, last {waits[-1]:.2f}s")
        print("markets with >1 update:", sum(1 for v in per_slug.values() if v > 1))
        print("message kinds:", dict(kinds))
        for kind, sample in samples.items():
            print(f"--- {kind}\n{sample}")


asyncio.run(main())
