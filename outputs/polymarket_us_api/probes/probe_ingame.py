"""Operator-authorised read-only check: full-book stream volume on games already under way."""

import asyncio
import json
import time
from datetime import UTC, datetime

import httpx
import websockets

from model_prediction.data_sources.polymarket_execute import PolymarketExecutor
from model_prediction.domain import parse_utc

GATEWAY = "https://gateway.polymarket.us"
SECONDS = 60


def live_slugs(limit: int = 200) -> tuple[list[str], list[str]]:
    slugs, games = [], []
    with httpx.Client(timeout=30) as c:
        r = c.get(
            f"{GATEWAY}/v2/leagues/nba/events", params={"limit": 50, "section": "general", "type": "sport"}
        )
        r.raise_for_status()
        now = datetime.now(UTC)
        started = [
            e
            for e in r.json()["events"]
            if e.get("startTime") and 0 < (now - parse_utc(e["startTime"])).total_seconds() < 3 * 3600
        ]
        for event in started[:2]:
            time.sleep(2)
            d = c.get(f"{GATEWAY}/v1/events/slug/{event['slug']}")
            d.raise_for_status()
            open_markets = [
                m["slug"] for m in d.json()["event"]["markets"] if m.get("active") and not m.get("closed")
            ]
            slugs += open_markets[: limit // 2]
            games.append(f"{event['slug']} started {event['startTime']}")
    return slugs[:limit], games


async def main() -> None:
    slugs, games = live_slugs()
    print("games:", games, "markets:", len(slugs))
    if not slugs:
        return
    path = "/v1/ws/markets"
    headers = PolymarketExecutor(audit=None)._auth_headers("GET", path)  # type: ignore[arg-type]
    async with websockets.connect(
        "wss://api.polymarket.us" + path, additional_headers=headers, max_size=None
    ) as ws:
        for i in range(0, len(slugs), 100):
            await ws.send(
                json.dumps(
                    {
                        "subscribe": {
                            "requestId": f"g{i}",
                            "subscriptionType": "SUBSCRIPTION_TYPE_MARKET_DATA",
                            "marketSlugs": slugs[i : i + 100],
                        }
                    }
                )
            )
        start = time.perf_counter()
        count, size, heard, per_second, last, worst_gap, lags = 0, 0, set(), {}, None, 0.0, []
        closed = None
        while (left := SECONDS - (time.perf_counter() - start)) > 0:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=left)
            except asyncio.TimeoutError:
                break
            except websockets.ConnectionClosed as exc:
                closed = str(exc)
                break
            at = time.perf_counter()
            body = json.loads(raw).get("marketData")
            if not body:
                continue
            count += 1
            size += len(raw)
            per_second[int(at - start)] = per_second.get(int(at - start), 0) + 1
            if last is not None:
                worst_gap = max(worst_gap, at - last)
            last = at
            if body["marketSlug"] in heard and body.get("transactTime"):
                lags.append(
                    (datetime.now(UTC) - parse_utc(body["transactTime"][:26] + "+00:00")).total_seconds()
                )
            heard.add(body["marketSlug"])
        lags.sort()
        print(
            f"{SECONDS}s: messages {count} ({count / SECONDS:.0f}/s, peak {max(per_second.values(), default=0)}/s), "
            f"{size / SECONDS / 1024:.0f} KB/s, heard {len(heard)}/{len(slugs)}, worst gap {worst_gap:.2f}s, closed {closed}"
        )
        if lags:
            print(
                f"update lag after transactTime: median {lags[len(lags) // 2]:.2f}s p90 {lags[int(len(lags) * 0.9)]:.2f}s max {lags[-1]:.1f}s"
            )


asyncio.run(main())
