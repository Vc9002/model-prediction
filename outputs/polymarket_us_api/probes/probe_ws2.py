"""Read-only: full-book stream fields, and how many markets one connection carries."""

import asyncio
import json
import time

import httpx
import websockets

from model_prediction.data_sources.polymarket_execute import PolymarketExecutor

URL = "wss://api.polymarket.us/v1/ws/markets"


def slugs_for(want: int) -> list[str]:
    out: list[str] = []
    with httpx.Client(timeout=30) as c:
        offset = 0
        while len(out) < want and offset < 2500:
            r = c.get(
                "https://gateway.polymarket.us/v1/markets",
                params={
                    "limit": 500,
                    "offset": offset,
                    "active": "true",
                    "closed": "false",
                    "categories": "sports",
                },
            )
            r.raise_for_status()
            rows = r.json()["markets"]
            if not rows:
                break
            out += [m["slug"] for m in rows if m.get("bestAskQuote")]
            offset += 500
            time.sleep(1.0)
    return out[:want]


async def run(label, sub_type, slugs, seconds):
    ex = PolymarketExecutor(audit=None)  # type: ignore[arg-type]
    async with websockets.connect(
        URL, additional_headers=ex._auth_headers("GET", "/v1/ws/markets"), max_size=None, open_timeout=15
    ) as ws:
        sent = time.perf_counter()
        for i in range(0, len(slugs), 100):
            await ws.send(
                json.dumps(
                    {
                        "subscribe": {
                            "requestId": f"{label}-{i}",
                            "subscriptionType": sub_type,
                            "marketSlugs": slugs[i : i + 100],
                        }
                    }
                )
            )
        heard, first, n, size, errors, sample = set(), {}, 0, 0, [], None
        while (left := seconds - (time.perf_counter() - sent)) > 0:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=left)
            except asyncio.TimeoutError:
                break
            except websockets.ConnectionClosed as exc:
                errors.append(f"closed {exc}")
                break
            n += 1
            size += len(raw)
            msg = json.loads(raw)
            body = msg.get("marketData") or msg.get("marketDataLite")
            if body:
                heard.add(body["marketSlug"])
                first.setdefault(body["marketSlug"], time.perf_counter() - sent)
                sample = sample or body
            elif "heartbeat" not in msg:
                errors.append(raw[:200])
        print(
            f"{label}: asked {len(slugs)} heard {len(heard)} msgs {n} bytes {size} "
            f"all-by {max(first.values(), default=0):.2f}s errors {errors[:3]} ({len(errors)})"
        )
        return sample


async def main():
    slugs = slugs_for(1000)
    s = await run("full", "SUBSCRIPTION_TYPE_MARKET_DATA", slugs[:100], 12)
    if s:
        print("full-book keys:", sorted(s))
        print(
            "transactTime:",
            s.get("transactTime"),
            "bid levels",
            len(s.get("bids", [])),
            "offer levels",
            len(s.get("offers", [])),
        )
        print("top offer:", (s.get("offers") or [None])[0])
    await asyncio.sleep(2)
    await run("lite", "SUBSCRIPTION_TYPE_MARKET_DATA_LITE", slugs, 20)


asyncio.run(main())
