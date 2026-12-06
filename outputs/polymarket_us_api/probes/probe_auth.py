"""Read-only Polymarket US checks: connection reuse latency, private feed, fee rounding. No balances printed."""

import asyncio
import json
import statistics
import time

import httpx
import websockets

from model_prediction.data_sources.polymarket_execute import API_HOST, PolymarketExecutor

ex = PolymarketExecutor(audit=None)  # type: ignore[arg-type]
PATH = "/v1/account/balances"


def timed(fn) -> tuple[float, int]:
    t = time.perf_counter()
    r = fn(f"{API_HOST}{PATH}", headers=ex._auth_headers("GET", PATH), timeout=15)
    return (time.perf_counter() - t) * 1000, r.status_code


fresh, reused = [], []
with httpx.Client() as client:
    timed(client.get)
    for _ in range(6):
        fresh.append(timed(httpx.get))
        time.sleep(0.5)
        reused.append(timed(client.get))
        time.sleep(0.5)
for name, rows in (("new connection per call", fresh), ("reused connection", reused)):
    print(
        f"{name}: median {statistics.median(m for m, _ in rows):.0f} ms, statuses {sorted({s for _, s in rows})}"
    )


async def private() -> None:
    path = "/v1/ws/private"
    async with websockets.connect(
        "wss://api.polymarket.us" + path,
        additional_headers=ex._auth_headers("GET", path),
        max_size=None,
        open_timeout=15,
    ) as ws:
        for i, kind in enumerate(("SUBSCRIPTION_TYPE_ORDER_SNAPSHOT", "SUBSCRIPTION_TYPE_POSITION"), 1):
            await ws.send(
                json.dumps({"subscribe": {"requestId": f"p{i}", "subscriptionType": kind, "marketSlugs": []}})
            )
        end, seen = time.perf_counter() + 10, {}
        while (left := end - time.perf_counter()) > 0:
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=left))
            except asyncio.TimeoutError:
                break
            key = ",".join(sorted(k for k in msg if k not in ("requestId", "subscriptionType")))
            seen[key] = seen.get(key, 0) + 1
            if "error" in msg:
                print("error:", str(msg["error"])[:200])
        print("private feed message kinds in 10 s:", seen)


asyncio.run(private())

trade_pages, cursor, items = 0, None, []
while trade_pages < 18:
    p = ex._request("GET", "/v1/portfolio/activities" + (f"?cursor={cursor}" if cursor else ""))
    trade_pages += 1
    items += p.get("activities", [])
    cursor = p.get("nextCursor")
    if p.get("eof", True) or not cursor:
        break
    time.sleep(0.5)
diffs = []
for it in items:
    t = it.get("trade") or {}
    if not t.get("isAggressor"):
        continue
    e = t["aggressorExecution"]
    px, sh = float(e["lastPx"]["value"]), float(e["lastShares"])
    diffs.append(float(e["commissionNotionalCollected"]["value"]) - 0.0695 * sh * px * (1 - px))
print(
    f"taker fills {len(diffs)}: within 0.5c of 0.0695 formula {sum(abs(d) <= 0.0051 for d in diffs)}, "
    f"within 1c {sum(abs(d) <= 0.0101 for d in diffs)}, worst {max(map(abs, diffs)):.4f}"
)
