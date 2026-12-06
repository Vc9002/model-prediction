"""Read-only: does the trading API host serve public market reads? Single GETs, no ramp."""

import time

import httpx

from model_prediction.data_sources.polymarket_execute import API_HOST, PolymarketExecutor

ex = PolymarketExecutor(audit=None)  # type: ignore[arg-type]
with httpx.Client(timeout=20) as c:
    ev = c.get("https://gateway.polymarket.us/v1/events/slug/nfl-kc-lar-2026-12-03")
    print("gateway event", ev.status_code)
    slug = next(
        m["slug"]
        for m in ev.json()["event"]["markets"]
        if m.get("active") and not m.get("closed") and m.get("bestAskQuote")
    )
    for path in (f"/v1/markets/{slug}/book", f"/v1/markets/{slug}/bbo", f"/v1/market/slug/{slug}"):
        t = time.perf_counter()
        r = c.get(API_HOST + path, headers=ex._auth_headers("GET", path))
        ms = (time.perf_counter() - t) * 1000
        h = {
            k: v
            for k, v in r.headers.items()
            if k.lower() in ("age", "cache-control", "cf-cache-status", "retry-after")
        }
        ok = r.status_code == 200 and "json" in r.headers.get("content-type", "")
        body = r.json() if ok else {}
        print(
            path.split("/")[-1],
            r.status_code,
            f"{ms:.0f}ms",
            h,
            "transactTime",
            body.get("marketData", {}).get("transactTime"),
            "" if ok else r.text[:150],
        )
        time.sleep(1.0)
