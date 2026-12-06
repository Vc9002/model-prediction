"""How many named markets can one GET /v1/markets return, and how fresh is it?"""

import time

import httpx

BASE = "https://gateway.polymarket.us"

with httpx.Client(timeout=30) as c:
    events = c.get(
        BASE + "/v2/leagues/nba/events", params={"limit": 5, "section": "general", "type": "sport"}
    ).json()["events"]
    slugs: list[str] = []
    for e in events[:2]:
        detail = c.get(BASE + f"/v1/events/slug/{e['slug']}").json()["event"]
        slugs += [m["slug"] for m in detail["markets"] if m.get("active") and not m.get("closed")]
        time.sleep(0.3)
    print("candidate slugs:", len(slugs))
    for n in (20, 50, 100, 200, 400):
        if n > len(slugs):
            break
        for extra in ({}, {"limit": n}):
            params = [("slug", s) for s in slugs[:n]] + list(extra.items())
            start = time.perf_counter()
            r = c.get(BASE + "/v1/markets", params=params)
            ms = (time.perf_counter() - start) * 1000
            rows = r.json().get("markets", []) if r.status_code == 200 else []
            two_sided = sum(1 for x in rows if x.get("bestBidQuote") and x.get("bestAskQuote"))
            print(
                f"asked {n:3d} {extra} -> {r.status_code} rows {len(rows):3d} two-sided {two_sided:3d} "
                f"{ms:5.0f}ms {len(r.content)}B url {len(str(r.request.url))} age={r.headers.get('Age')}"
            )
            if r.status_code != 200:
                print("  ", r.text[:200])
            time.sleep(0.5)
