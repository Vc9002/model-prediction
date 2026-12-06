"""Read-only: reconcile commissions on recent trades with rebate credits. GET requests only."""

import json
import time
from collections import defaultdict

from model_prediction.data_sources.polymarket_execute import PolymarketExecutor

executor = PolymarketExecutor(audit=None)  # type: ignore[arg-type]
cursor, items, pages = None, [], 0
while pages < 18:
    payload = executor._request("GET", "/v1/portfolio/activities" + (f"?cursor={cursor}" if cursor else ""))
    pages += 1
    items += payload.get("activities", [])
    cursor = payload.get("nextCursor") or payload.get("next_cursor")
    if payload.get("eof", True) or not cursor:
        break
    time.sleep(0.5)

trades = [i["trade"] for i in items if i.get("type") == "ACTIVITY_TYPE_TRADE"]
t = next(t for t in trades if t.get("isAggressor"))
ex = t.get("aggressorExecution") or {}
print("trade keys", sorted(t))
print("execution keys", sorted(ex))
print("order keys", sorted((ex.get("order") or {})))
money = {k: v for k, v in ex.items() if "ommission" in k or "fee" in k.lower() or "ebate" in k}
omoney = {
    k: v for k, v in (ex.get("order") or {}).items() if "ommission" in k or "fee" in k.lower() or "ebate" in k
}
print("sample money fields", json.dumps(money), json.dumps(omoney))
print(
    "sample price/qty",
    t.get("price"),
    t.get("qty"),
    t.get("createTime"),
    ex.get("lastPx"),
    ex.get("lastShares"),
)

# --- reconciliation by exchange trade date
fees, model, n = defaultdict(float), defaultdict(float), defaultdict(int)
diffs = []
for t in trades:
    side = "aggressorExecution" if t.get("isAggressor") else "passiveExecution"
    e = t.get(side) or {}
    got = (e.get("commissionNotionalCollected") or {}).get("value")
    if got is None:
        continue
    px = float((e.get("lastPx") or t["price"])["value"])
    sh = float(e.get("lastShares") or t.get("qtyDecimal") or t["qty"])
    day = str(t.get("createTradeDate"))[:10]
    if t.get("isAggressor"):
        fees[day] += float(got)
        n[day] += 1
        model[day] += 0.07 * sh * px * (1 - px)
        diffs.append(float(got) - 0.0695 * sh * px * (1 - px))
    elif float(got):
        print("maker fill with commission", got)
print("taker fills", len(diffs), "max |exchange - 0.0695 formula|", round(max(map(abs, diffs)), 4))
rebates = {
    str(i["accountBalanceChange"]["createTime"])[:10]: float(i["accountBalanceChange"]["amount"]["value"])
    for i in items
    if i.get("type") == "ACTIVITY_TYPE_TAKER_FEE_REBATE"
}
print("trade_date  fills  fee_paid  buyer_model@0.07  70%_of_paid | rebate_credited_on")
for day in sorted(fees):
    print(f"{day}  {n[day]:4d}  {fees[day]:8.2f}  {model[day]:8.2f}  {0.7 * fees[day]:8.2f}")
print("rebates", dict(sorted(rebates.items())), "total", round(sum(rebates.values()), 2))
print("pages", pages, "oldest trade", min(str(t["createTime"]) for t in trades))

from datetime import datetime, timedelta

best = []
for h in range(0, 24):
    g = defaultdict(float)
    for t in trades:
        if not t.get("isAggressor"):
            continue
        c = (t["aggressorExecution"].get("commissionNotionalCollected") or {}).get("value")
        when = datetime.fromisoformat(t["createTime"][:19]) - timedelta(hours=h)
        g[(when.date() + timedelta(days=1)).isoformat()] += float(c or 0)
    days = [d for d in sorted(rebates) if d >= "2026-11-25"]
    err = [rebates[d] - 0.7 * g[d] for d in days]
    best.append((round(sum(map(abs, err)), 2), h, [round(x, 2) for x in err]))
for row in sorted(best)[:3]:
    print("cutoff_utc_hour", row[1], "total_abs_err", row[0], "per-day err 11-25..12-02", row[2])
