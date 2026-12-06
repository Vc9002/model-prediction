"""Does the correction (stamp + Pacific UTC offset at the stamp) land the placeholder opener exactly on
'listed tip minus 7 days, same Eastern wall clock'? That is a two-sided test: 6 h, 7 h or 9 h would miss."""
import collections
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

P = lambda t: datetime.fromisoformat(t.replace("Z", "+00:00"))
ET, PT, UTC = ZoneInfo("America/New_York"), ZoneInfo("America/Los_Angeles"), ZoneInfo("UTC")
hit = collections.Counter()
for l in open("E:/MP/data/research/nba_v10/espn_odds/espn_lines.pre_clockfix.jsonl", encoding="utf-8"):
    r = json.loads(l)
    v = r.get("tr_spread_movement") or []
    if not v or r["event_start_utc"] < "2018-05-10":
        continue
    start = P(r["event_start_utc"])
    first = min(P(x["line_date_utc"]) for x in v)
    if abs((first - start) / timedelta(hours=1) + 168) > 12:
        continue
    wall = (start.astimezone(ET).replace(tzinfo=None) - timedelta(days=7)).replace(tzinfo=ET).astimezone(UTC)
    exact = start - timedelta(days=7)
    season = r["season_year"]
    zone = "winter" if start.astimezone(ET).utcoffset() == timedelta(hours=-5) else "summer"
    for name, t in (("Pacific offset", first + first.astimezone(PT).utcoffset()),
                    ("fixed 7 h", first - timedelta(hours=7)), ("fixed 8 h", first - timedelta(hours=8))):
        hit[(season, zone, name, "n")] += 1
        hit[(season, zone, name, "hit")] += t in (wall, exact)
for k in sorted({k[:3] for k in hit}):
    print(k, f"{hit[(*k, 'hit')]} of {hit[(*k, 'n')]}")

print("\ngames straddling the start: largest gaps between consecutive spread entries (hours)")
for l in open("E:/MP/data/research/nba_v10/espn_odds/espn_lines.pre_clockfix.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if not "2018-05-10" <= r["event_start_utc"][:10] <= "2018-05-15":
        continue
    start = P(r["event_start_utc"])
    o = sorted((P(x["line_date_utc"]) - start) / timedelta(hours=1) for x in r.get("tr_spread_movement") or [])
    gaps = sorted(((round(b - a, 2), round(a, 2)) for a, b in zip(o, o[1:])), reverse=True)[:4]
    print(" ", r["event_start_utc"], "n", len(o), "first", round(o[0], 2), "gaps (size, from)", gaps)
