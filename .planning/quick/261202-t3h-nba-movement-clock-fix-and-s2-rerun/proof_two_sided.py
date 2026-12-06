"""Two-sided checks of the clock shift. No game result is used.

1. Placeholder opener: many games carry a first entry at exactly listed tip - 168 h. Under a shift H it reads
   tip - 168 h + H, so H is measured directly, game by game.
2. Closing snapshot at tip + 3 min: under a shift H it reads H*60 + 3 (423 for 7 h, 483 for 8 h)."""
import collections
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

P = lambda t: datetime.fromisoformat(t.replace("Z", "+00:00"))
ET = ZoneInfo("America/New_York")
recs = [json.loads(l) for l in open("E:/MP/data/research/nba_v10/espn_odds/espn_lines.pre_clockfix.jsonl", encoding="utf-8")]
FIELDS = ("tr_spread_movement", "tr_total_movement")


def zone(t):
    return "DST" if t.astimezone(ET).utcoffset() == timedelta(hours=-4) else "STD"


first = collections.defaultdict(collections.Counter)
snap = collections.defaultdict(collections.Counter)
month_first = collections.defaultdict(collections.Counter)
per_game = {}
for r in recs:
    start = P(r["event_start_utc"])
    era = "late (>=2018-05-10)" if r["event_start_utc"] >= "2018-05-10" else "early"
    for f in FIELDS:
        offs = [(P(x["line_date_utc"]) - start).total_seconds() / 60 for x in r.get(f) or []]
        if not offs:
            continue
        d = min(offs) + 168 * 60  # minutes the first entry sits after tip - 168 h
        if -5 <= d <= 600:
            first[(era, zone(start))][round(d)] += 1
            if era.startswith("late"):
                month_first[r["event_start_utc"][:7]][round(d / 60, 2)] += 1
                per_game.setdefault(r["event_id"], (r["event_start_utc"], zone(start), set()))[2].add(round(d))
        for o in offs:
            for h in (0, 7, 8):
                if abs(o - (h * 60 + 3)) <= 0.5:
                    snap[(era, zone(start), r["season_year"])][h] += 1
print("1. first entry minus (tip - 168 h), minutes: most common values")
for k in sorted(first):
    print("  ", k, "n", sum(first[k].values()), first[k].most_common(10))
print("\n   late era by month, hours:")
for m in sorted(month_first):
    print("    ", m, month_first[m].most_common(4))
print("\n2. entries at exactly tip + H h + 3 min")
for k in sorted(snap):
    print("  ", k, {f"H={h}": snap[k][h] for h in (0, 7, 8)})
print("\nlate-era games with an opener within 10 h of tip-168h:", len(per_game))
