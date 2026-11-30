"""Outcome-free stage: star Out/Doubtful news landing after a flat-ledger NBA pick and before tip.

Reads: ledgers.db (read-only), official injury rows, box tables from the shooting-swings study
(season-to-date minutes, dates strictly before the game date). Writes news_events.json under
E:/model-prediction-runtime/research/nba_star_news_after_pick/. It never reads a score or a result;
effect.py joins outcomes afterwards. Design is frozen in PREREG.md (same directory).

  python scripts/research/nba_star_news_after_pick/news.py
"""

from __future__ import annotations

import gzip
import json
import sqlite3
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from model_prediction.features.nba_player_ratings import normalize_name

ET = ZoneInfo("America/New_York")
OUT = Path("E:/model-prediction-runtime/research/nba_star_news_after_pick")
SWINGS = Path("E:/model-prediction-runtime/research/nba_shooting_swings")
INJ = Path("E:/model-prediction-runtime/injury_reports/nba")
LEDGER = "file:E:/model-prediction-runtime/ledgers/ledgers.db?mode=ro"
COVER_FROM = "2026-11-21"
SEASON_YEAR = 2027
MIN_GP = 10
ADVERSE = {"Out", "Doubtful"}
RECOVER = {"Probable", "Available"}
NAME_FIX = {"Los Angeles Clippers": "LA Clippers"}


def parse_ts(text: str) -> datetime:
    t = text.replace("Z", "+00:00")
    if len(t) > 5 and t[-5] in "+-" and t[-3] != ":":
        t = t[:-2] + ":" + t[-2:]
    d = datetime.fromisoformat(t)
    return d.astimezone(UTC) if d.tzinfo else d.replace(tzinfo=UTC)


def load_reports() -> tuple[dict, dict, dict]:
    """timeline[(date, away_tri, home_tri, team_tri, norm)] -> sorted [(published, status)];
    name_tri: team name -> tricode; games_seen: (date, away, home) -> sorted published times."""
    timeline: dict[tuple, list] = defaultdict(list)
    name_tri: dict[str, str] = {}
    seen: dict[tuple, set] = defaultdict(set)
    for f in sorted(INJ.glob("*/rows.jsonl")):
        with open(f, encoding="utf-8") as h:
            for line in h:
                r = json.loads(line)
                if r.get("team") and r.get("team_tricode"):
                    name_tri[r["team"]] = r["team_tricode"]
                if not r.get("consistent", True) or not r.get("away_tricode"):
                    continue
                gk = (r["game_date"], r["away_tricode"], r["home_tricode"])
                pub = parse_ts(r["published_at_utc"])
                seen[gk].add(pub)
                if r.get("player_name") and r["status"] != "NOT YET SUBMITTED":
                    timeline[(*gk, r["team_tricode"], normalize_name(r["player_name"]))].append(
                        (pub, r["status"])
                    )
    for v in timeline.values():
        v.sort()
    return timeline, name_tri, {k: sorted(v) for k, v in seen.items()}


def load_minutes() -> tuple[dict, dict]:
    """per (team_id, player norm) list of (date, minutes) in the current season; id->name."""
    games = {}
    id_name: dict[str, str] = {}
    with open(SWINGS / "games.jsonl", encoding="utf-8") as h:
        for line in h:
            g = json.loads(line)
            if g["season_year"] == SEASON_YEAR:
                games[g["event_id"]] = g["date"]
                id_name[g["home_id"]] = g["home_name"]
                id_name[g["away_id"]] = g["away_name"]
    logs: dict[tuple[str, str], list] = defaultdict(list)
    with gzip.open(SWINGS / "player_games.jsonl.gz", "rt", encoding="utf-8") as h:
        for line in h:
            p = json.loads(line)
            d = games.get(p["event_id"])
            if d and p["min"] > 0:
                logs[(p["team_id"], normalize_name(p["name"]))].append((d, p["min"]))
    return logs, id_name


def stars(logs: dict, team_id: str, before: str, k: int) -> list[tuple[str, float, int]]:
    out = []
    for (tid, nm), rows in logs.items():
        if tid != team_id:
            continue
        past = [m for d, m in rows if d < before]
        if len(past) >= MIN_GP:
            out.append((nm, sum(past) / len(past), len(past)))
    out.sort(key=lambda x: -x[1])
    return out[:k]


def status_at(tl: list, when: datetime) -> str:
    cur = "unlisted"
    for ts, st in tl:
        if ts <= when:
            cur = st
        else:
            break
    return cur


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    timeline, name_tri, seen = load_reports()
    logs, id_name = load_minutes()
    name_id = {v: k for k, v in id_name.items()}
    con = sqlite3.connect(LEDGER, uri=True)
    rows = con.execute(
        "select event_id, market_type, model_id, selection, line, created_at_utc, event_start_utc,"
        " json_extract(decision_payload_json,'$.home_team'), json_extract(decision_payload_json,'$.away_team'), status"
        " from ledger_records where sport='nba' and ledger_tier='flat' and market_type in ('spread','total')"
        " order by created_at_utc"
    ).fetchall()
    seen_key = set()
    series: dict[tuple, list] = defaultdict(list)
    for ev, mk, model, sel, line, cr, st, hn, an, _status in rows:
        key = (ev, mk, model, sel, line, cr)
        if key in seen_key:
            continue
        seen_key.add(key)
        series[(ev, mk, model)].append(
            {"sel": sel, "line": line, "created": parse_ts(cr), "tip": parse_ts(st), "home": NAME_FIX.get(hn, hn),
             "away": NAME_FIX.get(an, an)}
        )  # fmt: skip
    picks, skipped = [], defaultdict(int)
    star_seen = defaultdict(lambda: [0, 0])
    for (ev, mk, model), lst in series.items():
        lst.sort(key=lambda x: x["created"])
        tip = lst[0]["tip"]
        before = [r for r in lst if r["created"] < tip]
        if not before:
            skipped["no_row_before_tip"] += 1
            continue
        pk = before[-1]
        date_et = tip.astimezone(ET).date().isoformat()
        if date_et < COVER_FROM:
            skipped["before_injury_coverage"] += 1
            continue
        h_tri, a_tri = name_tri.get(pk["home"]), name_tri.get(pk["away"])
        gk = (date_et, a_tri, h_tri)
        if gk not in seen:
            skipped["no_injury_rows_for_game"] += 1
            continue
        first_report = seen[gk][0]
        if first_report > pk["created"]:
            skipped_first = True
        else:
            skipped_first = False
        rec = {
            "event_id": ev, "market": mk, "model": model, "selection": pk["sel"], "line": pk["line"],
            "created": pk["created"].isoformat(), "tip": tip.isoformat(), "date_et": date_et,
            "lag_pick_to_tip_min": (tip - pk["created"]).total_seconds() / 60,
            "home": pk["home"], "away": pk["away"], "home_tri": h_tri, "away_tri": a_tri,
            "n_rows_before_tip": len(before), "first_line": before[0]["line"], "first_sel": before[0]["sel"],
            "prev_line": before[-2]["line"] if len(before) > 1 else None,
            "prev_sel": before[-2]["sel"] if len(before) > 1 else None,
            "game_first_report_after_pick": skipped_first, "stars": {},
        }  # fmt: skip
        for side, name, tri in (("home", pk["home"], h_tri), ("away", pk["away"], a_tri)):
            tid = name_id.get(name)
            if tid is None:
                rec["stars"][side] = []
                continue
            lst_s = stars(logs, tid, date_et, 3)
            out = []
            for rank, (nm, mpg, gp) in enumerate(lst_s, 1):
                tl = timeline.get((*gk, tri, nm), [])
                at_pick = status_at(tl, pk["created"])
                star_seen[side][1] += 1
                star_seen[side][0] += bool(tl)
                win = [(ts.isoformat(), s) for ts, s in tl if pk["created"] < ts <= tip]
                adverse_first = next((ts for ts, s in tl if pk["created"] < ts <= tip and s in ADVERSE), None)
                recover_first = next((ts for ts, s in tl if pk["created"] < ts <= tip and s in RECOVER), None)
                kind = None
                if at_pick not in ADVERSE and adverse_first is not None:
                    kind = "adverse"
                elif at_pick in ADVERSE and recover_first is not None:
                    kind = "recovery"
                when = adverse_first if kind == "adverse" else recover_first if kind == "recovery" else None
                out.append(
                    {"rank": rank, "player": nm, "mpg": round(mpg, 1), "gp": gp, "status_at_pick": at_pick,
                     "status_at_tip": status_at(tl, tip), "window_reports": win, "kind": kind,
                     "news_at": when.isoformat() if when else None,
                     "news_to_tip_min": (tip - when).total_seconds() / 60 if when else None}
                )  # fmt: skip
            rec["stars"][side] = out
        picks.append(rec)
    meta = {
        "picks": len(picks), "skipped": dict(skipped),
        "stars_with_any_report_row": {k: v for k, v in star_seen.items()},
        "prereg_sha256": __import__("hashlib").sha256((OUT / "PREREG.md").read_bytes()).hexdigest(),
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }  # fmt: skip
    (OUT / "news_events.json").write_text(json.dumps({"meta": meta, "picks": picks}, indent=1))
    print(json.dumps(meta, indent=1))
    # named timelines (outcome-free)
    wanted = {"zion williamson", "anthony davis", "josh giddey", "anthony black", "ryan rollins"}
    named = defaultdict(list)
    for (d, a, h, t, nm), tl in timeline.items():
        if nm in wanted or any(w.split()[-1] == nm.split()[-1] and w in nm for w in wanted):
            named[f"{d} {a}@{h} {t} {nm}"] = [(ts.strftime("%m-%d %H:%MZ"), s) for ts, s in tl]
    (OUT / "named_timelines.json").write_text(json.dumps(named, indent=1))


if __name__ == "__main__":
    main()
