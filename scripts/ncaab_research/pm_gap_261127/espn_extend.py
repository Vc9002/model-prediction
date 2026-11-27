"""Outcome-free 2026-27 extension of the ESPN NCAAB scoreboard + line archive (quick-261127-2zu T3).

The pinned archive (data/research/ncaab_market/espn_lines.jsonl, rule ncaab-espn-lines-rule-1) ends on
game date 2026-11-14, so no first-sighting ledger key from 2026-11-21 on has an ESPN line. This script
writes NEW files only, under data/research/ncaab_market/pm_gap_261127/ (gitignored):

    scoreboard_2027_ext.jsonl  one record per Eastern game date 2026-11-02 .. the last completed date
    espn_lines_2027_ext.jsonl  one record per scheduled event, rule-1 selection applied UNCHANGED
                               (build_record from scripts/ncaab_espn_lines.py) plus decimal-price
                               probabilities for moneyline, spread and total
    ext_progress.json          population, rule sha, counts, file sha256s

OPERATOR RULE (2026-11-27): no test may read, store or print a 2026-27 result. The scoreboard parser
here therefore never reads a score, a box-score statistic, a status or a completion flag: events are
kept by scheduled date alone and odds are fetched for every one of them. Odds items carry
``moneylineWinner`` / ``spreadWinner`` outcome fields; only the keys rule-1's ``trim_item`` reads and the
``decimal`` price keys are ever read. Decimal prices become probabilities as 1/decimal; no other price
format is read or stored.

Single worker, paced GETs (rule-1's Fetcher, >= 0.35 s), generic User-Agent, resumable.

    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python scripts/ncaab_research/pm_gap_261127/espn_extend.py all
    (or: scoreboard | fetch | summary)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import statistics
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

import ncaab_espn_lines as el  # the pinned fetch/selection code, reused unchanged

_logger = logging.getLogger("ncaab_pm_gap_espn_extend")

EXT_DIR = el.DATA_DIR / "pm_gap_261127"
SCOREBOARD_EXT = EXT_DIR / "scoreboard_2027_ext.jsonl"
LINES_EXT = EXT_DIR / "espn_lines_2027_ext.jsonl"
PROGRESS_EXT = EXT_DIR / "ext_progress.json"
FIRST_DATE = date(2026, 11, 2)
EXT_VERSION = "ncaab-espn-ext-261127-1"
EASTERN = ZoneInfo("America/New_York")
DECIMAL_MIN, DECIMAL_MAX = 1.001, 1000.0  # a decimal price outside this is garbage, never a price

# The only event fields read from a scoreboard payload. No score, statistic, status or rank.
_EVENT_KEYS = ("id", "date", "season")


def last_completed_eastern_date(now: datetime | None = None) -> date:
    current = (now or datetime.now(EASTERN)).astimezone(EASTERN)
    return current.date() - timedelta(days=1)


def slim_event_no_outcome(event: dict[str, Any]) -> dict[str, Any] | None:
    """Schedule identity only: ids, start, season, neutral flag, team names and ids, conference ids."""
    competition = (event.get("competitions") or [{}])[0]
    by_side = {item.get("homeAway"): item for item in competition.get("competitors") or []}
    away, home = by_side.get("away"), by_side.get("home")
    if not away or not home:
        return None
    season = event.get("season") or {}
    row: dict[str, Any] = {
        "event_id": str(event.get("id")),
        "start_utc": event.get("date"),
        "season_year": season.get("year"),
        "neutral": bool(competition.get("neutralSite")),
        "conference_competition": bool(competition.get("conferenceCompetition")),
    }
    for side, comp in (("home", home), ("away", away)):
        team = comp.get("team") or {}
        row[f"{side}_team"] = team.get("displayName")
        row[f"{side}_location"] = team.get("location")
        row[f"{side}_short"] = team.get("shortDisplayName")
        row[f"{side}_team_id"] = str(team.get("id"))
        row[f"{side}_conference_id"] = team.get("conferenceId")
    return row


def decimal_to_probability(value: Any) -> float | None:
    """1/decimal for a plausible decimal price; anything else is None (never another format)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        dec = float(value)
    except (TypeError, ValueError):
        return None
    if not DECIMAL_MIN <= dec <= DECIMAL_MAX:
        return None
    return 1.0 / dec


def _dec(block: Any, *path: str) -> float | None:
    node = block
    for key in path:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return decimal_to_probability(node.get("decimal") if isinstance(node, dict) else None)


def _devig(p_home: float | None, p_away: float | None) -> float | None:
    if p_home is None or p_away is None or p_home + p_away <= 0:
        return None
    return p_home / (p_home + p_away)


def decimal_probs(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Per non-live provider raw implied probabilities from decimal keys, plus de-vigged medians.

    Keys: ml (home win), spread (home covers the provider's spread), over (over the provider's total);
    phases open and close."""
    per_provider = []
    for item in items:
        provider = item.get("provider") or {}
        name = str(provider.get("name") or "")
        if "live" in name.lower() or bool(item.get("live")) or bool(provider.get("live")):
            continue
        home = item.get("homeTeamOdds") or {}
        away = item.get("awayTeamOdds") or {}
        rec: dict[str, Any] = {"provider_name": name}
        for phase in ("open", "close"):
            for market, key in (("ml", "moneyLine"), ("spread", "spread")):
                ph, pa = _dec(home, phase, key), _dec(away, phase, key)
                rec[f"{market}_{phase}_raw_home"] = ph
                rec[f"{market}_{phase}_raw_away"] = pa
                rec[f"{market}_{phase}_fair_home"] = _devig(ph, pa)
            po, pu = _dec(item, phase, "over"), _dec(item, phase, "under")
            rec[f"over_{phase}_raw"] = po
            rec[f"under_{phase}_raw"] = pu
            rec[f"over_{phase}_fair"] = _devig(po, pu)
        per_provider.append(rec)
    summary: dict[str, Any] = {"n_providers": len(per_provider)}
    for field in (
        "ml_open_fair_home",
        "ml_close_fair_home",
        "spread_open_fair_home",
        "spread_close_fair_home",
        "over_open_fair",
        "over_close_fair",
    ):
        values = [p[field] for p in per_provider if p.get(field) is not None]
        summary[f"median_{field}"] = statistics.median(values) if values else None
    return {"providers": per_provider, "summary": summary}


def ext_dates(last: date) -> list[date]:
    days, day = [], FIRST_DATE
    while day <= last:
        days.append(day)
        day += timedelta(days=1)
    return days


def _read_jsonl(path: Path, key: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            out[str(rec[key])] = rec
    return out


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def cmd_scoreboard(last: date, fetcher: el.Fetcher) -> None:
    done = {d for d, rec in _read_jsonl(SCOREBOARD_EXT, "date").items() if rec.get("http_status") == 200}
    todo = [d for d in ext_dates(last) if d.isoformat() not in done]
    _logger.info("scoreboard dates to fetch %d (done %d)", len(todo), len(done))
    with SCOREBOARD_EXT.open("a", encoding="utf-8") as out:
        for day in todo:
            status, payload = fetcher.get(el.SCOREBOARD_URL.format(d=day.strftime("%Y%m%d")))
            raw = (payload or {}).get("events") or []
            events = [e for e in (slim_event_no_outcome(ev) for ev in raw) if e is not None]
            rec = {
                "date": day.isoformat(),
                "fetched_at_utc": el.utc_now(),
                "http_status": status,
                "n_raw_events": len(raw),
                "ext_version": EXT_VERSION,
                "events": events,
            }
            out.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
            out.flush()


def load_ext_events() -> list[dict[str, Any]]:
    events: dict[str, dict[str, Any]] = {}
    for rec in _read_jsonl(SCOREBOARD_EXT, "date").values():
        if rec.get("http_status") != 200:
            continue
        for ev in rec["events"]:
            events[ev["event_id"]] = ev
    return sorted(events.values(), key=lambda e: (str(e["start_utc"]), e["event_id"]))


def fetch_event_with_decimals(fetcher: el.Fetcher, event: dict[str, Any]) -> dict[str, Any]:
    """Rule-1 record (build_record, unchanged) plus decimal probabilities from the same items."""
    url = el.ODDS_URL.format(eid=event["event_id"])
    status, payload = fetcher.get(url)
    meta = {"event_id": event["event_id"], "season_year": event.get("season_year")}
    if status is None:
        rec = el.build_record(meta, None, [], failed=True)
        items: list[dict[str, Any]] = []
    elif status != 200 or payload is None:
        rec = el.build_record(meta, status, [], failed=status not in (404,))
        items = []
    else:
        items = list(payload.get("items") or [])
        failed = False
        for page in range(2, int(payload.get("pageCount") or 1) + 1):
            status_p, payload_p = fetcher.get(f"{url}?page={page}")
            if status_p != 200 or payload_p is None:
                failed = True
                break
            items.extend(payload_p.get("items") or [])
        rec = el.build_record(meta, None if failed else 200, [] if failed else items, failed=failed)
        if failed:
            items = []
    rec["ext_version"] = EXT_VERSION
    rec["start_utc"] = event.get("start_utc")
    rec["decimal_probs"] = decimal_probs(items)
    return rec


def cmd_fetch(fetcher: el.Fetcher) -> None:
    events = load_ext_events()
    existing = _read_jsonl(LINES_EXT, "event_id")
    el.assert_records_match_rule(existing)
    done = {eid for eid, rec in existing.items() if rec.get("no_line_reason") != "fetch_failed"}
    todo = [e for e in events if e["event_id"] not in done]
    _logger.info("odds events to fetch %d (done %d, scheduled %d)", len(todo), len(done), len(events))
    with LINES_EXT.open("a", encoding="utf-8") as out:
        for index, event in enumerate(todo, start=1):
            rec = fetch_event_with_decimals(fetcher, event)
            out.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
            out.flush()
            if index % 100 == 0:
                _logger.info("%d/%d retries=%d", index, len(todo), fetcher.retries)


def summary(last: date) -> dict[str, Any]:
    events = load_ext_events()
    lines = _read_jsonl(LINES_EXT, "event_id")
    counts: Counter[str] = Counter()
    for ev in events:
        rec = lines.get(ev["event_id"])
        if rec is None:
            counts["not_fetched"] += 1
            continue
        sel = rec["selected"]
        counts[rec["no_line_reason"] or "line"] += 1
        counts["spread_line"] += sel["home_spread_line"] is not None
        counts["total_line"] += sel["total_line"] is not None
        counts["open_spread"] += sel["open_home_spread_line"] is not None
        counts["open_total"] += sel["open_total_line"] is not None
        counts["ml_close_decimal"] += rec["decimal_probs"]["summary"]["median_ml_close_fair_home"] is not None
    return {
        "ext_version": EXT_VERSION,
        "rule_sha256": el._rule_hash(),
        "rule_version": el.PINNED_RULE["version"],
        "first_date": FIRST_DATE.isoformat(),
        "last_date": last.isoformat(),
        "scheduled_events": len(events),
        "counts": dict(sorted(counts.items())),
        "scoreboard_sha256": _sha(SCOREBOARD_EXT),
        "lines_sha256": _sha(LINES_EXT),
        "outcome_fields_read": "none (operator rule: no 2026-27 results)",
        "updated_at_utc": el.utc_now(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("scoreboard", "fetch", "summary", "all"))
    parser.add_argument("--interval", type=float, default=el.DEFAULT_INTERVAL_S)
    parser.add_argument("--last-date", type=date.fromisoformat, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    last = args.last_date or last_completed_eastern_date()
    if args.command in ("scoreboard", "fetch", "all"):
        fetcher = el.Fetcher(max(args.interval, el.MIN_INTERVAL_S))
        if args.command in ("scoreboard", "all"):
            cmd_scoreboard(last, fetcher)
        if args.command in ("fetch", "all"):
            cmd_fetch(fetcher)
    result = summary(last)
    PROGRESS_EXT.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
