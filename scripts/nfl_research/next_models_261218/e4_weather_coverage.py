"""E4: does the live forecast-weather capture cover every outdoor NFL game at least 1 h before kickoff?

Read-only. For each 2026 NFL game since the capture went live (2026-11-12), decide whether the home
stadium is outdoor (the same `NFL_TEAM_VENUES` catalogue the live resolver uses; neutral sites have no
catalogued venue and are not expected), then look in the capture file for an `open_meteo:forecast` row
for that home team whose hourly grid contains the kickoff hour and whose `observed_at_utc` is at least
1 h before kickoff. Reports per-game coverage and the reason for every miss. No outcomes are read.

The ESPN-sourced rows in the game store carry no neutral-site flag, so each apparent miss is checked
against ESPN's public game summary (`neutralSite`, venue) before it is counted.
"""

from __future__ import annotations

import ast
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from model_prediction.features.multi_sport_weather import NFL_TEAM_VENUES

WEATHER = REPO / "data" / "weather" / "nfl_historical.jsonl"
GAMES = REPO / "data" / "processed" / "nfl" / "games.jsonl"
OUT = REPO / "outputs" / "nfl_research" / "next_models_261218"
CAPTURE_LIVE_FROM = datetime(2026, 11, 12, tzinfo=UTC)
LEAD = timedelta(hours=1)
ESPN_SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary"


def _utc(text: str) -> datetime:
    dt = datetime.fromisoformat(text)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def load_forecasts() -> dict[str, list[tuple[datetime, set[str]]]]:
    out: dict[str, list[tuple[datetime, set[str]]]] = defaultdict(list)
    for line in WEATHER.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("source") != "open_meteo:forecast" or not rec.get("observed_at_utc"):
            continue
        hourly = rec.get("hourly") or {}
        if isinstance(hourly, str):
            hourly = ast.literal_eval(hourly)
        out[str(rec.get("home_team"))].append((_utc(rec["observed_at_utc"]), set(hourly.get("time") or [])))
    return out


def load_games(now: datetime) -> list[dict[str, str]]:
    games: dict[str, dict[str, str]] = {}
    for line in GAMES.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(rec.get("season_year")) != "2026" or str(rec.get("league", "NFL")) != "NFL":
            continue
        games[str(rec["event_id"])] = rec  # newest line wins; ingest order, fields are static here
    keep = []
    for rec in games.values():
        kick = _utc(str(rec["event_start_utc"]))
        if CAPTURE_LIVE_FROM <= kick <= now:
            keep.append(rec)
    return sorted(keep, key=lambda r: _utc(str(r["event_start_utc"])))


def classify(rec: dict[str, str], forecasts: dict[str, list[tuple[datetime, set[str]]]]) -> dict[str, object]:
    kick = _utc(str(rec["event_start_utc"]))
    home = str(rec["home_team"])
    row: dict[str, object] = {"event_id": rec["event_id"], "kickoff_utc": kick.isoformat(), "home_team": home}
    if str(rec.get("is_neutral_site", "False")).lower() == "true":
        return row | {"status": "not_expected", "reason": "neutral site (no catalogued venue)"}
    venue = NFL_TEAM_VENUES.get(home)
    if venue is None:
        return row | {"status": "not_expected", "reason": "home team not in venue catalogue"}
    if venue.is_indoor:
        return row | {"status": "not_expected", "reason": f"indoor or retractable: {venue.venue_name}"}
    hour = kick.strftime("%Y-%m-%dT%H:00")
    covering = [obs for obs, times in forecasts.get(home, []) if hour in times]
    before = [obs for obs in covering if obs <= kick - LEAD]
    row |= {"venue": venue.venue_name, "rows_with_kickoff_hour": len(covering), "rows_1h_before": len(before)}
    if before:
        lead_h = (kick - max(before)).total_seconds() / 3600
        return row | {"status": "covered", "latest_capture_lead_h": round(lead_h, 2)}
    if covering:
        lead_h = (kick - min(covering)).total_seconds() / 3600
        return row | {"status": "missed", "reason": f"only captured {lead_h:.2f} h before kickoff"}
    return row | {"status": "missed", "reason": "no forecast row containing the kickoff hour"}


def espn_neutral(event_id: str) -> tuple[bool | None, str]:
    try:
        data = httpx.get(ESPN_SUMMARY, params={"event": event_id}, timeout=15).json()
        neutral = bool(data["header"]["competitions"][0].get("neutralSite"))
        venue = data.get("gameInfo", {}).get("venue", {})
        city = (venue.get("address") or {}).get("city", "")
        return neutral, f"{venue.get('fullName', '')}, {city}".strip(", ")
    except (httpx.HTTPError, KeyError, IndexError, ValueError):
        return None, "ESPN summary unavailable"


def main() -> None:
    now = datetime.now(UTC)
    forecasts = load_forecasts()
    results = [classify(g, forecasts) for g in load_games(now)]
    for r in results:
        if r["status"] == "missed":
            neutral, venue = espn_neutral(str(r["event_id"]))
            if neutral:
                r.update({"status": "not_expected", "reason": f"neutral site per ESPN: {venue}"})
    counts: dict[str, int] = defaultdict(int)
    for r in results:
        counts[str(r["status"])] += 1
    outdoor = counts["covered"] + counts["missed"]
    report = {
        "generated_at_utc": now.isoformat(),
        "capture_live_from": CAPTURE_LIVE_FROM.isoformat(),
        "games": len(results),
        "counts": dict(counts),
        "outdoor_coverage": (counts["covered"] / outdoor) if outdoor else None,
        "rows": results,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e4_weather_coverage.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# E4: NFL forecast-weather capture coverage",
        "",
        f"Generated {now.isoformat()}. Games from {CAPTURE_LIVE_FROM.date()} to now: {len(results)}.",
        (
            f"Outdoor games covered at least 1 h before kickoff: {counts['covered']} of {outdoor}; "
            f"not expected (indoor, retractable or neutral): {counts['not_expected']}."
        ),
        "",
        "| Kickoff (UTC) | Home | Status | Detail |",
        "|---|---|---|---|",
    ]
    for r in results:
        if r["status"] == "covered":
            detail = f"latest capture {r['latest_capture_lead_h']} h before"
        else:
            detail = str(r.get("reason", ""))
        lines.append(f"| {r['kickoff_utc'][:16]} | {r['home_team']} | {r['status']} | {detail} |")
    (OUT / "e4_weather_coverage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:5]))
    for r in results:
        if r["status"] == "missed":
            print("MISSED", r["kickoff_utc"], r["home_team"], r["reason"])


if __name__ == "__main__":
    main()
