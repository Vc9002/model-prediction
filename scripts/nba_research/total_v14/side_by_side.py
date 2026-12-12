"""nba-total-v14 side by side: its record with and without its two extras. Reads only; writes nothing.

    .venv/Scripts/python.exe scripts/nba_research/total_v14/side_by_side.py

v14 starts from the sportsbook total and adds (1) a price rule that follows a Polymarket move of 2+ points
and (2) a classifier weighted 20% when the price rule does not fire. Each game is its last ledger row at
least 2 minutes before tip.

Comparison rule, written 2026-12-11 before any counted game finished (ROADMAP row 33):

- Counted: games tipping from 2026-12-11 12:00 UTC, the first slate served with the fixed price reader.
- Read once, when the price rule has fired on 400 counted games. Records shown earlier decide nothing.
- Price rule: recommend keeping it only if its side won at least 55% of the games it fired on, and more of
  them than the pick without it.
- Classifier: recommend keeping it only if the full model's Brier score on all counted games is lower than
  without the classifier.
- Either result is a recommendation; changing the model stays the operator's call. A code change to the
  price rule or the classifier restarts the count.

Games before the cutoff are replayed with the fixed price reader and shown apart. They are where the bug
was found, so they are background only.
"""

from __future__ import annotations

import json
import sqlite3
import urllib.request
from datetime import date, timedelta
from typing import Any

from model_prediction.config import PROJECT_ROOT
from model_prediction.domain import EASTERN, parse_utc, utc_now
from model_prediction.models.nba_total_v14 import compute_pm_drift, price_v14_total_decision
from model_prediction.runtime_paths import RuntimePaths

FIRST_DAY = date(2026, 12, 6)
COUNTED_FROM = parse_utc("2026-12-11T12:00:00+00:00")
READ_AT_FIRED = 400
SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={:%Y%m%d}"
FULL, NO_RULE, NO_CLASSIFIER, NEITHER = "full model", "no price rule", "no classifier", "sportsbook line only"
VERSIONS = (FULL, NO_RULE, NO_CLASSIFIER, NEITHER)


def finished_games() -> list[tuple[str, str, str, int]]:
    """(event id, tip time, matchup, total points) of every finished game since ``FIRST_DAY``."""
    games = []
    day = FIRST_DAY
    while day <= utc_now().astimezone(EASTERN).date():
        with urllib.request.urlopen(SCOREBOARD.format(day), timeout=30) as response:
            events = json.load(response)["events"]
        for event in events:
            competition = event["competitions"][0]
            if competition["status"]["type"]["completed"]:
                points = sum(int(team["score"]) for team in competition["competitors"])
                games.append((event["id"], event["date"], event["shortName"], points))
        day += timedelta(days=1)
    return games


def last_pick(db: sqlite3.Connection, event_id: str, tip: str) -> tuple[str, dict[str, Any]] | None:
    cutoff = parse_utc(tip) - timedelta(minutes=2)
    found = None
    for side, created, payload in db.execute(
        "select selection, created_at_utc, feature_payload_json from ledger_records where sport='nba'"
        " and model_id='nba-total-v14' and ledger_tier='flat' and event_id=? order by created_at_utc",
        (event_id,),
    ):
        if parse_utc(created) <= cutoff:
            found = (side, json.loads(payload)["model_input_snapshot"])
    return found


def versions_of(side: str, s: dict[str, Any], settings: dict[str, Any], counted: bool) -> dict[str, Any]:
    """Each version's decision for one game, from the inputs stored on its pick."""

    def decide(drift: float, logit_weight: float, interpolated: bool = False) -> dict[str, Any]:
        return price_v14_total_decision(
            contract_line=s["contract_line"],
            anchor_line=s["anchor_mean"],
            anchor_source=s["anchor_source"],
            sigma=s["sigma"],
            logit_weight=logit_weight,
            live_override_drift=settings["live_override_drift"],
            fallback_override_drift=settings["fallback_override_drift"],
            p_cls_over=s["p_cls_over"],
            pm_drift=drift,
            model_mean=s["model_mean"],
            open_interpolated=interpolated,
        )

    if counted:
        full = {"side": side, "p_over": s["p_over"], "pm_drift_triggered": s["pm_drift_triggered"]}
    else:
        decided_at = parse_utc(s["decision_time_utc"])
        days = {parse_utc(s["event_start_utc"]).astimezone(EASTERN), decided_at.astimezone(EASTERN)}
        drift, meta = compute_pm_drift(
            PROJECT_ROOT / "data",
            sorted(day.date().isoformat() for day in days),
            market_slug=s["market_slug"],
            contract_line=s["contract_line"],
            decision_time=decided_at,
        )
        full = decide(drift, s["logit_weight"], bool(meta.get("open_interpolated")))
    neither = decide(0.0, 0.0)
    return {
        FULL: full,
        NO_RULE: decide(0.0, s["logit_weight"]),
        # The price rule replaces the blend outright, so where it fired the classifier never mattered.
        NO_CLASSIFIER: full if full["pm_drift_triggered"] else neither,
        NEITHER: neither,
    }


def report(title: str, rows: list[tuple[str, float, int, dict[str, Any]]]) -> None:
    print(f"\n{title}: {len(rows)} games")
    if not rows:
        return
    for name in VERSIONS:
        graded = [(game[name], points > line) for _, line, points, game in rows if points != line]
        wins = sum((pick["side"] == "over") == went_over for pick, went_over in graded)
        brier = sum((pick["p_over"] - went_over) ** 2 for pick, went_over in graded) / len(graded)
        changed = sum(game[name]["side"] != game[FULL]["side"] for *_, game in rows)
        print(
            f"  {name:22} {wins}-{len(graded) - wins}   Brier {brier:.4f}"
            + (f"   differs from full on {changed}" if name != FULL else "")
        )
    fired = [
        (g, points > line) for _, line, points, g in rows if g[FULL]["pm_drift_triggered"] and points != line
    ]
    with_rule = sum((g[FULL]["side"] == "over") == over for g, over in fired)
    without = sum((g[NO_RULE]["side"] == "over") == over for g, over in fired)
    print(f"  price rule fired on {len(fired)}: right {with_rule} with it, {without} without it")


def main() -> None:
    paths = RuntimePaths.resolve(require_external_runtime=True)
    artifact = json.loads((PROJECT_ROOT / "config/models/nba-total-v14.json").read_text(encoding="utf-8"))
    settings = artifact["markets"]["total"]
    db = sqlite3.connect(f"file:{paths.ledgers_db.as_posix()}?mode=ro", uri=True)
    replayed, counted = [], []
    for event_id, tip, matchup, points in finished_games():
        pick = last_pick(db, event_id, tip)
        if pick is None:
            continue
        side, snapshot = pick
        is_counted = parse_utc(tip) >= COUNTED_FROM
        row = (matchup, snapshot["contract_line"], points, versions_of(side, snapshot, settings, is_counted))
        (counted if is_counted else replayed).append(row)
    report("Replayed with the fix, before the cutoff (background only)", replayed)
    report("Counted games", counted)
    fired = sum(game[FULL]["pm_drift_triggered"] for *_, game in counted)
    print(f"\nRead point: price rule fired on {fired} of {READ_AT_FIRED} counted games.")


if __name__ == "__main__":
    main()
