"""Health check for the two collecting NBA forward tests. Counts and dates only, never an outcome.

The injury-side capture runs in a thread after the pre-tip job has already fixed its exit code, so it
can stop with every scheduled run green (``docs/research/sealed_tests.md`` A2). This looks at what the
two tests need instead of at exit codes:

* every game (regular season, play-in and playoffs) that the stored scoreboards list and that has
  tipped inside the lookback window has a usable pre-tip record 30 to 120 minutes before tip, priced
  on a recently fetched injury report;
* no game the tests need is more than 48 hours old without a stored final;
* no scoreboard date is missing, and none that the stored season calendar lists is empty.

It never calls either test's ``build``: that is the path that can perform the single read.
Run it every day or two. A capture gap older than the lookback (7 days) is no longer reported.

  python scripts/nba_research/capture_health.py     (from the live checkout; exit 1 means look)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from model_prediction.domain import EASTERN, parse_utc, utc_now
from model_prediction.features.base import FeatureStore
from model_prediction.runtime_paths import RuntimePaths


def _load(name: str, relative: str) -> ModuleType:
    """Both scorers are called report.py, so they are loaded under their own names."""
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


injury = _load("nba_injury_side_report", "scripts/nba_research/injury_side/report.py")
logodds = _load("nba_ml_logodds_report", "scripts/nba_research/ml_logodds_fwd/report.py")

LOOKBACK = timedelta(days=7)
# The daily job backfills finals from two to seven days back, so a final still absent after two
# days has had its normal chances.
FINAL_WAIT = timedelta(hours=48)
# One game without a usable record happens (a team report not filed). Two or more making up half a
# date, or three or more making up 30% of two or three game dates in a row, means a feed.
DATE_UNUSABLE_SHARE = 0.5
RUN_UNUSABLE_SHARE = 0.3
RUN_DATES = 3
# The reader accepts an injury report up to 18 hours old, so a dead fetch stays "usable" for most of a
# day. Healthy records have all been priced on a report fetched under 15 minutes before.
REPORT_STALE = timedelta(minutes=90)
# Season and competition labels that neither test counts.
NOT_COUNTED_SEASONS = frozenset({"preseason", "all-star", "exhibition"})
NOT_COUNTED_COMPETITIONS = frozenset({"ALLSTAR", "EXHIBITION"})


def _day(moment: datetime) -> str:
    return moment.astimezone(EASTERN).date().isoformat()


def _report_is_stale(records: Iterable[Mapping[str, Any]], tip: datetime) -> bool:
    """Whether the record the scorer would use was priced on an old or unrecorded injury report."""
    usable: list[tuple[datetime, Mapping[str, Any]]] = []
    for record in records:
        try:
            observed = parse_utc(str(record["observed_at_utc"]))
        except (KeyError, ValueError):
            continue
        lead = (tip - observed).total_seconds() / 60.0
        if injury.PRIMARY_LEAD[0] <= lead <= injury.PRIMARY_LEAD[1] and injury.record_values(record)[0]:
            usable.append((observed, record))
    if not usable:
        return False
    observed, record = max(usable, key=lambda pair: pair[0])
    try:
        fetched = parse_utc(str((record.get("injury_report") or {})["fetched_at_utc"]))
    except (KeyError, ValueError):
        return True
    return observed - fetched > REPORT_STALE


def _partial_loss(per_date: Mapping[str, Counter]) -> list[str]:
    """The first short run of game dates that keeps losing games, each date below the single-date bar."""
    days = sorted(per_date)
    for end in range(1, len(days)):
        run = days[max(0, end - RUN_DATES + 1) : end + 1]
        games = sum(sum(per_date[d].values()) for d in run)
        unusable = games - sum(per_date[d]["USABLE"] for d in run)
        if unusable >= 3 and unusable >= RUN_UNUSABLE_SHARE * games:
            return [f"{run[0]} to {run[-1]}: {unusable} of {games} games have no usable record"]
    return []


def injury_coverage(
    records: Sequence[Mapping[str, Any]], listed: Iterable[Any], as_of: datetime, lookback: timedelta
) -> dict[str, Any]:
    """Per tipped game in the window: is there a usable record in the pre-registered lead window?"""
    latest: dict[str, Any] = {}
    for item in sorted(listed, key=lambda e: e.start):
        latest[item.event_id] = item
    starts = {event_id: item.start for event_id, item in latest.items()}
    found = injury.decisions(records, starts)
    by_event: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        by_event.setdefault(str(record.get("event_id")), []).append(record)
    # from midnight Eastern, so a date is never judged on the fragment of its slate inside the window
    first_day = (as_of - lookback).astimezone(EASTERN).replace(hour=0, minute=0, second=0, microsecond=0)
    since = max(injury.COHORT_START, first_day)
    per_date: dict[str, Counter] = {}
    stale: Counter = Counter()
    for event_id, item in latest.items():
        if item.season_type in NOT_COUNTED_SEASONS or item.competition_type in NOT_COUNTED_COMPETITIONS:
            continue
        if item.off:
            continue
        decision = found.get(event_id)
        tip = decision["tip"] if decision else item.start
        if not since <= tip < min(as_of, injury.LAST_TIP):
            continue
        reason = "NO_LOG_RECORD" if decision is None else decision["excluded"]
        per_date.setdefault(_day(tip), Counter())[reason or "USABLE"] += 1
        if reason is None and _report_is_stale(by_event.get(event_id, []), tip):
            stale[_day(tip)] += 1
    problems: list[str] = []
    for day, counts in sorted(per_date.items()):
        total = sum(counts.values())
        unusable = total - counts["USABLE"]
        silent = counts["NO_LOG_RECORD"] + counts["NO_RECORD_IN_WINDOW"]
        if silent:
            problems.append(f"{day}: {silent} of {total} games have no record in the pre-tip window")
        elif unusable >= 2 and unusable >= DATE_UNUSABLE_SHARE * total:
            problems.append(f"{day}: only {counts['USABLE']} of {total} games have a usable record")
    problems += _partial_loss(per_date)
    problems += [
        f"{day}: {n} games priced on an injury report fetched over 90 minutes earlier (or unrecorded)"
        for day, n in sorted(stale.items())
    ]
    observed: list[datetime] = []
    for record in records:
        try:
            observed.append(parse_utc(str(record["observed_at_utc"])))
        except (KeyError, ValueError):
            continue
    return {
        "games_by_date": {day: dict(sorted(c.items())) for day, c in sorted(per_date.items())},
        "stale_report_games_by_date": dict(sorted(stale.items())),
        "last_record_utc": max(observed).isoformat() if observed else None,
        "problems": problems,
    }


def season_calendar(raw_root: Path, days: Sequence[str]) -> frozenset[str]:
    """Game dates listed by the newest stored scoreboard that carries a season calendar."""
    for day in reversed(days):
        try:
            payload = json.loads((raw_root / day / "scores_nba.json").read_text(encoding="utf-8"))
            dates = frozenset(str(entry)[:10] for entry in payload["leagues"][0]["calendar"])
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
        if dates:
            return dates
    return frozenset()


def finals_and_files(
    games: Sequence[Any],
    listed: Sequence[Any],
    missing: Collection[str],
    empty: Collection[str],
    calendar: Collection[str],
    as_of: datetime,
) -> dict[str, Any]:
    """Overdue finals and unreadable or wrongly empty scoreboard dates since the tests' history began."""
    _, _, holes, _ = logodds.cohort(games, listed, as_of)
    overdue = Counter(_day(tip) for tip in holes if as_of - tip >= FINAL_WAIT)
    settled = _day(as_of - timedelta(days=1))
    lost = sorted(d for d in missing if d <= settled)
    # past the calendar's last date (playoffs not yet scheduled) there is nothing to excuse an empty file
    end = max(calendar, default="")
    blank = sorted(d for d in empty if d <= settled and (d in calendar or d > end))
    problems = [
        f"{day}: {n} games without a stored final after 48 hours" for day, n in sorted(overdue.items())
    ]
    problems += [f"{day}: scoreboard file missing or unreadable" for day in lost]
    problems += [f"{day}: scoreboard lists no games but the season calendar has the date" for day in blank]
    return {"overdue_finals": dict(sorted(overdue.items())), "problems": problems}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lookback-days", type=int, default=LOOKBACK.days)
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    args = parser.parse_args(argv)
    lookback = timedelta(days=args.lookback_days)
    paths = RuntimePaths.resolve(require_external_runtime=True)
    log = paths.research_root / "nba_v10_forward" / "player_log.jsonl"
    games = FeatureStore(args.data_root).load_games("nba")
    if not games:
        sys.exit(f"no NBA game history under {args.data_root}: run this from the live checkout")
    as_of = utc_now()
    # through the later of the two tests' ends: the injury test also counts play-in and playoff games
    last = max(logodds.LAST_TIP, injury.LAST_TIP)
    days = logodds._days(logodds.GAP_CHECK_FROM, min(as_of, last).astimezone(EASTERN).date())
    raw_root = args.data_root / "raw" / "nba"
    listed, missing, empty = logodds.read_scoreboards(raw_root, days)
    records = injury._read_log(log) if log.exists() else []
    report = {
        "as_of": as_of.isoformat(),
        "injury_capture": injury_coverage(records, listed, as_of, lookback),
        "finals_and_files": finals_and_files(
            games, listed, missing, empty, season_calendar(raw_root, days), as_of
        ),
    }
    if not log.exists():
        report["injury_capture"]["problems"].insert(0, f"log not found: {log}")
    problems = report["injury_capture"]["problems"] + report["finals_and_files"]["problems"]
    report["status"] = "LOOK" if problems else "OK"
    print(json.dumps(report, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
