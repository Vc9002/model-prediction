"""The health check (plan section 7). Run it on its own schedule at 10:30 ET or later.

It is its own command because it has to notice a morning run that never happened. It adds lines to
ROOT/ALERT.txt and exits 1 when something needs a person, and changes nothing else. No notification
channel is wired to it.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from pathlib import Path

import hashes
import mlb_log as log
import runner

ALERTS = "ALERT.txt"
CHECK_AT = time(10, 30)  # Eastern
DAYS_BACK = 7


def _game_dates(games: list[dict], started: datetime, last: date) -> list[str]:
    """Dates with a game to forecast, from the first whose 10:30 check came after the start line."""
    found = set()
    for game in games:
        day = str(game.get("officialDate") or "")
        state = str(game.get("status", {}).get("detailedState") or "")
        if game.get("gameType") != "R" or not day or state.startswith(runner.NOT_PLAYED):
            continue
        when = date.fromisoformat(day)
        if when <= last and datetime.combine(when, CHECK_AT, runner.EASTERN) > started:
            found.add(day)
    return sorted(found)


def check(root: Path, copy: Path, *, clock: runner.Clock, capture: Callable[[dict], dict]) -> list[str]:
    alerts = []
    if (root / runner.HALT).exists():
        alerts.append("HALT.txt is there: the test is stopped")
    try:
        records = log.verify(root)
    except log.ChainError as error:
        return [*alerts, f"the log: {error}"]
    if not records:
        return [*alerts, "the test has not been started"]
    for what, probe in (
        ("saved folders", lambda: log.check_saved(root, records)),
        ("second copy", lambda: log.check_copy(root, copy)),
        ("code", lambda: runner.check_code(records)),
    ):
        try:
            probe()
        except (log.ChainError, hashes.HashMismatch, runner.Halt, OSError) as error:
            alerts.append(f"{what}: {error}")

    now = runner.eastern(clock())
    day = now.date() if now.time() >= CHECK_AT else now.date() - timedelta(days=1)
    made = {r["event_id"]: r["data"] for r in log.runs(records)}
    if made:
        last = max(made)
        for key, words in (
            ("capture_errors", "capture errors"),
            ("missing_box", "box scores missing"),
            ("unusable_rows", "unusable box rows"),
        ):
            if made[last][key]:
                alerts.append(f"run of {last}: {words}: {len(made[last][key])}")
    try:
        reply = capture(
            {
                "op": "season",
                "start_date": (day - timedelta(days=DAYS_BACK)).isoformat(),
                "end_date": day.isoformat(),
            }
        )
    except (runner.ChildFailed, subprocess.TimeoutExpired) as error:
        return [*alerts, f"no schedule to check the runs against ({type(error).__name__})"]
    game_dates = _game_dates(reply["games"], runner.instant(records[0]["utc"]), day)
    missed = [d for d in game_dates if d not in made]
    if missed:
        alerts.append(f"dates with games and no saved run: {', '.join(missed)}")
    voided, streak = runner.voided(records), 0
    for name in reversed(game_dates):
        if name in made and made[name]["forecast"] and name not in voided:
            break
        streak += 1
    if streak > 3:
        alerts.append(f"{streak} game dates in a row without a forecast: report to @Chief today")
    return alerts


def run(
    root: Path,
    copy: Path,
    *,
    clock: runner.Clock = runner.utc_now,
    capture: Callable[[dict], dict] = runner.capture_process,
    out: Callable[[str], None] = print,
) -> int:
    alerts = check(root, copy, clock=clock, capture=capture)
    if alerts:
        root.mkdir(parents=True, exist_ok=True)
        with open(root / ALERTS, "a", encoding="utf-8") as handle:
            handle.writelines(f"{clock().isoformat()} {alert}\n" for alert in alerts)
    for alert in alerts:
        out(f"ALERT: {alert}")
    out(f"health: {len(alerts)} alerts")
    return runner.EXIT_FAILED if alerts else runner.EXIT_OK
