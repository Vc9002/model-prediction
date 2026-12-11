from __future__ import annotations

import importlib.util
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "plan_lineup_wakes",
    Path(__file__).resolve().parents[1] / "scripts" / "plan_lineup_wakes.py",
)
plan_lineup_wakes = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(plan_lineup_wakes)

plan_wakes = plan_lineup_wakes.plan_wakes
WAKE_LEAD_MINUTES = plan_lineup_wakes.WAKE_LEAD_MINUTES

# Fixed reference instant: 2026-08-19 00:00 UTC == 2026-08-18 20:00 EDT.
NOW = datetime(2026, 8, 19, 0, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _eastern_local_time(monkeypatch):
    """The planner reads the machine's local zone and these cases are written in EDT (the operator's
    machine). A UTC runner such as CI shifted every wake by four hours, so pin the zone where we can."""
    if not hasattr(time, "tzset"):  # Windows: no tzset; the operator's machine is already Eastern
        yield
        return
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def _game(game_pk: int, start_utc: str, state: str = "Pre-Game") -> dict:
    return {
        "gamePk": game_pk,
        "gameDate": start_utc,
        "status": {"detailedState": state},
        "teams": {
            "away": {"team": {"name": f"Away{game_pk}"}},
            "home": {"team": {"name": f"Home{game_pk}"}},
        },
    }


class _Client:
    def __init__(self, games: list[dict]) -> None:
        self._games = games

    def schedule(self, game_date: str) -> list[dict]:
        return [g for g in self._games if str(g["gameDate"]).startswith(game_date)]


def _plan(games, **kwargs):
    return plan_wakes(client=_Client(games), now=NOW, **kwargs)


def test_a_late_west_coast_game_inside_the_sleep_window_gets_a_wake() -> None:
    """06:10 UTC == 02:10 EDT, inside the 01:00-09:00 sleep window. This is
    exactly the systematically-missed case: without a wake, launchd
    coalesces the missed hourly firings into one run after the machine
    wakes, long after first pitch."""
    wakes = _plan([_game(1, "2026-08-19T06:10:00Z")])

    assert len(wakes) == 1
    expected = datetime(2026, 8, 19, 6, 10, tzinfo=UTC) - timedelta(minutes=WAKE_LEAD_MINUTES)
    assert wakes[0]["wake_local"] == expected.astimezone()
    assert wakes[0]["covers"] == ["Away1 @ Home1"]


def test_an_evening_game_outside_the_sleep_window_needs_no_wake() -> None:
    """23:05 UTC == 19:05 EDT. The ordinary hourly firing already covers
    it; scheduling a wake would be pointless power churn."""
    assert _plan([_game(1, "2026-08-19T23:05:00Z")]) == []


def test_games_close_together_coalesce_into_one_wake() -> None:
    """One collector run captures the whole slate, so two games eight
    minutes apart must not produce two wakes."""
    wakes = _plan([_game(1, "2026-08-19T06:10:00Z"), _game(2, "2026-08-19T06:18:00Z")])

    assert len(wakes) == 1
    assert sorted(wakes[0]["covers"]) == ["Away1 @ Home1", "Away2 @ Home2"]


def test_games_far_apart_get_their_own_wakes() -> None:
    # 06:00Z -> 01:25 EDT and 09:00Z -> 04:25 EDT, both inside the window,
    # three hours apart.
    wakes = _plan([_game(1, "2026-08-19T06:00:00Z"), _game(2, "2026-08-19T09:00:00Z")])

    assert len(wakes) == 2


def test_a_wake_landing_just_before_the_sleep_window_is_left_to_the_hourly_job() -> None:
    """05:00Z wakes at 00:25 EDT, 35 minutes before the 01:00 window opens.
    The machine is still awake then, so the ordinary hourly firing covers
    it and no power event is needed."""
    assert _plan([_game(1, "2026-08-19T05:00:00Z")]) == []


def test_a_started_game_is_never_scheduled_for() -> None:
    """Its order is already recoverable from the final boxscore; waking the
    machine for it buys nothing."""
    assert _plan([_game(1, "2026-08-19T06:10:00Z", state="In Progress")]) == []


def test_a_window_already_past_is_not_scheduled() -> None:
    """A game starting 10 minutes from now cannot have a useful wake
    scheduled 35 minutes before it — that moment is in the past."""
    soon = (NOW + timedelta(minutes=10)).isoformat().replace("+00:00", "Z")
    assert _plan([_game(1, soon)]) == []


def test_tomorrow_utc_is_searched_so_late_local_games_are_not_missed() -> None:
    """A late local game belongs to the NEXT UTC date: 2026-08-20T06:10Z is
    01:35 EDT on the 20th. Searching only today's UTC schedule would
    silently miss precisely the late games this planner exists to
    protect."""
    wakes = _plan([_game(1, "2026-08-20T06:10:00Z")])

    assert len(wakes) == 1
    assert wakes[0]["covers"] == ["Away1 @ Home1"]


def test_cancel_own_events_never_touches_foreign_events() -> None:
    """`pmset schedule cancelall` deletes every power event on the system --
    a previous version did exactly that. Found by code review 2026-08-19.
    The cancel must be scoped to OWNER_TAG events only."""
    calls: list[list[str]] = []
    from subprocess import CompletedProcess

    def fake_run(args, **kwargs):
        calls.append(args)
        if args[:2] == ["pmset", "-g"]:
            return CompletedProcess(
                args,
                0,
                stdout=(
                    "[0]  wakeorpoweron at 08/19/26 03:30:00 by 'mlb-lineup-capture'\n"
                    "[1]  wake at 08/19/26 07:00:00 by 'com.apple.alarm.user-visible'\n"
                    "[2]  wakeorpoweron at 08/20/26 03:45:00 by 'mlb-lineup-capture'\n"
                ),
                stderr="",
            )
        return CompletedProcess(args, 0, stdout="", stderr="")

    cancelled = plan_lineup_wakes._cancel_own_events(run=fake_run)

    assert cancelled == 2
    assert "cancelall" not in " ".join(" ".join(c) for c in calls)
    assert [
        "pmset",
        "schedule",
        "cancel",
        "wakeorpoweron",
        "08/19/26 03:30:00",
        "mlb-lineup-capture",
    ] in calls
    assert [
        "pmset",
        "schedule",
        "cancel",
        "wakeorpoweron",
        "08/20/26 03:45:00",
        "mlb-lineup-capture",
    ] in calls
    # The foreign alarm event is untouched.
    assert not any("com.apple.alarm" in " ".join(c) for c in calls)


def test_cancel_own_events_aborts_on_an_unparseable_own_line() -> None:
    """Better a stale wake than a destructive guess at someone else's event."""

    from subprocess import CompletedProcess

    def fake_run(args, **kwargs):
        if args[:2] == ["pmset", "-g"]:
            return CompletedProcess(
                args, 0, stdout="[0]  wakeorpoweron GARBLED by 'mlb-lineup-capture'\n", stderr=""
            )
        return CompletedProcess(args, 0, stdout="", stderr="")

    assert plan_lineup_wakes._cancel_own_events(run=fake_run) == -1


def test_planner_scans_yesterdays_utc_card_too() -> None:
    """A 04:40Z game on the 20th lives on the venue-local card for the 19th.
    A planner running after midnight UTC that scanned only today+tomorrow
    would never schedule its wake -- found by code review 2026-08-19."""
    requested = []

    class LateClient:
        def schedule(self, game_date: str) -> list[dict]:
            requested.append(game_date)
            if game_date == "2026-08-19":
                return [_game(1, "2026-08-20T06:10:00Z")]
            return []

    wakes = plan_wakes(client=LateClient(), now=NOW)

    assert "2026-08-18" in requested and "2026-08-19" in requested and "2026-08-20" in requested
    assert len(wakes) == 1
    assert wakes[0]["covers"] == ["Away1 @ Home1"]
