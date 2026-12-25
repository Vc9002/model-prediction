"""The 2027 MLB new-games test's runner, counts, health check and read refusals. Made-up games only."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import mlb_pa_forward_synth as synth
import mlb_pa_forward_world as made
import pytest

DAY = made.OPENING + timedelta(days=1)
SIGNED = {"approver": "made-up approver", "reason": "made up"}
LAST_2027 = date(2027, 9, 26)  # the recorded last day of a window of 2027
windows_only = pytest.mark.skipif(
    sys.platform != "win32", reason="the lock and the priority call are Windows"
)


@pytest.fixture
def forward(monkeypatch: pytest.MonkeyPatch):
    yield made.load(monkeypatch)
    made.unload()


@pytest.fixture
def trial(forward, tmp_path: Path) -> made.Trial:
    return made.Trial(forward, tmp_path)


def test_pinned_versions_and_hash_list_match_the_files(forward) -> None:
    lines = (made.FORWARD / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# Python " + ".".join(map(str, forward.runner.PINNED_PYTHON))
    assert dict(line.split("==") for line in lines[1:]) == forward.runner.PINNED

    forward.hashes.check(forward.runner.RUNNER_FILES, made.FORWARD, "capture")
    listed = set(forward.hashes.listed(forward.runner.RUNNER_FILES))
    assert {p.name for p in made.FORWARD.glob("*.py")} <= listed


def test_start_keeps_only_the_design_rows_and_runs_once(forward, tmp_path: Path) -> None:
    rows = synth.rows()
    early = {**rows[0], "game_pk": 1, "game_start_utc": "2023-09-30T23:05:00Z"}
    late = {**rows[0], "game_pk": 2, "game_start_utc": "2027-01-02T23:05:00Z"}
    unplayed = {**rows[0], "game_pk": 3, "status": "Postponed"}
    data = tmp_path / "design.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in [early, *rows, unplayed, late]), encoding="utf-8")

    found = forward.runner.start(tmp_path / "root", data, tmp_path / "root_copy")

    assert found["history_rows"] == len(rows) + 1
    assert found["played_by_season"] == {"2024": 300, "2025": 80, "2026": 40}
    with pytest.raises(forward.runner.Refused):
        forward.runner.start(tmp_path / "root", data, tmp_path / "root_copy")
    with pytest.raises(forward.runner.Refused):
        forward.runner.start(tmp_path / "other", tmp_path / "missing.jsonl", tmp_path / "other_copy")
    assert not (tmp_path / "other" / "chain.jsonl").exists()


def test_a_morning_saves_the_slate_and_prints_counts_only(trial: made.Trial) -> None:
    yesterday = DAY - timedelta(days=1)
    trial.world.boxes[800000] = made.box_row(800000, yesterday)
    trial.world.games = [
        made.game(800000, yesterday, 101, 102, state="Final", score=(917, 913)),
        made.game(800001, DAY, 101, 102),
        made.game(800002, DAY, 103, 104, starters=(True, False)),
        made.game(800003, DAY, 105, 106, hour=9),
        made.game(800004, DAY, 107, 108, state="Postponed"),
        made.game(800005, DAY, 101, 103, startTimeTBD=True),
        made.game(800006, DAY, 102, 104, kind="S"),
    ]

    assert trial.morning(DAY) == 0

    run = trial.last_run()
    assert run["listed"] == [800001, 800002, 800003, 800004, 800005]
    assert run["forecast"] == [800001, 800002]
    assert run["pairs_p"] == 1
    assert run["causes"] == {
        "800003": "BEFORE_10_ET",
        "800004": "POSTPONED_OR_CANCELLED",
        "800005": "START_TIME_UNSET",
    }
    assert (run["starters_saved"], run["starters_not_named"]) == (3, 1)
    assert run["missing_box"] == [] and run["late_box"] == [] and run["late"] is False
    seen = {row["game_pk"] for row in trial.world.histories[-1]}
    assert 800000 in seen and not seen & set(run["listed"])

    saved = json.loads((trial.root / "days" / DAY.isoformat() / "forecasts.json").read_bytes())
    assert sorted(saved["games"]) == ["800001", "800002"]
    trial.f.mlb_log.check_copy(trial.root, trial.copy)
    text = "\n".join(trial.printed)
    assert not re.search(r"91[37]|\d\.\d{4}", text), text

    # A second pass the same day adds nothing and asks nothing.
    lines, asked = len(trial.records()), len(trial.world.requests)
    assert trial.morning(DAY, 9, 45) == 0
    assert (len(trial.records()), len(trial.world.requests)) == (lines, asked)


def test_a_final_from_earlier_today_stays_out_of_the_history(trial: made.Trial) -> None:
    trial.clean_mornings(1)
    tonight, early = made.box_row(800200, DAY), made.box_row(800201, DAY)
    tonight["game_start_utc"] = f"{DAY}T03:05:00Z"  # 23:05 Eastern yesterday
    early["game_start_utc"] = f"{DAY}T10:05:00Z"  # 06:05 Eastern today, over before the run
    store = trial.root / trial.f.runner.CAPTURE_STORE
    with store.open("a", encoding="utf-8") as handle:
        for row in (tonight, early):
            box = trial.world.copy.compact_game_snapshot(made.feed(row), snapshot_type="made_up")
            box["observed_at_utc"] = made.at(DAY, 8).isoformat()
            handle.write(json.dumps(box) + "\n")
    trial.a_day(DAY, 800100)
    trial.finish(DAY)

    assert trial.morning(DAY) == 0

    seen = {row["game_pk"] for row in trial.world.histories[-1]}
    assert 800200 in seen and 800201 not in seen


def test_missing_box_score_is_retried_at_each_quarter_hour(trial: made.Trial) -> None:
    trial.clean_mornings(1)
    trial.a_day(DAY, 800100)
    trial.finish(DAY + timedelta(days=1))
    trial.world.broken = {800100}
    trial.clock.slept.clear()

    assert trial.morning(DAY + timedelta(days=1)) == 0

    run = trial.last_run()
    assert run["attempts"] == 4 and run["missing_box"] == [800100]
    assert len(trial.clock.slept) == 3 and sum(trial.clock.slept) == pytest.approx(45 * 60, abs=30)
    assert not trial.f.runner.clean(trial.f.mlb_log.runs(trial.records())[-1])


def test_a_box_score_stays_wanted_after_its_game_leaves_the_schedule_reply(trial: made.Trial) -> None:
    trial.clean_mornings(1)
    trial.a_day(DAY, 800100)
    trial.finish(DAY + timedelta(days=1))
    trial.world.broken = {800100}
    assert trial.morning(DAY + timedelta(days=1)) == 0

    later = DAY + timedelta(days=12)
    assert trial.morning(later) == 0
    assert trial.last_run()["missing_box"] == [800100]

    trial.world.broken = set()
    after = later + timedelta(days=1)
    assert trial.morning(after) == 0
    assert trial.world.requests[-2]["again"] == [800100]
    assert trial.last_run()["missing_box"] == []


def _slate(trial: made.Trial, day: date) -> dict:
    return json.loads((trial.root / "days" / day.isoformat() / "slate.json").read_bytes())


def test_the_slate_records_which_schedule_reply_made_it_and_its_age(trial: made.Trial) -> None:
    trial.clean_mornings(1)
    used = _slate(trial, made.OPENING)["schedule_reply"]
    assert (used["attempt"], used["attempts"]) == (1, 1) and 0 <= used["age_seconds"] < 60

    # A missing box score keeps the morning asking, and every schedule request after the first fails.
    trial.a_day(DAY, 800100)
    trial.finish(DAY + timedelta(days=1))
    trial.world.broken = {800100}
    morning = DAY + timedelta(days=1)
    trial.world.games.append(made.game(800101, morning, 101, 102))
    real, asked = trial.world.capture, []

    def once(request: dict) -> dict:
        if request["op"] == "schedule":
            asked.append(request)
            trial.world.schedule_fails = len(asked) > 1
        return real(request)

    trial.world.capture = once
    assert trial.morning(morning) == 0

    used = _slate(trial, morning)["schedule_reply"]
    assert (used["attempt"], used["attempts"]) == (1, 4)
    assert used["age_seconds"] == pytest.approx(45 * 60, abs=60)
    assert used["observed_at_utc"] < trial.last_run()["saved_utc"] and used["sha256"] == "x"


def test_a_game_without_a_start_time_is_a_miss_with_its_reason(trial: made.Trial) -> None:
    last = trial.clean_mornings(3)
    day = last + timedelta(days=1)
    trial.a_day(day, 800500)
    trial.finish(day)
    trial.world.games.append(made.game(801200, day, 103, 104, startTimeTBD=True))
    assert trial.morning(day) == 0

    assert trial.last_run()["causes"] == {"801200": "START_TIME_UNSET"}
    # The nine are the put-off games that make the first clean morning a full day.
    missed = {"START_TIME_UNSET": 1, "POSTPONED_OR_CANCELLED": 9}
    assert trial.f.runner.counts(trial.root)["not_forecast"] == missed
    assert trial.f.runner.clean_in_a_row(trial.records()) == 0

    games = {}
    for listed in trial.world.games:
        teams = {side: {**team, "score": 2} for side, team in listed["teams"].items()}
        status = {"abstractGameState": "Final", "detailedState": "Final"}
        games[listed["gamePk"]] = {**listed, "teams": teams, "status": status}
    # Played before 10:00 ET after all: the morning had no start time, so it is still a miss.
    games[801200]["gameDate"] = made.game(801200, day, 103, 104, hour=9)["gameDate"]
    rows, counts = trial.f.read_forward.sample(trial.root, trial.records(), games)

    assert 801200 not in [r["pk"] for r in rows]
    assert counts["seasons"][2027] == {"played": 5, "pairs": 4, "scored": False}


def _doubleheader(day, first: dict | None = None, second: dict | None = None) -> list[dict]:
    """Two games of one pair of clubs; the second has no time of its own unless `second` gives one."""
    one = made.game(801300, day, 103, 104, hour=13)
    two = made.game(801301, day, 103, 104, startTimeTBD=True)
    one.update({"doubleHeader": "Y", "gameNumber": 1, **(first or {})})
    two.update({"doubleHeader": "Y", "gameNumber": 2, **(second or {})})
    return [one, two]


def _status(**extra) -> dict:
    return {"abstractGameState": "Preview", "detailedState": "Scheduled", **extra}


# A time of its own before 10:00 ET and no TBD flag: for a second game it is only a placeholder.
BEFORE_TEN = {"status": _status(), "gameDate": f"{DAY.isoformat()}T07:33:00Z"}

# The shapes an unset time could take. None has been seen on a live reply.
UNSET = {
    "marked to be decided": {},
    "no time at all": {"status": _status(), "gameDate": None},
    "a time on another date": {"status": _status(), "gameDate": "2027-01-01T03:33:00Z"},
    "a time before 10:00 ET": BEFORE_TEN,
}


@pytest.mark.parametrize("second", UNSET.values(), ids=UNSET)
def test_the_second_game_of_a_doubleheader_goes_by_the_first(trial: made.Trial, second: dict) -> None:
    games = _doubleheader(DAY, second=second)
    trial.world.games = games
    assert trial.morning(DAY) == 0

    run = trial.last_run()
    assert run["forecast"] == [801300, 801301] and run["causes"] == {}
    slate = json.loads((trial.root / "days" / DAY.isoformat() / "slate.json").read_bytes())["games"]
    assert [g["game_start_utc"] for g in slate] == [games[0]["gameDate"]] * 2
    assert [g.get("start_is_game_one") for g in slate] == [None, 801300]


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ({"status": _status(startTimeTBD=True)}, {}, ["START_TIME_UNSET", "START_TIME_UNSET"]),
        ({"status": _status(detailedState="Postponed")}, {}, ["POSTPONED_OR_CANCELLED", "START_TIME_UNSET"]),
        ({}, {"doubleHeader": "N"}, [None, "START_TIME_UNSET"]),
        ({}, {"gameNumber": 1}, [None, "START_TIME_UNSET"]),
        ({"gameNumber": 2}, {}, [None, "START_TIME_UNSET"]),
        ({"doubleHeader": "N"}, {}, [None, "START_TIME_UNSET"]),
        ({"teams": made.game(0, DAY, 105, 106)["teams"]}, {}, [None, "START_TIME_UNSET"]),
        ({"doubleHeader": "S"}, {"doubleHeader": "S"}, [None, None]),
        ({"status": _status(startTimeTBD=True)}, BEFORE_TEN, ["START_TIME_UNSET", "START_TIME_UNSET"]),
        (
            {"status": _status(detailedState="Postponed")},
            BEFORE_TEN,
            ["POSTPONED_OR_CANCELLED", "START_TIME_UNSET"],
        ),
        ({}, {**BEFORE_TEN, "doubleHeader": "S"}, [None, None]),
        ({}, {**BEFORE_TEN, "doubleHeader": "N"}, [None, "BEFORE_10_ET"]),
    ],
)
def test_which_second_games_can_go_by_a_first(
    trial: made.Trial, first: dict, second: dict, expected: list
) -> None:
    reply = {"dates": [{"games": _doubleheader(DAY, first, second)}]}
    _, causes, _ = trial.f.runner.slate_of(reply, DAY, made.at(DAY))
    assert [causes.get(801300), causes.get(801301)] == expected


@pytest.mark.parametrize("second", [{}, BEFORE_TEN], ids=["marked to be decided", "a time before 10:00 ET"])
def test_a_second_game_must_be_saved_before_the_first_one_starts(trial: made.Trial, second: dict) -> None:
    trial.world.games = _doubleheader(DAY, second=second)
    real = trial.world.forecaster

    def slow(request: dict) -> dict:
        trial.clock.now = made.at(DAY, 13, 1)
        return real(request)

    trial.world.forecaster = slow
    assert trial.morning(DAY) == 0
    assert trial.last_run()["causes"] == {"801300": "STARTED_BEFORE_SAVE", "801301": "STARTED_BEFORE_SAVE"}
    assert trial.last_run()["forecast"] == []

    # A run that comes too close to the first game leaves both out.
    reply = {"dates": [{"games": _doubleheader(DAY, second=second)}]}
    _, causes, _ = trial.f.runner.slate_of(reply, DAY, made.at(DAY, 12, 55))
    assert causes == {801300: "STARTS_TOO_SOON", 801301: "STARTS_TOO_SOON"}


def test_a_second_game_listed_from_ten_keeps_its_own_start(trial: made.Trial) -> None:
    own = f"{DAY.isoformat()}T14:00:00Z"  # 10:00 ET
    games = _doubleheader(DAY, second={"status": _status(), "gameDate": own})
    eligible, causes, _ = trial.f.runner.slate_of({"dates": [{"games": games}]}, DAY, made.at(DAY, 8))
    assert causes == {}
    assert [g["game_start_utc"] for g in eligible] == [games[0]["gameDate"], own]
    assert [g.get("start_is_game_one") for g in eligible] == [None, None]


def test_a_second_game_is_not_outside_the_test_because_the_first_is_early(trial: made.Trial) -> None:
    games = _doubleheader(DAY)
    games[0]["gameDate"] = made.game(801300, DAY, 103, 104, hour=9)["gameDate"]
    eligible, causes, _ = trial.f.runner.slate_of({"dates": [{"games": games}]}, DAY, made.at(DAY, 8))
    assert causes == {801300: "BEFORE_10_ET"}
    assert [g["game_pk"] for g in eligible] == [801301]


def test_a_morning_without_a_schedule_or_a_forecast_saves_nothing(trial: made.Trial) -> None:
    trial.world.games = [made.game(800001, DAY, 101, 102)]
    trial.world.schedule_fails = True
    assert trial.morning(DAY) == trial.f.runner.EXIT_FAILED
    assert len(trial.clock.slept) == 3

    trial.world.schedule_fails, trial.world.forecast_fails = False, True
    assert trial.morning(DAY, 9, 50) == trial.f.runner.EXIT_FAILED
    assert [r["kind"] for r in trial.records()] == ["start", "failed", "failed"]
    assert not (trial.root / "days").exists()
    first, second = trial.records()[1:]
    assert first["event_id"] == second["event_id"] == DAY.isoformat()
    assert (first["data"]["cause"], second["data"]["cause"]) == ("NO_SCHEDULE", "FORECAST_FAILED")
    assert first["data"]["detail"].startswith("schedule: ")
    assert trial.f.mlb_log.verify(trial.copy) == trial.records()  # the second copy keeps up
    assert trial.f.runner.counts(trial.root)["failed_mornings"] == {"FORECAST_FAILED": 1}

    # The day can still be saved; then it is not a failed morning, and a failed line never counts as one.
    trial.world.forecast_fails = False
    assert trial.morning(DAY, 9, 55) == 0
    assert trial.f.runner.counts(trial.root)["failed_mornings"] == {}
    assert trial.f.runner.counts(trial.root)["runs"] == 1


def test_an_unexpected_error_leaves_its_cause_and_still_surfaces(trial: made.Trial) -> None:
    trial.world.games = [made.game(800001, DAY, 101, 102)]

    def broken(request: dict) -> dict:
        raise KeyError("a value that must not be logged")

    trial.world.forecaster = broken
    with pytest.raises(KeyError):
        trial.morning(DAY)

    last = trial.records()[-1]
    assert (last["kind"], last["data"]) == ("failed", {"cause": "ERROR", "detail": "KeyError"})
    assert trial.f.runner.clean_in_a_row(trial.records()) == 0


def test_clock_guards(trial: made.Trial) -> None:
    trial.world.games = [made.game(800001, DAY, 101, 102)]
    with pytest.raises(trial.f.runner.Refused):
        trial.morning(DAY, 8, 30)
    assert trial.morning(made.OPENING - timedelta(days=30)) == trial.f.runner.EXIT_CLOCK

    real = trial.world.capture

    def stamped_ahead(request: dict) -> dict:
        reply = real(request)
        if request["op"] == "schedule":
            reply["observed_at_utc"] = made.at(DAY, 23).isoformat()
        return reply

    trial.world.capture = stamped_ahead
    assert trial.morning(DAY) == trial.f.runner.EXIT_CLOCK
    assert [(r["kind"], r["data"].get("cause")) for r in trial.records()] == [
        ("start", None),
        ("failed", "INPUT_STAMPED_LATE"),
    ]


def test_a_slow_clock_is_logged_without_lowering_the_bar(trial: made.Trial) -> None:
    last = trial.clean_mornings(3)
    kinds = [r["kind"] for r in trial.records()]

    # A date before the newest line's: nothing is filed under it.
    assert trial.morning(last - timedelta(days=1)) == trial.f.runner.EXIT_CLOCK
    assert [r["kind"] for r in trial.records()] == kinds

    # The right date, hours behind the newest line. Twice: the first try's line must not hide the second.
    day = last + timedelta(days=1)
    trial.a_day(day, 800500)
    assert trial.morning(day, 12) == 0
    later = day + timedelta(days=1)
    trial.clock.now = made.at(later, 15)
    trial.f.runner.void(trial.root, day, **SIGNED, clock=trial.clock)
    trial.a_day(later, 800600)
    for minute in (0, 1):
        assert trial.morning(later, 9, minute) == trial.f.runner.EXIT_CLOCK
    assert [r["data"]["cause"] for r in trial.records()[-2:]] == ["CLOCK_BEHIND", "CLOCK_BEHIND"]


def test_a_game_that_begins_before_the_save_is_not_kept(trial: made.Trial) -> None:
    trial.world.games = [made.game(800001, DAY, 101, 102, hour=11), made.game(800002, DAY, 103, 104)]
    real = trial.world.forecaster

    def slow(request: dict) -> dict:
        trial.clock.now = made.at(DAY, 11, 1)
        return real(request)

    trial.world.forecaster = slow
    assert trial.morning(DAY) == 0

    run = trial.last_run()
    assert run["forecast"] == [800002] and run["causes"] == {"800001": "STARTED_BEFORE_SAVE"}
    saved = json.loads((trial.root / "days" / DAY.isoformat() / "forecasts.json").read_bytes())
    assert list(saved["games"]) == ["800002"]


@pytest.mark.parametrize(
    ("victim", "old", "new"),
    [
        ("days/2027-04-01/forecasts.json", b"4.111111", b"4.211111"),
        ("history/pre2027.jsonl", b"101", b"109"),
        ("chain.jsonl", b'"late":false', b'"late":true'),
    ],
)
def test_a_changed_saved_file_stops_the_next_morning(
    trial: made.Trial, victim: str, old: bytes, new: bytes
) -> None:
    trial.clean_mornings(1)
    path = trial.root / victim
    assert old in path.read_bytes()
    path.write_bytes(path.read_bytes().replace(old, new, 1))
    with pytest.raises(trial.f.mlb_log.ChainError):
        trial.morning(DAY)


def test_halt_file_and_changed_code_stop_the_runner(trial: made.Trial, tmp_path: Path, monkeypatch) -> None:
    changed = tmp_path / "list.sha256"
    changed.write_bytes(trial.f.runner.RUNNER_FILES.read_bytes() + b"\n")
    monkeypatch.setattr(trial.f.runner, "RUNNER_FILES", changed)
    with pytest.raises(trial.f.runner.Halt, match="not the accepted one"):
        trial.morning(made.OPENING)

    trial.f.runner.accept_code(trial.root, **SIGNED, clock=trial.clock)
    trial.world.games = []
    assert trial.morning(made.OPENING) == 0

    trial.f.runner.halt(trial.root, "made up")
    with pytest.raises(trial.f.runner.Halt):
        trial.morning(DAY)


@pytest.mark.parametrize(("games", "seasons"), [(2112, [2027]), (2111, [2027, 2028])])
def test_window_needs_seven_clean_mornings_and_is_fixed_once(
    trial: made.Trial, games: int, seasons: list
) -> None:
    runner = trial.f.runner
    first, end = made.OPENING + timedelta(days=7), date(2027, 9, 26)

    def season(request: dict) -> dict:
        assert request == {"op": "season", "start_date": first.isoformat(), "end_date": end.isoformat()}
        listed = [made.game(pk, first, 101, 102) for pk in range(games)]
        return {"games": [*listed, made.game(999999, first, 101, 102, state="Cancelled")]}

    last = trial.clean_mornings(6)
    with pytest.raises(runner.Refused, match="there are 6"):
        runner.set_window(trial.root, last + timedelta(days=1), end, clock=trial.clock, capture=season)
    day = last + timedelta(days=1)
    trial.a_day(day, 800500)
    trial.finish(day)
    assert trial.morning(day) == 0

    for other in (day, first + timedelta(days=1)):
        with pytest.raises(runner.Refused, match="next date after today"):
            runner.set_window(trial.root, other, end, clock=trial.clock, capture=season)
    found = runner.set_window(trial.root, first, end, clock=trial.clock, capture=season)
    assert (found["games_scheduled"], found["seasons"]) == (games, seasons)
    with pytest.raises(runner.Refused, match="already set"):
        runner.set_window(trial.root, first, end, clock=trial.clock, capture=season)
    if 2028 in seasons:
        with pytest.raises(runner.Refused):
            runner.extend(trial.root, date(2029, 9, 30), **SIGNED, clock=trial.clock)
        runner.extend(trial.root, date(2028, 9, 30), **SIGNED, clock=trial.clock)


@pytest.mark.parametrize("eighth", ["failed", "not run yet"])
def test_window_is_refused_on_a_morning_with_no_saved_run(trial: made.Trial, eighth: str) -> None:
    runner = trial.f.runner
    day = trial.clean_mornings(7) + timedelta(days=1)
    trial.a_day(day, 800500)
    trial.finish(day)
    if eighth == "failed":
        trial.world.forecast_fails = True
        assert trial.morning(day) == runner.EXIT_FAILED
    else:
        trial.clock.now = made.at(day)

    with pytest.raises(runner.Refused, match="this morning has no saved run"):
        runner.set_window(
            trial.root,
            day + timedelta(days=1),
            date(2027, 9, 26),
            clock=trial.clock,
            capture=lambda request: {"games": []},
        )

    assert not any(r["kind"] == "window" for r in trial.records())


@pytest.mark.parametrize(
    ("needed", "unforecast", "runs_on"),
    [(3, 0, False), (4, 0, True), (3, 1, True)],
    ids=["enough pairs", "too few pairs", "under 90% of the season"],
)
def test_a_window_of_2027_alone_runs_on_only_when_2027_falls_short(
    trial: made.Trial, monkeypatch: pytest.MonkeyPatch, needed: int, unforecast: int, runs_on: bool
) -> None:
    first = _window_of_2027(trial)
    # One game without a final and no saved forecast, and `unforecast` played with no morning run.
    later = first + timedelta(days=40)
    trial.world.games.append(made.game(800800, later, 101, 102))
    for number in range(unforecast):
        trial.world.games.append(made.game(800900 + number, later, 103, 104, state="Final", score=(1, 0)))
    monkeypatch.setattr(trial.f.read_forward, "MIN_PAIRS", needed)

    trial.clock.now = made.at(LAST_2027 + timedelta(days=1), 12)
    if runs_on:
        _extend(trial)
        assert trial.records()[-1]["kind"] == "extend"
    else:
        with pytest.raises(trial.f.runner.Refused, match="3 pairs.*does not run on"):
            _extend(trial)
        assert trial.records()[-1]["kind"] != "extend"


def test_a_window_of_2027_alone_is_not_run_on_before_its_last_day_has_passed(
    trial: made.Trial, monkeypatch: pytest.MonkeyPatch
) -> None:
    _window_of_2027(trial)
    monkeypatch.setattr(trial.f.read_forward, "MIN_PAIRS", 4)  # 2027 falls short

    trial.clock.now = made.at(LAST_2027, 23)  # already the next date in UTC
    with pytest.raises(trial.f.runner.Refused, match="has not passed"):
        _extend(trial)
    assert trial.records()[-1]["kind"] != "extend"

    trial.clock.now = made.at(LAST_2027 + timedelta(days=1), 0, 1)
    _extend(trial)
    assert trial.records()[-1]["kind"] == "extend"


@pytest.mark.parametrize(
    ("abstract", "state", "holds"),
    [("Preview", "Scheduled", True), ("Live", "Suspended", False), ("Final", "Postponed", False)],
    ids=["still to be finished", "never finished", "called off"],
)
def test_a_saved_forecast_without_a_final_holds_a_2027_window(
    trial: made.Trial, monkeypatch: pytest.MonkeyPatch, abstract: str, state: str, holds: bool
) -> None:
    _window_of_2027(trial)
    monkeypatch.setattr(trial.f.read_forward, "MIN_PAIRS", 4)  # 2027 falls short
    forecast = next(listed for listed in trial.world.games if listed["gamePk"] == 800700)
    forecast["status"] = {"abstractGameState": abstract, "detailedState": state}
    trial.clock.now = made.at(LAST_2027 + timedelta(days=1), 12)

    if holds:
        with pytest.raises(trial.f.runner.Refused, match="waiting for a final: 1"):
            _extend(trial)
        assert trial.records()[-1]["kind"] != "extend"
        forecast["status"] = {"abstractGameState": "Final", "detailedState": "Final"}
    _extend(trial)
    assert trial.records()[-1]["kind"] == "extend"


def test_a_window_through_2028_takes_its_last_day_without_a_count(trial: made.Trial) -> None:
    _windowed(trial)

    def none(request: dict) -> dict:
        raise AssertionError(request)

    trial.f.runner.extend(trial.root, date(2028, 9, 30), **SIGNED, clock=trial.clock, capture=none)
    assert [r["kind"] for r in trial.records()].count("extend") == 1


def test_the_seven_start_with_the_first_full_day(trial: made.Trial) -> None:
    runner = trial.f.runner
    opening_night = made.OPENING
    trial.a_day(opening_night, 800900)
    assert trial.morning(opening_night) == 0
    assert runner.clean(trial.f.mlb_log.runs(trial.records())[-1])
    assert runner.clean_in_a_row(trial.records()) == 0

    # Ten listed games is the full day. The one-game mornings after it count.
    trial.world.games += [
        made.game(810100 + n, opening_night + timedelta(days=1), 103, 104, state="Postponed")
        for n in range(9)
    ]
    for i in range(1, 7):
        day = opening_night + timedelta(days=i)
        trial.a_day(day, 800900 + i)
        trial.finish(day)
        assert trial.morning(day) == 0
    assert runner.clean_in_a_row(trial.records()) == 6


def test_a_morning_that_saved_no_forecast_is_not_clean(trial: made.Trial) -> None:
    runner = trial.f.runner
    last = trial.clean_mornings(3)
    trial.finish(last + timedelta(days=1))
    assert trial.morning(last + timedelta(days=1)) == 0  # nothing listed
    assert trial.last_run()["forecast"] == []
    assert runner.clean_in_a_row(trial.records()) == 0


def test_void_breaks_the_run_of_clean_mornings(trial: made.Trial) -> None:
    runner = trial.f.runner
    last = trial.clean_mornings(3)
    assert runner.clean_in_a_row(trial.records()) == 3
    runner.void(trial.root, last - timedelta(days=1), **SIGNED, clock=trial.clock)
    assert runner.clean_in_a_row(trial.records()) == 1
    for day in (last - timedelta(days=1), last + timedelta(days=5)):
        with pytest.raises(runner.Refused):
            runner.void(trial.root, day, **SIGNED, clock=trial.clock)


def test_added_commands_need_a_name_and_a_reason_and_change_no_saved_forecast(
    trial: made.Trial,
) -> None:
    _windowed(trial)
    runner = trial.f.runner

    def saved() -> dict:
        return {
            str(path): path.read_bytes()
            for folder in (trial.root, trial.copy)
            for path in (folder / "days").rglob("*")
            if path.is_file()
        }

    before, chain = saved(), (trial.root / "chain.jsonl").read_bytes()
    assert before
    added = (
        (runner.void, (trial.root, made.OPENING)),
        (runner.extend, (trial.root, date(2028, 9, 30))),
        (runner.accept_code, (trial.root,)),
    )
    for command, args in added:
        for approver, reason in (("", "made up"), ("made-up approver", "  ")):
            with pytest.raises(runner.Refused, match="both needed"):
                command(*args, approver=approver, reason=reason, clock=trial.clock)
    assert (trial.root / "chain.jsonl").read_bytes() == chain

    for command, args in added:
        command(*args, **SIGNED, clock=trial.clock)

    lines = trial.records()[-3:]
    assert [r["kind"] for r in lines] == ["void", "extend", "code"]
    assert all({k: r["data"][k] for k in SIGNED} == SIGNED for r in lines)
    assert saved() == before
    assert (trial.root / "chain.jsonl").read_bytes().startswith(chain)


def test_counts_show_no_forecast_and_count_changed_starters(trial: made.Trial) -> None:
    trial.clean_mornings(1)
    # The box score of the first game has another starter than the one the schedule named.
    swapped = made.box_row(800000, made.OPENING)
    order = [101 * 100 + 61, *swapped["home"]["pitcher_order"]]
    trial.world.boxes[800000] = {**swapped, "home": {**swapped["home"], "pitcher_order": order}}
    trial.finish(DAY)
    assert trial.morning(DAY) == 0

    found = trial.f.runner.counts(trial.root)

    assert found["runs"] == 2 and found["games_forecast"] == 1 and found["starters_changed"] >= 1
    assert found["history_games_by_season"] == {"2024": 300, "2025": 80, "2026": 40}
    assert not re.search(r"\d\.\d{4}", json.dumps(found))


def _drop_last_line(chain: Path) -> None:
    chain.write_bytes(b"".join(chain.read_bytes().splitlines(keepends=True)[:-1]))


def _saved(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["log_lost_its_last_line", "log_is_gone", "copy_has_another_line"])
def test_a_morning_does_nothing_when_the_second_copy_has_more(trial: made.Trial, fault: str) -> None:
    trial.clean_mornings(1)
    if fault == "log_lost_its_last_line":
        _drop_last_line(trial.root / "chain.jsonl")
    elif fault == "log_is_gone":
        (trial.root / "chain.jsonl").unlink()
    else:
        trial.f.mlb_log.append(trial.copy, "void", "2027-04-01", {}, now=trial.clock())
    before = _saved(trial.root), _saved(trial.copy), len(trial.world.requests)

    with pytest.raises(trial.f.mlb_log.ChainError, match="lines the log does not"):
        trial.morning(made.OPENING, hour=9, minute=30)

    assert (_saved(trial.root), _saved(trial.copy), len(trial.world.requests)) == before


@pytest.mark.parametrize("state", ["behind", "missing", "unreachable", "torn"])
def test_a_copy_that_says_nothing_against_the_log_does_not_stop_a_morning(
    trial: made.Trial, state: str
) -> None:
    trial.clean_mornings(1)
    other = trial.copy / "chain.jsonl"
    if state == "behind":
        _drop_last_line(other)
    elif state == "missing":
        shutil.rmtree(trial.copy)
    elif state == "unreachable":
        other.unlink()
        other.mkdir()  # reading it is an OSError, as a drive that is gone would be
    else:
        other.write_bytes(other.read_bytes() + b'{"seq":')
    trial.a_day(DAY, 800100)
    trial.finish(DAY)

    assert trial.morning(DAY) == 0

    assert trial.last_run()["forecast"] == [800100]
    if state == "unreachable":
        assert any(line.startswith("second copy failed") for line in trial.printed)
    else:
        assert other.read_bytes() == (trial.root / "chain.jsonl").read_bytes()


def test_a_damaged_second_copy_is_left_as_it_is(trial: made.Trial) -> None:
    trial.clean_mornings(2)
    other = trial.copy / "chain.jsonl"
    other.write_bytes(other.read_bytes().replace(b'"seq":1', b'"seq":7'))
    _drop_last_line(trial.root / "chain.jsonl")  # the copy may be all that still holds that line
    before = _saved(trial.root), _saved(trial.copy), len(trial.world.requests)

    with pytest.raises(trial.f.mlb_log.ChainError, match="second copy of the log is damaged"):
        trial.morning(made.OPENING + timedelta(days=1), hour=9, minute=30)

    assert (_saved(trial.root), _saved(trial.copy), len(trial.world.requests)) == before


def test_a_morning_alerts_on_a_lost_second_copy_before_writing_it_again(trial: made.Trial) -> None:
    trial.clean_mornings(1)
    alerts = trial.root / "ALERT.txt"
    assert not alerts.exists()  # the first morning had no copy to lose
    shutil.rmtree(trial.copy)
    trial.a_day(DAY, 800100)
    trial.finish(DAY)

    assert trial.morning(DAY) == 0

    said = alerts.read_text(encoding="utf-8")
    assert "ALERT: the second copy of the log was missing" in trial.printed
    assert "the second copy of the log was missing" in said
    assert (trial.copy / "chain.jsonl").read_bytes() == (trial.root / "chain.jsonl").read_bytes()
    assert trial.morning(DAY, 9, 30) == 0 and alerts.read_text(encoding="utf-8") == said


def test_start_refuses_when_a_second_copy_is_there(trial: made.Trial) -> None:
    trial.clean_mornings(1)
    shutil.rmtree(trial.root)
    before = _saved(trial.copy)

    with pytest.raises(trial.f.runner.Refused, match="second copy"):
        trial.f.runner.start(trial.root, trial.data, trial.copy, clock=trial.clock)

    assert not (trial.root / "chain.jsonl").exists() and _saved(trial.copy) == before


@windows_only
def test_command_line_halts_when_the_second_copy_has_more(forward, tmp_path: Path, monkeypatch) -> None:
    command = forward.run_forward
    monkeypatch.setattr(command, "quiet", lambda: None)
    monkeypatch.setattr(forward.runner, "check_versions", lambda: None)
    trial = made.Trial(forward, tmp_path)
    trial.clean_mornings(1)
    real = forward.runner.morning
    fakes = {"clock": trial.clock, "sleep": trial.clock.sleep, "out": trial.printed.append}
    fakes |= {"capture": trial.world.capture, "forecaster": trial.world.forecaster}
    monkeypatch.setattr(forward.runner, "morning", lambda root, copy, **more: real(root, copy, **fakes))
    _drop_last_line(trial.root / "chain.jsonl")
    log_before = (trial.root / "chain.jsonl").read_bytes()
    halted = trial.root / "HALT.txt"

    signed = ["--approver", "made up", "--reason", "made up"]
    for added in (["morning"], ["void", "2027-04-01", *signed], ["accept-code", *signed]):
        assert command.main(["--root", str(trial.root), *added]) == command.runner.EXIT_HALTED
        assert "lines the log does not" in halted.read_text(encoding="utf-8")
        assert (trial.root / "chain.jsonl").read_bytes() == log_before
        halted.unlink()


# --- health -------------------------------------------------------------------------------------


def _health(trial: made.Trial, day: date, hour: int = 11) -> list[str]:
    trial.clock.now = made.at(day, hour)
    return trial.f.health.check(trial.root, trial.copy, clock=trial.clock, capture=trial.world.capture)


def test_health_is_quiet_after_a_clean_morning(trial: made.Trial) -> None:
    last = trial.clean_mornings(3)
    assert _health(trial, last) == []
    trial.clock.now = made.at(last, 11)
    said: list[str] = []
    args = {"clock": trial.clock, "capture": trial.world.capture, "out": said.append}
    assert trial.f.health.run(trial.root, trial.copy, **args) == 0
    assert said == ["health: 0 alerts"] and not (trial.root / "ALERT.txt").exists()


def test_health_sees_a_morning_that_never_ran(trial: made.Trial) -> None:
    last = trial.clean_mornings(1)
    missed = [last + timedelta(days=i) for i in range(1, 5)]
    for i, day in enumerate(missed):
        trial.world.games.append(made.game(800900 + i, day, 101, 102))

    # Before 10:30 the day itself is not yet due.
    assert missed[-1].isoformat() not in " ".join(_health(trial, missed[-1], hour=10))

    said: list[str] = []
    trial.clock.now = made.at(missed[-1], 11)
    args = {"clock": trial.clock, "capture": trial.world.capture, "out": said.append}
    assert trial.f.health.run(trial.root, trial.copy, **args) == 1

    text = "\n".join(said)
    assert f"dates with games and no saved run: {', '.join(d.isoformat() for d in missed)}" in text
    assert "4 game dates in a row without a forecast" in text
    assert (trial.root / "ALERT.txt").read_text(encoding="utf-8").count("\n") == len(said) - 1


def test_health_reports_a_stop_a_lost_copy_and_no_schedule(trial: made.Trial) -> None:
    last = trial.clean_mornings(1)
    trial.f.runner.halt(trial.root, "made up")
    (trial.copy / "chain.jsonl").unlink()
    trial.world.capture = lambda request: (_ for _ in ()).throw(subprocess.TimeoutExpired("x", 1))

    text = "\n".join(_health(trial, last))

    assert "HALT.txt is there" in text and "second copy" in text and "no schedule" in text


def test_health_alerts_when_no_morning_has_ever_run(trial: made.Trial) -> None:
    days = [made.OPENING + timedelta(days=i) for i in range(4)]
    trial.world.games = [made.game(800900 + i, day, 101, 102) for i, day in enumerate(days)]

    text = "\n".join(_health(trial, days[-1]))

    assert f"dates with games and no saved run: {', '.join(d.isoformat() for d in days)}" in text
    assert "4 game dates in a row without a forecast" in text


@pytest.mark.parametrize("name", ["days/2027-04-01/forecasts.json", "history/pre2027.jsonl"])
def test_health_compares_the_second_copy_by_hash(trial: made.Trial, name: str) -> None:
    last = trial.clean_mornings(1)
    path = trial.copy / name
    path.write_bytes(path.read_bytes() + b" ")

    found = _health(trial, last)

    assert len(found) == 1 and found[0].startswith("second copy: "), found


def test_health_reports_a_test_never_started(forward, tmp_path: Path) -> None:
    found = forward.health.check(tmp_path, tmp_path / "copy", clock=made.Clock(made.at(DAY)), capture=None)
    assert found == ["the test has not been started"]


# --- the read's refusals ------------------------------------------------------------------------


def _windowed(trial: made.Trial) -> None:
    last = trial.clean_mornings(7)
    listed = list(trial.world.games)
    trial.f.runner.set_window(
        trial.root,
        last + timedelta(days=1),
        date(2027, 9, 26),
        clock=trial.clock,
        capture=lambda request: {"games": listed * 302},
    )


def _window_of_2027(trial: made.Trial) -> date:
    """A window of 2027 alone with three saved forecasts, their games finished; returns its first date."""
    first = trial.clean_mornings(7) + timedelta(days=1)
    season = [made.game(pk, first, 101, 102) for pk in range(2112)]  # enough games for 2027 alone
    trial.f.runner.set_window(
        trial.root, first, LAST_2027, clock=trial.clock, capture=lambda request: {"games": season}
    )
    assert trial.records()[-1]["data"]["seasons"] == [2027]
    for number in range(3):
        day = first + timedelta(days=number)
        trial.a_day(day, 800700 + number)
        trial.finish(day)
        assert trial.morning(day) == 0
    trial.finish(first + timedelta(days=3))
    for listed in trial.world.games:
        for side in listed["teams"].values():
            side["score"] = 2
    return first


def _extend(trial: made.Trial) -> None:
    trial.f.runner.extend(
        trial.root, date(2028, 9, 30), **SIGNED, clock=trial.clock, capture=trial.world.capture
    )


def _read(trial: made.Trial, day: date) -> int:
    trial.clock.now = made.at(day, 12)
    return trial.f.read_forward.read(
        trial.root, trial.copy, clock=trial.clock, capture=trial.world.capture, out=trial.printed.append
    )


def test_read_date_is_the_first_monday_two_weeks_on_and_never_early(forward) -> None:
    read_date = forward.read_forward.read_date
    assert read_date(date(2027, 9, 26)) == date(2027, 10, 11)
    assert read_date(date(2027, 9, 1)) == date(2027, 10, 11)
    assert read_date(date(2028, 9, 26)) == date(2028, 10, 16)


def test_read_refuses_without_a_window_early_and_with_a_game_open(trial: made.Trial) -> None:
    refused = trial.f.runner.Refused
    with pytest.raises(refused, match="window"):
        _read(trial, date(2027, 10, 11))
    _windowed(trial)
    # Seven distinct games stand in for the season's 2,114, so the window is 2027 and 2028.
    with pytest.raises(refused, match="2028"):
        _read(trial, date(2027, 10, 11))
    trial.f.runner.extend(trial.root, date(2028, 9, 30), **SIGNED, clock=trial.clock)
    with pytest.raises(refused, match="2028-10-16"):
        _read(trial, date(2028, 10, 15))

    trial.world.games.append(made.game(801000, date(2027, 5, 1), 101, 102))
    with pytest.raises(refused, match="1 games lack a final"):
        _read(trial, date(2028, 10, 16))
    assert not (trial.root / "forward_read_started.json").exists()


def test_read_with_too_few_games_scores_nothing_and_is_not_used(trial: made.Trial) -> None:
    _windowed(trial)
    trial.f.runner.extend(trial.root, date(2028, 9, 30), **SIGNED, clock=trial.clock)
    trial.world.games = [made.game(801000, date(2027, 5, 1), 101, 102, state="Final", score=(3, 2))]

    assert _read(trial, date(2028, 10, 16)) == 0

    assert "too few games: 0 of 1900 pairs" in trial.printed[-1]
    assert not (trial.root / "forward_read_started.json").exists()
    assert not (trial.root / "read").exists()
    assert not [r for r in trial.records() if r["kind"] in ("read", "result")]


def test_the_read_alerts_on_a_lost_second_copy(trial: made.Trial) -> None:
    _windowed(trial)
    trial.f.runner.extend(trial.root, date(2028, 9, 30), **SIGNED, clock=trial.clock)
    trial.world.games = [made.game(801000, date(2027, 5, 1), 101, 102, state="Final", score=(3, 2))]
    shutil.rmtree(trial.copy)

    assert _read(trial, date(2028, 10, 16)) == 0

    assert "ALERT: the second copy of the log was missing" in trial.printed
    assert "the second copy of the log was missing" in (trial.root / "ALERT.txt").read_text(encoding="utf-8")


def test_sample_leaves_out_by_schedule_and_drops_a_thin_season(trial: made.Trial) -> None:
    last = trial.clean_mornings(3)
    games = {
        g["gamePk"]: {**g, "teams": {s: {**t, "score": 2} for s, t in g["teams"].items()}}
        for g in trial.world.games
    }
    for listed in games.values():
        listed["status"] = {"abstractGameState": "Final", "detailedState": "Final"}
    off_slate = made.game(801001, last, 103, 104, state="Final", score=(1, 0))
    morning = made.game(801002, last, 105, 106, hour=9, state="Final", score=(1, 0))
    called_off = made.game(801003, last, 107, 108, state="Postponed")
    read = trial.f.read_forward

    rows, counts = read.sample(trial.root, trial.records(), {**games, 801002: morning, 801003: called_off})
    assert [r["pk"] for r in rows] == sorted(games)
    assert counts["seasons"] == {2027: {"played": 3, "pairs": 3, "scored": True}}
    assert counts["misses"] == {}
    assert (counts["pairs"], counts["pairs_p"], counts["cancelled_or_postponed"]) == (3, 3, 1)

    # A game that was not on a morning's slate is a miss, and 3 of 4 is under 90%.
    rows, counts = read.sample(trial.root, trial.records(), {**games, 801001: off_slate})
    assert rows == [] and counts["seasons"][2027] == {"played": 4, "pairs": 3, "scored": False}
    assert counts["misses"] == {"NOT_ON_SLATE": 1}

    trial.f.runner.void(trial.root, last, **SIGNED, clock=trial.clock)
    rows, counts = read.sample(trial.root, trial.records(), games)
    assert counts["seasons"][2027] == {"played": 3, "pairs": 2, "scored": False}
    assert counts["misses"] == {"VOIDED_MORNING": 1}


def _played_at_a_placeholder(pk: int, day: date, **listing) -> dict:
    """A played game the schedule shows at 07:33Z, which is before 10:00 ET."""
    listed = made.game(pk, day, 105, 106, state="Final", score=(3, 2))
    return {**listed, "gameDate": f"{day.isoformat()}T07:33:00Z", **listing}


@pytest.mark.parametrize(
    "listing", [{"doubleHeader": "Y", "gameNumber": 2}, {}], ids=["second game", "any game"]
)
def test_the_clock_rule_never_leaves_out_a_game_with_a_saved_forecast(
    trial: made.Trial, listing: dict
) -> None:
    if listing:
        trial.world.games = _doubleheader(DAY)
    else:
        trial.world.games = [made.game(801300, DAY, 103, 104), made.game(801301, DAY, 105, 106)]
    assert trial.morning(DAY) == 0
    assert trial.last_run()["forecast"] == [801300, 801301]

    games = {801301: _played_at_a_placeholder(801301, DAY, **listing)}
    rows, counts = trial.f.read_forward.sample(trial.root, trial.records(), games)

    assert [r["pk"] for r in rows] == [801301]
    assert counts["seasons"][2027] == {"played": 1, "pairs": 1, "scored": True}


@pytest.mark.parametrize(
    "listing",
    [
        {"doubleHeader": "Y", "gameNumber": 2},
        {"status": {"abstractGameState": "Final", "detailedState": "Final", "startTimeTBD": True}},
    ],
    ids=["second game", "time to be decided"],
)
def test_a_missed_morning_counts_a_game_without_a_time_of_its_own(trial: made.Trial, listing: dict) -> None:
    trial.clean_mornings(1)
    games = {801301: _played_at_a_placeholder(801301, DAY, **listing)}  # no morning ran that day

    rows, counts = trial.f.read_forward.sample(trial.root, trial.records(), games)

    assert rows == [] and counts["misses"] == {"NO_MORNING_RUN": 1}
    assert counts["seasons"][2027]["played"] == 1


@pytest.mark.parametrize(
    ("first", "expected", "misses"),
    [({}, [801301], {}), ({"status": _status(detailedState="Postponed")}, [], {"START_TIME_UNSET": 1})],
    ids=["saved against game one", "game one put off"],
)
def test_the_read_agrees_on_a_second_game_listed_before_ten(
    trial: made.Trial, first: dict, expected: list, misses: dict
) -> None:
    trial.world.games = _doubleheader(DAY, first, BEFORE_TEN)
    assert trial.morning(DAY) == 0
    assert trial.last_run()["forecast"] == ([801300, 801301] if expected else [])

    games = {801301: _played_at_a_placeholder(801301, DAY, doubleHeader="Y", gameNumber=2)}
    rows, counts = trial.f.read_forward.sample(trial.root, trial.records(), games)

    assert [r["pk"] for r in rows] == expected and counts["misses"] == misses
    assert counts["seasons"][2027]["played"] == 1


def test_a_second_game_the_morning_left_out_by_the_clock_is_counted_as_a_miss(trial: made.Trial) -> None:
    # The morning list did not yet mark it as a second game, so the 10:00 rule was applied to it.
    early = {**made.game(801301, DAY, 105, 106), **BEFORE_TEN}
    trial.world.games = [made.game(801300, DAY, 103, 104), early]
    assert trial.morning(DAY) == 0
    assert trial.last_run()["causes"] == {"801301": "BEFORE_10_ET"}

    games = {801301: _played_at_a_placeholder(801301, DAY, doubleHeader="Y", gameNumber=2)}
    rows, counts = trial.f.read_forward.sample(trial.root, trial.records(), games)

    assert rows == [] and counts["misses"] == {"BEFORE_10_ET": 1}
    assert counts["seasons"][2027]["played"] == 1


def test_one_game_the_forecast_cannot_do_is_a_miss_and_the_rest_are_saved(trial: made.Trial) -> None:
    good, bad = 802100, 802101
    trial.world.games = [made.game(good, DAY, 101, 102), made.game(bad, DAY, 103, 104)]

    def one_fails(request: dict) -> dict:
        result = trial.world.forecaster(request)
        del result["games"][str(bad)]
        return {**result, "failed": {str(bad): ["GAME_ERROR", "KeyError at made_up.py:1"]}}

    trial.clock.now = made.at(DAY)
    code = trial.f.runner.morning(
        trial.root,
        trial.copy,
        clock=trial.clock,
        sleep=trial.clock.sleep,
        capture=trial.world.capture,
        forecaster=one_fails,
        out=trial.printed.append,
    )

    assert code == 0, trial.printed
    run = trial.last_run()
    assert run["forecast"] == [good] and run["causes"] == {str(bad): "GAME_ERROR"}
    assert run["game_errors"] == {str(bad): "KeyError at made_up.py:1"}
    assert run["starters_saved"] + run["starters_not_named"] == 2
    assert not trial.f.runner.clean(trial.f.mlb_log.runs(trial.records())[-1])
    saved = json.loads((trial.root / "days" / DAY.isoformat() / "forecasts.json").read_bytes())
    assert sorted(saved["games"]) == [str(good)]


def test_the_read_counts_misses_by_cause(trial: made.Trial) -> None:
    def day(n: int) -> date:
        return made.OPENING + timedelta(days=n)

    def played(pk: int, n: int, **listing) -> dict:
        return made.game(pk, day(n), 101, 102, state="Final", score=(3, 2), **listing)

    # A morning with one game it could not time, a morning that failed, and a date with no try at all.
    trial.world.games = [
        made.game(802000, day(0), 101, 102),
        made.game(802001, day(0), 103, 104, startTimeTBD=True),
    ]
    assert trial.morning(day(0)) == 0
    trial.world.games = [made.game(802002, day(1), 101, 102)]
    trial.world.schedule_fails = True
    assert trial.morning(day(1)) == trial.f.runner.EXIT_FAILED

    games = {g["gamePk"]: g for g in (played(802000, 0), played(802001, 0), played(802002, 1))}
    games[802003] = played(802003, 2)
    _, counts = trial.f.read_forward.sample(trial.root, trial.records(), games)

    assert counts["misses"] == {"NO_MORNING_RUN": 1, "NO_SCHEDULE": 1, "START_TIME_UNSET": 1}
    assert counts["seasons"][2027]["played"] - counts["seasons"][2027]["pairs"] == 3


def test_postponed_and_suspended_games_are_read_from_the_right_morning(trial: made.Trial) -> None:
    """Plan section 3: a postponed game takes the morning it is played, a suspended one the morning it began."""
    first, second = made.OPENING, made.OPENING + timedelta(days=1)
    moved, halted = 801100, 801101
    trial.world.games = [made.game(moved, first, 101, 102), made.game(halted, first, 103, 104)]
    assert trial.morning(first) == 0
    assert trial.last_run()["forecast"] == [moved, halted]

    # One is put off to the next day. The other stopped part way: it resumes that day under its first date.
    def resumed(**listing) -> dict:
        return {**made.game(halted, second, 103, 104, **listing), "officialDate": first.isoformat()}

    trial.world.games = [made.game(moved, second, 101, 102), resumed()]
    assert trial.morning(second) == 0
    assert trial.last_run()["forecast"] == [moved]

    trial.world.games = [
        made.game(moved, first, 101, 102, state="Postponed"),
        made.game(moved, second, 101, 102, state="Final", score=(3, 2)),
        resumed(state="Final", score=(5, 4)),
    ]
    read = trial.f.read_forward
    games, _ = read._season_games(first, {2027: second}, trial.world.capture)
    rows, _ = read.sample(trial.root, trial.records(), games)
    assert [(r["pk"], r["date"]) for r in rows] == [(moved, second), (halted, first)]


@pytest.mark.parametrize(("abstract", "score"), [("Live", None), ("Final", (1, 0))])
def test_a_game_left_suspended_is_left_out_and_does_not_hold_the_read(
    trial: made.Trial, abstract: str, score: tuple | None
) -> None:
    """Plan section 3: never finished means no result. The status text has not been seen on a live reply."""
    _windowed(trial)
    trial.f.runner.extend(trial.root, date(2028, 9, 30), **SIGNED, clock=trial.clock)
    halted = made.game(801000, date(2027, 5, 1), 101, 102, state="Final", score=score)
    halted["status"] = {"abstractGameState": abstract, "detailedState": "Suspended: Rain"}
    trial.world.games = [halted]

    assert _read(trial, date(2028, 10, 16)) == 0

    counts = json.loads(trial.printed[-2].removeprefix("counts: "))
    assert counts["suspended_never_finished"] == 1
    assert counts["seasons"] == {} and counts["misses"] == {}


# --- the pass rule ------------------------------------------------------------------------------

MONDAY = date(2027, 4, 5)  # so that each block of seven dates is one calendar week


@pytest.fixture
def judge(forward, monkeypatch: pytest.MonkeyPatch):
    """The read's own rule on the frozen scoring code. `_frozen` is stood in for: it refuses a process
    that holds anything from the live checkout, which a test process does."""
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)  # the frozen folder is checked for extra files
    monkeypatch.syspath_prepend(str(made.FORWARD / "frozen"))
    before = set(sys.modules)
    from mlbpa import scoring
    from mlbpa.forecast import Forecast

    monkeypatch.setattr(forward.read_forward, "_frozen", lambda: (scoring, Forecast))
    yield forward.read_forward.judge
    for name in set(sys.modules) - before:
        if name.split(".")[0] == "mlbpa":
            del sys.modules[name]


def _rows(dates: int, per_date: int, errors, p_errors=None, with_p: int = 0) -> list[dict]:
    """Made-up pairs. `errors(date, game)` is (new, comparison) margin error in runs; `p_errors` is the
    same for P, on the first `with_p` games."""
    rows = []
    for d in range(dates):
        for g in range(per_date):
            number = len(rows)
            score = (5, 4) if (d + g) % 2 else (4, 5)
            win = 0.40 + 0.02 * (number % 11)
            versions = {}
            for name, found in (("S", errors), ("P", p_errors)):
                if found is None or (name == "P" and number >= with_p):
                    continue
                for label, error in zip((name, f"comparison_{name}"), found(d, g), strict=True):
                    margin = score[0] - score[1] + error
                    versions[label] = {
                        "home_mean": 4.5 + margin / 2,
                        "away_mean": 4.5 - margin / 2,
                        "margin": margin,
                        "total": 9.0,
                        "win": win,
                        "logit_win": win,
                    }
            day = MONDAY + timedelta(days=d)
            rows.append({"pk": number, "date": day, "score": score, "versions": versions})
    return rows


def _better(by: float):
    return lambda d, g: (1.0 - by, 1.0)


def test_the_pass_rules_numbers_are_the_plans(forward) -> None:
    read = forward.read_forward
    assert (read.MINIMUM_GAIN, read.INTERVAL, read.SEASON_COVERAGE) == (0.010, (2.5, 97.5), 0.90)
    assert (read.MIN_PAIRS, read.MIN_P_PAIRS, read.MIN_P_DESCRIBED) == (1900, 1500, 100)
    assert read.READ_FLOOR == date(2027, 10, 11)


def test_a_steady_gain_passes(judge) -> None:
    margin = judge(_rows(35, 10, _better(0.5)))["S"]["margin"]
    assert margin["passes"] is True and margin["fragile"] is False
    assert margin["gain"] == pytest.approx(0.5) and margin["squared_error_gain"] == pytest.approx(0.75)


def test_a_sure_gain_under_the_floor_fails(judge) -> None:
    for gain, passes in ((0.008, False), (0.012, True)):
        margin = judge(_rows(35, 10, _better(gain)))["S"]["margin"]
        assert margin["interval_95"][0] > 0 and margin["squared_error_gain"] > 0
        assert margin["passes"] is passes


def test_a_gain_that_loses_on_squared_error_fails(judge) -> None:
    # Nine games a date gain half a run and the tenth loses two.
    margin = judge(_rows(35, 10, lambda d, g: (3.0, 1.0) if g == 9 else (0.5, 1.0)))["S"]["margin"]
    assert margin["gain"] == pytest.approx(0.25) and margin["interval_95"][0] > 0
    assert margin["squared_error_gain"] == pytest.approx(-0.125)
    assert margin["passes"] is False


def test_a_gain_whose_interval_reaches_zero_fails(judge) -> None:
    margin = judge(_rows(40, 10, lambda d, g: (1.4, 0.5) if d % 2 else (0.5, 1.5)))["S"]["margin"]
    assert margin["gain"] == pytest.approx(0.05) and margin["squared_error_gain"] > 0
    assert margin["interval_95"][0] <= 0
    assert margin["passes"] is False


def test_a_pass_that_rests_on_the_dates_is_marked_fragile(judge) -> None:
    # Four weeks gain half a run and the fifth loses more than that.
    margin = judge(_rows(35, 10, lambda d, g: (1.8, 1.0) if d >= 28 else (0.5, 1.0)))["S"]["margin"]
    assert margin["passes"] is True and margin["week_interval_95"][0] <= 0
    assert margin["fragile"] is True


def test_p_is_judged_only_after_s_passes_and_on_enough_pairs(judge) -> None:
    good, short_of_the_floor = _better(0.5), _better(0.008)
    for s_errors, with_p, judged in (
        (good, 1500, True),
        (good, 1499, False),
        (short_of_the_floor, 1500, False),
    ):
        out = judge(_rows(50, 30, s_errors, good, with_p))
        assert out["P"]["judged"] is judged and out["P"]["games"] == with_p
        assert ("passes" in out["P"]["margin"]) is judged and ("fragile" in out["P"]["margin"]) is judged


def test_p_with_a_handful_of_pairs_is_only_counted(judge) -> None:
    rows = _rows(35, 10, _better(0.5), _better(0.5), with_p=99)
    assert judge(rows)["P"] == {"games": 99}
    assert "margin" in judge(_rows(35, 10, _better(0.5), _better(0.5), with_p=100))["P"]


# --- a read that died after the mark ------------------------------------------------------------


def _spendable(trial: made.Trial, monkeypatch: pytest.MonkeyPatch) -> tuple[list[dict], list]:
    """A window, made-up pairs and a stand-in for the scoring. Returns the pairs and what gets scored."""
    _windowed(trial)
    trial.f.runner.extend(trial.root, date(2028, 9, 30), **SIGNED, clock=trial.clock)
    trial.world.games = []
    rows = [
        {"pk": pk, "date": DAY, "score": (3, pk % 3), "versions": {"S": {"margin": pk / 7}}}
        for pk in (5, 6, 7)
    ]
    counts = {"seasons": {2027: {"played": 3, "pairs": 3, "scored": True}}, "pairs": 3}
    scored: list = []

    def judge(found: list[dict]) -> dict:
        scored.append(found)
        return {"total": sum(r["versions"]["S"]["margin"] for r in found)}

    read = trial.f.read_forward
    monkeypatch.setattr(read, "sample", lambda *a: (rows, counts))
    monkeypatch.setattr(read, "judge", judge)
    monkeypatch.setattr(read, "_frozen", lambda: None)
    monkeypatch.setattr(read, "MIN_PAIRS", 3)
    return rows, scored


def _no_fetch(request: dict) -> dict:
    raise AssertionError("a resumed read asked for something")


def _dies_at(trial: made.Trial, monkeypatch: pytest.MonkeyPatch, window: str) -> None:
    """The first read dies at `window`; everything works again afterwards."""
    with monkeypatch.context() as broken:
        if window == "scoring":

            def judge(rows: list[dict]) -> dict:
                raise MemoryError("made up")

            broken.setattr(trial.f.read_forward, "judge", judge)
        else:
            real = trial.f.mlb_log.append

            def append(root, kind, *args, **kwargs):
                if kind == window:
                    raise MemoryError("made up")
                return real(root, kind, *args, **kwargs)

            broken.setattr(trial.f.mlb_log, "append", append)
        with pytest.raises(MemoryError):
            _read(trial, date(2028, 10, 16))


def _finish_read(trial: made.Trial) -> int:
    return trial.f.read_forward.read(
        trial.root, trial.copy, clock=trial.clock, capture=_no_fetch, out=trial.printed.append
    )


@pytest.mark.parametrize("window", ["read", "scoring", "result"])
def test_a_read_that_dies_after_the_mark_is_finished_from_the_saved_finals(
    trial: made.Trial, monkeypatch: pytest.MonkeyPatch, window: str
) -> None:
    rows, scored = _spendable(trial, monkeypatch)
    _dies_at(trial, monkeypatch, window)
    assert (trial.root / "forward_read_started.json").exists()
    scored.clear()
    monkeypatch.setattr(trial.f.read_forward, "sample", _no_fetch)

    assert _finish_read(trial) == 0

    assert scored == [rows]  # dates and score tuples come back from the saved file as they were
    result = json.loads((trial.root / "read" / "result.json").read_bytes())
    assert result == {
        "counts": {"seasons": {"2027": {"played": 3, "pairs": 3, "scored": True}}, "pairs": 3},
        "total": pytest.approx(18 / 7),
    }
    assert [r["kind"] for r in trial.records()][-2:] == ["read", "result"]
    assert [r["kind"] for r in trial.records()].count("read") == 1
    trial.f.mlb_log.check_copy(trial.root, trial.copy)
    with pytest.raises(trial.f.runner.Refused, match="runs once"):
        _finish_read(trial)


def test_a_spent_read_takes_no_other_finals_code_or_result(
    trial: made.Trial, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, scored = _spendable(trial, monkeypatch)
    _dies_at(trial, monkeypatch, "result")
    runner, refused = trial.f.runner, trial.f.runner.Refused
    scored.clear()

    for command, args in (
        (runner.void, (trial.root, made.OPENING)),
        (runner.accept_code, (trial.root,)),
        (runner.extend, (trial.root, date(2028, 9, 30))),
    ):
        with pytest.raises(refused):
            command(*args, **SIGNED, clock=trial.clock)

    mark, saved = trial.root / "forward_read_started.json", trial.root / "read" / "season.json"
    result = trial.root / "read" / "result.json"
    for path, old, new, why in (
        (saved, b'"score":[3,2]', b'"score":[2,3]', "saved finals"),
        (mark, b'"runner_list_sha256":"', b'"runner_list_sha256":"0', "other code"),
        (mark, b'"model_list_sha256":"', b'"model_list_sha256":"0', "other code"),
        (result, b'"total":', b'"total":1', "saved result differs"),
    ):
        whole = path.read_bytes()
        assert old in whole
        path.write_bytes(whole.replace(old, new, 1))
        with pytest.raises(refused, match=why):
            _finish_read(trial)
        assert path.read_bytes() == whole.replace(old, new, 1)  # nothing is written over
        path.write_bytes(whole)
    assert "result" not in [r["kind"] for r in trial.records()]
    assert _finish_read(trial) == 0


def test_the_tracked_file_takes_each_mornings_chain_head(trial: made.Trial, tmp_path: Path) -> None:
    heads = tmp_path / "tracked" / "heads.csv"
    days = [made.OPENING + timedelta(days=i) for i in range(4)]
    for pk, day in enumerate(days, 800000):
        trial.a_day(day, pk)

    def expected() -> list[str]:
        runs = trial.f.mlb_log.runs(trial.records())
        return ["date,seq,hash", *(f"{r['event_id']},{r['seq']},{r['hash']}" for r in runs)]

    def written() -> list[str]:
        return heads.read_text(encoding="utf-8").splitlines()

    assert trial.morning(days[0], heads=heads) == 0
    assert written() == expected()

    # The drive refuses the write: the morning still stands, and the line is added by the next pass.
    kept = heads.read_bytes()
    heads.unlink()
    heads.mkdir()
    trial.finish(days[1])
    assert trial.morning(days[1], heads=heads) == 0
    assert any(line.startswith("chain heads not written") for line in trial.printed)
    heads.rmdir()
    heads.write_bytes(kept)
    assert trial.morning(days[1], 9, 15, heads=heads) == 0
    assert written() == expected()

    # A line cut off part way is left as it is, and the whole line goes on the next one.
    trial.finish(days[2])
    assert trial.morning(days[2]) == 0
    cut = heads.read_bytes() + b"2027-"
    heads.write_bytes(cut)
    trial.finish(days[3])
    assert trial.morning(days[3], heads=heads) == 0
    assert heads.read_bytes().startswith(cut + b"\n")
    assert [line for line in written() if line != "2027-"] == expected()


# --- the command line ---------------------------------------------------------------------------


@windows_only
def test_command_line_refuses_halts_and_locks(forward, tmp_path: Path, monkeypatch, capsys) -> None:
    command = forward.run_forward
    monkeypatch.setattr(command, "quiet", lambda: None)
    root = str(tmp_path / "root")
    assert command.main(["counts"]) == 1
    assert command.main(["--root", root, "counts"]) == 1
    assert capsys.readouterr().err.count("refused") == 2

    (tmp_path / "started").mkdir()
    trial = made.Trial(forward, tmp_path / "started")
    assert command.main(["--root", str(trial.root), "counts"]) == 0
    assert json.loads(capsys.readouterr().out)["runs"] == 0
    with forward.runner.run_lock(trial.root):
        assert command.main(["--root", str(trial.root), "morning"]) == command.runner.EXIT_LOCKED

    # The added commands will not run without an approver's name and a reason.
    for added in (["void", "2027-04-01"], ["extend", "2028-09-30"], ["accept-code"]):
        for alone in (["--approver", "made up"], ["--reason", "made up"]):
            with pytest.raises(SystemExit):
                command.main(["--root", str(trial.root), *added, *alone])
    assert [r["kind"] for r in trial.records()] == ["start"]

    # counts reports a mismatch and leaves the test able to run; the morning run is what halts it.
    monkeypatch.setattr(forward.runner, "check_versions", lambda: None)
    (trial.root / "history" / "pre2027.jsonl").write_bytes(b"{}\n")
    capsys.readouterr()
    assert command.main(["--root", str(trial.root), "counts"]) == 2
    assert "halted:" in capsys.readouterr().err
    assert not (trial.root / "HALT.txt").exists()
    assert command.main(["--root", str(trial.root), "morning"]) == 2
    assert (trial.root / "HALT.txt").read_text(encoding="utf-8").count("\n") == 1
    assert command.main(["--root", str(trial.root), "morning"]) == 2
    assert (trial.root / "HALT.txt").read_text(encoding="utf-8").count("\n") == 1


@windows_only
def test_the_heads_path_is_used_for_the_real_root_only(forward, tmp_path: Path, monkeypatch) -> None:
    command = forward.run_forward
    monkeypatch.setattr(command, "quiet", lambda: None)
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path / "runtime"))
    monkeypatch.setattr(forward.mlb_log, "COPY_ROOT", tmp_path / "copy")
    monkeypatch.setattr(forward.runner, "HEADS", tmp_path / "default.csv")
    used: list[Path | None] = []
    monkeypatch.setattr(forward.runner, "morning", lambda root, copy, **more: used.append(more["heads"]) or 0)
    given = tmp_path / "given.csv"

    assert command.main(["morning", "--heads", str(given)]) == 0
    assert command.main(["morning"]) == 0
    assert command.main(["--root", str(tmp_path / "dry"), "morning", "--heads", str(given)]) == 0
    assert used == [given, tmp_path / "default.csv", None]


@windows_only
def test_a_second_pass_is_refused_the_lock(forward, tmp_path: Path) -> None:
    held, second = forward.runner.run_lock(tmp_path), forward.runner.run_lock(tmp_path)
    with held, pytest.raises(BlockingIOError), second:
        pass
    with forward.runner.run_lock(tmp_path):
        pass
