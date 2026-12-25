"""The daily MLB box-score capture fetches what is missing after an outage or a failed feed."""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta

import pytest

from model_prediction.cli import daily
from model_prediction.data_sources import mlb_statsapi
from model_prediction.data_sources.mlb_statsapi import (
    SNAPSHOT_CATCH_UP_MAX_GAMES,
    SNAPSHOT_FEED_FAILURE_DAYS,
    MLBStatsAPIClient,
    SnapshotMarkerError,
    catch_up_game_snapshots,
)

GAMES_PER_DAY = 15


def _days(first: str, last: str) -> list[date]:
    start = date.fromisoformat(first)
    return [start + timedelta(days=n) for n in range((date.fromisoformat(last) - start).days + 1)]


def _game_pk(day: date, index: int = 0) -> int:
    return day.toordinal() * 100 + index


def _row(day: date, index: int = 0, *, played: bool = True, start: str | None = None) -> dict:
    pitchers = [1] if played else []
    return {
        "game_pk": _game_pk(day, index),
        "game_start_utc": start or f"{day}T23:05:00Z",
        "away": {"pitcher_order": pitchers},
        "home": {"pitcher_order": pitchers},
    }


def _write(path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _captured(path) -> set[int]:
    return {json.loads(line)["game_pk"] for line in path.read_text(encoding="utf-8").splitlines()}


def _through(path) -> str:
    marker = path.with_name("game_snapshots_complete_through.json")
    return json.loads(marker.read_text(encoding="utf-8"))["complete_through"]


class FakeClient(MLBStatsAPIClient):
    """Real schedule chunking and snapshot parsing over an in-memory season."""

    def __init__(self, days: list[date], failing: tuple[int, ...] = (), live: tuple[int, ...] = ()) -> None:
        super().__init__()
        self.games = {_game_pk(day, i): day for day in days for i in range(GAMES_PER_DAY)}
        self.failing = set(failing)
        self.live = set(live)
        self.states: dict[int, str] = {}  # detailedState where it is not Final
        self.malformed: set[int] = set()
        self.unplayed: set[int] = set()  # feeds that carry no box score
        self.schedule_payload: dict | None = None
        self.schedule_requests: list[str] = []
        self.feeds: list[int] = []

    def fed_days(self) -> list[date]:
        return sorted({self.games[game_pk] for game_pk in self.feeds})

    def _get_json(self, url, params=None):
        if url.endswith("/v1/schedule"):
            self.schedule_requests.append(params["startDate"])
            if self.schedule_payload is not None:
                return self.schedule_payload
            games = [
                {
                    "gamePk": game_pk,
                    "gameType": "R",
                    "gameDate": f"{day}T23:05:00Z",
                    "officialDate": str(day),
                    "status": {
                        "abstractGameState": "Live" if game_pk in self.live else "Final",
                        "detailedState": self.states.get(game_pk, "Final"),
                    },
                }
                for game_pk, day in self.games.items()
                if params["startDate"] <= str(day) <= params["endDate"]
            ]
            return {"dates": [{"games": games}]}
        game_pk = int(url.split("/")[-3])
        self.feeds.append(game_pk)
        if game_pk in self.failing:
            raise RuntimeError("feed unavailable")
        day = self.games[game_pk]
        pitchers = [] if game_pk in self.unplayed else [1]
        return {
            "gamePk": game_pk,
            "gameData": {
                "teams": {"away": {"id": 1, "name": "Away"}, "home": {"id": 2, "name": "Home"}},
                "datetime": {"dateTime": f"{day}T23:05:00Z"},
                "status": {"detailedState": "Final"},
            },
            "liveData": None
            if game_pk in self.malformed
            else {"boxscore": {"teams": {"away": {"pitchers": pitchers}, "home": {"pitchers": pitchers}}}},
        }


def _season_file(path, days: list[date]) -> None:
    _write(path, [_row(day, i) for day in days for i in range(GAMES_PER_DAY)])


def test_normal_run_still_looks_back_three_days(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-06-01", "2026-06-09"))
    client = FakeClient(_days("2026-06-01", "2026-06-10"))

    catch_up_game_snapshots(client, "2026-06-10", path)

    assert client.fed_days() == _days("2026-06-07", "2026-06-10")
    assert _through(path) == "2026-06-10"


def test_twelve_day_outage_is_caught_up_newest_first(tmp_path, caplog):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-05-30", "2026-06-01"))
    client = FakeClient(_days("2026-05-30", "2026-06-13"))

    with caplog.at_level(logging.WARNING):
        catch_up_game_snapshots(client, "2026-06-13", path)

    assert client.fed_days() == _days("2026-06-07", "2026-06-13")
    assert len(client.feeds) == SNAPSHOT_CATCH_UP_MAX_GAMES
    assert "80 games from 2026-06-02 through 2026-06-07" in caplog.text
    assert _through(path) == "2026-06-01"

    catch_up_game_snapshots(client, "2026-06-13", path)

    assert _captured(path) == set(client.games)
    assert _through(path) == "2026-06-13"


def test_newest_first_leaves_no_hole_over_several_capped_runs(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-06-01", "2026-06-01"))
    client = FakeClient(_days("2026-06-01", "2026-07-15"))

    for _ in range(7):
        before = len(client.feeds)
        catch_up_game_snapshots(client, "2026-07-15", path)
        assert len(client.feeds) - before <= SNAPSHOT_CATCH_UP_MAX_GAMES
        captured, through = _captured(path), date.fromisoformat(_through(path))
        assert {pk for pk, day in client.games.items() if day <= through} <= captured

    assert _captured(path) == set(client.games)
    assert _through(path) == "2026-07-15"


def test_failed_feed_outside_the_lookback_is_fetched_on_the_next_run(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-06-01", "2026-06-05"))
    failed = _game_pk(date(2026, 6, 6), 3)
    client = FakeClient(_days("2026-06-01", "2026-06-14"), failing=(failed,))

    catch_up_game_snapshots(client, "2026-06-10", path)
    assert failed not in _captured(path)
    client.failing = set()
    catch_up_game_snapshots(client, "2026-06-14", path)

    assert failed in _captured(path)


def test_unfinished_game_holds_the_marker(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-06-01", "2026-06-09"))
    late = _game_pk(date(2026, 6, 10), 14)
    client = FakeClient(_days("2026-06-01", "2026-06-15"), live=(late,))

    catch_up_game_snapshots(client, "2026-06-10", path)
    assert _through(path) == "2026-06-09"
    client.live = set()
    catch_up_game_snapshots(client, "2026-06-15", path)

    assert late in _captured(path)


def test_feed_is_dropped_after_failing_on_enough_different_days(tmp_path, caplog):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-06-01", "2026-06-05"))
    broken = _game_pk(date(2026, 6, 6), 3)
    client = FakeClient(_days("2026-06-01", "2026-06-16"), failing=(broken,))
    run_days = [str(day) for day in _days("2026-06-10", "2026-06-16")][:SNAPSHOT_FEED_FAILURE_DAYS]

    with caplog.at_level(logging.WARNING):
        # Many runs on one day count once.
        for _ in range(SNAPSHOT_FEED_FAILURE_DAYS + 1):
            catch_up_game_snapshots(client, run_days[0], path)
        for day in run_days[1:-1]:
            catch_up_game_snapshots(client, day, path)
        assert "gave up" not in caplog.text
        assert _through(path) == "2026-06-05"
        catch_up_game_snapshots(client, run_days[-1], path)

    assert f"gave up on game_pk {broken}" in caplog.text
    assert _through(path) == run_days[-1]
    attempts = client.feeds.count(broken)
    catch_up_game_snapshots(client, "2026-06-16", path)
    assert client.feeds.count(broken) == attempts


def test_the_only_game_left_can_still_be_dropped(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    day = date(2026, 6, 6)
    broken = _game_pk(day, 3)
    _write(path, [_row(day, i) for i in range(GAMES_PER_DAY) if i != 3])
    client = FakeClient([day], failing=(broken,))

    for run_day in _days("2026-06-20", "2026-06-30")[:SNAPSHOT_FEED_FAILURE_DAYS]:
        catch_up_game_snapshots(client, str(run_day), path)

    assert client.feeds == [broken] * SNAPSHOT_FEED_FAILURE_DAYS
    assert _through(path) == str(run_day)


def test_run_where_every_feed_fails_drops_nothing(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-06-01", "2026-06-05"))
    client = FakeClient(_days("2026-06-01", "2026-06-13"))
    client.failing = set(client.games)

    for day in _days("2026-06-06", "2026-06-13"):
        catch_up_game_snapshots(client, str(day), path)
    client.failing = set()
    catch_up_game_snapshots(client, "2026-06-13", path)
    catch_up_game_snapshots(client, "2026-06-13", path)

    assert _captured(path) == set(client.games)


@pytest.mark.parametrize("state", ["Postponed", "Cancelled: Rain"])
def test_postponed_or_cancelled_row_without_a_box_score_counts_as_captured(tmp_path, state):
    path = tmp_path / "game_snapshots.jsonl"
    postponed = _row(date(2026, 6, 9), played=False)
    _write(path, [_row(date(2026, 6, 8)), postponed])
    client = FakeClient(_days("2026-06-08", "2026-06-13"))
    client.states[postponed["game_pk"]] = state

    catch_up_game_snapshots(client, "2026-06-13", path)

    assert postponed["game_pk"] not in client.feeds
    assert _through(path) == "2026-06-13"


def test_makeup_played_during_an_outage_replaces_the_row_without_a_box_score(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    makeup = _game_pk(date(2026, 6, 3), 3)
    rows = [_row(day, i) for day in _days("2026-06-01", "2026-06-05") for i in range(GAMES_PER_DAY)]
    rows = [row for row in rows if row["game_pk"] != makeup] + [_row(date(2026, 6, 3), 3, played=False)]
    _write(path, rows)
    client = FakeClient(_days("2026-06-01", "2026-06-11"))
    client.games[makeup] = date(2026, 6, 7)  # same game_pk, played later

    catch_up_game_snapshots(client, "2026-06-11", path)

    saved = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["away"]["pitcher_order"] for row in saved if row["game_pk"] == makeup] == [[1]]
    assert _through(path) == "2026-06-11"


def test_refetched_game_still_without_a_box_score_does_not_hold_the_marker(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    odd = _row(date(2026, 6, 9), played=False)
    _write(path, [_row(date(2026, 6, 8)), odd])
    client = FakeClient(_days("2026-06-08", "2026-06-13"))
    client.unplayed = {odd["game_pk"]}

    catch_up_game_snapshots(client, "2026-06-13", path)

    assert odd["game_pk"] in client.feeds
    assert _through(path) == "2026-06-13"


def test_row_without_a_box_score_whose_feed_never_works_can_be_dropped(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    odd = _row(date(2026, 6, 9), played=False)
    _write(path, [_row(date(2026, 6, 8)), odd])
    client = FakeClient([date(2026, 6, 9)], failing=(odd["game_pk"],))

    for run_day in _days("2026-06-20", "2026-06-30")[:SNAPSHOT_FEED_FAILURE_DAYS]:
        catch_up_game_snapshots(client, str(run_day), path)

    assert client.feeds.count(odd["game_pk"]) == SNAPSHOT_FEED_FAILURE_DAYS
    assert _through(path) == str(run_day)


def test_malformed_feed_is_skipped_and_the_rest_are_captured(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-06-01", "2026-06-05"))
    bad = _game_pk(date(2026, 6, 6), 3)
    client = FakeClient(_days("2026-06-01", "2026-06-08"))
    client.malformed = {bad}

    result = catch_up_game_snapshots(client, "2026-06-08", path)

    assert [item["game_pk"] for item in result.skipped] == [str(bad)]
    assert _captured(path) == set(client.games) - {bad}
    assert _through(path) == "2026-06-05"


def test_schedule_response_without_dates_fails_the_catch_up(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-06-01", "2026-06-05"))
    client = FakeClient([])
    client.schedule_payload = {}

    with pytest.raises(ValueError, match="no 'dates' key"):
        catch_up_game_snapshots(client, "2026-06-10", path)

    assert _through(path) == "2026-06-04"  # only the starting marker, not advanced
    assert client.schedule("2026-06-01", "2026-06-10") == []  # other callers unchanged


def test_empty_dates_list_is_a_normal_answer(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-06-01", "2026-06-05"))
    client = FakeClient([])
    client.schedule_payload = {"dates": []}

    catch_up_game_snapshots(client, "2026-06-10", path)

    assert _through(path) == "2026-06-10"


@pytest.mark.parametrize(
    "content",
    [
        "{cut",
        "",
        "[]",
        '{"complete_through": "2026-06-01"}',
        '{"complete_through": "June", "failures": {}, "dropped": []}',
    ],
    ids=["cut", "empty", "wrong-shape", "missing-key", "bad-date"],
)
def test_corrupt_marker_stops_the_run_before_anything_is_written(tmp_path, content):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-06-01", "2026-06-05"))
    store = path.read_bytes()
    marker = path.with_name("game_snapshots_complete_through.json")
    marker.write_text(content, encoding="utf-8")
    client = FakeClient(_days("2026-06-01", "2026-06-10"))

    with pytest.raises(SnapshotMarkerError, match="unreadable"):
        catch_up_game_snapshots(client, "2026-06-10", path)

    assert client.schedule_requests == []
    assert client.feeds == []
    assert path.read_bytes() == store
    assert marker.read_text(encoding="utf-8") == content


def test_marker_that_cannot_be_opened_stops_the_run(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-06-01", "2026-06-05"))
    store = path.read_bytes()
    path.with_name("game_snapshots_complete_through.json").mkdir()  # an OSError on every platform
    client = FakeClient(_days("2026-06-01", "2026-06-10"))

    with pytest.raises(SnapshotMarkerError):
        catch_up_game_snapshots(client, "2026-06-10", path)

    assert client.schedule_requests == []
    assert path.read_bytes() == store


def test_run_killed_after_the_store_write_leaves_no_hole(tmp_path, monkeypatch):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-06-01", "2026-06-01"))
    client = FakeClient(_days("2026-06-01", "2026-06-13"))
    merge = mlb_statsapi.MLBGameSnapshotStore.merge

    def merge_then_die(store, rows):
        merge(store, rows)
        raise OSError("killed")

    with monkeypatch.context() as patched:
        patched.setattr(mlb_statsapi.MLBGameSnapshotStore, "merge", merge_then_die)
        with pytest.raises(OSError, match="killed"):
            catch_up_game_snapshots(client, "2026-06-13", path)
    catch_up_game_snapshots(client, "2026-06-13", path)

    assert _captured(path) == set(client.games)


@pytest.mark.parametrize("existing", [None, ""])
def test_missing_or_empty_file_keeps_the_three_day_window(tmp_path, existing):
    path = tmp_path / "game_snapshots.jsonl"
    if existing is not None:
        path.write_text(existing, encoding="utf-8")
    client = FakeClient(_days("2026-06-01", "2026-06-10"))

    catch_up_game_snapshots(client, "2026-06-10", path)

    assert client.fed_days() == _days("2026-06-07", "2026-06-10")
    assert _through(path) == "2026-06-10"


def test_first_marker_starts_from_the_newest_box_score_not_the_last_line(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    _write(
        path,
        [
            # A 22:10 Pacific start is already the next day in UTC and in New York.
            _row(date(2026, 7, 20), start="2026-07-21T05:10:00Z"),
            _row(date(2026, 9, 27), played=False),
            _row(date(2026, 6, 1)),
        ],
    )
    client = FakeClient([])

    catch_up_game_snapshots(client, "2026-07-30", path)

    assert client.schedule_requests[0] == "2026-07-20"


def test_row_dated_after_the_run_does_not_shorten_the_window(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    _write(path, [_row(date(2026, 6, 1)), _row(date(2026, 9, 27))])
    client = FakeClient(_days("2026-06-01", "2026-06-10"))

    catch_up_game_snapshots(client, "2026-06-10", path)

    assert client.schedule_requests[0] == "2026-06-01"


def test_winter_gap_is_bounded_and_reaches_the_new_season(tmp_path):
    path = tmp_path / "game_snapshots.jsonl"
    _season_file(path, _days("2026-09-27", "2026-09-27"))
    client = FakeClient(_days("2026-09-27", "2026-09-27") + _days("2027-03-25", "2027-04-02"))

    catch_up_game_snapshots(client, "2027-04-02", path)

    assert len(client.schedule_requests) == 27  # one a week, however long the gap
    assert len(client.feeds) == SNAPSHOT_CATCH_UP_MAX_GAMES
    assert client.fed_days()[-1] == date(2027, 4, 2)

    catch_up_game_snapshots(client, "2027-04-02", path)

    assert _captured(path) == set(client.games)


def test_failed_feed_is_named(tmp_path, caplog):
    path = tmp_path / "game_snapshots.jsonl"
    failing = _game_pk(date(2026, 6, 9), 3)
    client = FakeClient(_days("2026-06-07", "2026-06-10"), failing=(failing,))

    with caplog.at_level(logging.WARNING):
        result = catch_up_game_snapshots(client, "2026-06-10", path)

    assert len(result.skipped) == 1
    assert str(failing) in caplog.text


def test_daily_step_reads_and_writes_the_snapshot_file_under_the_data_root(tmp_path, monkeypatch):
    client = FakeClient(_days("2026-06-01", "2026-06-10"))
    monkeypatch.setattr(mlb_statsapi, "MLBStatsAPIClient", lambda: client)
    monkeypatch.setattr(daily, "is_sport_daily_enabled", lambda config, sport: True)
    path = tmp_path / "mlb_statsapi" / "game_snapshots.jsonl"
    path.parent.mkdir()
    _write(path, [_row(date(2026, 6, 1))])

    result = daily._run_mlb_starter_snapshot_capture({}, tmp_path, "2026-06-10")

    assert result["status"] == "captured"
    assert client.schedule_requests[0] == "2026-06-01"
    assert len(_captured(path)) == 1 + SNAPSHOT_CATCH_UP_MAX_GAMES
    assert _through(path) == "2026-05-31"  # June 1 still has games to fetch
