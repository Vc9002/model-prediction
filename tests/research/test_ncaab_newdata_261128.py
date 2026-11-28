"""Tests for the NCAAB new-data capture (scripts/ncaab_research/data_261128). Offline fixtures only, no network.

Run alone (module names collide with sibling phases):
    .venv/Scripts/python -m pytest tests/research/test_ncaab_newdata_261128.py -o addopts='' -q
"""

import importlib.util
import json
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

HERE = Path(__file__).resolve().parents[2] / "scripts" / "ncaab_research" / "data_261128"
sys.path.insert(0, str(HERE))

import nd_common as nc
import nd_pit as pit

_spec = importlib.util.spec_from_file_location("ncaab_newdata_capture", HERE / "capture.py")
cap = importlib.util.module_from_spec(_spec)
sys.modules["ncaab_newdata_capture"] = cap
_spec.loader.exec_module(cap)


def utc(s: str) -> datetime:
    return pit.parse_utc(s)


# ----------------------------------------------------------------------------- PIT rules


def test_poll_same_day_is_not_known_before_release():
    # ESPN stamps the week at 08:00Z; the real release (lastUpdated) was 20:13Z the same day.
    knowable, basis = pit.poll_knowable_at("2019-01-07T08:00Z", "2019-01-07T20:13Z")
    assert basis == "lastUpdated"
    assert knowable == utc("2019-01-07T20:13Z")
    # a Monday-noon game (17:00Z) is BEFORE the release: the poll must not be usable, even though date < decision
    assert knowable > utc("2019-01-07T17:00Z")
    assert knowable <= utc("2019-01-07T21:00Z")


def test_poll_last_updated_not_after_week_stamp_waits_for_next_eastern_day():
    # lastUpdated 02:36Z on the same day as the 07:00Z stamp: max() would hand back the stamp (hours before release)
    knowable, basis = pit.poll_knowable_at("2026-03-16T07:00Z", "2026-03-16T02:36Z")
    assert basis == "date_next_et_day_lastUpdated_not_after_date"
    assert knowable == utc("2026-03-17T04:00Z")  # 00:00 EDT on Mar 17
    knowable_eq, _ = pit.poll_knowable_at("2026-03-16T07:00Z", "2026-03-16T07:00Z")
    assert knowable_eq == knowable
    assert not pit.is_known_at({"knowable_at_utc": pit.fmt_utc(knowable)}, utc("2026-03-16T12:00Z"))


def test_poll_without_last_updated_waits_for_next_eastern_day():
    knowable, basis = pit.poll_knowable_at("2019-01-07T08:00Z", None)
    assert basis == "date_next_et_day_no_lastUpdated"
    # 2019-01-07 08:00Z is Jan 7 ET; knowable from 00:00 ET Jan 8 = 05:00Z
    assert knowable == utc("2019-01-08T05:00Z")
    assert not pit.is_known_at({"knowable_at_utc": pit.fmt_utc(knowable)}, utc("2019-01-08T04:59Z"))


def test_poll_far_last_updated_fails_closed():
    assert pit.poll_knowable_at("2019-01-07T08:00Z", "2019-02-20T00:00Z")[0] is None
    assert pit.poll_knowable_at("2019-01-07T08:00Z", "2018-12-01T00:00Z")[0] is None
    assert pit.poll_knowable_at(None, "2019-01-07T08:00Z")[0] is None
    # a record whose knowable time is None is never known
    assert not pit.is_known_at({"knowable_at_utc": None}, utc("2030-01-01T00:00Z"))


def test_date_only_same_day_is_not_before():
    knowable = pit.date_only_knowable_at("2026-11-27")
    assert knowable == utc("2026-11-28T05:00Z")  # 00:00 ET after Nov 27 (EST = UTC-5)
    # a 00:30Z tip on Nov 28 is Nov 27 evening in Eastern time: still the same day
    assert pit.et_date(utc("2026-11-28T00:30Z")).isoformat() == "2026-11-27"
    assert knowable > utc("2026-11-28T00:30Z")
    assert knowable > utc("2026-11-28T04:59:59Z")
    assert knowable <= utc("2026-11-28T05:00Z")


def test_season_rollover_keeps_end_of_season_facts_out_of_their_own_season():
    k = pit.season_rollover_knowable_at(2026)  # 2025-26 season
    rec = {"knowable_at_utc": pit.fmt_utc(k)}
    assert not pit.is_known_at(rec, utc("2026-03-15T12:00Z"))  # inside the 2025-26 season
    assert not pit.is_known_at(rec, utc("2026-06-30T12:00Z"))
    assert pit.is_known_at(rec, utc("2026-11-02T12:00Z"))
    assert pit.season_year_for(utc("2026-11-02T12:00Z")) == 2027
    assert pit.season_year_for(utc("2026-03-15T12:00Z")) == 2026


def test_event_facts_use_tip_plus_buffer_not_fetch_time():
    start = "2026-11-10T00:00Z"
    k = pit.event_fact_knowable_at(start)
    assert k == utc(start) + pit.EVENT_FACT_BUFFER
    facts = [
        {
            "event_id": "1",
            "home_team_id": "A",
            "away_team_id": "B",
            "event_start_utc": start,
            "knowable_at_utc": pit.fmt_utc(k),
            "observed_at_utc": "2026-11-28T05:00:00Z",  # fetched weeks later: must not matter
        }
    ]
    assert pit.prior_game_fact(facts, "A", utc("2026-11-10T03:00Z")) is None  # game still running
    assert pit.prior_game_fact(facts, "A", utc("2026-11-10T06:00Z")) is not None
    assert pit.prior_game_fact(facts, "A", utc("2026-11-12T00:00Z"), exclude_event_id="1") is None
    assert pit.prior_game_fact(facts, "C", utc("2026-11-12T00:00Z")) is None


def test_no_selected_record_is_ever_after_the_decision_time():
    rng = random.Random(7)
    base = utc("2026-11-02T00:00Z")
    records = []
    for i in range(60):
        t = base + timedelta(hours=rng.randint(0, 24 * 40))
        records.append({"id": i, "knowable_at_utc": pit.fmt_utc(t) if i % 9 else None})
    for _ in range(300):
        decision = base + timedelta(hours=rng.randint(-48, 24 * 45))
        shuffled = records[:]
        rng.shuffle(shuffled)
        got = pit.latest_known(shuffled, decision)
        if got is not None:
            assert utc(got["knowable_at_utc"]) <= decision
            later = [r for r in records if r["knowable_at_utc"] and utc(r["knowable_at_utc"]) <= decision]
            assert utc(got["knowable_at_utc"]) == max(utc(r["knowable_at_utc"]) for r in later)
        else:
            assert not any(r["knowable_at_utc"] and utc(r["knowable_at_utc"]) <= decision for r in records)


def test_coach_change_flags_treat_a_b_a_as_suspect_not_two_changes():
    flags = pit.coach_change_flags({2022: "P", 2023: "P", 2024: "E", 2025: "P", 2026: "S"})
    assert flags[2023] == "same"
    assert flags[2024] == "suspect_aba"
    assert flags[2025] == "suspect_aba"
    assert flags[2026] == "changed"
    assert flags[2022] == "unknown"


# ----------------------------------------------------------------------------- parsers


def _summary_fixture() -> dict:
    def player(pid: str, starter: bool) -> dict:
        return {"athlete": {"id": pid}, "starter": starter, "stats": ["33", "6"]}

    return {
        "header": {
            "competitions": [
                {
                    "date": "2026-11-27T23:00Z",
                    "status": {"type": {"name": "STATUS_FINAL"}},
                    "competitors": [
                        {"homeAway": "home", "team": {"id": "10"}, "score": "70"},
                        {"homeAway": "away", "team": {"id": "20"}, "score": "65"},
                    ],
                }
            ]
        },
        "gameInfo": {
            "officials": [
                {"fullName": "A Ref", "displayName": "A Ref", "position": {"name": "Referee"}, "order": 1},
                {"fullName": "B Ref", "displayName": "B Ref", "position": {"name": "Referee"}, "order": 2},
            ]
        },
        "boxscore": {
            "players": [
                {"team": {"id": "10"}, "statistics": [{"athletes": [player("1", True), player("2", False)]}]},
                {"team": {"id": "20"}, "statistics": [{"athletes": [player("3", True), player("4", True)]}]},
            ]
        },
    }


def test_summary_facts_extract_officials_and_starters_without_scores():
    facts = cap.parse_summary_facts(_summary_fixture())
    assert [o["name"] for o in facts["officials"]] == ["A Ref", "B Ref"]
    assert facts["starters"] == {"10": ["1"], "20": ["3", "4"]}
    assert facts["home_team_id"] == "10" and facts["away_team_id"] == "20"
    blob = json.dumps(facts).lower()
    assert "score" not in blob and "points" not in blob and "70" not in facts.values()
    assert cap.parse_summary_facts({"header": {}}) is None


def test_poll_week_parser_extracts_team_ids_and_pit_time():
    payload = {
        "id": "1",
        "name": "AP Top 25",
        "type": "ap",
        "occurrence": {"number": 10, "last": False},
        "date": "2019-01-07T08:00Z",
        "lastUpdated": "2019-01-07T20:13Z",
        "headline": "h",
        "ranks": [
            {
                "current": 1,
                "previous": 1,
                "points": 1535.0,
                "firstPlaceVotes": 37,
                "trend": "-",
                "record": {"summary": "12-1"},
                "team": {"$ref": "http://x/seasons/2019/teams/150?lang=en"},
            }
        ],
    }
    row = cap.parse_poll_week(payload, "u")
    assert row["ranks"][0]["team_id"] == "150" and row["knowable_at_utc"] == "2019-01-07T20:13:00Z"
    assert cap.parse_poll_week({**payload, "ranks": []}, "u") is None
    assert cap.parse_poll_week({**payload, "date": None}, "u") is None


def test_roster_slim_hash_ignores_payload_timestamp_and_records():
    base = {
        "season": {"year": 2027, "displayName": "2026-27"},
        "team": {"id": "150", "recordSummary": "5-2", "standingSummary": "1st"},
        "coach": [{"id": "31709", "firstName": "Jon", "lastName": "Scheyer", "experience": 0}],
        "athletes": [
            {
                "id": "9",
                "displayName": "P",
                "height": 77.0,
                "weight": 200.0,
                "experience": {"years": 2, "abbreviation": "SO"},
                "position": {"abbreviation": "G"},
                "status": {"name": "Active"},
                "injuries": [],
                "teams": [{"$ref": "http://x/seasons/2027/teams/150?l=1"}],
            }
        ],
        "timestamp": "2026-11-28T10:00:00Z",
    }
    later = {**base, "timestamp": "2026-11-29T10:00:00Z", "team": {"id": "150", "recordSummary": "6-2"}}
    a, b = cap.slim_roster(base), cap.slim_roster(later)
    assert nc.sha256_json(a) == nc.sha256_json(b)
    assert a["athletes"][0]["listed_team_id"] == "150" and a["athletes"][0]["class_abbr"] == "SO"


def test_local_box_facts_read_starters_not_scores(tmp_path):
    box = {
        "event_id": "7",
        "event_start_utc": "2026-11-03T00:00Z",
        "game_date": "2026-11-02",
        "season_year": 2027,
        "observed_at_utc": "2026-11-26T04:37:23+00:00",
        "home": {
            "team_id": "10",
            "totals": {"points": 96},
            "players": [{"athlete_id": "1", "starter": True, "points": 20}],
        },
        "away": {
            "team_id": "20",
            "totals": {"points": 60},
            "players": [{"athlete_id": "3", "starter": False}],
        },
    }
    p = tmp_path / "7.json"
    p.write_text(json.dumps(box), encoding="utf-8")
    facts = cap.local_box_facts(p)
    assert facts["starters"] == {"10": ["1"]}
    assert "96" not in json.dumps(facts) and "points" not in json.dumps(facts)


# ----------------------------------------------------------------------------- idempotency / fail closed


class FakeFetcher:
    """Stands in for nc.Fetcher: serves canned payloads by URL, counts requests."""

    def __init__(self, payloads: dict[str, object]) -> None:
        self.payloads = payloads
        self.requests = 0
        self.max_requests = 10_000

    def get_json(self, url, params=None):
        self.requests += 1
        key = url if not params else url + "?" + "&".join(f"{k}={v}" for k, v in sorted(params.items()))
        for k, v in self.payloads.items():
            if key.endswith(k):
                return v, json.dumps(v).encode()
        return None


def _lines(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


def test_store_append_is_idempotent(tmp_path):
    s = nc.JsonlStore("x.jsonl", tmp_path)
    assert s.append("k", {"a": 1}) is True
    assert s.append("k", {"a": 2}) is False
    s2 = nc.JsonlStore("x.jsonl", tmp_path)  # fresh process: key set rebuilt from the file
    assert s2.append("k", {"a": 3}) is False
    assert _lines(tmp_path / "x.jsonl") == 1


def _team_list(n: int) -> dict:
    return {
        "sports": [
            {
                "leagues": [
                    {"teams": [{"team": {"id": str(i), "displayName": f"T{i}"}} for i in range(1, n + 1)]}
                ]
            }
        ]
    }


def test_teams_short_list_fails_closed(tmp_path):
    f = FakeFetcher({"/teams?limit=500": _team_list(40)})
    assert cap.cmd_teams(f, tmp_path) == []
    assert not (tmp_path / "teams.jsonl").exists() or _lines(tmp_path / "teams.jsonl") == 0
    assert _lines(tmp_path / "skips.jsonl") == 1


def test_rosters_rerun_adds_no_rows_and_no_requests(tmp_path, monkeypatch):
    f = FakeFetcher(
        {
            "/teams/1/roster?season=2023": {
                "season": {"year": 2023},
                "team": {"id": "1"},
                "coach": [{"id": "5", "firstName": "A", "lastName": "B"}],
                "athletes": [],
            },
            # ESPN answering with another season than asked is an odd payload: skipped, never guessed
            "/teams/2/roster?season=2023": {"season": {"year": 2025}, "team": {"id": "2"}, "athletes": []},
        }
    )
    monkeypatch.setattr(cap, "_d1_ids", lambda fetcher, out_dir: {"1", "2"})
    first = cap.cmd_rosters(f, [2023], tmp_path)
    reqs = f.requests
    second = cap.cmd_rosters(f, [2023], tmp_path)
    assert first["new_rows"] == 1 and _lines(tmp_path / "rosters.jsonl") == 1
    assert (
        second["new_rows"] == 0 and f.requests == reqs
    )  # nothing refetched (stored and skipped both resume)
    stored = json.loads((tmp_path / "rosters.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert stored["knowable_at_utc"] == pit.fmt_utc(pit.season_rollover_knowable_at(2023))
    assert stored["coaches"][0]["coach_id"] == "5"


def test_polls_rerun_adds_no_rows(tmp_path):
    week_url = "http://h/v2/sports/basketball/leagues/mens-college-basketball/seasons/2019/types/2/weeks/10/rankings/1?lang=en"
    week = {
        "id": "1",
        "name": "AP",
        "type": "ap",
        "occurrence": {"number": 10},
        "date": "2019-01-07T08:00Z",
        "lastUpdated": "2019-01-07T20:13Z",
        "ranks": [{"current": 1, "team": {"$ref": "http://x/teams/150?l=1"}}],
    }
    f = FakeFetcher(
        {
            "/seasons/2019/rankings/1": {"rankings": [{"$ref": week_url}]},
            "/seasons/2019/rankings/2": {"rankings": []},
            "/seasons/2019/types/2/weeks/10/rankings/1": week,
        }
    )
    first = cap.cmd_polls(f, [2019], tmp_path)
    assert first["new_rows"] == 1
    n = _lines(tmp_path / "polls.jsonl")
    second = cap.cmd_polls(f, [2019], tmp_path)
    assert second["new_rows"] == 0 and second["already_done"] == 1 and _lines(tmp_path / "polls.jsonl") == n


class _RoutingFetcher(FakeFetcher):
    """FakeFetcher that serves the scoreboard / roster / summary routes by prefix."""

    def get_json(self, url, params=None):
        self.requests += 1
        if url.endswith("/scoreboard"):
            return self.payloads["scoreboard"], b"{}"
        if "/roster" in url:
            tid = url.split("/teams/")[1].split("/")[0]
            return self.payloads["roster"][tid], b"{}"
        if url.endswith("/injuries"):
            return self.payloads.get("league", {"injuries": []}), b"{}"
        if url.endswith("/summary"):
            return self.payloads["summary"], b"summary-bytes"
        return None


def _sb(status: str, start: datetime) -> dict:
    def comp(side: str, tid: str) -> dict:
        return {"homeAway": side, "team": {"id": tid}, "score": "1"}

    return {
        "events": [
            {
                "id": "900",
                "date": start.strftime("%Y-%m-%dT%H:%MZ"),
                "status": {"type": {"name": status}},
                "competitions": [{"competitors": [comp("home", "1"), comp("away", "2")]}],
            }
        ]
    }


def _roster_payload(tid: str) -> dict:
    return {
        "season": {"year": cap.CURRENT_SEASON},
        "team": {"id": tid},
        "coach": [{"id": "5", "firstName": "A", "lastName": "B"}],
        "athletes": [{"id": f"{tid}1", "displayName": "P", "status": {"name": "Active"}, "injuries": []}],
    }


def test_injury_snapshot_rerun_adds_no_rows(tmp_path, monkeypatch):
    f = _RoutingFetcher(
        {
            "scoreboard": _sb("STATUS_SCHEDULED", datetime.now(UTC) + timedelta(hours=5)),
            "roster": {"1": _roster_payload("1"), "2": _roster_payload("2")},
        }
    )
    monkeypatch.setattr(cap, "_d1_ids", lambda fetcher, out_dir: {"1", "2"})
    first = cap.cmd_injuries(f, days=1, out_dir=tmp_path)
    counts = {n: _lines(tmp_path / n) for n in ("injuries.jsonl", "rosters.jsonl", "slate.jsonl")}
    second = cap.cmd_injuries(f, days=1, out_dir=tmp_path)
    assert first["teams_fetched"] == 2 and first["players"] == 2 and first["players_with_injury_entry"] == 0
    assert second["teams_fetched"] == 2
    assert counts == {n: _lines(tmp_path / n) for n in counts}
    assert (
        counts["injuries.jsonl"] == 3 and counts["rosters.jsonl"] == 2
    )  # league feed + two teams, two rosters
    rec = json.loads((tmp_path / "injuries.jsonl").read_text(encoding="utf-8").splitlines()[1])
    assert rec["knowable_at_utc"] == rec["observed_at_utc"]


def test_officials_rerun_adds_no_rows_and_no_requests(tmp_path, monkeypatch):
    f = _RoutingFetcher(
        {
            "scoreboard": _sb("STATUS_FINAL", datetime(2026, 11, 20, 23, 0, tzinfo=UTC)),
            "summary": _summary_fixture(),
        }
    )
    monkeypatch.setattr(cap, "_d1_ids", lambda fetcher, out_dir: {"1", "2", "10", "20"})
    # the fixture summary names teams 10 and 20; the scoreboard names 1 and 2: only the scoreboard decides D1
    first = cap.cmd_officials(f, "2026-11-20", "2026-11-20", tmp_path)
    n, reqs = _lines(tmp_path / "game_facts.jsonl"), f.requests
    second = cap.cmd_officials(f, "2026-11-20", "2026-11-20", tmp_path)
    assert first["new_rows"] == 1 and n == 1
    assert second["new_rows"] == 0 and second["already_done"] == 1
    assert (
        _lines(tmp_path / "game_facts.jsonl") == n and f.requests == reqs + 1
    )  # only the scoreboard is re-read
    row = json.loads((tmp_path / "game_facts.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["knowable_at_utc"] == pit.fmt_utc(utc(row["event_start_utc"]) + pit.EVENT_FACT_BUFFER)
    assert "score" not in json.dumps(row).lower()


def test_starters_local_rerun_adds_no_rows(tmp_path):
    root = tmp_path / "boxes" / "2026-11-02"
    root.mkdir(parents=True)
    box = {
        "event_id": "7",
        "event_start_utc": "2026-11-03T00:00Z",
        "home": {"team_id": "10", "players": [{"athlete_id": "1", "starter": True}]},
        "away": {"team_id": "20", "players": [{"athlete_id": "3", "starter": True}]},
    }
    (root / "7.json").write_text(json.dumps(box), encoding="utf-8")
    out = tmp_path / "out"
    assert cap.cmd_starters_local(out, tmp_path / "boxes")["new_rows"] == 1
    assert cap.cmd_starters_local(out, tmp_path / "boxes")["new_rows"] == 0
    row = json.loads((out / "game_facts.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["knowable_at_utc"] == "2026-11-03T06:00:00Z" and row["officials"] is None


# ----------------------------------------------------------------------------- fetcher politeness


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetcher_honours_retry_after_and_backs_off():
    calls = []
    sleeps = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        if len(calls) == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"ok": 1})

    f = nc.Fetcher(max_requests=10, delay_s=0.0, client=_client(handler), sleep=sleeps.append)
    parsed, _raw = f.get_json("http://x/y")
    assert parsed == {"ok": 1} and f.requests == 3 and f.saw_429
    assert any(s >= 7 for s in sleeps)  # Retry-After respected
    assert max(sleeps) <= 300


def test_fetcher_hard_cap_and_non_retryable():
    f = nc.Fetcher(
        max_requests=2,
        delay_s=0.0,
        client=_client(lambda r: httpx.Response(200, json={})),
        sleep=lambda s: None,
    )
    f.get_json("http://x/1")
    f.get_json("http://x/2")
    with pytest.raises(nc.BudgetExhausted):
        f.get_json("http://x/3")
    g = nc.Fetcher(
        max_requests=5, delay_s=0.0, client=_client(lambda r: httpx.Response(404)), sleep=lambda s: None
    )
    assert g.get_json("http://x/missing") is None and g.requests == 1  # 404 is not retried


def test_fetcher_odd_body_returns_none():
    f = nc.Fetcher(
        max_requests=3,
        delay_s=0.0,
        client=_client(lambda r: httpx.Response(200, content=b"<html>")),
        sleep=lambda s: None,
    )
    assert f.get_json("http://x/y") is None


# ----------------------------------------------------------------------------- checks on the stored data (skipped if absent)

DATA = nc.OUT_DIR


def _rows(name: str):
    p = DATA / name
    if not p.exists():
        pytest.skip(f"{name} not present (data tree is untracked)")
    return list(nc.JsonlStore(name, DATA).iter_records())


def test_stored_polls_never_knowable_before_their_release():
    for r in _rows("polls.jsonl"):
        if r["knowable_at_utc"] is None:
            assert r["knowable_basis"] in {"lastUpdated_far_from_date", "no_date"}
            continue
        assert utc(r["knowable_at_utc"]) > utc(r["date_utc"])  # never the week-start stamp itself
        assert utc(r["knowable_at_utc"]) <= utc(r["observed_at_utc"])
        assert utc(r["knowable_at_utc"]) == utc(r["last_updated_utc"]) or r["knowable_basis"].startswith(
            "date_next_et_day"
        )


def test_stored_game_facts_knowable_after_tip_and_hold_no_scores():
    rows = _rows("game_facts.jsonl")
    assert rows
    for r in rows:
        assert utc(r["knowable_at_utc"]) == utc(r["event_start_utc"]) + pit.EVENT_FACT_BUFFER
        assert not ({"home_score", "away_score", "score", "points", "winner"} & set(r))


def test_stored_current_snapshots_are_knowable_at_observation_only():
    for name in ("injuries.jsonl",):
        for r in _rows(name):
            assert r["knowable_at_utc"] == r["observed_at_utc"]
    for r in _rows("rosters.jsonl"):
        if r["season_year"] >= cap.CURRENT_SEASON:
            assert r["knowable_at_utc"] == r["observed_at_utc"]
        else:
            assert utc(r["knowable_at_utc"]) == pit.season_rollover_knowable_at(r["season_year"])


def test_utc_helpers_roundtrip():
    now = datetime.now(UTC).replace(microsecond=0)
    assert pit.parse_utc(pit.fmt_utc(now)) == now
