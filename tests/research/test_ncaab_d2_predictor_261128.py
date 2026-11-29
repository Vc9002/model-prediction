"""Tests for scripts/ncaab_research/data2_261128/d2_predictor.py. Offline only.

Run alone (module names collide with sibling phases):
    .venv/Scripts/python -m pytest tests/research/test_ncaab_d2_predictor_261128.py -o addopts='' -q
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "scripts" / "ncaab_research" / "data2_261128"
sys.path.insert(0, str(HERE))

import d2_common as c
import d2_predictor as p
import d2_usefulness as u


def payload(
    home_id="85", away_id="2589", home_win=62.1, mov=3.14, modified="2023-10-28T00:48Z", with_raw=True
):
    def side(tid, win, m):
        stats = [
            {"name": "matchupquality", "value": 34.4},
            {"name": "teampredwinpct", "value": win},
            {"name": "teampredmov", "value": m},
            {"name": "opponentpredwinpct", "value": 100 - win},
            {"name": "gameProjection", "value": win},
            {"name": "teamChanceLoss", "value": 100 - win},
            {"name": "teamChanceTie", "value": 0.0},
        ]
        if with_raw:
            stats.append({"name": "rawgamescore", "value": 27.2})  # outcome-derived: must never be stored
        return {"team": {"$ref": f"http://x/seasons/2024/teams/{tid}?lang=en"}, "statistics": stats}

    return {
        "lastModified": modified,
        "name": "A at B",
        "homeTeam": side(home_id, home_win, mov),
        "awayTeam": side(away_id, 100 - home_win, -mov),
    }


class FakeFetcher:
    def __init__(self, payloads):
        self.payloads = payloads
        self.requests = 0

    def get_json(self, url, params=None):
        self.requests += 1
        return self.payloads.get(url)


def test_rawgamescore_is_never_stored():
    parsed = p.parse_predictor(payload())
    assert "rawgamescore" not in json.dumps(parsed)
    assert parsed["other_stat_names"] == ["teamChanceTie"]
    assert set(parsed["home"]) == set(p.STAT_WHITELIST)


def test_home_and_away_mirror_and_sign_is_pinned():
    parsed = p.parse_predictor(payload(home_win=73.22, mov=6.2854))
    assert parsed["home"]["teampredmov"] == -parsed["away"]["teampredmov"] > 0
    assert abs(parsed["home"]["teampredwinpct"] + parsed["away"]["teampredwinpct"] - 100) < 1e-9
    assert parsed["home_ref_team_id"] == "85" and parsed["away_ref_team_id"] == "2589"


def test_missing_side_fails_closed():
    bad = payload()
    del bad["awayTeam"]
    assert p.parse_predictor(bad) is None
    assert p.parse_predictor({"homeTeam": {}, "awayTeam": {}}) is None
    assert p.parse_predictor(None) is None


def test_rerun_adds_no_duplicates_and_new_stamp_adds_one_revision(tmp_path):
    store = c.JsonlStore("predictor.jsonl", tmp_path)
    url = p.predictor_url("E1")
    meta = {
        "start_utc": "2023-11-06T17:00Z",
        "season_year": 2024,
        "home_team_id": "85",
        "away_team_id": "2589",
    }
    assert p.fetch_and_store(FakeFetcher({url: payload()}), store, "E1", meta) == "stored"
    assert p.fetch_and_store(FakeFetcher({url: payload()}), store, "E1", meta) == "dup"
    fresh = c.JsonlStore("predictor.jsonl", tmp_path)  # a new process reloads the keys from disk
    assert p.fetch_and_store(FakeFetcher({url: payload()}), fresh, "E1", meta) == "dup"
    revised = FakeFetcher({url: payload(modified="2023-11-06T12:00Z", home_win=60.0)})
    assert (
        p.fetch_and_store(revised, store, "E1", meta) == "stored"
    )  # a revised forecast is a new, timestamped row
    assert len((tmp_path / "predictor.jsonl").read_text().splitlines()) == 2


def test_empty_payload_is_logged_as_skip_not_guessed(tmp_path):
    store = c.JsonlStore("predictor.jsonl", tmp_path)
    assert p.fetch_and_store(FakeFetcher({}), store, "E9", {"start_utc": "x"}) == "skip"
    assert not (tmp_path / "predictor.jsonl").exists()
    assert "no_payload" in (tmp_path / "skips.jsonl").read_text()


def test_id_mapping_matches_scoreboard_ids_and_orientation(tmp_path):
    store = c.JsonlStore("predictor.jsonl", tmp_path)
    good = {"start_utc": "t", "season_year": 2025, "home_team_id": "85", "away_team_id": "2589"}
    swapped = {"start_utc": "t", "season_year": 2025, "home_team_id": "2589", "away_team_id": "85"}
    p.fetch_and_store(FakeFetcher({p.predictor_url("A"): payload()}), store, "A", good)
    p.fetch_and_store(FakeFetcher({p.predictor_url("B"): payload()}), store, "B", swapped)
    rows = {r["event_id"]: r for r in store.iter_records()}
    assert rows["A"]["home_ref_team_id"] == rows["A"]["scoreboard_home_team_id"]
    assert (
        rows["B"]["home_ref_team_id"] == rows["B"]["scoreboard_away_team_id"]
    )  # orientation mismatch is visible


def test_stamp_after_tip_is_not_usable():
    rows = [{"last_modified": "2024-11-07T19:08Z", "home": {"teampredmov": 1.0}}]
    assert u.valid_bpi(rows, "2024-11-04T17:00Z") is None  # computed after the game: fail closed
    assert u.valid_bpi(rows, "2024-11-07T19:08Z") is not None  # at tip counts
    both = [*rows, {"last_modified": "2024-11-03T10:00Z", "home": {"teampredmov": 2.0}}]
    assert u.valid_bpi(both, "2024-11-04T17:00Z")["home"]["teampredmov"] == 2.0


def test_select_backfill_is_lined_final_d1_newest_first_and_resumable(tmp_path, monkeypatch):
    sb = tmp_path / "sb.jsonl"
    base = {
        "season_year": 2026,
        "neutral": False,
        "competition_type": "STD",
        "home_team_id": "10",
        "away_team_id": "20",
    }
    final = {"state": "post", "status_name": "STATUS_FINAL"}
    evs = [
        {**base, **final, "event_id": "1", "start_utc": "2026-01-01T00:00Z"},
        {**base, **final, "event_id": "2", "start_utc": "2026-01-02T00:00Z"},
        {
            **base,
            "event_id": "3",
            "start_utc": "2026-01-03T00:00Z",
            "state": "post",
            "status_name": "STATUS_POSTPONED",
        },
        {**base, **final, "event_id": "4", "start_utc": "2026-01-04T00:00Z"},  # no line
    ]
    sb.write_text(json.dumps({"date": "2026-01-01", "events": evs}) + "\n", encoding="utf-8")
    lines = tmp_path / "l.jsonl"
    lines.write_text(
        "".join(
            json.dumps({"event_id": e, "selected": {"home_spread_line": -3.5}}) + "\n"
            for e in ("1", "2", "3")
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(c, "SCOREBOARD", sb)
    monkeypatch.setattr(c, "ESPN_LINES", lines)
    monkeypatch.setattr(c, "d1_team_ids", lambda path=None: {"10", "20"})
    todo = p.select_backfill([2026], set())
    assert [e["event_id"] for e in todo] == ["2", "1"]
    assert [e["event_id"] for e in p.select_backfill([2026], {"2"})] == ["1"]  # resume skips stored events


class StubFetcher(FakeFetcher):
    max_requests = 10
    status_counts: dict = {}  # noqa: RUF012
    retries = 0
    saw_429 = False
    max_retry_after_s = None
    delay_s = 0.0

    def close(self):
        pass


def test_backfill_facts_takes_only_final_d1_games_without_a_row(tmp_path, monkeypatch):
    facts = tmp_path / "game_facts.jsonl"
    base = {"source": "summary", "status": "STATUS_FINAL", "event_start_utc": "2026-11-20T23:00Z"}
    rows = [
        {**base, "event_id": "1", "home_team_id": "10", "away_team_id": "20", "starters": {"10": ["a"]}},
        {**base, "event_id": "2", "home_team_id": "10", "away_team_id": "999"},  # non-D1 opponent
        {**base, "event_id": "3", "home_team_id": "10", "away_team_id": "20", "status": "STATUS_SCHEDULED"},
        {**base, "event_id": "4", "home_team_id": "10", "away_team_id": "20"},  # already stored
    ]
    facts.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(p, "FACTS_FILE", facts)
    monkeypatch.setattr(c, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(c, "d1_team_ids", lambda path=None: {"10", "20"})
    store = c.JsonlStore(p.STORE)
    store.append("old", {"event_id": "4"})
    stub = StubFetcher({p.predictor_url("1"): payload(home_id="10", away_id="20")})
    monkeypatch.setattr(c, "Fetcher", lambda **kw: stub)
    out = p.cmd_backfill_facts(type("A", (), {"max_requests": 10, "delay": 0.0})())
    assert out["todo_at_start"] == 1 and out["stored"] == 1 and stub.requests == 1
    stored = {r["event_id"]: r for r in c.JsonlStore(p.STORE).iter_records()}
    assert stored["1"]["season_year"] == 2027 and "starters" not in json.dumps(stored["1"])


def test_drift_rows_are_never_dropped_and_carry_tip_time(tmp_path, monkeypatch):
    """A date-only key dropped every later same-day drift run (2026-11-29: 55 changes counted, none stored)."""
    monkeypatch.setattr(c, "OUT_DIR", tmp_path)
    store = c.JsonlStore("predictor.jsonl", tmp_path)
    for eid, start in (("PLAYED", "2020-01-01T00:00Z"), ("UPCOMING", "2099-01-01T00:00Z")):
        meta = {"start_utc": start, "season_year": 2026, "home_team_id": "85", "away_team_id": "2589"}
        stored = p.fetch_and_store(
            FakeFetcher({p.predictor_url(eid): payload(modified="2019-12-31T00:00Z")}), store, eid, meta
        )
        assert stored == "stored"
    after = {
        p.predictor_url(e): payload(modified="2019-12-31T01:00Z", home_win=60.0)
        for e in ("PLAYED", "UPCOMING")
    }

    class LoggedFetcher(FakeFetcher):  # log_run reads the real Fetcher's counters
        max_requests, status_counts, retries, saw_429, max_retry_after_s, delay_s = (
            10,
            {},
            0,
            False,
            None,
            0.0,
        )

        def close(self):
            pass

    monkeypatch.setattr(c, "Fetcher", lambda **kw: LoggedFetcher(after))
    ticks = iter(range(10_000))  # a clock that advances: drift keys carry the capture second
    monkeypatch.setattr(
        c, "utc_now_iso", lambda: f"2026-11-29T09:{next(ticks) // 60:02d}:{next(ticks) % 60:02d}Z"
    )
    ns = type("NS", (), {"max_requests": 10, "delay": 0.0, "n": 10, "pregame_only": False})()
    p.cmd_drift(ns)
    p.cmd_drift(ns)  # a second run on the same day must still store its rows
    rows = [json.loads(x) for x in (tmp_path / "predictor_drift.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    by_event = {r["event_id"]: r for r in rows}
    assert by_event["PLAYED"]["played_before_refetch"] is True
    assert by_event["UPCOMING"]["played_before_refetch"] is False
    assert by_event["PLAYED"]["event_start_utc"] == "2020-01-01T00:00Z"
