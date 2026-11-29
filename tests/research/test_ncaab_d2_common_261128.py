"""Tests for scripts/ncaab_research/data2_261128/d2_common.py. Offline only.

Run alone (module names collide with sibling phases):
    .venv/Scripts/python -m pytest tests/research/test_ncaab_d2_common_261128.py -o addopts='' -q
"""

import json
import sys
from pathlib import Path

import httpx
import pytest

HERE = Path(__file__).resolve().parents[2] / "scripts" / "ncaab_research" / "data2_261128"
sys.path.insert(0, str(HERE))

import d2_common as c


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _fetcher(handler, cap=10, sleep=lambda s: None) -> c.Fetcher:
    return c.Fetcher(max_requests=cap, delay_s=0, client=_client(handler), sleep=sleep)


def test_hard_cap_is_enforced_at_construction():
    with pytest.raises(ValueError):
        c.Fetcher(max_requests=c.HARD_CAP_REQUESTS + 1)


def test_budget_exhausted_stops_the_run():
    f = _fetcher(lambda r: httpx.Response(200, json={"ok": 1}), cap=2)
    assert f.get_json("http://x/1") == {"ok": 1}
    assert f.get_json("http://x/2") == {"ok": 1}
    with pytest.raises(c.BudgetExhausted):
        f.get_json("http://x/3")
    assert f.requests == 2


def test_retry_after_is_honoured_and_backoff_grows():
    calls = {"n": 0}
    slept: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "17"})
        if calls["n"] == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"v": 1})

    f = _fetcher(handler, sleep=slept.append)
    assert f.get_json("http://x") == {"v": 1}
    assert f.saw_429 and f.max_retry_after_s == 17.0
    assert max(slept) >= 17.0  # waited at least the server's Retry-After
    assert f.requests == 3 and f.retries == 2


def test_404_is_not_retried_and_returns_none():
    f = _fetcher(lambda r: httpx.Response(404))
    assert f.get_json("http://x") is None
    assert f.requests == 1


def test_non_json_body_returns_none_not_a_guess():
    f = _fetcher(lambda r: httpx.Response(200, text="<html>"))
    assert f.get_json("http://x") is None


def test_store_is_idempotent_and_streams_keys(tmp_path):
    s = c.JsonlStore("a.jsonl", tmp_path)
    assert s.append("k1", {"v": 1}) is True
    assert s.append("k1", {"v": 2}) is False
    s2 = c.JsonlStore("a.jsonl", tmp_path)  # a fresh process re-reads the keys from disk
    assert s2.append("k1", {"v": 3}) is False
    assert s2.append("k2", {"v": 3}) is True
    assert len((tmp_path / "a.jsonl").read_text().splitlines()) == 2


def test_ref_id_parses_core_refs():
    assert c.ref_id("http://x/seasons/2024/teams/85?lang=en&region=us", "teams") == "85"
    assert c.ref_id(None, "teams") is None
    assert c.ref_id("http://x/other/1", "teams") is None


def test_event_index_reads_no_scores_and_filters_d1(tmp_path):
    sb = tmp_path / "sb.jsonl"
    ev = {
        "event_id": "1",
        "season_year": 2025,
        "start_utc": "2025-01-01T00:00Z",
        "home_team_id": "10",
        "away_team_id": "20",
        "neutral": False,
        "state": "post",
        "status_name": "STATUS_FINAL",
        "competition_type": "STD",
        "home_score": 99,
        "away_score": 1,
        "home_assists": 5,
    }
    ev2 = {**ev, "event_id": "2", "away_team_id": "999"}  # non-D1 opponent
    sb.write_text(json.dumps({"date": "2024-12-31", "events": [ev, ev2]}) + "\n", encoding="utf-8")
    out = list(c.iter_event_index({2025}, sb, d1={"10", "20"}))
    assert [e["event_id"] for e in out] == ["1"]
    assert "home_score" not in out[0] and "away_score" not in out[0]
    assert out[0]["game_date_et"] == "2024-12-31"


def test_d1_team_list_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        c.d1_team_ids(tmp_path / "missing.jsonl")
    small = tmp_path / "t.jsonl"
    small.write_text(json.dumps({"team_id": "1"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        c.d1_team_ids(small)
