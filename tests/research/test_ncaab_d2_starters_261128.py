"""Tests for scripts/ncaab_research/data2_261128/d2_starters.py. Offline only.

Run alone (module names collide with sibling phases):
    .venv/Scripts/python -m pytest tests/research/test_ncaab_d2_starters_261128.py -o addopts='' -q
"""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "scripts" / "ncaab_research" / "data2_261128"
sys.path.insert(0, str(HERE))

import d2_common as c
import d2_starters as s


def players(prefix: str, n_starters: int = 5):
    return [
        {"athlete_id": f"{prefix}{i}", "starter": i < n_starters, "minutes": 20, "points": 7, "name": "X"}
        for i in range(10)
    ]


def box(event_id="E1", home_pl=None, away_pl=None, season=2025):
    return {
        "event_id": event_id,
        "event_start_utc": "2025-01-10T00:00Z",
        "game_date": "2025-01-09",
        "season_year": season,
        "observed_at_utc": "2026-11-21T00:00:00+00:00",
        "home": {"team_id": "10", "periods": 2, "players": home_pl or players("h"), "score_header": 80},
        "away": {"team_id": "20", "periods": 2, "players": away_pl or players("a"), "score_header": 70},
    }


def write_box(root: Path, d: dict) -> Path:
    day = root / d["game_date"]
    day.mkdir(parents=True, exist_ok=True)
    path = day / f"{d['event_id']}.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    return path


def test_local_rows_hold_ids_and_flags_but_no_scores(tmp_path):
    path = write_box(tmp_path, box())
    rows = s.local_rows(path)
    assert len(rows) == 2 and all(r["gate_ok"] and r["n_starters"] == 5 for r in rows)
    text = json.dumps(rows)
    for forbidden in ("score", "points", "minutes"):
        assert forbidden not in text
    assert rows[0]["knowable_at_utc"] == rows[0]["event_start_utc"]  # the flag is fixed at tip


def test_gate_fails_on_wrong_count_or_shared_athletes(tmp_path):
    four = write_box(tmp_path, box("E2", home_pl=players("h", 4)))
    r = {x["side"]: x for x in s.local_rows(four)}
    assert not r["home"]["gate_ok"] and r["away"]["gate_ok"]
    copied = write_box(
        tmp_path, box("E3", away_pl=players("h"))
    )  # ESPN copied one side's list onto the other
    assert not any(x["gate_ok"] for x in s.local_rows(copied))


def test_unlisted_season_is_unreadable(tmp_path):
    assert s.local_rows(write_box(tmp_path, box("E4", season=2020))) == []


def test_build_local_is_idempotent(tmp_path, monkeypatch):
    root = tmp_path / "boxes"
    write_box(root, box("E5"))
    monkeypatch.setattr(s, "BOX_ROOT", root)
    monkeypatch.setattr(c, "OUT_DIR", tmp_path / "out")
    first = s.cmd_build_local(None)
    second = s.cmd_build_local(None)
    assert first["rows_new"] == 2 and second["rows_new"] == 0 and second["rows_dup"] == 2
    assert len((tmp_path / "out" / s.STORE).read_text().splitlines()) == 2


def summary(starters_home=5, state="in", clock="19:12"):
    def block(tid, n):
        return {
            "team": {"id": tid},
            "statistics": [
                {"athletes": [{"athlete": {"id": f"{tid}{i}"}, "starter": i < n} for i in range(8)]}
            ],
        }

    return {
        "header": {
            "competitions": [
                {
                    "date": "2026-11-28T23:00Z",
                    "competitors": [
                        {"homeAway": "home", "team": {"id": "10"}, "score": "31"},
                        {"homeAway": "away", "team": {"id": "20"}, "score": "29"},
                    ],
                    "status": {"period": 1, "displayClock": clock, "type": {"state": state}},
                }
            ]
        },
        "boxscore": {"players": [block("10", starters_home), block("20", 5)]},
    }


def test_live_parse_never_returns_scores():
    facts = s.parse_live_summary(summary())
    assert set(facts) == {
        "event_start_utc",
        "home_team_id",
        "away_team_id",
        "state",
        "period",
        "clock",
        "starters",
    }
    assert "31" not in json.dumps(facts) and "29" not in json.dumps(facts)


def test_live_store_requires_exactly_five_and_is_idempotent(tmp_path):
    store = c.JsonlStore(s.STORE, tmp_path)
    ev = {"event_id": "E6", "season_year": 2027}
    facts = s.parse_live_summary(summary(starters_home=4))
    assert (
        s.store_live(store, ev, facts, "http://x") == 1
    )  # home has 4 flags: skipped and logged; away stored
    assert "n_starters=4" in (tmp_path / "skips.jsonl").read_text()
    assert s.store_live(store, ev, facts, "http://x") == 0  # re-run adds nothing


def test_live_row_is_observed_after_tip(tmp_path):
    store = c.JsonlStore(s.STORE, tmp_path)
    facts = s.parse_live_summary(summary())
    facts["event_start_utc"] = (datetime.now(UTC) - timedelta(minutes=7)).strftime("%Y-%m-%dT%H:%MZ")
    s.store_live(store, {"event_id": "E7", "season_year": 2027}, facts, "http://x")
    row = next(store.iter_records())
    assert row["basis"] == "live_poll" and 5 <= row["minutes_after_tip"] <= 9
    observed = datetime.strptime(row["observed_at_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    tip = datetime.strptime(facts["event_start_utc"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC)
    assert observed >= tip
