"""slate.py: history parity, and nothing from the slate day's finals or a late report reaches a row."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from model_prediction.features.nba_player_ratings import N_STATS, GameBox, PlayerLine
from scripts.nba_research.pure_prob_v1 import inputs, slate

REAL_DAY = "2026-12-21"
PAST_DAY = "2026-12-20"
FETCH_LAG = timedelta(seconds=10)
LATER = datetime(2030, 1, 1, tzinfo=UTC)

# ------------------------------------------------------------------ real data

real = pytest.mark.skipif(
    not inputs.BOX_CACHE.exists() or not (inputs.LIVE_REPORTS / REAL_DAY).is_dir(),
    reason="untracked research data not present",
)


def _finals(games: list, home_score: int) -> list:
    """A final, with a box, for every scheduled game."""
    box = tuple(
        PlayerLine(f"x{i}", f"X {i}", i < 8, 30.0, i % 8 < 5, (float(home_score % 17),) * N_STATS)
        for i in range(16)
    )
    return [replace(g, home_score=home_score, away_score=90, players=box) for g in games]


@real
def test_a_final_of_the_slate_day_changes_no_row_of_that_day() -> None:
    schedule, neutral = inputs.espn_schedule(REAL_DAY)
    assert schedule
    past = [g for g in inputs.load_games(inputs._shift(REAL_DAY, -1)) if g.date >= "2025-10-01"]
    reports = inputs.injury_reports()
    built = [
        slate.build_rows(REAL_DAY, LATER, games=games, schedule=schedule, neutral=neutral, reports=reports)
        for games in (past, past + _finals(schedule, 150), past + _finals(schedule, 60))
    ]
    # 401910168 was still being played when the local score file was written
    assert len(built[0]) == 10 and "401910168" in set(built[0]["event_id"])
    assert built[0]["S_home"].notna().any() and built[0]["injury_known"].any()
    assert not {"home_score", "away_score"} & set(built[0].columns)
    for other in built[1:]:
        pd.testing.assert_frame_equal(built[0], other)


@real
def test_a_slate_row_equals_the_history_row_of_the_same_past_game() -> None:
    rows = slate.build_rows(PAST_DAY, LATER)
    history = inputs.build_history(PAST_DAY)
    past = history[history["date_et"] == PAST_DAY]
    assert len(rows) and rows["injury_known"].all()
    key = "event_id"
    pd.testing.assert_frame_equal(
        rows.sort_values(key).reset_index(drop=True),
        past[list(slate.ROW_COLUMNS)].sort_values(key).reset_index(drop=True),
        check_dtype=False,
    )


# ------------------------------------------------------------------ the publish-time cutoff

TIP = datetime(2026, 12, 22, 0, 0, tzinfo=UTC)
DECISION = TIP - timedelta(minutes=60)
GAME = GameBox(
    "9",
    "2026-12-21",
    TIP.isoformat(),
    2027,
    "regular-season",
    "2",
    "1",
    "Boston Celtics",
    "Atlanta Hawks",
    0,
    0,
    None,
)


def _earlier_games() -> list[GameBox]:
    """Box scores of the two teams, so availability has players to apply the report to."""
    return _finals(
        [
            replace(
                GAME,
                event_id=f"p{day}",
                date=f"2026-12-{day:02d}",
                start_utc=f"2026-12-{day:02d}T23:00:00+00:00",
            )
            for day in range(1, 20, 2)
        ],
        100,
    )


def _store(root, published: list[datetime]) -> None:
    """Live reports listing one player, each fetched ten seconds after it was published."""
    day = root / "2026-12-21"
    day.mkdir(parents=True)
    reports, rows = [], []
    for i, at in enumerate(published):
        stamp = {"published_at_utc": at.isoformat(), "fetched_at_utc": (at + FETCH_LAG).isoformat()}
        reports.append({"filename": f"{i}.pdf", **stamp})
        for team, tri in (("Boston Celtics", "BOS"), ("Atlanta Hawks", "ATL")):
            rows.append(
                {
                    "game_date": "2026-12-21",
                    "team": team,
                    "team_tricode": tri,
                    "away_tricode": "ATL",
                    "home_tricode": "BOS",
                    "player_name": "X",
                    "status": "Out",
                    "report_filename": f"{i}.pdf",
                    **stamp,
                }
            )
    for name, lines in (("reports.jsonl", reports), ("rows.jsonl", rows)):
        (day / name).write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")


@pytest.fixture
def live_store(tmp_path, monkeypatch):
    (tmp_path / "injury_index.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(inputs, "LIVE_REPORTS", tmp_path / "live")
    monkeypatch.setattr(inputs, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(inputs, "PLAYER", tmp_path)
    monkeypatch.setattr(inputs, "RAW_REPORTS", tmp_path)
    inputs._report_rows.cache_clear()
    yield tmp_path / "live"
    inputs._report_rows.cache_clear()


@pytest.mark.parametrize(
    ("published", "used"),
    [
        ([DECISION], DECISION),  # fetched after the cutoff, published at it
        (
            [DECISION - timedelta(minutes=15), DECISION + timedelta(minutes=1)],
            DECISION - timedelta(minutes=15),
        ),
        ([DECISION + timedelta(minutes=1)], None),
    ],
)
def test_a_report_is_selected_by_publish_time_alone(live_store, published, used) -> None:
    _store(live_store, published)
    row = slate.build_rows("2026-12-21", LATER, games=_earlier_games(), schedule=[GAME], neutral={}).iloc[0]
    assert bool(row["injury_known"]) is (used is not None)
    if used is None:
        assert pd.isna(row["report_published_utc"])
    else:
        assert row["report_published_utc"] == used
        assert slate.fetched_times("2026-12-21")[used] == used + FETCH_LAG


# ------------------------------------------------------------------ stale boxes


def test_a_recent_game_without_a_box_marks_both_teams() -> None:
    game = SimpleNamespace(event_id="9", home_id="1", away_id="2")
    missing = slate.missing_boxes("2026-12-21", [], lambda day: [game] if day == "2026-12-20" else [])
    assert missing == {"1": ["2026-12-20:9"], "2": ["2026-12-20:9"]}
