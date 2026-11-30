"""Research-only checks for scripts/research/nba_moneyline_accuracy (not part of the core suite).

The study's conclusions rest on two properties: its incremental Elo equals the serving
``build_elo`` at default settings, and no candidate feature for a game can see that game's own
result or a same-date result.
"""

from __future__ import annotations

import importlib.util
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

import pytest

from model_prediction.features.base import GameRecord
from model_prediction.features.elo_ratings import build_elo

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "research" / "nba_moneyline_accuracy"


def _load(name: str) -> ModuleType:
    """Load a study script under a unique module name.

    Other research tests put their own ``common`` and ``features`` on sys.path, so a bare import
    here would pick up whichever directory was inserted first when the suites run together.
    """
    unique = f"nba_moneyline_accuracy_{name}"
    spec = importlib.util.spec_from_file_location(unique, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique] = module
    spec.loader.exec_module(module)
    return module


common = _load("common")
ft = _load("features")


def _synthetic_games(seed: int = 7) -> list[dict]:
    """Two short seasons separated by an offseason gap, three games per date."""
    rng = random.Random(seed)
    teams = [str(i) for i in range(1, 11)]
    games = []
    day = datetime(2024, 1, 2, 23, 0, tzinfo=UTC)
    for index in range(120):
        if index == 60:
            day += timedelta(days=150)
        if index % 3 == 0:
            day += timedelta(days=1)
            slate = rng.sample(teams, 6)
        home, away = slate[(index % 3) * 2], slate[(index % 3) * 2 + 1]
        home_score = rng.randint(90, 130)
        away_score = home_score + rng.choice([-15, -7, -2, 3, 8, 21])
        start = day + timedelta(minutes=30 * (index % 3))
        games.append(
            {
                "event_id": str(1000 + index),
                "start": start,
                "date": start.astimezone(ft.EASTERN).date().isoformat(),
                "home": home,
                "away": away,
                "home_score": home_score,
                "away_score": away_score,
            }
        )
    return games


def _records(games: list[dict]) -> list[GameRecord]:
    return [
        GameRecord(
            event_id=g["event_id"],
            event_start_utc=g["start"].isoformat().replace("+00:00", "Z"),
            league="NBA",
            away_team=g["away"],
            home_team=g["home"],
            away_score=g["away_score"],
            home_score=g["home_score"],
        )
        for g in games
    ]


def test_incremental_elo_matches_build_elo_per_day_rebuild() -> None:
    games = _synthetic_games()
    walk = ft.elo_walk(games)
    records = _records(games)
    for game in games:
        prior = [r for r, g in zip(records, games, strict=True) if g["date"] < game["date"]]
        book = build_elo(prior, "nba")
        assert walk[game["event_id"]]["p"] == pytest.approx(
            book.expected_home_win(game["home"], game["away"]), abs=1e-12
        )


def test_features_ignore_own_and_same_date_results() -> None:
    games = _synthetic_games()
    target = games[70]
    changed = [dict(g) for g in games]
    for game in changed:
        if game["date"] == target["date"]:
            game["home_score"], game["away_score"] = game["away_score"] + 40, game["home_score"]
    same_date = [g["event_id"] for g in games if g["date"] == target["date"]]
    assert len(same_date) == 3
    for build in (
        lambda rows: ft.elo_walk(
            rows, k=12.0, home_advantage=90.0, offseason_regression=0.5, split_shrink=20.0
        ),
        lambda rows: ft.margin_rating_walk(rows, alpha=0.05),
        ft.schedule_walk,
    ):
        before, after = build(games), build(changed)
        for event_id in same_date:
            assert before[event_id] == after[event_id]
        later = [g["event_id"] for g in games if g["date"] > target["date"]]
        if build is not ft.schedule_walk:
            assert any(before[e] != after[e] for e in later), "a changed result must reach later dates"


def test_schedule_walk_back_to_back_and_travel() -> None:
    base = datetime(2025, 1, 10, 0, 30, tzinfo=UTC)
    games = [
        {"event_id": "a", "start": base, "home": "2", "away": "9", "home_score": 100, "away_score": 90},
        {
            "event_id": "b",
            "start": base + timedelta(days=1),
            "home": "18",
            "away": "9",
            "home_score": 100,
            "away_score": 90,
        },
    ]
    for game in games:
        game["date"] = game["start"].astimezone(ft.EASTERN).date().isoformat()
    out = ft.schedule_walk(games)
    assert out["a"]["b2b_a"] == 0.0 and out["a"]["miles_a"] == 0.0
    assert out["b"]["b2b_a"] == 1.0 and out["b"]["b2b_h"] == 0.0
    # Boston to New York is roughly 190 miles; the feature is in thousands of miles.
    assert out["b"]["miles_a"] == pytest.approx(0.19, abs=0.03)


def test_paired_bootstrap_sign_and_metrics() -> None:
    rng = random.Random(3)
    dates, outcomes, good, bad = [], [], [], []
    for index in range(600):
        p = rng.uniform(0.2, 0.8)
        outcomes.append(int(rng.random() < p))
        good.append(p)
        bad.append(0.5)
        dates.append(f"2025-01-{1 + index % 28:02d}")
    result = common.paired_block_bootstrap(dates, outcomes, good, bad, draws=500)
    assert result["brier"]["delta"] < 0 and result["brier"]["ci95"][1] < 0
    assert result["log_loss"]["delta"] < 0
    same = common.paired_block_bootstrap(dates, outcomes, good, good, draws=200)
    assert same["brier"]["delta"] == 0.0
    scored = common.metrics(good, outcomes)
    assert 0.0 < scored["brier"] < 0.25 and scored["n"] == 600
    assert sum(row["n"] for row in common.reliability(good, outcomes)) == 600
    assert sum(row["n"] for row in common.favorite_reliability(good, outcomes)) == 600


def test_window_boundaries_are_v5_recorded_dates() -> None:
    assert common.window_of("2025-06-22") == "train"
    assert common.window_of("2025-10-21") == "validation"
    assert common.window_of("2026-02-22") == "validation"
    assert common.window_of("2026-02-23") == "holdout"
    assert common.nba_season("2026-02-23") == "2025-26" and common.nba_season("2026-10-20") == "2026-27"
