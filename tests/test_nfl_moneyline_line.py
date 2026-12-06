"""nfl-moneyline-line-lr-v5: the point spread as the moneyline model's one input (2026-12-03)."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from model_prediction import cli as cli_package
from model_prediction import learned_forward, validation
from model_prediction.cli import forecast as cli_forecast
from model_prediction.config import PROJECT_ROOT, load_config
from model_prediction.data_sources.espn_nfl_odds import capture_nfl_espn_odds
from model_prediction.features.base import FeatureStore
from model_prediction.features.elo_ratings import build_elo
from model_prediction.features.nfl_pregame_line import (
    HOME_FAVOURITISM_FEATURE,
    NO_CALL_MISSING,
    NO_CALL_STALE,
    closing_home_favouritism,
    pregame_home_favouritism,
)
from model_prediction.features.trends import TrendEngine
from model_prediction.learned_replay import build_snapshot, replay_snapshot
from model_prediction.models.learned_market import LearnedMarketArtifact
from model_prediction.production_registry import ProductionModelRegistry

ARTIFACT = Path(__file__).resolve().parents[1] / "config" / "models" / "nfl-moneyline-line-lr-v5.json"
KICKOFF = datetime(2026, 12, 6, 18, tzinfo=UTC)


def _capture(root: Path, at: datetime, home_line: float | None, event_id: str = "401") -> None:
    """Store one consensus record through the real capture and parser."""
    odds: dict = {"provider": {"name": "DraftKings"}, "overUnder": 44.5}
    if home_line is not None:
        odds["spread"] = home_line
    event = {
        "id": event_id,
        "date": KICKOFF.isoformat(),
        "competitions": [
            {
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": "Home Team"}},
                    {"homeAway": "away", "team": {"displayName": "Away Team"}},
                ],
                "odds": [odds],
            }
        ],
    }
    client = SimpleNamespace(scoreboard=lambda *_: {"events": [event]})
    assert capture_nfl_espn_odds(root, "2026-12-06", days=1, client=client, now=at)["records_written"] == 1


def _serve(root: Path, decision: datetime) -> float:
    return pregame_home_favouritism(root, "401", KICKOFF, decision)


def test_serving_reads_the_latest_line_stored_at_or_before_the_decision(tmp_path):
    _capture(tmp_path, KICKOFF - timedelta(hours=3), -3.5)
    _capture(tmp_path, KICKOFF - timedelta(hours=1), -6.5)
    # ESPN's home line is negative for a favoured home side; the feature is positive for it.
    assert _serve(tmp_path, KICKOFF - timedelta(hours=2)) == 3.5
    assert _serve(tmp_path, KICKOFF - timedelta(minutes=30)) == 6.5


def test_a_missing_old_or_empty_line_is_a_no_call_never_a_pick_em(tmp_path):
    with pytest.raises(ValueError, match=NO_CALL_MISSING):
        _serve(tmp_path, KICKOFF - timedelta(hours=1))
    _capture(tmp_path, KICKOFF - timedelta(hours=10), -3.5)
    with pytest.raises(ValueError, match=NO_CALL_STALE):
        _serve(tmp_path, KICKOFF - timedelta(hours=1))
    _capture(tmp_path, KICKOFF - timedelta(hours=2), None)
    with pytest.raises(ValueError, match=NO_CALL_MISSING):
        _serve(tmp_path, KICKOFF - timedelta(hours=1))


def _history(root: Path, games: int = 60) -> None:
    path = root / "processed" / "nfl" / "games.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    first = datetime(2026, 9, 10, 18, tzinfo=UTC)
    rows = [
        {
            "event_id": str(1000 + i),
            "event_start_utc": (first + timedelta(days=i)).isoformat(),
            "league": "NFL",
            "home_team": ("Home Team", "Away Team")[i % 2],
            "away_team": ("Away Team", "Home Team")[i % 2],
            "home_score": 24 + i % 5,
            "away_score": 17,
            "season_type": "regular",
        }
        for i in range(games)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _schedule(root: Path, lines: dict[str, float | None]) -> None:
    folder = root / "processed" / "nfl" / "efficiency_snapshots" / "20261201T000000000000Z"
    folder.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"espn": list(lines), "spread_line": list(lines.values())}).write_parquet(
        folder / "schedule.parquet"
    )
    digest = hashlib.sha256((folder / "schedule.parquet").read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps({"sha256": {"schedule.parquet": digest}}))


def test_training_and_serving_give_the_same_number_for_the_same_line(tmp_path):
    _history(tmp_path)
    _schedule(tmp_path, {"1059": 3.5, "1058": None})  # nflverse: positive means home favoured
    rows = {r.event_id: r for r in validation.build_walk_forward_rows(FeatureStore(tmp_path), "nfl")}
    assert rows["1059"].home_favouritism_points == 3.5
    assert rows["1058"].home_favouritism_points is None
    with pytest.raises(TypeError):
        validation._matrix([rows["1058"]], (HOME_FAVOURITISM_FEATURE,))
    _capture(tmp_path, KICKOFF - timedelta(hours=1), -3.5)
    features = _features(tmp_path, KICKOFF - timedelta(minutes=30))
    assert features[HOME_FAVOURITISM_FEATURE] == rows["1059"].home_favouritism_points


def test_a_tampered_schedule_is_not_used(tmp_path):
    _schedule(tmp_path, {"1059": 3.5})
    next(tmp_path.glob("processed/nfl/efficiency_snapshots/*/schedule.parquet")).write_bytes(b"changed")
    assert closing_home_favouritism(tmp_path) == {}


def _features(root: Path, decision: datetime) -> dict[str, float]:
    _history(root)
    store = FeatureStore(root)
    history = store.load_games("nfl")
    trends = TrendEngine(history)
    features, unavailable = learned_forward._compute_features(
        "nfl",
        LearnedMarketArtifact.load(ARTIFACT),
        "Home Team",
        "Away Team",
        "401",
        "2026-12-06",
        KICKOFF,
        history,
        build_elo(history, "nfl"),
        trends.team_trend("Home Team"),
        trends.team_trend("Away Team"),
        root,
        decision,
    )
    assert unavailable == ()
    return features


def test_serving_features_skip_the_game_when_there_is_no_line(tmp_path):
    with pytest.raises(ValueError, match=NO_CALL_MISSING):
        _features(tmp_path, KICKOFF - timedelta(hours=1))


def test_the_artifact_loads_prices_the_line_and_replays():
    artifact = LearnedMarketArtifact.load(ARTIFACT)
    model = artifact.raw["market_models"]["moneyline"]
    assert model["feature_names"] == [HOME_FAVOURITISM_FEATURE]
    home = artifact.probability("moneyline", {HOME_FAVOURITISM_FEATURE: 7.0})
    expected = 1 / (1 + math.exp(-(model["intercept"] + 7.0 * model["coefficients"][0])))
    assert home == pytest.approx(expected)
    assert 0.65 < home < 0.80
    assert artifact.probability("moneyline", {HOME_FAVOURITISM_FEATURE: -7.0}) < 0.35
    assert artifact.threshold("moneyline") >= 0.5 and artifact.qualified
    snapshot = build_snapshot(
        artifact,
        {HOME_FAVOURITISM_FEATURE: 7.0, "elo_probability": 0.5},
        event_id="401",
        observed_at_utc=(KICKOFF - timedelta(hours=1)).isoformat(),
        event_start_utc=KICKOFF.isoformat(),
        base_home_probability=home,
        served_home_probability=home,
        adjustment={"method": "identity", "applied": False, "reason": "not_applicable"},
    )
    assert replay_snapshot(snapshot) == pytest.approx(home)


def _fake_espn():
    event = {
        "id": "401",
        "date": KICKOFF.isoformat(),
        "competitions": [
            {
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": "Home Team"}},
                    {"homeAway": "away", "team": {"displayName": "Away Team"}},
                ]
            }
        ],
    }
    return SimpleNamespace(scoreboard=lambda *_: {"events": [event]})


@pytest.mark.parametrize(
    ("minimum_team_games", "reason", "declined"),
    [
        (10, NO_CALL_MISSING, [["NFL", "401", "moneyline", "nfl-moneyline-line-lr-v5"]]),
        (500, "insufficient_team_history", None),
    ],
)
def test_only_a_line_no_call_declines_the_slot_for_earlier_models(
    monkeypatch, tmp_path, minimum_team_games, reason, declined
):
    """The real slate builder and no stored line: its reason text is what the decline keys on."""
    _history(tmp_path)
    monkeypatch.setattr(learned_forward, "_slate_cache", {})  # its key carries neither data root nor floor
    monkeypatch.setattr(cli_forecast, "ESPNClient", _fake_espn)
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: KICKOFF - timedelta(hours=1))
    config = {
        "models": {
            "NFL": {
                "production_artifact": str(ARTIFACT),
                "min_edge": 0.05,
                "minimum_team_history_games": minimum_team_games,
            }
        },
        "project": {"maximum_data_age_hours": 12, "ledger_path": str(tmp_path / "picks.xlsx")},
        "bankroll": {},
    }
    result = cli_package._forecast_learned_sport("nfl", "2026-12-06", False, config)
    assert [item["reason"].startswith(reason) for item in result["skipped"]] == [True]
    assert result.get("declined_slots") == declined


def test_the_served_moneyline_file_is_the_registered_champion():
    """NFL moneyline serves from config/model.yaml, which promotion does not edit: a half switch would
    serve one model and downgrade every call as not the champion."""
    served = LearnedMarketArtifact.load(PROJECT_ROOT / load_config()["models"]["NFL"]["production_artifact"])
    champion = ProductionModelRegistry.load(PROJECT_ROOT).champion("NFL", "moneyline")
    assert served.version == champion.model_id
    assert load_config()["models"]["NFL"]["active_production_version"] == champion.model_id
