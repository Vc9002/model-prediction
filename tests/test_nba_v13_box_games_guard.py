"""NBA v13 serving needs the gitignored box-games history; without it, it must price nothing."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from model_prediction.cli import forecast as forecast_cli
from model_prediction.features.nba_player_ratings import BoxGamesUnavailableError, load_serving_box_games
from model_prediction.models import nba_ml_v13, nba_spread_v13

BUILD = "scripts/nba_v10/player_build_data.py box"
ROW = {
    "event_id": "1",
    "date": "2025-11-01",
    "start_utc": "2025-11-01T23:00:00Z",
    "season_year": 2026,
    "season_type": "regular",
    "home_id": "1",
    "away_id": "2",
    "home_name": "BOS",
    "away_name": "BKN",
    "home_score": 100,
    "away_score": 90,
}


class _Ledger:
    """Fails the test on any use: a blocked slate must not touch a ledger."""

    def __getattr__(self, name: str):
        raise AssertionError(f"ledger used: {name}")


def _without_box_file(monkeypatch: pytest.MonkeyPatch, module, tmp_path: Path) -> None:
    """Point only the data tree at an empty directory (this machine has the real file)."""
    real = module.ForwardConfig

    def default(*args):
        return replace(real.default(*args), repo_data=tmp_path / "data")

    monkeypatch.setattr(module, "ForwardConfig", SimpleNamespace(default=default))


def test_present_box_file_loads(tmp_path: Path) -> None:
    path = tmp_path / "box_games.jsonl"
    path.write_text(json.dumps(ROW) + "\n", encoding="utf-8")
    assert [g.event_id for g in load_serving_box_games(path)] == ["1"]


SHORT_PLAYER = json.dumps({**ROW, "players": [["7", "A"]]}) + "\n"


@pytest.mark.parametrize("content", [None, "", "not json\n", '{"date": "2025-11-01"}\n', SHORT_PLAYER])
def test_unusable_box_file_names_path_and_build_command(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "box_games.jsonl"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(BoxGamesUnavailableError) as err:
        load_serving_box_games(path)
    assert str(path) in str(err.value) and BUILD in str(err.value)


def test_box_file_with_only_holdout_rows_says_so(tmp_path: Path) -> None:
    path = tmp_path / "box_games.jsonl"
    path.write_text(json.dumps({**ROW, "date": "2099-01-01"}) + "\n", encoding="utf-8")
    with pytest.raises(BoxGamesUnavailableError, match="on or after the holdout start"):
        load_serving_box_games(path)


def test_moneyline_without_box_file_is_unavailable_and_logs_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _without_box_file(monkeypatch, nba_ml_v13, tmp_path)
    monkeypatch.setattr(forecast_cli, "_nba_ml_v13_routed", lambda: True)
    monkeypatch.setattr(
        forecast_cli, "ESPNClient", lambda: SimpleNamespace(scoreboard=lambda *_: {"events": []})
    )
    # an isolated runtime root, so no state cached by a real run can answer
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path / "runtime"))

    result = forecast_cli._forecast_learned_sport(
        "nba",
        "2026-11-19",
        True,
        {"models": {"NBA": {}}, "project": {}},
        None,
        None,
        _Ledger(),
        force=True,
    )

    assert result["status"] == "forecast_unavailable"
    assert "box_games.jsonl" in result["reason"] and BUILD in result["reason"]
    assert result["candidates"] == [] and result["logged"] == 0
    assert "nba-ml-v13 moneyline blocked" in caplog.text and BUILD in caplog.text


def test_spread_without_box_file_is_blocked_with_no_contracts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _without_box_file(monkeypatch, nba_spread_v13, tmp_path)

    def no_provider_call(*_):
        raise AssertionError("scoreboard called for a blocked slate")

    observed = datetime.now(UTC)
    result = nba_spread_v13.build_nba_spread_v13_slate(
        data_root=tmp_path,
        game_date=(observed + timedelta(days=1)).date().isoformat(),
        client=SimpleNamespace(scoreboard=no_provider_call),
        observed_at=observed,
        snapshot_rows=[],
        select_market_fn=lambda _c: None,
        team_matches_fn=lambda a, b: a == b,
        same_start_fn=lambda a, b: a == b,
        teams_fn=lambda _e: ("a", "b"),
        season_types_fn=lambda _e: {},
    )

    assert result["status"] == "blocked"
    assert "box_games.jsonl" in result["reason"] and BUILD in result["reason"]
    assert result["priced_contracts"] == [] and result["model_version"] == "nba-spread-v13"
