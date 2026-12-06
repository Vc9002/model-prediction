"""Unit tests for NBA Total v14 pure-basketball matchup engine & artifact."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from total_v14.models import MatchupBoxTracker

from model_prediction.features.nba_player_ratings import STAT_KEYS, GameBox, PlayerLine
from model_prediction.production_registry import compute_artifact_hash


def _dummy_game(
    event_id: str,
    date_str: str,
    season_year: int,
    home_score: int,
    away_score: int,
    *,
    home_id: str = "1",
    away_id: str = "2",
) -> GameBox:
    idx = {k: i for i, k in enumerate(STAT_KEYS)}

    def _pl(pid: str, home: bool, pts: int) -> PlayerLine:
        st = [0.0] * len(STAT_KEYS)
        st[idx["pts"]] = float(pts)
        st[idx["fga"]] = 85.0
        st[idx["fta"]] = 20.0
        st[idx["fg3m"]] = 12.0
        st[idx["oreb"]] = 10.0
        st[idx["dreb"]] = 32.0
        st[idx["tov"]] = 14.0
        st[idx["ast"]] = 25.0
        st[idx["stl"]] = 7.0
        st[idx["blk"]] = 5.0
        st[idx["pf"]] = 19.0
        return PlayerLine(
            player_id=pid, name=f"P{pid}", home=home, minutes=240.0, starter=True, stats=tuple(st)
        )

    return GameBox(
        event_id=event_id,
        date=date_str,
        start_utc=f"{date_str}T23:00Z",
        season_year=season_year,
        season_type="regular",
        home_id=home_id,
        away_id=away_id,
        home_name="Atlanta Hawks",
        away_name="Boston Celtics",
        home_score=home_score,
        away_score=away_score,
        players=(_pl("h1", True, home_score), _pl("a1", False, away_score)),
    )


def test_matchup_tracker_pit_order_and_season_isolation() -> None:
    tracker = MatchupBoxTracker()
    g1 = _dummy_game("g1", "2025-11-01", 2026, 120, 110)
    f_before = tracker.extract_game_features(g1)
    assert f_before["lg_tot_45"] == pytest.approx(224.0)

    # Advance after g1 -> now day-2 sees g1
    tracker.advance_game(g1)
    g2 = _dummy_game("g2", "2025-11-03", 2026, 130, 125)
    f_g2 = tracker.extract_game_features(g2)
    assert f_g2["b2b_h"] == 0.0
    assert f_g2["rest_h"] == pytest.approx(2.0)
    assert f_g2["pace_mean_f"] > 90.0

    # Advancing a game on 2025-11-04 gives exact b2b=1.0 vs g2
    tracker.advance_game(g2)
    g3 = _dummy_game("g3", "2025-11-04", 2026, 100, 95)
    f_g3 = tracker.extract_game_features(g3)
    assert f_g3["b2b_h"] == 1.0
    assert f_g3["b2b_a"] == 1.0
    assert f_g3["both_b2b"] == 1.0


def test_nba_total_v14_artifact_hash_is_valid() -> None:
    p = REPO / "config/models/research/nba-total-v14-basketball.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["artifact_hash"] == compute_artifact_hash(doc)
    assert doc["markets"]["total"]["residual_models"]["v14_hgbr"] == 0.5
    assert doc["markets"]["total"]["residual_models"]["v14_xgb"] == 0.5
