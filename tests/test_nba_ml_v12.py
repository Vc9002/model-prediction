"""Targeted unit & PIT-invariance tests for NBA Moneyline v12 research pipeline."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from ml_v12.features import MLMatchupTracker, SequentialEloTracker, SequentialMarginTrendTracker

from model_prediction.features.nba_player_ratings import GameBox, PlayerLine


def _fake_game(
    event_id: str,
    date_str: str,
    home_id: str,
    away_id: str,
    home_score: int,
    away_score: int,
    *,
    season_year: int = 2025,
) -> GameBox:
    def _roster(prefix: str, pts: int, is_home: bool) -> list[PlayerLine]:
        each = pts // 5
        return [
            PlayerLine(
                player_id=f"{prefix}_{i}",
                name=f"Player {prefix} {i}",
                home=is_home,
                minutes=48.0,
                starter=(i == 0),
                stats=(float(each), 2.0, 4.0, 3.0, 1.0, 0.5, 2.0, 2.0, 10.0, 3.0, 4.0),
            )
            for i in range(5)
        ]

    return GameBox(
        event_id=event_id,
        date=date_str,
        start_utc=f"{date_str}T23:00:00Z",
        season_year=season_year,
        season_type="regular-season",
        home_id=home_id,
        away_id=away_id,
        home_name=f"Team {home_id}",
        away_name=f"Team {away_id}",
        home_score=home_score,
        away_score=away_score,
        players=tuple(_roster(home_id, home_score, True) + _roster(away_id, away_score, False)),
    )


def test_ml_v12_trackers_are_strictly_pit_invariant() -> None:
    """C-FUT check: mutating a game's score or future dates never changes earlier features."""
    g1 = _fake_game("g1", "2024-11-01", "H", "A", 112, 104)
    g2 = _fake_game("g2", "2024-11-03", "H", "A", 108, 101)
    g2_mutated = _fake_game("g2", "2024-11-03", "H", "A", 80, 140)

    def _run(g_list: list[GameBox]) -> tuple[dict[str, float], dict[str, float], tuple[float, float]]:
        mt = MLMatchupTracker()
        et = SequentialEloTracker(k=10.0, home_advantage=90.0, offseason_regression=0.65)
        tt = SequentialMarginTrendTracker()
        feats = {}
        for g in g_list:
            et.begin_day(g.date)
            f = mt.extract_ml_features(g)
            t = tt.pregame_features(g.home_name, g.away_name, g.season_year)
            e = et.pregame_features(g.home_name, g.away_name)
            feats[g.event_id] = (f, t, e)
            mt.advance_game(g)
            et.update_game(g)
            tt.update_game(g)
        return feats["g1"][0], feats["g2"][0], feats["g2"][2]

    f1_a, f2_a, e2_a = _run([g1, g2])
    f1_b, f2_b, e2_b = _run([g1, g2_mutated])
    assert f1_a == f1_b
    assert f2_a == f2_b
    assert e2_a == e2_b
    assert e2_a[0] > 0.5  # Team H won g1 and has home advantage


def test_ml_v12_sequential_elo_matches_offseason_regression() -> None:
    """Offseason gap > 90 days regresses Elo cleanly without look-ahead."""
    et = SequentialEloTracker(k=20.0, home_advantage=70.0, offseason_regression=0.50, gap_days=90)
    et.begin_day("2024-04-01")
    g1 = _fake_game("g1", "2024-04-01", "BOS", "DET", 125, 95, season_year=2024)
    et.update_game(g1)
    r_after = et.book.rating("Team BOS")
    assert r_after > 1500.0
    et.begin_day("2024-10-20")  # > 90 days later
    r_regressed = et.book.rating("Team BOS")
    assert abs((r_regressed - 1500.0) - 0.5 * (r_after - 1500.0)) < 1e-9


def test_ml_v12_summary_and_report_no_american_odds_if_generated() -> None:
    """If ml_v12 artifacts have been generated, assert clean schema, hash, and zero American odds."""
    report = REPO / "outputs" / "nba" / "ml_v12" / "REPORT.md"
    summary = REPO / "outputs" / "nba" / "ml_v12" / "summary.json"
    artifact_path = REPO / "config" / "models" / "research" / "nba-ml-v12-pure.json"
    if not report.exists() or not summary.exists():
        return
    text = report.read_text(encoding="utf-8")
    # Ensure no standalone American odds tokens (avoid matching win-loss like 69-110)
    assert re.search(r"(?:^|\s)[+-](?:1[0-9]{2}|[2-9][0-9]{2})(?:\s|$)", text) is None
    data = json.loads(summary.read_text(encoding="utf-8"))
    assert "splits" in data and "pm_windows" in data
    if artifact_path.exists():
        from model_prediction.production_registry import compute_artifact_hash

        art = json.loads(artifact_path.read_text(encoding="utf-8"))
        assert art["artifact_hash"] == compute_artifact_hash(art)
        assert art["training"]["market_inputs_used"] is False

        from ml_v12.compare_windows import predict_from_artifact

        # Verify pure artifact scorer matches saved evaluation summary metrics cleanly
        cache_path = REPO / "outputs" / "nba" / "ml_v12" / "dataset_cache.pkl"
        if cache_path.exists():
            import pickle

            import numpy as np

            rows = pickle.loads(cache_path.read_bytes())["rows"]
            s27_rows = [r for r in rows if r["date"] >= "2026-10-20"]
            probs, _ = predict_from_artifact(s27_rows, art)
            y = np.array([r["y"] for r in s27_rows], dtype=float)
            brier = float(np.mean((probs - y) ** 2))
            assert abs(brier - float(art["evaluation_summary"]["s27_all"]["brier"])) < 1e-6
