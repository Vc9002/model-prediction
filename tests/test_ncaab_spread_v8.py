"""Tests for ``ncaab-spread-v8`` artifact verification, PIT isolation, symmetry, and pricing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_prediction.features.base import GameRecord
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import load_verified_artifact
from model_prediction.models.ncaab_spread_v8 import (
    NCAAB_SPREAD_V8_VERSION,
    V8_ARTIFACT_PATH,
    V8_FEATURE_NAMES,
    NCAABSpreadModelV8,
)
from model_prediction.models.ncaab_v7_serving import Archive, NCAABV7Serving


def _tiny_archive() -> Archive:
    games = (
        GameRecord(
            event_id="hist_1",
            event_start_utc="2025-11-10T23:00:00Z",
            league="NCAAB",
            away_team="Duke Blue Devils",
            home_team="North Carolina Tar Heels",
            away_score=72,
            home_score=78,
            season_year=2026,
        ),
        GameRecord(
            event_id="hist_2",
            event_start_utc="2025-11-14T23:00:00Z",
            league="NCAAB",
            away_team="North Carolina Tar Heels",
            home_team="Duke Blue Devils",
            away_score=70,
            home_score=74,
            season_year=2026,
        ),
    )
    confs = {
        2026: {
            "Duke Blue Devils": "2",
            "North Carolina Tar Heels": "2",
        },
        2027: {
            "Duke Blue Devils": "2",
            "North Carolina Tar Heels": "2",
        },
    }
    return Archive(games=games, stats={}, conferences=confs, max_season_year=2025)


def test_v8_research_artifact_exists_and_verifies() -> None:
    assert V8_ARTIFACT_PATH.exists(), f"Missing frozen research artifact at {V8_ARTIFACT_PATH}"
    art = load_verified_artifact(V8_ARTIFACT_PATH)
    assert art["model_version"] == NCAAB_SPREAD_V8_VERSION
    assert tuple(art["feature_names"]) == V8_FEATURE_NAMES
    assert len(art["ridge_weights"]) == len(V8_FEATURE_NAMES)
    assert len(art["feature_rms"]) == len(V8_FEATURE_NAMES)
    assert all(float(r) > 0.0 for r in art["feature_rms"])
    assert float(art["scale_multiplier"]) > 0.5
    assert float(art["student_t_df"]) >= 8.0


def test_v8_artifact_rejects_tamper(tmp_path: Path) -> None:
    art = load_verified_artifact(V8_ARTIFACT_PATH)
    tampered = dict(art)
    weights = list(tampered["ridge_weights"])
    weights[0] = float(weights[0]) + 1.0
    tampered["ridge_weights"] = weights
    p = tmp_path / "tampered.json"
    p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact_hash"):
        load_verified_artifact(p)


def test_neutral_site_exact_antisymmetry(tmp_path: Path) -> None:
    arc = _tiny_archive()
    art = load_verified_artifact(V8_ARTIFACT_PATH)
    # Minimal feed setup (empty roots) + deterministic archive
    model = NCAABSpreadModelV8.from_artifact(
        art,
        stats_root=tmp_path / "raw",
        boxscores_roots=[tmp_path / "box"],
        player_boxes_roots=[tmp_path / "pb"],
        arenas_path=tmp_path / "arenas.parquet",
        archive_path=None,
        v7_serving=NCAABV7Serving(arc, live_stats_root=tmp_path / "raw"),
    )
    model._archive = arc

    history = [
        GameRecord(
            event_id="g_cur_1",
            event_start_utc="2026-11-15T23:00:00Z",
            league="NCAAB",
            away_team="Duke Blue Devils",
            home_team="North Carolina Tar Heels",
            away_score=75,
            home_score=80,
            season_year=2027,
        )
    ]
    u_ab = UpcomingGame(
        event_id="u_ab",
        event_start_utc="2026-11-20T23:00:00Z",
        away_team="Duke Blue Devils",
        home_team="North Carolina Tar Heels",
        league="NCAAB",
        neutral_site=True,
        spread_away_line=0.5,
    )
    u_ba = UpcomingGame(
        event_id="u_ba",
        event_start_utc="2026-11-20T23:00:00Z",
        away_team="North Carolina Tar Heels",
        home_team="Duke Blue Devils",
        league="NCAAB",
        neutral_site=True,
        spread_away_line=-0.5,
    )
    p_ab = next(p for p in model.predict_spreads(history, [u_ab]) if p.market_type == "moneyline")
    p_ba = next(p for p in model.predict_spreads(history, [u_ba]) if p.market_type == "moneyline")

    assert p_ab.feature_basis["margin_engine"] == "v8"
    assert float(p_ab.inference_inputs["mean"]) == pytest.approx(
        -float(p_ba.inference_inputs["mean"]), abs=1e-2
    )
    assert p_ab.probabilities["home"] + p_ba.probabilities["home"] == pytest.approx(1.0, abs=1e-5)


def test_integer_and_half_line_spread_and_non_d1_fallback(tmp_path: Path) -> None:
    arc = _tiny_archive()
    art = load_verified_artifact(V8_ARTIFACT_PATH)
    model = NCAABSpreadModelV8.from_artifact(
        art,
        stats_root=tmp_path / "raw",
        boxscores_roots=[tmp_path / "box"],
        player_boxes_roots=[tmp_path / "pb"],
        arenas_path=tmp_path / "arenas.parquet",
        v7_serving=NCAABV7Serving(arc, live_stats_root=tmp_path / "raw"),
    )
    model._archive = arc

    history = [
        GameRecord(
            event_id="g_cur_1",
            event_start_utc="2026-11-15T23:00:00Z",
            league="NCAAB",
            away_team="Duke Blue Devils",
            home_team="North Carolina Tar Heels",
            away_score=75,
            home_score=80,
            season_year=2027,
        )
    ]
    u_int = UpcomingGame(
        event_id="u_int",
        event_start_utc="2026-11-20T23:00:00Z",
        away_team="Duke Blue Devils",
        home_team="North Carolina Tar Heels",
        league="NCAAB",
        neutral_site=False,
        spread_away_line=4.0,
    )
    u_half = UpcomingGame(
        event_id="u_half",
        event_start_utc="2026-11-20T23:00:00Z",
        away_team="Duke Blue Devils",
        home_team="North Carolina Tar Heels",
        league="NCAAB",
        neutral_site=False,
        spread_away_line=4.5,
    )
    u_nond1 = UpcomingGame(
        event_id="u_ex",
        event_start_utc="2026-11-20T23:00:00Z",
        away_team="Division II College",
        home_team="Duke Blue Devils",
        league="NCAAB",
        neutral_site=False,
        spread_away_line=22.5,
    )

    preds = {(p.event_id, p.market_type): p for p in model.predict_spreads(history, [u_int, u_half, u_nond1])}
    sp_int = preds[("u_int", "spread")]
    sp_half = preds[("u_half", "spread")]
    assert sp_int.probabilities["push"] > 0.0
    assert (
        sp_int.probabilities["home"] + sp_int.probabilities["away"] + sp_int.probabilities["push"]
    ) == pytest.approx(1.0, abs=1e-5)
    assert sp_half.probabilities["push"] == pytest.approx(0.0, abs=1e-6)
    assert (sp_half.probabilities["home"] + sp_half.probabilities["away"]) == pytest.approx(1.0, abs=1e-5)

    ex_ml = preds[("u_ex", "moneyline")]
    assert ex_ml.feature_basis["margin_engine"] != "v8"
    assert model.last_margin_engine_summary["v8_served"] == 2
    assert model.last_margin_engine_summary["v6_fallback_served"] == 1


def test_pit_future_history_ignored(tmp_path: Path) -> None:
    arc = _tiny_archive()
    art = load_verified_artifact(V8_ARTIFACT_PATH)
    model = NCAABSpreadModelV8.from_artifact(
        art,
        stats_root=tmp_path / "raw",
        boxscores_roots=[tmp_path / "box"],
        player_boxes_roots=[tmp_path / "pb"],
        arenas_path=tmp_path / "arenas.parquet",
        v7_serving=NCAABV7Serving(arc, live_stats_root=tmp_path / "raw"),
    )
    model._archive = arc

    hist_clean = [
        GameRecord(
            event_id="g_cur_1",
            event_start_utc="2026-11-15T23:00:00Z",
            league="NCAAB",
            away_team="Duke Blue Devils",
            home_team="North Carolina Tar Heels",
            away_score=75,
            home_score=80,
            season_year=2027,
        )
    ]
    # Include same-day later game and next-day game; PIT calendar-day boundary must exclude both
    hist_with_future = hist_clean + [
        GameRecord(
            event_id="g_same_day",
            event_start_utc="2026-11-20T18:00:00Z",
            league="NCAAB",
            away_team="Duke Blue Devils",
            home_team="North Carolina Tar Heels",
            away_score=40,
            home_score=110,
            season_year=2027,
        ),
        GameRecord(
            event_id="g_future",
            event_start_utc="2026-11-25T23:00:00Z",
            league="NCAAB",
            away_team="Duke Blue Devils",
            home_team="North Carolina Tar Heels",
            away_score=100,
            home_score=50,
            season_year=2027,
        ),
    ]
    target = [
        UpcomingGame(
            event_id="u_target",
            event_start_utc="2026-11-20T23:00:00Z",
            away_team="Duke Blue Devils",
            home_team="North Carolina Tar Heels",
            league="NCAAB",
            neutral_site=False,
        )
    ]
    p1 = next(p for p in model.predict_spreads(hist_clean, target) if p.market_type == "moneyline")
    p2 = next(p for p in model.predict_spreads(hist_with_future, target) if p.market_type == "moneyline")
    assert float(p1.inference_inputs["mean"]) == pytest.approx(float(p2.inference_inputs["mean"]), abs=1e-9)
    assert p1.probabilities["home"] == pytest.approx(p2.probabilities["home"], abs=1e-9)
