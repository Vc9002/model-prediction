"""Unit tests for dedicated NCAAB Total Model v7 (market-free symmetric total + Student-t O/U)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from model_prediction.features.base import GameRecord
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import artifact_hash, load_verified_artifact
from model_prediction.models.ncaab_total_v7 import (
    V7_1_TOTAL_ARTIFACT_PATH,
    V7_TOTAL_ARTIFACT_PATH,
    V7_TOTAL_FEATURE_NAMES,
    NCAABTotalModelV7,
)


def _sample_history() -> list[GameRecord]:
    # Mix real archive-mapped D1 teams cleanly so SeasonTotalV7State builds box/score state
    games = [
        ("g1", "2024-11-10T18:00:00Z", "Duke Blue Devils", "North Carolina Tar Heels", 82, 76),
        ("g2", "2024-11-14T20:00:00Z", "Kansas Jayhawks", "Kentucky Wildcats", 88, 84),
        ("g3", "2024-11-18T19:00:00Z", "North Carolina Tar Heels", "Kansas Jayhawks", 79, 85),
        ("g4", "2024-11-22T21:00:00Z", "Kentucky Wildcats", "Duke Blue Devils", 71, 80),
        ("g5", "2024-11-26T18:00:00Z", "Duke Blue Devils", "Kansas Jayhawks", 74, 72),
        ("g6", "2024-11-30T19:00:00Z", "North Carolina Tar Heels", "Kentucky Wildcats", 86, 83),
    ]
    return [
        GameRecord(
            event_id=eid,
            event_start_utc=ts,
            league="NCAAB",
            away_team=aw,
            home_team=hm,
            away_score=as_,
            home_score=hs_,
            season_year=2025,
        )
        for eid, ts, aw, hm, as_, hs_ in games
    ]


def _make_model(tmp_path: Path) -> NCAABTotalModelV7:
    raw_empty = tmp_path / "empty_raw"
    raw_empty.mkdir(parents=True, exist_ok=True)
    if V7_TOTAL_ARTIFACT_PATH.exists():
        art = load_verified_artifact(V7_TOTAL_ARTIFACT_PATH)
        return NCAABTotalModelV7.from_artifact(
            art,
            stats_root=raw_empty,
            boxscores_roots=[],
            player_boxes_roots=[],
        )
    return NCAABTotalModelV7(
        stats_root=raw_empty,
        boxscores_roots=[],
        player_boxes_roots=[],
    )


def test_total_v7_artifact_hash_verified() -> None:
    if not V7_TOTAL_ARTIFACT_PATH.exists():
        pytest.skip("Frozen research total-v7 artifact not present")
    art = load_verified_artifact(V7_TOTAL_ARTIFACT_PATH)
    assert art["model_version"] == "ncaab-total-v7"
    assert tuple(art["feature_names"]) == V7_TOTAL_FEATURE_NAMES
    assert len(art["feature_means"]) == len(V7_TOTAL_FEATURE_NAMES)
    assert len(art["feature_scales"]) == len(V7_TOTAL_FEATURE_NAMES)
    assert len(art["ridge_weights"]) == len(V7_TOTAL_FEATURE_NAMES)
    assert all(s > 0.0 for s in art["feature_scales"])


def test_total_v7_tamper_rejected(tmp_path: Path) -> None:
    if not V7_TOTAL_ARTIFACT_PATH.exists():
        pytest.skip("Frozen research total-v7 artifact not present")
    art = dict(load_verified_artifact(V7_TOTAL_ARTIFACT_PATH))
    tampered = tmp_path / "tampered_total_v7.json"
    bad = dict(art)
    bad["intercept"] = float(art["intercept"]) + 1.0
    assert bad["artifact_hash"] == artifact_hash(art)
    tampered.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        load_verified_artifact(tampered)


def test_total_v7_neutral_site_exact_symmetry(tmp_path: Path) -> None:
    model = _make_model(tmp_path)
    hist = _sample_history()
    u_ab = UpcomingGame(
        event_id="sym_ab",
        event_start_utc="2024-12-05T20:00:00Z",
        away_team="Duke Blue Devils",
        home_team="Kansas Jayhawks",
        league="NCAAB",
        neutral_site=True,
        total_line=152.5,
    )
    u_ba = UpcomingGame(
        event_id="sym_ba",
        event_start_utc="2024-12-05T20:00:00Z",
        away_team="Kansas Jayhawks",
        home_team="Duke Blue Devils",
        league="NCAAB",
        neutral_site=True,
        total_line=152.5,
    )
    preds = model.predict_totals(hist, [u_ab, u_ba])
    assert len(preds) == 2
    p_ab, p_ba = preds[0], preds[1]
    assert math.isclose(p_ab.inference_inputs["mean"], p_ba.inference_inputs["mean"], abs_tol=1e-6)
    assert math.isclose(p_ab.inference_inputs["scale"], p_ba.inference_inputs["scale"], abs_tol=1e-6)
    assert math.isclose(p_ab.probabilities["over"], p_ba.probabilities["over"], abs_tol=1e-6)
    assert math.isclose(p_ab.probabilities["under"], p_ba.probabilities["under"], abs_tol=1e-6)
    # Market-free mean invariant to total_line changes
    u_diff_line = UpcomingGame(
        event_id="sym_line",
        event_start_utc="2024-12-05T20:00:00Z",
        away_team="Duke Blue Devils",
        home_team="Kansas Jayhawks",
        league="NCAAB",
        neutral_site=True,
        total_line=130.5,
    )
    p_dl = model.predict_totals(hist, [u_diff_line])[0]
    assert math.isclose(p_dl.inference_inputs["mean"], p_ab.inference_inputs["mean"], abs_tol=1e-6)


def test_total_v7_integer_vs_half_line_push_and_nond1_fallback(tmp_path: Path) -> None:
    model = _make_model(tmp_path)
    hist = _sample_history()
    u_half = UpcomingGame(
        event_id="line_half",
        event_start_utc="2024-12-05T20:00:00Z",
        away_team="Duke Blue Devils",
        home_team="North Carolina Tar Heels",
        league="NCAAB",
        neutral_site=False,
        total_line=145.5,
    )
    u_int = UpcomingGame(
        event_id="line_int",
        event_start_utc="2024-12-05T20:00:00Z",
        away_team="Duke Blue Devils",
        home_team="North Carolina Tar Heels",
        league="NCAAB",
        neutral_site=False,
        total_line=145.0,
    )
    u_nond1 = UpcomingGame(
        event_id="non_d1",
        event_start_utc="2024-12-05T20:00:00Z",
        away_team="Nonexistent Division III College",
        home_team="Duke Blue Devils",
        league="NCAAB",
        neutral_site=False,
        total_line=145.5,
    )
    preds = {p.event_id: p for p in model.predict_totals(hist, [u_half, u_int, u_nond1])}
    assert len(preds) == 3

    ph = preds["line_half"]
    assert ph.probabilities["push"] == 0.0
    assert math.isclose(ph.probabilities["over"] + ph.probabilities["under"], 1.0, abs_tol=1e-4)

    pi = preds["line_int"]
    assert pi.probabilities["push"] > 0.0
    assert math.isclose(
        pi.probabilities["over"] + pi.probabilities["under"] + pi.probabilities["push"],
        1.0,
        abs_tol=1e-4,
    )

    pn = preds["non_d1"]
    assert pn.market_type == "total"
    assert pn.inference_inputs["mean"] > 0.0


def test_total_v7_pit_future_history_excluded(tmp_path: Path) -> None:
    model = _make_model(tmp_path)
    hist = _sample_history()
    target = UpcomingGame(
        event_id="pit_probe",
        event_start_utc="2024-12-05T20:00:00Z",
        away_team="Duke Blue Devils",
        home_team="Kansas Jayhawks",
        league="NCAAB",
        neutral_site=False,
        total_line=148.5,
    )
    base_pred = model.predict_totals(hist, [target])[0]

    # Inject a future 200-200 game strictly after target date; must be completely ignored!
    future_hist = hist + [
        GameRecord(
            event_id="future_leak",
            event_start_utc="2024-12-08T20:00:00Z",
            league="NCAAB",
            away_team="Kansas Jayhawks",
            home_team="Duke Blue Devils",
            away_score=140,
            home_score=140,
            season_year=2025,
        )
    ]
    future_pred = model.predict_totals(future_hist, [target])[0]
    assert math.isclose(
        base_pred.inference_inputs["mean"], future_pred.inference_inputs["mean"], abs_tol=1e-8
    )
    assert math.isclose(base_pred.probabilities["over"], future_pred.probabilities["over"], abs_tol=1e-8)


def test_total_v7_1_artifact_trees_and_symmetry(tmp_path: Path) -> None:
    if not V7_1_TOTAL_ARTIFACT_PATH.exists():
        pytest.skip("Frozen research total-v7.1 artifact not present")
    art = load_verified_artifact(V7_1_TOTAL_ARTIFACT_PATH)
    assert art["model_version"] == "ncaab-total-v7.1"
    assert art["hgb_trees"] is not None
    raw_empty = tmp_path / "empty_raw_71"
    raw_empty.mkdir(parents=True, exist_ok=True)
    m71 = NCAABTotalModelV7.from_artifact(
        art, stats_root=raw_empty, boxscores_roots=[], player_boxes_roots=[]
    )
    hist = _sample_history()
    u_ab = UpcomingGame(
        event_id="v71_ab",
        event_start_utc="2024-12-05T20:00:00Z",
        away_team="Duke Blue Devils",
        home_team="Kansas Jayhawks",
        league="NCAAB",
        neutral_site=True,
        total_line=151.5,
    )
    u_ba = UpcomingGame(
        event_id="v71_ba",
        event_start_utc="2024-12-05T20:00:00Z",
        away_team="Kansas Jayhawks",
        home_team="Duke Blue Devils",
        league="NCAAB",
        neutral_site=True,
        total_line=151.5,
    )
    pa, pb = m71.predict_totals(hist, [u_ab, u_ba])
    assert math.isclose(pa.inference_inputs["mean"], pb.inference_inputs["mean"], abs_tol=1e-6)
    assert math.isclose(pa.inference_inputs["scale"], pb.inference_inputs["scale"], abs_tol=1e-6)
    assert math.isclose(pa.probabilities["over"], pb.probabilities["over"], abs_tol=1e-6)
