"""NCAAB total v8 (research): artifact hash, batch/live parity, scale parity, symmetry, no-line path.

Synthetic games only; no real outcome is read.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from model_prediction.features.base import GameRecord
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import load_verified_artifact
from model_prediction.models.ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES
from model_prediction.models.ncaab_total_v8 import (
    V8_STAGE2_FEATURE_NAMES,
    V8_TOTAL_ARTIFACT_PATH,
    NCAABTotalModelV8,
    build_stage2_vector,
)

REPO = Path(__file__).resolve().parents[1]
DUKE, UNC = "Duke Blue Devils", "North Carolina Tar Heels"
KANSAS, UK = "Kansas Jayhawks", "Kentucky Wildcats"


def _fit_script():
    spec = importlib.util.spec_from_file_location(
        "_fit_total_v8", REPO / "scripts" / "ncaab_research" / "fit_total_v8.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(tmp_path: Path) -> NCAABTotalModelV8:
    empty = tmp_path / "empty_raw"
    empty.mkdir(parents=True, exist_ok=True)
    return NCAABTotalModelV8.from_artifact(
        load_verified_artifact(V8_TOTAL_ARTIFACT_PATH),
        stats_root=empty,
        boxscores_roots=[empty],
        player_boxes_roots=[empty],
    )


def _history() -> list[GameRecord]:
    rows = [
        ("s1", "2026-11-05T20:00:00Z", DUKE, UNC, 82, 76),
        ("s2", "2026-11-05T22:00:00Z", KANSAS, UK, 88, 84),
        ("s3", "2026-11-08T20:00:00Z", UNC, KANSAS, 79, 85),
        ("s4", "2026-11-08T22:00:00Z", UK, DUKE, 71, 80),
    ]
    return [
        GameRecord(
            event_id=eid,
            event_start_utc=start,
            league="NCAAB",
            away_team=away,
            home_team=home,
            away_score=away_score,
            home_score=home_score,
            season_year=2027,
        )
        for eid, start, away, home, away_score, home_score in rows
    ]


def _target(eid: str, away: str = DUKE, home: str = KANSAS, **kwargs: object) -> UpcomingGame:
    return UpcomingGame(
        event_id=eid,
        event_start_utc="2026-11-12T23:00:00Z",
        away_team=away,
        home_team=home,
        league="NCAAB",
        **kwargs,
    )


def test_artifact_hash_verified_and_tamper_rejected(tmp_path: Path) -> None:
    artifact = load_verified_artifact(V8_TOTAL_ARTIFACT_PATH)
    assert artifact["model_version"] == "ncaab-total-v8"
    assert artifact["not_served"] is True
    assert artifact["trained_seasons"] == [2022, 2023, 2024, 2025, 2026]
    assert tuple(artifact["s1_feature_names"]) == V7_TOTAL_FEATURE_NAMES
    assert tuple(artifact["s2_feature_names"]) == V8_STAGE2_FEATURE_NAMES
    bad = tmp_path / "tampered.json"
    bad.write_text(json.dumps({**artifact, "s2_intercept": artifact["s2_intercept"] + 1.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        load_verified_artifact(bad)
    assert _model(tmp_path).model_artifact_hash == artifact["artifact_hash"]


def test_batch_ridge_and_scale_math_match_the_model(tmp_path: Path) -> None:
    """The fit script scores with ``ridge_predict`` and ``scale_vector``; the model must agree."""
    script = _fit_script()
    ev9 = script.load_eval_v9()
    artifact = load_verified_artifact(V8_TOTAL_ARTIFACT_PATH)
    model = _model(tmp_path)
    fits = {
        p: (
            np.asarray(artifact[f"{p}_feature_means"], dtype=float),
            np.asarray(artifact[f"{p}_feature_scales"], dtype=float),
            np.asarray(artifact[f"{p}_ridge_weights"], dtype=float),
            float(artifact[f"{p}_intercept"]),
        )
        for p in ("s1", "s2")
    }
    rng = np.random.default_rng(8)
    X = fits["s1"][0] + fits["s1"][1] * rng.normal(size=(6, len(V7_TOTAL_FEATURE_NAMES)))
    X[1, ::3] = np.nan  # missing features take the training medians on both paths
    anchor = np.linspace(128.0, 158.0, 6)
    line = np.linspace(131.5, 160.0, 6)
    early_w = np.linspace(0.1, 1.0, 6)
    mu = anchor + ev9.ridge_predict(X, fits["s1"])
    delta = ev9.ridge_predict(ev9.stage2_matrix(anchor, X, mu, line), fits["s2"])
    params = np.array([artifact["scale_b0"], artifact["scale_b_ew"], artifact["scale_b_pace"]])
    scales = script.scale_vector(params, line, early_w)
    for i in range(6):
        mean, mu_mf, scale = model.predict_one_from_s1(anchor[i], X[i], early_w[i], line[i])
        assert mu_mf == pytest.approx(mu[i], abs=1e-9)
        assert mean == pytest.approx(line[i] + delta[i], abs=1e-9)
        assert scale == pytest.approx(scales[i], abs=1e-9)
        assert build_stage2_vector(anchor[i], X[i], mu[i], line[i]).shape == (len(V8_STAGE2_FEATURE_NAMES),)


def test_live_predict_totals_matches_the_batch_path(tmp_path: Path) -> None:
    model = _model(tmp_path)
    targets = [_target("p1", total_line=150.5), _target("p2", UNC, UK, total_line=141.0)]
    packs = model._s1_engine.extract_features(_history(), targets)
    for game, live in zip(targets, model.predict_totals(_history(), targets), strict=True):
        anchor, x_raw, early_w, _, _ = packs[game.event_id]
        mean, mu_mf, scale = model.predict_one_from_s1(anchor, x_raw, early_w, game.total_line)
        assert live.model_version == "ncaab-total-v8"
        assert live.inference_inputs["mean"] == pytest.approx(mean, abs=0.006)
        assert live.inference_inputs["raw_model_mean"] == pytest.approx(mu_mf, abs=0.006)
        assert live.inference_inputs["scale"] == pytest.approx(scale, abs=0.001)
        assert model.predict_totals(_history(), [game])[0].probabilities == live.probabilities


def test_neutral_swap_symmetry_and_no_line_path(tmp_path: Path) -> None:
    model = _model(tmp_path)
    a, b, bare = model.predict_totals(
        _history(),
        [
            _target("ab", DUKE, KANSAS, neutral_site=True, total_line=152.5),
            _target("ba", KANSAS, DUKE, neutral_site=True, total_line=152.5),
            _target("nl", DUKE, KANSAS, neutral_site=True),
        ],
    )
    for key in ("mean", "raw_model_mean", "scale"):
        assert math.isclose(a.inference_inputs[key], b.inference_inputs[key], abs_tol=1e-6)
    assert a.probabilities == b.probabilities
    assert bare.inference_inputs["mean"] == bare.inference_inputs["raw_model_mean"]
    assert bare.inference_inputs["raw_model_mean"] == a.inference_inputs["raw_model_mean"]
