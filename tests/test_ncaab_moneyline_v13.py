"""NCAAB dedicated moneyline v13 unit tests: artifact hash, swap antisymmetry, ML-only emission, fallback, routing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from model_prediction.cli.forecast_ncaab_spread_challengers import ncaab_spread_challenger_predictions
from model_prediction.features.base import GameRecord
from model_prediction.features.ncaab_v13_features import V13_ML_MU_EXTRA_NAMES, V13_SPREAD_EXTRA_NAMES
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_moneyline_v13 import V13_MONEYLINE_ARTIFACT_PATH, NCAABMoneylineModelV13
from model_prediction.models.ncaab_spread_v6 import load_verified_artifact
from model_prediction.models.ncaab_spread_v8 import V8_FEATURE_NAMES
from model_prediction.models.ncaab_v7_serving import V7Margin

DUKE, UNC = "Duke Blue Devils", "North Carolina Tar Heels"
KANSAS, UK = "Kansas Jayhawks", "Kentucky Wildcats"


@pytest.fixture(scope="module")
def artifact() -> dict[str, Any]:
    return load_verified_artifact(V13_MONEYLINE_ARTIFACT_PATH)


@pytest.fixture(scope="module")
def model(artifact: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> NCAABMoneylineModelV13:
    empty = tmp_path_factory.mktemp("empty_raw_v13_ml")
    return NCAABMoneylineModelV13(
        artifact, stats_root=empty, boxscores_roots=[empty], player_boxes_roots=[empty]
    )


def _game(eid: str, start: str, away: str, home: str, away_score: int, home_score: int) -> GameRecord:
    return GameRecord(
        event_id=eid,
        event_start_utc=start,
        league="NCAAB",
        away_team=away,
        home_team=home,
        away_score=away_score,
        home_score=home_score,
        season_year=2027,
    )


def _history() -> list[GameRecord]:
    return [
        _game("s1", "2026-11-05T20:00:00Z", DUKE, UNC, 82, 76),
        _game("s2", "2026-11-05T22:00:00Z", KANSAS, UK, 88, 84),
        _game("s3", "2026-11-08T20:00:00Z", UNC, KANSAS, 79, 85),
        _game("s4", "2026-11-08T22:00:00Z", UK, DUKE, 71, 80),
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


def test_artifact_hash_verified_and_tamper_rejected(artifact: dict[str, Any], tmp_path: Path) -> None:
    assert artifact["model_version"] == "ncaab-moneyline-v13"
    assert artifact["training_seasons"] == [2022, 2023, 2024, 2025, 2026]
    assert tuple(artifact["feature_names"]) == V8_FEATURE_NAMES
    assert tuple(artifact["v13_extra_names"]) == V13_SPREAD_EXTRA_NAMES
    assert tuple(artifact["mu_extra_names"]) == V13_ML_MU_EXTRA_NAMES
    bad = tmp_path / "tampered_ml_v13.json"
    bad.write_text(
        json.dumps({**artifact, "ml_head": {**artifact["ml_head"], "student_t_df": 8.0}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="hash"):
        load_verified_artifact(bad)


def test_exact_neutral_antisymmetry_and_ml_only_output(model: NCAABMoneylineModelV13) -> None:
    rng = np.random.default_rng(7)
    x_v8 = rng.normal(scale=0.5, size=len(V8_FEATURE_NAMES))
    x_v13 = rng.normal(scale=0.4, size=len(V13_SPREAD_EXTRA_NAMES))
    v7_p = V7Margin(5.5, 11.0, 0.0, 0.0, 4)
    v7_n = V7Margin(-5.5, 11.0, 0.0, 0.0, 4)

    ml_p, mf_p, hub_p = model.predict_ml_margin(x_v8, x_v13, v7_p, neutral=True)
    ml_n, mf_n, hub_n = model.predict_ml_margin(-x_v8, -x_v13, v7_n, neutral=True)
    assert ml_p == pytest.approx(-ml_n, abs=1e-9)
    assert mf_p == pytest.approx(-mf_n, abs=1e-9)
    assert hub_p == pytest.approx(-hub_n, abs=1e-9)

    preds = model.predict_spreads(
        _history(),
        [
            _target("ab", DUKE, KANSAS, neutral_site=True, spread_away_line=4.5),
            _target("ba", KANSAS, DUKE, neutral_site=True, spread_away_line=-4.5),
        ],
    )
    assert len(preds) == 2
    assert {p.market_type for p in preds} == {"moneyline"}
    assert preds[0].probabilities["home"] == pytest.approx(preds[1].probabilities["away"], abs=1e-5)

    fb = model.predict_spreads(_history(), [_target("nd1", "Fake A", "Fake B", spread_away_line=-3.5)])
    assert len(fb) == 1
    assert fb[0].market_type == "moneyline"
    assert fb[0].feature_basis["margin_engine"] == "v6"


def test_moneyline_v13_routed_by_challenger_runner(
    model: NCAABMoneylineModelV13, monkeypatch: pytest.MonkeyPatch
) -> None:
    from model_prediction import production_registry

    class _Skip:
        def extract_features(self, _h: Any, _u: Any) -> tuple[dict, dict]:
            return {}, {}

        def predict_spreads(self, _h: Any, _u: Any) -> list[Any]:
            return []

    monkeypatch.setattr(
        production_registry,
        "_resolve_entrypoint",
        lambda ep: (lambda: model) if "ncaab_moneyline_v13" in ep else (lambda: _Skip()),
    )
    targets = [_target("g1__ml", DUKE, KANSAS), _target("g1__sp", DUKE, KANSAS, spread_away_line=2.5)]
    priced = ncaab_spread_challenger_predictions(_history(), targets, feed_donor=model._v8)
    assert "ncaab-moneyline-v13" in priced
    assert ("g1__ml", "moneyline") in priced["ncaab-moneyline-v13"]["predictions"]
    assert ("g1__sp", "spread") not in priced["ncaab-moneyline-v13"]["predictions"]
