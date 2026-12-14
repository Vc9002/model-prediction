"""NCAAB total v11 tests: artifact hash, neutral symmetry, causal tracker, direct line residual, challenger routing."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from model_prediction.cli.forecast_ncaab_total_challengers import ncaab_total_challenger_predictions
from model_prediction.college_basketball_forward import _ncaab_serving_total_model
from model_prediction.features.base import GameRecord
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import load_verified_artifact
from model_prediction.models.ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES
from model_prediction.models.ncaab_total_v11 import (
    V11_TOTAL_ARTIFACT_PATH,
    NCAABTotalModelV11,
)
from model_prediction.production_registry import ProductionModelRegistry

DUKE, UNC = "Duke Blue Devils", "North Carolina Tar Heels"
KANSAS, UK = "Kansas Jayhawks", "Kentucky Wildcats"


@pytest.fixture(scope="module")
def artifact() -> dict[str, Any]:
    return load_verified_artifact(V11_TOTAL_ARTIFACT_PATH)


@pytest.fixture(scope="module")
def model(artifact: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> NCAABTotalModelV11:
    empty = tmp_path_factory.mktemp("empty_raw_v11_tot")
    return NCAABTotalModelV11(artifact, stats_root=empty, boxscores_roots=[empty], player_boxes_roots=[empty])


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
    assert artifact["model_version"] == "ncaab-total-v11"
    assert artifact["training_seasons"] == [2022, 2023, 2024, 2025, 2026]
    assert tuple(artifact["feature_names"]) == V7_TOTAL_FEATURE_NAMES
    assert artifact["early_prior_anchor"] is True
    bad = tmp_path / "tampered_total_v11.json"
    bad.write_text(json.dumps({**artifact, "scale": float(artifact["scale"]) + 1.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        load_verified_artifact(bad)


def test_neutral_site_swap_symmetry(model: NCAABTotalModelV11) -> None:
    a, b = model.predict_totals(
        _history(),
        [
            _target("ab", DUKE, KANSAS, neutral_site=True, total_line=152.5),
            _target("ba", KANSAS, DUKE, neutral_site=True, total_line=152.5),
        ],
    )
    for key in ("mean", "raw_model_mean", "scale"):
        assert math.isclose(a.inference_inputs[key], b.inference_inputs[key], abs_tol=1e-6)
    assert a.probabilities == b.probabilities


def test_no_line_path_and_stage2_residual(model: NCAABTotalModelV11) -> None:
    free = model.predict_totals(_history(), [_target("n")])[0]
    assert free.inference_inputs["mean"] == free.inference_inputs["raw_model_mean"]
    assert free.probabilities["push"] == 0.0
    assert free.probabilities["over"] + free.probabilities["under"] == pytest.approx(1.0, abs=2e-6)

    lined = model.predict_totals(_history(), [_target("l", total_line=120.0)])[0]
    assert lined.inference_inputs["raw_model_mean"] == free.inference_inputs["raw_model_mean"]
    assert lined.inference_inputs["mean"] != free.inference_inputs["mean"]
    assert lined.probabilities["push"] > 0.0


def test_tracker_excludes_same_day_games(artifact: dict[str, Any], tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir(parents=True, exist_ok=True)
    m = NCAABTotalModelV11(
        {**artifact, "tracker_k": 1.0}, stats_root=empty, boxscores_roots=[empty], player_boxes_roots=[empty]
    )
    target = [_target("t")]
    base = m.season_levels(_history(), target)["t"]
    same_day = [*_history(), _game("sd", "2026-11-12T16:00:00Z", UNC, UK, 150, 150)]
    earlier = [*_history(), _game("ed", "2026-11-09T16:00:00Z", UNC, UK, 150, 150)]
    assert m.season_levels(same_day, target)["t"] == base
    assert m.season_levels(earlier, target)["t"] > base


def test_non_d1_fallback_and_challenger_discovery(
    model: NCAABTotalModelV11, monkeypatch: pytest.MonkeyPatch
) -> None:
    non_d1 = model.predict_totals(_history(), [_target("non_d1", "Fake A", "Fake B", total_line=145.5)])[0]
    assert non_d1.model_version == "ncaab-total-v6"

    from model_prediction import production_registry

    monkeypatch.setattr(
        production_registry,
        "_resolve_entrypoint",
        lambda ep: (lambda: model) if "v11" in ep else (lambda: _DummySkipTotal()),
    )
    challenger_reg = SimpleNamespace(
        challengers_for=lambda s, m: (
            [
                SimpleNamespace(
                    model_id="ncaab-total-v11",
                    entry="model_prediction.models.ncaab_total_v11:NCAABTotalModelV11",
                )
            ]
            if (s, m) == ("NCAAB", "total")
            else []
        )
    )
    priced = ncaab_total_challenger_predictions(
        _history(), [_target("g1", total_line=148.5)], registry=challenger_reg
    )
    assert "ncaab-total-v11" in priced
    assert priced["ncaab-total-v11"]["predictions"]["g1"].model_version == "ncaab-total-v11"

    champ = _ncaab_serving_total_model(ProductionModelRegistry.load(Path(__file__).resolve().parents[1]))
    assert isinstance(champ, NCAABTotalModelV11)
    assert champ.version == "ncaab-total-v11"


class _DummySkipTotal:
    early_prior_anchor = False

    def predict_totals(self, _h: Any, _u: Any) -> list[Any]:
        return []
