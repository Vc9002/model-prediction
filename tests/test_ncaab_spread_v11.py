"""NCAAB spread v11 tests: artifact hash, exact H<->A antisymmetry, ML independence, fallback, challenger runner."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from model_prediction.cli.forecast_ncaab_spread_challengers import (
    log_ncaab_spread_challengers,
    ncaab_spread_challenger_predictions,
)
from model_prediction.college_basketball_forward import _ncaab_serving_spread_model
from model_prediction.features.base import GameRecord
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import load_verified_artifact
from model_prediction.models.ncaab_spread_v8 import V8_FEATURE_NAMES
from model_prediction.models.ncaab_spread_v11 import (
    V11_SPREAD_ARTIFACT_PATH,
    NCAABSpreadModelV11,
)
from model_prediction.models.ncaab_v7_serving import V7Margin
from model_prediction.production_registry import ProductionModelRegistry

DUKE, UNC = "Duke Blue Devils", "North Carolina Tar Heels"
KANSAS, UK = "Kansas Jayhawks", "Kentucky Wildcats"


@pytest.fixture(scope="module")
def artifact() -> dict[str, Any]:
    return load_verified_artifact(V11_SPREAD_ARTIFACT_PATH)


@pytest.fixture(scope="module")
def model(artifact: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> NCAABSpreadModelV11:
    empty = tmp_path_factory.mktemp("empty_raw_v11_sp")
    return NCAABSpreadModelV11(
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


def _by_market(preds: list, eid: str) -> dict[str, Any]:
    return {p.market_type: p for p in preds if p.event_id == eid}


def test_artifact_hash_verified_and_tamper_rejected(artifact: dict[str, Any], tmp_path: Path) -> None:
    assert artifact["model_version"] == "ncaab-spread-v11"
    assert artifact["training_seasons"] == [2022, 2023, 2024, 2025, 2026]
    assert tuple(artifact["feature_names"]) == V8_FEATURE_NAMES
    bad = tmp_path / "tampered_spread_v11.json"
    bad.write_text(json.dumps({**artifact, "student_t_df": 12.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        load_verified_artifact(bad)


def test_exact_stage1_and_stage2_antisymmetry(model: NCAABSpreadModelV11) -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(scale=0.5, size=len(V8_FEATURE_NAMES))
    x[4] = np.nan
    v7_p = V7Margin(6.4, 11.0, 0.0, 0.0, 3)
    v7_n = V7Margin(-6.4, 11.0, 0.0, 0.0, 3)

    raw_pos = model.predict_raw_margin(x, v7_p, 5.0)
    raw_neg = model.predict_raw_margin(-x, v7_n, 5.0)
    assert raw_pos == pytest.approx(-raw_neg, abs=1e-9)

    line_pos = model.predict_line_margin(x, v7_p, 5.0, True, 5.5, raw_pos)
    line_neg = model.predict_line_margin(-x, v7_n, 5.0, True, -5.5, raw_neg)
    assert line_pos == pytest.approx(-line_neg, abs=1e-9)

    preds = model.predict_spreads(
        _history(),
        [
            _target("ab", DUKE, KANSAS, neutral_site=True, spread_away_line=4.5),
            _target("ba", KANSAS, DUKE, neutral_site=True, spread_away_line=-4.5),
        ],
    )
    a, b = _by_market(preds, "ab"), _by_market(preds, "ba")
    for key in ("mean", "raw_model_mean"):
        assert a["spread"].inference_inputs[key] == pytest.approx(
            -b["spread"].inference_inputs[key], abs=2e-3
        )
    assert a["moneyline"].probabilities["home"] == pytest.approx(
        b["moneyline"].probabilities["away"], abs=1e-5
    )
    assert a["spread"].probabilities["home"] == pytest.approx(b["spread"].probabilities["away"], abs=1e-5)


def test_moneyline_independent_of_spread_line_and_non_d1_fallback(model: NCAABSpreadModelV11) -> None:
    free = _by_market(model.predict_spreads(_history(), [_target("n")]), "n")
    assert set(free) == {"moneyline"}
    lined = _by_market(model.predict_spreads(_history(), [_target("l", spread_away_line=30.0)]), "l")
    assert lined["moneyline"].probabilities == free["moneyline"].probabilities
    assert lined["moneyline"].inference_inputs == free["moneyline"].inference_inputs

    preds_fb = _by_market(
        model.predict_spreads(_history(), [_target("non_d1", "Fake A", "Fake B", spread_away_line=-2.5)]),
        "non_d1",
    )
    assert preds_fb["moneyline"].feature_basis["margin_engine"] == "v6"


def test_spread_challenger_runner_logs_v11(
    model: NCAABSpreadModelV11, monkeypatch: pytest.MonkeyPatch
) -> None:
    from model_prediction import production_registry

    class _SkipSpread:
        def extract_features(self, _h: Any, _u: Any) -> tuple[dict, dict]:
            return {}, {}

        def predict_spreads(self, _h: Any, _u: Any) -> list[Any]:
            return []

    monkeypatch.setattr(
        production_registry,
        "_resolve_entrypoint",
        lambda ep: (lambda: model) if "v11" in ep else (lambda: _SkipSpread()),
    )
    challenger_reg = SimpleNamespace(
        challengers_for=lambda s, m: (
            [
                SimpleNamespace(
                    model_id="ncaab-spread-v11",
                    entry="model_prediction.models.ncaab_spread_v11:NCAABSpreadModelV11",
                )
            ]
            if (s, m) == ("NCAAB", "spread")
            else []
        )
    )
    targets = [_target("g1__ml", DUKE, KANSAS), _target("g1__sp", DUKE, KANSAS, spread_away_line=2.5)]
    priced = ncaab_spread_challenger_predictions(
        _history(), targets, feed_donor=model._v8, registry=challenger_reg
    )
    assert "ncaab-spread-v11" in priced
    assert ("g1__ml", "moneyline") in priced["ncaab-spread-v11"]["predictions"]
    assert ("g1__sp", "spread") in priced["ncaab-spread-v11"]["predictions"]

    champ = _ncaab_serving_spread_model(ProductionModelRegistry.load(Path(__file__).resolve().parents[1]))
    assert isinstance(champ, NCAABSpreadModelV11)
    assert champ.version == "ncaab-spread-v11"

    class _FakeFlatLedger:
        def __init__(self) -> None:
            self.rows: list[tuple[Any, Any]] = []

        def append_evaluated(self, req: Any, elig: Any, **_kwargs: Any) -> None:
            self.rows.append((req, elig))

    ledger = _FakeFlatLedger()
    decisions = [
        {
            "kind": "moneyline",
            "identity": "ev1",
            "game_key": "g1__ml",
            "away": DUKE,
            "home": KANSAS,
            "start": "2026-11-12T23:00:00Z",
            "candidate_row": {},
            "market_def": {
                "market_slug": "ncaab-duke-kansas-ml",
                "sides": [
                    {"selection": "home", "is_long": True, "price_probability": 0.45},
                    {"selection": "away", "is_long": False, "price_probability": 0.55},
                ],
            },
        },
        {
            "kind": "spread",
            "identity": "ev1",
            "game_key": "g1__sp",
            "away": DUKE,
            "home": KANSAS,
            "start": "2026-11-12T23:00:00Z",
            "candidate_row": {},
            "market_def": {
                "market_slug": "ncaab-duke-kansas-sp",
                "line": 2.5,
                "sides": [
                    {"selection": "home", "is_long": True, "line": -2.5, "price_probability": 0.50},
                    {"selection": "away", "is_long": False, "line": 2.5, "price_probability": 0.50},
                ],
            },
        },
    ]
    summary = log_ncaab_spread_challengers(
        decisions=decisions,
        upcoming=targets,
        history=_history(),
        history_digest="abc",
        args_date="2026-11-12",
        observed=datetime(2026, 11, 12, 18, 0, tzinfo=UTC),
        flat_ledger=ledger,
        champion_errors=[],
        min_edge=0.035,
        max_quote_age_seconds=300.0,
        feed_donor=model._v8,
        registry=challenger_reg,
    )
    assert summary["status"] == "ok"
    assert summary["challengers"]["ncaab-spread-v11"]["logged"] == 2
    assert {r[0].model_version for r in ledger.rows} == {"ncaab-spread-v11"}
