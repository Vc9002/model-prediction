"""NCAAB spread/moneyline paper challengers: ``ncaab-spread-v8`` must produce Flat rows.

v8 is line-free and its ``inference_inputs`` has ``mean`` but no ``raw_model_mean``. The row builder read
that key unconditionally, so every v8 row was dropped as ``not_written`` (2026-12-16).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from model_prediction import production_registry
from model_prediction.cli import forecast_ncaab_spread_challengers as challengers
from model_prediction.features.base import GameRecord
from model_prediction.main_ledgers import MultiSportPickLedger
from model_prediction.model_ledger import model_id_for
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import load_verified_artifact
from model_prediction.models.ncaab_spread_v8 import V8_ARTIFACT_PATH, NCAABSpreadModelV8
from model_prediction.models.ncaab_v7_serving import Archive, NCAABV7Serving

DUKE, UNC = "Duke Blue Devils", "North Carolina Tar Heels"
TIP = datetime(2026, 11, 20, 23, 0, tzinfo=UTC)
START = TIP.isoformat().replace("+00:00", "Z")
LINE = 4.5


def _game(event_id: str, start: str, season: int) -> GameRecord:
    return GameRecord(
        event_id=event_id,
        event_start_utc=start,
        league="NCAAB",
        away_team=DUKE,
        home_team=UNC,
        away_score=72,
        home_score=78,
        season_year=season,
    )


def _model(tmp_path: Path) -> NCAABSpreadModelV8:
    archive = Archive(
        games=(_game("hist_1", "2025-11-10T23:00:00Z", 2026),),
        stats={},
        conferences={2026: {DUKE: "2", UNC: "2"}, 2027: {DUKE: "2", UNC: "2"}},
        max_season_year=2025,
    )
    model = NCAABSpreadModelV8.from_artifact(
        load_verified_artifact(V8_ARTIFACT_PATH),
        stats_root=tmp_path / "raw",
        boxscores_roots=[tmp_path / "box"],
        player_boxes_roots=[tmp_path / "pb"],
        arenas_path=tmp_path / "arenas.parquet",
        archive_path=None,
        v7_serving=NCAABV7Serving(archive, live_stats_root=tmp_path / "raw"),
    )
    model._archive = archive
    return model


def _decision(kind: str) -> dict:
    line = LINE if kind == "spread" else None
    return {
        "kind": kind,
        "identity": "100",
        "game_key": "100_0",
        "away": DUKE,
        "home": UNC,
        "start": START,
        "candidate_row": None,
        "decline_reason": None,
        "market_def": {
            "market_slug": f"x-cbb-{kind}-100",
            "line": line,
            "sides": [
                {"selection": "away", "is_long": True, "price_probability": 0.52, "line": line},
                {
                    "selection": "home",
                    "is_long": False,
                    "price_probability": 0.49,
                    "line": None if line is None else -line,
                },
            ],
        },
    }


def test_v8_challenger_writes_spread_and_moneyline_flat_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model(tmp_path)
    monkeypatch.setattr(production_registry, "_resolve_entrypoint", lambda name: lambda: model)
    entry = SimpleNamespace(model_id="ncaab-spread-v8", entry="ncaab-spread-v8")
    registry = SimpleNamespace(challengers_for=lambda sport, market: [entry] if market == "spread" else [])
    ledger = MultiSportPickLedger(tmp_path / "data", flat=True)

    result = challengers.run_ncaab_spread_challengers_best_effort(
        decisions=[_decision("moneyline"), _decision("spread")],
        upcoming=[
            UpcomingGame(
                event_id="100_0",
                event_start_utc=START,
                away_team=DUKE,
                home_team=UNC,
                league="NCAAB",
                spread_away_line=LINE,
            )
        ],
        history=[_game("g_cur_1", "2026-11-15T23:00:00Z", 2027)],
        history_digest="0" * 64,
        args_date="2026-11-20",
        observed=TIP - timedelta(hours=3),
        flat_ledger=ledger,
        champion_errors=[],
        min_edge=0.035,
        max_quote_age_seconds=1800.0,
        registry=registry,
    )

    assert result["challengers"]["ncaab-spread-v8"] == {"slots": 2, "logged": 2}
    rows = ledger.rows()
    assert {(r["model_version"], r["market_type"]) for r in rows} == {
        ("ncaab-spread-v8", "moneyline"),
        ("ncaab-spread-v8", "spread"),
    }
    for row in rows:
        basis = json.loads(row["model_input_snapshot_json"])
        assert '"raw_model_margin"' in json.dumps(basis)


@pytest.mark.parametrize(
    ("inputs", "expected_raw"), [({"mean": 3.25}, 3.25), ({"mean": 3.25, "raw_model_mean": 1.5}, 1.5)]
)
def test_raw_margin_prefers_the_models_line_free_mean(
    monkeypatch: pytest.MonkeyPatch, inputs: dict[str, float], expected_raw: float
) -> None:
    from model_prediction import feature_capture

    captured: dict = {}

    def snapshot(payload: dict, **kwargs: object) -> str:
        captured.update(payload["feature_basis"])
        return "{}"

    monkeypatch.setattr(feature_capture, "contract_snapshot_json", snapshot)
    prediction = SimpleNamespace(
        probabilities={"home": 0.6, "away": 0.4},
        feature_basis={},
        inference_inputs=inputs,
        uncertainty=0.1,
        rationale="x",
    )
    model = SimpleNamespace(version="ncaab-spread-v8", model_artifact_hash="a" * 64)
    built = challengers._row(
        _decision("moneyline"),
        prediction,
        model,
        args_date="2026-11-20",
        observed=TIP - timedelta(hours=3),
        history_games=1,
        history_digest="0" * 64,
        min_edge=0.035,
        max_quote_age_seconds=1800.0,
    )
    assert built is not None
    assert captured["raw_model_margin"] == expected_raw
    assert captured["expected_margin"] == 3.25


def test_baseline_rows_never_file_under_the_champion_ledger() -> None:
    for market in ("spread", "moneyline"):
        assert model_id_for("NCAAB", market, "ncaab-spread-v8") == "ncaab-spread-v8"
    assert model_id_for("NCAAB", "total", "ncaab-total-v6") == "ncaab-total-v6"
    assert model_id_for("NCAAB", "spread") == "ncaab-spread-v11"


def _bare_v8(variant: str) -> NCAABSpreadModelV8:
    model = object.__new__(NCAABSpreadModelV8)
    model.FEATURE_VARIANT = variant
    model._feeds = object()
    model._finals_cache = {}
    model._v7_serving = object()
    model._last_n_min_by_id = {}
    return model


def test_challengers_share_the_donor_feeds_and_one_extraction_per_feature_variant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor = _bare_v8("v8_base")
    base_one, base_two, addon = _bare_v8("v8_base"), _bare_v8("v8_base"), _bare_v8("v13_addon")
    models = {"m-base-1": base_one, "m-base-2": base_two, "m-addon": addon}
    extracted: list[str] = []
    predicted: list[tuple[str, bool]] = []

    def wire(model_id: str, model: NCAABSpreadModelV8) -> None:
        def extract_features(_history, upcoming):
            extracted.append(model_id)
            model._last_n_min_by_id = {str(u.event_id): 7.0 for u in upcoming}
            return {str(u.event_id): object() for u in upcoming}, {
                str(u.event_id): object() for u in upcoming
            }

        def predict_spreads(_history, upcoming, *, precomputed=None):
            predicted.append((model_id, precomputed is not None))
            return []

        model.extract_features = extract_features
        model.predict_spreads = predict_spreads

    for model_id, model in models.items():
        wire(model_id, model)
    entries = [SimpleNamespace(model_id=model_id, entry=model_id) for model_id in models]
    monkeypatch.setattr(
        production_registry, "_resolve_entrypoint", lambda name: (lambda: models[name])
    )
    registry = SimpleNamespace(
        challengers_for=lambda sport, market: entries if market == "spread" else []
    )
    upcoming = [SimpleNamespace(event_id="e1"), SimpleNamespace(event_id="e2")]

    priced = challengers.ncaab_spread_challenger_predictions(
        [], upcoming, feed_donor=donor, registry=registry
    )

    assert extracted == ["m-base-1", "m-addon"]  # m-base-2 reuses the base-v8 features
    assert predicted == [("m-base-1", True), ("m-base-2", True), ("m-addon", True)]
    assert priced["m-base-2"]["reason"] is None
    for model in models.values():
        assert model._feeds is donor._feeds
        assert model._finals_cache is donor._finals_cache
        assert model._v7_serving is donor._v7_serving
    assert base_two._last_n_min_by_id == {"e1": 7.0, "e2": 7.0}


def test_v8_predict_spreads_with_precomputed_features_matches_recomputing(tmp_path: Path) -> None:
    model = _model(tmp_path)
    history = [_game("g_cur_1", "2026-11-15T23:00:00Z", 2027)]
    target = UpcomingGame(
        event_id="100_0",
        event_start_utc=START,
        away_team=DUKE,
        home_team=UNC,
        league="NCAAB",
        spread_away_line=LINE,
    )
    expected = model.predict_spreads(history, [target])
    extracted = model.extract_features(history, [target])
    got = model.predict_spreads(history, [target], precomputed=extracted)
    assert got == expected
