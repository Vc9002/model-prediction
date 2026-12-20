"""NCAAB total paper challengers (v7/v8/v9): shared extraction parity, Flat logging rules, fail-soft.

Synthetic games only (prior-season finals come from the frozen archive). The registry route is faked, so
this file does not depend on what ``config/production.yaml`` currently routes.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from model_prediction import production_registry
from model_prediction.cli import forecast_ncaab_total_challengers as challengers
from model_prediction.features.base import GameRecord
from model_prediction.main_ledgers import MultiSportPickLedger
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import load_verified_artifact
from model_prediction.models.ncaab_total_v7 import (
    V7_TOTAL_ARTIFACT_PATH,
    NCAABTotalModelV7,
)
from model_prediction.models.ncaab_total_v8 import V8_TOTAL_ARTIFACT_PATH, NCAABTotalModelV8
from model_prediction.models.ncaab_total_v9 import V9_TOTAL_ARTIFACT_PATH, NCAABTotalModelV9

DUKE, UNC = "Duke Blue Devils", "North Carolina Tar Heels"
KANSAS, UK = "Kansas Jayhawks", "Kentucky Wildcats"
IDS = ("ncaab-total-v9", "ncaab-total-v7", "ncaab-total-v8")  # v9 first on purpose
SOURCES = {
    "ncaab-total-v7": (NCAABTotalModelV7, V7_TOTAL_ARTIFACT_PATH),
    "ncaab-total-v8": (NCAABTotalModelV8, V8_TOTAL_ARTIFACT_PATH),
    "ncaab-total-v9": (NCAABTotalModelV9, V9_TOTAL_ARTIFACT_PATH),
}
TIP = datetime(2027, 1, 12, 23, 0, tzinfo=UTC)
OBSERVED = TIP - timedelta(hours=3)


@pytest.fixture
def roots(tmp_path: Path) -> dict[str, object]:
    empty = tmp_path / "empty_raw"
    empty.mkdir()
    return {"stats_root": empty, "boxscores_roots": [empty], "player_boxes_roots": [empty]}


def _model(model_id: str, roots: dict[str, object]):
    cls, path = SOURCES[model_id]
    model = cls.from_artifact(load_verified_artifact(path), **roots)
    model.model_artifact_hash = str(load_verified_artifact(path)["artifact_hash"])
    return model


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch, roots: dict[str, object]) -> SimpleNamespace:
    """Route all three challengers, with every box feed pointed at an empty folder."""
    monkeypatch.setattr(production_registry, "_resolve_entrypoint", lambda name: lambda: _model(name, roots))
    monkeypatch.setattr(challengers, "_extraction_engine", lambda: NCAABTotalModelV7(**roots))
    entries = [SimpleNamespace(model_id=i, entry=i) for i in IDS]
    return SimpleNamespace(challengers_for=lambda sport, market: entries)


def _history() -> list[GameRecord]:
    rows = [
        ("s1", "2027-01-05T20:00:00Z", DUKE, UNC, 82, 76),
        ("s2", "2027-01-05T22:00:00Z", KANSAS, UK, 88, 84),
        ("s3", "2027-01-08T20:00:00Z", UNC, KANSAS, 79, 85),
        ("s4", "2027-01-08T22:00:00Z", UK, DUKE, 71, 80),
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


def _upcoming() -> list[UpcomingGame]:
    games = [("100_0", DUKE, KANSAS, 151.5), ("200_1", UNC, UK, 144.0), ("300_2", UK, KANSAS, 148.5)]
    return [
        UpcomingGame(
            event_id=key,
            event_start_utc=TIP.isoformat().replace("+00:00", "Z"),
            away_team=away,
            home_team=home,
            league="NCAAB",
            total_line=line,
        )
        for key, away, home, line in games
    ]


def _decisions(decline: dict[str, str] | None = None) -> list[dict]:
    out = []
    for game in _upcoming():
        identity = game.event_id.split("_")[0]
        out.append(
            {
                "kind": "total",
                "identity": identity,
                "game_key": game.event_id,
                "away": game.away_team,
                "home": game.home_team,
                "start": game.event_start_utc,
                "candidate_row": None,
                "decline_reason": (decline or {}).get(identity),
                "market_def": {
                    "market_slug": f"tsc-cbb-x-{identity}-2027-01-12-150pt5",
                    "line": game.total_line,
                    "sides": [
                        {
                            "selection": "over",
                            "is_long": True,
                            "price_probability": 0.52,
                            "line": game.total_line,
                        },
                        {
                            "selection": "under",
                            "is_long": False,
                            "price_probability": 0.49,
                            "line": game.total_line,
                        },
                    ],
                },
            }
        )
    out.append({**out[0], "kind": "spread"})  # ignored
    return out


def _log(ledger, registry, **overrides):
    kwargs = {
        "decisions": _decisions(),
        "upcoming": _upcoming(),
        "history": _history(),
        "history_digest": "0" * 64,
        "args_date": "2027-01-12",
        "observed": OBSERVED,
        "flat_ledger": ledger,
        "champion_errors": [],
        "min_edge": 0.035,
        "max_quote_age_seconds": 1800.0,
        "registry": registry,
    }
    return challengers.run_ncaab_total_challengers_best_effort(**{**kwargs, **overrides})


def test_serve_packs_does_not_re_extract_ids_without_a_pack_for_another_tracker() -> None:
    calls: list[list[str]] = []

    class _Engine:
        early_prior_anchor = False

        def extract_features(self, _history, upcoming):
            calls.append([str(u.event_id) for u in upcoming])
            return {"a": "pack-a"}

    class _Core:
        early_prior_anchor = True

        def extract_features(self, _history, _upcoming):  # replaced by _serve_packs
            raise AssertionError("unpatched")

    upcoming = [SimpleNamespace(event_id="a"), SimpleNamespace(event_id="b")]
    packs: dict[str, object] = {}
    attempted: set[str] = set()
    engine = _Engine()
    core = _Core()
    challengers._serve_packs(core, engine, packs, frozenset(), attempted)
    assert core.extract_features([], upcoming) == {"a": "pack-a"}
    assert packs == {"a": "pack-a"}
    assert calls == [["a", "b"]]

    # A second tracker with the same anchor setting asks for the same games: "a" is already served and
    # "b" was already tried (a non-D1 game with no pack), so the season is not re-extracted.
    core2 = _Core()
    challengers._serve_packs(core2, engine, packs, frozenset(), attempted)
    assert core2.extract_features([], upcoming) == {"a": "pack-a"}
    assert calls == [["a", "b"]]


@pytest.mark.parametrize("flag", [False, True])
def test_shared_extraction_equals_each_setting_alone(flag: bool, roots: dict[str, object]) -> None:
    shared = challengers.extract_variants(NCAABTotalModelV7(**roots), _history(), _upcoming())[flag]
    alone = NCAABTotalModelV7(early_prior_anchor=flag, **roots).extract_features(_history(), _upcoming())
    assert shared.keys() == alone.keys() == {g.event_id for g in _upcoming()}
    for key, pack in alone.items():
        assert np.array_equal(shared[key][1], pack[1], equal_nan=True)
        assert (shared[key][0], *shared[key][2:]) == (pack[0], *pack[2:])


def test_hook_predictions_equal_standalone_models_with_v9_loaded_first(
    wired: SimpleNamespace, roots: dict[str, object]
) -> None:
    priced = challengers.ncaab_total_challenger_predictions(_history(), _upcoming(), registry=wired)
    assert list(priced) == list(IDS)
    for model_id in IDS:
        alone = _model(model_id, roots).predict_totals(_history(), _upcoming())
        assert priced[model_id]["dropped"] == {}
        assert len(priced[model_id]["predictions"]) == len(alone) == 3
        for expected in alone:
            got = priced[model_id]["predictions"][expected.event_id]
            assert got.model_version == model_id
            assert got.probabilities == expected.probabilities
            assert got.inference_inputs == expected.inference_inputs
            assert got.feature_basis == expected.feature_basis


def test_v6_routed_first_matches_standalone_and_leaves_the_others_unchanged(
    wired: SimpleNamespace, roots: dict[str, object], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from model_prediction.models.ncaab_total_v6 import ncaab_total_v6_model

    monkeypatch.setattr(
        production_registry,
        "_resolve_entrypoint",
        lambda name: ncaab_total_v6_model if name == "ncaab-total-v6" else (lambda: _model(name, roots)),
    )
    ids = ("ncaab-total-v6", *IDS)
    entries = [SimpleNamespace(model_id=i, entry=i) for i in ids]
    registry = SimpleNamespace(challengers_for=lambda sport, market: entries)

    priced = challengers.ncaab_total_challenger_predictions(_history(), _upcoming(), registry=registry)
    assert list(priced) == list(ids)
    for model_id in ids:
        model = ncaab_total_v6_model() if model_id == "ncaab-total-v6" else _model(model_id, roots)
        alone = [p for p in model.predict_totals(_history(), _upcoming()) if p.market_type == "total"]
        assert priced[model_id]["reason"] is None
        assert priced[model_id]["dropped"] == {}
        assert len(priced[model_id]["predictions"]) == len(alone) == 3
        for expected in alone:
            got = priced[model_id]["predictions"][str(expected.event_id)]
            assert got.model_version == model_id
            assert got.probabilities == expected.probabilities
            assert got.inference_inputs == expected.inference_inputs

    ledger = MultiSportPickLedger(tmp_path / "data", flat=True)
    result = _log(ledger, registry)
    assert result["challengers"]["ncaab-total-v6"]["logged"] == 3
    assert [r["model_version"] for r in ledger.rows()].count("ncaab-total-v6") == 3


def test_flat_rows_per_model_are_idempotent_and_respect_champion_slots(
    wired: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = MultiSportPickLedger(tmp_path / "data", flat=True)
    # 200 was declined by a champion gate (still logged); 300's champion append failed (left alone).
    options = {
        "decisions": _decisions({"200": "same_slate_same_direction_total_cap"}),
        "champion_errors": [{"event_id": "300", "ledger": "flat_logged", "reason": "x"}],
    }
    first = _log(ledger, wired, **options)
    assert first["status"] == "ok"
    rows = ledger.rows()
    assert sorted((r["model_version"], r["event_id"]) for r in rows) == sorted(
        (model_id, event) for model_id in IDS for event in ("100", "200")
    )
    lines = {g.event_id.split("_")[0]: g.total_line for g in _upcoming()}
    for row in rows:
        assert float(row["line"]) == lines[row["event_id"]]
        assert row["market_type"] == "total"
        assert row["status"] == "open"
        assert "market_slug=tsc-cbb-x-" in row["rationale"]
        assert json.loads(row["model_input_snapshot_json"])
    second = _log(ledger, wired, **options)
    for model_id in IDS:
        assert second["challengers"][model_id]["logged"] == 0
        assert second["challengers"][model_id]["skipped"] == {"duplicate": 2}
    assert len(ledger.rows()) == len(rows)


def test_other_model_version_is_dropped_and_counted(
    wired: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, roots: dict[str, object]
) -> None:
    def factory(name: str):
        model = _model(name, roots)
        if name == "ncaab-total-v7":
            model.version = "ncaab-total-v6"  # stands in for the silent v6 fallback
        return lambda: model

    monkeypatch.setattr(production_registry, "_resolve_entrypoint", factory)
    ledger = MultiSportPickLedger(tmp_path / "data", flat=True)
    result = _log(ledger, wired)
    assert result["challengers"]["ncaab-total-v7"]["logged"] == 0
    assert result["challengers"]["ncaab-total-v7"]["skipped"] == {"other_model_version": 3}
    assert {r["model_version"] for r in ledger.rows()} == {"ncaab-total-v8", "ncaab-total-v9"}


def test_failures_never_raise_and_never_use_a_word_that_turns_the_daily_run_red(
    wired: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, roots: dict[str, object]
) -> None:
    from model_prediction.cli.daily import _contains_error_status

    def factory(name: str):
        if name == "ncaab-total-v9":
            raise RuntimeError("artifact gone")
        return lambda: _model(name, roots)

    monkeypatch.setattr(production_registry, "_resolve_entrypoint", factory)
    ledger = MultiSportPickLedger(tmp_path / "data", flat=True)
    partial = _log(ledger, wired)
    assert partial["challengers"]["ncaab-total-v9"]["reason"].startswith("load: RuntimeError")
    assert partial["challengers"]["ncaab-total-v8"]["logged"] == 3
    assert not _contains_error_status(partial)

    monkeypatch.setattr(challengers, "_extraction_engine", lambda: (_ for _ in ()).throw(OSError("disk")))
    broken = _log(ledger, wired)
    assert broken["status"] == "unavailable"
    assert not _contains_error_status(broken)


def test_unrouted_or_no_ledger_does_nothing(tmp_path: Path) -> None:
    empty = SimpleNamespace(challengers_for=lambda sport, market: [])
    ledger = MultiSportPickLedger(tmp_path / "data", flat=True)
    assert _log(ledger, empty) == {"status": "no_challengers_routed"}
    assert _log(None, empty) == {"status": "no_flat_ledger"}


def test_challenger_rows_never_file_under_the_champion_ledger():
    from model_prediction.model_ledger import model_id_for

    for version in ("ncaab-total-v6", "ncaab-total-v7", "ncaab-total-v8", "ncaab-total-v9", "ncaab-total-v10"):
        assert model_id_for("NCAAB", "total", version) == version
    assert model_id_for("NCAAB", "total", "ncaab-total-v11") == "ncaab-total-v11"
    assert model_id_for("NCAAB", "total") == "ncaab-total-v11"


def test_best_pick_audit_keeps_challengers_out_of_pooled_buckets():
    import importlib.util
    from collections import defaultdict
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "audit_best_picks.py"
    spec = importlib.util.spec_from_file_location("audit_best_picks_under_test", path)
    audit = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = audit
    spec.loader.exec_module(audit)
    owner = next(v for v in vars(audit).values() if isinstance(v, type) and "_entries" in vars(v))

    for model_id, pooled in (("ncaab-total-v6", True), ("ncaab-total-v9", False)):
        books = [defaultdict(audit.BucketStats) for _ in range(4)]
        row = {"sport": "ncaab", "market_type": "total", "selection": "over", "model_id": model_id}
        owner._entries(row, 0.06, *books)
        sport_mkt, sport_dir, model_mkt, model_dir = books
        assert bool(sport_mkt) is pooled and bool(sport_dir) is pooled
        assert model_mkt and model_dir
