"""Pins for the three NBA spread shadows wired on 2026-12-15.

``nba-anchor-v10`` joined the end of the route on 2026-12-16 (operator: log it again for paper); its registry
entry stays the two-market rollback one.

The three are Flat-only challengers beside the ``nba-spread-v13`` champion: ``nba-anchor-v11-spread``,
``nba-spread-margin-v9-1`` and the ``nba-spread-v13-engine`` control. These tests keep the route, the
artifact identities and the "never an error status" rule in place without needing a live slate.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from model_prediction.cli import forecast_nba_spread_challengers as challengers
from model_prediction.production_registry import ProductionModelRegistry

REPO = Path(__file__).resolve().parents[1]
ROUTED = (
    "nba-anchor-v11-spread",
    "nba-spread-margin-v9-1",
    "nba-spread-v13-engine",
)
V10 = "nba-anchor-v10"


@pytest.fixture(scope="module")
def registry() -> ProductionModelRegistry:
    return ProductionModelRegistry.load(REPO)


def test_spread_route_names_the_shadows_in_order_with_v10_last(registry: ProductionModelRegistry) -> None:
    routed = [entry.model_id for entry in registry.challengers_for("NBA", "spread")]
    assert routed == [*ROUTED, V10]
    # The champion is untouched and never one of its own shadows.
    assert registry.champion("NBA", "spread").model_id == "nba-spread-v13"
    for model_id in ROUTED:
        entry = registry.entries[model_id]
        assert entry.serving_status == "shadow" and entry.available, entry.load_error
        assert entry.market == "spread" and len(entry.artifact_hash or "") == 64


@pytest.mark.parametrize("model_id", ROUTED)
def test_each_shadow_artifact_matches_its_own_id_and_hash(model_id: str) -> None:
    payload, error = challengers._load_exact(model_id)
    assert error is None and payload is not None
    assert payload["model_version"] == model_id
    assert str(payload.get("sport", "nba")).lower() == "nba"
    if "market_type" in payload:  # the v13 engine names its market; the anchor names it under ``market``
        assert payload["market_type"] == "spread"
    # The registry's hash is the artifact's own hash: the row's model_artifact_hash traces to the file.
    registry = ProductionModelRegistry.load(REPO)
    assert registry.entries[model_id].artifact_hash == payload["artifact_hash"]


def test_margin_v91_artifact_keeps_its_frozen_margin_sd() -> None:
    payload, _ = challengers._load_exact("nba-spread-margin-v9-1")
    assert payload is not None
    assert float(payload["margin_sd"]) == 14.0
    assert float(payload.get("market_blend_weight", 0.0)) == 0.0


def test_anchor_v11_artifact_carries_the_flat_only_gate() -> None:
    payload, _ = challengers._load_exact("nba-anchor-v11-spread")
    assert payload is not None
    spread = payload["markets"]["spread"]
    assert spread["main_min_edge"] is None  # G1 failed: accuracy evidence, never Main
    assert float(spread["lambda"]) == pytest.approx(0.2831, abs=1e-4)
    assert float(spread["sigma"]) == pytest.approx(13.398, abs=1e-3)


def test_no_ledger_means_no_work_and_no_status_word_error() -> None:
    result = challengers.log_nba_spread_challengers(
        args_date="2026-12-15",
        config={},
        registry=None,
        bans=None,
        flat_ledger=None,
        data_root=REPO / "data",
    )
    assert result == {"status": "no_flat_ledger"}


def test_best_effort_wrapper_never_raises_and_never_says_error() -> None:
    # No flat ledger and a bogus config: the wrapper must report an ordinary unavailable status.
    result = challengers.run_nba_spread_challengers_best_effort(
        args_date="2026-12-15",
        config={},
        registry=None,
        bans=None,
        flat_ledger=None,
        data_root=REPO / "data",
    )
    assert result.get("status") not in {"error", "failed"}
    assert json.dumps(result).casefold().count("error") == 0


@pytest.mark.parametrize(
    ("champion_id", "priced"),
    [
        ("nba-spread-v13", True),
        ("nba-anchor-v12-spread", True),
        ("nba-anchor-v10", False),
        ("nba-spread-margin-v9", False),
        (None, False),
    ],
)
def test_v10_is_priced_here_only_beside_a_champion_that_does_not_log_it(
    monkeypatch, champion_id: str | None, priced: bool
) -> None:
    fake = SimpleNamespace(
        challengers_for=lambda sport, market: [SimpleNamespace(model_id=V10)],
        champion=lambda sport, market: SimpleNamespace(model_id=champion_id) if champion_id else None,
    )
    monkeypatch.setattr(challengers.ProductionModelRegistry, "load", lambda root: fake)
    monkeypatch.setattr(challengers, "_spread_slate", lambda *args: defaultdict(list))
    seen: list[str] = []

    def summary(slate, *, model_id, **kwargs):
        seen.append(model_id)
        return {"status": "ok", "logged": 0}

    monkeypatch.setattr(challengers, "_anchor_summary", summary)
    challengers.log_nba_spread_challengers(
        args_date="2026-12-16", config={}, registry=None, bans=None, flat_ledger=object(), data_root=REPO
    )
    assert seen == ([V10] if priced else [])
