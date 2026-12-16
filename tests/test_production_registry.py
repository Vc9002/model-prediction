"""Tests for the single production model registry (consolidation A-1)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from model_prediction.production_canary import _compute_artifact_hash, health_check
from model_prediction.production_registry import (
    CODE_BACKED_ENTRYPOINTS,
    IMPLEMENTATION_CODE_BACKED,
    IMPLEMENTATION_JSON_ARTIFACT,
    ProductionModelRegistry,
)

REPO = Path(__file__).resolve().parents[1]


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(data), encoding="utf-8")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _make_artifact(model_id: str, sport: str = "wnba", *, include_hash: bool = True) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model_version": model_id,
        "sport": sport,
        "schema_version": "1",
        "market_models": {"moneyline": {"confidence_threshold": 0.5}},
        "qualification": {"hit_rate": 0.6, "calls": 10, "hits": 6},
    }
    if include_hash:
        payload["artifact_hash"] = _compute_artifact_hash(payload)
    return payload


def _make_v3_config(models: list[dict[str, Any]], primary_id: str) -> dict[str, Any]:
    return {
        "schema_version": "3",
        "prediction_service": {
            "enabled": True,
            "mode": "production",
            "primary": {"sport": "WNBA", "market": "moneyline", "model_id": primary_id},
            "models": models,
            "fallback_action": "no_prediction",
        },
        "execution": {"automated_orders": False, "manual_orders_only": True},
        "health": {"max_data_age_minutes": 120},
    }


def _v3_entry(model_id: str, artifact: str | None = None, **overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "model_id": model_id,
        "sport": "WNBA",
        "market": "moneyline",
        "implementation": IMPLEMENTATION_JSON_ARTIFACT,
        "enabled": True,
    }
    if artifact:
        entry["artifact"] = artifact
    entry.update(overrides)
    return entry


def _setup_v3(
    tmp_path: Path,
    models: list[dict[str, Any]],
    primary_id: str,
    *,
    write_artifacts: bool = True,
) -> Path:
    repo = tmp_path / "repo"
    _write_yaml(repo / "config" / "production.yaml", _make_v3_config(models, primary_id))
    if write_artifacts:
        for m in models:
            if m.get("artifact"):
                _write_json(repo / m["artifact"], _make_artifact(m["model_id"]))
    return repo


# ── the checked-in config is a testable contract ────────────────────────────


def test_real_production_yaml_resolves_every_model() -> None:
    """The actual checked-in config/production.yaml must resolve every
    enabled entry — the CI contract item from the consolidation plan. A
    model whose contract cannot resolve is failed closed, so a fully
    healthy registry has zero problem entries."""
    registry = ProductionModelRegistry.load(REPO)

    assert registry.schema_version == "3"
    # 2026-11-21 (quick-261121-v62): +1 enabled entry, the cfb-structural-v6.2 NCAAF challenger.
    # 2026-11-21 (quick-261121-hmc): +1 enabled entry, the ncaab-moneyline-v7m candidate.
    # 2026-11-21 (quick-261121-v7): +1 enabled entry, cfb-structural-v7, registered but not routed.
    # 2026-11-22 (quick-261122-v71): +1 enabled entry, the cfb-structural-v7.1 refit (routed in v7's place).
    # 2026-11-22 (quick-261122-v51): +1 enabled entry, cfb-structural-v5.1, the third NCAAF challenger.
    # 2026-11-23 (quick-261123-2w2): +1 enabled entry, cfb-structural-v5.2, promoted NCAAF champion.
    # 2026-11-23 (quick-261123-2w2): +1 enabled entry, nfl-total-structural-v7.1, promoted NFL total champion.
    # 2026-11-23 (quick-261123-6q6): +1 enabled entry, nfl-spread-structural-v7.2, promoted NFL spread champion.
    # 2026-11-23 (quick-261123-h40): +1 enabled entry, nba-total-margin-v9.2, promoted NBA total champion.
    # 2026-11-28: +1 enabled entry, nba-anchor-v10 (spread,total), registered for the operator-override promotion.
    # 2026-11-29 (quick-261129-mfu): +2 enabled entries, the NBA moneyline shadow challengers
    # nba-elo-logit-v11 and nba-elo-topband-v5.1 (routed under challengers.NBA.moneyline; never champions).
    # 2026-12-03: +1 enabled entry, nfl-moneyline-line-lr-v5 (point spread only), registered as a candidate.
    # 2026-12-05: +1 enabled entry, nba-anchor-v12-spread (spread champion, L + nba-player-v10 avail 50/50 tie-breaker).
    # 2026-12-06: +1 enabled entry, ncaab-spread-v8 (promoted NCAAB spread + moneyline champion; v7 demoted to rollback).
    # 2026-12-06: +1 enabled entry, nba-total-v14 (NBA total champion, operator override; nba-anchor-v10 is its rollback).
    # 2026-12-08: +3 enabled entries, the NCAAB total paper challengers ncaab-total-v7, v8 and v9
    # (routed under challengers.NCAAB.total; never champions).
    # 2026-12-12: +1 enabled entry, nba-ml-v13 (NBA moneyline champion, operator override;
    # nba-elo-trend-lr-v5 demoted to rollback).
    # 2026-12-13: +1 enabled entry, nba-spread-v13 (NBA spread champion, operator override Option 1;
    # nba-anchor-v12-spread demoted to rollback, paper auto-buyer only).
    # 2026-12-13: +2 enabled shadow challengers, ncaab-spread-v12 & ncaab-total-v12.
    # 2026-12-13: +3 enabled shadow challengers, ncaab-spread-v13, ncaab-moneyline-v13 & ncaab-total-v13.
    # 2026-12-15: +3 enabled shadow challengers under challengers.NBA.spread (operator request):
    # nba-anchor-v11-spread, nba-spread-margin-v9-1 & nba-spread-v13-engine.
    # 2026-12-16: +1 enabled shadow challenger, nba-total-v15-deep (Flat paper, no challengers route).
    assert len(registry.entries) == 124
    # Scope 2026-11-13: the 40 entries for switched-off sports are enabled: false and
    # therefore unavailable by decision, not by a failed contract. Every in-scope entry
    # must still resolve, so a healthy registry has zero *failed* entries.
    assert len(registry.available_entries()) == 84
    problems = registry.problem_entries()
    assert len(problems) == 40
    assert all(not e.enabled and e.load_error is None for e in problems)
    assert {e.sport for e in problems} == {
        "SOCCER",
        "TENNIS",
        "LOL",
        "CS2",
        "DOTA2",
        "VALORANT",
        "RAINBOW_SIX",
        "KBO",
        "NPB",
        "HOCKEY",
        "DARTS",
        "EUROLEAGUE",
        "NBL",
    }
    assert registry.primary.model_id == "wnba-elo-trend-lr-v4"
    assert registry.primary.artifact_hash
    assert registry.champion("NCAAB", "total").model_id == "ncaab-total-v11"
    assert [e.model_id for e in registry.challengers_for("NCAAB", "moneyline")] == [
        "ncaab-moneyline-v13",
    ]
    assert [e.model_id for e in registry.challengers_for("NCAAB", "spread")] == [
        "ncaab-spread-v10",
        "ncaab-spread-v12",
        "ncaab-spread-v13",
        "ncaab-spread-v8",
    ]
    assert [e.model_id for e in registry.challengers_for("NCAAB", "total")] == [
        "ncaab-total-v7",
        "ncaab-total-v8",
        "ncaab-total-v9",
        "ncaab-total-v10",
        "ncaab-total-v12",
        "ncaab-total-v13",
        "ncaab-total-v6",
    ]
    # The first id is the primary challenger qualification tracks, so the rollback baselines
    # (spread-v8, total-v6) are listed last.
    assert registry.challenger("NCAAB", "spread").model_id == "ncaab-spread-v10"
    assert registry.challenger("NCAAB", "total").model_id == "ncaab-total-v7"
    # v6 is v11's rollback model, routed as a paper baseline; every other total challenger is shadow.
    assert {e.model_id: e.serving_status for e in registry.challengers_for("NCAAB", "total")} == {
        "ncaab-total-v6": "rollback",
        **{f"ncaab-total-v{n}": "shadow" for n in (7, 8, 9, 10, 12, 13)},
    }
    assert not [p for p in registry.challenger_problems if p.startswith("challengers[NCAAB]")]
    assert registry.champion("NBA", "moneyline").model_id == "nba-ml-v13"
    assert registry.champion("NBA", "moneyline").rollback_model == "nba-elo-trend-lr-v5"
    assert registry.entries["nba-elo-trend-lr-v5"].serving_status == "rollback"
    # 2026-11-28: nba-anchor-v10 is registered for the operator-override promotion of both NBA markets. Until
    # model_promotion routes it, v9 / v9.2 serve; after it, v10 serves and the old champion is its rollback.
    spread = registry.champion("NBA", "spread")
    assert spread.model_id in {
        "nba-spread-margin-v9",
        "nba-anchor-v10",
        "nba-anchor-v12-spread",
        "nba-spread-v13",
    }
    if spread.model_id == "nba-spread-v13":
        assert spread.rollback_model == "nba-anchor-v12-spread"
        assert registry.entries["nba-anchor-v12-spread"].serving_status == "rollback"
    if spread.model_id == "nba-spread-margin-v9":
        assert spread.rollback_model == "nba-spread-margin-v7"
    # 2026-11-23 (quick-261123-h40): v9.2 = v9.1 bias-fixed total engine with an honest shrink.
    total = registry.champion("NBA", "total")
    assert total.model_id in {"nba-total-margin-v9.2", "nba-anchor-v10", "nba-total-v14"}
    if total.model_id == "nba-total-v14":
        assert total.rollback_model == "nba-anchor-v10"
    if total.model_id == "nba-total-margin-v9.2":
        assert total.rollback_model == "nba-total-margin-v9"
    assert registry.champion("NFL", "spread").model_id == "nfl-spread-structural-v7.2"
    assert registry.champion("NFL", "spread").rollback_model == "nfl-spread-structural-v7"
    # 2026-11-23 (quick-261123-2w2): v7.1 = v7 with the over probability shrunk (slope 0.522).
    assert registry.champion("NFL", "total").model_id == "nfl-total-structural-v7.1"
    assert registry.champion("NFL", "total").rollback_model == "nfl-total-structural-v7"
    # 2026-11-23 (quick-261123-2w2): v5.2 = v5 with totals shrunk to ~50%; v5 is its rollback.
    assert registry.champion("NCAAF", "moneyline").model_id == "cfb-structural-v5.2"
    assert registry.champion("NCAAF", "spread").model_id == "cfb-structural-v5.2"
    assert registry.lifecycle_contract("NCAAF", "spread").rollback_model_id == "cfb-structural-v5"
    assert registry.champion("NCAAF", "total").model_id == "cfb-structural-v5.2"
    # The v6.2 challenger is routed for all three NCAAF markets; the champion is untouched (quick-261121-v62).
    for market in ("moneyline", "spread", "total"):
        assert registry.challenger("NCAAF", market).model_id == "cfb-structural-v6.2"
        assert registry.lifecycle_contract("NCAAF", market).challenger_model_id == "cfb-structural-v6.2"
    assert registry.entries["cfb-structural-v6.2"].serving_status == "shadow"
    # v7 stays registered (hash-verified, shadow) but unrouted; its refit v7.1 is the second challenger after
    # v6.2 (quick-261122-v71), and v5.1 (quick-261122-v51) the third; v6.2 stays the primary the lifecycle
    # contract names. All are paper challengers, never the champion.
    for model_id in ("cfb-structural-v7", "cfb-structural-v7.1", "cfb-structural-v5.1"):
        assert registry.entries[model_id].serving_status == "shadow"
        assert registry.entries[model_id].load_error is None
    for market in ("moneyline", "spread", "total"):
        assert [e.model_id for e in registry.challengers_for("NCAAF", market)] == [
            "cfb-structural-v6.2",
            "cfb-structural-v7.1",
            "cfb-structural-v5.1",
        ]
    assert registry.lifecycle_contract("NCAAF", "total").rollback_model_id == "cfb-structural-v5"
    assert registry.champion("MLB", "spread").model_id == "mlb-structural-runline-v4"
    assert registry.champion("MLB", "spread").rollback_model == "measured-edge-margin-v3"
    assert registry.champion("MLB", "nrfi").model_id == "mlb-nrfi-v4"
    assert registry.champion("MLB", "total").model_id == "mlb-structural-v10-frozen"
    assert registry.champion("MLB", "total").rollback_model == "measured-edge-totals-v3"

    mlb = registry.entries["mlb-elo-trend-lr-v8"]
    assert mlb.rollback_model == "mlb-elo-trend-lr-v7"
    assert registry.champion("MLB", "total").model_id == "mlb-structural-v10-frozen"
    assert "measured-edge-totals-v3" not in registry.blocked_workflows
    assert "wnba-spread-margin-v2" not in registry.blocked_workflows
    assert registry.champion("WNBA", "spread").model_id == "wnba-spread-margin-v2"
    # MLB/WNBA spread+total were promoted 2026-08-27 (operator directive,
    # override on evidence quality); mlb-nrfi-v1 was promoted the same day
    # after the live serving path (_forecast_mlb_nrfi_flat) was rewired off
    # the old unfitted MLBNRFIModel onto the real fitted MLBFirstInningModel
    # artifact (see docs/HANDOFF_2026-08-27-d.md) -- promoting the registry
    # pointer alone, without that rewiring, would have silently served the
    # wrong model under the validated artifact's model_id.
    assert "wnba-total-margin-v2" not in registry.blocked_workflows
    assert "mlb-nrfi-v4" not in registry.blocked_workflows
    assert registry.champion("WNBA", "total").model_id == "wnba-total-margin-v2"
    assert registry.champion("MLB", "nrfi").model_id == "mlb-nrfi-v4"
    assert registry.champion("MLB", "nrfi").rollback_model == "mlb-nrfi-v3"

    soccer = registry.entries["soccer-poisson-dc-v1"]
    assert soccer.implementation == IMPLEMENTATION_CODE_BACKED
    assert soccer.entry == "model_prediction.models.soccer:soccer_model"
    soccer_v2 = registry.entries["soccer-poisson-dc-v2"]
    assert soccer_v2.implementation == IMPLEMENTATION_CODE_BACKED
    assert soccer_v2.entry == "model_prediction.models.soccer:soccer_model_v2"
    # Soccer is out of scope (2026-11-13): entries stay, disabled, with no champion route.
    assert soccer_v2.enabled is False
    assert registry.champion("SOCCER", "moneyline") is None
    tennis = registry.entries["tennis-surface-elo-v1"]
    assert tennis.implementation == IMPLEMENTATION_CODE_BACKED
    assert tennis.entry == "model_prediction.models.tennis:tennis_model"
    tennis_v3 = registry.entries["tennis-learned-v3"]
    assert tennis_v3.implementation == IMPLEMENTATION_CODE_BACKED
    assert tennis_v3.entry == "model_prediction.models.tennis:tennis_model"
    tennis_v4 = registry.entries["tennis-surface-elo-v4"]
    assert tennis_v4.implementation == IMPLEMENTATION_CODE_BACKED
    assert tennis_v4.entry == "model_prediction.models.tennis:tennis_model"
    tennis_v5 = registry.entries["tennis-surface-elo-v5"]
    assert tennis_v5.implementation == IMPLEMENTATION_CODE_BACKED
    assert tennis_v5.entry == "model_prediction.models.tennis:tennis_model"
    tennis_v6 = registry.entries["tennis-surface-elo-v6"]
    assert tennis_v6.implementation == IMPLEMENTATION_CODE_BACKED
    assert tennis_v6.entry == "model_prediction.models.tennis:tennis_model"
    # Tennis is out of scope (2026-11-13): entries stay, disabled, with no champion route.
    assert tennis_v6.enabled is False
    assert registry.champion("TENNIS", "moneyline") is None
    assert registry.champion("TENNIS", "spread") is None
    assert registry.champion("TENNIS", "total") is None

    # The other switched-off sports: entries kept and still contract-valid, but
    # disabled with no champion or challenger route.
    hockey = registry.entries["hockey-poisson-dc-v2"]
    assert hockey.implementation == IMPLEMENTATION_CODE_BACKED
    assert hockey.entry == "model_prediction.models.hockey:hockey_v2_model"
    darts = registry.entries["darts-markov-v2"]
    assert darts.implementation == IMPLEMENTATION_CODE_BACKED
    assert darts.entry == "model_prediction.models.darts:darts_v2_model"
    for sport in ("HOCKEY", "NPB", "KBO", "RAINBOW_SIX", "DARTS", "EUROLEAGUE", "NBL"):
        assert registry.champion(sport, "moneyline") is None, sport
        assert sport not in registry.champions
        assert sport not in registry.challengers
    for model_id in ("hockey-poisson-dc-v2", "npb-baseball-v3", "kbo-baseball-v3", "darts-markov-v2"):
        assert registry.entries[model_id].enabled is False
        assert registry.entries[model_id].load_error is None
    ncaab = registry.entries["ncaab-tempo-v1"]
    assert ncaab.implementation == IMPLEMENTATION_CODE_BACKED
    assert ncaab.entry == "model_prediction.models.basketball_leagues:ncaab_model"
    # Spread & moneyline promoted to ncaab-spread-v11 (2026-12-13; rollback ncaab-spread-v8);
    # total promoted to ncaab-total-v11 (rollback ncaab-total-v6).
    assert registry.champion("NCAAB", "moneyline").model_id == "ncaab-spread-v11"
    assert registry.champion("NCAAB", "spread").model_id == "ncaab-spread-v11"
    assert registry.champion("NCAAB", "total").model_id == "ncaab-total-v11"

    config = yaml.safe_load((REPO / "config/production.yaml").read_text(encoding="utf-8"))
    service = config["prediction_service"]
    model_ids = [entry["model_id"] for entry in service["models"]]
    expected_artifacts = {
        entry["model_id"]: entry["artifact"]
        for entry in service["models"]
        if entry["implementation"] == IMPLEMENTATION_JSON_ARTIFACT
    }
    assert service["allowed_models"] == model_ids
    assert service["artifact_map"] == expected_artifacts


def test_v3_legacy_mirrors_cannot_drift_from_models(tmp_path: Path) -> None:
    models = [_v3_entry("wnba-elo-trend-lr-v4", "config/models/wnba-elo-trend-lr-v4.json")]
    repo = _setup_v3(tmp_path, models, "wnba-elo-trend-lr-v4")
    config_path = repo / "config/production.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["prediction_service"]["allowed_models"] = ["different-model"]
    _write_yaml(config_path, config)

    with pytest.raises(ValueError, match="allowed_models must exactly mirror"):
        ProductionModelRegistry.load(repo)


# ── fail-closed per model ───────────────────────────────────────────────────


def test_broken_secondary_model_is_failed_closed_not_a_load_failure(tmp_path: Path) -> None:
    """A secondary model whose artifact is missing must be disabled with a
    recorded load_error while every other model keeps resolving."""
    models = [
        _v3_entry("wnba-elo-trend-lr-v4", "config/models/wnba-elo-trend-lr-v4.json"),
        _v3_entry("cs2-tiered-elo-v6", "config/models/cs2-missing.json"),
    ]
    repo = _setup_v3(tmp_path, models, "wnba-elo-trend-lr-v4", write_artifacts=False)
    _write_json(
        repo / "config/models/wnba-elo-trend-lr-v4.json",
        _make_artifact("wnba-elo-trend-lr-v4"),
    )

    registry = ProductionModelRegistry.load(repo)

    assert registry.primary.available
    cs2 = registry.entries["cs2-tiered-elo-v6"]
    assert not cs2.available
    assert "not found" in (cs2.load_error or "")
    assert [e.model_id for e in registry.problem_entries()] == ["cs2-tiered-elo-v6"]
    assert registry.resolve("WNBA", "moneyline") is registry.primary
    assert registry.resolve("CS2", "moneyline") is None  # resolution refuses it


def test_broken_primary_is_a_hard_config_error(tmp_path: Path) -> None:
    models = [
        _v3_entry("wnba-elo-trend-lr-v4", "config/models/wnba-missing.json"),
    ]
    repo = _setup_v3(tmp_path, models, "wnba-elo-trend-lr-v4", write_artifacts=False)

    with pytest.raises(ValueError, match="failed validation"):
        ProductionModelRegistry.load(repo)


def test_hash_mismatch_disables_the_entry(tmp_path: Path) -> None:
    models = [
        _v3_entry("wnba-elo-trend-lr-v4", "config/models/wnba-elo-trend-lr-v4.json"),
    ]
    repo = _setup_v3(tmp_path, models, "wnba-elo-trend-lr-v4")
    # Tamper with the payload without fixing the embedded hash.
    artifact_path = repo / "config/models/wnba-elo-trend-lr-v4.json"
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    payload["qualification"]["hit_rate"] = 0.99
    _write_json(artifact_path, payload)

    with pytest.raises(ValueError, match="failed validation"):
        ProductionModelRegistry.load(repo)


def test_model_version_mismatch_disables_the_entry(tmp_path: Path) -> None:
    models = [
        _v3_entry("wnba-elo-trend-lr-v4", "config/models/wnba-elo-trend-lr-v4.json"),
    ]
    repo = _setup_v3(tmp_path, models, "wnba-elo-trend-lr-v4")
    artifact_path = repo / "config/models/wnba-elo-trend-lr-v4.json"
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    payload["model_version"] = "wnba-elo-trend-lr-v3"
    _write_json(artifact_path, payload)

    with pytest.raises(ValueError, match="failed validation"):
        ProductionModelRegistry.load(repo)


def test_unknown_implementation_type_is_failed_closed(tmp_path: Path) -> None:
    models = [
        _v3_entry(
            "wnba-elo-trend-lr-v4",
            "config/models/wnba-elo-trend-lr-v4.json",
            implementation="neural_network",
        ),
    ]
    repo = _setup_v3(tmp_path, models, "wnba-elo-trend-lr-v4")

    with pytest.raises(ValueError, match="failed validation"):
        ProductionModelRegistry.load(repo)


def test_code_backed_entrypoint_must_resolve(tmp_path: Path) -> None:
    good = _v3_entry(
        "soccer-poisson-dc-v1",
        sport="SOCCER",
        implementation=IMPLEMENTATION_CODE_BACKED,
        entry="model_prediction.models.soccer:soccer_model",
    )
    bad = _v3_entry(
        "tennis-surface-elo-v1",
        sport="TENNIS",
        implementation=IMPLEMENTATION_CODE_BACKED,
        entry="model_prediction.models.tennis:no_such_factory",
    )
    repo = _setup_v3(tmp_path, [good, bad], "soccer-poisson-dc-v1")

    registry = ProductionModelRegistry.load(repo)

    assert registry.entries["soccer-poisson-dc-v1"].available
    tennis = registry.entries["tennis-surface-elo-v1"]
    assert not tennis.available
    assert "does not resolve" in (tennis.load_error or "")


# ── legacy config compatibility ─────────────────────────────────────────────


def test_legacy_v1_config_derives_entries_from_allowlist(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write_json(
        repo / "config/models/wnba-elo-trend-lr-v4.json",
        _make_artifact("wnba-elo-trend-lr-v4", sport="wnba"),
    )
    _write_yaml(
        repo / "config/production.yaml",
        {
            "schema_version": "1",
            "prediction_service": {
                "enabled": True,
                "mode": "canary",
                "primary": {
                    "sport": "WNBA",
                    "market": "moneyline",
                    "model_id": "wnba-elo-trend-lr-v4",
                    "artifact": "config/models/wnba-elo-trend-lr-v4.json",
                },
                "allowed_models": ["wnba-elo-trend-lr-v4"],
                "fallback_action": "no_prediction",
            },
            "execution": {"automated_orders": False, "manual_orders_only": True},
        },
    )

    registry = ProductionModelRegistry.load(repo)

    assert list(registry.entries) == ["wnba-elo-trend-lr-v4"]
    assert registry.primary.available
    # Identity derived from the artifact's own sport field.
    assert registry.primary.sport == "wnba"


def test_legacy_empty_allowlist_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write_yaml(
        repo / "config/production.yaml",
        {
            "schema_version": "1",
            "prediction_service": {
                "primary": {
                    "sport": "WNBA",
                    "market": "moneyline",
                    "model_id": "wnba-elo-trend-lr-v4",
                    "artifact": "config/models/wnba-elo-trend-lr-v4.json",
                },
                "allowed_models": [],
            },
        },
    )

    with pytest.raises(ValueError, match="non-empty"):
        ProductionModelRegistry.load(repo)


# ── health integration ──────────────────────────────────────────────────────


def test_health_check_reports_broken_secondary_as_degraded(tmp_path: Path) -> None:
    models = [
        _v3_entry("wnba-elo-trend-lr-v4", "config/models/wnba-elo-trend-lr-v4.json"),
        _v3_entry("cs2-tiered-elo-v6", "config/models/cs2-missing.json"),
    ]
    repo = _setup_v3(tmp_path, models, "wnba-elo-trend-lr-v4", write_artifacts=False)
    _write_json(
        repo / "config/models/wnba-elo-trend-lr-v4.json",
        _make_artifact("wnba-elo-trend-lr-v4"),
    )
    config = yaml.safe_load((repo / "config/production.yaml").read_text(encoding="utf-8"))

    result = health_check(config, repo_root=repo, runtime_root=tmp_path / "rt")

    assert result["status"] == "DEGRADED"
    assert result["details"]["failed_models"] == ["cs2-tiered-elo-v6"]
    assert result["details"]["models"]["wnba-elo-trend-lr-v4"] == "ok"


def test_health_check_healthy_registry_reports_all_models(tmp_path: Path) -> None:
    models = [
        _v3_entry("wnba-elo-trend-lr-v4", "config/models/wnba-elo-trend-lr-v4.json"),
    ]
    repo = _setup_v3(tmp_path, models, "wnba-elo-trend-lr-v4")
    config = yaml.safe_load((repo / "config/production.yaml").read_text(encoding="utf-8"))
    # Freshness now reads the canonical production.db (item 12) — seed it.
    from model_prediction.production_store import ProductionPredictionStore
    from model_prediction.runtime_paths import RuntimePaths

    rt = tmp_path / "rt"
    store = ProductionPredictionStore(RuntimePaths(repo_root=repo, runtime_root=rt))
    run_id = store.start_run()
    stamp = datetime.now(UTC).isoformat()
    store.append_prediction(
        run_id=run_id,
        prediction_id="p1",
        event_id="e1",
        sport="WNBA",
        market="moneyline",
        market_type="moneyline",
        model_id="wnba-elo-trend-lr-v4",
        probabilities={"home": 0.6, "away": 0.4},
        decision_time_utc=stamp,
        prediction_time_utc=stamp,
    )
    store.close()

    result = health_check(config, repo_root=repo, runtime_root=rt)

    assert result["status"] == "HEALTHY"
    assert result["details"]["models"]["wnba-elo-trend-lr-v4"] == "ok"


def test_unverified_registry_entries_never_carry_a_qualified_artifact_claim() -> None:
    """Registry evidence and artifact self-description must agree. nba-moneyline-v9 sat
    at evidence_status unverified (rolled back for placeholder coefficients) while its
    artifact still claimed qualified / locked_holdout / Brier 0.1945 -- a false record
    that the auto-buyer whitelist and future promotion requests could have trusted."""
    config = yaml.safe_load((REPO / "config" / "production.yaml").read_text(encoding="utf-8"))
    offenders = []
    for entry in config.get("models", []):
        if entry.get("implementation") != "json_artifact":
            continue
        if entry.get("evidence_status") != "unverified":
            continue
        artifact = json.loads((REPO / entry["artifact"]).read_text(encoding="utf-8"))
        qualification = artifact.get("qualification") or {}
        if qualification.get("qualified") is True or qualification.get("locked_holdout") is True:
            offenders.append(entry["model_id"])
    assert offenders == []


def test_ncaab_v7_entry_is_registered_with_v6_as_rollback() -> None:
    registry = ProductionModelRegistry.load(REPO)
    entry = registry.entries["ncaab-spread-v7"]
    assert entry.implementation == IMPLEMENTATION_CODE_BACKED
    assert entry.entry == "model_prediction.models.ncaab_spread_v6:ncaab_spread_v7_model"
    assert entry.enabled and entry.load_error is None
    assert entry.serving_status == "rollback"
    assert entry.rollback_model == "ncaab-spread-v6"


def test_ncaab_moneyline_v7m_entry_is_moneyline_only() -> None:
    """Moneyline only, so it can never be promoted onto the spread route."""
    registry = ProductionModelRegistry.load(REPO)
    entry = registry.entries["ncaab-moneyline-v7m"]
    assert entry.implementation == IMPLEMENTATION_CODE_BACKED
    assert entry.entry == "model_prediction.models.ncaab_spread_v6:ncaab_moneyline_v7m_model"
    assert (entry.sport, entry.market) == ("NCAAB", "moneyline")
    assert entry.serving_status == "rollback"
    assert entry.enabled and entry.load_error is None
    assert entry.rollback_model == "ncaab-spread-v7"
    assert CODE_BACKED_ENTRYPOINTS["ncaab-moneyline-v7m"] == entry.entry
    for market in ("spread", "total"):
        assert registry.champion("NCAAB", market).model_id != "ncaab-moneyline-v7m"


def test_ncaab_v8_champions_and_v7_rollback() -> None:
    registry = ProductionModelRegistry.load(REPO)
    v11 = registry.entries["ncaab-spread-v11"]
    assert v11.implementation == IMPLEMENTATION_CODE_BACKED
    assert v11.entry == "model_prediction.models.ncaab_spread_v11:ncaab_spread_v11_model"
    assert v11.serving_status == "production"
    assert v11.enabled and v11.load_error is None
    assert v11.rollback_model == "ncaab-spread-v8"
    assert CODE_BACKED_ENTRYPOINTS["ncaab-spread-v11"] == v11.entry
    assert registry.champion("NCAAB", "moneyline").model_id == "ncaab-spread-v11"
    assert registry.rollback("NCAAB", "moneyline").model_id == "ncaab-spread-v8"
    assert registry.champion("NCAAB", "spread").model_id == "ncaab-spread-v11"
    assert registry.rollback("NCAAB", "spread").model_id == "ncaab-spread-v8"
    assert registry.champion("NCAAB", "total").model_id == "ncaab-total-v11"
    assert registry.rollback("NCAAB", "total").model_id == "ncaab-total-v6"


def test_nfl_serving_follows_the_real_champion_map() -> None:
    """The NFL slate prices whatever production.yaml names, through the real registry (no patching)."""
    from model_prediction.cli.forecast import _nfl_serving_model_version

    assert _nfl_serving_model_version("total") == "nfl-total-structural-v7.1"
    # The train-window spread fit clipped at 1.0, so v7.1 spread is unregistered; v7.2 (slope fitted on
    # validation by operator exception, quick-261123-6q6) serves instead.
    assert _nfl_serving_model_version("spread") == "nfl-spread-structural-v7.2"


def test_ncaaf_model_yaml_serving_version_matches_the_champion_map() -> None:
    """_forecast_cfb_sport prices models.NCAAF.active_production_version, not the champion map, and
    model_promotion never edits model.yaml: pin the two together so a promote or rollback that
    forgets model.yaml fails here instead of silently labelling rows with the wrong model."""
    import yaml

    registry = ProductionModelRegistry.load(REPO)
    champions = {registry.champion("NCAAF", m).model_id for m in ("moneyline", "spread", "total")}
    assert len(champions) == 1
    ncaaf = yaml.safe_load((REPO / "config" / "model.yaml").read_text(encoding="utf-8"))["models"]["NCAAF"]
    (champion,) = champions
    assert ncaaf["active_production_version"] == champion
    assert ncaaf["production_artifact"] == registry.entries[champion].artifact


def test_promoted_champions_are_on_the_paper_buyer_whitelist() -> None:
    """A champion missing from the whitelist has every row rejected_not_whitelisted, silently."""
    from model_prediction.portfolio.auto_executor import DEFAULT_WHITELIST_MODELS

    registry = ProductionModelRegistry.load(REPO)
    for sport, market in (
        ("NCAAF", "moneyline"),
        ("NCAAF", "spread"),
        ("NCAAF", "total"),
        ("NFL", "spread"),
        ("NFL", "total"),
    ):
        assert registry.champion(sport, market).model_id in DEFAULT_WHITELIST_MODELS, (sport, market)


def test_nba_moneyline_shadow_challengers_are_routed_and_the_champion_is_unchanged() -> None:
    """quick-261129-mfu: two Flat-only shadow challengers behind the NBA moneyline champion."""
    registry = ProductionModelRegistry.load(REPO)
    routed = [entry.model_id for entry in registry.challengers_for("NBA", "moneyline")]
    assert routed == ["nba-elo-logit-v11", "nba-elo-topband-v5.1"]
    assert registry.champion("NBA", "moneyline").model_id == "nba-ml-v13"
    assert not [problem for problem in registry.challenger_problems if problem.startswith("challengers[NBA]")]
    for model_id in routed:
        entry = registry.entries[model_id]
        assert entry.available and entry.serving_status == "shadow" and entry.evidence_status == "unverified"
        assert entry.rollback_model is None
        assert model_id not in {
            champion for markets in registry.champions.values() for champion in markets.values()
        }
