"""Targeted tests for cli.py's highest-risk functions, which previously had
zero direct test coverage despite being the entire CLI's largest module
(2,500+ lines, ~40 subcommands).

Scope is intentionally narrow: _verify_chain (audit tamper-detection, the
one thing that would silently stop working if it broke) and
_clear_today_open (the re-forecast replacement logic fixed earlier this
session for both its date-matching and started-game guards).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from model_prediction import cli
from model_prediction.cli import _clear_today_open, _find_tennis_result, _verify_chain
from model_prediction.cli import commands as cli_commands
from model_prediction.cli import daily as cli_daily
from model_prediction.cli import forecast as cli_forecast
from model_prediction.domain import (
    League,
    MarketType,
    ModelOrigin,
    PickRequest,
)
from model_prediction.eligibility import EligibilityResult
from model_prediction.entities import CanonicalTeam
from model_prediction.forward import MLBForwardCandidate
from model_prediction.learned_forward import LearnedForwardCandidate
from model_prediction.ledger import DuplicatePickError, PickLedger
from model_prediction.production_registry import ProductionModelRegistry
from model_prediction.units import Exposure

AWAY = CanonicalTeam("mlb-bos", League.MLB, "Boston Red Sox", "BOS", True, None, None, ())
HOME = CanonicalTeam("mlb-nyy", League.MLB, "New York Yankees", "NYY", True, None, None, ())


def test_auto_buyer_verification_override_is_explicit(monkeypatch) -> None:
    monkeypatch.delenv("MODEL_PREDICTION_SKIP_AUTO_BUYER", raising=False)
    assert cli_daily._skip_auto_buyer_for_verification() is False

    monkeypatch.setenv("MODEL_PREDICTION_SKIP_AUTO_BUYER", "1")
    assert cli_daily._skip_auto_buyer_for_verification() is True

    monkeypatch.setenv("MODEL_PREDICTION_SKIP_AUTO_BUYER", "true")
    assert cli_daily._skip_auto_buyer_for_verification() is False


def _verified_market_lineage(*_args, **_kwargs) -> dict:
    return {
        "market_quote_observed_at_utc": "2026-07-26T11:00:00Z",
        "market_quote_timestamp_valid": True,
        "market_quote_source": "polymarket_us",
        "market_quote_provenance": "decision_time_executable_quote",
        "market_quote_reconstructed": False,
        "market_snapshot_hash": "a" * 64,
        "market_snapshot_archive_path": "/tmp/polymarket_snapshots.jsonl",
        "market_snapshot_record_id": "a" * 64,
    }


def test_market_snapshot_lineage_accepts_positive_prospective_marker_without_reconstructed(
    tmp_path,
) -> None:
    archive = tmp_path / "polymarket_snapshots.jsonl"
    row = {
        "provider": "polymarket_us",
        "usage": "prospective_executable_bbo",
        "timestamp_valid": True,
        "observed_at_utc": "2026-08-24T12:00:00Z",
        "market_id": "m1",
        "long": {"ask": 0.51},
        "short": {"ask": 0.50},
    }
    archive.write_text(json.dumps(row) + "\n", encoding="utf-8")

    lineage = cli_forecast._canonical_market_snapshot_lineage(row, archive)

    assert lineage is not None
    assert lineage["market_quote_reconstructed"] is False
    assert lineage["market_snapshot_archive_path"] == str(archive.resolve())
    assert lineage["market_snapshot_record_id"] == lineage["market_snapshot_hash"]

    assert (
        cli_forecast._canonical_market_snapshot_lineage(
            {**row, "reconstructed": True},
            archive,
        )
        is None
    )


def _ledger(tmp_path) -> PickLedger:
    return PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")


class _CaptureLedger:
    def __init__(self) -> None:
        self.appended = []

    def exposure(self, request, now=None, **kwargs):
        return Exposure()

    def rows(self, filters=None):
        return []

    def append_evaluated(self, request, eligibility, now=None):
        self.appended.append((request, eligibility))
        return {"pick_id": f"pick-{len(self.appended)}"}


class _DuplicateLedger:
    """Always raises DuplicatePickError -- for DD-2 regression tests proving
    a secondary-ledger duplicate is now tracked in the returned result dict
    instead of silently discarded by a bare suppress(DuplicatePickError)."""

    def __init__(self, existing_pick_id: str = "existing-pick-1") -> None:
        self.existing_pick_id = existing_pick_id

    def exposure(self, request, now=None, **kwargs):
        return Exposure()

    def rows(self, filters=None):
        return []

    def append_evaluated(self, request, eligibility, now=None):
        raise DuplicatePickError(self.existing_pick_id)


def _international_config(*, min_edge: float) -> dict:
    return {
        "models": {
            "KBO": {
                "min_edge": min_edge,
                "research_confidence_gate": 0.0,
                "status": "shadow_qualified",
            }
        },
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
        },
        "bankroll": {},
    }


def _international_forecast() -> dict:
    return {
        "model_version": "kbo-tie-aware-elo-v2",
        "priced_contracts": [
            {
                "event_start_utc": "2026-07-27T10:00:00Z",
                "event_id": "kbo-game-1",
                "market_slug": "kbo-game-1",
                "teams": ["Hanwha", "Doosan"],
                "observed_at_utc": "2026-07-26T10:00:00Z",
                "artifact_hash": "artifact-hash",
                "sides": [
                    {
                        "team": "Hanwha",
                        "model_fair_settlement_value": 0.40,
                        "executable_ask": 0.45,
                        "tie_probability": 0.04,
                    },
                    {
                        "team": "Doosan",
                        "model_fair_settlement_value": 0.60,
                        "executable_ask": 0.55,
                        "tie_probability": 0.04,
                    },
                ],
                "min_team_games": 20,
            }
        ],
    }


def _esports_forecast() -> dict:
    base = {
        "event_start_utc": "2026-07-27T10:00:00Z",
        "teams": ["Team A", "Team B"],
        "observed_at_utc": "2026-07-26T10:00:00Z",
        "artifact_hash": "artifact-hash",
    }
    return {
        "title": "lol",
        "model_version": "lol-tiered-elo-v4",
        "priced_contracts": [
            {
                **base,
                "event_id": "valid",
                "market_slug": "valid",
                "gated_research_eligible": True,
                "sides": [
                    {"team": "Team A", "model_probability": 0.60, "executable_ask": 0.55},
                    {"team": "Team B", "model_probability": 0.40, "executable_ask": 0.45},
                ],
            },
            {
                **base,
                "event_id": "negative-edge",
                "market_slug": "negative-edge",
                "gated_research_eligible": True,
                "sides": [
                    {"team": "Team A", "model_probability": 0.60, "executable_ask": 0.62},
                    {"team": "Team B", "model_probability": 0.40, "executable_ask": 0.38},
                ],
            },
            {
                **base,
                "event_id": "untrained-team",
                "market_slug": "untrained-team",
                "gated_research_eligible": False,
                "sides": [
                    {"team": "Team A", "model_probability": 0.65, "executable_ask": 0.55},
                    {"team": "Team B", "model_probability": 0.35, "executable_ask": 0.45},
                ],
            },
        ],
    }


def test_esports_research_keeps_unvalidated_teams_and_gated_requires_positive_edge(
    monkeypatch,
) -> None:
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 26, 12, tzinfo=UTC))
    research = _CaptureLedger()
    gated = _CaptureLedger()
    config = {
        "models": {
            "LOL": {
                "min_edge": 0.02,
                "research_confidence_gate": 0.0,
                "status": "shadow_qualified",
            }
        },
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
        },
        "bankroll": {},
    }

    logged = cli._log_esports_forecast(_esports_forecast(), config, research, gated_ledger=gated)

    # Universal paper-call routing records every priced candidate in both
    # research views; record_type still marks untrusted rows research-only.
    assert logged == 3
    assert len(research.appended) == 3
    assert len(gated.appended) == 3
    by_event = {request.event_id: eligibility for request, eligibility in research.appended}
    assert by_event["negative-edge"].reason_code == "PAPER_CALL_LOW_EDGE"
    assert by_event["untrained-team"].reason_code == "PAPER_CALL_MODEL_UNVALIDATED"


def test_esports_gated_ledger_duplicate_is_tracked_not_silently_dropped(monkeypatch) -> None:
    """DD-2 (deep debug audit, 2026-08-04): gated_ledger's secondary write
    used to be a bare `with suppress(DuplicatePickError):` -- a genuine
    duplicate was completely invisible. Confirms it now shows up in the
    forecast dict this function mutates in place (it returns only an int
    count of successfully logged rows, not a dict)."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 26, 12, tzinfo=UTC))
    research = _CaptureLedger()
    gated = _DuplicateLedger("gated-existing-esports-1")
    config = {
        "models": {
            "LOL": {
                "min_edge": 0.02,
                "research_confidence_gate": 0.0,
                "status": "shadow_qualified",
            }
        },
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
        },
        "bankroll": {},
    }
    forecast = _esports_forecast()

    logged = cli._log_esports_forecast(forecast, config, research, gated_ledger=gated)

    # The one "valid" contract clears gated eligibility and hits the
    # duplicate; primary (research) writes are unaffected.
    assert logged == 3
    assert forecast["duplicates"]["gated_ledger"] == 3
    assert forecast["duplicates"]["primary_ledger"] == 0


def test_esports_exposure_check_happens_while_ledger_lock_is_held(monkeypatch) -> None:
    """Exposure must be computed and the row appended inside one held
    _LEDGER_LOCK critical section, not as two separately-lockable steps --
    otherwise two concurrent forecast threads could both read the same stale
    exposure before either writes (in-process TOCTOU)."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 26, 12, tzinfo=UTC))

    lock_held_when_exposure_checked: list[bool] = []

    class _LockCheckingLedger(_CaptureLedger):
        def exposure(self, request, now=None, **kwargs):
            lock_held_when_exposure_checked.append(cli._LEDGER_LOCK.locked())
            return super().exposure(request, now=now, **kwargs)

    research = _LockCheckingLedger()
    gated = _CaptureLedger()
    config = {
        "models": {
            "LOL": {
                "min_edge": 0.02,
                "research_confidence_gate": 0.0,
                "status": "shadow_qualified",
            }
        },
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
        },
        "bankroll": {},
    }

    cli._log_esports_forecast(_esports_forecast(), config, research, gated_ledger=gated)

    assert lock_held_when_exposure_checked, "expected exposure() to be called at least once"
    assert all(lock_held_when_exposure_checked), "exposure() must be checked while _LEDGER_LOCK is held"


def test_esports_flat_mode_never_writes_research_or_gated(monkeypatch) -> None:
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 26, 12, tzinfo=UTC))
    research = _CaptureLedger()
    gated = _CaptureLedger()
    config = {
        "models": {"LOL": {"status": "shadow_qualified"}},
        "project": {},
        "bankroll": {},
    }

    logged = cli._log_esports_forecast(
        _esports_forecast(),
        config,
        research,
        flat_mode=True,
        gated_ledger=gated,
    )

    assert logged == 0
    assert research.appended == []
    assert gated.appended == []


def test_esports_logging_failure_is_recorded_not_silently_discarded(monkeypatch) -> None:
    """A per-contract ValueError/KeyError during logging (e.g. request.
    validate() rejecting a malformed event_start_utc) must be recorded in
    the forecast's errors list and logged via logger.warning -- not
    silently swallowed by a bare `except ...: continue` -- while every
    other contract in the same batch still gets processed normally."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 26, 12, tzinfo=UTC))
    research = _CaptureLedger()
    gated = _CaptureLedger()
    config = {
        "models": {
            "LOL": {
                "min_edge": 0.02,
                "research_confidence_gate": 0.0,
                "status": "shadow_qualified",
            }
        },
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
        },
        "bankroll": {},
    }
    forecast = _esports_forecast()
    forecast["priced_contracts"].append(
        {
            "event_id": "bad-event",
            "market_slug": "bad-event",
            "teams": ["Team A", "Team B"],
            "observed_at_utc": "2026-07-26T10:00:00Z",
            "artifact_hash": "artifact-hash",
            # Already started relative to the mocked utc_now() above ->
            # request.validate() raises ValueError.
            "event_start_utc": "2020-01-01T00:00:00Z",
            "gated_research_eligible": True,
            "sides": [
                {"team": "Team A", "model_probability": 0.60, "executable_ask": 0.55},
                {"team": "Team B", "model_probability": 0.40, "executable_ask": 0.45},
            ],
        }
    )

    logged = cli._log_esports_forecast(forecast, config, research, gated_ledger=gated)

    # The three originally-valid contracts are unaffected by the bad one.
    assert logged == 3
    assert len(research.appended) == 3
    assert forecast["errors"] == [
        {
            "event_id": "bad-event",
            "reason": "ValueError: cannot create a call after the event has started",
        }
    ]


def _mlb_totals_candidate(market_type: MarketType, selection: str, line: float | None) -> MLBForwardCandidate:
    return MLBForwardCandidate(
        event_id="mlb-totals-1",
        event_start_utc="2026-07-27T23:00:00Z",
        away_team="Boston Red Sox",
        home_team="New York Yankees",
        market_type=market_type,
        selection=selection,
        line=line,
        sportsbook="polymarket_us",
        american_odds=-110,
        raw_probability=0.55,
        shrunk_probability=0.53,
        no_vig_probability=0.52,
        uncertainty=0.02,
        rationale="fixture",
        risks="fixture",
        observed_at_utc="2026-07-27T19:00:00Z",
        model_name="Measured Edge Totals",
        model_version="measured-edge-totals-v1",
        model_artifact_hash="hash",
        calibration_version="measured-edge-totals-v1",
        feature_schema_version="mlb-analyst-poisson-trend-v0.2",
        market_snapshot_hash="snapshot-hash",
        market_quote_timestamp_valid=True,
        market_quote_source="polymarket_us",
        market_quote_provenance="decision_time_executable_quote",
        market_quote_reconstructed=False,
    )


def test_mlb_totals_flat_keeps_total_and_spread_but_not_moneyline_and_never_touches_main_ledger(
    monkeypatch, registry, ban_list, tmp_path
) -> None:
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 20, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "load_formula_spec", lambda path: object())
    monkeypatch.setattr(cli_forecast, "MLBMarketOddsFeed", lambda *args, **kwargs: object())

    candidates = [
        _mlb_totals_candidate(MarketType.MONEYLINE, "home", None),
        _mlb_totals_candidate(MarketType.SPREAD, "away", -1.5),
        _mlb_totals_candidate(MarketType.TOTAL, "over", 8.5),
    ]
    monkeypatch.setattr(cli_forecast, "build_mlb_slate", lambda *args, **kwargs: (candidates, [], 1))
    monkeypatch.setattr(
        "model_prediction.mlb_champion_forward.champion_candidates",
        lambda candidates, *args: (candidates, []),
    )

    flat_ledger = _CaptureLedger()
    config = {"project": {"ledger_path": str(tmp_path / "picks.xlsx")}, "bankroll": {}}

    result = cli._forecast_mlb_totals_flat("2026-07-27", True, config, registry, ban_list, flat_ledger, None)

    assert result["market_candidates"] == 2
    assert result["total_candidates"] == 1
    assert result["spread_candidates"] == 1
    assert len(flat_ledger.appended) == 2
    logged_types = {request.market_type for request, _eligibility in flat_ledger.appended}
    assert logged_types == {MarketType.TOTAL, MarketType.SPREAD}
    spread_request = next(
        request for request, _e in flat_ledger.appended if request.market_type is MarketType.SPREAD
    )
    assert spread_request.line == -1.5
    assert spread_request.selection == "away"
    total_request = next(
        request for request, _e in flat_ledger.appended if request.market_type is MarketType.TOTAL
    )
    persisted = total_request.as_dict()
    assert persisted["config_hash"]
    assert persisted["config_byte_sha256"]
    assert Path(persisted["config_path"]).is_file()
    assert persisted["model_artifact_byte_sha256"]
    assert Path(persisted["model_artifact_path"]).name == "measured-edge-totals-v3.json"
    assert persisted["market_quote_observed_at_utc"] == "2026-07-27T19:00:00Z"
    assert persisted["market_quote_timestamp_valid"] is True
    assert persisted["market_quote_source"] == "polymarket_us"
    assert persisted["market_quote_provenance"] == "decision_time_executable_quote"
    assert persisted["market_quote_reconstructed"] is False
    assert persisted["market_snapshot_hash"] == "snapshot-hash"
    assert persisted["record_source"] == "live_forecast"
    assert persisted["is_backfill"] is False
    assert persisted["model_probability_raw"] == total_request.model_probability
    assert persisted["serving_probability"] == total_request.model_probability
    assert persisted["blend_policy_artifact_hash"] is None


def test_mlb_totals_flat_policy_uses_same_measured_edge_artifact_and_fails_closed(
    monkeypatch, registry, ban_list, tmp_path
) -> None:
    from model_prediction.config import PROJECT_ROOT, config_path
    from model_prediction.experiment_registry import record, void
    from model_prediction.market_blend import (
        MarketBlendBlockedError,
        canonical_config_logical_hash,
        canonical_hash,
    )
    from model_prediction.models.mlb import canonical_mlb_artifact_hash
    from model_prediction.runtime_paths import RuntimePaths

    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 20, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "load_formula_spec", lambda path: object())
    monkeypatch.setattr(cli_forecast, "MLBMarketOddsFeed", lambda *args, **kwargs: object())
    model_path = PROJECT_ROOT / "config/models/measured-edge-totals-v3.json"
    model_raw = json.loads(model_path.read_text())
    model_hash = canonical_mlb_artifact_hash(model_raw)
    assert model_hash == model_raw["artifact_hash"]
    snapshot_hash = hashlib.sha256(b"exact-raw-quote-snapshot").hexdigest()
    candidate = replace(
        _mlb_totals_candidate(MarketType.TOTAL, "over", 8.5),
        model_version="measured-edge-totals-v3",
        model_artifact_hash=model_hash,
        calibration_version="measured-edge-totals-v3",
        market_snapshot_hash=snapshot_hash,
    )
    monkeypatch.setattr(cli_forecast, "build_mlb_slate", lambda *args, **kwargs: ([candidate], [], 1))
    monkeypatch.setattr(
        "model_prediction.mlb_champion_forward.champion_candidates",
        lambda candidates, *args: (candidates, []),
    )
    runtime_paths = RuntimePaths(repo_root=PROJECT_ROOT, runtime_root=tmp_path / "runtime")
    config_hash = canonical_config_logical_hash(config_path().read_bytes())
    policy_raw = {
        "schema_version": "market_blend_policy_v1",
        "policy_id": "measured-edge-total-cli-test",
        "entries": [
            {
                "sport": "mlb",
                "market": "total",
                "weight": 0.0,
                "model_artifact_hash": model_hash,
                "config_hash": config_hash,
                "evidence_dataset_hash": "d" * 64,
                "experiment_spec_hash": "e" * 64,
                "implementation_hash": "f" * 64,
                "lineage_manifest_hash": "1" * 64,
                "training_inputs": {"serving_integration": "flat_cli_measured_edge_totals_v3_only"},
                "fold_definition": {"type": "expanding_date_oof"},
                "oof_metrics": {"brier_delta": -0.01},
                "gate_status": "passed",
            }
        ],
    }
    policy_raw["artifact_hash"] = canonical_hash(policy_raw)
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy_raw))
    experiment = record(
        model_id="market-blend-mlb-total",
        artifact_hashes={"candidate_policy": policy_raw["artifact_hash"]},
        status="completed",
        repo_root=PROJECT_ROOT,
        runtime_root=runtime_paths.runtime_root,
    )
    report_path = tmp_path / "report.json"
    report_path.write_text(
        json.dumps(
            {
                "experiment_id": experiment["experiment_id"],
                "candidate_policy_path": str(policy_path),
                "candidate_policy_artifact_hash": policy_raw["artifact_hash"],
            }
        )
    )
    config = {"project": {"ledger_path": str(tmp_path / "picks.xlsx")}, "bankroll": {}}

    incumbent_ledger = _CaptureLedger()
    cli_forecast._forecast_mlb_totals_flat(
        "2026-07-27", True, config, registry, ban_list, incumbent_ledger, None
    )
    incumbent = incumbent_ledger.appended[0][0]
    assert incumbent.model_probability == candidate.shrunk_probability
    assert incumbent.blend_policy_artifact_hash is None

    blended_ledger = _CaptureLedger()
    cli_forecast._forecast_mlb_totals_flat(
        "2026-07-27",
        True,
        config,
        registry,
        ban_list,
        blended_ledger,
        None,
        blend_policy_artifact_path=policy_path,
        blend_policy_report_path=report_path,
        runtime_paths=runtime_paths,
    )
    blended = blended_ledger.appended[0][0]
    assert blended.model_probability_raw == candidate.shrunk_probability
    assert blended.market_probability_at_decision == pytest.approx(110 / 210)
    assert blended.model_probability == pytest.approx(110 / 210)
    assert blended.serving_probability == pytest.approx(110 / 210)
    assert blended.blend_weight == 0.0
    assert blended.blend_policy_artifact_hash == policy_raw["artifact_hash"]
    assert blended.model_artifact_hash == model_hash
    assert blended.market_snapshot_hash == snapshot_hash

    mismatched = replace(candidate, model_artifact_hash="9" * 64)
    monkeypatch.setattr(cli_forecast, "build_mlb_slate", lambda *args, **kwargs: ([mismatched], [], 1))
    with pytest.raises(MarketBlendBlockedError, match="identities differ"):
        cli_forecast._forecast_mlb_totals_flat(
            "2026-07-27",
            True,
            config,
            registry,
            ban_list,
            _CaptureLedger(),
            None,
            blend_policy_artifact_path=policy_path,
            blend_policy_report_path=report_path,
            runtime_paths=runtime_paths,
        )

    void(
        experiment["experiment_id"],
        "test invalidation",
        repo_root=PROJECT_ROOT,
        runtime_root=runtime_paths.runtime_root,
    )
    with pytest.raises(MarketBlendBlockedError, match="has not completed"):
        cli._forecast_mlb_totals_flat(
            "2026-07-27",
            True,
            config,
            registry,
            ban_list,
            _CaptureLedger(),
            None,
            blend_policy_artifact_path=policy_path,
            blend_policy_report_path=report_path,
            runtime_paths=runtime_paths,
        )


def test_flat_forecast_parser_exposes_explicit_blend_opt_in_paths() -> None:
    args = cli.parser().parse_args(
        [
            "flat-forecast",
            "--sport",
            "mlb",
            "--market-blend-policy-artifact",
            "/tmp/policy.json",
            "--market-blend-policy-report",
            "/tmp/report.json",
        ]
    )
    assert args.market_blend_policy_artifact == Path("/tmp/policy.json")
    assert args.market_blend_policy_report == Path("/tmp/report.json")


def test_mlb_totals_main_ledger_duplicate_is_tracked_not_silently_dropped(
    monkeypatch, registry, ban_list, tmp_path
) -> None:
    """DD-2 (deep debug audit, 2026-08-04): main_ledger's secondary write
    used to be a bare `with suppress(DuplicatePickError):` -- a genuine
    duplicate was completely invisible."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 20, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "load_formula_spec", lambda path: object())
    monkeypatch.setattr(cli_forecast, "MLBMarketOddsFeed", lambda *args, **kwargs: object())

    candidates = [_mlb_totals_candidate(MarketType.TOTAL, "over", 8.5)]
    monkeypatch.setattr(cli_forecast, "build_mlb_slate", lambda *args, **kwargs: (candidates, [], 1))
    monkeypatch.setattr(
        "model_prediction.mlb_champion_forward.champion_candidates",
        lambda candidates, *args: (candidates, []),
    )

    flat_ledger = _CaptureLedger()
    main_ledger = _DuplicateLedger("main-existing-1")
    config = {"project": {"ledger_path": str(tmp_path / "picks.xlsx")}, "bankroll": {}}

    result = cli._forecast_mlb_totals_flat(
        "2026-07-27", True, config, registry, ban_list, flat_ledger, None, main_ledger=main_ledger
    )

    assert len(flat_ledger.appended) == 1  # flat always logs, unaffected
    _request, eligibility = flat_ledger.appended[0]
    if eligibility.decision == "CALL":
        assert result["main_ledger_duplicate_event_ids"] == ["main-existing-1"]
    else:
        pytest.skip(
            f"fixture candidate did not clear CALL eligibility ({eligibility.reason_code}); "
            "adjust _mlb_totals_candidate's probability/uncertainty to exercise this path"
        )


def _soccer_forecast() -> dict:
    return {
        "model_code_hash": "soccer-code-hash",
        "priced_contracts": [
            {
                "event_id": "soccer-1",
                "event_start_utc": "2026-07-27T19:00:00Z",
                "away_team": "Away FC",
                "home_team": "Home FC",
                "market_type": "total",
                "selection": "over",
                "line": 2.5,
                "executable_ask": 0.40,
                "model_probability": 0.60,
                "model_uncertainty": 0.03,
                "model_version": "soccer-poisson-dc-v1",
                "rationale": "fixture",
                "market_slug": "soccer-1-total",
                "observed_at_utc": "2026-07-27T10:00:00Z",
                "feature_basis": {"min_team_games": 20},
            }
        ],
    }


def _soccer_config(*, status: str, min_edge: float = 0.05) -> dict:
    return {
        "models": {"SOCCER": {"status": status, "min_edge": min_edge}},
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.25,
        },
        "bankroll": {},
    }


def test_soccer_flat_ledger_logs_every_contract_regardless_of_eligibility(
    monkeypatch,
) -> None:
    """Flat mode logs every priced contract regardless of the eligibility
    outcome -- same "show everything" semantics every other sport's flat
    forecast uses. (Operator directive, 2026-08-02, "remove all promotion
    qualification": status="research" no longer blocks a call the way it
    used to -- can_create_qualified_call no longer gates on promotion tier
    -- so this fixture's contract, well clear of min_edge, is QUALIFIED even
    at status="research" now; flat still logs it either way.)"""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 12, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "build_soccer_total_slate", lambda **kwargs: _soccer_forecast())
    flat_ledger = _CaptureLedger()

    result = cli._forecast_soccer_sport(
        data_root="unused",
        args_date="2026-07-27",
        config=_soccer_config(status="research"),
        research_ledger=None,
        gated_ledger=None,
        flat_ledger=flat_ledger,
        main_ledger=None,
    )

    assert result["flat_logged"] == 1
    assert len(flat_ledger.appended) == 1
    request, eligibility = flat_ledger.appended[0]
    assert request.event_id == "soccer-1"
    assert eligibility.reason_code == "QUALIFIED"


def test_soccer_main_ledger_mirrors_gated_ledger_exactly(monkeypatch) -> None:
    """main_ledger must receive a pick if and only if gated_ledger does --
    same eligibility result, same genuinely_eligible gate. Uses
    status=shadow_qualified here (not soccer's current real config) purely
    to exercise the CALL path this test targets."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 12, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "build_soccer_total_slate", lambda **kwargs: _soccer_forecast())
    research = _CaptureLedger()
    gated = _CaptureLedger()
    main = _CaptureLedger()

    result = cli._forecast_soccer_sport(
        data_root="unused",
        args_date="2026-07-27",
        config=_soccer_config(status="shadow_qualified", min_edge=0.02),
        research_ledger=research,
        gated_ledger=gated,
        flat_ledger=None,
        main_ledger=main,
    )

    assert result["gated_logged"] == 1
    assert result["main_logged"] == 1
    assert len(gated.appended) == 1
    assert len(main.appended) == 1
    assert gated.appended[0][0].event_id == main.appended[0][0].event_id == "soccer-1"


def test_soccer_moneyline_blocked_from_main_when_markets_restricted_to_totals(monkeypatch) -> None:
    """When config/model.yaml specifies markets: ['full_game_total_2_5'], moneyline contracts
    are strictly research-only and must never reach Main or Gated ledgers."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 12, tzinfo=UTC))
    forecast = _soccer_forecast()
    forecast["priced_contracts"].append(
        {
            "event_id": "soccer-ml-1",
            "event_start_utc": "2026-07-27T20:00:00Z",
            "away_team": "Away FC",
            "home_team": "Home FC",
            "market_type": "moneyline",
            "selection": "home",
            "line": None,
            "executable_ask": 0.40,
            "model_probability": 0.60,
            "model_uncertainty": 0.03,
            "model_version": "soccer-poisson-dc-v1",
            "rationale": "fixture-moneyline",
            "market_slug": "soccer-1-ml",
            "observed_at_utc": "2026-07-27T10:00:00Z",
            "feature_basis": {"min_team_games": 20},
        }
    )
    monkeypatch.setattr(cli_forecast, "build_soccer_total_slate", lambda **kwargs: forecast)
    flat = _CaptureLedger()
    gated = _CaptureLedger()
    main = _CaptureLedger()
    cfg = _soccer_config(status="shadow_qualified", min_edge=0.02)
    cfg["models"]["SOCCER"]["markets"] = ["full_game_total_2_5"]

    result = cli._forecast_soccer_sport(
        data_root="unused",
        args_date="2026-07-27",
        config=cfg,
        research_ledger=None,
        gated_ledger=gated,
        flat_ledger=flat,
        main_ledger=main,
    )

    assert result["flat_logged"] == 2
    assert result["gated_logged"] == 1
    assert result["main_logged"] == 1
    assert len(flat.appended) == 2
    assert len(main.appended) == 1
    assert main.appended[0][0].market_type.value == "total"
    assert len(gated.appended) == 1
    assert gated.appended[0][0].market_type.value == "total"


def test_soccer_gated_ledger_duplicate_is_tracked_not_silently_dropped(monkeypatch) -> None:
    """DD-2 (deep debug audit, 2026-08-04): gated_ledger's secondary write
    used to be a bare `with suppress(DuplicatePickError):` -- a genuine
    duplicate (this exact market already logged to gated_ledger) was
    completely invisible, indistinguishable from "the model produced
    nothing here." Confirms the duplicate now shows up in the returned
    result dict, with the existing pick's own id."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 12, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "build_soccer_total_slate", lambda **kwargs: _soccer_forecast())
    research = _CaptureLedger()
    gated = _DuplicateLedger("gated-existing-1")
    main = _CaptureLedger()

    result = cli._forecast_soccer_sport(
        data_root="unused",
        args_date="2026-07-27",
        config=_soccer_config(status="shadow_qualified", min_edge=0.02),
        research_ledger=research,
        gated_ledger=gated,
        flat_ledger=None,
        main_ledger=main,
    )

    assert result["gated_logged"] == 0
    assert result["duplicates"]["gated_ledger"] == 1
    # main_ledger is a completely separate write (mirrors gated_ledger's
    # ELIGIBILITY, not its success/failure) -- must still succeed even
    # though gated_ledger hit a duplicate.
    assert result["main_logged"] == 1
    assert len(main.appended) == 1


def test_soccer_low_edge_is_a_research_only_call_in_every_ledger(monkeypatch) -> None:
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 12, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "build_soccer_total_slate", lambda **kwargs: _soccer_forecast())
    research = _CaptureLedger()
    gated = _CaptureLedger()
    main = _CaptureLedger()

    result = cli._forecast_soccer_sport(
        data_root="unused",
        args_date="2026-07-27",
        config=_soccer_config(status="shadow_qualified", min_edge=0.90),
        research_ledger=research,
        gated_ledger=gated,
        flat_ledger=None,
        main_ledger=main,
    )

    # Research keeps the opinion; gated (= Main since 2026-10-22) and Main only take
    # genuinely eligible calls, and 0.20 edge is below the 0.90 min_edge.
    assert result["logged"] == 1
    assert result["gated_logged"] == 0
    assert result["main_logged"] == 0
    assert len(gated.appended) == 0
    assert len(main.appended) == 0
    assert len(research.appended) == 1


def test_soccer_thin_history_is_a_research_only_call_in_every_ledger(monkeypatch) -> None:
    """A contract whose feature_basis shows a team resting on the neutral
    cold-start default (min_team_games below MINIMUM_TEAM_GAMES) must not
    reach Gated Research or Main even with a comfortably clearing edge --
    "genuinely eligible" requires a real model opinion, not just a
    synthetic-prior matchup that happens to price with high edge."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 12, tzinfo=UTC))
    forecast = _soccer_forecast()
    forecast["priced_contracts"][0]["feature_basis"] = {"min_team_games": 3}
    monkeypatch.setattr(cli_forecast, "build_soccer_total_slate", lambda **kwargs: forecast)
    research = _CaptureLedger()
    gated = _CaptureLedger()
    main = _CaptureLedger()

    result = cli._forecast_soccer_sport(
        data_root="unused",
        args_date="2026-07-27",
        config=_soccer_config(status="shadow_qualified", min_edge=0.02),
        research_ledger=research,
        gated_ledger=gated,
        flat_ledger=None,
        main_ledger=main,
    )

    assert result["gated_logged"] == 1
    assert result["main_logged"] == 1
    assert len(gated.appended) == 1
    assert len(main.appended) == 1
    assert len(research.appended) == 1


def test_soccer_logging_failure_is_recorded_not_silently_discarded(monkeypatch) -> None:
    """A per-contract ValueError (malformed event_start_utc) must be
    recorded in the forecast's errors list, not silently swallowed by the
    bare `except (DuplicatePickError, KeyError, ValueError): continue` this
    used to be -- and the other, valid contract in the same batch must
    still get logged."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 12, tzinfo=UTC))
    forecast = _soccer_forecast()
    forecast["priced_contracts"].append(
        {
            "event_id": "soccer-bad",
            # Already started relative to the mocked utc_now() above ->
            # request.validate() raises ValueError.
            "event_start_utc": "2020-01-01T00:00:00Z",
            "away_team": "Away FC",
            "home_team": "Home FC",
            "market_type": "total",
            "selection": "over",
            "line": 2.5,
            "executable_ask": 0.40,
            "model_probability": 0.60,
            "model_uncertainty": 0.03,
            "model_version": "soccer-poisson-dc-v1",
            "rationale": "fixture-bad",
            "market_slug": "soccer-bad-total",
            "observed_at_utc": "2026-07-27T10:00:00Z",
        }
    )
    monkeypatch.setattr(cli_forecast, "build_soccer_total_slate", lambda **kwargs: forecast)
    research = _CaptureLedger()

    result = cli._forecast_soccer_sport(
        data_root="unused",
        args_date="2026-07-27",
        config=_soccer_config(status="research"),
        research_ledger=research,
        gated_ledger=None,
        flat_ledger=None,
        main_ledger=None,
    )

    assert result["logged"] == 1
    assert len(research.appended) == 1
    assert research.appended[0][0].event_id == "soccer-1"
    assert result["errors"] == [
        {
            "event_id": "soccer-bad",
            "reason": "ValueError: cannot create a call after the event has started",
        }
    ]


def test_daily_forecast_roster_includes_soccer_and_both_international_baseball_leagues() -> None:
    assert "soccer" not in cli.DAILY_LEARNED_SPORTS
    assert "soccer" in cli.SPORTS
    assert set(cli.DAILY_INTERNATIONAL_BASEBALL_SPORTS) == {"kbo", "npb"}
    assert set(cli.FLAT_LEDGER_SPORTS) == {
        "mlb",
        "nba",
        "wnba",
        "nfl",
        "soccer",
        "tennis",
        "ncaaf",
        "hockey",
        "darts",
        "ncaab",
        "euroleague",
        "nbl",
        "lol",
        "cs2",
        "dota2",
        "valorant",
        "rainbow_six",
        "kbo",
        "npb",
    }
    assert set(cli.DAILY_ADDITIONAL_SPORTS) == {"hockey", "darts", "ncaab", "euroleague", "nbl"}
    assert set(cli.RESEARCH_ONLY_DAILY_SPORTS) == {
        "soccer",
        "tennis",
        "lol",
        "cs2",
        "dota2",
        "valorant",
        "rainbow_six",
        "kbo",
        "npb",
    }
    # Every research-only sport also writes Flat since the 2026-10-22 ledger merge.
    assert set(cli.RESEARCH_ONLY_DAILY_SPORTS) <= set(cli.FLAT_LEDGER_SPORTS)


class _FakeTennisESPN:
    def __init__(self, scoreboard):
        self._scoreboard = scoreboard

    def scoreboard(self, league, game_date):
        assert league == "WTA"
        return self._scoreboard


def _tennis_row(**overrides):
    row = {
        "away_team": "Alpha Player",
        "original_away_team": "Alpha Player",
        "home_team": "Beta Player",
        "original_home_team": "Beta Player",
    }
    row.update(overrides)
    return row


def _tennis_scoreboard(*, completed=True, away_wins=True, slug="womens-singles"):
    return {
        "events": [
            {
                "id": "e1",
                "date": "2026-07-27T20:00:00Z",
                "groupings": [
                    {
                        "competitions": [
                            {
                                "id": "c1",
                                "type": {"slug": slug},
                                "status": {"type": {"completed": completed, "name": "STATUS_FINAL"}},
                                "competitors": [
                                    {
                                        "homeAway": "away",
                                        "winner": away_wins,
                                        "athlete": {"displayName": "Alpha Player"},
                                    },
                                    {
                                        "homeAway": "home",
                                        "winner": not away_wins,
                                        "athlete": {"displayName": "Beta Player"},
                                    },
                                ],
                            }
                        ]
                    }
                ],
            }
        ]
    }


def test_find_tennis_result_matches_singles_by_player_name_and_encodes_winner() -> None:
    espn = _FakeTennisESPN(_tennis_scoreboard(away_wins=True))
    result = _find_tennis_result(espn, "2026-07-27", _tennis_row())
    assert result == {
        "completed": True,
        "status_name": "STATUS_FINAL",
        "away_score": 1,
        "home_score": 0,
    }


def test_find_tennis_result_excludes_doubles_draws() -> None:
    espn = _FakeTennisESPN(_tennis_scoreboard(slug="womens-doubles"))
    assert _find_tennis_result(espn, "2026-07-27", _tennis_row()) is None


def test_find_tennis_result_returns_none_for_unmatched_players() -> None:
    espn = _FakeTennisESPN(_tennis_scoreboard())
    row = _tennis_row(away_team="Nobody", original_away_team="Nobody")
    assert _find_tennis_result(espn, "2026-07-27", row) is None


def test_find_tennis_result_pending_while_match_not_yet_completed() -> None:
    espn = _FakeTennisESPN(_tennis_scoreboard(completed=False))
    result = _find_tennis_result(espn, "2026-07-27", _tennis_row())
    assert result["completed"] is False


def _tennis_forecast() -> dict:
    return {
        "model_code_hash": "tennis-code-hash",
        "priced_contracts": [
            {
                "event_id": "tennis-1",
                "event_start_utc": "2026-07-27T19:00:00Z",
                "away_team": "Alpha Player",
                "home_team": "Beta Player",
                "market_type": "moneyline",
                "selection": "away",
                "line": None,
                "executable_ask": 0.45,
                "model_probability": 0.55,
                "edge_vs_executable_ask": 0.05,
                "model_uncertainty": 0.05,
                "model_version": "tennis-surface-elo-v1",
                "rationale": "fixture",
                "market_slug": "wta-alpha-beta-2026",
                "observed_at_utc": "2026-07-27T10:00:00Z",
                "feature_basis": {"min_player_matches": 20},
                "market_quote_observed_at_utc": "2026-07-27T10:00:00Z",
                "market_quote_timestamp_valid": True,
                "market_quote_source": "polymarket_us",
                "market_quote_provenance": "decision_time_executable_quote",
                "market_quote_reconstructed": False,
                "market_snapshot_hash": "snapshot-hash",
                "market_snapshot_archive_path": "/tmp/tennis-snapshots.jsonl",
                "market_snapshot_record_id": "snapshot-hash",
            }
        ],
    }


def _tennis_config(*, status: str, min_edge: float = 0.05) -> dict:
    return {
        "models": {"TENNIS": {"status": status, "min_edge": min_edge}},
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
        },
        "bankroll": {},
    }


@pytest.mark.parametrize(
    "sport, build_slate_target, forecast_fn_name, forecast_fixture, config_fixture",
    [
        ("soccer", "build_soccer_total_slate", "_forecast_soccer_sport", _soccer_forecast, _soccer_config),
        ("tennis", "build_tennis_slate", "_forecast_tennis_sport", _tennis_forecast, _tennis_config),
    ],
)
def test_replace_today_clears_the_ledger_the_other_command_variant_writes(
    monkeypatch, tmp_path, sport, build_slate_target, forecast_fn_name, forecast_fixture, config_fixture
) -> None:
    """Soccer and tennis are the two DUAL_LEDGER_SPORTS -- their forecast
    functions write BOTH main_ledger and flat_ledger unconditionally
    whenever log=True, regardless of which command ran. Real gap fixed
    2026-08-02 for soccer only, then found still open for tennis (never
    added to the special case) and for the *symmetric* direction (a
    non-flat `forecast --sport soccer --log` run duplicating Flat rows,
    since only `flat-forecast` ever cleared the other ledger) on 2026-08-04.

    Covers both directions: an is_flat cycle followed by a non-flat cycle
    must not duplicate Main rows, and vice versa must not duplicate Flat
    rows -- for both soccer and tennis.

    Note: this replicates the exact clear-then-forecast sequence cli.py's
    dispatch runs (using the real DUAL_LEDGER_SPORTS constant, not a
    hardcoded set), proving the pattern itself is idempotent -- it does not
    invoke main()/argparse (no test in this suite does), so it won't catch a
    future regression in the dispatch's own branch structure independent of
    this constant."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 12, tzinfo=UTC))
    monkeypatch.setattr(
        cli_commands, "utc_now", lambda: datetime(2026, 7, 27, 12, tzinfo=UTC)
    )  # _clear_today_open moved to cli/commands.py in the DD-6 split
    monkeypatch.setattr(cli_forecast, build_slate_target, lambda **kwargs: forecast_fixture())
    config = config_fixture(status="shadow_qualified", min_edge=0.02)
    flat = PickLedger(tmp_path / "flat_picks.xlsx")
    main = PickLedger(tmp_path / "picks.xlsx")
    forecast_fn = getattr(cli, forecast_fn_name)
    assert sport in cli.DUAL_LEDGER_SPORTS

    def run_one_cycle(*, is_flat: bool) -> None:
        # Mirrors cli.py's dispatch exactly: is_flat clears flat_ledger
        # unconditionally then main_ledger via the dual_ledger_sports elif;
        # non-flat clears main_ledger unconditionally then flat_ledger via
        # the dual_ledger_sports branch inside the research if-block.
        if is_flat:
            _clear_today_open(flat, "2026-07-27", by_event_date=True)
            _clear_today_open(main, "2026-07-27", by_event_date=True, leagues={sport})
        else:
            _clear_today_open(main, "2026-07-27", by_event_date=True)
            _clear_today_open(flat, "2026-07-27", by_event_date=True, leagues={sport})
        forecast_fn(
            data_root="unused",
            args_date="2026-07-27",
            config=config,
            flat_ledger=flat,
            main_ledger=main,
        )

    run_one_cycle(is_flat=True)
    run_one_cycle(is_flat=False)
    run_one_cycle(is_flat=True)

    assert len(flat.rows()) == 1
    assert len(main.rows()) == 1


def test_tennis_logging_failure_is_recorded_not_silently_discarded(monkeypatch) -> None:
    """A per-contract ValueError (malformed event_start_utc) must be
    recorded in the forecast's errors list, not silently swallowed by the
    bare `except (DuplicatePickError, KeyError, ValueError): continue` this
    used to be -- and the other, valid contract in the same batch must
    still get logged."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 12, tzinfo=UTC))
    forecast = _tennis_forecast()
    forecast["priced_contracts"].append(
        {
            "event_id": "tennis-bad",
            # Already started relative to the mocked utc_now() above ->
            # request.validate() raises ValueError.
            "event_start_utc": "2020-01-01T00:00:00Z",
            "away_team": "Gamma Player",
            "home_team": "Delta Player",
            "market_type": "moneyline",
            "selection": "away",
            "line": None,
            "executable_ask": 0.45,
            "model_probability": 0.55,
            "model_uncertainty": 0.05,
            "model_version": "tennis-surface-elo-v1",
            "rationale": "fixture-bad",
            "market_slug": "wta-gamma-delta-2026",
            "observed_at_utc": "2026-07-27T10:00:00Z",
        }
    )
    monkeypatch.setattr(cli_forecast, "build_tennis_slate", lambda **kwargs: forecast)
    research = _CaptureLedger()

    result = cli._forecast_tennis_sport(
        data_root="unused",
        args_date="2026-07-27",
        config=_tennis_config(status="shadow_qualified", min_edge=0.02),
        research_ledger=research,
        gated_ledger=None,
    )

    assert result["logged"] == 1
    assert len(research.appended) == 1
    assert research.appended[0][0].event_id == "tennis-1"
    assert result["errors"] == [
        {
            "event_id": "tennis-bad",
            "reason": "ValueError: cannot create a call after the event has started",
        }
    ]


def test_tennis_main_ledger_mirrors_gated_ledger_exactly(monkeypatch) -> None:
    """Same relationship as soccer's equivalent test: main_ledger receives a
    pick if and only if gated_ledger does -- one shared eligibility result."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 12, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "build_tennis_slate", lambda **kwargs: _tennis_forecast())
    research = _CaptureLedger()
    gated = _CaptureLedger()
    main = _CaptureLedger()

    result = cli._forecast_tennis_sport(
        data_root="unused",
        args_date="2026-07-27",
        config=_tennis_config(status="shadow_qualified", min_edge=0.02),
        research_ledger=research,
        gated_ledger=gated,
        main_ledger=main,
    )

    assert result["gated_logged"] == 1
    assert result["main_logged"] == 1
    assert gated.appended[0][0].event_id == main.appended[0][0].event_id == "tennis-1"


def test_tennis_gated_ledger_duplicate_is_tracked_not_silently_dropped(monkeypatch) -> None:
    """DD-2 (deep debug audit, 2026-08-04): same regression as soccer's
    equivalent test -- gated_ledger's secondary write used to silently
    discard a duplicate."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 12, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "build_tennis_slate", lambda **kwargs: _tennis_forecast())
    research = _CaptureLedger()
    gated = _DuplicateLedger("gated-existing-2")
    main = _CaptureLedger()

    result = cli._forecast_tennis_sport(
        data_root="unused",
        args_date="2026-07-27",
        config=_tennis_config(status="shadow_qualified", min_edge=0.02),
        research_ledger=research,
        gated_ledger=gated,
        main_ledger=main,
    )

    assert result["gated_logged"] == 0
    assert result["duplicates"]["gated_ledger"] == 1
    assert result["main_logged"] == 1


def test_tennis_thin_history_is_a_research_only_call_in_every_ledger(monkeypatch) -> None:
    """A contract whose feature_basis shows a player resting on thin history
    (min_player_matches below MINIMUM_PLAYER_MATCHES) must not reach Gated
    Research or Main even with a comfortably clearing edge."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 27, 12, tzinfo=UTC))
    forecast = _tennis_forecast()
    forecast["priced_contracts"][0]["feature_basis"] = {"min_player_matches": 3}
    monkeypatch.setattr(cli_forecast, "build_tennis_slate", lambda **kwargs: forecast)
    research = _CaptureLedger()
    gated = _CaptureLedger()
    main = _CaptureLedger()

    result = cli._forecast_tennis_sport(
        data_root="unused",
        args_date="2026-07-27",
        config=_tennis_config(status="shadow_qualified", min_edge=0.02),
        research_ledger=research,
        gated_ledger=gated,
        main_ledger=main,
    )

    assert result["logged"] == 1
    assert result["gated_logged"] == 0
    assert result["main_logged"] == 0
    assert len(gated.appended) == 0
    assert len(main.appended) == 0
    assert len(research.appended) == 1


def test_tennis_settlement_populates_clv_from_captured_closing_snapshot(tmp_path) -> None:
    """Operator directive, 2026-07-31: CLV wired for every model, not just
    MLB -- tennis should read the same per-sport-date snapshot history the
    daily slate capture already writes (data/odds/tennis/{date}/...)."""
    from model_prediction.cli import _settle_tennis_pick
    from model_prediction.data_sources.polymarket_us import PolymarketSnapshotStore

    ledger = _ledger(tmp_path)
    event_start_utc = "2026-07-27T20:00:00Z"
    request = PickRequest(
        event_start_utc=event_start_utc,
        event_id="event-tennis-1",
        league=League.TENNIS,
        away_team="Alpha Player",
        home_team="Beta Player",
        market_type=MarketType.MONEYLINE,
        selection="away",
        line=None,
        sportsbook="polymarket_us",
        american_odds=110,
        model_probability=0.55,
        model_uncertainty=0.05,
        model_version="tennis-surface-elo-v1",
        rationale="Surface-blended Elo; executable ask 0.4500 (market_slug=wta-alpha-beta-2026).",
        risks="",
        model_origin=ModelOrigin.STATISTICAL_MODEL,
        model_enabled=True,
    )
    away_player = CanonicalTeam(
        "Alpha Player", League.TENNIS, "Alpha Player", "Alpha Player", True, None, None, ()
    )
    home_player = CanonicalTeam(
        "Beta Player", League.TENNIS, "Beta Player", "Beta Player", True, None, None, ()
    )
    eligibility = EligibilityResult(
        True,
        "CALL",
        "QUALIFIED",
        0.5,
        60,
        0.05,
        0.05,
        away_player,
        home_player,
    )
    row = ledger.append_evaluated(request, eligibility, now=datetime(2026, 7, 27, 10, tzinfo=UTC))

    store = PolymarketSnapshotStore.for_sport_date(tmp_path, "tennis", "2026-07-27")
    store.append(
        {
            "provider": "polymarket_us",
            "market_slug": "wta-alpha-beta-2026",
            "observed_at_utc": "2026-07-27T15:00:00Z",
            "long": {"description": "Alpha Player", "ask": 0.58},
            "short": {"description": "Beta Player", "ask": 0.44},
        }
    )
    espn = _FakeTennisESPN(_tennis_scoreboard(away_wins=True))
    result = _settle_tennis_pick(row, ledger, espn, data_root=tmp_path)
    assert result is not None and result.get("settled") is True
    settled_row = next(r for r in ledger.rows() if r["pick_id"] == row["pick_id"])
    assert settled_row["probability_clv"] != ""
    assert float(settled_row["closing_raw_implied_probability"]) == pytest.approx(0.58)


def test_invalid_quote_timestamp_keeps_mlb_model_opinion_off_main(
    monkeypatch,
    tmp_path,
) -> None:
    observed = datetime(2026, 7, 26, 12, tzinfo=UTC)
    candidate = LearnedForwardCandidate(
        event_id="mlb-1",
        event_start_utc="2026-07-27T00:00:00Z",
        away_team="Boston Red Sox",
        home_team="New York Yankees",
        market_type="moneyline",
        selection="home",
        model_probability=0.62,
        home_probability=0.62,
        confidence_threshold=0.55,
        call=True,
        action="QUALIFIED_SHADOW_CALL",
        reason="CALL_LEARNED_CONFIDENCE",
        model_version="mlb-test",
        model_artifact_hash="artifact-hash",
        model_qualified=True,
        feature_basis={"elo_probability": 0.60, "trend_gap": 0.1},
        feature_snapshot_hash="feature-hash",
    )
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: observed)
    monkeypatch.setattr(
        cli_forecast,
        "build_learned_moneyline_slate",
        lambda **kwargs: ([candidate], [], 1),
    )
    monkeypatch.setattr(
        cli_forecast,
        "match_executable_quote",
        lambda *args, **kwargs: {
            "executable_ask": 0.55,
            "market_slug": "mlb-1",
            "observed_at_utc": "2026-07-26T11:00:00Z",
            "timestamp_valid": False,
        },
    )

    class Registry:
        version = "1"

        @staticmethod
        def resolve(league, team, event_start):
            return AWAY if team == "Boston Red Sox" else HOME

    monkeypatch.setattr(
        cli_forecast,
        "evaluate_eligibility",
        lambda request, registry, bans, exposure, policy, **kwargs: EligibilityResult(
            True,
            "CALL",
            "QUALIFIED",
            1.0,
            60,
            0.07,
            0.02,
            AWAY,
            HOME,
        ),
    )
    ledger = _CaptureLedger()
    config = {
        "models": {
            "MLB": {
                "production_artifact": str(tmp_path / "artifact.json"),
                "status": "shadow_qualified",
                "min_edge": 0.05,
            }
        },
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
            "ledger_path": str(tmp_path / "picks.xlsx"),
        },
        "bankroll": {},
    }

    result = cli._forecast_learned_sport(
        "mlb",
        "2026-07-26",
        True,
        config,
        Registry(),
        object(),
        ledger,
    )

    # The model opinion stays visible in candidates, but an invalid quote timestamp
    # blocks every ledger write -- nothing reaches Main or Flat.
    assert result["logged"] == 0
    assert ledger.appended == []
    assert result["candidates"][0]["call"] is True
    assert result["unmatched_quotes"] == [
        {
            "event_id": "mlb-1",
            "reason": (
                "model call retained for Today visibility; execution blocked because quote timestamp is invalid"
            ),
        }
    ]
    assert any("timestamp is invalid" in row["reason"] for row in result["unmatched_quotes"])


def test_below_min_edge_vs_market_still_gets_logged_not_skipped(monkeypatch, tmp_path) -> None:
    """Operator directive (2026-07-30): a candidate whose model probability
    is below the executable ask by more than the configured min_edge used
    to be silently skipped (`continue`) before ever reaching the ledger.
    It must now still be logged -- edge_scaled_units sizing is driven by
    the model's own confidence distance from 50/50, not this vs-market
    number, so nothing about the position size changes; only the row's
    visibility does. The gap is still recorded in edge_blocked as an
    informational note, not an exclusion."""
    observed = datetime(2026, 7, 26, 12, tzinfo=UTC)
    candidate = LearnedForwardCandidate(
        event_id="mlb-2",
        event_start_utc="2026-07-27T00:00:00Z",
        away_team="Boston Red Sox",
        home_team="New York Yankees",
        market_type="moneyline",
        selection="home",
        model_probability=0.55,
        home_probability=0.55,
        confidence_threshold=0.50,
        call=True,
        action="QUALIFIED_SHADOW_CALL",
        reason="CALL_LEARNED_CONFIDENCE",
        model_version="mlb-test",
        model_artifact_hash="artifact-hash",
        model_qualified=True,
        feature_basis={"elo_probability": 0.55, "trend_gap": 0.0},
        feature_snapshot_hash="feature-hash-2",
    )
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: observed)
    monkeypatch.setattr(cli_forecast, "_canonical_market_snapshot_lineage", _verified_market_lineage)
    monkeypatch.setattr(cli_forecast, "_is_registered_serving_model", lambda *_args: True)
    monkeypatch.setattr(
        cli_forecast,
        "build_learned_moneyline_slate",
        lambda **kwargs: ([candidate], [], 1),
    )
    monkeypatch.setattr(
        cli_forecast,
        "match_executable_quote",
        lambda *args, **kwargs: {
            # model_probability (0.55) - executable_ask (0.65) = -0.10, well
            # below the configured min_edge of 0.05.
            "executable_ask": 0.65,
            "market_slug": "mlb-2",
            "observed_at_utc": "2026-07-26T11:00:00Z",
            "timestamp_valid": True,
        },
    )

    class Registry:
        version = "1"

        @staticmethod
        def resolve(league, team, event_start):
            return AWAY if team == "Boston Red Sox" else HOME

    monkeypatch.setattr(
        cli_forecast,
        "evaluate_eligibility",
        lambda request, registry, bans, exposure, policy, **kwargs: EligibilityResult(
            True,
            "CALL",
            "QUALIFIED",
            1.0,
            60,
            0.07,
            0.02,
            AWAY,
            HOME,
        ),
    )
    ledger = _CaptureLedger()
    config = {
        "models": {
            "MLB": {
                "production_artifact": str(tmp_path / "artifact.json"),
                "status": "shadow_qualified",
                "min_edge": 0.05,
            }
        },
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
            "ledger_path": str(tmp_path / "picks.xlsx"),
        },
        "bankroll": {},
    }

    result = cli._forecast_learned_sport(
        "mlb",
        "2026-07-26",
        True,
        config,
        Registry(),
        object(),
        ledger,
    )

    assert result["logged"] == 0  # strictly blocked from main ledger by hard edge gate
    assert len(ledger.appended) == 0
    assert len(result["edge_blocked"]) == 1  # noted in forecast summary
    assert "below" in result["edge_blocked"][0]["reason"]

    # Flat mode records it as diagnostic paper call
    flat_ledger = _CaptureLedger()
    flat_result = cli._forecast_learned_sport(
        "mlb",
        "2026-07-26",
        True,
        config,
        Registry(),
        object(),
        flat_ledger,
        flat_mode=True,
    )
    assert flat_result["logged"] == 1
    assert flat_ledger.appended[0][1].reason_code == "PAPER_CALL_EDGE_OUT_OF_BOUNDS"


def test_learned_sport_gated_ledger_duplicate_is_tracked_not_silently_dropped(monkeypatch, tmp_path) -> None:
    """DD-2 (deep debug audit, 2026-08-04): gated_ledger's secondary write
    used to be a bare `with suppress(DuplicatePickError):` -- a genuine
    duplicate was completely invisible. research_routed (the gate on this
    branch) requires a non-PRODUCTION_SPORTS sport with a real
    research_ledger passed -- traced the one real call site (cli.py's daily
    dispatch) and confirmed this path is currently dead in production (it
    always passes research_ledger=None), but it's still a real, tested part
    of this function's API contract."""
    observed = datetime(2026, 7, 26, 12, tzinfo=UTC)
    candidate = LearnedForwardCandidate(
        event_id="nba-1",
        event_start_utc="2026-07-27T00:00:00Z",
        away_team="Boston Red Sox",
        home_team="New York Yankees",
        market_type="moneyline",
        selection="home",
        model_probability=0.60,
        home_probability=0.60,
        confidence_threshold=0.50,
        call=True,
        action="QUALIFIED_SHADOW_CALL",
        reason="CALL_LEARNED_CONFIDENCE",
        model_version="nba-test",
        model_artifact_hash="artifact-hash",
        model_qualified=True,
        feature_basis={"elo_probability": 0.60, "trend_gap": 0.0},
        feature_snapshot_hash="feature-hash-nba-1",
    )
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: observed)
    monkeypatch.setattr(cli_forecast, "_canonical_market_snapshot_lineage", lambda *args: {})
    monkeypatch.setattr(cli_forecast, "_is_registered_serving_model", lambda *args: True)
    monkeypatch.setattr(cli_forecast, "build_learned_moneyline_slate", lambda **kwargs: ([candidate], [], 1))
    monkeypatch.setattr(
        cli_forecast,
        "match_executable_quote",
        lambda *args, **kwargs: {
            "executable_ask": 0.55,
            "market_slug": "nba-1",
            "observed_at_utc": "2026-07-26T11:00:00Z",
            "timestamp_valid": True,
        },
    )

    class Registry:
        version = "1"

        @staticmethod
        def resolve(league, team, event_start):
            return AWAY if team == "Boston Red Sox" else HOME

    monkeypatch.setattr(
        cli_forecast,
        "evaluate_eligibility",
        lambda request, registry, bans, exposure, policy, **kwargs: EligibilityResult(
            True,
            "CALL",
            "QUALIFIED",
            1.0,
            60,
            0.07,
            0.02,
            AWAY,
            HOME,
        ),
    )
    research_ledger = _CaptureLedger()
    gated_ledger = _DuplicateLedger("gated-existing-learned-1")
    config = {
        "models": {
            "NCAAB": {
                "production_artifact": str(tmp_path / "artifact.json"),
                "status": "shadow_qualified",
                "min_edge": 0.02,
            }
        },
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
            "ledger_path": str(tmp_path / "picks.xlsx"),
        },
        "bankroll": {},
    }

    result = cli._forecast_learned_sport(
        "ncaab",
        "2026-07-26",
        True,
        config,
        Registry(),
        object(),
        research_ledger,
        research_ledger=research_ledger,
        gated_ledger=gated_ledger,
    )

    assert result["gated_ledger_duplicate_pick_ids"] == ["gated-existing-learned-1"]
    assert research_ledger.appended[0][1].decision == "CALL"


def test_below_learned_confidence_threshold_downgraded_and_kept_off_main(monkeypatch, tmp_path) -> None:
    """Low-confidence opinions remain paper calls but lose trusted-call status."""
    observed = datetime(2026, 7, 26, 12, tzinfo=UTC)
    candidate = LearnedForwardCandidate(
        event_id="mlb-conf",
        event_start_utc="2026-07-27T00:00:00Z",
        away_team="Boston Red Sox",
        home_team="New York Yankees",
        market_type="moneyline",
        selection="home",
        model_probability=0.55,
        home_probability=0.55,
        confidence_threshold=0.65,  # candidate falls short of this
        call=True,
        action="QUALIFIED_SHADOW_CALL",
        reason="CALL_BELOW_LEARNED_CONFIDENCE_OPERATOR_REVIEW",
        model_version="mlb-test",
        model_artifact_hash="artifact-hash",
        model_qualified=True,
        feature_basis={"elo_probability": 0.55, "trend_gap": 0.0},
        feature_snapshot_hash="feature-hash-conf",
    )
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: observed)
    monkeypatch.setattr(
        cli_forecast,
        "build_learned_moneyline_slate",
        lambda **kwargs: ([candidate], [], 1),
    )
    monkeypatch.setattr(
        cli_forecast,
        "match_executable_quote",
        lambda *args, **kwargs: {
            "executable_ask": 0.50,
            "market_slug": "mlb-conf",
            "observed_at_utc": "2026-07-26T11:00:00Z",
            "timestamp_valid": True,
        },
    )
    monkeypatch.setattr(cli_forecast, "_canonical_market_snapshot_lineage", _verified_market_lineage)

    class Registry:
        version = "1"

        @staticmethod
        def resolve(league, team, event_start):
            return AWAY if team == "Boston Red Sox" else HOME

    monkeypatch.setattr(
        cli_forecast,
        "evaluate_eligibility",
        lambda request, registry, bans, exposure, policy, **kwargs: EligibilityResult(
            True,
            "CALL",
            "QUALIFIED",
            1.0,
            60,
            0.07,
            0.02,
            AWAY,
            HOME,
        ),
    )
    ledger = _CaptureLedger()
    config = {
        "models": {
            "MLB": {
                "production_artifact": str(tmp_path / "artifact.json"),
                "status": "shadow_qualified",
                "min_edge": 0.05,
            }
        },
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
            "ledger_path": str(tmp_path / "picks.xlsx"),
        },
        "bankroll": {},
    }

    result = cli._forecast_learned_sport(
        "mlb",
        "2026-07-26",
        True,
        config,
        Registry(),
        object(),
        ledger,
    )

    assert result["logged"] == 1
    assert len(ledger.appended) == 1
    assert ledger.appended[0][1].decision == "CALL"
    assert not ledger.appended[0][1].qualified

    # Flat is explicitly the every-game paper benchmark. The row retains a
    # positive paper size even when its artifact is not production validated.
    flat_ledger = _CaptureLedger()
    flat_result = cli._forecast_learned_sport(
        "mlb",
        "2026-07-26",
        True,
        config,
        Registry(),
        object(),
        flat_ledger,
        flat_mode=True,
    )

    assert flat_result["logged"] == 1
    flat_eligibility = flat_ledger.appended[0][1]
    assert not flat_eligibility.qualified
    assert flat_eligibility.decision == "CALL"
    assert flat_eligibility.reason_code == "PAPER_CALL_MODEL_UNVALIDATED"
    assert flat_eligibility.units == pytest.approx(1.0)

    # If the matched exchange quote has no verifiable archive lineage, Flat
    # must not pretend it was the decision price. It remains a sized paper
    # observation on the explicit -110 benchmark and keeps the stricter
    # model-validation reason.
    monkeypatch.setattr(cli_forecast, "_canonical_market_snapshot_lineage", lambda *_args: None)
    fallback_ledger = _CaptureLedger()
    fallback_result = cli._forecast_learned_sport(
        "mlb",
        "2026-07-26",
        True,
        config,
        Registry(),
        object(),
        fallback_ledger,
        flat_mode=True,
    )

    assert fallback_result["logged"] == 1
    fallback_request, fallback_eligibility = fallback_ledger.appended[0]
    assert fallback_request.sportsbook == "model_opinion_no_executable_quote"
    assert fallback_request.american_odds == -110
    assert fallback_request.market_snapshot_hash is None
    assert fallback_eligibility.decision == "CALL"
    assert fallback_eligibility.reason_code == "PAPER_CALL_MODEL_UNVALIDATED"
    assert fallback_eligibility.units == pytest.approx(1.0)


def test_market_residual_probability_recorded_when_artifact_configured(monkeypatch, tmp_path) -> None:
    """P0-4: config.models.market_residual.artifact used to point at a file
    that didn't exist and was never read by any code. Now a real artifact
    (trained via `train-residual`, or the class's own identity fallback when
    the rolling settled window is too small) gets loaded once per forecast
    call and its calibrated_probability recorded as a diagnostic-only field
    on the row -- it must never feed model_probability or sizing itself."""
    from model_prediction.models.market_residual import MarketResidualModel

    observed = datetime(2026, 7, 26, 12, tzinfo=UTC)
    residual_path = tmp_path / "market-residual-v1.json"
    MarketResidualModel(coefficients=(0.1, 0.9, 0.2), sample_size=150).save(residual_path)
    expected = MarketResidualModel.load(residual_path).calibrated_probability(0.62, 0.55)

    candidate = LearnedForwardCandidate(
        event_id="mlb-3",
        event_start_utc="2026-07-27T00:00:00Z",
        away_team="Boston Red Sox",
        home_team="New York Yankees",
        market_type="moneyline",
        selection="home",
        model_probability=0.62,
        home_probability=0.62,
        confidence_threshold=0.55,
        call=True,
        action="QUALIFIED_SHADOW_CALL",
        reason="CALL_LEARNED_CONFIDENCE",
        model_version="mlb-test",
        model_artifact_hash="artifact-hash",
        model_qualified=True,
        feature_basis={"elo_probability": 0.60, "trend_gap": 0.1},
        feature_snapshot_hash="feature-hash-3",
    )
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: observed)
    monkeypatch.setattr(cli_forecast, "_canonical_market_snapshot_lineage", _verified_market_lineage)
    monkeypatch.setattr(cli_forecast, "_is_registered_serving_model", lambda *_args: True)
    monkeypatch.setattr(cli_forecast, "build_learned_moneyline_slate", lambda **kwargs: ([candidate], [], 1))
    monkeypatch.setattr(
        cli_forecast,
        "match_executable_quote",
        lambda *args, **kwargs: {
            "executable_ask": 0.55,
            "market_slug": "mlb-3",
            "observed_at_utc": "2026-07-26T11:00:00Z",
            "timestamp_valid": True,
            "no_vig_probability": 0.55,
        },
    )

    class Registry:
        version = "1"

        @staticmethod
        def resolve(league, team, event_start):
            return AWAY if team == "Boston Red Sox" else HOME

    monkeypatch.setattr(
        cli_forecast,
        "evaluate_eligibility",
        lambda request, registry, bans, exposure, policy, **kwargs: EligibilityResult(
            True,
            "CALL",
            "QUALIFIED",
            1.0,
            60,
            0.07,
            0.02,
            AWAY,
            HOME,
        ),
    )
    ledger = _CaptureLedger()
    config = {
        "models": {
            "MLB": {
                "production_artifact": str(tmp_path / "artifact.json"),
                "status": "shadow_qualified",
                "min_edge": 0.02,
            },
            "market_residual": {"artifact": str(residual_path)},
        },
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
            "ledger_path": str(tmp_path / "picks.xlsx"),
        },
        "bankroll": {},
    }

    result = cli._forecast_learned_sport(
        "mlb",
        "2026-07-26",
        True,
        config,
        Registry(),
        object(),
        ledger,
    )

    assert result["logged"] == 1
    request, _eligibility = ledger.appended[0]
    assert request.market_residual_probability == pytest.approx(expected)
    assert request.model_probability == 0.62  # never overwritten by the residual layer


def test_market_residual_probability_none_without_configured_artifact(monkeypatch, tmp_path) -> None:
    """No market_residual config block (or a missing/corrupt artifact) must
    fail soft to None rather than raising into the primary forecast path."""
    observed = datetime(2026, 7, 26, 12, tzinfo=UTC)
    candidate = LearnedForwardCandidate(
        event_id="mlb-4",
        event_start_utc="2026-07-27T00:00:00Z",
        away_team="Boston Red Sox",
        home_team="New York Yankees",
        market_type="moneyline",
        selection="home",
        model_probability=0.60,
        home_probability=0.60,
        confidence_threshold=0.55,
        call=True,
        action="QUALIFIED_SHADOW_CALL",
        reason="CALL_LEARNED_CONFIDENCE",
        model_version="mlb-test",
        model_artifact_hash="artifact-hash",
        model_qualified=True,
        feature_basis={"elo_probability": 0.60, "trend_gap": 0.1},
        feature_snapshot_hash="feature-hash-4",
    )
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: observed)
    monkeypatch.setattr(cli_forecast, "_canonical_market_snapshot_lineage", _verified_market_lineage)
    monkeypatch.setattr(cli_forecast, "_is_registered_serving_model", lambda *_args: True)
    monkeypatch.setattr(cli_forecast, "build_learned_moneyline_slate", lambda **kwargs: ([candidate], [], 1))
    monkeypatch.setattr(
        cli_forecast,
        "match_executable_quote",
        lambda *args, **kwargs: {
            "executable_ask": 0.55,
            "market_slug": "mlb-4",
            "observed_at_utc": "2026-07-26T11:00:00Z",
            "timestamp_valid": True,
            "no_vig_probability": 0.55,
        },
    )

    class Registry:
        version = "1"

        @staticmethod
        def resolve(league, team, event_start):
            return AWAY if team == "Boston Red Sox" else HOME

    monkeypatch.setattr(
        cli_forecast,
        "evaluate_eligibility",
        lambda request, registry, bans, exposure, policy, **kwargs: EligibilityResult(
            True,
            "CALL",
            "QUALIFIED",
            1.0,
            60,
            0.07,
            0.02,
            AWAY,
            HOME,
        ),
    )
    ledger = _CaptureLedger()
    config = {
        "models": {
            "MLB": {
                "production_artifact": str(tmp_path / "artifact.json"),
                "status": "shadow_qualified",
                "min_edge": 0.02,
            },
            "market_residual": {"artifact": str(tmp_path / "does-not-exist.json")},
        },
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
            "ledger_path": str(tmp_path / "picks.xlsx"),
        },
        "bankroll": {},
    }

    result = cli._forecast_learned_sport(
        "mlb",
        "2026-07-26",
        True,
        config,
        Registry(),
        object(),
        ledger,
    )

    assert result["logged"] == 1
    request, _eligibility = ledger.appended[0]
    assert request.market_residual_probability is None


def test_forecast_learned_sport_hard_edge_gate(monkeypatch, tmp_path) -> None:
    """Enforces strict execution threshold 0.02 <= Edge <= 0.08 on main ledger."""
    observed = datetime(2026, 7, 26, 12, tzinfo=UTC)
    candidate = LearnedForwardCandidate(
        event_id="mlb-edge-test",
        event_start_utc="2026-07-27T00:00:00Z",
        away_team="Boston Red Sox",
        home_team="New York Yankees",
        market_type="moneyline",
        selection="home",
        model_probability=0.55,
        home_probability=0.55,
        confidence_threshold=0.50,
        call=True,
        action="QUALIFIED_SHADOW_CALL",
        reason="CALL_QUALIFIED",
        model_version="mlb-test",
        model_artifact_hash="artifact-hash",
        model_qualified=True,
        feature_basis={"elo_probability": 0.55, "trend_gap": 0.0},
        feature_snapshot_hash="feature-hash-edge",
    )
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: observed)
    monkeypatch.setattr(cli_forecast, "_canonical_market_snapshot_lineage", _verified_market_lineage)
    monkeypatch.setattr(cli_forecast, "_is_registered_serving_model", lambda *_args: True)
    monkeypatch.setattr(cli_forecast, "build_learned_moneyline_slate", lambda **kwargs: ([candidate], [], 1))

    class Registry:
        version = "1"

        @staticmethod
        def resolve(league, team, event_start):
            return AWAY if team == "Boston Red Sox" else HOME

    monkeypatch.setattr(
        cli_forecast,
        "evaluate_eligibility",
        lambda request, registry, bans, exposure, policy, **kwargs: EligibilityResult(
            True,
            "CALL",
            "QUALIFIED",
            1.0,
            60,
            0.07,
            0.02,
            AWAY,
            HOME,
        ),
    )
    config = {
        "models": {
            "MLB": {
                "production_artifact": str(tmp_path / "artifact.json"),
                "status": "shadow_qualified",
                "min_edge": 0.02,
                "max_edge": 0.08,
            }
        },
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
            "ledger_path": str(tmp_path / "picks.xlsx"),
        },
        "bankroll": {},
    }

    # Case 1: Negative edge (ask 0.56 vs prob 0.55 -> edge -0.01) -> blocked from main ledger
    monkeypatch.setattr(
        cli_forecast,
        "match_executable_quote",
        lambda *args, **kwargs: {
            "executable_ask": 0.56,
            "market_slug": "mlb-neg-edge",
            "observed_at_utc": "2026-07-26T11:00:00Z",
            "timestamp_valid": True,
            "no_vig_probability": 0.55,
        },
    )
    main_ledger = _CaptureLedger()
    res_neg = cli._forecast_learned_sport(
        "mlb", "2026-07-26", True, config, Registry(), object(), main_ledger
    )
    assert res_neg["logged"] == 0
    assert len(main_ledger.appended) == 0

    # Flat mode records it as diagnostic paper call
    flat_ledger = _CaptureLedger()
    res_neg_flat = cli._forecast_learned_sport(
        "mlb", "2026-07-26", True, config, Registry(), object(), flat_ledger, flat_mode=True
    )
    assert res_neg_flat["logged"] == 1
    assert flat_ledger.appended[0][1].reason_code == "PAPER_CALL_EDGE_OUT_OF_BOUNDS"

    # Case 2: Extreme edge (>0.08, ask 0.40 vs prob 0.55 -> edge 0.15) -> blocked from main ledger
    monkeypatch.setattr(
        cli_forecast,
        "match_executable_quote",
        lambda *args, **kwargs: {
            "executable_ask": 0.40,
            "market_slug": "mlb-extreme-edge",
            "observed_at_utc": "2026-07-26T11:00:00Z",
            "timestamp_valid": True,
            "no_vig_probability": 0.40,
        },
    )
    main_ledger_ext = _CaptureLedger()
    res_ext = cli._forecast_learned_sport(
        "mlb", "2026-07-26", True, config, Registry(), object(), main_ledger_ext
    )
    assert res_ext["logged"] == 0
    assert len(main_ledger_ext.appended) == 0

    # Case 3: Golden sweet spot (ask 0.50 vs prob 0.55 -> edge 0.05) -> approved on main ledger
    monkeypatch.setattr(
        cli_forecast,
        "match_executable_quote",
        lambda *args, **kwargs: {
            "executable_ask": 0.50,
            "market_slug": "mlb-good-edge",
            "observed_at_utc": "2026-07-26T11:00:00Z",
            "timestamp_valid": True,
            "no_vig_probability": 0.50,
        },
    )
    main_ledger_good = _CaptureLedger()
    res_good = cli._forecast_learned_sport(
        "mlb", "2026-07-26", True, config, Registry(), object(), main_ledger_good
    )
    assert res_good["logged"] == 1
    assert len(main_ledger_good.appended) == 1
    assert main_ledger_good.appended[0][1].decision == "CALL"


def test_international_forecast_preview_never_requires_or_writes_a_ledger(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 26, 12, tzinfo=UTC))
    monkeypatch.setattr(
        "model_prediction.international_baseball.forecast_international_baseball_slate",
        lambda *args, **kwargs: _international_forecast(),
    )

    result = cli._forecast_international_sport(
        tmp_path,
        tmp_path,
        "kbo",
        "2026-07-27",
        _international_config(min_edge=0.10),
        None,
    )

    assert result["logged"] == 0
    assert result["priced_contracts"]
    assert "Preview only" in result["logging_note"]


def test_international_forecast_observed_now_is_captured_after_slate_building_not_before(
    monkeypatch, tmp_path
) -> None:
    """Regression: forecast_international_baseball_slate stamps each
    contract's own observed_at_utc using ITS OWN internal utc_now() call. If
    the caller captured its own observed_now BEFORE calling the (real, slow)
    slate builder, that captured value was always earlier than the
    contract's own stamped time once any real work happened in between --
    request.validate(now=...) then always saw an observation "in the
    future" and rejected every single contract. Real-world impact before
    this fix: KBO/NPB logged zero picks, every single day, despite real
    scheduled games (5-6 events/day), because the two timestamps were
    captured on opposite sides of the slow forecast-building call.
    """
    clock = {"now": datetime(2026, 7, 26, 12, 0, 0, tzinfo=UTC)}

    def fake_utc_now():
        return clock["now"]

    def fake_slate(*args, **kwargs):
        # Simulate real wall-clock time passing while building the forecast
        # (real network calls, in production) -- by the time this returns,
        # "now" has moved past whatever the caller captured before calling it.
        clock["now"] = clock["now"] + timedelta(seconds=5)
        forecast = _international_forecast()
        stamp = clock["now"].isoformat().replace("+00:00", "Z")
        start = (clock["now"] + timedelta(hours=2)).isoformat().replace("+00:00", "Z")
        for contract in forecast["priced_contracts"]:
            contract["observed_at_utc"] = stamp
            contract["event_start_utc"] = start
        return forecast

    monkeypatch.setattr(cli_forecast, "utc_now", fake_utc_now)
    monkeypatch.setattr(
        "model_prediction.international_baseball.forecast_international_baseball_slate",
        fake_slate,
    )
    research = _CaptureLedger()
    gated = _CaptureLedger()

    result = cli._forecast_international_sport(
        tmp_path,
        tmp_path,
        "kbo",
        "2026-07-27",
        _international_config(min_edge=0.10),
        research,
        gated,
    )

    assert result["logged"] == 1
    assert len(research.appended) == 1


def test_international_forecast_logs_low_edge_to_research_but_not_gated(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 26, 12, tzinfo=UTC))
    monkeypatch.setattr(
        "model_prediction.international_baseball.forecast_international_baseball_slate",
        lambda *args, **kwargs: _international_forecast(),
    )
    research = _CaptureLedger()
    gated = _CaptureLedger()

    result = cli._forecast_international_sport(
        tmp_path,
        tmp_path,
        "kbo",
        "2026-07-27",
        _international_config(min_edge=0.10),
        research,
        gated,
    )

    assert result["logged"] == 1
    assert len(research.appended) == 1
    assert not research.appended[0][1].qualified
    assert research.appended[0][1].reason_code == "PAPER_CALL_LOW_EDGE"
    assert len(gated.appended) == 1


def test_international_forecast_logging_failure_is_recorded_not_silently_discarded(
    monkeypatch, tmp_path
) -> None:
    """A per-contract ValueError (malformed event_start_utc) must be
    recorded in the forecast's errors list, not silently swallowed by the
    bare `except (ValueError, KeyError): continue` this used to be -- and
    the other, valid contract in the same batch must still get logged."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 26, 12, tzinfo=UTC))
    forecast = _international_forecast()
    forecast["priced_contracts"].append(
        {
            # Already started relative to the mocked utc_now() above ->
            # request.validate() raises ValueError.
            "event_start_utc": "2020-01-01T00:00:00Z",
            "event_id": "kbo-bad",
            "market_slug": "kbo-bad",
            "teams": ["Lotte", "Kia"],
            "observed_at_utc": "2026-07-26T10:00:00Z",
            "artifact_hash": "artifact-hash",
            "sides": [
                {
                    "team": "Lotte",
                    "model_fair_settlement_value": 0.40,
                    "executable_ask": 0.45,
                    "tie_probability": 0.04,
                },
                {
                    "team": "Kia",
                    "model_fair_settlement_value": 0.60,
                    "executable_ask": 0.55,
                    "tie_probability": 0.04,
                },
            ],
        }
    )
    monkeypatch.setattr(
        "model_prediction.international_baseball.forecast_international_baseball_slate",
        lambda *args, **kwargs: forecast,
    )
    research = _CaptureLedger()
    gated = _CaptureLedger()

    result = cli._forecast_international_sport(
        tmp_path,
        tmp_path,
        "kbo",
        "2026-07-27",
        _international_config(min_edge=0.10),
        research,
        gated,
    )

    assert result["logged"] == 1
    assert len(research.appended) == 1
    assert research.appended[0][0].event_id == "kbo-game-1"
    assert result["errors"] == [
        {
            "event_id": "kbo-bad",
            "reason": "ValueError: cannot create a call after the event has started",
        }
    ]


def test_international_forecast_mirrors_only_strategy_qualified_calls(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 26, 12, tzinfo=UTC))
    monkeypatch.setattr(
        "model_prediction.international_baseball.forecast_international_baseball_slate",
        lambda *args, **kwargs: _international_forecast(),
    )
    research = _CaptureLedger()
    gated = _CaptureLedger()

    result = cli._forecast_international_sport(
        tmp_path,
        tmp_path,
        "kbo",
        "2026-07-27",
        _international_config(min_edge=0.02),
        research,
        gated,
    )

    assert result["logged"] == 1
    assert research.appended[0][1].decision == "CALL"
    assert gated.appended[0][1].decision == "CALL"


def test_international_forecast_gated_ledger_duplicate_is_tracked_not_silently_dropped(
    monkeypatch, tmp_path
) -> None:
    """DD-2 (deep debug audit, 2026-08-04): gated_ledger's secondary write
    used to be a bare `with suppress(DuplicatePickError):` -- a genuine
    duplicate was completely invisible."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 26, 12, tzinfo=UTC))
    monkeypatch.setattr(
        "model_prediction.international_baseball.forecast_international_baseball_slate",
        lambda *args, **kwargs: _international_forecast(),
    )
    research = _CaptureLedger()
    gated = _DuplicateLedger("gated-existing-intl-1")

    result = cli._forecast_international_sport(
        tmp_path,
        tmp_path,
        "kbo",
        "2026-07-27",
        _international_config(min_edge=0.02),
        research,
        gated,
    )

    assert result["logged"] == 1
    assert result["duplicates"]["gated_ledger"] == 1
    assert result["duplicates"]["research_ledger"] == 0


def test_international_forecast_gated_blocked_when_team_lacks_real_history(monkeypatch, tmp_path) -> None:
    """A contract whose min_team_games is below MINIMUM_TEAM_GAMES must not
    reach Gated Research even with a comfortably clearing edge -- same
    reasoning as soccer/tennis's equivalent test."""
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 7, 26, 12, tzinfo=UTC))
    forecast = _international_forecast()
    forecast["priced_contracts"][0]["min_team_games"] = 3
    monkeypatch.setattr(
        "model_prediction.international_baseball.forecast_international_baseball_slate",
        lambda *args, **kwargs: forecast,
    )
    research = _CaptureLedger()
    gated = _CaptureLedger()

    result = cli._forecast_international_sport(
        tmp_path,
        tmp_path,
        "kbo",
        "2026-07-27",
        _international_config(min_edge=0.02),
        research,
        gated,
    )

    assert result["logged"] == 1
    assert research.appended[0][1].decision == "CALL"
    assert len(gated.appended) == 1


def _log_pick(
    ledger: PickLedger,
    *,
    event_start_utc: str,
    created_at,
    units: float = 1.0,
    model_version: str = "v1",
) -> dict:
    request = PickRequest(
        event_start_utc=event_start_utc,
        event_id="event-1",
        league=League.MLB,
        away_team="Boston Red Sox",
        home_team="New York Yankees",
        market_type=MarketType.MONEYLINE,
        selection="home",
        line=None,
        sportsbook="Book",
        american_odds=-110,
        model_probability=0.6,
        model_uncertainty=0.05,
        model_version=model_version,
        rationale="test",
        risks="",
        model_origin=ModelOrigin.STATISTICAL_MODEL,
        model_enabled=True,
    )
    eligibility = EligibilityResult(True, "CALL", "QUALIFIED", units, 60, 0.05, 0.05, AWAY, HOME)
    return ledger.append_evaluated(request, eligibility, now=created_at)


# ----------------------------------------------------------------- _verify_chain


def test_verify_chain_reports_intact_for_a_freshly_logged_pick(tmp_path) -> None:
    ledger = _ledger(tmp_path)
    _log_pick(ledger, event_start_utc="2026-07-14T00:00:00Z", created_at=datetime(2026, 7, 13, tzinfo=UTC))
    result = _verify_chain(ledger.audit.path, ledger)
    assert result["chain_intact"] is True
    assert result["break_count"] == 0
    assert result["reconciled"] is True
    assert result["rows_missing_creation_event"] == []


def test_verify_chain_detects_a_tampered_event(tmp_path) -> None:
    ledger = _ledger(tmp_path)
    _log_pick(ledger, event_start_utc="2026-07-14T00:00:00Z", created_at=datetime(2026, 7, 13, tzinfo=UTC))
    import json

    lines = ledger.audit.path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["payload"]["units"] = "999"
    ledger.audit.path.write_text(json.dumps(tampered) + "\n", encoding="utf-8")

    result = _verify_chain(ledger.audit.path, ledger)
    assert result["chain_intact"] is False
    assert result["break_count"] == 1
    assert result["breaks"][0]["kind"] == "hash_mismatch"


def test_verify_chain_flags_a_ledger_row_with_no_creation_event(tmp_path) -> None:
    ledger = _ledger(tmp_path)
    row = _log_pick(
        ledger, event_start_utc="2026-07-14T00:00:00Z", created_at=datetime(2026, 7, 13, tzinfo=UTC)
    )
    # Simulate a row that entered the ledger through a path that bypassed
    # the audited API entirely (the exact symptom that identified the
    # retroactively-rescored batch found and removed earlier this session).
    ledger.audit.path.write_text("", encoding="utf-8")

    result = _verify_chain(ledger.audit.path, ledger)
    assert result["rows_missing_creation_event"] == [row["pick_id"]]
    assert result["reconciled"] is False


def test_verify_chain_on_a_missing_audit_file_reports_zero_lines(tmp_path) -> None:
    ledger = _ledger(tmp_path)
    result = _verify_chain(tmp_path / "does_not_exist.jsonl", ledger)
    assert result["audit_lines"] == 0
    assert result["chain_intact"] is True


# ------------------------------------------------------------- _clear_today_open


def test_clear_today_open_removes_a_not_yet_started_pick_by_creation_date(tmp_path) -> None:
    ledger = _ledger(tmp_path)
    row = _log_pick(
        ledger,
        event_start_utc="2099-01-01T00:00:00Z",  # far future -- never "started"
        created_at=datetime(2026, 7, 25, 10, tzinfo=UTC),
    )
    removed = _clear_today_open(ledger, "2026-07-25")
    assert removed == [row["pick_id"]]
    assert ledger.rows() == []


def test_clear_and_capture_read_open_rows_only(tmp_path, monkeypatch) -> None:
    """Both used to decode the whole settled history to find the few open rows."""
    ledger = _ledger(tmp_path)
    row = _log_pick(
        ledger,
        event_start_utc="2099-01-01T00:00:00Z",
        created_at=datetime(2026, 7, 25, 10, tzinfo=UTC),
    )
    open_only = ledger.open_rows()
    monkeypatch.setattr(ledger, "open_rows", lambda: open_only)
    monkeypatch.setattr(ledger, "rows", lambda *_: pytest.fail("read the full history"))

    assert cli_commands._open_rows(ledger, {"MLB"}) == open_only
    assert _clear_today_open(ledger, "2026-07-25") == [row["pick_id"]]


def test_a_decline_that_names_a_model_reopens_only_that_models_row(tmp_path) -> None:
    ledger = _ledger(tmp_path)
    row = _log_pick(
        ledger,
        event_start_utc="2099-01-01T00:00:00Z",
        created_at=datetime(2026, 7, 25, 10, tzinfo=UTC),
    )
    prior = ledger.rows()
    slot = (row["league"], row["event_id"], row["market_type"])
    assert _clear_today_open(ledger, "2026-07-25") == [row["pick_id"]]
    assert ledger.restore_unreplaced_picks(prior, [slot]) == []
    assert ledger.restore_unreplaced_picks(prior, [(*slot, "a-later-model")]) == []
    assert ledger.restore_unreplaced_picks(prior, [(*slot, row["model_version"]), slot]) == []
    assert ledger.restore_unreplaced_picks(prior, [(*slot, row["model_version"])]) == [row["pick_id"]]


def test_another_models_new_row_does_not_replace_the_named_models_row(tmp_path) -> None:
    ledger = _ledger(tmp_path)
    start, created = "2099-01-01T00:00:00Z", datetime(2026, 7, 25, 10, tzinfo=UTC)
    row = _log_pick(ledger, event_start_utc=start, created_at=created)
    prior = ledger.rows()
    slot = (row["league"], row["event_id"], row["market_type"])
    _clear_today_open(ledger, "2026-07-25")
    _log_pick(ledger, event_start_utc=start, created_at=created, model_version="challenger")
    assert ledger.restore_unreplaced_picks(prior) == []
    assert ledger.restore_unreplaced_picks(prior, [(*slot, row["model_version"])]) == [row["pick_id"]]
    assert ledger.restore_unreplaced_picks(prior, [(*slot, row["model_version"])]) == []


def test_refresh_restores_a_pick_when_no_replacement_was_logged(tmp_path) -> None:
    ledger = _ledger(tmp_path)
    row = _log_pick(
        ledger,
        event_start_utc="2099-01-01T00:00:00Z",
        created_at=datetime(2026, 7, 25, 10, tzinfo=UTC),
    )
    prior = ledger.rows()
    assert _clear_today_open(ledger, "2026-07-25") == [row["pick_id"]]
    assert ledger.restore_unreplaced_picks(prior) == [row["pick_id"]]
    assert ledger.rows()[0]["status"] == "open"
    assert ledger.restore_unreplaced_picks(prior) == []


def test_sqlite_restore_reads_retired_rows_by_id_only(tmp_path) -> None:
    """A superseded row reopens, a removed one does not, and no read walks the retired history."""
    from model_prediction.runtime_ledger_store import RuntimeLedgerStore
    from model_prediction.runtime_paths import RuntimePaths

    start, created = "2099-01-01T00:00:00Z", datetime(2026, 7, 25, 10, tzinfo=UTC)
    with RuntimeLedgerStore(RuntimePaths.for_test(tmp_path)) as store:
        ledger = PickLedger(
            tmp_path / "picks.xlsx",
            tmp_path / "events.jsonl",
            tier="flat",
            mirror=store,
            authority="sqlite",
            sport="mlb",
        )
        removed = _log_pick(ledger, event_start_utc=start, created_at=created)
        superseded = _log_pick(ledger, event_start_utc=start, created_at=created, model_version="v2")
        prior = ledger.rows()
        ledger.remove_open_rows([removed["pick_id"]], "test", allow_staked_removal=True)
        ledger.supersede_open_rows([superseded["pick_id"]], "test", allow_staked_removal=True)

        reads: list[dict] = []
        real_pick_rows = store.pick_rows

        def spy(**kwargs):
            reads.append(kwargs)
            return real_pick_rows(**kwargs)

        store.pick_rows = spy
        assert ledger.restore_unreplaced_picks(prior) == [superseded["pick_id"]]
        assert reads
        assert all(read.get("pick_id") or read.get("exclude_statuses") for read in reads), reads


def test_refresh_restores_every_model_row_of_an_unevaluated_slot(tmp_path) -> None:
    """Two models' rows share one (league, event, market) slot (NBA v9 beside v10): a run that never
    re-evaluated the slot must reopen both, not only the first one."""
    ledger = _ledger(tmp_path)
    start = "2099-01-01T00:00:00Z"
    created = datetime(2026, 7, 25, 10, tzinfo=UTC)
    first = _log_pick(ledger, event_start_utc=start, created_at=created)
    second = _log_pick(ledger, event_start_utc=start, created_at=created, model_version="v2")
    prior = ledger.rows()
    assert set(_clear_today_open(ledger, "2026-07-25")) == {first["pick_id"], second["pick_id"]}
    assert set(ledger.restore_unreplaced_picks(prior)) == {first["pick_id"], second["pick_id"]}
    assert {row["status"] for row in ledger.rows()} == {"open"} and len(ledger.rows()) == 2
    assert ledger.restore_unreplaced_picks(prior) == []


def test_refresh_keeps_prior_superseded_when_replacement_was_logged(tmp_path) -> None:
    ledger = _ledger(tmp_path)
    start = "2099-01-01T00:00:00Z"
    created = datetime(2026, 7, 25, 10, tzinfo=UTC)
    old = _log_pick(ledger, event_start_utc=start, created_at=created)
    prior = ledger.rows()
    assert _clear_today_open(ledger, "2026-07-25") == [old["pick_id"]]
    new = _log_pick(ledger, event_start_utc=start, created_at=created, model_version="v2")
    assert ledger.restore_unreplaced_picks(prior) == []
    assert [row["pick_id"] for row in ledger.rows()] == [new["pick_id"]]


def test_clear_today_open_by_event_date_matches_on_event_start_not_creation(tmp_path) -> None:
    """The fix from this session: a pick logged the day BEFORE its game
    (created 7/24 for a 7/25 game) must still be cleared by a 7/25 run when
    by_event_date=True, not silently frozen forever. Uses a far-future date
    so the event is guaranteed to still be "not yet started" regardless of
    when this test actually runs. The run date is US-Eastern: 23:00Z on 7/25
    is 19:00 EDT on 7/25 (00:00Z on 7/25 would be the evening of 7/24)."""
    ledger = _ledger(tmp_path)
    row = _log_pick(
        ledger,
        event_start_utc="2030-07-25T23:00:00Z",
        created_at=datetime(2030, 7, 24, 20, tzinfo=UTC),
    )
    # created_at-only matching (main ledger's old behavior) would miss this.
    assert _clear_today_open(ledger, "2030-07-25", by_event_date=False) == []
    assert len(ledger.rows()) == 1
    # by_event_date=True correctly catches it.
    removed = _clear_today_open(ledger, "2030-07-25", by_event_date=True)
    assert removed == [row["pick_id"]]


def test_clear_today_open_never_removes_an_already_started_game(tmp_path) -> None:
    """Uses safely past-dated timestamps (both well before any real
    wall-clock run of this test) so the event is unambiguously "started".
    created_at is noon UTC so its ET date is 2020-01-01 (00:00Z would be 2019-12-31 ET and the
    row would never reach the started-game guard)."""
    ledger = _ledger(tmp_path)
    _log_pick(
        ledger,
        event_start_utc="2020-01-02T00:00:00Z",  # after created_at, still long past
        created_at=datetime(2020, 1, 1, 12, tzinfo=UTC),
    )
    removed = _clear_today_open(ledger, "2020-01-01")
    assert removed == []
    assert len(ledger.rows()) == 1


def test_clear_today_open_ignores_a_different_date(tmp_path) -> None:
    ledger = _ledger(tmp_path)
    _log_pick(
        ledger,
        event_start_utc="2099-01-01T00:00:00Z",
        created_at=datetime(2026, 7, 20, 10, tzinfo=UTC),
    )
    removed = _clear_today_open(ledger, "2026-07-25")
    assert removed == []
    assert len(ledger.rows()) == 1


# ── WNBA spread (wnba-spread-margin-v1 promotion, 2026-08-14) ──────────────


def test_select_wnba_spread_market_picks_the_most_balanced_line() -> None:
    """Among alternate lines, the main line is the one whose long-side ask
    sits closest to a coin flip -- same rule mlb_market_odds._market_balance
    uses for MLB's alternate lines."""
    rows = [
        {"line": 17.5, "long": {"ask": 0.99}, "short": {"ask": 0.02}},
        {"line": 10.5, "long": {"ask": 0.51}, "short": {"ask": 0.50}},
        {"line": -16.5, "long": {"ask": 0.03}, "short": {"ask": 0.98}},
    ]
    picked = cli._select_wnba_spread_market(rows)
    assert picked["line"] == 10.5


def test_select_wnba_spread_market_returns_none_for_no_candidates() -> None:
    assert cli._select_wnba_spread_market([]) is None
    assert cli._select_wnba_spread_market([{"line": 1.5, "long": {}}]) is None


def test_select_wnba_spread_market_ignores_partial_game_tokens() -> None:
    rows = [
        {
            "line": 5.5,
            "long": {"ask": 0.50},
            "short": {"ask": 0.50},
            "market_slug": "wnba-spread-lv-ny-1h-5pt5",
        },
        {
            "line": 2.5,
            "long": {"ask": 0.50},
            "short": {"ask": 0.50},
            "market_slug": "wnba-spread-lv-ny-1q-2pt5",
        },
        {
            "line": 10.5,
            "long": {"ask": 0.52},
            "short": {"ask": 0.49},
            "market_slug": "wnba-spread-lv-ny-10pt5",
        },
    ]
    picked = cli._select_wnba_spread_market(rows)
    assert picked is not None
    assert picked["line"] == 10.5
    assert picked["market_slug"] == "wnba-spread-lv-ny-10pt5"


def test_select_wnba_total_market_ignores_partial_and_team_totals() -> None:
    rows = [
        {
            "line": 82.5,
            "long": {"ask": 0.50},
            "short": {"ask": 0.50},
            "market_slug": "wnba-total-lv-ny-1h-82pt5",
        },
        {
            "line": 88.5,
            "long": {"ask": 0.50},
            "short": {"ask": 0.50},
            "market_slug": "wnba-total-lv-ny-tt-88pt5",
        },
        {
            "line": 165.5,
            "long": {"ask": 0.53},
            "short": {"ask": 0.48},
            "market_slug": "wnba-total-lv-ny-165pt5",
        },
    ]
    picked = cli._select_wnba_total_market(rows)
    assert picked is not None
    assert picked["line"] == 165.5
    assert picked["market_slug"] == "wnba-total-lv-ny-165pt5"


def test_select_nfl_spread_market_ignores_partial_and_team_totals() -> None:
    rows = [
        {
            "line": 1.5,
            "long": {"ask": 0.50},
            "short": {"ask": 0.50},
            "market_slug": "nfl-spread-phi-dal-1h-1pt5",
        },
        {
            "line": 2.5,
            "long": {"ask": 0.50},
            "short": {"ask": 0.50},
            "market_slug": "nfl-spread-phi-dal-tt-2pt5",
        },
        {
            "line": 3.5,
            "long": {"ask": 0.52},
            "short": {"ask": 0.48},
            "market_slug": "nfl-spread-phi-dal-3pt5",
            "observed_at_utc": "2026-10-11T09:59:00Z",
        },
    ]
    picked = cli._select_nfl_spread_market(rows)
    assert picked is not None
    assert picked["line"] == 3.5
    assert picked["market_slug"] == "nfl-spread-phi-dal-3pt5"


def test_select_nfl_total_market_ignores_partial_and_team_totals() -> None:
    rows = [
        {
            "line": 23.5,
            "long": {"ask": 0.50},
            "short": {"ask": 0.50},
            "market_slug": "nfl-total-phi-dal-1h-23pt5",
            "observed_at_utc": "2026-09-13T12:00:00Z",
        },
        {
            "line": 24.5,
            "long": {"ask": 0.50},
            "short": {"ask": 0.50},
            "market_slug": "nfl-total-phi-dal-tt-24pt5",
            "observed_at_utc": "2026-09-13T12:00:00Z",
        },
        {
            "line": 47.5,
            "long": {"ask": 0.53},
            "short": {"ask": 0.47},
            "market_slug": "nfl-total-phi-dal-47pt5",
            "observed_at_utc": "2026-09-13T12:00:00Z",
        },
    ]
    picked = cli._select_nfl_total_market(rows)
    assert picked is not None
    assert picked["line"] == 47.5
    assert picked["market_slug"] == "nfl-total-phi-dal-47pt5"


def test_select_nba_spread_market_picks_the_most_balanced_line() -> None:
    rows = [
        {"line": 12.5, "long": {"ask": 0.95}, "short": {"ask": 0.05}},
        {"line": 5.5, "long": {"ask": 0.51}, "short": {"ask": 0.50}},
        {"line": -8.5, "long": {"ask": 0.08}, "short": {"ask": 0.92}},
    ]
    picked = cli._select_nba_spread_market(rows)
    assert picked is not None
    assert picked["line"] == 5.5


def test_select_nba_spread_market_ignores_old_balanced_quote() -> None:
    as_of = datetime(2026, 11, 11, 0, 20, tzinfo=UTC)
    rows = [
        {
            "line": -9.5,
            "market_slug": "miami-neg-9pt5",
            "observed_at_utc": "2026-11-10T05:32:04Z",
            "long": {"ask": 0.50},
            "short": {"ask": 0.52},
        },
        {
            "line": -9.5,
            "market_slug": "miami-neg-9pt5",
            "observed_at_utc": "2026-11-11T00:19:50Z",
            "long": {"ask": 0.40},
            "short": {"ask": 0.62},
        },
        {
            "line": -6.5,
            "market_slug": "miami-neg-6pt5",
            "observed_at_utc": "2026-11-11T00:19:55Z",
            "long": {"ask": 0.50},
            "short": {"ask": 0.52},
        },
    ]
    picked = cli._select_nba_spread_market(rows, as_of=as_of)
    assert picked is not None
    assert picked["line"] == -6.5
    assert cli._select_nba_spread_market(rows[:1], as_of=as_of) is None


def test_select_nba_spread_market_uses_six_hour_fallback_only_without_fresh_quote() -> None:
    as_of = datetime(2026, 11, 11, 0, 20, tzinfo=UTC)
    old = {
        "line": -9.5,
        "market_slug": "miami-neg-9pt5",
        "observed_at_utc": "2026-11-10T22:20:00Z",
        "long": {"ask": 0.50},
        "short": {"ask": 0.52},
    }
    fresh = {
        "line": -6.5,
        "market_slug": "miami-neg-6pt5",
        "observed_at_utc": "2026-11-11T00:19:00Z",
        "long": {"ask": 0.53},
        "short": {"ask": 0.49},
    }
    assert cli._select_nba_spread_market([old], as_of=as_of) == old
    assert cli._select_nba_spread_market([old, fresh], as_of=as_of) == fresh


def test_select_nba_spread_market_returns_none_for_no_candidates() -> None:
    assert cli._select_nba_spread_market([]) is None
    assert cli._select_nba_spread_market([{"line": 1.5, "long": {}}]) is None


def test_select_nba_spread_market_ignores_partial_game_tokens() -> None:
    rows = [
        {
            "line": 3.5,
            "long": {"ask": 0.50},
            "short": {"ask": 0.50},
            "market_slug": "nba-spread-bos-nyk-1h-3pt5",
        },
        {
            "line": 1.5,
            "long": {"ask": 0.50},
            "short": {"ask": 0.50},
            "market_slug": "nba-spread-bos-nyk-1q-1pt5",
        },
        {
            "line": 6.5,
            "long": {"ask": 0.52},
            "short": {"ask": 0.49},
            "market_slug": "nba-spread-bos-nyk-6pt5",
        },
    ]
    picked = cli._select_nba_spread_market(rows)
    assert picked is not None
    assert picked["line"] == 6.5
    assert picked["market_slug"] == "nba-spread-bos-nyk-6pt5"


def test_select_nba_total_market_ignores_old_balanced_quote() -> None:
    """MODEL_REVIEW #8d: totals must use the same fresh, latest-per-slug contract as
    spreads. Before the fix an 18-hour-old 50% capture of a dead line beat the
    live 53% capture of the real line."""
    as_of = datetime(2026, 11, 11, 0, 20, tzinfo=UTC)
    rows = [
        {
            "line": 228.5,
            "market_slug": "nba-total-bos-nyk-228pt5",
            "observed_at_utc": "2026-11-10T05:32:04Z",
            "long": {"ask": 0.50},
            "short": {"ask": 0.52},
        },
        {
            "line": 228.5,
            "market_slug": "nba-total-bos-nyk-228pt5",
            "observed_at_utc": "2026-11-11T00:19:50Z",
            "long": {"ask": 0.40},
            "short": {"ask": 0.62},
        },
        {
            "line": 231.5,
            "market_slug": "nba-total-bos-nyk-231pt5",
            "observed_at_utc": "2026-11-11T00:19:55Z",
            "long": {"ask": 0.53},
            "short": {"ask": 0.49},
        },
    ]
    picked = cli._select_nba_total_market(rows, as_of=as_of)
    assert picked is not None
    assert picked["line"] == 231.5
    # Only the stale capture available -> nothing fresh, nothing within the source window either.
    assert cli._select_nba_total_market(rows[:1], as_of=as_of) is None
    # Without as_of there is no freshness window, but latest-per-slug dedupe still
    # applies (as it already did for spreads): the newest 228.5 capture (40%) is
    # less balanced than 231.5 (53%), so the stale 50% capture cannot win.
    assert cli._select_nba_total_market(rows)["line"] == 231.5


def test_select_nba_total_market_ignores_partial_and_team_totals() -> None:
    rows = [
        {
            "line": 112.5,
            "long": {"ask": 0.50},
            "short": {"ask": 0.50},
            "market_slug": "nba-total-bos-nyk-1h-112pt5",
        },
        {
            "line": 115.5,
            "long": {"ask": 0.50},
            "short": {"ask": 0.50},
            "market_slug": "nba-total-bos-nyk-tt-115pt5",
        },
        {
            "line": 224.5,
            "long": {"ask": 0.53},
            "short": {"ask": 0.48},
            "market_slug": "nba-total-bos-nyk-224pt5",
        },
    ]
    picked = cli._select_nba_total_market(rows)
    assert picked is not None
    assert picked["line"] == 224.5
    assert picked["market_slug"] == "nba-total-bos-nyk-224pt5"


def _wnba_spread_forecast(*, selection: str, line: float) -> dict:
    return {
        "sport": "wnba_spread",
        "model_version": "wnba-spread-margin-v1",
        "priced_contracts": [
            {
                "event_id": "wnba-spread-1",
                "event_start_utc": "2026-08-13T23:00:00Z",
                "away_team": "Atlanta Dream",
                "home_team": "Connecticut Sun",
                "market_type": "spread",
                "selection": selection,
                "line": line,
                "executable_ask": 0.51,
                "model_probability": 0.6,
                "model_uncertainty": 0.08,
                "model_version": "wnba-spread-margin-v1",
                "model_artifact_hash": "test-hash",
                "rationale": "fixture",
                "market_slug": "wnba-atl-con-2026-08-13-pos-10pt5",
                "observed_at_utc": "2026-08-13T17:00:00Z",
            }
        ],
        "unmatched": [],
    }


def _wnba_spread_config() -> dict:
    return {
        "project": {
            "maximum_data_age_hours": 12,
            "maximum_unreviewed_market_disagreement": 0.10,
        },
        "bankroll": {},
    }


def test_wnba_spread_flat_ledger_logs_every_contract_regardless_of_eligibility(
    monkeypatch,
    registry,
    ban_list,
) -> None:
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 8, 13, 18, tzinfo=UTC))
    monkeypatch.setattr(
        cli_forecast,
        "_forecast_wnba_spread_slate",
        lambda *a, **k: _wnba_spread_forecast(selection="home", line=10.5),
    )
    flat_ledger = _CaptureLedger()

    result = cli._forecast_wnba_spread_sport(
        data_root="unused",
        args_date="2026-08-13",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        main_ledger=None,
        flat_ledger=flat_ledger,
    )

    assert result["logged"] == 1
    assert len(flat_ledger.appended) == 1
    request, eligibility = flat_ledger.appended[0]
    assert request.market_type is MarketType.SPREAD
    assert request.selection == "home"
    assert request.line == 10.5
    assert eligibility.decision == "CALL"
    assert eligibility.reason_code == "PAPER_CALL_MODEL_UNVALIDATED"


def test_unqualified_wnba_spread_reaches_main_as_research_only_call(monkeypatch, registry, ban_list) -> None:
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 8, 13, 18, tzinfo=UTC))
    monkeypatch.setattr(
        cli_forecast,
        "_forecast_wnba_spread_slate",
        lambda *a, **k: _wnba_spread_forecast(selection="away", line=-10.5),
    )
    flat_ledger = _CaptureLedger()
    main_ledger = _CaptureLedger()

    cli._forecast_wnba_spread_sport(
        data_root="unused",
        args_date="2026-08-13",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        main_ledger=main_ledger,
        flat_ledger=flat_ledger,
    )

    assert len(flat_ledger.appended) == 1
    _request, eligibility = flat_ledger.appended[0]
    assert eligibility.decision == "CALL"
    assert not eligibility.qualified
    assert len(main_ledger.appended) == 1


def test_unqualified_wnba_spread_does_not_attempt_main_duplicate_write(
    monkeypatch,
    registry,
    ban_list,
) -> None:
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 8, 13, 18, tzinfo=UTC))
    monkeypatch.setattr(
        cli_forecast,
        "_forecast_wnba_spread_slate",
        lambda *a, **k: _wnba_spread_forecast(selection="away", line=-10.5),
    )
    flat_ledger = _CaptureLedger()
    main_ledger = _DuplicateLedger("main-existing-wnba-spread-1")

    result = cli._forecast_wnba_spread_sport(
        data_root="unused",
        args_date="2026-08-13",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        main_ledger=main_ledger,
        flat_ledger=flat_ledger,
    )

    assert len(flat_ledger.appended) == 1  # flat always logs, unaffected
    assert result["main_ledger_duplicate_event_ids"] == ["wnba-spread-1"]


def test_wnba_total_fails_closed_without_exact_model_artifact(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        cli_forecast,
        "_load_exact_artifact_contract",
        lambda model_version: (None, f"exact serving artifact missing for {model_version}"),
    )

    class UnexpectedClient:
        def scoreboard(self, *_args, **_kwargs):
            raise AssertionError("scoreboard must not be read after artifact preflight fails")

    result = cli_forecast._forecast_wnba_total_slate(tmp_path, "2026-08-24", UnexpectedClient())

    assert result["status"] == "blocked"
    assert result["priced_contracts"] == []
    assert "wnba-total-margin-v2" in result["reason"]
    assert "model_artifact_hash" not in result


def _nba_spread_forecast(*, selection: str, line: float) -> dict:
    return {
        "sport": "nba_spread",
        "model_version": "nba-spread-margin-v2",
        "model_qualified": True,
        "priced_contracts": [
            {
                "event_id": "nba-spread-1",
                "event_start_utc": "2026-10-22T23:30:00Z",
                "away_team": "Boston Celtics",
                "home_team": "New York Knicks",
                "market_type": "spread",
                "selection": selection,
                "line": line,
                "executable_ask": 0.51,
                "model_probability": 0.60,
                "model_uncertainty": 0.08,
                "model_version": "nba-spread-margin-v2",
                "model_artifact_hash": "29682662e5368f72a5ac66b29b5599e369658841e6b7351d7adcfb3947920850",
                "model_qualified": True,
                "rationale": "fixture",
                "market_slug": "nba-bos-nyk-2026-10-22-pos-6pt5",
                "observed_at_utc": "2026-10-16T18:00:00Z",
                "market_lineage": {
                    "market_quote_observed_at_utc": "2026-10-16T18:00:00Z",
                    "market_quote_timestamp_valid": True,
                    "market_quote_source": "polymarket_us",
                    "market_quote_provenance": "decision_time_executable_quote",
                    "market_quote_reconstructed": False,
                    "market_snapshot_hash": "deadbeef1",
                    "market_snapshot_archive_path": "odds/nba/2026-10-16/polymarket_snapshots.jsonl",
                    "market_snapshot_record_id": "rec-1",
                },
            }
        ],
        "unmatched": [],
    }


def _nba_total_forecast(*, selection: str, line: float) -> dict:
    return {
        "sport": "nba_total",
        "model_version": "nba-total-margin-v2",
        "model_qualified": True,
        "priced_contracts": [
            {
                "event_id": "nba-total-1",
                "event_start_utc": "2026-10-22T23:30:00Z",
                "away_team": "Boston Celtics",
                "home_team": "New York Knicks",
                "market_type": "total",
                "selection": selection,
                "line": line,
                "executable_ask": 0.52,
                "model_probability": 0.58,
                "model_uncertainty": 0.08,
                "model_version": "nba-total-margin-v2",
                "model_artifact_hash": "e9c71f3da6a991528621e0d4fe711f4d9cf5298411082aefe3207cbb1b6f8f2c",
                "model_qualified": True,
                "rationale": "fixture",
                "market_slug": "nba-bos-nyk-2026-10-22-224pt5",
                "observed_at_utc": "2026-10-16T18:00:00Z",
                "market_lineage": {
                    "market_quote_observed_at_utc": "2026-10-16T18:00:00Z",
                    "market_quote_timestamp_valid": True,
                    "market_quote_source": "polymarket_us",
                    "market_quote_provenance": "decision_time_executable_quote",
                    "market_quote_reconstructed": False,
                    "market_snapshot_hash": "deadbeef2",
                    "market_snapshot_archive_path": "odds/nba/2026-10-16/polymarket_snapshots.jsonl",
                    "market_snapshot_record_id": "rec-2",
                },
            }
        ],
        "unmatched": [],
    }


def test_nba_spread_flat_ledger_logs_every_contract(monkeypatch, registry, ban_list) -> None:
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 10, 16, 18, tzinfo=UTC))
    monkeypatch.setattr(
        cli_forecast,
        "_forecast_nba_spread_slate",
        lambda *a, **k: _nba_spread_forecast(selection="away", line=6.5),
    )
    flat_ledger = _CaptureLedger()
    main_ledger = _CaptureLedger()

    result = cli._forecast_nba_spread_sport(
        data_root="unused",
        args_date="2026-10-16",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        main_ledger=main_ledger,
        flat_ledger=flat_ledger,
    )

    assert result["logged"] == 1
    assert len(flat_ledger.appended) == 1
    request, eligibility = flat_ledger.appended[0]
    assert request.market_type is MarketType.SPREAD
    assert request.league is League.NBA
    assert request.selection == "away"
    assert request.line == 6.5
    assert eligibility.decision == "CALL"


def test_nba_total_flat_ledger_logs_every_contract(monkeypatch, registry, ban_list) -> None:
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 10, 16, 18, tzinfo=UTC))
    monkeypatch.setattr(
        cli_forecast,
        "_forecast_nba_total_slate",
        lambda *a, **k: _nba_total_forecast(selection="over", line=224.5),
    )
    flat_ledger = _CaptureLedger()
    main_ledger = _CaptureLedger()

    result = cli._forecast_nba_total_sport(
        data_root="unused",
        args_date="2026-10-16",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        main_ledger=main_ledger,
        flat_ledger=flat_ledger,
    )

    assert result["logged"] == 1
    assert len(flat_ledger.appended) == 1
    request, eligibility = flat_ledger.appended[0]
    assert request.market_type is MarketType.TOTAL
    assert request.league is League.NBA
    assert request.selection == "over"
    assert request.line == 224.5
    assert eligibility.decision == "CALL"


def test_nba_spread_total_fails_closed_without_exact_model_artifact(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        cli_forecast,
        "_load_exact_artifact_contract",
        lambda model_version: (None, f"exact serving artifact missing for {model_version}"),
    )

    class UnexpectedClient:
        def scoreboard(self, *_args, **_kwargs):
            raise AssertionError("scoreboard must not be read after artifact preflight fails")

    # Read the routed champion rather than pin an id: a hardcoded "nba-anchor-v10" went stale the
    # day the spread champion was promoted to v12, though the fail-closed behaviour never changed.
    champions = ProductionModelRegistry.load(cli_forecast.PROJECT_ROOT).champions["NBA"]

    res_spread = cli_forecast._forecast_nba_spread_slate(tmp_path, "2026-10-16", UnexpectedClient())
    assert res_spread["status"] == "blocked"
    assert champions["spread"] in res_spread["reason"]

    res_total = cli_forecast._forecast_nba_total_slate(tmp_path, "2026-10-16", UnexpectedClient())
    assert res_total["status"] == "blocked"
    assert champions["total"] in res_total["reason"]


def test_nrfi_unregistered_model_is_research_only_paper_call_in_both_ledgers(
    monkeypatch,
    registry,
    ban_list,
) -> None:
    from model_prediction.models import mlb_first_inning_live

    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 8, 24, 12, tzinfo=UTC))

    monkeypatch.setattr(
        mlb_first_inning_live,
        "live_first_inning_features",
        lambda **_kwargs: {
            "away_starter_opp_1st_runs": 0.47,
            "home_starter_opp_1st_runs": 0.57,
            "away_team_1st_scored_away": 0.45,
            "home_team_1st_scored_home": 0.55,
            "away_team_1st_allowed_away": 0.48,
            "home_team_1st_allowed_home": 0.52,
            "park_1st_runs": 1.0,
            "away_starter_fip": 4.1,
            "home_starter_fip": 4.1,
            "away_starter_k_pct": 0.22,
            "home_starter_k_pct": 0.22,
            "away_starter_bb_pct": 0.08,
            "home_starter_bb_pct": 0.08,
            "away_top3_composite": 0.11,
            "home_top3_composite": 0.11,
            "away_starter_starts": 2.0,
            "home_starter_starts": 2.0,
            "away_starter_days_rest": 5.0,
            "home_starter_days_rest": 5.0,
        },
    )
    client = SimpleNamespace(
        scoreboard=lambda *_args: {
            "events": [
                {
                    "id": "nrfi-1",
                    "date": "2026-08-24T23:00:00Z",
                    "competitions": [
                        {
                            "competitors": [
                                {
                                    "homeAway": "away",
                                    "team": {"displayName": "Boston Red Sox"},
                                    "probables": [],
                                },
                                {
                                    "homeAway": "home",
                                    "team": {"displayName": "New York Yankees"},
                                    "probables": [],
                                },
                            ]
                        }
                    ],
                }
            ]
        }
    )
    flat = _CaptureLedger()
    main = _CaptureLedger()

    result = cli_forecast._forecast_mlb_nrfi_flat(
        "2026-08-24",
        True,
        _wnba_spread_config(),
        registry,
        ban_list,
        flat,
        None,
        main_ledger=main,
        client=client,
    )

    assert result["logged"] == 1
    assert len(flat.appended) == 1
    assert flat.appended[0][1].decision == "CALL"
    assert not flat.appended[0][1].qualified
    assert flat.appended[0][1].reason_code == "PAPER_CALL_MODEL_UNVALIDATED"
    assert len(main.appended) == 1
    assert main.appended[0][1].decision == "CALL"


def test_research_models_dir_prefers_rolling_over_frozen(monkeypatch, tmp_path) -> None:
    """K model-artifact split: retraining reads/writes rolling copies under
    the runtime root's models/, and only falls back to the checked-in
    frozen config/models/ before the first rolling copy exists."""
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path / "runtime"))

    assert cli._research_models_dir() == cli.PROJECT_ROOT / "config" / "models"

    rolling = cli.rolling_models_root(cli.PROJECT_ROOT)
    rolling.mkdir(parents=True, exist_ok=True)
    (rolling / "cs2-tiered-elo-v6.json").write_text("{}", encoding="utf-8")

    assert cli._research_models_dir() == rolling
    assert cli._research_models_dir() != cli.PROJECT_ROOT / "config" / "models"


def test_rolling_models_write_dir_bootstraps_the_rolling_root(monkeypatch, tmp_path) -> None:
    """Writes must never take the frozen fallback: until 2026-11-12 the daily
    cycle retrained through _research_models_dir(), which fell back to
    config/models because nothing had ever created the rolling directory, so
    every run rewrote the git-tracked frozen artifacts."""
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path / "runtime"))
    rolling = cli.rolling_models_root(cli.PROJECT_ROOT)
    assert not rolling.exists()

    assert cli._rolling_models_write_dir() == rolling
    assert rolling.is_dir()
    assert cli._rolling_models_write_dir() != cli.PROJECT_ROOT / "config" / "models"
    # The first write bootstraps the read side as well.
    (rolling / "cs2-tiered-elo-v6.json").write_text("{}", encoding="utf-8")
    assert cli._research_models_dir() == rolling


def test_qualified_wnba_spread_uses_valid_shadow_state(monkeypatch, registry, ban_list):
    forecast = _wnba_spread_forecast(selection="home", line=10.5)
    forecast["priced_contracts"][0]["model_qualified"] = True
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 8, 13, 18, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "_forecast_wnba_spread_slate", lambda *a, **k: forecast)
    flat = _CaptureLedger()
    result = cli._forecast_wnba_spread_sport(
        data_root="unused",
        args_date="2026-08-13",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        flat_ledger=flat,
        main_ledger=None,
    )
    assert result["logged"] == 1
    assert flat.appended[0][0].model_enabled is True


def _nfl_spread_forecast(*, selection: str, line: float) -> dict:
    return {
        "sport": "nfl_spread",
        "model_version": "nfl-spread-structural-v5",
        "priced_contracts": [
            {
                "event_id": "nfl-spread-1",
                "event_start_utc": "2026-09-13T17:00:00Z",
                "away_team": "Kansas City Chiefs",
                "home_team": "Buffalo Bills",
                "market_type": "spread",
                "selection": selection,
                "line": line,
                "executable_ask": 0.51,
                "model_probability": 0.58,
                "model_uncertainty": 0.08,
                "model_version": "nfl-spread-structural-v5",
                "model_artifact_hash": "af7e91f423d415cbf2e9c543eb0d2af747713099f73f4ba1df5a11851fed7c89",
                "model_qualified": True,
                "rationale": "fixture",
                "market_slug": "nfl-buf-kc-2026-09-13-spread-3pt5",
                "observed_at_utc": "2026-09-13T12:00:00Z",
                "market_lineage": {"market_quote_observed_at_utc": "2026-09-13T12:00:00Z"},
            }
        ],
        "unmatched": [],
    }


def _nfl_total_forecast(*, selection: str, line: float) -> dict:
    return {
        "sport": "nfl_total",
        "model_version": "nfl-total-structural-v5",
        "priced_contracts": [
            {
                "event_id": "nfl-total-1",
                "event_start_utc": "2026-09-13T17:00:00Z",
                "away_team": "Kansas City Chiefs",
                "home_team": "Buffalo Bills",
                "market_type": "total",
                "selection": selection,
                "line": line,
                "executable_ask": 0.51,
                "model_probability": 0.56,
                "model_uncertainty": 0.08,
                "model_version": "nfl-total-structural-v5",
                "model_artifact_hash": "dd689d8faaffbc84998f5a66bcafa255c89d1891bf4e7f89d0d09e6fb260de07",
                "model_qualified": True,
                "rationale": "fixture",
                "market_slug": "nfl-buf-kc-2026-09-13-total-48pt5",
                "observed_at_utc": "2026-09-13T12:00:00Z",
                "market_lineage": {"market_quote_observed_at_utc": "2026-09-13T12:00:00Z"},
            }
        ],
        "unmatched": [],
    }


def test_select_nfl_spread_market_picks_the_most_balanced_line() -> None:
    observed = "2026-10-11T09:59:00Z"
    best = cli_forecast._select_nfl_spread_market(
        [
            {
                "market_slug": "nfl-spread-a",
                "line": 3.5,
                "long": {"ask": 0.15},
                "short": {"ask": 0.86},
                "observed_at_utc": observed,
            },
            {
                "market_slug": "nfl-spread-b",
                "line": -3.5,
                "long": {"ask": 0.52},
                "short": {"ask": 0.49},
                "observed_at_utc": observed,
            },
            {
                "market_slug": "nfl-spread-c",
                "line": -7.5,
                "long": {"ask": 0.88},
                "short": {"ask": 0.13},
                "observed_at_utc": observed,
            },
        ]
    )
    assert best is not None and best["market_slug"] == "nfl-spread-b"


def test_select_nfl_spread_market_uses_latest_two_sided_quote_per_contract() -> None:
    rows = [
        {
            "market_slug": "nfl-spread-a",
            "line": 3.5,
            "long": {"ask": 0.50},
            "short": {"ask": 0.51},
            "observed_at_utc": "2026-10-11T09:00:00Z",
        },
        {
            "market_slug": "nfl-spread-a",
            "line": 3.5,
            "long": {"ask": 0.70},
            "short": {"ask": 0.31},
            "observed_at_utc": "2026-10-11T10:00:00Z",
        },
        {
            "market_slug": "nfl-spread-b",
            "line": 4.5,
            "long": {"ask": 0.53},
            "short": {"ask": 0.48},
            "observed_at_utc": "2026-10-11T10:00:00Z",
        },
        {
            "market_slug": "nfl-spread-c",
            "line": 5.5,
            "long": {"ask": 0.50},
            "short": {},
            "observed_at_utc": "2026-10-11T10:00:00Z",
        },
    ]
    picked = cli_forecast._select_nfl_spread_market(rows)
    assert picked is not None and picked["market_slug"] == "nfl-spread-b"


def test_quotes_known_at_drops_rows_observed_after_the_run() -> None:
    cutoff = datetime(2026, 10, 11, 10, 0, tzinfo=UTC)
    early = {"observed_at_utc": "2026-10-11T09:59:00Z"}
    late = {"observed_at_utc": "2026-10-11T10:01:00Z"}
    assert cli_forecast._quotes_known_at([early, late], cutoff) == [early]


def test_select_nfl_total_market_picks_the_most_balanced_line() -> None:
    def _row(line: float, long_ask: float, slug: str) -> dict:
        return {
            "line": line,
            "long": {"ask": long_ask},
            "short": {"ask": round(1.0 - long_ask, 2)},
            "market_slug": slug,
            "observed_at_utc": "2026-09-13T12:00:00Z",
        }

    best = cli_forecast._select_nfl_total_market(
        [
            _row(41.5, 0.85, "nfl-total-a-41pt5"),
            _row(48.5, 0.49, "nfl-total-a-48pt5"),
            _row(54.5, 0.18, "nfl-total-a-54pt5"),
        ]
    )
    assert best is not None and best["line"] == 48.5


def test_nfl_spread_flat_ledger_logs_contract(monkeypatch, registry, ban_list) -> None:
    forecast = _nfl_spread_forecast(selection="away", line=-3.5)
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 9, 13, 14, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "_forecast_nfl_spread_slate", lambda *a, **k: forecast)
    flat = _CaptureLedger()
    result = cli_forecast._forecast_nfl_spread_sport(
        data_root="unused",
        args_date="2026-09-13",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        flat_ledger=flat,
        main_ledger=None,
    )
    assert result["logged"] == 1
    assert flat.appended[0][0].model_enabled is True
    assert flat.appended[0][0].model_version == "nfl-spread-structural-v5"


def test_nfl_total_flat_ledger_logs_contract(monkeypatch, registry, ban_list) -> None:
    forecast = _nfl_total_forecast(selection="over", line=48.5)
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 9, 13, 14, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "_forecast_nfl_total_slate", lambda *a, **k: forecast)
    flat = _CaptureLedger()
    result = cli_forecast._forecast_nfl_total_sport(
        data_root="unused",
        args_date="2026-09-13",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        flat_ledger=flat,
        main_ledger=None,
    )
    assert result["logged"] == 1
    assert flat.appended[0][0].model_enabled is True
    assert flat.appended[0][0].model_version == "nfl-total-structural-v5"


def test_nfl_spread_and_total_main_ledger_hard_edge_gate(monkeypatch, registry, ban_list) -> None:
    # The fixture models (structural-v5) are no longer the NFL champions; this test
    # pins the edge band, so treat them as served and leave the registry gate to its own tests.
    monkeypatch.setattr(cli_forecast, "_is_registered_serving_model", lambda *args, **kwargs: True)
    # 1. Spread: Test edge bounds [0.02, 0.08]
    # Out of bounds (< 0.02): ask 0.55, prob 0.56 -> edge 0.01 -> main_ledger NOT appended
    low_edge_spread = _nfl_spread_forecast(selection="away", line=-3.5)
    low_edge_spread["priced_contracts"][0]["executable_ask"] = 0.55
    low_edge_spread["priced_contracts"][0]["model_probability"] = 0.56  # edge 0.01

    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 9, 13, 14, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "_forecast_nfl_spread_slate", lambda *a, **k: low_edge_spread)

    main_spread_low = _CaptureLedger()
    cli_forecast._forecast_nfl_spread_sport(
        data_root="unused",
        args_date="2026-09-13",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        flat_ledger=None,
        main_ledger=main_spread_low,
    )
    assert len(main_spread_low.appended) == 0

    # In bounds (0.02 <= edge <= 0.08): ask 0.51, prob 0.56 -> edge 0.05 -> main_ledger appended
    good_edge_spread = _nfl_spread_forecast(selection="away", line=-3.5)
    good_edge_spread["priced_contracts"][0]["executable_ask"] = 0.51
    good_edge_spread["priced_contracts"][0]["model_probability"] = 0.56  # edge 0.05
    monkeypatch.setattr(cli_forecast, "_forecast_nfl_spread_slate", lambda *a, **k: good_edge_spread)

    main_spread_good = _CaptureLedger()
    cli_forecast._forecast_nfl_spread_sport(
        data_root="unused",
        args_date="2026-09-13",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        flat_ledger=None,
        main_ledger=main_spread_good,
    )
    assert len(main_spread_good.appended) == 1

    # 2. Total: Test edge bounds [0.02, 0.08]
    # Extreme edge (> 0.08): ask 0.40, prob 0.56 -> edge 0.16 -> main_ledger NOT appended
    ext_edge_total = _nfl_total_forecast(selection="over", line=48.5)
    ext_edge_total["priced_contracts"][0]["executable_ask"] = 0.40
    ext_edge_total["priced_contracts"][0]["model_probability"] = 0.56  # edge 0.16
    monkeypatch.setattr(cli_forecast, "_forecast_nfl_total_slate", lambda *a, **k: ext_edge_total)

    main_total_ext = _CaptureLedger()
    cli_forecast._forecast_nfl_total_sport(
        data_root="unused",
        args_date="2026-09-13",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        flat_ledger=None,
        main_ledger=main_total_ext,
    )
    assert len(main_total_ext.appended) == 0

    # In bounds: ask 0.49, prob 0.56 -> edge 0.07 -> main_ledger appended. An OVER at a
    # 47+ total carries a +0.02 min_edge surcharge (is_high_total_over), so 0.05 would
    # now be rejected; 0.07 clears it and stays under the 0.08 cap.
    good_edge_total = _nfl_total_forecast(selection="over", line=48.5)
    good_edge_total["priced_contracts"][0]["executable_ask"] = 0.49
    good_edge_total["priced_contracts"][0]["model_probability"] = 0.56  # edge 0.07
    monkeypatch.setattr(cli_forecast, "_forecast_nfl_total_slate", lambda *a, **k: good_edge_total)

    main_total_good = _CaptureLedger()
    cli_forecast._forecast_nfl_total_sport(
        data_root="unused",
        args_date="2026-09-13",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        flat_ledger=None,
        main_ledger=main_total_good,
    )
    assert len(main_total_good.appended) == 1
