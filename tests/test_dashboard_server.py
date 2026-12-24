from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

import dashboard_server
import model_prediction.dashboard.orders as dashboard_orders
from model_prediction.audit import AuditLog


@pytest.fixture(autouse=True)
def _runtime_root_is_empty(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point the runtime root at an empty directory for every test in this file.

    Snapshot lookups prefer the runtime root's odds tree over the test's own DATA
    directory. Without this, the repo-local data/ (which holds real 2026-08-04
    snapshots once the .env fallback is disabled under pytest) answered first.
    """
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path / "no-runtime-root"))


def _configure_archive(monkeypatch, tmp_path: Path, rows: list[dict], patch_dash) -> Path:
    archive_path = tmp_path / "archive.json"
    patch_dash("ARCHIVE_FILE", archive_path)
    patch_dash("read_picks", lambda: rows)
    return archive_path


def test_clear_all_hides_open_zero_unit_research_rows(monkeypatch, tmp_path: Path, patch_dash) -> None:
    archive_path = _configure_archive(
        monkeypatch,
        tmp_path,
        [
            {
                "pick_id": "paper-open",
                "status": "open",
                "record_type": "QUALIFIED_SHADOW_CALL",
                "units": 0,
            },
            {
                "pick_id": "settled",
                "status": "settled",
                "record_type": "RESEARCH_OBSERVATION",
                "units": 0,
            },
        ],
        patch_dash,
    )

    result = dashboard_server.archive_action("clear", "all")

    assert result["status"] == "ok"
    assert result["archived_now"] == 2
    assert result["protected_open_staked"] == 0
    assert json.loads(archive_path.read_text())["pick_ids"] == ["paper-open", "settled"]


def test_clear_all_keeps_open_positive_unit_rows_visible(monkeypatch, tmp_path: Path, patch_dash) -> None:
    archive_path = _configure_archive(
        monkeypatch,
        tmp_path,
        [
            {
                "pick_id": "staked-open",
                "status": "open",
                "record_type": "QUALIFIED_SHADOW_CALL",
                "units": 1.0,
            },
            {
                "pick_id": "paper-open",
                "status": "open",
                "record_type": "QUALIFIED_SHADOW_CALL",
                "units": 0,
            },
        ],
        patch_dash,
    )

    result = dashboard_server.archive_action("clear", "all")

    assert result["status"] == "ok"
    assert result["archived_now"] == 1
    assert result["protected_open_staked"] == 1
    assert json.loads(archive_path.read_text())["pick_ids"] == ["paper-open"]


def test_settled_pick_keeps_its_decision_time_model_size() -> None:
    open_row = {
        "status": "open",
        "model_probability": 0.672,
        "market_implied_probability": 0.64,
    }
    settled_row = {**open_row, "status": "settled", "result": "loss"}

    assert dashboard_server._suggested_units(open_row) == 2.0
    assert dashboard_server._suggested_units(settled_row) == 2.0


def test_main_stops_cleanly_on_keyboard_interrupt(monkeypatch, capsys, tmp_path: Path, patch_dash) -> None:
    server = Mock()
    server.serve_forever.side_effect = KeyboardInterrupt
    patch_dash("ThreadingHTTPServer", Mock(return_value=server))
    monkeypatch.setattr("sys.argv", ["dashboard_server.py"])
    # main() writes/unlinks the pidfile; never touch the live dashboard's
    # ownership evidence (P0-3: launchctl/lsof/server.pid must agree).
    patch_dash("PID_FILE", tmp_path / "server.pid")
    # main() is the real server entry point: before these stubs it left a forever
    # warmer thread and server-mode state behind, wrote the live server.log and
    # cache_snapshot.pkl, loaded the live jobs.json, lowered the pytest process
    # priority, and hung pytest at exit.
    patch_dash("LOG_FILE", tmp_path / "server.log")
    patch_dash("_SNAPSHOT_FILE", tmp_path / "cache_snapshot.pkl")
    patch_dash("_cache_snapshot_load", lambda: 0)
    hydrate_jobs = Mock()
    patch_dash("_hydrate_jobs", hydrate_jobs)
    background_priority = Mock(return_value=True)
    patch_dash("enable_background_priority", background_priority)
    warm_calls: list[bool] = []
    warm_started = threading.Event()

    def _recording_warm(forever: bool = False) -> None:
        warm_calls.append(forever)
        warm_started.set()

    monkeypatch.setattr(dashboard_server, "_warm_caches", _recording_warm)
    monkeypatch.setitem(dashboard_server._SWR, "on", False)
    monkeypatch.setitem(dashboard_server._WARMING, "on", False)
    patch_dash("_CACHE", {})
    patch_dash("_TTL_OVERRIDE", {})

    dashboard_server.main()

    assert "dashboard stopped" in capsys.readouterr().out
    server.server_close.assert_called_once_with()
    assert warm_started.wait(5)
    assert warm_calls == [True]
    hydrate_jobs.assert_called_once_with()
    background_priority.assert_called_once_with()
    assert "cache snapshot: loaded 0 entries" in (tmp_path / "server.log").read_text(encoding="utf-8")
    assert dashboard_server._SWR["on"] is True


def test_dashboard_live_files_never_resolve_to_the_repo_dashboard_dir() -> None:
    from model_prediction.dashboard import common

    # Pins the autouse conftest guard: a test that reaches _log or the snapshot
    # helpers must not write the live dashboard's files.
    assert common.LOG_FILE.resolve().parent != common.DASH_DIR.resolve()
    assert common._SNAPSHOT_FILE.resolve().parent != common.DASH_DIR.resolve()


def test_live_model_link_carries_dashboard_execution_context(monkeypatch, patch_dash) -> None:
    row = {
        "pick_id": "pick-1",
        "league": "MLB",
        "away_team": "Away",
        "home_team": "Home",
        "selection": "away",
        "market_type": "moneyline",
        "model_probability": 0.61,
        "model_version": "model-v1",
    }
    patch_dash("read_picks", lambda: [row])
    patch_dash(
        "_pick_quote",
        lambda _row: {
            "market_slug": "aec-mlb-away-home-2026-07-31",
            "side": "long",
            "bid": 0.54,
            "ask": 0.57,
            "observed_at_utc": "2026-07-31T12:00:00Z",
        },
    )
    patch_dash("_load_orders", lambda: {"orders": []})

    links = dashboard_server._live_model_links()

    linked = links[("aec-mlb-away-home-2026-07-31", "long")]
    assert linked["decision_price"] == 0.57
    assert linked["decision_bid"] == 0.54
    assert linked["decision_spread"] == 0.03
    assert linked["quote_observed_at_utc"] == "2026-07-31T12:00:00Z"


def test_unsupported_live_market_view_has_timestamp_and_clear_error() -> None:
    result = dashboard_server.live_gateway_slate("soccer", "2026-07-31")

    assert result["events"] == []
    assert result["observed_at_utc"]
    assert "unavailable for this sport" in result["error"]


def test_market_table_name_does_not_require_public_metadata(monkeypatch, patch_dash) -> None:
    patch_dash("_team_name_index", dict)
    patch_dash("_public_market_question", lambda _slug: pytest.fail("Market table naming must stay local"))

    name = dashboard_server._human_market_name(
        "tsc-mlb-bos-ath-2026-07-30-10pt5",
        allow_lookup=False,
    )

    assert name == "MLB · BOS @ ATH · Total 10.5"


def test_latest_persisted_action_returns_newest_finished_job(monkeypatch, tmp_path: Path, patch_dash) -> None:
    jobs = tmp_path / "jobs.json"
    jobs.write_text(
        json.dumps(
            {
                "old": {
                    "action": "run_tests",
                    "status": "failed",
                    "started_at": "2026-07-20T10:00:00",
                },
                "running": {
                    "action": "run_tests",
                    "status": "running",
                    "started_at": "2026-07-20T12:00:00",
                },
                "new": {
                    "action": "run_tests",
                    "status": "ok",
                    "started_at": "2026-07-20T11:00:00",
                },
            }
        ),
        encoding="utf-8",
    )
    patch_dash("JOBS_FILE", jobs)

    result = dashboard_server._latest_persisted_action("run_tests")

    assert result is not None
    assert result["status"] == "ok"
    assert result["started_at"] == "2026-07-20T11:00:00"


def test_matrix_reports_wiring_and_features_not_validation_stats() -> None:
    """The Matrix tab answers "is this model wired into daily, and what does
    it run on" -- not hit rates, MAE, or promotion-gate status. Locks in the
    2026-07-28 redesign so a future change doesn't silently reintroduce
    validation-metric cells."""
    result = dashboard_server.matrix()

    assert "grid" not in result
    assert "baseball" not in result
    assert "basketball" not in result
    assert "esports" not in result
    rows = result["rows"]
    by_sport = {row["sport"]: row for row in rows}

    mlb_totals = next(r for r in rows if r["sport"] == "MLB" and r["market"] == "Totals & Spread")
    assert mlb_totals["wired"] is True
    assert mlb_totals["ledger"] == "Flat only"

    legacy = next(r for r in rows if r["market"] == "Moneyline (legacy)")
    assert legacy["wired"] is False

    btts = next(r for r in rows if r["market"] == "BTTS")
    assert btts["wired"] is True  # wired 2026-07-31; still prices 0 real contracts (no live market)

    dead_esports = next(r for r in rows if "CoD" in r["sport"])
    assert dead_esports["wired"] is False

    for row in rows:
        for forbidden_key in ("hit_rate", "brier", "calls", "mae", "qualification"):
            assert forbidden_key not in row

    assert "Tennis" in by_sport
    assert by_sport["Tennis"]["wired"] is True


def test_matrix_reads_active_version_from_live_config(monkeypatch, tmp_path: Path, patch_dash) -> None:
    config = tmp_path / "model.yaml"
    config.write_text(
        "models:\n  MLB:\n    active_production_version: mlb-live-v99\n",
        encoding="utf-8",
    )
    patch_dash("CONFIG_FILE", config)

    result = dashboard_server.matrix()

    mlb = next(row for row in result["rows"] if row["sport"] == "MLB" and row["market"] == "Moneyline")
    assert "mlb-live-v99" in mlb["model"]
    assert "v6 artifact" not in mlb["model"]


def _minimal_status_environment(monkeypatch, tmp_path: Path, patch_dash) -> None:
    """Just enough on-disk state for status() to run end to end without
    crashing on missing files -- config/data/outputs directories that exist
    but are otherwise empty."""
    data = tmp_path / "data"
    data.mkdir()
    outputs = tmp_path / "outputs" / "latest"
    outputs.mkdir(parents=True)
    config = tmp_path / "model.yaml"
    config.write_text("models: {}\n", encoding="utf-8")
    (tmp_path / "config" / "models").mkdir(parents=True)
    patch_dash("ROOT", tmp_path)
    patch_dash("DATA", data)
    patch_dash("OUTPUTS", outputs)
    patch_dash("CONFIG_FILE", config)
    dashboard_server._CACHE.clear()


def test_promotion_allowed_reflects_live_production_evidence_not_a_stale_snapshot(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    """Real bug fixed 2026-08-02: /api/status used to read promotion_allowed
    straight off a static termination-audit-*.json snapshot, completely
    independent of /api/production-evidence's own live computation -- the
    two endpoints could (and did) directly contradict each other. Even with
    a termination-audit file on disk claiming promotion_allowed: true,
    status() must now defer to the live evidence calculation."""
    _minimal_status_environment(monkeypatch, tmp_path, patch_dash)
    (tmp_path / "outputs" / "latest" / "termination-audit-2026-07-17.json").write_text(
        json.dumps({"status": "5_qualified_models_production", "promotion_allowed": True}),
        encoding="utf-8",
    )
    patch_dash("production_evidence", lambda: {"all_production_evidence_valid": False})

    result = dashboard_server.status()

    assert result["promotion_allowed"] is False
    assert result["validation_status"] == "5_qualified_models_production"  # unrelated field, unaffected


def test_promotion_allowed_true_only_when_evidence_valid_and_no_error_alerts(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    _minimal_status_environment(monkeypatch, tmp_path, patch_dash)
    patch_dash("production_evidence", lambda: {"all_production_evidence_valid": True})
    monkeypatch.setenv("POLYMARKET_KEY_ID", "test-key")
    monkeypatch.setenv("POLYMARKET_SECRET_KEY", "test-secret")

    result = dashboard_server.status()

    assert result["promotion_allowed"] is True


def test_data_inventory_uses_each_sports_real_storage_layout(monkeypatch, tmp_path: Path, patch_dash) -> None:
    data = tmp_path / "data"
    (data / "historical").mkdir(parents=True)
    (data / "historical" / "mlb_games_all.jsonl").write_text(
        '{"game": 1}\n{"game": 2}\n',
        encoding="utf-8",
    )
    (data / "raw" / "mlb" / "2026-07-30").mkdir(parents=True)

    (data / "esports" / "cs2").mkdir(parents=True)
    (data / "esports" / "cs2" / "matches.jsonl").write_text(
        '{"match": 1}\n{"match": 2}\n{"match": 3}\n',
        encoding="utf-8",
    )
    (data / "esports" / "cs2" / "manifest.json").write_text(
        json.dumps({"extracted_at_utc": "2026-07-29T13:00:00Z"}),
        encoding="utf-8",
    )

    (data / "international_baseball" / "kbo").mkdir(parents=True)
    (data / "international_baseball" / "kbo" / "games.jsonl").write_text(
        '{"game": 1}\n',
        encoding="utf-8",
    )
    (data / "international_baseball" / "kbo" / "manifest.json").write_text(
        json.dumps({"extracted_at_utc": "2026-07-28T09:00:00Z"}),
        encoding="utf-8",
    )

    patch_dash("ROOT", tmp_path)
    patch_dash("DATA", data)
    patch_dash("SPORTS", ("mlb", "cs2", "kbo"))

    counts, last_ingest, sources = dashboard_server._data_inventory()

    assert counts == {"mlb": 2, "cs2": 3, "kbo": 1}
    assert last_ingest == {
        "mlb": "2026-07-30",
        "cs2": "2026-07-29",
        "kbo": "2026-07-28",
    }
    assert sources == {
        "mlb": "data/historical/mlb_games_all.jsonl",
        "cs2": "data/esports/cs2/matches.jsonl",
        "kbo": "data/international_baseball/kbo/games.jsonl",
    }


def test_audit_tail_streams_the_newest_events_without_reading_the_whole_file_into_memory(
    tmp_path: Path, patch_dash
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    patch_dash("DATA", data)
    log = AuditLog(data / "events.jsonl")
    for index in range(30):
        log.append("order_executed", f"pick-{index}", {"action": "buy"})

    result = dashboard_orders._audit_tail()

    assert result["total_events"] == 30
    assert len(result["tail"]) == 25
    assert result["tail"][0]["subject"] == "pick-29"
    assert result["tail"][-1]["subject"] == "pick-5"


def test_metricless_qualified_artifact_is_not_rendered_as_qualified() -> None:
    cell = dashboard_server._ml_cell(
        {},
        {
            "model_version": "mlb-example-v1",
            "qualified": True,
            "market_models": {
                "moneyline": {
                    "feature_names": ["elo_probability"],
                    "confidence_threshold": 0.55,
                }
            },
        },
    )

    assert cell["state"] == "tested_not_qualified"
    assert cell["calls"] is None
    assert cell["readiness"] == "ARTIFACT_QUALIFIED_FLAG_WITHOUT_LOCKED_HOLDOUT_METRICS"


def test_newest_validation_loads_dedicated_research_grids(monkeypatch, tmp_path: Path, patch_dash) -> None:
    (tmp_path / "learned-model-validation.json").write_text(json.dumps({"sports": {}}), encoding="utf-8")
    (tmp_path / "international-baseball-baseline-validation.json").write_text(
        json.dumps(
            {
                "leagues": {
                    "kbo": {
                        "model_version": "kbo-v1",
                        "locked_test": {
                            "accuracy_decisive": 0.55,
                            "calls": 100,
                            "brier_settlement": 0.24,
                            "units_at_minus_110": 5.0,
                            "observations": 102,
                            "ties": 2,
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "esports-baseline-validation.json").write_text(
        json.dumps(
            {
                "titles": {
                    "lol": {
                        "model_version": "lol-v1",
                        "chosen": {"confidence_threshold": 0.05},
                        "locked_test": {
                            "selected_matches": {
                                "accuracy": 0.69,
                                "calls": 200,
                                "brier": 0.20,
                                "units_at_minus_110": 12.0,
                            }
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    patch_dash("OUTPUTS", tmp_path)

    validation, source = dashboard_server._newest_validation()

    kbo = validation["baseball_grid"]["kbo"]["moneyline"]
    lol = validation["esports_grid"]["lol"]["moneyline"]
    assert kbo == {
        "state": "research_only",
        "hit_rate": 0.55,
        "calls": 100,
        "brier": 0.24,
        "units": 0.0,
        "diagnostic_units": 5.0,
        "observations": 102,
        "ties": 2,
        "model_version": "kbo-v1",
        "qualified_for_betting": False,
    }
    assert lol["state"] == "research_only"
    assert lol["hit_rate"] == 0.69
    assert lol["units"] == 0.0
    assert "international-baseball-baseline-validation.json" in source
    assert "esports-baseline-validation.json" in source


def test_production_artifact_falls_back_to_active_config_path(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    artifact = tmp_path / "active.json"
    artifact.write_text(json.dumps({"model_version": "active-v1"}), encoding="utf-8")
    patch_dash("_config_production_artifact_path", lambda _sport: str(artifact))

    loaded = dashboard_server._production_artifact({"sports": {"wnba": {}}}, "wnba")

    assert loaded["model_version"] == "active-v1"


def test_resting_order_preview_and_submit_persist_exchange_id(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    pick = {
        "pick_id": "qualified-1",
        "status": "open",
        "record_type": "QUALIFIED_SHADOW_CALL",
        "pick_tag": "qualified",
        "units": 1.0,
        "event_start_utc": "2099-01-01T00:00:00Z",
    }
    quote = {
        "market_slug": "nfl-example",
        "side": "long",
        "ask": 0.60,
        "fresh": True,
        "market_state": "MARKET_STATE_OPEN",
    }
    patch_dash("ORDERS_FILE", tmp_path / "orders.json")
    patch_dash("read_picks", lambda: [pick])
    patch_dash("_pick_quote", lambda row, refusals=None: quote)
    patch_dash("_unit_value_usd", lambda: 7.5)
    monkeypatch.setenv("POLYMARKET_KEY_ID", "test-key")
    monkeypatch.setenv("POLYMARKET_SECRET_KEY", "test-secret")
    monkeypatch.setattr(
        dashboard_server.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout=json.dumps(
                {
                    "status": "submitted",
                    "order_id": "exchange-123",
                    "order_state": "open",
                    "exchange_price": 0.45,
                }
            ),
            stderr="",
        ),
    )

    preview = dashboard_server.preview_order({"pick_id": "qualified-1", "price": 0.55, "size_shares": 10})
    result = dashboard_server.submit_order({"nonce": preview["nonce"]})

    assert preview["status"] == "preview"
    assert result["status"] == "submitted"
    saved = json.loads((tmp_path / "orders.json").read_text(encoding="utf-8"))["orders"]
    assert saved[-1]["order_id"] == "exchange-123"
    assert saved[-1]["price"] == 0.55
    assert saved[-1]["exchange_price"] == 0.45
    assert saved[-1]["price_basis"] == "selected_outcome_probability"
    assert saved[-1]["exchange_price_basis"] == "long_side_probability"


def test_submit_parses_success_after_interactive_prompt(monkeypatch, tmp_path: Path, patch_dash) -> None:
    pick = {
        "pick_id": "qualified-prompt",
        "status": "open",
        "record_type": "QUALIFIED_SHADOW_CALL",
        "pick_tag": "qualified",
        "units": 1.0,
        "event_start_utc": "2099-01-01T00:00:00Z",
    }
    quote = {
        "market_slug": "wnba-prompt",
        "side": "long",
        "ask": 0.60,
        "fresh": True,
        "market_state": "MARKET_STATE_OPEN",
    }
    patch_dash("ORDERS_FILE", tmp_path / "orders.json")
    patch_dash("read_picks", lambda: [pick])
    patch_dash("_pick_quote", lambda row, refusals=None: quote)
    patch_dash("_unit_value_usd", lambda: 7.5)
    monkeypatch.setenv("POLYMARKET_KEY_ID", "test-key")
    monkeypatch.setenv("POLYMARKET_SECRET_KEY", "test-secret")
    accepted = {
        "status": "submitted",
        "order_id": "exchange-resting-1",
        "order_state": None,
        "raw_response": {"id": "exchange-resting-1", "executions": []},
    }
    monkeypatch.setattr(
        dashboard_server.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="Order: BUY ... Confirm? (Y/N): " + json.dumps(accepted),
            stderr="",
        ),
    )

    preview = dashboard_server.preview_order({"pick_id": pick["pick_id"], "price": 0.55, "size_shares": 10})
    result = dashboard_server.submit_order({"nonce": preview["nonce"]})

    assert result["status"] == "submitted"
    assert result["order_id"] == "exchange-resting-1"
    assert dashboard_server._load_orders()["orders"][-1]["status"] == "submitted"


def test_reconcile_order_marks_exchange_cancellation_and_unlocks_retry(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    orders_path = tmp_path / "orders.json"
    orders_path.write_text(
        json.dumps(
            {
                "orders": [
                    {
                        "pick_id": "model-pick-1",
                        "status": "submitted",
                        "order_id": "exchange-canceled-1",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    patch_dash("ORDERS_FILE", orders_path)
    patch_dash("_resolve_runner", lambda: ["runner"])
    monkeypatch.setattr(
        dashboard_server.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout=json.dumps(
                {
                    "status": "live",
                    "orders": [
                        {
                            "order_id": "exchange-canceled-1",
                            "order_state": "ORDER_STATE_CANCELED",
                            "cum_quantity": 0,
                            "leaves_quantity": 0,
                        }
                    ],
                    "observed_at_utc": "2026-07-17T16:00:00Z",
                }
            ),
            stderr="",
        ),
    )
    dashboard_server._CACHE.clear()

    dashboard_server._reconcile_orders()

    saved = json.loads(orders_path.read_text(encoding="utf-8"))["orders"][0]
    assert saved["status"] == "canceled"
    assert saved["order_state"] == "ORDER_STATE_CANCELED"
    assert saved["last_checked_at_utc"] == "2026-07-17T16:00:00Z"


def test_reconcile_order_preserves_submission_when_exchange_is_unavailable(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    orders_path = tmp_path / "orders.json"
    orders_path.write_text(
        json.dumps({"orders": [{"status": "submitted", "order_id": "exchange-unknown"}]}),
        encoding="utf-8",
    )
    patch_dash("ORDERS_FILE", orders_path)
    patch_dash("_resolve_runner", lambda: ["runner"])
    monkeypatch.setattr(
        dashboard_server.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0], returncode=3, stdout="", stderr='{"status":"refused"}'
        ),
    )
    dashboard_server._CACHE.clear()

    dashboard_server._reconcile_orders()

    saved = json.loads(orders_path.read_text(encoding="utf-8"))["orders"][0]
    assert saved["status"] == "submitted"


def test_reconcile_orders_holds_the_order_lock_around_read_and_write(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    """Real race fixed 2026-08-02: _reconcile_orders used to read+write
    orders.json without holding _ORDER_LOCK, unlike submit_order and every
    other read-modify-write of this file. It's called from dashboard_picks()
    on essentially every /api/picks request, so it could interleave with a
    real order submission: read a stale snapshot before the new order was
    appended, then write that stale snapshot back afterward, silently
    erasing the just-submitted order record."""
    orders_path = tmp_path / "orders.json"
    orders_path.write_text(
        json.dumps({"orders": [{"pick_id": "model-pick-1", "status": "submitted", "order_id": "order-1"}]}),
        encoding="utf-8",
    )
    patch_dash("ORDERS_FILE", orders_path)
    patch_dash("_resolve_runner", lambda: ["runner"])
    monkeypatch.setattr(
        dashboard_server.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout=json.dumps(
                {
                    "status": "live",
                    "orders": [
                        {
                            "order_id": "order-1",
                            "order_state": "ORDER_STATE_FILLED",
                            "cum_quantity": 5,
                            "leaves_quantity": 0,
                        }
                    ],
                    "observed_at_utc": "2026-08-02T16:00:00Z",
                }
            ),
            stderr="",
        ),
    )
    dashboard_server._CACHE.clear()

    lock_held_on_read: list[bool] = []
    lock_held_on_write: list[bool] = []
    original_load, original_save = dashboard_server._load_orders, dashboard_server._save_orders

    def spy_load():
        lock_held_on_read.append(dashboard_server._ORDER_LOCK.locked())
        return original_load()

    def spy_save(payload):
        lock_held_on_write.append(dashboard_server._ORDER_LOCK.locked())
        return original_save(payload)

    patch_dash("_load_orders", spy_load)
    patch_dash("_save_orders", spy_save)

    dashboard_server._reconcile_orders()

    assert lock_held_on_read == [True]
    assert lock_held_on_write == [True]
    # Sanity: the lock is released again afterward, not left held.
    assert not dashboard_server._ORDER_LOCK.locked()


def test_position_sell_refuses_more_than_available(monkeypatch, patch_dash) -> None:
    patch_dash(
        "live_portfolio_view",
        lambda: {
            "status": "live",
            "open": {
                "positions": [
                    {
                        "market_slug": "mlb-held",
                        "side": "short",
                        "available_quantity": 18.0,
                    }
                ]
            },
        },
    )
    patch_dash("_live_bbo", lambda slug: {"short": {"bid": 0.35, "ask": 0.37}})

    result = dashboard_server.preview_position_sell(
        {"market_slug": "mlb-held", "side": "short", "price": 0.50, "size_shares": 19}
    )

    assert result["status"] == "refused"
    assert "18" in result["error"]


def test_position_sell_previews_verified_holding(monkeypatch, patch_dash) -> None:
    patch_dash(
        "live_portfolio_view",
        lambda: {
            "status": "live",
            "open": {
                "positions": [
                    {
                        "market_slug": "mlb-held",
                        "side": "short",
                        "available_quantity": 18.0,
                    }
                ]
            },
        },
    )
    patch_dash("_live_bbo", lambda slug: {"short": {"bid": 0.35, "ask": 0.37}})

    result = dashboard_server.preview_position_sell(
        {"market_slug": "mlb-held", "side": "short", "price": 0.50, "size_shares": 18}
    )

    assert result["status"] == "preview"
    assert result["verified_available_quantity"] == 18.0


def test_buy_at_current_ask_submits_marketable_ioc_limit(monkeypatch, tmp_path: Path, patch_dash) -> None:
    pick = {
        "pick_id": "qualified-2",
        "status": "open",
        "record_type": "QUALIFIED_SHADOW_CALL",
        "pick_tag": "qualified",
        "units": 1.0,
        "event_start_utc": "2099-01-01T00:00:00Z",
    }
    patch_dash("read_picks", lambda: [pick])
    patch_dash(
        "_pick_quote",
        lambda row, refusals=None: {
            "market_slug": "nfl-example",
            "side": "long",
            "ask": 0.60,
            "fresh": True,
            "market_state": "MARKET_STATE_OPEN",
        },
    )
    monkeypatch.setenv("POLYMARKET_KEY_ID", "test-key")
    monkeypatch.setenv("POLYMARKET_SECRET_KEY", "test-secret")
    patch_dash("ORDERS_FILE", tmp_path / "orders.json")
    patch_dash("_unit_value_usd", lambda: 7.5)
    submitted = {}

    def fake_run(command, **kwargs):
        submitted["command"] = command
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout=json.dumps(
                {"status": "submitted", "order_id": "ioc-123", "order_state": "ORDER_STATE_FILLED"}
            ),
            stderr="",
        )

    monkeypatch.setattr(dashboard_server.subprocess, "run", fake_run)

    result = dashboard_server.preview_order({"pick_id": "qualified-2", "price": 0.60, "size_shares": 10})

    assert result["status"] == "preview"
    assert result["order_type"] == "limit_ioc"
    assert result["execution_mode"] == "marketable_limit"
    assert result["reference_ask"] == 0.60

    placed = dashboard_server.submit_order({"nonce": result["nonce"]})

    assert placed["status"] == "submitted"
    order_type_index = submitted["command"].index("--order-type")
    assert submitted["command"][order_type_index + 1] == "limit_ioc"


def test_resting_order_enforces_seven_fifty_per_unit_cost_cap(monkeypatch, patch_dash) -> None:
    pick = {
        "pick_id": "qualified-cap",
        "status": "open",
        "record_type": "QUALIFIED_SHADOW_CALL",
        "pick_tag": "qualified",
        "units": 1.0,
        "event_start_utc": "2099-01-01T00:00:00Z",
    }
    patch_dash("read_picks", lambda: [pick])
    patch_dash(
        "_pick_quote",
        lambda row, refusals=None: {
            "market_slug": "nfl-example",
            "side": "long",
            "ask": 0.60,
            "fresh": True,
            "market_state": "MARKET_STATE_OPEN",
        },
    )
    patch_dash("_unit_value_usd", lambda: 7.5)
    monkeypatch.setenv("POLYMARKET_KEY_ID", "test-key")
    monkeypatch.setenv("POLYMARKET_SECRET_KEY", "test-secret")

    result = dashboard_server.preview_order({"pick_id": "qualified-cap", "price": 0.55, "size_shares": 14})

    assert result["status"] == "refused"
    assert "1U cap ($7.50)" in result["error"]


def test_active_model_positive_edge_research_pick_is_manually_buyable(monkeypatch, patch_dash) -> None:
    row = {
        "record_type": "RESEARCH_OBSERVATION",
        "status": "open",
        "league": "WNBA",
        "model_version": "wnba-elo-trend-lr-v3",
        "model_probability": 0.58,
        "market_implied_probability": 0.48,
        "event_start_utc": "2099-01-01T00:00:00Z",
    }
    patch_dash(
        "_config_payload",
        lambda: {
            "execution": {
                "allow_manual_research_orders": True,
                "manual_research_require_active_model": True,
                "manual_research_require_positive_edge": True,
            },
            "models": {"WNBA": {"active_production_version": "wnba-elo-trend-lr-v3"}},
        },
    )
    patch_dash("_row_has_banned_team", lambda item: False)
    patch_dash("_suggested_units", lambda item: 1.25)
    monkeypatch.setenv("POLYMARKET_KEY_ID", "test-key")
    monkeypatch.setenv("POLYMARKET_SECRET_KEY", "test-secret")
    quote = {"fresh": True, "market_state": "MARKET_STATE_OPEN"}

    ready, reason = dashboard_server._order_readiness(row, quote)

    assert ready is True
    assert reason == "ready"


def test_manual_research_limit_cannot_exceed_model_probability(monkeypatch, patch_dash) -> None:
    pick = {
        "pick_id": "manual-edge-cap",
        "status": "open",
        "record_type": "RESEARCH_OBSERVATION",
        "units": 0,
        "model_probability": 0.58,
    }
    patch_dash("read_picks", lambda: [pick])
    patch_dash(
        "_decorate_pick",
        lambda row: {
            **row,
            "buy_ready": True,
            "buy_block_reason": "ready",
            "quote": {"market_slug": "wnba-example", "side": "long", "ask": 0.64},
        },
    )
    patch_dash("_config_payload", lambda: {"execution": {"manual_research_require_positive_edge": True}})

    result = dashboard_server.preview_order({"pick_id": "manual-edge-cap", "price": 0.58, "size_shares": 10})

    assert result["status"] == "refused"
    assert "below the model probability" in result["error"]


def test_manual_control_can_buy_at_ask_when_positive_edge_gate_is_disabled(monkeypatch, patch_dash) -> None:
    pick = {
        "pick_id": "manual-market-price",
        "status": "open",
        "record_type": "RESEARCH_OBSERVATION",
        "units": 0,
        "model_probability": 0.58,
    }
    patch_dash("read_picks", lambda: [pick])
    patch_dash(
        "_decorate_pick",
        lambda row: {
            **row,
            "buy_ready": True,
            "buy_block_reason": "ready",
            "quote": {"market_slug": "wnba-example", "side": "long", "ask": 0.64},
        },
    )
    patch_dash("_suggested_units", lambda row: 1.25)
    patch_dash("_unit_value_usd", lambda: 7.5)
    patch_dash("_config_payload", lambda: {"execution": {"manual_research_require_positive_edge": False}})

    result = dashboard_server.preview_order(
        {"pick_id": "manual-market-price", "price": 0.64, "size_shares": 10}
    )

    assert result["status"] == "preview"
    assert result["order_type"] == "limit_ioc"


def test_today_and_ledger_hide_archived_duplicates_and_keep_latest(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    old = {
        "pick_id": "old-v2",
        "event_id": "game-1",
        "event_start_utc": "2026-07-17T23:30:00Z",
        "created_at_utc": "2026-07-17T10:00:00Z",
        "league": "WNBA",
        "market_type": "moneyline",
        "selection": "away",
        "model_version": "v2",
        "status": "open",
    }
    latest = {
        **old,
        "pick_id": "latest-v3",
        "created_at_utc": "2026-07-17T14:00:00Z",
        "model_version": "v3",
    }
    archived_only = {
        **old,
        "pick_id": "archived-only",
        "event_id": "game-2",
        "selection": "home",
    }
    archive_path = tmp_path / "archive.json"
    archive_path.write_text(json.dumps({"pick_ids": ["old-v2", "archived-only"]}), encoding="utf-8")
    patch_dash("ARCHIVE_FILE", archive_path)
    patch_dash("read_picks", lambda: [old, latest, archived_only])
    patch_dash("_decorate_pick", lambda row, *args: row)

    ledger = dashboard_server.dashboard_picks()
    today = dashboard_server.today_picks("2026-07-17")

    assert [row["pick_id"] for row in ledger] == ["latest-v3", "archived-only"]
    assert [row["pick_id"] for row in today["picks"]] == ["latest-v3"]
    assert today["count"] == 1


def test_scan_prices_targets_all_unique_open_visible_ledger_contracts(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    patch_dash("_resolve_runner", lambda: ["model-prediction"])
    archive_path = tmp_path / "archive.json"
    archive_path.write_text(json.dumps({"pick_ids": ["archived"]}), encoding="utf-8")
    patch_dash("ARCHIVE_FILE", archive_path)
    patch_dash(
        "_all_ledger_rows_for_price_scan",
        lambda: [
            {
                "pick_id": "today",
                "event_id": "game-1",
                "league": "WNBA",
                "status": "open",
                "event_start_utc": "2026-07-17T23:30:00Z",
            },
            {
                "pick_id": "tomorrow",
                "event_id": "game-2",
                "league": "MLB",
                "status": "open",
                "event_start_utc": "2026-07-18T20:10:00Z",
            },
            {
                "pick_id": "settled",
                "event_id": "game-3",
                "league": "MLB",
                "status": "settled",
                "event_start_utc": "2026-07-17T20:10:00Z",
            },
            {
                "pick_id": "archived",
                "event_id": "game-4",
                "league": "NFL",
                "status": "open",
                "event_start_utc": "2026-07-18T20:10:00Z",
            },
        ],
    )
    quotes = {
        "today": {"market_slug": "wnba-game-1"},
        "tomorrow": {"market_slug": "mlb-game-2"},
        "settled": {"market_slug": "mlb-finished"},
        "archived": {"market_slug": "nfl-hidden"},
    }
    patch_dash("_pick_quote", lambda row, refusals=None: quotes[row["pick_id"]])

    command = dashboard_server._action_command("refresh_prices", {"date": "2026-07-17"})

    assert command == [
        "model-prediction",
        "polymarket-ledger-prices",
        "--date",
        "2026-07-17",
        "--contract",
        "wnba@2026-07-17=wnba-game-1",
        "--contract",
        "mlb@2026-07-18=mlb-game-2",
    ]
    assert "--all" not in command


def test_all_ledger_rows_for_price_scan_pulls_from_main_and_flat_only(monkeypatch, patch_dash) -> None:
    """Confirmed real gap (2026-07-31): read_picks() only ever parsed picks.xlsx (Main), so every
    open Flat pick's price silently went stale forever, since nothing else ever refreshed it.
    The research and gated-research ledgers were merged into Flat and Main on 2026-10-22, so the
    scan reads those two sources and never the legacy research ledgers.

    read_picks()/read_flat_picks() are mocked whole (not _parse_picks):
    _read_split_picks() now short-circuits to the SQLite dashboard cache
    and never reaches Excel parsing, so mocking _parse_picks alone leaked
    real cached rows into the scan."""
    patch_dash("read_picks", lambda: [{"pick_id": "main-1"}])
    patch_dash("read_flat_picks", lambda: [{"pick_id": "flat-1"}])

    def forbidden(*, gated):
        raise AssertionError("the legacy research ledgers must not be scanned")

    patch_dash("_parse_research_picks", forbidden)

    rows = dashboard_server._all_ledger_rows_for_price_scan()

    assert {row["pick_id"] for row in rows} == {"main-1", "flat-1"}


def test_portfolio_uses_only_exchange_confirmed_positions_and_persists_activity(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    history_file = tmp_path / "portfolio_history.json"
    patch_dash("PORTFOLIO_HISTORY_FILE", history_file)
    patch_dash("_today", lambda: "2026-07-17")
    patch_dash("_resolve_runner", lambda: ["model-prediction"])
    patch_dash(
        "_live_model_links",
        lambda: {
            ("market-1", "long"): {
                "pick_id": "model-pick-1",
                "model_version": "wnba-v3",
            }
        },
    )
    monkeypatch.setenv("POLYMARKET_KEY_ID", "test-key")
    monkeypatch.setenv("POLYMARKET_SECRET_KEY", "test-secret")
    raw = {
        "status": "live",
        "source": "polymarket_us_authenticated_portfolio",
        "observed_at_utc": "2026-07-17T15:00:00Z",
        "positions": {
            "market-1": {
                "netPositionDecimal": "3.5",
                "cost": {"value": "1.75", "currency": "USD"},
                "cashValue": {"value": "2.10", "currency": "USD"},
                "realized": {"value": "0.20", "currency": "USD"},
                "updateTime": "2026-07-17T14:59:00Z",
                "marketMetadata": {"title": "Away at Home", "outcome": "Away"},
            },
            "closed-market": {"netPositionDecimal": "0"},
        },
        "activities": [
            {
                "trade": {
                    "id": "trade-1",
                    "marketSlug": "market-1",
                    "price": {"value": "0.50", "currency": "USD"},
                    "qtyDecimal": "3.5",
                    "costBasis": {"value": "1.75", "currency": "USD"},
                    "realizedPnl": {"value": "0.00", "currency": "USD"},
                    "updateTime": "2026-07-17T14:58:00Z",
                    "outcomeSide": "OUTCOME_SIDE_YES",
                }
            },
            {
                "positionResolution": {
                    "marketSlug": "old-market",
                    "tradeId": "resolution-1",
                    "side": "POSITION_RESOLUTION_SIDE_LONG",
                    "updateTime": "2026-07-17T14:00:00Z",
                    "beforePosition": {"netPositionDecimal": "2"},
                    "afterPosition": {
                        "netPositionDecimal": "0",
                        "realized": {"value": "1.00", "currency": "USD"},
                    },
                }
            },
        ],
        "balances": [{"currency": "USD", "buyingPower": 25.0}],
    }
    monkeypatch.setattr(
        dashboard_server.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0], returncode=0, stdout=json.dumps(raw), stderr=""
        ),
    )

    result = dashboard_server.live_portfolio_view()

    assert result["status"] == "live"
    assert result["open"]["count"] == 1
    assert result["open"]["positions"][0]["market_slug"] == "market-1"
    assert result["open"]["positions"][0]["model_pick"]["pick_id"] == "model-pick-1"
    assert result["recent_history"]["trade_count"] == 1
    assert result["recent_history"]["settlement_count"] == 1
    assert result["history_start_date"] == "2026-07-17"
    assert history_file.exists()


def test_live_position_quotes_are_fetched_concurrently(monkeypatch) -> None:
    lock = threading.Lock()
    both_running = threading.Event()
    active = 0
    maximum_active = 0

    def quote(slug: str, *, client=None) -> dict:
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
            if active >= 2:
                both_running.set()
        assert both_running.wait(timeout=1)
        with lock:
            active -= 1
        return {"market_slug": slug}

    monkeypatch.setattr(dashboard_orders, "_live_bbo", quote)

    result = dashboard_orders._live_position_bbos(["market-1", "market-2"])

    assert maximum_active == 2
    assert result == {
        "market-1": {"market_slug": "market-1"},
        "market-2": {"market_slug": "market-2"},
    }


def test_live_balance_unwraps_the_same_value_currency_envelope_as_every_other_amount(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    """Every other USD amount this API returns (trade price/costBasis/
    realizedPnl/fee, position cost/cashValue/realized) arrives wrapped as
    {"value": ..., "currency": ...} and is unwrapped with _amount_value().
    The four balance.* fields were the one place still parsed with bare
    _number(), which silently returns None on a dict instead of raising --
    if the real /v1/account/balances endpoint follows the same envelope
    convention as every other endpoint in this same authenticated API, the
    dashboard's balance display (and _auto_adjust_unit_value's bankroll-%
    sizing, which reads balance.current_usd) would go dark with no error."""
    patch_dash("PORTFOLIO_HISTORY_FILE", tmp_path / "portfolio_history.json")
    patch_dash("_today", lambda: "2026-07-17")
    patch_dash("_resolve_runner", lambda: ["model-prediction"])
    patch_dash("_live_model_links", dict)
    monkeypatch.setenv("POLYMARKET_KEY_ID", "test-key")
    monkeypatch.setenv("POLYMARKET_SECRET_KEY", "test-secret")
    raw = {
        "status": "live",
        "source": "polymarket_us_authenticated_portfolio",
        "observed_at_utc": "2026-07-17T15:00:00Z",
        "positions": {},
        "activities": [],
        "balances": [
            {
                "currency": "USD",
                "currentBalance": {"value": "123.45", "currency": "USD"},
                "buyingPower": {"value": "100.00", "currency": "USD"},
                "openOrders": {"value": "23.45", "currency": "USD"},
                "unsettledFunds": {"value": "0.00", "currency": "USD"},
            }
        ],
    }
    monkeypatch.setattr(
        dashboard_server.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0], returncode=0, stdout=json.dumps(raw), stderr=""
        ),
    )

    result = dashboard_server.live_portfolio_view()

    assert result["balance"] == {
        "current_usd": 123.45,
        "buying_power_usd": 100.0,
        "open_orders_usd": 23.45,
        "unsettled_funds_usd": 0.0,
    }


def test_opposite_side_exchange_activity_is_not_linked_to_model_pick() -> None:
    links = {
        ("wnba-market", "short"): {
            "pick_id": "phoenix-pick",
            "model_version": "wnba-v3",
            "side": "short",
        }
    }

    connecticut = dashboard_server._normalize_live_activity(
        {
            "positionResolution": {
                "marketSlug": "wnba-market",
                "tradeId": "connecticut-settlement",
                "side": "POSITION_RESOLUTION_SIDE_LONG",
                "updateTime": "2026-07-18T04:00:00Z",
            }
        },
        links,
    )
    phoenix = dashboard_server._normalize_live_activity(
        {
            "trade": {
                "id": "phoenix-fill",
                "marketSlug": "wnba-market",
                "intent": "ORDER_INTENT_BUY_SHORT",
                "updateTime": "2026-07-17T20:00:00Z",
            }
        },
        links,
    )

    assert connecticut["outcome_side"] == "long"
    assert connecticut["model_pick"] is None
    assert phoenix["outcome_side"] == "short"
    assert phoenix["model_pick"]["pick_id"] == "phoenix-pick"


def test_market_slugs_are_rendered_as_readable_names(monkeypatch, patch_dash) -> None:
    patch_dash(
        "_team_name_index",
        lambda: {
            ("wnba", "conn"): "Connecticut Sun",
            ("wnba", "phx"): "Phoenix Mercury",
            ("mlb", "sd"): "San Diego Padres",
            ("mlb", "kc"): "Kansas City Royals",
        },
    )
    patch_dash("_public_market_question", lambda slug: None)

    assert dashboard_server._human_market_name("aec-wnba-conn-phx-2026-07-17") == (
        "WNBA · Connecticut Sun @ Phoenix Mercury · Moneyline"
    )
    assert dashboard_server._human_market_name("tsc-mlb-sd-kc-2026-07-17-9pt5") == (
        "MLB · San Diego Padres @ Kansas City Royals · Total 9.5"
    )


def test_player_prop_market_uses_public_question(monkeypatch, patch_dash) -> None:
    patch_dash(
        "_public_market_question", lambda slug: "Will Kyle Tucker record at least 1 hits + runs + RBIs?"
    )

    name = dashboard_server._human_market_name("astatc-mlb-lad-nyy-2026-07-17-hrr-kyltuc-gte1")

    assert name == ("Kyle Tucker · 1+ hits + runs + RBIs · Los Angeles Dodgers @ New York Yankees")


def test_unit_value_update_is_atomic_persistent_and_audited(monkeypatch, tmp_path: Path, patch_dash) -> None:
    config_path = tmp_path / "config" / "model.yaml"
    config_path.parent.mkdir()
    config_path.write_text(
        "bankroll:\n  unit_value_usd: 7.5\n  reference_units: 5\n",
        encoding="utf-8",
    )
    data_path = tmp_path / "data"
    patch_dash("CONFIG_FILE", config_path)
    patch_dash("DATA", data_path)

    result = dashboard_server._set_unit_value_usd(25)

    saved = dashboard_server.yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert result["status"] == "ok"
    assert result["previous_unit_value_usd"] == 7.5
    assert result["unit_value_usd"] == 25
    assert saved["bankroll"]["unit_value_usd"] == 25
    events = [json.loads(line) for line in (data_path / "events.jsonl").read_text().splitlines()]
    assert events[-1]["event_type"] == "unit_value_updated"
    assert events[-1]["payload"]["unit_value_usd"] == 25


def test_unit_value_update_rejects_invalid_amounts() -> None:
    with pytest.raises(ValueError, match="between"):
        dashboard_server._set_unit_value_usd(0)


def test_portfolio_history_ignores_everything_before_fixed_start_date(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    history_file = tmp_path / "portfolio_history.json"
    history_file.write_text(
        json.dumps(
            {
                "history_start_date": "2026-07-17",
                "activities": [
                    {
                        "activity_id": "trade:old",
                        "type": "trade",
                        "occurred_at_utc": "2026-07-17T03:59:59Z",
                    },
                    {
                        "activity_id": "trade:new",
                        "type": "trade",
                        "occurred_at_utc": "2026-07-17T04:00:00Z",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    patch_dash("PORTFOLIO_HISTORY_FILE", history_file)

    result = dashboard_server._load_portfolio_history()

    assert result["history_start_date"] == "2026-07-17"
    assert [item["activity_id"] for item in result["activities"]] == ["trade:new"]


def test_portfolio_never_falls_back_to_model_picks_when_authentication_fails(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    patch_dash("PORTFOLIO_HISTORY_FILE", tmp_path / "portfolio_history.json")
    patch_dash("_resolve_runner", lambda: ["model-prediction"])
    monkeypatch.setenv("POLYMARKET_KEY_ID", "test-key")
    monkeypatch.setenv("POLYMARKET_SECRET_KEY", "invalid-secret")
    patch_dash("read_picks", lambda: [{"pick_id": "research-row", "status": "open"}])
    monkeypatch.setattr(
        dashboard_server.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0],
            returncode=3,
            stdout="",
            stderr=json.dumps({"status": "refused", "error": "invalid API secret"}),
        ),
    )

    result = dashboard_server.live_portfolio_view()

    assert result["status"] == "unavailable"
    assert result["open"]["count"] == 0
    assert result["open"]["positions"] == []


def test_pick_quote_freezes_last_valid_pregame_price(monkeypatch, tmp_path: Path, patch_dash) -> None:
    data = tmp_path / "data"
    path = data / "odds" / "wnba" / "2026-07-18" / "polymarket_snapshots.jsonl"
    path.parent.mkdir(parents=True)
    base = {
        "market_slug": "aec-wnba-ny-ind-2026-07-18",
        "market_type": "moneyline",
        "market_state": "MARKET_STATE_OPEN",
        "event_start_utc": "2026-07-19T00:00:00Z",
        "long": {"description": "Liberty", "ask": 0.53},
        "short": {"description": "Fever", "ask": 0.48},
    }
    snapshots = [
        {**base, "observed_at_utc": "2026-07-18T23:56:27Z", "timestamp_valid": True},
        {
            **base,
            "observed_at_utc": "2026-07-19T00:06:16Z",
            "timestamp_valid": False,
            "short": {"description": "Fever", "ask": 0.50},
        },
        {
            **base,
            "observed_at_utc": "2026-07-19T00:07:00Z",
            "timestamp_valid": True,
            "short": {"description": "Fever", "ask": 0.51},
        },
    ]
    path.write_text("\n".join(json.dumps(item) for item in snapshots) + "\n", encoding="utf-8")
    patch_dash("DATA", data)
    row = {
        "league": "WNBA",
        "market_type": "moneyline",
        "away_team": "New York Liberty",
        "home_team": "Indiana Fever",
        "selection": "home",
        "event_start_utc": "2026-07-19T00:00:00Z",
    }

    quote = dashboard_server._pick_quote(row)

    assert quote is not None
    assert quote["ask"] == 0.48
    assert quote["observed_at_utc"] == "2026-07-18T23:56:27Z"
    assert quote["price_role"] == "pregame_close"
    assert quote["seconds_before_start"] == 213


def _mlb_slate_snapshots(day: str, event_start: str) -> list[dict]:
    """Two real games' worth of spread/total snapshots, both using the same
    -1.5 spread line and the same 8.5 total line -- deliberately shaped to
    reproduce the cross-game collision bug found 2026-08-04 while building
    this matching: without an event-identity check, a row for one game
    would match the OTHER game's snapshot purely because the line negation
    happened to line up."""
    base = {
        "market_state": "MARKET_STATE_OPEN",
        "event_start_utc": event_start,
        "observed_at_utc": "2026-08-04T05:15:55Z",
        "timestamp_valid": True,
    }
    return [
        {
            **base,
            "market_type": "spread",
            "market_slug": "asc-mlb-lad-chc-2026-08-04-neg-1pt5",
            "event_title": "Los Angeles Dodgers vs. Chicago Cubs",
            "team": "Los Angeles Dodgers",
            "line": -1.5,
            "long": {"description": "-1.50", "ask": 0.56},
            "short": {"description": "+1.50", "ask": 0.46},
        },
        {
            **base,
            "market_type": "spread",
            "market_slug": "asc-mlb-min-kc-2026-08-04-pos-1pt5",
            "event_title": "Minnesota Twins vs. Kansas City Royals",
            "team": "Minnesota Twins",
            "line": 1.5,
            "long": {"description": "+1.50", "ask": 0.60},
            "short": {"description": "-1.50", "ask": 0.42},
        },
        {
            **base,
            "market_type": "total",
            "market_slug": "tsc-mlb-lad-chc-2026-08-04-8pt5",
            "event_title": "Los Angeles Dodgers vs. Chicago Cubs",
            "team": None,
            "line": 8.5,
            "long": {"description": "Over", "ask": 0.51},
            "short": {"description": "Under", "ask": 0.53},
        },
        {
            **base,
            "market_type": "total",
            "market_slug": "tsc-mlb-min-kc-2026-08-04-8pt5",
            "event_title": "Minnesota Twins vs. Kansas City Royals",
            "team": None,
            "line": 8.5,
            "long": {"description": "Over", "ask": 0.58},
            "short": {"description": "Under", "ask": 0.44},
        },
    ]


def test_pick_quote_matches_the_exact_spread_line_and_team(monkeypatch, tmp_path: Path, patch_dash) -> None:
    """Real bug fixed 2026-08-04: _pick_quote was moneyline-only, so every
    real, sized MLB spread pick returned None ("no exact executable
    Polymarket US market mapping") even when the live market genuinely
    existed. Row picks the SHORT side (Cubs, the opponent of the market's
    own team/line: Dodgers -1.5 means Cubs is +1.5, row.line stores that
    selection-relative +1.5)."""
    day = "2026-08-04"
    event_start = "2026-08-05T00:05:00Z"
    path = tmp_path / "data" / "odds" / "mlb" / day / "polymarket_snapshots.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        "\n".join(json.dumps(item) for item in _mlb_slate_snapshots(day, event_start)) + "\n",
        encoding="utf-8",
    )
    patch_dash("DATA", tmp_path / "data")
    row = {
        "league": "MLB",
        "market_type": "spread",
        "away_team": "Los Angeles Dodgers",
        "home_team": "Chicago Cubs",
        "selection": "home",
        "line": "1.5",
        "event_start_utc": event_start,
    }

    quote = dashboard_server._pick_quote(row)

    assert quote is not None
    assert quote["market_slug"] == "asc-mlb-lad-chc-2026-08-04-neg-1pt5"
    assert quote["side"] == "short"
    assert quote["ask"] == 0.46


def test_pick_quote_matches_the_exact_total_line_and_game(monkeypatch, tmp_path: Path, patch_dash) -> None:
    """Same fix as the spread test, for total -- and specifically exercises
    the cross-game collision this matching must NOT make: two different
    real games both have an 8.5 total line in the fixture, and this row
    must resolve to its own game's snapshot only."""
    day = "2026-08-04"
    event_start = "2026-08-05T00:05:00Z"
    path = tmp_path / "data" / "odds" / "mlb" / day / "polymarket_snapshots.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        "\n".join(json.dumps(item) for item in _mlb_slate_snapshots(day, event_start)) + "\n",
        encoding="utf-8",
    )
    patch_dash("DATA", tmp_path / "data")
    row = {
        "league": "MLB",
        "market_type": "total",
        "away_team": "Minnesota Twins",
        "home_team": "Kansas City Royals",
        "selection": "under",
        "line": "8.5",
        "event_start_utc": event_start,
    }

    quote = dashboard_server._pick_quote(row)

    assert quote is not None
    assert quote["market_slug"] == "tsc-mlb-min-kc-2026-08-04-8pt5"
    assert quote["side"] == "short"
    assert quote["ask"] == 0.44


def test_pick_quote_ignores_soccer_half_time_totals_for_full_match_total(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    day = "2026-09-04"
    event_start = "2026-09-04T23:30:00Z"
    path = tmp_path / "data" / "odds" / "soccer" / day / "polymarket_snapshots.jsonl"
    path.parent.mkdir(parents=True)
    full_snap = {
        "market_slug": "tsc-mls-nyc-nas-2026-09-04-2pt5",
        "market_type": "total",
        "league": "SOCCER",
        "line": 2.5,
        "event_title": "New York City FC vs. Nashville SC",
        "event_start_utc": event_start,
        "observed_at_utc": "2026-09-04T04:35:00Z",
        "timestamp_valid": True,
        "long": {"description": "Over", "ask": 0.54},
        "short": {"description": "Under", "ask": 0.47},
    }
    fh_snap = {
        "market_slug": "tsc-mls-nyc-nas-2026-09-04-fh-2pt5",
        "market_type": "total",
        "league": "SOCCER",
        "line": 2.5,
        "event_title": "New York City FC vs. Nashville SC",
        "event_start_utc": event_start,
        "observed_at_utc": "2026-09-04T04:35:00Z",
        "timestamp_valid": True,
        "long": {"description": "Over", "ask": 0.20},
        "short": {"description": "Under", "ask": 0.80},
    }
    path.write_text(f"{json.dumps(full_snap)}\n{json.dumps(fh_snap)}\n", encoding="utf-8")
    patch_dash("DATA", tmp_path / "data")
    row = {
        "league": "soccer",
        "market_type": "total",
        "away_team": "Nashville SC",
        "home_team": "New York City FC",
        "selection": "over",
        "line": "2.5",
        "event_start_utc": event_start,
    }
    quote = dashboard_server._pick_quote(row)
    assert quote is not None
    assert quote["market_slug"] == "tsc-mls-nyc-nas-2026-09-04-2pt5"
    assert quote["side"] == "long"
    assert quote["ask"] == 0.54


def test_pick_quote_maps_nrfi_and_yrfi_to_exact_no_yes_sides(monkeypatch, tmp_path: Path, patch_dash) -> None:
    data = tmp_path / "data"
    path = data / "odds" / "mlb" / "2026-09-01" / "polymarket_snapshots.jsonl"
    path.parent.mkdir(parents=True)
    snapshot = {
        "event_title": "Philadelphia Phillies vs. Arizona Diamondbacks",
        "event_start_utc": "2026-09-02T01:40:00Z",
        "observed_at_utc": "2026-09-01T21:00:00Z",
        "timestamp_valid": True,
        "market_state": "MARKET_STATE_OPEN",
        "market_type": "nrfi",
        "market_slug": "astatc-mlb-phi-az-2026-09-01-yrfi",
        "line": 1,
        "long": {"description": "Yes", "ask": 0.45},
        "short": {"description": "No", "ask": 0.56},
    }
    path.write_text(json.dumps(snapshot) + "\n", encoding="utf-8")
    patch_dash("DATA", data)
    base_row = {
        "league": "MLB",
        "market_type": "nrfi",
        "away_team": "Philadelphia Phillies",
        "home_team": "Arizona Diamondbacks",
        "event_start_utc": "2026-09-02T01:40:00Z",
    }

    nrfi = dashboard_server._pick_quote({**base_row, "selection": "nrfi", "line": "0.5"})
    yrfi = dashboard_server._pick_quote({**base_row, "selection": "yrfi", "line": "0.5"})

    assert nrfi is not None and nrfi["side"] == "short" and nrfi["ask"] == 0.56
    assert yrfi is not None and yrfi["side"] == "long" and yrfi["ask"] == 0.45


def test_pick_quote_never_cross_matches_another_games_spread_line(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    """Direct regression test for the bug caught while building this fix
    (never shipped): _spread_side_for_row's line-negation branch, before
    _row_matches_snapshot_event existed, matched ANY other game's spread
    whose line happened to be the exact negation of this row's line. A row
    for a team not present in either fixture game must return None, not
    silently pick one of them."""
    day = "2026-08-04"
    event_start = "2026-08-05T00:05:00Z"
    path = tmp_path / "data" / "odds" / "mlb" / day / "polymarket_snapshots.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        "\n".join(json.dumps(item) for item in _mlb_slate_snapshots(day, event_start)) + "\n",
        encoding="utf-8",
    )
    patch_dash("DATA", tmp_path / "data")
    row = {
        "league": "MLB",
        "market_type": "spread",
        "away_team": "Seattle Mariners",
        "home_team": "Oakland Athletics",
        "selection": "away",
        "line": "1.5",
        "event_start_utc": event_start,
    }

    assert dashboard_server._pick_quote(row) is None


def test_pick_quote_maps_soccer_moneyline_to_exact_team_win_contract(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    data = tmp_path / "data"
    path = data / "odds" / "soccer" / "2026-09-01" / "polymarket_snapshots.jsonl"
    path.parent.mkdir(parents=True)
    base = {
        "event_title": "Londrina EC vs. EC Juventude",
        "event_start_utc": "2026-09-01T22:30:00Z",
        "observed_at_utc": "2026-09-01T19:30:00Z",
        "timestamp_valid": True,
        "market_state": "MARKET_STATE_OPEN",
        "market_type": "team_win",
        "line": None,
        "long": {"description": "Yes", "ask": 0.31},
        "short": {"description": "No", "ask": 0.71},
    }
    snapshots = [
        {**base, "market_slug": "atc-brb-lon-juv-2026-09-01-lon", "team": "Londrina EC"},
        {**base, "market_slug": "atc-brb-lon-juv-2026-09-01-draw", "team": None},
        {**base, "market_slug": "atc-brb-lon-juv-2026-09-01-juv", "team": "EC Juventude"},
    ]
    path.write_text("\n".join(json.dumps(item) for item in snapshots) + "\n", encoding="utf-8")
    patch_dash("DATA", data)

    quote = dashboard_server._pick_quote(
        {
            "league": "SOCCER",
            "market_type": "moneyline",
            "away_team": "Juventude",
            "home_team": "Londrina",
            "selection": "home",
            "event_start_utc": "2026-09-01T22:30:00Z",
        }
    )

    assert quote is not None
    assert quote["market_slug"] == "atc-brb-lon-juv-2026-09-01-lon"
    assert quote["side"] == "long"
    assert quote["ask"] == 0.31


def test_pick_quote_matches_tennis_player_when_exchange_omits_middle_name(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    data = tmp_path / "data"
    path = data / "odds" / "tennis" / "2026-09-01" / "polymarket_snapshots.jsonl"
    path.parent.mkdir(parents=True)
    snapshot = {
        "event_title": "Adolfo Vallejo vs. Gael Monfils",
        "event_start_utc": "2026-09-01T23:00:00Z",
        "observed_at_utc": "2026-09-01T19:30:00Z",
        "timestamp_valid": True,
        "market_state": "MARKET_STATE_OPEN",
        "market_type": "moneyline",
        "market_slug": "aec-atp-adoval-gaemon-2026-08-30",
        "long": {"description": "Adolfo Vallejo", "ask": 0.44},
        "short": {"description": "Gael Monfils", "ask": 0.58},
    }
    path.write_text(json.dumps(snapshot) + "\n", encoding="utf-8")
    patch_dash("DATA", data)

    quote = dashboard_server._pick_quote(
        {
            "league": "TENNIS",
            "market_type": "moneyline",
            "away_team": "Gael Monfils",
            "home_team": "Adolfo Daniel Vallejo",
            "selection": "home",
            "event_start_utc": "2026-09-01T23:00:00Z",
        }
    )

    assert quote is not None
    assert quote["market_slug"] == "aec-atp-adoval-gaemon-2026-08-30"
    assert quote["side"] == "long"
    assert quote["ask"] == 0.44


def test_filled_entry_uses_selected_side_exchange_fill(monkeypatch, patch_dash) -> None:
    patch_dash(
        "_load_orders",
        lambda: {
            "orders": [
                {
                    "pick_id": "indiana",
                    "action": "buy",
                    "status": "filled",
                    "market_slug": "aec-wnba-ny-ind-2026-07-18",
                    "side": "short",
                    "price": 0.44,
                    "size_shares": 25.56,
                    "cum_quantity": 25.56,
                    "submitted_at_utc": "2026-07-18T15:44:02Z",
                }
            ]
        },
    )
    patch_dash(
        "_load_portfolio_history",
        lambda: {
            "activities": [
                {
                    "activity_id": "trade:fill",
                    "type": "trade",
                    "market_slug": "aec-wnba-ny-ind-2026-07-18",
                    "occurred_at_utc": "2026-07-18T15:52:08Z",
                    "price": 0.56,
                    "quantity": 25.56,
                },
                {
                    "activity_id": "trade:resolution",
                    "type": "trade",
                    "market_slug": "aec-wnba-ny-ind-2026-07-18",
                    "occurred_at_utc": "2026-07-19T02:01:55Z",
                    "price": 0.01,
                    "quantity": 25.56,
                },
            ]
        },
    )

    entry = dashboard_server._filled_entry_for_pick({"pick_id": "indiana"})

    assert entry == {
        "price": 0.44,
        "basis": "exchange_trade",
        "side": "short",
        "market_slug": "aec-wnba-ny-ind-2026-07-18",
        "activity_id": "trade:fill",
    }


def test_short_activity_displays_selected_price_and_pnl() -> None:
    links = {
        ("aec-wnba-ny-ind-2026-07-18", "short"): {
            "pick_id": "indiana",
            "side": "short",
            "model_version": "wnba-v3",
        }
    }
    activity = dashboard_server._normalize_live_activity(
        {
            "trade": {
                "id": "resolution-trade",
                "marketSlug": "aec-wnba-ny-ind-2026-07-18",
                "price": {"value": "0.01", "currency": "USD"},
                "qtyDecimal": "25.56",
                "realizedPnl": {"value": "-11.23", "currency": "USD"},
                "updateTime": "2026-07-19T02:01:55Z",
            }
        },
        links,
    )

    assert activity["outcome_side"] == "short"
    assert activity["price"] == 0.99
    assert activity["exchange_price"] == 0.01
    assert activity["realized_pnl_usd"] == 11.23
    assert activity["exchange_realized_pnl_usd"] == -11.23
    assert activity["model_pick"]["pick_id"] == "indiana"

    ordinary_trade = dashboard_server._selected_short_pnl(0.38, -6.36)
    assert ordinary_trade == -6.36


def test_settlement_reports_realized_delta_not_cumulative_total() -> None:
    activity = dashboard_server._normalize_live_activity(
        {
            "positionResolution": {
                "marketSlug": "example",
                "side": "POSITION_RESOLUTION_SIDE_LONG",
                "updateTime": "2026-07-19T02:00:00Z",
                "beforePosition": {"realized": {"value": "4.00"}},
                "afterPosition": {"realized": {"value": "9.50"}},
            }
        },
        {},
    )

    assert activity["realized_pnl_usd"] == 5.5
    assert activity["cumulative_realized_pnl_usd"] == 9.5
    assert activity["pnl_basis"] == "position_realized_delta"


def test_team_total_history_name_uses_exact_exchange_question(monkeypatch, patch_dash) -> None:
    patch_dash(
        "_public_market_question",
        lambda slug: "Will France score more than 0.5 goals in the first half of FRA vs ENG?",
    )

    name = dashboard_server._human_market_name("tsc-fwc-fra-eng-2026-07-18-ttg-fh-fra-0pt5")

    assert name == "Will France score more than 0.5 goals in the first half of FRA vs ENG"


def test_cached_short_trade_is_side_adjusted_in_history_summary(monkeypatch, patch_dash) -> None:
    links = {
        ("aec-wnba-ny-ind-2026-07-18", "short"): {
            "pick_id": "indiana",
            "side": "short",
            "model_version": "wnba-v3",
        }
    }
    patch_dash("_human_market_name", lambda slug, title="": slug)

    summary = dashboard_server._portfolio_history_summary(
        [
            {
                "activity_id": "trade:legacy",
                "type": "trade",
                "market_slug": "aec-wnba-ny-ind-2026-07-18",
                "price": 0.56,
                "quantity": 25.56,
                "realized_pnl_usd": None,
                "outcome_side": None,
                "model_pick": None,
            }
        ],
        "cached",
        links,
    )

    trade = summary["activities"][0]
    assert trade["price"] == 0.44
    assert trade["exchange_price"] == 0.56
    assert trade["outcome_side"] == "short"
    assert trade["model_pick"]["pick_id"] == "indiana"


def test_sell_refuses_once_the_game_has_already_started(monkeypatch, patch_dash) -> None:
    """Operator directive, 2026-08-01: _pick_quote never returns a snapshot
    observed at or after event_start_utc, so once a game starts the only
    available quote is a frozen pregame snapshot that can never update
    again. Validating a resting sell's "don't cross the bid" check against
    that frozen number would be actively misleading -- unlike ordinary
    pregame staleness, which sells are still allowed to try against."""
    pick = {
        "pick_id": "held-in-progress",
        "status": "open",
        "record_type": "QUALIFIED_SHADOW_CALL",
        "units": 1.0,
        "event_start_utc": "2020-01-01T00:00:00Z",
    }
    patch_dash("read_picks", lambda: [pick])
    patch_dash(
        "_decorate_pick",
        lambda row: {
            **row,
            "buy_ready": True,
            "buy_block_reason": "ready",
            "quote": {"market_slug": "mlb-example", "side": "long", "bid": 0.30, "ask": 0.33},
        },
    )

    result = dashboard_server.preview_order(
        {"pick_id": "held-in-progress", "action": "sell", "price": 0.50, "size_shares": 10}
    )

    assert result["status"] == "refused"
    assert "already started" in result["error"]


@pytest.mark.parametrize("bad_start", [None, "not-a-time", "2099-01-01T00:00:00"])
def test_sell_refuses_when_the_row_start_is_unreadable(monkeypatch, patch_dash, bad_start) -> None:
    """A resting sell is validated against a quote that is only meaningful pregame, so a row whose
    start cannot be read is treated as started, with a reason that names the real problem."""
    pick = {
        "pick_id": "held-no-start",
        "status": "open",
        "record_type": "QUALIFIED_SHADOW_CALL",
        "units": 1.0,
        "event_start_utc": bad_start,
    }
    patch_dash("read_picks", lambda: [pick])
    patch_dash(
        "_decorate_pick",
        lambda row: {
            **row,
            "buy_ready": True,
            "buy_block_reason": "ready",
            "quote": {"market_slug": "mlb-example", "side": "long", "bid": 0.30, "ask": 0.33},
        },
    )

    result = dashboard_server.preview_order(
        {"pick_id": "held-no-start", "action": "sell", "price": 0.50, "size_shares": 10}
    )

    assert result["status"] == "refused"
    assert "start time unreadable" in result["error"]
    assert "already started" not in result["error"]


def test_submit_sell_refuses_when_the_start_became_unreadable(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    pick = {
        "pick_id": "held-race-unreadable",
        "status": "open",
        "record_type": "QUALIFIED_SHADOW_CALL",
        "units": 1.0,
        "event_start_utc": "2099-01-01T00:00:00Z",
    }
    patch_dash("read_picks", lambda: [pick])
    patch_dash(
        "_decorate_pick",
        lambda row: {
            **row,
            "buy_ready": True,
            "buy_block_reason": "ready",
            "quote": {"market_slug": "mlb-example", "side": "long", "bid": 0.30, "ask": 0.33},
        },
    )
    patch_dash("ORDERS_FILE", tmp_path / "orders.json")

    preview = dashboard_server.preview_order(
        {"pick_id": "held-race-unreadable", "action": "sell", "price": 0.50, "size_shares": 10}
    )
    assert preview["status"] == "preview"

    pick["event_start_utc"] = "garbage"
    patch_dash(
        "_pick_quote",
        lambda row, refusals=None: {"market_slug": "mlb-example", "side": "long", "bid": 0.30, "ask": 0.33},
    )

    result = dashboard_server.submit_order({"nonce": preview["nonce"]})

    assert result["status"] == "refused"
    assert "start time unreadable" in result["error"]


def test_sell_still_allowed_before_the_game_starts(monkeypatch, patch_dash) -> None:
    pick = {
        "pick_id": "held-pregame",
        "status": "open",
        "record_type": "QUALIFIED_SHADOW_CALL",
        "units": 1.0,
        "event_start_utc": "2099-01-01T00:00:00Z",
    }
    patch_dash("read_picks", lambda: [pick])
    patch_dash(
        "_decorate_pick",
        lambda row: {
            **row,
            "buy_ready": True,
            "buy_block_reason": "ready",
            "quote": {"market_slug": "mlb-example", "side": "long", "bid": 0.30, "ask": 0.33},
        },
    )

    result = dashboard_server.preview_order(
        {"pick_id": "held-pregame", "action": "sell", "price": 0.50, "size_shares": 10}
    )

    assert result["status"] == "preview"


def test_submit_sell_also_refuses_once_the_game_has_already_started(
    monkeypatch, tmp_path: Path, patch_dash
) -> None:
    # A preview created before the game started, then submitted after it
    # started, must be caught at submission time too -- not just preview
    # time -- since state can change between the two calls.
    pick = {
        "pick_id": "held-race",
        "status": "open",
        "record_type": "QUALIFIED_SHADOW_CALL",
        "units": 1.0,
        "event_start_utc": "2099-01-01T00:00:00Z",
    }
    patch_dash("read_picks", lambda: [pick])
    patch_dash(
        "_decorate_pick",
        lambda row: {
            **row,
            "buy_ready": True,
            "buy_block_reason": "ready",
            "quote": {"market_slug": "mlb-example", "side": "long", "bid": 0.30, "ask": 0.33},
        },
    )
    patch_dash("ORDERS_FILE", tmp_path / "orders.json")

    preview = dashboard_server.preview_order(
        {"pick_id": "held-race", "action": "sell", "price": 0.50, "size_shares": 10}
    )
    assert preview["status"] == "preview"

    # Game has since started -- flip the row and the quote lookup used by submit_order.
    pick["event_start_utc"] = "2020-01-01T00:00:00Z"
    patch_dash(
        "_pick_quote",
        lambda row, refusals=None: {"market_slug": "mlb-example", "side": "long", "bid": 0.30, "ask": 0.33},
    )

    result = dashboard_server.submit_order({"nonce": preview["nonce"]})

    assert result["status"] == "refused"
    assert "already started" in result["error"]


def test_pnl_fallback_formula_matches_pricing_profit_units() -> None:
    """dashboard_server.py has zero dependencies on the model_prediction
    package by design (kept runnable standalone) -- so _decorate_pick's
    P&L fallback (american_odds -> P&L, used only when a settled row is
    somehow missing a real pnl_units/research_pnl_units, which never
    happens against real data as of 2026-08-01) is a hand-maintained
    second copy of pricing.profit_units's math, not an import. This test
    is the safeguard: it fails loudly the moment the two diverge, across a
    representative sweep of American odds and unit sizes."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from model_prediction.domain import PickResult
    from model_prediction.pricing import american_to_decimal, profit_units

    def dashboard_formula(units: float, odds: int, result: str) -> float:
        if odds > 0:
            pnl = units * odds / 100
        else:
            pnl = units * 100 / abs(odds)
        if result == "loss":
            pnl = -units
        return pnl

    for odds in (-500, -200, -110, 100, 150, 300, 1000):
        for units in (0.5, 1.0, 1.25, 1.75, 2.0):
            for result, pick_result in (("win", PickResult.WIN), ("loss", PickResult.LOSS)):
                dashboard_value = dashboard_formula(units, odds, result)
                real_value = profit_units(pick_result, units, american_to_decimal(odds))
                assert dashboard_value == pytest.approx(real_value), (
                    f"diverged at odds={odds}, units={units}, result={result}: "
                    f"dashboard={dashboard_value} vs pricing.profit_units={real_value}"
                )


def test_decorated_pick_preserves_recorded_zero_pnl_and_zero_units(patch_dash) -> None:
    patch_dash("_pick_quote", lambda _row, _refusals=None: {"ask": 0.20})
    patch_dash("_order_readiness", lambda *_: (False, "not executable"))
    patch_dash("_latest_order_for_pick", lambda *_: None)
    patch_dash("_manual_research_eligibility", lambda _: (False, "no"))
    patch_dash("_filled_entry_for_pick", lambda *_: None)
    patch_dash("_suggested_units", lambda _: 1.5)
    row = {
        "pick_id": "zero-pnl",
        "status": "settled",
        "result": "push",
        "sportsbook": "polymarket_us",
        "units": 0.0,
        "pnl_units": 0.0,
        "market_implied_probability": 0.40,
    }

    decorated = dashboard_server._decorate_pick(row)

    assert decorated["pnl_units"] == 0.0
    assert decorated["display_pnl_units"] == 0.0


def test_decorated_pick_does_not_invent_size_or_zero_pnl_for_unscored_result(patch_dash) -> None:
    patch_dash("_pick_quote", lambda _row, _refusals=None: {"ask": 0.20})
    patch_dash("_order_readiness", lambda *_: (False, "not executable"))
    patch_dash("_latest_order_for_pick", lambda *_: None)
    patch_dash("_manual_research_eligibility", lambda _: (False, "no"))
    patch_dash("_filled_entry_for_pick", lambda *_: None)
    patch_dash("_suggested_units", lambda _: 1.5)
    row = {
        "pick_id": "unscored-win",
        "status": "settled",
        "result": "win",
        "decision": "NO_CALL",
        "reason_code": "NO_CALL_MARKET_PRICE_UNAVAILABLE",
        "sportsbook": "market_unavailable",
        "units": 0.0,
        "pnl_units": 0.0,
    }

    decorated = dashboard_server._decorate_pick(row)

    assert decorated["display_units"] == 0.0
    assert decorated["display_pnl_units"] is None
    assert decorated["performance_scored"] is False
    assert decorated["economics_status"] == "unscored_no_price"


@pytest.mark.parametrize(
    ("sportsbook", "decision_price", "decimal_odds", "expected"),
    [
        ("consensus", 0.40, 2.50, 1.50),
        ("polymarket_us", 0.40, 1.909091, 1.50),
    ],
)
def test_decorated_pick_fallback_uses_decision_price_not_current_quote(
    sportsbook, decision_price, decimal_odds, expected, patch_dash
) -> None:
    patch_dash("_pick_quote", lambda _row, _refusals=None: {"ask": 0.20})
    patch_dash("_order_readiness", lambda *_: (False, "not executable"))
    patch_dash("_latest_order_for_pick", lambda *_: None)
    patch_dash("_manual_research_eligibility", lambda _: (False, "no"))
    patch_dash("_filled_entry_for_pick", lambda *_: None)
    row = {
        "pick_id": "legacy-missing-pnl",
        "status": "settled",
        "result": "win",
        "sportsbook": sportsbook,
        "units": 1.0,
        "pnl_units": None,
        "research_pnl_units": None,
        "decision_raw_implied_probability": decision_price,
        "decision_decimal_odds": decimal_odds,
    }

    decorated = dashboard_server._decorate_pick(row)

    assert decorated["display_pnl_units"] == expected


def test_daily_action_routes_through_supervisor_not_run_daily_script() -> None:
    """Consolidation P0-2: the dashboard is not a second scheduler. The
    daily action must ask the supervisor — whose lease coalesces with the
    launchd job — never execute scripts/run_daily.sh itself."""
    cmd = dashboard_server._action_command("daily", {})
    joined = " ".join(cmd)
    assert "run_supervisor" in joined
    assert "run_daily.sh" not in joined
    assert "run" in cmd and "daily" in cmd


def test_exit_75_is_a_coalesced_skip_not_a_failure() -> None:
    """P0-2: a manual trigger landing during the scheduled run must come
    back as a skip (daily_lock LOCK_BUSY_EXIT convention), never as a
    failed job."""
    assert dashboard_server._job_status_for_returncode(0) == "ok"
    assert dashboard_server._job_status_for_returncode(1) == "failed"
    assert dashboard_server._job_status_for_returncode(75) == "skipped"


def test_job_history_survives_restart(monkeypatch, tmp_path: Path, patch_dash) -> None:
    """Consolidation P1: without startup hydration the first persist after
    a restart wipes every pre-restart job. Hydration must load A/B/C,
    normalize a persisted 'running' job to 'interrupted', never resurrect
    started_monotonic, and a later persist must keep all of them."""
    patch_dash("JOBS_FILE", tmp_path / "jobs.json")
    dashboard_server.JOBS_FILE.write_text(
        json.dumps(
            {
                "a": {"job_id": "a", "action": "daily", "status": "ok", "started_at": "t1"},
                "b": {
                    "job_id": "b",
                    "action": "flat_forecast",
                    "status": "running",
                    "started_at": "t2",
                },
                "c": {
                    "job_id": "c",
                    "action": "main_forecast",
                    "status": "failed",
                    "started_at": "t3",
                },
            }
        ),
        encoding="utf-8",
    )
    dashboard_server._JOBS.clear()
    dashboard_server._hydrate_jobs()

    assert set(dashboard_server._JOBS) == {"a", "b", "c"}
    assert dashboard_server._JOBS["b"]["status"] == "interrupted"
    assert "restarted" in dashboard_server._JOBS["b"]["error"]
    assert "started_monotonic" not in dashboard_server._JOBS["b"]

    # A new job plus persist must keep the history, not replace it.
    with dashboard_server._JOBS_LOCK:
        dashboard_server._JOBS["d"] = {
            "job_id": "d",
            "action": "daily",
            "status": "running",
            "started_at": "t4",
            "started_monotonic": 1.0,
        }
    dashboard_server._persist_jobs()
    reloaded = json.loads(dashboard_server.JOBS_FILE.read_text(encoding="utf-8"))
    assert set(reloaded) == {"a", "b", "c", "d"}


def test_drawdown_endpoint():
    from io import BytesIO
    from unittest.mock import Mock

    handler = dashboard_server.Handler.__new__(dashboard_server.Handler)
    handler.path = "/api/drawdown"
    handler.headers = {}
    handler.wfile = BytesIO()
    handler.send_response = Mock()
    handler.send_header = Mock()
    handler.end_headers = Mock()

    handler.do_GET()

    response_bytes = handler.wfile.getvalue()
    assert len(response_bytes) > 0
    data = json.loads(response_bytes.decode("utf-8"))
    assert "total_settled_picks" in data
    assert "max_drawdown_units" in data
    assert "current_drawdown_units" in data


def test_export_picks_endpoint(patch_dash):
    from io import BytesIO
    from unittest.mock import Mock

    # Stub the ledger: the real one is machine-local, so a clean checkout exported an empty body.
    patch_dash("read_picks", lambda: [{"pick_id": "p1", "sport": "NBA"}])
    handler = dashboard_server.Handler.__new__(dashboard_server.Handler)
    handler.path = "/api/export/picks?ledger=main"
    handler.headers = {}
    handler.wfile = BytesIO()
    handler.send_response = Mock()
    handler.send_header = Mock()
    handler.end_headers = Mock()

    handler.do_GET()

    assert handler.wfile.getvalue().decode("utf-8").splitlines() == ["pick_id,sport", "p1,NBA"]


def test_explain_pick_endpoint():
    from io import BytesIO
    from unittest.mock import Mock

    handler = dashboard_server.Handler.__new__(dashboard_server.Handler)
    handler.path = "/api/picks/explanation?pick_id=nonexistent"
    handler.headers = {}
    handler.wfile = BytesIO()
    handler.send_response = Mock()
    handler.send_header = Mock()
    handler.end_headers = Mock()

    handler.do_GET()

    response_bytes = handler.wfile.getvalue()
    assert len(response_bytes) > 0
    data = json.loads(response_bytes.decode("utf-8"))
    assert data.get("status") == "not_found"


def test_post_loss_review_alerts():
    from model_prediction.dashboard.status import _post_loss_review_alerts

    # 3 consecutive unreviewed losses for mlb-model-v1
    sample_picks = [
        {
            "pick_id": "p1",
            "sport": "MLB",
            "model_version": "mlb-v1",
            "status": "settled",
            "result": "loss",
            "review_status": "none",
        },
        {
            "pick_id": "p2",
            "sport": "MLB",
            "model_version": "mlb-v1",
            "status": "settled",
            "result": "loss",
            "review_status": "none",
        },
        {
            "pick_id": "p3",
            "sport": "MLB",
            "model_version": "mlb-v1",
            "status": "settled",
            "result": "loss",
            "review_status": "none",
        },
    ]

    res = _post_loss_review_alerts(sample_picks)
    assert res["pending_reviews_count"] == 3
    assert len(res["alerts"]) == 1
    assert res["alerts"][0]["sport"] == "MLB"
    assert res["alerts"][0]["consecutive_losses"] == 3


def test_pick_quote_resolves_inverted_tennis_player_names(tmp_path: Path, patch_dash, monkeypatch) -> None:
    from model_prediction.dashboard.backtests import _pick_quote

    # The snapshot below is written under tmp_path, so the quote lookup must read there and not the repo's
    # data/ or the operator's runtime root (it never did, so these passed only where that data existed).
    patch_dash("DATA", tmp_path / "data")
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path / "runtime"))

    day = "2026-09-04"
    event_start = "2026-09-04T17:00:00Z"
    path = tmp_path / "data" / "odds" / "tennis" / day / "polymarket_snapshots.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "event_title": "Yibing Wu vs. Carlos Alcaraz",
        "market_slug": "aec-atp-yibwu-caralc-2026-09-04",
        "market_type": "moneyline",
        "long": {"description": "Yibing Wu", "ask": 0.08},
        "short": {"description": "Carlos Alcaraz", "ask": 0.93},
        "observed_at_utc": "2026-09-04T05:00:00Z",
    }
    path.write_text(json.dumps(snapshot) + "\n", encoding="utf-8")

    row = {
        "pick_id": "test_tennis_invert",
        "sport": "tennis",
        "market_type": "moneyline",
        "event_start_utc": event_start,
        "away_team": "Carlos Alcaraz",
        "home_team": "Wu Yibing",
        "selection": "away",
    }
    quote = _pick_quote(row)
    assert quote is not None
    assert quote["market_slug"] == "aec-atp-yibwu-caralc-2026-09-04"
    assert quote["side"] == "short"


def test_pick_quote_resolves_parenthesized_soccer_team_names(tmp_path: Path, patch_dash, monkeypatch) -> None:
    from model_prediction.dashboard.backtests import _pick_quote

    # The snapshot below is written under tmp_path, so the quote lookup must read there and not the repo's
    # data/ or the operator's runtime root (it never did, so these passed only where that data existed).
    patch_dash("DATA", tmp_path / "data")
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path / "runtime"))

    day = "2026-09-04"
    event_start = "2026-09-04T23:00:00Z"
    path = tmp_path / "data" / "odds" / "soccer" / day / "polymarket_snapshots.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "event_title": "Ferro Carril Oeste vs. Mitre Santiago del Estero",
        "market_slug": "atc-arg2-fco-cam-2026-09-05-cam",
        "market_type": "team_win",
        "team": "Mitre Santiago del Estero",
        "long": {"description": "Yes", "ask": 0.59},
        "short": {"description": "No", "ask": 0.43},
        "observed_at_utc": "2026-09-04T05:00:00Z",
    }
    path.write_text(json.dumps(snapshot) + "\n", encoding="utf-8")

    row = {
        "pick_id": "test_soccer_paren",
        "sport": "soccer",
        "market_type": "moneyline",
        "event_start_utc": event_start,
        "away_team": "Mitre (Santiago del Estero)",
        "home_team": "Ferro Carril Oeste",
        "selection": "away",
    }
    quote = _pick_quote(row)
    assert quote is not None
    assert quote["market_slug"] == "atc-arg2-fco-cam-2026-09-05-cam"
    assert quote["side"] == "long"


def test_cache_warmer_builds_every_entry_without_failures(monkeypatch):
    # performance() takes a picks list, so warming it bare failed on every
    # dashboard start; this runs each warmer entry against stub readers.
    messages: list[str] = []
    monkeypatch.setattr(dashboard_server, "_log", messages.append)
    dashboard_server._CACHE.clear()
    for name in (
        "status",
        "matrix",
        "production_evidence",
        "model_ledger_comparison",
        "dashboard_picks",
        "read_flat_picks",
    ):
        monkeypatch.setattr(dashboard_server, name, dict)
    monkeypatch.setattr(dashboard_server, "read_picks", list)
    monkeypatch.setattr(dashboard_server, "_load_archive", lambda: {"pick_ids": []})

    dashboard_server._warm_caches()

    assert messages == []
    assert "performance:all" in dashboard_server._CACHE
    dashboard_server._CACHE.clear()


def test_warm_builds_never_overlap(monkeypatch):
    import time

    messages: list[str] = []
    monkeypatch.setattr(dashboard_server, "_log", messages.append)
    dashboard_server._CACHE.clear()

    guard = threading.Lock()
    state = {"active": 0, "peak": 0}

    def _tracking_builder(*args, **kwargs):
        with guard:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.05)
        with guard:
            state["active"] -= 1
        return {}

    for name in (
        "status",
        "matrix",
        "production_evidence",
        "model_ledger_comparison",
        "dashboard_picks",
        "read_flat_picks",
        "performance_for_sport",
    ):
        monkeypatch.setattr(dashboard_server, name, _tracking_builder)
    monkeypatch.setattr(dashboard_server, "read_picks", list)
    monkeypatch.setattr(dashboard_server, "_load_archive", lambda: {"pick_ids": []})

    dashboard_server._warm_caches()

    assert state["peak"] == 1
    assert messages == []
    for key in (
        "status",
        "matrix",
        "production-evidence",
        "model-ledgers",
        "picks",
        "flat-picks",
        "performance:all",
    ):
        assert key in dashboard_server._CACHE
    dashboard_server._CACHE.clear()


def _remove_mutation(pick_id: str, operation_id: str):
    from model_prediction.runtime_ledger_store import LedgerMutation

    return LedgerMutation(
        pick_id=pick_id,
        operation_id=operation_id,
        ledger_tier="main",
        sport="tennis",
        event_type="remove",
        created_at_utc="2026-11-22T00:00:00Z",
        status="removed",
    )


def test_fingerprint_signal_tracks_canonical_ledger_events(monkeypatch, tmp_path):
    from model_prediction.runtime_ledger_store import RuntimeLedgerStore
    from model_prediction.runtime_paths import RuntimePaths

    paths = RuntimePaths.for_test(tmp_path)
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(paths.runtime_root))
    store = RuntimeLedgerStore(paths)
    try:
        store.apply(_remove_mutation("pick-a", "op-a"))
        first = dashboard_server._canonical_ledger_signal()
        assert first >= 1

        store.apply(_remove_mutation("pick-b", "op-b"))
        second = dashboard_server._canonical_ledger_signal()
        assert second > first
    finally:
        store.close()


def test_fingerprint_signal_fails_soft_without_ledger(monkeypatch, tmp_path):
    root = tmp_path / "empty-runtime"
    root.mkdir()
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(root))
    assert dashboard_server._canonical_ledger_signal() == -1
    # A read-only open must never create the database file.
    assert not (root / "ledgers" / "ledgers.db").exists()

    monkeypatch.delenv("MODEL_PREDICTION_RUNTIME_ROOT")
    assert dashboard_server._canonical_ledger_signal() == -1


_FOREVER_WARMER_CHILD = textwrap.dedent(
    """
    import sys
    import threading
    import time
    from pathlib import Path

    tmp = Path(sys.argv[1])
    import dashboard_server as d
    from model_prediction.dashboard import common

    common.LOG_FILE = tmp / "server.log"
    common._SNAPSHOT_FILE = tmp / "cache_snapshot.pkl"
    d.LOG_FILE = common.LOG_FILE
    for name in (
        "status",
        "matrix",
        "production_evidence",
        "model_ledger_comparison",
        "dashboard_picks",
        "read_flat_picks",
        "performance_for_sport",
    ):
        setattr(d, name, lambda *args, **kwargs: {})
    d.read_picks = list
    d._load_archive = lambda: {"pick_ids": []}
    d._warm_fingerprint = lambda: ("w6z-fixed",)

    threading.Thread(
        target=d._warm_caches, kwargs={"forever": True}, daemon=True, name="cache-warmer"
    ).start()

    keys = (
        "status",
        "matrix",
        "production-evidence",
        "model-ledgers",
        "picks",
        "flat-picks",
        "performance:all",
    )
    deadline = time.monotonic() + 20
    while not all(key in d._CACHE for key in keys):
        if time.monotonic() > deadline:
            sys.stderr.write("warmer never filled the cache\\n")
            sys.exit(3)
        time.sleep(0.05)
    print("WARMED", flush=True)
    """
)


def test_forever_warmer_does_not_block_interpreter_exit(tmp_path: Path) -> None:
    # The hang only shows at interpreter shutdown (concurrent.futures joins its
    # executor workers in an atexit hook), so this must be a subprocess with a
    # timeout. A hung pytest run is never an acceptable red.
    root = Path(dashboard_server.__file__).resolve().parent
    env = {key: value for key, value in os.environ.items() if not key.startswith("MODEL_PREDICTION_")}
    # Keep RuntimePaths off the repo .env (live runtime root and credentials), as
    # conftest does for this process.
    env["MODEL_PREDICTION_SKIP_DOTENV"] = "1"
    # pytest's pythonpath setting does not reach a child process.
    env["PYTHONPATH"] = os.pathsep.join([str(root), str(root / "src")])
    try:
        result = subprocess.run(
            [sys.executable, "-c", _FOREVER_WARMER_CHILD, str(tmp_path)],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            "child hung at interpreter exit (a forever warm loop was joined at shutdown)\n"
            f"stdout: {exc.stdout!r}\nstderr: {exc.stderr!r}"
        )

    assert result.returncode == 0, f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    assert "WARMED" in result.stdout
    log = tmp_path / "server.log"
    if log.exists():
        assert "failed" not in log.read_text(encoding="utf-8")


_SNAPSHOT_BURST_CHILD = _FOREVER_WARMER_CHILD.replace(
    "threading.Thread(\n",
    """saved = []
d._cache_snapshot_save = lambda keys: saved.append(sorted(keys))
d._SNAPSHOT_QUIET_SECONDS = 1.0
d._warm_sleep = lambda seconds, seen_wake=None: time.sleep(0.05)

threading.Thread(
""",
    1,
) + """time.sleep(3)
print("SAVES", len(saved), len(saved[0]) if saved else 0)
"""


def test_forever_warmer_saves_the_snapshot_once_per_burst(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("MODEL_PREDICTION_")}
    env["MODEL_PREDICTION_SKIP_DOTENV"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(root), str(root / "src")])
    result = subprocess.run(
        [sys.executable, "-c", _SNAPSHOT_BURST_CHILD, str(tmp_path)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    assert "WARMED" in result.stdout
    assert "SAVES 1 7" in result.stdout, result.stdout


_SNAPSHOT_RETRY_CHILD = _FOREVER_WARMER_CHILD.replace(
    "threading.Thread(\n",
    """attempts = []
def save(keys):
    attempts.append(time.monotonic())
    if len(attempts) <= int(sys.argv[2]):
        raise OSError("disk full")
d._cache_snapshot_save = save
d._SNAPSHOT_QUIET_SECONDS = 1.0
d._warm_sleep = lambda seconds, seen_wake=None: time.sleep(0.05)

threading.Thread(
""",
    1,
) + """time.sleep(4)
print("ATTEMPTS", len(attempts), min((b - a for a, b in zip(attempts, attempts[1:])), default=0.0))
"""


@pytest.mark.parametrize("failures", [1, 1000])
def test_a_failed_snapshot_save_is_retried_after_the_quiet_interval(tmp_path, failures):
    root = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("MODEL_PREDICTION_")}
    env["MODEL_PREDICTION_SKIP_DOTENV"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(root), str(root / "src")])
    result = subprocess.run(
        [sys.executable, "-c", _SNAPSHOT_RETRY_CHILD, str(tmp_path), str(failures)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    attempts, gap = result.stdout.split("ATTEMPTS")[1].split()[:2]
    if failures == 1:
        assert int(attempts) == 2, result.stdout  # one retry, then nothing left to save
    else:
        assert int(attempts) >= 2, result.stdout
    assert float(gap) >= 0.9, result.stdout  # waits out the quiet interval, no spinning


def test_snapshot_is_saved_after_the_builds_stop_and_no_later_than_the_cap():
    saves = dashboard_server._SnapshotSaves()
    quiet = dashboard_server._SNAPSHOT_QUIET_SECONDS
    cap = dashboard_server._SNAPSHOT_MAX_DELAY
    assert not saves.claim(1000.0, building=False)  # nothing built yet

    saves.built(1000.0)
    assert not saves.claim(1000.0 + quiet - 1, building=False)
    assert not saves.claim(1000.0 + quiet, building=True)  # more of the burst is coming
    assert saves.claim(1000.0 + quiet, building=False)
    assert not saves.claim(1000.0 + quiet, building=False)  # one caller only

    # Builds that never stop for long still reach the disk.
    start = 2000.0
    at = start
    while at < start + cap:
        saves.built(at)
        assert not saves.claim(at + 1, building=False)
        at += quiet / 2
    assert saves.claim(start + cap, building=True)


def test_warm_fingerprint_changes_when_canonical_ledger_appends(monkeypatch, tmp_path):
    from model_prediction.runtime_ledger_store import RuntimeLedgerStore
    from model_prediction.runtime_paths import RuntimePaths

    paths = RuntimePaths.for_test(tmp_path)
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(paths.runtime_root))
    store = RuntimeLedgerStore(paths)
    try:
        store.apply(_remove_mutation("pick-a", "op-a"))
        before = dashboard_server._warm_fingerprint()
        assert before == dashboard_server._warm_fingerprint()
        store.apply(_remove_mutation("pick-b", "op-b"))
        assert dashboard_server._warm_fingerprint() != before
    finally:
        store.close()


def test_warm_max_age_keeps_live_quote_views_on_five_minutes():
    # picks/flat-picks carry build-time quote freshness, buy_ready and order
    # reconciliation from inputs the fingerprint cannot see.
    for key in ("picks", "flat-picks", "status"):
        assert dashboard_server._warm_max_age(key) == 300.0
    for key in ("production-evidence", "matrix", "model-ledgers", "performance:all"):
        assert dashboard_server._warm_max_age(key) == 1800.0
