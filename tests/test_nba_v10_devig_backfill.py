"""The v10 devig-edge backfill: edge rewritten, everything else (stakes, results, signed snapshot) kept."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from model_prediction.nba_v10_devig_backfill import EDGE_BASIS, run
from model_prediction.runtime_ledger_store import LedgerMutation, RuntimeLedgerStore
from model_prediction.runtime_paths import RuntimePaths

SLUG = "tsc-nba-por-ny-2026-11-21-214pt5"
OBSERVED = "2026-11-21T23:36:00.022277Z"


def _archive(tmp_path: Path, *, long_ask: float, short_ask: float) -> Path:
    path = tmp_path / "polymarket_snapshots.jsonl"
    record = {
        "market_slug": SLUG,
        "observed_at_utc": OBSERVED,
        "long": {"ask": long_ask, "bid": long_ask - 0.01},
        "short": {"ask": short_ask, "bid": short_ask - 0.01},
    }
    path.write_text(
        json.dumps({"market_slug": "other", "observed_at_utc": OBSERVED}) + "\n" + json.dumps(record) + "\n"
    )
    return path


def _seed(paths: RuntimePaths, archive: Path, *, pick_id: str = "pick-1", ask: float = 0.51) -> dict:
    snapshot = {"market_slug": SLUG, "quote_observed_at_utc": OBSERVED, "ask": ask, "snapshot_hash": "sig"}
    with RuntimeLedgerStore(paths) as store:
        store.apply(
            LedgerMutation(
                pick_id=pick_id,
                operation_id=f"op-{pick_id}",
                ledger_tier="flat",
                sport="nba",
                event_type="append",
                created_at_utc="2026-11-21T23:54:00Z",
                event_id="401",
                event_start_utc="2026-11-22T00:30Z",
                market_type="total",
                selection="under",
                line=214.5,
                model_id="nba-anchor-v10",
                market_snapshot_archive_path=str(archive),
                model_probability=0.522636,
                market_probability=0.509804,
                edge=0.012832,
                confidence=26.0,
                units=1.16,
                decision="CALL",
                reason_code="FLAT_CALL",
                status="settled",
                result="win",
                pnl_units=1.1154,
                settled_at_utc="2026-11-22T05:31:46Z",
                decision_payload={
                    "edge": "0.012832",
                    "trade_candidate": "True",
                    "decision_no_vig_probability": "",
                },
                feature_payload={"model_input_snapshot": snapshot},
            )
        )
    return snapshot


def _row(paths: RuntimePaths) -> sqlite3.Row:
    conn = sqlite3.connect(paths.ledgers_db)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute("SELECT * FROM ledger_records WHERE pick_id = 'pick-1'").fetchone()
    finally:
        conn.close()


def test_dry_run_changes_nothing(tmp_path):
    paths = RuntimePaths.for_test(tmp_path)
    _seed(paths, _archive(tmp_path, long_ask=0.50, short_ask=0.51))
    summary = run(paths.ledgers_db, apply=False, paths=paths)
    assert summary["to_update"] == 1 and summary["applied"] == 0
    assert _row(paths)["edge"] == pytest.approx(0.012832)


def test_apply_rewrites_only_the_edge_and_is_idempotent(tmp_path):
    paths = RuntimePaths.for_test(tmp_path)
    snapshot = _seed(paths, _archive(tmp_path, long_ask=0.50, short_ask=0.51))
    before = _row(paths)
    summary = run(paths.ledgers_db, apply=True, paths=paths)
    assert summary["applied"] == 1 and summary["integrity_ok"] is True
    assert Path(summary["backup"]).exists()

    after = _row(paths)
    devig = 0.51 / (0.51 + 0.50)
    assert after["edge"] == pytest.approx(round(0.522636 - devig, 6))
    for column in (
        "units",
        "pnl_units",
        "result",
        "status",
        "model_probability",
        "market_probability",
        "confidence",
    ):
        assert after[column] == before[column], column
    decision = json.loads(after["decision_payload_json"])
    assert decision["edge_basis"] == EDGE_BASIS and decision["raw_edge"] == "0.012832"
    assert (
        decision["decision_no_vig_probability"] == ""
    )  # the shared column (it feeds confidence) is left alone
    feature = json.loads(after["feature_payload_json"])
    assert feature["model_input_snapshot"] == snapshot  # the signed snapshot is never edited
    assert feature["devig"]["opp_ask"] == 0.50

    again = run(paths.ledgers_db, apply=True, paths=paths)
    assert again["to_update"] == 0 and again["skipped"] == {"already_devigged": 1}
    assert _row(paths)["edge"] == after["edge"]


@pytest.mark.parametrize(
    ("long_ask", "short_ask", "reason"),
    [(0.50, 0.70, "ask_not_in_quote"), (0.30, 0.51, "implausible_overround")],
)
def test_unpairable_quotes_are_skipped_not_guessed(tmp_path, long_ask, short_ask, reason):
    paths = RuntimePaths.for_test(tmp_path)
    _seed(paths, _archive(tmp_path, long_ask=long_ask, short_ask=short_ask))
    summary = run(paths.ledgers_db, apply=True, paths=paths)
    assert summary["to_update"] == 0 and summary["skipped"] == {reason: 1}
    assert _row(paths)["edge"] == pytest.approx(0.012832)


def test_rerun_is_value_based_so_a_dropped_marker_never_rewrites_the_raw_edge(tmp_path):
    """A later settle/void rewrites the payload and drops edge_basis/raw_edge (not ledger FIELDNAMES);
    rows the forward logger wrote never carry them. Neither may be re-planned."""
    paths = RuntimePaths.for_test(tmp_path)
    _seed(paths, _archive(tmp_path, long_ask=0.50, short_ask=0.51))
    run(paths.ledgers_db, apply=True, paths=paths)
    conn = sqlite3.connect(paths.ledgers_db)
    with conn:
        conn.execute(
            "UPDATE ledger_records SET decision_payload_json = ? WHERE pick_id = 'pick-1'",
            (json.dumps({"edge": f"{_row(paths)['edge']:.6f}"}),),
        )
    conn.close()
    again = run(paths.ledgers_db, apply=True, paths=paths)
    assert again["to_update"] == 0 and again["skipped"] == {"already_devigged": 1}
    assert "raw_edge" not in json.loads(_row(paths)["decision_payload_json"])


def test_apply_refuses_a_ledger_copy(tmp_path):
    paths = RuntimePaths.for_test(tmp_path)
    _seed(paths, _archive(tmp_path, long_ask=0.50, short_ask=0.51))
    copy = tmp_path / "copy.db"
    copy.write_bytes(paths.ledgers_db.read_bytes())
    with pytest.raises(ValueError, match="runtime ledger"):
        run(copy, apply=True, paths=paths)
