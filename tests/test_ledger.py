from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from model_prediction.domain import League, MarketType, PickRequest, is_qualified_row
from model_prediction.eligibility import EligibilityResult
from model_prediction.entities import CanonicalTeam
from model_prediction.ledger import PickLedger
from model_prediction.units import edge_scaled_units


def request() -> PickRequest:
    return PickRequest(
        event_start_utc=(datetime.now(UTC) + timedelta(days=1)).isoformat(),
        event_id="event-1",
        league=League.MLB,
        away_team="NYY",
        home_team="BOS",
        market_type=MarketType.TOTAL,
        selection="over",
        line=8.5,
        sportsbook="ExampleBook",
        american_odds=-110,
        model_probability=0.59,
        model_uncertainty=0.01,
        model_version="mlb-test-v1",
        rationale="Test rationale",
        risks="Test risk",
    )


def test_call_settle_loss_and_review(tmp_path) -> None:
    ledger = PickLedger(tmp_path / "picks.xlsx")
    logged = ledger.append_call(request(), 0.25, 70)
    assert ledger.report()["open"] == 1

    settled = ledger.settle(
        logged["pick_id"], away_score=2, home_score=3, closing_line=9, closing_american_odds=-115
    )
    assert settled["result"] == "loss"
    assert settled["review_status"] == "review_required"
    assert float(settled["pnl_units"]) == -0.25
    assert float(settled["probability_clv"]) > 0

    reviewed = ledger.review_loss(
        logged["pick_id"],
        "bad_luck",
        "Low-tail outcome inside forecast distribution",
        "No change; monitor cohort",
    )
    assert reviewed["review_status"] == "complete"
    assert ledger.report()["loss_reviews_required"] == 0


def test_duplicate_call_is_rejected(tmp_path) -> None:
    ledger = PickLedger(tmp_path / "picks.xlsx")
    ledger.append_call(request(), 0.25, 70)
    try:
        ledger.append_call(request(), 0.25, 70)
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("duplicate call was accepted")


def test_stage1_provenance_fields_round_trip_without_synthesis(tmp_path) -> None:
    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")
    enriched = replace(
        request(),
        config_hash="a" * 64,
        config_byte_sha256="b" * 64,
        config_path="/runtime/config/model.yaml",
        model_artifact_byte_sha256="c" * 64,
        model_artifact_path="/runtime/models/mlb.json",
        market_quote_observed_at_utc="2026-08-18T18:00:00Z",
        market_quote_timestamp_valid=True,
        market_quote_source="polymarket_us",
        market_quote_provenance="decision_time_executable_quote",
        market_quote_reconstructed=None,
        market_snapshot_hash="d" * 64,
        record_source="live_forecast",
        is_backfill=False,
        model_probability_raw=0.61,
        market_probability_at_decision=0.52,
        serving_probability=0.57,
        blend_weight=0.55,
        blend_policy_artifact_hash="e" * 64,
        blend_experiment_spec_hash="f" * 64,
        blend_config_hash="a" * 64,
    )
    row = ledger.append_evaluated(enriched, _qualified_call(0.5))

    assert row["config_hash"] == "a" * 64
    assert row["config_byte_sha256"] == "b" * 64
    assert row["market_quote_timestamp_valid"] == "True"
    assert row["market_quote_reconstructed"] == ""
    assert row["market_snapshot_hash"] == "d" * 64
    assert row["record_source"] == "live_forecast"
    assert row["is_backfill"] == "False"
    assert row["model_probability_raw"] == "0.61"
    assert row["market_probability_at_decision"] == "0.52"
    assert row["serving_probability"] == "0.57"
    assert row["blend_weight"] == "0.55"
    assert row["blend_policy_artifact_hash"] == "e" * 64


def test_verified_closing_can_be_added_after_result_without_mutating_decision(tmp_path) -> None:
    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")
    logged = ledger.append_call(request(), 0.25, 70)
    settled = ledger.settle(logged["pick_id"], away_score=2, home_score=3)
    decision_before = {
        field: settled[field]
        for field in (
            "model_probability",
            "decision_american_odds",
            "decision_line",
            "rationale",
            "created_at_utc",
        )
    }
    updated = ledger.update_closing(logged["pick_id"], 9, -115)
    assert updated["closing_line"] == "9"
    assert updated["closing_american_odds"] == "-115"
    assert updated["probability_clv"]
    assert {field: updated[field] for field in decision_before} == decision_before


def test_settled_row_requires_explicit_reasoned_correction_to_void(tmp_path) -> None:
    import json
    import sqlite3

    from model_prediction.runtime_ledger_store import RuntimeLedgerStore, event_payload
    from model_prediction.runtime_paths import RuntimePaths

    paths = RuntimePaths.for_test(tmp_path)
    store = RuntimeLedgerStore(paths)
    ledger = PickLedger(
        tmp_path / "picks.xlsx",
        tmp_path / "events.jsonl",
        tier="main",
        mirror=store,
        authority="sqlite",
        sport="mlb",
    )
    logged = ledger.append_call(request(), 1.0, 70)
    ledger.settle(logged["pick_id"], away_score=2, home_score=3)
    event_count_before = store.event_count()

    with pytest.raises(ValueError, match="correction reason"):
        ledger.void(logged["pick_id"], "invalid derivative settlement")
    with pytest.raises(ValueError, match="correction reason"):
        ledger.void(
            logged["pick_id"],
            "invalid derivative settlement",
            correction_reason="   ",
        )

    corrected = ledger.void(
        logged["pick_id"],
        "invalid derivative settlement",
        correction_reason="winner-only source cannot settle totals",
    )
    assert corrected["status"] == "settled"
    assert corrected["result"] == "push"
    assert float(corrected["pnl_units"]) == 0
    assert corrected["void_reason"] == "invalid derivative settlement"
    assert store.event_count() == event_count_before + 1
    conn = sqlite3.connect(paths.ledgers_db)
    conn.row_factory = sqlite3.Row
    try:
        last_event = conn.execute("SELECT * FROM ledger_events ORDER BY sequence DESC LIMIT 1").fetchone()
        payload = json.loads(event_payload(conn, last_event))
    finally:
        conn.close()
    assert payload["event_type"] == "void"
    assert payload["note"] == "winner-only source cannot settle totals"
    assert payload["decision_payload"]["void_reason"] == "invalid derivative settlement"

    repeated = ledger.void(
        logged["pick_id"],
        "invalid derivative settlement",
        correction_reason="winner-only source cannot settle totals",
    )
    assert repeated == corrected
    assert store.event_count() == event_count_before + 1
    assert store.verify_integrity() == (True, [])
    store.close()


AWAY = CanonicalTeam("mlb-nyy", League.MLB, "NYY", "NYY", True, None, None, ())
HOME = CanonicalTeam("mlb-bos", League.MLB, "BOS", "BOS", True, None, None, ())


def _observation(reason_code: str, units: float) -> EligibilityResult:
    return EligibilityResult(False, "NO_CALL", reason_code, units, 55, 0.05, 0.05, AWAY, HOME)


def _qualified_call(units: float) -> EligibilityResult:
    return EligibilityResult(True, "CALL", "QUALIFIED", units, 70, 0.08, 0.08, AWAY, HOME)


def test_trade_candidate_reflects_positive_edge_not_record_type(tmp_path) -> None:
    """Operator directive, 2026-08-02: an honest label distinct from
    record_type. QUALIFIED_SHADOW_CALL (evaluate_eligibility, MLB/WNBA/NBA/
    NFL) no longer requires positive edge to become a real call (operator
    directive 2026-07-26 removed that gate) -- trade_candidate makes "the
    model favors this side" and "this is genuinely positive expected value"
    visibly distinct instead of both hiding behind one QUALIFIED label."""
    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")
    positive_edge_call = EligibilityResult(True, "CALL", "QUALIFIED", 1.5, 70, 0.08, 0.08, AWAY, HOME)
    negative_edge_call = EligibilityResult(True, "CALL", "QUALIFIED", 1.5, 70, -0.03, -0.03, AWAY, HOME)
    zero_edge_call = EligibilityResult(True, "CALL", "QUALIFIED", 1.5, 70, 0.0, 0.0, AWAY, HOME)

    positive_row = ledger.append_evaluated(request(), positive_edge_call)
    assert positive_row["trade_candidate"] == "True"

    negative_row = ledger.append_evaluated(replace(request(), event_id="event-2"), negative_edge_call)
    assert is_qualified_row(negative_row)
    assert negative_row["trade_candidate"] == "False"  # QUALIFIED but not actually positive EV

    zero_row = ledger.append_evaluated(replace(request(), event_id="event-3"), zero_edge_call)
    assert zero_row["trade_candidate"] == "False"  # edge > 0 strictly, not >=


def test_append_evaluated_also_writes_the_new_per_model_ledger(tmp_path) -> None:
    """Operator directive, 2026-08-02: every model also writes to its own
    per-model ledger going forward (data/model_ledgers/<model-id>.xlsx),
    additive alongside the existing PickLedger write, wired through the one
    chokepoint every sport's append_evaluated/append_call already shares."""
    from model_prediction.model_ledger import ModelLedger

    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")

    row = ledger.append_evaluated(request(), _qualified_call(1.5))

    model_ledger_path = tmp_path / "model_ledgers" / "mlb-total-measured-edge.xlsx"
    assert model_ledger_path.exists()
    rows = ModelLedger(model_ledger_path).rows()
    assert len(rows) == 1
    assert rows[0]["event_id"] == row["event_id"]
    assert float(rows[0]["model_market_difference"]) == pytest.approx(float(row["edge"]))
    assert rows[0]["operator_decision"] == "CALL"
    assert float(rows[0]["operator_units"]) == pytest.approx(1.5)


def test_a_model_ledger_write_failure_never_breaks_the_primary_ledger_write(tmp_path, monkeypatch) -> None:
    """The primary PickLedger write is real, working, and already succeeded
    by the time the new-schema write happens -- a bug or lock timeout in the
    additive path must never turn into a lost/failed real pick."""
    import model_prediction.ledger as ledger_module

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated model_ledger failure")

    monkeypatch.setattr(ledger_module, "record_from_pick_request", _boom)
    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")

    row = ledger.append_evaluated(request(), _qualified_call(1.5))

    assert row["pick_id"]
    assert ledger.report()["open"] == 1


def test_settle_also_settles_the_new_per_model_ledger(tmp_path) -> None:
    """Real bug found live 2026-08-02: ModelLedger.settle() existed but was
    never called from anywhere -- model ledger rows stayed 'open' forever
    even after the primary ledger settled the equivalent real pick, so
    per-model hit-rate/Brier/calibration evidence never populated. Wired
    through the one chokepoint every sport's settle() call already shares."""
    from model_prediction.model_ledger import ModelLedger

    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")
    logged = ledger.append_evaluated(request(), _qualified_call(1.5))

    ledger.settle(logged["pick_id"], away_score=5, home_score=5)

    model_ledger_path = tmp_path / "model_ledgers" / "mlb-total-measured-edge.xlsx"
    rows = ModelLedger(model_ledger_path).rows()
    assert len(rows) == 1
    assert rows[0]["status"] == "settled"
    assert rows[0]["result"] == "win"
    assert float(rows[0]["pnl_units"]) > 0


def test_a_model_ledger_settle_failure_never_breaks_the_primary_ledger_settle(tmp_path, monkeypatch) -> None:
    import model_prediction.ledger as ledger_module

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated model_ledger settle failure")

    monkeypatch.setattr(ledger_module, "settle_from_pick_row", _boom)
    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")
    logged = ledger.append_evaluated(request(), _qualified_call(1.5))

    settled = ledger.settle(logged["pick_id"], away_score=5, home_score=5)

    assert settled["result"] == "win"
    assert ledger.report()["open"] == 0


def test_append_evaluated_hard_codes_positive_units_before_recompute(tmp_path) -> None:
    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")
    row = ledger.append_evaluated(request(), _observation("NO_CALL_LOW_EDGE", 0.0))
    assert row["decision"] == "CALL"
    assert row["reason_code"] == "PAPER_CALL_LOW_EDGE"
    assert float(row["units"]) > 0

    changed = ledger.recompute_research_sizing()
    assert changed == 0

    updated = ledger.rows()[0]
    expected = edge_scaled_units(0.59, 0.01, -110)
    assert float(updated["units"]) == expected


def test_recompute_research_sizing_keeps_banned_team_as_positive_paper_units(tmp_path) -> None:
    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")
    ledger.append_evaluated(request(), _observation("NO_CALL_TEAM_BANNED", 1.5))

    changed = ledger.recompute_research_sizing()
    assert changed == 1
    assert float(ledger.rows()[0]["units"]) > 0


def test_recompute_research_sizing_never_touches_a_real_qualified_call(tmp_path) -> None:
    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")
    ledger.append_evaluated(request(), _qualified_call(1.75))

    changed = ledger.recompute_research_sizing()
    assert changed == 0
    assert float(ledger.rows()[0]["units"]) == 1.75


def test_recompute_research_sizing_recomputes_pnl_for_already_settled_rows(tmp_path) -> None:
    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")
    row = ledger.append_evaluated(request(), _observation("NO_CALL_LOW_EDGE", 0.0))
    settled = ledger.settle(row["pick_id"], away_score=5, home_score=5)  # total 10 > 8.5 -> over wins
    assert float(settled["pnl_units"]) > 0

    ledger.recompute_research_sizing()
    updated = ledger.rows()[0]
    expected_units = edge_scaled_units(0.59, 0.01, -110)
    assert float(updated["units"]) == expected_units
    assert float(updated["pnl_units"]) > 0  # win, so pnl now reflects the corrected non-zero size


def test_recompute_research_sizing_is_idempotent(tmp_path) -> None:
    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")
    ledger.append_evaluated(request(), _observation("NO_CALL_LOW_EDGE", 0.0))
    ledger.recompute_research_sizing()
    changed_again = ledger.recompute_research_sizing()
    assert changed_again == 0


def test_recompute_research_sizing_can_scope_exact_reason_and_pick_identity(tmp_path) -> None:
    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")
    targeted = ledger.append_evaluated(
        replace(request(), event_id="targeted"), _observation("NO_CALL_LOW_EDGE", 0.0)
    )
    other_reason = ledger.append_evaluated(
        replace(request(), event_id="other-reason"),
        _observation("NO_CALL_MODEL_UNVALIDATED", 0.0),
    )
    same_reason_other_pick = ledger.append_evaluated(
        replace(request(), event_id="other-pick"), _observation("NO_CALL_LOW_EDGE", 0.0)
    )

    with ledger._lock():
        legacy_rows = ledger._read_unlocked()
        for legacy_row in legacy_rows:
            legacy_row["units"] = "0.00"
            legacy_row["reason_code"] = (
                "NO_CALL_MODEL_UNVALIDATED"
                if legacy_row["pick_id"] == other_reason["pick_id"]
                else "NO_CALL_LOW_EDGE"
            )
        ledger._write_rows(legacy_rows)

    changed = ledger.recompute_research_sizing(
        reason_codes={"NO_CALL_LOW_EDGE"},
        pick_ids={targeted["pick_id"]},
    )

    rows = {row["pick_id"]: row for row in ledger.rows()}
    assert changed == 1
    assert float(rows[targeted["pick_id"]]["units"]) > 0
    assert float(rows[other_reason["pick_id"]]["units"]) == 0
    assert float(rows[same_reason_other_pick["pick_id"]]["units"]) == 0


def test_a_retired_ledger_never_touches_disk(tmp_path) -> None:
    """2026-08-11: data/main was archived and its automated daily job
    paused specifically because a fresh PickLedger.initialize() would have
    silently recreated data/main/*.xlsx on the very next run. retired=True
    is the fix -- every read still works (an honest empty ledger, same
    contract the dashboard's picks reader already relies on post-archival),
    every write silently no-ops instead of touching the filesystem at all:
    no workbook, no parent directory, no .lock marker."""
    path = tmp_path / "main" / "mlb.xlsx"
    ledger = PickLedger(path, tmp_path / "events.jsonl", retired=True)

    ledger.initialize()
    assert not path.exists()
    assert not path.parent.exists()

    assert ledger.rows() == []
    assert not path.exists()
    assert not path.parent.exists()

    row = ledger.append_evaluated(request(), _qualified_call(1.5))
    assert row["pick_id"]  # real business logic still ran -- callers get a well-formed row
    assert is_qualified_row(row)
    assert not path.exists()  # ...but nothing was ever persisted
    assert not path.parent.exists()
    assert not path.with_suffix(".xlsx.lock").exists()

    # 2026-08-11 addendum: found during the first real live run after this
    # fix landed -- self.audit.append() isn't guarded by _write_rows() at
    # all, so a retired ledger still wrote real, permanent audit events for
    # picks that never persisted anywhere. Growing verify-chain's
    # created_but_absent_without_removal_event count every day, not a
    # bounded crash artifact like the module docstring's atomicity note
    # describes. _NullAuditLog closes this.
    events_path = tmp_path / "events.jsonl"
    assert not events_path.exists()

    # Control: the exact same path, not retired, does create the workbook
    # AND write real audit events -- proves the assertions above are
    # actually exercising retired's guard, not some unrelated reason
    # nothing got written.
    live = PickLedger(path, tmp_path / "events.jsonl")
    live.append_evaluated(replace(request(), event_id="event-live"), _qualified_call(1.5))
    assert path.exists()
    assert len(live.rows()) == 1
    assert events_path.exists()
    assert events_path.read_text(encoding="utf-8").strip()


def test_main_ledger_keeps_a_downgraded_paper_call_unqualified(tmp_path) -> None:
    """MODEL_REVIEW_2026-11-11 #3 (NBA moneyline path). Main takes every CALL, but the
    Main branch of append_evaluated used to relabel whatever it received as QUALIFIED /
    QUALIFIED_SHADOW_CALL -- including a call the forecast path had downgraded to
    PAPER_CALL_MODEL_EVIDENCE_UNVERIFIED because the champion was historical_only
    (Main nba-elo-trend-lr-v4 row of 2026-11-11T05:51Z). A non-qualified eligibility
    must keep its reason code and research record type; a qualified one still is promoted."""

    def team(name: str) -> CanonicalTeam:
        return CanonicalTeam(name, League.MLB, name, name, True, None, None, ())

    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl", tier="main")
    downgraded = EligibilityResult(
        False, "CALL", "PAPER_CALL_MODEL_EVIDENCE_UNVERIFIED", 0.0, 60, 0.07, 0.05, team("NYY"), team("BOS")
    )
    row = ledger.append_evaluated(request(), downgraded)
    assert row["reason_code"] == "PAPER_CALL_MODEL_EVIDENCE_UNVERIFIED"
    assert row["decision"] == "CALL"
    assert not is_qualified_row(row)
    assert float(row["units"]) > 0  # still a paper CALL with visible sizing

    qualified = replace(downgraded, qualified=True, reason_code="QUALIFIED", units=1.0)
    second = replace(request(), event_id="event-2")
    row = ledger.append_evaluated(second, qualified)
    assert row["reason_code"] == "QUALIFIED"
    assert is_qualified_row(row)


def _sqlite_ledger(tmp_path):
    from model_prediction.runtime_ledger_store import RuntimeLedgerStore
    from model_prediction.runtime_paths import RuntimePaths

    store = RuntimeLedgerStore(RuntimePaths.for_test(tmp_path))
    ledger = PickLedger(
        tmp_path / "picks.xlsx",
        tmp_path / "events.jsonl",
        tier="main",
        mirror=store,
        authority="sqlite",
        sport="mlb",
    )
    return ledger, store


def test_deferred_append_reads_only_the_events_own_rows(tmp_path, monkeypatch) -> None:
    """The duplicate check must not re-read the whole ledger on every append."""
    from model_prediction.ledger import DuplicatePickError, defer_sqlite_xlsx_exports
    from model_prediction.xlsx_ledger import read_xlsx_rows

    ledger, store = _sqlite_ledger(tmp_path)
    for index in range(5):
        ledger.append_call(replace(request(), event_id=f"other-{index}"), 1.0, 70)

    reads: list[tuple[str | None, int]] = []
    real_pick_rows = store.pick_rows

    def counting_pick_rows(**filters):
        rows = real_pick_rows(**filters)
        reads.append((filters.get("event_id"), len(rows)))
        return rows

    with defer_sqlite_xlsx_exports():
        monkeypatch.setattr(store, "pick_rows", counting_pick_rows)
        logged = ledger.append_call(request(), 1.0, 70)
        assert reads == [("event-1", 0)]
        # Same market, other side: still a duplicate under the narrowed read.
        with pytest.raises(DuplicatePickError) as duplicate:
            ledger.append_call(replace(request(), selection="under"), 1.0, 70)
        assert duplicate.value.pick_id == logged["pick_id"]
        assert reads[-1] == ("event-1", 1)
        monkeypatch.undo()

    # The export rebuilt on exit holds every row, not just the last event's.
    assert len(ledger.rows()) == 6
    assert len(read_xlsx_rows(tmp_path / "picks.xlsx")[1]) == 6
    store.close()


def test_undeferred_append_still_exports_every_row(tmp_path) -> None:
    from model_prediction.xlsx_ledger import read_xlsx_rows

    ledger, store = _sqlite_ledger(tmp_path)
    ledger.append_call(replace(request(), event_id="other"), 1.0, 70)
    ledger.append_call(request(), 1.0, 70)
    assert len(read_xlsx_rows(tmp_path / "picks.xlsx")[1]) == 2
    store.close()
