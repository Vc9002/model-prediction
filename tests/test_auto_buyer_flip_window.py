"""Per-cohort ``buy_window_minutes`` and the no-double-buy guarantee after a pick flip (2026-12-06).

The anchor NBA models pick a side by where the sportsbook consensus sits against the Polymarket line,
so a row saved 35 minutes before tip can be replaced by a re-price on the other side or line. These
tests pin: the window parse (fail closed), that the window only narrows the global lookahead and a
cohort without it behaves as before, that a replaced row is never bought on top of a held game
market in either book (filled, partial fill and resting remainder), and that the buyer acts on the
newest of two open rows.
"""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

import pytest
from test_auto_buyer_cohorts import (  # noqa: F401 -- _isolate is an autouse fixture
    SPREAD_V7,
    TWIN_SPREAD,
    AuditingFakeExecutor,
    FakeExecutor,
    _cycle_harness,
    _entry,
    _isolate,
    _ledger_rows,
    _quote_from_row,
    _row,
    _state,
    _write_ledger,
    decorate,
)

from model_prediction.domain import iso_utc, utc_now
from model_prediction.portfolio import auto_executor
from model_prediction.portfolio.auto_executor import (
    AutoExecutionConfig,
    BuyCohort,
    _older_open_duplicate_ids,
    _parse_cohorts,
)

pytestmark = pytest.mark.usefixtures("decorate")

LIVE = BuyCohort(SPREAD_V7, "ncaab", "spread", 0.05, 0.12, "live")
LIVE_15 = BuyCohort(SPREAD_V7, "ncaab", "spread", 0.05, 0.12, "live", buy_window_minutes=15.0)


def _buyer(tmp_path, *cohorts: BuyCohort, lookahead_hours: float = 35 / 60):
    from model_prediction.audit import AuditLog
    from model_prediction.portfolio.auto_executor import AutoPolymarketBuyer

    return AutoPolymarketBuyer(
        config=AutoExecutionConfig(
            mode="live",
            execute_live=True,
            unit_value_usd=5.0,
            max_game_stake_usd=25.0,
            max_daily_spend_usd=250.0,
            whitelisted_models=(),
            disabled_sport_markets=(("ncaab", "spread"),),
            cohorts=cohorts,
            edge_scaled_sizing_enabled=False,
            require_model_timestamp=True,
            capture_missing_slates=False,
            max_event_lookahead_hours=lookahead_hours,
        ),
        audit=AuditLog(tmp_path / "audit.jsonl"),
        data_root=tmp_path,
    )


# ---------------------------------------------------------------- parse


def test_buy_window_is_optional_and_absent_means_none():
    parsed = _parse_cohorts({"cohorts": [_entry()]})
    assert parsed.errors == ()
    assert parsed.active[0].buy_window_minutes is None


@pytest.mark.parametrize("minutes", [3, 9, 15, 15.5, 35, 120])
def test_buy_window_valid_values_parse(minutes):
    parsed = _parse_cohorts({"cohorts": [_entry(buy_window_minutes=minutes)]})
    assert parsed.errors == ()
    assert parsed.active[0].buy_window_minutes == float(minutes)
    # The window is not part of the cohort's identity label (ledger rows are matched by it).
    assert parsed.active[0].label == LIVE.label


@pytest.mark.parametrize(
    "bad",
    [True, False, "15", None, [15], 1, 2.99, 0, -15, 120.01, 1e9, float("nan"), float("inf"), {"m": 15}],
)
def test_bad_buy_window_drops_the_cohort_and_names_it(bad):
    parsed = _parse_cohorts({"cohorts": [_entry(buy_window_minutes=bad)]})
    assert parsed.active == ()
    assert len(parsed.errors) == 1 and "buy_window_minutes" in parsed.errors[0]


# ---------------------------------------------------------------- window


def test_cohort_window_narrows_the_buy_range(tmp_path):
    rows = [
        _row(SPREAD_V7, pick_id="far", event="g1", start_minutes=20),
        _row(SPREAD_V7, pick_id="near", event="g2", start_minutes=14),
    ]
    result = _buyer(tmp_path, LIVE_15).evaluate_and_execute(rows)
    assert [t.pick_id for t, _ in FakeExecutor.executed] == ["near"]
    assert result.rejected_future_slate == 1


def test_a_cohort_without_a_window_keeps_the_global_lookahead(tmp_path):
    rows = [
        _row(SPREAD_V7, pick_id="a", event="g1", start_minutes=20),
        _row(SPREAD_V7, pick_id="b", event="g2", start_minutes=30),
        _row(SPREAD_V7, pick_id="c", event="g3", start_minutes=40),
    ]
    result = _buyer(tmp_path, LIVE).evaluate_and_execute(rows)
    assert sorted(t.pick_id for t, _ in FakeExecutor.executed) == ["a", "b"]
    assert result.rejected_future_slate == 1


def test_the_window_can_never_widen_the_global_lookahead(tmp_path):
    wide = BuyCohort(SPREAD_V7, "ncaab", "spread", 0.05, 0.12, "live", buy_window_minutes=120.0)
    rows = [_row(SPREAD_V7, pick_id="x", event="g1", start_minutes=50)]
    result = _buyer(tmp_path, wide).evaluate_and_execute(rows)
    assert FakeExecutor.executed == []
    assert result.rejected_future_slate == 1


def test_resting_fallback_still_expires_before_tip_inside_a_15_minute_window(tmp_path):
    row = _row(SPREAD_V7, pick_id="near", event="g1", start_minutes=14)
    _buyer(tmp_path, LIVE_15).evaluate_and_execute([row])
    ((ticket, _),) = FakeExecutor.executed
    start = auto_executor.parse_utc(row["event_start_utc"])
    expiry = auto_executor.parse_utc(ticket.resting_expires_at_utc)
    assert start - expiry == timedelta(seconds=auto_executor.LIVE_FALLBACK_EXPIRY_LEAD_SECONDS)
    assert expiry > utc_now() + timedelta(minutes=10)


def test_an_unrepriced_row_is_still_bought_in_its_window(tmp_path):
    """No fresh re-price arrived: the row saved well before the window is bought as it stands."""
    row = _row(
        SPREAD_V7,
        pick_id="saved",
        event="g1",
        start_minutes=14,
        created_at_utc=iso_utc(utc_now() - timedelta(minutes=110)),
        market_quote_observed_at_utc=iso_utc(utc_now() - timedelta(minutes=111)),
    )
    _buyer(tmp_path, LIVE_15).evaluate_and_execute([row])
    assert [t.pick_id for t, _ in FakeExecutor.executed] == ["saved"]


# ---------------------------------------------------------------- newest open row


def _flip_pair(**extra_new: Any) -> list[dict[str, Any]]:
    now = utc_now()
    old = _row(
        SPREAD_V7,
        pick_id="zz-old",  # sorts after the new id, so id order cannot be what picks the winner
        event="g1",
        selection="home",
        start_minutes=14,
        created_at_utc=iso_utc(now - timedelta(minutes=60)),
        market_quote_observed_at_utc=iso_utc(now - timedelta(minutes=62)),
    )
    new = _row(
        SPREAD_V7,
        pick_id="aa-new",
        event="g1",
        selection="away",
        line=3.5,
        start_minutes=14,
        created_at_utc=iso_utc(now - timedelta(minutes=1)),
        **extra_new,
    )
    return [old, new]


def test_two_open_rows_of_one_slot_buy_only_the_newest(tmp_path):
    rows = _flip_pair()
    assert _older_open_duplicate_ids(rows) == {"zz-old"}
    result = _buyer(tmp_path, LIVE_15).evaluate_and_execute(rows)
    assert [t.pick_id for t, _ in FakeExecutor.executed] == ["aa-new"]
    assert result.rejected_superseded_open_row == 1


def test_older_row_is_not_resurrected_when_the_newest_cannot_be_bought(tmp_path):
    rows = _flip_pair(edge="0.30")  # outside every cohort window: the newest row is not buyable
    result = _buyer(tmp_path, LIVE_15).evaluate_and_execute(rows)
    assert FakeExecutor.executed == []
    assert result.rejected_superseded_open_row == 1


def test_rows_written_by_one_run_keep_the_buyers_start_order():
    now = utc_now()
    rows = [
        _row(SPREAD_V7, pick_id="a", event="g1", created_at_utc=iso_utc(now - timedelta(seconds=30))),
        _row(SPREAD_V7, pick_id="b", event="g1", created_at_utc=iso_utc(now - timedelta(seconds=1))),
    ]
    assert _older_open_duplicate_ids(rows) == set()


def test_unreadable_created_at_leaves_the_slot_alone():
    rows = _flip_pair()
    rows[1]["created_at_utc"] = "not-a-time"
    assert _older_open_duplicate_ids(rows) == set()


def test_different_models_or_markets_are_not_duplicates():
    a = _row(SPREAD_V7, pick_id="a", event="g1")
    b = _row("other-model", pick_id="b", event="g1")
    c = _row(SPREAD_V7, pick_id="c", event="g1", market="total")
    d = {**_row(SPREAD_V7, pick_id="d", event="g1"), "status": "settled"}
    assert _older_open_duplicate_ids([a, b, c, d]) == set()


# ---------------------------------------------------------------- no double buy after a flip

FLIP_VARIANTS = {
    "new_id_same_side": {"pick_id": "rep-1"},
    "other_side_same_line": {"pick_id": "rep-2", "selection": "away", "token_side": "short"},
    "other_line": {
        "pick_id": "rep-3",
        "line": -4.5,
        "market_slug": "asc-cbb-g1-2026-11-25-neg-4pt5",
    },
    "other_side_other_line": {
        "pick_id": "rep-4",
        "selection": "away",
        "line": 4.5,
        "token_side": "short",
        "market_slug": "asc-cbb-g1-2026-11-25-neg-4pt5",
    },
}


def _flip_state() -> dict[str, Any]:
    state = _state([_entry(), TWIN_SPREAD], enabled=True)
    state["whitelist_models"] = []
    return state


def _bought_rows(tmp_path) -> tuple[list[str], list[str]]:
    live = [r["pick_id"] for r in _ledger_rows(tmp_path / "auto_buyer_ledger.jsonl")]
    paper = [r["pick_id"] for r in _ledger_rows(tmp_path / "paper_auto_buyer" / "auto_buyer_ledger.jsonl")]
    return live, paper


@pytest.mark.parametrize("variant", sorted(FLIP_VARIANTS))
@pytest.mark.parametrize("fallback", ["filled", "partial", "resting"])
def test_a_replaced_row_is_not_bought_after_the_original_in_either_book(
    monkeypatch, tmp_path, variant, fallback
):
    monkeypatch.setattr(auto_executor, "PolymarketExecutor", AuditingFakeExecutor)
    if fallback == "resting":
        FakeExecutor.rest_only = True
        FakeExecutor.rest_state = "ORDER_STATE_OPEN"
    elif fallback == "partial":
        FakeExecutor.rest_only = True
        FakeExecutor.rest_state = "ORDER_STATE_PARTIALLY_FILLED"
    original = _row(SPREAD_V7, pick_id="orig", event="g1", edge="0.07", model_probability=0.58)
    _cycle_harness(monkeypatch, tmp_path, _flip_state(), [original])
    auto_executor.run_auto_buyer_cycle()
    assert [t.pick_id for t, _ in FakeExecutor.executed] == ["orig"]
    live, paper = _bought_rows(tmp_path)
    assert live == ["orig"] and paper == ["orig"]

    # The re-price retired "orig" and wrote a replacement on the same game market.
    replacement = (
        _row(SPREAD_V7, pick_id="x", event="g1", edge="0.07", model_probability=0.58) | FLIP_VARIANTS[variant]
    )
    _cycle_harness(monkeypatch, tmp_path, _flip_state(), [replacement])
    summary = auto_executor.run_auto_buyer_cycle()
    assert [t.pick_id for t, _ in FakeExecutor.executed] == ["orig"], summary["cohort_passes"]
    live, paper = _bought_rows(tmp_path)
    assert live == ["orig"] and paper == ["orig"]
    assert summary["cohort_passes"]["live"]["rejected_dedup"] >= 1
    assert summary["cohort_passes"]["paper"]["rejected_dedup"] >= 1


def test_a_reconciled_partial_fill_blocks_every_other_contract_of_the_game_market(monkeypatch, tmp_path):
    """The partial's own contract may be topped up; the other side or line of that game never."""
    partial = {
        "pick_id": "orig",
        "event_id": "g1",
        "selection": "home",
        "market_type": "spread",
        "status": "open",
        "order_state": "ORDER_STATE_PARTIALLY_FILLED",
        "cost_usd": 4.0,
        "shares": 8,
        "market_slug": "asc-cbb-g1-2026-11-25-neg-3pt5",
        "token_side": "long",
        "fallback_reconciled": True,
    }
    _write_ledger(tmp_path / "auto_buyer_ledger.jsonl", [partial])

    def quote_with_row_side(row: dict[str, Any]) -> dict[str, Any]:
        decorated = _quote_from_row(row)
        decorated["quote"]["side"] = row.get("token_side", "long")
        return decorated

    monkeypatch.setattr("model_prediction.dashboard.orders._decorate_pick", quote_with_row_side)
    other_line = _row(
        SPREAD_V7,
        pick_id="rep-3",
        event="g1",
        line=-4.5,
        market_slug="asc-cbb-g1-2026-11-25-neg-4pt5",
        start_minutes=14,
    )
    other_side = _row(
        SPREAD_V7, pick_id="rep-2", event="g1", selection="away", token_side="short", start_minutes=14
    )
    # One row per pass: two open rows of one slot would be settled by the newest-row rule instead.
    for row in (other_line, other_side):
        result = _buyer(tmp_path, LIVE_15).evaluate_and_execute([row])
        assert FakeExecutor.executed == []
        assert result.rejected_dedup == 1, {k: v for k, v in vars(result).items() if v and k[:2] == "re"}


def test_audit_log_orders_alone_block_a_replaced_row_in_the_live_book(monkeypatch, tmp_path):
    """The live book also reads the audit log, so a ledger line lost after a buy cannot reopen the game."""
    audit = tmp_path / "audit.jsonl"
    audit.write_text(
        json.dumps(
            {
                "event_type": "order_executed",
                "subject_id": "orig",
                "payload": {
                    "action": "buy",
                    "intent_id": "i1",
                    "market_slug": "asc-cbb-g1-2026-11-25-neg-3pt5",
                    "token_side": "long",
                    "event_id": "g1",
                    "selection": "home",
                    "market_type": "spread",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    replacement = _row(
        SPREAD_V7, pick_id="rep-2", event="g1", selection="away", token_side="short", start_minutes=14
    )
    from model_prediction.audit import AuditLog

    buyer = _buyer(tmp_path, LIVE_15)
    buyer.audit = AuditLog(audit)
    result = buyer.evaluate_and_execute([replacement])
    assert FakeExecutor.executed == []
    assert result.rejected_dedup == 1
