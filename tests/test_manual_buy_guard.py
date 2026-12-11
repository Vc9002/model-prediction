"""Hand-placed (CLI and dashboard) BUYs answer to the live buyer's caps (ROADMAP section 2, rows 3-4).

``manual_buy_refusal`` counts the live buyer book and today's hand orders from the audit chain against
the saved state's per-game cap, daily spend cap and daily net loss stop, and refuses a quote with no
exchange start. ``PolymarketExecutor`` runs it before the confirmation prompt, so a refused order is
never confirmed, audited as an intent, or posted. No test here reaches the network.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from model_prediction.audit import AuditLog
from model_prediction.cli import commands
from model_prediction.data_sources.polymarket_execute import (
    ExecutionGateError,
    OrderTicket,
    PolymarketExecutor,
)
from model_prediction.domain import iso_utc, utc_now
from model_prediction.portfolio import manual_buy_guard
from model_prediction.portfolio.manual_buy_guard import (
    all_in_cost_usd,
    make_manual_buy_check,
    manual_buy_refusal,
    manual_buys_today,
)

EVENT = "401700001"
SLUG = "aec-nba-bos-nyk-2026-12-11"


def _state(**overrides: Any) -> dict[str, Any]:
    state = {
        "max_daily_spend_usd": 500.0,
        "max_game_stake_usd": 25.0,
        "max_daily_loss_usd": 50.0,
        "_derived_dollar_caps": [],
    }
    state.update(overrides)
    return state


def _pick(**overrides: Any) -> dict[str, Any]:
    row = {
        "pick_id": "pick-1",
        "event_id": EVENT,
        "away_team": "New York Knicks",
        "home_team": "Boston Celtics",
        "event_start_utc": iso_utc(utc_now() + timedelta(hours=3)),
    }
    row.update(overrides)
    return row


def _snapshot(**overrides: Any) -> dict[str, Any]:
    snap = {"market_slug": SLUG, "event_start_utc": iso_utc(utc_now() + timedelta(hours=3))}
    snap.update(overrides)
    return snap


def _ledger(root: Path, *rows: dict[str, Any]) -> None:
    with (root / "auto_buyer_ledger.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _settled(pick_id: str, *, event_id: str = EVENT, cost: float = 10.0, pnl: float = 5.0) -> dict[str, Any]:
    """A settled buyer row from today's game (settled rows keep the live book's settle check quiet)."""
    now = iso_utc(utc_now())
    return {
        "pick_id": pick_id,
        "model_id": "nba-anchor-v12-spread",
        "event_id": event_id,
        "status": "settled",
        "result": "win" if pnl >= 0 else "loss",
        "cost_usd": cost,
        "pnl_usd": pnl,
        "executed_at_utc": now,
        "event_start_utc": now,
        "settled_at_utc": now,
    }


def _event(event_type: str, payload: dict[str, Any], *, subject: str = "hand-1", at: datetime | None = None):
    return {
        "event_type": event_type,
        "subject_id": subject,
        "occurred_at_utc": iso_utc(at or utc_now()),
        "payload": payload,
    }


def _hand_buy(cost: float, *, event_id: str = EVENT, intent: str = "i1", authorization="qualified_model"):
    """A typed hand-buy intent of ``cost`` dollars (price 0.50)."""
    return _event(
        "order_intent",
        {
            "intent_id": intent,
            "action": "buy",
            "price": 0.5,
            "size_shares": cost / 0.5,
            "event_id": event_id,
            "authorization_type": authorization,
        },
    )


def _refusal(tmp_path: Path, cost: float = 10.0, *, events=(), state=None, pick=None, snap=None):
    return manual_buy_refusal(
        cost_usd=cost,
        pick_row=pick or _pick(),
        live_snapshot=_snapshot() if snap is None else snap,
        state=state or _state(),
        live_root=tmp_path,
        audit_events=list(events),
    )


# ------------------------------------------------------------------ the limits


def test_an_order_inside_every_limit_passes(tmp_path):
    _ledger(tmp_path, _settled("auto-1", cost=10.0))
    assert _refusal(tmp_path, 10.0) is None


@pytest.mark.parametrize("start", [None, "", "  "])
def test_quote_without_exchange_start_is_refused(tmp_path, start):
    assert "no exchange start" in _refusal(tmp_path, snap=_snapshot(event_start_utc=start))


@pytest.mark.parametrize(
    "state",
    [
        _state(max_daily_loss_usd=None),
        _state(max_game_stake_usd=0),
        _state(_derived_dollar_caps=["max_game_stake_usd"]),
    ],
)
def test_missing_or_derived_caps_refuse(tmp_path, state):
    assert "live cap" in _refusal(tmp_path, state=state)


def test_daily_net_loss_stop_refuses(tmp_path):
    _ledger(
        tmp_path, _settled("a", event_id="other-1", pnl=-30.0), _settled("b", event_id="other-2", pnl=-20.0)
    )
    assert "daily net loss stop" in _refusal(tmp_path)


def test_wins_offset_losses_like_the_buyer(tmp_path):
    _ledger(
        tmp_path, _settled("a", event_id="other-1", pnl=-45.0), _settled("b", event_id="other-2", pnl=10.0)
    )
    assert _refusal(tmp_path) is None


def test_per_game_cap_counts_the_buyer_book(tmp_path):
    _ledger(tmp_path, _settled("auto-1", cost=20.0))
    assert "per-game cap" in _refusal(tmp_path, 10.0)
    assert _refusal(tmp_path, 5.0) is None
    # Another game has its own room.
    assert _refusal(tmp_path, 10.0, pick=_pick(event_id="401700002")) is None


def test_per_game_cap_counts_todays_hand_orders(tmp_path):
    _ledger(tmp_path)
    events = [_hand_buy(10.0, intent="i1"), _hand_buy(10.0, intent="i2")]
    assert "per-game cap" in _refusal(tmp_path, 10.0, events=events)
    assert _refusal(tmp_path, 5.0, events=events) is None


def test_hand_buyer_rows_in_the_ledger_are_not_double_counted(tmp_path):
    # The exchange-position import writes hand positions as MANUAL rows; the audit chain sees the same
    # orders. The larger of the two counts: $10 here, not $20.
    _ledger(tmp_path, {**_settled("MANUAL-x", cost=10.0), "manual": True})
    assert _refusal(tmp_path, 10.0, events=[_hand_buy(10.0)]) is None
    assert "per-game cap" in _refusal(tmp_path, 16.0, events=[_hand_buy(10.0)])


def test_imported_hand_position_counts_without_an_audit_record(tmp_path):
    # A hand trade made outside the system reaches the game only through the MANUAL import.
    _ledger(tmp_path, {**_settled("MANUAL-x", cost=20.0), "manual": True})
    assert "per-game cap" in _refusal(tmp_path, 10.0)


def test_daily_spend_cap_counts_buyer_and_hand_orders(tmp_path):
    _ledger(tmp_path, _settled("auto-1", event_id="other-1", cost=20.0))
    events = [_hand_buy(15.0, event_id="other-2")]
    state = _state(max_daily_spend_usd=40.0)
    assert "daily spend cap" in _refusal(tmp_path, 10.0, events=events, state=state)
    assert _refusal(tmp_path, 5.0, events=events, state=state) is None


def test_open_bets_count_toward_the_loss_stop_when_the_state_says_so(tmp_path):
    _ledger(tmp_path, _settled("a", event_id="other-1", pnl=-30.0))
    events = [_hand_buy(15.0, event_id="other-2")]
    state = _state(loss_stop_counts_open_bets=True)
    assert "could breach the daily net loss stop" in _refusal(tmp_path, 10.0, events=events, state=state)
    assert _refusal(tmp_path, 10.0, events=events) is None


def test_pick_without_event_id_is_refused(tmp_path):
    _ledger(tmp_path)
    assert "no event id" in _refusal(tmp_path, pick=_pick(event_id=""))


def test_corrupt_live_ledger_refuses(tmp_path):
    (tmp_path / "auto_buyer_ledger.jsonl").write_text("{not json\n", encoding="utf-8")
    assert "unreadable line" in _refusal(tmp_path)


# ------------------------------------------------------------------ audit counting


def test_manual_buys_today_skips_buyer_rejected_old_and_sell_events():
    now = utc_now()
    today = now.astimezone(manual_buy_guard.EASTERN).date()
    events = [
        _hand_buy(5.0, intent="kept"),
        _event("order_rejected", {"intent_id": "gone"}),
        _hand_buy(7.0, intent="gone"),
        _hand_buy(9.0, intent="auto", authorization="auto_whitelisted_model"),
        _event(
            "order_intent",
            {
                "intent_id": "s",
                "action": "sell",
                "price": 0.5,
                "size_shares": 4,
                "authorization_type": "live_position_exit",
            },
        ),
        _hand_buy(11.0, intent="yesterday") | {"occurred_at_utc": iso_utc(now - timedelta(days=1, hours=1))},
    ]
    assert [b["cost_usd"] for b in manual_buys_today(events, today)] == [5.0]


def test_legacy_executed_events_count_once():
    today = utc_now().astimezone(manual_buy_guard.EASTERN).date()
    # Newest first: an executed event whose typed intent follows is counted by the intent only.
    events = [
        _event(
            "order_executed",
            {
                "intent_id": "typed",
                "action": "buy",
                "estimated_cost_usd": 6.0,
                "authorization_type": "qualified_model",
                "event_id": EVENT,
            },
        ),
        _hand_buy(6.0, intent="typed"),
        # A legacy intent carries no authorization type; its executed event counts instead.
        _event(
            "order_executed",
            {
                "intent_id": "legacy",
                "action": "buy",
                "estimated_cost_usd": 4.0,
                "authorization_type": "manual_research_override",
                "event_id": EVENT,
            },
        ),
        _event("order_intent", {"intent_id": "legacy", "action": "buy", "price": 0.5, "size_shares": 8}),
        _event(
            "order_executed",
            {
                "intent_id": "bot",
                "action": "buy",
                "estimated_cost_usd": 20.0,
                "authorization_type": "auto_whitelisted_model",
                "event_id": EVENT,
            },
        ),
    ]
    assert sorted(b["cost_usd"] for b in manual_buys_today(events, today)) == [4.0, 6.0]


def test_unreadable_hand_cost_fills_the_day():
    today = utc_now().astimezone(manual_buy_guard.EASTERN).date()
    event = _event(
        "order_intent",
        {
            "intent_id": "x",
            "action": "buy",
            "price": "garbage",
            "size_shares": 3,
            "authorization_type": "qualified_model",
            "event_id": EVENT,
        },
    )
    assert manual_buys_today([event], today)[0]["cost_usd"] == float("inf")


def test_marketable_cost_includes_the_taker_fee():
    assert all_in_cost_usd(0.5, 20, "limit_gtc") == 10.0
    assert all_in_cost_usd(0.5, 20, "limit_ioc") == pytest.approx(10.0 + 20 * 0.07 * 0.25)


# ------------------------------------------------------------------ executor and CLI wiring


def _ticket(**overrides: Any) -> OrderTicket:
    fields: dict[str, Any] = {
        "market_slug": SLUG,
        "token_side": "long",
        "action": "buy",
        "order_type": "limit_gtc",
        "price": 0.5,
        "size_shares": 20,
        "pick_id": "pick-1",
        "estimated_cost_usd": 10.0,
    }
    fields.update(overrides)
    return OrderTicket(**fields)


def _row() -> dict[str, Any]:
    return {
        "pick_id": "pick-1",
        "status": "open",
        "market_type": "moneyline",
        "home_team": "Boston Celtics",
        "away_team": "New York Knicks",
        "selection": "home",
        "event_id": EVENT,
        "event_start_utc": (datetime.now(UTC) + timedelta(hours=3)).isoformat(),
    }


def _quote(_slug: str) -> dict[str, Any]:
    return {
        "market_slug": SLUG,
        "observed_at_utc": datetime.now(UTC).isoformat(),
        "market_state": "MARKET_STATE_OPEN",
        "event_start_utc": (datetime.now(UTC) + timedelta(hours=3)).isoformat(),
        "long": {"description": "Boston Celtics"},
        "short": {"description": "New York Knicks"},
    }


CREDS = {"POLYMARKET_KEY_ID": "k", "POLYMARKET_SECRET_KEY": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="}


def test_executor_refuses_before_confirmation_intent_or_post(tmp_path, monkeypatch):
    audit = AuditLog(tmp_path / "audit.jsonl")
    seen: dict[str, Any] = {}

    def check(**kwargs: Any) -> str:
        seen.update(kwargs)
        return "the per-game cap ($25.00) would be exceeded"

    def no_confirm(_prompt: str) -> str:
        raise AssertionError("a refused order must never reach the confirmation prompt")

    executor = PolymarketExecutor(
        audit, confirm=no_confirm, environ=CREDS, live_quote=_quote, buy_limit_check=check
    )
    monkeypatch.setattr(executor, "_request", lambda *a, **k: pytest.fail("no request may be sent"))
    with pytest.raises(ExecutionGateError, match="per-game cap"):
        executor.execute(_ticket(), _row(), execute_flag=True, user_command=True)
    assert audit.events() == []
    assert seen["ticket"].pick_id == "pick-1"
    assert seen["live_snapshot"]["event_start_utc"]


def test_executor_hook_is_skipped_for_sells(tmp_path):
    def check(**_kwargs: Any) -> str:
        raise AssertionError("sells are exits and never checked against buy limits")

    executor = PolymarketExecutor(
        AuditLog(tmp_path / "audit.jsonl"),
        confirm=lambda _p: "n",
        environ=CREDS,
        live_quote=_quote,
        buy_limit_check=check,
    )
    result = executor.execute(_ticket(action="sell"), _row(), execute_flag=True, user_command=True)
    assert result["status"] == "declined"


def test_intent_records_its_authorization_type(tmp_path):
    executor = PolymarketExecutor(
        AuditLog(tmp_path / "audit.jsonl"),
        confirm=lambda _p: "y",
        environ=CREDS,
        live_quote=_quote,
        buy_limit_check=lambda **_k: None,
    )
    executor._submit = lambda *a, **k: {"order_id": "o-1", "status": "submitted"}  # type: ignore[method-assign]
    executor.execute(
        _ticket(authorization_type="manual_research_override"), _row(), execute_flag=True, user_command=True
    )
    intent = next(e for e in executor.audit.events() if e["event_type"] == "order_intent")
    assert intent["payload"]["authorization_type"] == "manual_research_override"


def test_check_fails_closed_when_the_limits_cannot_be_computed(tmp_path, monkeypatch):
    monkeypatch.setattr(manual_buy_guard, "manual_buy_refusal", lambda **_k: 1 / 0)
    monkeypatch.setattr("model_prediction.portfolio.auto_executor.load_auto_buyer_state", lambda: _state())
    check = make_manual_buy_check(AuditLog(tmp_path / "audit.jsonl"), live_root=tmp_path)
    reason = check(ticket=_ticket(), pick_row=_pick(), live_snapshot=_snapshot())
    assert "could not be checked" in reason


def test_cli_execute_wires_the_check_for_buys_only(tmp_path, monkeypatch):
    built: list[dict[str, Any]] = []

    class Recorder:
        def __init__(self, audit, **kwargs: Any) -> None:
            built.append(kwargs)

    monkeypatch.setattr(commands, "PolymarketExecutor", Recorder)
    monkeypatch.setattr(commands, "_execute_or_report_unknown", lambda *a, **k: {"status": "dry_run"})
    monkeypatch.setattr(commands, "_row_artifact_qualified", lambda *a, **k: True)
    monkeypatch.setattr(
        commands, "unit_policy", lambda _config: type("Policy", (), {"unit_value_usd": 5.0})()
    )

    class Ledger:
        def rows(self):
            return [{"pick_id": "pick-1", "units": "1", "model_probability": "0.6"}]

    for action in ("buy", "sell"):
        args = type(
            "Args",
            (),
            {
                "pick_id": "pick-1",
                "manual_research_order": False,
                "action": action,
                "market_slug": SLUG,
                "side": "long",
                "order_type": "limit_gtc",
                "price": 0.5,
                "size_shares": 10,
                "execute_flag": False,
            },
        )()
        commands.cmd_execute(args, {}, None, None, Ledger(), AuditLog(tmp_path / "a.jsonl"), tmp_path)
    assert callable(built[0]["buy_limit_check"])
    assert built[1]["buy_limit_check"] is None
