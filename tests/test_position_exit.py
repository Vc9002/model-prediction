"""The guarded exit path: live exchange exits and paper ledger closes (portfolio/position_exit.py)."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from model_prediction.audit import AuditLog
from model_prediction.data_sources.polymarket_execute import ExecutionGateError, PolymarketExecutor
from model_prediction.portfolio import position_exit
from model_prediction.portfolio.position_exit import (
    build_exit_ticket,
    close_paper_position,
    execute_live_exit,
    exit_subject_id,
)

SLUG = "aec-nba-bos-nyk-2026-12-11"
CREDS = {"POLYMARKET_KEY_ID": "test-key-id", "POLYMARKET_SECRET_KEY": "A" * 43 + "="}


def quote(*, bid: float = 0.55, start_in: timedelta | None = timedelta(hours=2), **overrides) -> dict:
    snapshot = {
        "market_slug": SLUG,
        "observed_at_utc": datetime.now(UTC).isoformat(),
        "market_state": "MARKET_STATE_OPEN",
        "event_start_utc": (datetime.now(UTC) + start_in).isoformat() if start_in is not None else None,
        "long": {"description": "Boston Celtics", "bid": bid, "ask": bid + 0.02, "bid_size": 500.0},
        "short": {
            "description": "New York Knicks",
            "bid": round(1 - bid - 0.02, 2),
            "ask": round(1 - bid, 2),
            "bid_size": 500.0,
        },
    }
    snapshot.update(overrides)
    return snapshot


def account(net: float = 10.0, available: float | None = None) -> dict:
    return {
        SLUG: {
            "netPosition": str(net),
            "qtyAvailable": str(abs(net) if available is None else available),
        }
    }


class Harness:
    def __init__(
        self, tmp_path: Path, *, snapshot: dict | None = None, positions: dict | None = None, answer="y"
    ):
        self.audit = AuditLog(tmp_path / "events.jsonl")
        self.posts: list[dict] = []
        self.executor = PolymarketExecutor(
            self.audit,
            confirm=lambda prompt: answer,
            environ=dict(CREDS),
            live_quote=lambda slug: snapshot if snapshot is not None else quote(),
        )

        def fake_request(method, path, payload=None):
            self.posts.append(payload)
            return {"id": f"order-{len(self.posts)}", "state": "ORDER_STATE_NEW"}

        self.executor._request = fake_request  # type: ignore[method-assign]
        self.positions = positions if positions is not None else account()

    def run(self, ticket, **kwargs):
        kwargs.setdefault("execute_flag", True)
        kwargs.setdefault("user_command", True)
        return execute_live_exit(self.executor, ticket, account_positions=lambda: self.positions, **kwargs)

    def event_types(self) -> list[str]:
        return [event["event_type"] for event in self.audit.events()]


# ----------------------------------------------------------------- live


def test_resting_exit_submits_a_sell_and_audits_intent_first(tmp_path) -> None:
    h = Harness(tmp_path)
    result = h.run(build_exit_ticket(SLUG, "long", 0.57, 10, ioc=False))
    assert result["status"] == "submitted"
    assert h.posts[0]["intent"] == "ORDER_INTENT_SELL_LONG"
    assert h.posts[0]["price"]["value"] == "0.57"
    assert h.posts[0]["participateDontInitiate"] is True
    assert h.event_types() == ["order_intent", "order_executed"]
    assert all(event["subject_id"] == exit_subject_id(SLUG, "long") for event in h.audit.events())


def test_short_ioc_exit_prices_in_the_long_coordinate(tmp_path) -> None:
    h = Harness(tmp_path, positions=account(net=-8.0))
    # short bid is 1 - 0.55 - 0.02 = 0.43
    h.executor._request = lambda method, path, payload=None: (  # type: ignore[method-assign]
        h.posts.append(payload) or {"id": "o-1", "state": "ORDER_STATE_FILLED", "cumQuantity": "8"}
    )
    result = h.run(build_exit_ticket(SLUG, "short", 0.43, 8, ioc=True))
    assert result["status"] == "submitted"
    assert h.posts[0]["intent"] == "ORDER_INTENT_SELL_SHORT"
    assert h.posts[0]["price"]["value"] == "0.57"


def test_no_execute_flag_is_a_dry_run_and_reads_nothing(tmp_path) -> None:
    h = Harness(tmp_path)
    result = h.run(build_exit_ticket(SLUG, "long", 0.57, 10, ioc=False), execute_flag=False)
    assert result["status"] == "dry_run"
    assert h.posts == [] and h.event_types() == []


def test_exit_needs_an_explicit_user_command(tmp_path) -> None:
    with pytest.raises(ExecutionGateError, match="explicit user command"):
        Harness(tmp_path).run(build_exit_ticket(SLUG, "long", 0.57, 10, ioc=False), user_command=False)


@pytest.mark.parametrize(
    ("positions", "size"),
    [
        (account(net=10.0), 11),  # more than held
        (account(net=10.0, available=4.0), 5),  # shares tied up in a working sell
        (account(net=-10.0), 5),  # held side is short, ticket says long
        ({}, 1),  # not held at all
    ],
)
def test_exit_refuses_shares_the_account_does_not_hold(tmp_path, positions, size) -> None:
    h = Harness(tmp_path, positions=positions)
    with pytest.raises(ExecutionGateError, match="available long shares"):
        h.run(build_exit_ticket(SLUG, "long", 0.57, size, ioc=False))
    assert h.posts == [] and h.event_types() == []


def test_exit_is_pre_tip_by_default_and_in_play_is_opt_in(tmp_path) -> None:
    started = quote(start_in=timedelta(minutes=-5))
    with pytest.raises(ExecutionGateError, match="already started"):
        Harness(tmp_path / "a", snapshot=started).run(build_exit_ticket(SLUG, "long", 0.57, 10, ioc=False))
    h = Harness(tmp_path / "b", snapshot=started)
    assert h.run(build_exit_ticket(SLUG, "long", 0.57, 10, ioc=False), allow_in_play=True)["status"] == (
        "submitted"
    )


@pytest.mark.parametrize("start", [None, "", "not-a-time"])
def test_exit_refuses_a_quote_without_a_readable_start(tmp_path, start) -> None:
    h = Harness(tmp_path, snapshot=quote(event_start_utc=start))
    with pytest.raises(ExecutionGateError, match="cannot be read"):
        h.run(build_exit_ticket(SLUG, "long", 0.57, 10, ioc=False))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"observed_at_utc": (datetime.now(UTC) - timedelta(minutes=10)).isoformat()}, "stale"),
        ({"market_state": "MARKET_STATE_SUSPENDED"}, "not open"),
        ({"long": {"description": "Boston Celtics", "bid": None}}, "no live long bid"),
    ],
)
def test_exit_refuses_a_bad_quote(tmp_path, overrides, message) -> None:
    h = Harness(tmp_path, snapshot=quote(**overrides))
    with pytest.raises(ExecutionGateError, match=message):
        h.run(build_exit_ticket(SLUG, "long", 0.57, 10, ioc=False))


@pytest.mark.parametrize(
    ("price", "ioc", "message"),
    [
        (0.55, False, "must be above the live bid"),  # a post-only sell at the bid would cross
        (0.56, True, "above the live bid"),  # an IOC above the bid cannot fill
        (0.49, True, "under the live bid"),  # sweeping more than 5c under the touch
        (0.555, False, "whole-cent"),
    ],
)
def test_exit_price_is_checked_against_the_live_bid(tmp_path, price, ioc, message) -> None:
    h = Harness(tmp_path)
    with pytest.raises(ExecutionGateError, match=message):
        h.run(build_exit_ticket(SLUG, "long", price, 10, ioc=ioc))
    assert h.posts == []


def test_an_exit_with_an_unknown_outcome_blocks_another(tmp_path) -> None:
    h = Harness(tmp_path)
    h.audit.append("order_intent", exit_subject_id(SLUG, "long"), {"intent_id": "crashed", "action": "sell"})
    with pytest.raises(ExecutionGateError, match="no known outcome"):
        h.run(build_exit_ticket(SLUG, "long", 0.57, 10, ioc=False))
    # A rejected earlier exit does not block.
    h.audit.append("order_rejected", exit_subject_id(SLUG, "long"), {"intent_id": "crashed"})
    assert h.run(build_exit_ticket(SLUG, "long", 0.57, 10, ioc=False))["status"] == "submitted"


def test_declined_confirmation_sends_nothing(tmp_path) -> None:
    h = Harness(tmp_path, answer="n")
    assert h.run(build_exit_ticket(SLUG, "long", 0.57, 10, ioc=False))["status"] == "declined"
    assert h.posts == [] and h.event_types() == ["order_declined"]


def test_cli_sell_position_live_places_the_exit(tmp_path, monkeypatch) -> None:
    """The bug this fixes: ``sell-position`` refused every exit ("no live side resolver")."""
    from model_prediction.cli import commands

    h = Harness(tmp_path)
    h.executor.account_positions = lambda: h.positions  # type: ignore[method-assign]
    monkeypatch.setattr(commands, "PolymarketExecutor", lambda audit: h.executor)
    args = argparse.Namespace(
        paper=False,
        market_slug=SLUG,
        side="long",
        price=0.57,
        size_shares=10.0,
        order_type="gtc",
        allow_in_play=False,
        execute_flag=True,
        order_id=None,
        pick_id=None,
        min_price=None,
    )
    out = commands.cmd_sell_position(args, None, None, None, None, h.audit, tmp_path)
    assert out["status"] == "submitted"
    assert (
        h.posts[0]["intent"] == "ORDER_INTENT_SELL_LONG"
        and h.posts[0]["tif"] == "TIME_IN_FORCE_GOOD_TILL_CANCEL"
    )


# ----------------------------------------------------------------- paper


def paper_row(**overrides) -> dict:
    row = {
        "order_id": "PAPER-1",
        "pick_id": "pick-paper-1",
        "status": "open",
        "market_slug": SLUG,
        "token_side": "long",
        "shares": 10.0,
        "entry_price": 0.50,
        "cost_usd": 5.0,
        "fee_usd": 0.1,
        "unit_value_usd": 5.0,
        "event_start_utc": (datetime.now(UTC) + timedelta(hours=2)).isoformat(),
    }
    row.update(overrides)
    return row


def write_ledger(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def read_ledger(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def close(path: Path, audit: AuditLog, **kwargs):
    kwargs.setdefault("execute_flag", True)
    kwargs.setdefault("user_command", True)
    kwargs.setdefault("confirm", lambda prompt: "y")
    kwargs.setdefault("live_quote", lambda slug: quote(bid=0.60))
    kwargs.setdefault("order_id", "PAPER-1")
    return close_paper_position(path, audit=audit, **kwargs)


def test_paper_close_settles_the_row_at_the_live_bid_and_audits_first(tmp_path) -> None:
    ledger = write_ledger(
        tmp_path / "paper_auto_buyer" / "auto_buyer_ledger.jsonl",
        [paper_row(), paper_row(order_id="PAPER-2")],
    )
    audit = AuditLog(tmp_path / "events.jsonl")
    result = close(ledger, audit)
    assert result["status"] == "closed"
    rows = read_ledger(ledger)
    row = rows[0]
    fee = position_exit.modeled_taker_fee_usd(10.0, 0.60)
    assert row["status"] == "settled" and row["settlement_source"] == "manual_sell" and row["paper_exit"]
    assert row["exit_price"] == 0.60 and row["exit_fee_usd"] == fee
    assert row["pnl_usd"] == pytest.approx(6.0 - fee - 5.1)
    assert row["result"] == "win" and row["pnl_units"] == pytest.approx(row["pnl_usd"] / 5.0, abs=1e-4)
    assert rows[1]["status"] == "open"  # the other row is untouched
    assert [e["event_type"] for e in audit.events()] == ["paper_position_exit"]
    with pytest.raises(ExecutionGateError, match="already settled"):
        close(ledger, audit)


def test_paper_close_dry_run_changes_nothing(tmp_path) -> None:
    ledger = write_ledger(tmp_path / "p" / "auto_buyer_ledger.jsonl", [paper_row()])
    before = ledger.read_text(encoding="utf-8")
    result = close(ledger, None, execute_flag=False)
    assert result["status"] == "dry_run" and result["exit_price"] == 0.60
    assert ledger.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_price": 0.61}, "under your limit"),
        ({"live_quote": lambda slug: quote(bid=0.60, long={"bid": 0.60, "bid_size": 3.0})}, "is not real"),
        ({"live_quote": lambda slug: quote(start_in=timedelta(minutes=-1))}, "already started"),
        ({"confirm": lambda prompt: "n"}, None),
    ],
)
def test_paper_close_refusals_leave_the_ledger_alone(tmp_path, kwargs, message) -> None:
    ledger = write_ledger(tmp_path / "p" / "auto_buyer_ledger.jsonl", [paper_row()])
    before = ledger.read_text(encoding="utf-8")
    audit = AuditLog(tmp_path / "events.jsonl")
    if message is None:
        assert close(ledger, audit, **kwargs)["status"] == "declined"
    else:
        with pytest.raises(ExecutionGateError, match=message):
            close(ledger, audit, **kwargs)
    assert ledger.read_text(encoding="utf-8") == before
    assert audit.events() == []


def test_paper_close_refuses_the_live_ledger(tmp_path, monkeypatch) -> None:
    from model_prediction.portfolio import auto_buyer_ledger

    ledger = write_ledger(tmp_path / "auto_buyer_ledger.jsonl", [paper_row()])
    monkeypatch.setattr(
        auto_buyer_ledger, "resolve_auto_buyer_paths", lambda: (ledger, ledger.with_suffix(".xlsx"))
    )
    with pytest.raises(ExecutionGateError, match="live ledger"):
        close(ledger, AuditLog(tmp_path / "events.jsonl"))


def test_cli_paper_close_end_to_end_under_the_buyer_lock(tmp_path, monkeypatch) -> None:
    from model_prediction import auto_buyer_lock
    from model_prediction.cli import commands
    from model_prediction.portfolio import auto_executor

    root = tmp_path / "paper_auto_buyer"
    ledger = write_ledger(root / "auto_buyer_ledger.jsonl", [paper_row()])
    monkeypatch.setattr(auto_executor, "PAPER_AUTO_BUYER_DATA_ROOT", root)
    monkeypatch.setattr(
        auto_buyer_lock, "auto_buyer_lock_path", lambda paths=None: tmp_path / "locks" / "ab.lock"
    )
    monkeypatch.setattr(position_exit, "_fetch_quote", lambda live_quote, slug: quote(bid=0.45))
    monkeypatch.setattr("builtins.input", lambda prompt="": "Y")
    args = argparse.Namespace(
        paper=True,
        order_id="PAPER-1",
        pick_id=None,
        min_price=0.45,
        allow_in_play=False,
        execute_flag=True,
        market_slug=None,
        side=None,
        price=None,
        size_shares=None,
        order_type="gtc",
    )
    audit = AuditLog(tmp_path / "events.jsonl")
    out = commands.cmd_sell_position(args, None, None, None, None, audit, tmp_path)
    assert out["status"] == "closed" and out["result"] == "loss"
    assert read_ledger(ledger)[0]["settlement_source"] == "manual_sell"


def test_dashboard_paper_close_preview_then_expired_nonce(tmp_path, monkeypatch) -> None:
    from model_prediction.dashboard import orders

    ledger = write_ledger(tmp_path / "paper_auto_buyer" / "auto_buyer_ledger.jsonl", [paper_row()])
    monkeypatch.setattr(orders, "_paper_auto_buyer_ledger_path", lambda: ledger)
    monkeypatch.setattr(position_exit, "_fetch_quote", lambda live_quote, slug: quote(bid=0.60))
    preview = orders.preview_paper_position_close({"order_id": "PAPER-1"})
    assert preview["status"] == "preview" and preview["exit_price"] == 0.60 and preview["nonce"]
    assert read_ledger(ledger)[0]["status"] == "open"
    assert orders.submit_paper_position_close({"nonce": "wrong"})["status"] == "refused"
    assert orders.preview_paper_position_close({"order_id": "nope"})["status"] == "refused"
