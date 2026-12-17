"""A hand-sold bet: the sale keeps its money, the win-loss record counts the pick.

quick-261203-0th. Before it, the settle pass re-graded an already settled ``manual_sell`` row from
stored scores or an exchange position resolution and replaced the sale's realized P&L.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from model_prediction.portfolio import auto_buyer_ledger as abl

NOW = datetime(2026, 12, 3, 6, 0, tzinfo=UTC)
SLUG = "tsc-nba-sac-pho-2026-12-02-221pt5"
AWAY = "Sacramento Kings"
HOME = "Phoenix Suns"
SALE_MONEY = ("result", "pnl_usd", "pnl_units", "status", "settled_at_utc")


class _Clock:
    """A settable ``utc_now``: each pass reads the value the test moved it to."""

    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class _Market:
    """Stub public gateway that counts ``market()`` calls."""

    def __init__(
        self,
        prices: Any = ("0", "1"),
        status: str = "MARKET_STATUS_RESOLVED",
        error: Exception | None = None,
        description: str = "",
    ) -> None:
        self.prices = prices
        self.status = status
        self.error = error
        self.description = description
        self.calls = 0

    def info(self) -> dict[str, Any]:
        info: dict[str, Any] = {"status": self.status, "description": self.description}
        if self.prices is not None:
            info["outcomePrices"] = (
                self.prices if isinstance(self.prices, str) else json.dumps(list(self.prices))
            )
        return info

    def market(self, slug: str) -> dict[str, Any]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.info()


class _Espn:
    def __init__(self, events: list[dict[str, Any]] | None = None) -> None:
        self.events = events or []

    def scoreboard(self, league: str, day: str) -> dict[str, Any]:
        return {"events": self.events}


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _row(start: str, **overrides: Any) -> dict[str, Any]:
    """The real SAC @ PHO under row's shape, as an open buy."""
    row: dict[str, Any] = {
        "order_id": "E39D330G15P2",
        "pick_id": "37424b97a0514f42",
        "market_slug": SLUG,
        "sport": "NBA",
        "market_type": "total",
        "selection": "under",
        "token_side": "short",
        "line": 221.5,
        "away_team": AWAY,
        "home_team": HOME,
        "event_start_utc": start,
        "executed_at_utc": "2026-12-03T01:26:08Z",
        "entry_price": 0.52,
        "shares": 9.62,
        "cost_usd": 5.0024,
        "fee_usd": 0.1696,
        "unit_value_usd": 5.0,
        "model_units": 1.0,
        "units": 1.0005,
        "fill_known": True,
        "status": "open",
        "result": "open",
        "pnl_usd": 0.0,
        "pnl_units": 0.0,
        "settled_at_utc": "",
        "away_score": None,
        "home_score": None,
    }
    row.update(overrides)
    return row


def _sold(start: str, **overrides: Any) -> dict[str, Any]:
    """The same buy after the operator sold it: money from the exchange's realizedPnl."""
    fields: dict[str, Any] = {
        "status": "settled",
        "result": "loss",
        "pnl_usd": -2.33,
        "pnl_units": -0.466,
        "settled_at_utc": "2026-12-03T04:01:22Z",
        "settlement_source": "manual_sell",
        "probability_clv": "+0.000000",
    }
    fields.update(overrides)
    return _row(start, **fields)


def _write(root: Path, *rows: dict[str, Any]) -> None:
    (root / "auto_buyer_ledger.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def _read(root: Path) -> dict[str, Any]:
    return abl.read_auto_buyer_ledger(root / "auto_buyer_ledger.jsonl")[0]


def _settle(root: Path, market: _Market, espn: _Espn | None = None, executor: Any = None) -> dict[str, Any]:
    return abl.settle_auto_buyer_ledger(
        data_root=root, espn=espn or _Espn(), polymarket_client=market, polymarket_executor=executor
    )


def _executor(*activities: dict[str, Any]) -> MagicMock:
    executor = MagicMock()
    executor.portfolio_snapshot.return_value = {"activities": list(activities)}
    return executor


def _money(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row.get(key) for key in SALE_MONEY}


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    stub = _Clock(NOW)
    monkeypatch.setattr(abl, "utc_now", stub)
    # No test may read the repo's odds tree for a close; the CLV test sets its own.
    monkeypatch.setattr(abl, "_resolve_closing_probability_for_auto_buyer", lambda *a, **k: None)
    return stub


# 1. record_result


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"settlement_source": "manual_sell", "result": "loss", "pick_result": "win"}, "win"),
        ({"settlement_source": "manual_sell", "result": "loss", "pick_result": "WIN"}, "win"),
        ({"settlement_source": "manual_sell", "result": "loss"}, ""),
        ({"settlement_source": "manual_sell", "result": "loss", "pick_result": ""}, ""),
        ({"settlement_source": "manual_sell", "result": "loss", "pick_result": "garbage"}, ""),
        ({"result": "Loss"}, "loss"),
        ({"result": "loss", "pick_result": "win"}, "loss"),
    ],
)
def test_record_result_counts_the_pick_only_for_a_hand_sold_row(row, expected):
    from model_prediction.portfolio.auto_buyer_ledger import record_result

    assert record_result(row) == expected


# 2. _resolved_market_result


@pytest.mark.parametrize(
    ("prices", "token_side", "description", "expected"),
    [
        (("0", "1"), "long", "", "loss"),
        (("0", "1"), "short", "", "win"),
        (("1", "0"), "long", "", "win"),
        (("0.52", "0.48"), "long", "", "push"),
        (("1", "0"), "long", "Settles to the last fair market price.", "win"),
    ],
)
def test_resolved_market_result_grades_by_outcome_index(prices, token_side, description, expected):
    from model_prediction.portfolio.auto_buyer_ledger import _resolved_market_result

    info = _Market(prices, description=description).info()
    assert _resolved_market_result(info, token_side) == expected


@pytest.mark.parametrize(
    ("market", "token_side"),
    [
        (_Market(("0", "1"), status="MARKET_STATUS_OPEN"), "short"),
        (_Market(("0", "1")), ""),
        (_Market("x"), "long"),
        (_Market(("x", "y")), "long"),
        (_Market(("0", "0", "1")), "long"),
        (_Market(("1", "1")), "long"),
        (_Market(None), "long"),
    ],
)
def test_resolved_market_result_declines_what_it_cannot_read(market, token_side):
    from model_prediction.portfolio.auto_buyer_ledger import _resolved_market_result

    assert _resolved_market_result(market.info(), token_side) is None


@pytest.mark.parametrize(
    ("prices", "token_side"), [(("0", "1"), "long"), (("0", "1"), "short"), (("1", "0"), "long")]
)
def test_resolved_market_result_matches_what_an_open_row_settles_to(tmp_path, prices, token_side):
    from model_prediction.portfolio.auto_buyer_ledger import _resolved_market_result

    market = _Market(prices)
    _write(tmp_path, _row(_iso(NOW - timedelta(hours=3)), token_side=token_side))

    _settle(tmp_path, market)

    assert _read(tmp_path)["result"] == _resolved_market_result(market.info(), token_side)


# 3. two passes over a sold row whose stored scores disagree with the sale


def test_sale_money_survives_two_passes_when_stored_scores_say_the_pick_won(tmp_path, clock):
    _write(tmp_path, _sold(_iso(NOW - timedelta(hours=6)), away_score=100, home_score=117))
    before = _read(tmp_path)
    market = _Market(("0", "1"))

    first = _settle(tmp_path, market)
    after_first = _read(tmp_path)
    clock.now = NOW + timedelta(minutes=30)
    second = _settle(tmp_path, market)
    after_second = _read(tmp_path)

    assert _money(after_first) == _money(before)
    assert _money(after_second) == _money(before)
    assert after_second["pick_result"] == "win"
    assert (first["corrected"], second["corrected"]) == (0, 0)
    assert market.calls == 1


# 4. an exchange position resolution never touches a sold row


def test_exchange_resolution_never_rewrites_a_sale(tmp_path):
    _write(tmp_path, _sold(_iso(NOW - timedelta(hours=6))))
    before = _read(tmp_path)
    resolution = {
        "type": "ACTIVITY_TYPE_POSITION_RESOLUTION",
        "positionResolution": {
            "side": "POSITION_RESOLUTION_SIDE_LONG",
            "beforePosition": {"marketMetadata": {"slug": SLUG}},
            "updateTime": "2026-12-03T05:00:00Z",
        },
    }

    outcome = _settle(tmp_path, _Market(status="MARKET_STATUS_OPEN"), executor=_executor(resolution))

    assert _money(_read(tmp_path)) == _money(before)
    assert outcome["corrected"] == 0


# 5. first settlement of a sale, end to end


def test_first_settlement_books_the_sale_and_grades_the_pick_from_the_same_read(tmp_path, clock):
    start = _iso(NOW - timedelta(hours=3))
    _write(tmp_path, _row(start))
    sale = {
        "type": "ACTIVITY_TYPE_TRADE",
        "trade": {
            "marketSlug": SLUG,
            "updateTime": _iso(NOW - timedelta(hours=2)),
            "price": {"value": "0.6800"},
            "qtyDecimal": "9.6200",
            "isAggressor": True,
            "realizedPnl": {"value": "-2.33"},
            "aggressorExecution": {
                "order": {
                    "side": "ORDER_SIDE_BUY",
                    "intent": "ORDER_INTENT_SELL_SHORT",
                    "price": {"value": "0.68"},
                }
            },
            "passiveExecution": {"order": {"side": "ORDER_SIDE_SELL"}},
        },
    }
    espn = _Espn(
        [
            {
                "id": "401910083",
                "date": start,
                "competitions": [
                    {
                        "status": {"type": {"completed": True}},
                        "competitors": [
                            {"homeAway": "away", "team": {"displayName": AWAY}, "score": "100"},
                            {"homeAway": "home", "team": {"displayName": HOME}, "score": "117"},
                        ],
                    }
                ],
            }
        ]
    )
    market = _Market(("0", "1"))
    executor = _executor(sale)

    _settle(tmp_path, market, espn=espn, executor=executor)
    first = _read(tmp_path)

    assert (first["status"], first["settlement_source"]) == ("settled", "manual_sell")
    assert (first["result"], first["pnl_usd"]) == ("loss", -2.33)
    assert (first["away_score"], first["home_score"]) == (100, 117)
    assert first["pick_result"] == "win"
    assert market.calls == 1

    clock.now = NOW + timedelta(minutes=30)
    _settle(tmp_path, market, espn=espn, executor=executor)

    assert _read(tmp_path) == first
    assert market.calls == 1


# 6. unresolved, then resolved


def test_unresolved_market_is_asked_again_only_after_the_recheck_interval(tmp_path, clock):
    _write(tmp_path, _sold(_iso(NOW - timedelta(hours=1))))
    market = _Market(("0", "1"), status="MARKET_STATUS_OPEN")

    _settle(tmp_path, market)
    row = _read(tmp_path)
    assert "pick_result" not in row
    assert row["pick_result_checked_at_utc"] == _iso(NOW)
    assert market.calls == 1

    clock.now = NOW + timedelta(minutes=10)
    _settle(tmp_path, market)
    assert market.calls == 1

    clock.now = NOW + timedelta(minutes=16)
    market.status = "MARKET_STATUS_RESOLVED"
    _settle(tmp_path, market)
    assert market.calls == 2
    assert _read(tmp_path)["pick_result"] == "win"


# 6b. the final score grades the pick while the market is still open


def _final(start: str, completed: bool = True) -> _Espn:
    return _Espn(
        [
            {
                "id": "401910083",
                "date": start,
                "competitions": [
                    {
                        "status": {"type": {"completed": completed}},
                        "competitors": [
                            {"homeAway": "away", "team": {"displayName": AWAY}, "score": "100"},
                            {"homeAway": "home", "team": {"displayName": HOME}, "score": "117"},
                        ],
                    }
                ],
            }
        ]
    )


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, "win"),
        (
            {"selection": "over", "token_side": "long", "result": "win", "pnl_usd": 4.48, "pnl_units": 0.896},
            "loss",
        ),
        ({"market_type": "spread", "selection": "home", "line": -17.0}, "push"),
        ({"market_type": "moneyline", "selection": "away", "line": None}, "loss"),
    ],
    ids=["sale-loss-pick-win", "sale-win-pick-loss", "spread", "moneyline"],
)
def test_open_market_sold_pick_is_graded_from_the_final_score(tmp_path, clock, overrides, expected):
    start = _iso(NOW - timedelta(hours=3))
    _write(tmp_path, _sold(start, **overrides))
    before = _read(tmp_path)
    market = _Market(("0", "1"), status="MARKET_STATUS_OPEN")

    _settle(tmp_path, market, espn=_final(start))
    first = _read(tmp_path)

    assert first["pick_result"] == expected
    assert first["pick_result_checked_at_utc"] == _iso(NOW)
    assert _money(first) == _money(before)

    clock.now = NOW + timedelta(minutes=30)
    _settle(tmp_path, market, espn=_final(start))

    assert _read(tmp_path) == first
    assert market.calls == 1


def test_sold_pick_waits_for_the_game_to_be_final(tmp_path, clock):
    start = _iso(NOW - timedelta(hours=1))
    _write(tmp_path, _sold(start))
    market = _Market(status="MARKET_STATUS_OPEN")

    _settle(tmp_path, market, espn=_final(start, completed=False))
    assert "pick_result" not in _read(tmp_path)

    clock.now = NOW + timedelta(minutes=10)
    _settle(tmp_path, market, espn=_final(start))
    assert "pick_result" not in _read(tmp_path)

    clock.now = NOW + timedelta(minutes=16)
    _settle(tmp_path, market, espn=_final(start))
    assert _read(tmp_path)["pick_result"] == "win"


def test_failed_market_read_still_grades_from_the_final_score(tmp_path):
    start = _iso(NOW - timedelta(hours=3))
    _write(tmp_path, _sold(start))

    _settle(tmp_path, _Market(error=httpx.HTTPError("throttled")), espn=_final(start))

    assert _read(tmp_path)["pick_result"] == "win"


@pytest.mark.parametrize(
    "overrides",
    [
        {"line": None, "market_slug": "tsc-nba-sac-pho"},
        {"selection": ""},
        {
            "market_type": "spread",
            "selection": "home",
            "line": None,
            "market_slug": "asc-nba-sac-pho-2026-12-02-pos-2pt5",
        },
    ],
    ids=["no-line", "no-selection", "home-spread-slug-line-only"],
)
def test_sold_pick_is_not_graded_from_a_score_without_its_line_or_side(tmp_path, overrides):
    start = _iso(NOW - timedelta(hours=3))
    _write(tmp_path, _sold(start, **overrides))

    _settle(tmp_path, _Market(status="MARKET_STATUS_OPEN"), espn=_final(start))

    assert "pick_result" not in _read(tmp_path)


def test_first_settlement_of_a_sale_grades_the_pick_from_the_final_score(tmp_path):
    start = _iso(NOW - timedelta(hours=3))
    _write(tmp_path, _row(start))
    sale = {
        "type": "ACTIVITY_TYPE_TRADE",
        "trade": {
            "marketSlug": SLUG,
            "updateTime": _iso(NOW - timedelta(hours=2)),
            "price": {"value": "0.6800"},
            "qtyDecimal": "9.6200",
            "isAggressor": True,
            "realizedPnl": {"value": "-2.33"},
            "aggressorExecution": {
                "order": {
                    "side": "ORDER_SIDE_BUY",
                    "intent": "ORDER_INTENT_SELL_SHORT",
                    "price": {"value": "0.68"},
                }
            },
            "passiveExecution": {"order": {"side": "ORDER_SIDE_SELL"}},
        },
    }

    _settle(tmp_path, _Market(status="MARKET_STATUS_OPEN"), espn=_final(start), executor=_executor(sale))
    row = _read(tmp_path)

    assert (row["settlement_source"], row["result"], row["pnl_usd"]) == ("manual_sell", "loss", -2.33)
    assert (row["away_score"], row["home_score"]) == (100, 117)
    assert row["pick_result"] == "win"
    assert row["pick_result_checked_at_utc"] == _iso(NOW)


# 7. grading window


@pytest.mark.parametrize(
    "start",
    [_iso(NOW - timedelta(days=8)), _iso(NOW + timedelta(hours=1)), "not-a-time"],
    ids=["older-than-the-window", "not-started", "unreadable-start"],
)
def test_no_grading_fetch_outside_the_window(tmp_path, start):
    _write(tmp_path, _sold(start))
    market = _Market(("0", "1"))

    _settle(tmp_path, market)

    assert market.calls == 0
    assert "pick_result" not in _read(tmp_path)


# 8. a failing fetch


@pytest.mark.parametrize("error", [httpx.HTTPError("throttled"), RuntimeError("boom")])
def test_failed_grading_fetch_leaves_the_sale_alone_and_is_stamped(tmp_path, error):
    _write(tmp_path, _sold(_iso(NOW - timedelta(hours=1))))
    before = _read(tmp_path)

    _settle(tmp_path, _Market(error=error))

    row = _read(tmp_path)
    assert _money(row) == _money(before)
    assert "pick_result" not in row
    assert row["pick_result_checked_at_utc"] == _iso(NOW)


# 9. the closing-line backfill still reaches a sold row


def test_sold_row_still_gets_its_closing_price_backfilled(tmp_path, monkeypatch):
    monkeypatch.setattr(abl, "_resolve_closing_probability_for_auto_buyer", lambda *a, **k: 0.6)
    row = _sold(_iso(NOW - timedelta(hours=1)))
    del row["probability_clv"]
    _write(tmp_path, row)

    _settle(tmp_path, _Market(status="MARKET_STATUS_OPEN"))

    settled = _read(tmp_path)
    assert settled["closing_price"] == "0.600000"
    assert settled["probability_clv"] == f"{0.6 - 0.52:+.6f}"


# 10. fair value


def test_fair_value_resolution_grades_the_pick_a_push(tmp_path):
    _write(tmp_path, _sold(_iso(NOW - timedelta(hours=1))))
    before = _read(tmp_path)

    _settle(tmp_path, _Market(("0.40", "0.60")))

    row = _read(tmp_path)
    assert row["pick_result"] == "push"
    assert _money(row) == _money(before)
    assert "settlement_type" not in row


# 11. the performance summary


def test_summary_counts_sold_rows_by_pick_and_keeps_money_on_the_sale():
    start = _iso(NOW - timedelta(hours=6))
    rows = [
        _row(start, status="settled", result="win", pnl_usd=5.0),
        _row(start, status="settled", result="loss", pnl_usd=-5.0),
        _sold(start, pick_result="win"),
        _sold(start, pnl_usd=-1.0),
    ]

    summary = abl.summarize_auto_buyer_performance(rows)

    assert (summary["wins"], summary["losses"], summary["pushes"]) == (2, 1, 0)
    assert summary["record"] == "2W - 1L"
    assert summary["settled_orders"] == 4
    assert summary["realized_pnl_usd"] == -3.33
