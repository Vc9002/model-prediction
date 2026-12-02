"""Bulk top-of-book read (``GET /v1/markets``) and its one use: the dashboard's position quotes."""

import json
import subprocess
from pathlib import Path

import httpx
import pytest

from model_prediction.dashboard import orders as dashboard_orders
from model_prediction.data_sources.polymarket_us import PolymarketUSClient


def _row(slug: str, bid: str | None = "0.4000", ask: str | None = "0.4400", **overrides) -> dict:
    row = {
        "slug": slug,
        "status": "MARKET_STATUS_OPEN",
        "active": True,
        "closed": False,
        "ep3Status": "OPEN",
        "feeCoefficient": 0.05,
        "bestBidQuote": None if bid is None else {"value": bid, "currency": "USD"},
        "bestAskQuote": None if ask is None else {"value": ask, "currency": "USD"},
    }
    row.update(overrides)
    return row


def _client(handler) -> PolymarketUSClient:
    return PolymarketUSClient("https://example.test", httpx.Client(transport=httpx.MockTransport(handler)))


def test_top_of_book_asks_for_repeated_slugs_with_a_limit_in_chunks_of_100() -> None:
    requests: list[httpx.QueryParams] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/markets"
        requests.append(request.url.params)
        rows = [_row(slug) for slug in request.url.params.get_list("slug")]
        return httpx.Response(200, json={"markets": rows}, headers={"Age": "7"})

    slugs = [f"m{index}" for index in range(250)]
    quotes = _client(handler).top_of_book([*slugs, "m0", ""])

    assert [len(params.get_list("slug")) for params in requests] == [100, 100, 50]
    assert [params["limit"] for params in requests] == ["100", "100", "50"]
    assert all("slugs" not in params for params in requests)
    assert list(quotes) == slugs
    quote = quotes["m0"]
    assert quote["long"] == {"bid": 0.40, "ask": 0.44}
    assert quote["short"] == {"bid": 0.56, "ask": 0.60}
    assert quote["quote_cache_age_seconds"] == 7.0
    assert quote["source"] == "live_gateway_bulk_markets_quote"
    # Nothing that would let it pass for an executable capture row.
    assert not {"usage", "market_state", "timestamp_valid", "transact_time_utc"} & set(quote)


def test_top_of_book_leaves_out_markets_without_an_open_uncrossed_quote() -> None:
    rows = [
        _row("good"),
        _row("one-sided", ask=None),
        _row("crossed", bid="0.60", ask="0.55"),
        _row("locked", bid="0.55", ask="0.55"),
        _row("boundary", bid="0", ask="0.55"),
        _row("at-one", bid="0.55", ask="1"),
        _row("not-finite", bid="nan"),
        _row("closed", closed=True),
        _row("inactive", active=False),
        _row("expired", status="MARKET_STATUS_CLOSED"),
        _row("halted", ep3Status="HALTED"),
    ]
    slugs = [row["slug"] for row in rows] + ["missing"]
    client = _client(lambda request: httpx.Response(200, json={"markets": rows}))

    assert list(client.top_of_book(slugs)) == ["good"]


def test_top_of_book_fails_closed_on_an_unrequested_market() -> None:
    # What an ignored filter looks like: unrelated rows come back.
    client = _client(lambda request: httpx.Response(200, json={"markets": [_row("wanted"), _row("other")]}))

    with pytest.raises(ValueError, match="unrequested_slug_other"):
        client.top_of_book(["wanted"])


def test_top_of_book_rejects_a_payload_without_a_market_list() -> None:
    client = _client(lambda request: httpx.Response(200, json={"markets": {"slug": "wanted"}}))

    with pytest.raises(TypeError):
        client.top_of_book(["wanted"])


def test_top_of_book_makes_no_request_for_no_slugs() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    assert _client(handler).top_of_book([]) == {}


@pytest.fixture
def quote_calls(monkeypatch) -> dict[str, list]:
    """Stub both quote routes and record which one each market went through."""
    calls: dict[str, list] = {"bulk": [], "single": []}

    def bulk(self, slugs):
        calls["bulk"].append(list(slugs))
        return {"in-bulk": {"long": {"bid": 0.40, "ask": 0.44}, "short": {"bid": 0.56, "ask": 0.60}}}

    def single(slug, *, client=None):
        calls["single"].append(slug)
        return {"long": {"bid": 0.30, "ask": 0.33}, "short": {"bid": 0.67, "ask": 0.70}}

    monkeypatch.setattr(PolymarketUSClient, "top_of_book", bulk)
    monkeypatch.setattr(dashboard_orders, "_live_bbo", single)
    return calls


@pytest.fixture
def live_portfolio(monkeypatch, tmp_path: Path, patch_dash) -> None:
    """An authenticated portfolio holding two long positions, with nothing leaving the process."""
    patch_dash("PORTFOLIO_HISTORY_FILE", tmp_path / "portfolio_history.json")
    patch_dash("_resolve_runner", lambda: ["model-prediction"])
    patch_dash("_live_model_links", dict)
    patch_dash("_human_market_name", lambda slug, *args, **kwargs: slug)
    monkeypatch.setenv("POLYMARKET_KEY_ID", "test-key")
    monkeypatch.setenv("POLYMARKET_SECRET_KEY", "test-secret")
    raw = {
        "status": "live",
        "observed_at_utc": "2026-12-02T15:00:00Z",
        "positions": {
            slug: {"netPositionDecimal": "3", "qtyAvailableDecimal": "3"} for slug in ("in-bulk", "left-out")
        },
        "activities": [],
        "balances": [],
    }
    monkeypatch.setattr(
        dashboard_orders.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, json.dumps(raw), ""),
    )


def _bids(view: dict) -> dict[str, float]:
    return {position["market_slug"]: position["bid"] for position in view["open"]["positions"]}


def test_bets_view_reads_positions_in_bulk_and_fetches_only_the_omitted_one(
    live_portfolio, quote_calls
) -> None:
    view = dashboard_orders.bets_view()

    assert quote_calls == {"bulk": [["in-bulk", "left-out"]], "single": ["left-out"]}
    assert _bids(view) == {"in-bulk": 0.40, "left-out": 0.30}
    assert {p["market_slug"]: p["exit_limit_default"] for p in view["open"]["positions"]} == {
        "in-bulk": 0.41,
        "left-out": 0.31,
    }


def test_bets_view_falls_back_to_every_market_when_the_bulk_read_fails(
    live_portfolio, quote_calls, monkeypatch
) -> None:
    def broken(self, slugs):
        raise ValueError("bulk_markets_returned_unrequested_slug_x")

    monkeypatch.setattr(PolymarketUSClient, "top_of_book", broken)

    view = dashboard_orders.bets_view()

    assert sorted(quote_calls["single"]) == ["in-bulk", "left-out"]
    assert _bids(view) == {"in-bulk": 0.30, "left-out": 0.30}


def test_sell_preview_never_uses_the_bulk_read(live_portfolio, quote_calls) -> None:
    result = dashboard_orders.preview_position_sell(
        {"market_slug": "in-bulk", "side": "long", "price": 0.35, "size_shares": 1}
    )

    assert result["status"] == "preview"
    assert result["current_bid"] == 0.30
    assert quote_calls["bulk"] == []
    assert quote_calls["single"].count("in-bulk") == 2  # the portfolio check and the gate's own read
