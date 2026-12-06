"""The WebSocket pass of ``capture_slate_snapshots``: full books for the primary tier, REST as fallback.

Fake sockets and a mock REST transport only; nothing here opens a connection.
"""

from __future__ import annotations

import base64
import functools
import json
import threading
import time
from argparse import Namespace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from model_prediction.cli import commands
from model_prediction.data_sources import polymarket_us
from model_prediction.data_sources import polymarket_us_ws as ws
from model_prediction.data_sources.polymarket_us import (
    PolymarketSnapshotStore,
    PolymarketUSClient,
    capture_slate_snapshots,
)

_NOW = datetime(2026, 10, 22, 10, tzinfo=UTC)
_DAY = "2026-10-22"
_WS_LABEL = "live_ws_market_data"
_BOOK_LABEL = "live_gateway_market_and_book_response"
_DETAIL_LABEL = "live_gateway_event_detail_quote"


@pytest.fixture(autouse=True)
def _unpaced_capture(monkeypatch) -> None:
    monkeypatch.setattr(polymarket_us, "CAPTURE_MIN_REQUEST_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(polymarket_us, "EVENT_DETAIL_MIN_REQUEST_INTERVAL_SECONDS", 0.0)


def _market(slug: str, market_type: str = "moneyline") -> dict:
    return {
        "market_id": f"id-{slug}",
        "market_slug": slug,
        "market_type": market_type,
        "line": None,
        "sides": [{"description": "Hawks", "is_long": True}, {"description": "Magic", "is_long": False}],
    }


def _event(event_slug: str, markets: list[dict], hours: float = 2) -> dict:
    return {
        "event_id": f"id-{event_slug}",
        "event_slug": event_slug,
        "event_start_utc": (_NOW + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "markets": markets,
    }


def _book(slug: str, bid: str = "0.40", ask: str = "0.44", **overrides) -> dict:
    book = {
        "marketSlug": slug,
        "bids": [{"px": {"value": bid}, "qty": "10"}],
        "offers": [{"px": {"value": ask}, "qty": "7"}],
        "state": "MARKET_STATE_OPEN",
        "transactTime": "2026-10-20T08:00:00.123456789Z",
    }
    book.update(overrides)
    return book


class _Gateway:
    """Mock REST gateway behind a real ``PolymarketUSClient``; records every /book request."""

    def __init__(self, *, quoted: tuple[str, ...] = (), broken: tuple[str, ...] = (), on_book=None) -> None:
        self.quoted = quoted  # slugs the event detail quotes
        self.broken = broken  # slugs whose /book answers 500
        self.on_book = on_book
        self.books: list[str] = []
        self.client = PolymarketUSClient(
            "https://example.test",
            httpx.Client(transport=httpx.MockTransport(self._handle)),
            max_attempts=1,
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        parts = request.url.path.strip("/").split("/")
        if parts[1] == "events":
            markets = [
                {
                    "slug": slug,
                    "status": "MARKET_STATUS_OPEN",
                    "active": True,
                    "closed": False,
                    "bestBidQuote": {"value": "0.30"},
                    "bestAskQuote": {"value": "0.34"},
                }
                for slug in self.quoted
            ]
            return httpx.Response(200, json={"event": {"markets": markets}})
        slug = parts[2]
        self.books.append(slug)
        if self.on_book is not None:
            self.on_book(slug)
        if slug in self.broken:
            return httpx.Response(500)
        return httpx.Response(200, json={"marketData": _book(slug, bid="0.50", ask="0.54")})


class _Fetcher:
    """A fetcher answering every requested slug in ``books`` (all of them when None)."""

    def __init__(self, books: set[str] | None = None, received=_NOW + timedelta(seconds=30)) -> None:
        self.answer = books
        self.received = received
        self.calls: list[tuple[list[str], float]] = []

    def __call__(self, slugs, *, deadline_seconds: float) -> ws.WsBookResult:
        self.calls.append((list(slugs), deadline_seconds))
        books = {
            slug: ws.WsBook({**_book(slug), "_response_source": ws.RESPONSE_SOURCE}, self.received)
            for slug in slugs
            if self.answer is None or slug in self.answer
        }
        omitted = {slug: "no_snapshot_before_deadline" for slug in slugs if slug not in books}
        return ws.WsBookResult(books, omitted, None, (), 1, 0.0, {})


class _Socket:
    def __init__(self, *messages: str) -> None:
        self.messages = list(messages)

    def send(self, message: str) -> None:
        pass

    def recv(self, timeout: float | None = None) -> str:
        if not self.messages:
            time.sleep(timeout or 0)
            raise TimeoutError
        return self.messages.pop(0)

    def close(self) -> None:
        pass


def _message(book: dict) -> str:
    return json.dumps({"marketData": book})


def _socket_fetcher(connect, **kwargs):
    """The real ``fetch_ws_books`` over a fake socket."""
    kwargs.setdefault("auth_headers", dict)
    return functools.partial(ws.fetch_ws_books, connect=connect, **kwargs)


def _rows(root) -> list[dict]:
    path = PolymarketSnapshotStore.for_sport_date(root, "nba", _DAY).path
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _capture(gateway: _Gateway, events: list[dict], root, **kwargs) -> dict:
    kwargs.setdefault("max_workers", 1)
    return capture_slate_snapshots(gateway.client, {"NBA": events}, root, _DAY, now=_NOW, **kwargs)


# --- label --------------------------------------------------------------------------------------


def test_websocket_rows_carry_their_own_source_label(tmp_path) -> None:
    assert polymarket_us._RECONSTRUCTION_SOURCE_BY_RESPONSE[ws.RESPONSE_SOURCE] == _WS_LABEL

    result = _capture(_Gateway(), [_event("ev", [_market("a")])], tmp_path, ws_book_fetcher=_Fetcher())

    assert result["captured_by_source"] == {_WS_LABEL: 1}
    (row,) = _rows(tmp_path)
    assert row["reconstruction_status_source"] == _WS_LABEL
    assert row["transact_time_utc"] == "2026-10-20T08:00:00.123456789Z"
    assert (row["long"]["bid"], row["long"]["ask"], row["long"]["ask_size"]) == (0.40, 0.44, 7.0)
    assert (row["league"], row["event_id"], row["market_type"]) == ("NBA", "id-ev", "moneyline")
    assert row["timestamp_valid"] is True and row["usage"] == "prospective_executable_bbo"


# --- a failing socket changes nothing ------------------------------------------------------------


class _Refused(Exception):
    def __init__(self, status: int) -> None:
        super().__init__("refused")
        self.response = SimpleNamespace(status_code=status)


def _raising_connect(error: Exception):
    def connect(headers, open_timeout):
        raise error

    return connect


def _raising_fetcher(slugs, *, deadline_seconds):
    raise RuntimeError("socket module blew up")


def _unusable_rows(book, received):
    def fetch(slugs, *, deadline_seconds):
        return ws.WsBookResult({slug: ws.WsBook(book, received) for slug in slugs}, {}, None, (), 1, 0.0, {})

    return fetch


def _hanging_connect(headers, open_timeout):
    threading.Event().wait(open_timeout + 0.5)
    raise TimeoutError


_FAILURES = {
    "fetcher_raises": (_raising_fetcher, "fetch_failed:RuntimeError"),
    "fetcher_returns_garbage": (lambda slugs, *, deadline_seconds: None, "fetch_failed:AttributeError"),
    "package_missing": (_socket_fetcher(_raising_connect(ImportError())), "websockets_not_installed"),
    "handshake_401": (_socket_fetcher(_raising_connect(_Refused(401))), "auth_rejected:401"),
    "handshake_429": (_socket_fetcher(_raising_connect(_Refused(429))), "rate_limited:429"),
    "connect_timeout": (_socket_fetcher(_hanging_connect), "deadline_exceeded_while_connecting"),
    "book_unreadable": (_unusable_rows(None, _NOW), None),
    "receipt_time_missing": (_unusable_rows(_book("x"), None), None),
    "receipt_time_naive": (_unusable_rows(_book("x"), _NOW.replace(tzinfo=None)), None),
}


@pytest.mark.parametrize("mode", sorted(_FAILURES))
def test_failing_websocket_run_matches_a_run_without_a_fetcher(mode, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(polymarket_us, "utc_now", lambda: _NOW + timedelta(seconds=5))
    monkeypatch.setattr(polymarket_us, "CAPTURE_WS_DEADLINE_SECONDS", 0.2)
    fetcher, failure = _FAILURES[mode]
    events = [
        _event("ev", [_market("a"), _market("b", "spread"), _market("c", "total")]),
        _event("live", [_market("d")], hours=-1),
    ]

    def run(root, **kwargs):
        gateway = _Gateway(quoted=("a",), broken=("c",))
        result = _capture(gateway, events, root, **kwargs)
        result.pop("elapsed_seconds")
        return result, _rows(root), gateway.books

    plain, plain_rows, plain_books = run(tmp_path / "plain")
    result, rows, books = run(tmp_path / "ws", ws_book_fetcher=fetcher)
    extra = {key: result.pop(key) for key in list(result) if key.startswith("ws_")}

    assert not any(key.startswith("ws_") for key in plain)
    assert result == plain
    assert rows == plain_rows and books == plain_books
    assert plain["captured"] == 4 and plain["failures"] == 1  # the comparison is not between empty runs
    assert extra["ws_captured"] == 0 and extra["ws_requested"] == 3
    assert extra["ws_failure"] == failure
    assert sum(extra["ws_omitted"].values()) == 3


def test_one_row_that_fails_to_build_falls_through_to_book_alone(tmp_path) -> None:
    def fetch(slugs, *, deadline_seconds):
        books = {
            slug: ws.WsBook({**_book(slug), "_response_source": ws.RESPONSE_SOURCE}, _NOW) for slug in slugs
        }
        books["bad"] = ws.WsBook(None, _NOW)
        return ws.WsBookResult(books, {}, None, (), 1, 0.0, {})

    gateway = _Gateway()
    events = [_event("ev", [_market("a"), _market("bad", "spread")])]
    result = _capture(gateway, events, tmp_path, ws_book_fetcher=fetch)

    assert gateway.books == ["bad"]
    assert result["ws_captured"] == 1 and result["ws_omitted"] == {"row_build_failed": 1}
    assert result["captured_by_source"] == {_BOOK_LABEL: 1, _WS_LABEL: 1}
    assert result["failures"] == 0 and result["failure_details"] == []


def test_client_that_cannot_build_rows_itself_stays_on_rest(tmp_path) -> None:
    class Client:
        def snapshot_from_slate(self, event, market):
            return {
                "market_slug": market["market_slug"],
                "event_start_utc": event["event_start_utc"],
                "observed_at_utc": "2026-10-22T10:00:00Z",
                "long": {"ask": 0.55},
                "short": {"ask": 0.47},
            }

    events = {"NBA": [_event("ev", [_market("a")])]}
    result = capture_slate_snapshots(Client(), events, tmp_path, _DAY, now=_NOW, ws_book_fetcher=_Fetcher())

    assert result["captured"] == 1 and result["ws_omitted"] == {"row_build_failed": 1}


# --- point in time -------------------------------------------------------------------------------


def test_each_websocket_row_keeps_its_own_receipt_time(monkeypatch, tmp_path) -> None:
    capture_ticks = iter(_NOW + timedelta(minutes=30, seconds=n) for n in range(1000))
    monkeypatch.setattr(polymarket_us, "utc_now", lambda: next(capture_ticks))
    receipts = iter(_NOW + timedelta(seconds=n) for n in range(1, 1000))
    socket = _Socket(_message(_book("a")), _message(_book("b")))
    fetcher = _socket_fetcher(lambda headers, timeout: socket, clock=lambda: next(receipts))

    _capture(
        _Gateway(), [_event("ev", [_market("a"), _market("b", "spread")])], tmp_path, ws_book_fetcher=fetcher
    )

    assert {row["market_slug"]: row["observed_at_utc"] for row in _rows(tmp_path)} == {
        "a": "2026-10-22T10:00:01Z",
        "b": "2026-10-22T10:00:02Z",
    }


def test_websocket_book_received_after_the_start_is_not_timestamp_valid(tmp_path) -> None:
    fetcher = _Fetcher(received=_NOW + timedelta(hours=3))

    result = _capture(_Gateway(), [_event("ev", [_market("a")])], tmp_path, ws_book_fetcher=fetcher)

    assert _rows(tmp_path)[0]["timestamp_valid"] is False
    assert result["timestamp_invalid_count"] == 1
    assert result["nba_missing_quote_event_ids"]["moneyline"] == ["id-ev"]


# --- /book fallback and counters -----------------------------------------------------------------


def test_book_is_requested_only_for_what_the_websocket_omitted(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(polymarket_us, "CAPTURE_WS_DEADLINE_SECONDS", 0.3)
    socket = _Socket(_message(_book("a")), _message(_book("one-sided", offers=[])))
    events = [_event("ev", [_market("a"), _market("one-sided", "spread"), _market("silent", "total")])]
    gateway = _Gateway()

    result = _capture(gateway, events, tmp_path, ws_book_fetcher=_socket_fetcher(lambda h, t: socket))

    assert sorted(gateway.books) == ["one-sided", "silent"]
    assert result["captured_by_source"] == {_BOOK_LABEL: 2, _WS_LABEL: 1}
    assert result["ws_requested"] == 3 and result["ws_captured"] == 1
    assert result["ws_omitted"] == {"no_snapshot_before_deadline": 1, "one_sided_book": 1}
    assert result["ws_failure"] is None and result["ws_elapsed_seconds"] >= 0.2
    assert result["captured"] == 3 and result["failures"] == 0 and result["primary_contracts"] == 3


def test_detail_then_websocket_then_book_rows_and_a_complete_file(monkeypatch, tmp_path) -> None:
    # Detail rows are stamped before the socket's receipt time (+30s), /book rows after it.
    ticks = iter([_NOW + timedelta(seconds=10)])
    monkeypatch.setattr(polymarket_us, "utc_now", lambda: next(ticks, _NOW + timedelta(seconds=60)))
    seen_at_first_book: list[list[str]] = []
    gateway = _Gateway(
        quoted=("a",),
        on_book=lambda slug: seen_at_first_book.append(
            [r["reconstruction_status_source"] for r in _rows(tmp_path)]
        ),
    )
    events = [_event("ev", [_market("a"), _market("b", "spread")])]

    result = _capture(gateway, events, tmp_path, ws_book_fetcher=_Fetcher({"a"}))

    assert seen_at_first_book == [[_DETAIL_LABEL, _WS_LABEL]]
    assert [(r["market_slug"], r["reconstruction_status_source"]) for r in _rows(tmp_path)] == [
        ("a", _DETAIL_LABEL),
        ("a", _WS_LABEL),
        ("b", _BOOK_LABEL),
    ]
    store = PolymarketSnapshotStore.for_sport_date(tmp_path, "nba", _DAY)
    assert store.latest("a")["reconstruction_status_source"] == _WS_LABEL
    assert gateway.books == ["b"]
    assert result["captured"] == 3 and result["captured_by_league"] == {"NBA": 3}
    assert result["covered_book_failures"] == 0 and result["failures"] == 0


def test_websocket_capturing_every_primary_contract_counts_them_and_completes_the_file(tmp_path) -> None:
    gateway = _Gateway(broken=("a", "b", "c"))
    events = [_event("ev", [_market("a"), _market("b", "spread"), _market("c", "total")])]
    started_ns = time.time_ns()

    result = _capture(gateway, events, tmp_path, ws_book_fetcher=_Fetcher())

    assert gateway.books == []
    assert result["status"] == "ok" and result["captured"] == 3 and result["failures"] == 0
    assert result["missing_executable_ask"] == 0 and result["skipped_after_time_budget"] == 0
    assert result["nba_missing_quote_event_ids"] == {"moneyline": [], "spread": [], "total": []}
    path = PolymarketSnapshotStore.for_sport_date(tmp_path, "nba", _DAY).path
    # mark_captured ran: the file no longer carries the capture-in-progress mtime.
    assert path.stat().st_mtime_ns >= started_ns - 2_000_000_000


# --- what the fetcher is asked for ---------------------------------------------------------------


def test_only_buildable_primary_contracts_are_sent_to_the_fetcher(tmp_path) -> None:
    ladder = []
    for slug, price in (("near", 0.52), ("far", 0.95)):
        market = _market(slug, "spread")
        market["sides"][0]["price_probability"] = price
        ladder.append(market)
    bare = {"market_slug": "bare", "market_type": "moneyline", "line": None}
    events = {
        "NBA": [_event("ev", [_market("a"), bare, *ladder]), _event("live", [_market("started")], hours=-1)],
        "MLB": [_event("other", [_market("secondary-league")])],
    }
    gateway = _Gateway()
    gateway.client.snapshot = lambda slug: gateway.client._build_snapshot(
        {
            "id": 1,
            "gameStartTime": "2026-10-22T12:00:00Z",
            "marketSides": [{"long": True, "description": "y"}, {"description": "n"}],
        },
        gateway.client.book(slug),
        slug,
        _NOW,
    )
    fetcher = _Fetcher()

    result = capture_slate_snapshots(
        gateway.client,
        events,
        tmp_path,
        _DAY,
        now=_NOW,
        max_workers=1,
        ladder_keep=1,
        ladder_leagues=frozenset({"NBA"}),
        priority_leagues=frozenset({"NBA"}),
        ws_book_fetcher=fetcher,
    )

    ((asked, _deadline),) = fetcher.calls
    assert sorted(asked) == ["a", "near"]
    assert sorted(gateway.books) == ["bare", "secondary-league", "started"]
    assert result["secondary_contracts"] == 2 and result["primary_contracts"] == 3


@pytest.mark.parametrize(("budget", "ceiling"), [(None, 10.0), (600.0, 10.0), (4.0, 4.0)])
def test_websocket_deadline_is_ten_seconds_or_what_is_left(budget, ceiling, tmp_path) -> None:
    fetcher = _Fetcher()

    _capture(
        _Gateway(),
        [_event("ev", [_market("a")])],
        tmp_path,
        ws_book_fetcher=fetcher,
        max_capture_seconds=budget,
    )

    ((_asked, deadline),) = fetcher.calls
    assert ceiling - 1 < deadline <= ceiling


def test_websocket_is_skipped_when_no_budget_is_left(tmp_path) -> None:
    fetcher = _Fetcher()

    result = _capture(
        _Gateway(), [_event("ev", [_market("a")])], tmp_path, ws_book_fetcher=fetcher, max_capture_seconds=0.0
    )

    assert fetcher.calls == []
    assert result["ws_requested"] == 0 and result["ws_failure"] == "no_time_budget"
    assert result["skipped_after_time_budget"] == 1


def test_websocket_time_counts_inside_the_capture_budget(tmp_path) -> None:
    def slow(slugs, *, deadline_seconds):
        time.sleep(deadline_seconds + 0.05)
        return ws.WsBookResult({}, {}, None, (), 1, 0.0, {})

    gateway = _Gateway()
    result = _capture(
        gateway, [_event("ev", [_market("a")])], tmp_path, ws_book_fetcher=slow, max_capture_seconds=0.3
    )

    assert gateway.books == [] and result["skipped_after_time_budget"] == 1


# --- credentials and the kill switch -------------------------------------------------------------


def _secret() -> str:
    raw = ed25519.Ed25519PrivateKey.generate().private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
    )
    return base64.b64encode(raw).decode()


@pytest.mark.parametrize(
    "environ",
    [
        {},
        {"POLYMARKET_KEY_ID": "key"},
        {"POLYMARKET_SECRET_KEY": None},
        {"POLYMARKET_KEY_ID": "", "POLYMARKET_SECRET_KEY": None},
    ],
    ids=["neither", "key_id_only", "secret_only", "blank_key_id"],
)
def test_no_connection_is_opened_without_credentials(environ, monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("POLYMARKET_KEY_ID", raising=False)
    monkeypatch.delenv("POLYMARKET_SECRET_KEY", raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, _secret() if value is None else value)
    connections: list[dict] = []

    def connect(headers, open_timeout):
        connections.append(headers)
        raise ConnectionError

    gateway = _Gateway()
    fetcher = functools.partial(ws.fetch_ws_books, connect=connect)  # the real credential lookup
    result = _capture(gateway, [_event("ev", [_market("a")])], tmp_path, ws_book_fetcher=fetcher)

    assert connections == []
    assert result["ws_failure"].startswith("credentials_unavailable:")
    assert gateway.books == ["a"] and result["captured"] == 1


def _slate_capture_kwargs(monkeypatch, tmp_path) -> dict:
    """Run the slate CLI with the gateway and the capture faked; return what the capture was given."""
    events = {"NBA": [{"event_id": "n"}]}

    class FakeClient:
        base_url = "https://example.test"
        client = None

        def __init__(self, *args, **kwargs) -> None:
            pass

        def sport_slate(self, sport, game_date, timezone_name):
            return SimpleNamespace(events=events, errors={})

    seen: dict = {}

    def fake_capture(client, events_by_league, root, game_date, **kwargs):
        seen.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr(commands, "PolymarketUSClient", FakeClient)
    monkeypatch.setattr(commands, "capture_slate_snapshots", fake_capture)
    monkeypatch.setattr(commands, "_open_pick_slugs", lambda root, sport=None: frozenset())
    config = {"project": {"ledger_path": str(tmp_path / "ledger.xlsx")}, "models": {"NBA": {"enabled": True}}}
    args = Namespace(
        provider="polymarket",
        league=None,
        all=False,
        sport="basketball",
        date=_DAY,
        timezone="America/New_York",
        no_snapshot_bbo=False,
    )
    commands._polymarket_slate(args, config)
    return seen


def test_slate_capture_uses_the_websocket_by_default(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("POLYMARKET_CAPTURE_WS", raising=False)

    assert _slate_capture_kwargs(monkeypatch, tmp_path)["ws_book_fetcher"] is ws.fetch_ws_books


@pytest.mark.parametrize("value", ["off", "0", "false", " OFF ", "False"])
def test_kill_switch_keeps_the_slate_capture_on_rest(value, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("POLYMARKET_CAPTURE_WS", value)

    assert _slate_capture_kwargs(monkeypatch, tmp_path)["ws_book_fetcher"] is None


def test_tests_run_with_the_websocket_switched_off(monkeypatch, tmp_path) -> None:
    assert _slate_capture_kwargs(monkeypatch, tmp_path)["ws_book_fetcher"] is None
