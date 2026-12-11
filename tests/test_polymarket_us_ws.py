"""Polymarket US markets WebSocket one-shot: fake sockets only, no network, no websockets package needed."""

from __future__ import annotations

import base64
import importlib
import json
import logging
import re
import sys
import threading
import time
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from model_prediction import data_sources
from model_prediction.data_sources import polymarket_us_ws as ws
from model_prediction.data_sources.polymarket_us import PolymarketUSClient

REPO = Path(__file__).resolve().parents[1]
MODULE = "model_prediction.data_sources.polymarket_us_ws"
TRANSACT_TIME = "2026-12-02T21:57:06.819358933Z"  # nanoseconds, as the live socket sends it


def _level(price: str, qty: str) -> dict:
    return {"px": {"value": price, "currency": "USD"}, "qty": qty}


def _book(slug: str, **overrides) -> dict:
    # Levels deliberately unsorted: best bid and offer must not depend on order.
    book = {
        "marketSlug": slug,
        "bids": [_level("0.4000", "5.0000"), _level("0.4100", "10.0000")],
        "offers": [_level("0.4500", "7.0000"), _level("0.4300", "3.0000")],
        "state": "MARKET_STATE_OPEN",
        "stats": {},
        "transactTime": TRANSACT_TIME,
    }
    book.update(overrides)
    return {key: value for key, value in book.items() if value is not None}


def _message(book: dict) -> str:
    return json.dumps({"requestId": "r", "subscriptionType": ws.SUBSCRIPTION_MARKET_DATA, "marketData": book})


class FakeSocket:
    """Plays a script of messages and exceptions, then stays silent until the receive timeout."""

    def __init__(self, *script: object) -> None:
        self.script = list(script)
        self.sent: list[dict] = []
        self.closed = False

    def send(self, message: str) -> None:
        self.sent.append(json.loads(message)["subscribe"])

    def recv(self, timeout: float | None = None) -> str:
        if not self.script:
            time.sleep(timeout or 0)
            raise TimeoutError
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item  # type: ignore[return-value]

    def close(self) -> None:
        self.closed = True


class Connector:
    def __init__(self, *outcomes: object) -> None:
        self.outcomes = list(outcomes)
        self.headers: list[dict[str, str]] = []

    def __call__(self, headers: dict[str, str], open_timeout: float):
        assert open_timeout > 0
        self.headers.append(headers)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _signer():
    count = iter(range(1, 100))
    return lambda: {"X-PM-Timestamp": str(next(count))}


def _fetch(slugs, connector, **kwargs):
    kwargs.setdefault("deadline_seconds", 2.0)
    kwargs.setdefault("auth_headers", _signer())
    return ws.fetch_ws_books(slugs, connect=connector, **kwargs)


def test_returns_rest_shaped_books_each_stamped_on_arrival():
    start = datetime(2026, 12, 2, 22, 0, tzinfo=UTC)
    ticks = iter(start + timedelta(seconds=n) for n in range(100))
    socket = FakeSocket(
        json.dumps({"heartbeat": {}}),
        "not json",
        _message(_book("someone-else")),
        json.dumps({"marketDataLite": {"marketSlug": "a"}}),
        _message(_book("a")),
        _message(_book("a", bids=[_level("0.2000", "1.0000")])),
        _message(_book("b")),
    )
    result = _fetch(["a", "b"], Connector(socket), clock=lambda: next(ticks))

    assert result.failure is None and result.omitted == {} and result.connections == 1
    assert socket.closed
    assert result.books["a"].book == {**_book("a"), "_response_source": "ws_market_data"}
    # One clock reading per received message: "a" was the 5th, "b" the 7th.
    assert result.books["a"].observed_at_utc == start + timedelta(seconds=4)
    assert result.books["b"].observed_at_utc == start + timedelta(seconds=6)
    assert result.ignored == {
        "heartbeat": 1,
        "unparseable_message": 1,
        "unrequested_market": 1,
        "other_message": 1,
        "later_update": 1,
    }


def test_book_is_consumable_by_the_existing_snapshot_builder():
    result = _fetch(["a"], Connector(FakeSocket(_message(_book("a")))))
    market = {"id": 1, "marketSides": [{"description": "Yes", "long": True}, {"description": "No"}]}
    quote = result.books["a"]
    snapshot = PolymarketUSClient._build_snapshot(market, quote.book, "a", quote.observed_at_utc)
    assert (snapshot["long"]["bid"], snapshot["long"]["bid_size"]) == (0.41, 10.0)
    assert (snapshot["long"]["ask"], snapshot["long"]["ask_size"]) == (0.43, 3.0)
    assert snapshot["transact_time_utc"] == TRANSACT_TIME
    assert snapshot["market_state"] == "MARKET_STATE_OPEN"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"state": "MARKET_STATE_SUSPENDED"}, "market_not_open"),
        ({"state": None}, "market_not_open"),
        ({"bids": [], "offers": []}, "empty_book"),
        ({"offers": None}, "one_sided_book"),
        ({"bids": []}, "one_sided_book"),
        ({"bids": {"px": 1}}, "unparseable_book"),
        ({"offers": [_level("0.4300", "3"), _level("abc", "3")]}, "unparseable_book"),
        ({"offers": [_level("0.4300", "0.0000")]}, "unparseable_book"),
        ({"offers": [_level("0.4300", "nan")]}, "unparseable_book"),
        ({"offers": [_level("1.0000", "3")]}, "unparseable_book"),
        ({"offers": [_level("NaN", "3")]}, "unparseable_book"),
        ({"bids": ["0.41"]}, "unparseable_book"),
        ({"bids": [_level("0.4400", "1")]}, "crossed_book"),
        ({"bids": [_level("0.4300", "1")]}, "crossed_book"),
        ({"transactTime": None}, "missing_transact_time"),
        ({"transactTime": "yesterday"}, "unparseable_transact_time"),
        ({"transactTime": "2026-12-02T21:57:06"}, "unparseable_transact_time"),
    ],
)
def test_bad_first_book_is_omitted_and_a_later_one_does_not_replace_it(overrides, reason):
    socket = FakeSocket(_message(_book("a", **overrides)), _message(_book("a")), _message(_book("b")))
    result = _fetch(["a", "b"], Connector(socket))
    assert result.omitted == {"a": reason}
    assert list(result.books) == ["b"]
    assert result.failure is None


def test_subscribes_in_chunks_of_100_without_duplicates():
    slugs = [f"m{n}" for n in range(250)]
    socket = FakeSocket(*(_message(_book(slug)) for slug in slugs))
    result = _fetch([*slugs, "m0", ""], Connector(socket))
    assert [len(sent["marketSlugs"]) for sent in socket.sent] == [100, 100, 50]
    assert [slug for sent in socket.sent for slug in sent["marketSlugs"]] == slugs
    assert {sent["subscriptionType"] for sent in socket.sent} == {"SUBSCRIPTION_TYPE_MARKET_DATA"}
    assert len({sent["requestId"] for sent in socket.sent}) == 3
    assert len(result.books) == 250


def test_one_reconnect_resubscribes_only_unheard_slugs_with_fresh_headers():
    first = FakeSocket(
        _message(_book("a")), _message(_book("bad", bids=[], offers=[])), ConnectionError("gone")
    )
    second = FakeSocket(_message(_book("c")))
    connector = Connector(first, second)
    result = _fetch(["a", "bad", "c"], connector)
    assert second.sent[0]["marketSlugs"] == ["c"]
    assert sorted(result.books) == ["a", "c"] and result.omitted == {"bad": "empty_book"}
    assert result.failure is None and result.connections == 2
    assert result.connection_errors == ("connection_lost:ConnectionError",)
    assert connector.headers[0] != connector.headers[1]
    assert first.closed and second.closed


def test_silence_after_a_good_reconnect_is_a_deadline_not_a_connection_failure():
    connector = Connector(FakeSocket(ConnectionError()), FakeSocket())
    result = _fetch(["closed-market"], connector, deadline_seconds=0.3)
    assert result.failure is None
    assert result.omitted == {"closed-market": "no_snapshot_before_deadline"}
    assert result.connection_errors == ("connection_lost:ConnectionError",)


def test_never_reconnects_twice():
    connector = Connector(
        FakeSocket(ConnectionError()), FakeSocket(_message(_book("a")), ConnectionError()), FakeSocket()
    )
    result = _fetch(["a", "b"], connector)
    assert len(connector.headers) == 2 and len(connector.outcomes) == 1
    assert result.failure == "connection_lost:ConnectionError"
    assert result.omitted == {"b": "no_snapshot_connection_failed"}
    assert list(result.books) == ["a"]


class HandshakeRefused(Exception):
    def __init__(self, status: int) -> None:
        super().__init__("headers: SECRET-VALUE")
        self.response = types.SimpleNamespace(status_code=status)


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (HandshakeRefused(401), "auth_rejected:401"),
        (HandshakeRefused(403), "auth_rejected:403"),
        (HandshakeRefused(429), "rate_limited:429"),
        (HandshakeRefused(503), "handshake_rejected:503"),
        (OSError("SECRET-VALUE"), "connect_failed:OSError"),
        (ImportError("websockets"), "websockets_not_installed"),
    ],
)
def test_connect_failure_returns_a_reason_without_retry_or_error_text(error, reason):
    connector = Connector(error, FakeSocket())
    result = _fetch(["a"], connector)
    assert result.failure == reason
    assert result.books == {} and result.omitted == {"a": "no_snapshot_connection_failed"}
    assert result.connections == 0 and len(connector.headers) == 1
    assert "SECRET-VALUE" not in repr(result)


def test_missing_credentials_return_a_reason_and_never_connect():
    def no_credentials():
        raise KeyError("SECRET-VALUE")

    connector = Connector()
    result = _fetch(["a"], connector, auth_headers=no_credentials)
    assert result.failure == "credentials_unavailable:KeyError"
    assert connector.headers == [] and "SECRET-VALUE" not in repr(result)


def test_heartbeats_do_not_extend_the_deadline():
    class Chatty(FakeSocket):
        def recv(self, timeout: float | None = None) -> str:
            time.sleep(0.01)
            return json.dumps({"heartbeat": {}})

    socket = Chatty()
    result = _fetch(["a"], Connector(socket), deadline_seconds=0.3)
    assert 0.25 <= result.elapsed_seconds < 1.0
    assert result.omitted == {"a": "no_snapshot_before_deadline"} and result.failure is None
    assert result.ignored["heartbeat"] > 1


def test_deadline_holds_even_when_connect_never_returns():
    release = threading.Event()

    def hung(headers, open_timeout):
        release.wait(10)
        raise OSError

    try:
        result = _fetch(["a"], hung, deadline_seconds=0.2)
    finally:
        release.set()
    assert result.elapsed_seconds < 1.0
    assert result.failure == "deadline_exceeded_while_connecting"
    assert result.omitted == {"a": "no_snapshot_connection_failed"}


def test_nothing_requested_opens_nothing_and_a_bad_deadline_is_rejected():
    connector = Connector()
    assert _fetch([], connector).books == {} and connector.headers == []
    for bad in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="deadline_seconds"):
            _fetch(["a"], connector, deadline_seconds=bad)


def test_default_headers_sign_the_socket_path(monkeypatch):
    key = ed25519.Ed25519PrivateKey.generate()
    raw = key.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
    )
    monkeypatch.setenv("POLYMARKET_KEY_ID", "test-key-id")
    monkeypatch.setenv("POLYMARKET_SECRET_KEY", base64.b64encode(raw).decode())
    headers = ws.default_auth_headers()
    assert headers["X-PM-Access-Key"] == "test-key-id"
    signed = f"{headers['X-PM-Timestamp']}GET/v1/ws/markets".encode()
    key.public_key().verify(base64.b64decode(headers["X-PM-Signature"]), signed)


def test_socket_is_opened_bounded_and_without_header_debug_logging(monkeypatch):
    seen: dict = {}

    class Connection:
        def __enter__(self):
            return "entered"

    def connect(url, **kwargs):
        seen.update(kwargs, url=url)
        return Connection()

    client = types.ModuleType("websockets.sync.client")
    client.connect = connect  # type: ignore[attr-defined]
    for name in ("websockets", "websockets.sync"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "websockets.sync.client", client)

    assert ws.open_markets_socket({"h": "v"}, 4.0) == "entered"
    assert seen["url"] == "wss://api.polymarket.us/v1/ws/markets"
    assert seen["additional_headers"] == {"h": "v"} and seen["open_timeout"] == 4.0
    assert seen["close_timeout"] == 1.0 and seen["max_size"] == ws.MAX_MESSAGE_BYTES
    assert not seen["logger"].isEnabledFor(logging.DEBUG)


def test_imports_and_fails_closed_without_the_websockets_package(monkeypatch):
    for name in [n for n in sys.modules if n == "websockets" or n.startswith("websockets.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "websockets", None)  # any import of it now raises ImportError
    monkeypatch.setattr(data_sources, "polymarket_us_ws", ws)  # restores the attribute afterwards
    monkeypatch.delitem(sys.modules, MODULE)
    fresh = importlib.import_module(MODULE)
    result = fresh.fetch_ws_books(["a"], deadline_seconds=2.0, auth_headers=dict)
    assert result.failure == "websockets_not_installed"


def test_only_the_daily_run_captures_wire_the_module_in():
    # The auto-buyer, pre-tip workers and dashboard stay on REST: wiring one of them is a separate decision.
    commands = "src/model_prediction/cli/commands.py"
    capture = "src/model_prediction/data_sources/polymarket_us.py"
    texts = {
        path.relative_to(REPO).as_posix(): path.read_text(encoding="utf-8", errors="ignore")
        for root in ("src", "scripts")
        for path in (REPO / root).rglob("*.py")
    }
    assert {name for name, text in texts.items() if "polymarket_us_ws" in text} <= {
        "src/model_prediction/data_sources/polymarket_us_ws.py",
        "scripts/polymarket_ws_compare.py",
        commands,
        capture,  # names it in comments and is handed the fetcher; never imports it
    }
    assert not re.search(r"(from|import)\s+\S*polymarket_us_ws", texts[capture])
    assert {name for name, text in texts.items() if "ws_book_fetcher" in text} == {commands, capture}
    assert texts[commands].count("ws_book_fetcher=") == 2  # the slate and NFL week-ahead, not NCAAF day-ahead
