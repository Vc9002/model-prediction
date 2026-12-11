"""Polymarket US markets WebSocket: a bounded, one-shot full-book quote source.

This module writes nothing (no snapshot store, no ledger). The daily run's slate
and NFL week-ahead captures pass ``fetch_ws_books`` to
``polymarket_us.capture_slate_snapshots``, which builds and stores the rows and
keeps REST ``/book`` as the fallback; every other capture caller is REST only.

``RESPONSE_SOURCE`` has its own entry in
``polymarket_us._RECONSTRUCTION_SOURCE_BY_RESPONSE``: the builder labels any
source it does not know as a REST ``/book`` response, which
``research_quote_contracts`` accepts as verified depth.

``websockets`` is imported only when a socket is opened, so importing this module
never fails on a host without the package.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from ..domain import parse_utc, utc_now
from .polymarket_us import _amount, _best_level

WS_PATH = "/v1/ws/markets"
WS_URL = f"wss://api.polymarket.us{WS_PATH}"
SUBSCRIPTION_MARKET_DATA = "SUBSCRIPTION_TYPE_MARKET_DATA"
RESPONSE_SOURCE = "ws_market_data"  # the ``_response_source`` mark on every returned book
CHUNK_SIZE = 100  # markets per subscribe message
MAX_CONNECTIONS = 2  # the first connection plus at most one reconnect after a mid-stream drop
MAX_MESSAGE_BYTES = 4 * 1024 * 1024  # full books observed 2026-12-02 are a few KB each
CLOSE_TIMEOUT_SECONDS = 1.0  # the library default of 10s would dwarf a short capture deadline

# websockets logs every handshake header at DEBUG, including the access key and
# signature, so its logger is pinned above DEBUG whatever the root logger says.
_PROTOCOL_LOGGER = logging.getLogger(f"{__name__}.protocol")
_logger = logging.getLogger(__name__)
_PROTOCOL_LOGGER.setLevel(logging.INFO)


class MarketsSocket(Protocol):
    def send(self, message: str) -> None: ...

    def recv(self, timeout: float | None = None) -> str | bytes: ...

    def close(self) -> None: ...


# (auth headers, open timeout in seconds) -> a connected socket
ConnectFn = Callable[[dict[str, str], float], MarketsSocket]


@dataclass(frozen=True)
class WsBook:
    """One market's first full book and the moment its message reached this process."""

    book: dict[str, Any]  # REST ``/v1/markets/{slug}/book`` marketData shape plus ``_response_source``
    observed_at_utc: datetime


@dataclass(frozen=True)
class WsBookResult:
    books: dict[str, WsBook]
    omitted: dict[str, str]  # every requested slug without a book -> reason code
    failure: str | None  # why the connection left slugs unheard; None if the socket did not fail
    connection_errors: tuple[str, ...]  # includes a drop the reconnect recovered from
    connections: int
    elapsed_seconds: float
    ignored: dict[str, int]  # messages that resolved nothing, by kind


def default_auth_headers() -> dict[str, str]:
    """Freshly signed handshake headers (the signature is timestamped: call once per connection)."""
    from .polymarket_execute import KEY_ID_ENV, PolymarketExecutor

    executor = PolymarketExecutor(audit=None)  # type: ignore[arg-type]
    # A blank key id would still sign and connect; a missing or blank secret already raises.
    if not executor.environ.get(KEY_ID_ENV):
        raise ValueError(f"{KEY_ID_ENV} is not set")
    return executor._auth_headers("GET", WS_PATH)


def open_markets_socket(headers: dict[str, str], open_timeout: float) -> Any:
    from websockets.sync.client import connect

    # __enter__ returns the connection itself; calling it keeps websockets >= 17.1
    # from warning about a connect() used outside a ``with`` block.
    return connect(
        WS_URL,
        additional_headers=headers,
        open_timeout=open_timeout,
        close_timeout=CLOSE_TIMEOUT_SECONDS,
        max_size=MAX_MESSAGE_BYTES,
        logger=_PROTOCOL_LOGGER,
    ).__enter__()


def subscribe_messages(
    slugs: list[str], request_prefix: str, subscription_type: str = SUBSCRIPTION_MARKET_DATA
) -> list[str]:
    return [
        json.dumps(
            {
                "subscribe": {
                    "requestId": f"{request_prefix}-{start // CHUNK_SIZE}",
                    "subscriptionType": subscription_type,
                    "marketSlugs": slugs[start : start + CHUNK_SIZE],
                }
            }
        )
        for start in range(0, len(slugs), CHUNK_SIZE)
    ]


def decode_message(raw: str | bytes) -> dict[str, Any] | None:
    try:
        message = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        return None
    return message if isinstance(message, dict) else None


def _valid_level(level: Any) -> bool:
    if not isinstance(level, dict):
        return False
    price = _amount(level.get("px"))
    try:
        size = float(level.get("qty"))
    except (TypeError, ValueError):
        return False
    return price is not None and 0 < price < 1 and math.isfinite(size) and size > 0


def book_rejection(book: dict[str, Any]) -> str | None:
    """Reason this full book must be omitted, or None when it is an open, two-sided, uncrossed book."""
    if book.get("state") != "MARKET_STATE_OPEN":
        return "market_not_open"
    sides = [book.get("bids"), book.get("offers")]
    if any(side is not None and not isinstance(side, list) for side in sides):
        return "unparseable_book"
    if not any(sides):
        return "empty_book"
    if not all(sides):
        return "one_sided_book"
    # Every level, not just the best: _best_level silently skips a price it cannot
    # read, which could promote a worse level to top of book.
    if not all(_valid_level(level) for side in sides for level in side):
        return "unparseable_book"
    transact_time = book.get("transactTime")
    if not isinstance(transact_time, str):
        return "missing_transact_time"
    try:
        parse_utc(transact_time)
    except ValueError:
        return "unparseable_transact_time"
    best_bid, _ = _best_level(book, "bids", best=max)
    best_ask, _ = _best_level(book, "offers", best=min)
    if best_bid >= best_ask:
        return "crossed_book"
    return None


def _connect_failure(exc: BaseException) -> str:
    """Reason code from the exception class and HTTP status only; never its text or any header."""
    if isinstance(exc, ImportError):
        return "websockets_not_installed"
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return f"auth_rejected:{status}"
    if status == 429:
        return "rate_limited:429"
    if status is not None:
        return f"handshake_rejected:{status}"
    return f"connect_failed:{type(exc).__name__}"


def _close_quietly(socket: MarketsSocket) -> None:
    try:
        socket.close()
    except Exception:  # noqa: BLE001 - a failing close must not discard books already received
        _PROTOCOL_LOGGER.info("markets socket close failed", exc_info=False)


class _Session:
    """State shared between the socket thread and the caller that enforces the deadline."""

    def __init__(
        self,
        slugs: list[str],
        deadline: float,
        connect: ConnectFn,
        auth_headers: Callable[[], dict[str, str]],
        clock: Callable[[], datetime],
    ) -> None:
        self.slugs = slugs
        self.wanted = frozenset(slugs)
        self.deadline = deadline  # time.monotonic() value
        self.connect = connect
        self.auth_headers = auth_headers
        self.clock = clock
        self.lock = threading.Lock()
        self.expired = False
        self.books: dict[str, WsBook] = {}
        self.rejected: dict[str, str] = {}
        self.ignored: Counter[str] = Counter()
        self.errors: list[str] = []
        self.broken: str | None = None  # the error still in force; a good reconnect clears it
        self.connections = 0
        self.connecting = False

    def _unanswered(self) -> list[str]:
        """Requested slugs with neither a book nor a rejection yet. The caller holds ``self.lock``."""
        return [slug for slug in self.slugs if slug not in self.books and slug not in self.rejected]

    def pending(self) -> list[str]:
        with self.lock:
            return self._unanswered()

    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    def run(self) -> None:
        try:
            self._run()
        except Exception as exc:  # noqa: BLE001 - the caller needs a reason, not a silent dead thread
            self._error(f"internal_error:{type(exc).__name__}")

    def _error(self, reason: str) -> None:
        with self.lock:
            if not self.expired:
                self.errors.append(reason)
                self.broken = reason

    def _run(self) -> None:
        for attempt in range(MAX_CONNECTIONS):
            pending = self.pending()
            if not pending or self.remaining() <= 0:
                return
            try:
                headers = self.auth_headers()
            except Exception as exc:  # noqa: BLE001
                self._error(f"credentials_unavailable:{type(exc).__name__}")
                return
            open_timeout = self.remaining()
            if open_timeout <= 0:
                return
            self.connecting = True
            try:
                socket = self.connect(headers, open_timeout)
            except Exception as exc:  # noqa: BLE001
                # A refused or failed handshake is not retried: auth and rate-limit
                # refusals would only repeat, on a limit the live jobs share.
                self._error(_connect_failure(exc))
                return
            finally:
                self.connecting = False
            try:
                with self.lock:
                    self.connections += 1
                for message in subscribe_messages(pending, f"ws-books-{attempt}"):
                    socket.send(message)
                with self.lock:
                    self.broken = None
                self._receive(socket)
                return
            except Exception as exc:  # noqa: BLE001 - mid-stream drop: reconnect once for what is missing
                self._error(f"connection_lost:{type(exc).__name__}")
            finally:
                _close_quietly(socket)

    def _receive(self, socket: MarketsSocket) -> None:
        while self.pending():
            timeout = self.remaining()
            if timeout <= 0:
                return
            try:
                raw = socket.recv(timeout=timeout)
            except TimeoutError:
                return
            # Stamped on arrival and before any parsing: observed_at_utc is the
            # point-in-time claim every later reader of this quote relies on.
            self._accept(raw, self.clock())

    def _accept(self, raw: str | bytes, observed_at: datetime) -> None:
        message = decode_message(raw)
        body = message.get("marketData") if message else None
        slug = body.get("marketSlug") if isinstance(body, dict) else None
        with self.lock:
            if self.expired or time.monotonic() > self.deadline:
                return
            if message is None:
                self.ignored["unparseable_message"] += 1
            elif not isinstance(body, dict):
                self.ignored["heartbeat" if "heartbeat" in message else "other_message"] += 1
            elif not isinstance(slug, str) or slug not in self.wanted:
                self.ignored["unrequested_market"] += 1
            elif slug in self.books or slug in self.rejected:
                self.ignored["later_update"] += 1
            else:
                # The first message decides the slug, either way.
                try:
                    reason = book_rejection(body)
                except Exception:  # noqa: BLE001 - one malformed book must not read as a lost connection
                    reason = "unparseable_book"
                if reason is None:
                    self.books[slug] = WsBook({**body, "_response_source": RESPONSE_SOURCE}, observed_at)
                else:
                    self.rejected[slug] = reason

    def result(self, started: float) -> WsBookResult:
        with self.lock:
            self.expired = True
            errors = list(self.errors)
            broken = self.broken
            if broken is None and self.connecting:
                broken = "deadline_exceeded_while_connecting"
                errors.append(broken)
            unheard = self._unanswered()
            failure = broken if unheard else None
            missing = "no_snapshot_connection_failed" if failure else "no_snapshot_before_deadline"
            return WsBookResult(
                books=dict(self.books),
                omitted={**self.rejected, **dict.fromkeys(unheard, missing)},
                failure=failure,
                connection_errors=tuple(errors),
                connections=self.connections,
                elapsed_seconds=time.monotonic() - started,
                ignored=dict(self.ignored),
            )


def fetch_ws_books(
    slugs: Iterable[str],
    *,
    deadline_seconds: float = 10.0,
    connect: ConnectFn = open_markets_socket,
    auth_headers: Callable[[], dict[str, str]] = default_auth_headers,
    clock: Callable[[], datetime] = utc_now,
) -> WsBookResult:
    """The first full-book snapshot for each slug, within one overall deadline.

    Returns as soon as every slug has answered. The server sends nothing at all
    for a closed or unknown slug (observed 2026-12-02), so a request containing
    one runs to the deadline. Connection and credential problems come back in
    ``failure``; they do not raise.
    """
    if not (math.isfinite(deadline_seconds) and deadline_seconds > 0):
        raise ValueError("deadline_seconds must be positive and finite")
    started = time.monotonic()
    session = _Session(
        list(dict.fromkeys(slug for slug in slugs if slug)),
        started + deadline_seconds,
        connect,
        auth_headers,
        clock,
    )
    if session.slugs:
        # A daemon thread makes the deadline hard: DNS resolution, a blocked send
        # and the closing handshake are not all covered by socket timeouts.
        worker = threading.Thread(target=session.run, name="polymarket-us-ws", daemon=True)
        worker.start()
        worker.join(deadline_seconds)
    result = session.result(started)
    if session.slugs and not result.books and result.failure is None:
        # A healthy socket that answers nothing looks like success to every caller.
        _logger.warning(
            "markets socket returned no book for any of %d slug(s) and reported no failure",
            len(session.slugs),
        )
    return result
