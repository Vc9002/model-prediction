"""Transport of the authenticated Polymarket US client: signed GETs share one pooled connection and
honour ``Retry-After`` on a 429; nothing that is not a GET changes.

No test here can reach the exchange: the only sockets opened go to a server on 127.0.0.1, and the
real HTTP transport refuses every other host.
"""

from __future__ import annotations

import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from test_live_order_safety import (  # the shared fake exchange and order builders
    CREDS,
    SLUG,
    FakeExchange,
    _executor,
    _pick_row,
    _snapshot,
    _start,
    _ticket,
)

from model_prediction import auto_buyer_cancel_worker as cancel_worker
from model_prediction.audit import AuditLog
from model_prediction.data_sources import polymarket_execute as pe

BALANCES = "/v1/account/balances"


@pytest.fixture(autouse=True)
def _isolated_transport(monkeypatch):
    """A fresh pooled client per test, no proxy, and no real socket to anything but loopback."""
    real_handle = httpx.HTTPTransport.handle_request

    def loopback_only(self, request):
        assert request.url.host == "127.0.0.1", f"tests must never reach the network: {request.url.host}"
        return real_handle(self, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", loopback_only)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setattr(pe, "_get_client", None)
    yield
    if pe._get_client is not None:
        pe._get_client[1].close()


def _client(tmp_path: Path) -> pe.PolymarketExecutor:
    return pe.PolymarketExecutor(AuditLog(tmp_path / "audit.jsonl"), environ=dict(CREDS))


def _pool(monkeypatch, handler) -> None:
    """Make the pooled GET client a mock one."""
    monkeypatch.setattr(pe, "_new_get_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))


# ------------------------------------------------------------------ a real pool against a loopback server


class _Loopback(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.seen: list[tuple[int, dict[str, str]]] = []  # (connection id, request headers)
        # Not the client port: Windows can hand a just-closed port straight to the next dial.
        self.ids = itertools.count(1)
        self.answered: set[int] = set()
        # True: a connection that already answered once reads its next request and hangs up unanswered,
        # which is what a keep-alive socket the far end gave up on looks like.
        self.drop_reused = False
        self.warmup: threading.Barrier | None = None


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Loopback

    def setup(self) -> None:
        super().setup()
        self.connection_id = next(self.server.ids)

    def do_GET(self) -> None:
        connection = self.connection_id
        self.server.seen.append((connection, dict(self.headers)))
        if self.server.drop_reused and connection in self.server.answered:
            self.close_connection = True
            return
        if self.server.warmup is not None:
            self.server.warmup.wait(timeout=10)
        body = b'{"balances": []}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Set-Cookie", "__cf_bm=edge; Path=/")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.server.answered.add(connection)

    def log_message(self, *_a: Any) -> None:
        pass


@pytest.fixture
def server(monkeypatch):
    instance = _Loopback()
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(pe, "API_HOST", f"http://127.0.0.1:{instance.server_address[1]}")
    yield instance
    instance.shutdown()
    instance.server_close()


def test_gets_reuse_one_connection_across_executors_and_never_return_cookies(tmp_path, server):
    # Executors are built per call all over the code base, so the pool must not belong to one of them.
    for _ in range(3):
        assert _client(tmp_path)._request("GET", BALANCES) == {"balances": []}
    assert len(server.seen) == 3
    assert len({port for port, _headers in server.seen}) == 1
    # The server set a cookie on every answer; signed reads must go out as they did without a pool.
    assert not [headers for _port, headers in server.seen if "Cookie" in headers]


def test_a_dead_keep_alive_connection_is_retried_on_a_new_one_with_a_fresh_signature(
    tmp_path, server, monkeypatch
):
    # pe.time is the global module, so the server thread draws from this clock too: it must not run out.
    clock = itertools.count(1_800_000_000)
    monkeypatch.setattr(pe.time, "time", lambda: float(next(clock)))
    monkeypatch.setattr(pe.time, "sleep", lambda *_a: None)
    client = _client(tmp_path)
    client._request("GET", BALANCES)
    server.drop_reused = True

    assert client._request("GET", BALANCES) == {"balances": []}

    (first, _), (dead, dead_headers), (fresh, fresh_headers) = server.seen
    assert dead == first and fresh != first
    assert dead_headers["X-PM-Timestamp"] != fresh_headers["X-PM-Timestamp"]
    assert dead_headers["X-PM-Signature"] != fresh_headers["X-PM-Signature"]


def test_every_pooled_connection_dead_still_leaves_an_attempt_for_a_new_one(tmp_path, server, monkeypatch):
    monkeypatch.setattr(pe.time, "sleep", lambda *_a: None)
    client = _client(tmp_path)
    # Three reads in flight at once open three connections; the pool may keep fewer idle than a GET retries.
    server.warmup = threading.Barrier(3)
    with ThreadPoolExecutor(max_workers=3) as threads:
        list(threads.map(lambda _i: client._request("GET", BALANCES), range(3)))
    assert len({connection for connection, _headers in server.seen}) == 3
    server.warmup = None
    server.drop_reused = True

    assert client._request("GET", BALANCES) == {"balances": []}


# ------------------------------------------------------------------ what may use the pool


def test_only_gets_use_the_pool_and_every_post_keeps_its_one_off_request(tmp_path, monkeypatch):
    """A full buy (IOC, GTD fallback, read-back), a cancel with its slug lookup and a preview."""
    exchange = FakeExchange()
    pooled: list[str] = []
    direct: list[tuple[str, str, set[str], Any]] = []

    def one_off(method, url, **kwargs):
        direct.append((method, url, set(kwargs), kwargs.get("timeout")))
        return exchange(method, url, **kwargs)

    def pool(request: httpx.Request) -> httpx.Response:
        pooled.append(request.method)
        assert set(request.extensions["timeout"].values()) == {15}
        return exchange(request.method, str(request.url), headers=request.headers)

    # Faked, yet declared the genuine function: the transport then routes exactly as it does live.
    monkeypatch.setattr(pe.httpx, "request", one_off)
    monkeypatch.setattr(pe, "_HTTPX_REQUEST", one_off)
    monkeypatch.setattr(pe.time, "sleep", lambda *_a: None)
    _pool(monkeypatch, pool)

    start = _start()
    executor = _executor(tmp_path, _snapshot(start))
    result = executor.execute(
        _ticket(start, size_shares=10.0), _pick_row(start), execute_flag=True, user_command=True
    )
    fallback = result["order_ids"][-1]
    executor.cancel(fallback, user_command=True)
    executor.preview_order({"marketSlug": SLUG}, user_command=True)

    assert pooled and set(pooled) == {"GET"}
    assert [method for method, *_rest in direct] == ["POST"] * 4  # IOC, GTD, cancel, preview
    for _method, _url, kwargs, timeout in direct:
        assert kwargs == {"headers", "json", "timeout"} and timeout == 15


def test_faking_only_httpx_request_never_lets_a_get_reach_the_pooled_client(tmp_path, monkeypatch):
    """Other test files fake the exchange at ``httpx.request`` alone. A GET that slipped past that fake
    would be a real signed call, so neither a new pooled client nor one built earlier may be used."""

    def forbidden(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("a GET bypassed the faked httpx.request")

    monkeypatch.setattr(pe, "_new_get_client", forbidden)
    monkeypatch.setattr(
        pe, "_get_client", (pe.os.getpid(), httpx.Client(transport=httpx.MockTransport(forbidden)))
    )
    served: list[str] = []

    def fake(method, url, **_kwargs):
        served.append(method)
        return httpx.Response(200, json={"balances": []}, request=httpx.Request(method, url))

    monkeypatch.setattr(pe.httpx, "request", fake)

    assert _client(tmp_path)._request("GET", BALANCES) == {"balances": []}
    assert served == ["GET"]


def test_the_pooled_client_is_built_once_under_concurrency_and_again_in_another_process(monkeypatch):
    built: list[httpx.Client] = []

    def slow_build() -> httpx.Client:
        time.sleep(0.05)
        built.append(httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200))))
        return built[-1]

    monkeypatch.setattr(pe, "_new_get_client", slow_build)
    with ThreadPoolExecutor(max_workers=8) as threads:
        got = list(threads.map(lambda _i: pe._shared_get_client(), range(8)))
    assert len(built) == 1 and all(client is built[0] for client in got)

    parent = pe.os.getpid()
    monkeypatch.setattr(pe.os, "getpid", lambda: parent + 1)
    assert pe._shared_get_client() is not built[0]
    assert len(built) == 2
    built[0].close()


# ------------------------------------------------------------------ 429 and Retry-After


class _Throttled:
    """``httpx.request`` on a fake clock: each step is ``(seconds taken, outcome)``, where the outcome is
    a ``Retry-After`` value (None sends no header) for a 429, "ok", or "timeout"."""

    def __init__(self, monkeypatch, steps: list[tuple[float, str | None]]) -> None:
        self.steps = list(steps)
        self.now = 0.0
        self.waits: list[float] = []
        monkeypatch.setattr(pe.httpx, "request", self)
        monkeypatch.setattr(pe, "_monotonic", lambda: self.now)
        monkeypatch.setattr(pe.time, "sleep", self.sleep)

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds

    def __call__(self, method, url, **_kwargs):
        took, outcome = self.steps.pop(0)
        self.now += took
        request = httpx.Request(method, url)
        if outcome == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        if outcome == "ok":
            return httpx.Response(200, json={"balances": []}, request=request)
        headers = {} if outcome is None else {"Retry-After": outcome}
        return httpx.Response(429, headers=headers, text="slow down", request=request)


@pytest.mark.parametrize(
    ("header", "waits"),
    [
        ("5", [5.0, 5.0]),
        (" 5 ", [5.0, 5.0]),
        ("0.75", [0.75, 1.0]),
        ("0", [0.5, 1.0]),  # never three reads back to back
        ("60", [9.5, 1.0]),  # one wait takes the whole extra budget
        (None, [0.5, 1.0]),
        ("", [0.5, 1.0]),
        ("-3", [0.5, 1.0]),
        ("inf", [0.5, 1.0]),
        ("1e3", [0.5, 1.0]),
        ("Wed, 02 Dec 2026 10:00:00 GMT", [0.5, 1.0]),
    ],
)
def test_a_throttled_get_waits_the_plain_number_retry_after_capped(tmp_path, monkeypatch, header, waits):
    fake = _Throttled(monkeypatch, [(0.2, header), (0.2, header), (0.2, "ok")])
    assert _client(tmp_path)._request("GET", BALANCES) == {"balances": []}
    assert fake.waits == waits


def test_a_get_throttled_on_every_attempt_is_refused_with_its_status(tmp_path, monkeypatch):
    fake = _Throttled(monkeypatch, [(0.2, "5")] * 3)
    with pytest.raises(pe.ExecutionGateError) as refused:
        _client(tmp_path)._request("GET", BALANCES)
    assert refused.value.status_code == 429
    assert fake.waits == [5.0, 5.0]


def test_the_extra_waiting_is_capped_across_all_of_one_executors_reads(tmp_path, monkeypatch):
    fake = _Throttled(monkeypatch, [(0.2, "5"), (0.2, "5"), (0.2, "ok"), (0.2, "5"), (0.2, "ok")])
    client = _client(tmp_path)
    client._request("GET", BALANCES)
    client._request("GET", BALANCES)
    assert fake.waits == [5.0, 5.0, 1.0]  # 8.5 s of the 9 s extra, then 0.5 s on top of the backoff


@pytest.mark.parametrize("path", ["/v1/order/abc", "/v1/orders/open?slugs=a"])
def test_a_throttled_order_read_keeps_the_short_waits(tmp_path, monkeypatch, path):
    fake = _Throttled(monkeypatch, [(0.2, "5"), (0.2, "5"), (0.2, "ok")])
    _client(tmp_path)._request("GET", path)
    assert fake.waits == [0.5, 1.0]


def test_a_throttled_cancel_post_keeps_the_old_waits(tmp_path, monkeypatch):
    fake = _Throttled(monkeypatch, [(0.2, "5"), (0.2, "5"), (0.2, "ok")])
    _client(tmp_path)._request("POST", "/v1/order/abc/cancel", {})
    assert fake.waits == [0.5, 1.0]


@pytest.mark.parametrize(
    "steps",
    [
        [(15.0, "10"), (15.0, "10"), (15.0, "10")],
        [(15.0, "10"), (15.0, "10"), (15.0, "timeout")],
        [(0.0, "10"), (15.0, "timeout"), (15.0, "timeout")],
        [(0.0, "10"), (0.0, "10"), (15.0, "timeout")],
        [(10.0, "10"), (15.0, "10"), (15.0, "timeout")],
        [(14.9, "10"), (0.0, "10"), (15.0, "timeout")],
        [(15.0, "timeout"), (0.0, "10"), (15.0, "timeout")],
    ],
)
def test_retry_after_never_lengthens_the_worst_case_the_cancel_worker_budgets_on(
    tmp_path, monkeypatch, steps
):
    fake = _Throttled(monkeypatch, steps)
    with pytest.raises(pe.ExecutionGateError):
        _client(tmp_path)._request("GET", BALANCES)
    assert not fake.steps
    assert fake.now <= 3 * 15 + 0.5 + 1.0 + 1e-9
    assert fake.now <= cancel_worker.MAX_EXCHANGE_CALL_SECONDS
