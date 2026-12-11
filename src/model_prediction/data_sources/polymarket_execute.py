"""Polymarket US order execution — HARD GATE. Real money.

An order NEVER fires unless ALL of these hold, checked in code, not by
convention:

1. The user explicitly issued an execute command (the CLI's ``execute``
   subcommand is the only caller; an AI prediction or summary is never
   sufficient, and AI assistants must never suggest or propose execution).
2. The ``--execute`` flag was passed (``execute_flag=True`` here). Without it
   everything is a dry-run preview.
3. Polymarket US retail API credentials are present in the environment.
4. An interactive Y/N confirmation shows the exact order (market, side, size,
   price, estimated cost) and receives "Y".
5. Unit-engine caps were already applied to the pick being executed.
6. The pick is qualified, or the caller supplies an explicit manual-research
   authorization already checked against active-model, edge, ban, and unit caps.
7. Every submitted order is written to the append-only audit chain.

Orders use the exact user-confirmed outcome price. The Polymarket US API's
``price.value`` is always expressed in the long/YES coordinate, so a confirmed
short/NO price of X is submitted as 1-X without changing the user's economic
limit. Resting GTC limits are post-only; marketable IOC limits may take
liquidity up to that price and cancel any unfilled remainder. An IOC remainder
fallback rests only as a post-only GOOD_TILL_DATE order that expires before the
event starts. The midpoint is never silently substituted.

Every ``POST /v1/orders`` carries an ``Idempotency-Key`` (one per order leg),
the intent is audited before the POST, and an ambiguous outcome (sent, but no
usable answer) raises ``OrderSubmitUnknownError`` instead of being resent.

Submission uses the authenticated Polymarket US retail REST API. It does not
use the international Polymarket CLOB or a wallet private key.
"""

from __future__ import annotations

import base64
import logging
import math
import os
import re
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from cryptography.hazmat.primitives.asymmetric import ed25519

from ..audit import AuditLog
from ..domain import iso_utc, parse_utc, utc_now
from ..polymarket_matching import lines_match as _lines_match
from ..polymarket_matching import match_spread_side
from ..polymarket_matching import participant_matches as _participant_matches
from ..polymarket_matching import team_matches as _team_name_matches  # noqa: F401 -- re-exported for tests
from ..runtime_paths import RuntimePaths, load_dotenv_into_environ
from .polymarket_us import ORDER_RATE_LIMIT_WAITS, note_rate_limit_wait

_paths = RuntimePaths.resolve()
load_dotenv_into_environ(_paths.repo_root / ".env")

logger = logging.getLogger(__name__)

_MARKET_SLUG_RE = re.compile(r"market_slug=([a-z0-9_\-]+)")
_MARKET_SLUG_LEGACY_RE = re.compile(r"\(([a-z0-9_\-]+)\)\.?\s*$")
# The NFL shadow writer and the learned-LR writer (cli/forecast.py, which also appends its NOTE text after the
# slug) put the contract mid-sentence as "ask 0.51 (slug); model edge ...". Only a token with a contract
# prefix counts (the prefixes cli/settle.py::_extract_market_slug accepts): a bare "(home)" or
# "(anchor-blended)" is not a contract and must not refuse a correct manual BUY.
_MARKET_SLUG_INLINE_RE = re.compile(r"\(((?:aec|asc|tsc|atc|mkt)-[a-z0-9_\-]+)\)")
_LIVE_QUOTE_MAXIMUM_AGE_SECONDS = 300

# Operator decision 2026-11-25 (quick-261125-hih B1): an ambiguous order POST (sent, then a read
# timeout, a 5xx, a 409/ABORTED, or a 2xx with no order id) is NOT resent. The Polymarket US docs
# prescribe a same-key retry, but no test order may prove the Idempotency-Key header is honoured
# (D-07) and the docs record that the older `idempotencyKey` spelling was silently ignored. Flip only
# on a recorded operator decision; the same-key retry path below is tested either way.
ORDER_POST_RETRY_AMBIGUOUS_WITH_SAME_KEY = False
_ORDER_POST_PATH = "/v1/orders"
# These fail before any byte of the request reaches the exchange, so a same-key resend is safe.
_CONNECT_PHASE_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_GOOD_TILL_DATE = "TIME_IN_FORCE_GOOD_TILL_DATE"
_IMMEDIATE_OR_CANCEL = "TIME_IN_FORCE_IMMEDIATE_OR_CANCEL"
# D-01: a fallback must outlive its own placement; an expiry this close is not worth resting.
_FALLBACK_MIN_LIFETIME_SECONDS = 60
# D-01: the exchange's own gameStartTime clamps the ticket's expiry to start minus this lead.
_FALLBACK_EXCHANGE_START_LEAD_SECONDS = 90
_GTD_READBACK_TOLERANCE_SECONDS = 2.0
# The first read, then retries after 0.5, 1 and 2 s (3.5 s of waiting) while a just-placed fallback
# still answers 404: the exchange showed it within that window on 2026-11-25.
_GTD_READBACK_RETRY_DELAYS = (0.0, 0.5, 1.0, 2.0)
# The POST takes the long enum. No read-back body with these fields has been recorded yet, so the
# short spelling is accepted too: both mean GTD, and anything else (GTC, missing) still cancels.
_GOOD_TILL_DATE_SPELLINGS = frozenset({_GOOD_TILL_DATE, "GOOD_TILL_DATE"})
# An adopted fallback must have been created at or after its intent, give or take clock skew.
_ADOPTION_CLOCK_SKEW_SECONDS = 5.0
# (lower bound, divisor to seconds), largest first: ns, then us, then ms; below 1e11 is already seconds.
_EPOCH_UNIT_BANDS = ((1e17, 1e9), (1e14, 1e6), (1e11, 1e3))
_AUDIT_ERRORS = (OSError, TimeoutError, ValueError, TypeError, RuntimeError)


def _is_order_not_found(error: BaseException) -> bool:
    return getattr(error, "status_code", None) == 404 or "Order not found" in str(error)


def _exchange_time(value: Any) -> datetime | None:
    """An exchange timestamp: RFC 3339 text (what the POST sends), or an epoch in seconds, milliseconds,
    microseconds or nanoseconds, which some order payloads echo instead. None when absent or unreadable.

    The unit is read from the magnitude (2026 is ~1.8e9 s, ~1.8e12 ms, ~1.8e15 us, ~1.8e18 ns). Anything
    unreadable is None, which makes the read-back a mismatch and cancels the fallback by id; an exception
    here escaped ``_submit`` after both POSTs had succeeded, before the ``order_executed`` audit."""
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        # A 309-digit int is no float; it goes down the text path below, which returns None for it.
        number = None
    if number is not None and math.isfinite(number):
        # fromtimestamp accepts a negative epoch on Linux, and a pre-1970 expiry is never real.
        if number <= 0:
            return None
        for lower_bound, divisor in _EPOCH_UNIT_BANDS:
            if number >= lower_bound:
                seconds = number / divisor
                break
        else:
            seconds = number
        try:
            return datetime.fromtimestamp(seconds, tz=UTC)
        except (OverflowError, OSError, ValueError):
            return None
    try:
        return parse_utc(str(value))
    except (TypeError, ValueError, OverflowError):
        return None


def _gtd_order_mismatch(order: dict[str, Any], good_till_time: str) -> str | None:
    """None when ``order`` (a read-back or an open-orders entry) rests GTD with the requested expiry.

    Field names follow the order POST (``tif``, ``goodTillTime``); ``timeInForce`` and
    ``expireTime`` are read as well because no read-back body has been recorded to confirm which
    names the exchange echoes, and a name we fail to read must cancel, never pass.
    """
    tif = str(order.get("tif") or order.get("timeInForce") or "")
    if tif not in _GOOD_TILL_DATE_SPELLINGS:
        return f"tif {tif or 'missing'}"
    raw_expiry = order.get("goodTillTime") or order.get("expireTime")
    reported = _exchange_time(raw_expiry)
    if reported is None:
        return f"goodTillTime {raw_expiry!r} missing or unreadable"
    drift = abs((reported - parse_utc(good_till_time)).total_seconds())
    if drift > _GTD_READBACK_TOLERANCE_SECONDS:
        return f"goodTillTime {raw_expiry} is {drift:.0f}s from {good_till_time}"
    return None


def _idempotency_key(intent_id: str, leg: str) -> str:
    """One key per placement intent and leg (``p`` primary, ``f`` fallback), under the 255-byte cap."""
    return f"mp-{intent_id}-{leg}"[:255]


def _format_good_till_time(value: datetime) -> str:
    """RFC 3339 UTC to the second, floored so the expiry never moves later than requested."""
    return value.astimezone(UTC).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _earliest_event_start(pick_row: dict[str, Any], live_snapshot: dict[str, Any] | None) -> datetime | None:
    """The earlier of the row's and the exchange's event start; None when neither parses."""
    starts: list[datetime] = []
    for raw in (pick_row.get("event_start_utc"), (live_snapshot or {}).get("event_start_utc")):
        with suppress(TypeError, ValueError, OverflowError):
            starts.append(parse_utc(str(raw or "")))
    return min(starts) if starts else None


def _exchange_event_start(live_snapshot: dict[str, Any] | None) -> datetime | None:
    """The live quote's own event start, None when it carries none; raises when it carries one we cannot read.

    ``gameStartTime`` is optional on the market endpoint (``PolymarketUSClient._build_snapshot`` copies it
    straight through), so an absent start keeps the row-only check rather than refusing every such quote.
    A start that is present but naive or unparseable is refused: guessing a timezone for it could place a
    buy after the game began."""
    raw = (live_snapshot or {}).get("event_start_utc")
    if raw is None or raw == "":
        return None
    try:
        return parse_utc(str(raw))
    except (ValueError, OverflowError) as error:
        raise ExecutionGateError(
            f"REFUSED: live quote has an unreadable event_start_utc ({raw!r}); nothing was sent."
        ) from error


def _describe_prior_buy(event: dict[str, Any]) -> str:
    """Name the audit event that blocks a second buy: an order, an unknown outcome, or a dangling intent."""
    payload = event.get("payload") or {}
    event_type = str(event.get("event_type") or "")
    if event_type == "order_executed":
        return f"order {payload.get('order_id')} at {payload.get('submitted_at_utc')}"
    intent_id = payload.get("intent_id") or "unrecorded"
    if event_type == "order_submit_unknown":
        return f"order_submit_unknown for intent {intent_id}; the order may exist, check the exchange"
    created = payload.get("created_at_utc") or event.get("occurred_at_utc") or "an unrecorded time"
    return f"order_intent {intent_id} created at {created} with no recorded outcome"


def _response_order_id(response: Any) -> str | None:
    if not isinstance(response, dict):
        return None
    nested = response.get("order")
    order_id = response.get("id") or (nested.get("id") if isinstance(nested, dict) else None)
    return str(order_id) if order_id else None


def _row_selected_team(pick_row: dict[str, str]) -> str | None:
    home_team = str(pick_row.get("home_team", ""))
    away_team = str(pick_row.get("away_team", ""))
    selection = str(pick_row.get("selection", "")).casefold()
    return home_team if selection == "home" else away_team if selection == "away" else None


def _row_line(pick_row: dict[str, str]) -> float:
    try:
        return float(pick_row.get("line") or "")
    except (TypeError, ValueError, OverflowError) as error:
        raise ExecutionGateError("REFUSED: pick row has no valid line to verify against.") from error


def _market_line_value(market_line: Any) -> float:
    """The live market line as a float, or a gate refusal: a line the quote carries but we cannot
    read (a 400-digit integer, text) must not surface as a raw OverflowError or ValueError."""
    try:
        return float(market_line)
    except (TypeError, ValueError, OverflowError) as error:
        raise ExecutionGateError(
            f"REFUSED: the live market line is not a readable number ({str(market_line)[:40]!r})."
        ) from error


def _resolve_moneyline_side(pick_row: dict[str, str], snapshot: dict[str, Any]) -> str:
    selected_team = _row_selected_team(pick_row)
    if not selected_team:
        raise ExecutionGateError(
            f"REFUSED: unrecognized selection {pick_row.get('selection')!r} for live side verification."
        )

    # Binary team-win markets (e.g. soccer "Will X win?" where long="Yes", short="No" and team=target_team)
    market_team = snapshot.get("team")
    long_desc = str((snapshot.get("long") or {}).get("description") or "").strip()
    short_desc = str((snapshot.get("short") or {}).get("description") or "").strip()
    if market_team and long_desc.casefold() == "yes" and short_desc.casefold() == "no":
        if _participant_matches(pick_row, selected_team, str(market_team)):
            return "long"
        raise ExecutionGateError(
            f"REFUSED: live market is a team-win contract for {market_team!r}, cannot match opposite pick {selected_team!r}."
        )

    matches_long = _participant_matches(pick_row, selected_team, long_desc)
    matches_short = _participant_matches(pick_row, selected_team, short_desc)
    if matches_long == matches_short:
        raise ExecutionGateError(
            "REFUSED: could not unambiguously resolve the picked team to a live market side."
        )
    return "long" if matches_long else "short"


def _resolve_spread_side(pick_row: dict[str, str], snapshot: dict[str, Any]) -> str:
    """A spread market's own ``line``/``team`` always describe the LONG
    side -- e.g. ``line=-1.5, team="Red Sox"`` means long="Red Sox -1.5" and
    short is always the exact negation, the opponent's own +1.5. Verified
    live 2026-08-03 against real captured Polymarket contracts: two
    alternate-line markets for the same event (a "-1.5" market and a "+1.5"
    market) each showed long.description == format(market.line) and
    short.description == format(-market.line).

    A row's own ``line`` is selection-relative (PickRequest.validate's own
    rule: "spread calls require a selection-relative line"), so the picked
    team's line only matches the market's long side when the picked team
    IS the market's own team; for the opponent, the row's line must equal
    the negation instead.
    """
    selected_team = _row_selected_team(pick_row)
    if not selected_team:
        raise ExecutionGateError(
            f"REFUSED: unrecognized selection {pick_row.get('selection')!r} for live side verification."
        )
    row_line = _row_line(pick_row)
    market_team = snapshot.get("team")
    market_line = snapshot.get("line")
    if market_team is None or market_line is None:
        raise ExecutionGateError("REFUSED: live spread market has no team/line to verify against.")
    # Shared with dashboard/backtests.py::_spread_side_for_row: the market team must be exactly one
    # of the row's two teams (the 2026-11-25 "UCA" wrong-side bug), then the line or its negation.
    # No event-title check here: the live snapshot carries no title, and the ticket names the slug.
    _market_line_value(market_line)  # an unreadable live line refuses here, not inside the matcher
    match = match_spread_side(pick_row, row_line, market_team, market_line)
    if match.market_team in ("both", "neither"):
        raise ExecutionGateError(
            f"REFUSED: live spread market team {market_team!r} matches "
            f"{match.market_team} of the row's teams "
            f"({pick_row.get('away_team')!r} @ {pick_row.get('home_team')!r}); cannot tell long from short."
        )
    if match.side is not None:
        return match.side
    raise ExecutionGateError(
        "REFUSED: could not unambiguously resolve the picked team/line to a live market side "
        f"(row selection={selected_team!r} line={row_line}, live team={market_team!r} line={market_line})."
    )


def _resolve_total_side(pick_row: dict[str, str], snapshot: dict[str, Any]) -> str:
    selection = str(pick_row.get("selection", "")).casefold().strip()
    if selection not in {"over", "under"}:
        raise ExecutionGateError(
            f"REFUSED: unrecognized selection {pick_row.get('selection')!r} for a total market."
        )
    row_line = _row_line(pick_row)
    market_line = snapshot.get("line")
    if market_line is None or not _lines_match(row_line, _market_line_value(market_line)):
        raise ExecutionGateError(
            f"REFUSED: pick row line {row_line} does not match the live market's total line ({market_line})."
        )
    return _resolve_exact_description_side(selection, snapshot)


def _resolve_btts_side(pick_row: dict[str, str], snapshot: dict[str, Any]) -> str:
    selection = str(pick_row.get("selection", "")).casefold().strip()
    if selection not in {"yes", "no"}:
        raise ExecutionGateError(
            f"REFUSED: unrecognized selection {pick_row.get('selection')!r} for a btts market."
        )
    return _resolve_exact_description_side(selection, snapshot)


def _resolve_nrfi_side(pick_row: dict[str, str], snapshot: dict[str, Any]) -> str:
    selection = str(pick_row.get("selection", "")).casefold().strip()
    expected_description = {"nrfi": "no", "yrfi": "yes"}.get(selection)
    if expected_description is None:
        raise ExecutionGateError(
            f"REFUSED: unrecognized selection {pick_row.get('selection')!r} for an NRFI/YRFI market."
        )
    return _resolve_exact_description_side(expected_description, snapshot)


def _resolve_exact_description_side(selection: str, snapshot: dict[str, Any]) -> str:
    long_desc = str(snapshot["long"]["description"]).casefold().strip()
    short_desc = str(snapshot["short"]["description"]).casefold().strip()
    matches_long = long_desc == selection
    matches_short = short_desc == selection
    if matches_long == matches_short:
        raise ExecutionGateError(
            f"REFUSED: could not unambiguously resolve {selection!r} to a live market side "
            f"(long={long_desc!r}, short={short_desc!r})."
        )
    return "long" if matches_long else "short"


KEY_ID_ENV = "POLYMARKET_KEY_ID"
SECRET_KEY_ENV = "POLYMARKET_SECRET_KEY"
API_HOST = "https://api.polymarket.us"


class ExecutionGateError(RuntimeError):
    """Raised whenever any gate condition fails. Nothing was submitted.

    ``status_code`` is the exchange's HTTP status when the refusal came from an HTTP response, so a
    caller can tell an auth or balance refusal from a gate check without parsing the message.
    """

    def __init__(self, message: str = "", *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class CancelDeferredError(ExecutionGateError):
    """A cancel was NOT sent because the caller's run deadline passed during its market-slug lookup.
    Nothing was submitted and the order is untouched; the caller retries on its next run."""


# Order states after which an order's fill no longer changes (same set as
# auto_buyer_ledger._TERMINAL_ORDER_STATES, which imports this module and so cannot be imported here).
_TERMINAL_ORDER_STATES = frozenset(
    {"ORDER_STATE_FILLED", "ORDER_STATE_CANCELED", "ORDER_STATE_EXPIRED", "ORDER_STATE_REJECTED"}
)


_GRPC_NOT_FOUND_BODY = re.compile(r'"code"\s*:\s*5\b')


def _is_exchange_order_missing(error: BaseException) -> bool:
    """Whether a refused order GET means the exchange has no such order: 404, or another 4xx that
    is not a rate limit and carries gRPC NOT_FOUND (code 5). Never a 429, a 5xx or a timeout.

    Deliberately a different name from ``_is_order_not_found``, which is the looser read-back retry
    test: a second module-level def of that name silently replaced the first for the whole module
    (ruff's F811 does not flag underscore-prefixed names), narrowing the GTD read-back retry.
    """
    status = getattr(error, "status_code", None)
    if not isinstance(status, int) or status == 429 or status >= 500:
        return False
    return status == 404 or bool(_GRPC_NOT_FOUND_BODY.search(str(error)))


def _ioc_fill_is_final(order: dict[str, Any], state: str) -> bool:
    """Whether an IOC's reported cumQuantity can no longer grow: a terminal state, or a partial fill
    that reports nothing left working (leavesQuantity 0). Anything else is still being processed."""
    if state in _TERMINAL_ORDER_STATES:
        return True
    if state != "ORDER_STATE_PARTIALLY_FILLED":
        return False
    try:
        return float(order.get("leavesQuantity")) == 0.0
    except (TypeError, ValueError, OverflowError):
        return False


def _reports_working_quantity(order: dict[str, Any]) -> bool:
    """True when the order explicitly reports quantity still working (leavesQuantity > 0).

    Absent or empty leavesQuantity, or one at or below zero, reports none. A value that does not
    parse as a number cannot show nothing is working, so it counts as working (fail closed).
    """
    raw = order.get("leavesQuantity")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return False
    try:
        leaves = float(raw)
    except (TypeError, ValueError, OverflowError):
        return True
    return not math.isfinite(leaves) or leaves > 0.0


# Our own refusal texts for missing or unusable credentials (raised before any request is signed).
_CREDENTIAL_REFUSAL_MARKERS = (" is not set", "is not a valid base64 Ed25519 secret key")
_BALANCE_REFUSAL = re.compile(r"insufficient|balance|buying.?power|funds", re.IGNORECASE)


def classify_gate_refusal(error: BaseException) -> str | None:
    """``"auth"`` for a 401/403 or missing/invalid credentials, ``"balance"`` for an exchange 4xx that
    names balance or funds, else None (a gate check, a market problem, a 5xx or a network error)."""
    if not isinstance(error, ExecutionGateError):
        return None
    status = error.status_code
    if status in (401, 403) or any(marker in str(error) for marker in _CREDENTIAL_REFUSAL_MARKERS):
        return "auth"
    if status is not None and 400 <= status < 500 and _BALANCE_REFUSAL.search(str(error)):
        return "balance"
    return None


class OrderSubmitUnknownError(RuntimeError):
    """An order POST was sent but its outcome is unknown: it may or may not exist on the exchange.

    Deliberately not an ExecutionGateError ("nothing was submitted"). Never resubmit under a new
    key; check the exchange (open orders, fills) for ``market_slug`` first.
    """

    def __init__(
        self,
        message: str,
        *,
        idempotency_key: str,
        market_slug: str,
        leg: str,
        detail: str = "",
        intent_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.idempotency_key = idempotency_key
        self.market_slug = market_slug
        self.leg = leg
        self.detail = detail or message
        self.intent_id = intent_id


@dataclass(frozen=True)
class OrderTicket:
    market_slug: str
    token_side: str  # "long" | "short"
    action: str  # "buy" | "sell"
    order_type: str  # "limit_gtc" | "limit_ioc"
    price: float  # exact user-confirmed limit, in probability units
    size_shares: float
    pick_id: str
    estimated_cost_usd: float
    maximum_cost_usd: float | None = None
    authorization_type: str = "qualified_model"
    ioc_fallback_resting: bool = False
    # D-01: the IOC remainder rests GOOD_TILL_DATE until this instant; None places no fallback.
    resting_expires_at_utc: str | None = None
    # B5: refuse when the live ask is more than this far from ``price`` (either way); None skips it.
    max_live_price_deviation: float | None = None
    # Nothing is sent this close to the start, judged right before the POST: the quote fetch and audit
    # waits come after the buyer's own check. 0 keeps the plain "not started yet" rule (manual orders).
    min_submit_lead_seconds: float = 0.0

    def describe(self) -> str:
        fallback = (
            " If the IOC only partially fills, the unfilled remainder is "
            "placed as a post-only GOOD_TILL_DATE order at this same price "
            f"(never a higher/chased price), expiring by {self.resting_expires_at_utc}."
            if self.ioc_fallback_resting and self.resting_expires_at_utc
            else ""
        )
        return (
            f"Order: {self.action.upper()} {self.size_shares:g} shares "
            f"[{self.token_side}] of {self.market_slug} @ ${self.price:.4f} "
            f"({self.order_type}). Estimated cost: ${self.estimated_cost_usd:.2f}. "
            f"Authorization: {self.authorization_type}. Pick: {self.pick_id}.{fallback}"
        )


def _extract_market_slug(rationale: str) -> str | None:
    """Recover the market slug a ledger row's rationale text was priced
    against — the same extraction pattern settlement already uses
    (cli.py::_settle_esports_pick) to tie a settlement back to its market.
    Used here to bind an execution ticket to the exact row it claims to
    come from, not just whatever market_slug the caller happened to pass."""
    match = _MARKET_SLUG_RE.search(rationale)
    if match is None:
        match = _MARKET_SLUG_LEGACY_RE.search(rationale)
    if match is None:
        match = _MARKET_SLUG_INLINE_RE.search(rationale)
    return match.group(1) if match else None


# The order timings' own clock, so a test can break it without touching the clocks the order path uses.
_timing_clock: Callable[[], float] = time.perf_counter


def _tick() -> float | None:
    try:
        return _timing_clock()
    except Exception:  # noqa: BLE001 -- diagnostics never reach the order path
        return None


class _OrderTimings:
    """Where one ``execute()`` call spent its time, for the live fill log. Diagnostics only: no method
    raises, and the order path never reads a value back."""

    def __init__(self) -> None:
        self.started = _tick()
        self.stage_ms: dict[str, float] = {}
        self.rate_limit_waits: list[dict[str, Any]] = []

    def add(self, stage: str, started: float | None) -> None:
        ended = _tick()
        if started is None or ended is None:
            return
        with suppress(Exception):
            self.stage_ms[stage] = round(self.stage_ms.get(stage, 0.0) + (ended - started) * 1000, 1)

    def report(self) -> dict[str, Any] | None:
        ended = _tick()
        try:
            waits = list(self.rate_limit_waits)
            total = None if self.started is None or ended is None else round((ended - self.started) * 1000, 1)
            return {
                "total_ms": total,
                "stage_ms": dict(self.stage_ms),
                "rate_limit_wait_count": len(waits),
                "rate_limit_wait_seconds": round(sum(wait["seconds"] for wait in waits), 3),
                "rate_limit_waits": waits,
            }
        except Exception:  # diagnostics never reach the order path
            logger.warning("order timing report failed", exc_info=True)
            return None


class PolymarketExecutor:
    """All gate checks live here so no caller can skip them piecemeal."""

    # The caller's live switch, asked again immediately before an IOC buy's resting fallback is placed.
    # None (manual, CLI and dashboard orders, which do not use the buyer's switch) asks nothing.
    fallback_switch_check: Callable[[], bool] | None = None
    # Hand BUYs only (CLI and dashboard): the live buyer's per-game cap, daily spend cap and daily net
    # loss stop, checked after the live quote is verified (it needs the exchange's start) and before the
    # confirmation prompt. Returns a refusal reason or None; see portfolio/manual_buy_guard.py. The
    # auto-buyer leaves it None because it sizes every order against the same caps itself.
    buy_limit_check: Callable[..., str | None] | None = None
    # Stage timings and 429 waits of the last execute() call; auto_buyer_tracking copies them into the
    # live fills record. They are in no return value, audit event or ledger row.
    last_execution_timings: dict[str, Any] | None = None
    _timings: _OrderTimings | None = None

    def __init__(
        self,
        audit: AuditLog,
        confirm: Callable[[str], str] = input,
        environ: dict[str, str] | None = None,
        live_quote: Callable[[str], dict[str, Any]] | None = None,
        fallback_switch_check: Callable[[], bool] | None = None,
        buy_limit_check: Callable[..., str | None] | None = None,
    ) -> None:
        self.fallback_switch_check = fallback_switch_check
        self.buy_limit_check = buy_limit_check
        self.audit = audit
        self.confirm = confirm
        self.environ = environ if environ is not None else dict(os.environ)
        # Injectable so tests can supply a fake quote without a real network
        # call or a live Polymarket US account; defaults to the real client.
        self._live_quote = live_quote
        # (Idempotency-Key, leg, event start) for the order POST in flight. An attribute rather than a
        # _request argument so the 3-positional-argument _request fakes in the tests keep working.
        self._order_post_context: tuple[str, str, datetime | None] | None = None

    # ----------------------------------------------------------- diagnostics

    @contextmanager
    def _timed_execution(self) -> Iterator[None]:
        """Collect this call's stage timings and 429 waits into ``last_execution_timings``.

        Every step is suppressed: a raise on exit would replace ``execute()``'s result after the order
        exists.
        """
        timings: _OrderTimings | None = None
        token = None
        self.last_execution_timings = None
        with suppress(Exception):
            timings = self._timings = _OrderTimings()
            token = ORDER_RATE_LIMIT_WAITS.set(timings.rate_limit_waits)
        try:
            yield
        finally:
            self._timings = None
            if token is not None:
                with suppress(Exception):
                    ORDER_RATE_LIMIT_WAITS.reset(token)
            if timings is not None:
                with suppress(Exception):
                    self.last_execution_timings = timings.report()

    @contextmanager
    def _stage(self, name: str) -> Iterator[None]:
        """Add the block's elapsed time to stage ``name``; a no-op outside ``execute()``."""
        timings = self._timings
        started = None if timings is None else _tick()
        try:
            yield
        finally:
            if timings is not None:
                with suppress(Exception):
                    timings.add(name, started)

    # ------------------------------------------------------------------ gate

    def execute(
        self,
        ticket: OrderTicket,
        pick_row: dict[str, str],
        execute_flag: bool,
        user_command: bool,
        manual_research_order: bool = False,
        artifact_qualified: bool = True,
    ) -> dict[str, Any]:
        """Run the full gate; submit only if every condition passes.

        ``manual_research_order`` and ``artifact_qualified`` no longer gate
        anything (operator directive, 2026-08-02: execution is not
        restricted by record_type or artifact qualification -- that's the
        operator's discretion). Both parameters are kept for call-site
        compatibility and because their values still get written to the
        audit event (``source_record_type``/``source_artifact_qualified``)
        as a permanent, honest record of what a pick's classification WAS
        at execution time -- that history is worth keeping even though it no
        longer decides whether the order can be submitted.
        """
        with self._timed_execution():
            return self._execute_gated(
                ticket, pick_row, execute_flag, user_command, manual_research_order, artifact_qualified
            )

    def _execute_gated(
        self,
        ticket: OrderTicket,
        pick_row: dict[str, str],
        execute_flag: bool,
        user_command: bool,
        manual_research_order: bool,
        artifact_qualified: bool,
    ) -> dict[str, Any]:
        """``execute`` without the timing wrapper."""
        # Gate 1: explicit user command. The CLI sets this True only for the
        # `execute` subcommand; nothing else may.
        if not user_command:
            raise ExecutionGateError(
                "REFUSED: execution requires an explicit user execute command. "
                "AI predictions, summaries, or recommendations never authorize an order."
            )
        # Gate 2: --execute flag.
        if not execute_flag:
            return {
                "status": "dry_run",
                "order": ticket.describe(),
                "note": "No --execute flag: paper preview only. No order was placed.",
            }
        # Gate 3: Polymarket US retail API credentials present.
        missing = [name for name in (KEY_ID_ENV, SECRET_KEY_ENV) if not self.environ.get(name)]
        if missing:
            raise ExecutionGateError(
                f"REFUSED: {', '.join(missing)} is not set. Real-money execution is "
                "impossible without Polymarket US API credentials; nothing was submitted."
            )
        # Ticket-to-row binding: a ticket's identity must match the exact row
        # it claims to execute, not merely whichever row the caller happened
        # to look up. Without this, a caller could pass a legitimately
        # qualified pick_row (to clear the gate below) alongside a ticket
        # naming an unrelated market/price/size.
        if pick_row.get("pick_id") and ticket.pick_id != pick_row["pick_id"]:
            raise ExecutionGateError(
                f"REFUSED: ticket pick_id {ticket.pick_id!r} does not match the "
                f"looked-up row {pick_row['pick_id']!r}."
            )
        row_slug = _extract_market_slug(str(pick_row.get("rationale", "")))
        if row_slug is not None and ticket.market_slug != row_slug:
            raise ExecutionGateError(
                f"REFUSED: ticket market_slug {ticket.market_slug!r} does not match "
                f"the market this pick was actually priced against ({row_slug!r})."
            )
        # single_order policy: one approved BUY should produce one exchange
        # instruction. Nothing upstream (dashboard nonce/expiry, CLI args)
        # stopped a caller from previewing+submitting a second, independent
        # order against the same still-open pick_id -- each one cleared every
        # check separately. Checked against the audit chain itself (not
        # orders.json, which is dashboard-only) so this protects the raw CLI
        # `execute` path too, not just the dashboard. A SELL is exempt: it's
        # how a bought position is legitimately closed, not accumulated.
        if ticket.action == "buy":
            with self._stage("audit_scan"):
                prior_buy = self._prior_buy_event(ticket.pick_id)
            if prior_buy is not None:
                raise ExecutionGateError(
                    f"REFUSED: a buy order was already submitted for pick {ticket.pick_id} "
                    f"({_describe_prior_buy(prior_buy)}); single_order policy "
                    "refuses a second buy against the same pick. Use `sell-position` or "
                    "`execute --action sell` to close the existing position, not to accumulate."
                )
        # Cost is recomputed server-side rather than trusted from the
        # caller-supplied ticket field, so a stale/incorrect estimated_cost_usd
        # can't understate what the unit cap actually checks against.
        recomputed_cost = round(ticket.price * ticket.size_shares, 2)
        if abs(recomputed_cost - ticket.estimated_cost_usd) > 0.01:
            raise ExecutionGateError(
                f"REFUSED: ticket estimated_cost_usd ${ticket.estimated_cost_usd:.2f} does not "
                f"match price * size_shares = ${recomputed_cost:.2f}."
            )
        # Operator directive, 2026-08-02: execution is no longer gated on
        # record_type/artifact qualification -- "no restrictions, up to my
        # discretion" (removing the earlier "QUALIFIED_SHADOW_CALL, or
        # explicit manual-research-order" requirement and the "genuinely
        # qualified artifact vs config override" distinction below it).
        # source_record_type/source_reason_code/source_artifact_qualified
        # still get written to the audit event below -- what a pick's
        # classification WAS remains a permanent, honest record; it just no
        # longer decides whether an order can be submitted. Every other gate
        # (explicit command, --execute flag, credentials, ticket-to-row
        # binding, cost recompute, single_order dedup, live side/pregame/
        # quote-freshness verification, price/size sanity, interactive
        # confirmation, audit chain) is unchanged and still enforced.
        if pick_row.get("status") != "open":
            raise ExecutionGateError("REFUSED: pick is not open.")
        # Gate 5 is upstream (unit engine sized the pick); re-assert sanity.
        if ticket.size_shares <= 0 or not 0 < ticket.price < 1:
            raise ExecutionGateError("REFUSED: order size/price failed sanity checks.")
        # The exchange prices in whole cents. A sub-cent limit must be refused,
        # never silently rounded — rounding changes the user-confirmed price.
        if abs(ticket.price * 100 - round(ticket.price * 100)) > 1e-9:
            raise ExecutionGateError(
                f"REFUSED: limit price {ticket.price} is not a whole-cent tick; resubmit at a 0.01 increment."
            )
        if ticket.maximum_cost_usd is not None and recomputed_cost > ticket.maximum_cost_usd + 0.005:
            raise ExecutionGateError(
                f"REFUSED: ${recomputed_cost:.2f} exceeds the authorized "
                f"unit cap of ${ticket.maximum_cost_usd:.2f}."
            )
        if ticket.order_type not in {"limit_gtc", "limit_ioc"}:
            raise ExecutionGateError(
                "REFUSED: supported order types are post-only GTC and marketable IOC limits."
            )
        if ticket.ioc_fallback_resting and (ticket.order_type != "limit_ioc" or ticket.action != "buy"):
            raise ExecutionGateError("REFUSED: the resting fallback is valid only for IOC buy orders.")
        # Live side/pregame/freshness verification, independent of whatever
        # the caller already checked. dashboard_server.py's preview/submit
        # flow derives token_side from the row's own quote before ever
        # building a ticket, but the raw CLI `execute` command builds one
        # straight from user-typed --side/--action args with no such check
        # -- and this executor is the one chokepoint both paths share.
        # Without this, a caller (or a bug/typo in either path) could submit
        # token_side="short" for a pick whose real selection was the long
        # side, and nothing upstream of here would catch it.
        with self._stage("verify_quote"):
            live_snapshot = self._verify_live_side_and_timing(ticket, pick_row)
        if ticket.action == "buy" and self.buy_limit_check is not None:
            with self._stage("buy_limits"):
                refusal = self.buy_limit_check(ticket=ticket, pick_row=pick_row, live_snapshot=live_snapshot)
            if refusal:
                raise ExecutionGateError(f"REFUSED: {refusal}; nothing was sent.")
        # Gate 4: interactive confirmation with exact order details.
        answer = self.confirm(f"{ticket.describe()} Confirm? (Y/N): ").strip().casefold()
        if answer not in {"y", "yes"}:
            self.audit.append(
                "order_declined",
                ticket.pick_id,
                {"market_slug": ticket.market_slug, "reason": "user_declined_confirmation"},
            )
            return {"status": "declined", "note": "User declined at confirmation. No order placed."}
        # B2: the intent is audited BEFORE the POST, so an order the exchange accepted can never be
        # missing from the audit chain; if the intent cannot be written, nothing is sent.
        intent_id = uuid.uuid4().hex
        primary_key = _idempotency_key(intent_id, "p")
        fallback_key = _idempotency_key(intent_id, "f")
        event_fields = {
            "event_id": pick_row.get("event_id"),
            "selection": str(pick_row.get("selection") or "").casefold() or None,
            "market_type": pick_row.get("market_type"),
            "line": pick_row.get("line"),
        }
        try:
            with self._stage("audit_intent"):
                self.audit.append(
                    "order_intent",
                    ticket.pick_id,
                    {
                        "intent_id": intent_id,
                        "idempotency_key": primary_key,
                        "fallback_idempotency_key": fallback_key,
                        "market_slug": ticket.market_slug,
                        "token_side": ticket.token_side,
                        "action": ticket.action,
                        "order_type": ticket.order_type,
                        "authorization_type": ticket.authorization_type,
                        "price": ticket.price,
                        "size_shares": ticket.size_shares,
                        **event_fields,
                        "event_start_utc": pick_row.get("event_start_utc"),
                        "resting_expires_at_utc": ticket.resting_expires_at_utc,
                        "created_at_utc": iso_utc(utc_now()),
                    },
                )
        except _AUDIT_ERRORS as error:
            raise ExecutionGateError(
                f"REFUSED: could not audit the order intent ({type(error).__name__}: {error}); nothing was sent."
            ) from error
        # The intent append can wait on the audit lock; the pregame check above ran before that wait.
        # The earlier of the row's and the exchange's start counts, as it did before the wait.
        earliest_start = _earliest_event_start(pick_row, live_snapshot)
        lead = timedelta(seconds=ticket.min_submit_lead_seconds)
        if earliest_start is not None and utc_now() + lead >= earliest_start:
            with suppress(*_AUDIT_ERRORS):
                self.audit.append(
                    "order_rejected", ticket.pick_id, {"intent_id": intent_id, "error": "event started"}
                )
            raise ExecutionGateError(
                "REFUSED: the event started, or is about to, before the order could be sent; nothing was sent."
            )
        try:
            submission = self._submit(
                ticket,
                intent_id=intent_id,
                idempotency_key=primary_key,
                fallback_idempotency_key=fallback_key,
                live_snapshot=live_snapshot,
                # Used only to refuse a resend, which must keep the same distance from the start.
                event_start=earliest_start - lead if earliest_start is not None else None,
            )
        except ExecutionGateError as error:
            with suppress(*_AUDIT_ERRORS), self._stage("audit_outcome"):
                self.audit.append(
                    "order_rejected", ticket.pick_id, {"intent_id": intent_id, "error": str(error)[:500]}
                )
            raise
        except OrderSubmitUnknownError as error:
            error.intent_id = intent_id
            with suppress(*_AUDIT_ERRORS), self._stage("audit_outcome"):
                self.audit.append(
                    "order_submit_unknown",
                    ticket.pick_id,
                    {
                        "intent_id": intent_id,
                        "idempotency_key": error.idempotency_key,
                        "fallback_idempotency_key": fallback_key,
                        "leg": error.leg,
                        "detail": str(error.detail)[:500],
                        "market_slug": ticket.market_slug,
                        "token_side": ticket.token_side,
                        "action": ticket.action,
                        "price": ticket.price,
                        "size_shares": ticket.size_shares,
                        **event_fields,
                    },
                )
            raise
        # Gate 7: audit chain. The order exists now, so an audit failure is returned, never raised:
        # raising here would read as "refused" upstream and invite a duplicate buy.
        executed_payload = {
            "order_id": submission.get("order_id"),
            "market_slug": ticket.market_slug,
            "token_side": ticket.token_side,
            "action": ticket.action,
            "order_type": ticket.order_type,
            "price": ticket.price,
            "price_basis": "selected_outcome_probability",
            "exchange_price": submission.get("exchange_price"),
            "exchange_price_basis": "long_side_probability",
            "size_shares": ticket.size_shares,
            "estimated_cost_usd": recomputed_cost,
            "maximum_cost_usd": ticket.maximum_cost_usd,
            "authorization_type": ticket.authorization_type,
            "source_record_type": pick_row.get("record_type"),
            "source_reason_code": pick_row.get("reason_code"),
            "source_artifact_qualified": artifact_qualified,
            "transaction_hash": submission.get("transaction_hash"),
            "order_ids": submission.get("order_ids") or [submission.get("order_id")],
            "filled_size_shares": submission.get("filled_size_shares"),
            "estimated_filled_cost_usd": submission.get("estimated_filled_cost_usd"),
            "ioc_fallback_resting": ticket.ioc_fallback_resting,
            "fallback_order_id": submission.get("fallback_order_id"),
            "fallback_status": submission.get("fallback_status"),
            "fallback_resting_shares": submission.get("fallback_resting_shares"),
            "fallback_error": submission.get("fallback_error"),
            "good_till_time": submission.get("good_till_time"),
            "fallback_verified_via": submission.get("fallback_verified_via"),
            "intent_id": intent_id,
            "idempotency_key": submission.get("idempotency_key"),
            "fallback_idempotency_key": submission.get("fallback_idempotency_key"),
            **event_fields,
            "submitted_at_utc": iso_utc(utc_now()),
        }
        try:
            with self._stage("audit_outcome"):
                self.audit.append("order_executed", ticket.pick_id, executed_payload)
        except _AUDIT_ERRORS as error:
            logger.error(
                "order %s for pick %s on %s was placed but its order_executed audit failed: %s",
                submission.get("order_ids"),
                ticket.pick_id,
                ticket.market_slug,
                error,
            )
            return {"status": "submitted", **submission, "audit_error": f"{type(error).__name__}: {error}"}
        return {"status": "submitted", **submission}

    def _prior_buy_event(self, pick_id: str) -> dict[str, Any] | None:
        """The newest audit event that means a buy may already exist for ``pick_id``.

        An executed buy, an unknown submission, or an intent whose outcome was never recorded (a
        crash mid-POST) all count. Only an intent later marked ``order_rejected`` does not.
        ``reversed_events`` yields newest first, so a rejection is seen before its own intent.
        """
        rejected_intents: set[str] = set()
        for event in self.audit.reversed_events():
            if event.get("subject_id") != pick_id:
                continue
            event_type = event.get("event_type")
            payload = event.get("payload") or {}
            if event_type == "order_rejected":
                rejected_intents.add(str(payload.get("intent_id") or ""))
                continue
            if event_type == "order_executed" and payload.get("action") == "buy":
                return event
            if (
                event_type in {"order_submit_unknown", "order_intent"}
                and payload.get("action", "buy") == "buy"
            ):
                if event_type == "order_intent" and str(payload.get("intent_id") or "") in rejected_intents:
                    continue
                return event
        return None

    # ------------------------------------------------------ live verification

    def _verify_live_side_and_timing(self, ticket: OrderTicket, pick_row: dict[str, str]) -> dict[str, Any]:
        """Fetch a fresh quote and independently confirm token_side, market
        state, and pregame status -- rather than trusting whatever the
        caller already derived.

        Covers every market type this project prices: moneyline (team-name
        match), spread (team + signed-line match, P0-1 2026-08-03), total
        (over/under description + line match), btts (yes/no description
        match). An unrecognized/missing market_type refuses outright rather
        than silently skipping the check -- every real row from the
        pipeline always sets market_type (a required PickRequest field), so
        an absent value here means the row is malformed, not that this is a
        market type without a resolver.
        """
        market_type = pick_row.get("market_type")
        resolver = {
            "moneyline": _resolve_moneyline_side,
            "spread": _resolve_spread_side,
            "total": _resolve_total_side,
            "btts": _resolve_btts_side,
            "nrfi": _resolve_nrfi_side,
        }.get(str(market_type))
        if resolver is None:
            raise ExecutionGateError(f"REFUSED: no live side resolver for market_type {market_type!r}.")
        try:
            event_start = parse_utc(str(pick_row.get("event_start_utc", "")))
        except (ValueError, OverflowError) as error:
            raise ExecutionGateError(
                "REFUSED: pick row has no valid event_start_utc to verify against."
            ) from error
        if utc_now() >= event_start:
            raise ExecutionGateError("REFUSED: event has already started.")
        from .polymarket_us import PolymarketUSClient

        try:
            snapshot = (self._live_quote or PolymarketUSClient().snapshot)(ticket.market_slug)
        except ExecutionGateError:
            raise
        except Exception as error:
            raise ExecutionGateError(
                f"REFUSED: could not fetch a live quote to verify this order ({type(error).__name__})."
            ) from error
        # The exchange's own start can sit earlier than the row's ESPN time; the game has started when
        # either says so. A quote that carries a start we cannot read proves nothing, so it refuses.
        exchange_start = _exchange_event_start(snapshot)
        if exchange_start is not None and utc_now() >= min(event_start, exchange_start):
            raise ExecutionGateError("REFUSED: event has already started.")
        try:
            observed_at = parse_utc(str(snapshot["observed_at_utc"]))
        except (KeyError, ValueError, OverflowError) as error:
            raise ExecutionGateError("REFUSED: live quote has no valid observed_at_utc.") from error
        if (utc_now() - observed_at).total_seconds() > _LIVE_QUOTE_MAXIMUM_AGE_SECONDS:
            raise ExecutionGateError(
                "REFUSED: live quote is stale (older than "
                f"{_LIVE_QUOTE_MAXIMUM_AGE_SECONDS}s); refresh and resubmit."
            )
        if snapshot.get("market_state") not in (None, "MARKET_STATE_OPEN"):
            raise ExecutionGateError(f"REFUSED: market is not open (state={snapshot.get('market_state')}).")
        expected_side = resolver(pick_row, snapshot)
        if ticket.token_side != expected_side:
            raise ExecutionGateError(
                f"REFUSED: ticket token_side {ticket.token_side!r} does not match the "
                f"live market side for this pick ({expected_side!r})."
            )
        if ticket.max_live_price_deviation is not None:
            # B5: the ticket was priced from a quote read earlier in the cycle; refuse when the live
            # ask has since moved more than the allowed deviation in either direction.
            raw_ask: Any = (snapshot.get(ticket.token_side) or {}).get("ask")
            try:
                live_ask = float(raw_ask)
            except (TypeError, ValueError, OverflowError):
                live_ask = math.nan
            if not math.isfinite(live_ask):
                raise ExecutionGateError(
                    f"REFUSED: the live ask for {ticket.token_side} is missing ({raw_ask!r})."
                )
            if abs(live_ask - ticket.price) > ticket.max_live_price_deviation + 1e-9:
                raise ExecutionGateError(
                    f"REFUSED: the live ask {live_ask:.2f} is more than {ticket.max_live_price_deviation:.2f} "
                    f"from the ticket price {ticket.price:.2f}; nothing was sent."
                )
        return snapshot

    # ---------------------------------------------------------------- submit

    def _auth_headers(self, method: str, path: str) -> dict[str, str]:
        """Build the documented Polymarket US Ed25519 request headers."""
        timestamp = str(int(time.time() * 1000))
        try:
            decoded = base64.b64decode(self.environ[SECRET_KEY_ENV], validate=True)
            private_key = ed25519.Ed25519PrivateKey.from_private_bytes(decoded[:32])
        except (KeyError, ValueError) as error:
            raise ExecutionGateError(
                f"REFUSED: {SECRET_KEY_ENV} is not a valid base64 Ed25519 secret key."
            ) from error
        message = f"{timestamp}{method.upper()}{path}".encode()
        signature = base64.b64encode(private_key.sign(message)).decode()
        return {
            "X-PM-Access-Key": self.environ[KEY_ID_ENV],
            "X-PM-Timestamp": timestamp,
            "X-PM-Signature": signature,
            "Content-Type": "application/json",
        }

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if method.upper() == "POST" and path == _ORDER_POST_PATH:
            return self._post_order(payload)
        max_retries = 3
        backoff = 0.5
        # The Ed25519 request signature covers the path WITHOUT the query
        # string (Polymarket US signature spec), while the request URL keeps
        # the full path including any pagination cursor/query parameters.
        request_path = path.split("?", 1)[0]
        for attempt in range(max_retries):
            try:
                response = httpx.request(
                    method,
                    f"{API_HOST}{path}",
                    headers=self._auth_headers(method, request_path),
                    json=payload,
                    timeout=15,
                )
                if response.status_code == 429:
                    # Which call was limited, and for how long, is otherwise never recorded.
                    logger.warning(
                        "Polymarket US rate limit: %s %s attempt %d/%d, Retry-After=%s",
                        method,
                        request_path,
                        attempt + 1,
                        max_retries,
                        getattr(response, "headers", {}).get("retry-after"),
                    )
                if response.status_code == 429 and attempt < max_retries - 1:
                    note_rate_limit_wait(f"{method} {request_path}", backoff * (2**attempt), warn=False)
                    time.sleep(backoff * (2**attempt))
                    continue
                response.raise_for_status()
                output = response.json()
                if not isinstance(output, dict):
                    raise ExecutionGateError("REFUSED: Polymarket US returned an invalid response.")
                return output
            except httpx.HTTPStatusError as error:
                if error.response.status_code == 429 and attempt < max_retries - 1:
                    note_rate_limit_wait(f"{method} {request_path}", backoff * (2**attempt))
                    time.sleep(backoff * (2**attempt))
                    continue
                detail = error.response.text[:500]
                raise ExecutionGateError(
                    f"REFUSED by Polymarket US ({error.response.status_code}): {detail}",
                    status_code=error.response.status_code,
                ) from error
            except (httpx.HTTPError, ValueError) as error:
                if attempt < max_retries - 1:
                    time.sleep(backoff * (2**attempt))
                    continue
                raise ExecutionGateError(
                    f"REFUSED: Polymarket US order request failed ({type(error).__name__})."
                ) from error
        raise ExecutionGateError("REFUSED: Polymarket US request exceeded retry attempts.")

    def _post_order(self, payload: dict[str, Any] | None) -> dict[str, Any]:
        """POST /v1/orders with this leg's Idempotency-Key (B1).

        Resent with the same key only when nothing reached the exchange (a connect-phase error, or a
        429 from the edge, which rejects before the API). Anything else that leaves the outcome open
        raises ``OrderSubmitUnknownError`` at once, unless ORDER_POST_RETRY_AMBIGUOUS_WITH_SAME_KEY.
        A definite 4xx is REFUSED. Once any attempt was ambiguous, no later attempt can make the
        outcome REFUSED: that reads as "nothing was sent" and frees the pick for a second buy. No
        resend goes out once the event has started.
        """
        context = self._order_post_context
        if context is None or not context[0]:
            raise ExecutionGateError(
                "REFUSED: an order POST must carry an Idempotency-Key; nothing was sent."
            )
        key, leg, event_start = context
        market_slug = str((payload or {}).get("marketSlug") or "")
        max_attempts = 3
        backoff = 0.5
        last_unknown: OrderSubmitUnknownError | None = None
        for attempt in range(max_attempts):
            final_attempt = attempt == max_attempts - 1
            retry_ambiguous = ORDER_POST_RETRY_AMBIGUOUS_WITH_SAME_KEY and not final_attempt
            if attempt > 0 and event_start is not None and utc_now() >= event_start:
                # The back-off outlasted the pregame window: the resend must not go out.
                raise last_unknown or ExecutionGateError(
                    f"REFUSED: the event started before the {leg} order could be resent; it was never sent."
                )
            try:
                response = httpx.request(
                    "POST",
                    f"{API_HOST}{_ORDER_POST_PATH}",
                    headers={**self._auth_headers("POST", _ORDER_POST_PATH), "Idempotency-Key": key},
                    json=payload,
                    timeout=15,
                )
            except _CONNECT_PHASE_ERRORS as error:
                if not final_attempt:
                    time.sleep(backoff * (2**attempt))
                    continue
                if last_unknown is not None:
                    raise last_unknown from error
                raise ExecutionGateError(
                    f"REFUSED: could not connect to Polymarket US ({type(error).__name__}); the order was never sent."
                ) from error
            except httpx.HTTPError as error:
                last_unknown = OrderSubmitUnknownError(
                    f"order outcome unknown ({leg} leg, {market_slug}): {type(error).__name__} after sending",
                    idempotency_key=key,
                    market_slug=market_slug,
                    leg=leg,
                    detail=f"{type(error).__name__}: {error}",
                )
                if retry_ambiguous:
                    time.sleep(backoff * (2**attempt))
                    continue
                raise last_unknown from error
            status = response.status_code
            body_text = response.text[:500]
            if status == 429:
                logger.warning(
                    "Polymarket US rate limit: order POST (%s leg, %s) attempt %d, Retry-After=%s",
                    leg,
                    market_slug,
                    attempt + 1,
                    getattr(response, "headers", {}).get("retry-after"),
                )
                if not final_attempt:
                    note_rate_limit_wait(
                        f"POST {_ORDER_POST_PATH} ({leg})", backoff * (2**attempt), warn=False
                    )
                    time.sleep(backoff * (2**attempt))
                    continue
                raise last_unknown or ExecutionGateError(
                    f"REFUSED by Polymarket US (429): rate limited on every attempt: {body_text}"
                )
            if 400 <= status < 500 and status != 409 and "ABORTED" not in body_text:
                raise last_unknown or ExecutionGateError(
                    f"REFUSED by Polymarket US ({status}): {body_text}", status_code=status
                )
            output: Any = None
            if 200 <= status < 300:
                try:
                    output = response.json()
                except ValueError:
                    output = None
                if _response_order_id(output):
                    return output
            last_unknown = OrderSubmitUnknownError(
                f"order outcome unknown ({leg} leg, {market_slug}): HTTP {status} {body_text[:200]}",
                idempotency_key=key,
                market_slug=market_slug,
                leg=leg,
                detail=f"HTTP {status}: {body_text}",
            )
            if retry_ambiguous:
                time.sleep(backoff * (2**attempt))
                continue
            raise last_unknown
        raise last_unknown or ExecutionGateError(
            "REFUSED: Polymarket US order request exceeded retry attempts."
        )

    def _fallback_expiry(self, ticket: OrderTicket, live_snapshot: dict[str, Any] | None) -> datetime | None:
        """Ticket expiry, clamped to the exchange's own start minus 90 s when the live quote has one."""
        if not ticket.resting_expires_at_utc:
            return None
        try:
            expiry = parse_utc(str(ticket.resting_expires_at_utc))
        except (TypeError, ValueError, OverflowError):
            return None
        exchange_start = (live_snapshot or {}).get("event_start_utc")
        if exchange_start:
            with suppress(TypeError, ValueError, OverflowError):
                clamp = parse_utc(str(exchange_start)) - timedelta(
                    seconds=_FALLBACK_EXCHANGE_START_LEAD_SECONDS
                )
                expiry = min(expiry, clamp)
        return expiry

    def _verify_gtd_fallback(
        self, order_id: str, good_till_time: str, market_slug: str
    ) -> tuple[str | None, str]:
        """``(problem, verified_via)``: problem is None when the exchange shows ``order_id`` resting
        GOOD_TILL_DATE with the requested expiry; ``verified_via`` is ``order_readback``,
        ``open_orders`` or ``none`` (nothing confirmed it).

        A just-placed order can answer 404 "Order not found" for a moment (2026-11-25: fallback
        DYR1NJ7G15P7 read back 404, then the cancel of that same id succeeded), so a not-found is
        retried with short backoff, then checked in the market's open orders. Only an order that
        neither read confirms, or one that either shows with the wrong tif or expiry, is unverified.
        """
        problem = "read-back not attempted"
        for delay in _GTD_READBACK_RETRY_DELAYS:
            if delay:
                time.sleep(delay)
            try:
                response = self._request("GET", f"/v1/order/{order_id}", None)
            except Exception as error:  # noqa: BLE001 -- an unreadable order is unverified, whatever the cause
                problem = f"read-back failed ({type(error).__name__}: {error})"
                if _is_order_not_found(error):
                    continue
                break
            nested = response.get("order")
            order = nested if isinstance(nested, dict) else response
            mismatch = _gtd_order_mismatch(order, good_till_time)
            return (None, "order_readback") if mismatch is None else (f"read-back {mismatch}", "none")
        try:
            listed = [o for o in self.open_orders([market_slug]) if str(o.get("id") or "") == order_id]
        except Exception as error:  # noqa: BLE001 -- as above: unverified
            return f"{problem}; open-orders read failed ({type(error).__name__}: {error})", "none"
        if not listed:
            return f"{problem}; not in the open orders for {market_slug}", "none"
        mismatch = _gtd_order_mismatch(listed[0], good_till_time)
        if mismatch is not None:
            return f"{problem}; open orders show {mismatch}", "none"
        return None, "open_orders"

    def _fallback_switch_refusal(self) -> str | None:
        """Why the resting fallback must not go out on the caller's live switch, or None when it may.

        The IOC and its fill poll take seconds, and the operator can turn live buying off meanwhile
        (Telegram /liveoff, dashboard). Fails closed: only a literal True allows the leg. Never raises,
        because the IOC already exists.
        """
        if self.fallback_switch_check is None:
            return None
        try:
            with self._stage("fallback_switch_check"):
                enabled = self.fallback_switch_check()
        except Exception as error:  # an unreadable switch is off, whatever the cause
            logger.warning("live switch recheck before the resting fallback failed", exc_info=True)
            return f"live switch recheck failed ({type(error).__name__}: {error})"[:500]
        if enabled is True:
            return None
        return "live buying is switched off, or its state is unreadable"

    def _adopt_open_fallback(
        self,
        ticket: OrderTicket,
        *,
        intent: str,
        exchange_price: float,
        quantity: float,
        placed_after: datetime,
    ) -> str | None:
        """The id of the single open GTD order that is this fallback, or None (zero or several matches).

        There is no client order id, so a lost fallback response is matched on intent, price,
        quantity, tif and creation time. An IOC never rests, so this applies to the fallback only.
        """
        try:
            orders = self.open_orders([ticket.market_slug])
        except Exception as error:  # noqa: BLE001 -- adoption is best effort; unknown is the safe default
            logger.warning("open-orders read for fallback adoption failed: %s", error)
            return None
        matches = []
        for order in orders:
            try:
                price: Any = order.get("price")
                raw_price: Any = price.get("value") if isinstance(price, dict) else price
                raw_quantity: Any = order.get("quantity")
                price_value = float(raw_price)
                created = parse_utc(str(order.get("createTime") or ""))
                same = (
                    str(order.get("marketSlug") or ticket.market_slug) == ticket.market_slug
                    and order.get("intent") == intent
                    and abs(price_value - round(exchange_price, 2)) < 1e-9
                    and abs(float(raw_quantity) - quantity) < 1e-6
                    and str(order.get("tif") or order.get("timeInForce") or "") == _GOOD_TILL_DATE
                    and created >= placed_after - timedelta(seconds=_ADOPTION_CLOCK_SKEW_SECONDS)
                )
            except (TypeError, ValueError, AttributeError, OverflowError):
                continue
            if same and order.get("id"):
                matches.append(str(order["id"]))
        return matches[0] if len(matches) == 1 else None

    def _submit(
        self,
        ticket: OrderTicket,
        *,
        intent_id: str | None = None,
        idempotency_key: str | None = None,
        fallback_idempotency_key: str | None = None,
        live_snapshot: dict[str, Any] | None = None,
        event_start: datetime | None = None,
    ) -> dict[str, Any]:
        """Submit a capped resting or immediately marketable limit order.

        Polymarket US always expects ``price.value`` in the market's long/YES
        coordinate, even for a short/NO intent. ``OrderTicket.price`` remains
        the exact user-confirmed price of the selected outcome. When an IOC
        buy only partially (or never) fills and ``ioc_fallback_resting`` is
        set, the unfilled remainder is placed as a second order -- a post-only
        GOOD_TILL_DATE limit AT THE SAME PRICE that expires before the event
        starts (D-01), never a marketable order at a higher price and never a
        GOOD_TILL_CANCEL. When ``fallback_switch_check`` is set it is asked
        immediately before that second order, and anything but True places
        nothing (``not_placed_live_off``). The fallback is read back by id and
        cancelled on any mismatch. Once the primary order exists nothing here
        raises: a failed fallback leg is reported in ``fallback_status`` /
        ``fallback_error``.
        """
        intent = {
            ("buy", "long"): "ORDER_INTENT_BUY_LONG",
            ("buy", "short"): "ORDER_INTENT_BUY_SHORT",
            ("sell", "long"): "ORDER_INTENT_SELL_LONG",
            ("sell", "short"): "ORDER_INTENT_SELL_SHORT",
        }.get((ticket.action, ticket.token_side))
        if intent is None:
            raise ExecutionGateError("REFUSED: unsupported order action/side.")
        exchange_price = ticket.price if ticket.token_side == "long" else 1.0 - ticket.price
        intent_id = intent_id or uuid.uuid4().hex
        primary_key = idempotency_key or _idempotency_key(intent_id, "p")
        fallback_key = fallback_idempotency_key or _idempotency_key(intent_id, "f")

        def order_body(tif: str, quantity: float, good_till_time: str | None = None) -> dict[str, Any]:
            marketable_order = tif == _IMMEDIATE_OR_CANCEL
            body: dict[str, Any] = {
                "marketSlug": ticket.market_slug,
                "intent": intent,
                "type": "ORDER_TYPE_LIMIT",
                "price": {"value": f"{exchange_price:.2f}", "currency": "USD"},
                "quantity": quantity,
                "tif": tif,
                "participateDontInitiate": not marketable_order,
                "manualOrderIndicator": "MANUAL_ORDER_INDICATOR_MANUAL",
                "synchronousExecution": marketable_order,
            }
            if good_till_time is not None:
                body["goodTillTime"] = good_till_time
            return body

        def submit_order(body: dict[str, Any], key: str, leg: str) -> tuple[dict[str, Any], str]:
            self._order_post_context = (key, leg, event_start)
            try:
                response = self._request("POST", _ORDER_POST_PATH, body)
            finally:
                self._order_post_context = None
            order_id = _response_order_id(response)
            if not order_id:
                raise OrderSubmitUnknownError(
                    "Polymarket US did not return an order ID; the order may exist.",
                    idempotency_key=key,
                    market_slug=ticket.market_slug,
                    leg=leg,
                    detail="response without an order id",
                    intent_id=intent_id,
                )
            return response, order_id

        def order_from(response: dict[str, Any]) -> dict[str, Any]:
            nested = response.get("order")
            return nested if isinstance(nested, dict) else response

        def fill_quantity(order: dict[str, Any], requested: float, *, settled: bool = False) -> float | None:
            state = str(order.get("state") or "").upper()
            if marketable and not settled and not _ioc_fill_is_final(order, state):
                # An IOC's cumQuantity is final only in a terminal state. A synchronous "0" in NEW or
                # PENDING read as a known zero fill, skipped the poll and rested a full-size fallback,
                # doubling the position if the IOC then filled. Unknown here means poll.
                return None
            raw = order.get("cumQuantity")
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                value = None
            else:
                try:
                    value = float(raw)
                except (TypeError, ValueError, OverflowError):
                    # Present but unreadable (an overflowing int, the string 'abc', a dict or list) is not
                    # absent: a cancelled order with an unknown fill must not read as a known zero (that
                    # rests a full-size fallback over a possible fill, and the missed fill is never
                    # restated). Only None or a blank string means the field is genuinely absent.
                    return requested if state == "ORDER_STATE_FILLED" else None
            if value is None:
                if state == "ORDER_STATE_FILLED":
                    return requested
                if state in {"ORDER_STATE_CANCELED", "ORDER_STATE_EXPIRED", "ORDER_STATE_REJECTED"}:
                    return 0.0
                return None
            if not math.isfinite(value):
                return None
            return max(0.0, min(requested, float(value)))

        marketable = ticket.order_type == "limit_ioc"
        # A manual `limit_gtc` order keeps its GOOD_TILL_CANCEL; no auto-buyer order is ever one.
        primary_tif = _IMMEDIATE_OR_CANCEL if marketable else "TIME_IN_FORCE_GOOD_TILL_CANCEL"
        with self._stage("primary_post"):
            response, order_id = submit_order(
                order_body(primary_tif, ticket.size_shares), primary_key, "primary"
            )
        order = order_from(response)
        primary_filled = fill_quantity(order, ticket.size_shares)
        if marketable and primary_filled is None:
            # The synchronous IOC response can omit the fill quantity while the
            # order is still being processed. Poll the authoritative order
            # endpoint before giving up: a fill we fail to observe here becomes
            # an untracked live position, and a full/partial fill we assume away
            # becomes a phantom ledger row. Neither is acceptable.
            polled: dict[str, Any] | None = None
            with self._stage("fill_poll"):
                for attempt in range(3):
                    try:
                        refreshed = self._request("GET", f"/v1/order/{order_id}", None)
                        order = polled = order_from(refreshed)
                        primary_filled = fill_quantity(order, ticket.size_shares)
                        if primary_filled is not None:
                            break
                    except ExecutionGateError:
                        pass
                    time.sleep(0.5 * (attempt + 1))
            if (
                primary_filled is None
                and polled is not None
                and str(polled.get("state") or "").upper() == "ORDER_STATE_PARTIALLY_FILLED"
                and not _reports_working_quantity(polled)
            ):
                # Seconds after the POST an IOC is no longer working, so a polled partial that still
                # reports no leavesQuantity is the exchange's final count. Never the synchronous
                # answer alone: that count can predate the IOC's last fills. An order that
                # explicitly reports leavesQuantity > 0 stays unknown (tracked, nothing rested).
                primary_filled = fill_quantity(polled, ticket.size_shares, settled=True)

        order_ids = [order_id]
        fallback_order_id: str | None = None
        # No fallback was asked for, so none was needed. Rows recorded before 2026-11-26 carry the old
        # spelling "not_authorized"; nothing branches on either value.
        fallback_status = "not_needed"
        fallback_resting_shares = 0.0
        fallback_error: str | None = None
        # Which read confirmed the resting fallback (order_readback, open_orders) or none; kept so the
        # audit shows which exchange path and field names actually work.
        fallback_verified_via: str | None = None
        good_till_time: str | None = None
        # A resting GTC order is legitimately "not yet filled", so unknown-fill
        # tracking only applies to marketable IOC orders whose fill we could not
        # observe at all.
        fill_known = (not marketable) or (primary_filled is not None)

        can_fallback = (
            marketable
            and ticket.action == "buy"
            and ticket.ioc_fallback_resting
            and primary_filled is not None
            and primary_filled + 1e-9 < ticket.size_shares
        )
        if can_fallback and primary_filled is not None:
            remainder = round(ticket.size_shares - primary_filled, 4)
            expiry = self._fallback_expiry(ticket, live_snapshot)
            if remainder < 0.01:
                fallback_status = "no_remainder"
            elif expiry is None:
                fallback_status = "not_placed_no_expiry"
            elif expiry <= utc_now() + timedelta(seconds=_FALLBACK_MIN_LIFETIME_SECONDS):
                fallback_status = "not_placed_near_start"
            elif (switch_refusal := self._fallback_switch_refusal()) is not None:
                # Deliberate, so not an alarm status: nothing was sent and the IOC result stands.
                fallback_status = "not_placed_live_off"
                fallback_error = switch_refusal
                logger.warning(
                    "resting fallback for pick %s on %s not placed: %s",
                    ticket.pick_id,
                    ticket.market_slug,
                    switch_refusal,
                )
            else:
                good_till_time = _format_good_till_time(expiry)
                placed_after = utc_now()
                try:
                    with self._stage("fallback_post"):
                        _fallback_response, fallback_order_id = submit_order(
                            order_body(_GOOD_TILL_DATE, remainder, good_till_time), fallback_key, "fallback"
                        )
                    fallback_status = "resting"
                except ExecutionGateError as error:
                    # The exchange refused the GTD leg (e.g. a payload format it rejects): the IOC
                    # result stands and nothing rests. Never retried as GOOD_TILL_CANCEL (D-01).
                    fallback_status = "rejected"
                    fallback_error = str(error)[:500]
                except Exception as error:  # noqa: BLE001 -- the IOC already exists; never lose it
                    fallback_error = f"{type(error).__name__}: {error}"[:500]
                    with self._stage("fallback_adopt"):
                        fallback_order_id = self._adopt_open_fallback(
                            ticket,
                            intent=intent,
                            exchange_price=exchange_price,
                            quantity=remainder,
                            placed_after=placed_after,
                        )
                    fallback_status = "resting" if fallback_order_id else "submit_unknown"
                if fallback_status in {"resting", "submit_unknown"}:
                    fallback_resting_shares = remainder
                if fallback_order_id:
                    order_ids.append(fallback_order_id)
                    with self._stage("fallback_verify"):
                        problem, fallback_verified_via = self._verify_gtd_fallback(
                            fallback_order_id, good_till_time, ticket.market_slug
                        )
                    if problem is not None:
                        fallback_error = problem
                        try:
                            with self._stage("fallback_cancel"):
                                self.cancel(
                                    fallback_order_id, user_command=True, market_slug=ticket.market_slug
                                )
                            fallback_status = "cancelled_unverified_gtd"
                        except Exception as error:  # noqa: BLE001 -- reported; reconcile retries later
                            fallback_status = "unverified_gtd_cancel_failed"
                            fallback_error = f"{problem}; cancel failed ({type(error).__name__}: {error})"[
                                :500
                            ]

        if not fill_known:
            # We could not determine whether the primary IOC filled. Do NOT
            # fabricate a zero fill or a full fill. Track the primary order as
            # a pending reconciliation target (reusing the fallback fields so
            # reconcile_pending_auto_buyer_fallbacks() restates shares/cost from
            # the exchange once the order reaches a terminal state) and place no
            # second order, which would risk a double buy.
            fallback_order_id = order_id
            fallback_resting_shares = round(ticket.size_shares, 4)
            fallback_status = "unknown_fill"
            order_ids = [order_id]

        known_primary_filled = (
            primary_filled if primary_filled is not None else (0.0 if marketable else ticket.size_shares)
        )
        total_filled = round(known_primary_filled, 4)
        estimated_filled_cost = round(known_primary_filled * ticket.price, 4)

        if not marketable:
            final_state = str(order.get("state") or "ORDER_STATE_NEW")
        elif not fill_known:
            final_state = "ORDER_STATE_UNKNOWN"
        elif total_filled + 1e-9 >= ticket.size_shares:
            final_state = "ORDER_STATE_FILLED"
        elif total_filled > 0 or fallback_order_id is not None or fallback_status == "submit_unknown":
            final_state = "ORDER_STATE_PARTIALLY_FILLED"
        else:
            final_state = str(order.get("state") or "ORDER_STATE_EXPIRED")

        return {
            "order_id": order_id,
            "order_ids": order_ids,
            "order_state": final_state,
            "exchange_price": round(exchange_price, 2),
            "filled_size_shares": total_filled,
            "estimated_filled_cost_usd": estimated_filled_cost,
            "fallback_order_id": fallback_order_id,
            "fallback_status": fallback_status,
            "fallback_resting_shares": fallback_resting_shares,
            "fallback_error": fallback_error,
            "good_till_time": good_till_time,
            "fallback_verified_via": fallback_verified_via,
            "fill_known": fill_known,
            "intent_id": intent_id,
            "idempotency_key": primary_key,
            "fallback_idempotency_key": fallback_key,
            "raw_response": response,
        }

    # --------------------------------------------------------- portfolio read

    def _paginate(self, path: str, item_key: str, *, max_pages: int = 50) -> tuple[Any, bool]:
        """Walk a cursor-paginated Polymarket US endpoint until EOF.

        Returns ``(items, eof)``. When the endpoint's item container is a dict
        (e.g. ``positions`` keyed by slug) the result is a merged dict; when it
        is a list (e.g. ``activities``) the result is a concatenated list.
        ``max_pages`` bounds runaway pagination.
        """
        list_items: list[dict[str, Any]] = []
        dict_items: dict[str, Any] = {}
        saw_dict = False
        cursor: str | None = None
        eof = False
        for _ in range(max_pages):
            request_path = path if cursor is None else f"{path}?cursor={cursor}"
            response = self._request("GET", request_path)
            page = response.get(item_key)
            if isinstance(page, dict):
                saw_dict = True
                dict_items.update(page)
            elif isinstance(page, list):
                list_items.extend(page)
            eof = bool(response.get("eof", True))
            if eof:
                break
            next_cursor = response.get("nextCursor") or response.get("next_cursor")
            if not next_cursor or next_cursor == cursor:
                break
            cursor = str(next_cursor)
            # Be polite between pages: the endpoint is Cloudflare-protected and
            # bursts of back-to-back cursor requests trigger 429 blocks.
            time.sleep(0.25)
        return (dict_items if saw_dict else list_items), eof

    def account_positions(self) -> Any:
        """The live account's open positions, keyed by market slug, and nothing else.

        For the buyer's duplicate-bet index, which runs every 2 minutes and uses neither the
        activity history nor the balances that ``portfolio_snapshot`` also reads on the same IP
        rate limit. A read that ends on a page marked ``eof: false`` raises, because a partial list
        would let a held market be bought again; a page without the flag counts as the last one.
        """
        positions, eof = self._paginate("/v1/portfolio/positions", "positions")
        if not eof:
            raise ExecutionGateError("REFUSED: the account positions read ended before its last page.")
        return positions

    def portfolio_snapshot(self) -> dict[str, Any]:
        """Read the authenticated live account without inferring fills.

        Submitted orders are deliberately not treated as positions. The
        exchange positions and activity endpoints are the source of truth for
        filled exposure, trades, and market resolutions. Both endpoints are
        cursor-paginated and are walked to EOF so older resolutions (which
        drive settlement) are not silently dropped past page one.
        """
        positions, positions_eof = self._paginate("/v1/portfolio/positions", "positions")
        activities, activities_eof = self._paginate("/v1/portfolio/activities", "activities")
        balances = self._request("GET", "/v1/account/balances")
        return {
            "status": "live",
            "source": "polymarket_us_authenticated_portfolio",
            "positions": positions,
            "activities": activities,
            "balances": balances.get("balances") or [],
            "positions_eof": positions_eof,
            "activities_eof": activities_eof,
            "observed_at_utc": iso_utc(utc_now()),
        }

    def account_balance(self) -> dict[str, Any]:
        """Read-only USD balance (GET /v1/account/balances), for the live buyer's pre-pass cash check.

        ``available_cash_usd`` is the exchange's ``buyingPower`` (cash not already reserved by open
        orders), or None when the response carries no parseable USD buying power. None means unknown,
        never zero. Raises ExecutionGateError (``status_code`` set) when the request is refused.
        """
        missing = [name for name in (KEY_ID_ENV, SECRET_KEY_ENV) if not self.environ.get(name)]
        if missing:
            raise ExecutionGateError(f"REFUSED: {', '.join(missing)} is not set.")
        response = self._request("GET", "/v1/account/balances")
        balances = response.get("balances")
        usd = next(
            (
                item
                for item in (balances if isinstance(balances, list) else [])
                if isinstance(item, dict) and item.get("currency") == "USD"
            ),
            {},
        )

        def amount(value: Any) -> float | None:
            if isinstance(value, dict):
                value = value.get("value")
            try:
                parsed = float(value)
            except (TypeError, ValueError, OverflowError):
                return None
            return parsed if math.isfinite(parsed) else None

        buying_power = amount(usd.get("buyingPower"))
        return {
            "available_cash_usd": buying_power,
            "buying_power_usd": buying_power,
            "current_balance_usd": amount(usd.get("currentBalance")),
            "open_orders_usd": amount(usd.get("openOrders")),
            "observed_at_utc": iso_utc(utc_now()),
        }

    def order_snapshots(self, order_ids: list[str]) -> dict[str, Any]:
        """Read authoritative exchange state for previously submitted orders.

        Each order_id is looked up independently: one stale/purged/rate-
        limited order_id must not prevent every other order_id in the same
        batch from being reconciled. A failed lookup is reported in
        ``unavailable_order_ids`` rather than raising, so a caller
        reconciling many pending rows in one batch (e.g. the daily
        unattended settle cycle) can still make progress on the rest.

        ``not_found_order_ids`` is the subset of those the exchange answered with a genuine not-found
        (HTTP 404, or a 4xx other than 429 whose body carries gRPC code 5). A 429, a 5xx or a
        timeout is an outage, not evidence the order is gone, so callers that give up on an id
        (abandoning a cancel) must test this list, never ``unavailable_order_ids``.
        """
        missing = [name for name in (KEY_ID_ENV, SECRET_KEY_ENV) if not self.environ.get(name)]
        if missing:
            raise ExecutionGateError(f"REFUSED: {', '.join(missing)} is not set.")
        orders = []
        unavailable: list[str] = []
        not_found: list[str] = []
        for order_id in dict.fromkeys(str(value) for value in order_ids if value):
            try:
                response = self._request("GET", f"/v1/order/{order_id}")
            except ExecutionGateError as error:
                unavailable.append(order_id)
                if _is_exchange_order_missing(error):
                    not_found.append(order_id)
                continue
            order = response.get("order") or response
            if not isinstance(order, dict):
                continue
            orders.append(
                {
                    "order_id": str(order.get("id") or order_id),
                    "order_state": order.get("state"),
                    "market_slug": order.get("marketSlug"),
                    "cum_quantity": order.get("cumQuantity"),
                    "leaves_quantity": order.get("leavesQuantity"),
                    "tif": order.get("tif") or order.get("timeInForce"),
                    "good_till_time": order.get("goodTillTime"),
                }
            )
        return {
            "status": "live",
            "orders": orders,
            "unavailable_order_ids": unavailable,
            "not_found_order_ids": not_found,
            "observed_at_utc": iso_utc(utc_now()),
        }

    def open_orders(self, slugs: list[str]) -> list[dict[str, Any]]:
        """Open orders for ``slugs`` (GET /v1/orders/open, repeated ``slugs=``; not paginated). Read only."""
        missing = [name for name in (KEY_ID_ENV, SECRET_KEY_ENV) if not self.environ.get(name)]
        if missing:
            raise ExecutionGateError(f"REFUSED: {', '.join(missing)} is not set.")
        query = "&".join(f"slugs={slug}" for slug in dict.fromkeys(str(s) for s in slugs if s))
        response = self._request("GET", f"/v1/orders/open?{query}", None)
        orders = response.get("orders")
        return [order for order in orders if isinstance(order, dict)] if isinstance(orders, list) else []

    def preview_order(self, request_body: dict[str, Any], user_command: bool) -> dict[str, Any]:
        """POST /v1/order/preview once, for the operator's optional GTD format probe (D-07).

        The buyer never calls this. The docs call it a preview "before submission" but never state
        that it places nothing, so it requires an explicit user command and is never retried: an
        ambiguous outcome raises ``OrderSubmitUnknownError``.
        """
        if not user_command:
            raise ExecutionGateError("REFUSED: an order preview requires an explicit user command.")
        missing = [name for name in (KEY_ID_ENV, SECRET_KEY_ENV) if not self.environ.get(name)]
        if missing:
            raise ExecutionGateError(f"REFUSED: {', '.join(missing)} is not set.")
        path = "/v1/order/preview"
        market_slug = str(request_body.get("marketSlug") or "")
        try:
            response = httpx.request(
                "POST",
                f"{API_HOST}{path}",
                headers=self._auth_headers("POST", path),
                json={"request": request_body},
                timeout=15,
            )
        except _CONNECT_PHASE_ERRORS as error:
            raise ExecutionGateError(
                f"REFUSED: could not connect ({type(error).__name__}); nothing was sent."
            ) from error
        except httpx.HTTPError as error:
            raise OrderSubmitUnknownError(
                f"preview outcome unknown ({type(error).__name__})",
                idempotency_key="",
                market_slug=market_slug,
                leg="preview",
            ) from error
        if 400 <= response.status_code < 500:
            raise ExecutionGateError(
                f"REFUSED by Polymarket US ({response.status_code}): {response.text[:500]}",
                status_code=response.status_code,
            )
        try:
            output = response.json()
        except ValueError:
            output = None
        if response.status_code >= 300 or not isinstance(output, dict):
            raise OrderSubmitUnknownError(
                f"preview outcome unknown (HTTP {response.status_code})",
                idempotency_key="",
                market_slug=market_slug,
                leg="preview",
                detail=response.text[:500],
            )
        return output

    # ---------------------------------------------------------------- cancel

    def cancel(
        self,
        order_id: str,
        user_command: bool,
        market_slug: str | None = None,
        stop_before: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Cancel one order by id. Without ``market_slug`` an extra GET looks the slug up first, so one
        cancel can be two exchange calls behind a caller's single deadline check: ``stop_before`` is
        checked again between them and, once it fires, the POST is not sent (CancelDeferredError)."""
        if not user_command:
            raise ExecutionGateError("REFUSED: cancellation also requires an explicit user command.")
        missing = [name for name in (KEY_ID_ENV, SECRET_KEY_ENV) if not self.environ.get(name)]
        if missing:
            raise ExecutionGateError(f"REFUSED: {', '.join(missing)} is not set.")
        payload: dict[str, Any] = {}
        if market_slug:
            payload["marketSlug"] = market_slug
        else:
            with suppress(httpx.HTTPError, KeyError, TypeError, ValueError, OSError, ExecutionGateError):
                order_info = self._request("GET", f"/v1/order/{order_id}").get("order", {})
                if order_info.get("marketSlug"):
                    payload["marketSlug"] = order_info["marketSlug"]
            if stop_before is not None and stop_before():
                raise CancelDeferredError(f"REFUSED: run deadline passed before cancelling {order_id}.")
        response = self._request("POST", f"/v1/order/{order_id}/cancel", payload)
        try:
            self.audit.append("order_cancelled", order_id, {"raw_response": str(response)[:500]})
        except _AUDIT_ERRORS as error:
            # The cancel already went out; raising would report it as failed and invite a retry.
            logger.error("order %s was cancelled but its order_cancelled audit failed: %s", order_id, error)
            return {
                "status": "cancelled",
                "order_id": order_id,
                "audit_error": f"{type(error).__name__}: {error}",
            }
        return {"status": "cancelled", "order_id": order_id}
