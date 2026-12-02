"""Manual, bounded, read-only checks of the Polymarket US markets WebSocket against REST /book.

    python scripts/polymarket_ws_compare.py --snapshot        # WS books vs REST /book for a sample
    python scripts/polymarket_ws_compare.py --quiet           # how old transactTime is on quiet markets
    python scripts/polymarket_ws_compare.py --watch 120       # rates, gaps, one forced drop and recovery

Writes only JSON reports under --out-dir. Places no orders and touches neither the
snapshot store nor any ledger. The gateway's per-IP request limit is shared with
the live jobs, so every gateway call is spaced at least 1.5s apart and the first
429 ends all REST traffic for the run. Never schedule this script.
"""

from __future__ import annotations

import argparse
import json
import math
import socket as socketlib
import statistics
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_prediction.data_sources import polymarket_us_ws as ws
from model_prediction.data_sources.polymarket_us import LEAGUE_SLUGS, _best_level
from model_prediction.domain import iso_utc, parse_utc, utc_now
from model_prediction.runtime_paths import load_dotenv_into_environ

GATEWAY = "https://gateway.polymarket.us"
DEFAULT_OUT_DIR = "E:/MP/outputs/polymarket_us_api/ws_compare"
MIN_REST_SPACING = 1.5
MAX_DETAIL_CALLS = 12
MAX_WATCH_SECONDS = 600
IN_PROGRESS_WINDOW = timedelta(hours=3)
QUIET_HORIZON = timedelta(days=3)


class RateLimited(RuntimeError):
    pass


class Gateway:
    """Spaced, non-retrying public gateway reads; the first 429 closes the gate."""

    def __init__(self, spacing: float) -> None:
        self.spacing = max(spacing, MIN_REST_SPACING)
        self.client = httpx.Client(base_url=GATEWAY, timeout=20)
        self.last = -math.inf
        self.calls = 0
        self.rate_limited = False

    def get(self, path: str, params: dict[str, Any] | None = None) -> httpx.Response:
        if self.rate_limited:
            raise RateLimited("REST already stopped by a 429")
        time.sleep(max(0.0, self.last + self.spacing - time.monotonic()))
        self.calls += 1
        try:
            response = self.client.get(path, params=params)
        finally:
            self.last = time.monotonic()
        if response.status_code == 429:
            self.rate_limited = True
            raise RateLimited(f"429 on call {self.calls}")
        response.raise_for_status()
        return response


# ------------------------------------------------------------- market selection


def _quoted(market: dict[str, Any]) -> bool:
    return bool(
        market.get("slug")
        and market.get("active")
        and not market.get("closed")
        and market.get("bestBidQuote")
        and market.get("bestAskQuote")
    )


def _distance_from_even(market: dict[str, Any]) -> float:
    try:
        return abs(float(market["bestAskQuote"]["value"]) - 0.5)
    except (KeyError, TypeError, ValueError):
        return 1.0


def _league_events(gateway: Gateway, leagues: list[str]) -> list[tuple[datetime, str, dict[str, Any]]]:
    events = []
    for league in leagues:
        payload = gateway.get(
            f"/v2/leagues/{LEAGUE_SLUGS[league]}/events",
            {"limit": 500, "offset": 0, "section": "general", "type": "sport"},
        ).json()
        for event in payload.get("events", []):
            if event.get("startTime") and event.get("slug"):
                events.append((parse_utc(event["startTime"]), league, event))
    return sorted(events, key=lambda item: item[0])


def soon_markets(gateway: Gateway, leagues: list[str], count: int) -> tuple[list[str], list[dict]]:
    """Quoted markets of the games starting soonest (or under way), near-even lines first."""
    cutoff = utc_now() - IN_PROGRESS_WINDOW
    slugs: list[str] = []
    games: list[dict] = []
    detail_calls = 0
    for start, league, event in _league_events(gateway, leagues):
        if start < cutoff:
            continue
        if len(slugs) >= count or detail_calls >= MAX_DETAIL_CALLS:
            break
        detail_calls += 1
        detail = gateway.get(f"/v1/events/slug/{event['slug']}").json()["event"]
        markets = sorted(filter(_quoted, detail.get("markets", [])), key=_distance_from_even)
        if markets:
            slugs += [market["slug"] for market in markets]
            games.append(
                {
                    "league": league,
                    "event": event["slug"],
                    "start_utc": iso_utc(start),
                    "markets": len(markets),
                }
            )
    return list(dict.fromkeys(slugs))[:count], games


def quiet_markets(gateway: Gateway, leagues: list[str], count: int) -> tuple[list[str], list[dict]]:
    """Quoted markets of the games furthest away: the ones least likely to be trading now."""
    horizon = utc_now() + QUIET_HORIZON
    slugs: list[str] = []
    games: list[dict] = []
    for start, league, event in reversed(_league_events(gateway, leagues)):
        if start < horizon or len(slugs) >= count:
            continue
        markets = [market["slug"] for market in event.get("markets", []) if _quoted(market)]
        if markets:
            slugs += markets
            games.append(
                {
                    "league": league,
                    "event": event["slug"],
                    "start_utc": iso_utc(start),
                    "markets": len(markets),
                }
            )
    if not slugs:
        listing = gateway.get(
            "/v1/markets", {"limit": 500, "active": "true", "closed": "false", "categories": "sports"}
        ).json()
        slugs = [market["slug"] for market in listing.get("markets", []) if _quoted(market)]
        games.append({"source": "/v1/markets fallback", "markets": len(slugs)})
    return list(dict.fromkeys(slugs))[:count], games


# ------------------------------------------------------------------ book helpers


def top_of_book(book: dict[str, Any]) -> dict[str, float | None]:
    bid, bid_size = _best_level(book, "bids", best=max)
    ask, ask_size = _best_level(book, "offers", best=min)
    return {"bid": bid, "bid_size": bid_size, "ask": ask, "ask_size": ask_size}


def depth(book: dict[str, Any]) -> list[list[tuple[str, str]]]:
    """Both sides as sorted (price, size) pairs; never raises, because ``--watch`` reads unvalidated books."""
    sides = []
    for side in ("bids", "offers"):
        pairs = []
        for level in book.get(side) or []:
            try:
                pairs.append((f"{float(level['px']['value']):.6f}", f"{float(level['qty']):.6f}"))
            except (KeyError, TypeError, ValueError):
                pairs.append(("unparseable", repr(level)[:80]))
        sides.append(sorted(pairs))
    return sides


def age_seconds(observed_at: datetime, transact_time: Any) -> float | None:
    """Receipt minus transactTime. Negative means the host clock is behind the exchange's."""
    try:
        return (observed_at - parse_utc(transact_time)).total_seconds()
    except (TypeError, ValueError):
        return None


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "min": round(ordered[0], 3),
        "median": round(statistics.median(ordered), 3),
        "p90": round(ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))], 3),
        "max": round(ordered[-1], 3),
        "negative": sum(1 for value in ordered if value < 0),
    }


# -------------------------------------------------------------- one-shot + REST


class Stream:
    """A live subscription read on its own thread, keeping every full book with its receipt time."""

    def __init__(self, slugs: list[str]) -> None:
        self.socket = ws.open_markets_socket(ws.default_auth_headers(), 10.0)
        self.history: dict[str, list[tuple[datetime, dict[str, Any]]]] = {slug: [] for slug in slugs}
        self.error: str | None = None
        self.stop = threading.Event()
        for message in ws.subscribe_messages(slugs, "compare"):
            self.socket.send(message)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        while not self.stop.is_set():
            try:
                raw = self.socket.recv(timeout=0.25)
            except TimeoutError:
                continue
            except Exception as exc:  # noqa: BLE001
                self.error = type(exc).__name__
                return
            observed_at = utc_now()
            body = (ws.decode_message(raw) or {}).get("marketData")
            if body and body.get("marketSlug") in self.history:
                self.history[body["marketSlug"]].append((observed_at, body))

    def close(self) -> None:
        self.stop.set()
        self.thread.join(2.0)
        ws._close_quietly(self.socket)


def judge(
    rest: dict[str, Any], received_at: datetime, states: list[tuple[datetime, dict[str, Any]]]
) -> dict[str, Any]:
    """Compare one REST book with the socket's history for that market.

    Equal transactTime means both describe the same exchange state, so they must
    agree. A transactTime the socket never showed means the two reads saw
    different states (movement, or a stale CDN copy); that is reported, not scored.
    """
    row: dict[str, Any] = {"rest_top": top_of_book(rest), "rest_transact_time": rest.get("transactTime")}
    if not states:
        return {**row, "verdict": "no_ws_book"}
    before = [body for observed_at, body in states if observed_at <= received_at]
    latest = before[-1] if before else states[0][1]
    same = [body for _, body in states if body.get("transactTime") == rest.get("transactTime")]
    chosen = same[-1] if same else latest
    row |= {
        "ws_top": top_of_book(chosen),
        "ws_transact_time": chosen.get("transactTime"),
        "ws_latest_transact_time_at_rest_receipt": latest.get("transactTime"),
        "ws_messages": len(states),
        "top_equal": top_of_book(chosen) == top_of_book(rest),
        "depth_equal": depth(chosen) == depth(rest),
        "state_equal": chosen.get("state") == rest.get("state"),
    }
    if same:
        row["verdict"] = "same_transact_time_match" if row["depth_equal"] else "same_transact_time_MISMATCH"
    else:
        row["verdict"] = "transact_time_differs"
        try:
            gap = parse_utc(rest["transactTime"]) - parse_utc(latest["transactTime"])
            row["rest_minus_ws_transact_seconds"] = round(gap.total_seconds(), 3)
        except (KeyError, TypeError, ValueError):
            row["rest_minus_ws_transact_seconds"] = None
    return row


def compare_with_rest(gateway: Gateway, sample: list[str]) -> dict[str, Any]:
    try:
        stream = Stream(sample)
    except Exception as exc:  # noqa: BLE001 - the class name only: never header or error text
        return {"sample_requested": len(sample), "rest_books": 0, "stream_error": type(exc).__name__}
    fetched: list[tuple[str, datetime, httpx.Response]] = []
    errors: list[str] = []
    try:
        time.sleep(1.0)
        for slug in sample:
            try:
                response = gateway.get(f"/v1/markets/{slug}/book")
            except RateLimited as exc:
                errors.append(f"stopped: {exc}")
                break
            except httpx.HTTPError as exc:
                errors.append(f"{slug}: {type(exc).__name__}")
                continue
            fetched.append((slug, utc_now(), response))
        time.sleep(1.5)  # let the socket deliver any state REST saw first
    finally:
        stream.close()
    rows = []
    for slug, received_at, response in fetched:
        try:
            rest = response.json()["marketData"]
        except (KeyError, ValueError) as exc:
            errors.append(f"{slug}: {type(exc).__name__}")
            continue
        rows.append(
            {
                "slug": slug,
                "rest_received_utc": iso_utc(received_at),
                "rest_age_seconds": age_seconds(received_at, rest.get("transactTime")),
                "rest_cache_headers": {
                    name: response.headers.get(name)
                    for name in ("age", "cache-control", "cf-cache-status")
                    if response.headers.get(name) is not None
                },
                "rest_keys": sorted(rest),
                **judge(rest, received_at, stream.history[slug]),
            }
        )
    return {
        "sample_requested": len(sample),
        "rest_books": len(rows),
        "verdicts": dict(Counter(row["verdict"] for row in rows)),
        "top_equal": sum(1 for row in rows if row.get("top_equal")),
        "stream_error": stream.error,
        "errors": errors,
        "rows": rows,
    }


def snapshot_summary(result: ws.WsBookResult, requested: list[str]) -> dict[str, Any]:
    quotes = list(result.books.values())
    receipts = sorted(quote.observed_at_utc for quote in quotes)
    return {
        "requested": len(requested),
        "books": len(quotes),
        "omitted": dict(Counter(result.omitted.values())),
        "failure": result.failure,
        "connection_errors": list(result.connection_errors),
        "connections": result.connections,
        "elapsed_seconds": round(result.elapsed_seconds, 3),
        "receipt_spread_seconds": (receipts[-1] - receipts[0]).total_seconds() if receipts else None,
        "ignored": result.ignored,
        "book_keys": dict(Counter(",".join(sorted(quote.book)) for quote in quotes)),
        "transact_age_seconds": distribution(
            [
                age
                for quote in quotes
                if (age := age_seconds(quote.observed_at_utc, quote.book["transactTime"])) is not None
            ]
        ),
    }


def snapshot_rows(result: ws.WsBookResult) -> list[dict[str, Any]]:
    return [
        {
            "slug": slug,
            "observed_at_utc": iso_utc(quote.observed_at_utc),
            "transact_time": quote.book["transactTime"],
            "age_seconds": age_seconds(quote.observed_at_utc, quote.book["transactTime"]),
            "top": top_of_book(quote.book),
        }
        for slug, quote in result.books.items()
    ]


def check_snapshot(gateway: Gateway, args: argparse.Namespace) -> dict[str, Any]:
    slugs, games = soon_markets(gateway, args.leagues, args.markets)
    result = ws.fetch_ws_books(slugs, deadline_seconds=args.deadline)
    # Spread the REST sample across the whole request, not just its first game.
    available = [slug for slug in slugs if slug in result.books]
    sample = available[:: max(1, len(available) // max(1, args.sample))][: args.sample]
    return {
        "games": games,
        "snapshot": snapshot_summary(result, slugs),
        "omitted": result.omitted,
        "rest_comparison": compare_with_rest(gateway, sample) if sample else None,
        "books": snapshot_rows(result),
    }


def check_quiet(gateway: Gateway, args: argparse.Namespace) -> dict[str, Any]:
    slugs, games = quiet_markets(gateway, args.quiet_leagues, args.markets)
    result = ws.fetch_ws_books(slugs, deadline_seconds=args.deadline)
    rows = sorted(snapshot_rows(result), key=lambda row: row["age_seconds"], reverse=True)
    ages = [row["age_seconds"] for row in rows]
    sample = [row["slug"] for row in rows[: args.sample]]
    return {
        "games": games,
        "snapshot": snapshot_summary(result, slugs),
        "older_than": {f"{limit}s": sum(1 for age in ages if age > limit) for limit in (5, 60, 600, 3600)},
        "omitted": result.omitted,
        "rest_comparison": compare_with_rest(gateway, sample) if sample else None,
        "books": rows,
    }


# ------------------------------------------------------------------------ watch


def listen(connection: Any, slugs: list[str], until: float, drop_at: float | None) -> dict[str, Any]:
    """Subscribe and read until ``until``; at ``drop_at`` cut the TCP socket from under the client.

    Times are time.monotonic() values. Byte counts are decoded message payload,
    not wire bytes (the link may negotiate compression).
    """
    for message in ws.subscribe_messages(slugs, "watch"):
        connection.send(message)
    subscribed = time.monotonic()
    kinds: Counter[str] = Counter()
    updates: Counter[str] = Counter()
    first_book: dict[str, float] = {}
    previous: dict[str, tuple[datetime | None, list]] = {}
    initial_levels: dict[str, int] = {}
    level_ratios: list[float] = []
    lags: list[float] = []
    states: Counter[str] = Counter()
    payload_bytes = regressions = repeats = depth_unchanged = 0
    gaps: list[float] = []
    last = subscribed
    dropped: float | None = None
    end_reason = "window_elapsed"
    while (now := time.monotonic()) < until:
        if drop_at is not None and dropped is None and now >= drop_at:
            dropped = now
            connection.socket.shutdown(socketlib.SHUT_RDWR)
        next_event = drop_at if drop_at is not None and dropped is None else until
        try:
            raw = connection.recv(timeout=max(0.01, next_event - now))
        except TimeoutError:
            continue
        except Exception as exc:  # noqa: BLE001
            end_reason = f"{'forced' if dropped else 'unplanned'}_drop:{type(exc).__name__}"
            break
        arrived, observed_at = time.monotonic(), utc_now()
        gaps.append(arrived - last)
        last = arrived
        payload_bytes += len(raw.encode() if isinstance(raw, str) else raw)
        message = ws.decode_message(raw) or {}
        body = message.get("marketData")
        if not body:
            kinds["heartbeat" if "heartbeat" in message else "other"] += 1
            if "heartbeat" not in message and kinds["other"] <= 3:
                print("other message:", str(raw)[:300])
            continue
        kinds["market_data"] += 1
        slug = body.get("marketSlug")
        states[str(body.get("state"))] += 1
        try:
            transacted = parse_utc(body["transactTime"])
        except (KeyError, TypeError, ValueError):
            transacted = None
        book = depth(body)
        levels = len(book[0]) + len(book[1])
        if slug not in first_book:
            first_book[slug] = arrived - subscribed
            initial_levels[slug] = levels
        else:
            updates[slug] += 1
            before, before_book = previous[slug]
            if transacted and before:
                regressions += transacted < before
                repeats += transacted == before
            depth_unchanged += book == before_book
            if initial_levels[slug]:
                level_ratios.append(levels / initial_levels[slug])
            if transacted:
                lags.append((observed_at - transacted).total_seconds())
        previous[slug] = (transacted, book)
    ended = time.monotonic()
    listened = ended - subscribed
    return {
        "listened_seconds": round(listened, 2),
        "end_reason": end_reason,
        "drop_detect_seconds": round(ended - dropped, 3) if dropped else None,
        "ended_monotonic": ended,
        "dropped_monotonic": dropped,
        "subscribed_monotonic": subscribed,
        "messages": sum(kinds.values()),
        "kinds": dict(kinds),
        "payload_bytes": payload_bytes,
        "messages_per_second": round(sum(kinds.values()) / listened, 2) if listened else None,
        "updates_after_first_book": sum(updates.values()),
        "updates_per_second": round(sum(updates.values()) / listened, 2) if listened else None,
        "markets_heard": len(first_book),
        "last_first_book_seconds": round(max(first_book.values()), 3) if first_book else None,
        "markets_with_updates": len(updates),
        "busiest": updates.most_common(5),
        "gap_seconds": distribution(gaps),
        "gaps_over_5s": sum(1 for gap in gaps if gap > 5),
        "update_lag_seconds": distribution(lags),
        "update_levels_vs_first_book": distribution(level_ratios),
        "transact_time_regressions": regressions,
        "updates_repeating_transact_time": repeats,
        "updates_with_unchanged_depth": depth_unchanged,
        "states": dict(states),
        "heard": sorted(first_book),
        "first_book_seconds": first_book,
    }


def check_watch(gateway: Gateway, args: argparse.Namespace) -> dict[str, Any]:
    seconds = min(args.watch, MAX_WATCH_SECONDS)
    slugs, games = soon_markets(gateway, args.leagues, args.markets)
    if not slugs:
        return {"error": "no markets selected", "games": games}
    started = time.monotonic()
    deadline = started + seconds
    connections: list[dict[str, Any]] = []
    recovery: dict[str, Any] | None = None
    for number in (1, 2):
        opening = time.monotonic()
        try:
            connection = ws.open_markets_socket(ws.default_auth_headers(), 10.0)
        except Exception as exc:  # noqa: BLE001
            connections.append({"error": type(exc).__name__})
            break
        open_seconds = time.monotonic() - opening
        extensions = connection.response.headers.get("Sec-WebSocket-Extensions")
        try:
            stats = listen(connection, slugs, deadline, started + seconds / 2 if number == 1 else None)
        except Exception as exc:  # noqa: BLE001 - keep what the earlier connection measured
            connections.append({"error": type(exc).__name__})
            break
        finally:
            ws._close_quietly(connection)
        stats |= {"open_seconds": round(open_seconds, 3), "negotiated_extensions": extensions}
        connections.append(stats)
        if stats["end_reason"] == "window_elapsed":
            break
    if len(connections) == 2 and "heard" in connections[1]:
        first, second = connections
        lost_at = first["dropped_monotonic"] or first["ended_monotonic"]
        resubscribed = second["subscribed_monotonic"]
        again = [second["first_book_seconds"].get(slug) for slug in first["heard"]]
        missing = sum(1 for wait in again if wait is None)
        waits = [wait for wait in again if wait is not None]
        recovery = {
            "cause": first["end_reason"],
            "drop_to_resubscribed_seconds": round(resubscribed - lost_at, 3),
            "drop_to_first_book_seconds": (round(resubscribed - lost_at + min(waits), 3) if waits else None),
            "drop_to_all_books_again_seconds": (
                round(resubscribed - lost_at + max(waits), 3) if waits and not missing else None
            ),
            "markets_before_drop": len(first["heard"]),
            "markets_not_recovered": missing,
        }
    for stats in connections:
        for key in (
            "heard",
            "first_book_seconds",
            "ended_monotonic",
            "dropped_monotonic",
            "subscribed_monotonic",
        ):
            stats.pop(key, None)
    return {"games": games, "markets_requested": len(slugs), "connections": connections, "recovery": recovery}


# ------------------------------------------------------------------------- main


def _leagues(text: str) -> list[str]:
    leagues = [item.strip().upper() for item in text.split(",") if item.strip()]
    unknown = [league for league in leagues if league not in LEAGUE_SLUGS]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown leagues: {unknown}")
    return leagues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--snapshot", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--watch", type=float, metavar="SECONDS")
    parser.add_argument("--markets", type=int, default=200, help="markets per check (default 200)")
    parser.add_argument("--sample", type=int, default=12, help="REST /book comparisons per check")
    parser.add_argument("--rest-spacing", type=float, default=MIN_REST_SPACING)
    parser.add_argument("--deadline", type=float, default=8.0, help="one-shot deadline in seconds")
    parser.add_argument("--leagues", type=_leagues, default=_leagues("NBA,NCAAB"))
    parser.add_argument("--quiet-leagues", type=_leagues, default=_leagues("NFL,NCAAF,NBA,NCAAB"))
    parser.add_argument(
        "--env-file", type=Path, help="extra KEY=VALUE file holding the Polymarket credentials"
    )
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    args = parser.parse_args(argv)
    checks = [
        (name, function)
        for name, function, wanted in (
            ("snapshot", check_snapshot, args.snapshot),
            ("quiet", check_quiet, args.quiet),
            ("watch", check_watch, args.watch),
        )
        if wanted
    ]
    if not checks:
        parser.error("choose at least one of --snapshot, --quiet, --watch SECONDS")
    if args.env_file:
        load_dotenv_into_environ(args.env_file)
    try:
        ws.default_auth_headers()  # before spending any of the shared gateway limit
    except Exception as exc:  # noqa: BLE001 - the class name only: never header or key text
        print(f"credentials unavailable ({type(exc).__name__}); nothing was requested")
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gateway = Gateway(args.rest_spacing)
    status = 0
    for name, function in checks:
        started = utc_now()
        try:
            report = function(gateway, args)
        except RateLimited as exc:
            report, status = {"error": f"RateLimited: {exc}"}, 1
        except Exception as exc:  # noqa: BLE001 - one failed check must not stop the others
            report, status = {"error": type(exc).__name__}, 1
        if report.get("snapshot", {}).get("failure"):
            status = 1
        if any("error" in connection for connection in report.get("connections", [])):
            status = 1
        report = {
            "check": name,
            "started_utc": iso_utc(started),
            "finished_utc": iso_utc(utc_now()),
            "gateway_calls_so_far": gateway.calls,
            "rate_limited": gateway.rate_limited,
            **report,
        }
        path = args.out_dir / f"{name}_{started:%Y%m%dT%H%M%SZ}.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        brief = {key: value for key, value in report.items() if key not in ("books", "omitted")}
        if len(brief.get("games", [])) > 5:
            brief["games"] = [*brief["games"][:5], f"... {len(report['games'])} in the report file"]
        if brief.get("rest_comparison"):
            brief["rest_comparison"] = {k: v for k, v in brief["rest_comparison"].items() if k != "rows"}
        print(json.dumps(brief, indent=1))
        print(f"report: {path}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
