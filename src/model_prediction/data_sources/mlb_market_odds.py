from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from ..domain import League, iso_utc, parse_utc, utc_now
from ..entities import EntityRegistry, EntityResolutionError
from ..pricing import implied_probability
from .espn import ESPNClient, parse_pregame_and_closing_markets
from .polymarket_us import PolymarketUSClient, probability_to_american


class MarketUnavailableError(ValueError):
    pass


@dataclass(frozen=True)
class MarketSideQuote:
    selection: str
    line: float | None
    american_odds: int
    decision_probability: float
    midpoint_probability: float | None = None
    market_slug: str | None = None
    polymarket_side: str | None = None


@dataclass(frozen=True)
class MLBGameOdds:
    event_id: str
    event_start_utc: str
    away_team: str
    home_team: str
    provider: str
    observed_at_utc: str
    markets: dict[str, dict[str, MarketSideQuote]]
    raw_response: dict[str, Any]
    snapshot_hash: str
    snapshot_archive_path: str | None = None
    snapshot_record_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_CLOSING_PROVIDERS = {"polymarket_us", "espn_market_consensus"}


class MarketOddsSnapshotStore:
    """Append-only raw market snapshots used for decisions and defensible closes."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        # (file signature, {event_id: byte offsets of its closing-provider lines}); see ``_closing_offsets``.
        self._closing_index: tuple[tuple[int, int, int], dict[Any, list[int]]] | None = None

    def append(self, snapshot: MLBGameOdds | dict[str, Any]) -> MLBGameOdds | dict[str, Any]:
        bound: MLBGameOdds | dict[str, Any]
        if isinstance(snapshot, MLBGameOdds):
            bound = replace(
                snapshot,
                snapshot_archive_path=str(self.path.resolve()),
                snapshot_record_id=snapshot.snapshot_hash,
            )
            payload = bound.as_dict()
        else:
            payload = dict(snapshot)
            payload["snapshot_archive_path"] = str(self.path.resolve())
            payload["snapshot_record_id"] = payload.get("snapshot_hash")
            bound = payload
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
        return bound

    def closing_quote(
        self,
        event_id: str,
        event_start_utc: str,
        market_type: str,
        selection: str,
    ) -> dict[str, Any] | None:
        if not self.path.exists():
            return None
        event_start = parse_utc(event_start_utc)
        candidates: list[tuple[datetime, dict[str, Any]]] = []
        offsets = self._closing_offsets()
        if offsets is not None:
            # Only this event's lines are parsed, in file order, with the same per-line steps as the full
            # scan below. A read that fails for any reason falls through to that scan, which raises what it
            # always raised.
            try:
                with self.path.open("rb") as handle:
                    for offset in offsets.get(event_id, ()):
                        handle.seek(offset)
                        item = json.loads(handle.readline().decode("utf-8"))
                        observed = parse_utc(item["observed_at_utc"])
                        if observed > event_start:
                            continue
                        quote = item.get("markets", {}).get(market_type, {}).get(selection)
                        if quote is not None:
                            candidates.append((observed, quote))
                return max(candidates, key=lambda item: item[0])[1] if candidates else None
            except Exception:  # noqa: BLE001 - the uncached scan decides what is raised
                candidates = []
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                if item.get("event_id") != event_id or item.get("provider") not in _CLOSING_PROVIDERS:
                    continue
                observed = parse_utc(item["observed_at_utc"])
                if observed > event_start:
                    continue
                quote = item.get("markets", {}).get(market_type, {}).get(selection)
                if quote is not None:
                    candidates.append((observed, quote))
        return max(candidates, key=lambda item: item[0])[1] if candidates else None

    def _closing_offsets(self) -> dict[Any, list[int]] | None:
        """Byte offsets of every closing-provider line, by event id, built by one pass over the file.

        Settlement asked ``closing_quote`` once per graded pick and each call parsed the whole file (1.3 s
        for the 50 MB MLB file, whatever the event). The index lives on this store instance only (a settle
        pass makes one per ledger), is rebuilt whenever the file's (mtime, size, inode) changes, and holds
        offsets, not parsed lines. ``None`` means "scan the file yourself": any line the index cannot read
        exactly as the scan would (malformed JSON, a non-object line, a lone carriage return, undecodable
        bytes) leaves the index unbuilt so the scan raises its usual error.
        """
        try:
            stat = self.path.stat()
        except OSError:
            return None
        signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        cached = self._closing_index
        if cached is not None and cached[0] == signature:
            return cached[1]
        index: dict[Any, list[int]] = {}
        try:
            with self.path.open("rb") as handle:
                position = 0
                for raw in handle:
                    start, position = position, position + len(raw)
                    if b"\r" in raw.rstrip(b"\r\n"):
                        return None
                    line = raw.decode("utf-8")
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    if item.get("provider") in _CLOSING_PROVIDERS:
                        index.setdefault(item.get("event_id"), []).append(start)
        except Exception:  # noqa: BLE001 - see docstring
            return None
        after = self.path.stat()
        if (after.st_mtime_ns, after.st_size, after.st_ino) != signature:
            return None  # the file moved under the pass: do not keep an index of a mixed read
        self._closing_index = (signature, index)
        return index

    def decision_quote(
        self,
        event_id: str,
        decision_at_utc: str | datetime,
        market_type: str,
        selection: str,
        *,
        provider: str | None = None,
        maximum_age: timedelta | None = timedelta(minutes=30),
    ) -> dict[str, Any] | None:
        """Return the latest authenticated quote known by decision time.

        This is intentionally different from :meth:`closing_quote`: a close
        observed after a forecast cannot be substituted for the forecast's
        entry price. Invalid hashes, future observations, and mismatched
        providers fail closed. Callers may pass ``maximum_age=None`` only for
        an explicitly stale-tolerant benchmark; the quote must still have
        been observed by decision time and before the event started.
        """
        if not self.path.exists():
            return None
        decision_at = decision_at_utc if isinstance(decision_at_utc, datetime) else parse_utc(decision_at_utc)
        candidates: list[tuple[datetime, dict[str, Any], dict[str, Any]]] = []
        with self.path.open(encoding="utf-8") as handle:
            for raw_line in handle:
                if not raw_line.strip():
                    continue
                item = json.loads(raw_line)
                if item.get("event_id") != event_id:
                    continue
                if provider is not None and item.get("provider") != provider:
                    continue
                observed = parse_utc(item["observed_at_utc"])
                if observed > decision_at or (
                    maximum_age is not None and decision_at - observed > maximum_age
                ):
                    continue
                event_start = parse_utc(item["event_start_utc"])
                if observed > event_start:
                    continue
                snapshot_hash = str(item.get("snapshot_hash") or "")
                if (
                    not snapshot_hash
                    or item.get("snapshot_record_id") != snapshot_hash
                    or item.get("snapshot_archive_path") != str(self.path.resolve())
                    or canonical_mlb_market_snapshot_hash(item) != snapshot_hash
                ):
                    continue
                quote = item.get("markets", {}).get(market_type, {}).get(selection)
                if not isinstance(quote, dict):
                    continue
                candidates.append((observed, item, quote))
        if not candidates:
            return None
        observed, snapshot, quote = max(candidates, key=lambda candidate: candidate[0])
        return {"observed_at_utc": iso_utc(observed), "snapshot": snapshot, "quote": quote}


class MLBMarketOddsFeed:
    """Polymarket executable-ask feed with a keyless ESPN pickcenter fallback.

    The Odds API/DraftKings fallback was removed 2026-09-02: THE_ODDS_API_KEY
    had been 401 for 30+ days (see docs/SYSTEM_DEFECTS_AND_GAPS_AUDIT.md),
    so this path silently produced a load error on every single MLB game,
    every day, for a month. ESPN's own pickcenter odds (already parsed by
    `parse_pregame_and_closing_markets`, used for historical market ingest)
    require no key, no quota, and are resolved per-event by `event_id` --
    no day-batch fetch or team-name matching needed.
    """

    def __init__(
        self,
        registry: EntityRegistry,
        snapshot_store: MarketOddsSnapshotStore,
        polymarket: PolymarketUSClient | None = None,
        espn: ESPNClient | None = None,
        observed_at: datetime | None = None,
    ) -> None:
        self.registry = registry
        self.snapshot_store = snapshot_store
        self.polymarket = polymarket or PolymarketUSClient()
        self.espn = espn or ESPNClient()
        self.observed_at = observed_at or utc_now()
        self._polymarket_events: list[dict[str, Any]] | None = None
        self._load_errors: list[str] = []

    def load(self, game_date: str) -> None:
        parsed_date = date.fromisoformat(game_date)
        try:
            self._polymarket_events = self.polymarket.slate("MLB", parsed_date)
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            self._polymarket_events = []
            self._load_errors.append(f"polymarket_us:{type(error).__name__}")

    def for_game(
        self,
        event_id: str,
        event_start_utc: str,
        away_team: str,
        home_team: str,
    ) -> MLBGameOdds:
        if self._polymarket_events is None:
            raise RuntimeError("market odds feed must be loaded once before resolving games")
        errors = list(self._load_errors)
        polymarket_event = self._match_event(self._polymarket_events, away_team, home_team)
        if polymarket_event is not None:
            try:
                snapshot = self._from_polymarket(
                    event_id,
                    event_start_utc,
                    away_team,
                    home_team,
                    polymarket_event,
                )
                return self.snapshot_store.append(snapshot)  # type: ignore[return-value]
            except (httpx.HTTPError, KeyError, StopIteration, TypeError, ValueError) as error:
                errors.append(f"polymarket_us_exact_bbo:{type(error).__name__}")
        try:
            snapshot = self._from_espn_market(event_id, event_start_utc, away_team, home_team)
            return self.snapshot_store.append(snapshot)  # type: ignore[return-value]
        except (httpx.HTTPError, KeyError, TypeError, ValueError, MarketUnavailableError) as error:
            errors.append(f"espn_market:{type(error).__name__}")
        detail = ",".join(errors) if errors else "no_matching_event"
        raise MarketUnavailableError(f"NO_CALL_MARKET_UNAVAILABLE ({detail})")

    def _match_event(
        self,
        events: list[dict[str, Any]],
        away_team: str,
        home_team: str,
    ) -> dict[str, Any] | None:
        target = self._canonical_pair(away_team, home_team)
        for event in events:
            try:
                pair = self._polymarket_pair(event)
                if pair == target:
                    return event
            except (EntityResolutionError, KeyError, StopIteration, TypeError, ValueError):
                continue
        return None

    def _canonical_pair(self, away_team: str, home_team: str) -> tuple[str, str]:
        return (
            self.registry.resolve(League.MLB, away_team).canonical_team_id,
            self.registry.resolve(League.MLB, home_team).canonical_team_id,
        )

    def _polymarket_pair(self, event: dict[str, Any]) -> tuple[str, str]:
        market = _select_full_game_market(event, "moneyline")
        if market is None:
            raise StopIteration("no full-game moneyline market")
        by_selection = {side["selection"]: side for side in market["sides"]}
        return self._canonical_pair(by_selection["away"]["team"], by_selection["home"]["team"])

    def _from_polymarket(
        self,
        event_id: str,
        event_start_utc: str,
        away_team: str,
        home_team: str,
        event: dict[str, Any],
    ) -> MLBGameOdds:
        markets: dict[str, dict[str, MarketSideQuote]] = {}
        raw_books: dict[str, Any] = {}
        for market_type, expected_sides in (
            ("moneyline", ("away", "home")),
            ("spread", ("away", "home")),
            ("total", ("over", "under")),
        ):
            market = _select_full_game_market(event, market_type)
            if market is None:
                continue  # market type not available for this event — skip gracefully
            snapshot = self.polymarket.snapshot(market["market_slug"], self.observed_at)
            raw_books[market_type] = snapshot
            normalized: dict[str, MarketSideQuote] = {}
            for side in market["sides"]:
                selection = self._polymarket_selection(side, away_team, home_team, market_type)
                if selection not in expected_sides:
                    continue
                book_side = "long" if side["is_long"] else "short"
                # Decision price is the EXECUTABLE ASK for the selected side — never
                # the midpoint. You cannot execute at midpoint; pricing there
                # overstates every edge by ~half the spread. Midpoint is kept as a
                # reference column only.
                ask = snapshot[book_side].get("ask")
                if ask is None:
                    raise MarketUnavailableError("exact Polymarket BBO ask unavailable")
                midpoint = snapshot[book_side].get("midpoint")
                normalized[selection] = MarketSideQuote(
                    selection=selection,
                    line=None if market_type == "moneyline" else float(side["line"]),
                    american_odds=probability_to_american(float(ask)),
                    decision_probability=float(ask),
                    midpoint_probability=None if midpoint is None else float(midpoint),
                    market_slug=market["market_slug"],
                    polymarket_side=book_side,
                )
            if set(normalized) != set(expected_sides):
                raise MarketUnavailableError(f"incomplete Polymarket {market_type} BBO")
            _validate_lines(market_type, normalized)
            markets[market_type] = normalized
        return _snapshot(
            event_id,
            event_start_utc,
            away_team,
            home_team,
            "polymarket_us",
            self.observed_at,
            markets,
            {"event": event, "books": raw_books},
        )

    def _polymarket_selection(
        self,
        side: dict[str, Any],
        away_team: str,
        home_team: str,
        market_type: str,
    ) -> str:
        selection = str(side["selection"]).casefold()
        if market_type == "total":
            return selection
        if selection in {"away", "home"}:
            return selection
        side_team = self.registry.resolve(League.MLB, str(side["team"])).canonical_team_id
        away_id, home_id = self._canonical_pair(away_team, home_team)
        return "away" if side_team == away_id else "home" if side_team == home_id else selection

    def _from_espn_market(
        self,
        event_id: str,
        event_start_utc: str,
        away_team: str,
        home_team: str,
    ) -> MLBGameOdds:
        """Fetch ESPN's own pickcenter consensus odds directly by event_id.

        No day-batch fetch or team-name matching needed -- `event_id` is
        already ESPN's own id (threaded through from `build_mlb_slate`).
        """
        summary = self.espn.summary("MLB", event_id)
        parsed = parse_pregame_and_closing_markets(summary)
        if not parsed:
            raise MarketUnavailableError("espn_market_no_pickcenter")
        markets: dict[str, dict[str, MarketSideQuote]] = {}
        moneyline = parsed.get("moneyline") or {}
        if _espn_side_complete(moneyline, "away", "home", needs_line=False):
            markets["moneyline"] = {
                side: MarketSideQuote(
                    selection=side,
                    line=None,
                    american_odds=int(moneyline[side]["decision_odds"]),
                    decision_probability=implied_probability(int(moneyline[side]["decision_odds"])),
                )
                for side in ("away", "home")
            }
        spread = parsed.get("spread") or {}
        if _espn_side_complete(spread, "away", "home", needs_line=True):
            markets["spread"] = {
                side: MarketSideQuote(
                    selection=side,
                    line=float(spread[side]["decision_line"]),
                    american_odds=int(spread[side]["decision_odds"]),
                    decision_probability=implied_probability(int(spread[side]["decision_odds"])),
                )
                for side in ("away", "home")
            }
        total = parsed.get("total") or {}
        if _espn_side_complete(total, "over", "under", needs_line=True):
            markets["total"] = {
                side: MarketSideQuote(
                    selection=side,
                    line=float(total[side]["decision_line"]),
                    american_odds=int(total[side]["decision_odds"]),
                    decision_probability=implied_probability(int(total[side]["decision_odds"])),
                )
                for side in ("over", "under")
            }
        if not markets:
            raise MarketUnavailableError("espn_market_no_usable_sides")
        for market_type, sides in markets.items():
            _validate_lines(market_type, sides)
        return _snapshot(
            event_id,
            event_start_utc,
            away_team,
            home_team,
            "espn_market_consensus",
            self.observed_at,
            markets,
            {"pickcenter": parsed},
        )


def _espn_side_complete(market: dict[str, Any], side_a: str, side_b: str, *, needs_line: bool) -> bool:
    for side in (side_a, side_b):
        entry = market.get(side) or {}
        if entry.get("decision_odds") is None:
            return False
        if needs_line and entry.get("decision_line") is None:
            return False
    return True


# Slug fragments that mark partial-game or derivative contracts. A Polymarket
# MLB event lists MANY totals/spreads (first-5-innings "f5" lines, alternate
# lines); grabbing the first one silently priced an F5 total 2.5 as a
# full-game market. Only full-game main lines may become decision prices.
_PARTIAL_GAME_MARKERS = (
    "-f5-",
    "-f3-",
    "-f7-",
    "-1st-",
    "-h1-",
    "-h2-",
    "-1h-",
    "-2h-",
    "-tt-",
    "-tt1h-",
    "-tt2h-",
)


# Single-inning totals ("tsc-mlb-cws-hou-2026-09-29-i4-0pt5", captured from the 2026-09-29
# postseason on) are typed "total" and trade near 50%, so "most balanced" could pick one.
_SINGLE_INNING_SLUG = re.compile(r"-i\d+-")


def _is_full_game_market(market: dict[str, Any]) -> bool:
    slug = str(market.get("market_slug") or "").casefold()
    return (
        bool(slug)
        and not any(marker in slug for marker in _PARTIAL_GAME_MARKERS)
        and not _SINGLE_INNING_SLUG.search(slug)
    )


def _market_balance(market: dict[str, Any]) -> float:
    """Distance of the market's de-vigged midpoint from 50/50.

    The exchange's MAIN line is the one set closest to a coin flip; alternate
    lines (total 2.5 on a full game, run line -2.5) price far from 0.5. Uses
    the indicative slate quotes, which exist before any BBO call.
    """
    prices = []
    for side in market.get("sides", []):
        value = side.get("price_probability")
        if value is not None and 0 < float(value) < 1:
            prices.append(float(value))
    if len(prices) < 2:
        return 0.5  # unknown: rank behind any market with two quotes
    midpoint = (prices[0] + (1 - prices[1])) / 2
    return abs(midpoint - 0.5)


def _select_full_game_market(event: dict[str, Any], market_type: str) -> dict[str, Any] | None:
    """The full-game MAIN market of a type: partial-game slugs excluded,
    then the most balanced line wins (moneyline is unique per game)."""
    candidates = [
        market
        for market in event.get("markets", [])
        if market.get("market_type") == market_type and _is_full_game_market(market)
    ]
    if not candidates:
        return None
    if market_type == "moneyline" or len(candidates) == 1:
        return candidates[0]
    return min(candidates, key=_market_balance)


def _validate_lines(market_type: str, sides: dict[str, MarketSideQuote]) -> None:
    expected = {"away", "home"} if market_type != "total" else {"over", "under"}
    if set(sides) != expected:
        raise MarketUnavailableError(f"incomplete {market_type} market")
    if market_type == "spread":
        if sides["away"].line is None or sides["home"].line is None:
            raise MarketUnavailableError("spread lines unavailable")
        if abs(sides["away"].line + sides["home"].line) > 1e-9:
            raise MarketUnavailableError("spread lines are not opposites")
    if market_type == "total" and (sides["over"].line is None or sides["under"].line != sides["over"].line):
        raise MarketUnavailableError("total lines are unavailable or incoherent")


def _snapshot(
    event_id: str,
    event_start_utc: str,
    away_team: str,
    home_team: str,
    provider: str,
    observed_at: datetime,
    markets: dict[str, dict[str, MarketSideQuote]],
    raw_response: dict[str, Any],
) -> MLBGameOdds:
    canonical = {
        "event_id": event_id,
        "event_start_utc": event_start_utc,
        "away_team": away_team,
        "home_team": home_team,
        "provider": provider,
        "observed_at_utc": iso_utc(observed_at),
        "markets": {
            market: {side: asdict(quote) for side, quote in quotes.items()}
            for market, quotes in markets.items()
        },
        "raw_response": raw_response,
    }
    digest = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return MLBGameOdds(
        event_id=event_id,
        event_start_utc=event_start_utc,
        away_team=away_team,
        home_team=home_team,
        provider=provider,
        observed_at_utc=iso_utc(observed_at),
        markets=markets,
        raw_response=raw_response,
        snapshot_hash=digest,
    )


def canonical_mlb_market_snapshot_hash(raw: dict[str, Any]) -> str:
    """Recompute the exact semantic digest written by :func:`_snapshot`."""
    canonical = {
        key: raw.get(key)
        for key in (
            "event_id",
            "event_start_utc",
            "away_team",
            "home_team",
            "provider",
            "observed_at_utc",
            "markets",
            "raw_response",
        )
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_verified_mlb_market_snapshot(
    *,
    archive_path: str | Path | None,
    record_id: str | None,
    approved_roots: tuple[Path, ...],
    expected_snapshot_hash: str | None,
    event_id: str,
    observed_at_utc: str,
    provider: str,
    market_type: str,
    selection: str,
    line: float | None,
    american_odds: int,
) -> dict[str, Any]:
    """Load and authenticate one archived decision-time market record."""
    if not archive_path or not record_id or not expected_snapshot_hash:
        raise ValueError("market snapshot archive locator and record identity are required")
    path = Path(archive_path).resolve()
    roots = tuple(root.resolve() for root in approved_roots)
    if not any(path == root or root in path.parents for root in roots):
        raise ValueError("market snapshot archive path is outside approved roots")
    if not path.is_file():
        raise ValueError("market snapshot archive is missing")
    matches: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            if not raw_line.strip():
                continue
            try:
                item = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError("market snapshot archive contains invalid JSON") from exc
            if not isinstance(item, dict):
                raise TypeError("market snapshot archive record must be an object")
            if item.get("snapshot_record_id") == record_id:
                matches.append(item)
    if len(matches) != 1:
        raise ValueError("market snapshot record identity is missing or ambiguous")
    item = matches[0]
    recomputed = canonical_mlb_market_snapshot_hash(item)
    if not (
        record_id == expected_snapshot_hash
        and item.get("snapshot_hash") == expected_snapshot_hash
        and recomputed == expected_snapshot_hash
        and item.get("snapshot_archive_path") == str(path)
    ):
        raise ValueError("market snapshot archive hash binding mismatch")
    if (
        item.get("event_id") != event_id
        or item.get("observed_at_utc") != observed_at_utc
        or item.get("provider") != provider
    ):
        raise ValueError("market snapshot event or quote identity mismatch")
    quote = item.get("markets", {}).get(market_type, {}).get(selection)
    if not isinstance(quote, dict):
        raise TypeError("market snapshot selected quote is missing or invalid type")
    archived_line = quote.get("line")
    if (
        quote.get("selection") != selection
        or archived_line != line
        or quote.get("american_odds") != american_odds
    ):
        raise ValueError("market snapshot selected quote identity mismatch")
    return item
