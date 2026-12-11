"""Misc command helpers.

Mechanical extraction from the former cli.py monolith (DD-6 split, stage
4). Polymarket slate capture, daily-summary machinery, ledger helpers,
chain verification, and team bans. The logger is defined HERE for the
same BLE001-exemption reason as the other cli modules.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date, datetime, timedelta
from datetime import time as clock_time
from pathlib import Path
from typing import Any

import httpx

from ..auto_buyer_chores import chore_done_since, mark_chore_done
from ..backtester import walk_forward_backtest
from ..bans import TeamBanList
from ..champion_challenger import (
    FrozenProductionStore,
    ProductionRegistry,
    compare_champion_vs_challenger,
)
from ..config import (
    PROJECT_ROOT,
    audit_path,
    entity_registry_path,
    is_sport_daily_enabled,
    ledger_path,
    polymarket_snapshot_path,
    unit_policy,
)
from ..data_sources.espn import ESPNClient
from ..data_sources.espn_wnba_injuries import capture_espn_event_injuries
from ..data_sources.kalshi import DEFERRED_MESSAGE as KALSHI_DEFERRED_MESSAGE
from ..data_sources.polymarket_execute import (
    ExecutionGateError,
    OrderSubmitUnknownError,
    OrderTicket,
    PolymarketExecutor,
)
from ..data_sources.polymarket_us import (
    POLYMARKET_SPORT_LEAGUES,
    PolymarketSnapshotStore,
    PolymarketUSClient,
    capture_slate_snapshots,
    probability_to_american,
    refresh_contract_snapshots,
)
from ..data_sources.polymarket_us_ws import fetch_ws_books
from ..data_sources.wnba_injuries import capture_latest_report
from ..domain import (
    EASTERN,
    EVENT_STARTED_ERROR,
    League,
    MarketType,
    ModelOrigin,
    PickRequest,
    is_qualified_row,
    is_research_row,
    legacy_record_type,
    parse_utc,
    utc_now,
)
from ..eligibility import evaluate_eligibility
from ..esports import TITLE_SPECS, backfill_esports, forecast_esports_slate, validate_all_esports_baselines
from ..features.base import FeatureStore
from ..ingest import Ingestor
from ..international_baseball import (
    LEAGUE_SPECS as INTERNATIONAL_BASEBALL_LEAGUE_SPECS,
)
from ..international_baseball import (
    backfill_international_baseball,
    forecast_international_baseball_slate,
    validate_all_international_baseball_baselines,
)
from ..ledger import LEDGER_SCHEMA_VERSION
from ..main_ledgers import MultiSportPickLedger
from ..mlb_baseline_refresh import refresh_if_due
from ..models import MODEL_SPECS
from ..models.market_residual import MarketResidualModel, ResidualTrainingRow
from ..models.registry import model_spec
from ..portfolio.manual_buy_guard import make_manual_buy_check
from ..runtime_paths import RuntimePaths, rolling_models_root
from ..total_score import validate_all_total_score_models
from ..units import edge_scaled_units
from ..validation import run_validation_audit, write_production_artifacts
from .state import ESPN_SPORTS, SPORTS

logger = logging.getLogger("model_prediction.cli")


def _ahead_keep_slugs(config: dict, league: str) -> frozenset[str]:
    """Lines of open picks on a later date, which the ahead captures would otherwise prune. Fail-soft."""
    try:
        return _capture_keep_slugs(Path(ledger_path(config)).parent, [league])
    except Exception:  # losing the safeguard must not stop the capture
        logger.warning("open-pick slug lookup failed for the %s ahead capture", league, exc_info=True)
        return frozenset()


# Eastern clock times after which one full capture of the week-ahead dates 2 to 7 days out is due, when the
# daily job asks for the cadence: the first run after 07:00 and the first after 15:00. Tomorrow's games, and
# every date holding a game with an open pick, are still captured on every run. A run costs about 200 s of
# the serialized Polymarket chain, nearly all of it on far dates, and a far line moves slowly.
NFL_WEEK_AHEAD_FAR_SLOTS_ET = (clock_time(7, 0), clock_time(15, 0))
NFL_WEEK_AHEAD_FAR_CHORE = "nfl_week_ahead_far_capture"
_NFL_FAR_FIRST_OFFSET = 2  # offset 1 (tomorrow) is always captured


def _latest_far_slot_start(now: datetime) -> datetime:
    """Start of the most recent far-capture slot at or before ``now`` (Eastern wall clock)."""
    today = now.astimezone(EASTERN).date()
    starts = [
        datetime.combine(today + timedelta(days=shift), slot, tzinfo=EASTERN)
        for shift in (-1, 0)
        for slot in NFL_WEEK_AHEAD_FAR_SLOTS_ET
    ]
    return max(start for start in starts if start <= now)


def _open_nfl_pick_dates(config: dict, *, ledgers_db: Path | None = None) -> set[str] | None:
    """Eastern game dates of every open NFL row in any ledger tier, or None when they cannot be read.

    None is not "no open picks": the caller then captures every date, so a lookup that fails (xlsx
    authority, a locked or missing database, a row without a parsable start) can only cost time.
    """
    try:
        if ledgers_db is None:
            from ..main_ledgers import ledger_authority

            if ledger_authority() != "sqlite":
                return None
            ledgers_db = RuntimePaths.resolve(repo_root=Path(ledger_path(config)).parent.parent).ledgers_db
        from ..pretip_close_capture import ALL_LEDGER_TIERS, open_pick_start_times

        return {
            parse_utc(start).astimezone(EASTERN).date().isoformat()
            for start in open_pick_start_times(ledgers_db, "nfl", ALL_LEDGER_TIERS)
        }
    except Exception:  # losing the lookup must not stop the capture
        logger.warning("open NFL pick date lookup failed; capturing every week-ahead date", exc_info=True)
        return None


def capture_nfl_polymarket_week_ahead(
    config: dict,
    start_date: str,
    *,
    days: int = 7,
    client: Any | None = None,
    capture_fn: Any | None = None,
    snapshot_root: Path | None = None,
    far_cadence: bool = False,
    now: datetime | None = None,
    open_dates_fn: Callable[[dict], set[str] | None] | None = None,
) -> dict[str, Any]:
    """Snapshot Polymarket NFL books for every game in the next `days` dates.

    The main slate capture prices only today's games, so until 2026-11-12 every NFL
    quote in the archive was a game-day quote: no opener, no intra-week history, and a
    "closing" snapshot identical to the decision quote (CLV was zero by construction).
    Dates are filed under each game's own Eastern date, the same layout the forecast
    and settlement readers already use. Fail-soft per date.

    With ``far_cadence`` the dates 2 or more days out are captured only once per slot of
    ``NFL_WEEK_AHEAD_FAR_SLOTS_ET`` (marked under the snapshot root after a capture with no
    errors), plus any date holding a game with an open pick, on every run. Tomorrow is always
    captured. Without it every date is captured, as before.
    """
    poly = client or PolymarketUSClient(max_attempts=2)
    capture = capture_fn or capture_slate_snapshots
    root = snapshot_root if snapshot_root is not None else _capture_snapshot_root(config)
    first = date.fromisoformat(start_date)
    capture_now = now if now is not None else utc_now()
    # The slot mark follows the wall clock, so a rerun for another day must not read or write it.
    if far_cadence and first != capture_now.astimezone(EASTERN).date():
        far_cadence = False
    far_due = True
    open_dates: set[str] = set()
    if far_cadence:
        slot_start = _latest_far_slot_start(capture_now)
        far_due = not chore_done_since(root, NFL_WEEK_AHEAD_FAR_CHORE, slot_start, now=capture_now)
        if not far_due:
            try:
                found = (open_dates_fn or _open_nfl_pick_dates)(config)
            except Exception:  # noqa: BLE001 -- an unreadable answer means "capture every date"
                found = None
            if found is None:
                far_due = True
            else:
                open_dates = found
    skipped_far: list[str] = []
    rate_limited: list[str] = []
    per_date: dict[str, Any] = {}
    errors: dict[str, str] = {}
    # Offset 0 is the main slate capture's job; start at tomorrow.
    for offset in range(1, max(2, days + 1)):
        game_date = (first + timedelta(days=offset)).isoformat()
        if offset >= _NFL_FAR_FIRST_OFFSET and not far_due and game_date not in open_dates:
            skipped_far.append(game_date)
            continue
        try:
            events = poly.slate("NFL", date.fromisoformat(game_date), "America/New_York")
        except httpx.HTTPError as exc:
            errors[game_date] = str(exc)[:200]
            continue
        if not events:
            continue
        try:
            result = capture(
                poly,
                {"NFL": events},
                root,
                game_date,
                horizon_hours=None,
                ladder_keep=2,
                ladder_leagues=frozenset({"NFL"}),
                ladder_keep_slugs=_ahead_keep_slugs(config, "NFL"),
                # REST /book alone cost about 230 s here on 2026-12-07: the gateway throttled it.
                ws_book_fetcher=_capture_ws_fetcher(),
            )
        except Exception as exc:  # noqa: BLE001 -- one date must not stop the rest of the week
            errors[game_date] = f"{type(exc).__name__}: {exc}"[:200]
            continue
        per_date[game_date] = {
            "events": len(events),
            "captured": result.get("captured") if isinstance(result, dict) else None,
        }
        if isinstance(result, dict):
            ws_keys = ("ws_requested", "ws_captured", "ws_failure", "ws_elapsed_seconds")
            per_date[game_date].update({key: result[key] for key in ws_keys if key in result})
        # A capture that gave up its queue after repeated 429s still returns normally, with books missing.
        if isinstance(result, dict) and result.get("source_rate_limited"):
            rate_limited.append(game_date)
    if far_cadence and far_due and not errors and not rate_limited:
        mark_chore_done(root, NFL_WEEK_AHEAD_FAR_CHORE, now=capture_now)
    return {
        "status": "ok" if not errors else ("partial" if per_date else "error"),
        "start_date": start_date,
        "days": days,
        "dates": per_date,
        "errors": errors,
        "far_dates_skipped": skipped_far,
        "rate_limited_dates": rate_limited,
    }


# Wall-clock cap for the NCAAF day-ahead capture, slate fetches included. It runs
# inside the daily job's serialized Polymarket chain, which forecasting waits on, so
# it adds up to this much to the pre-forecast time of a run with day-ahead games.
NCAAF_DAY_AHEAD_MAX_SECONDS = 180.0
# Main rung only: a Saturday is ~115 events, and ML + 2 rungs per type is ~575 /book
# calls (~290 s at the 0.5 s pacer), past the budget. ML + 1 + 1 is ~345.
NCAAF_DAY_AHEAD_LADDER_KEEP = 1


def capture_ncaaf_polymarket_day_ahead(
    config: dict,
    start_date: str,
    *,
    days: int = 2,
    max_seconds: float = NCAAF_DAY_AHEAD_MAX_SECONDS,
    client: Any | None = None,
    capture_fn: Any | None = None,
    snapshot_root: Path | None = None,
    clock: Any = time.monotonic,
) -> dict[str, Any]:
    """Snapshot Polymarket NCAAF books for the next ``days`` Eastern dates (D+1, D+2).

    Until this, every NCAAF quote was taken on game day (the slate capture prices only
    today), so there was no opener and no line-movement series before kickoff day. Rows
    come from the same writer as the slate capture and are filed under each game's own
    Eastern date. ``build_cfb_slate`` never prices a decision off a row observed before
    00:00 ET of the decision's day, so for the scheduled game-day forecast these rows feed
    line movement and CLV only.

    One deadline covers every date, slate fetches included (a fetch already in flight
    can overrun it); a date reached after it is spent is skipped, not captured.
    """
    from datetime import timedelta

    deadline = clock() + max_seconds
    poly = client or PolymarketUSClient(max_attempts=2)
    capture = capture_fn or capture_slate_snapshots
    root = snapshot_root if snapshot_root is not None else _capture_snapshot_root(config)
    first = date.fromisoformat(start_date)
    per_date: dict[str, Any] = {}
    errors: dict[str, str] = {}
    skipped_after_budget: list[str] = []
    # Offset 0 is the main slate capture's job; start at tomorrow.
    for offset in range(1, max(2, days + 1)):
        game_date = (first + timedelta(days=offset)).isoformat()
        if deadline - clock() <= 0:
            skipped_after_budget.append(game_date)
            continue
        try:
            events = poly.slate("NCAAF", date.fromisoformat(game_date), "America/New_York")
        except httpx.HTTPError as exc:
            errors[game_date] = str(exc)[:200]
            continue
        if not events:
            continue
        remaining = deadline - clock()
        if remaining <= 0:
            skipped_after_budget.append(game_date)
            continue
        try:
            result = capture(
                poly,
                {"NCAAF": events},
                root,
                game_date,
                horizon_hours=None,
                ladder_keep={"NCAAF": NCAAF_DAY_AHEAD_LADDER_KEEP},
                ladder_leagues=frozenset({"NCAAF"}),
                priority_leagues=frozenset({"NCAAF"}),
                max_capture_seconds=remaining,
                ladder_keep_slugs=_ahead_keep_slugs(config, "NCAAF"),
            )
        except Exception as exc:  # noqa: BLE001 -- one date must not stop the next
            errors[game_date] = f"{type(exc).__name__}: {exc}"[:200]
            continue
        summary = result if isinstance(result, dict) else {}
        per_date[game_date] = {
            "events": len(events),
            "captured": summary.get("captured"),
            "skipped_after_time_budget": summary.get("skipped_after_time_budget"),
            "source_rate_limited": summary.get("source_rate_limited"),
        }
    return {
        "status": "ok" if not errors else ("partial" if per_date else "error"),
        "start_date": start_date,
        "days": days,
        "max_seconds": max_seconds,
        "dates": per_date,
        "errors": errors,
        "skipped_after_budget": skipped_after_budget,
    }


def _capture_snapshot_root(config: dict) -> Path:
    """Where capture writes quote archives: the runtime root the forecast readers use, not the checkout."""
    root = Path(ledger_path(config)).parent
    runtime = RuntimePaths.resolve()
    if root.resolve() == (runtime.repo_root / "data").resolve():
        root = runtime.runtime_root
    return root


def _capture_horizon_hours() -> float | None:
    """Hours ahead to price books for (env POLYMARKET_CAPTURE_HORIZON_HOURS, default 24).

    With 24h default horizon, Saturday and Sunday slates spanning noon to late night
    are captured in full rather than truncated by an early morning cycle.
    Zero, negative or invalid disables the filter.
    """
    try:
        hours = float(os.environ.get("POLYMARKET_CAPTURE_HORIZON_HOURS", "24"))
    except ValueError:
        return None
    return hours if hours > 0 else None


def _capture_ladder_keep() -> int | None:
    """Operator override for every ladder league's rung count (env POLYMARKET_CAPTURE_LADDER_KEEP).

    Unset by default (None), which leaves CAPTURE_LADDER_KEEP's per-league
    counts in force. Zero, negative or invalid is treated as unset.
    """
    try:
        keep = int(os.environ.get("POLYMARKET_CAPTURE_LADDER_KEEP", "0"))
    except ValueError:
        return None
    return keep if keep > 0 else None


# Spread/total alternates priced per event, per league. Pricing every alternate
# made one capture take 2.8 hours at the gateway's rate limit. Until 2026-11-14
# one integer was chosen first-match (NBA on the slate => 3 for every league),
# so NCAAB and NCAAF each priced 3 rungs and the queue outgrew the limit.
# NCAAF is 12, not 2: a one-game Sunday slate lists 41 spread and 25 total
# alternates, and keeping 2 per type left 5 contracts, so 62 went unpriced.
CAPTURE_LADDER_KEEP: dict[str, int] = {"NBA": 3, "NCAAF": 12, "NCAAB": 1, "NFL": 2}


def _capture_ladder_keep_by_league() -> dict[str, int]:
    override = _capture_ladder_keep()
    return {league: override or keep for league, keep in CAPTURE_LADDER_KEEP.items()}


def _capture_seconds(name: str, default: float) -> float | None:
    """A capture time budget in seconds from env ``name``; zero, negative or invalid disables it."""
    try:
        seconds = float(os.environ.get(name, str(default)))
    except ValueError:
        return None
    return seconds if seconds > 0 else None


def _capture_ws_fetcher() -> Callable[..., Any] | None:
    """The WebSocket book source of the slate and NFL week-ahead captures. On by default, with REST /book as the
    fallback; POLYMARKET_CAPTURE_WS=off, 0 or false returns None (REST only)."""
    if os.environ.get("POLYMARKET_CAPTURE_WS", "").strip().lower() in {"off", "0", "false"}:
        return None
    return fetch_ws_books


def _capture_priority_leagues(config: dict, leagues: Sequence[str]) -> frozenset[str]:
    """Leagues whose sport is in daily production scope, so their contracts are captured first.

    Read from config rather than hardcoded: a sport flipped back on with
    ``daily_forecast_enabled`` regains capture priority with no code change.
    A league without its own ``models`` entry (EPL, WNCAAB, ITF ...) is never
    in scope.
    """
    models = config.get("models") or {}
    return frozenset(
        league.upper()
        for league in leagues
        if isinstance(models.get(league.upper()), dict) and is_sport_daily_enabled(config, league)
    )


def _open_pick_slugs(data_root: Path, sport: str | None = None) -> frozenset[str]:
    """Market slugs of open Main/Flat picks, so ladder pruning never starves their CLV history.

    Fail-soft: a ledger read error only loses the safeguard, it must not stop capture.
    """
    from ..main_ledgers import existing_flat_ledgers, existing_main_ledgers, flat_ledger, main_ledger
    from .settle import _extract_market_slug

    slugs: set[str] = set()
    if sport is not None:
        target_ledgers = [main_ledger(data_root, sport), flat_ledger(data_root, sport)]
    else:
        target_ledgers = existing_main_ledgers(data_root) + existing_flat_ledgers(data_root)

    for open_ledger in target_ledgers:
        try:
            for row in open_ledger.rows({"status": "open"}):
                slug = _extract_market_slug(str(row.get("rationale", "")), row)
                if slug:
                    slugs.add(slug)
        except Exception:
            logger.warning(
                "open-pick slug lookup failed for %s", getattr(open_ledger, "sport", "ledger"), exc_info=True
            )
    return frozenset(slugs)


def _capture_keep_slugs(ledger_root: Path, leagues: Iterable[str]) -> frozenset[str]:
    """Open Main/Flat pick slugs of the leagues whose ladders get pruned.

    ``ledger_root`` is the checkout's data root, where the ledgers live: captured quotes go to the runtime
    root, and looking for ledger workbooks there found only NBA's, so NFL and college picks lost this
    safeguard. Under sqlite authority only the open rows are read, through the index.
    """
    from ..main_ledgers import ledger_authority
    from ..ncaaf_prekickoff_capture import ncaaf_contract_slug
    from ..pretip_close_capture import open_pick_slugs

    if ledger_authority() != "sqlite":
        return _open_pick_slugs(ledger_root, None)
    slugs: set[str] = set()
    for league in leagues:
        try:
            ledgers_db = RuntimePaths.resolve(repo_root=ledger_root.parent).ledgers_db
            found = open_pick_slugs(ledgers_db, league.lower(), ("main", "flat"))
            # an NCAAF moneyline row records the contract slug with the side on the end
            slugs |= {ncaaf_contract_slug(slug) for slug in found} if league == "NCAAF" else found
        except Exception:  # losing the safeguard must not stop the capture
            logger.warning("open-pick slug lookup failed for %s", league, exc_info=True)
    return frozenset(slugs)


def _polymarket_slate(args, config) -> dict:
    if args.provider == "kalshi":
        return {"provider": "kalshi", "status": "deferred", "note": KALSHI_DEFERRED_MESSAGE}
    client = PolymarketUSClient()
    game_date = date.fromisoformat(args.date)
    league_errors: dict[str, str] = {}
    if args.league:
        events = {args.league.upper(): client.slate(args.league, game_date, args.timezone)}
    elif args.all:
        events = {}
        # Every sport's leagues, flattened into one list and fetched through
        # ONE shared pool. Deliberately NOT "9 sports concurrently, each
        # calling sport_slate which itself fans its own leagues out
        # concurrently" -- that nests two pools sharing the same
        # PolymarketUSClient connection pool, and at peak (e.g. soccer's ~30
        # leagues alongside esports'/tennis'/etc.) pushes concurrent
        # in-flight requests well past what the gateway tolerates: measured
        # directly, request latency is flat around 0.6s per call up through
        # ~16 concurrent requests, then degrades to 3-5s per call (and
        # starts raising SSL EOF connection errors) at 24-32. One flat pool
        # capped at 16 keeps every fetch (30+ leagues) under that ceiling
        # instead of silently multiplying concurrency across nested pools.
        all_leagues = [(sport, league) for sport in SPORTS for league in POLYMARKET_SPORT_LEAGUES[sport]]

        def _fetch_league_slate(entry: tuple[str, str]) -> tuple[str, str, list[dict[str, Any]], str | None]:
            sport, league = entry
            try:
                return sport, league, client.slate(league, game_date, args.timezone), None
            except httpx.HTTPError as exc:
                return sport, league, [], str(exc)[:200]

        with ThreadPoolExecutor(max_workers=min(16, len(all_leagues))) as pool:
            for _sport, league, league_events, error in pool.map(_fetch_league_slate, all_leagues):
                events[league] = league_events
                if error is not None:
                    league_errors[league] = error
    elif args.sport:
        result = client.sport_slate(args.sport, game_date, args.timezone)
        events = result.events
        league_errors = result.errors
    else:
        raise ValueError("provide --sport, --league, or --all")
    # Keep a small balanced shortlist of spread/total alternates per event
    # while preserving every moneyline contract.
    ladder_keep = _capture_ladder_keep_by_league()
    snapshot_root = Path(ledger_path(config)).parent
    # Mirror snapshot_archives.snapshot_paths's read-side reroute: forecast.py
    # looks for captured quotes under the external runtime root once one is
    # configured, rerouting the checkout's legacy repo-local data/ path to it.
    # Without the same reroute here, capture silently wrote every BBO
    # snapshot to the repo-local data/odds/ tree while every forecast read
    # looked in the runtime root -- a write/read split-brain that made NBA
    # (and every other sport) report "missing quote" for games whose quotes
    # had, in fact, been captured, just to the wrong directory.
    _runtime_paths = RuntimePaths.resolve()
    if snapshot_root.resolve() == (_runtime_paths.repo_root / "data").resolve():
        snapshot_root = _runtime_paths.runtime_root
    bbo_capture: dict[str, Any] = (
        {"status": "disabled"}
        if getattr(args, "no_snapshot_bbo", False)
        else capture_slate_snapshots(
            PolymarketUSClient(base_url=client.base_url, client=client.client, max_attempts=2),
            events,
            snapshot_root,
            args.date,
            horizon_hours=_capture_horizon_hours(),
            ladder_keep=ladder_keep,
            ladder_leagues=frozenset(ladder_keep),
            ladder_keep_slugs=_capture_keep_slugs(Path(ledger_path(config)).parent, ladder_keep),
            priority_leagues=_capture_priority_leagues(config, list(events)),
            max_capture_seconds=_capture_seconds("POLYMARKET_CAPTURE_MAX_SECONDS", 600.0),
            # Kept to about a second: these quotes drive no forecast, and every extra REST second
            # spends the IP rate limit the 2-minute live buyer shares.
            secondary_max_seconds=_capture_seconds("POLYMARKET_CAPTURE_SECONDARY_SECONDS", 1.0),
            ws_book_fetcher=_capture_ws_fetcher(),
        )
    )
    missing_nba = bbo_capture.get("nba_missing_quote_event_ids", {})
    if missing_nba and any(missing_nba.values()):
        logger.warning("NBA pregame executable quote coverage incomplete: %s", missing_nba)
    event_count = sum(len(items) for items in events.values())
    listed = {league: items for league, items in events.items() if items}
    bare = [league for league, items in listed.items() if not any(event.get("markets") for event in items)]
    unusable: dict[str, Any] = {}
    if bare:
        drops = {league: getattr(client, "slate_drops", {}).get(league, {}) for league in bare}
        logger.warning(
            "Polymarket slate: no usable market in %d of %d leagues with events "
            "(dropped by league: %s; fetch errors: %s)",
            len(bare),
            len(listed),
            drops,
            league_errors,
        )
        if len(bare) == len(listed):
            # Listed games with nothing to quote is a failed capture, not a quiet day: it once reported ok.
            unusable = {"status": "error", "reason": "no_usable_market", "dropped_markets": drops}
    return {
        **unusable,
        "provider": "polymarket_us",
        "game_date": args.date,
        "timezone": args.timezone,
        "events_by_league": events,
        "event_count": event_count,
        "league_fetch_errors": league_errors,
        "prospective_bbo_capture": bbo_capture,
        "note": (
            "Public market discovery plus prospective executable-BBO storage. "
            "Event-list quotes remain indicative."
        ),
    }


def _research_models_dir() -> Path:
    """Rolling-first artifact directory for research retraining/forecast.

    The scheduled cycle retrains esports/KBO/NPB ratings artifacts every
    run; those live under the runtime root's models/ so the checked-in
    config/models copies stay frozen promoted artifacts. Readers fall
    back to the frozen copies until the first rolling copy exists.
    """
    rolling = rolling_models_root(PROJECT_ROOT)
    if rolling.is_dir() and any(rolling.iterdir()):
        return rolling
    return PROJECT_ROOT / "config" / "models"


def _rolling_models_write_dir() -> Path:
    """Where retraining WRITES rating artifacts: always the rolling root.

    Using _research_models_dir() as the write target made its frozen
    fallback permanent -- nothing ever created the rolling directory, so
    every daily run rewrote the git-tracked config/models/ artifacts
    (found 2026-11-12: cs2/dota2/lol/rainbow_six/valorant tiered-elo-v6 and
    kbo/npb tie-aware-elo-v2 modified on every cycle). Writes bootstrap the
    rolling directory; reads stay rolling-first via _research_models_dir().
    """
    rolling = rolling_models_root(PROJECT_ROOT)
    rolling.mkdir(parents=True, exist_ok=True)
    return rolling


def _eastern_date(value: str) -> str | None:
    """US-Eastern calendar date of a timezone-aware timestamp; None when it is missing or naive."""
    try:
        return parse_utc(value).astimezone(EASTERN).date().isoformat()
    except ValueError:
        return None


def _clear_today_open(
    ledger, date_str: str, by_event_date: bool = False, leagues: set[str] | None = None
) -> list[str]:
    """Supersede open picks for a date before re-forecasting, via the audited path.

    ``date_str`` is the run's US-Eastern date (run_daily.ps1 Get-NewYorkDate). A row
    matches when the ET calendar date of its created_at_utc equals it or, with
    by_event_date, the ET date of its event_start_utc does. Both are parsed
    timestamps, never raw UTC string prefixes: a pick written after 19:00/20:00 ET
    carries the next UTC date, so prefix matching never retired it and every later
    same-day run hit the ledger's duplicate key instead of re-pricing it (found
    2026-11-25: a 19:44 ET pick for a 23:30 ET tip kept its price through the
    21:00 ET run). A post-midnight-ET tip that an ESPN slate lists on the previous
    date is matched through its creation date by that slate's later runs; the next
    date's 00:30 run matches it by event date without re-forecasting it, and
    ``_restore_unreplaced`` reopens it. A missing or naive timestamp never matches.
    ``portfolio.auto_executor._daily_clear_retires`` mirrors this predicate.
    All retirements go through ``PickLedger.supersede_open_rows`` so they hold
    the ledger lock and append ``pick_superseded`` audit events. The replaced
    rows stay in the canonical store with status ``superseded`` (hidden from
    live reads), so only the latest pick per game is visible.

    leagues: when given (casefolded league names), only rows in those leagues
    are considered for removal. ``ledger`` here is frequently a
    MultiSportPickLedger spanning every sport that shares one Main/Flat file
    pair -- without this filter, re-forecasting a single sport (e.g.
    `forecast --sport tennis --log`) clears every OTHER sport's still-open
    today rows too, since they all live in the same underlying ledger, and
    only the requested sport gets regenerated afterward. Found 2026-08-03
    when a single-sport flat-forecast run silently wiped that day's real
    open MLB/WNBA/tennis Main picks.

    Only removes picks for games that HAVEN'T STARTED YET. Re-running the
    pipeline intraday is meant to refresh not-yet-started candidates with
    fresher data — a game that started between two runs is not a stale
    candidate to replace, it's a live/settling position. Without this guard,
    a later same-day run would clear its still-open row and never recreate
    it (the new forecast pass correctly excludes started games), silently
    losing the record of a pick that was made legitimately pregame.

    Passes allow_staked_removal=True on every call: this project is
    shadow-only (no real orders are ever placed from a forecast run — see
    POLICY.md), so a qualified, units > 0 row is never actual
    staked money on EITHER ledger. Without this, an MLB pick strong enough to
    independently clear real eligibility (not just the flat-mode diagnostic
    override) would get silently frozen forever — never replaced by any
    later re-forecast, on the main ledger exactly as much as on flat.
    """
    now = utc_now()
    to_remove = []
    for row in _open_rows(ledger):
        if leagues is not None and str(row.get("league", "")).casefold() not in leagues:
            continue
        created = str(row.get("created_at_utc", "") or "")
        event = str(row.get("event_start_utc", "") or "")
        if not (_eastern_date(created) == date_str or (by_event_date and _eastern_date(event) == date_str)):
            continue
        try:
            started = parse_utc(event) <= now
        except ValueError:
            started = True  # can't verify timing — preserve the original
        if started:
            continue
        to_remove.append(row["pick_id"])
    if not to_remove:
        return []
    if hasattr(ledger, "path") and ledger.path and Path(ledger.path).exists():
        try:
            import shutil

            target_path = Path(ledger.path)
            if target_path.is_dir():
                for f in target_path.iterdir():
                    if f.is_file() and not f.name.endswith(".pre_clear.bak"):
                        shutil.copy2(f, f.with_suffix(f.suffix + ".pre_clear.bak"))
            else:
                bak_path = target_path.with_suffix(target_path.suffix + ".pre_clear.bak")
                shutil.copy2(target_path, bak_path)
        except OSError:
            pass
    return ledger.supersede_open_rows(
        to_remove, reason=f"re-forecast replacement for {date_str}", allow_staked_removal=True
    )


def _open_rows(ledger: Any, leagues: Collection[str] | None = None) -> list[dict[str, str]]:
    """Open rows (optionally one league set), captured BEFORE a refresh retires them."""
    wanted = {str(name).casefold() for name in leagues} if leagues is not None else None
    # open_rows() is the open subset of rows() in the same order, without decoding the settled history
    # (about 27,000 Main and Flat rows for 82 open ones, read four times a daily run, 2026-12-07).
    read = getattr(ledger, "open_rows", ledger.rows)
    return [
        row
        for row in read()
        if row.get("status") == "open" and (wanted is None or str(row.get("league", "")).casefold() in wanted)
    ]


def _open_ncaab_rows(ledger: Any) -> list[dict[str, str]]:
    """Open NCAAB rows, captured BEFORE a refresh retires them (see restore below)."""
    return _open_rows(ledger, {"ncaab"})


def _restorable_open_rows(ledger: Any, config: dict[str, Any]) -> list[dict[str, str]]:
    """Open rows of every league the daily job still forecasts, plus NCAAB (always).

    "Enabled" means the league's own ``models.<LEAGUE>`` entry exists and
    ``is_sport_daily_enabled`` accepts it. A league with no entry of its own (sub-leagues such as
    NHL or DARTS_PDC) is not treated as enabled, and a switched-off sport's rows are left to the
    daily clear exactly as before. NCAAB stays unconditional: it was restored before this widened.
    """
    models = config.get("models") or {}
    enabled = {
        str(key).casefold()
        for key, value in models.items()
        if isinstance(value, dict) and is_sport_daily_enabled(config, str(key))
    }
    return _open_rows(ledger, enabled | {"ncaab"})


def _declined_slots(result: dict[str, Any] | None) -> list[tuple[str, ...]]:
    """(league, event_id, market_type[, model version to keep]) slots a result says a gate declined."""
    return [tuple(item) for item in (result or {}).get("declined_slots", ())]  # type: ignore[misc]


def _result_dicts(result: dict[str, Any], key: str) -> list[dict[str, Any]]:
    """The dict entries listed under ``key``; some tasks (darts) put a plain count there instead."""
    items = result.get(key)
    return [item for item in items if isinstance(item, dict)] if isinstance(items, (list, tuple)) else []


def _started_event_ids(result: dict[str, Any]) -> set[str]:
    """Events a task priced but rejected only because they had started by the time it logged them."""
    started: set[str] = set()
    for key in ("skipped", "errors"):
        for item in _result_dicts(result, key):
            if not item.get("event_id"):
                continue
            reason = str(item.get("reason", ""))
            # College football (and hockey, darts) name it; the rest carry PickRequest.validate's text.
            if reason == "event_started" or EVENT_STARTED_ERROR in reason:
                started.add(str(item["event_id"]))
    return started


def _evaluated_slots(
    results: dict[str, Any], prior: dict[str, list[dict[str, str]]]
) -> list[tuple[str, str, str]]:
    """Prior-row slots this run's forecast results show it evaluated, whatever it decided.

    Learned moneyline results carry ``candidates`` and the spread/total tasks carry
    ``priced_contracts``; each entry names an (event_id, market_type) the run looked at. A pick
    that was evaluated and not re-emitted was dropped by a gate, ban or no-call, and restoring
    the previous run's version would resurrect exactly what that decision removed. Only slots
    the run never evaluated (an errored task, a failed slate fetch, a vanished market) are left
    for restore. The league comes from the prior row, so no result-key-to-league table is needed.

    A priced event the same task then rejected as started was not decided either: the game
    kicked off between the pre-forecast clear and the log (three NCAAF games lost 2026-11-27),
    so its pregame pick has to come back.
    """
    evaluated: set[tuple[str, str]] = set()
    for result in results.values():
        if not isinstance(result, dict):
            continue
        started = _started_event_ids(result)
        for key in ("candidates", "priced_contracts"):
            for item in _result_dicts(result, key):
                if not (item.get("event_id") and item.get("market_type")):
                    continue
                if str(item["event_id"]) not in started:
                    evaluated.add((str(item["event_id"]), str(item["market_type"])))
    return [
        (row["league"], row["event_id"], row["market_type"])
        for rows in prior.values()
        for row in rows
        if (str(row["event_id"]), str(row["market_type"])) in evaluated
    ]


def _restore_unreplaced(
    ledgers: dict[str, Any],
    prior: dict[str, list[dict[str, str]]],
    declined: list[tuple[str, str, str]],
) -> dict[str, int]:
    """Reopen picks the refresh retired and did not replace, except declined/evaluated slots.

    Both the daily job and ``run_forecast`` clear every not-yet-started open row
    before re-forecasting. A pick whose market produced no new call (the model no
    longer favours it, the slate fetch failed, the sport task errored) would
    otherwise vanish: 24 flat NCAAB event-markets were lost this way because only
    ``run_forecast`` called restore and the scheduled daily path never did.
    """
    return {
        tier: len(ledger.restore_unreplaced_picks(prior.get(tier, []), exclude_slots=declined))
        for tier, ledger in ledgers.items()
    }


_restore_unreplaced_ncaab = _restore_unreplaced  # name kept for run_forecast and its tests


def _rollback_pre_clear(ledger: Any) -> bool:
    """Restore ledger file(s) from .pre_clear.bak snapshot(s)."""
    if not hasattr(ledger, "path") or not ledger.path:
        return False
    target_path = Path(ledger.path)
    if not target_path.exists():
        return False
    import shutil

    restored = False
    try:
        if target_path.is_dir():
            for f in target_path.iterdir():
                if f.is_file() and f.name.endswith(".pre_clear.bak"):
                    orig_name = f.name[: -len(".pre_clear.bak")]
                    orig_path = f.parent / orig_name
                    shutil.copy2(f, orig_path)
                    restored = True
        else:
            bak_path = target_path.with_suffix(target_path.suffix + ".pre_clear.bak")
            if bak_path.exists():
                shutil.copy2(bak_path, target_path)
                restored = True
    except OSError:
        pass
    return restored


@contextmanager
def transactional_ledger_scope(ledgers: Sequence[Any], date_str: str):
    """Context manager ensuring transactional rollback of open picks if an error occurs mid-forecast.

    If an uncaught exception is raised inside the block (e.g. during learned sport forecasting),
    all supplied ledgers are automatically restored from their pre-clear snapshots.
    """
    try:
        yield
    except Exception as exc:
        logging.getLogger("model_prediction.cli").error(
            "Forecasting aborted mid-flight for %s (%s); rolling back open ledger state from .pre_clear.bak",
            date_str,
            exc,
        )
        for l in ledgers:
            _rollback_pre_clear(l)
        raise


def _drift_check(settled_qualified: list, config: dict) -> dict:
    """Compare live settled hit rate against model holdout for each sport."""
    import json
    import math
    from collections import defaultdict

    by_sport: dict[str, dict[str, int]] = defaultdict(lambda: {"wins": 0, "losses": 0})
    for row in settled_qualified:
        sport = str(row.get("league") or row.get("sport") or "?").upper()
        if row.get("result") == "win":
            by_sport[sport]["wins"] += 1
        elif row.get("result") == "loss":
            by_sport[sport]["losses"] += 1

    drift = {}
    for sport_name, counts in by_sport.items():
        n = counts["wins"] + counts["losses"]
        if n < 10:
            drift[sport_name] = {"status": "insufficient_sample", "n": n}
            continue

        live_hr = counts["wins"] / n
        holdout_hr = None
        model_config = (config.get("models") or {}).get(sport_name, {})
        artifact_rel = model_config.get("production_artifact", "")
        if artifact_rel:
            model_path = PROJECT_ROOT / artifact_rel
            if model_path.exists():
                try:
                    artifact = json.loads(model_path.read_text())
                    holdout_hr = artifact.get("qualification", {}).get("hit_rate")
                except (json.JSONDecodeError, KeyError):
                    pass

        if holdout_hr is None:
            drift[sport_name] = {"status": "no_holdout_reference", "live_hr": round(live_hr, 4), "n": n}
            continue

        # 2-sigma check
        se = math.sqrt(holdout_hr * (1 - holdout_hr) / n)
        z = (live_hr - holdout_hr) / se if se > 0 else 0
        status = "drifting" if z < -2.0 else ("excelling" if z > 2.0 else "on_track")

        drift[sport_name] = {
            "status": status,
            "live_hr": round(live_hr, 4),
            "holdout_hr": round(holdout_hr, 4),
            "n": n,
            "z_score": round(z, 2),
        }

    return drift


def _summary(config, ledger) -> dict:
    rows = ledger.rows()
    today = utc_now().astimezone(EASTERN).date().isoformat()

    def _et_day(value: str) -> str:
        try:
            return parse_utc(value).astimezone(EASTERN).date().isoformat()
        except (KeyError, ValueError):
            return ""

    created_today = [row for row in rows if _et_day(row["created_at_utc"]) == today]
    settled_today = [row for row in rows if row["settled_at_utc"] and _et_day(row["settled_at_utc"]) == today]
    open_rows = [row for row in rows if row["status"] == "open"]
    settled_qualified = [row for row in rows if row["status"] == "settled" and is_qualified_row(row)]
    pnl = sum(float(row["pnl_units"] or 0) for row in settled_qualified)
    clv_values = [float(row["probability_clv"]) for row in rows if row["probability_clv"]]
    measured_edge_rows = [row for row in rows if row["model_version"].startswith("measured-edge")]
    measured_edge_settled = [row for row in measured_edge_rows if row["status"] == "settled"]
    return {
        "date_et": today,
        "picks_logged_today": len(created_today),
        "picks_settled_today": len(settled_today),
        "open_picks": len(open_rows),
        "open_units": round(
            sum(float(row["units"] or 0) for row in open_rows if is_qualified_row(row)),
            2,
        ),
        "qualified_pnl_units_all_time": round(pnl, 4),
        "mean_probability_clv": round(sum(clv_values) / len(clv_values), 6) if clv_values else None,
        "bankroll_reference_units": config["bankroll"]["reference_units"],
        "research_progress": {
            "measured_edge_forward_picks": len(measured_edge_rows),
            "measured_edge_settled": len(measured_edge_settled),
            "iteration_policy": "continuous",
            "promotion_requires": "versioned walk-forward ablation and locked holdout",
        },
        "model_drift": _drift_check(settled_qualified, config),
        "note": "Shadow research accounting only; no real-money authorization.",
    }


def _row_artifact_qualified(row: dict[str, str], config: dict) -> bool:
    """Whether a ledger row's backing model ARTIFACT is genuinely qualified,
    not just config-declared.

    ``config/model.yaml`` can set ``status: shadow_qualified`` with an
    explicit ``qualification_override`` for a league whose artifact itself
    never cleared holdout validation (e.g. MLB v6, 2026-07:
    ``qualification.meets_primary_holdout_metrics`` is false --
    "running live for observation" ahead of any real promotion decision).
    That's a legitimate, documented choice for shadow logging, but
    real-money execution (PolymarketExecutor.execute's ``artifact_qualified``
    gate) must not treat an override-only qualification as equivalent to a
    genuinely validated one.

    Two artifact schemas exist in this project (verified against real
    artifact files, not assumed): learned MLB/NBA/WNBA/NFL artifacts record
    ``qualification.meets_primary_holdout_metrics``; Elo-baseline artifacts
    (esports, KBO, NPB -- identifiable by ``k``+``ratings`` fields, the same
    shape check dashboard_server.py's ``_ml_cell`` uses) record a top-level
    ``qualified_for_betting`` instead. Neither schema has a top-level
    ``qualified`` field -- checking one that doesn't exist would silently
    return False for every artifact, including genuinely qualified ones.

    Fails closed (returns False) whenever the artifact can't be loaded or
    matched to the exact version this row was computed from -- an
    unverifiable claim of qualification is not qualification.
    """
    model_config = config.get("models", {}).get(str(row.get("league", "")).upper(), {})
    artifact_value = model_config.get("production_artifact")
    if not artifact_value:
        return False
    artifact_path = Path(artifact_value)
    if not artifact_path.is_absolute():
        artifact_path = PROJECT_ROOT / artifact_path
    if not artifact_path.exists():
        return False
    try:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    row_hash = str(row.get("model_artifact_hash") or "")
    if row_hash and row_hash != str(artifact.get("artifact_hash", "")):
        # The config's current production artifact isn't the exact version
        # this row was priced from (e.g. a newer artifact has since been
        # promoted) -- can't verify qualification against a version that no
        # longer matches, so refuse to claim it.
        return False
    if "k" in artifact and "ratings" in artifact:
        return bool(artifact.get("qualified_for_betting", False))
    return bool(artifact.get("qualification", {}).get("meets_primary_holdout_metrics", False))


def _verify_chain(events_path, ledger) -> dict:
    """Audit-chain link/hash verification plus ledger<->audit reconciliation."""
    import hashlib

    previous = "0" * 64
    lines = 0
    breaks: list[dict] = []
    created: set[str] = set()
    removed: set[str] = set()
    path = Path(events_path)
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                lines += 1
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    breaks.append({"line": number, "kind": "unparseable"})
                    continue
                if event.get("previous_hash") != previous:
                    breaks.append({"line": number, "kind": "broken_link"})
                canonical = {key: value for key, value in event.items() if key != "event_hash"}
                digest = hashlib.sha256(
                    json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
                ).hexdigest()
                if digest != event.get("event_hash"):
                    breaks.append({"line": number, "kind": "hash_mismatch"})
                previous = event.get("event_hash", previous)
                event_type = event.get("event_type")
                if event_type in ("pick_created", "research_observation_created"):
                    created.add(str(event.get("subject_id")))
                elif event_type == "pick_removed":
                    removed.add(str(event.get("subject_id")))
    ledger_ids = {row["pick_id"] for row in ledger.rows()}
    deleted_unaudited = created - removed - ledger_ids
    return {
        "audit_lines": lines,
        "breaks": breaks,
        "break_count": len(breaks),
        "ledger_rows": len(ledger_ids),
        "audited_created": len(created),
        "audited_removed": len(removed),
        "rows_missing_creation_event": sorted(ledger_ids - created),
        "created_but_absent_without_removal_event": len(deleted_unaudited),
        "chain_intact": not breaks,
        "reconciled": not deleted_unaudited and not (ledger_ids - created),
        "note": (
            "created_but_absent_without_removal_event counts historical deletions "
            "made before the audited remove_open_rows path existed."
        ),
    }


def _handle_ban(args: argparse.Namespace, bans: TeamBanList) -> object:
    if args.ban_command == "list":
        return [asdict(entry) for entry in bans.list()]
    team, banned = bans.check(args.league, args.team)
    if args.ban_command == "check":
        return {
            "league": team.league.value,
            "canonical_team_id": team.canonical_team_id,
            "canonical_name": team.canonical_name,
            "banned": banned,
        }
    entry, changed = (
        bans.add(args.league, args.team, args.reason, args.review_after)
        if args.ban_command == "add"
        else bans.remove(args.league, args.team)
    )
    return {**asdict(entry), "changed": changed, "banned": args.ban_command == "add"}


def cmd_init_ledger(args, config, registry, bans, ledger, audit, data_root) -> dict:
    ledger.initialize()
    output = {"ledger": str(ledger.path), "status": "ready", "schema_version": LEDGER_SCHEMA_VERSION}
    return output


def cmd_report(args, config, registry, bans, ledger, audit, data_root) -> dict:
    filters = {
        key: value
        for key, value in {
            "record_type": args.record_type,
            "origin": args.origin,
            "model_version": args.model_version,
            "calibration_version": args.calibration_version,
            "league": args.league,
            "market": args.market,
        }.items()
        if value is not None
    }
    output = ledger.report(filters, by_odds_range=args.by_odds_range)
    return output


def cmd_models(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = {league.value: asdict(model_spec(league)) for league in MODEL_SPECS}
    return output


def cmd_summary(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = _summary(config, ledger)
    return output


def cmd_live_portfolio(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = PolymarketExecutor(audit).portfolio_snapshot()
    return output


def cmd_order_status(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = PolymarketExecutor(audit).order_snapshots(args.order_id)
    return output


def cmd_polymarket_slate(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = _polymarket_slate(args, config)
    return output


def cmd_polymarket_snapshot(args, config, registry, bans, ledger, audit, data_root) -> dict:
    snapshot = PolymarketUSClient().snapshot(args.slug)
    if args.sport:
        event_day = utc_now().astimezone(EASTERN).date().isoformat()
        store = PolymarketSnapshotStore.for_sport_date(_capture_snapshot_root(config), args.sport, event_day)
    else:
        store = PolymarketSnapshotStore(polymarket_snapshot_path(config))
    store.append(snapshot)
    output = snapshot
    return output


def cmd_polymarket_ledger_prices(args, config, registry, bans, ledger, audit, data_root) -> dict:
    contracts = []
    for value in args.contract:
        sport_day, separator, slug = value.partition("=")
        sport, day_separator, contract_day = sport_day.partition("@")
        if not separator or not sport or not slug:
            raise ValueError("contract must use SPORT[@GAME_DATE]=MARKET_SLUG")
        if sport not in SPORTS:
            raise ValueError(f"unsupported contract sport: {sport}")
        if day_separator:
            date.fromisoformat(contract_day)
        contracts.append(
            {
                "sport": sport,
                "market_slug": slug,
                "game_date": contract_day if day_separator else args.date,
            }
        )
    output = refresh_contract_snapshots(PolymarketUSClient(), contracts, data_root, args.date)
    return output


def cmd_polymarket_clv(args, config, registry, bans, ledger, audit, data_root) -> dict:
    if not 0 < args.decision_price < 1:
        raise ValueError("decision price must be between 0 and 1")
    market = PolymarketUSClient().market(args.slug)
    if utc_now() < parse_utc(market["gameStartTime"]):
        raise ValueError("event has not started; a final pregame closing snapshot does not exist yet")
    if args.sport and args.date:
        store = PolymarketSnapshotStore.for_sport_date(_capture_snapshot_root(config), args.sport, args.date)
    else:
        store = PolymarketSnapshotStore(polymarket_snapshot_path(config))
    closing = store.closing_snapshot(args.slug, market["gameStartTime"])
    if closing is None:
        raise ValueError("no stored pregame snapshot exists for this market")
    closing_price = closing[args.side]["price"]
    if closing_price is None:
        raise ValueError("stored pregame snapshot has no executable price for this side")
    output = {
        "market_slug": args.slug,
        "side": args.side,
        "decision_price_probability": args.decision_price,
        "decision_american_odds": probability_to_american(args.decision_price),
        "closing_price_probability": closing_price,
        "closing_american_odds": probability_to_american(closing_price),
        "probability_clv": round(closing_price - args.decision_price, 6),
        "closing_snapshot_observed_at_utc": closing["observed_at_utc"],
        "definition": "closing executable probability minus decision executable probability",
    }
    return output


def cmd_ingest(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = Ingestor(data_root, audit=audit).ingest_scores(args.sport, args.date)
    return output


def cmd_wnba_availability_capture(args, config, registry, bans, ledger, audit, data_root) -> dict:
    availability_observed_at = parse_utc(args.observed_at) if args.observed_at else utc_now()
    output = {
        "official_report": capture_latest_report(
            data_root,
            observed_at=availability_observed_at,
        ),
        "espn_events": [
            capture_espn_event_injuries(
                data_root,
                event_id=event_id,
                client=ESPNClient(),
                observed_at=availability_observed_at,
            )
            for event_id in args.event_id
        ],
    }
    return output


def cmd_bootstrap(args, config, registry, bans, ledger, audit, data_root) -> dict:
    ingestor = Ingestor(data_root, audit=audit)
    if args.all:
        output = {
            sport: ingestor.bootstrap(sport, args.from_date, args.to_date, args.max_seconds)
            for sport in ESPN_SPORTS
        }
    elif args.sport:
        output = ingestor.bootstrap(args.sport, args.from_date, args.to_date, args.max_seconds)
    else:
        raise ValueError("provide --sport or --all")
    return output


def cmd_esports_backfill(args, config, registry, bans, ledger, audit, data_root) -> dict:
    if args.all:
        titles = tuple(TITLE_SPECS)
    elif args.title:
        titles = (args.title,)
    else:
        raise ValueError("provide --title or --all")
    output = {title: backfill_esports(data_root, title, args.from_date, args.to_date) for title in titles}
    return output


def cmd_validate_esports(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = validate_all_esports_baselines(
        data_root,
        args.titles,
        _rolling_models_write_dir() if args.write_artifacts else None,
    )
    destination = PROJECT_ROOT / args.output
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(output, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    output["report_path"] = str(destination)
    return output


def cmd_esports_forecast(args, config, registry, bans, ledger, audit, data_root) -> dict:
    from .forecast import _log_esports_forecast  # local: breaks commands<->forecast cycle

    # Manual/debugging use only. run_daily.sh no longer calls this —
    # its --all invocation duplicated the esports logging that
    # `forecast --all` (Step 4) already does per title, producing
    # near-simultaneous duplicate research rows for the same contract.
    titles = list(TITLE_SPECS) if getattr(args, "all", False) else [args.title]
    output = {}
    for title in titles:
        forecast = forecast_esports_slate(
            data_root,
            _research_models_dir(),
            title,
            args.date,
            args.timezone,
        )
        if getattr(args, "log", False):
            logged = _log_esports_forecast(
                forecast,
                config,
                MultiSportPickLedger(data_root, flat=True),
                flat_mode=False,
                gated_ledger=ledger,
            )
            forecast["logged"] = logged
        output[title] = forecast
    return output


def cmd_international_baseball_backfill(args, config, registry, bans, ledger, audit, data_root) -> dict:
    if args.all:
        leagues = tuple(INTERNATIONAL_BASEBALL_LEAGUE_SPECS)
    elif args.league:
        leagues = (args.league,)
    else:
        raise ValueError("provide --league or --all")
    output = {
        league: backfill_international_baseball(data_root, league, args.from_date, args.to_date)
        for league in leagues
    }
    return output


def cmd_ncaab_player_box_backfill(args, config, registry, bans, ledger, audit, data_root) -> dict:
    # data_root is the one main() derives for the daily job, so the records land where the forecast's
    # PlayerBoxIndex.load looks (<data_root>/features/ncaab/player_boxes).
    from ..data_sources.ncaab_boxscores import backfill_player_boxes

    return backfill_player_boxes(data_root, args.since, args.until)


def cmd_validate_international_baseball(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = validate_all_international_baseball_baselines(
        data_root,
        args.leagues,
        _rolling_models_write_dir() if args.write_artifacts else None,
    )
    destination = PROJECT_ROOT / args.output
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(output, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    output["report_path"] = str(destination)
    return output


def cmd_international_baseball_forecast(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = forecast_international_baseball_slate(
        data_root,
        _research_models_dir(),
        args.league,
        args.date,
        args.timezone,
    )
    return output


def cmd_bootstrap_entities(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = Ingestor(data_root, audit=audit).bootstrap_entities(args.league, entity_registry_path(config))
    return output


def cmd_features(args, config, registry, bans, ledger, audit, data_root) -> dict:
    store = FeatureStore(data_root)
    snapshots = store.compute_all(args.sport, args.date)
    output = {
        name: {"computation_hash": snap["computation_hash"], "input_games": snap["input_games"]}
        for name, snap in snapshots.items()
    }
    return output


def cmd_backtest(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = walk_forward_backtest(
        FeatureStore(data_root),
        args.sport,
        args.start,
        args.end,
        market_lines_path=args.market_lines,
        confidence_threshold=args.confidence_threshold,
        locked_holdout=args.locked_holdout,
    )
    if args.output:
        destination = PROJECT_ROOT / args.output
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(output, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        output["report_path"] = str(destination)
    return output


def cmd_validate_models(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = run_validation_audit(
        FeatureStore(data_root),
        args.sports,
        PROJECT_ROOT / "data/historical/mlb_market_lines_reconstructed.jsonl",
    )
    destination = PROJECT_ROOT / args.output
    destination.parent.mkdir(parents=True, exist_ok=True)
    if args.write_artifacts:
        output["production_artifacts"] = write_production_artifacts(output, PROJECT_ROOT / "config/models")
    destination.write_text(
        json.dumps(output, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    output["report_path"] = str(destination)
    return output


def cmd_validate_totals(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = validate_all_total_score_models(
        FeatureStore(data_root),
        args.sports,
        _rolling_models_write_dir() if args.write_artifacts else None,
    )
    destination = PROJECT_ROOT / args.output
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(output, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    output["report_path"] = str(destination)
    return output


def cmd_calibrate(args, config, registry, bans, ledger, audit, data_root) -> dict:
    from ..calibration_pipeline import run_full_calibration_pipeline

    out_file = Path(args.output) if args.output else None
    out_dir = out_file.parent if out_file else None
    report = run_full_calibration_pipeline(
        data_root=data_root,
        output_dir=out_dir,
        sport_filter=getattr(args, "sport", None),
        market_filter=getattr(args, "market", None),
        min_sample=getattr(args, "min_sample", 20),
        update_artifacts=getattr(args, "update_artifacts", False),
    )
    # The per-model list is written to the report files; printed it was over half of every daily log.
    return {key: value for key, value in report.items() if key != "models"}


def cmd_reconstruct_mlb_markets(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = Ingestor(data_root, audit=audit).reconstruct_mlb_markets(
        args.start,
        args.end,
        PROJECT_ROOT / args.output,
    )
    return output


def cmd_refresh_mlb_baselines(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = refresh_if_due(data_root, PROJECT_ROOT, min_days=args.min_days, force=args.force)
    return output


def cmd_train_residual(args, config, registry, bans, ledger, audit, data_root) -> dict:
    rows = [
        ResidualTrainingRow(
            settled_at_utc=row["settled_at_utc"],
            model_probability=float(row["model_probability"]),
            market_probability=float(
                row["decision_no_vig_probability"]
                or row["decision_raw_implied_probability"]
                or row["market_implied_probability"]
            ),
            outcome=1 if row["result"] == "win" else 0,
        )
        for row in ledger.rows()
        if row["status"] == "settled"
        and row["result"] in {"win", "loss"}
        and row["settled_at_utc"]
        and row["model_probability"]
    ]
    model = MarketResidualModel.train(rows)
    destination = PROJECT_ROOT / args.output
    model.save(destination)
    output = {
        "model_version": model.version,
        "sample_size": model.sample_size,
        "identity_fallback": model.is_identity,
        "artifact": str(destination),
    }
    return output


# The paper buyer holds auto_buyer.lock for 60-460 s; the dashboard's close waits up to 90 s for this.
PAPER_EXIT_LOCK_WAIT_SECONDS = 45.0


def _execute_or_report_unknown(
    executor: PolymarketExecutor, ticket: OrderTicket, row: dict, **kwargs: Any
) -> dict:
    """Run ``executor.execute``; an unknown order outcome is reported, never shown as REFUSED."""
    try:
        return executor.execute(ticket, row, **kwargs)
    except OrderSubmitUnknownError as error:
        return {
            "status": "submit_unknown",
            "error": str(error),
            "market_slug": error.market_slug,
            "idempotency_key": error.idempotency_key,
            "intent_id": error.intent_id,
            "note": "Order outcome unknown: check the exchange (open orders, fills) before any retry. "
            "Do not resubmit.",
        }


def cmd_execute(args, config, registry, bans, ledger, audit, data_root) -> dict:
    row = next((r for r in ledger.rows() if r["pick_id"] == args.pick_id), None)
    if row is None:
        raise KeyError(f"unknown pick id: {args.pick_id}")
    manual = bool(args.manual_research_order)
    execution_config = config.get("execution", {})
    if manual:
        if not execution_config.get("allow_manual_research_orders", False):
            raise ExecutionGateError("REFUSED: manual research orders are disabled in config.")
        league = League(row["league"])
        active_version = (config.get("models", {}).get(league.value, {}) or {}).get(
            "active_production_version"
        )
        if (
            execution_config.get("manual_research_require_active_model", True)
            and row.get("model_version") != active_version
        ):
            raise ExecutionGateError(
                "REFUSED: manual order row was not produced by the active model version."
            )
        model_probability = float(row.get("model_probability") or 0)
        market_probability = float(row.get("market_implied_probability") or 0)
        edge = model_probability - market_probability
        if execution_config.get("manual_research_require_positive_edge", True) and edge <= 0:
            raise ExecutionGateError("REFUSED: manual research order has no positive edge.")
        # The "limit below model probability" rule is a BUY guard (do not
        # pay more than fair value). A SELL is an exit at a target price
        # and is exempt.
        if (
            args.action == "buy"
            and execution_config.get("manual_research_require_positive_edge", True)
            and args.price >= model_probability
        ):
            raise ExecutionGateError("REFUSED: manual buy limit must remain below the model probability.")
        for team_key in ("away_team", "home_team"):
            _, banned = bans.check(league, row[team_key])
            if banned:
                raise ExecutionGateError(f"REFUSED: {row[team_key]} is on the permanent team ban list.")
    policy = unit_policy(config)
    if manual:
        maximum_units = edge_scaled_units(
            float(row["model_probability"]),
            float(row.get("model_uncertainty") or 0),
            int(row["american_odds"]),
            policy,
        )
    else:
        maximum_units = float(row.get("units") or 0)
    # A SELL is an exit — it returns capital, so no dollar cost cap
    # applies. Buys keep the unit cap.
    maximum_cost = None if args.action == "sell" else round(maximum_units * policy.unit_value_usd, 2)
    ticket = OrderTicket(
        market_slug=args.market_slug,
        token_side=args.side,
        action=args.action,
        order_type=args.order_type,
        price=args.price,
        size_shares=args.size_shares,
        pick_id=args.pick_id,
        estimated_cost_usd=round(args.price * args.size_shares, 2),
        maximum_cost_usd=maximum_cost,
        authorization_type=("manual_research_override" if manual else "qualified_model"),
    )
    # A hand BUY answers to the live buyer's caps and loss stop too (ROADMAP section 2, row 3).
    executor = PolymarketExecutor(
        audit, buy_limit_check=make_manual_buy_check(audit) if args.action == "buy" else None
    )
    output = _execute_or_report_unknown(
        executor,
        ticket,
        row,
        execute_flag=args.execute_flag,
        user_command=True,
        manual_research_order=manual,
        artifact_qualified=_row_artifact_qualified(row, config),
    )
    return output


def cmd_sell_position(args, config, registry, bans, ledger, audit, data_root) -> dict:
    # Exit a held position. There is no model pick and no unit cap (a sell returns capital); the
    # exit gate in portfolio/position_exit.py checks the held position, the market and the bid.
    from ..auto_buyer_lock import hold_auto_buyer_lock
    from ..portfolio.position_exit import build_exit_ticket, close_paper_position, execute_live_exit

    if args.paper:
        if not (args.order_id or args.pick_id):
            raise ValueError("--paper needs --order-id or --pick-id")
        from ..portfolio.auto_executor import PAPER_AUTO_BUYER_DATA_ROOT

        # The paper buyer rewrites this ledger under auto_buyer.lock; a close must not race it.
        with hold_auto_buyer_lock(PAPER_EXIT_LOCK_WAIT_SECONDS) as held:
            if held is None:
                raise ExecutionGateError(
                    "REFUSED: the auto-buyer holds the paper ledger right now; retry in a minute."
                )
            return close_paper_position(
                PAPER_AUTO_BUYER_DATA_ROOT / "auto_buyer_ledger.jsonl",
                audit=audit,
                order_id=args.order_id,
                pick_id=args.pick_id,
                min_price=args.min_price,
                execute_flag=args.execute_flag,
                user_command=True,
                allow_in_play=args.allow_in_play,
            )
    missing = [
        flag
        for flag, value in (
            ("--market-slug", args.market_slug),
            ("--side", args.side),
            ("--price", args.price),
            ("--size-shares", args.size_shares),
        )
        if value is None
    ]
    if missing:
        raise ValueError(f"a live exit needs {', '.join(missing)}")
    ticket = build_exit_ticket(
        args.market_slug, args.side, args.price, args.size_shares, ioc=args.order_type == "ioc"
    )
    try:
        return execute_live_exit(
            PolymarketExecutor(audit),
            ticket,
            execute_flag=args.execute_flag,
            user_command=True,
            allow_in_play=args.allow_in_play,
        )
    except OrderSubmitUnknownError as error:
        return {
            "status": "submit_unknown",
            "error": str(error),
            "market_slug": error.market_slug,
            "idempotency_key": error.idempotency_key,
            "intent_id": error.intent_id,
            "note": "Exit outcome unknown: check the exchange (open orders, fills) before any retry. "
            "Do not resubmit.",
        }


def cmd_exposure(args, config, registry, bans, ledger, audit, data_root) -> dict:
    rows = ledger.rows()
    qualified_open = [row for row in rows if is_qualified_row(row) and row["status"] == "open"]
    output = {
        "open_units": round(sum(float(row["units"] or 0) for row in qualified_open), 2),
        "open_qualified_calls": len(qualified_open),
        "zero_unit_research_observations": sum(is_research_row(row) for row in rows),
        "starting_bankroll_units": config["bankroll"]["reference_units"],
        "note": "Shadow research accounting only; no real-money authorization",
    }
    return output


def cmd_ban_team(args, config, registry, bans, ledger, audit, data_root) -> object:
    output = _handle_ban(args, bans)
    return output


def cmd_collect_scores(args, config, registry, bans, ledger, audit, data_root) -> dict:
    from ..data_sources.api_football import collect_soccer_scores

    output = collect_soccer_scores(days_from=args.days)
    return output


def cmd_verify_checklist(args, config, registry, bans, ledger, audit, data_root) -> dict:
    from ..source_policy import DEFAULT_SOURCES
    from ..verification_checklist import format_checklist, run_checklist

    sport = args.sport.lower()
    source_keys = [key for key, spec in DEFAULT_SOURCES.items() if sport in spec.leagues]
    artifact_hashes: list[str] = []
    model_config = config["models"].get(sport.upper())
    if model_config and model_config.get("production_artifact"):
        artifact_path = PROJECT_ROOT / model_config["production_artifact"]
        if artifact_path.exists():
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            if artifact.get("artifact_hash"):
                artifact_hashes.append(artifact["artifact_hash"])
    research_units = [
        float(row["units"] or 0)
        for row in ledger.rows()
        if row["league"].lower() == sport and is_research_row(row)
    ]
    results = run_checklist(
        source_keys=source_keys or None,
        artifact_hashes=artifact_hashes or None,
        research_units=research_units or None,
    )
    output = {
        "sport": sport,
        "results": [vars(result) for result in results],
        "formatted": format_checklist(results),
    }
    return output


def cmd_verify_chain(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = _verify_chain(audit_path(config), ledger)
    return output


def cmd_score_research(args, config, registry, bans, ledger, audit, data_root) -> dict:
    if bool(args.pick_ids) == bool(args.all_research):
        raise ValueError("provide either --pick-id or --all-research")
    pick_ids = args.pick_ids or [
        row["pick_id"] for row in ledger.rows() if is_research_row(row) and row["status"] == "settled"
    ]
    rows = ledger.score_research(pick_ids, args.units, args.note)
    output = {
        "scored_records": len(rows),
        "research_score_units_each": args.units,
        "research_pnl_units": round(sum(float(row["research_pnl_units"]) for row in rows), 6),
        "note": args.note,
    }
    return output


def cmd_call(args, config, registry, bans, ledger, audit, data_root) -> dict:
    request = PickRequest(
        event_start_utc=args.start,
        event_id=args.event_id,
        league=League(args.league),
        away_team=args.away,
        home_team=args.home,
        market_type=MarketType(args.market),
        selection=args.selection,
        line=args.line,
        sportsbook=args.sportsbook,
        american_odds=args.american_odds,
        model_probability=args.probability,
        model_uncertainty=args.model_uncertainty,
        model_version=args.model_version,
        rationale=args.rationale,
        risks=args.risks,
        model_origin=ModelOrigin(args.origin),
        model_enabled=not args.model_disabled,
        baseline_identifier=args.baseline_id,
        observed_at_utc=args.observed_at,
        model_artifact_hash=args.model_artifact_hash,
        calibration_method=args.calibration_method,
        calibration_version=args.calibration_version,
        calibration_artifact_hash=args.calibration_artifact_hash,
        feature_schema_version=args.feature_schema_version,
        entity_map_version=registry.version,
        code_revision=args.code_revision,
        decision_no_vig_probability=args.decision_no_vig_probability,
        decision_consensus_probability=args.decision_consensus_probability,
        decision_consensus_line=args.decision_consensus_line,
    )
    request.validate()
    away = registry.resolve(request.league, request.away_team, request.event_start_utc)
    home = registry.resolve(request.league, request.home_team, request.event_start_utc)
    exposure = ledger.exposure(request, canonical_team_ids=(away.canonical_team_id, home.canonical_team_id))
    eligibility = evaluate_eligibility(
        request,
        registry,
        bans,
        exposure,
        unit_policy(config),
        maximum_age_hours=float(config["project"].get("maximum_data_age_hours", 12)),
        maximum_unreviewed_disagreement=float(
            config["project"].get("maximum_unreviewed_market_disagreement", 0.10)
        ),
    )
    row = ledger.append_evaluated(request, eligibility)
    output = {
        "decision": eligibility.decision,
        "record_type": legacy_record_type(eligibility.qualified),
        "reason_code": eligibility.reason_code,
        "units": eligibility.units,
        "pick": row,
    }
    return output


def cmd_update_closing(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = ledger.update_closing(
        args.pick_id,
        args.closing_line,
        args.closing_american_odds,
        closing_no_vig_probability=args.closing_no_vig_probability,
        closing_consensus_probability=args.closing_consensus_probability,
        closing_consensus_line=args.closing_consensus_line,
    )
    return output


def cmd_void(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = ledger.void(args.pick_id, args.reason)
    return output


def cmd_review_loss(args, config, registry, bans, ledger, audit, data_root) -> dict:
    output = ledger.review_loss(args.pick_id, args.classification, args.cause, args.action)
    return output


def cmd_freeze_production(args, config, registry, bans, ledger, audit, data_root) -> dict:
    registry = ProductionRegistry()
    snapshots = registry.freeze()
    store = FrozenProductionStore()
    store.write(registry)
    output = {
        "status": "frozen",
        "frozen_at_utc": snapshots[0].frozen_at_utc if snapshots else "",
        "champions": [s.to_dict() for s in snapshots],
    }
    return output


def cmd_compare_champion(args, config, registry, bans, ledger, audit, data_root) -> dict:
    import json as _json

    def _load_predictions(pth):
        raw = Path(pth).read_text(encoding="utf-8")
        if raw.strip().startswith("["):
            return _json.loads(raw)
        return [_json.loads(line) for line in raw.strip().splitlines() if line.strip()]

    champion_preds = _load_predictions(args.champion_predictions)
    challenger_preds = _load_predictions(args.challenger_predictions)
    verdict = compare_champion_vs_challenger(
        challenger_predictions=challenger_preds,
        champion_predictions=champion_preds,
        sport=args.sport,
        market=args.market,
    )
    output = {
        "status": verdict.status,
        "paired_metrics": verdict.paired_metrics,
        # Pass the CI dicts through as-is: each value is already a
        # JSON-serializable dict (status/dates/point_estimate/
        # ci_low/ci_high). The previous version indexed values with
        # [0]/[1] -- that raised KeyError on dict values, which the
        # outer except swallowed and reported as
        # NO_CALL_INVALID_MARKET for a perfectly healthy comparison.
        "bootstrap_ci": verdict.bootstrap_ci,
        "failures": verdict.failures,
        "recommendation": verdict.recommendation,
    }
    return output
