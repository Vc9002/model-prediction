"""Polymarket US Live Slate Scanner & Portfolio Edge Engine.

Scans prospective Polymarket CLOB snapshot files, parses executable BBO quotes,
evaluates corresponding quantitative models, and generates execution-ready
Quarter-Kelly orders passing the minimum edge gate.
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .polymarket_dispatcher import (
    DispatchRequest,
    PolymarketDispatcher,
    PolymarketOrderDecision,
)

_logger = logging.getLogger(__name__)


def _normalize_league(lg: str) -> str:
    s = lg.upper().replace(" ", "_").replace("-", "_")
    if s in ("CSGO", "COUNTER_STRIKE", "COUNTER_STRIKE_2"):
        return "CS2"
    if s in ("LEAGUE_OF_LEGENDS", "LEAGUEOFLEGENDS"):
        return "LOL"
    if s in ("R6", "RAINBOW6", "RAINBOW_6", "R6_SIEGE"):
        return "RAINBOW_SIX"
    if s in ("DOTA", "DOTA_2"):
        return "DOTA2"
    if s in ("ATP", "WTA"):
        return "TENNIS"
    if s in ("ICE_HOCKEY", "NHL", "AHL", "KHL", "DEL", "SHL", "SNHL", "CEHL", "LIIGA", "HOCKEY"):
        return "HOCKEY"
    if s in ("DARTS", "PDC", "MODUS", "DARTS_PDC", "DARTS_MODUS"):
        return "DARTS"
    if s in ("NCAAB", "CBB", "MENS_COLLEGE_BASKETBALL"):
        return "NCAAB"
    return s


def _normalize_name(name: str) -> str:
    return " ".join(
        name.casefold().replace(".", "").replace("-", " ").replace("'", "").replace("_", " ").split()
    )


def _team_matches(team_name: str, side_description: str) -> bool:
    team = _normalize_name(team_name)
    description = _normalize_name(side_description)
    if not team or not description:
        return False
    if team == description:
        return True
    if team in ("home", "away", "yes", "no", "team a", "team b") or description in (
        "home",
        "away",
        "yes",
        "no",
        "team a",
        "team b",
    ):
        return team == description
    shorter, longer = (description, team) if len(description) <= len(team) else (team, description)
    if len(shorter) < 4:
        return shorter == longer
    return f" {shorter} " in f" {longer} "


# Market sides are often a mascot only ("Tigers", "Phoenix"), so two games of one date can both match.
_MAX_START_GAP = timedelta(hours=6)


def _event_utc(value: str | None) -> datetime | None:
    """The instant of an ISO-8601 timestamp that carries an offset, else None."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None
    return None if parsed.tzinfo is None else parsed.astimezone(UTC)


def _event_utc_date(value: str | None) -> str | None:
    """Parse an ISO-8601 timestamp and return its real-world UTC calendar date.

    Main/Flat ledger rows and Polymarket snapshot rows don't consistently use
    the same offset notation for the identical instant (an offset-notation
    pick timestamp vs. a Z-notation market timestamp can describe the same
    real game), so a raw substring slice of the first 10 characters can
    disagree about the calendar day even when both describe the same event.
    Returning None on anything unparsable lets the caller fail closed instead
    of guessing.
    """
    instant = _event_utc(value)
    return None if instant is None else instant.date().isoformat()


_PICKS_INDEX_CACHE: list[dict] | None = None
_PICKS_LOADED_AT = 0.0
_PICKS_MAX_AGE_SECONDS = 300.0
# (the list it was built from, {(league, market type, UTC date): picks in list order})
_PICKS_BY_KEY: tuple[list[dict], dict[tuple[str, str, str], list[dict]]] | None = None


def _read_logged_picks() -> list[dict]:
    from model_prediction.dashboard.picks import (
        read_flat_picks,
        read_picks,
    )

    # The research tier has been frozen since 2026-10-22 and its settled
    # history is already in Flat; _lookup_model_prob accepts cross-date
    # matches, so frozen rows could otherwise price today's markets and
    # double-weight the pooled Platt fit.
    return read_picks() + read_flat_picks()


# Readers below take each cache global into a local once: the dashboard serves scans on several threads.
def _get_logged_picks() -> list[dict]:
    global _PICKS_INDEX_CACHE, _PICKS_LOADED_AT
    cached = _PICKS_INDEX_CACHE
    if cached is not None:
        return cached
    try:
        loaded = _read_logged_picks()
    except Exception:
        _logger.warning("logged picks could not be read", exc_info=True)
        loaded = []
    _PICKS_LOADED_AT = time.monotonic()
    _PICKS_INDEX_CACHE = loaded
    return loaded


def _refresh_stale_picks() -> None:
    """Run at the start of a scan: the dashboard lives for days, and its first copy of the picks never saw
    a later forecast. A reload that fails keeps the picks already held."""
    global _PICKS_INDEX_CACHE, _PICKS_LOADED_AT, _PLATT_CALIBRATOR
    if _PICKS_INDEX_CACHE is None or time.monotonic() - _PICKS_LOADED_AT <= _PICKS_MAX_AGE_SECONDS:
        return
    try:
        fresh = _read_logged_picks()
    except Exception:
        _logger.warning("logged picks could not be re-read; keeping the earlier copy", exc_info=True)
        return
    _PICKS_LOADED_AT = time.monotonic()
    _PICKS_INDEX_CACHE = fresh
    _PLATT_CALIBRATOR = None


def _picks_for(league: str, market_type: str, utc_date: str) -> list[dict]:
    """The logged picks of one league, market type and UTC date.

    Indexed once per loaded list: a scan looks up one market line at a time.
    """
    global _PICKS_BY_KEY
    picks = _get_logged_picks()
    cached = _PICKS_BY_KEY
    if cached is None or cached[0] is not picks:
        index: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
        for p in picks:
            day = _event_utc_date(p.get("event_start_utc"))
            if day is not None:
                key = (
                    _normalize_league(str(p.get("league") or "")),
                    str(p.get("market_type") or "moneyline").lower(),
                    day,
                )
                index[key].append(p)
        cached = _PICKS_BY_KEY = (picks, index)
    return cached[1].get((league, market_type, utc_date), [])


_PLATT_CALIBRATOR: Any | None = None


def _get_platt_calibrator() -> Any | None:
    global _PLATT_CALIBRATOR
    calibrator = _PLATT_CALIBRATOR
    if calibrator is not None:
        return calibrator
    try:
        from model_prediction.calibration import TrainablePlattCalibrator

        picks = _get_logged_picks()
        settled = [
            p
            for p in picks
            if str(p.get("status")).lower() == "settled"
            and p.get("result") in ("win", "loss")
            and p.get("model_probability") is not None
        ]
        if len(settled) >= 50:
            probs = [float(p["model_probability"]) for p in settled]
            outcomes = [1 if p["result"] == "win" else 0 for p in settled]
            calibrator = _PLATT_CALIBRATOR = TrainablePlattCalibrator.fit(
                probs, outcomes, base_model_version="polymarket-unified-v1", minimum_sample=50
            )
    except Exception:
        _logger.warning("scanner calibrator could not be fitted", exc_info=True)
    return calibrator


def _lookup_model_prob(
    league: str,
    home_desc: str,
    away_desc: str,
    event_start_utc: str | None = None,
    market_type: str = "moneyline",
    calibrate: bool = True,
) -> float | None:
    lg_norm = _normalize_league(league)
    market_start = _event_utc(event_start_utc)
    if market_start is None:
        # The market's own date can't be verified -- fail closed rather than
        # match against an unbounded "any date" fallback.
        return None
    target_utc_date = market_start.date().isoformat()

    candidates: list[tuple[str, float]] = []
    pairings: set[frozenset[str]] = set()
    # Point-in-time correctness: a different-date pick may have been
    # superseded, rained out/rescheduled, or (for esports) be a wholly
    # different fixture months apart. The live-data audit found no case
    # needing a multi-day tolerance -- an exact same-UTC-date match is
    # required before a pick is even considered as a candidate.
    for p in _picks_for(lg_norm, market_type.lower(), target_utc_date):
        p_home = str(p.get("home_team") or "")
        p_away = str(p.get("away_team") or "")
        if not p_home or not p_away:
            continue
        if abs(_event_utc(p.get("event_start_utc")) - market_start) > _MAX_START_GAP:  # type: ignore[operator]
            continue

        match_direct = _team_matches(p_home, home_desc) and _team_matches(p_away, away_desc)
        match_reverse = _team_matches(p_away, home_desc) and _team_matches(p_home, away_desc)

        if match_direct and match_reverse and market_type.lower() not in ("nrfi", "yrfi"):
            continue  # both sides fit both teams ("Bulldogs" vs "Bulldogs"): the side cannot be told
        if match_direct or match_reverse:
            prob = p.get("model_probability")
            if prob is not None:
                try:
                    val = float(prob)
                    sel = str(p.get("selection") or "").lower()
                    if market_type.lower() in ("nrfi", "yrfi"):
                        p_win = val if sel in ("nrfi", "under", "no") else (1.0 - val)
                    else:
                        sel_is_home = (sel == "home") or _team_matches(p_home, sel)
                        sel_is_away = (sel == "away") or _team_matches(p_away, sel)
                        if sel_is_home:
                            p_home_prob = val
                        elif sel_is_away:
                            p_home_prob = 1.0 - val
                        else:
                            p_home_prob = val if sel == "home" else (1.0 - val)

                        p_win = p_home_prob if match_direct else (1.0 - p_home_prob)

                    candidates.append((str(p.get("created_at_utc") or ""), p_win))
                    pairings.add(frozenset((_normalize_name(p_home), _normalize_name(p_away))))
                except (ValueError, TypeError):
                    pass

    if len(pairings) > 1:
        # Two different games fit the market's names: guessing would hand one game the other's probability.
        return None
    if candidates:
        # Every surviving candidate already passed the exact-UTC-date filter
        # above, so the only remaining ordering is most-recently-created wins
        # (same-day re-forecast churn) -- identical to the prior tie-break.
        candidates.sort(key=lambda x: x[0], reverse=True)
        raw_prob = candidates[0][1]
        if calibrate:
            cal = _get_platt_calibrator()
            if cal is not None and hasattr(cal, "transform"):
                try:
                    return cal.transform(raw_prob)
                except Exception:  # noqa: BLE001, S110
                    pass
        return raw_prob
    return None


@dataclass(slots=True)
class PolymarketScanResult:
    """Aggregated result of a Polymarket slate scan."""

    as_of_utc: str
    total_markets_scanned: int
    actionable_orders_count: int
    actionable_orders: list[PolymarketOrderDecision] = field(default_factory=list)
    total_capital_staked: float = 0.0


class PolymarketSlateScanner:
    """Engine scanning live snapshot JSONL files across all sports."""

    def __init__(
        self,
        bankroll: float = 1000.0,
        min_edge: float = 0.025,
        kelly_fraction: float = 0.25,
        max_position_pct: float = 0.03,
    ) -> None:
        self.dispatcher = PolymarketDispatcher(
            bankroll=bankroll,
            min_edge=min_edge,
            kelly_fraction=kelly_fraction,
            max_position_pct=max_position_pct,
        )

    def parse_snapshot_line(
        self,
        line: str,
        require_model: bool = True,
        pregame_only: bool = False,
        today_only: bool = False,
        timeframe: str = "all",
        max_start_hours: float | None = None,
        max_age_minutes: int | None = None,
        now_dt: Any | None = None,
    ) -> DispatchRequest | None:
        """Parse a single JSONL snapshot line into a DispatchRequest."""
        try:
            data = json.loads(line.strip())
        except (json.JSONDecodeError, ValueError, KeyError):
            return None

        market_type = data.get("market_type")
        if market_type not in ("moneyline", "nrfi", "yrfi"):
            return None  # Focus execution on Moneylines, NRFI, and YRFI

        long_q = data.get("long", {})
        short_q = data.get("short", {})

        ask = long_q.get("ask")
        bid = long_q.get("bid")
        if ask is None or bid is None:
            return None

        # Ignore non-executable or illiquid extreme lines
        if ask <= 0.01 or ask >= 0.99 or bid <= 0.0:
            return None

        market_id = str(data.get("market_id", ""))
        league = str(data.get("league", "")).upper()
        event_title = str(data.get("event_title", ""))
        event_start_utc = str(data.get("event_start_utc", ""))
        observed_at_utc = str(data.get("observed_at_utc") or "")

        if (
            pregame_only or today_only or timeframe != "all" or max_start_hours is not None
        ) and event_start_utc:
            try:
                from datetime import UTC, datetime, timedelta
                from zoneinfo import ZoneInfo

                EASTERN = ZoneInfo("America/New_York")
                start_dt = datetime.fromisoformat(event_start_utc)
                cur = now_dt or datetime.now(UTC)
                if pregame_only and start_dt <= cur:
                    return None

                start_dt_et = start_dt.astimezone(EASTERN)
                cur_et = cur.astimezone(EASTERN)
                today_et_str = cur_et.date().isoformat()
                tomorrow_et_str = (cur_et.date() + timedelta(days=1)).isoformat()

                if timeframe == "today":
                    if start_dt_et.date().isoformat() != today_et_str:
                        return None
                elif timeframe == "tomorrow":
                    if start_dt_et.date().isoformat() != tomorrow_et_str:
                        return None
                elif timeframe in ("24h", "48h") or today_only or max_start_hours is not None:
                    limit_hours = (
                        48.0
                        if timeframe == "48h"
                        else (max_start_hours if max_start_hours is not None else 24.0)
                    )
                    if start_dt > cur + timedelta(hours=limit_hours):
                        return None
            except (ValueError, TypeError):
                pass

        if max_age_minutes is not None and observed_at_utc:
            try:
                from datetime import UTC, datetime

                obs_dt = datetime.fromisoformat(observed_at_utc)
                cur = now_dt or datetime.now(UTC)
                age_mins = (cur - obs_dt).total_seconds() / 60.0
                if age_mins > max_age_minutes:
                    return None
            except (ValueError, TypeError):
                pass

        home_or_a = str(long_q.get("description", ""))
        away_or_b = str(short_q.get("description", ""))

        # Look up true calibrated domain model probability
        p_model = _lookup_model_prob(
            league, home_or_a, away_or_b, event_start_utc=event_start_utc, market_type=market_type
        )
        if require_model and p_model is None:
            return None

        effective_p = p_model if p_model is not None else 0.50

        bid_sz = float(long_q.get("bid_size") or long_q.get("size") or 0.0)
        ask_sz = float(long_q.get("ask_size") or short_q.get("size") or 0.0)

        return DispatchRequest(
            market_id=market_id,
            league=league,
            question=event_title or f"{home_or_a} vs {away_or_b}",
            home_or_player_a=home_or_a,
            away_or_player_b=away_or_b,
            best_bid=float(bid),
            best_ask=float(ask),
            bid_size=bid_sz,
            ask_size=ask_sz,
            event_start_utc=event_start_utc,
            p_model_override=effective_p,
            observed_at_utc=observed_at_utc,
        )

    def scan_file(
        self,
        snapshot_path: Path | str,
        prefer_maker: bool = False,
        require_model: bool = True,
        pregame_only: bool = False,
        today_only: bool = False,
        timeframe: str = "all",
        max_start_hours: float | None = None,
        max_age_minutes: int | None = None,
    ) -> list[PolymarketOrderDecision]:
        """Scan a specific polymarket_snapshots.jsonl file with market deduplication."""
        _refresh_stale_picks()
        p = Path(snapshot_path)
        if not p.exists():
            return []

        latest_by_market: dict[str, DispatchRequest] = {}
        with open(p, encoding="utf-8") as f:
            for line in f:
                req = self.parse_snapshot_line(
                    line,
                    require_model=require_model,
                    pregame_only=pregame_only,
                    today_only=today_only,
                    timeframe=timeframe,
                    max_start_hours=max_start_hours,
                    max_age_minutes=max_age_minutes,
                )
                if req is not None:
                    latest_by_market[req.market_id] = req
        orders = self.dispatcher.get_actionable_orders(
            list(latest_by_market.values()), prefer_maker=prefer_maker
        )
        return self.dispatcher.kelly_engine.apply_correlation_exposure_caps(orders)

    def scan_directory(
        self,
        base_dir: Path | str = "data/odds",
        sport_filter: str | None = None,
        date_filter: str | None = None,
        prefer_maker: bool = False,
        require_model: bool = True,
        pregame_only: bool = False,
        today_only: bool = False,
        timeframe: str = "all",
        max_start_hours: float | None = None,
        max_age_minutes: int | None = None,
    ) -> PolymarketScanResult:
        """Scan multiple snapshot files across sports and dates."""
        _refresh_stale_picks()
        base = Path(base_dir)
        if not base.exists():
            return PolymarketScanResult(
                as_of_utc="",
                total_markets_scanned=0,
                actionable_orders_count=0,
            )

        pattern = "**/*polymarket_snapshots.jsonl"
        all_files = sorted(base.glob(pattern))

        # Filter files by sport
        if sport_filter and sport_filter.lower() != "all":
            all_files = [f for f in all_files if sport_filter.lower() in str(f).lower()]

        if not all_files:
            return PolymarketScanResult(
                as_of_utc=date_filter or "none",
                total_markets_scanned=0,
                actionable_orders_count=0,
            )

        # If date_filter is not explicitly specified, find the latest date per sport
        target_files = []
        if date_filter and date_filter != "all":
            target_files = [f for f in all_files if date_filter in str(f)]
        else:
            # Group by sport and pick the latest date file for each sport
            by_sport: dict[str, Path] = {}
            for f in all_files:
                parts = f.parts
                # e.g. data/odds/mlb/2026-08-21/polymarket_snapshots.jsonl
                sport_name = parts[-3] if len(parts) >= 3 else "unknown"
                by_sport[sport_name] = f
            target_files = list(by_sport.values())

        latest_by_market: dict[str, DispatchRequest] = {}

        for f_path in target_files:
            with open(f_path, encoding="utf-8") as fh:
                for line in fh:
                    req = self.parse_snapshot_line(
                        line,
                        require_model=require_model,
                        pregame_only=pregame_only,
                        today_only=today_only,
                        timeframe=timeframe,
                        max_start_hours=max_start_hours,
                        max_age_minutes=max_age_minutes,
                    )
                    if req is not None:
                        latest_by_market[req.market_id] = req

        unique_requests = list(latest_by_market.values())
        raw_actionable = self.dispatcher.get_actionable_orders(unique_requests, prefer_maker=prefer_maker)
        actionable = self.dispatcher.kelly_engine.apply_correlation_exposure_caps(raw_actionable)
        total_staked = sum(o.stake_units for o in actionable)

        return PolymarketScanResult(
            as_of_utc=date_filter or "latest",
            total_markets_scanned=len(unique_requests),
            actionable_orders_count=len(actionable),
            actionable_orders=actionable,
            total_capital_staked=round(total_staked, 2),
        )


PolymarketScanner = PolymarketSlateScanner
