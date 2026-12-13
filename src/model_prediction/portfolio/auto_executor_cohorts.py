"""Buy-cohort parsing and the cohort/ledger-scope dataclasses.

Mechanically split out of auto_executor.py; every name here is re-exported from
model_prediction.portfolio.auto_executor so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Any

logger = logging.getLogger("model_prediction.auto_executor")


# Per-model cohorts (quick-261125-31d): operator-set state-file entries that let one model's rows in
# a saved-edge window through the categorical gates, in exactly one book. Only a valid, enabled
# ``mode: live`` cohort can reach the real-money order path from the scheduler.
COHORTS_STATE_KEY = "cohorts"
COHORT_MODES = ("paper", "live")
COHORT_MARKETS = frozenset({"moneyline", "spread", "total"})
COHORT_REQUIRED_KEYS = frozenset(
    {"model_id", "sport", "market", "min_saved_edge", "max_saved_edge_exclusive", "mode", "enabled"}
)
# `paper_twin: true` marks a paper cohort that copies a live cohort's window so the two books can be
# compared pick for pick. Only a twin may overlap a cohort of the other book; it is an explicit key so
# that code without twin support rejects the entry and keeps the live cohort it overlaps.
# `flat_units` (a finite number > 0) sizes every buy of the cohort at that many units, ignoring the
# row's own units and the edge scaling; any book may set it (live and twins from 2026-11-28), and every
# cap (game, daily, fee-inclusive live caps, loss stop) still applies to the flat stake. Any book may
# also set a negative `min_saved_edge` (down to -COHORT_EXECUTION_EDGE_CEILING) to take picks with no
# edge floor (live and twins from 2026-11-28, operator decision); a live cohort still needs a finite max.
COHORT_OPTIONAL_KEYS = frozenset(
    {"note", "approved_by", "approved_at_utc", "paper_twin", "flat_units", "buy_window_minutes"}
)
# `buy_window_minutes` (optional, per cohort) narrows how close to tip the cohort buys: its rows are
# bought only inside min(global max_event_lookahead_hours, this) of the start. It can never widen the
# global window, and absent means exactly the global behaviour. The ceiling is a sanity bound (anything
# above the global lookahead is narrowed to it at use).
# Floor 3 (operator 2026-12-10: buy about 2 minutes before tip, after the last pre-tip re-price; was
# 10). The live worker runs on even minutes, so a 3-minute window is one pass about 117 s out. Resting
# fallbacks are never placed that late (they expire 90 s before the start), so the buy is IOC only for even-minute tips.
COHORT_BUY_WINDOW_MIN_MINUTES = 3.0
COHORT_BUY_WINDOW_MAX_MINUTES = 120.0
# Phantom-edge guard for every cohort: a live-ask edge above 25% is far more often a bad quote than
# a mispriced market, and no window may reach above it. Same value as the NCAAB paper trial's sanity
# ceiling; the measured ML v7m cohort's largest saved edge is 19.6%, so it drops none of those rows.
COHORT_EXECUTION_EDGE_CEILING = 0.25
# Sports a cohort may name: the production six minus NCAAF, which every auto-buyer path dropped on
# 2026-11-24 (operator directive). The code-level always-off sports stay off for cohorts too.
COHORT_SPORTS = frozenset({"nba", "ncaab", "nfl", "mlb", "wnba"})
# Code-level categorical blocks a cohort can never lift (state-file blocks it can): MLB moneylines
# (pulled 2026-09-02).
COHORT_BLOCKED_SPORT_MARKETS = frozenset({("mlb", "moneyline")})
# Blocked for live cohorts only (a paper cohort may still buy them). Empty since 2026-11-28: NBA totals
# were pulled from every path 2026-11-13, re-opened for paper cohorts 2026-11-25 (nba-anchor-v10
# totals) and for live cohorts 2026-11-28 by explicit operator decision. Kept so the next live-only
# block is one entry here.
COHORT_LIVE_BLOCKED_SPORT_MARKETS: frozenset[tuple[str, str]] = frozenset()


def _cohort_market_blocked(sport: str, market: str, mode: str) -> bool:
    pair = (sport, market)
    return pair in COHORT_BLOCKED_SPORT_MARKETS or (
        mode != "paper" and pair in COHORT_LIVE_BLOCKED_SPORT_MARKETS
    )


@dataclass(frozen=True)
class BuyCohort:
    """One operator-approved cohort: model, sport/market, half-open saved-edge window, book.

    ``flat_units`` (any book, see COHORT_OPTIONAL_KEYS) sets a fixed stake; None sizes by row.
    """

    model_id: str
    sport: str
    market: str
    min_saved_edge: float
    max_saved_edge_exclusive: float | None
    mode: str
    flat_units: float | None = None
    # Minutes before the start inside which this cohort buys; None: the global lookahead decides.
    buy_window_minutes: float | None = None

    @property
    def label(self) -> str:
        upper = "inf" if self.max_saved_edge_exclusive is None else f"{self.max_saved_edge_exclusive:g}"
        return f"{self.model_id}:{self.market}:[{self.min_saved_edge:g},{upper}):{self.mode}"

    def contains(self, edge: float) -> bool:
        if not math.isfinite(edge) or edge < self.min_saved_edge:
            return False
        return self.max_saved_edge_exclusive is None or edge < self.max_saved_edge_exclusive


@dataclass(frozen=True)
class CohortParse:
    active: tuple[BuyCohort, ...]
    errors: tuple[str, ...]
    # Labels of the active paper cohorts the operator marked ``paper_twin`` (kept off BuyCohort,
    # which the live book shares).
    twin_labels: frozenset[str] = frozenset()


@dataclass(frozen=True)
class LedgerScope:
    """The paper-book rows one pass counts as its own for daily totals, per-game exposure and dedup.

    A twin copies a live cohort, whose books never see paper fills; the twin group therefore reads
    only its own rows, not the other paper cohorts'. The other paper cohorts get the complement
    (``others``), so neither side's spend, losses or game exposure can block the other. A row
    carries the cohort label it was bought under. The label embeds the edge window, so a label
    that is no current cohort's (the operator edited a window) is owned by model and market, like
    a row written before the label existed, or the twin would re-buy its own pick. When a plain
    cohort shares that model and market, the row's recorded window decides instead: a window that
    overlaps no current twin window was a plain cohort's, so the plain buyer still sees its own row.
    """

    labels: frozenset[str]
    model_markets: frozenset[tuple[str, str]]
    # Labels of the current non-twin paper cohorts: a row labelled with one of these is theirs even
    # when its model and market also name a twin.
    plain_labels: frozenset[str] = frozenset()
    # Current twin windows as (model, market, min_saved_edge, max_saved_edge_exclusive or None).
    twin_windows: tuple[tuple[str, str, float, float | None], ...] = ()
    # The complement view: every paper row the twin group does not own.
    complement: bool = False
    # An isolated trial's book: exactly the rows whose order id starts with this.
    order_prefix: str = ""

    def _twin_owns(self, row: dict[str, Any]) -> bool:
        label = row.get("cohort")
        if isinstance(label, str) and label.strip():
            if label in self.labels:
                return True
            if label in self.plain_labels:
                return False
        model = str(row.get("model_id") or row.get("model_version") or "")
        market = str(row.get("market_type") or "").lower()
        if (model, market) not in self.model_markets:
            return False
        lower = _cohort_edge(row.get("cohort_min_edge"))
        if lower is None or not self.twin_windows:
            return True  # written before windows were recorded: model and market decide
        upper = _cohort_edge(row.get("cohort_max_edge"))
        upper = math.inf if upper is None else upper
        return any(
            (twin_model, twin_market) == (model, market)
            and lower < (math.inf if twin_max is None else twin_max)
            and twin_min < upper
            for twin_model, twin_market, twin_min, twin_max in self.twin_windows
        )

    def owns(self, row: dict[str, Any]) -> bool:
        if self.order_prefix:
            return str(row.get("order_id") or "").startswith(self.order_prefix)
        return self._twin_owns(row) != self.complement

    def others(self) -> LedgerScope:
        return replace(self, complement=not self.complement)


def _cohort_edge(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _parse_one_cohort(entry: Any) -> tuple[BuyCohort | None, str | None]:
    """Validate one state entry. Returns (cohort, None), (None, error), or (None, None) when disabled."""
    if not isinstance(entry, dict):
        return None, f"entry is {type(entry).__name__}, not an object"
    keys = set(entry)
    missing = COHORT_REQUIRED_KEYS - keys
    if missing:
        # A missing upper-bound key must never silently mean "open-ended".
        return None, f"missing keys {sorted(missing)}"
    unknown = keys - COHORT_REQUIRED_KEYS - COHORT_OPTIONAL_KEYS
    if unknown:
        return None, f"unknown keys {sorted(unknown)}"
    enabled = entry["enabled"]
    if not isinstance(enabled, bool):
        return None, f"enabled must be true or false, got {enabled!r}"
    model_id = entry["model_id"]
    if not isinstance(model_id, str) or not model_id.strip():
        return None, "model_id must be a non-empty string"
    sport = entry["sport"]
    if not isinstance(sport, str) or sport.strip().lower() not in COHORT_SPORTS:
        return None, f"sport must be one of {sorted(COHORT_SPORTS)}, got {sport!r}"
    market = entry["market"]
    if not isinstance(market, str) or market not in COHORT_MARKETS:
        return None, f"market must be one of {sorted(COHORT_MARKETS)}, got {market!r}"
    mode = entry["mode"]
    if not isinstance(mode, str) or mode not in COHORT_MODES:
        return None, f"mode must be exactly 'paper' or 'live', got {mode!r}"
    if _cohort_market_blocked(sport.strip().lower(), market, mode):
        return None, f"{sport}:{market} is blocked in code for {mode} auto-buyer cohorts"
    if "paper_twin" in entry and (
        not isinstance(entry["paper_twin"], bool) or (entry["paper_twin"] and mode != "paper")
    ):
        return (
            None,
            f"paper_twin must be true or false on a paper cohort, got {entry['paper_twin']!r} ({mode})",
        )
    flat_units: float | None = None
    if "flat_units" in entry:
        flat_units = _cohort_edge(entry["flat_units"])
        if flat_units is None or flat_units <= 0:
            return None, f"flat_units must be a finite number above 0, got {entry['flat_units']!r}"
    buy_window_minutes: float | None = None
    if "buy_window_minutes" in entry:
        buy_window_minutes = _cohort_edge(entry["buy_window_minutes"])
        if buy_window_minutes is None or not (
            COHORT_BUY_WINDOW_MIN_MINUTES <= buy_window_minutes <= COHORT_BUY_WINDOW_MAX_MINUTES
        ):
            bounds = f"[{COHORT_BUY_WINDOW_MIN_MINUTES:g}, {COHORT_BUY_WINDOW_MAX_MINUTES:g}]"
            return (
                None,
                f"buy_window_minutes must be a number in {bounds}, got {entry['buy_window_minutes']!r}",
            )
    minimum = _cohort_edge(entry["min_saved_edge"])
    ceiling = COHORT_EXECUTION_EDGE_CEILING
    floor = -ceiling
    if minimum is None or not floor <= minimum < ceiling:
        return (
            None,
            (
                f"min_saved_edge must be a finite number in [{floor:g}, {ceiling:g}), "
                f"got {entry['min_saved_edge']!r}"
            ),
        )
    raw_max = entry["max_saved_edge_exclusive"]
    maximum: float | None = None
    if raw_max is not None:
        maximum = _cohort_edge(raw_max)
        if maximum is None or not minimum < maximum <= ceiling:
            return None, f"max_saved_edge_exclusive must be null or in (min, {ceiling:g}], got {raw_max!r}"
    if mode == "live" and maximum is None:
        return None, "a live cohort needs a finite max_saved_edge_exclusive (no open-ended real money)"
    if not enabled:
        return None, None
    return BuyCohort(
        model_id.strip(),
        sport.strip().lower(),
        market,
        minimum,
        maximum,
        mode,
        flat_units,
        buy_window_minutes,
    ), None


def _parse_cohorts(state: dict[str, Any]) -> CohortParse:
    """Strict, fail-closed parse of the state file's ``cohorts`` list.

    Every bad entry is ignored and named in ``errors`` (and logged); a value that is not a list
    yields no cohorts. Two enabled cohorts of the same model/sport/market with overlapping windows
    are both dropped: a row must belong to at most one book of each mode. The one exception is a
    ``paper_twin`` paper cohort overlapping a live cohort: the twin deliberately buys the same rows
    in the paper book, whose caps and dedup never touch the live book.
    """
    if COHORTS_STATE_KEY not in state:
        return CohortParse((), ())
    raw = state.get(COHORTS_STATE_KEY)
    errors: list[str] = []
    candidates: list[tuple[int, BuyCohort]] = []
    if not isinstance(raw, list):
        errors.append(f"cohorts must be a list, got {type(raw).__name__}")
    else:
        for index, entry in enumerate(raw):
            cohort, error = _parse_one_cohort(entry)
            if error is not None:
                errors.append(f"cohorts[{index}]: {error}")
            elif cohort is not None:
                candidates.append((index, cohort))
    dropped: set[int] = set()
    for position, (index_a, a) in enumerate(candidates):
        for index_b, b in candidates[position + 1 :]:
            if (a.model_id, a.sport, a.market) != (b.model_id, b.sport, b.market):
                continue
            if a.mode != b.mode and raw[index_a if a.mode == "paper" else index_b].get("paper_twin") is True:
                continue
            a_max = math.inf if a.max_saved_edge_exclusive is None else a.max_saved_edge_exclusive
            b_max = math.inf if b.max_saved_edge_exclusive is None else b.max_saved_edge_exclusive
            if a.min_saved_edge < b_max and b.min_saved_edge < a_max:
                dropped.update({index_a, index_b})
                errors.append(f"cohorts[{index_a}] and cohorts[{index_b}]: overlapping windows, both dropped")
    for error in errors:
        logger.warning("auto-buyer cohort ignored: %s", error)
    kept = [(index, c) for index, c in candidates if index not in dropped]
    twins = frozenset(
        c.label
        for index, c in kept
        if c.mode == "paper" and isinstance(raw, list) and raw[index].get("paper_twin") is True
    )
    return CohortParse(tuple(c for _index, c in kept), tuple(errors), twins)


def _auto_buyer_sport_market(row: dict[str, Any]) -> tuple[str, str]:
    """Return a normalized sport/market pair for categorical execution gates."""
    model_id = str(row.get("model_id") or row.get("model_version") or "").lower()
    sport = str(row.get("league") or row.get("sport") or "").strip().lower()
    if not sport and model_id.startswith("mlb-"):
        sport = "mlb"
    elif not sport and model_id.startswith("nfl-"):
        sport = "nfl"
    elif not sport and model_id.startswith("tennis-"):
        sport = "tennis"

    market_type = str(row.get("market_type") or "").strip().lower().replace("_", "")
    if market_type == "ml":
        market_type = "moneyline"
    return sport, market_type


def _row_in_cohort(row: dict[str, Any], cohort: BuyCohort) -> bool:
    """True when a saved pick row belongs to ``cohort``, with decision-time quote evidence."""
    if cohort.sport not in COHORT_SPORTS or _cohort_market_blocked(cohort.sport, cohort.market, cohort.mode):
        return False
    if str(row.get("model_id") or row.get("model_version") or "") != cohort.model_id:
        return False
    if _auto_buyer_sport_market(row) != (cohort.sport, cohort.market):
        return False
    if str(row.get("status") or "").lower() != "open":
        return False
    provenance = str(row.get("market_quote_provenance") or "")
    # "decision_time_executable_quote" is the forecast's own timestamped Polymarket quote
    # (cli/forecast.py; NBA rows carry it), held to the same evidence as an archived BBO. A
    # sportsbook decision quote is not executable evidence and is refused.
    if provenance not in {"archived_two_sided_bbo", "decision_time_executable_quote", "indicative_slate"}:
        return False
    if provenance != "indicative_slate":
        if str(row.get("market_quote_timestamp_valid") or "").lower() not in {"true", "1"}:
            return False
        if not all(
            row.get(key)
            for key in (
                "market_quote_observed_at_utc",
                "market_snapshot_hash",
                "market_snapshot_archive_path",
            )
        ):
            return False
    elif str(row.get("market_quote_timestamp_valid") or "").lower() not in {"false", "0"}:
        return False
    try:
        edge = float(row["edge"])
    except (KeyError, TypeError, ValueError):
        return False
    if not cohort.contains(edge):
        return False
    if cohort.market in ("spread", "total"):
        try:
            line = float(row["line"])
        except (KeyError, TypeError, ValueError):
            return False
        if not math.isfinite(line):
            return False
    # Zero-unit rows are unquoted shadow rows with a manufactured edge; sizing would still lift
    # them to a one-share real order. Missing units keep the buyer's normal 1U default.
    units = row.get("units")
    if units is not None and not (isinstance(units, str) and not units.strip()):
        try:
            parsed_units = float(units)
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(parsed_units) and parsed_units > 0):
            return False
    return True
