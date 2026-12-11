"""Leaf helpers split out of forecast.py (no clock/slate call sites, so no test-patch targets)."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from ..domain import (
    EASTERN,
    parse_utc,
)
from ..pricing import MAIN_LINE_ASK_BAND, implied_probability

logger = logging.getLogger("model_prediction.cli")


STANDARD_LAY_ASK = round(implied_probability(-110), 6)

# The v7.1 ids are the v7 engines plus a probability_logit_slope in the artifact: same
# class, same replay method, same margin and total; only the served cover/over price moves.
NFL_SPREAD_V7_FAMILY = (
    "nfl-spread-structural-v7",
    "nfl-spread-structural-v7.1",
    "nfl-spread-structural-v7.2",
)
NFL_TOTAL_V7_FAMILY = ("nfl-total-structural-v7", "nfl-total-structural-v7.1")
# Every id the NFL slates have an engine branch for. The slate serves the champion when
# it is one of these and NFL_DEFAULT_SERVING_VERSION otherwise.
NFL_SERVABLE_MODEL_VERSIONS: dict[str, tuple[str, ...]] = {
    "spread": (*NFL_SPREAD_V7_FAMILY, "nfl-spread-structural-v6", "nfl-spread-structural-v5"),
    "total": (*NFL_TOTAL_V7_FAMILY, "nfl-total-structural-v6", "nfl-total-structural-v5"),
}
NFL_DEFAULT_SERVING_VERSION = {"spread": "nfl-spread-structural-v7", "total": "nfl-total-structural-v7"}


def _main_call_eligible(eligibility: Any, *, edge: float, min_edge: float, max_edge: float) -> bool:
    """Main-ledger admission predicate for the NFL spread/total paths.

    A ``_downgrade_unserved()`` eligibility keeps ``decision == "CALL"`` so the
    row still logs to Flat with units, but marks it ``RESEARCH_OBSERVATION``.
    ``ledger.append_evaluated``'s Main branch then relabels whatever reaches it
    as QUALIFIED, so a Main gate that tested only ``decision`` admitted
    unqualified-input and unregistered-model research rows as QUALIFIED calls
    (21 such Main rows, 2026-11-02..09). The downgrade is only visible here,
    before the ledger, so this is where the record type must be checked.
    """
    return eligibility.decision == "CALL" and eligibility.qualified and min_edge <= edge <= max_edge


_NFL_PARTIAL_MARKET_TOKENS = ("-1h-", "-2h-", "-1q-", "-2q-", "-3q-", "-4q-", "-tt-", "-tt1h-", "-tt2h-")
# A main line's long ask sits near 50% by construction; outside this band the row is
# an alternate rung or a placeholder, never the game's spread/total.
NFL_MAIN_LINE_ASK_BAND = MAIN_LINE_ASK_BAND
# Largest tolerated distance between a Polymarket line and the sportsbook consensus
# before the contract is treated as an alternate rather than the main line.
NFL_SPREAD_MAX_LINE_GAP = 6.0
NFL_TOTAL_MAX_LINE_GAP = 7.0


def _is_nfl_spread_row(row: dict[str, Any]) -> bool:
    """The rows the NFL spread slate keeps from a day's snapshot file."""
    return row.get("market_type") == "spread" or "spread" in str(row.get("market_slug", "")).lower()


def _is_nfl_total_row(row: dict[str, Any]) -> bool:
    """The rows the NFL total slate keeps from a day's snapshot file."""
    return (
        row.get("market_type") in ("total", "over_under")
        or "total" in str(row.get("market_slug", "")).lower()
        or "over" in str(row.get("market_slug", "")).lower()
    )


def _cached_team_match(match: Callable[[str, str], bool]) -> Callable[[str, str], bool]:
    """Memoize a pure ``(team, side description) -> bool`` matcher for one slate.

    A day file holds thousands of rows but only a few dozen distinct team strings, and the
    candidate scan asked the (tokenizing) matcher the same question for every row.
    """
    answers: dict[tuple[str, str], bool] = {}

    def cached(team_name: str, side_description: str) -> bool:
        key = (team_name, side_description)
        answer = answers.get(key)
        if answer is None:
            answer = answers[key] = match(team_name, side_description)
        return answer

    return cached


def _rows_by_start_minute(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group quote rows by the minute-resolution start key the slates match events on.

    The slates asked ``str(row["event_start_utc"])[:16] == str(event["date"])[:16]`` of every
    row for every event, after paying for team-name matching on each. Grouping once keeps
    each group in file order, so the per-event candidate list is the same list.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get("event_start_utc") or "")[:16], []).append(row)
    return groups


def _nfl_serving_calibrator(model_version: str, market: str, data_root: str | Path) -> Any | None:
    """The fitted calibrator for (model, market) if -- and only if -- its own artifact passes
    the serving guard that calibration_pipeline.calibrate_for_serving applies for the buyer:
    a non-identity champion, at least MIN_SERVING_SAMPLE outcomes, and an out-of-fold Brier
    that beats the raw model by MIN_SERVING_BRIER_IMPROVEMENT. Anything else returns None
    and the raw engine probability is served. Returns the load_calibrator_artifact object so
    the row carries the artifact's file hash, which validate_decision_snapshot re-checks at
    request time and at settlement."""
    from ..calibration_pipeline import load_serving_calibrator

    calibrator, _decision = load_serving_calibrator(
        model_version, market, roots=(Path(data_root) / "calibration",)
    )
    return calibrator


def _apply_serving_calibrator(
    raw_probability: float,
    calibrator: Any | None,
    *,
    default_method: str,
    model_version: str,
    model_artifact_hash: str,
) -> tuple[float, str, str, str]:
    """(served_probability, calibration_method, calibration_version, calibration_artifact_hash).

    Without a calibrator the row keeps the engine's own identity labels so the scalar
    replay knows no transform was applied. The served value is NOT clamped: the replay
    recomputes raw -> transform and compares to 2e-6, so any extra step here would make
    every calibrated pick fail validate() and vanish into `skipped`."""
    if calibrator is None:
        return raw_probability, default_method, model_version, model_artifact_hash
    meta = calibrator.metadata
    return (
        float(calibrator.transform(raw_probability)),
        meta.calibration_method,
        meta.calibration_version,
        meta.artifact_hash,
    )


def _select_nfl_spread_market(
    candidates: list[dict],
    *,
    reference_line: float | None = None,
    row_line: Callable[[dict], float] | None = None,
    max_line_gap: float = NFL_SPREAD_MAX_LINE_GAP,
) -> dict | None:
    """Pick the NFL spread quote to price. See _select_latest_balanced_market."""
    return _select_latest_balanced_market(
        candidates, reference_line=reference_line, row_line=row_line, max_line_gap=max_line_gap
    )


def _select_nfl_total_market(
    candidates: list[dict],
    *,
    reference_line: float | None = None,
    max_line_gap: float = NFL_TOTAL_MAX_LINE_GAP,
) -> dict | None:
    """Pick the NFL total quote to price. See _select_latest_balanced_market.

    Rejects quarter/half/team-total slugs; totals keep their line as-is, so no
    row_line transform is needed.
    """
    return _select_latest_balanced_market(
        candidates, reference_line=reference_line, max_line_gap=max_line_gap
    )


def _select_latest_balanced_market(
    candidates: list[dict],
    *,
    reference_line: float | None = None,
    row_line: Callable[[dict], float] | None = None,
    max_line_gap: float | None = None,
    ask_band: tuple[float, float] = NFL_MAIN_LINE_ASK_BAND,
) -> dict | None:
    """Latest two-sided quote per contract, then the main line.

    "Main line" means: within `ask_band` on the long side (a placeholder rung at a
    91% ask is not a market, whatever its line), and when a sportsbook
    `reference_line` is known, within `max_line_gap` of it and nearest to it; ties
    and the no-reference case fall back to the long ask nearest 50%.

    Why (2026-11-12): before the main line was listed, Polymarket carried only +17.5
    to +30.5 alternates for WAS at NYG and the "most balanced" rule priced the +17.5
    at a 91% ask as the game's spread, and a 23.5 total at an 8% ask. The consensus
    line (-2.5 / 40.5) was on the same scoreboard event the whole time.
    """
    partial_tokens = _NFL_PARTIAL_MARKET_TOKENS
    latest_by_contract: dict[str, dict] = {}
    for row in candidates:
        slug = str(row.get("market_slug") or "")
        if (
            not slug
            or any(token in slug.lower() for token in partial_tokens)
            or row.get("line") is None
            or not isinstance(row.get("long"), dict)
            or not isinstance(row.get("short"), dict)
            or row["long"].get("ask") is None
            or row["short"].get("ask") is None
        ):
            continue
        try:
            long_ask = float(row["long"]["ask"])
            short_ask = float(row["short"]["ask"])
            observed = parse_utc(str(row.get("observed_at_utc") or ""))
        except (TypeError, ValueError):
            continue
        if not (0 < long_ask < 1 and 0 < short_ask < 1):
            continue
        previous = latest_by_contract.get(slug)
        if previous is None or observed > parse_utc(str(previous["observed_at_utc"])):
            latest_by_contract[slug] = row
    if not latest_by_contract:
        return None
    low, high = ask_band
    # Both sides: a rung quoted 2c bid / 49c ask passes a long-only band but has no
    # market behind it (NBA BKN@MEM 2026-11-14 priced its under at 98c that way).
    plausible = [
        row
        for row in latest_by_contract.values()
        if low <= float(row["long"]["ask"]) <= high and low <= float(row["short"]["ask"]) <= high
    ]
    if not plausible:
        return None

    def _balance(row: dict) -> float:
        return abs(float(row["long"]["ask"]) - 0.5)

    if reference_line is None:
        return min(plausible, key=_balance)
    line_of = row_line or (lambda row: float(row["line"]))
    scored: list[tuple[float, float, dict]] = []
    for row in plausible:
        try:
            gap = abs(line_of(row) - float(reference_line))
        except (TypeError, ValueError):
            continue
        if max_line_gap is not None and gap > max_line_gap:
            continue
        scored.append((gap, _balance(row), row))
    if not scored:
        return None
    return min(scored, key=lambda item: (item[0], item[1]))[2]


def _nfl_is_neutral_site(event: dict) -> bool:
    """Determine whether an NFL game is played at a neutral site (international series, etc.)."""
    comp = (event.get("competitions") or [{}])[0]
    is_neutral_site = bool(comp.get("neutralSite", False))
    if not is_neutral_site:
        venue = comp.get("venue") or {}
        address = venue.get("address") or {}
        country = str(address.get("country") or "").strip().upper()
        city = str(address.get("city") or "").strip().lower()
        venue_name = str(venue.get("fullName") or "").strip().lower()
        if (
            country
            and country not in ("USA", "US", "UNITED STATES")
            or any(
                kw in city
                for kw in ("london", "munich", "frankfurt", "são paulo", "sao paulo", "mexico city")
            )
            or any(
                kw in venue_name
                for kw in (
                    "tottenham",
                    "wembley",
                    "twickenham",
                    "allianz arena",
                    "deutsche bank park",
                    "arena corinthians",
                    "estadio azteca",
                )
            )
        ):
            is_neutral_site = True
    return is_neutral_site


def _nfl_situational_features(
    history: list,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Extract point-in-time last game dates and starting QBs for NFL teams."""
    team_last_date: dict[str, Any] = {}
    team_starters: dict[str, str] = {}
    for g in history:
        try:
            g_dt = parse_utc(str(g.event_start_utc)).astimezone(EASTERN).date()
            team_last_date[g.home_team] = g_dt
            team_last_date[g.away_team] = g_dt
            if getattr(g, "home_starter_name", None) and g.home_starter_name != "Unknown":
                team_starters[g.home_team] = g.home_starter_name
            if getattr(g, "away_starter_name", None) and g.away_starter_name != "Unknown":
                team_starters[g.away_team] = g.away_starter_name
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    return team_last_date, team_starters


def _nfl_inputs_fresh(
    *,
    qb_update_utc: str | None,
    last_game_date: date | None,
    injury_observed_utc: str | None,
    observed_at: datetime,
    max_age_hours: float,
) -> bool:
    """Are one team's projected-QB and injury inputs current enough to qualify a call?

    The projected QB1 comes from nflverse's depth chart, which publishes at its
    own cadence (one timestamp per week is normal), so the right test is
    ordering, not recency: it must be known at the decision time and published
    on/after the team's last game, so it reflects post-game changes. Injury
    captures run every daily cycle, so they get a plain age window.

    Replaces ``parse_utc(x).date() == observed_at.date()`` on both fields,
    which qualified or disqualified the same inputs depending on the run's
    time of day (the 00:30 ET run could never qualify; a 23:00Z run crossing
    midnight flipped mid-cycle) -- a date-granularity test on datetime data.
    """
    if not qb_update_utc or not injury_observed_utc:
        return False
    try:
        qb_update = parse_utc(str(qb_update_utc))
        injuries = parse_utc(str(injury_observed_utc))
    except (TypeError, ValueError):
        return False
    if qb_update > observed_at or injuries > observed_at:
        return False  # future-dated inputs are a PIT violation, never "fresh"
    if last_game_date is not None and qb_update.astimezone(EASTERN).date() < last_game_date:
        return False
    return (observed_at - injuries) <= timedelta(hours=max_age_hours)


def _nfl_venue_weather(event: dict) -> tuple[bool, float, float]:
    """Extract dome status, wind speed, and temperature from NFL event."""
    comp = (event.get("competitions") or [{}])[0]
    venue = comp.get("venue") or {}
    is_dome = bool(venue.get("indoor", False)) or any(
        d in str(venue.get("fullName") or "").lower()
        for d in (
            "dome",
            "mercedes-benz",
            "ford field",
            "allegiant",
            "at&t stadium",
            "lucas oil",
            "nrg stadium",
            "u.s. bank",
            "state farm",
            "sofi",
        )
    )
    weather = comp.get("weather") or {}
    wind_mph = float(weather.get("windSpeed") or (0.0 if is_dome else 5.0))
    temperature_f = float(weather.get("temperature") or (70.0 if is_dome else 65.0))
    return is_dome, wind_mph, temperature_f


NFL_DIVISIONS: dict[str, str] = {
    "Buffalo Bills": "AFC_East",
    "Miami Dolphins": "AFC_East",
    "New England Patriots": "AFC_East",
    "New York Jets": "AFC_East",
    "Baltimore Ravens": "AFC_North",
    "Cincinnati Bengals": "AFC_North",
    "Cleveland Browns": "AFC_North",
    "Pittsburgh Steelers": "AFC_North",
    "Houston Texans": "AFC_South",
    "Indianapolis Colts": "AFC_South",
    "Jacksonville Jaguars": "AFC_South",
    "Tennessee Titans": "AFC_South",
    "Denver Broncos": "AFC_West",
    "Kansas City Chiefs": "AFC_West",
    "Las Vegas Raiders": "AFC_West",
    "Los Angeles Chargers": "AFC_West",
    "Dallas Cowboys": "NFC_East",
    "New York Giants": "NFC_East",
    "Philadelphia Eagles": "NFC_East",
    "Washington Commanders": "NFC_East",
    "Chicago Bears": "NFC_North",
    "Detroit Lions": "NFC_North",
    "Green Bay Packers": "NFC_North",
    "Minnesota Vikings": "NFC_North",
    "Atlanta Falcons": "NFC_South",
    "Carolina Panthers": "NFC_South",
    "New Orleans Saints": "NFC_South",
    "Tampa Bay Buccaneers": "NFC_South",
    "Arizona Cardinals": "NFC_West",
    "Los Angeles Rams": "NFC_West",
    "San Francisco 49ers": "NFC_West",
    "Seattle Seahawks": "NFC_West",
}


def _nfl_is_division_game(home_team: str, away_team: str) -> bool:
    """Return True if both teams belong to the same NFL division."""
    h_div = NFL_DIVISIONS.get(home_team)
    a_div = NFL_DIVISIONS.get(away_team)
    return h_div is not None and h_div == a_div


def _load_nfl_injuries_known_at(
    data_root: str | Path, observed_at: datetime
) -> tuple[list[dict[str, Any]], dict[str, str] | None]:
    """Return only verified, as-of injury entries and their source identity."""
    snap_dir = Path(data_root) / "availability" / "nfl" / "espn_injury_snapshots"
    if not snap_dir.exists():
        return [], None
    candidates = []
    for p in snap_dir.glob("*/*.json"):
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            expected_hash = data.pop("snapshot_sha256", None)
            if not expected_hash:
                continue
            obs = parse_utc(data.get("observed_at_utc", ""))
            if obs <= observed_at:
                candidates.append((obs, data, expected_hash, str(p)))
        except (json.JSONDecodeError, KeyError, ValueError, OSError):
            continue
    candidates.sort(key=lambda c: c[0])
    # Newest first, and a snapshot is hashed only when it is reached: the answer is the newest
    # snapshot that verifies, so hashing all ~400 of them (a re-serialisation of ~400 KB each,
    # the bulk of this function's cost) only to keep the last one verified nothing extra.
    for obs, data, digest, path in reversed(candidates):
        try:
            actual = hashlib.sha256(
                json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
        except ValueError:
            continue
        if actual == digest:
            return data.get("entries", []), {
                "observed_at_utc": obs.isoformat(),
                "sha256": digest,
                "path": path,
            }
    return [], None


def _espn_spread_no_vig_ask(first_odds: dict[str, Any], selection: str) -> float:
    """De-vigged ESPN consensus spread price for `selection`, falling back to the raw
    one-sided implied probability when the other side's close odds aren't available --
    ESPN's two-sided spread odds carry the same vig as moneyline, so pricing off one
    side alone (as this previously did) systematically overstates edge."""
    from ..learned_forward import _safe_odds_int

    ps_obj = first_odds.get("pointSpread") or {}
    sel_odds = _safe_odds_int((ps_obj.get(selection) or {}).get("close", {}).get("odds"))
    other_side = "away" if selection == "home" else "home"
    other_odds = _safe_odds_int((ps_obj.get(other_side) or {}).get("close", {}).get("odds"))
    if sel_odds is None:
        return STANDARD_LAY_ASK
    sel_prob = round(implied_probability(sel_odds), 6)
    if other_odds is None:
        return sel_prob
    other_prob = round(implied_probability(other_odds), 6)
    total = sel_prob + other_prob
    if total <= 0:
        return sel_prob
    return round(sel_prob / total, 6)
