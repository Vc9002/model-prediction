"""Operational adapter for the existing NCAAB tempo model."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import unicodedata
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from .calibration import IdentityCalibrator
from .college_contract_evidence import build_candidate_evidence, save_candidate_evidence
from .config import PROJECT_ROOT
from .data_sources.espn import ESPNClient
from .data_sources.ncaab_boxscores import player_box_root
from .data_sources.polymarket_us import PolymarketUSClient, probability_to_american
from .domain import League, MarketType, ModelOrigin, PickRequest, parse_utc, utc_now
from .eligibility import EligibilityResult
from .entities import CanonicalTeam
from .feature_capture import contract_snapshot_json
from .features.base import FeatureStore
from .features.ncaab_player_availability import (
    PlayerBoxIndex,
    in_progress_starts,
    ncaab_season_year,
    p1_margin_adjustment,
)
from .ledger import DuplicatePickError, defer_sqlite_xlsx_exports
from .models.basketball import UpcomingGame
from .models.ncaab_spread_v5 import ncaab_spread_v5_model
from .models.ncaab_spread_v6 import (
    NCAAB_MONEYLINE_V7M_VERSION,
    NCAAB_SPREAD_V7_VERSION,
    ncaab_moneyline_v7m_model,
    ncaab_spread_v6_model,
    ncaab_spread_v7_model,
)
from .models.ncaab_spread_v8 import NCAAB_SPREAD_V8_VERSION, ncaab_spread_v8_model
from .models.ncaab_spread_v10 import NCAAB_SPREAD_V10_VERSION, ncaab_spread_v10_model
from .models.ncaab_spread_v11 import NCAAB_SPREAD_V11_VERSION, ncaab_spread_v11_model
from .models.ncaab_total_v5 import ncaab_total_v5_model
from .models.ncaab_total_v6 import ncaab_total_v6_model
from .models.ncaab_total_v10 import NCAAB_TOTAL_V10_VERSION, ncaab_total_v10_model
from .models.ncaab_total_v11 import NCAAB_TOTAL_V11_VERSION, ncaab_total_v11_model
from .production_registry import ProductionModelRegistry

_logger = logging.getLogger(__name__)

ncaab_spread_model = ncaab_spread_v6_model
ncaab_total_model = ncaab_total_v6_model
ncaab_model = ncaab_spread_v6_model


def _main_sample_eligible(current_season_sample: object, required_games: int) -> bool:
    """Require the configured current-season sample before Main admission."""
    if required_games <= 0:
        return True
    return (
        isinstance(current_season_sample, (int, float))
        and not isinstance(current_season_sample, bool)
        and current_season_sample >= required_games
    )


def _ncaab_champion_ids(registry: ProductionModelRegistry) -> tuple[str | None, str | None]:
    """(moneyline, spread) champion ids; one spread-model instance prices both markets.

    The spread champion selects the engine (ncaab-spread-v7 = v7 factory). The moneyline champion is
    either the same id or ncaab-moneyline-v7m, which is the ncaab-spread-v7 instance with a margin-only
    moneyline and so exists only over a v7 spread champion; any other pairing fails closed. Serving
    follows the champion map, so model_promotion promote/rollback alone switches it; see cfb_model()
    for the NCAAF precedent.
    """
    ids = {m: getattr(registry.champion("NCAAB", m), "model_id", None) for m in ("moneyline", "spread")}
    same = ids["moneyline"] == ids["spread"] and ids["spread"] != NCAAB_MONEYLINE_V7M_VERSION
    margin_only_over_v7 = (
        ids["moneyline"] == NCAAB_MONEYLINE_V7M_VERSION and ids["spread"] == NCAAB_SPREAD_V7_VERSION
    )
    if not (same or margin_only_over_v7):
        raise ValueError(
            "NCAAB moneyline and spread champions must name one spread model, or "
            f"{NCAAB_MONEYLINE_V7M_VERSION} over {NCAAB_SPREAD_V7_VERSION}, got {ids}"
        )
    return ids["moneyline"], ids["spread"]


def _ncaab_tempo_model(model_id: str) -> Any:
    """Legacy NCAAB tempo rollback factory (v1/v2/v3)."""
    from .models.basketball_leagues import ncaab_model as ncaab_v1_model
    from .models.basketball_leagues import ncaab_v2_model, ncaab_v3_model

    factories = {
        "ncaab-tempo-v1": ncaab_v1_model,
        "ncaab-tempo-v2": ncaab_v2_model,
        "ncaab-tempo-v3": ncaab_v3_model,
    }
    return factories[model_id]()


def _ncaab_serving_spread_model(registry: ProductionModelRegistry) -> Any:
    """The one instance that prices NCAAB moneyline and spread, chosen by the champion map."""
    moneyline_champion_id, spread_champion_id = _ncaab_champion_ids(registry)
    if moneyline_champion_id == NCAAB_MONEYLINE_V7M_VERSION:
        return ncaab_moneyline_v7m_model()
    if spread_champion_id == NCAAB_SPREAD_V11_VERSION:
        return ncaab_spread_v11_model()
    if spread_champion_id == NCAAB_SPREAD_V10_VERSION:
        return ncaab_spread_v10_model()
    if spread_champion_id == NCAAB_SPREAD_V8_VERSION:
        return ncaab_spread_v8_model()
    if spread_champion_id == NCAAB_SPREAD_V7_VERSION:
        return ncaab_spread_v7_model()
    if spread_champion_id == "ncaab-spread-v5":
        return ncaab_spread_v5_model()
    if spread_champion_id in ("ncaab-tempo-v1", "ncaab-tempo-v2", "ncaab-tempo-v3"):
        return _ncaab_tempo_model(spread_champion_id)
    if ncaab_model in (ncaab_spread_v5_model, ncaab_spread_v6_model):
        return ncaab_spread_model()
    return ncaab_model()


def _ncaab_serving_total_model(
    registry: ProductionModelRegistry,
    *,
    default_factory: Any | None = None,
) -> Any:
    """The instance that prices NCAAB totals, chosen by the champion map."""
    total_champion_id = getattr(registry.champion("NCAAB", "total"), "model_id", None)
    if total_champion_id == NCAAB_TOTAL_V11_VERSION:
        return ncaab_total_v11_model()
    if total_champion_id == NCAAB_TOTAL_V10_VERSION:
        return ncaab_total_v10_model()
    if total_champion_id == "ncaab-total-v5":
        return ncaab_total_v5_model()
    if total_champion_id in ("ncaab-tempo-v1", "ncaab-tempo-v2", "ncaab-tempo-v3"):
        return _ncaab_tempo_model(total_champion_id)
    factory = ncaab_total_model if default_factory is None else default_factory
    return factory()


def _market_identity(model: Any, kind: str) -> tuple[str, str]:
    """(model_version, model_artifact_hash) that rows of market ``kind`` carry.

    ncaab-moneyline-v7m serves the moneyline off the ncaab-spread-v7 instance under its own id and
    hash; every other row is labelled with the instance's own version and hash.
    """
    if kind == "moneyline" and getattr(model, "moneyline_version", None):
        return str(model.moneyline_version), str(getattr(model, "moneyline_artifact_hash", "") or "")
    return str(model.version), str(getattr(model, "model_artifact_hash", "") or "")


def _load_ncaab_calibrators(
    data_root: Path | str, versions: dict[str, str]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Guarded serving calibrators per market kind, plus the per-kind guard decision.

    Goes through calibration_pipeline.load_serving_calibrator, the guard every other serving path
    uses (own-model fit provenance, MIN_SERVING_SAMPLE, out-of-fold Brier gain). The NCAAB forward
    used the bare loader until 2026-11-21, so the served transform flipped between beta, temperature,
    platt and identity from one Daily refit to the next. A refused or unreadable calibrator serves
    identity (the raw probability); nothing here may kill the slate.
    """
    from .calibration_pipeline import load_serving_calibrator

    calibrators: dict[str, Any] = {}
    decisions: dict[str, dict[str, Any]] = {}
    for kind_key, mv in versions.items():
        try:
            calibrator, decision = load_serving_calibrator(
                mv, kind_key, roots=(Path(data_root) / "calibration",)
            )
        except Exception as exc:  # noqa: BLE001 - a calibrator problem must degrade to raw, never raise
            calibrator, decision = None, {"model_version": mv, "market": kind_key, "applied": False}
            decision["reason"] = f"guard_error:{type(exc).__name__}"
        calibrators[kind_key] = calibrator if calibrator is not None else IdentityCalibrator(mv)
        decisions[kind_key] = decision
    return calibrators, decisions


def _served_probability(calibrator: Any, raw_probability: float) -> float:
    """The calibrated probability, or the raw one when the transform fails or leaves (0, 1)."""
    try:
        mapped = float(calibrator.transform(raw_probability))
    except (ArithmeticError, TypeError, ValueError):
        return raw_probability
    return mapped if math.isfinite(mapped) and 0.0 < mapped < 1.0 else raw_probability


def _normalize_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ASCII", "ignore").decode("utf-8")
    s = s.lower().replace("&", "and").replace(".", "").replace("'", "").replace("-", " ")
    return re.sub(r"\s+", " ", s).strip()


_NCAAB_ALIASES: dict[str, str] = {
    "miami (fl)": "miami hurricanes",
    "miami fl": "miami hurricanes",
    "miami": "miami hurricanes",
    "florida": "florida gators",
    "north carolina": "north carolina tar heels",
    "penn state": "penn state nittany lions",
    "illinois": "illinois fighting illini",
    "oklahoma": "oklahoma sooners",
    "minnesota": "minnesota golden gophers",
    "north dakota": "north dakota fighting hawks",
    "louisiana": "louisiana ragin cajuns",
    "la tech": "louisiana tech bulldogs",
    "louisiana tech": "louisiana tech bulldogs",
    "louisiana monroe": "ul monroe warhawks",
    "ul monroe": "ul monroe warhawks",
    "maryland eastern shore": "maryland eastern shore hawks",
    "fdu": "fairleigh dickinson knights",
    "usc upstate": "south carolina upstate spartans",
    "central connecticut state": "central connecticut blue devils",
    "central connecticut": "central connecticut blue devils",
    "maine": "maine black bears",
    "st thomas (mn)": "st thomas tommies",
    "st thomas mn": "st thomas tommies",
    "saint thomas": "st thomas tommies",
    # History and ESPN call UConn "UConn Huskies"; the old target "connecticut" matched nothing
    # by name and fell onto "Central Connecticut Blue Devils" (2026-11-18, five ledger games).
    "uconn": "uconn huskies",
    "connecticut": "uconn huskies",
    "connecticut huskies": "uconn huskies",
    "nc state": "nc state wolfpack",
    "penn": "pennsylvania quakers",
    "ole miss": "ole miss rebels",
    "pitt": "pittsburgh panthers",
    "pittsburgh": "pittsburgh panthers",
    "ucf": "ucf knights",
    "usf": "south florida bulls",
    "byu": "byu cougars",
    "smu": "smu mustangs",
    "tcu": "tcu horned frogs",
    "lsu": "lsu tigers",
    "vcu": "vcu rams",
    "unc": "north carolina tar heels",
    "unlv": "unlv rebels",
    "utep": "utep miners",
    "utsa": "utsa roadrunners",
    # History calls the flagship "Massachusetts Minutemen"; the old target "umass minutemen" matched
    # nothing, so school-only "UMass" fell to token-subset ranking and landed on "UMass Boston Beacons"
    # (a non-D1 school, 2026-11-03/06). "Rutgers" alone lost the same ranking to Rutgers-Camden
    # because that history name repeats its own token.
    "umass": "massachusetts minutemen",
    "umass minutemen": "massachusetts minutemen",
    "rutgers": "rutgers scarlet knights",
    "liu": "long island university sharks",
    # Polymarket abbreviations whose school+mascot lands on an old-name history record ("UCA Bears")
    # that is not in the D1 map; current-season history and the map use the full names (2026-11-21).
    "uca": "central arkansas bears",
    "uncw": "unc wilmington seahawks",
    "nau": "northern arizona lumberjacks",
    # Polymarket spellings that declined as non-D1 every slate through 2026-11-25 (0 ledger games since
    # 11-15 against 4 ESPN games each). Targets checked against the history names and the D1 map on
    # 2026-11-26. "delaware state" needs no entry: it is a different normalized school key.
    "appalachian state": "app state mountaineers",
    "nm state": "new mexico state aggies",
    "delaware": "delaware blue hens",
    "grambling state": "grambling tigers",
    "southeastern louisiana": "se louisiana lions",
    "iu indy": "iu indianapolis jaguars",
}


def _is_line_text(text: str) -> bool:
    return any(c in text for c in "+-0123456789")


def _away_home_sides(market: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    sides = market.get("sides", [])
    away = next((s for s in sides if s.get("selection") == "away"), None)
    home = next((s for s in sides if s.get("selection") == "home"), None)
    return away, home


def _event_team_names(event: dict[str, Any]) -> tuple[str | None, str | None, str, str]:
    """(away school, home school, away mascot, home mascot) from a Polymarket event.

    The school comes from the first market naming both teams, as before. The mascot is searched in
    every market for that same school: spread sides describe a line ("+15.50"), and 49 of 57 events on
    the 2026-11-21 slate listed a spread first, so taking only the first market dropped the mascot and
    an ambiguous school ("Cornell": Big Red vs the non-D1 Cornell (IA) Rams) fell out as non-D1.
    """
    away_school: str | None = None
    home_school: str | None = None
    from_team_fields = False
    for market in event.get("markets", []):
        a_side, h_side = _away_home_sides(market)
        if not (a_side and h_side):
            continue
        if a_side.get("team") and h_side.get("team"):
            away_school, home_school = str(a_side["team"]), str(h_side["team"])
            from_team_fields = True
            break
        desc_a, desc_h = str(a_side.get("description") or ""), str(h_side.get("description") or "")
        if desc_a and desc_h and not _is_line_text(desc_a) and not _is_line_text(desc_h):
            away_school, home_school = desc_a, desc_h
            break

    away_mascot = ""
    home_mascot = ""
    if from_team_fields:
        for market in event.get("markets", []):
            a_side, h_side = _away_home_sides(market)
            if not (a_side and h_side):
                continue
            desc_a, desc_h = str(a_side.get("description") or ""), str(h_side.get("description") or "")
            if not away_mascot and a_side.get("team") == away_school and desc_a and not _is_line_text(desc_a):
                away_mascot = desc_a
            if not home_mascot and h_side.get("team") == home_school and desc_h and not _is_line_text(desc_h):
                home_mascot = desc_h
            if away_mascot and home_mascot:
                break

    if not away_school:
        title = event.get("title", "")
        for sep in (" vs. ", " vs ", " at ", " @ "):
            if sep in title:
                parts = title.split(sep)
                if len(parts) == 2:
                    away_school, home_school = parts[0].strip(), parts[1].strip()
                    break
    return away_school, home_school, away_mascot, home_mascot


def _mascot_contradicts(candidate_key: str, school_tokens: set[str], mascot_tokens: set[str]) -> bool:
    """True when a known mascot shares no token with what the candidate adds after the school words.

    229923 "Harvard vs. Chicago" on 2026-11-08 priced the D3 UChicago Maroons as Chicago State
    Cougars (Harvard 65.4%) through the unique-prefix rule. Point Skyhawks, Morris Hornets and
    Greensboro Pride fell into the token-subset rule the same way (audit 261126-uwm WP2). Without a
    mascot there is nothing to contradict, so school-only resolution is unchanged.
    """
    if not mascot_tokens:
        return False
    return mascot_tokens.isdisjoint(set(candidate_key.split()) - school_tokens)


def _resolve_ncaab_team(
    school: str,
    mascot: str,
    names: set[str],
    normalized_names: dict[str, str],
) -> str:
    norm_school = _normalize_name(school)
    norm_mascot = _normalize_name(mascot) if mascot and not any(c in mascot for c in "+-0123456789") else ""
    school_tokens = set(norm_school.split())
    mascot_tokens = set(norm_mascot.split())

    if norm_school in _NCAAB_ALIASES:
        target = _NCAAB_ALIASES[norm_school]
        # Exact name, then whole-word prefix. Never `target in k`: a short alias target is a
        # substring of other schools ("connecticut" in "central connecticut blue devils"), and the
        # first such name in dict order won. A miss falls through to the general matching below.
        for k, v in normalized_names.items():
            if k == target:
                return v
        for k, v in normalized_names.items():
            if k.startswith(target + " "):
                return v

    if norm_mascot:
        combined = f"{norm_school} {norm_mascot}"
        if combined in normalized_names:
            return normalized_names[combined]
        for k, v in normalized_names.items():
            if k == combined:
                return v

    # Uniqueness and ranking below run on the unfiltered candidate lists; only the single winner is
    # rejected on a mascot contradiction, so no pair that is ambiguous today becomes resolvable.
    exact_prefix = [(k, v) for k, v in normalized_names.items() if k.startswith(norm_school + " ")]
    if len(exact_prefix) == 1 and not _mascot_contradicts(exact_prefix[0][0], school_tokens, mascot_tokens):
        return exact_prefix[0][1]

    if norm_mascot:
        mascot_cands = [
            v for k, v in normalized_names.items() if k.endswith(" " + norm_mascot) and norm_school in k
        ]
        if len(mascot_cands) == 1:
            return mascot_cands[0]

    st_variant = ""
    if norm_school.startswith("saint "):
        st_variant = "st " + norm_school[6:]
    elif norm_school.startswith("st "):
        st_variant = "saint " + norm_school[3:]
    if st_variant:
        cands = [(k, v) for k, v in normalized_names.items() if k.startswith(st_variant + " ")]
        if len(cands) == 1 and not _mascot_contradicts(cands[0][0], set(st_variant.split()), mascot_tokens):
            return cands[0][1]

    ranked = []
    for k, v in normalized_names.items():
        k_tokens = set(k.split())
        if school_tokens.issubset(k_tokens):
            diff = len(k_tokens) - len(school_tokens)
            ranked.append((diff, k, v))
    ranked.sort(key=lambda x: x[0])
    if (
        ranked
        and (len(ranked) == 1 or ranked[0][0] < ranked[1][0])
        and not _mascot_contradicts(ranked[0][1], school_tokens, mascot_tokens)
    ):
        return ranked[0][2]

    if school in names:
        return school
    combined_raw = f"{school} {mascot}".strip() if norm_mascot else school
    if combined_raw in names:
        return combined_raw

    return combined_raw


def _resolve_espn_team(team: dict[str, Any], names: set[str], normalized_names: dict[str, str]) -> str:
    school = team.get("location") or team.get("displayName", "")
    return _resolve_ncaab_team(school, team.get("name", ""), names, normalized_names)


def _espn_home_teams(
    board: dict[str, Any], names: set[str], normalized_names: dict[str, str]
) -> dict[frozenset[str], str]:
    """ESPN's home team for each non-neutral board game, keyed by the pairing in resolved names.

    A game whose sides do not resolve to two teams, or a pairing listed both ways round, has no entry.
    """
    homes: dict[frozenset[str], set[str]] = {}
    for event in board.get("events", []):
        competitions = event.get("competitions") or []
        if not competitions or competitions[0].get("neutralSite", False):
            continue
        sides = {
            c["homeAway"]: _resolve_espn_team(c["team"], names, normalized_names)
            for c in competitions[0].get("competitors", [])
            if c.get("team") and c.get("homeAway") in ("home", "away")
        }
        if len(sides) == 2 and sides["home"] != sides["away"]:
            homes.setdefault(frozenset(sides.values()), set()).add(sides["home"])
    return {pair: next(iter(found)) for pair, found in homes.items() if len(found) == 1}


def _balance(market: dict[str, Any]) -> float:
    prices = [
        float(s["price_probability"])
        for s in market.get("sides", [])
        if s.get("price_probability") is not None
    ]
    return max((abs(p - 0.5) for p in prices), default=1.0)


def _main_line_markets(markets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Moneyline plus, per spread/total, only the most balanced (main) line.

    Alternate lines are the same opinion repeated and would multiply correlated
    rows in the ledger.
    """
    kept = [m for m in markets if m.get("market_type") == "moneyline"]
    for kind in ("spread", "total"):
        candidates = [m for m in markets if m.get("market_type") == kind and len(m.get("sides", [])) == 2]
        if candidates:
            kept.append(min(candidates, key=_balance))
    return kept


# --- Tier-1 NCAAB guardrails (2026-11-15) -------------------------------------------
# Every threshold below was chosen AFTER looking at the 11-08..11-15 flat v6 ledger, so
# none of them is validated: judge them forward only, never on the dates that suggested them.
# Overrides live in config/model.yaml models.NCAAB (keys named in each comment).

# models.NCAAB.max_same_direction_totals. The 11-14 slate was 57 overs to 19 unders (one
# correlated bet on scoring pace); the highest-edge quoted picks per direction are kept.
MAX_SAME_DIRECTION_TOTALS_PER_SLATE = 8
# Settled v6 picks with serving probability >= 80% went 40-for-59 against a recorded mean
# above 80% (spread: 7 of 21, -14.9u), so their stake is held to 1.0U.
HIGH_PROBABILITY_STAKE_FLOOR = 0.80
HIGH_PROBABILITY_UNIT_CAP = 1.0
# A slate price of exactly 50% with no executable quote is where an untraded alternate
# line sits; the edge measured against it is manufactured, so the row stakes nothing.
PLACEHOLDER_INDICATIVE_PRICE = 0.5
# A quoted line only replaces the slate's choice when its BBO mid is within this distance
# of 50%; otherwise the genuinely balanced line was not among the freshly quoted ones.
QUOTE_BALANCE_MAX_DEVIATION = 0.10
# models.NCAAB.decline_non_d1. v6 on games with a team outside the D1 conference map had RMSE
# 20-24 and +8..+14 bias (non-D1 v7 research, quick 261115-1m7); the rule was written after
# seeing those cohorts (post-hoc), so judge it forward only. Reason code matches the v7 shadow.
DECLINE_NON_D1 = True
NON_D1_REASON = "NO_CALL_NON_D1"
# Home and away come from Polymarket's side ordering. On 2026-12-05 it had Saint Joseph's hosting a
# game ESPN listed at Villanova, so the model gave home court to the other team. Which source is right
# is not decided here: such a game gets no pick (operator approved 2026-12-05).
HOME_AWAY_CONFLICT_REASON = "NO_CALL_HOME_AWAY_CONFLICT"


def _model_line_divergence(
    kind: str, prediction: Any, selection: str, decision_line: float | None
) -> float | None:
    """|model expectation - line| in the model's own frame, or None when not computable.

    The spread model's ``mean`` is the expected HOME margin and the away side covers when
    home margin < away line. The selected side's line flips sign with the side (home line
    = -away line), so it is mapped back to the away frame before comparing; comparing the
    raw home line made the gate fire on small divergences and pass large ones for home picks.
    """
    mean = (getattr(prediction, "inference_inputs", None) or {}).get("mean")
    if mean is None or decision_line is None:
        return None
    if kind == "spread":
        away_line = float(decision_line) if selection == "away" else -float(decision_line)
        return abs(float(mean) - away_line)
    if kind == "total":
        return abs(float(mean) - float(decision_line))
    return None


def _p1_in_progress(board: dict[str, Any] | None, args_date: str | None) -> dict[str, list[datetime]]:
    """Games being played now: today's scoreboard plus the previous day's (a late tip is live at 00:30).

    The previous-day fetch is best effort: without it only today's live games are seen (the shadow then
    may call a team "ok" off the game before an unseen live one, which is the pre-fix behaviour).
    """
    live = in_progress_starts(board or {})
    if args_date:
        # Short timeout and closed after use: this runs inside the forecast, and a shadow-only fetch must not
        # be able to hold it for the default 30 s (or leak a connection pool every run).
        client = httpx.Client(timeout=5)
        try:
            previous = (date.fromisoformat(args_date) - timedelta(days=1)).isoformat()
            for name, starts in in_progress_starts(ESPNClient(client).scoreboard("NCAAB", previous)).items():
                live.setdefault(name, []).extend(starts)
        except Exception:
            _logger.warning("NCAAB P1 shadow: previous-day scoreboard unavailable", exc_info=True)
        finally:
            client.close()
    return live


def _p1_shadow_fields(
    decisions: list[dict[str, Any]],
    history: list[Any],
    data_root: Any,
    observed: datetime,
    board: dict[str, Any] | None = None,
    args_date: str | None = None,
) -> dict[int, dict[str, Any]]:
    """Forward-logging-only P1 player-availability fields keyed by id(decision), v7 margins only.

    Never feeds model_probability, edge or units: the fields are merged into the snapshot after every
    served number is fixed. Any failure degrades to a status string, never into the slate.
    """
    out: dict[int, dict[str, Any]] = {}
    indexes: dict[int, PlayerBoxIndex] = {}
    season_history: dict[int, list[Any]] = {}
    by_game: dict[tuple[str, str, str], dict[str, Any]] = {}
    live: dict[str, list[datetime]] | None = None
    for decision in decisions:
        basis = getattr(decision["prediction"], "feature_basis", None) or {}
        if decision["kind"] == "total" or basis.get("margin_engine") != "v7":
            continue
        key = (decision["home"], decision["away"], str(decision["start"]))
        if key not in by_game:
            try:
                tip = parse_utc(key[2])
                season = ncaab_season_year(tip)
                if season not in indexes:
                    # Before the load: a lookup that raises must not cost a season-index read per game.
                    if live is None:
                        live = _p1_in_progress(board, args_date)
                    index = PlayerBoxIndex.load(player_box_root(data_root), observed, season)
                    index.in_progress = live
                    # Stored only once complete: a failure here must not leave an index without its
                    # live games (or without its history) for the rest of the slate; the next game retries.
                    # every team scan would otherwise walk all seasons of history
                    season_history[season] = [g for g in history if ncaab_season_year(g.start) == season]
                    indexes[season] = index
                p1 = p1_margin_adjustment(key[0], key[1], tip, season_history[season], indexes[season])
                fields: dict[str, Any] = {
                    "shadow_p1_status": p1.reason or "ok",
                    "shadow_p1_inputs": p1.shadow_inputs(),
                }
                if p1.adjustment is not None:
                    fields["shadow_p1_adjustment"] = round(p1.adjustment, 4)
            except Exception:
                _logger.warning("NCAAB P1 shadow failed for %s", key, exc_info=True)
                fields = {"shadow_p1_status": "error"}
            by_game[key] = fields
        out[id(decision)] = by_game[key]
    return out


def _calibrated_shadow_fields(decisions: list[dict[str, Any]], data_root: Any) -> dict[int, dict[str, Any]]:
    """The calibrated probability of shadow-only markets, keyed by id(decision).

    Never feeds model_probability, edge, units or any gate: it is recorded after every served number is
    fixed. A missing or refused transform records nothing.
    """
    from .calibration_pipeline import load_shadow_calibrator

    loaded: dict[tuple[str, str], Any] = {}
    out: dict[int, dict[str, Any]] = {}
    for decision in decisions:
        key = (decision["model_version"], decision["kind"])
        if key not in loaded:
            loaded[key] = load_shadow_calibrator(*key, roots=(Path(data_root) / "calibration",))
        calibrator = loaded[key]
        if calibrator is None:
            continue
        value = float(calibrator.transform(decision["raw_probability"]))
        if not (math.isfinite(value) and 0.0 < value < 1.0):
            continue
        metadata = getattr(calibrator, "metadata", None)
        out[id(decision)] = {
            "shadow_calibrated_probability": round(value, 6),
            "shadow_calibrated_method": metadata.calibration_method if metadata else "unknown",
        }
    return out


def _apply_same_direction_total_cap(decisions: list[dict[str, Any]], cap: int) -> None:
    """Decline totals beyond ``cap`` per direction, keeping quoted then highest-edge picks."""
    if cap <= 0:
        return
    by_direction: dict[str, list[dict[str, Any]]] = {}
    for decision in decisions:
        if decision["kind"] == "total" and not decision["decline_reason"]:
            by_direction.setdefault(decision["selection"], []).append(decision)
    for group in by_direction.values():
        group.sort(key=lambda d: (not d["has_executable_quote"], -d["edge"]))
        for decision in group[cap:]:
            decision["decline_reason"] = "same_slate_same_direction_total_cap"


def _quote_balance(
    candidate_row: dict[str, Any] | None, observed: datetime, max_age_seconds: float
) -> float | None:
    """How far a freshly quoted line's two-sided BBO mid sits from 50%, or None if unquoted."""
    if not candidate_row or candidate_row.get("quote_reason") != "matched" or max_age_seconds <= 0:
        return None
    try:
        age = observed - parse_utc(str(candidate_row["quote_observed_at_utc"]))
    except (KeyError, TypeError, ValueError):
        return None
    if age > timedelta(seconds=max_age_seconds):
        return None
    deviations = []
    for side in candidate_row.get("sides", []):
        ask, bid = side.get("executable_ask"), side.get("executable_bid")
        if ask is None or bid is None:
            return None
        deviations.append(abs((float(ask) + float(bid)) / 2 - 0.5))
    return max(deviations) if len(deviations) == 2 else None


def _reselect_total_main_lines(
    planned: list[tuple[Any, ...]],
    alternate_totals: dict[str, list[tuple[dict[str, Any], Any, list[dict[str, Any]], str]]],
    candidate_by_slug: dict[str, dict[str, Any]],
    pred_lookup: dict[Any, Any],
    *,
    observed: datetime,
    max_quote_age_seconds: float,
    source_by_game_key: dict[str, str],
) -> list[tuple[Any, ...]]:
    """Re-choose each event's main totals line from fresh two-sided BBO mids.

    The slate's ``price_probability`` is a per-side ask or last trade (0.99/0.26 pairs on
    one line) and untraded alternate lines sit at 0.50, so "closest to 50%" on slate
    prices picked lines 3+ points off the balanced one for 14% of flat totals. Quoted
    mids are two-sided; they decide when available and the slate rule is the fallback.
    The pick is then priced from the chosen line's own quote and prediction. ``source_by_game_key``
    records which rule decided, for audit.
    """
    out: list[tuple[Any, ...]] = []
    for entry in planned:
        event, _market_def, kind, _line, _sides, away, home, start, identity, game_key = entry
        if kind != "total":
            out.append(entry)
            continue
        scored = []
        for alt_def, alt_line, alt_sides, alt_key in alternate_totals.get(str(identity), []):
            if pred_lookup.get((alt_key, "total")) is None:
                continue
            score = _quote_balance(
                candidate_by_slug.get(str(alt_def.get("market_slug") or "")), observed, max_quote_age_seconds
            )
            if score is not None:
                scored.append(
                    (
                        score,
                        float(alt_line) if alt_line is not None else 0.0,
                        alt_def,
                        alt_line,
                        alt_sides,
                        alt_key,
                    )
                )
        best = min(scored, key=lambda item: (item[0], item[1])) if scored else None
        if best is not None and best[0] <= QUOTE_BALANCE_MAX_DEVIATION:
            _, _, alt_def, alt_line, alt_sides, alt_key = best
            source_by_game_key[alt_key] = "bbo_mid"
            out.append((event, alt_def, kind, alt_line, alt_sides, away, home, start, identity, alt_key))
        else:
            source_by_game_key[game_key] = "slate_price"
            out.append(entry)
    return out


def _v7_configured(summary: Any) -> bool:
    return isinstance(summary, dict) and summary.get("configured_engine") == "v7"


def _v7_fallback_count(summary: Any) -> int:
    """D1-vs-D1 games v6 served while the v7 engine was configured (``last_margin_engine_summary``)."""
    if not _v7_configured(summary):
        return 0
    try:
        return max(0, int(summary.get("v6_served_d1_vs_d1") or 0))
    except (TypeError, ValueError):
        return 0


def history_scores_digest(history: Sequence[Any]) -> str:
    """Identity of the completed-game history a prediction was computed from."""
    return hashlib.sha256(
        json.dumps(
            sorted(
                (game.event_id, game.event_start_utc, game.home_score, game.away_score) for game in history
            ),
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def _served_main_lines(
    planned: list[tuple[Any, ...]],
    upcoming_batch: list[UpcomingGame],
    conflicted: Sequence[UpcomingGame] = (),
) -> list[dict[str, Any]]:
    """The spread and total main lines being priced, in resolved team names, for the all-games store
    (``ncaab_all_games``). A copy: nothing in the forecast reads it back. ``conflicted`` games are not
    priced; their lines are passed on so the store still records them as listed the other way round. Their
    total line is the slate-price choice: the quote-based re-pick needs a prediction."""
    by_key = {game.event_id: game for game in upcoming_batch}
    # One entry per priced market, not per game: line_for takes spread and total from separate entries.
    priced_games = [by_key[entry[9]] for entry in planned if entry[2] in {"spread", "total"}]
    return [
        {
            "away": game.away_team,
            "home": game.home_team,
            "event_start_utc": game.event_start_utc,
            "neutral_site": game.neutral_site,
            "spread_away_line": game.spread_away_line,
            "total_line": game.total_line,
        }
        for game in [*priced_games, *conflicted]
    ]


def forecast_ncaab_sport(
    *,
    data_root,
    args_date,
    config,
    research_ledger=None,
    gated_ledger=None,
    flat_ledger=None,
    main_ledger=None,
):
    board = ESPNClient().scoreboard("NCAAB", args_date)
    registry = ProductionModelRegistry.load(PROJECT_ROOT)
    spread_model = _ncaab_serving_spread_model(registry)
    total_model = _ncaab_serving_total_model(registry)
    result: dict[str, Any] = {
        "sport": "ncaab",
        "model_version": "+".join(
            dict.fromkeys(
                (
                    _market_identity(spread_model, "moneyline")[0],
                    _market_identity(spread_model, "spread")[0],
                    total_model.version,
                )
            )
        ),
        "scheduled_games": len(board.get("events", [])),
        "logged": 0,
        "flat_logged": 0,
        "main_logged": 0,
        "research_ledger_logged": 0,
        "gated_ledger_logged": 0,
        "skipped": [],
        "declined_slots": [],
        "errors": [],
    }
    if not result["scheduled_games"]:
        result["status"] = "no_scheduled_events"
        return result
    history = FeatureStore(data_root).games_before("ncaab", args_date)
    if not history:
        result.update(status="data_unavailable", reason="no_completed_ncaab_history")
        return result
    history_digest = history_scores_digest(history)
    events = PolymarketUSClient().slate("NCAAB", date.fromisoformat(args_date))
    observed = utc_now()
    for market, expected_model in (
        ("moneyline", spread_model),
        ("spread", spread_model),
        ("total", total_model),
    ):
        champion = registry.champion("NCAAB", market)
        expected_version = _market_identity(expected_model, market)[0]
        if champion is None or not champion.available or champion.model_id != expected_version:
            raise ValueError(
                f"NCAAB {market} champion {champion.model_id if champion else None} does not match executable model {expected_version}"
            )
    policy = config.get("models", {}).get("NCAAB", {})
    # The champion id selects the margin engine (ncaab-spread-v7 = v7, ncaab-spread-v6 = v6) since the
    # 2026-11-21 promotion; the old yaml switch would let someone believe `margin_engine: v6` reverts
    # anything, so its presence fails the slate closed. Rollback is `model_promotion rollback`.
    if "margin_engine" in policy:
        raise ValueError(
            "models.NCAAB.margin_engine is retired: the NCAAB spread champion in config/production.yaml "
            "selects the engine (ncaab-spread-v11 = v11, ncaab-spread-v8 = v8, ncaab-spread-v7 = v7, ncaab-spread-v6 = v6)"
        )
    min_edge = float(policy.get("min_edge", 0.035))
    min_team_games = int(policy.get("min_team_games", 0))
    min_moneyline_ask = float(policy.get("min_moneyline_ask", 0.20))
    max_spread_line = float(policy.get("max_spread_line", 16.0))
    max_margin_divergence = float(policy.get("max_margin_divergence", 12.0))
    max_total_divergence = float(policy.get("max_total_divergence", 14.0))
    max_quote_age_seconds = float(policy.get("max_quote_age_seconds", 300.0))
    max_same_direction_totals = int(
        policy.get("max_same_direction_totals", MAX_SAME_DIRECTION_TOTALS_PER_SLATE)
    )
    decline_non_d1 = bool(policy.get("decline_non_d1", DECLINE_NON_D1))
    # The served v6 definition of "D1" is membership in its conference map (team_priors). A
    # missing or empty map means no team can be shown to be D1, so everything declines (fail closed).
    d1_teams = getattr(spread_model, "team_priors", None) or {}
    # Main totals were paused by code in 93aa093c (2026-11-10) after the v6 totals lost 25.8u in
    # Main on season-opener samples. Restored 2026-11-13 behind the same current-season sample
    # gate as spread/moneyline; this switch (config/model.yaml models.NCAAB.main_totals_enabled)
    # is the operator's pause lever from now on.
    main_totals_enabled = bool(policy.get("main_totals_enabled", True))
    games_by_team: dict[str, int] = {}
    for game in history:
        for name in (game.home_team, game.away_team):
            games_by_team[name] = games_by_team.get(name, 0) + 1
    names = {name for game in history for name in (game.home_team, game.away_team)}
    normalized_names = {_normalize_name(name): name for name in names}

    espn_neutral_pairs: set[frozenset[str]] = set()
    for espn_ev in board.get("events", []):
        comps = espn_ev.get("competitions", [])
        if comps and comps[0].get("neutralSite", False):
            competitors = comps[0].get("competitors", [])
            pair = frozenset(
                _resolve_espn_team(c["team"], names, normalized_names) for c in competitors if c.get("team")
            )
            if len(pair) == 2:
                espn_neutral_pairs.add(pair)
    espn_home_teams = _espn_home_teams(board, names, normalized_names)
    conflicted_games: list[UpcomingGame] = []  # main lines of games declined for a home/away conflict

    planned: list[
        tuple[
            dict[str, Any],
            dict[str, Any],
            str,
            float | None,
            list[dict[str, Any]],
            str,
            str,
            str,
            str,
            str,
        ]
    ] = []
    upcoming_batch: list[UpcomingGame] = []
    market_game_keys: dict[str, tuple[str, str]] = {}
    # Every listed totals line per event, so the balanced line can be re-chosen from quotes
    # once candidate evidence exists (predictions are already produced for every line).
    alternate_totals: dict[str, list[tuple[dict[str, Any], Any, list[dict[str, Any]], str]]] = {}

    for event in events:
        identity = event.get("event_id") or event.get("id")
        start = event.get("event_start_utc")
        if not identity or not start or parse_utc(start) <= observed:
            result["skipped"].append({"event_id": identity, "reason": "missing_identity_or_event_started"})
            continue

        away_school, home_school, away_mascot, home_mascot = _event_team_names(event)

        if not away_school or not home_school:
            result["skipped"].append({"event_id": identity, "reason": "team_identity_unavailable"})
            continue

        away = _resolve_ncaab_team(away_school, away_mascot, names, normalized_names)
        home = _resolve_ncaab_team(home_school, home_mascot, names, normalized_names)

        is_neutral = (
            bool(event.get("neutral_site", False))
            or bool(event.get("is_neutral", False))
            or frozenset({away, home}) in espn_neutral_pairs
        )

        conflict = not is_neutral and espn_home_teams.get(frozenset({away, home})) == away
        if conflict:
            _logger.warning(
                "NCAAB %s: Polymarket lists %s at %s, ESPN has %s at home; no pick",
                identity,
                away,
                home,
                away,
            )
            listed = {m.get("market_type") for m in event.get("markets", [])}
            for kind in ("moneyline", "spread", "total"):
                if kind in listed:
                    result["skipped"].append(
                        {"event_id": identity, "market_type": kind, "reason": HOME_AWAY_CONFLICT_REASON}
                    )
                # Every kind, listed or not: an earlier run's row for it must not be reopened.
                result["declined_slots"].append(["NCAAB", str(identity), kind])

        non_d1 = not conflict and decline_non_d1 and (away not in d1_teams or home not in d1_teams)
        if non_d1:
            # Recorded here, before any later per-market `continue`, so every slot of the event
            # lands in declined_slots and a restore cannot reopen an earlier run's row for it.
            # The markets still go through prediction so candidate evidence keeps their
            # probabilities for judging this rule forward; they are just never planned.
            for kind in dict.fromkeys(
                m.get("market_type")
                for m in event.get("markets", [])
                if m.get("market_type") in {"moneyline", "spread", "total"}
            ):
                result["skipped"].append({"event_id": identity, "market_type": kind, "reason": NON_D1_REASON})
                result["declined_slots"].append(["NCAAB", str(identity), kind])

        if (
            not non_d1
            and not conflict
            and min_team_games > 0
            and (games_by_team.get(away, 0) < min_team_games or games_by_team.get(home, 0) < min_team_games)
        ):
            result["skipped"].append({"event_id": identity, "reason": "insufficient_history_non_d1"})
            continue

        main_market_ids = {id(m) for m in _main_line_markets(event.get("markets", []))}
        for market_def in event.get("markets", []):
            kind = market_def.get("market_type")
            if kind not in {"moneyline", "spread", "total"}:
                continue
            sides = market_def.get("sides", [])
            away_side: dict[str, Any] = next((s for s in sides if s.get("selection") == "away"), {})
            line = market_def.get("line")
            if kind == "spread" and away_side.get("line") is None:
                continue
            if kind == "total" and line is None:
                continue

            slug = str(market_def.get("market_slug") or "")
            game_key = f"{identity}_{len(upcoming_batch)}"
            upcoming = UpcomingGame(
                str(game_key),
                start,
                away,
                home,
                spread_away_line=away_side.get("line") if kind == "spread" else None,
                total_line=line if kind == "total" else None,
                neutral_site=is_neutral,
            )
            if conflict:  # never predicted: the model would give home court to the wrong team
                if kind != "moneyline" and id(market_def) in main_market_ids:
                    conflicted_games.append(upcoming)
                continue
            upcoming_batch.append(upcoming)
            if slug:
                market_game_keys[slug] = (game_key, kind)
                if kind == "total" and len(sides) == 2:
                    alternate_totals.setdefault(str(identity), []).append((market_def, line, sides, game_key))
            if id(market_def) in main_market_ids and not non_d1:
                planned.append(
                    (event, market_def, kind, line, sides, away, home, str(start), str(identity), game_key)
                )

    if not upcoming_batch:
        archive_root = Path(data_root)
        candidate_rows, candidate_summary = build_candidate_evidence(
            sport="ncaab",
            day=args_date,
            events=events,
            probabilities={},
            archive_root=archive_root,
            decision_at=observed,
        )
        packet = save_candidate_evidence(candidate_rows, candidate_summary, archive_root)
        result["candidate_quote_coverage"] = {**candidate_summary, "packet_path": str(packet)}
        result["served_main_lines"] = _served_main_lines([], [], conflicted_games)
        result["logged"] = 0
        result["status"] = "ok"
        return result

    predictions = spread_model.predict_games(history, upcoming_batch) + total_model.predict_games(
        history, upcoming_batch
    )
    # Visibility, not a failure: a v7 -> v6 fallback keeps serving exactly as before, but it is counted
    # on the result (printed into data/logs/daily_<date>.log) and logged at ERROR instead of a lone
    # WARNING (audit 261126-uwm WP7 MED-1). It stays out of result["errors"], which flips the status.
    engine_summary = getattr(spread_model, "last_margin_engine_summary", None)
    result["margin_engine"] = engine_summary
    fallback_count = _v7_fallback_count(engine_summary)
    slate_fallback = (engine_summary or {}).get("slate_fallback") if _v7_configured(engine_summary) else None
    if fallback_count or slate_fallback:
        _logger.error(
            "NCAAB %s: v6 served %d D1-vs-D1 game(s) under the v7 engine (slate fallback: %s)",
            getattr(spread_model, "version", "?"),
            fallback_count,
            slate_fallback,
        )
    if predictions and all(hasattr(p, "event_id") for p in predictions):
        pred_lookup = {(p.event_id, p.market_type): p for p in predictions}
    else:
        pred_lookup = {
            (planned[i][9], getattr(p, "market_type", planned[i][2])): p
            for i, p in enumerate(predictions)
            if i < len(planned)
        }

    candidate_probabilities: dict[str, dict[str, Any]] = {}
    for slug, (game_key, kind) in market_game_keys.items():
        prediction = pred_lookup.get((game_key, kind))
        if prediction is None:
            continue
        model_version = _market_identity(total_model if kind == "total" else spread_model, kind)[0]
        basis = getattr(prediction, "feature_basis", None) or {}
        candidate_probabilities[slug] = {
            "model_version": model_version,
            "model_event_id": game_key,
            "feature_packet_hash": hashlib.sha256(
                json.dumps(
                    {"features": basis, "history_scores_sha256": history_digest, "cutoff_date": args_date},
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest(),
            "probabilities": {
                key: value
                for key, value in prediction.probabilities.items()
                if key in ({"over", "under"} if kind == "total" else {"home", "away"})
            },
        }
    archive_root = Path(data_root)
    calibrators, calibration_decisions = _load_ncaab_calibrators(
        archive_root,
        {
            kind_key: _market_identity(total_model if kind_key == "total" else spread_model, kind_key)[0]
            for kind_key in ("moneyline", "spread", "total")
        },
    )
    result["calibration"] = calibration_decisions

    candidate_rows, candidate_summary = build_candidate_evidence(
        sport="ncaab",
        day=args_date,
        events=events,
        probabilities=candidate_probabilities,
        archive_root=archive_root,
        decision_at=observed,
    )
    candidate_by_slug = {row["market_slug"]: row for row in candidate_rows}
    candidate_summary["serving_decision_joins"] = []

    # Tier-1 guardrail (2026-11-15): pick the balanced totals line from pre-decision BBO
    # mids where fresh two-sided quotes exist; slate prices stay the fallback.
    main_line_source: dict[str, str] = {}
    planned = _reselect_total_main_lines(
        planned,
        alternate_totals,
        candidate_by_slug,
        pred_lookup,
        observed=observed,
        max_quote_age_seconds=max_quote_age_seconds,
        source_by_game_key=main_line_source,
    )
    result["served_main_lines"] = _served_main_lines(planned, upcoming_batch, conflicted_games)

    decisions: list[dict[str, Any]] = []
    for event, market_def, kind, line, sides, away, home, start, identity, game_key in planned:
        prediction = pred_lookup.get((game_key, kind))
        if prediction is None:
            continue

        candidate_row = candidate_by_slug.get(str(market_def.get("market_slug") or ""))
        quote_matched = bool(candidate_row and candidate_row.get("quote_reason") == "matched")
        if quote_matched:
            quote_time = parse_utc(str(candidate_row["quote_observed_at_utc"]))
            quote_matched = max_quote_age_seconds > 0 and observed - quote_time <= timedelta(
                seconds=max_quote_age_seconds
            )
        quoted_sides = {side["selection"]: side for side in candidate_row["sides"]} if quote_matched else {}
        selections = {"over", "under"} if kind == "total" else {"home", "away"}
        valid_sides = [
            side
            for side in sides
            if side.get("selection") in selections
            and isinstance(side.get("is_long"), bool)
            and (
                (
                    (quoted := quoted_sides.get(side["selection"])) is not None
                    and quoted.get("is_long") == side["is_long"]
                    and quoted.get("line") == side.get("line")
                    and quoted.get("executable_ask") is not None
                    and 0 < float(quoted["executable_ask"]) < 1
                )
                or (side.get("price_probability") is not None and 0 < float(side["price_probability"]) < 1)
            )
        ]
        if not valid_sides:
            result["skipped"].append(
                {"event_id": identity, "market_type": kind, "reason": "priced_side_unavailable"}
            )
            continue
        if kind == "moneyline":
            # Pure Probability Winner Selection: pick the projected winner (model_prob >= 0.50).
            # Do NOT pick underdogs to win straight-up when the model projects them to lose.
            winner_side = max(valid_sides, key=lambda s: prediction.probabilities.get(s["selection"], 0.0))
            if prediction.probabilities.get(winner_side["selection"], 0.0) < 0.50:
                continue
            best_side = winner_side
        else:
            # Spread / total: only consider sides the model projects to cover/hit (prob >= 0.50)
            cover_sides = [
                s for s in valid_sides if prediction.probabilities.get(s["selection"], 0.0) >= 0.50
            ]
            if not cover_sides:
                continue
            best_side = max(
                cover_sides,
                key=lambda side: (
                    prediction.probabilities[side["selection"]]
                    - float(
                        quoted_sides.get(side["selection"], {}).get("executable_ask")
                        or side["price_probability"]
                    )
                ),
            )
        model_inst = total_model if kind == "total" else spread_model
        model_version, model_artifact_hash = _market_identity(model_inst, kind)
        calibrator = calibrators.get(kind, IdentityCalibrator(model_version))

        selection = best_side["selection"]
        candidate_side = quoted_sides.get(selection, {})
        has_executable_quote = bool(
            candidate_side.get("executable_ask") is not None
            and candidate_side.get("is_long") == best_side.get("is_long")
            and candidate_side.get("line") == best_side.get("line")
        )
        ask = float(
            candidate_side["executable_ask"] if has_executable_quote else best_side["price_probability"]
        )
        indicative_ask = best_side.get("price_probability")
        raw_probability = prediction.probabilities[selection]
        probability = _served_probability(calibrator, raw_probability)
        edge = probability - float(ask)
        candidate_summary["serving_decision_joins"].append(
            {
                "event_id": str(identity),
                "market_slug": market_def.get("market_slug"),
                "selection": selection,
                "indicative_ask": indicative_ask,
                "executable_ask": ask,
                "quote_hash": candidate_row.get("quote_hash") if has_executable_quote else None,
                "quote_reason": "matched" if has_executable_quote else "indicative_only",
            }
        )
        decision_line = (
            (best_side.get("line") if best_side.get("line") is not None else line)
            if kind != "moneyline"
            else None
        )

        decline_reason: str | None = None
        if kind == "moneyline" and edge <= 0:
            # 110 of 166 settled flat v6 moneyline picks had negative edge (-8.6u).
            decline_reason = "moneyline_nonpositive_edge"
        elif kind == "moneyline" and probability < 0.50:
            # Guard calibrated moneyline favorites pushed below 50% (e.g. v7m Beta fit): never
            # log a straight-up winner pick whose served win probability is below 50%.
            decline_reason = "moneyline_calibrated_below_50"
        elif kind != "moneyline":
            divergence = _model_line_divergence(kind, prediction, selection, decision_line)
            divergence_cap = max_margin_divergence if kind == "spread" else max_total_divergence
            if divergence is not None and divergence > divergence_cap:
                decline_reason = "flat_divergence_gate"
        decisions.append(
            {
                "market_def": market_def,
                "kind": kind,
                "away": away,
                "home": home,
                "start": start,
                "identity": identity,
                "game_key": game_key,
                "prediction": prediction,
                "candidate_row": candidate_row,
                "selection": selection,
                # The exchange's own side: slate sides carry Polymarket's away/home ordering, so this
                # is not a name match.
                "token_side": "long" if best_side["is_long"] else "short",
                "has_executable_quote": has_executable_quote,
                "ask": ask,
                "indicative_ask": indicative_ask,
                "raw_probability": raw_probability,
                "probability": probability,
                "edge": edge,
                "decision_line": decision_line,
                "model_inst": model_inst,
                "model_version": model_version,
                "model_artifact_hash": model_artifact_hash,
                "calibrator": calibrator,
                "decline_reason": decline_reason,
            }
        )

    _apply_same_direction_total_cap(decisions, max_same_direction_totals)
    for decision in decisions:
        if decision["decline_reason"]:
            result["skipped"].append(
                {
                    "event_id": decision["identity"],
                    "market_type": decision["kind"],
                    "reason": decision["decline_reason"],
                }
            )
            # Daily/forecast restore must not reopen the previous run's version of a slot a
            # gate just declined.
            result["declined_slots"].append(["NCAAB", str(decision["identity"]), decision["kind"]])

    # Shadow only (P1 player availability, not promoted): computed after every served number above is
    # fixed and merged into the snapshot alone.
    try:
        p1_shadow = _p1_shadow_fields(decisions, history, data_root, observed, board, args_date)
    except Exception:
        _logger.warning("NCAAB P1 shadow failed for the slate", exc_info=True)
        p1_shadow = {}
    try:
        calibrated_shadow = _calibrated_shadow_fields(decisions, archive_root)
    except Exception:
        _logger.warning("NCAAB calibrated shadow failed for the slate", exc_info=True)
        calibrated_shadow = {}

    with defer_sqlite_xlsx_exports():
        for decision in decisions:
            if decision["decline_reason"]:
                continue
            market_def = decision["market_def"]
            kind = decision["kind"]
            prediction = decision["prediction"]
            candidate_row = decision["candidate_row"]
            selection = decision["selection"]
            has_executable_quote = decision["has_executable_quote"]
            ask = decision["ask"]
            indicative_ask = decision["indicative_ask"]
            raw_probability = decision["raw_probability"]
            probability = decision["probability"]
            edge = decision["edge"]
            decision_line = decision["decision_line"]
            model_inst = decision["model_inst"]
            model_version = decision["model_version"]
            model_artifact_hash = decision["model_artifact_hash"]
            calibrator = decision["calibrator"]
            identity = decision["identity"]
            away = decision["away"]
            home = decision["home"]
            start = decision["start"]
            game_key = decision["game_key"]

            # Placeholder pricing: no executable quote AND the slate shows exactly 50%, the
            # price an untraded alternate line sits at. The edge against it is manufactured,
            # so the row stays visible but stakes nothing (units 0).
            placeholder_price = (
                not has_executable_quote
                and indicative_ask is not None
                and abs(float(indicative_ask) - PLACEHOLDER_INDICATIVE_PRICE) < 1e-9
            )
            caps: list[float] = []
            if probability >= HIGH_PROBABILITY_STAKE_FLOOR:
                caps.append(HIGH_PROBABILITY_UNIT_CAP)
            if placeholder_price:
                caps.append(0.0)
            units_cap = min(caps) if caps else None

            snapshot = contract_snapshot_json(
                {
                    "market_type": kind,
                    "model_version": model_version,
                    "event_id": str(identity),
                    "event_start_utc": str(start),
                    "home_team": home,
                    "away_team": away,
                    "feature_basis": {
                        **(getattr(prediction, "feature_basis", None) or {}),
                        "model_probability_raw": round(raw_probability, 6),
                        "history_games": len(history),
                        "history_scores_sha256": history_digest,
                        "history_cutoff_date": args_date,
                        **p1_shadow.get(id(decision), {}),
                        **calibrated_shadow.get(id(decision), {}),
                        **(
                            {"main_line_source": main_line_source.get(game_key, "slate_price")}
                            if kind == "total"
                            else {}
                        ),
                        "research_quote_join": {
                            "status": "matched" if has_executable_quote else "indicative_only",
                            "market_slug": market_def.get("market_slug"),
                            "quote_hash": candidate_row.get("quote_hash") if has_executable_quote else None,
                            "quote_archive_path": candidate_row.get("quote_archive_path")
                            if has_executable_quote
                            else None,
                            "quote_observed_at_utc": candidate_row.get("quote_observed_at_utc")
                            if has_executable_quote
                            else None,
                            "executable_ask": ask if has_executable_quote else None,
                            "indicative_ask": indicative_ask,
                        },
                    },
                },
                sport="NCAAB",
                selection=selection,
                line=decision_line,
                probability=float(probability),
                observed_at_utc=observed.isoformat(),
                artifact_hash=model_artifact_hash,
            )
            cal_meta = getattr(calibrator, "metadata", None)
            cal_method = cal_meta.calibration_method if cal_meta else "identity"
            cal_version = cal_meta.calibration_version if cal_meta else "identity-v1"
            cal_hash = cal_meta.artifact_hash if cal_meta else ""

            rationale = prediction.rationale
            if placeholder_price:
                rationale = (
                    f"{rationale} [UNQUOTED_SHADOW: no executable quote and the indicative price is "
                    "the 50% placeholder; zero stake]"
                )
            shadow = calibrated_shadow.get(id(decision))
            if shadow:
                rationale = (
                    f"{rationale} [Calibrated chance {shadow['shadow_calibrated_probability']:.1%}; "
                    "edge and stake use the model's own figure]"
                )
            market_slug = str(market_def.get("market_slug") or "")
            if market_slug:
                # The buyer quotes this exact market and side (dashboard/backtests.py::_pick_quote)
                # instead of re-matching team names at buy time, which put a real-money order on the
                # wrong team when Polymarket abbreviated a school ("UCA", 2026-11-25). Fixed at pick time.
                rationale = f"{rationale} market_slug={market_slug} token_side={decision['token_side']}"
            request = PickRequest(
                event_start_utc=str(start),
                event_id=str(identity),
                league=League.NCAAB,
                away_team=away,
                home_team=home,
                market_type=MarketType(kind),
                selection=selection,
                line=decision_line,
                sportsbook="polymarket_us_executable_ask"
                if has_executable_quote
                else "polymarket_us_indicative",
                american_odds=probability_to_american(float(ask)),
                model_probability=probability,
                model_uncertainty=prediction.uncertainty,
                model_version=model_version,
                model_artifact_hash=model_artifact_hash,
                rationale=rationale,
                risks=(
                    "Paper model; executable quote is a predecision snapshot, not a guaranteed fill."
                    if has_executable_quote
                    else "Paper model; indicative market price, no executable quote."
                ),
                model_origin=ModelOrigin.STATISTICAL_MODEL,
                model_enabled=True,
                calibration_method=cal_method,
                calibration_version=cal_version,
                calibration_artifact_hash=cal_hash,
                observed_at_utc=observed.isoformat(),
                market_quote_observed_at_utc=candidate_row.get("quote_observed_at_utc")
                if has_executable_quote
                else None,
                market_quote_timestamp_valid=has_executable_quote,
                market_quote_source="polymarket_us",
                market_quote_provenance="archived_two_sided_bbo"
                if has_executable_quote
                else "indicative_slate",
                market_quote_reconstructed=False,
                market_snapshot_hash=candidate_row.get("quote_hash") if has_executable_quote else None,
                market_snapshot_archive_path=candidate_row.get("quote_archive_path")
                if has_executable_quote
                else None,
                model_probability_raw=raw_probability,
                market_probability_at_decision=ask,
                serving_probability=probability,
                model_input_snapshot_json=snapshot,
            )
            teams = [
                CanonicalTeam(name, League.NCAAB, name, name[:3], True, None, None, ())
                for name in (away, home)
            ]
            dynamic_units = (
                getattr(model_inst, "compute_dynamic_units", None)
                and model_inst.compute_dynamic_units(edge, min_edge=min_edge)
            ) or 1.00
            if units_cap is not None:
                dynamic_units = min(dynamic_units, units_cap)
            eligibility = EligibilityResult(
                False,
                "CALL",
                "PAPER_CALL_MODEL_UNVALIDATED",
                dynamic_units,
                round(probability * 100),
                edge,
                edge,
                *teams,
                units_cap=units_cap,
            )
            if flat_ledger is not None:
                try:
                    flat_ledger.append_evaluated(request, eligibility, now=observed)
                    result["flat_logged"] += 1
                except DuplicatePickError:
                    pass
                except (ValueError, OSError) as exc:
                    result["errors"].append(
                        {"event_id": identity, "ledger": "flat_logged", "reason": str(exc)}
                    )

            qualified = has_executable_quote and edge >= min_edge
            if kind == "moneyline" and ask < min_moneyline_ask:
                qualified = False
            if kind == "spread" and decision_line is not None and abs(float(decision_line)) > max_spread_line:
                qualified = False
            # The configured history floor also applies to the current season
            # before a probability can enter Main. Lifetime games only establish
            # team identity; they do not validate a season-opening estimate.
            current_season_sample = (getattr(prediction, "feature_basis", None) or {}).get(
                "current_season_sample"
            )
            main_sample_eligible = _main_sample_eligible(current_season_sample, min_team_games)
            if qualified and not main_sample_eligible:
                result["skipped"].append(
                    {
                        "event_id": identity,
                        "market_type": kind,
                        "reason": "insufficient_current_season_sample_for_main",
                        "current_season_sample": current_season_sample,
                        "required_games": min_team_games,
                    }
                )
            market_main_enabled = main_totals_enabled or kind != "total"
            if qualified and main_sample_eligible and not market_main_enabled:
                result["skipped"].append(
                    {
                        "event_id": identity,
                        "market_type": kind,
                        "reason": "main_totals_disabled_by_policy",
                    }
                )
            destinations = (
                ("research_ledger_logged", research_ledger, qualified),
                ("gated_ledger_logged", gated_ledger, qualified),
                (
                    "main_logged",
                    main_ledger,
                    qualified and main_sample_eligible and market_main_enabled,
                ),
            )
            for counter, destination, eligible in destinations:
                if destination is None or not eligible:
                    continue
                try:
                    destination.append_evaluated(request, eligibility, now=observed)
                    result[counter] += 1
                except DuplicatePickError:
                    pass
                except (ValueError, OSError) as exc:
                    result["errors"].append({"event_id": identity, "ledger": counter, "reason": str(exc)})

    result["logged"] = result["flat_logged"] or result["main_logged"]
    packet = save_candidate_evidence(candidate_rows, candidate_summary, archive_root)
    result["candidate_quote_coverage"] = {
        **{
            key: candidate_summary[key]
            for key in (
                "listed_contracts",
                "quote_matched",
                "quote_coverage",
                "model_scored",
                "complete",
                "quote_reasons",
                "by_market",
            )
        },
        "serving_decisions": len(candidate_summary["serving_decision_joins"]),
        "packet_path": str(packet),
    }
    result["status"] = "error" if result["errors"] else "ok"
    # NCAAB total paper challengers (ncaab-total-v7/v8/v9/v10) and spread/ML challengers
    # (ncaab-spread-v10), Flat only, after every champion row and evidence packet are written.
    # Nothing here may raise or change them.
    if flat_ledger is not None:
        try:
            from .cli.forecast_ncaab_total_challengers import run_ncaab_total_challengers_best_effort

            result["total_challengers"] = run_ncaab_total_challengers_best_effort(
                decisions=decisions,
                upcoming=upcoming_batch,
                history=history,
                history_digest=history_digest,
                args_date=args_date,
                observed=observed,
                flat_ledger=flat_ledger,
                champion_errors=result["errors"],
                min_edge=min_edge,
                max_quote_age_seconds=max_quote_age_seconds,
                feed_donor=spread_model,
                registry=registry,
            )
        except Exception:
            _logger.warning("NCAAB total challenger hook did not run", exc_info=True)
        try:
            from .cli.forecast_ncaab_spread_challengers import run_ncaab_spread_challengers_best_effort

            result["spread_challengers"] = run_ncaab_spread_challengers_best_effort(
                decisions=decisions,
                upcoming=upcoming_batch,
                history=history,
                history_digest=history_digest,
                args_date=args_date,
                observed=observed,
                flat_ledger=flat_ledger,
                champion_errors=result["errors"],
                min_edge=min_edge,
                max_quote_age_seconds=max_quote_age_seconds,
                feed_donor=spread_model,
                registry=registry,
            )
        except Exception:
            _logger.warning("NCAAB spread challenger hook did not run", exc_info=True)
    return result
