"""Pure NBA decision-component helpers used by the NBA spread/total slate builders.

Mechanically split out of forecast.py; every name here is re-exported from
model_prediction.cli.forecast so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import Any

from ..domain import parse_utc

logger = logging.getLogger("model_prediction.cli")


# ESPN's NBA displayName is "LA Clippers"; Polymarket's spread/moneyline `team` field is
# "Los Angeles Clippers", which the shared _team_matches rejects, so Clippers road spreads
# were never priced (NBA review 2026-11-20, B3). Loosening the shared matcher is what
# produced the NCAAB UConn/Central Connecticut collisions, so NBA canonicalises exact
# Los Angeles strings at its own call sites only, and only inside the comparison: the
# model keeps ESPN's name because history (Elo, trends) is keyed on it.
_NBA_TEAM_ALIASES = {
    "la clippers": "los angeles clippers",
    "l.a. clippers": "los angeles clippers",
    "la lakers": "los angeles lakers",
    "l.a. lakers": "los angeles lakers",
}


def _nba_canonical_team(name: str) -> str:
    key = " ".join(str(name).casefold().split())
    return _NBA_TEAM_ALIASES.get(key, key)


def _nba_team_matches(team_name: str, side_description: str) -> bool:
    from ..learned_forward import _team_matches

    return _team_matches(_nba_canonical_team(team_name), _nba_canonical_team(side_description))


def _nba_same_start_minute(quote_start: str, event_date: str) -> bool:
    """Same tip minute, compared as instants.

    ESPN dates read ``...T01:00Z`` and Polymarket ``...T01:00:00Z``, so ``[:16]`` works
    today; an offset-form string (moneyline ledger rows store ``-0500``) names the same
    instant with different characters. Unparseable input keeps the old string compare.
    """
    try:
        return parse_utc(quote_start).replace(second=0, microsecond=0) == parse_utc(event_date).replace(
            second=0, microsecond=0
        )
    except (TypeError, ValueError):
        return str(quote_start)[:16] == str(event_date)[:16]


def _nba_trend_engine(artifact: dict, history):
    from ..features.trends import TrendEngine

    gap = artifact.get("offseason_gap_days")
    return TrendEngine(
        history,
        offseason_gap_days=float(gap) if gap is not None else None,
        offseason_retention=float(artifact.get("offseason_retention", 0.50)),
        isolate_postseason=bool(artifact.get("isolate_postseason", False)),
    )


def _nba_schedule_components(
    history, away_team: str, home_team: str, event_start_utc: str, *, trend, offseason_gap_days
) -> dict[str, Any]:
    """Rest, back-to-back and true current-season games per team, for the stored snapshot.

    Rest and b2b mirror NBAStructuralV9Engine.predict_games exactly (unfiltered history,
    prior games strictly before tip, 3.0 days when there is none, b2b at <= 1.25 days) so
    the stored flags are the ones the engine used. The engine's own
    ``current_season_games_min`` counts lifetime rows (B1); this count uses
    TrendEngine.current_season_games_played plus the season-opener override from
    _nba_volatility_sample (last game older than the offseason gap => 0), because the
    trend engine alone returns last season's trailing run before a team's first game.
    """
    start = parse_utc(event_start_utc)
    out: dict[str, Any] = {}
    counts = []
    for side, team in (("away", away_team), ("home", home_team)):
        prior = [g for g in history if g.start < start and team in (g.home_team, g.away_team)]
        last = max((g.start for g in prior), default=None)
        rest = (start - last).total_seconds() / 86400.0 if last is not None else 3.0
        out[f"rest_days_{side}"] = round(rest, 4)
        out[f"b2b_{side}"] = bool(rest <= 1.25)
        season_opener = last is None or (offseason_gap_days is not None and rest > float(offseason_gap_days))
        games = 0 if season_opener else int(trend.team_trend(team).current_season_games_played)
        out[f"current_season_games_{side}"] = games
        counts.append(games)
    out["current_season_games_played_min"] = min(counts)
    return out


def _nba_market_mid_components(market: dict, selection_side: str) -> dict[str, Any]:
    """Decision-time Polymarket mid of the exact quote row the call was priced on."""

    def _mid(side: Any) -> float | None:
        if not isinstance(side, dict):
            return None
        try:
            if side.get("midpoint") is not None:
                mid = float(side["midpoint"])
            else:
                mid = (float(side["bid"]) + float(side["ask"])) / 2.0
        except (KeyError, TypeError, ValueError):
            return None
        return round(mid, 6) if 0 < mid < 1 else None

    out: dict[str, Any] = {}
    for key, side_key in (("long", "long"), ("short", "short"), ("selection", selection_side)):
        value = _mid(market.get(side_key))
        if value is not None:
            out[f"decision_market_mid_{key}"] = value
    observed = market.get("observed_at_utc")
    if observed:
        out["decision_market_quote_observed_at_utc"] = str(observed)
    return out


def _nba_pre_availability_means(model_predict, history, upcoming: list) -> dict[str, float]:
    """Engine mean per event rerun with availability zeroed (diagnostic only, never served).

    Rerun rather than subtract: the totals OT bump keys off |margin| thresholds that the
    availability gap can cross, so served-minus-gap is not the counterfactual.
    """
    zeroed = [replace(game, availability_points_gap=0.0, availability_total_loss=0.0) for game in upcoming]
    means: dict[str, float] = {}
    for prediction in model_predict(history, zeroed):
        inputs = prediction.inference_inputs or {}
        mean = inputs.get("mean")
        if mean is not None and math.isfinite(float(mean)):
            means[str(prediction.event_id)] = float(mean)
    return means


def _nba_decision_components(
    *,
    history,
    prediction,
    upcoming_game,
    market: dict,
    selection_side: str,
    trend,
    offseason_gap_days,
    pre_availability_means: dict[str, float],
    market_type: str,
) -> dict[str, Any]:
    """New snapshot keys for loss attribution (NBA review B10). Fail-soft: a failure here
    omits the keys and logs; it must never block or alter the call."""
    try:
        components: dict[str, Any] = {}
        components.update(
            _nba_schedule_components(
                history,
                prediction.away_team,
                prediction.home_team,
                prediction.event_start_utc,
                trend=trend,
                offseason_gap_days=offseason_gap_days,
            )
        )
        components.update(_nba_market_mid_components(market, selection_side))
        if upcoming_game is not None:
            components["availability_points_gap_input"] = round(
                float(upcoming_game.availability_points_gap), 4
            )
            components["availability_total_loss_input"] = round(
                float(upcoming_game.availability_total_loss), 4
            )
        served = (prediction.inference_inputs or {}).get("mean")
        pre = pre_availability_means.get(str(prediction.event_id))
        if served is not None and pre is not None and math.isfinite(float(served)):
            name = "margin" if market_type == "spread" else "total"
            components[f"expected_{name}_pre_availability"] = round(pre, 4)
            components[f"availability_{name}_component"] = round(float(served) - pre, 4)
        return {
            key: value
            for key, value in components.items()
            if not (isinstance(value, float) and not math.isfinite(value))
        }
    except (AttributeError, KeyError, TypeError, ValueError):
        logger.warning("NBA decision components unavailable for %s", prediction.event_id, exc_info=True)
        return {}


def _nba_with_components(features: dict, components: dict[str, Any]) -> dict:
    """Add-only merge: an engine key is never overwritten."""
    merged = dict(features)
    for key, value in components.items():
        merged.setdefault(key, value)
    return merged


# NBA total versions whose served mean takes the player-availability heuristic (B9). v9.2 is not
# one: the v9.1 engine never fitted it, and the 2026-11-19 tests showed the served heuristic raised
# live margin MAE 11.78 -> 12.51 (quick-261123-h40). NBATotalModelV92 also zeroes it itself.
NBA_TOTAL_AVAILABILITY_VERSIONS = ("nba-total-margin-v7", "nba-total-margin-v9")


def _snapshot_season_games_min(snapshot: Any, default: int = 15) -> int:
    """Smaller team's current-season games, read from the stored model input snapshot.

    build_snapshot stores the engine inputs under ``features``; the Over floor used to read
    a ``feature_basis`` key that never exists, so it always saw the default and never fired
    (NBA review 2026-11-20, B2). The true current-season count is preferred over the v9
    engine's ``current_season_games_min``, which counts lifetime rows (B1). This runs above
    the Flat append inside a try that only catches ValueError, so it must never raise:
    unreadable values fall through to the default.
    """
    features = snapshot.get("features") if isinstance(snapshot, dict) else None
    if not isinstance(features, dict):
        return default
    for key in ("current_season_games_played_min", "current_season_games_min"):
        value = features.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            return int(value)
        except (OverflowError, TypeError, ValueError):
            continue
    return default
