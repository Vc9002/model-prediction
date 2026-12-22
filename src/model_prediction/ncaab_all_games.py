"""A stored prediction for every college basketball game (ROADMAP NCAAB-1).

The forecast prices only the games Polymarket lists and logs only the picks that pass its gates, so live
accuracy could be measured on picks alone. This pass predicts every game on ESPN's Division I board with
the serving champions and writes one row per game per run into its own table of ``research.db``.

It is a measurement record. Nothing reads it to price, size, gate or buy, and it holds no result: joining
it to finals is an accuracy read, subject to ``docs/research/sealed_tests.md``.

Rules fixed before the first row:

- A game's prediction of record is the last row observed before its tip.
- A game that has started, or that ESPN does not show as pre-game, is never written.
- A line is used only where the forecast saw that team pairing on Polymarket; no other line is
  substituted. Without one there is no cover or over probability. A forecast that failed before pricing
  anything is recorded as ``forecast_unavailable``, not as Polymarket listing nothing.
- ``served`` probabilities use the calibrators the run's forecast used, taken before the daily
  calibration step refits them; ``calibration_artifact_hash`` names each one.
- ``total_mean`` is what the served model says given that line (it shrinks toward it on thin samples);
  ``total_raw_mean`` is line-free and so comparable across all games.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .college_basketball_forward import (
    _load_ncaab_calibrators,
    _market_identity,
    _ncaab_serving_spread_model,
    _ncaab_serving_total_model,
    _served_probability,
    history_scores_digest,
    ncaab_total_model,
)
from .config import PROJECT_ROOT
from .data_sources.espn import ESPNClient
from .domain import parse_utc, utc_now
from .features.base import FeatureStore, GameRecord
from .models.basketball import UpcomingGame
from .models.ncaab_spread_v8 import LocalFeedCache
from .production_registry import ProductionModelRegistry
from .runtime_paths import rerouted_data_root

TABLE = "ncaab_game_predictions"
LINE_PRICED = "polymarket_main"
LINE_FLIPPED = "orientation_flipped"  # listed with home and away swapped: only the total line applies
LINE_NONE = "unlisted"
LINE_UNKNOWN = "forecast_unavailable"
# The same two teams listed further apart than this are not taken to be the same game.
_SAME_GAME_TOLERANCE = timedelta(hours=6)

_COLUMNS = (
    ("event_id", "TEXT NOT NULL"),
    ("observed_at_utc", "TEXT NOT NULL"),
    ("game_date", "TEXT NOT NULL"),
    ("event_start_utc", "TEXT NOT NULL"),
    ("away_team", "TEXT NOT NULL"),
    ("home_team", "TEXT NOT NULL"),
    ("neutral_site", "INTEGER NOT NULL"),
    ("season_type", "TEXT NOT NULL"),
    ("d1_matchup", "INTEGER NOT NULL"),
    ("teams_in_history", "INTEGER NOT NULL"),
    ("moneyline_model_id", "TEXT NOT NULL"),
    ("moneyline_artifact_hash", "TEXT NOT NULL"),
    ("spread_model_id", "TEXT NOT NULL"),
    ("spread_artifact_hash", "TEXT NOT NULL"),
    ("total_model_id", "TEXT NOT NULL"),
    ("total_artifact_hash", "TEXT NOT NULL"),
    ("margin_engine", "TEXT"),
    ("margin_mean", "REAL NOT NULL"),  # home minus away
    ("margin_sd", "REAL"),
    ("margin_scale", "REAL"),
    ("margin_t_df", "REAL"),  # Student-t degrees of freedom of margin_scale; NULL = normal with margin_sd
    ("home_win_probability_raw", "REAL NOT NULL"),
    ("total_mean", "REAL"),
    ("total_raw_mean", "REAL"),
    ("total_sd", "REAL"),
    ("line_status", "TEXT NOT NULL"),
    ("spread_away_line", "REAL"),
    ("total_line", "REAL"),
    ("current_season_sample", "REAL"),
    ("history_games", "INTEGER NOT NULL"),
    ("history_scores_sha256", "TEXT NOT NULL"),
    ("markets_json", "TEXT NOT NULL"),  # raw and served probabilities per priced market
)


def store_path(data_root: Path | str) -> Path:
    """``research.db`` beside the other runtime research stores, which the nightly backup already copies."""
    return rerouted_data_root(data_root) / "research" / "research.db"


def pregame_games(board: dict[str, Any], observed: datetime) -> tuple[list[dict[str, Any]], int, int]:
    """(games not yet started, count skipped as started or not pre-game, count unreadable)."""
    games: list[dict[str, Any]] = []
    not_pregame = unreadable = 0
    for event in board.get("events") or []:
        try:
            competition = event["competitions"][0]
            state = (competition.get("status") or event.get("status") or {})["type"]["state"]
            sides = {item["homeAway"]: item["team"] for item in competition["competitors"]}
            game: dict[str, Any] = {
                "event_id": str(event["id"]),
                "start": str(event["date"]),
                "away": str(sides["away"]["displayName"]),
                "home": str(sides["home"]["displayName"]),
                "neutral": bool(competition.get("neutralSite", False)),
                "season_type": str((event.get("season") or {}).get("slug", "unknown")),
            }
            start = parse_utc(game["start"])
        except (KeyError, IndexError, TypeError, ValueError):
            unreadable += 1
            continue
        if state != "pre" or start <= observed:
            not_pregame += 1
            continue
        games.append(game)
    return games, not_pregame, unreadable


def line_for(game: dict[str, Any], served_lines: Sequence[dict[str, Any]] | None) -> dict[str, Any]:
    """The Polymarket main lines the forecast priced for this pairing, or none.

    ``None`` means the forecast never got as far as pricing, so what Polymarket lists is not known.
    """
    start = parse_utc(game["start"])
    same: list[dict[str, Any]] = []
    flipped: list[dict[str, Any]] = []
    for entry in served_lines or ():
        pair = (entry.get("away"), entry.get("home"))
        if pair not in {(game["away"], game["home"]), (game["home"], game["away"])}:
            continue
        if abs(parse_utc(str(entry["event_start_utc"])) - start) > _SAME_GAME_TOLERANCE:
            continue
        (same if pair == (game["away"], game["home"]) else flipped).append(entry)
    matched = same or flipped
    if same:
        line_status = LINE_PRICED
    elif flipped:
        line_status = LINE_FLIPPED
    else:
        line_status = LINE_UNKNOWN if served_lines is None else LINE_NONE

    def first(key: str) -> float | None:
        return next((float(e[key]) for e in matched if e.get(key) is not None), None)

    return {
        "line_status": line_status,
        "spread_away_line": first("spread_away_line") if same else None,
        "total_line": first("total_line"),
        "neutral": any(bool(e.get("neutral_site")) for e in matched),
    }


def _check_champions(registry: ProductionModelRegistry, spread_model: Any, total_model: Any) -> None:
    for market, model in (("moneyline", spread_model), ("spread", spread_model), ("total", total_model)):
        champion = registry.champion("NCAAB", market)
        expected = _market_identity(model, market)[0]
        if champion is None or not champion.available or champion.model_id != expected:
            raise ValueError(f"NCAAB {market} champion does not match executable model {expected}")


def _identities(spread_model: Any, total_model: Any) -> dict[str, tuple[str, str]]:
    return {
        market: _market_identity(total_model if market == "total" else spread_model, market)
        for market in ("moneyline", "spread", "total")
    }


def _share_feed_cache(spread_model: Any, total_model: Any) -> None:
    """Let the total champion read through the box-score cache the spread champion fills.

    Each cache parses the same box and player-box folders, about 9,000 files each, so a second one only
    repeats that read. Both caches are left alone unless they read the same sources.
    """

    def sources(cache: LocalFeedCache) -> tuple[Any, ...]:
        return (
            cache._box_roots,
            cache._pb_roots,
            cache._arenas_path,
            cache._sb_stats.raw_root.resolve(),
            cache.archive.stats,
        )

    donor = getattr(spread_model, "feeds", None)
    engine = getattr(total_model, "_core", None)
    own = getattr(engine, "_feeds", None)
    if isinstance(donor, LocalFeedCache) and isinstance(own, LocalFeedCache) and sources(donor) == sources(own):
        engine._feeds = donor


def serving_calibrators(data_root: Path | str, registry: ProductionModelRegistry | None = None) -> dict:
    """The calibrator per market that the forecast prices with, as the files stand now."""
    resolved = registry or ProductionModelRegistry.load(PROJECT_ROOT)
    spread_model = _ncaab_serving_spread_model(resolved)
    total_model = _ncaab_serving_total_model(resolved, default_factory=ncaab_total_model)
    identities = _identities(spread_model, total_model)
    calibrators, _ = _load_ncaab_calibrators(
        Path(data_root), {market: identity[0] for market, identity in identities.items()}
    )
    return calibrators


def _market_entry(prediction: Any, calibrator: Any, sides: tuple[str, str], line: float | None) -> dict:
    raw = {side: float(prediction.probabilities[side]) for side in sides}
    metadata = getattr(calibrator, "metadata", None)
    return {
        "line": line,
        "raw": raw,
        "served": {side: round(_served_probability(calibrator, value), 6) for side, value in raw.items()},
        "calibration": metadata.calibration_method if metadata else "identity",
        "calibration_artifact_hash": metadata.artifact_hash if metadata else "",
    }


def build_rows(
    *,
    data_root: Path | str,
    game_date: str,
    games: Sequence[dict[str, Any]],
    history: Sequence[GameRecord],
    served_lines: Sequence[dict[str, Any]] | None,
    observed: datetime,
    registry: ProductionModelRegistry,
    calibrators: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], Any]:
    """One row per game from fresh instances of the serving champions, and the spread engine summary."""
    spread_model = _ncaab_serving_spread_model(registry)
    total_model = _ncaab_serving_total_model(registry, default_factory=ncaab_total_model)
    _check_champions(registry, spread_model, total_model)
    _share_feed_cache(spread_model, total_model)
    identities = _identities(spread_model, total_model)
    if calibrators is None:
        calibrators = serving_calibrators(data_root, registry)

    lines = [line_for(game, served_lines) for game in games]
    # The id is deliberately not the ESPN id: the forecast prices games under market ids, so nothing in
    # the models may find an upcoming game's own record by id here either.
    upcoming = [
        UpcomingGame(
            f"allgames:{game['event_id']}",
            game["start"],
            game["away"],
            game["home"],
            spread_away_line=line["spread_away_line"],
            total_line=line["total_line"],
            neutral_site=game["neutral"] or line["neutral"],
        )
        for game, line in zip(games, lines, strict=True)
    ]
    predictions = {
        (p.event_id, p.market_type): p
        for p in [
            *spread_model.predict_games(history, upcoming),
            *total_model.predict_games(history, upcoming),
        ]
    }

    known = {name for g in history for name in (g.home_team, g.away_team)}
    d1 = getattr(spread_model, "team_priors", None) or {}
    digest = history_scores_digest(history)
    student_t = getattr(spread_model, "student_t_df", None)
    if not getattr(spread_model, "use_student_t_spreads", False):
        student_t = None

    rows: list[dict[str, Any]] = []
    for game, line, entry in zip(games, lines, upcoming, strict=True):
        moneyline = predictions[(entry.event_id, "moneyline")]
        total = predictions.get((entry.event_id, "total"))
        spread = predictions.get((entry.event_id, "spread"))
        margin = moneyline.inference_inputs
        basis = moneyline.feature_basis or {}
        total_inputs = (total.inference_inputs or {}) if total is not None else {}
        markets = {"moneyline": _market_entry(moneyline, calibrators["moneyline"], ("home", "away"), None)}
        if spread is not None and entry.spread_away_line is not None:
            markets["spread"] = _market_entry(
                spread, calibrators["spread"], ("home", "away"), entry.spread_away_line
            )
        if total is not None and entry.total_line is not None:
            markets["total"] = _market_entry(total, calibrators["total"], ("over", "under"), entry.total_line)
        rows.append(
            {
                "event_id": game["event_id"],
                "observed_at_utc": observed.isoformat(),
                "game_date": game_date,
                "event_start_utc": game["start"],
                "away_team": game["away"],
                "home_team": game["home"],
                "neutral_site": int(entry.neutral_site),
                "season_type": game["season_type"],
                "d1_matchup": int(game["away"] in d1 and game["home"] in d1),
                "teams_in_history": int(game["away"] in known and game["home"] in known),
                "moneyline_model_id": identities["moneyline"][0],
                "moneyline_artifact_hash": identities["moneyline"][1],
                "spread_model_id": identities["spread"][0],
                "spread_artifact_hash": identities["spread"][1],
                "total_model_id": identities["total"][0],
                "total_artifact_hash": identities["total"][1],
                "margin_engine": basis.get("margin_engine"),
                "margin_mean": float(margin["mean"]),
                "margin_sd": margin.get("sd"),
                "margin_scale": margin.get("scale"),
                "margin_t_df": student_t,
                "home_win_probability_raw": float(moneyline.probabilities["home"]),
                "total_mean": total_inputs.get("mean"),
                "total_raw_mean": total_inputs.get("raw_model_mean"),
                "total_sd": total_inputs.get("sd"),
                "line_status": line["line_status"],
                "spread_away_line": entry.spread_away_line,
                "total_line": entry.total_line,
                "current_season_sample": basis.get("current_season_sample"),
                "history_games": len(history),
                "history_scores_sha256": digest,
                "markets_json": json.dumps(markets, sort_keys=True, separators=(",", ":")),
            }
        )
    return rows, getattr(spread_model, "last_margin_engine_summary", None)


def write_rows(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Append rows; a repeat of the same game at the same observation time is ignored."""
    names = [name for name, _ in _COLUMNS]
    schema = ", ".join(f"{name} {kind}" for name, kind in _COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5.0)) as connection, connection:
        connection.execute(
            f"CREATE TABLE IF NOT EXISTS {TABLE} ({schema}, PRIMARY KEY (event_id, observed_at_utc))"
        )
        before = connection.total_changes
        connection.executemany(
            f"INSERT OR IGNORE INTO {TABLE} ({', '.join(names)}) VALUES ({', '.join(':' + n for n in names)})",
            list(rows),
        )
        return connection.total_changes - before


def capture_ncaab_all_games(
    *,
    data_root: Path | str,
    game_date: str,
    served_lines: Sequence[dict[str, Any]] | None = (),
    calibrators: dict[str, Any] | None = None,
    board: dict[str, Any] | None = None,
    registry: ProductionModelRegistry | None = None,
    clock: Callable[[], datetime] = utc_now,
) -> dict[str, Any]:
    """Predict and store every not-yet-started game on one date's board. Raises on failure."""
    started = time.monotonic()
    if board is None:
        board = ESPNClient().scoreboard("NCAAB", game_date)
    history = FeatureStore(data_root).games_before("ncaab", game_date)
    result: dict[str, Any] = {
        "status": "ok",
        "date": game_date,
        "stored": 0,
        "board_games": len(board.get("events") or []),
    }
    if not history:
        return {**result, "status": "data_unavailable", "reason": "no_completed_ncaab_history"}
    # After the board fetch: a game that tipped while it was in flight is then already excluded.
    observed = clock()
    games, result["skipped_not_pregame"], result["skipped_unreadable"] = pregame_games(board, observed)
    if games:
        rows, engine = build_rows(
            data_root=data_root,
            game_date=game_date,
            games=games,
            history=history,
            served_lines=served_lines,
            observed=observed,
            registry=registry or ProductionModelRegistry.load(PROJECT_ROOT),
            calibrators=calibrators,
        )
        result["stored"] = write_rows(store_path(data_root), rows)
        for status in (LINE_PRICED, LINE_FLIPPED, LINE_NONE, LINE_UNKNOWN):
            result[f"line_{status}"] = sum(row["line_status"] == status for row in rows)
        result["d1_matchups"] = sum(row["d1_matchup"] for row in rows)
        result["margin_engine"] = engine
    result["seconds"] = round(time.monotonic() - started, 1)
    return result
