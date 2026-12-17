"""``nba-total-v15-deep``: Flat-only paper rows beside the NBA total champion.

Called by the daily job after the champion's total rows are written, and by the day-file worker
(``log_after_day_build``) so a game whose features were rebuilt after the last daily run before tip
is still logged; the pre-tip re-price never runs it. Features come from the day file that ``model_prediction.nba_total_v15_deep_day``
builds in its own worker, so this pass only reads that file, checks that the listed injuries have
not changed since it was built, and prices the matched Polymarket main line.

The model is off when its registry entry is disabled. It deliberately has no
``challengers.NBA.total`` route: that list does not exist, and its only entry would become the
primary total challenger.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT, is_sport_daily_enabled
from ..data_sources.espn import ESPNClient
from ..domain import MarketType, parse_utc, utc_now
from ..feature_capture import build_snapshot as build_capture_snapshot
from ..models import nba_total_v15_deep as scoring
from ..production_registry import ProductionModelRegistry
from ..runtime_paths import RuntimePaths, rerouted_data_root
from .forecast_nba_spread_challengers import _load_exact, _log_contracts

_logger = logging.getLogger(__name__)

MODEL_ID = "nba-total-v15-deep"
# Not <id>.json: that research file belongs to the training script, which rewrites it on every run.
ARTIFACT_PATH = Path("config/models/research/nba-total-v15-deep-serve.json")

NO_CALL_DAY_FILE_MISSING = "NO_CALL_DAY_FILE_MISSING"
NO_CALL_DAY_FILE_INVALID = "NO_CALL_DAY_FILE_INVALID"
NO_CALL_GAME_MISSING = "NO_CALL_GAME_MISSING"
NO_CALL_GAME_MISMATCH = "NO_CALL_GAME_MISMATCH"
NO_CALL_INJURY_CHANGED_SINCE_BUILD = "NO_CALL_INJURY_CHANGED_SINCE_BUILD"
NO_CALL_NO_MARKET = "NO_CALL_NO_MARKET"
NO_CALL_NO_ASK = "NO_CALL_NO_ASK"

# How long the day-file worker waits for a daily run; with a ~400 s build this stays inside its
# 1500 s supervisor timeout.
LOCK_WAIT_SECONDS = 420.0


def _load_day(path: Path, day: str) -> Mapping[str, Any]:
    from ..nba_total_v15_deep_day import SCHEMA_VERSION

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise scoring.NoCall(NO_CALL_DAY_FILE_MISSING, str(path)) from None
    except ValueError:
        raise scoring.NoCall(NO_CALL_DAY_FILE_INVALID, str(path)) from None
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("day") != day
        or not isinstance(payload.get("games"), dict)
    ):
        raise scoring.NoCall(NO_CALL_DAY_FILE_INVALID, str(path))
    return payload


def _total_rows(data_root: Any, day: str, observed_at: datetime) -> list[dict[str, Any]]:
    from . import forecast as _forecast

    path = rerouted_data_root(Path(data_root)) / "odds" / "nba" / day / "polymarket_snapshots.jsonl"
    rows = _forecast._quotes_known_at(_forecast._read_polymarket_snapshot_rows(path), observed_at)
    return [
        row
        for row in rows
        if row.get("market_type") in ("total", "over_under")
        or "total" in str(row.get("market_slug", "")).lower()
        or "over" in str(row.get("market_slug", "")).lower()
    ]


def _matches_game(row: Mapping[str, Any], away_team: str, home_team: str, start: str) -> bool:
    """Same game test as the champion's total slate."""
    from .forecast_nba_helpers import _nba_same_start_minute, _nba_team_matches

    if not _nba_same_start_minute(str(row.get("event_start_utc") or ""), start):
        return False
    team = str(row.get("team") or "")
    if _nba_team_matches(away_team, team) or _nba_team_matches(home_team, team):
        return True
    text = " ".join(str(row.get(k) or "") for k in ("event_title", "event_slug", "market_slug")).casefold()
    return all(
        any(word in text for word in name.casefold().split() if len(word) > 2)
        for name in (away_team, home_team)
    )


def _contract(
    event_id: str,
    game: Mapping[str, Any],
    start: str,
    market: Mapping[str, Any],
    score: scoring.TotalScore,
) -> dict[str, Any]:
    line = float(market["line"])
    p_over = score.p_over(line)
    selection, probability, side = (
        ("over", p_over, "long") if p_over >= 0.5 else ("under", 1 - p_over, "short")
    )
    ask = market[side]["ask"]
    if ask is None or not 0 < float(ask) < 1:
        raise scoring.NoCall(NO_CALL_NO_ASK)
    lineage = market.get("_lineage") or {}
    return {
        "event_id": event_id,
        "event_start_utc": start,
        "away_team": game["away_team"],
        "home_team": game["home_team"],
        "selection": selection,
        "line": line,
        "executable_ask": float(ask),
        "model_probability": round(probability, 6),
        "model_uncertainty": None,
        "observed_at_utc": lineage.get("market_quote_observed_at_utc") or market[side].get("observed_at_utc"),
        "market_slug": market.get("market_slug"),
        "market_lineage": market.get("_lineage"),
        "mean": round(score.mean, 3),
        "sigma": round(score.sigma, 3),
        "injuries": game["injuries"],
    }


def log_nba_total_v15_deep(
    *,
    args_date: str,
    config: dict,
    registry: Any,
    bans: Any,
    flat_ledger: Any,
    data_root: Any,
    only_missing: bool = False,
) -> dict[str, Any]:
    """``only_missing`` skips games that already have an open row: the ledger's duplicate key includes
    the line, so a caller that did not clear today's rows first would add a second one when it moves."""
    started = time.monotonic()
    if flat_ledger is None:
        return {"status": "no_flat_ledger"}
    entry = ProductionModelRegistry.load(PROJECT_ROOT).entries.get(MODEL_ID)
    if entry is None or not entry.available:
        return {"status": "off"}
    artifact, artifact_problem = _load_exact(MODEL_ID, ARTIFACT_PATH)
    if artifact is None:
        return {"status": "unavailable", "logged": 0, "reason": artifact_problem}

    from .. import nba_total_v15_deep_day as day_builder
    from ..learned_forward import _teams
    from . import forecast as _forecast

    paths = RuntimePaths.resolve(repo_root=PROJECT_ROOT)
    observed = utc_now()
    try:
        day_file = _load_day(
            day_builder.day_file_path(day_builder.work_dir(paths.runtime_root), args_date), args_date
        )
    except scoring.NoCall as refusal:
        return {"status": "unavailable", "logged": 0, "reason": refusal.code}

    upcoming: list[tuple[str, str, str, str]] = []
    for event in ESPNClient().scoreboard("NBA", args_date).get("events", []):
        try:
            start = str(event["date"])
            if parse_utc(start) <= observed or (event.get("season") or {}).get("slug") == "preseason":
                continue
            away_team, home_team = _teams(event)
            upcoming.append((str(event["id"]), start, away_team, home_team))
        except (KeyError, TypeError, ValueError):
            continue
    if only_missing:
        have = {row["event_id"] for row in flat_ledger.open_rows() if row["model_version"] == MODEL_ID}
        upcoming = [game for game in upcoming if game[0] not in have]
    if not upcoming:
        return {"status": "ok", "games": 0, "logged": 0}

    total_rows = _total_rows(data_root, args_date, observed)
    injuries = day_builder.injury_states(
        paths.runtime_root / "injury_reports" / "nba",
        args_date,
        [
            {"event_id": e, "start_utc": start, "home_name": home, "away_name": away}
            for e, start, away, home in upcoming
        ],
        observed,
    )

    scorer: scoring.V15DeepScorer | None = None
    contracts: list[dict[str, Any]] = []
    no_calls: dict[str, str] = {}
    for event_id, start, away_team, home_team in upcoming:
        game = day_file["games"].get(event_id)
        try:
            if game is None:
                raise scoring.NoCall(NO_CALL_GAME_MISSING)
            if (game["home_team"], game["away_team"]) != (home_team, away_team) or parse_utc(
                game["start_utc"]
            ) != parse_utc(start):
                raise scoring.NoCall(NO_CALL_GAME_MISMATCH)
            if game["no_call"]:
                raise scoring.NoCall(str(game["no_call"]))
            if game["injuries"]["fingerprint"] != injuries[event_id]["fingerprint"]:
                raise scoring.NoCall(NO_CALL_INJURY_CHANGED_SINCE_BUILD)
            candidates = [r for r in total_rows if _matches_game(r, away_team, home_team, start)]
            market = _forecast._select_nba_total_market(candidates, as_of=observed)
            if market is None:
                raise scoring.NoCall(NO_CALL_NO_MARKET)
            if scorer is None:
                scorer = scoring.V15DeepScorer.load(artifact, paths.models_root)
            contracts.append(_contract(event_id, game, start, market, scorer.score(game)))
        except scoring.NoCall as refusal:
            no_calls[event_id] = refusal.code

    artifact_hash = str(artifact["artifact_hash"])

    def _snapshot(contract: dict[str, Any]) -> str:
        snapshot = build_capture_snapshot(
            sport="nba",
            market_type="total",
            model_version=MODEL_ID,
            event_id=contract["event_id"],
            event_start_utc=contract["event_start_utc"],
            home_team=contract["home_team"],
            away_team=contract["away_team"],
            selection=contract["selection"],
            line=contract["line"],
            probability=float(contract["model_probability"]),
            observed_at_utc=str(contract.get("observed_at_utc") or observed.isoformat()),
            artifact_hash=artifact_hash,
            features={
                "mean": contract["mean"],
                "sigma": contract["sigma"],
                "bundle_sha256": artifact["bundle_sha256"],
                "features_as_of_utc": day_file["as_of_utc"],
                "day_inputs_key": day_file.get("inputs_key"),
                "injuries": contract["injuries"],
            },
        )
        return json.dumps(snapshot, sort_keys=True, allow_nan=False)

    def _rationale(contract: dict[str, Any]) -> str:
        return (
            f"Paper challenger {MODEL_ID}: expected total {contract['mean']:.1f} (sd {contract['sigma']:.1f}) "
            f"vs line {contract['line']}; P({contract['selection']}) "
            f"{float(contract['model_probability']) * 100:.1f}% at ask "
            f"{float(contract['executable_ask']) * 100:.1f}%. market_slug={contract.get('market_slug')}"
        )

    summary = _log_contracts(
        MODEL_ID,
        contracts,
        artifact_hash=artifact_hash,
        calibration_method="total_normal",
        rationale_for=_rationale,
        snapshot_for=_snapshot,
        config=config,
        registry=registry,
        bans=bans,
        flat_ledger=flat_ledger,
        decision_time=utc_now(),
        market_type=MarketType.TOTAL,
    )
    summary.update(
        status="ok",
        games=len(upcoming),
        no_calls=dict(Counter(no_calls.values())),
        seconds=round(time.monotonic() - started, 1),
    )
    return summary


def run_nba_total_v15_deep_best_effort(**kwargs: Any) -> dict[str, Any]:
    """:func:`log_nba_total_v15_deep` that never raises into the champion's pass."""
    try:
        return log_nba_total_v15_deep(**kwargs)
    except Exception as problem:
        _logger.warning("%s logging did not run", MODEL_ID, exc_info=True)
        return {
            "status": "unavailable",
            "logged": 0,
            "reason": f"{type(problem).__name__}: {str(problem)[:200]}",
        }


def _every_game_has_a_row(day: str, runtime_root: Path, ledger: Any) -> bool:
    """Checked before the daily lock, which the live pre-tip re-price gives up on rather than waits for."""
    from .. import nba_total_v15_deep_day as day_builder

    try:
        games = _load_day(day_builder.day_file_path(day_builder.work_dir(runtime_root), day), day)["games"]
    except scoring.NoCall:
        return False
    have = {row["event_id"] for row in ledger.open_rows() if row["model_version"] == MODEL_ID}
    now = utc_now()
    return all(
        event_id in have or game.get("no_call") or parse_utc(game["start_utc"]) <= now
        for event_id, game in games.items()
    )


def log_after_day_build(day: str) -> dict[str, Any]:
    """Log today's games that have no open row, under the daily lock; never raises."""
    try:
        from ..config import load_config
        from ..daily_lock import acquire_lock, release_lock
        from ..main_ledgers import flat_ledger
        from ..nba_pretip_reprice import _load_pricing_context, forecast_data_root

        # The off switches come before the lock: a pass that can never log must not hold it.
        entry = ProductionModelRegistry.load(PROJECT_ROOT).entries.get(MODEL_ID)
        if entry is None or not entry.available or not is_sport_daily_enabled(load_config(), "NBA"):
            return {"status": "off"}
        artifact, artifact_problem = _load_exact(MODEL_ID, ARTIFACT_PATH)
        if artifact is None:
            return {"status": "unavailable", "logged": 0, "reason": artifact_problem}
        paths = RuntimePaths.resolve(repo_root=PROJECT_ROOT, require_external_runtime=True)
        root = forecast_data_root()
        ledger = flat_ledger(root, "nba")
        if _every_game_has_a_row(day, paths.runtime_root, ledger):
            return {"status": "ok", "games": 0, "logged": 0}
        lock = acquire_lock(paths.daily_lock, wait_seconds=LOCK_WAIT_SECONDS)
        if lock is None:
            return {"status": "daily_lock_busy", "logged": 0}
        try:
            config, registry, bans = _load_pricing_context()
            return run_nba_total_v15_deep_best_effort(
                args_date=day,
                config=config,
                registry=registry,
                bans=bans,
                flat_ledger=ledger,
                data_root=root,
                only_missing=True,
            )
        finally:
            release_lock(lock)
    except Exception as problem:
        _logger.warning("%s logging after the day build did not run", MODEL_ID, exc_info=True)
        return {"status": "unavailable", "logged": 0, "reason": f"{type(problem).__name__}: {problem}"[:200]}


__all__ = [
    "MODEL_ID",
    "log_after_day_build",
    "log_nba_total_v15_deep",
    "run_nba_total_v15_deep_best_effort",
]
