"""NBA market-anchored challenger ``nba-anchor-v10``: one Flat row per priced game and market.

Wiring spec: ``outputs/nba/v10_harness/ANCHOR_WIRING.md``; plan and decisions:
``.planning/quick/261121-nw1-nba-v10-wiring/261121-nw1-PLAN.md``. Gate G1 failed, so the artifact
ships lambda = 0: the v10 price IS the anchor (devigged sportsbook consensus, else the Polymarket
mid), and the only edge it can show is anchor vs the Polymarket ask (track T-B).

Isolation from the v9 champion is the point of this module:
- the NBA slates only collect plain inputs here (``spread_inputs`` / ``total_inputs``), after v9's
  priced contracts are final, and a failure there returns no inputs;
- rows are written after v9 has been logged, straight through ``flat_ledger.append_evaluated``
  (not ``_append_secondary_ledger``, whose callers count v9's Flat writes), never to Main, and never
  through the spread logger's moneyline-coherence supersede;
- every failure is contained by the caller and reported in the slate result.
That is the challenger path, used while another model is the NBA champion for the market. Since the
operator override of 2026-11-28 the champion map can name ``nba-anchor-v10`` itself: the slate then
prices the pinned v9.1 engine (``load_serving_artifacts`` / ``serving_slate``) and
``log_nba_anchor_v10_serving`` writes its Main and Flat rows from the production artifact
(``config/models/nba-anchor-v10.json``, ``main_min_edge`` -1.0 = no edge floor), and the challenger
path above does not run, so no market ever holds two copies of the same call.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

from ..config import PROJECT_ROOT, unit_policy
from ..data_sources.nba_pretip_capture import espn_odds_path
from ..data_sources.polymarket_us import probability_to_american
from ..domain import EASTERN, League, MarketType, ModelOrigin, PickRequest, parse_utc
from ..eligibility import evaluate_eligibility
from ..entities import EntityResolutionError
from ..ledger import DuplicatePickError
from ..models.nba_anchor_v10 import (
    NBA_ANCHOR_V10_VERSION,
    NBA_ANCHOR_V12_SPREAD_VERSION,
    NBA_TOTAL_V14_VERSION,
    AnchorParams,
    AnchorQuote,
    CapturedAnchorSource,
    ContractQuote,
    FallbackAnchorSource,
    price_game,
    taker_fee_per_contract,
)
from ..models.nba_total_v14 import (
    TotalV14ProductionEngine,
    compute_pm_drift,
    price_v14_total_decision,
    score_v14_cls_over,
)
from ..nba_anchor_v10_replay import build_snapshot as build_replay_snapshot
from ..nba_total_v14_replay import build_snapshot as build_v14_replay_snapshot
from ..production_registry import compute_artifact_hash

_logger = logging.getLogger(__name__)

ANCHOR_ARTIFACT = Path("config/models/research/nba-anchor-v10.json")
# The production artifact the champion route serves (operator override 2026-11-28): derived from the
# research artifact, with the Main threshold lifted to "no edge floor" and the underlying engines pinned.
SERVING_ARTIFACT = Path("config/models/nba-anchor-v10.json")
SERVING_ARTIFACTS: dict[str, Path] = {
    NBA_ANCHOR_V10_VERSION: SERVING_ARTIFACT,
    NBA_ANCHOR_V12_SPREAD_VERSION: Path("config/models/nba-anchor-v12-spread.json"),
    NBA_TOTAL_V14_VERSION: Path("config/models/nba-total-v14.json"),
}
RESEARCH_MODELS_DIR = Path("config/models/research")
V91_TOTAL_ARTIFACT = Path("config/models/research/nba-total-margin-v9-1.json")
SOURCE_CONSENSUS = "espn_consensus_devig"
SOURCE_POLYMARKET_MID = "polymarket_mid"
# A capture older than this is not an anchor: near tip the consensus worker writes every 10 min and
# the Polymarket quote v9 prices is minutes old, while daily runs are hours apart, so 90 min admits
# this run's captures and rejects a previous run's line.
ANCHOR_MAX_AGE = timedelta(minutes=90)
TB_THRESHOLD = 0.030  # plan section 9, pinned: consensus prob minus Polymarket ask, gross of fee
# A Polymarket mid is an anchor only on a two-sided quote at most 10 points wide: the priced rung
# is normally 1-3 points wide, and a wider book is a resting placeholder (2026-11-21 NO @ SA total:
# over bid 3c / ask 50c), whose midpoint is not a price.
MID_MAX_WIDTH = 0.10
REASON_ANCHOR_MISSING = "NO_CALL_ANCHOR_MISSING"
REASON_NO_ASK = "NO_EXECUTABLE_ASK"

_LOW_SIDE = {"spread": "away", "total": "under"}
_HIGH_SIDE = {"spread": "home", "total": "over"}
# Polymarket row sides: spread long = away at +line, short = home; total long = over, short = under.
_ROW_SIDE = {"spread": {"away": "long", "home": "short"}, "total": {"over": "long", "under": "short"}}


def _load_verified(relative: Path) -> dict[str, Any]:
    payload = json.loads((PROJECT_ROOT / relative).read_text(encoding="utf-8"))
    if payload.get("artifact_hash") != compute_artifact_hash(payload):
        raise ValueError(f"artifact_hash mismatch for {relative}")
    return payload


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _row_mid(side: Any) -> float | None:
    """A side's mid, only from a two-sided quote no wider than ``MID_MAX_WIDTH``."""
    if not isinstance(side, dict):
        return None
    bid, ask = _finite(side.get("bid")), _finite(side.get("ask"))
    # The 1e-9 keeps a quote exactly 10 points wide (0.55 - 0.45 in floats) inside the limit.
    if bid is None or ask is None or not 0.0 <= ask - bid <= MID_MAX_WIDTH + 1e-9:
        return None
    mid = _finite(side.get("midpoint"))
    if mid is None:
        mid = (bid + ask) / 2.0
    return mid if 0.0 < mid < 1.0 else None


def _row_ask(side: Any) -> float | None:
    ask = _finite(side.get("ask")) if isinstance(side, dict) else None
    return ask if ask is not None and 0.0 < ask < 1.0 else None


def devig_market_probability(ask: float | None, opp_ask: float | None) -> float | None:
    """Proportional devig of a two-sided executable ask pair: the picked side's fair price.

    Polymarket quotes both sides of a contract as asks that sum to a little over 1 (the overround),
    so the raw ask overstates what the market thinks the side is worth. Both asks are required;
    a one-sided or malformed quote returns None and the caller keeps the raw-ask edge.
    """
    if ask is None or opp_ask is None or not 0.0 < ask < 1.0 or not 0.0 < opp_ask < 1.0:
        return None
    return ask / (ask + opp_ask)


def _season_types(events: list[dict]) -> dict[str, str]:
    out = {}
    for event in events:
        try:
            out[str(event["id"])] = str((event.get("season") or {}).get("slug") or "")
        except (AttributeError, KeyError, TypeError):
            continue
    return out


def _contract_input(market_type: str, prediction: Any, market: dict, model_mean: float, **extra: Any) -> dict:
    sides = _ROW_SIDE[market_type]
    return {
        "event_id": str(prediction.event_id),
        "event_start_utc": str(prediction.event_start_utc),
        "away_team": prediction.away_team,
        "home_team": prediction.home_team,
        "market_type": market_type,
        # Spread: home-margin convention (away covers iff home margin < line), as v9 receives it.
        "contract_line": float(market["line"]),
        "asks": {side: _row_ask(market.get(row_side)) for side, row_side in sides.items()},
        "mids": {side: _row_mid(market.get(row_side)) for side, row_side in sides.items()},
        "quote_observed_at_utc": str(market.get("observed_at_utc") or ""),
        "market_slug": market.get("market_slug"),
        "market_lineage": market.get("_lineage"),
        "model_mean": float(model_mean),
        **extra,
    }


def spread_inputs(predictions: list, market_by_event_id: dict[str, dict], events: list[dict]) -> list[dict]:
    """v10 spread inputs: v9's own served home-margin mean on the contract v9 priced."""
    season_types = _season_types(events)
    out = []
    for prediction in predictions:
        mean = _finite((prediction.inference_inputs or {}).get("mean"))
        market = market_by_event_id.get(prediction.event_id)
        if mean is None or market is None:
            continue
        out.append(
            _contract_input(
                "spread",
                prediction,
                market,
                mean,
                model_source="nba-spread-margin-v9",
                season_type=season_types.get(str(prediction.event_id), ""),
            )
        )
    return out


def total_inputs(
    history: list,
    upcoming: list,
    v9_predictions: list,
    market_by_event_id: dict[str, dict],
    events: list[dict],
) -> list[dict]:
    """v10 total inputs: the v9.1 totals engine (B5 + B6 + B7) on v9's history and upcoming games.

    ``season_types`` comes from the scoreboard (schedule information known before tip), so the B7
    playoff offset applies in the postseason.
    """
    from ..models.nba_v91 import NBAStructuralV91Engine

    if not upcoming:
        return []
    artifact = _load_verified(V91_TOTAL_ARTIFACT)
    season_types = _season_types(events)
    engine = NBAStructuralV91Engine.from_artifact(artifact)
    v91 = {
        str(p.event_id): p
        for p in engine.predict_games(history, upcoming, season_types=season_types)
        if p.market_type == "total"
    }
    out = []
    for prediction in v9_predictions:
        v91_prediction = v91.get(str(prediction.event_id))
        mean = _finite(((v91_prediction.inference_inputs or {}) if v91_prediction else {}).get("mean"))
        market = market_by_event_id.get(prediction.event_id)
        if mean is None or market is None:
            continue
        out.append(
            _contract_input(
                "total",
                prediction,
                market,
                mean,
                model_source=str(artifact.get("model_version")),
                model_artifact_hash=str(artifact["artifact_hash"]),
                v9_mean=_finite((prediction.inference_inputs or {}).get("mean")),
                season_type=season_types.get(str(prediction.event_id), ""),
            )
        )
    return out


def load_serving_artifacts(
    market: str,
    load_exact: Callable[[str], tuple[dict[str, Any] | None, str | None]],
    *,
    model_version: str = NBA_ANCHOR_V10_VERSION,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """(anchor artifact, underlying engine artifact, error) for ``market`` when anchored v10/v12 serves.

    Fail closed: any problem returns an error and no artifacts, and the slate reports a blocked
    result. There is deliberately no fallback to an older NBA engine here: pricing a game with a
    different model than the one the champion map names would label its rows with the wrong id.
    ``load_exact`` is the slate's exact-artifact loader (identity, then hash).
    """
    artifact, error = load_exact(model_version)
    if artifact is None:
        return None, None, error
    try:
        params = AnchorParams.from_artifact(artifact)
        _ = params.markets[market]
    except (KeyError, TypeError, ValueError) as exc:
        return None, None, f"{model_version} artifact has no usable market parameters: {exc!r}"
    underlying_id = (artifact.get("underlying_model") or {}).get(market)
    pinned = (artifact.get("underlying_artifact_hash") or {}).get(market)
    if not underlying_id or not pinned:
        return None, None, f"{model_version} artifact names no pinned {market} engine"
    path = PROJECT_ROOT / RESEARCH_MODELS_DIR / f"{underlying_id}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, None, f"underlying engine artifact unreadable for {underlying_id}: {exc}"
    if payload.get("model_version") != underlying_id:
        return None, None, f"underlying artifact model_version does not match {underlying_id}"
    if payload.get("artifact_hash") != compute_artifact_hash(payload):
        return None, None, f"artifact_hash mismatch for {underlying_id}"
    if payload["artifact_hash"] != pinned:
        return None, None, f"{underlying_id} is not the engine {model_version} was pinned to"
    try:
        engine_for(payload)
    except (KeyError, TypeError, ValueError) as exc:
        return None, None, f"underlying engine {underlying_id} does not construct: {exc!r}"
    return artifact, payload, None


class _PlayerV10SpreadEngine:
    """Spread adapter serving ``nba-player-v10`` (avail) margins behind ``nba-anchor-v12-spread``."""

    def __init__(self, underlying: dict[str, Any]) -> None:
        from ..models.nba_player_v10 import PlayerV10Coefficients

        self.model_version = str(underlying.get("model_version") or "nba-player-v10")
        self.coefs = PlayerV10Coefficients.from_dict(underlying["coefficients"]["avail"])

    def predict_games(
        self,
        history: list,
        upcoming: list,
        *,
        season_types: dict[str, str] | None = None,
    ) -> list[Any]:
        from datetime import date

        from ..data_sources import nba_injury_live
        from ..data_sources.nba_injury_report import TEAM_TRICODES
        from ..domain import League, utc_now
        from ..features.nba_player_ratings import GameBox, season_year_of
        from ..models.base import GamePrediction
        from ..nba_v10_forward import (
            ForwardConfig,
            _AtTime,
            box_feed_reason,
            live_injury_index,
            load_or_build_state,
            predict_game,
        )
        from ..runtime_paths import RuntimePaths

        if not upcoming:
            return []
        paths = RuntimePaths.resolve(repo_root=PROJECT_ROOT)
        cfg = ForwardConfig.default(paths.runtime_root, PROJECT_ROOT, paths.research_root)
        by_day: dict[str, list[Any]] = {}
        for game in upcoming:
            try:
                day = parse_utc(str(game.event_start_utc)).astimezone(EASTERN).date().isoformat()
            except ValueError:
                continue
            by_day.setdefault(day, []).append(game)

        now = utc_now()
        out: list[GamePrediction] = []
        sd = float(self.coefs.sigma_margin)
        for day, day_games in by_day.items():
            try:
                fs, _ = load_or_build_state(cfg, day)
            except OSError:
                _logger.warning("nba-player-v10 forward state unavailable for %s", day, exc_info=True)
                continue
            if fs is None:
                continue
            report_dates = sorted({day, (date.fromisoformat(day) - timedelta(days=1)).isoformat()})
            reports = nba_injury_live.load_reports(cfg.injury_root, report_dates)
            rows = nba_injury_live.load_rows(cfg.injury_root, report_dates)
            index = live_injury_index(reports, rows, now)
            injuries = _AtTime(index, now)
            for game in day_games:
                home_id = fs.team_ids.get(game.home_team)
                away_id = fs.team_ids.get(game.away_team)
                home_tc = TEAM_TRICODES.get(game.home_team)
                away_tc = TEAM_TRICODES.get(game.away_team)
                if not (home_id and away_id and home_tc and away_tc):
                    continue
                if box_feed_reason(fs, home_id, away_id) is not None:
                    continue
                gbox = GameBox(
                    event_id=str(game.event_id),
                    date=day,
                    start_utc=str(game.event_start_utc),
                    season_year=season_year_of(day),
                    season_type=(season_types or {}).get(str(game.event_id), "regular-season"),
                    home_id=home_id,
                    away_id=away_id,
                    home_name=home_tc,
                    away_name=away_tc,
                    home_score=0,
                    away_score=0,
                    players=None,
                )
                pred = predict_game(fs, gbox, injuries)
                avail = pred.get("avail") or {}
                margin = _finite(avail.get("margin"))
                if avail.get("reason") is not None or margin is None:
                    continue
                p_away = NormalDist().cdf((float(game.spread_away_line or 0.0) - margin) / sd)
                out.append(
                    GamePrediction(
                        event_id=str(game.event_id),
                        event_start_utc=str(game.event_start_utc),
                        league=League.NBA,
                        away_team=game.away_team,
                        home_team=game.home_team,
                        market_type="spread",
                        line=game.spread_away_line,
                        probabilities={"away": p_away, "home": 1.0 - p_away},
                        uncertainty=sd,
                        model_version=self.model_version,
                        feature_basis={"variant": "avail", "source": self.model_version},
                        rationale=f"nba-player-v10 avail margin {margin:+.2f}",
                        inference_inputs={"mean": margin, "sd": sd},
                    )
                )
        return out


def engine_for(underlying: dict[str, Any]) -> Any:
    """The underlying engine an anchor artifact names (built per slate, never cached)."""
    if underlying.get("model_version") == "nba-total-v14-engine":
        return TotalV14ProductionEngine(underlying)
    if underlying.get("model_version") == "nba-player-v10":
        return _PlayerV10SpreadEngine(underlying)
    from ..models.nba_v91 import NBAStructuralV91Engine

    return NBAStructuralV91Engine.from_artifact(underlying)


def serving_inputs(
    market_type: str,
    predictions: list,
    market_by_event_id: dict[str, dict],
    events: list[dict],
    *,
    model_source: str,
    model_artifact_hash: str,
) -> list[dict]:
    """Champion-path inputs: the underlying engine's own mean on the contract the slate matched."""
    season_types = _season_types(events)
    out = []
    for prediction in predictions:
        inputs = prediction.inference_inputs or {}
        mean = _finite(inputs.get("mean"))
        market = market_by_event_id.get(prediction.event_id)
        if mean is None or market is None:
            continue
        extra: dict[str, Any] = {}
        if "v9_mean" in inputs:
            extra["v9_mean"] = _finite(inputs.get("v9_mean"))
        if "p_cls_over" in inputs:
            extra["p_cls_over"] = _finite(inputs.get("p_cls_over"))
        if "v14_ctx" in inputs:
            extra["v14_ctx"] = inputs.get("v14_ctx")
        out.append(
            _contract_input(
                market_type,
                prediction,
                market,
                mean,
                model_source=model_source,
                model_artifact_hash=model_artifact_hash,
                season_type=season_types.get(str(prediction.event_id), ""),
                **extra,
            )
        )
    return out


def serving_slate(
    market_type: str,
    *,
    predictions: list,
    market_by_event_id: dict[str, dict],
    events: list[dict],
    args_date: str,
    observed_at: Any,
    unmatched: list[dict[str, str]],
    underlying: dict[str, Any],
    model_version: str = NBA_ANCHOR_V10_VERSION,
) -> dict[str, Any]:
    """The slate result when an anchored model is champion: inputs for the logger, no legacy contracts.

    A matched game the engine produced no usable mean for is carried in ``no_model_event_ids`` so the
    logger can report it as a no-call: otherwise the refresh would reopen an earlier run's row for it.
    """
    inputs = serving_inputs(
        market_type,
        predictions,
        market_by_event_id,
        events,
        model_source=str(underlying["model_version"]),
        model_artifact_hash=str(underlying["artifact_hash"]),
    )
    covered = {entry["event_id"] for entry in inputs}
    return {
        "sport": f"nba_{market_type}",
        "model_name": f"NBA {market_type.title()} ({model_version})",
        "model_version": model_version,
        "model_qualified": False,
        "anchor_v10_serving": True,
        "underlying_model": str(underlying["model_version"]),
        "game_date": args_date,
        "scheduled_games": len(events),
        "market_candidates": len(market_by_event_id),
        "priced_contracts": [],
        "unmatched": unmatched,
        "observed_at_utc": observed_at.isoformat(),
        "anchor_v10_inputs": inputs,
        "no_model_event_ids": sorted(event_id for event_id in market_by_event_id if event_id not in covered),
    }


def total_shadow_inputs(
    history: list,
    upcoming: list,
    market_by_event_id: dict[str, dict],
    events: list[dict],
    *,
    registry: Any | None = None,
) -> list[dict]:
    """``nba-anchor-v10`` total inputs for its Flat rows beside another anchored total champion.

    Switched by v10's place in ``challengers.NBA.spread``: it has no total key of its own, because the
    only entry in a new list would become the primary total challenger. Returns no inputs on any
    failure, so the champion's slate is never affected.
    """
    try:
        from ..production_registry import ProductionModelRegistry
        from .forecast_nba_spread_challengers import _load_exact

        if registry is None:
            registry = ProductionModelRegistry.load(PROJECT_ROOT)
        routed = {entry.model_id for entry in registry.challengers_for("NBA", "spread")}
        champion = registry.champion("NBA", "total")
        if NBA_ANCHOR_V10_VERSION not in routed or (
            champion is not None and champion.model_id == NBA_ANCHOR_V10_VERSION
        ):
            return []
        artifact, underlying, error = load_serving_artifacts("total", _load_exact)
        if artifact is None or underlying is None:
            _logger.warning("nba-anchor-v10 total shadow unavailable: %s", error)
            return []
        predictions = [
            prediction
            for prediction in engine_for(underlying).predict_games(
                history, upcoming, season_types=_season_types(events)
            )
            if prediction.market_type == "total"
        ]
        return serving_inputs(
            "total",
            predictions,
            market_by_event_id,
            events,
            model_source=str(underlying.get("model_version")),
            model_artifact_hash=str(underlying.get("artifact_hash")),
        )
    except Exception:  # shadow logging is best-effort by design
        _logger.warning("nba-anchor-v10 total shadow inputs not built", exc_info=True)
        return []


def log_total_shadow(
    inputs: list[dict],
    *,
    data_root: Any,
    args_date: str,
    config: dict,
    registry: Any,
    bans: Any,
    flat_ledger: Any,
) -> dict[str, Any]:
    """Append the Flat-only ``nba-anchor-v10`` total rows. Never raises, never reaches Main."""
    try:
        summary = log_nba_anchor_v10(
            forecast={"anchor_v10_inputs": inputs},
            market="total",
            data_root=data_root,
            args_date=args_date,
            config=config,
            registry=registry,
            bans=bans,
            flat_ledger=flat_ledger,
            artifact_rel=SERVING_ARTIFACT,
        )
    except Exception as error:
        _logger.warning("nba-anchor-v10 total shadow did not log", exc_info=True)
        return {"status": "unavailable", "logged": 0, "reason": type(error).__name__}
    return {
        "status": "ok",
        "games": summary.get("games", len(inputs)),
        "logged": summary.get("logged", 0),
        "anchor_sources": summary.get("anchor_sources", {}),
        "skip_counts": summary.get("skip_counts", {}),
    }


def anchor_mean(line: float, p_low: float, sigma: float) -> float:
    """Line-space mean implied by a fair probability at a quoted line.

    ``p_low`` is P(away covers) for spreads (home margin below ``line``) or P(under) for totals. At
    lambda = 0 the anchored probability at the contract line is Phi((C - mean) / sigma), which gives
    back ``p_low`` exactly when C equals the quoted line.
    """
    return line - sigma * NormalDist().inv_cdf(p_low)


def _consensus_quotes(
    data_root: Any, dates: set[str], sigmas: dict[str, float]
) -> tuple[dict[tuple[str, str], list[AnchorQuote]], dict[tuple, dict]]:
    quotes: dict[tuple[str, str], list[AnchorQuote]] = {}
    meta: dict[tuple, dict] = {}
    for day in sorted(dates):
        path = espn_odds_path(data_root, day)
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for raw in handle:
                try:
                    record = json.loads(raw)
                    event_id = str(record["event_id"])
                    observed = str(record["observed_at_utc"])
                    parse_utc(observed)
                    consensus = record.get("consensus") or {}
                except (KeyError, TypeError, ValueError):
                    continue
                spread = consensus.get("spread") or {}
                total = consensus.get("total") or {}
                home_line = _finite(spread.get("home_line"))
                candidates = {
                    # ESPN's home_line is negative when home is favoured; the anchor line is the
                    # home-margin line (positive when home is favoured).
                    "spread": (None if home_line is None else -home_line, _finite(spread.get("away"))),
                    "total": (_finite(total.get("line")), _finite(total.get("under"))),
                }
                books = {"spread": spread.get("n_books"), "total": total.get("n_books")}
                for market, (line, p_low) in candidates.items():
                    # A single-market artifact (nba-anchor-v12-spread) carries no sigma for the other
                    # market, while the captured consensus record always holds both.
                    if market not in sigmas:
                        continue
                    if line is None or p_low is None or not 0.0 < p_low < 1.0:
                        continue  # fail closed: a line without a devigged pair is not a consensus
                    mean = anchor_mean(line, p_low, sigmas[market])
                    quotes.setdefault((event_id, market), []).append(
                        AnchorQuote(event_id, market, mean, SOURCE_CONSENSUS, observed, benchmark_only=False)
                    )
                    meta[(event_id, market, SOURCE_CONSENSUS, observed)] = {
                        "anchor_quoted_line": line,
                        "anchor_fair_prob_low": p_low,
                        "anchor_n_books": books[market],
                        "anchor_providers": [
                            p.get("provider_name")
                            for p in record.get("providers") or []
                            if not p.get("is_live")
                        ],
                    }
    return quotes, meta


def _polymarket_mid_quotes(
    inputs: list[dict], sigmas: dict[str, float]
) -> tuple[dict[tuple[str, str], list[AnchorQuote]], dict[tuple, dict]]:
    quotes: dict[tuple[str, str], list[AnchorQuote]] = {}
    meta: dict[tuple, dict] = {}
    for entry in inputs:
        market = entry["market_type"]
        low, high = entry["mids"].get(_LOW_SIDE[market]), entry["mids"].get(_HIGH_SIDE[market])
        lows = [p for p in (low, None if high is None else 1.0 - high) if p is not None]
        observed = entry["quote_observed_at_utc"]
        if not lows or not observed:
            continue
        p_low = sum(lows) / len(lows)
        if not 0.0 < p_low < 1.0:
            continue
        line = float(entry["contract_line"])
        mean = anchor_mean(line, p_low, sigmas[market])
        key = (entry["event_id"], market)
        quotes.setdefault(key, []).append(
            AnchorQuote(
                entry["event_id"], market, mean, SOURCE_POLYMARKET_MID, observed, benchmark_only=False
            )
        )
        meta[(*key, SOURCE_POLYMARKET_MID, observed)] = {
            "anchor_quoted_line": line,
            "anchor_fair_prob_low": round(p_low, 6),
            "anchor_n_books": None,
            "anchor_providers": ["polymarket_us"],
        }
    return quotes, meta


def _tb_block(entry: dict, call: Any, anchor_meta: dict, sigma: float) -> dict[str, Any]:
    """Track T-B: consensus probability minus the Polymarket ask, per side, gross of fee."""
    if call.anchor_source != SOURCE_CONSENSUS or call.anchor_line is None:
        return {"evaluated": False, "flag": False, "threshold": TB_THRESHOLD}
    market = entry["market_type"]
    p_low = NormalDist().cdf((float(entry["contract_line"]) - float(call.anchor_line)) / sigma)
    probs = {_LOW_SIDE[market]: p_low, _HIGH_SIDE[market]: 1.0 - p_low}
    gaps = {
        side: round(prob - ask, 6)
        for side, prob in probs.items()
        if (ask := entry["asks"].get(side)) is not None
    }
    best = max(gaps, key=lambda side: gaps[side], default=None)
    return {
        "evaluated": True,
        "threshold": TB_THRESHOLD,
        "consensus_prob_at_contract": {side: round(p, 6) for side, p in probs.items()},
        "consensus_quoted_line": anchor_meta.get("anchor_quoted_line"),
        "gap_by_side": gaps,
        "side": best,
        "gap": None if best is None else gaps[best],
        "flag": best is not None and gaps[best] >= TB_THRESHOLD,
        "row_side_is_tb_side": best == call.side,
    }


def _selection_line(market: str, side: str, contract_line: float) -> float:
    # Mirrors v9's ledger convention so settlement grades the same way: away +C / home -C.
    if market == "spread":
        return contract_line if side == "away" else -contract_line
    return contract_line


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _append_champion_rows(
    summary: dict[str, Any],
    *,
    request: PickRequest,
    eligibility: Any,
    decision_time: Any,
    flat_ledger: Any,
    main_ledger: Any,
    market: str,
) -> bool:
    """Flat first (it logs every call), then Main when the call clears the artifact's threshold.

    A duplicate in one tier never blocks the other: a same-day rerun that did not clear a tier leaves
    its row behind, and the other tier must still be written. Main also retires an open Main moneyline
    call that contradicts a new spread call, exactly as the v9 champion path does (spread only).
    Returns whether any new row was written.
    """
    from . import forecast as _forecast

    wrote = False
    if flat_ledger is not None:
        try:
            flat_ledger.append_evaluated(request, eligibility, now=decision_time)
            wrote = True
        except DuplicatePickError as error:
            summary["duplicates"].append(error.pick_id)
    if main_ledger is None:
        return wrote
    if market == "spread":
        _forecast._supersede_incoherent_moneyline_calls(
            (main_ledger,), event_id=str(request.event_id), selection=request.selection, line=request.line
        )
    try:
        main_ledger.append_evaluated(request, eligibility, now=decision_time)
    except DuplicatePickError as error:
        summary["main_duplicates"].append(error.pick_id)
        return wrote
    summary["main_logged"] += 1
    return True


def log_nba_anchor_v10(
    *,
    forecast: dict[str, Any],
    market: str,
    data_root: Any,
    args_date: str,
    config: dict,
    registry: Any,
    bans: Any,
    flat_ledger: Any,
    main_ledger: Any = None,
    serving: bool = False,
    model_version: str = NBA_ANCHOR_V10_VERSION,
    artifact_rel: Path | None = None,
) -> dict[str, Any]:
    """Price every collected game with the anchor scaffold and append one Flat row per game.

    ``serving`` is the champion path (``nba-anchor-v10`` or ``nba-anchor-v12-spread``): the
    production artifact prices, and a call that clears ``main_min_edge`` with a servable anchor also
    goes to Main. Otherwise this is the Flat-only challenger logger behind the champion.

    ``artifact_rel`` names the hash-verified artifact to price with when it is neither the serving
    artifact nor the research ``nba-anchor-v10`` one (the ``nba-anchor-v11-spread`` shadow passes its
    own research artifact); ``None`` keeps the historical default for the given ``serving`` flag.
    """
    from . import forecast as _forecast

    inputs = [entry for entry in forecast.get("anchor_v10_inputs") or [] if entry["market_type"] == market]
    summary: dict[str, Any] = {
        "model_version": model_version,
        "market": market,
        "games": len(inputs),
        "logged": 0,
        "anchor_sources": {},
        "tb_flags": 0,
        "tb_flag_event_ids": [],
        "tb_flags_off_row_side": 0,
        "skip_counts": {},
        "skipped": [],
        "anchor_max_age_minutes": ANCHOR_MAX_AGE.total_seconds() / 60,
        "main": "never (main_min_edge unset; gate G2 not passed)",
    }
    exposure_ledger = flat_ledger if flat_ledger is not None else main_ledger if serving else None
    if exposure_ledger is None:
        return {**summary, "status": "no_flat_ledger"}
    if artifact_rel is not None:
        chosen_artifact = Path(artifact_rel)
    elif serving:
        chosen_artifact = SERVING_ARTIFACTS.get(model_version, SERVING_ARTIFACT)
    else:
        chosen_artifact = ANCHOR_ARTIFACT
    artifact = _load_verified(chosen_artifact)
    if artifact.get("model_version") != model_version:
        raise ValueError(f"{model_version} artifact carries {artifact.get('model_version')!r}")
    params = AnchorParams.from_artifact(artifact)
    if serving:
        summary["main"] = f"net edge >= {params.markets[market].main_min_edge} with a servable anchor"
        summary.update({"main_logged": 0, "duplicates": [], "main_duplicates": [], "evaluated": []})
    artifact_hash = str(artifact["artifact_hash"])
    sigmas = {name: mp.sigma for name, mp in params.markets.items()}

    dates = {args_date}
    for entry in inputs:
        try:
            dates.add(parse_utc(entry["event_start_utc"]).astimezone(EASTERN).date().isoformat())
        except (TypeError, ValueError):
            continue
    consensus, consensus_meta = _consensus_quotes(data_root, dates, sigmas)
    mids, mid_meta = _polymarket_mid_quotes(inputs, sigmas)
    meta = {**consensus_meta, **mid_meta}
    source = FallbackAnchorSource(
        [
            CapturedAnchorSource(consensus, max_age=ANCHOR_MAX_AGE),
            # No age limit here: this is the very quote v9 priced (the slate's own freshness
            # selector chose it); its age is stored on the row.
            CapturedAnchorSource(mids),
        ]
    )
    # Captured AFTER both anchor sets are loaded, so a capture is never judged by a stale clock.
    decision_time = _forecast.utc_now()
    v14_engine_art: dict[str, Any] | None = None
    if model_version == NBA_TOTAL_V14_VERSION:
        uid = (artifact.get("underlying_model") or {}).get(market)
        if uid:
            v14_engine_art = _load_verified(RESEARCH_MODELS_DIR / f"{uid}.json")

    def _skip(event_id: str, reason: str) -> None:
        summary["skip_counts"][reason] = summary["skip_counts"].get(reason, 0) + 1
        summary["skipped"].append({"event_id": event_id, "reason": reason})
        if serving:
            summary["evaluated"].append({"event_id": event_id, "market_type": market, "reason": reason})

    for entry in inputs:
        event_id = entry["event_id"]
        try:
            calls = price_game(
                event_id,
                {market: entry["model_mean"]},
                {market: ContractQuote(line=float(entry["contract_line"]), asks=entry["asks"])},
                source,
                params,
                decision_time=decision_time,
                serving=True,
            )
        except (ArithmeticError, TypeError, ValueError) as error:
            _skip(event_id, f"pricing failed: {str(error)[:160]}")
            continue
        if not calls:
            _skip(event_id, "NO_CALL_NOT_PRICED")
            continue
        call = calls[0]
        if call.anchor_source is None:
            _skip(event_id, REASON_ANCHOR_MISSING)
            continue
        v14_extra: dict[str, Any] = {}
        if model_version == NBA_TOTAL_V14_VERSION and market == "total":
            mp_v14 = params.markets[market]
            t_cfg = artifact["markets"][market]
            logit_w = float(t_cfg.get("logit_weight", 0.20))
            live_drift = float(t_cfg.get("live_override_drift", 0.02))
            fb_drift = float(t_cfg.get("fallback_override_drift", 1e-6))
            c_line = float(entry["contract_line"])
            v14_ctx = entry.get("v14_ctx") or {}
            # True unless the classifier itself scored this game: a structural stand-in is logged as such.
            v14_fallback = True
            p_cls_over = 1.0 - NormalDist().cdf((c_line - float(call.model_mean)) / mp_v14.sigma)
            if (
                v14_engine_art is not None
                and not v14_ctx.get("fallback", True)
                and isinstance(v14_ctx.get("ortho"), dict)
            ):
                try:
                    line_diffs = {
                        "iso90_minus_line": float(v14_ctx["p90"]) - c_line,
                        "iso180_minus_line": float(v14_ctx["p180"]) - c_line,
                        "v10_minus_line": float(v14_ctx["pv10"]) - c_line,
                        "hl_blend_minus_line": float(v14_ctx["hl_blend"]) - c_line,
                        "v91_minus_line": float(v14_ctx["v91"]) - c_line,
                    }
                    p_cls_over = score_v14_cls_over(v14_engine_art, v14_ctx["ortho"], line_diffs)
                    v14_fallback = False
                except (KeyError, TypeError, ValueError):
                    _logger.warning(
                        "nba-total-v14 classifier unscorable for %s; structural stand-in",
                        event_id,
                        exc_info=True,
                    )
            elif entry.get("p_cls_over") is not None and not v14_ctx.get("fallback", True):
                p_cls_over = float(entry["p_cls_over"])
                v14_fallback = False
            pm_drift, pm_meta = compute_pm_drift(
                data_root,
                sorted(dates),
                market_slug=entry.get("market_slug"),
                contract_line=c_line,
                decision_time=decision_time,
            )
            v14_dec = price_v14_total_decision(
                contract_line=c_line,
                anchor_line=float(call.anchor_line or 0.0),
                anchor_source=str(call.anchor_source),
                sigma=mp_v14.sigma,
                logit_weight=logit_w,
                live_override_drift=live_drift,
                fallback_override_drift=fb_drift,
                p_cls_over=p_cls_over,
                pm_drift=pm_drift,
                model_mean=float(call.model_mean),
                open_interpolated=bool(pm_meta.get("open_interpolated")),
            )
            new_side = v14_dec["side"]
            new_prob = v14_dec["probability"]
            new_ask = entry["asks"].get(new_side)
            new_fee = None if new_ask is None else taker_fee_per_contract(new_ask, params.fee_coefficient)
            new_edge = None if (new_ask is None or new_fee is None) else (new_prob - new_ask - new_fee)
            new_main = bool(
                call.anchor_source is not None
                and mp_v14.main_min_edge is not None
                and new_edge is not None
                and new_edge >= mp_v14.main_min_edge
            )
            call = dataclasses.replace(
                call,
                side=new_side,
                probability=new_prob,
                ask=new_ask,
                fee=new_fee,
                edge=new_edge,
                main_eligible=new_main,
            )
            v14_extra = {
                "logit_weight": logit_w,
                "p_cls_over": round(p_cls_over, 6),
                "v14_fallback": v14_fallback,
                "pm_drift": round(pm_drift, 6),
                "pm_drift_triggered": bool(v14_dec["pm_drift_triggered"]),
                "p_over": round(v14_dec["p_over"], 6),
                "pm_drift_quotes": int(pm_meta.get("n_quotes", 0)),
            }
        if call.ask is None:
            _skip(event_id, REASON_NO_ASK)
            continue
        anchor_meta = meta.get((event_id, market, call.anchor_source, call.anchor_observed_at_utc), {})
        mp = params.markets[market]
        tb = _tb_block(entry, call, anchor_meta, mp.sigma)
        # Devigged price of the picked side (operator 2026-11-30): consensus is already devigged, so the
        # logged edge compares it with the devigged Polymarket price, not the raw ask.
        opp_ask = next((a for side, a in entry["asks"].items() if side != call.side), None)
        devig_prob = devig_market_probability(call.ask, opp_ask)
        devig_edge = None if devig_prob is None else round(call.probability - devig_prob, 6)
        age = (decision_time - parse_utc(str(call.anchor_observed_at_utc))).total_seconds()
        components = {
            "model_version": model_version,
            "artifact_hash": artifact_hash,
            "market": market,
            "decision_time_utc": decision_time.isoformat(),
            "anchor_source": call.anchor_source,
            # Unrounded: the ledger replays the probability from these exact values.
            "anchor_mean": float(call.anchor_line or 0.0),
            "anchor_observed_at_utc": call.anchor_observed_at_utc,
            "anchor_age_seconds": round(age, 1),
            **anchor_meta,
            "model_mean": call.model_mean,
            "model_source": entry.get("model_source"),
            "model_artifact_hash": entry.get("model_artifact_hash"),
            "v9_mean": entry.get("v9_mean"),
            "season_type": entry.get("season_type"),
            "lambda": call.lambda_,
            "sigma": call.sigma,
            "blended_mean": round(call.blended_mean, 4),
            "contract_line": call.contract_line,
            "side": call.side,
            "probability": round(call.probability, 6),
            "ask": call.ask,
            "fee": None if call.fee is None else round(call.fee, 6),
            "net_edge": None if call.edge is None else round(call.edge, 6),
            "gross_gap": round(call.probability - call.ask, 6),
            "opp_ask": opp_ask,
            "devig_prob": None if devig_prob is None else round(devig_prob, 6),
            "devig_edge": devig_edge,
            "main_eligible": bool(serving and call.main_eligible),
            "reason_codes": list(call.reason_codes),
            "tb": tb,
            "market_slug": entry.get("market_slug"),
            "quote_observed_at_utc": entry.get("quote_observed_at_utc"),
            **v14_extra,
        }
        snapshot_builder = (
            build_v14_replay_snapshot if model_version == NBA_TOTAL_V14_VERSION else build_replay_snapshot
        )
        try:
            snapshot_json = json.dumps(
                snapshot_builder(
                    components,
                    event_id=event_id,
                    event_start_utc=entry["event_start_utc"],
                    observed_at_utc=decision_time.isoformat(),
                ),
                sort_keys=True,
                allow_nan=False,
            )
        except (TypeError, ValueError) as error:
            _skip(event_id, f"snapshot rejected: {str(error)[:160]}")
            continue
        if not tb["evaluated"]:
            tb_note = "T-B not evaluated (no consensus anchor)"
        else:
            tb_note = (
                f"T-B {'FLAG' if tb['flag'] else 'no flag'} (best gap {_pct(tb['gap'])} on {tb['side']})"
            )
        request = PickRequest(
            event_start_utc=entry["event_start_utc"],
            event_id=event_id,
            league=League.NBA,
            away_team=entry["away_team"],
            home_team=entry["home_team"],
            market_type=MarketType.SPREAD if market == "spread" else MarketType.TOTAL,
            selection=call.side,
            line=_selection_line(market, call.side, float(entry["contract_line"])),
            sportsbook="polymarket_us",
            american_odds=probability_to_american(call.ask),
            model_probability=round(call.probability, 6),
            model_uncertainty=None,
            model_version=model_version,
            rationale=(
                # Settlement's closing-CLV fallback reads market_slug= first, then the first
                # parenthesised token with a dash, so no other dashed token sits in parentheses.
                f"Market-anchored {'v10' if model_version == NBA_ANCHOR_V10_VERSION else model_version} {market}: "
                f"anchor {call.anchor_source} observed "
                f"{call.anchor_observed_at_utc}; model mean {call.model_mean:.1f} from "
                f"{entry.get('model_source')} at weight {call.lambda_:g}"
                + (
                    f", P_clsO {_pct(v14_extra['p_cls_over'])}{' (structural stand-in)' if v14_extra['v14_fallback'] else ''}, "
                    f"PM_drift {v14_extra['pm_drift'] * 100:+.2f}%"
                    if v14_extra
                    else ""
                )
                + f". P({call.side} "
                f"{_selection_line(market, call.side, float(entry['contract_line'])):g}) "
                f"{_pct(call.probability)} vs ask {_pct(call.ask)}, net edge "
                f"{_pct(call.edge)}; {tb_note}. market_slug={entry.get('market_slug')}"
            ),
            risks=(
                "Operator-override champion (v14 total): 20% pure-basketball v14 O/U classifier + 80% "
                "anchor normal fused with pre-tip Polymarket orderbook drift override. Main takes every "
                "call with a servable anchor (no edge floor)."
                if serving and model_version == NBA_TOTAL_V14_VERSION
                else (
                    "Operator-override champion: G1 failed, so the price is the anchor's and the model has "
                    "no weight. Main takes every call with a servable anchor (no edge floor)."
                    if serving
                    else "Flat-only challenger: G1 failed, so the price is the anchor's and the model has no "
                    "weight. Not Main-eligible until forward gate G2."
                )
            ),
            model_origin=ModelOrigin.STATISTICAL_MODEL,
            model_enabled=True,
            observed_at_utc=entry.get("quote_observed_at_utc") or None,
            model_artifact_hash=artifact_hash,
            calibration_method="anchor_normal",
            calibration_version=model_version,
            calibration_artifact_hash=artifact_hash,
            feature_schema_version=model_version,
            code_revision=artifact_hash,
            model_input_snapshot_json=snapshot_json,
            **(entry.get("market_lineage") or {}),
        )
        wrote = True
        try:
            request.validate(now=decision_time)
            away = registry.resolve(request.league, request.away_team, request.event_start_utc)
            home = registry.resolve(request.league, request.home_team, request.event_start_utc)
            with _forecast._LEDGER_LOCK:
                evaluated = evaluate_eligibility(
                    request,
                    registry,
                    bans,
                    exposure_ledger.exposure(
                        request,
                        now=decision_time,
                        canonical_team_ids=(away.canonical_team_id, home.canonical_team_id),
                    ),
                    unit_policy(config),
                    now=decision_time,
                )
                eligibility = _forecast._downgrade_unserved(evaluated)
                if devig_edge is not None:
                    # Stored edge only: units are sized from request.american_odds (the ask), never
                    # from eligibility.edge, so stakes are unchanged. trade_candidate follows it.
                    eligibility = dataclasses.replace(eligibility, edge=devig_edge)
                if serving:
                    wrote = _append_champion_rows(
                        summary,
                        request=request,
                        eligibility=eligibility,
                        decision_time=decision_time,
                        flat_ledger=flat_ledger,
                        # A call the trust gates refused (banned team, stale quote, missing provenance) stays Flat-only.
                        main_ledger=main_ledger if call.main_eligible and evaluated.qualified else None,
                        market=market,
                    )
                else:
                    flat_ledger.append_evaluated(request, eligibility, now=decision_time)
        except DuplicatePickError:
            _skip(event_id, "duplicate")
            continue
        except (EntityResolutionError, ValueError) as error:
            _skip(event_id, f"rejected: {str(error)[:160]}")
            continue
        if wrote:
            summary["logged"] += 1
        if serving:
            summary["evaluated"].append({"event_id": event_id, "market_type": market, "reason": "priced"})
            summary.setdefault("priced", []).append(
                {
                    "event_id": event_id,
                    "event_start_utc": entry["event_start_utc"],
                    "market_type": market,
                    "model_version": model_version,
                    "selection": request.selection,
                    "line": request.line,
                    "executable_ask": call.ask,
                    "model_probability": request.model_probability,
                }
            )
        summary["anchor_sources"][call.anchor_source] = (
            summary["anchor_sources"].get(call.anchor_source, 0) + 1
        )
        if tb["flag"]:
            summary["tb_flags"] += 1
            summary["tb_flag_event_ids"].append(event_id)
            # The row's side is the anchored favourite; T-B may fire on the other side, so grade
            # T-B from the payload, never from the row's selection.
            if tb["side"] != call.side:
                summary["tb_flags_off_row_side"] += 1
    return {**summary, "status": "ok"}


def log_nba_anchor_v10_serving(
    *,
    forecast: dict[str, Any],
    market: str,
    data_root: Any,
    args_date: str,
    config: dict,
    registry: Any,
    bans: Any,
    main_ledger: Any,
    flat_ledger: Any,
) -> dict[str, Any]:
    """Champion path: write the v10 rows and return the slate result the refresh machinery reads.

    Nothing is swallowed here: a failure surfaces to the daily task wrapper, which reports an error
    rather than a normal-looking slate with missing rows.

    ``candidates`` lists every game this run evaluated, including the no-calls, so the refresh never
    reopens an earlier run's row (v9's, on the day of promotion) for a game v10 declined.
    ``priced_contracts`` lists only games that hold a v10 Flat row, which is what ledger coverage
    compares against the ledger.
    """
    summary = log_nba_anchor_v10(
        forecast=forecast,
        market=market,
        data_root=data_root,
        args_date=args_date,
        config=config,
        registry=registry,
        bans=bans,
        flat_ledger=flat_ledger,
        main_ledger=main_ledger,
        serving=True,
        model_version=str(forecast.get("model_version") or NBA_ANCHOR_V10_VERSION),
    )
    no_model = [
        {"event_id": event_id, "reason": "NO_CALL_MODEL_MEAN_MISSING"}
        for event_id in forecast.get("no_model_event_ids") or []
    ]
    candidates = [
        *summary.pop("evaluated", []),
        *({**item, "market_type": market} for item in no_model),
    ]
    priced = summary.pop("priced", [])
    result = {k: v for k, v in forecast.items() if k not in ("anchor_v10_inputs", "no_model_event_ids")}
    result.update(
        {
            "priced_contracts": priced,
            "candidates": candidates,
            "logged": summary.get("logged", 0),
            "logged_event_ids": [item["event_id"] for item in priced],
            "main_logged": summary.get("main_logged", 0),
            "duplicate_pick_ids": summary.pop("duplicates", []),
            "main_duplicate_pick_ids": summary.pop("main_duplicates", []),
            "skipped": [*(forecast.get("unmatched") or []), *summary.get("skipped", []), *no_model],
            "anchor_v10": summary,
        }
    )
    return result
