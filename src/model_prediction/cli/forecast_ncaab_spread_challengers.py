"""NCAAB spread/moneyline paper challengers: Flat-only rows beside the champion, one set per routed challenger.

``challengers.NCAAB.spread`` in ``config/production.yaml`` routes the models; removing the route turns
this off. ``forecast_ncaab_sport`` calls :func:`run_ncaab_spread_challengers_best_effort` after every
champion row is written. Each challenger prices the games on the champion's own ``UpcomingGame``
objects and spread lines, with the champion's history, decision time and quotes, and writes both
``moneyline`` and ``spread`` predictions under its own model id. Nothing here changes a champion row,
Main, or the champion's result status.

Rules the code below depends on (matching ``forecast_ncaab_total_challengers``):

- The result must never contain ``"status": "error"`` or ``"failed"``: the daily job scans the whole
  NCAAB result for either word and turns the run red.
- A row is written only where the champion wrote or deliberately declined this run.
- Every priced game is logged, including ones the champion's divergence gate declined.
- Probabilities are the model's own; no calibrator.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

_logger = logging.getLogger(__name__)

SPORT = "NCAAB"
MARKET = "spread"
HANDLED_MARKETS = frozenset({"moneyline", "spread"})
RISKS = "Paper challenger, Flat only; accuracy comparison beside the champion; never Main."


def ncaab_spread_challenger_predictions(
    history: Sequence[Any],
    upcoming: Sequence[Any],
    *,
    feed_donor: Any = None,
    registry: Any = None,
) -> dict[str, dict[str, Any]]:
    """Price ``upcoming`` with every routed spread challenger. Reads only; nothing is written."""
    from ..config import PROJECT_ROOT
    from ..models.ncaab_spread_v8 import NCAABSpreadModelV8
    from ..production_registry import ProductionModelRegistry, _resolve_entrypoint

    registry = registry or ProductionModelRegistry.load(PROJECT_ROOT)
    out: dict[str, dict[str, Any]] = {}
    models: dict[str, Any] = {}
    allowed_markets: dict[str, set[str]] = {}
    for route_market in ("spread", "moneyline"):
        for entry in registry.challengers_for(SPORT, route_market):
            if entry.model_id not in out:
                out[entry.model_id] = {"model": None, "predictions": {}, "dropped": {}, "reason": None}
                allowed_markets[entry.model_id] = set()
                try:
                    models[entry.model_id] = _resolve_entrypoint(entry.entry)()
                except Exception as error:
                    _logger.warning(
                        "NCAAB %s challenger %s did not load", route_market, entry.model_id, exc_info=True
                    )
                    out[entry.model_id]["reason"] = f"load: {type(error).__name__}: {str(error)[:200]}"
            allowed_markets[entry.model_id].update(
                HANDLED_MARKETS if route_market == "spread" else {"moneyline"}
            )
    if not models or not upcoming:
        return out

    # The champion may itself be a wrapper over the shared v8 extractor (v11, v13); its inner v8 owns the
    # warm box/player feeds, finals cache and v7 serving that every challenger reads identically.
    donor_v8 = getattr(feed_donor, "_v8", feed_donor)
    # One extraction per feature variant per call: all base-v8 models read the same features, and both
    # v13-family models read the same v8+v13 add-on features. Kept local to this call, never process-wide.
    extractions: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, float]]] = {}

    for model_id, model in models.items():
        result = out[model_id]
        dropped: Counter[str] = Counter()
        mkts = allowed_markets.get(model_id, set(HANDLED_MARKETS))
        try:
            v8 = getattr(model, "_v8", model)
            shares_donor = isinstance(donor_v8, NCAABSpreadModelV8) and isinstance(v8, NCAABSpreadModelV8)
            if shares_donor:
                v8._feeds = donor_v8._feeds
                v8._finals_cache = donor_v8._finals_cache
                v8._v7_serving = donor_v8._v7_serving
            variant = getattr(model, "FEATURE_VARIANT", None)
            cache_key = str(variant) if shares_donor and variant else None
            if cache_key is not None and cache_key in extractions:
                feats, v7_by_id, n_min_by_id = extractions[cache_key]
                if isinstance(v8, NCAABSpreadModelV8):
                    v8._last_n_min_by_id.update(n_min_by_id)
            else:
                feats, v7_by_id = model.extract_features(history, upcoming)
                if cache_key is not None and isinstance(v8, NCAABSpreadModelV8):
                    extractions[cache_key] = (feats, v7_by_id, dict(v8._last_n_min_by_id))
            priced = [u for u in upcoming if str(u.event_id) in feats and str(u.event_id) in v7_by_id]
            if len(priced) < len(upcoming):
                dropped["no_v8_features"] = len(upcoming) - len(priced)
            predictions = (
                model.predict_spreads(history, priced, precomputed=(feats, v7_by_id))
                if cache_key is not None
                else model.predict_spreads(history, priced)
            )
            for prediction in predictions:
                basis = getattr(prediction, "feature_basis", None) or {}
                if prediction.model_version != model_id or basis.get("margin_engine") == "v6":
                    dropped["other_model_version"] += 1
                    continue
                if str(prediction.market_type) not in mkts:
                    continue
                result["predictions"][(str(prediction.event_id), str(prediction.market_type))] = prediction
            result["model"] = model
        except Exception as error:
            _logger.warning("NCAAB spread challenger %s did not price", model_id, exc_info=True)
            result["reason"] = f"price: {type(error).__name__}: {str(error)[:200]}"
            result["predictions"] = {}
        result["dropped"] = dict(dropped)
    return out


def _row(
    decision: dict[str, Any],
    prediction: Any,
    model: Any,
    *,
    args_date: str,
    observed: datetime,
    history_games: int,
    history_digest: str,
    min_edge: float,
    max_quote_age_seconds: float,
) -> tuple[Any, Any] | None:
    """``(request, eligibility)`` for one moneyline or spread slot chosen by champion rules."""
    from ..college_basketball_forward import (
        HIGH_PROBABILITY_STAKE_FLOOR,
        HIGH_PROBABILITY_UNIT_CAP,
        PLACEHOLDER_INDICATIVE_PRICE,
    )
    from ..data_sources.polymarket_us import probability_to_american
    from ..domain import League, MarketType, ModelOrigin, PickRequest, parse_utc
    from ..eligibility import EligibilityResult
    from ..entities import CanonicalTeam
    from ..feature_capture import contract_snapshot_json

    kind = str(decision["kind"])
    market_def = decision["market_def"]
    candidate = decision["candidate_row"]
    quoted = (
        bool(candidate)
        and candidate.get("quote_reason") == "matched"
        and max_quote_age_seconds > 0
        and observed - parse_utc(str(candidate["quote_observed_at_utc"]))
        <= timedelta(seconds=max_quote_age_seconds)
    )
    quoted_sides = {side["selection"]: side for side in candidate["sides"]} if quoted else {}

    def matched(side: dict[str, Any]) -> dict[str, Any] | None:
        quote = quoted_sides.get(side["selection"])
        if (
            quote is not None
            and quote.get("is_long") == side["is_long"]
            and quote.get("line") == side.get("line")
            and quote.get("executable_ask") is not None
            and 0 < float(quote["executable_ask"]) < 1
        ):
            return quote
        return None

    sides = [
        s
        for s in market_def.get("sides", [])
        if s.get("selection") in {"home", "away"}
        and isinstance(s.get("is_long"), bool)
        and (
            matched(s) is not None
            or (s.get("price_probability") is not None and 0 < float(s["price_probability"]) < 1)
        )
        and prediction.probabilities.get(s["selection"], 0.0) >= 0.50
    ]
    if not sides:
        return None

    def price(side: dict[str, Any]) -> float:
        quote = quoted_sides.get(side["selection"], {})
        return float(quote.get("executable_ask") or side["price_probability"])

    if kind == "moneyline":
        best = max(sides, key=lambda s: prediction.probabilities.get(s["selection"], 0.0))
    else:
        best = max(sides, key=lambda s: prediction.probabilities[s["selection"]] - price(s))

    selection = best["selection"]
    quote = matched(best)
    has_quote = quote is not None
    ask = float(quote["executable_ask"]) if quote is not None else float(best["price_probability"])
    indicative = best.get("price_probability")
    probability = float(prediction.probabilities[selection])
    edge = probability - ask
    line = (
        (best.get("line") if best.get("line") is not None else market_def.get("line"))
        if kind != "moneyline"
        else None
    )
    placeholder = (
        not has_quote
        and indicative is not None
        and abs(float(indicative) - PLACEHOLDER_INDICATIVE_PRICE) < 1e-9
    )
    caps = [HIGH_PROBABILITY_UNIT_CAP] if probability >= HIGH_PROBABILITY_STAKE_FLOOR else []
    if placeholder:
        caps.append(0.0)
    units_cap = min(caps) if caps else None

    identity = str(decision["identity"])
    away, home, start = decision["away"], decision["home"], str(decision["start"])
    slug = str(market_def.get("market_slug") or "")
    artifact_digest = str(model.model_artifact_hash or "")
    snapshot = contract_snapshot_json(
        {
            "market_type": kind,
            "model_version": model.version,
            "event_id": identity,
            "event_start_utc": start,
            "home_team": home,
            "away_team": away,
            "feature_basis": {
                **(prediction.feature_basis or {}),
                # v8 is line-free and reports only ``mean``; later models blend the line into it.
                "raw_model_margin": prediction.inference_inputs.get(
                    "raw_model_mean", prediction.inference_inputs["mean"]
                ),
                "expected_margin": prediction.inference_inputs["mean"],
                "model_probability_raw": round(probability, 6),
                "history_games": history_games,
                "history_scores_sha256": history_digest,
                "history_cutoff_date": args_date,
                "research_quote_join": {
                    "status": "matched" if has_quote else "indicative_only",
                    "market_slug": slug or None,
                    "quote_hash": candidate.get("quote_hash") if has_quote else None,
                    "quote_archive_path": candidate.get("quote_archive_path") if has_quote else None,
                    "quote_observed_at_utc": candidate.get("quote_observed_at_utc") if has_quote else None,
                    "executable_ask": ask if has_quote else None,
                    "indicative_ask": indicative,
                },
            },
        },
        sport=SPORT,
        selection=selection,
        line=line,
        probability=probability,
        observed_at_utc=observed.isoformat(),
        artifact_hash=artifact_digest,
    )
    rationale = prediction.rationale
    if placeholder:
        rationale += (
            " [UNQUOTED_SHADOW: no executable quote and the indicative price is the 50% placeholder; "
            "zero stake]"
        )
    if slug:
        rationale += f" market_slug={slug} token_side={'long' if best['is_long'] else 'short'}"
    request = PickRequest(
        event_start_utc=start,
        event_id=identity,
        league=League.NCAAB,
        away_team=away,
        home_team=home,
        market_type=MarketType(kind),
        selection=selection,
        line=line,
        sportsbook="polymarket_us_executable_ask" if has_quote else "polymarket_us_indicative",
        american_odds=probability_to_american(ask),
        model_probability=probability,
        model_uncertainty=prediction.uncertainty,
        model_version=model.version,
        model_artifact_hash=artifact_digest,
        rationale=rationale,
        risks=RISKS,
        model_origin=ModelOrigin.STATISTICAL_MODEL,
        model_enabled=True,
        calibration_method="identity",
        calibration_version="identity-v1",
        calibration_artifact_hash="",
        observed_at_utc=observed.isoformat(),
        market_quote_observed_at_utc=candidate.get("quote_observed_at_utc") if has_quote else None,
        market_quote_timestamp_valid=has_quote,
        market_quote_source="polymarket_us",
        market_quote_provenance="archived_two_sided_bbo" if has_quote else "indicative_slate",
        market_quote_reconstructed=False,
        market_snapshot_hash=candidate.get("quote_hash") if has_quote else None,
        market_snapshot_archive_path=candidate.get("quote_archive_path") if has_quote else None,
        model_probability_raw=probability,
        market_probability_at_decision=ask,
        serving_probability=probability,
        model_input_snapshot_json=snapshot,
    )
    sizer = getattr(model, "compute_dynamic_units", None)
    units = (sizer(edge, min_edge=min_edge) if sizer else None) or 1.00
    if units_cap is not None:
        units = min(units, units_cap)
    away_team, home_team = (
        CanonicalTeam(name, League.NCAAB, name, name[:3], True, None, None, ()) for name in (away, home)
    )
    eligibility = EligibilityResult(
        False,
        "CALL",
        "PAPER_CALL_MODEL_UNVALIDATED",
        units,
        round(probability * 100),
        edge,
        edge,
        away_team,
        home_team,
        units_cap=units_cap,
    )
    return request, eligibility


def log_ncaab_spread_challengers(
    *,
    decisions: Sequence[dict[str, Any]],
    upcoming: Sequence[Any],
    history: Sequence[Any],
    history_digest: str,
    args_date: str,
    observed: datetime,
    flat_ledger: Any,
    champion_errors: Sequence[dict[str, Any]],
    min_edge: float,
    max_quote_age_seconds: float,
    feed_donor: Any = None,
    registry: Any = None,
) -> dict[str, Any]:
    """Append one Flat row per moneyline/spread decision slot per routed challenger."""
    from ..config import PROJECT_ROOT
    from ..ledger import DuplicatePickError, defer_sqlite_xlsx_exports
    from ..production_registry import ProductionModelRegistry

    started = time.monotonic()
    if flat_ledger is None:
        return {"status": "no_flat_ledger"}
    registry = registry or ProductionModelRegistry.load(PROJECT_ROOT)
    if not registry.challengers_for(SPORT, MARKET) and not registry.challengers_for(SPORT, "moneyline"):
        return {"status": "no_challengers_routed"}
    unwritten = {str(e.get("event_id")) for e in champion_errors if e.get("ledger") == "flat_logged"}
    slots = [d for d in decisions if d["kind"] in HANDLED_MARKETS and str(d["identity"]) not in unwritten]
    if not slots:
        return {"status": "no_champion_spreads"}
    wanted = {str(d["game_key"]) for d in slots}
    games = [u for u in upcoming if str(u.event_id) in wanted]
    priced = ncaab_spread_challenger_predictions(history, games, feed_donor=feed_donor, registry=registry)
    priced_seconds = time.monotonic() - started

    summaries: dict[str, Any] = {}
    with defer_sqlite_xlsx_exports():
        for model_id, result in priced.items():
            counts: Counter[str] = Counter(result["dropped"])
            summary: dict[str, Any] = {"slots": len(slots), "logged": 0}
            summaries[model_id] = summary
            if result["reason"]:
                summary["reason"] = result["reason"]
                continue
            for decision in slots:
                prediction = result["predictions"].get((str(decision["game_key"]), str(decision["kind"])))
                if prediction is None:
                    continue
                try:
                    built = _row(
                        decision,
                        prediction,
                        result["model"],
                        args_date=args_date,
                        observed=observed,
                        history_games=len(history),
                        history_digest=history_digest,
                        min_edge=min_edge,
                        max_quote_age_seconds=max_quote_age_seconds,
                    )
                    if built is None:
                        counts["no_priced_side"] += 1
                        continue
                    flat_ledger.append_evaluated(*built, now=observed)
                    summary["logged"] += 1
                except DuplicatePickError:
                    counts["duplicate"] += 1
                except Exception:
                    _logger.warning(
                        "NCAAB spread challenger %s row for %s not written",
                        model_id,
                        decision["identity"],
                        exc_info=True,
                    )
                    counts["not_written"] += 1
            if counts:
                summary["skipped"] = dict(counts)
    return {
        "status": "ok",
        "challengers": summaries,
        "predict_seconds": round(priced_seconds, 1),
        "seconds": round(time.monotonic() - started, 1),
    }


def run_ncaab_spread_challengers_best_effort(**kwargs: Any) -> dict[str, Any]:
    """:func:`log_ncaab_spread_challengers` that never raises into the champion's pass."""
    try:
        return log_ncaab_spread_challengers(**kwargs)
    except Exception as error:
        _logger.warning("NCAAB spread challenger logging did not run", exc_info=True)
        return {"status": "unavailable", "reason": f"{type(error).__name__}: {str(error)[:200]}"}


__all__ = [
    "log_ncaab_spread_challengers",
    "ncaab_spread_challenger_predictions",
    "run_ncaab_spread_challengers_best_effort",
]
