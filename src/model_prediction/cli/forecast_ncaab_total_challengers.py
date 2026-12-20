"""NCAAB total paper challengers: Flat-only rows beside the champion, one set per routed challenger.

``challengers.NCAAB.total`` in ``config/production.yaml`` routes the models; removing the route turns
this off. ``forecast_ncaab_sport`` calls :func:`run_ncaab_total_challengers_best_effort` after every
champion row is written. Each challenger prices the games on the champion's own ``UpcomingGame``
objects and total lines, with the champion's history, decision time and quotes, and writes under its
own model id. Nothing here changes a champion row, Main, or the champion's result status.

Rules the code below depends on:

- The result must never contain ``"status": "error"`` or ``"failed"``: the daily job scans the whole
  NCAAB result for either word and turns the run red.
- A row is written only where the champion wrote or deliberately declined this run. The daily restore
  treats a slot with any active row as replaced, so a challenger row on a slot the champion merely
  skipped would keep the champion's earlier row from being reopened.
- Every priced game is logged, including ones the champion's divergence gate or same-direction cap
  declined: the comparison is of predictions, not of the champion's selection.
- Probabilities are the model's own; no calibrator.

Heavy imports are inside functions so importing this module cannot slow or break the champion.
"""

from __future__ import annotations

import bisect
import logging
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

_logger = logging.getLogger(__name__)

SPORT = "NCAAB"
MARKET = "total"
RISKS = "Paper challenger, Flat only; accuracy comparison beside the champion; never Main."


def _core_of(model: Any) -> Any:
    """The v7 instance inside a v7, v8 or v9 total model that owns feature extraction."""
    return getattr(model, "_s1_engine", None) or getattr(model, "_core", None) or model


def _extraction_engine() -> Any:
    """A v7 instance used for extraction only: its zero weights never price anything."""
    from ..models.ncaab_total_v7 import NCAABTotalModelV7

    return NCAABTotalModelV7()


def extract_variants(
    engine: Any, history: Sequence[Any], upcoming: Sequence[Any]
) -> dict[bool, dict[str, Any]]:
    """``NCAABTotalModelV7.extract_features`` for both early-prior-anchor settings, solving each day once.

    The loop mirrors that method (parity-tested against it for both settings); the only difference is
    that the vector is built twice from the same solved day state. Keyed by the setting, then event id.
    """
    from ..domain import parse_utc
    from ..features.ncaab_player_availability import ncaab_season_year
    from ..models.ncaab_spread_v8 import _et_day_str
    from ..models.ncaab_total_v7 import SeasonTotalV7State

    out: dict[bool, dict[str, Any]] = {False: {}, True: {}}
    if not upcoming:
        return out
    seen = {g.event_id for g in engine._archive.games}
    by_season: dict[int, list[Any]] = defaultdict(list)
    for game in [*engine._archive.games, *(g for g in history if g.event_id not in seen)]:
        by_season[ncaab_season_year(game.start)].append(game)
    groups: dict[tuple[int, str], list[Any]] = defaultdict(list)
    for game in upcoming:
        start = parse_utc(game.event_start_utc)
        groups[(ncaab_season_year(start), _et_day_str(start))].append(game)

    arenas = engine._feeds.arenas()
    d1: set[str] = set()
    for conference_map in engine._conferences_by_season.values():
        d1.update(conference_map)
    d1.update(engine._get_fallback().team_conferences)
    for season in sorted({s for s, _ in groups}):
        days = sorted(d for s, d in groups if s == season)
        cutoff = max(
            (u for d in days for u in groups[(season, d)]), key=lambda u: parse_utc(u.event_start_utc)
        ).event_start_utc
        engine._feeds.ensure_day_boxes(f"{season - 1}-07-01", days[-1])
        prior_players = engine._feeds.prior_player_season(season - 1)
        fin1, fin2, total_fin = engine._prior_finals_up_to(by_season, season)
        conferences = engine._conferences_by_season.get(season) or engine._get_fallback().team_conferences
        season_games = [
            g
            for g in by_season.get(season, ())
            if _et_day_str(g.start) < days[-1] and g.start < parse_utc(cutoff)
        ]
        state = SeasonTotalV7State(
            season, season_games, d1, engine._feeds, fin1, fin2, total_fin, prior_players, conferences
        )
        for day in days:
            k = bisect.bisect_left(state.days, day)
            state.advance_to(k)
            solved = state.solve_total_day_state(k)
            for game in groups[(season, day)]:
                for flag in (False, True):
                    state.early_prior_anchor = flag  # type: ignore[attr-defined]  # read via getattr
                    pack = state.total_feature_vector(game, day, solved, arenas)
                    if pack is not None:
                        out[flag][str(game.event_id)] = pack
    return out


def _serve_packs(
    core: Any,
    engine: Any,
    packs: dict[str, Any],
    slate_ids: frozenset[str],
    attempted: set[str] | None = None,
) -> None:
    """Replace ``core.extract_features`` (this instance only) with a lookup of the shared packs.

    v9's league tracker also asks for this season's completed games; those are extracted on request
    by the real method, with this core's anchor setting. ``attempted`` remembers ids the extractor
    already tried and did not produce a pack for (non-D1 games), so each tracker's request for the
    previous games does not re-solve the season for the same unpriceable rows again.
    """
    flag = bool(core.early_prior_anchor)
    tried = set() if attempted is None else attempted

    def extract_features(history: Sequence[Any], upcoming: Sequence[Any]) -> dict[str, Any]:
        wanted = [str(u.event_id) for u in upcoming]
        missing = [
            u
            for u in upcoming
            if str(u.event_id) not in packs
            and str(u.event_id) not in slate_ids
            and str(u.event_id) not in tried
        ]
        if missing:
            tried.update(str(u.event_id) for u in missing)
            engine.early_prior_anchor = flag
            packs.update(engine.extract_features(history, missing))
        return {eid: packs[eid] for eid in wanted if eid in packs}

    core.extract_features = extract_features


def ncaab_total_challenger_predictions(
    history: Sequence[Any],
    upcoming: Sequence[Any],
    *,
    feed_donor: Any = None,
    registry: Any = None,
) -> dict[str, dict[str, Any]]:
    """Price ``upcoming`` with every routed challenger. Reads only; nothing is written.

    ``feed_donor`` is the champion spread model: when it is ``ncaab-spread-v8`` its already-loaded box
    feeds and prior-season finals (the same inputs, the same functions) are reused.

    One entry per challenger: ``model``, ``predictions`` (by event id), ``dropped`` (reason counts)
    and ``reason`` (set when the challenger produced nothing).
    """
    from ..config import PROJECT_ROOT
    from ..production_registry import ProductionModelRegistry, _resolve_entrypoint

    registry = registry or ProductionModelRegistry.load(PROJECT_ROOT)
    out: dict[str, dict[str, Any]] = {}
    models: dict[str, Any] = {}
    for entry in registry.challengers_for(SPORT, MARKET):
        out[entry.model_id] = {"model": None, "predictions": {}, "dropped": {}, "reason": None}
        try:
            models[entry.model_id] = _resolve_entrypoint(entry.entry)()
        except Exception as error:
            _logger.warning("NCAAB total challenger %s did not load", entry.model_id, exc_info=True)
            out[entry.model_id]["reason"] = f"load: {type(error).__name__}: {str(error)[:200]}"
    if not models or not upcoming:
        return out

    from ..models.ncaab_spread_v8 import NCAABSpreadModelV8

    engine = _extraction_engine()
    donor_v8 = getattr(feed_donor, "_v8", feed_donor)
    if isinstance(donor_v8, NCAABSpreadModelV8):
        engine._feeds = donor_v8._feeds
        engine._prior_finals_cache = donor_v8._finals_cache
    packs = extract_variants(engine, history, upcoming)
    slate_ids = frozenset(str(u.event_id) for u in upcoming)
    attempted_by_flag: dict[bool, set[str]] = {False: set(), True: set()}

    for model_id, model in models.items():
        result = out[model_id]
        dropped: Counter[str] = Counter()
        try:
            if model_id == "ncaab-total-v6":
                for prediction in model.predict_totals(history, upcoming):
                    if prediction.model_version == model_id:
                        result["predictions"][str(prediction.event_id)] = prediction
                    else:
                        dropped["other_model_version"] += 1
                result["model"] = model
                result["dropped"] = dict(dropped)
                continue
            core = _core_of(model)
            core._feeds = engine._feeds
            flag = bool(core.early_prior_anchor)
            variant = packs[flag]
            _serve_packs(core, engine, variant, slate_ids, attempted_by_flag[flag])
            priced = [u for u in upcoming if str(u.event_id) in variant]
            if len(priced) < len(upcoming):
                dropped["no_v7_features"] = len(upcoming) - len(priced)
            for prediction in model.predict_totals(history, priced):
                # The models fall back to v6 silently; a v6 number must never carry a challenger's name.
                if prediction.model_version != model_id:
                    dropped["other_model_version"] += 1
                    continue
                result["predictions"][str(prediction.event_id)] = prediction
            result["model"] = model
        except Exception as error:
            _logger.warning("NCAAB total challenger %s did not price", model_id, exc_info=True)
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
    """``(request, eligibility)`` for one game, side and price chosen as the champion chooses them."""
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
        if s.get("selection") in {"over", "under"}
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

    best = max(sides, key=lambda s: prediction.probabilities[s["selection"]] - price(s))
    selection = best["selection"]
    quote = matched(best)
    has_quote = quote is not None
    ask = float(quote["executable_ask"]) if quote is not None else float(best["price_probability"])
    indicative = best.get("price_probability")
    probability = float(prediction.probabilities[selection])
    edge = probability - ask
    line = best.get("line") if best.get("line") is not None else market_def.get("line")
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
            "market_type": MARKET,
            "model_version": model.version,
            "event_id": identity,
            "event_start_utc": start,
            "home_team": home,
            "away_team": away,
            "feature_basis": {
                **(prediction.feature_basis or {}),
                "raw_model_total": prediction.inference_inputs["raw_model_mean"],
                "expected_total": prediction.inference_inputs["mean"],
                "model_probability_raw": round(probability, 6),
                "history_games": history_games,
                "history_scores_sha256": history_digest,
                "history_cutoff_date": args_date,
                "champion_decline_reason": decision["decline_reason"],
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
    rationale = f"Paper challenger. {prediction.rationale}"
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
        market_type=MarketType(MARKET),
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


def log_ncaab_total_challengers(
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
    """Append one Flat row per game per routed challenger, under that challenger's own id.

    ``decisions`` is the champion pass's own list; only its totals are used. Re-running is idempotent
    the same way the champion's rows are: the daily job supersedes open rows first, and a row that is
    still open hits the ledger's duplicate key (which includes the model id).
    """
    from ..config import PROJECT_ROOT
    from ..ledger import DuplicatePickError, defer_sqlite_xlsx_exports
    from ..production_registry import ProductionModelRegistry

    started = time.monotonic()
    if flat_ledger is None:
        return {"status": "no_flat_ledger"}
    registry = registry or ProductionModelRegistry.load(PROJECT_ROOT)
    if not registry.challengers_for(SPORT, MARKET):
        return {"status": "no_challengers_routed"}
    # The champion neither wrote nor declined a slot whose Flat append raised, so leave it alone.
    unwritten = {str(e.get("event_id")) for e in champion_errors if e.get("ledger") == "flat_logged"}
    slots = [d for d in decisions if d["kind"] == MARKET and str(d["identity"]) not in unwritten]
    if not slots:
        return {"status": "no_champion_totals"}
    wanted = {str(d["game_key"]) for d in slots}
    games = [u for u in upcoming if str(u.event_id) in wanted]
    priced = ncaab_total_challenger_predictions(history, games, feed_donor=feed_donor, registry=registry)
    priced_seconds = time.monotonic() - started

    summaries: dict[str, Any] = {}
    with defer_sqlite_xlsx_exports():
        for model_id, result in priced.items():
            counts: Counter[str] = Counter(result["dropped"])
            summary: dict[str, Any] = {"games": len(slots), "logged": 0}
            summaries[model_id] = summary
            if result["reason"]:
                summary["reason"] = result["reason"]
                continue
            for decision in slots:
                prediction = result["predictions"].get(str(decision["game_key"]))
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
                        counts["no_priced_cover_side"] += 1
                        continue
                    flat_ledger.append_evaluated(*built, now=observed)
                    summary["logged"] += 1
                except DuplicatePickError:
                    counts["duplicate"] += 1
                except Exception:
                    _logger.warning(
                        "NCAAB total challenger %s row for %s not written",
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


def run_ncaab_total_challengers_best_effort(**kwargs: Any) -> dict[str, Any]:
    """:func:`log_ncaab_total_challengers` that never raises into the champion's pass."""
    try:
        return log_ncaab_total_challengers(**kwargs)
    except Exception as error:
        _logger.warning("NCAAB total challenger logging did not run", exc_info=True)
        # Not "error": see the module docstring.
        return {"status": "unavailable", "reason": f"{type(error).__name__}: {str(error)[:200]}"}


__all__ = [
    "extract_variants",
    "log_ncaab_total_challengers",
    "ncaab_total_challenger_predictions",
    "run_ncaab_total_challengers_best_effort",
]
