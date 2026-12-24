"""Isolated NBA moneyline v6 paper trial; never routes to live execution.

"v6" is the display name of the ``nba-moneyline-v9`` engine (``display_names.NBA_DISPLAY_VERSIONS``).
That engine has not served since 2026-11-10 and the forecast writes no ledger rows for it, so this
trial prices the games itself: it takes the NBA moneyline games the forecast already has open
(one template row per game, any serving model), prices both sides with the v9 engine from
point-in-time history, and hands the rows to the normal buyer in PAPER mode. The buyer's own gates
decide what is bought (edge band, ask ceiling, win-probability floor, caps, dedup, quote freshness).
Fills go to the shared paper ledger, so they show on the Auto-Buyer Paper Ledger. The trial keeps its
own book inside it (``PAPER_ORDER_PREFIX``): its spend, loss stop and bought-index read only its rows,
and no other paper pass counts them, so what it measures does not depend on which buyer ran first.

The ledger rows carry model id ``nba-moneyline-v9`` on purpose (it is the id the display layer names
v6). That id also belongs to an unfitted placeholder artifact (``config/models/nba-moneyline-v9.json``)
that served 2026-11-08..10 and was rolled back; analytics keyed on the id pool those rows with this
trial's. This trial prices with the engine in ``nba-spread-margin-v9.json`` and applies no calibration.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from model_prediction.dashboard.picks import read_flat_picks, read_picks
from model_prediction.domain import iso_utc, parse_utc, utc_now
from model_prediction.runtime_paths import RuntimePaths

from ..auto_buyer_chores import settle_paper_if_due
from .auto_buyer_ledger import read_auto_buyer_ledger, record_auto_buy_execution, settle_auto_buyer_ledger
from .auto_executor import (
    NBA_ML_V6_PAPER_ORDER_PREFIX,
    PAPER_AUTO_BUYER_DATA_ROOT,
    AutoExecutionConfig,
    AutoPolymarketBuyer,
    LedgerScope,
    _base_auto_execution_kwargs_from_state,
    load_auto_buyer_state,
    parse_state_switch,
    read_open_trial_picks,
    write_versioned_state_file,
)
from .ncaab_paper_trial import _paper_position_keys

_logger = logging.getLogger(__name__)

TRIAL_MODEL_ID = "nba-moneyline-v9"
SETTINGS_FILE_NAME = "auto_buyer_nba_ml_v6_paper_trial.json"
PAPER_ORDER_PREFIX = NBA_ML_V6_PAPER_ORDER_PREFIX
# Longer than any in-season break (the All-Star pause is about a week): older history is a stalled
# ingest, and ratings and rest days built from it would be stale.
MAX_HISTORY_AGE_DAYS = 10
ENGINE_ARTIFACT = Path("config") / "models" / "nba-spread-margin-v9.json"

# The buyer's published rules (operator directive 2026-11-24): edge 3.5-12% over the ask, ask at or
# below 65 cents, model win probability at least 50%. Fixed here, not read from the live state, so
# the trial cohort cannot drift when someone retunes the main buyer.
TRIAL_MIN_EDGE = 0.035
TRIAL_MAX_EDGE = 0.12
TRIAL_MIN_MODEL_PROBABILITY = 0.50
TRIAL_MAX_PRICE = 0.65

# Fields of a template row that describe the template model's own price or quote. Copying them onto
# a v6 row would put another model's probability, odds and quote time on it.
_TEMPLATE_FIELDS_NOT_COPIED = frozenset(
    {
        "edge",
        "confidence",
        "confidence_score",
        "market_probability",
        "market_implied_probability",
        "market_probability_at_decision",
        "market_quote_observed_at_utc",
        "american_odds",
        "decimal_odds",
        "decision_american_odds",
        "decision_decimal_odds",
        "decision_raw_implied_probability",
        "decision_no_vig_probability",
        "elo_probability",
        "calibration_method",
        "calibration_version",
        "calibration_artifact_hash",
        "model_artifact_hash",
        "model_artifact_path",
        "model_artifact_byte_sha256",
        "model_probability",
        "model_probability_raw",
        "rationale",
    }
)

_EASTERN = ZoneInfo("America/New_York")

# Ledger rows carry Polymarket's team names; the engine looks teams up by ESPN's game-history names.
# ESPN's NBA displayName is "LA Clippers" (see cli/forecast.py); without this every Clippers game would
# fail the known-team check below and silently never be priced.
_ENGINE_TEAM_NAMES = {"Los Angeles Clippers": "LA Clippers"}


class _TrialBuyer(AutoPolymarketBuyer):
    """The normal paper buyer with one override: the edge floor is the trial's own ``min_edge``.

    ``AutoPolymarketBuyer._effective_min_edge`` hard-codes 7.5% for any NBA moneyline before it ever
    reads ``config.min_edge``, so the published 3.5-12% band would silently become 7.5-12%. The
    probability floor, price ceiling, max edge, sizing, caps and dedup are the buyer's unchanged.
    """

    def _effective_min_edge(self, sport: str, market_type: str, line: Any = None) -> float:
        return float(self.config.min_edge)


def _trial_config(state: dict[str, Any]) -> AutoExecutionConfig:
    return AutoExecutionConfig(
        **{
            **_base_auto_execution_kwargs_from_state(state),
            "whitelisted_models": (TRIAL_MODEL_ID,),
            "blacklisted_models": (),
            "disabled_sport_markets": (),
            "ncaab_spread_v6_live_bucket": None,
            "min_edge": TRIAL_MIN_EDGE,
            "max_edge": TRIAL_MAX_EDGE,
        },
        mode="paper",
        execute_live=False,
        min_model_probability=TRIAL_MIN_MODEL_PROBABILITY,
        max_moneyline_price=TRIAL_MAX_PRICE,
        require_model_timestamp=True,
        capture_missing_slates=False,
        refresh_stale_quotes=True,
        # A trial exists to measure the model; the rolling-ROI breaker would switch it off after the
        # first losing stretch and leave nothing to judge.
        auto_quarantine_underperforming=False,
        # Its own book: other bets on the same game and side must not decide what the trial may buy.
        dedup_own_ledger_only=True,
        ledger_scope=LedgerScope(
            labels=frozenset(), model_markets=frozenset(), order_prefix=PAPER_ORDER_PREFIX
        ),
    )


def _bought_keys(paper_root: Path) -> set[tuple[str, ...]]:
    """Game-market identity of the trial's own recorded fills. A ledger that cannot be read raises:
    an empty index would make every recorded game look unbought."""
    path = paper_root / "auto_buyer_ledger.jsonl"
    if not path.exists():
        return set()
    keys: set[tuple[str, ...]] = set()
    for row in read_auto_buyer_ledger(path):
        if isinstance(row, dict) and str(row.get("order_id") or "").startswith(PAPER_ORDER_PREFIX):
            keys |= _paper_position_keys(row)
    return keys


def _settings_path() -> Path:
    return RuntimePaths.resolve().runtime_root / SETTINGS_FILE_NAME


def paper_trial_status() -> dict[str, Any]:
    path = _settings_path()
    if not path.is_file():
        return {"enabled": False, "model_id": TRIAL_MODEL_ID, "market_type": "moneyline"}
    settings = json.loads(path.read_text(encoding="utf-8"))
    if settings.get("model_id") != TRIAL_MODEL_ID or settings.get("market_type") != "moneyline":
        raise ValueError("NBA moneyline v6 paper trial config must name nba-moneyline-v9, moneyline")
    return settings


def set_paper_trial_enabled(enabled: bool) -> dict[str, Any]:
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be a boolean")
    path = _settings_path()
    settings = paper_trial_status()
    settings["enabled"] = enabled
    write_versioned_state_file(path, settings, temp_path=Path(str(path) + f".{os.getpid()}.tmp"))
    return settings


def _load_engine(repo_root: Path) -> Any:
    from model_prediction.models.nba_v9 import NBAStructuralV9Engine

    artifact = json.loads((repo_root / ENGINE_ARTIFACT).read_text(encoding="utf-8"))
    return NBAStructuralV9Engine.from_artifact(artifact)


def home_win_probabilities(
    games: Sequence[dict[str, Any]],
    *,
    engine: Any,
    store: Any,
) -> dict[str, float]:
    """event_id -> P(home wins) from the v9 engine, one ET date at a time.

    Point-in-time: history is every completed game that started before the game's ET date
    (``FeatureStore.games_before``), exactly as the research replay scored it. A game is skipped,
    never guessed, when either team is unknown to that history (a team-name mismatch would
    otherwise price a default-rated team), when the newest completed game is more than
    ``MAX_HISTORY_AGE_DAYS`` before it, or when the engine returns no moneyline for it.
    """
    from model_prediction.models.basketball import UpcomingGame

    by_date: dict[str, list[dict[str, Any]]] = {}
    for row in games:
        try:
            day = parse_utc(str(row.get("event_start_utc") or "")).astimezone(_EASTERN).date().isoformat()
        except (TypeError, ValueError):
            continue
        by_date.setdefault(day, []).append(row)

    out: dict[str, float] = {}
    for day, rows in sorted(by_date.items()):
        history = store.games_before("nba", day)
        newest = max((g.start for g in history), default=None)
        if newest is None or (date.fromisoformat(day) - newest.astimezone(_EASTERN).date()).days > (
            MAX_HISTORY_AGE_DAYS
        ):
            _logger.warning("NBA ML v6 trial: history for %s ends %s; games skipped", day, newest)
            continue
        known = {g.home_team for g in history} | {g.away_team for g in history}
        upcoming = []
        for row in rows:
            home = _ENGINE_TEAM_NAMES.get(str(row.get("home_team") or ""), str(row.get("home_team") or ""))
            away = _ENGINE_TEAM_NAMES.get(str(row.get("away_team") or ""), str(row.get("away_team") or ""))
            if home not in known or away not in known:
                _logger.warning("NBA ML v6 trial: unknown team in %s @ %s; game skipped", away, home)
                continue
            upcoming.append(
                UpcomingGame(
                    event_id=str(row["event_id"]),
                    event_start_utc=iso_utc(parse_utc(str(row["event_start_utc"]))),
                    away_team=away,
                    home_team=home,
                    spread_away_line=None,
                    total_line=None,
                )
            )
        if not upcoming:
            continue
        for prediction in engine.predict_games(history, upcoming):
            if prediction.market_type == "moneyline":
                out[str(prediction.event_id)] = float(prediction.probabilities["home"])
    return out


def build_pick_rows(template: dict[str, Any], p_home: float, *, now: datetime) -> list[dict[str, Any]]:
    """Both sides of one game as buyer-ready pick rows priced by the v6 engine."""
    event_id = str(template["event_id"])
    rows = []
    for side, probability in (("home", p_home), ("away", 1.0 - p_home)):
        row = {k: v for k, v in template.items() if k not in _TEMPLATE_FIELDS_NOT_COPIED}
        row.update(
            {
                # Stable across re-runs, so a re-priced game never mints a second identity.
                "pick_id": f"nba-ml-v6-{event_id}-{side}",
                "model_id": TRIAL_MODEL_ID,
                "model_version": TRIAL_MODEL_ID,
                "market_type": "moneyline",
                "selection": side,
                "model_probability": round(probability, 6),
                "status": "open",
                "decision": "CALL",
                "reason_code": "NBA_ML_V6_TRIAL",
                # The probability does not depend on any quote, so it is stamped now and carries no
                # source-quote time for the buyer's quote-age gate to judge.
                "created_at_utc": iso_utc(now),
                "units": 1.0,
                "rationale": f"NBA moneyline v6 paper trial: v9 engine {probability * 100:.1f}% on {side}.",
            }
        )
        rows.append(row)
    return rows


def _template_games(
    rows: Sequence[dict[str, Any]], *, now: datetime, lookahead_hours: float
) -> list[dict[str, Any]]:
    """One open NBA moneyline row per upcoming game inside the buyer's lookahead window."""
    seen: set[str] = set()
    games = []
    for row in rows:
        if str(row.get("sport") or row.get("league") or "").lower() != "nba":
            continue
        if str(row.get("market_type") or "").lower() != "moneyline" or row.get("status") != "open":
            continue
        event_id = str(row.get("event_id") or "").strip()
        if not event_id or event_id in seen:
            continue
        try:
            start = parse_utc(str(row.get("event_start_utc") or ""))
        except (TypeError, ValueError):
            continue
        if not 0 < (start - now).total_seconds() <= lookahead_hours * 3600:
            continue
        seen.add(event_id)
        games.append(row)
    return games


def run_nba_ml_v6_paper_trial(
    *,
    engine: Any | None = None,
    store: Any | None = None,
    pick_source: Callable[[], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Price today's NBA moneyline games with v6 and let the paper buyer apply its rules."""
    runtime = RuntimePaths.resolve().runtime_root
    settings_file = runtime / SETTINGS_FILE_NAME
    if not settings_file.is_file():
        return {"status": "disabled", "reason": "config_missing"}
    settings = json.loads(settings_file.read_text(encoding="utf-8"))
    # Not truthiness: the string "false" in a hand-edited file must not start paper buying.
    if not parse_state_switch(settings.get("enabled"), name=f"{SETTINGS_FILE_NAME} enabled"):
        return {"status": "disabled"}
    if settings.get("model_id") != TRIAL_MODEL_ID or settings.get("market_type") != "moneyline":
        raise ValueError("NBA moneyline v6 paper trial config must name nba-moneyline-v9, moneyline")

    paper_root = PAPER_AUTO_BUYER_DATA_ROOT
    paper_root.mkdir(parents=True, exist_ok=True)
    # Shared with the buyer's own paper settle, so the book settles once per interval, not per caller.
    settle_paper_if_due(paper_root, lambda: settle_auto_buyer_ledger(data_root=paper_root))

    state = load_auto_buyer_state()
    # The buyer's master switch stops the paper books too (settlement above still runs). An unreadable
    # state file loads as defaults, which do not enable.
    if state.get("enabled") is not True:
        return {"status": "disabled", "reason": "auto_buyer_disabled"}
    now = utc_now()
    source = pick_source or (lambda: read_open_trial_picks(lambda: read_picks() + read_flat_picks()))
    templates = _template_games(source(), now=now, lookahead_hours=float(state["max_event_lookahead_hours"]))
    # One buy per game: a game the trial already holds is not priced again.
    already = _bought_keys(paper_root)
    templates = [
        t for t in templates if not _paper_position_keys({**t, "market_type": "moneyline"}) & already
    ]
    if not templates:
        return {"status": "paper", "candidates": 0, "priced": 0, "paper_orders": 0}

    if engine is None or store is None:
        from model_prediction.features.base import FeatureStore

        repo_root = RuntimePaths.resolve().repo_root
        engine = engine or _load_engine(repo_root)
        store = store or FeatureStore(repo_root / "data")
    probabilities = home_win_probabilities(templates, engine=engine, store=store)
    if not probabilities:
        # Games existed but none could be priced (unknown teams, stale or missing history): say so
        # instead of reporting a quiet success the worker would print as "ok".
        return {"status": "error", "reason": f"no games priced ({len(templates)} candidates)"}

    picks: list[dict[str, Any]] = []
    for template in templates:
        p_home = probabilities.get(str(template["event_id"]))
        if p_home is not None:
            picks.extend(build_pick_rows(template, p_home, now=now))

    config = _trial_config(state)
    # The buyer's own data root, not a scratch one: its daily spend/loss totals and bought-index read
    # <root>/paper_auto_buyer, which must be the shared paper ledger these fills are written to.
    result = _TrialBuyer(config=config, data_root=runtime).evaluate_and_execute(picks)
    for preview in result.dry_run_orders:
        pick_id = str(preview.get("pick_id") or "")
        if not pick_id:
            raise ValueError("NBA ML v6 paper trial preview missing pick_id")
        order_id = f"{PAPER_ORDER_PREFIX}{pick_id}"
        payload = {**preview, "order_id": order_id, "order_ids": [order_id], "fill_known": True}
        record_auto_buy_execution(
            payload,
            order_id=order_id,
            order_state="ORDER_STATE_FILLED",
            pick_row=payload,
            jsonl_path=paper_root / "auto_buyer_ledger.jsonl",
            xlsx_path=paper_root / "auto_buyer_picks.xlsx",
        )
    return {
        "status": "paper",
        "candidates": len(templates),
        "priced": len(probabilities),
        "paper_orders": len(result.dry_run_orders),
        # Why the priced candidates were not bought.
        "rejections": {
            name: count for name, count in vars(result).items() if name.startswith("rejected_") and count
        },
    }


__all__ = [
    "TRIAL_MODEL_ID",
    "build_pick_rows",
    "home_win_probabilities",
    "paper_trial_status",
    "run_nba_ml_v6_paper_trial",
    "set_paper_trial_enabled",
]
