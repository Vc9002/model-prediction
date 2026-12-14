"""The single production model registry.

One source of truth for what is in production and how each model's contract
resolves. Governs the champion-challenger architecture:
- Every supported sport/market always has exactly one production-serving champion.
- Challengers, rollbacks, and research queues are tracked explicitly.
- Weak evidence (degraded) sets high/critical replacement priority but NEVER
  removes the market from production serving.
- Loading validates every enabled entry and fails closed per model when its contract
  cannot resolve.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from .model_lifecycle import (
    SUPPORTED_MARKETS,
    EvidenceStatus,
    ModelLifecycleContract,
    ReplacementPriority,
    ServingStatus,
    validate_production_lifecycle,
)

IMPLEMENTATION_JSON_ARTIFACT = "json_artifact"
IMPLEMENTATION_CODE_BACKED = "code_backed_model"
IMPLEMENTATION_RATING_ENGINE = "rating_engine"
IMPLEMENTATION_TYPES = (
    IMPLEMENTATION_JSON_ARTIFACT,
    IMPLEMENTATION_CODE_BACKED,
    IMPLEMENTATION_RATING_ENGINE,
)

# Code-backed production models and their factory entry points.
CODE_BACKED_ENTRYPOINTS: dict[str, str] = {
    "soccer-poisson-dc-v1": "model_prediction.models.soccer:soccer_model",
    "soccer-poisson-dc-v2": "model_prediction.models.soccer:soccer_model_v2",
    "soccer-poisson-dc-v3": "model_prediction.models.soccer_v3:soccer_model_v3",
    "tennis-surface-elo-v1": "model_prediction.models.tennis:tennis_model",
    "tennis-markov-hierarchical-v2": "model_prediction.models.tennis:tennis_model",
    "tennis-games-markov-v1": "model_prediction.models.tennis_derivatives:tennis_games_model",
    "tennis-games-markov-v2": "model_prediction.models.tennis_derivatives:tennis_games_model",
    "tennis-games-markov-v3": "model_prediction.models.tennis_derivatives:tennis_games_model",
    "tennis-games-markov-v4": "model_prediction.models.tennis_derivatives:tennis_games_model",
    "tennis-learned-v3": "model_prediction.models.tennis:tennis_model",
    "tennis-surface-elo-v4": "model_prediction.models.tennis:tennis_model",
    "tennis-surface-elo-v5": "model_prediction.models.tennis:tennis_model",
    "tennis-surface-elo-v6": "model_prediction.models.tennis:tennis_model",
    "college-football-v1": "model_prediction.models.college_football:cfb_model",
    "cfb-spread-v1": "model_prediction.models.college_football:cfb_model",
    "cfb-total-v1": "model_prediction.models.college_football:cfb_model",
    "hockey-poisson-dc-v1": "model_prediction.models.hockey:hockey_v1_model",
    "hockey-poisson-dc-v2": "model_prediction.models.hockey:hockey_v2_model",
    "darts-markov-v1": "model_prediction.models.darts:darts_v1_model",
    "darts-markov-v2": "model_prediction.models.darts:darts_v2_model",
    "ncaab-tempo-v1": "model_prediction.models.basketball_leagues:ncaab_model",
    "eurolg-tempo-v1": "model_prediction.models.basketball_leagues:euroleague_model",
    "nbl-tempo-v1": "model_prediction.models.basketball_leagues:nbl_model",
    "ncaab-tempo-v2": "model_prediction.models.basketball_leagues:ncaab_v2_model",
    "ncaab-tempo-v3": "model_prediction.models.basketball_leagues:ncaab_v3_model",
    "ncaab-spread-v5": "model_prediction.models.ncaab_spread_v5:ncaab_spread_v5_model",
    "ncaab-total-v5": "model_prediction.models.ncaab_total_v5:ncaab_total_v5_model",
    "ncaab-spread-v6": "model_prediction.models.ncaab_spread_v6:ncaab_spread_v6_model",
    "ncaab-spread-v7": "model_prediction.models.ncaab_spread_v6:ncaab_spread_v7_model",
    "ncaab-spread-v8": "model_prediction.models.ncaab_spread_v8:ncaab_spread_v8_model",
    "ncaab-spread-v10": "model_prediction.models.ncaab_spread_v10:ncaab_spread_v10_model",
    "ncaab-spread-v11": "model_prediction.models.ncaab_spread_v11:ncaab_spread_v11_model",
    "ncaab-spread-v12": "model_prediction.models.ncaab_spread_v12:ncaab_spread_v12_model",
    "ncaab-spread-v13": "model_prediction.models.ncaab_spread_v13:ncaab_spread_v13_model",
    "ncaab-moneyline-v13": "model_prediction.models.ncaab_moneyline_v13:ncaab_moneyline_v13_model",
    "ncaab-moneyline-v7m": "model_prediction.models.ncaab_spread_v6:ncaab_moneyline_v7m_model",
    "ncaab-total-v6": "model_prediction.models.ncaab_total_v6:ncaab_total_v6_model",
    "ncaab-total-v10": "model_prediction.models.ncaab_total_v10:ncaab_total_v10_model",
    "ncaab-total-v11": "model_prediction.models.ncaab_total_v11:ncaab_total_v11_model",
    "ncaab-total-v12": "model_prediction.models.ncaab_total_v12:ncaab_total_v12_model",
    "ncaab-total-v13": "model_prediction.models.ncaab_total_v13:ncaab_total_v13_model",
    "eurolg-tempo-v2": "model_prediction.models.basketball_leagues:euroleague_v2_model",
    "nbl-tempo-v2": "model_prediction.models.basketball_leagues:nbl_v2_model",
    # Local Challenger & Extended Models
    "nba-structural-v5": "model_prediction.models.nba_structural_v5:NBAStructuralV5Engine",
    "mlb-structural-runline-v4": "model_prediction.models.mlb_runline_v4:MLBStructuralRunlineV4Model",
    "mlb-moneyline-market-residual-v10": "model_prediction.models.mlb_market_residual_v10:MLBMarketResidualV10Model",
    "wnba-spread-structural-v3": "model_prediction.models.wnba_structural_v3:WNBAStructuralV3Engine",
    "wnba-total-possession-v3": "model_prediction.models.wnba_structural_v3:WNBAStructuralV3Engine",
    "cs2-contextual-v7": "model_prediction.models.esports_contextual_v7:EsportsContextualV7Model",
    "dota2-contextual-v7": "model_prediction.models.esports_contextual_v7:EsportsContextualV7Model",
    "lol-contextual-v7": "model_prediction.models.esports_contextual_v7:EsportsContextualV7Model",
    "valorant-contextual-v7": "model_prediction.models.esports_contextual_v7:EsportsContextualV7Model",
    "r6-contextual-v7": "model_prediction.models.esports_contextual_v7:EsportsContextualV7Model",
    "kbo-baseball-v3": "model_prediction.models.international_baseball_v3:kbo_v3_model",
    "npb-baseball-v3": "model_prediction.models.international_baseball_v3:npb_v3_model",
}


def compute_artifact_hash(payload: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON form, excluding the embedded hash field."""
    canonical = {k: v for k, v in payload.items() if k != "artifact_hash"}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ``challengers.<SPORT>`` keys that are bookkeeping, not a market route. MLB carries both, and
# ``research_candidates`` is already a list, so list-valued routes must not be read off these keys.
CHALLENGER_METADATA_KEYS = frozenset({"prospective_challenger", "research_candidates"})


def challenger_route_ids(value: Any) -> tuple[tuple[str, ...], list[str]]:
    """(configured ids in order, problems) of one ``challengers.<SPORT>.<market>`` value.

    A route is a single model id (schema v3 as first written), a list of ids (quick-261121-v7r: more than
    one challenger per sport/market), or null. A malformed item is a problem for that item only.
    """
    if value is None:
        return (), []
    items = value if isinstance(value, list) else [value]
    ids: list[str] = []
    problems: list[str] = []
    for item in items:
        if isinstance(item, str) and item.strip():
            ids.append(item.strip())
        elif item is not None:
            problems.append(f"challenger id must be a non-empty string, got {item!r}")
    return tuple(ids), problems


def remove_challenger_route(sport_challengers: Any, market: str, model_id: str) -> bool:
    """Drop ``model_id`` from one market's challenger route in a raw ``challengers.<SPORT>`` mapping.

    A scalar route equal to the id is deleted; a list loses that id, collapses to a scalar when one id is
    left and is deleted when none is. Promotion and rejection compared with ``==``, which never matches a
    list, so a rejected challenger in a list kept making picks. Returns whether anything was removed.
    """
    if not isinstance(sport_challengers, dict) or market not in sport_challengers:
        return False
    current = sport_challengers[market]
    if isinstance(current, list):
        kept = [item for item in current if item != model_id]
        if len(kept) == len(current):
            return False
        if not kept:
            del sport_challengers[market]
        else:
            sport_challengers[market] = kept[0] if len(kept) == 1 else kept
        return True
    if current == model_id:
        del sport_challengers[market]
        return True
    return False


@dataclass(frozen=True)
class ProductionModelEntry:
    """One production model's resolved contract."""

    model_id: str
    sport: str
    market: str
    implementation: str
    artifact: str | None = None
    artifact_hash: str | None = None
    feature_schema_version: str | None = None
    enabled: bool = True
    rollback_model: str | None = None
    entry: str | None = None
    load_error: str | None = None
    serving_status: str = ServingStatus.PRODUCTION.value
    evidence_status: str = EvidenceStatus.HISTORICAL_ONLY.value
    replacement_priority: str = ReplacementPriority.MEDIUM.value
    challenger_model_id: str | None = None
    frozen_at_utc: str | None = None
    promotion_protocol_hash: str | None = None
    promotion_basis: str | None = None
    promotion_evidence_level: str | None = None
    daily_forecast_enabled: bool = True
    season_active: bool = True

    @property
    def available(self) -> bool:
        """Resolvable AND enabled — the only entries that may be served."""
        return self.enabled and self.load_error is None

    @property
    def standard_name(self) -> str:
        """Sport- and market-prefixed standardized name (e.g. 'mlb-spread-margin-v3')."""
        from .sports.naming import standard_model_name

        return standard_model_name(self.model_id)

    @property
    def display_name(self) -> str:
        """Human-readable display name (e.g. 'MLB Spread Runline (Margin v3)')."""
        from .sports.naming import display_model_name

        return display_model_name(self.model_id)


class ProductionModelRegistry:
    """Loaded + validated view of ``config/production.yaml``."""

    def __init__(
        self,
        entries: dict[str, ProductionModelEntry],
        primary: ProductionModelEntry,
        *,
        schema_version: str,
        fallback_action: str,
        automated_orders: bool,
        manual_orders_only: bool,
        health: dict[str, Any] | None = None,
        champions: dict[str, dict[str, str]] | None = None,
        challengers: dict[str, dict[str, str]] | None = None,
        contracts: dict[str, dict[str, ModelLifecycleContract]] | None = None,
        research_queue: list[dict[str, Any]] | None = None,
        blocked_workflows: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.entries = entries
        self.primary = primary
        self.schema_version = schema_version
        self.fallback_action = fallback_action
        self.automated_orders = automated_orders
        self.manual_orders_only = manual_orders_only
        self.health = health or {}
        # sport -> market -> champion model_id
        self.champions = champions or {}
        # sport -> market -> challenger route exactly as configured (a model_id or a list of them)
        self.challengers = challengers or {}
        # SPORT -> market -> every configured challenger id in order (the first is the primary), and the
        # subset that passed validation. Each broken challenger is left out on its own; none raises here,
        # because a bad challenger must never take the champions down with it.
        self.challenger_ids, self.challenger_routes, self.challenger_problems = _resolve_challenger_routes(
            self.challengers, entries, self.champions
        )
        # sport -> market -> ModelLifecycleContract
        self.contracts = contracts or {}
        # Structured research queue
        self.research_queue = research_queue or []
        # Blocked workflows
        self.blocked_workflows = blocked_workflows or {}

    # ------------------------------------------------------------- loading

    @classmethod
    def load(cls, repo_root: Path | str) -> ProductionModelRegistry:
        """Load ``config/production.yaml`` and validate every entry."""
        root = Path(repo_root)
        config_path = root / "config" / "production.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(f"production config not found at {config_path}")
        with open(config_path, encoding="utf-8") as fh:
            config: dict[str, Any] = yaml.safe_load(fh) or {}
        return cls.from_config(config, repo_root=root)

    @classmethod
    def from_config(cls, config: dict[str, Any], *, repo_root: Path | str) -> ProductionModelRegistry:
        """Build + validate a registry from an already-loaded config dict."""
        root = Path(repo_root)
        svc = config.get("prediction_service")
        if not isinstance(svc, dict):
            raise ValueError("prediction_service section missing or not a mapping")  # noqa: TRY004

        explicit_models = svc.get("models")
        if isinstance(explicit_models, list):
            entries, primary_id = cls._entries_from_explicit(svc, explicit_models, root)
            cls._validate_explicit_mirrors(svc, explicit_models)
        else:
            entries, primary_id = cls._entries_from_legacy(svc, root)

        primary = entries.get(primary_id)
        if primary is None:
            raise ValueError(f"primary.model_id '{primary_id}' is not a registered production model")
        if primary.load_error is not None:
            raise ValueError(f"primary model '{primary_id}' failed validation: {primary.load_error}")

        execution = config.get("execution") or {}

        champions = svc.get("champions") or {}
        if not isinstance(champions, dict):
            raise ValueError("prediction_service.champions must be a mapping")  # noqa: TRY004
        for sport, markets in champions.items():
            if not isinstance(markets, dict):
                raise ValueError(f"champions[{sport}] must be a mapping of market -> model_id")  # noqa: TRY004
            for model_id in markets.values():
                if model_id not in entries:
                    raise ValueError(f"champions references unknown model '{model_id}' for {sport}")
            for market, model_id in markets.items():
                entry = entries[model_id]
                entry_markets = (
                    {m.strip().casefold() for m in entry.market.split(",")}
                    if "," in entry.market
                    else {entry.market.casefold()}
                )
                market_matches = str(market).casefold() in entry_markets or entry.market.casefold() in (
                    "multi",
                    "all",
                )
                if entry.sport.casefold() != str(sport).casefold() or not market_matches:
                    raise ValueError(
                        f"champions[{sport}][{market}] points to '{model_id}' with contract "
                        f"{entry.sport}/{entry.market}"
                    )

        challengers = svc.get("challengers") or {}
        if not isinstance(challengers, dict):
            challengers = {}

        research_queue = svc.get("research_queue") or []
        if not isinstance(research_queue, list):
            research_queue = []

        # Construct lifecycle contracts
        contracts: dict[str, dict[str, ModelLifecycleContract]] = {}
        for sport, markets in champions.items():
            sport_key = str(sport).upper()
            contracts[sport_key] = {}
            for market, champ_id in markets.items():
                champ_entry = entries.get(champ_id)
                # The contract names the primary (first-listed) challenger; a list value used to reach
                # ``chall_id in entries`` below and raise on an unhashable list.
                sport_challengers = challengers.get(sport_key)
                configured, _ = challenger_route_ids(
                    sport_challengers.get(market) if isinstance(sport_challengers, dict) else None
                )
                chall_id = configured[0] if configured else None
                rollback_id = champ_entry.rollback_model if champ_entry else None
                if champ_id == "cfb-structural-v2":
                    if market == "spread":
                        rollback_id = "cfb-spread-v1"
                    elif market == "total":
                        rollback_id = "cfb-total-v1"
                    elif market == "moneyline":
                        rollback_id = "college-football-v1"

                contracts[sport_key][market] = ModelLifecycleContract(
                    sport=sport_key,
                    market=market,
                    champion_model_id=champ_id,
                    challenger_model_id=chall_id,
                    rollback_model_id=rollback_id,
                    serving_status=champ_entry.serving_status
                    if champ_entry
                    else ServingStatus.PRODUCTION.value,
                    evidence_status=champ_entry.evidence_status
                    if champ_entry
                    else EvidenceStatus.HISTORICAL_ONLY.value,
                    replacement_priority=champ_entry.replacement_priority
                    if champ_entry
                    else ReplacementPriority.MEDIUM.value,
                    champion_artifact_hash=champ_entry.artifact_hash if champ_entry else None,
                    challenger_artifact_hash=entries[chall_id].artifact_hash if chall_id in entries else None,
                    rollback_artifact_hash=entries[rollback_id].artifact_hash
                    if rollback_id and rollback_id in entries
                    else None,
                    promotion_evidence_level=champ_entry.promotion_evidence_level if champ_entry else None,
                )

        blocked_workflows = cls._parse_blocked_workflows(svc, entries)

        return cls(
            entries,
            primary,
            schema_version=str(config.get("schema_version", "unknown")),
            fallback_action=svc.get("fallback_action", "no_prediction"),
            automated_orders=bool(execution.get("automated_orders", False)),
            manual_orders_only=bool(execution.get("manual_orders_only", True)),
            health=config.get("health") or {},
            champions={str(s): dict(m) for s, m in champions.items()},
            # A non-mapping sport value is kept as configured and reported by the route resolver; it used to
            # raise here (dict(None)) and take the whole registry, champions included, down with it.
            challengers={str(s): dict(m) if isinstance(m, dict) else m for s, m in challengers.items()},
            contracts=contracts,
            research_queue=list(research_queue) if isinstance(research_queue, list) else [],
            blocked_workflows=blocked_workflows,
        )

    @staticmethod
    def _validate_explicit_mirrors(svc: dict[str, Any], models: list[Any]) -> None:
        """Require legacy mirrors, when present, to match ``models`` exactly."""
        model_ids = [str(raw.get("model_id")) for raw in models if isinstance(raw, dict)]
        if len(model_ids) != len(set(model_ids)):
            raise ValueError("prediction_service.models contains duplicate model_id values")

        if "allowed_models" in svc:
            allowed = svc.get("allowed_models")
            if not isinstance(allowed, list) or allowed != model_ids:
                raise ValueError(
                    "prediction_service.allowed_models must exactly mirror models model_id order"
                )

        if "artifact_map" in svc:
            artifact_map = svc.get("artifact_map")
            if not isinstance(artifact_map, dict):
                raise ValueError("prediction_service.artifact_map must be a mapping")
            expected = {
                str(raw["model_id"]): str(raw["artifact"])
                for raw in models
                if isinstance(raw, dict)
                and raw.get("implementation", IMPLEMENTATION_JSON_ARTIFACT) == IMPLEMENTATION_JSON_ARTIFACT
                and raw.get("artifact")
            }
            if artifact_map != expected:
                raise ValueError(
                    "prediction_service.artifact_map must exactly mirror json_artifact entries in models"
                )

    @staticmethod
    def _parse_blocked_workflows(
        svc: dict[str, Any], entries: dict[str, ProductionModelEntry]
    ) -> dict[str, dict[str, Any]]:
        raw_workflows = svc.get("blocked_workflows") or []
        if not isinstance(raw_workflows, list):
            raise ValueError("prediction_service.blocked_workflows must be a list")  # noqa: TRY004
        blocked: dict[str, dict[str, Any]] = {}
        for raw in raw_workflows:
            if not isinstance(raw, dict):
                raise ValueError("blocked workflow entry must be a mapping")  # noqa: TRY004
            model_id = raw.get("model_id")
            reason = raw.get("reason")
            if not isinstance(model_id, str) or not model_id.strip():
                raise ValueError("blocked workflow entry missing model_id")
            if model_id in blocked:
                raise ValueError(f"duplicate blocked workflow '{model_id}'")
            if model_id in entries:
                raise ValueError(f"blocked workflow '{model_id}' is also a registered production model")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"blocked workflow '{model_id}' is missing a reason")
            blocked[model_id] = dict(raw)
        return blocked

    @staticmethod
    def _entries_from_explicit(
        svc: dict[str, Any], models: list[Any], root: Path
    ) -> tuple[dict[str, ProductionModelEntry], str]:
        """Build entries from a v3 ``models:`` list. Fail-closed per model."""
        primary_spec = svc.get("primary") or {}
        primary_id = primary_spec.get("model_id", "")
        if not isinstance(primary_id, str) or not primary_id.strip():
            raise ValueError("prediction_service.primary.model_id is missing or empty")

        entries: dict[str, ProductionModelEntry] = {}
        for raw in models:
            if not isinstance(raw, dict):
                raise ValueError(f"production model entry must be a mapping: {raw!r}")  # noqa: TRY004
            model_id = raw.get("model_id")
            if not isinstance(model_id, str) or not model_id.strip():
                raise ValueError("production model entry missing model_id")
            if model_id in entries:
                raise ValueError(f"duplicate production model entry '{model_id}'")
            entries[model_id] = replace(
                ProductionModelRegistry._resolve_entry(raw, root),
                promotion_basis=raw.get("promotion_basis"),
                promotion_evidence_level=raw.get("promotion_evidence_level"),
            )
        if not entries:
            raise ValueError("prediction_service.models must contain at least one model")
        if primary_id not in entries:
            raise ValueError(
                f"primary.model_id '{primary_id}' is not in prediction_service.models {sorted(entries)}"
            )
        return entries, primary_id

    @staticmethod
    def _entries_from_legacy(svc: dict[str, Any], root: Path) -> tuple[dict[str, ProductionModelEntry], str]:
        """Derive entries from the v1/v2 ``allowed_models`` + ``artifact_map``."""
        allowed = svc.get("allowed_models")
        if not isinstance(allowed, list) or len(allowed) == 0:
            raise ValueError("prediction_service.allowed_models must be a non-empty list")

        primary_spec = svc.get("primary")
        if not isinstance(primary_spec, dict):
            raise ValueError("prediction_service.primary missing or not a mapping")  # noqa: TRY004
        primary_id = primary_spec.get("model_id")
        if not isinstance(primary_id, str) or not primary_id.strip():
            raise ValueError("prediction_service.primary.model_id is missing or empty")
        if primary_id not in allowed:
            raise ValueError(f"primary.model_id '{primary_id}' is not in allowed_models {allowed}")

        artifact_map = svc.get("artifact_map") or {}
        primary_artifact = primary_spec.get("artifact")

        entries: dict[str, ProductionModelEntry] = {}
        for model_id in allowed:
            raw: dict[str, Any] = {"model_id": model_id}
            if model_id == primary_id:
                raw.update(
                    {
                        "market": primary_spec.get("market", ""),
                        "artifact": primary_artifact or artifact_map.get(model_id),
                    }
                )
            elif model_id in artifact_map:
                raw["artifact"] = artifact_map[model_id]
            else:
                raw["implementation"] = IMPLEMENTATION_CODE_BACKED
            entries[model_id] = ProductionModelRegistry._resolve_entry(raw, root)
        return entries, primary_id

    # --------------------------------------------------------- per-entry

    @staticmethod
    def _resolve_entry(raw: dict[str, Any], root: Path) -> ProductionModelEntry:
        """Resolve + validate one entry; failures land in ``load_error``."""
        model_id = raw["model_id"]
        implementation = raw.get("implementation", IMPLEMENTATION_JSON_ARTIFACT)
        serving_status = str(
            raw.get(
                "serving_status",
                ServingStatus.PRODUCTION.value if raw.get("enabled", True) else ServingStatus.RETIRED.value,
            )
        )
        evidence_status = str(raw.get("evidence_status", EvidenceStatus.HISTORICAL_ONLY.value))
        replacement_priority = str(raw.get("replacement_priority", ReplacementPriority.MEDIUM.value))
        challenger_model_id = raw.get("challenger_model") or raw.get("challenger")
        daily_forecast_enabled = bool(raw.get("daily_forecast_enabled", True))
        season_active = bool(raw.get("season_active", True))

        if implementation not in IMPLEMENTATION_TYPES:
            return ProductionModelEntry(
                model_id=model_id,
                sport=raw.get("sport", ""),
                market=raw.get("market", ""),
                implementation=implementation,
                enabled=bool(raw.get("enabled", True)),
                rollback_model=raw.get("rollback_model"),
                serving_status=serving_status,
                evidence_status=evidence_status,
                replacement_priority=replacement_priority,
                challenger_model_id=challenger_model_id,
                load_error=(
                    f"unknown implementation type {implementation!r}; expected one of {IMPLEMENTATION_TYPES}"
                ),
            )

        if implementation == IMPLEMENTATION_JSON_ARTIFACT:
            artifact_rel = raw.get("artifact")
            if not artifact_rel:
                return ProductionModelEntry(
                    model_id=model_id,
                    sport=raw.get("sport", ""),
                    market=raw.get("market", ""),
                    implementation=implementation,
                    enabled=bool(raw.get("enabled", True)),
                    rollback_model=raw.get("rollback_model"),
                    serving_status=serving_status,
                    evidence_status=evidence_status,
                    replacement_priority=replacement_priority,
                    challenger_model_id=challenger_model_id,
                    load_error="json_artifact entry has no artifact path",
                )
            artifact_path = root / artifact_rel
            if not artifact_path.is_file():
                return ProductionModelEntry(
                    model_id=model_id,
                    sport=raw.get("sport", ""),
                    market=raw.get("market", ""),
                    implementation=implementation,
                    artifact=str(artifact_rel),
                    enabled=bool(raw.get("enabled", True)),
                    rollback_model=raw.get("rollback_model"),
                    serving_status=serving_status,
                    evidence_status=evidence_status,
                    replacement_priority=replacement_priority,
                    challenger_model_id=challenger_model_id,
                    load_error=f"artifact file not found at {artifact_path}",
                )
            try:
                payload: dict[str, Any] = json.loads(artifact_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                return ProductionModelEntry(
                    model_id=model_id,
                    sport=raw.get("sport", ""),
                    market=raw.get("market", ""),
                    implementation=implementation,
                    artifact=str(artifact_rel),
                    enabled=bool(raw.get("enabled", True)),
                    rollback_model=raw.get("rollback_model"),
                    serving_status=serving_status,
                    evidence_status=evidence_status,
                    replacement_priority=replacement_priority,
                    challenger_model_id=challenger_model_id,
                    load_error=f"artifact unreadable: {exc}",
                )
            embedded_hash = payload.get("artifact_hash")
            computed_hash = compute_artifact_hash(payload)
            if embedded_hash != computed_hash:
                return ProductionModelEntry(
                    model_id=model_id,
                    sport=raw.get("sport", ""),
                    market=raw.get("market", ""),
                    implementation=implementation,
                    artifact=str(artifact_rel),
                    enabled=bool(raw.get("enabled", True)),
                    rollback_model=raw.get("rollback_model"),
                    serving_status=serving_status,
                    evidence_status=evidence_status,
                    replacement_priority=replacement_priority,
                    challenger_model_id=challenger_model_id,
                    load_error=(
                        f"artifact_hash mismatch: embedded '{embedded_hash}' != computed '{computed_hash}'"
                    ),
                )
            artifact_model_id = payload.get("model_version")
            if artifact_model_id != model_id:
                return ProductionModelEntry(
                    model_id=model_id,
                    sport=raw.get("sport", ""),
                    market=raw.get("market", ""),
                    implementation=implementation,
                    artifact=str(artifact_rel),
                    enabled=bool(raw.get("enabled", True)),
                    rollback_model=raw.get("rollback_model"),
                    serving_status=serving_status,
                    evidence_status=evidence_status,
                    replacement_priority=replacement_priority,
                    challenger_model_id=challenger_model_id,
                    load_error=(
                        f"model_id mismatch: config says '{model_id}', artifact says '{artifact_model_id}'"
                    ),
                )
            return ProductionModelEntry(
                model_id=model_id,
                sport=raw.get("sport") or str(payload.get("sport", "")),
                market=raw.get("market", ""),
                implementation=implementation,
                artifact=str(artifact_rel),
                artifact_hash=computed_hash,
                feature_schema_version=str(payload.get("schema_version", "unknown")),
                frozen_at_utc=payload.get("frozen_at_utc"),
                promotion_protocol_hash=payload.get("promotion_protocol_hash"),
                enabled=bool(raw.get("enabled", True)),
                rollback_model=raw.get("rollback_model"),
                serving_status=serving_status,
                evidence_status=evidence_status,
                replacement_priority=replacement_priority,
                challenger_model_id=challenger_model_id,
                daily_forecast_enabled=daily_forecast_enabled,
                season_active=season_active,
            )

        # code_backed_model / rating_engine
        entry = raw.get("entry") or CODE_BACKED_ENTRYPOINTS.get(model_id)
        if not entry:
            return ProductionModelEntry(
                model_id=model_id,
                sport=raw.get("sport", ""),
                market=raw.get("market", ""),
                implementation=implementation,
                enabled=bool(raw.get("enabled", True)),
                rollback_model=raw.get("rollback_model"),
                serving_status=serving_status,
                evidence_status=evidence_status,
                replacement_priority=replacement_priority,
                challenger_model_id=challenger_model_id,
                load_error=f"{implementation} entry has no entry point declared",
            )
        try:
            _resolve_entrypoint(entry)
        except (ImportError, AttributeError, ValueError) as exc:
            return ProductionModelEntry(
                model_id=model_id,
                sport=raw.get("sport", ""),
                market=raw.get("market", ""),
                implementation=implementation,
                entry=entry,
                enabled=bool(raw.get("enabled", True)),
                rollback_model=raw.get("rollback_model"),
                serving_status=serving_status,
                evidence_status=evidence_status,
                replacement_priority=replacement_priority,
                challenger_model_id=challenger_model_id,
                load_error=f"entry point {entry!r} does not resolve: {exc}",
            )
        return ProductionModelEntry(
            model_id=model_id,
            sport=raw.get("sport", ""),
            market=raw.get("market", ""),
            implementation=implementation,
            entry=entry,
            enabled=bool(raw.get("enabled", True)),
            rollback_model=raw.get("rollback_model"),
            serving_status=serving_status,
            evidence_status=evidence_status,
            replacement_priority=replacement_priority,
            challenger_model_id=challenger_model_id,
            daily_forecast_enabled=daily_forecast_enabled,
            season_active=season_active,
        )

    # -------------------------------------------------------------- access

    def get(self, model_id_or_alias: str) -> ProductionModelEntry | None:
        """Return the entry by canonical model_id or any known alias/standard name."""
        from .sports.naming import canonical_model_id

        canonical_id = canonical_model_id(model_id_or_alias)
        return self.entries.get(canonical_id)

    def __getitem__(self, model_id_or_alias: str) -> ProductionModelEntry:
        entry = self.get(model_id_or_alias)
        if entry is None:
            raise KeyError(model_id_or_alias)
        return entry

    def __contains__(self, model_id_or_alias: str) -> bool:
        return self.get(model_id_or_alias) is not None

    def resolve(self, sport: str, market: str) -> ProductionModelEntry | None:
        """Return the enabled, resolved entry for a sport+market, or None."""
        for entry in self.entries.values():
            entry_markets = (
                {m.strip().lower() for m in entry.market.split(",")}
                if "," in entry.market
                else {entry.market.lower()}
            )
            matches_market = market.lower() in entry_markets or entry.market.lower() in ("multi", "all")
            if entry.available and entry.sport.lower() == sport.lower() and matches_market:
                return entry
        return None

    def champion(self, sport: str, market: str) -> ProductionModelEntry | None:
        """The model that SERVES a sport+market, or None."""
        model_id = (self.champions.get(sport.upper()) or {}).get(market)
        if model_id:
            entry = self.entries.get(model_id)
            if entry is not None and entry.available:
                return entry
            return None
        return self.resolve(sport, market)

    def challenger(self, sport: str, market: str) -> ProductionModelEntry | None:
        """The primary (first-listed) challenger for a sport+market, or None.

        Deliberately no fall-through: when the primary is broken this returns None rather than the next
        listed model, so single-challenger consumers (qualification, v6.2's routed markets) never silently
        switch to a different model. ``challengers_for`` returns every healthy one.
        """
        configured = (self.challenger_ids.get(sport.upper()) or {}).get(market) or ()
        if configured and configured[0] in (
            (self.challenger_routes.get(sport.upper()) or {}).get(market) or ()
        ):
            return self.entries[configured[0]]
        return None

    def challengers_for(self, sport: str, market: str) -> list[ProductionModelEntry]:
        """Every challenger routed for a sport+market, in configured order, each broken one left out alone."""
        routed = (self.challenger_routes.get(sport.upper()) or {}).get(market) or ()
        return [self.entries[model_id] for model_id in routed]

    def rollback(self, sport: str, market: str) -> ProductionModelEntry | None:
        """The rollback model for a sport+market's champion, or None."""
        champ = self.champion(sport, market)
        if champ is not None and champ.rollback_model:
            return self.entries.get(champ.rollback_model)
        return None

    def lifecycle_contract(self, sport: str, market: str) -> ModelLifecycleContract | None:
        """The lifecycle contract for a sport+market, or None."""
        return (self.contracts.get(sport.upper()) or {}).get(market)

    def validate_lifecycle_invariants(
        self,
        supported_markets: dict[str, set[str]] = SUPPORTED_MARKETS,
    ) -> list[str]:
        """Verify that every supported market has an active, valid serving champion."""
        return validate_production_lifecycle(
            self.contracts,
            supported_markets=supported_markets,
            entries_by_id=self.entries,
        )

    def available_entries(self) -> list[ProductionModelEntry]:
        """Enabled entries whose contract resolved."""
        return [e for e in self.entries.values() if e.available]

    def problem_entries(self) -> list[ProductionModelEntry]:
        """Entries that are disabled or failed contract validation."""
        return [e for e in self.entries.values() if not e.available]


def _entry_serves(entry: ProductionModelEntry, sport: str, market: str) -> bool:
    """Whether an entry's sport/market contract covers ``sport``/``market`` (same rule as ``champions``)."""
    markets = {m.strip().casefold() for m in entry.market.split(",")}
    return entry.sport.casefold() == sport.casefold() and (
        market.casefold() in markets or entry.market.casefold() in ("multi", "all")
    )


def _resolve_challenger_routes(
    challengers: dict[str, Any],
    entries: dict[str, ProductionModelEntry],
    champions: dict[str, Any],
) -> tuple[dict[str, dict[str, tuple[str, ...]]], dict[str, dict[str, tuple[str, ...]]], list[str]]:
    """(configured ids, routed ids, problems) per SPORT -> market. Never raises: fail closed per challenger.

    A configured id is routed only when it is a registered, available model whose sport/market contract
    covers the route, is not that market's champion, and is not listed twice. Anything else is reported in
    ``problems`` and left out on its own, so one broken challenger never unroutes the others.
    """
    configured: dict[str, dict[str, tuple[str, ...]]] = {}
    routed: dict[str, dict[str, tuple[str, ...]]] = {}
    problems: list[str] = []
    champions_upper = {str(s).upper(): m for s, m in champions.items() if isinstance(m, dict)}
    for sport, markets in challengers.items():
        sport_key = str(sport).upper()
        if not isinstance(markets, dict):
            problems.append(f"challengers[{sport}] must be a mapping of market -> model_id(s)")
            continue
        for market, value in markets.items():
            market_key = str(market)
            if market_key in CHALLENGER_METADATA_KEYS:
                continue
            ids, item_problems = challenger_route_ids(value)
            problems.extend(f"challengers[{sport}][{market_key}]: {p}" for p in item_problems)
            if not ids:
                continue
            configured.setdefault(sport_key, {})[market_key] = ids
            champion_id = (champions_upper.get(sport_key) or {}).get(market_key)
            good: list[str] = []
            for model_id in ids:
                where = f"challengers[{sport}][{market_key}] '{model_id}'"
                entry = entries.get(model_id)
                if entry is None:
                    problems.append(f"{where}: not a registered production model")
                elif model_id in good:
                    problems.append(f"{where}: listed twice")
                elif model_id == champion_id:
                    problems.append(f"{where}: is the champion of this market")
                elif not _entry_serves(entry, sport_key, market_key):
                    problems.append(f"{where}: contract is {entry.sport}/{entry.market}")
                elif not entry.available:
                    problems.append(f"{where}: unavailable ({entry.load_error or 'disabled'})")
                else:
                    good.append(model_id)
            if good:
                routed.setdefault(sport_key, {})[market_key] = tuple(good)
    return configured, routed, problems


def _resolve_entrypoint(entry: str) -> Any:
    """Import ``pkg.mod:attr`` and return the attribute (raises on failure)."""
    if ":" not in entry:
        raise ValueError(f"entry point must be 'pkg.mod:attr', got {entry!r}")
    module_name, attr_name = entry.split(":", 1)
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError:
        import sys

        src_dir = str(Path(__file__).resolve().parent.parent)
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        module = importlib.import_module(module_name)
    return getattr(module, attr_name)
