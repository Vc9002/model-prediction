from __future__ import annotations

import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from model_prediction.filelock import lock_exclusive, unlock

from .audit import AuditLog
from .domain import League
from .entities import CanonicalTeam, EntityRegistry, EntityResolutionError


@dataclass(frozen=True)
class BanEntry:
    league: League
    canonical_team_id: str
    canonical_name: str
    configured_input: str
    reason: str = "manual_governance"
    review_after: str | None = None


# (file bytes, parsed config) per config path; see TeamBanList._load_for_listing.
_PARSED_CONFIGS: dict[str, tuple[bytes, Any]] = {}
_PARSED_CONFIGS_LOCK = threading.Lock()


class TeamBanList:
    def __init__(
        self,
        config_path: str | Path,
        registry: EntityRegistry,
        audit_log: AuditLog,
    ) -> None:
        self.config_path = Path(config_path)
        self.lock_path = self.config_path.with_suffix(self.config_path.suffix + ".lock")
        self.registry = registry
        self.audit_log = audit_log

    def _load(self) -> dict[str, Any]:
        with self.config_path.open(encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    def _load_for_listing(self) -> dict[str, Any]:
        """The parsed config for read-only use, reparsed only when the file's bytes change.

        Every ``check()`` re-parsed the whole config (~60 ms of pure-Python YAML) once per team per
        contract, and the forecast runs those checks while holding the ledger lock. The file is
        compared by content, not mtime: a coarse timestamp can miss a same-size rewrite. Callers
        must not mutate the result (``_mutate`` uses ``_load``).
        """
        raw = self.config_path.read_bytes()
        key = str(self.config_path)
        with _PARSED_CONFIGS_LOCK:
            cached = _PARSED_CONFIGS.get(key)
            if cached is not None and cached[0] == raw:
                return cached[1]
            # What open(encoding="utf-8") in text mode hands the parser: universal newlines.
            text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
            parsed = yaml.safe_load(text)
            _PARSED_CONFIGS[key] = (raw, parsed)
            return parsed

    def _entries(self, config: dict[str, Any]) -> list[BanEntry]:
        section = config.get("team_ban_list", {})
        if not section.get("enabled", True):
            return []
        entries = []
        for league_value, values in section.get("teams", {}).items():
            league = League(league_value)
            for value in values or []:
                input_value = (
                    value.get("input", value.get("canonical_team_id")) if isinstance(value, dict) else value
                )
                reason = (
                    value.get("reason", "manual_governance")
                    if isinstance(value, dict)
                    else "manual_governance"
                )
                review_after = value.get("review_after") if isinstance(value, dict) else None
                try:
                    team = self.registry.resolve(league, str(input_value))
                    canonical_id = team.canonical_team_id
                    canonical_name = team.canonical_name
                except EntityResolutionError:
                    # Registry-free sport (esports, soccer, tennis, KBO, NPB) —
                    # use the input string as the identifier.
                    canonical_id = str(input_value)
                    canonical_name = str(input_value)
                entries.append(
                    BanEntry(
                        league,
                        canonical_id,
                        canonical_name,
                        str(input_value),
                        reason,
                        review_after,
                    )
                )

        # Remove the old duplicate append block after this.
        _deduped: list[BanEntry] = []
        seen: set[tuple[League, str]] = set()
        for e in entries:
            key = (e.league, e.canonical_team_id)
            if key not in seen:
                seen.add(key)
                _deduped.append(e)
        return _deduped

    def list(self) -> list[BanEntry]:
        return self._entries(self._load_for_listing())

    def check(self, league: League | str, team_input: str) -> tuple[CanonicalTeam, bool]:
        try:
            team = self.registry.resolve(League(league), team_input)
            banned_ids = {entry.canonical_team_id for entry in self.list()}
            return team, team.canonical_team_id in banned_ids
        except EntityResolutionError:
            # Registry-free sports (esports, soccer, tennis, KBO, NPB) use
            # name-based placeholder CanonicalTeam objects — fall back to
            # matching the raw team_input string against ban config entries.
            return _registry_free_check(League(league), team_input, self.list())

    def add(
        self,
        league: League | str,
        team_input: str,
        reason: str = "manual_governance",
        review_after: str | None = None,
    ) -> tuple[BanEntry, bool]:
        return self._mutate(League(league), team_input, add=True, reason=reason, review_after=review_after)

    def remove(self, league: League | str, team_input: str) -> tuple[BanEntry, bool]:
        return self._mutate(League(league), team_input, add=False)

    def _resolve_or_placeholder(self, league: League, team_input: str) -> CanonicalTeam:
        """Same registry-free fallback `check()` uses, shared here so
        add()/remove() work for esports/soccer/tennis/KBO/NPB too -- these
        three call sites (main resolve, existing-entry comparison, removal
        filter) all previously called `self.registry.resolve` directly with
        no fallback, so banning/unbanning a registry-free team via this
        API would have raised EntityResolutionError, even after the
        registry-free fallback was added to check()/_entries()."""
        try:
            return self.registry.resolve(league, team_input)
        except EntityResolutionError:
            return CanonicalTeam(team_input, league, team_input, team_input, True, None, None, ())

    def _mutate(
        self,
        league: League,
        team_input: str,
        add: bool,
        reason: str = "manual_governance",
        review_after: str | None = None,
    ) -> tuple[BanEntry, bool]:
        team = self._resolve_or_placeholder(league, team_input)
        entry = BanEntry(
            league, team.canonical_team_id, team.canonical_name, team_input, reason, review_after
        )
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as lock:
            lock_exclusive(lock.fileno())
            try:
                config = self._load()
                section = config.setdefault("team_ban_list", {"enabled": True, "teams": {}})
                allowed_reasons = set(section.get("allowed_reasons", ["manual_governance"]))
                if reason not in allowed_reasons:
                    raise ValueError(f"ban reason must be one of {sorted(allowed_reasons)}")
                teams = section.setdefault("teams", {})
                values = list(teams.setdefault(league.value, []))
                resolved_ids = []
                existing_value: Any = None
                for value in values:
                    raw = (
                        value.get("input", value.get("canonical_team_id"))
                        if isinstance(value, dict)
                        else value
                    )
                    resolved_id = self._resolve_or_placeholder(league, str(raw)).canonical_team_id
                    resolved_ids.append(resolved_id)
                    if resolved_id == team.canonical_team_id:
                        existing_value = value
                previous = team.canonical_team_id in resolved_ids
                if not add and isinstance(existing_value, dict):
                    reason = existing_value.get("reason", reason)
                    review_after = existing_value.get("review_after", review_after)
                    entry = BanEntry(
                        league,
                        team.canonical_team_id,
                        team.canonical_name,
                        team_input,
                        reason,
                        review_after,
                    )
                if add and not previous:
                    values.append(
                        {
                            "canonical_team_id": team.canonical_team_id,
                            "input": team_input,
                            "reason": reason,
                            "review_after": review_after,
                        }
                    )
                elif not add and previous:
                    values = [
                        value
                        for value in values
                        if self._resolve_or_placeholder(
                            league,
                            str(
                                value.get("input", value.get("canonical_team_id"))
                                if isinstance(value, dict)
                                else value
                            ),
                        ).canonical_team_id
                        != team.canonical_team_id
                    ]
                teams[league.value] = values
                resulting = add or (previous and add)
                changed = previous != resulting
                if changed:
                    self._atomic_write(config)
                    self.audit_log.append(
                        "ban_team_added" if add else "ban_team_removed",
                        team.canonical_team_id,
                        {
                            "action": "add" if add else "remove",
                            "league": league.value,
                            "canonical_team_id": team.canonical_team_id,
                            "canonical_team_name": team.canonical_name,
                            "input_alias": team_input,
                            "previous_state": previous,
                            "resulting_state": add,
                            "reason": reason,
                            "review_after": review_after,
                            "configuration_schema_version": str(config.get("schema_version", "legacy")),
                        },
                    )
                return entry, changed
            finally:
                unlock(lock.fileno())

    def _atomic_write(self, config: dict[str, Any]) -> None:
        descriptor, temporary = tempfile.mkstemp(prefix="model-", suffix=".yaml", dir=self.config_path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                yaml.safe_dump(config, handle, sort_keys=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.config_path)
        except Exception:
            if os.path.exists(temporary):
                os.unlink(temporary)
            raise


def _registry_free_check(
    league: League, team_input: str, entries: list[BanEntry]
) -> tuple[CanonicalTeam, bool]:
    """Check a ban for registry-free sports (esports, soccer, tennis, KBO, NPB).

    These sports use name-based placeholder `CanonicalTeam` objects (same
    construction `evaluate_esports_eligibility` in eligibility.py already
    uses) that cannot be resolved through EntityRegistry — match against the
    raw team_input string and the configured_input field on BanEntry instead.

    Real bug found 2026-08-04: this referenced `entities.PlaceholderTeam`,
    a class that has never existed in this codebase (`entities.py` only
    defines `CanonicalTeam`/`SourceTeamAlias`/`EntityRegistry`) — every real
    call into this function would have raised `ImportError` immediately,
    the moment a registry-free sport's team was ever actually checked
    against the ban list. The P1-7 fix this belongs to (making banning work
    for esports/soccer/tennis/KBO/NPB) was itself unreachable.
    """
    team = CanonicalTeam(team_input, league, team_input, team_input, True, None, None, ())
    team_input_lower = team_input.strip().casefold()
    for entry in entries:
        if entry.league == league and entry.configured_input.strip().casefold() == team_input_lower:
            return team, True
    return team, False
