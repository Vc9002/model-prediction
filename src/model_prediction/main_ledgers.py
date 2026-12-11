"""Per-sport Main and Flat ledger path resolution.

Main and Flat used to be two single files (data/picks.xlsx, data/
flat_picks.xlsx) holding every sport mixed together, distinguished only by
a `league` column -- unlike Research/Gated Research, which have always been
one file per sport (see research_ledgers.py). Split 2026-08-03 for the same
reason Research/Gated already work this way: easier to identify, easier to
reason about exposure/caps per sport, and consistent with the rest of the
ledger system.

Only sports that actually reach Main get a Flat pair here -- Flat is Main's
"log every candidate, no gate" companion, the same relationship Research
has to Gated Research. Esports/KBO/NPB never reach Main (they're
Research+Gated only) and no longer get a Flat file either. NBA and NFL
use Main + Flat through the daily learned forecast and derivative paths.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from .domain import PickRequest
from .eligibility import EligibilityResult
from .ledger import PickLedger
from .runtime_ledger_store import RuntimeLedgerStore

# Esports, KBO and NPB joined 2026-10-22 (operator directive): their research and
# gated-research ledgers were merged into Flat (every candidate) and Main (gated
# CALLs), so they now route here like every other sport.
MAIN_LEDGER_SPORTS: tuple[str, ...] = (
    "mlb",
    "nba",
    "wnba",
    "soccer",
    "tennis",
    "ncaaf",
    "nfl",
    "hockey",
    "darts",
    "ncaab",
    "euroleague",
    "nbl",
    "lol",
    "cs2",
    "dota2",
    "valorant",
    "rainbow_six",
    "kbo",
    "npb",
)


def normalize_main_sport(sport: str) -> str:
    normalized = str(sport).strip().casefold()
    if normalized not in MAIN_LEDGER_SPORTS:
        raise ValueError(f"unsupported main-ledger sport: {sport}")
    return normalized


def ledger_authority() -> str:
    """J cutover flag: 'xlsx' (dual-write, legacy authoritative) or
    'sqlite' (runtime store canonical, XLSX becomes best-effort export).
    Operator flag-day flips MODEL_PREDICTION_LEDGER_AUTHORITY=sqlite."""
    import os

    return os.environ.get("MODEL_PREDICTION_LEDGER_AUTHORITY", "xlsx")


def ledger_mirror(data_root: str | Path) -> RuntimeLedgerStore | None:
    """The dual-write SQLite mirror for live tiers (G4).

    Resolved against the SAME data root the ledger uses (repo_root is the
    data root's parent), so tests with tmp roots stay isolated. XLSX stays
    authoritative; the mirror is fail-soft and reconciled by
    ledger_parity. Disable with MODEL_PREDICTION_LEDGER_MIRROR=0.
    """
    import os

    from .runtime_paths import RuntimePaths

    if os.environ.get("MODEL_PREDICTION_LEDGER_MIRROR", "1") == "0":
        return None
    try:
        return RuntimeLedgerStore(RuntimePaths.resolve(repo_root=Path(data_root).parent))
    except Exception:  # noqa: BLE001 — mirror must never break ledger construction
        return None


def main_ledger_path(data_root: str | Path, sport: str) -> Path:
    normalized = str(sport).strip().casefold()
    sport_dir = Path(data_root) / "sports" / normalized
    new_path = sport_dir / "main.xlsx"
    if new_path.exists() or sport_dir.exists():
        return new_path
    return Path(data_root) / "main" / f"{normalized}.xlsx"


def main_ledger(data_root: str | Path, sport: str) -> PickLedger:
    root = Path(data_root)
    normalized = normalize_main_sport(sport)
    return PickLedger(
        main_ledger_path(root, normalized),
        audit_path=root / "events.jsonl",
        model_ledgers_dir=root / "model_ledgers",
        tier="main",
        mirror=ledger_mirror(root),
        authority=ledger_authority(),
        sport=normalized,
    )


def existing_main_ledgers(data_root: str | Path) -> list[PickLedger]:
    ledgers: list[PickLedger] = []
    seen: set[str] = set()
    root = Path(data_root)
    for sport in MAIN_LEDGER_SPORTS:
        path = main_ledger_path(root, sport)
        if path.exists() and sport not in seen:
            seen.add(sport)
            ledgers.append(
                PickLedger(
                    path,
                    audit_path=root / "events.jsonl",
                    model_ledgers_dir=root / "model_ledgers",
                    tier="main",
                    mirror=ledger_mirror(root),
                    authority=ledger_authority(),
                    sport=sport,
                )
            )
    return ledgers


def flat_ledger_path(data_root: str | Path, sport: str) -> Path:
    normalized = str(sport).strip().casefold()
    sport_dir = Path(data_root) / "sports" / normalized
    new_path = sport_dir / "flat.xlsx"
    if new_path.exists() or sport_dir.exists():
        return new_path
    return Path(data_root) / "flat" / f"{normalized}.xlsx"


def flat_ledger(data_root: str | Path, sport: str) -> PickLedger:
    root = Path(data_root)
    normalized = normalize_main_sport(sport)
    return PickLedger(
        flat_ledger_path(root, normalized),
        audit_path=root / "events.jsonl",
        model_ledgers_dir=root / "model_ledgers",
        tier="flat",
        mirror=ledger_mirror(root),
        authority=ledger_authority(),
        sport=normalized,
    )


def existing_flat_ledgers(data_root: str | Path) -> list[PickLedger]:
    ledgers: list[PickLedger] = []
    seen: set[str] = set()
    root = Path(data_root)
    for sport in MAIN_LEDGER_SPORTS:
        path = flat_ledger_path(root, sport)
        if path.exists() and sport not in seen:
            seen.add(sport)
            ledgers.append(
                PickLedger(
                    path,
                    audit_path=root / "events.jsonl",
                    model_ledgers_dir=root / "model_ledgers",
                    tier="flat",
                    mirror=ledger_mirror(root),
                    authority=ledger_authority(),
                    sport=sport,
                )
            )
    return ledgers


class MultiSportPickLedger:
    """Transparent per-sport router presenting the same interface every
    single-file PickLedger (Main or Flat) has always had.

    Real motivation: ~35 CLI commands (report, exposure, summary, call,
    void, review_loss, score_research, update_closing, ...) were all
    written against one shared PickLedger instance for Main or Flat.
    Rewriting every one of those individually to take a --sport flag would
    have meant either a much larger, riskier diff across the whole CLI
    surface, or duplicated per-sport plumbing at every call site. Routing
    here instead means the data genuinely lives in separate per-sport
    files on disk (main_ledger_path/flat_ledger_path above), while every
    existing command keeps working completely unchanged -- it still just
    calls `ledger.something(...)`.

    Real behavior change worth knowing: `exposure()` used to pool every
    sport's daily/event/team exposure together in one shared file: a big
    MLB day could count against WNBA's cap and vice versa. Routed per sport
    here, each sport's exposure is now computed only from its own file --
    independent caps per sport, which is also what a real per-sport gating
    system implies. `report()` still aggregates across every sport (reads
    `self.rows()`, which unions all of them) since nothing asked for a
    per-sport-only report view.
    """

    def __init__(self, data_root: str | Path, *, flat: bool = False, **ledger_kwargs: Any) -> None:
        self.data_root = Path(data_root)
        self._flat = flat
        self._ledger_kwargs = ledger_kwargs
        self._ledgers: dict[str, PickLedger] = {
            sport: self._build_ledger(sport) for sport in MAIN_LEDGER_SPORTS
        }
        # Built on demand by _ledger_for_pick_id for sports that hold rows in
        # this tier without being listed in MAIN_LEDGER_SPORTS -- see
        # _unlisted_sports(). Kept out of self._ledgers so routing, exposure
        # and rows() keep their allowlisted semantics exactly.
        self._ledgers_for_unlisted: dict[str, PickLedger] = {}
        self._pick_id_to_ledger: dict[str, PickLedger] = {}
        # Every per-sport ledger already shares the one project-wide audit
        # log (same pattern research_ledgers.py uses) -- expose it directly
        # so any code reading `ledger.audit` still gets the real thing.
        self.audit = next(iter(self._ledgers.values())).audit
        # Used only for display (e.g. init-ledger's status output) -- the
        # real per-sport paths are main_ledger_path()/flat_ledger_path().
        self.path = self.data_root / ("flat" if flat else "main")

    def _build_ledger(self, sport: str) -> PickLedger:
        path = (
            flat_ledger_path(self.data_root, sport) if self._flat else main_ledger_path(self.data_root, sport)
        )
        return PickLedger(
            path,
            audit_path=self.data_root / "events.jsonl",
            model_ledgers_dir=self.data_root / "model_ledgers",
            tier="flat" if self._flat else "main",
            mirror=ledger_mirror(self.data_root),
            authority=ledger_authority(),
            sport=sport,
            **self._ledger_kwargs,
        )

    def _ledger_for_league(self, league: Any) -> PickLedger:
        key = str(getattr(league, "value", league)).casefold()
        try:
            return self._ledgers[key]
        except KeyError:
            raise ValueError(
                f"no Main/Flat ledger configured for league {league!r}; "
                f"configured sports: {sorted(self._ledgers)}"
            ) from None

    def _unlisted_sports(self) -> list[str]:
        """Sports holding rows in this tier that MAIN_LEDGER_SPORTS doesn't list.

        The pipeline can start writing a sport before the allowlist here learns
        about it: NCAAF wrote 9 Main and 19 Flat rows on 2026-08-29 while
        `normalize_main_sport("ncaaf")` still raised, which left those rows
        writable by the daily job but unreachable by every operator command
        (void/settle/update-closing all route through _ledger_for_pick_id).
        Administration must be able to reach any row that exists, so discovery
        is by what's actually stored -- the SQLite tier under sqlite authority,
        plus any per-sport workbook on disk -- not by the allowlist. Routing
        (exposure/append) deliberately still refuses unlisted sports: reaching
        an orphaned row is a repair, admitting a new sport is a decision.
        """
        found: set[str] = set()
        filename = "flat.xlsx" if self._flat else "main.xlsx"
        sports_dir = self.data_root / "sports"
        if sports_dir.exists():
            for sdir in sports_dir.iterdir():
                if sdir.is_dir() and (sdir / filename).exists():
                    found.add(sdir.name.casefold())
        directory = self.data_root / ("flat" if self._flat else "main")
        if directory.exists():
            found.update(path.stem.casefold() for path in directory.glob("*.xlsx"))
        mirror = ledger_mirror(self.data_root)
        if mirror is not None:
            tier = "flat" if self._flat else "main"
            found.update(str(record.get("sport") or "").casefold() for record in mirror.records(tier=tier))
        return sorted(found - set(self._ledgers) - {""})

    def _ledger_for_pick_id(self, pick_id: str) -> PickLedger:
        cached = self._pick_id_to_ledger.get(pick_id)
        if cached is not None:
            return cached
        for ledger in self._ledgers.values():
            if any(row["pick_id"] == pick_id for row in ledger.rows()):
                self._pick_id_to_ledger[pick_id] = ledger
                return ledger
        for sport in self._unlisted_sports():
            ledger = self._ledgers_for_unlisted.get(sport) or self._build_ledger(sport)
            if any(row["pick_id"] == pick_id for row in ledger.rows()):
                self._ledgers_for_unlisted[sport] = ledger
                self._pick_id_to_ledger[pick_id] = ledger
                return ledger
        raise KeyError(f"unknown pick id: {pick_id}")

    def initialize(self) -> None:
        for ledger in self._ledgers.values():
            ledger.initialize()

    def rows(self, filters: dict[str, str] | None = None) -> list[dict[str, str]]:
        combined = []
        for ledger in self._ledgers.values():
            for row in ledger.rows(filters):
                combined.append(row)
                self._pick_id_to_ledger[row["pick_id"]] = ledger
        combined.sort(key=lambda row: row.get("created_at_utc") or "")
        return combined

    def open_rows(self) -> list[dict[str, str]]:
        """The open rows of ``rows()``, in the same order (a stable sort of a subset is that subset).

        Per allowlisted sport, like rows(), and filling the same pick-to-ledger routing cache, so
        settling a returned row never falls back to scanning every sport for its ledger.
        """
        combined = []
        for ledger in self._ledgers.values():
            for row in ledger.open_rows():
                combined.append(row)
                self._pick_id_to_ledger[row["pick_id"]] = ledger
        combined.sort(key=lambda row: row.get("created_at_utc") or "")
        return combined

    def exposure(
        self,
        request: PickRequest,
        now: datetime | None = None,
        canonical_team_ids: tuple[str, str] | None = None,
    ):
        return self._ledger_for_league(request.league).exposure(request, now, canonical_team_ids)

    def append_evaluated(
        self, request: PickRequest, eligibility: EligibilityResult, now: datetime | None = None
    ) -> dict[str, str]:
        ledger = self._ledger_for_league(request.league)
        row = ledger.append_evaluated(request, eligibility, now)
        if row.get("pick_id"):
            self._pick_id_to_ledger[row["pick_id"]] = ledger
        return row

    def settle(self, pick_id: str, *args: Any, **kwargs: Any) -> dict[str, str]:
        return self._ledger_for_pick_id(pick_id).settle(pick_id, *args, **kwargs)

    def void(self, pick_id: str, reason: str) -> dict[str, str]:
        return self._ledger_for_pick_id(pick_id).void(pick_id, reason)

    def update_closing(self, pick_id: str, *args: Any, **kwargs: Any) -> dict[str, str]:
        return self._ledger_for_pick_id(pick_id).update_closing(pick_id, *args, **kwargs)

    def review_loss(
        self, pick_id: str, classification: str, cause: str, corrective_action: str
    ) -> dict[str, str]:
        return self._ledger_for_pick_id(pick_id).review_loss(
            pick_id, classification, cause, corrective_action
        )

    def score_research(
        self, pick_ids: list[str], units: float, note: str = "retrospective fixed-stake research scoring"
    ) -> list[dict[str, str]]:
        by_ledger: dict[int, tuple[PickLedger, list[str]]] = {}
        for pick_id in pick_ids:
            ledger = self._ledger_for_pick_id(pick_id)
            by_ledger.setdefault(id(ledger), (ledger, []))[1].append(pick_id)
        results: list[dict[str, str]] = []
        for ledger, ids in by_ledger.values():
            results.extend(ledger.score_research(ids, units, note))
        return results

    def remove_open_rows(
        self, pick_ids: list[str], reason: str, allow_staked_removal: bool = False
    ) -> list[str]:
        by_ledger: dict[int, tuple[PickLedger, list[str]]] = {}
        for pick_id in pick_ids:
            try:
                ledger = self._ledger_for_pick_id(pick_id)
            except KeyError:
                continue
            by_ledger.setdefault(id(ledger), (ledger, []))[1].append(pick_id)
        removed: list[str] = []
        for ledger, ids in by_ledger.values():
            removed.extend(ledger.remove_open_rows(ids, reason, allow_staked_removal))
        return removed

    def supersede_open_rows(
        self, pick_ids: list[str], reason: str, allow_staked_removal: bool = False
    ) -> list[str]:
        by_ledger: dict[int, tuple[PickLedger, list[str]]] = {}
        for pick_id in pick_ids:
            try:
                ledger = self._ledger_for_pick_id(pick_id)
            except KeyError:
                continue
            by_ledger.setdefault(id(ledger), (ledger, []))[1].append(pick_id)
        removed: list[str] = []
        for ledger, ids in by_ledger.values():
            removed.extend(ledger.supersede_open_rows(ids, reason, allow_staked_removal))
        return removed

    def restore_rows_for_rollback(self, rows: list[dict[str, str]], reason: str) -> None:
        """Restore every per-sport ledger to a captured combined snapshot."""
        for sport, ledger in self._ledgers.items():
            sport_rows = [row for row in rows if str(row.get("league", "")).casefold() == sport]
            ledger.restore_rows_for_rollback(sport_rows, reason)

    def restore_unreplaced_picks(
        self,
        prior_rows: list[dict[str, str]],
        exclude_slots: Iterable[tuple[str, ...]] = (),
    ) -> list[str]:
        """Reconcile refresh gaps within each sport's canonical ledger."""
        exclude_slots = tuple(exclude_slots)
        restored: list[str] = []
        for sport in {str(row.get("league", "")).casefold() for row in prior_rows}:
            if not sport:
                continue
            ledger = self._ledger_for_league(sport)
            restored.extend(
                ledger.restore_unreplaced_picks(
                    [row for row in prior_rows if str(row.get("league", "")).casefold() == sport],
                    exclude_slots,
                )
            )
        return restored

    def archive_settled_rows(
        self, pick_ids: list[str], reason: str, archive_reference: str
    ) -> list[dict[str, str]]:
        by_ledger: dict[int, tuple[PickLedger, list[str]]] = {}
        for pick_id in pick_ids:
            ledger = self._ledger_for_pick_id(pick_id)
            by_ledger.setdefault(id(ledger), (ledger, []))[1].append(pick_id)
        removed: list[dict[str, str]] = []
        for ledger, ids in by_ledger.values():
            removed.extend(ledger.archive_settled_rows(ids, reason, archive_reference))
        return removed

    # report() is pure over self.rows() plus PickLedger's two @staticmethod
    # helpers -- bound here directly rather than reimplemented, so it stays
    # in lockstep with PickLedger's own definition instead of drifting.
    # Duck-typed self: works at runtime since rows()/_counts/_evaluation_metrics
    # match PickLedger's own signatures, but mypy can't verify a non-subclass
    # "self" here (and whether it even flags it varies by what else is being
    # type-checked in the same run) -- known, accepted mypy limitation of this
    # pattern, not a real bug; verified directly against real per-sport data.
    report = PickLedger.report
    _counts = staticmethod(PickLedger._counts)
    _evaluation_metrics = staticmethod(PickLedger._evaluation_metrics)
