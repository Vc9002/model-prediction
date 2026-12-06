"""Call counting for the CFBD snapshot job, pooled with what the other college-data tools spent.

CollegeFootballData and CollegeBasketballData share ONE monthly call quota on one account. The
snapshot job (``scripts/cfbd_snapshot_priors.py``) must stay inside a self-imposed monthly budget, so
it combines two sources and fails closed on both:

* its OWN append-only counter, written here: one ``attempt`` record is reserved BEFORE each request so a
  crash mid-request still counts, and one ``result`` record follows the response;
* a READ-ONLY view of the per-cache-root files the existing tools keep: ``_calls.jsonl`` (CFBDClient,
  one line per HTTP attempt) and ``_quota.json`` (CFBDClient and CBBDClient, the server-reported
  remaining calls). CBBDClient keeps no per-call log, so its calls are visible only through the
  server-reported remaining figure.

The other tools do not write to the snapshot counter. The pooled count is therefore a FLOOR, not an
exact figure: it misses CBBD calls and any CFBD call made without a ``_calls.jsonl``. The server-reported
remaining figure (floor check in the job) covers that gap. Exact pooling needs hooks in the clients,
which are deliberately not built (see docs/operations/cfbd_snapshots.md, deferred follow-ups).

Nothing here ever writes outside the snapshot job's own counter, and nothing here holds an API key.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..daily_lock import acquire_lock, release_lock

CALLS_FILE_NAME = "_calls.jsonl"
QUOTA_FILE_NAME = "_quota.json"


class BudgetUnreadableError(RuntimeError):
    """A counter file cannot be read or parsed; the caller must make no request."""


@dataclass(frozen=True)
class MonthUsage:
    """What the snapshot job's own counter holds for one UTC month."""

    month: str
    attempts: int
    last_remaining: int | None
    last_remaining_at: datetime | None


@dataclass(frozen=True)
class ExternalUsage:
    """Read-only view of the other tools' per-cache-root counters for one UTC month."""

    month: str
    cfbd_calls: int
    by_file: dict[str, int] = field(default_factory=dict)
    server_remaining: int | None = None
    server_remaining_at: datetime | None = None
    server_remaining_file: str | None = None


def month_key(moment: datetime) -> str:
    """``YYYY-MM`` of an aware datetime, in UTC (the quota is counted by calendar month)."""
    if moment.tzinfo is None:
        raise ValueError("month_key needs a timezone-aware datetime")
    return moment.astimezone(UTC).strftime("%Y-%m")


def parse_utc(value: Any, *, where: str) -> datetime:
    """Parse a timezone-aware ISO timestamp; anything else is an unreadable counter."""
    if not isinstance(value, str):
        raise BudgetUnreadableError(f"{where}: at_utc is missing or not a string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise BudgetUnreadableError(f"{where}: at_utc is not an ISO timestamp") from None
    if parsed.tzinfo is None:
        raise BudgetUnreadableError(f"{where}: at_utc has no timezone")
    return parsed.astimezone(UTC)


def _json_lines(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    """Yield (line number, object) for every non-blank line; any malformed line is fatal."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BudgetUnreadableError(f"{path.name}: cannot read ({type(exc).__name__})") from None
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            raise BudgetUnreadableError(f"{path.name} line {number}: not valid JSON") from None
        if not isinstance(record, dict):
            raise BudgetUnreadableError(f"{path.name} line {number}: not a JSON object")
        yield number, record


def _remaining_value(value: Any, *, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise BudgetUnreadableError(f"{where}: remaining is not an integer")
    return value


# -- the job's own counter ----------------------------------------------------------------------------


def read_own_usage(path: Path, month: str) -> MonthUsage:
    """Strictly read the snapshot counter for ``month``.

    A missing file means zero usage; this is the one explicit lenient case, and the caller cross-checks
    it against the manifest. Any other failure, and any line that is not a JSON object with ``kind`` and
    a timezone-aware ``at_utc``, raises ``BudgetUnreadableError``. Only ``attempt`` records in the month
    count. The newest remaining figure is a max-scan over ``at_utc`` (history is ingest-ordered, never
    trust the last line) and uses this month's records only, so last month's figure cannot block a new
    month.
    """
    if not path.exists():
        return MonthUsage(month=month, attempts=0, last_remaining=None, last_remaining_at=None)
    attempts = 0
    newest: tuple[datetime, int] | None = None
    for number, record in _json_lines(path):
        where = f"{path.name} line {number}"
        kind = record.get("kind")
        if not isinstance(kind, str) or not kind:
            raise BudgetUnreadableError(f"{where}: kind is missing")
        at = parse_utc(record.get("at_utc"), where=where)
        if month_key(at) != month:
            continue
        if kind == "attempt":
            attempts += 1
        remaining = _remaining_value(record.get("remaining_after"), where=where)
        if remaining is not None and (newest is None or at > newest[0]):
            newest = (at, remaining)
    return MonthUsage(
        month=month,
        attempts=attempts,
        last_remaining=newest[1] if newest else None,
        last_remaining_at=newest[0] if newest else None,
    )


def append_record(path: Path, record: Mapping[str, Any], *, lock_wait_seconds: float = 5.0) -> None:
    """Append one JSON line to the counter under a short lock. A lock that cannot be taken is fatal.

    A torn line from a crash makes the strict reader fail closed, which is the safe direction.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = acquire_lock(path.with_name(path.name + ".lock"), wait_seconds=lock_wait_seconds)
    if handle is None:
        raise BudgetUnreadableError(f"{path.name}: counter lock is held")
    try:
        with path.open("a", encoding="utf-8", newline="\n") as out:
            out.write(json.dumps(dict(record), sort_keys=True, default=str) + "\n")
            out.flush()
            os.fsync(out.fileno())
    finally:
        release_lock(handle)


def reserve_attempt(
    path: Path,
    *,
    source: str,
    run_id: str,
    endpoint: str,
    params: Mapping[str, Any],
    at_utc: datetime,
) -> None:
    """Count one request BEFORE it is sent, so a crash mid-request still counts."""
    append_record(
        path,
        {
            "kind": "attempt",
            "status": "reserved",
            "source": source,
            "run_id": run_id,
            "endpoint": endpoint,
            "params": dict(params),
            "at_utc": at_utc.astimezone(UTC).isoformat(),
        },
    )


def record_result(
    path: Path,
    *,
    source: str,
    run_id: str,
    endpoint: str,
    params: Mapping[str, Any],
    status: int | str,
    remaining_after: int | None,
    at_utc: datetime,
) -> None:
    """Record the response. Results carry the server's remaining figure and are not counted."""
    append_record(
        path,
        {
            "kind": "result",
            "source": source,
            "run_id": run_id,
            "endpoint": endpoint,
            "params": dict(params),
            "status": status,
            "remaining_after": remaining_after,
            "at_utc": at_utc.astimezone(UTC).isoformat(),
        },
    )


# -- the other tools' counters (read-only) --------------------------------------------------------------


def discover_external_files(search_roots: Iterable[Path]) -> tuple[list[Path], list[Path]]:
    """Find every ``_calls.jsonl`` and ``_quota.json`` under the search roots (read-only walk).

    Done once per run; the contents are re-read at each gate. Roots that do not exist are skipped.
    Duplicates (overlapping roots) are removed by resolved path.
    """
    calls: dict[Path, None] = {}
    quotas: dict[Path, None] = {}
    for root in search_roots:
        if not root.is_dir():
            continue
        for found in root.rglob(CALLS_FILE_NAME):
            calls[found.resolve()] = None
        for found in root.rglob(QUOTA_FILE_NAME):
            quotas[found.resolve()] = None
    return sorted(calls), sorted(quotas)


def read_external_usage(
    calls_files: Iterable[Path], quota_files: Iterable[Path], month: str
) -> ExternalUsage:
    """Count CFBDClient attempts in ``month`` and find the newest server-reported remaining figure.

    Strict: an unreadable or malformed file raises ``BudgetUnreadableError``. A file that no longer
    exists since discovery counts as unreadable (a file vanishing under the job is not a clean state).
    A remaining figure from another month is ignored, not an error: the quota resets, so last month's
    reading says nothing about this month, and the job then waits for its own first response header.
    """
    total = 0
    by_file: dict[str, int] = {}
    for path in calls_files:
        count = 0
        for number, record in _json_lines(path):
            at = parse_utc(record.get("at_utc"), where=f"{path} line {number}")
            if month_key(at) == month:
                count += 1
        by_file[str(path)] = count
        total += count
    newest: tuple[datetime, int, str] | None = None
    for path in quota_files:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise BudgetUnreadableError(f"{path}: cannot read ({type(exc).__name__})") from None
        except ValueError:
            raise BudgetUnreadableError(f"{path}: not valid JSON") from None
        if not isinstance(raw, dict):
            raise BudgetUnreadableError(f"{path}: not a JSON object")
        remaining = _remaining_value(raw.get("remaining"), where=str(path))
        if remaining is None:
            raise BudgetUnreadableError(f"{path}: remaining is missing")
        at = parse_utc(raw.get("at_utc"), where=str(path))
        if month_key(at) != month:
            continue
        if newest is None or at > newest[0]:
            newest = (at, remaining, str(path))
    return ExternalUsage(
        month=month,
        cfbd_calls=total,
        by_file=by_file,
        server_remaining=newest[1] if newest else None,
        server_remaining_at=newest[0] if newest else None,
        server_remaining_file=newest[2] if newest else None,
    )
