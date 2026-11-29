"""Dated, as-published snapshots of CollegeFootballData (CFBD) preseason-prior data (research only).

Every CFBD prior the project holds was fetched on 2026-11-21 and is REVISED data. Only a forward
capture with a real fetch timestamp can give point-in-time priors, so this job asks CFBD for SP+, Elo,
FPI, SRS, talent, returning production and the transfer portal for the current and next season and
stores each HTTP 200 body byte for byte, never overwritten, with its sha256 and ``fetched_at_utc``.

Subcommands: ``run`` (default), ``status`` (no request, no lock), ``check-key`` (presence only).

Layout, all under the runtime root (``RuntimePaths.resolve(require_external_runtime=True)``):
  research/cfbd_snapshots/<UTC date>/<endpoint>__year-<season>__<HHMMSS>Z__<sha12>.json (+ .meta.json)
  research/cfbd_snapshots/manifest.jsonl   append-only: one row per HTTP attempt, one row per run
  research/cfbd_snapshots/_cooldown.json   written after an HTTP 429, honoured by the next run
  research/cfbd_snapshots/_last_run.json   outcome of the latest run (replaced each run; control state)
  research/college_data_api/cfbd_snapshot_calls.jsonl   this job's own append-only call counter

Budget: the quota is shared with CollegeBasketballData. Before every request the job reserves a line in
its own counter, adds what the other tools' ``_calls.jsonl`` files show for this UTC month, and stops
when the pooled total would pass ``--monthly-budget`` (default 300), when the server-reported remaining
calls are below ``--quota-floor`` (default 700), or at ``--max-calls-per-run`` (default 20). The other
tools do not write to this job's counter, so the pooled figure is a floor, not an exact count. Any
unreadable counter or manifest line stops the run with no request.

The key comes only from ``CFBD_API_KEY`` in the process environment. This script never reads the
project's .env file, and it checks that the runtime root is set in the environment before resolving
paths, so the resolver's own .env fallback is never reached. The key travels only in the
Authorization header: it is never logged, printed or written.

Exit codes: 0 completed or nothing due; 2 configuration or integrity failure (fail closed, including a
missing key or an unreadable counter); 3 deliberate stop (budget, floor, run cap, cooldown, HTTP 429,
transport error, missing quota header); 75 another run holds the lock.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from model_prediction.daily_lock import LOCK_BUSY_EXIT, acquire_lock, release_lock
from model_prediction.data_sources import cfbd
from model_prediction.data_sources import college_data_budget as budget
from model_prediction.runtime_paths import RuntimePaths

_logger = logging.getLogger("cfbd_snapshot_priors")

SOURCE = "cfbd_snapshot_priors"
RUNTIME_ROOT_ENV = "MODEL_PREDICTION_RUNTIME_ROOT"
RUNBOOK = "docs/operations/cfbd_snapshots.md"

EXIT_OK = 0
EXIT_FAIL_CLOSED = 2
EXIT_STOP = 3
EXIT_LOCK_BUSY = LOCK_BUSY_EXIT

DEFAULT_MONTHLY_BUDGET = 300
DEFAULT_QUOTA_FLOOR = 700  # 1,000 minus 300: keeps the free tier safe even if the counters missed calls
DEFAULT_MAX_CALLS_PER_RUN = 20
# Far below the 168 h weekly cadence, so a run delayed by StartWhenAvailable never makes the next weekly
# run skip pairs; at least the 24 h default cooldown, so a resume after a 429 fetches only what is missing.
DEFAULT_REFRESH_AFTER_HOURS = 48.0
DEFAULT_COOLDOWN_SECONDS = 24 * 3600
REQUEST_TIMEOUT_SECONDS = 30.0

# (endpoint, label). elo, fpi and srs with {"year": Y} were never called locally; the other four were
# (scripts/cfbd_backfill.py). A non-200 from an unverified one is logged and is not fatal.
ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("ratings/sp", "SP+"),
    ("ratings/elo", "Elo"),
    ("ratings/fpi", "FPI"),
    ("ratings/srs", "SRS"),
    ("talent", "talent composite"),
    ("player/returning", "returning production"),
    ("player/portal", "transfer portal"),
)


def seasons_for(now: datetime) -> tuple[int, int]:
    """The two seasons to snapshot at ``now``.

    From August the season being played and the next one; from February to July the upcoming season's
    preseason values appear while the just-finished season's finals are its prior, so the pair is the
    finished season and the upcoming one.
    """
    base = now.year if now.month >= 8 else now.year - 1
    return base, base + 1


class Stop(Exception):
    """A deliberate end of the run with an exit code and a reason code."""

    def __init__(self, exit_code: int, reason: str, detail: str = "") -> None:
        super().__init__(reason)
        self.exit_code = exit_code
        self.reason = reason
        self.detail = detail


class ManifestError(RuntimeError):
    """The manifest holds a line that cannot be read; no request may be made."""


@dataclass(frozen=True)
class Layout:
    """Every path the job touches, derived from RuntimePaths (never hand-built from a root)."""

    runtime: RuntimePaths
    snapshot_root: Path
    manifest: Path
    cooldown: Path
    last_run: Path
    counter: Path
    lock: Path
    search_roots: tuple[Path, ...]


def layout_for(paths: RuntimePaths, extra_search_roots: Iterable[Path] = ()) -> Layout:
    research = paths.research_root
    snapshot_root = research / "cfbd_snapshots"
    roots: list[Path] = [paths.repo_root / "data" / "research", research, *extra_search_roots]
    seen: dict[Path, None] = {}
    for root in roots:
        seen[root.resolve()] = None
    return Layout(
        runtime=paths,
        snapshot_root=snapshot_root,
        manifest=snapshot_root / "manifest.jsonl",
        cooldown=snapshot_root / "_cooldown.json",
        last_run=snapshot_root / "_last_run.json",
        counter=research / "college_data_api" / "cfbd_snapshot_calls.jsonl",
        lock=paths.lock_root / "cfbd_snapshot.lock",
        search_roots=tuple(seen),
    )


def resolve_runtime_paths() -> RuntimePaths:
    """Resolve the runtime root through the existing resolver, failing closed when it is not set.

    The environment variable is checked first so the resolver's own fallback (it can parse the repo
    .env for the runtime root line) is never reached.
    """
    if not os.environ.get(RUNTIME_ROOT_ENV, "").strip():
        raise RuntimeError(
            f"{RUNTIME_ROOT_ENV} is not set in the environment; refusing the repo-local fallback"
        )
    return RuntimePaths.resolve(require_external_runtime=True)


# -- small helpers ---------------------------------------------------------------------------------------


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()


def _parse(value: Any, where: str) -> datetime:
    try:
        return budget.parse_utc(value, where=where)
    except budget.BudgetUnreadableError as exc:
        raise ManifestError(str(exc)) from None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json_replace(path: Path, payload: Mapping[str, Any]) -> None:
    """Replace a small control-state file atomically. Never used for evidence (bodies, manifest)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(dict(payload), sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def read_manifest(path: Path) -> list[dict[str, Any]]:
    """Strictly read the append-only manifest. A missing file is empty; any bad line is fatal."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ManifestError(f"manifest cannot be read ({type(exc).__name__})") from None
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ManifestError(f"manifest line {number}: not valid JSON") from None
        if not isinstance(row, dict) or not isinstance(row.get("kind"), str):
            raise ManifestError(f"manifest line {number}: not a row with a kind")
        rows.append(row)
    return rows


def append_manifest(path: Path, rows: list[dict[str, Any]], row: dict[str, Any]) -> None:
    """Append one row. The file is only ever opened for append; rows are never rewritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    rows.append(row)


def eligible_snapshot(
    rows: Iterable[Mapping[str, Any]],
    *,
    endpoint: str,
    season: int,
    decision_at_utc: datetime,
    preseason_cutoff_utc: datetime | None = None,
) -> Mapping[str, Any] | None:
    """The newest ok manifest fetch row usable for a decision made at ``decision_at_utc``.

    Point-in-time rule: ``fetched_at_utc <= decision_at_utc``, compared as full UTC timestamps, never as
    dates. For a preseason prior, pass the season's first kickoff as ``preseason_cutoff_utc``; the row
    must then also be fetched strictly before it, so a snapshot taken after Week 1 starts can never
    become a preseason prior. Naive datetimes raise ValueError. The newest is a max-scan over
    ``fetched_at_utc`` because the manifest is ingest-ordered.
    """
    if decision_at_utc.tzinfo is None:
        raise ValueError("decision_at_utc must be timezone-aware")
    if preseason_cutoff_utc is not None and preseason_cutoff_utc.tzinfo is None:
        raise ValueError("preseason_cutoff_utc must be timezone-aware")
    best: tuple[datetime, Mapping[str, Any]] | None = None
    for row in rows:
        if row.get("kind") != "fetch" or row.get("outcome") != "ok":
            continue
        if row.get("endpoint") != endpoint or row.get("season") != season:
            continue
        fetched = datetime.fromisoformat(str(row.get("fetched_at_utc")))
        if fetched.tzinfo is None:
            raise ValueError("manifest row fetched_at_utc has no timezone")
        if fetched > decision_at_utc:
            continue
        if preseason_cutoff_utc is not None and fetched >= preseason_cutoff_utc:
            continue
        if best is None or fetched > best[0]:
            best = (fetched, row)
    return best[1] if best else None


# -- storage ---------------------------------------------------------------------------------------------


def _body_file_name(endpoint: str, season: int, fetched_at: datetime, sha: str) -> str:
    stamp = fetched_at.astimezone(UTC).strftime("%H%M%S")
    return f"{endpoint.replace('/', '__')}__year-{season}__{stamp}Z__{sha[:12]}.json"


def _under(root: Path, relative: str) -> Path | None:
    candidate = (root / relative).resolve()
    return candidate if candidate.is_relative_to(root.resolve()) else None


def find_stored_duplicate(
    rows: Sequence[Mapping[str, Any]], root: Path, endpoint: str, params: Mapping[str, Any], sha: str
) -> str | None:
    """Body path of an earlier ok fetch with the same endpoint, params and bytes, re-hashed from disk."""
    for row in reversed(rows):
        if (
            row.get("kind") == "fetch"
            and row.get("outcome") == "ok"
            and row.get("endpoint") == endpoint
            and row.get("params") == dict(params)
            and row.get("sha256") == sha
            and isinstance(row.get("body_path"), str)
        ):
            target = _under(root, row["body_path"])
            if target is not None and target.is_file() and _sha256(target.read_bytes()) == sha:
                return str(row["body_path"])
    return None


def store_body(
    root: Path,
    *,
    endpoint: str,
    season: int,
    params: Mapping[str, Any],
    request_url: str,
    http_status: int,
    fetched_at: datetime,
    body: bytes,
    sha: str,
    rows: int | None,
) -> tuple[bool, str]:
    """Create the body file exclusively. Returns (newly stored, path relative to the snapshot root).

    An existing file with the same bytes counts as already stored. An existing file with different bytes
    is an integrity failure: nothing is ever written over it.
    """
    relative = f"{fetched_at.astimezone(UTC).strftime('%Y-%m-%d')}/{_body_file_name(endpoint, season, fetched_at, sha)}"
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("xb") as handle:
            handle.write(body)
    except FileExistsError:
        if _sha256(target.read_bytes()) == sha:
            return False, relative
        raise Stop(
            EXIT_FAIL_CLOSED, "SNAPSHOT_INTEGRITY_ERROR", f"{relative} exists with different bytes"
        ) from None
    meta = {
        "endpoint": endpoint,
        "season": season,
        "params": dict(params),
        "request_url": request_url,
        "http_status": http_status,
        "fetched_at_utc": _iso(fetched_at),
        "sha256": sha,
        "bytes": len(body),
        "rows": rows,
    }
    try:
        with target.with_name(target.name.removesuffix(".json") + ".meta.json").open("xb") as handle:
            handle.write((json.dumps(meta, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    except FileExistsError:
        pass  # the sidecar is a convenience copy; the manifest row is the record
    return True, relative


# -- gates -----------------------------------------------------------------------------------------------


def _check_cooldown(path: Path, now: datetime) -> None:
    if not path.exists():
        return
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        until = budget.parse_utc(raw["until_utc"], where="cooldown")
    except (OSError, ValueError, KeyError, TypeError, budget.BudgetUnreadableError):
        raise Stop(EXIT_FAIL_CLOSED, "COOLDOWN_UNREADABLE") from None
    if until > now:
        raise Stop(EXIT_STOP, "COOLDOWN_ACTIVE", f"until {_iso(until)}")


def _fetch_rows_in_month(rows: Sequence[Mapping[str, Any]], month: str) -> int:
    count = 0
    for row in rows:
        if row.get("kind") != "fetch":
            continue
        # Counted by requested_at_utc: the reservation is stamped before the request, so a request that
        # straddles month end lands in the same month on both sides.
        if budget.month_key(_parse(row.get("requested_at_utc"), "manifest requested_at_utc")) == month:
            count += 1
    return count


def pooled_state(
    lay: Layout,
    calls_files: Sequence[Path],
    quota_files: Sequence[Path],
    rows: Sequence[Mapping[str, Any]],
    now: datetime,
) -> dict[str, Any]:
    """Read every counter fresh. Raises BudgetUnreadableError or ManifestError when one is unreadable."""
    month = budget.month_key(now)
    own = budget.read_own_usage(lay.counter, month)
    ext = budget.read_external_usage(calls_files, quota_files, month)
    candidates: list[tuple[datetime, int]] = []
    if own.last_remaining is not None and own.last_remaining_at is not None:
        candidates.append((own.last_remaining_at, own.last_remaining))
    if ext.server_remaining is not None and ext.server_remaining_at is not None:
        candidates.append((ext.server_remaining_at, ext.server_remaining))
    newest = max(candidates, key=lambda item: item[0])[1] if candidates else None
    return {
        "month": month,
        "own_attempts": own.attempts,
        "other_cfbd_calls": ext.cfbd_calls,
        "pooled_attempts": own.attempts + ext.cfbd_calls,
        "manifest_fetches": _fetch_rows_in_month(rows, month),
        "server_remaining": newest,
    }


def check_gates(
    state: Mapping[str, Any],
    *,
    monthly_budget: int,
    quota_floor: int,
    max_calls_per_run: int,
    attempts_this_run: int,
    run_remaining: int | None,
) -> None:
    """Raise Stop when the next request must not be made. Gates b to f of the design."""
    if state["own_attempts"] < state["manifest_fetches"]:
        # The counter holds fewer snapshot attempts than the manifest has fetches: it was truncated or replaced.
        raise Stop(EXIT_FAIL_CLOSED, "COUNTER_BEHIND_MANIFEST")
    if state["pooled_attempts"] + 1 > monthly_budget:
        raise Stop(EXIT_STOP, "BUDGET_EXHAUSTED", f"{state['pooled_attempts']} of {monthly_budget} used")
    if attempts_this_run > 0:
        # Once this run has made a request, the floor is judged on a reading from this run's own responses.
        # A run whose responses carry no quota header is blind and stops rather than continue unchecked.
        remaining = run_remaining
        if remaining is None:
            raise Stop(EXIT_STOP, "SERVER_REMAINING_UNKNOWN")
    else:
        remaining = state["server_remaining"]  # None on the first run of a month: the first header decides
    if remaining is not None and remaining < quota_floor:
        raise Stop(EXIT_STOP, "SERVER_REMAINING_BELOW_FLOOR", f"{remaining} < {quota_floor}")
    if attempts_this_run >= max_calls_per_run:
        raise Stop(EXIT_STOP, "RUN_CAP_REACHED")


# -- the run ---------------------------------------------------------------------------------------------


@dataclass
class RunResult:
    exit_code: int
    reason: str
    detail: str = ""
    attempts: int = 0
    ok_fetches: int = 0
    stored_bodies: int = 0


def _pair_is_due(
    rows: Sequence[Mapping[str, Any]], endpoint: str, season: int, now: datetime, hours: float
) -> bool:
    window = timedelta(hours=hours)
    for row in rows:
        if (
            row.get("kind") == "fetch"
            and row.get("outcome") == "ok"
            and row.get("endpoint") == endpoint
            and row.get("season") == season
        ):
            fetched = _parse(row.get("fetched_at_utc"), "manifest fetched_at_utc")
            if now - fetched < window:
                return False
    return True


def _remaining_header(response: httpx.Response) -> int | None:
    value = response.headers.get(cfbd.QUOTA_HEADER)
    if value is None or not value.strip().isdigit():
        return None
    return int(value.strip())


def _retry_after_seconds(response: httpx.Response) -> int:
    value = response.headers.get("retry-after", "").strip()
    return int(value) if value.isdigit() else DEFAULT_COOLDOWN_SECONDS


def run_job(
    args: argparse.Namespace,
    lay: Layout,
    key: str,
    client: httpx.Client,
    clock: Callable[[], datetime],
    run_id: str,
    rows: list[dict[str, Any]],
    result: RunResult,
) -> None:
    """Fetch every due pair. Counts accumulate in ``result``, which survives a ``Stop`` raised mid-run."""
    now = clock()
    seasons = tuple(args.seasons) if args.seasons else seasons_for(now)
    _check_cooldown(lay.cooldown, now)
    calls_files, quota_files = budget.discover_external_files(lay.search_roots)
    due = [
        (endpoint, season)
        for season in seasons
        for endpoint, _label in ENDPOINTS
        if _pair_is_due(rows, endpoint, season, now, args.refresh_after_hours)
    ]
    if not due:
        result.reason = "NOTHING_DUE"
        return
    run_remaining: int | None = None
    for endpoint, season in due:
        check_gates(
            pooled_state(lay, calls_files, quota_files, rows, clock()),
            monthly_budget=args.monthly_budget,
            quota_floor=args.quota_floor,
            max_calls_per_run=args.max_calls_per_run,
            attempts_this_run=result.attempts,
            run_remaining=run_remaining,
        )
        params = {"year": season}
        url = f"{cfbd.CFBD_BASE_URL}/{endpoint}"
        requested_at = clock()
        budget.reserve_attempt(
            lay.counter, source=SOURCE, run_id=run_id, endpoint=endpoint, params=params, at_utc=requested_at
        )
        result.attempts += 1
        row: dict[str, Any] = {
            "kind": "fetch",
            "run_id": run_id,
            "endpoint": endpoint,
            "season": season,
            "params": params,
            "requested_at_utc": _iso(requested_at),
        }
        try:
            response = client.get(
                url,
                params=params,
                headers={
                    "Authorization": f"Bearer {key}",
                    "Accept": "application/json",
                    "User-Agent": cfbd.USER_AGENT,
                },
            )
        except httpx.HTTPError as exc:
            fetched_at = clock()
            error_name = type(exc).__name__  # the type only: messages can echo request details
            budget.record_result(
                lay.counter,
                source=SOURCE,
                run_id=run_id,
                endpoint=endpoint,
                params=params,
                status=error_name,
                remaining_after=run_remaining,
                at_utc=fetched_at,
            )
            row.update(
                request_url=str(httpx.URL(url, params=params)),
                http_status=None,
                fetched_at_utc=_iso(fetched_at),
                outcome="transport_error",
                error=error_name,
                stored=False,
                body_path=None,
                sha256=None,
                bytes=None,
                rows=None,
                remaining_after=run_remaining,
            )
            append_manifest(lay.manifest, rows, row)
            raise Stop(EXIT_STOP, "TRANSPORT_ERROR", error_name) from None
        fetched_at = clock()  # after the response returned: this is the observation time
        header_remaining = _remaining_header(response)
        if header_remaining is not None:
            run_remaining = header_remaining
        budget.record_result(
            lay.counter,
            source=SOURCE,
            run_id=run_id,
            endpoint=endpoint,
            params=params,
            status=response.status_code,
            remaining_after=header_remaining,
            at_utc=fetched_at,
        )
        _logger.info("cfbd snapshot %s year=%s -> HTTP %s", endpoint, season, response.status_code)
        row.update(
            request_url=str(response.request.url),
            http_status=response.status_code,
            fetched_at_utc=_iso(fetched_at),
            remaining_after=header_remaining,
        )
        status = response.status_code
        if status == 200:
            body = response.content
            sha = _sha256(body)
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = None
            row_count = len(parsed) if isinstance(parsed, list) else None
            row.update(sha256=sha, bytes=len(body), rows=row_count)
            try:
                existing = find_stored_duplicate(rows, lay.snapshot_root, endpoint, params, sha)
                if existing is not None:
                    stored, relative = False, existing
                else:
                    stored, relative = store_body(
                        lay.snapshot_root,
                        endpoint=endpoint,
                        season=season,
                        params=params,
                        request_url=row["request_url"],
                        http_status=status,
                        fetched_at=fetched_at,
                        body=body,
                        sha=sha,
                        rows=row_count,
                    )
            except Stop:
                row.update(outcome="integrity_error", stored=False, body_path=None)
                append_manifest(lay.manifest, rows, row)
                raise
            row.update(outcome="ok", stored=stored, body_path=relative)
            append_manifest(lay.manifest, rows, row)
            result.ok_fetches += 1
            result.stored_bodies += int(stored)
            if header_remaining is None:
                raise Stop(EXIT_STOP, "QUOTA_HEADER_MISSING", f"{endpoint} year={season}")
            continue
        row.update(sha256=None, bytes=None, rows=None, stored=False, body_path=None)
        if status in (401, 403):
            row.update(outcome="auth_refused")
            append_manifest(lay.manifest, rows, row)
            raise Stop(EXIT_FAIL_CLOSED, "AUTH_REFUSED", f"HTTP {status}")
        if status == 429:
            until = fetched_at + timedelta(seconds=_retry_after_seconds(response))
            _write_json_replace(lay.cooldown, {"until_utc": _iso(until), "set_at_utc": _iso(fetched_at)})
            row.update(outcome="rate_limited")
            append_manifest(lay.manifest, rows, row)
            raise Stop(EXIT_STOP, "RATE_LIMITED", f"until {_iso(until)}")
        row.update(outcome="http_error")
        append_manifest(lay.manifest, rows, row)


def _finish(
    lay: Layout | None,
    rows: list[dict[str, Any]] | None,
    *,
    run_id: str,
    started_at: datetime,
    clock: Callable[[], datetime],
    result: RunResult,
) -> None:
    """Write the run row and the latest-run status file. Best effort: never turns a result into a crash.

    ``rows`` is None when the manifest could not be read or no run started: only the status file is
    written then, because appending to a manifest we cannot read would bury the problem.
    """
    finished = clock()
    pooled: int | None = None
    if rows is not None:
        try:
            calls_files, quota_files = budget.discover_external_files(lay.search_roots)
            pooled = pooled_state(lay, calls_files, quota_files, rows, finished)["pooled_attempts"]
        except (budget.BudgetUnreadableError, ManifestError, OSError):
            pooled = None
    run_row = {
        "kind": "run",
        "run_id": run_id,
        "started_at_utc": _iso(started_at),
        "finished_at_utc": _iso(finished),
        "exit_code": result.exit_code,
        "reason": result.reason,
        "detail": result.detail,
        "attempts_this_run": result.attempts,
        "ok_fetches": result.ok_fetches,
        "stored_bodies": result.stored_bodies,
        "pooled_attempts_month_after": pooled,
    }
    if rows is not None:
        try:
            append_manifest(lay.manifest, rows, run_row)
        except OSError:
            _logger.warning("could not append the run row to the manifest")
    try:
        _write_json_replace(lay.last_run, run_row)
    except OSError:
        _logger.warning("could not write the latest-run status file")


def cmd_status(lay: Layout, clock: Callable[[], datetime], args: argparse.Namespace) -> int:
    """Report counters and the latest run. Makes no request, takes no lock, writes nothing."""
    now = clock()
    report: dict[str, Any] = {"status": "report", "now_utc": _iso(now), "monthly_budget": args.monthly_budget}
    try:
        rows = read_manifest(lay.manifest)
        calls_files, quota_files = budget.discover_external_files(lay.search_roots)
        own = budget.read_own_usage(lay.counter, budget.month_key(now))
        state = pooled_state(lay, calls_files, quota_files, rows, now)
    except (budget.BudgetUnreadableError, ManifestError) as exc:
        report.update(status="unreadable", error=str(exc))
        print(json.dumps(report, sort_keys=True))
        return EXIT_FAIL_CLOSED
    ok_rows = [r for r in rows if r.get("kind") == "fetch" and r.get("outcome") == "ok"]
    newest_ok = max((_parse(r.get("fetched_at_utc"), "fetched_at_utc") for r in ok_rows), default=None)
    runs = [r for r in rows if r.get("kind") == "run"]
    latest_run = max(runs, key=lambda r: str(r.get("finished_at_utc")), default=None)
    cooldown: Any = None
    if lay.cooldown.exists():
        try:
            cooldown = json.loads(lay.cooldown.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cooldown = "unreadable"
    report.update(
        month=state["month"],
        snapshot_attempts_month=own.attempts,
        other_cfbd_calls_month=state["other_cfbd_calls"],
        pooled_attempts_month=state["pooled_attempts"],
        budget_left=args.monthly_budget - state["pooled_attempts"],
        server_remaining=state["server_remaining"],
        newest_ok_fetch_utc=_iso(newest_ok) if newest_ok else None,
        newest_ok_fetch_age_hours=round((now - newest_ok).total_seconds() / 3600, 2) if newest_ok else None,
        latest_run=latest_run,
        cooldown=cooldown,
        note="pooled count is a floor: CBBD calls are visible only through server_remaining",
    )
    print(json.dumps(report, sort_keys=True, default=str))
    return EXIT_OK


# -- command line ------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cfbd_snapshot_priors", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command")
    for name in ("run", "status"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--monthly-budget", type=int, default=DEFAULT_MONTHLY_BUDGET)
        cmd.add_argument("--quota-floor", type=int, default=DEFAULT_QUOTA_FLOOR)
        cmd.add_argument("--max-calls-per-run", type=int, default=DEFAULT_MAX_CALLS_PER_RUN)
        cmd.add_argument("--refresh-after-hours", type=float, default=DEFAULT_REFRESH_AFTER_HOURS)
        cmd.add_argument("--seasons", type=int, nargs="+", default=None)
        cmd.add_argument(
            "--cache-search-root",
            type=Path,
            action="append",
            default=[],
            help="extra root to scan for _calls.jsonl",
        )
    sub.add_parser("check-key")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    paths: RuntimePaths | None = None,
    http_client: httpx.Client | None = None,
    environ: Mapping[str, str] | None = None,
    clock: Callable[[], datetime] | None = None,
) -> int:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    tokens = list(sys.argv[1:] if argv is None else argv)
    if not tokens or tokens[0].startswith("-"):
        tokens.insert(0, "run")  # run is the default command
    args = build_parser().parse_args(tokens)
    env: Mapping[str, str] = os.environ if environ is None else environ
    now_fn = clock or (lambda: datetime.now(UTC))
    key = (env.get(cfbd.CFBD_API_KEY_ENV) or "").strip()

    if args.command == "check-key":
        print(json.dumps({"env_var": cfbd.CFBD_API_KEY_ENV, "key_present": bool(key)}))
        return EXIT_OK if key else EXIT_FAIL_CLOSED

    try:
        runtime = paths if paths is not None else resolve_runtime_paths()
    except (RuntimeError, OSError) as exc:
        print(f"cfbd_snapshot_priors: {exc}", file=sys.stderr)
        return EXIT_FAIL_CLOSED
    lay = layout_for(runtime, args.cache_search_root)

    if args.command == "status":
        return cmd_status(lay, now_fn, args)

    run_id = env.get("RUN_SUPERVISOR_RUN_ID") or uuid.uuid4().hex
    started_at = now_fn()
    if not key:
        # Zero requests, zero counter and manifest writes. The status file is the only trace a hidden
        # scheduled run can leave, and a missing key is the likeliest first-run failure.
        message = (
            f"{cfbd.CFBD_API_KEY_ENV} is not set in the process environment. This job never reads the .env file. "
            f"See {RUNBOOK}."
        )
        print(f"cfbd_snapshot_priors: {message}", file=sys.stderr)
        _finish(
            lay,
            None,
            run_id=run_id,
            started_at=started_at,
            clock=now_fn,
            result=RunResult(EXIT_FAIL_CLOSED, "API_KEY_MISSING", message),
        )
        return EXIT_FAIL_CLOSED

    handle = acquire_lock(lay.lock)
    if handle is None:
        print(json.dumps({"status": "refused", "reason": "LOCK_BUSY", "exit_code": EXIT_LOCK_BUSY}))
        return EXIT_LOCK_BUSY
    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS)
    rows: list[dict[str, Any]] | None = None
    result = RunResult(EXIT_OK, "COMPLETED")
    try:
        try:
            rows = read_manifest(lay.manifest)
            run_job(args, lay, key, client, now_fn, run_id, rows, result)
        except Stop as stop:
            result.exit_code, result.reason, result.detail = stop.exit_code, stop.reason, stop.detail
        except (budget.BudgetUnreadableError, ManifestError) as exc:
            result.exit_code, result.reason, result.detail = (
                EXIT_FAIL_CLOSED,
                "COUNTER_OR_MANIFEST_UNREADABLE",
                str(exc),
            )
        _finish(lay, rows, run_id=run_id, started_at=started_at, clock=now_fn, result=result)
    finally:
        if owns_client:
            client.close()
        release_lock(handle)
    print(
        json.dumps(
            {
                "status": "ok" if result.exit_code == EXIT_OK else "stopped",
                "exit_code": result.exit_code,
                "reason": result.reason,
                "detail": result.detail,
                "attempts_this_run": result.attempts,
                "ok_fetches": result.ok_fetches,
            },
            sort_keys=True,
        )
    )
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
