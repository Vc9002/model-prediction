"""Shared plumbing for the NCAAB data-sources-2 capture (quick 261128-ncaab-data2). Research only.

Polite fetcher (one request in flight, delay between calls, exponential backoff on 429/5xx, Retry-After honoured, hard
per-run request cap), an append-only keyed JSONL store (re-running adds nothing), a skip log, and a read-only event
index built from the archived scoreboard (ids, start times and team ids only: no score field is ever read here).
Nothing in this package touches src/, config, ledgers or served state.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

REPO = Path(__file__).resolve().parents[3]
OUT_DIR = REPO / "data" / "research" / "ncaab_market" / "new2_261128"  # gitignored (data/research/)
MARKET_DIR = REPO / "data" / "research" / "ncaab_market"
SCOREBOARD = MARKET_DIR / "scoreboard.jsonl"
ESPN_LINES = MARKET_DIR / "espn_lines.jsonl"
TEAMS_FILE = (
    MARKET_DIR / "new_261128" / "teams.jsonl"
)  # D1 team list captured by the earlier session (read only)
SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball"
USER_AGENT = "Mozilla/5.0 (research-capture; ncaab-data2-261128)"  # generic: no contact details, no secrets
HARD_CAP_REQUESTS = 4000  # per source per run; the CLI refuses a higher value
DEFAULT_DELAY_S = 0.3
MAX_ATTEMPTS = 5
SKIPS_FILE = "skips.jsonl"
RUNS_FILE = "run_log.jsonl"

_logger = logging.getLogger("ncaab_data2")


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class BudgetExhausted(RuntimeError):
    """The per-run request cap was reached; progress already written is kept and the run is resumable."""


class Fetcher:
    """Sequential GETs with delay, backoff and a hard cap. `get_json` returns None on a non-retryable failure."""

    def __init__(
        self,
        max_requests: int = HARD_CAP_REQUESTS,
        delay_s: float = DEFAULT_DELAY_S,
        client: httpx.Client | None = None,
        sleep=time.sleep,
    ) -> None:
        if max_requests > HARD_CAP_REQUESTS:
            raise ValueError(f"max_requests {max_requests} exceeds the hard cap {HARD_CAP_REQUESTS}")
        self.max_requests = max_requests
        self.delay_s = max(delay_s, 0.0)
        self.requests = 0
        self.status_counts: dict[str, int] = {}
        self.retries = 0
        self.saw_429 = False
        self.max_retry_after_s: float | None = None
        self._sleep = sleep
        self._client = client or httpx.Client(
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"}, timeout=30.0
        )
        self._last = 0.0

    def close(self) -> None:
        self._client.close()

    def _count(self, key: str) -> None:
        self.status_counts[key] = self.status_counts.get(key, 0) + 1

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any | None:
        """Return parsed JSON or None. Every HTTP attempt counts against the cap."""
        for attempt in range(MAX_ATTEMPTS):
            if self.requests >= self.max_requests:
                raise BudgetExhausted(f"request cap {self.max_requests} reached")
            wait = self.delay_s - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
            self.requests += 1
            self._last = time.monotonic()
            backoff = min(60.0, 2.0 * (2**attempt))
            try:
                resp = self._client.get(url, params=params)
            except httpx.HTTPError as exc:
                self._count("error:" + type(exc).__name__)
                self.retries += 1
                self._sleep(backoff)
                continue
            self._count(str(resp.status_code))
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError:
                    return None  # odd body: caller logs a skip, never guesses
            if resp.status_code == 429 or resp.status_code >= 500:
                if resp.status_code == 429:
                    self.saw_429 = True
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    try:
                        backoff = max(backoff, min(300.0, float(retry_after)))
                        self.max_retry_after_s = max(self.max_retry_after_s or 0.0, float(retry_after))
                    except ValueError:
                        pass
                self.retries += 1
                self._sleep(backoff)
                continue
            return None  # 4xx other than 429: not retryable
        return None


class JsonlStore:
    """Append-only JSONL keyed by a `_key` field. Loading the key set streams the file (no records held)."""

    def __init__(self, name: str, out_dir: Path | None = None) -> None:
        self.path = (out_dir or OUT_DIR) / name
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._keys: set[str] | None = None

    def key_set(self) -> set[str]:
        if self._keys is None:
            self._keys = {rec["_key"] for rec in self.iter_records() if "_key" in rec}
        return self._keys

    def iter_records(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except ValueError:
                    _logger.warning("skipping unparsable line in %s", self.path.name)

    def append(self, key: str, record: dict[str, Any]) -> bool:
        """Append unless the key is already stored. Returns True if a row was written."""
        if key in self.key_set():
            return False
        rec = {"_key": key, **record}
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
        self.key_set().add(key)
        return True


def log_skip(module: str, key: str, reason: str, url: str | None = None, out_dir: Path | None = None) -> None:
    JsonlStore(SKIPS_FILE, out_dir).append(
        f"{module}|{key}|{reason}",
        {"module": module, "item": key, "reason": reason, "url": url, "observed_at_utc": utc_now_iso()},
    )
    _logger.warning("skip %s %s: %s", module, key, reason)


def log_run(command: str, fetcher: Fetcher, extra: dict[str, Any], out_dir: Path | None = None) -> None:
    """One row per invocation: request count against the cap, status mix, retry behaviour."""
    JsonlStore(RUNS_FILE, out_dir).append(
        f"{command}|{utc_now_iso()}|{fetcher.requests}",
        {
            "command": command,
            "finished_at_utc": utc_now_iso(),
            "requests": fetcher.requests,
            "max_requests": fetcher.max_requests,
            "status_counts": fetcher.status_counts,
            "retries": fetcher.retries,
            "saw_429": fetcher.saw_429,
            "max_retry_after_s": fetcher.max_retry_after_s,
            "delay_s": fetcher.delay_s,
            **extra,
        },
    )


def ref_id(ref: str | None, marker: str) -> str | None:
    """Id that follows `/marker/` in an ESPN core `$ref` URL (team ids in predictor rows)."""
    if not ref or f"/{marker}/" not in ref:
        return None
    tail = ref.split(f"/{marker}/", 1)[1]
    ident = tail.split("?", 1)[0].split("/", 1)[0]
    return ident or None


def d1_team_ids(path: Path | None = None) -> set[str]:
    """D1 team ids from the earlier capture. Fails closed (raises) when the list is missing or implausibly small."""
    p = path or TEAMS_FILE
    if not p.exists():
        raise FileNotFoundError(f"D1 team list missing: {p}")
    ids = set()
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                ids.add(str(rec["team_id"]))
    if len(ids) < 300:
        raise ValueError(f"D1 team list too small ({len(ids)}): {p}")
    return ids


# Fields read from the scoreboard rows. Scores and box stats exist in the same rows and are deliberately NOT listed.
INDEX_FIELDS = (
    "event_id",
    "season_year",
    "start_utc",
    "home_team_id",
    "away_team_id",
    "neutral",
    "state",
    "status_name",
    "competition_type",
)


def iter_event_index(
    seasons: set[int] | None = None, scoreboard: Path | None = None, d1: set[str] | None = None
) -> Iterator[dict[str, Any]]:
    """Yield id/time/team fields of D1-vs-D1 events from the archived scoreboard (streamed, no scores read)."""
    path = scoreboard or SCOREBOARD
    d1_ids = d1 if d1 is not None else d1_team_ids()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            for ev in row.get("events", []):
                if seasons is not None and ev.get("season_year") not in seasons:
                    continue
                rec = {k: ev.get(k) for k in INDEX_FIELDS}
                rec["game_date_et"] = row.get("date")
                if str(rec["home_team_id"]) in d1_ids and str(rec["away_team_id"]) in d1_ids:
                    yield rec


def lined_event_ids(path: Path | None = None) -> set[str]:
    """Event ids that have a resolved closing spread in the earlier ESPN-lines capture (selected block only)."""
    out: set[str] = set()
    with (path or ESPN_LINES).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            sel = rec.get("selected") or {}
            if sel.get("home_spread_line") is not None:
                out.add(str(rec["event_id"]))
    return out
