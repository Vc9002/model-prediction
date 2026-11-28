"""Shared plumbing for the NCAAB new-data capture (quick 261128-ncaab-newdata). Research only.

Polite fetcher (one request at a time, delay between calls, exponential backoff on 429/5xx, Retry-After honoured,
hard request cap per run), an append-only keyed JSONL store (re-running adds nothing), and a skip log so an empty or
odd payload is recorded and never guessed. Nothing here touches src/, config, ledgers or served state.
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
OUT_DIR = REPO / "data" / "research" / "ncaab_market" / "new_261128"
SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball"
USER_AGENT = "Mozilla/5.0 (research-capture; ncaab-newdata-261128)"  # generic: no contact details, no secrets
DEFAULT_MAX_REQUESTS = 6000  # per run (one process invocation)
DEFAULT_DELAY_S = 0.3  # between calls; one request in flight at a time (limit is 2 concurrent)
MAX_ATTEMPTS = 5
SKIPS_FILE = "skips.jsonl"
RUNS_FILE = "run_log.jsonl"

_logger = logging.getLogger("ncaab_newdata")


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
        max_requests: int = DEFAULT_MAX_REQUESTS,
        delay_s: float = DEFAULT_DELAY_S,
        client: httpx.Client | None = None,
        sleep=time.sleep,
    ) -> None:
        self.max_requests = max_requests
        self.delay_s = delay_s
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

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> tuple[Any, bytes] | None:
        """Return (parsed_json, raw_bytes) or None. Every HTTP attempt counts against the cap."""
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
                    return resp.json(), resp.content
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
    """Record an empty/odd/failed payload. Keyed so a re-run does not duplicate the same skip."""
    JsonlStore(SKIPS_FILE, out_dir).append(
        f"{module}|{key}|{reason}",
        {"module": module, "item": key, "reason": reason, "url": url, "observed_at_utc": utc_now_iso()},
    )
    _logger.warning("skip %s %s: %s", module, key, reason)


def log_run(command: str, fetcher: Fetcher, extra: dict[str, Any], out_dir: Path | None = None) -> None:
    """One row per invocation: request count against the cap, status mix, retry behaviour."""
    store = JsonlStore(RUNS_FILE, out_dir)
    store.append(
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
    """Pull the id that follows `/marker/` in an ESPN core `$ref` URL (team ids in poll rows, athlete teams)."""
    if not ref or f"/{marker}/" not in ref:
        return None
    tail = ref.split(f"/{marker}/", 1)[1]
    ident = tail.split("?", 1)[0].split("/", 1)[0]
    return ident or None
