"""Dashboard common module (extracted from dashboard_server.py, DD-5).

Part of the dashboard_server.py -> dashboard/ package split. See MASTER.md
DD-5 and dashboard/__init__.py for the re-export shim that keeps the old
`dashboard_server` import path and test-suite symbol references working.
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

from model_prediction.runtime_paths import load_dotenv_into_environ

try:
    from openpyxl import load_workbook
except ImportError:  # pragma: no cover
    load_workbook = None  # type: ignore[assignment]

# ── SECTION: Paths & Constants ───────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[3]
DASHBOARD_PORT = 8765

# Load .env file so subprocess CLI commands inherit Polymarket keys
_ENV_PATH = ROOT / ".env"
load_dotenv_into_environ(_ENV_PATH)

DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs" / "latest"
# Main/Flat split from one shared file per tier into one file per sport,
# 2026-08-03 (see model_prediction.main_ledgers for the real module this
# mirrors -- duplicated here as a plain tuple rather than importing that
# module at load time, matching this file's existing pattern of keeping
# model_prediction imports lazy/local to the functions that need them).
_MAIN_LEDGER_SPORTS = (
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
DASH_DIR = ROOT / "dashboard"
PID_FILE = DASH_DIR / "server.pid"
LOG_FILE = DASH_DIR / "server.log"
JOBS_FILE = DASH_DIR / "jobs.json"
ARCHIVE_FILE = DASH_DIR / "archive.json"
ORDERS_FILE = DASH_DIR / "orders.json"
PORTFOLIO_HISTORY_FILE = DASH_DIR / "portfolio_history.json"
CONFIG_FILE = ROOT / "config" / "model.yaml"
FEATURE_REGISTRY_FILE = ROOT / "config" / "tested_features.json"


def _log(message: str) -> None:
    try:
        DASH_DIR.mkdir(exist_ok=True)
        stamp = datetime.now(UTC).isoformat()[:19]
        with LOG_FILE.open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp} {message}\n")
    except OSError:
        pass


# EASTERN and SPORTS defined here for self-contained startup, but the canonical
# source of truth is src/model_prediction/domain.py (League enum, EASTERN zone).
# Keep these in sync with domain.py.
EASTERN = ZoneInfo("America/New_York")
SPORTS = (
    "mlb",
    "nba",
    "wnba",
    "nfl",
    "ncaaf",
    "soccer",
    "tennis",
    "lol",
    "cs2",
    "dota2",
    "valorant",
    "rainbow_six",
    "kbo",
    "npb",
    "hockey",
    "darts",
    "ncaab",
    "euroleague",
    "nbl",
    "wncaab",
)
GATEWAY = "https://gateway.polymarket.us"

_CACHE: dict[str, tuple[float, object]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_BUILD_LOCKS: dict[str, threading.RLock] = {}
_CONFIG_LOCK = threading.Lock()
_ACTION_LOCK = threading.Lock()
_LAST_ACTION: dict[str, object] = {}
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()


_RUNNER: list[str] | None = None
_ORDER_PREVIEWS: dict[str, dict] = {}
_ORDER_LOCK = threading.Lock()
_MARKET_QUESTION_CACHE: dict[str, str | None] = {}
_MARKET_QUESTION_LOCK = threading.Lock()

# Real gap fixed 2026-08-02: this dashboard has real order-execution
# capability (POST /api/order/submit shells out to `execute --execute`) but
# previously had no authentication at all -- only an Origin/Host CSRF check
# (blocks a malicious webpage tricking the browser) and a client-supplied
# confirm:true flag (not a credential; any caller can set it). Neither stops
# a different local process or user account on the same machine from
# curling the API directly and placing a real order. Generated fresh per
# process start (a restart naturally invalidates any leaked/old token); the
# served dashboard.html gets it injected server-side (see do_GET) and
# attaches it to every POST automatically, so the browser UI keeps working
# with no manual step -- only a caller who never loaded the real page (or
# is on a different machine, blocked by the 127.0.0.1 bind regardless)
# lacks it.
_DASHBOARD_TOKEN = secrets.token_urlsafe(32)


def _inject_dashboard_token(html: bytes) -> bytes:
    """Embed the session token and a fetch wrapper that auto-attaches it to
    every POST, so the served UI keeps working with no manual step. Falls
    back to serving the page unmodified (POSTs then need the token supplied
    some other way) if the expected <script> opening isn't found, rather
    than raising and breaking the whole page load over a missing feature."""
    # Accept both LF and CRLF line endings (CRLF on Windows from text-mode writes)
    marker_lf = b'<script>\n"use strict";'
    marker_crlf = b'<script>\r\n"use strict";'
    marker = marker_crlf if marker_crlf in html else marker_lf
    nl = b"\r\n" if marker is marker_crlf else b"\n"
    injected = (
        b"<script>"
        + nl
        + b'"use strict";'
        + nl
        + b"window._DASHBOARD_TOKEN=window.__DASH_TOKEN__="
        + json.dumps(_DASHBOARD_TOKEN).encode()
        + b";"
        + nl
        + b"const __nativeFetch__=window.fetch.bind(window);"
        + nl
        + b"window.fetch=(input,init)=>{"
        + nl
        + b'  if(init&&init.method==="POST"){'
        + nl
        + b"    init={...init,headers:{...(init.headers||{}),'X-Dashboard-Token':window.__DASH_TOKEN__}};"
        + nl
        + b"  }"
        + nl
        + b"  return __nativeFetch__(input,init);"
        + nl
        + b"};"
    )
    if marker not in html:
        return html
    return html.replace(marker, injected, 1)


def _resolve_runner() -> list[str]:
    """Find a Python that can actually import model_prediction.

    The dashboard is often started with the system python3, while the package
    lives in the project's .venv — so try the venv first, then whatever is
    running this server, then a `model-prediction` executable on PATH.
    """
    global _RUNNER
    if _RUNNER is not None:
        return _RUNNER
    candidates = [
        str(ROOT / ".venv" / "bin" / "python"),
        str(ROOT / ".venv" / "Scripts" / "python.exe"),  # windows
        sys.executable,
    ]
    for python in candidates:
        if not Path(python).exists():
            continue
        try:
            probe = subprocess.run(
                [python, "-c", "import model_prediction"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                env=_runner_env(),
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue  # e.g. a venv built on another OS/architecture
        if probe.returncode == 0:
            _RUNNER = [python, "-m", "model_prediction.cli"]
            return _RUNNER
    import shutil

    binary = shutil.which("model-prediction")
    if binary:
        _RUNNER = [binary]
        return _RUNNER
    raise RuntimeError(
        "no Python environment with model_prediction installed was found. "
        "Create it with: python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'"
    )


def _runner_env() -> dict[str, str]:
    import os

    env = dict(os.environ)
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if not env.get("MODEL_PREDICTION_RUNTIME_ROOT"):
        env["MODEL_PREDICTION_RUNTIME_ROOT"] = str(ROOT / "data")
    return env


# ── SECTION: Cache Layer ────────────────────────────────────────────


# Server-process-only behaviour, switched on by dashboard_server.main() so the
# test suite keeps the strict "expired => rebuild synchronously" semantics.
#   _SWR["on"]      stale-while-revalidate: serve an expired entry immediately and
#                   refresh it in the background instead of blocking the request.
#   _TTL_OVERRIDE   keys owned by the cache warmer; it rebuilds them when the
#                   source files change, so requests treat them as fresh for longer.
_SWR: dict[str, bool] = {"on": False}
# True from startup (serving the on-disk snapshot) until every warmed key has been
# rebuilt once; routes advertise it as X-Data-Warming so the page can say so.
_WARMING: dict[str, bool] = {"on": False}
_TTL_OVERRIDE: dict[str, float] = {}
_REFRESHING: set[str] = set()

# Viewer activity. The cache warmer rebuilds on a clock (300 s for the live-quote
# views, 1800 s for the rest) even when nobody has the dashboard open, which was
# the largest idle CPU cost on this host. Age-only rebuilds now pause once no
# viewer request has arrived for VIEW_IDLE_SECONDS; a change in the watched
# source files still rebuilds. "wake" counts idle -> active transitions so the
# warmers (which poll every 30 s) can react at once to the first request.
VIEW_IDLE_SECONDS = 900.0
# Views that carry quote.fresh / game-started / buy_ready computed at build time.
# After an idle spell they must not be served from a stale cache, so the first
# request after the wake rebuilds them synchronously instead of showing an old
# BUY-ready flag (see _cached).
LIVE_QUOTE_KEYS = frozenset({"picks", "flat-picks", "status"})
_VIEW: dict[str, float] = {"last": 0.0, "wake": 0.0, "woke_at": 0.0}


def _note_view() -> None:
    """Record a real viewer request (not a health ping)."""
    now = time.monotonic()
    with _CACHE_LOCK:
        was_idle = _viewers_idle(now)
        _VIEW["last"] = now
        if was_idle:
            _VIEW["wake"] += 1
            _VIEW["woke_at"] = now


def _viewers_idle(now: float | None = None) -> bool:
    last = _VIEW["last"]
    return last <= 0.0 or (time.monotonic() if now is None else now) - last > VIEW_IDLE_SECONDS


def _refresh_in_background(key: str, ttl: float, builder) -> None:
    if _WARMING.get("on"):
        return
    with _CACHE_LOCK:
        if key in _REFRESHING:
            return
        _REFRESHING.add(key)

    def _run():
        try:
            _cache_rebuild(key, builder)
        except Exception as exc:  # noqa: BLE001
            _log(f"background refresh: {key} failed (non-fatal): {exc!r}")
        finally:
            with _CACHE_LOCK:
                _REFRESHING.discard(key)

    threading.Thread(target=_run, daemon=True, name=f"swr-{key[:24]}").start()


def _cache_rebuild(key: str, builder):
    """Unconditionally rebuild `key` (single-flight per key) and store it."""
    with _CACHE_LOCK:
        build_lock = _CACHE_BUILD_LOCKS.setdefault(key, threading.RLock())
    with build_lock:
        value = builder()
        with _CACHE_LOCK:
            _CACHE[key] = (time.monotonic(), value)
        return value


_SNAPSHOT_FILE = DASH_DIR / "cache_snapshot.pkl"
_SNAPSHOT_LOCK = threading.Lock()


def _cache_snapshot_save(keys) -> None:
    """Persist warmed entries so the next start serves them instantly (as stale)."""
    import pickle

    with _SNAPSHOT_LOCK:
        now_m, now_w = time.monotonic(), time.time()
        with _CACHE_LOCK:
            payload = {k: (now_w - (now_m - _CACHE[k][0]), _CACHE[k][1]) for k in keys if k in _CACHE}
        tmp = _SNAPSHOT_FILE.with_suffix(f".{os.getpid()}_{threading.get_ident()}.tmp")
        try:
            # Streamed to the file: pickle.dumps first built the whole snapshot (tens of MB) as one
            # bytes object next to the pickler's own buffers, on every one of the warmers' saves.
            # The bytes written are the same.
            with tmp.open("wb") as handle:
                pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            for attempt in range(5):
                try:
                    os.replace(tmp, _SNAPSHOT_FILE)
                    break
                except (PermissionError, OSError):
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


def _cache_snapshot_load() -> int:
    import pickle

    try:
        # Read through the file, not read_bytes() + loads(): the latter holds the whole file
        # (tens of MB) beside the objects it is turned into.
        with _SNAPSHOT_FILE.open("rb") as handle:
            payload = pickle.load(handle)
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ValueError):
        return 0
    now_m, now_w = time.monotonic(), time.time()
    with _CACHE_LOCK:
        for key, (saved_at, value) in payload.items():
            _CACHE.setdefault(key, (now_m - (now_w - saved_at), value))
    return len(payload)


def _cached(key: str, ttl: float, builder):
    now = time.monotonic()
    if _SWR["on"]:
        ttl = max(ttl, _TTL_OVERRIDE.get(key, 0))
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
        serve_stale = bool(hit) and _SWR["on"]
        # An expired live-quote entry built before the viewers came back from an idle
        # spell (the warmer had paused) is rebuilt before answering rather than
        # served with an old buy_ready / quote.fresh. While the startup snapshot is
        # still being replaced the page already shows the "warming" banner, so
        # stale is served then, as before.
        if serve_stale and key in LIVE_QUOTE_KEYS and not _WARMING.get("on") and hit[0] < _VIEW["woke_at"]:
            serve_stale = False
        if not serve_stale:
            build_lock = _CACHE_BUILD_LOCKS.setdefault(key, threading.RLock())
    if serve_stale and hit is not None:
        _refresh_in_background(key, ttl, builder)
        return hit[1]
    # Collapse simultaneous misses for the same endpoint. Separate keys stay
    # independent; a slow report must not hold the global cache lock.
    with build_lock:
        with _CACHE_LOCK:
            hit = _CACHE.get(key)
            if hit and time.monotonic() - hit[0] < ttl:
                return hit[1]
            # Tell the warmer a build is in flight, as the background refresh does,
            # so a wake does not queue a second identical build behind this one.
            claimed = key not in _REFRESHING
            _REFRESHING.add(key)
        try:
            value = builder()
            with _CACHE_LOCK:
                _CACHE[key] = (time.monotonic(), value)
            return value
        finally:
            if claimed:
                with _CACHE_LOCK:
                    _REFRESHING.discard(key)


# ---------------------------------------------------------------------------
# Readers (all read-only)
# ---------------------------------------------------------------------------


# path -> ((mtime_ns, size, inode), newlines counted, the last bytes counted)
_LINE_COUNTS: dict[Path, tuple[tuple[int, int, int], int, bytes]] = {}
_LINE_COUNTS_LOCK = threading.Lock()
_LINE_COUNT_CHUNK = 1 << 20
_LINE_COUNT_SEAM = 64


def _count_lines(path: Path) -> int:
    """Lines in ``path``, reading only what the last count has not seen.

    Every status rebuild counts the 1.3 GB audit log. An unchanged file is not read again; a grown one is
    read from its old end, once the bytes just before that point are still the ones counted then (audit
    events and snapshots carry ids and times, so a rewritten file does not match and is counted whole).
    """
    try:
        stat = path.stat()
    except FileNotFoundError:
        return 0
    signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
    with _LINE_COUNTS_LOCK:
        known = _LINE_COUNTS.get(path)
    if known is not None and known[0] == signature:
        newlines, seam = known[1], known[2]
    else:
        newlines, seam = 0, b""
        with path.open("rb") as handle:
            position = 0
            if known is not None and known[0][2] == stat.st_ino and known[0][1] < stat.st_size:
                handle.seek(known[0][1] - len(known[2]))
                if handle.read(len(known[2])) == known[2]:
                    position, newlines, seam = known[0][1], known[1], known[2]
            handle.seek(position)
            while position < stat.st_size:
                chunk = handle.read(min(_LINE_COUNT_CHUNK, stat.st_size - position))
                if not chunk:
                    break
                position += len(chunk)
                newlines += chunk.count(b"\n")
                seam = (seam + chunk[-_LINE_COUNT_SEAM:])[-_LINE_COUNT_SEAM:]
        with _LINE_COUNTS_LOCK:
            _LINE_COUNTS[path] = (signature, newlines, seam)
    return newlines + (1 if seam and not seam.endswith(b"\n") else 0)


def _last_line(path: Path) -> str | None:
    """The last line of ``path`` that is not blank, read from the end."""
    if not path.exists():
        return None
    with path.open("rb") as handle:
        position = handle.seek(0, os.SEEK_END)
        tail = b""
        while position > 0:
            step = min(65536, position)
            position -= step
            handle.seek(position)
            tail = handle.read(step) + tail
            body = tail.rstrip()
            cut = body.rfind(b"\n")
            if body and (cut >= 0 or position == 0):
                return body[cut + 1 :].decode("utf-8")
    return None


_JSON_FILE_CACHE: dict[Path, tuple[float, object]] = {}
_JSON_FILE_CACHE_LOCK = threading.Lock()


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    with _JSON_FILE_CACHE_LOCK:
        cached = _JSON_FILE_CACHE.get(path)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    with _JSON_FILE_CACHE_LOCK:
        _JSON_FILE_CACHE[path] = (mtime, data)
    return data


_runtime_paths_cache: list = []


def _runtime_paths():
    """Resolve RuntimePaths once and cache it -- never per-request."""
    if not _runtime_paths_cache:
        from model_prediction.runtime_paths import RuntimePaths

        _runtime_paths_cache.append(RuntimePaths.resolve(repo_root=ROOT, require_external_runtime=True))
    return _runtime_paths_cache[0]


def rebuild_view(name: str) -> dict:
    """Return one isolated rebuild projection without importing writer classes."""
    from dashboard.rebuild_status import read_rebuild_view

    try:
        paths = _runtime_paths()
    except RuntimeError:
        # Env-less contexts (CI smoke, dev without the launchd env) get
        # the read-only view's own repo-local fallback. The rebuild view
        # never writes, so there is no split-brain risk here.
        paths = None
    return read_rebuild_view(name, ROOT, paths=paths)


_UNIT_VALUE_CACHE: tuple[float, float] | None = None
_UNIT_VALUE_LOCK = threading.Lock()


def _unit_value_usd() -> float:
    global _UNIT_VALUE_CACHE
    try:
        mtime = CONFIG_FILE.stat().st_mtime
    except OSError:
        return 7.5
    with _UNIT_VALUE_LOCK:
        if _UNIT_VALUE_CACHE is not None and _UNIT_VALUE_CACHE[0] == mtime:
            return _UNIT_VALUE_CACHE[1]
    try:
        payload = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8")) or {}
        value = float((payload.get("bankroll") or {}).get("unit_value_usd", 7.5))
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        value = 7.5
    final_val = value if value > 0 else 7.5
    with _UNIT_VALUE_LOCK:
        _UNIT_VALUE_CACHE = (mtime, final_val)
    return final_val


def _set_unit_value_usd(raw_value: Any) -> dict:
    """Atomically persist the one-unit dollar value used by UI and execution."""
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as error:
        raise ValueError("1U must be a dollar amount") from error
    if not math.isfinite(value) or not 0.01 <= value <= 100_000:
        raise ValueError("1U must be between $0.01 and $100,000.00")

    with _CONFIG_LOCK:
        original = CONFIG_FILE.read_text(encoding="utf-8")
        previous = _unit_value_usd()
        updated, count = re.subn(
            r"(?m)^(\s+unit_value_usd:\s*).*$",
            rf"\g<1>{value:.2f}",
            original,
        )
        if count != 1:
            raise RuntimeError("expected exactly one bankroll.unit_value_usd setting")
        parsed = yaml.safe_load(updated) or {}
        persisted = float((parsed.get("bankroll") or {}).get("unit_value_usd") or 0.0)
        if not math.isclose(persisted, value, rel_tol=0, abs_tol=0.000001):
            raise RuntimeError("unit value failed configuration validation")

        temporary = CONFIG_FILE.with_name(f".{CONFIG_FILE.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                handle.write(updated)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, CONFIG_FILE.stat().st_mode)
            os.replace(temporary, CONFIG_FILE)
        finally:
            temporary.unlink(missing_ok=True)

    try:
        from model_prediction.audit import AuditLog

        AuditLog(DATA / "events.jsonl").append(
            "unit_value_updated",
            "bankroll.unit_value_usd",
            {"previous_usd": previous, "unit_value_usd": value, "source": "dashboard"},
        )
    except (ImportError, OSError, ValueError) as error:
        _log(f"unit value updated but audit append failed: {error}")
    with _CACHE_LOCK:
        _CACHE.clear()
    return {
        "status": "ok",
        "previous_unit_value_usd": previous,
        "unit_value_usd": value,
        "note": "Applies to future dollar displays and order sizing; historical units are unchanged.",
    }


_CONFIG_PAYLOAD_CACHE: tuple[float, dict] | None = None
_CONFIG_PAYLOAD_LOCK = threading.Lock()


def _config_payload() -> dict:
    global _CONFIG_PAYLOAD_CACHE
    try:
        mtime = CONFIG_FILE.stat().st_mtime
    except OSError:
        return {}
    with _CONFIG_PAYLOAD_LOCK:
        if _CONFIG_PAYLOAD_CACHE is not None and _CONFIG_PAYLOAD_CACHE[0] == mtime:
            return _CONFIG_PAYLOAD_CACHE[1]
    try:
        payload = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        payload = {}
    final_payload = payload if isinstance(payload, dict) else {}
    with _CONFIG_PAYLOAD_LOCK:
        _CONFIG_PAYLOAD_CACHE = (mtime, final_payload)
    return final_payload


_BANNED_NAMES_CACHE: tuple[float, float, set[str]] | None = None
_BANNED_NAMES_LOCK = threading.Lock()


def _banned_team_names() -> set[str]:
    global _BANNED_NAMES_CACHE
    teams_file = DATA / "entities" / "teams.json"
    mtime_cfg = CONFIG_FILE.stat().st_mtime if CONFIG_FILE.exists() else 0.0
    mtime_teams = teams_file.stat().st_mtime if teams_file.exists() else 0.0
    with _BANNED_NAMES_LOCK:
        if (
            _BANNED_NAMES_CACHE is not None
            and _BANNED_NAMES_CACHE[0] == mtime_cfg
            and _BANNED_NAMES_CACHE[1] == mtime_teams
        ):
            return _BANNED_NAMES_CACHE[2]

    config = _config_payload()
    configured = (config.get("team_ban_list") or {}).get("teams") or {}
    banned_ids = {
        str(item.get("canonical_team_id") or "")
        for values in configured.values()
        for item in (values or [])
        if isinstance(item, dict)
    }
    registry = _read_json(teams_file) or {}
    entries = registry.get("teams") if isinstance(registry, dict) else registry
    banned_names: set[str] = set()
    for entry in entries or []:
        if str(entry.get("canonical_team_id") or "") not in banned_ids:
            continue
        banned_names.add(str(entry.get("canonical_name") or "").strip().casefold())
        for alias in entry.get("aliases") or []:
            if isinstance(alias, dict):
                banned_names.add(str(alias.get("source_name") or "").strip().casefold())
            else:
                banned_names.add(str(alias or "").strip().casefold())

    with _BANNED_NAMES_LOCK:
        _BANNED_NAMES_CACHE = (mtime_cfg, mtime_teams, banned_names)
    return banned_names


def _row_has_banned_team(row: dict) -> bool:
    banned = _banned_team_names()
    if not banned:
        return False
    return any(str(row.get(key) or "").strip().casefold() in banned for key in ("away_team", "home_team"))


def _manual_research_eligibility(row: dict) -> tuple[bool, str]:
    config = _config_payload()
    execution = config.get("execution") or {}
    if not execution.get("allow_manual_research_orders", False):
        return False, "manual research orders are disabled"
    league = str(row.get("league") or "").upper()
    model_cfg = config.get("models", {}).get(league, {}) or {}
    active_version = model_cfg.get("active_production_version") or model_cfg.get("active_research_version")
    if execution.get("manual_research_require_active_model", True) and (
        not active_version or row.get("model_version") != active_version
    ):
        return False, "pick is not from the active production model"
    edge = _number(row.get("model_probability")) - _number(row.get("market_implied_probability"))
    if execution.get("manual_research_require_positive_edge", True) and edge <= 0:
        return False, "model has no positive edge at the logged market price"
    if _row_has_banned_team(row):
        return False, "a team in this matchup is permanently banned"
    return True, "manual active-model order"


_PICKS_CACHE: dict[str, object] = {"mtime": None, "rows": []}
_FLAT_PICKS_CACHE: dict[str, object] = {"mtime": None, "rows": []}
# SQLite-backed cache: mirrors Excel ledger data for ~100x faster dashboard reads.
# Falls back to Excel parsing if the SQLite cache hasn't been built yet.
_DASHBOARD_CACHE: object | None = None


def _get_dashboard_cache():
    """Lazily construct and return the shared SQLite dashboard cache.

    Owns the `_DASHBOARD_CACHE` reassignment so it happens exactly once in
    this module's own namespace -- a `global _DASHBOARD_CACHE` in another
    module would only rebind that module's own copy of the name, not this
    one, silently breaking the cache-once contract.
    """
    global _DASHBOARD_CACHE
    if _DASHBOARD_CACHE is None:
        try:
            from model_prediction.dashboard_cache import get_cache as _get_dc
            from model_prediction.runtime_paths import RuntimePaths

            # The cache DB is mutable runtime state (runtime root); the
            # Excel sources it mirrors stay in the repo checkout.
            _DASHBOARD_CACHE = _get_dc(
                DATA, db_path=RuntimePaths.resolve(repo_root=ROOT).runtime_root / "dashboard_cache.db"
            )
        except Exception:  # noqa: BLE001, S110 - cache is optional, callers tolerate None
            pass
    return _DASHBOARD_CACHE


def _number(value, default=0.0):
    """A finite float, else ``default``: NaN or infinity would reach the browser as invalid JSON."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _today() -> str:
    return datetime.now(UTC).astimezone(EASTERN).date().isoformat()
