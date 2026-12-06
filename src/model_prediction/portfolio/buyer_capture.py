"""Per-pass decision capture for the auto-buyer: one JSON record per pass, replayable offline.

A *pass* is one ``AutoPolymarketBuyer.evaluate_and_execute`` call (the live cohort pass, the paper
cohort passes, the whitelist pass), one cancel-backstop run, or a pass the cycle skipped before it
built a buyer. The record holds what the pass read (its config, the open candidate rows, the quote it
priced each candidate on, the dedup index, the day's spend and loss counters, the clock) and what it
decided (per candidate: bought or rejected with the counter, plus the order). ``buyer_replay`` runs
the real decision code against those recorded inputs with the exchange faked.

Passive by construction:

* Off unless the state file's ``decision_capture`` is exactly ``true`` or the environment variable
  ``MODEL_PREDICTION_DECISION_CAPTURE`` is ``1``. The code default changes nothing: with the flag off
  ``begin_pass`` returns ``None`` and the buyer runs its unwrapped body.
* While on, it wraps the buyer's external reads in recording pass-throughs for the length of the pass
  (module attributes, restored on exit). Every hook swallows its own failure and counts it in ``STATS``;
  the original call's result or exception always reaches the buyer unchanged.
* Nothing is hashed or written to disk inside the pass: hooks keep encoded copies in memory, and the blobs
  and the record are written once, in ``finish``, after the loop. Only one pass is captured at a time per
  process (a second one that overlaps is simply not captured).
* Never recorded: credentials, signatures, request headers. Dict keys that look like secrets are
  dropped on the way in (``encode``), and the tests scan a real record for them.

Layout under ``<data_root>/logs/decision_capture``::

    passes/<YYYY-MM-DD>.<live|paper|cancel>.jsonl.gz   one gzip member per record
    blobs/<kind>/<xx>/<hash>.json.gz                   content-addressed, written once

Rows, configs, the state file and the bought index change slowly, so a record refers to them by hash
instead of repeating them.
"""

from __future__ import annotations

import dataclasses
import functools
import gzip
import hashlib
import json
import logging
import math
import os
import re
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any, Self, TypeVar, cast

_logger = logging.getLogger("model_prediction.buyer_capture")
_F = TypeVar("_F", bound=Callable[..., Any])

SCHEMA_VERSION = 1
STATE_FLAG_KEY = "decision_capture"
ENV_FLAG = "MODEL_PREDICTION_DECISION_CAPTURE"
CAPTURE_SUBDIR = ("logs", "decision_capture")
# A record larger than this (uncompressed) is written without its detail, flagged ``truncated``.
MAX_RECORD_BYTES = 400_000
# Wall-clock allowance for the work done outside the buyer's own calls (snapshotting and writing). Past
# it the write is skipped and counted, never retried: the buyer must not wait on the recorder.
CAPTURE_BUDGET_SECONDS = 0.75

# Counters for the warning path: a failed hook is swallowed and counted, never raised into the buyer.
STATS: dict[str, int] = {"written": 0, "errors": 0, "over_budget": 0, "truncated": 0, "skipped_busy": 0}
# One captured pass at a time per process: the recorder swaps module attributes for the length of the pass,
# so two overlapping ones (threads, or a pass started inside a pass) would interleave patch and restore.
_PASS_LOCK = threading.Lock()

_FORBIDDEN_KEY = re.compile(
    r"authori[sz]ation|signature|secret|passw|cookie|private|api[_-]?key|key[_-]?id|x-pm-|headers?\b|"
    r"bearer|credential|access[_-]?token|session[_-]?token",
    re.IGNORECASE,
)


def _fail(where: str, exc: BaseException | None = None) -> None:
    STATS["errors"] += 1
    if STATS["errors"] <= 5 or STATS["errors"] % 100 == 0:
        _logger.warning(
            "decision capture failed in %s (errors so far: %d)", where, STATS["errors"], exc_info=exc
        )


# ------------------------------------------------------------------------------------------ encoding


def _sort_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def encode(obj: Any) -> Any:
    """JSON-safe, lossless for what the buyer's inputs hold: sets, tuples, datetimes, dataclasses."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else {"__float__": repr(obj)}
    if isinstance(obj, (set, frozenset)):
        return {"__set__": sorted((encode(x) for x in obj), key=_sort_key)}
    if isinstance(obj, tuple):
        return {"__tuple__": [encode(x) for x in obj]}
    if isinstance(obj, list):
        return [encode(x) for x in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for key, value in obj.items():
            name = key if isinstance(key, str) else str(key)
            if _FORBIDDEN_KEY.search(name):
                continue
            out[name] = encode(value)
        return out
    if isinstance(obj, datetime):
        return {"__dt__": obj.isoformat()}
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            "__dc__": type(obj).__name__,
            "fields": {f.name: encode(getattr(obj, f.name)) for f in dataclasses.fields(obj)},
        }
    return {"__repr__": repr(obj)[:200]}


def _dataclass_registry() -> dict[str, type]:
    ae = import_module("model_prediction.portfolio.auto_executor")
    return {name: getattr(ae, name) for name in ("AutoExecutionConfig", "BuyCohort", "LedgerScope")}


def decode(obj: Any) -> Any:
    """Inverse of ``encode``. Unknown ``__repr__`` and ``__dc__`` nodes stay dicts."""
    if isinstance(obj, list):
        return [decode(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    if len(obj) == 1:
        ((tag, payload),) = obj.items()
        if tag == "__set__":
            return {_hashable(decode(x)) for x in payload}
        if tag == "__tuple__":
            return tuple(_hashable(decode(x)) for x in payload)
        if tag == "__dt__":
            return datetime.fromisoformat(payload)
        if tag == "__float__":
            return float(payload)
    if "__dc__" in obj and set(obj) == {"__dc__", "fields"}:
        cls = _dataclass_registry().get(obj["__dc__"])
        fields = {k: _freeze(decode(v)) for k, v in obj["fields"].items()}
        return cls(**fields) if cls is not None else fields
    return {k: decode(v) for k, v in obj.items()}


def _freeze(value: Any) -> Any:
    """Config dataclasses hold frozensets and tuples; ``decode`` hands back sets and lists-as-tuples."""
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(x) for x in value)
    if isinstance(value, tuple):
        return tuple(_freeze(x) for x in value)
    return value


def _hashable(value: Any) -> Any:
    return tuple(_hashable(x) for x in value) if isinstance(value, list) else value


def dumps(obj: Any) -> bytes:
    return json.dumps(encode(obj), separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")


# ------------------------------------------------------------------------------------------ storage


def capture_root(data_root: Path | str) -> Path:
    return Path(data_root).joinpath(*CAPTURE_SUBDIR)


class BlobStore:
    """Content-addressed, write-once gzip blobs. Existence is one ``stat``; nothing is read back."""

    def __init__(self, root: Path) -> None:
        self.root = root / "blobs"
        self._seen: set[str] = set()

    def put(self, kind: str, obj: Any) -> str:
        return self.put_encoded(kind, encode(obj))

    def put_encoded(self, kind: str, encoded: Any) -> str:
        """Store an already ``encode``d structure (the hooks encode inside the pass, write after it)."""
        data = json.dumps(encoded, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha1(data).hexdigest()[:20]
        ref = f"{kind}-{digest}"
        if ref in self._seen:
            return ref
        path = self._path(ref)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_bytes(gzip.compress(data, 6, mtime=0))
            os.replace(tmp, path)
        self._seen.add(ref)
        return ref

    def _path(self, ref: str) -> Path:
        kind, digest = ref.split("-", 1)
        return self.root / kind / digest[:2] / f"{digest}.json.gz"

    def get(self, ref: str) -> Any:
        with gzip.open(self._path(ref), "rb") as handle:
            return json.loads(handle.read().decode("utf-8"))


_STORES: dict[str, BlobStore] = {}


def store_for(root: Path) -> BlobStore:
    key = str(root)
    if key not in _STORES:
        _STORES[key] = BlobStore(root)
    return _STORES[key]


def append_record(root: Path, role: str, record: dict[str, Any] | bytes, day: str) -> int:
    """Append one gzip member (one write call) to the role's file for ``day``. Returns bytes written."""
    payload = record if isinstance(record, bytes) else dumps(record)
    line = gzip.compress(payload + b"\n", 6, mtime=0)
    path = root / "passes" / f"{day}.{role}.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        handle.write(line)
    return len(line)


def iter_records(path: Path) -> Iterator[dict[str, Any]]:
    """Records of one pass file in order. A damaged tail ends the iteration with a warning: gzip members
    are written by concurrent workers without a lock, so the last one can be torn."""
    try:
        with gzip.open(path, "rb") as handle:
            for raw in handle:
                raw = raw.strip()
                if raw:
                    yield json.loads(raw.decode("utf-8"))
    except (OSError, EOFError, ValueError) as exc:
        _logger.warning("capture file %s ends in a damaged member: %s", path, exc)


# ------------------------------------------------------------------------------------------ switches


def _env_on() -> bool:
    return os.environ.get(ENV_FLAG, "").strip().lower() in {"1", "true", "on", "yes"}


def _read_state() -> dict[str, Any] | None:
    ae = import_module("model_prediction.portfolio.auto_executor")
    try:
        return ae._read_raw_auto_buyer_state()
    except Exception:  # noqa: BLE001 -- an unreadable state file means capture stays off
        return None


def capture_enabled(state: dict[str, Any] | None = None) -> bool:
    """True only for a boolean true in the state file or an explicit env switch."""
    if _env_on():
        return True
    state = state if state is not None else _read_state()
    return isinstance(state, dict) and state.get(STATE_FLAG_KEY) is True


# Modules split out of a fingerprinted module (generated by split_apply.py); see _code_sha1.
_SPLIT_PARTS: dict[str, tuple[str, ...]] = {
    "model_prediction.portfolio.auto_buyer_ledger": (
        "model_prediction.portfolio.auto_buyer_ledger_exchange",
        "model_prediction.portfolio.auto_buyer_ledger_fees",
        "model_prediction.portfolio.auto_buyer_ledger_resting",
        "model_prediction.portfolio.auto_buyer_ledger_results",
        "model_prediction.portfolio.auto_buyer_ledger_rows",
    ),
    "model_prediction.portfolio.auto_executor": (
        "model_prediction.portfolio.auto_executor_cohorts",
        "model_prediction.portfolio.auto_executor_config",
        "model_prediction.portfolio.auto_executor_constants",
        "model_prediction.portfolio.auto_executor_guards",
        "model_prediction.portfolio.auto_executor_state_io",
    ),
}


@functools.lru_cache(maxsize=4)
def _code_sha1(module_name: str = "model_prediction.portfolio.auto_executor") -> str:
    """Fingerprint of the module whose logic a replay re-runs, so a replay-vs-served gap can be tied to
    a code change (the 2026-11-12 NCAAB total gap was one)."""
    try:
        digest = hashlib.sha1(Path(str(import_module(module_name).__file__)).read_bytes())
        # Modules split out of `module_name` hold part of its logic: hash them too (sorted, so stable).
        for part in sorted(_SPLIT_PARTS.get(module_name, ())):
            digest.update(Path(str(import_module(part).__file__)).read_bytes())
        return digest.hexdigest()[:12]
    except (OSError, ImportError, TypeError):
        return "unknown"


def _flag_from_file(path: Path) -> bool:
    """The state-file switch read straight from the file: the cancel worker must not import the buyer."""
    if _env_on():
        return True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get(STATE_FLAG_KEY) is True


# --------------------------------------------------------------------------------- exception records


def describe_exception(exc: BaseException) -> dict[str, Any]:
    spec: dict[str, Any] = {"type": type(exc).__name__, "msg": str(exc)[:300]}
    response = getattr(exc, "response", None)
    if response is not None and hasattr(response, "status_code"):
        spec["http_status"] = response.status_code
    if hasattr(exc, "status_code"):
        spec["status_code"] = getattr(exc, "status_code", None)
    for name in ("idempotency_key", "market_slug", "leg", "detail", "intent_id"):
        if hasattr(exc, name):
            spec[name] = getattr(exc, name)
    return spec


# ------------------------------------------------------------------------------------------- tracing


def _tracing_recorder_class() -> type:
    from model_prediction.portfolio.auto_buyer_tracking import CohortSkipRecorder

    class TraceSkipRecorder(CohortSkipRecorder):
        """The buyer's own per-row hook (``observe`` at the top of each loop turn) used to name every
        candidate's outcome, not only the cohort rows the skip log keeps. Behaviour is unchanged: every
        override calls the base method."""

        sink: list[dict[str, Any]]

        def __init__(self, *, book: str, enabled: bool, now: datetime) -> None:
            super().__init__(book=book, enabled=enabled, now=now)
            self._cur: dict[str, Any] | None = None
            self._notes_trace: dict[str, Any] = {}
            self._marks_trace: list[str] = []
            self._traced_ordered: list[dict[str, Any]] = []

        # ---- tracing -----------------------------------------------------------------------------
        @staticmethod
        def _counters(result: Any) -> dict[str, int]:
            return {k: v for k, v in vars(result).items() if k.startswith("rejected_")}

        @staticmethod
        def _order_count(result: Any) -> int:
            return len(result.dry_run_orders) + len(result.submitted_orders)

        def _close(self, result: Any) -> None:
            cur, self._cur = self._cur, None
            if cur is None:
                return
            try:
                after = self._counters(result)
                reasons = sorted(k for k, v in after.items() if v > cur["before"].get(k, 0))
                reasons += self._marks_trace
                entry = {
                    "pick_id": cur["pick_id"],
                    "model_id": cur["model_id"],
                    "market_type": cur["market_type"],
                    "selection": cur["selection"],
                    "cohort": cur["cohort"],
                    "reasons": reasons,
                    "notes": {k: v for k, v in self._notes_trace.items() if v is not None},
                }
                new_orders = (result.dry_run_orders + result.submitted_orders)[cur["orders"] :]
                if new_orders:
                    entry["order"] = _order_summary(new_orders[-1])
                    # A refusal or error is appended to the orders list too, but nothing was bought.
                    status = str(new_orders[-1].get("status") or "")
                    entry["outcome"] = _ORDER_STATUS_OUTCOME.get(status, "bought")
                else:
                    entry["outcome"] = "rejected" if reasons else "no_reason"
                self.sink.append(entry)
            except Exception as exc:  # noqa: BLE001 -- tracing must never reach the buy path
                _fail("trace", exc)
            self._notes_trace = {}
            self._marks_trace = []

        def observe(self, row: dict[str, Any] | None, cohort: Any, result: Any) -> None:
            self._close(result)
            try:
                if row is not None and row.get("status") == "open":
                    self._cur = {
                        "pick_id": str(row.get("pick_id") or ""),
                        "model_id": str(row.get("model_id") or row.get("model_version") or ""),
                        "market_type": str(row.get("market_type") or ""),
                        "selection": str(row.get("selection") or ""),
                        "cohort": getattr(cohort, "label", None),
                        "before": self._counters(result),
                        "orders": self._order_count(result),
                    }
            except Exception as exc:  # noqa: BLE001
                _fail("trace", exc)
            super().observe(row, cohort, result)

        def note(self, **values: Any) -> None:
            self._notes_trace.update(values)
            super().note(**values)

        def mark(self, reason: str, **values: Any) -> None:
            self._marks_trace.append(reason)
            self._notes_trace.update(values)
            super().mark(reason, **values)

        def expect(self, ordered: list[dict[str, Any]], match: Callable[[dict[str, Any]], Any]) -> None:
            self._traced_ordered = ordered
            super().expect(ordered, match)

        def reject_all(
            self, rows: Iterable[dict[str, Any]], match: Callable[..., Any], reason: str, **kw: Any
        ) -> None:
            rows = list(rows)
            if reason.startswith("rejected_"):
                # The loss breaker's whole-pass rejection (the loop never runs).
                for row in rows:
                    if row.get("status") == "open":
                        self.sink.append(
                            {
                                "pick_id": str(row.get("pick_id") or ""),
                                "model_id": str(row.get("model_id") or row.get("model_version") or ""),
                                "market_type": str(row.get("market_type") or ""),
                                "selection": str(row.get("selection") or ""),
                                "cohort": getattr(match(row), "label", None),
                                "reasons": [reason],
                                "notes": {"detail": kw.get("detail")} if kw.get("detail") else {},
                                "outcome": "rejected",
                            }
                        )
            super().reject_all(rows, match, reason, **kw)

        def finish(self, result: Any) -> None:
            self._close(result)
            try:
                halt = getattr(result, "live_halt_reason", None)
                if halt:
                    for row in self._traced_ordered[getattr(result, "total_evaluated", 0) :]:
                        if row.get("status") == "open":
                            self.sink.append(
                                {
                                    "pick_id": str(row.get("pick_id") or ""),
                                    "model_id": str(row.get("model_id") or row.get("model_version") or ""),
                                    "market_type": str(row.get("market_type") or ""),
                                    "selection": str(row.get("selection") or ""),
                                    "cohort": None,
                                    "reasons": [f"halted:{halt}"],
                                    "notes": {},
                                    "outcome": "not_reached",
                                }
                            )
            except Exception as exc:  # noqa: BLE001
                _fail("trace", exc)
            super().finish(result)

    return TraceSkipRecorder


def make_trace_factory(sink: list[dict[str, Any]]) -> Callable[..., Any]:
    """Stand-in for ``auto_executor.CohortSkipRecorder`` that also fills ``sink`` with every open
    candidate's outcome. Used by capture and by replay, so both name decisions the same way."""
    cls = _tracing_recorder_class()

    def factory(*, book: str, enabled: bool, now: datetime) -> Any:
        recorder = cls(book=book, enabled=enabled, now=now)
        recorder.sink = sink
        return recorder

    return factory


def _order_summary(order: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "status",
        "market_slug",
        "token_side",
        "limit_price",
        "shares",
        "cost_usd",
        "fee_usd",
        "edge",
        "is_topup",
        "cohort",
        "model_probability",
    )
    return {k: order.get(k) for k in keys if k in order}


_COUNTER_SKIP = {"cohort_skips"}
# Order statuses the buyer appends that are not a purchase; any other status (paper_filled,
# dry_run_preview, submitted, filled, ...) is one.
_ORDER_STATUS_OUTCOME = {"refused": "rejected", "error": "error", "submit_unknown": "unknown_outcome"}
_MISSING = object()


def build_outputs(result: Any, trace: list[dict[str, Any]], raised: BaseException | None) -> dict[str, Any]:
    """What a pass decided: the shape capture records and replay recomputes, so they can be diffed."""
    counters = {
        k: v
        for k, v in vars(result).items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in _COUNTER_SKIP
    }
    orders = [_order_summary(o) | {"pick_id": o.get("pick_id")} for o in result.dry_run_orders]
    orders += [_order_summary(o) | {"pick_id": o.get("pick_id")} for o in result.submitted_orders]
    return {
        "counters": counters,
        "decisions": list(trace),
        "orders": orders,
        "alarms": [str(a.get("alarm")) for a in result.alarms],
        "live_halt_reason": result.live_halt_reason,
        "quarantined_models": list(result.quarantined_models),
        "n_snapshot_captures": len(result.snapshot_captures),
        "raised": describe_exception(raised) if raised is not None else None,
    }


# ------------------------------------------------------------------------------------- the recorder


class _Patches:
    """Attribute patches with guaranteed restore (no ``unittest.mock`` in the live path)."""

    def __init__(self) -> None:
        self._undo: list[tuple[Any, str, Any, bool]] = []

    def set(self, target: Any, name: str, value: Any) -> None:
        had = name in vars(target) if not isinstance(target, type) else name in target.__dict__
        original = getattr(target, name)
        setattr(target, name, value)
        self._undo.append((target, name, original, had))

    def restore(self) -> None:
        while self._undo:
            target, name, original, had = self._undo.pop()
            try:
                if had:
                    setattr(target, name, original)
                else:
                    delattr(target, name)  # an instance attribute that shadowed a method
            except Exception as exc:  # noqa: BLE001
                _fail("restore", exc)


def _reduced_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    """The part of ``PolymarketUSClient.snapshot`` the buyer reads for a live ask refresh."""
    out: dict[str, Any] = {
        k: snap.get(k) for k in ("observed_at_utc", "market_state", "event_start_utc", "market_slug")
    }
    for side in ("long", "short"):
        side_data = snap.get(side) or {}
        out[side] = {k: side_data.get(k) for k in ("ask", "price", "bid", "ask_size")}
    return out


class PassRecorder:
    """Records one ``evaluate_and_execute`` call. Use as a context manager around the impl body."""

    def __init__(self, buyer: Any, state: dict[str, Any] | None) -> None:
        started = time.perf_counter()
        self.buyer = buyer
        self.ae = import_module("model_prediction.portfolio.auto_executor")
        self.thread = threading.get_ident()
        self.root = capture_root(buyer.data_root)
        self.store = store_for(self.root)
        self.seams: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.trace: list[dict[str, Any]] = []
        self.active = False
        self.overhead = 0.0
        self._patches = _Patches()
        # The decision loop itself, under the decorator: calls made from it (and only it) are the ones a
        # replay feeds from the record; the same function called by a helper is not.
        self._impl_code = self.ae.AutoPolymarketBuyer.evaluate_and_execute.__wrapped__.__code__
        config = buyer.config
        self.header: dict[str, Any] = {
            "v": SCHEMA_VERSION,
            "kind": "buyer_pass",
            "pass": self._pass_name(config),
            "book": config.mode,
            "executing": bool(config.execute_live),
            "buyer_class": f"{type(buyer).__module__}:{type(buyer).__qualname__}",
            "pid": os.getpid(),
            "code_sha1": _code_sha1(),
            "state_version": (state or {}).get("_state_version"),
            "run_deadline_set": config.run_deadline is not None,
        }
        # Encoded now (a snapshot, in memory); hashed and written in ``finish``.
        self._cfg_enc = encode(dataclasses.replace(config, run_deadline=None, attempted_slates=None))
        self._state_enc = (
            encode(
                {
                    k: v
                    for k, v in state.items()
                    if k not in {"last_run", "last_live_run", "_state_version", "updated_at_utc"}
                }
            )
            if state is not None
            else None
        )
        self._rows_enc: list[Any] = []
        self._picks_counts = {"n_total": 0, "n_not_open": 0}
        self._lock_held = False
        self.overhead += time.perf_counter() - started

    def snapshot_picks(self, picks: list[dict[str, Any]]) -> None:
        """The candidate list as the loop will see it. Open rows only, in full and by hash; the rest only
        as a count (the loop rejects them on status before reading anything else)."""
        open_rows = [dict(r) for r in picks if r.get("status") == "open"]
        self._rows_enc = [encode(r) for r in open_rows]
        self._picks_counts = {"n_total": len(picks), "n_not_open": len(picks) - len(open_rows)}

    @staticmethod
    def _pass_name(config: Any) -> str:
        if config.cohorts:
            return f"cohort_{config.mode}"
        return f"global_{config.mode}"

    # ---- hook plumbing --------------------------------------------------------------------------
    def _mine(self) -> bool:
        return self.active and threading.get_ident() == self.thread

    def _from_impl(self) -> bool:
        """Whether the wrapped function was called by the buyer's loop itself (not by a helper such as
        the order executor, which a replay replaces whole)."""
        try:
            return sys._getframe(2).f_code is self._impl_code
        except ValueError:
            return False

    def _safe(self, fn: Callable[..., None], *args: Any) -> None:
        started = time.perf_counter()
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 -- a capture failure never reaches the buyer
            _fail(getattr(fn, "__name__", "hook"), exc)
        self.overhead += time.perf_counter() - started

    def _wrap(
        self,
        name: str,
        orig: Callable[..., Any],
        describe: Callable[..., dict[str, Any]],
        *,
        impl_only: bool = False,
        bound: bool = False,
    ) -> Callable[..., Any]:
        recorder = self

        @functools.wraps(orig)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not recorder._mine():
                return orig(*args, **kwargs)
            direct = True
            if impl_only:
                try:
                    direct = recorder._from_impl()
                except Exception:  # noqa: BLE001
                    direct = False
            call_args = args[1:] if bound else args
            try:
                ret = orig(*args, **kwargs)
            except BaseException as exc:
                if direct:
                    recorder._safe(recorder._add, name, describe, call_args, kwargs, _MISSING, exc)
                raise
            if direct:
                recorder._safe(recorder._add, name, describe, call_args, kwargs, ret, None)
            return ret

        return wrapper

    def _add(
        self,
        name: str,
        describe: Callable[..., dict[str, Any]],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ret: Any,
        exc: BaseException | None,
    ) -> None:
        if exc is not None:
            try:
                entry = {k: v for k, v in describe(*args, **kwargs).items() if k == "key"}
            except Exception:  # noqa: BLE001 -- keyless: replay matches it by order
                entry = {}
            entry["raise"] = describe_exception(exc)
        else:
            entry = describe(*args, ret=ret, **kwargs)
        self.seams[name].append(encode(entry))

    # ---- install --------------------------------------------------------------------------------
    def __enter__(self) -> Self:
        ae = self.ae
        try:
            p = self._patches

            def totals(*a: Any, ret: Any = None, **kw: Any) -> dict[str, Any]:
                return {"ret": list(ret or ()), "unreadable_rows": list(kw.get("unreadable_rows") or [])}

            def plain(*a: Any, ret: Any = None, **kw: Any) -> dict[str, Any]:
                return {"ret": ret}

            def slate(*a: Any, ret: Any = None, **kw: Any) -> dict[str, Any]:
                return {"ret": {"n": len(ret or [])}}

            def runs(*a: Any, ret: Any = None, **kw: Any) -> dict[str, Any]:
                if ret is None:
                    return {"ret": None}
                return {
                    "ret": [
                        {"started_at_utc": r.get("started_at_utc"), "status": r.get("status")} for r in ret
                    ]
                }

            def calib(
                model_id: Any, market: Any, prob: Any, *a: Any, ret: Any = None, **kw: Any
            ) -> dict[str, Any]:
                return {
                    "key": f"{model_id}|{market}|{float(prob)!r}",
                    "ret": {
                        f: getattr(ret, f, None)
                        for f in ("probability", "raw_probability", "applied", "method", "reason")
                    },
                }

            def decorate(row: Any, *a: Any, ret: Any = None, **kw: Any) -> dict[str, Any]:
                entry: dict[str, Any] = {"key": str(row.get("pick_id") or "")}
                if ret is not None:
                    entry |= {"quote": ret.get("quote"), "refusal": ret.get("quote_refusal_reason")}
                return entry

            def kill(*a: Any, ret: Any = None, **kw: Any) -> dict[str, Any]:
                return {"ret": bool(ret)}

            def execute(*a: Any, ret: Any = None, **kw: Any) -> dict[str, Any]:
                ticket = kw.get("ticket")
                return {"key": getattr(ticket, "pick_id", ""), "ticket": ticket, "ret": ret}

            p.set(ae, "_today_auto_buyer_totals", self._wrap("totals", ae._today_auto_buyer_totals, totals))
            p.set(
                ae,
                "_capture_missing_active_snapshot_slates",
                self._wrap("slate_capture", ae._capture_missing_active_snapshot_slates, slate),
            )
            p.set(
                ae,
                "_get_quarantined_underperforming_models",
                self._wrap("quarantine", ae._get_quarantined_underperforming_models, plain),
            )
            p.set(ae, "_live_open_exposure", self._wrap("open_exposure", ae._live_open_exposure, plain))
            p.set(ae, "_load_pick_input_flags", self._wrap("input_flags", ae._load_pick_input_flags, plain))
            p.set(
                ae,
                "_load_pick_margin_engines",
                self._wrap("margin_engines", ae._load_pick_margin_engines, plain),
            )
            p.set(
                ae,
                "_load_pick_calibration_fields",
                self._wrap("calibration_fields", ae._load_pick_calibration_fields, plain),
            )
            p.set(ae, "_read_daily_run_history", self._wrap("daily_runs", ae._read_daily_run_history, runs))
            p.set(ae, "calibrate_for_serving", self._wrap("calibrate", ae.calibrate_for_serving, calib))
            p.set(
                ae,
                "_live_buying_still_enabled",
                self._wrap("kill_switch", ae._live_buying_still_enabled, kill, impl_only=True),
            )
            p.set(ae, "execute_with_fill_log", self._wrap("execute", ae.execute_with_fill_log, execute))
            orders = import_module("model_prediction.dashboard.orders")
            p.set(orders, "_decorate_pick", self._wrap("decorate", orders._decorate_pick, decorate))
            try:
                us = import_module("model_prediction.data_sources.polymarket_us")

                def snap(slug: Any, *a: Any, ret: Any = None, **kw: Any) -> dict[str, Any]:
                    entry: dict[str, Any] = {"key": str(slug)}
                    if ret is not None:
                        entry["ret"] = _reduced_snapshot(ret)
                    return entry

                p.set(
                    us.PolymarketUSClient,
                    "snapshot",
                    self._wrap("snapshot", us.PolymarketUSClient.snapshot, snap, impl_only=True, bound=True),
                )
            except ImportError as exc:
                _fail("snapshot patch", exc)
            index_orig = self.buyer._build_bought_index
            p.set(
                self.buyer, "_build_bought_index", self._wrap("bought_index", index_orig, self._index_entry)
            )

            def now_entry(*a: Any, ret: Any = None, **kw: Any) -> dict[str, Any]:
                return {"ret": ret.isoformat()}

            p.set(ae, "utc_now", self._wrap("utc_now", ae.utc_now, now_entry, impl_only=True))
            p.set(ae, "CohortSkipRecorder", make_trace_factory(self.trace))
            self.active = True
        except Exception as exc:  # noqa: BLE001
            _fail("install", exc)
            self._patches.restore()
            self.active = False
        return self

    def _index_entry(self, *a: Any, ret: Any = None, **kw: Any) -> dict[str, Any]:
        # Encoded now (the loop mutates the index as it buys); written in ``finish``.
        return {"ret": {"__blob__": "idx", "data": ret}}

    def __exit__(self, *exc_info: object) -> None:
        self.active = False
        self._patches.restore()

    def release(self) -> None:
        """Let the next pass be captured. Idempotent; called by the decorator whatever ``finish`` did."""
        if self._lock_held:
            self._lock_held = False
            _PASS_LOCK.release()

    # ---- write ----------------------------------------------------------------------------------
    def finish(self, result: Any, raised: BaseException | None) -> None:
        started = time.perf_counter()
        try:
            if self.overhead > CAPTURE_BUDGET_SECONDS:
                STATS["over_budget"] += 1
                return
            record = dict(self.header)
            seams = dict(self.seams)
            clock = [e["ret"] for e in seams.pop("utc_now", [])]
            record["started_at_utc"] = clock[0] if clock else None
            record["config"] = self.store.put_encoded("cfg", self._cfg_enc)
            if self._state_enc is not None:
                record["state"] = self.store.put_encoded("state", self._state_enc)
            for entry in seams.get("bought_index", []):
                ret = entry.get("ret")
                if isinstance(ret, dict) and ret.get("__blob__"):
                    entry["ret"] = self.store.put_encoded(ret["__blob__"], ret["data"])
            picks_ref = {
                "open": [self.store.put_encoded("row", r) for r in self._rows_enc],
                **self._picks_counts,
            }
            record["inputs"] = {"picks": picks_ref, "clock": clock, "seams": seams}
            record["outputs"] = (
                build_outputs(result, self.trace, raised)
                if result is not None
                else {"raised": describe_exception(raised) if raised else None, "decisions": self.trace}
            )
            record["capture_ms"] = round((self.overhead + time.perf_counter() - started) * 1000, 1)
            day = (record["started_at_utc"] or datetime.now(UTC).isoformat())[:10]
            payload = dumps(record)
            if len(payload) > MAX_RECORD_BYTES:
                STATS["truncated"] += 1
                record["inputs"] = {"picks": picks_ref, "clock": clock, "seams": {}}
                record["truncated"] = True
                payload = dumps(record)
            append_record(self.root, "live" if self.header["book"] == "live" else "paper", payload, day)
            STATS["written"] += 1
        except Exception as exc:  # noqa: BLE001
            _fail("finish", exc)


def begin_pass(buyer: Any) -> PassRecorder | None:
    """A recorder for this pass, or ``None`` (capture off, or anything at all went wrong)."""
    try:
        if getattr(buyer, "_live_quote_fn", None) is not None:
            return None  # the test-only quote injection is a different code path; nothing to replay
        state = _read_state()
        if not capture_enabled(state):
            return None
        if not _PASS_LOCK.acquire(blocking=False):
            STATS["skipped_busy"] += 1
            return None
        try:
            recorder = PassRecorder(buyer, state)
        except BaseException:
            _PASS_LOCK.release()
            raise
        recorder._lock_held = True
        return recorder
    except Exception as exc:  # noqa: BLE001
        _fail("begin_pass", exc)
        return None


def capture_pass(fn: _F) -> _F:
    """Decorator for ``AutoPolymarketBuyer.evaluate_and_execute``. With capture off it is one state-file
    read and a call to the unwrapped body; with it on, the body runs inside the recorder."""

    @functools.wraps(fn)
    def wrapper(self: Any, picks: list[dict[str, Any]] | None = None) -> Any:
        recorder = begin_pass(self)
        if recorder is None:
            return fn(self, picks)
        result = None
        raised: BaseException | None = None
        self.__dict__["_capture"] = recorder
        try:
            with recorder:
                result = fn(self, picks)
        except BaseException as exc:
            raised = exc
            raise
        finally:
            self.__dict__.pop("_capture", None)
            try:
                recorder.finish(result, raised)
            except Exception as exc:  # noqa: BLE001 -- the record is lost, the buy is not
                _fail("finish", exc)
            recorder.release()
        return result

    return cast(_F, wrapper)


def observe_picks(buyer: Any, picks: list[dict[str, Any]]) -> None:
    """Called by the buyer right after its candidate list is resolved (an explicit list, or the pick
    files read for the whole-book pass). A no-op when this pass is not being captured."""
    recorder = buyer.__dict__.get("_capture")
    if recorder is not None and recorder._mine():
        recorder._safe(recorder.snapshot_picks, picks)


# ------------------------------------------------------------------------------- skipped / stub passes


def record_skipped_passes(
    data_root: Path | str,
    *,
    cohort_passes: dict[str, dict[str, Any]],
    state: dict[str, Any],
    cash_check: dict[str, Any] | None,
    live_blocked: str | None,
    role: str,
    preview: bool,
    now_fn: Callable[[], datetime],
) -> None:
    """Stub records for passes the cycle skipped before building a buyer (live disabled, refused or
    blocked; paper disabled), so every pass in the cycle history has a record. Facts only."""
    try:
        if preview or not capture_enabled(state):
            return
        now_iso = now_fn().isoformat()
        root = capture_root(data_root)
        for book, summary in cohort_passes.items():
            if "total_evaluated" in summary:
                continue  # a real pass: its own record covers it
            record = {
                "v": SCHEMA_VERSION,
                "kind": "stub_pass",
                "pass": f"cohort_{book}",
                "book": book,
                "started_at_utc": now_iso,
                "cycle_role": role,
                "state_version": state.get("_state_version"),
                "outputs": {
                    "mode": summary.get("mode"),
                    "cohorts": summary.get("cohorts"),
                    "skipped": summary.get("skipped"),
                    "live_blocked": live_blocked if book == "live" else None,
                    "cash_check": cash_check if book == "live" else None,
                },
            }
            append_record(root, "live" if book == "live" else "paper", record, now_iso[:10])
            STATS["written"] += 1
    except Exception as exc:  # noqa: BLE001
        _fail("record_skipped_passes", exc)


# -------------------------------------------------------------------------------------- cancel passes


class _RecordingExecutor:
    """Lazy proxy over the cancel path's real executor that records its two exchange calls. The real
    executor is built on first use, as before, so a run with nothing due still makes no network call."""

    def __init__(self, recorder: CancelRecorder, factory: Callable[[], Any]) -> None:
        self._recorder = recorder
        self._factory = factory
        self._real: Any = None

    def _executor(self) -> Any:
        if self._real is None:
            self._real = self._factory()
        return self._real

    def order_snapshots(self, order_ids: list[str], *a: Any, **kw: Any) -> Any:
        try:
            ret = self._executor().order_snapshots(order_ids, *a, **kw)
        except BaseException as exc:
            self._recorder._safe_add(
                {"op": "order_snapshots", "ids": list(order_ids), "raise": describe_exception(exc)}
            )
            raise
        reduced = {
            "status": ret.get("status"),
            "orders": [
                {"order_id": str(o.get("order_id")), "order_state": o.get("order_state")}
                for o in ret.get("orders", [])
            ],
            "not_found_order_ids": list(ret.get("not_found_order_ids") or []),
        }
        self._recorder._safe_add({"op": "order_snapshots", "ids": list(order_ids), "ret": reduced})
        return ret

    def cancel(self, order_id: str, *a: Any, **kw: Any) -> Any:
        entry = {"op": "cancel", "order_id": str(order_id), "market_slug": kw.get("market_slug")}
        try:
            ret = self._executor().cancel(order_id, *a, **kw)
        except BaseException as exc:
            self._recorder._safe_add(entry | {"raise": describe_exception(exc)})
            raise
        self._recorder._safe_add(entry | {"ok": True})
        return ret

    def __getattr__(self, name: str) -> Any:
        return getattr(self._executor(), name)


class CancelRecorder:
    """Records one cancel-backstop run (``cancel_resting_live_fallbacks``): the due-candidate ledger
    rows, the clock and parameters, and each exchange answer, so the due/cancel decision can be replayed."""

    def __init__(
        self, data_root: Path | str, params: dict[str, Any], stop_before: Callable[[], bool] | None
    ) -> None:
        self.data_root = Path(data_root)
        self.root = capture_root(self.data_root)
        self.params = params
        self.rows: list[dict[str, Any]] = []
        self.exchange: list[dict[str, Any]] = []
        self.stop_calls: list[bool] = []
        self.summary: dict[str, Any] | None = None
        self.raised: BaseException | None = None
        self._stop_before = stop_before
        self._patches = _Patches()
        self.thread = threading.get_ident()
        self.active = False
        self.executor: Any = None
        self.stop_before: Callable[[], bool] | None = stop_before

    def _safe_add(self, entry: dict[str, Any]) -> None:
        try:
            self.exchange.append(encode(entry))
        except Exception as exc:  # noqa: BLE001
            _fail("cancel exchange", exc)

    def start(self) -> CancelRecorder:
        try:
            ledger = import_module("model_prediction.portfolio.auto_buyer_ledger")
            recorder = self
            orig_read = ledger._read_ledger_rows

            def read_rows(j_path: Path) -> list[dict[str, Any]]:
                rows = orig_read(j_path)
                if threading.get_ident() == recorder.thread and recorder.active:
                    try:
                        # Only rows the due filter can look at: an unreconciled fallback leg.
                        recorder.rows = [
                            dict(r)
                            for r in rows
                            if r.get("fallback_order_id") and not r.get("fallback_reconciled")
                        ]
                    except Exception as exc:  # noqa: BLE001
                        _fail("cancel rows", exc)
                return rows

            self._patches.set(ledger, "_read_ledger_rows", read_rows)
            j_path, _ = ledger.resolve_auto_buyer_paths(data_root=self.data_root)
            self.executor = _RecordingExecutor(self, lambda: ledger._default_live_executor(j_path.parent))
            if self._stop_before is not None:
                inner = self._stop_before

                def stop() -> bool:
                    value = bool(inner())
                    try:
                        self.stop_calls.append(value)
                    except Exception as exc:  # noqa: BLE001
                        _fail("cancel stop", exc)
                    return value

                self.stop_before = stop
            self.active = True
        except Exception as exc:  # noqa: BLE001
            _fail("cancel install", exc)
            self._patches.restore()
            self.executor = None
            self.stop_before = self._stop_before
        return self

    def finish(self, summary: dict[str, Any] | None, raised: BaseException | None) -> None:
        self.active = False
        self._patches.restore()
        self.summary = summary
        self.raised = raised
        self._write()

    def _write(self) -> None:
        try:
            now = self.params["now"]
            record = {
                "v": SCHEMA_VERSION,
                "kind": "cancel_pass",
                "pass": "cancel",
                "book": "live",
                "pid": os.getpid(),
                "code_sha1": _code_sha1("model_prediction.portfolio.auto_buyer_ledger"),
                "started_at_utc": now.isoformat(),
                "params": {
                    k: (sorted(v) if isinstance(v, (set, frozenset)) else v)
                    for k, v in self.params.items()
                    if k != "now"
                },
                "inputs": {"rows": self.rows, "exchange": self.exchange, "stop_calls": self.stop_calls},
                "outputs": {
                    "summary": self.summary,
                    "raised": describe_exception(self.raised) if self.raised is not None else None,
                },
            }
            append_record(self.root, "cancel", record, now.isoformat()[:10])
            STATS["written"] += 1
        except Exception as exc:  # noqa: BLE001
            _fail("cancel write", exc)


class _NullCancelRecorder:
    executor = None
    stop_before: Callable[[], bool] | None = None

    def finish(self, summary: dict[str, Any] | None, raised: BaseException | None) -> None:
        return None


def begin_cancel_pass(
    data_root: Path | str,
    *,
    now: datetime,
    cancel_all: bool,
    start_lead_seconds: float,
    skip_order_ids: frozenset[str],
    reason: str,
    stop_before: Callable[[], bool] | None,
    state_path: Path,
) -> CancelRecorder | _NullCancelRecorder:
    """A recorder for the cancel backstop run (a no-op object when capture is off or fails)."""
    try:
        if not _flag_from_file(state_path):
            null = _NullCancelRecorder()
            null.stop_before = stop_before
            return null
        params = {
            "now": now,
            "cancel_all": cancel_all,
            "start_lead_seconds": start_lead_seconds,
            "skip_order_ids": frozenset(skip_order_ids),
            "reason": reason,
        }
        return CancelRecorder(data_root, params, stop_before).start()
    except Exception as exc:  # noqa: BLE001
        _fail("begin_cancel_pass", exc)
        null = _NullCancelRecorder()
        null.stop_before = stop_before
        return null
