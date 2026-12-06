"""Replay captured auto-buyer passes offline and diff them against what they did.

``replay_pass(record, blobs)`` re-runs the real decision loop (``AutoPolymarketBuyer.evaluate_and_execute``)
against the inputs a pass recorded (see ``buyer_capture``), with every external read and the exchange
replaced by a fake that answers from the record. Nothing leaves the process: no network (a guard raises
on any socket connect or httpx send), no credentials (``POLYMARKET_*`` is removed from the environment for
the run), no ledger write (the order recorder is a no-op), and no file outside a temp directory.

What is replayed is the decision code as it is today, so a replay of an old record against new code
shows what the change would have decided. What is not: see ``docs`` in the design note; in short the
cycle preamble (reconcile, settle, cash check, live buy block), the ledger and audit reads behind the
dedup index and the day's totals (they are recorded as outputs, not re-derived), the quote resolution
behind ``_decorate_pick`` (recorded as its result), and wall-clock deadlines.

CLI::

    python -m model_prediction.portfolio.buyer_replay compare <file-or-dir> [--since ISO] [--blobs DIR]
    python -m model_prediction.portfolio.buyer_replay stats <dir>
    python -m model_prediction.portfolio.buyer_replay prune <dir> --days N
"""

from __future__ import annotations

import argparse
import builtins
import contextlib
import json
import os
import socket
import sys
import tempfile
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any

from model_prediction.portfolio import buyer_capture as bc

REPLAY_ENV_STRIP_PREFIXES = ("POLYMARKET_", "PM_", "TELEGRAM", "KALSHI_")


class ReplayMissError(RuntimeError):
    """The replayed code asked a seam for an answer the record does not hold (the code path differs from
    the recorded one). A RuntimeError so the buyer's own handlers treat it like the exchange failing."""


# ---------------------------------------------------------------------------------------------- feeds


class _Feed:
    """Recorded answers of one seam, served in call order (keyed ones per key). The last answer sticks
    once the queue is down to it; asking past that is a miss."""

    def __init__(self, name: str, entries: list[dict[str, Any]], misses: list[str]) -> None:
        self.name = name
        self.misses = misses
        self.keyed: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
        self.ordered: deque[dict[str, Any]] = deque()
        self._spent: set[str | None] = set()
        for entry in entries:
            if "key" in entry:
                self.keyed[entry["key"]].append(entry)
            else:
                self.ordered.append(entry)

    def next(self, key: str | None = None) -> dict[str, Any] | None:
        queue = self.keyed.get(key) if key is not None else self.ordered
        if not queue:
            self.misses.append(f"{self.name}:{key}" if key is not None else self.name)
            return None
        if len(queue) > 1:
            return queue.popleft()
        if key in self._spent:
            self.misses.append(f"{self.name}:{key} (asked more often than recorded)")
        self._spent.add(key)
        return queue[0]


def _exception_from(spec: dict[str, Any]) -> BaseException:
    """Rebuild a recorded exception well enough for the buyer's ``except`` clauses to behave the same."""
    kind = spec.get("type", "RuntimeError")
    msg = spec.get("msg", "")
    if kind == "HTTPStatusError":
        import httpx

        request = httpx.Request("GET", "http://replay.invalid/")
        response = httpx.Response(int(spec.get("http_status") or 500), request=request)
        return httpx.HTTPStatusError(msg, request=request, response=response)
    ae = import_module("model_prediction.portfolio.auto_executor")
    execute = import_module("model_prediction.data_sources.polymarket_execute")
    if kind == "OrderSubmitUnknownError":
        return execute.OrderSubmitUnknownError(
            msg,
            idempotency_key=spec.get("idempotency_key") or "",
            market_slug=spec.get("market_slug") or "",
            leg=spec.get("leg") or "",
            detail=spec.get("detail") or "",
            intent_id=spec.get("intent_id"),
        )
    if kind == "ExecutionGateError":
        return execute.ExecutionGateError(msg, status_code=spec.get("status_code"))
    for module in (ae, execute, builtins):
        cls = getattr(module, kind, None)
        if isinstance(cls, type) and issubclass(cls, BaseException):
            try:
                return cls(msg)
            except TypeError:
                break
    return RuntimeError(f"{kind}: {msg}")


# --------------------------------------------------------------------------------------- the sealed run


class _FakeExecutor:
    """Stands in for ``PolymarketExecutor``: the buyer only constructs it; orders go through the faked
    ``execute_with_fill_log``. Anything else it is asked to do is a replay bug, so it fails loudly."""

    def __init__(self, *a: Any, **kw: Any) -> None:
        pass

    def execute(self, *a: Any, **kw: Any) -> Any:
        # The buyer hands this bound method to ``execute_with_fill_log``, which the replay fakes; it is
        # never called. Reached only if that fake is bypassed.
        raise ReplayMissError("replay: an order was sent to the executor; nothing may reach the exchange")

    def __getattr__(self, name: str) -> Any:
        raise ReplayMissError(f"replay: the executor's {name!r} was used; nothing may reach the exchange")


class _FakeClient:
    def __init__(self, feed: _Feed) -> None:
        self._feed = feed

    def snapshot(self, slug: str, *a: Any, **kw: Any) -> dict[str, Any]:
        entry = self._feed.next(str(slug))
        if entry is None:
            raise ReplayMissError(f"replay: no recorded snapshot for {slug}")
        if "raise" in entry:
            raise _exception_from(entry["raise"])
        return entry["ret"]


def _mark(fn: Callable[..., Any]) -> Callable[..., Any]:
    fn._replay_fake = True  # type: ignore[attr-defined]
    return fn


@contextlib.contextmanager
def _sealed() -> Iterator[None]:
    """No credentials in the environment and no way to open a connection while the replay runs."""
    saved_env = {
        k: os.environ.pop(k) for k in list(os.environ) if k.upper().startswith(REPLAY_ENV_STRIP_PREFIXES)
    }
    saved_flag = os.environ.pop(bc.ENV_FLAG, None)  # a replay must not capture itself
    import httpx

    originals: list[tuple[Any, str, Any]] = []

    def block(target: Any, name: str) -> None:
        originals.append((target, name, getattr(target, name)))

        def blocked(*a: Any, **kw: Any) -> Any:
            raise ReplayMissError("replay: network access is blocked")

        setattr(target, name, blocked)

    try:
        block(socket.socket, "connect")
        block(socket.socket, "connect_ex")
        block(httpx.Client, "send")
        block(httpx.AsyncClient, "send")
        yield
    finally:
        for target, name, original in reversed(originals):
            setattr(target, name, original)
        os.environ.update(saved_env)
        if saved_flag is not None:
            os.environ[bc.ENV_FLAG] = saved_flag


def _resolve_class(path: str) -> type:
    module, _, name = path.partition(":")
    obj: Any = import_module(module)
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


def _stub_rows(n: int) -> list[dict[str, Any]]:
    return [{"pick_id": f"__not_open_{i}", "status": "settled"} for i in range(n)]


def replay_pass(record: dict[str, Any], blobs: bc.BlobStore) -> dict[str, Any]:
    """Re-run one recorded buyer pass. Returns ``{"outputs", "misses", "note"}``; ``outputs`` has the
    shape ``buyer_capture.build_outputs`` records, so the two can be diffed directly."""
    kind = record.get("kind")
    if kind == "cancel_pass":
        return replay_cancel_pass(record)
    if kind != "buyer_pass":
        return {"outputs": None, "misses": [], "note": f"{kind} records carry facts only"}
    if record.get("truncated"):
        return {"outputs": None, "misses": [], "note": "record was truncated at capture (too large)"}

    ae = import_module("model_prediction.portfolio.auto_executor")
    config = bc.decode(blobs.get(record["config"]))
    inputs = record["inputs"]
    picks_ref = inputs["picks"]
    rows = [bc.decode(blobs.get(ref)) for ref in picks_ref["open"]] + _stub_rows(picks_ref["n_not_open"])
    misses: list[str] = []
    feeds = {
        name: _Feed(name, [bc.decode(e) for e in entries], misses)
        for name, entries in inputs["seams"].items()
    }

    def feed(name: str) -> _Feed:
        return feeds.get(name) or _Feed(name, [], misses)

    trace: list[dict[str, Any]] = []
    clock = [datetime.fromisoformat(t) for t in inputs["clock"]]
    clock_pos = [0]
    impl = ae.AutoPolymarketBuyer.evaluate_and_execute.__wrapped__
    impl_code = impl.__code__

    def ret_or_raise(entry: dict[str, Any] | None, default: Any = None) -> Any:
        if entry is None:
            return default
        if "raise" in entry:
            raise _exception_from(entry["raise"])
        return entry["ret"]

    @_mark
    def fake_now() -> datetime:
        caller = sys._getframe(1).f_code
        if caller is not impl_code or not clock:
            return clock[-1] if clock else datetime.now().astimezone()
        index = clock_pos[0]
        clock_pos[0] += 1
        if index >= len(clock):
            misses.append("utc_now (asked more often than recorded)")
            return clock[-1]
        return clock[index]

    @_mark
    def fake_totals(*a: Any, **kw: Any) -> tuple[float, float]:
        entry = feed("totals").next()
        value = ret_or_raise(entry, [0.0, 0.0])
        if kw.get("unreadable_rows") is not None and entry is not None:
            kw["unreadable_rows"].extend(entry.get("unreadable_rows") or [])
        return float(value[0]), float(value[1])

    @_mark
    def fake_plain(name: str, default: Any) -> Callable[..., Any]:
        @_mark
        def inner(*a: Any, **kw: Any) -> Any:
            return ret_or_raise(feed(name).next(), default)

        return inner

    @_mark
    def fake_slates(*a: Any, **kw: Any) -> list[Any]:
        feed("slate_capture").next()
        return []

    @_mark
    def fake_runs(*a: Any, **kw: Any) -> Any:
        return ret_or_raise(feed("daily_runs").next(), None)

    @_mark
    def fake_calibrate(model_id: Any, market: Any, prob: Any, *a: Any, **kw: Any) -> Any:
        from model_prediction.calibration_pipeline import ServingCalibration

        entry = feed("calibrate").next(f"{model_id}|{market}|{float(prob)!r}")
        if entry is None:  # not recorded: serve the raw probability, as the real function does on a problem
            return ServingCalibration(prob, prob, False, "identity", "replay_unrecorded")
        return ServingCalibration(**ret_or_raise(entry))

    @_mark
    def fake_decorate(row: dict[str, Any], *a: Any, **kw: Any) -> dict[str, Any]:
        entry = feed("decorate").next(str(row.get("pick_id") or ""))
        if entry is None:
            return {"quote": None, "quote_refusal_reason": "replay: no recorded quote"}
        if "raise" in entry:
            raise _exception_from(entry["raise"])
        return {"quote": entry.get("quote"), "quote_refusal_reason": entry.get("refusal")}

    @_mark
    def fake_kill_switch() -> bool:
        entry = feed("kill_switch").next()
        return True if entry is None else bool(ret_or_raise(entry))

    @_mark
    def fake_execute(execute: Any, *, ticket: Any = None, **kw: Any) -> dict[str, Any]:
        entry = feed("execute").next(getattr(ticket, "pick_id", ""))
        if entry is None:
            raise ReplayMissError(f"replay: no recorded order outcome for {getattr(ticket, 'pick_id', '?')}")
        return ret_or_raise(entry)

    @_mark
    def fake_record(*a: Any, **kw: Any) -> None:
        return None

    @_mark
    def fake_index() -> dict[str, Any]:
        entry = feed("bought_index").next()
        if entry is None:
            raise ReplayMissError("replay: no recorded bought index")
        if "raise" in entry:
            raise _exception_from(entry["raise"])
        return bc.decode(blobs.get(entry["ret"]))

    patches = bc._Patches()
    orders_mod = import_module("model_prediction.dashboard.orders")
    us = import_module("model_prediction.data_sources.polymarket_us")
    ledger = import_module("model_prediction.portfolio.auto_buyer_ledger")
    raised: BaseException | None = None
    result: Any = None
    note = ""
    with tempfile.TemporaryDirectory(prefix="buyer_replay_") as tmp, _sealed():
        try:
            patches.set(ae, "utc_now", fake_now)
            patches.set(ae, "_today_auto_buyer_totals", fake_totals)
            patches.set(ae, "_capture_missing_active_snapshot_slates", fake_slates)
            patches.set(ae, "_get_quarantined_underperforming_models", fake_plain("quarantine", {}))
            patches.set(ae, "_live_open_exposure", fake_plain("open_exposure", 0.0))
            patches.set(ae, "_load_pick_input_flags", fake_plain("input_flags", {}))
            patches.set(ae, "_load_pick_margin_engines", fake_plain("margin_engines", {}))
            patches.set(ae, "_load_pick_calibration_fields", fake_plain("calibration_fields", {}))
            patches.set(ae, "_read_daily_run_history", fake_runs)
            patches.set(ae, "calibrate_for_serving", fake_calibrate)
            patches.set(ae, "_live_buying_still_enabled", fake_kill_switch)
            patches.set(ae, "execute_with_fill_log", fake_execute)
            patches.set(ae, "PolymarketExecutor", _FakeExecutor)
            patches.set(ae, "CohortSkipRecorder", bc.make_trace_factory(trace))
            patches.set(orders_mod, "_decorate_pick", fake_decorate)
            patches.set(us, "PolymarketUSClient", lambda *a, **kw: _FakeClient(feed("snapshot")))
            patches.set(ledger, "record_auto_buy_execution", fake_record)
            patches.set(time, "sleep", _mark(lambda seconds: None))
            buyer_cls = _resolve_class(record.get("buyer_class", "")) if record.get("buyer_class") else None
            if buyer_cls is None or not issubclass(buyer_cls, ae.AutoPolymarketBuyer):
                buyer_cls = ae.AutoPolymarketBuyer
                note = "buyer class not found; replayed with AutoPolymarketBuyer"
            buyer = buyer_cls(config=config, data_root=Path(tmp))
            buyer._build_bought_index = fake_index
            _assert_sealed(ae, orders_mod, ledger)
            try:
                result = impl(buyer, rows)
            except BaseException as exc:  # noqa: BLE001 -- a raised pass is an outcome like any other
                raised = exc
        finally:
            patches.restore()
    if result is None:
        outputs = {"raised": bc.describe_exception(raised) if raised else None, "decisions": trace}
    else:
        outputs = bc.build_outputs(result, trace, raised)
    # Normalise through the recorder's own encoding so both sides compare like with like.
    return {"outputs": bc.decode(bc.encode(outputs)), "misses": misses, "note": note}


def _assert_sealed(ae: Any, orders_mod: Any, ledger: Any) -> None:
    """Refuse to run the decision loop unless every seam is a replay fake."""
    for owner, name in (
        (ae, "utc_now"),
        (ae, "_today_auto_buyer_totals"),
        (ae, "_capture_missing_active_snapshot_slates"),
        (ae, "calibrate_for_serving"),
        (ae, "_live_buying_still_enabled"),
        (ae, "execute_with_fill_log"),
        (orders_mod, "_decorate_pick"),
        (ledger, "record_auto_buy_execution"),
        (time, "sleep"),
    ):
        if not getattr(getattr(owner, name), "_replay_fake", False):
            raise RuntimeError(f"replay refused: {name} is not faked; nothing may touch the live system")
    if ae.PolymarketExecutor is not _FakeExecutor:
        raise RuntimeError("replay refused: the executor is not faked")


# ------------------------------------------------------------------------------------------- cancel pass


class _CancelFake:
    """Exchange answers for a replayed cancel run, from the record, in order."""

    def __init__(self, exchange: list[dict[str, Any]], misses: list[str]) -> None:
        self.snapshots = [e for e in exchange if e["op"] == "order_snapshots"]
        self.cancels = [e for e in exchange if e["op"] == "cancel"]
        self.misses = misses
        self.calls: list[dict[str, Any]] = []

    def order_snapshots(self, order_ids: list[str], *a: Any, **kw: Any) -> dict[str, Any]:
        for entry in self.snapshots:
            if entry["ids"] == list(order_ids):
                self.snapshots.remove(entry)
                if "raise" in entry:
                    raise _exception_from(entry["raise"])
                return entry["ret"]
        self.misses.append(f"order_snapshots:{order_ids}")
        raise ReplayMissError("replay: no recorded order read")

    def cancel(self, order_id: str, *a: Any, **kw: Any) -> Any:
        self.calls.append({"order_id": str(order_id)})
        for entry in self.cancels:
            if entry["order_id"] == str(order_id):
                self.cancels.remove(entry)
                if "raise" in entry:
                    raise _exception_from(entry["raise"])
                return {"status": "replayed"}
        self.misses.append(f"cancel:{order_id}")
        raise ReplayMissError("replay: no recorded cancel")


def replay_cancel_pass(record: dict[str, Any]) -> dict[str, Any]:
    """Re-run ``cancel_resting_live_fallbacks`` over the recorded due rows with a fake executor and a
    temp ledger. Replays the due/skip/cancel decisions, not the exchange."""
    ledger = import_module("model_prediction.portfolio.auto_buyer_ledger")
    params = record["params"]
    inputs = bc.decode(record["inputs"])
    misses: list[str] = []
    fake = _CancelFake(inputs["exchange"], misses)
    stops = deque(inputs.get("stop_calls") or [])

    def stop_before() -> bool:
        return stops.popleft() if stops else False

    now = datetime.fromisoformat(record["started_at_utc"])
    with tempfile.TemporaryDirectory(prefix="buyer_replay_") as tmp, _sealed():
        root = Path(tmp)
        with (root / "auto_buyer_ledger.jsonl").open("w", encoding="utf-8") as handle:
            for row in inputs["rows"]:
                handle.write(json.dumps(row) + "\n")
        try:
            summary: dict[str, Any] | None = ledger.cancel_resting_live_fallbacks(
                data_root=root,
                executor=fake,
                now=now,
                cancel_all=bool(params["cancel_all"]),
                start_lead_seconds=float(params["start_lead_seconds"]),
                skip_order_ids=frozenset(params.get("skip_order_ids") or ()),
                reason=str(params["reason"]),
                stop_before=stop_before if inputs.get("stop_calls") else None,
            )
            raised = None
        except BaseException as exc:  # noqa: BLE001
            summary, raised = None, exc
    outputs = {"summary": summary, "raised": bc.describe_exception(raised) if raised else None}
    return {"outputs": bc.decode(bc.encode(outputs)), "misses": misses, "note": ""}


# ---------------------------------------------------------------------------------------------- compare

_ORDER_KEYS = ("market_slug", "token_side", "limit_price", "shares", "cost_usd", "edge")


def _order_key(order: dict[str, Any] | None) -> tuple[Any, ...]:
    if not order:
        return ()
    return tuple(round(order[k], 6) if isinstance(order.get(k), float) else order.get(k) for k in _ORDER_KEYS)


def _by_pick(decisions: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    seen: dict[str, int] = defaultdict(int)
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for d in decisions:
        pid = str(d.get("pick_id") or "")
        out[(pid, seen[pid])] = d
        seen[pid] += 1
    return out


def diff_outputs(recorded: dict[str, Any], replayed: dict[str, Any]) -> list[dict[str, Any]]:
    """Differences between a pass's recorded and replayed outputs. Empty means identical."""
    diffs: list[dict[str, Any]] = []
    if "summary" in recorded or "summary" in replayed:  # a cancel pass
        if recorded.get("summary") != replayed.get("summary"):
            diffs.append(
                {
                    "what": "cancel summary",
                    "recorded": recorded.get("summary"),
                    "replayed": replayed.get("summary"),
                }
            )
        return diffs
    rec_d, rep_d = _by_pick(recorded.get("decisions") or []), _by_pick(replayed.get("decisions") or [])
    for key in sorted(set(rec_d) | set(rep_d)):
        a, b = rec_d.get(key), rep_d.get(key)
        sig_a = (a["outcome"], sorted(a["reasons"]), _order_key(a.get("order"))) if a else None
        sig_b = (b["outcome"], sorted(b["reasons"]), _order_key(b.get("order"))) if b else None
        if sig_a != sig_b:
            diffs.append({"what": "decision", "pick_id": key[0], "recorded": a, "replayed": b})
    rec_c, rep_c = recorded.get("counters") or {}, replayed.get("counters") or {}
    for name in sorted(set(rec_c) | set(rep_c)):
        va, vb = rec_c.get(name, 0), rep_c.get(name, 0)
        if isinstance(va, float) or isinstance(vb, float):
            same = abs(float(va) - float(vb)) < 1e-6
        else:
            same = va == vb
        if not same:
            diffs.append({"what": "counter", "name": name, "recorded": va, "replayed": vb})
    for name in ("live_halt_reason", "alarms", "raised"):
        if (recorded.get(name) or None) != (replayed.get(name) or None):
            diffs.append({"what": name, "recorded": recorded.get(name), "replayed": replayed.get(name)})
    return diffs


def _cents(value: Any) -> str:
    return f"{float(value) * 100:.0f}¢" if isinstance(value, (int, float)) else "-"


def _pct(value: Any) -> str:
    return f"{float(value) * 100:.1f}%" if isinstance(value, (int, float)) else "-"


def _describe_decision(d: dict[str, Any] | None) -> str:
    if d is None:
        return "(absent)"
    if d["outcome"] == "bought" and d.get("order"):
        o = d["order"]
        return f"bought {o.get('shares')} @ {_cents(o.get('limit_price'))} edge {_pct(o.get('edge'))}"
    reasons = ",".join(r.removeprefix("rejected_") for r in d.get("reasons") or []) or "no reason"
    notes = d.get("notes") or {}
    extra = (
        f" (ask {_cents(notes.get('ask'))}, edge {_pct(notes.get('live_edge'))})" if notes.get("ask") else ""
    )
    return f"{d['outcome']}: {reasons}{extra}"


# ------------------------------------------------------------------------------------------------ files


def _blob_store_for(path: Path, override: str | None) -> bc.BlobStore:
    if override:
        return bc.BlobStore(Path(override))
    root = path.parent.parent if path.parent.name == "passes" else path.parent
    return bc.BlobStore(root)


def iter_pass_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    files = sorted((target / "passes").glob("*.jsonl.gz")) if (target / "passes").is_dir() else []
    return files or sorted(target.glob("*.jsonl.gz"))


def compare_file(
    path: Path, since: str | None, blobs_override: str | None, limit: int | None
) -> list[dict[str, Any]]:
    store = _blob_store_for(path, blobs_override)
    rows: list[dict[str, Any]] = []
    for record in bc.iter_records(path):
        started = record.get("started_at_utc") or ""
        if since and started < since:
            continue
        row: dict[str, Any] = {
            "at": started,
            "pass": record.get("pass"),
            "kind": record.get("kind"),
            "file": path.name,
            "record": record,
        }
        if record.get("kind") not in ("buyer_pass", "cancel_pass"):
            row |= {"status": "FACTS", "diffs": [], "misses": [], "note": "stub pass (facts only)"}
            rows.append(row)
            continue
        try:
            replay = replay_pass(record, store)
        except Exception as exc:  # noqa: BLE001 -- one bad record must not hide the rest
            row |= {
                "status": "ERROR",
                "diffs": [],
                "misses": [],
                "note": f"{type(exc).__name__}: {exc}"[:200],
            }
            rows.append(row)
            continue
        if replay["outputs"] is None:
            row |= {"status": "SKIP", "diffs": [], "misses": [], "note": replay["note"]}
        else:
            diffs = diff_outputs(record["outputs"], replay["outputs"])
            row |= {
                "status": "MATCH" if not diffs and not replay["misses"] else "DIVERGED",
                "diffs": diffs,
                "misses": replay["misses"],
                "note": replay["note"],
                "replayed": replay["outputs"],
            }
        rows.append(row)
        if limit and len(rows) >= limit:
            break
    return rows


def format_table(rows: list[dict[str, Any]], *, verbose: bool = True) -> str:
    header = f"{'time (UTC)':<20} {'pass':<14} {'open':>4} {'bought':>6} {'replayed':>8} {'diffs':>5}  status"
    lines = [header, "-" * len(header)]
    for row in rows:
        rec = row["record"]
        out = rec.get("outputs") or {}
        n_open = len((rec.get("inputs") or {}).get("picks", {}).get("open", []))
        bought = sum(1 for d in out.get("decisions") or [] if d.get("outcome") == "bought")
        rep_bought = sum(
            1 for d in (row.get("replayed") or {}).get("decisions") or [] if d.get("outcome") == "bought"
        )
        lines.append(
            f"{str(row['at'])[:19]:<20} {row['pass']!s:<14} {n_open:>4} {bought:>6} {rep_bought:>8} "
            f"{len(row['diffs']):>5}  {row['status']}{(' - ' + row['note']) if row['note'] else ''}"
        )
        if verbose:
            for diff in row["diffs"]:
                if diff["what"] == "decision":
                    lines.append(
                        f"    {diff['pick_id']}: recorded {_describe_decision(diff['recorded'])}"
                        f" | replayed {_describe_decision(diff['replayed'])}"
                    )
                elif diff["what"] == "counter":
                    lines.append(
                        f"    {diff['name']}: recorded {diff['recorded']} | replayed {diff['replayed']}"
                    )
                else:
                    lines.append(
                        f"    {diff['what']}: recorded {diff.get('recorded')} | replayed {diff.get('replayed')}"
                    )
            for miss in row["misses"]:
                lines.append(f"    input not in the record: {miss}")
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row["status"]] += 1
    lines.append("")
    lines.append("  ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "no records")
    return "\n".join(lines)


def prune(root: Path, days: int, now: datetime | None = None) -> dict[str, int]:
    """Delete pass files older than ``days``, then blobs no remaining record refers to."""
    now = now or datetime.now().astimezone()
    removed_files = 0
    cutoff = now.timestamp() - days * 86400
    for path in iter_pass_files(root):
        if path.stat().st_mtime < cutoff:
            path.unlink()
            removed_files += 1
    live: set[str] = set()
    for path in iter_pass_files(root):
        for record in bc.iter_records(path):
            for key in ("config", "state"):
                if record.get(key):
                    live.add(record[key])
            live.update((record.get("inputs") or {}).get("picks", {}).get("open", []))
            for entry in ((record.get("inputs") or {}).get("seams") or {}).get("bought_index", []):
                if isinstance(entry.get("ret"), str):
                    live.add(entry["ret"])
    store = bc.BlobStore(root)
    removed_blobs = 0
    for blob in list(store.root.rglob("*.json.gz")) if store.root.exists() else []:
        ref = f"{blob.parent.parent.name}-{blob.name.removesuffix('.json.gz')}"
        if ref not in live:
            blob.unlink()
            removed_blobs += 1
    return {"files": removed_files, "blobs": removed_blobs}


def stats(root: Path) -> str:
    lines = []
    total = 0
    for path in iter_pass_files(root):
        size = path.stat().st_size
        n = sum(1 for _ in bc.iter_records(path))
        total += size
        lines.append(
            f"{path.name:<34} {n:>6} records {size / 1024:>9.1f} KiB  {size / max(n, 1):>8.0f} B/record"
        )
    blob_bytes = (
        sum(p.stat().st_size for p in (root / "blobs").rglob("*.gz")) if (root / "blobs").exists() else 0
    )
    lines.append(f"pass files {total / 1024:.1f} KiB, blobs {blob_bytes / 1024:.1f} KiB")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="buyer_replay", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    cmp_p = sub.add_parser("compare", help="replay captured passes and diff them against what they did")
    cmp_p.add_argument("path", type=Path, help="a pass file, or the decision_capture directory")
    cmp_p.add_argument("--since", help="only records starting at or after this UTC timestamp (ISO)")
    cmp_p.add_argument("--blobs", help="blob directory (default: next to the passes directory)")
    cmp_p.add_argument("--limit", type=int, default=None)
    cmp_p.add_argument("--quiet", action="store_true", help="table only, no per-pick differences")
    cmp_p.add_argument("--json", action="store_true", help="print machine-readable results")
    st_p = sub.add_parser("stats", help="record counts and bytes per file")
    st_p.add_argument("path", type=Path)
    pr_p = sub.add_parser("prune", help="delete pass files older than --days and unreferenced blobs")
    pr_p.add_argument("path", type=Path)
    pr_p.add_argument("--days", type=int, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "stats":
        print(stats(args.path))
        return 0
    if args.cmd == "prune":
        print(json.dumps(prune(args.path, args.days)))
        return 0
    rows: list[dict[str, Any]] = []
    for path in iter_pass_files(args.path):
        rows += compare_file(path, args.since, args.blobs, args.limit)
    if args.json:
        print(
            json.dumps(
                [{k: v for k, v in r.items() if k not in ("record", "replayed")} for r in rows], default=str
            )
        )
    else:
        print(format_table(rows, verbose=not args.quiet))
    return 1 if any(r["status"] in ("DIVERGED", "ERROR") for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
