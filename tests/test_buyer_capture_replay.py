"""Per-pass decision capture and offline replay of the auto-buyer (buyer_capture / buyer_replay).

Nothing here reaches an exchange or the network: quote resolution is faked at the seam the capture
records (``dashboard.orders._decorate_pick``), the order path at ``execute_with_fill_log``, and the
replay itself runs under a guard that raises on any socket connect or httpx send.

Round-trip tests run the real buyer with capture on, replay the record it wrote, and require identical
decisions. A fixture written by hand would only prove the replay reads what its author imagined.
"""

from __future__ import annotations

import json
import re
import socket
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from model_prediction import auto_buyer_cancel_worker as worker
from model_prediction.calibration_pipeline import ServingCalibration
from model_prediction.data_sources import polymarket_execute as pe
from model_prediction.domain import iso_utc, utc_now
from model_prediction.portfolio import auto_buyer_ledger, auto_executor, buyer_capture, buyer_replay

SPREAD_V7 = "ncaab-spread-v7"
LIVE_COHORT = auto_executor.BuyCohort(SPREAD_V7, "ncaab", "spread", 0.05, 0.12, "live")
PAPER_COHORT = auto_executor.BuyCohort(SPREAD_V7, "ncaab", "spread", 0.05, 0.12, "paper")
CREDS = {
    "POLYMARKET_KEY_ID": "test-key-id-8f3a",
    "POLYMARKET_SECRET_KEY": "c2VjcmV0LXNlY3JldC1zZWNyZXQtc2VjcmV0LXNlY3JldA==",
}
FORBIDDEN = re.compile(
    r"authori[sz]ation|signature|secret|passw|cookie|private|api[_-]?key|key[_-]?id|x-pm-|bearer",
    re.IGNORECASE,
)


# ----------------------------------------------------------------------------------------- helpers


def _row(
    pick_id: str, event: str, *, ask: float = 0.51, start_minutes: float = 20.0, **extra: Any
) -> dict[str, Any]:
    now = utc_now()
    row = {
        "pick_id": pick_id,
        "event_id": event,
        "model_version": SPREAD_V7,
        "league": "ncaab",
        "market_type": "spread",
        "selection": "home",
        "status": "open",
        "decision": "CALL",
        "reason_code": "FLAT_CALL",
        "edge": "0.07",
        "line": -3.5,
        "model_probability": 0.58,
        "model_probability_raw": 0.58,
        "calibration_method": "identity",
        "market_probability": ask,
        "units": 2.0,
        "home_team": f"{event} home",
        "away_team": f"{event} away",
        "market_slug": f"asc-cbb-{event}-2026-11-25-neg-3pt5",
        "token_side": "long",
        "test_ask": ask,
        "created_at_utc": iso_utc(now - timedelta(minutes=1)),
        "event_start_utc": iso_utc(now + timedelta(minutes=start_minutes)),
        "market_quote_provenance": "archived_two_sided_bbo",
        "market_quote_timestamp_valid": "True",
        "market_quote_observed_at_utc": iso_utc(now - timedelta(minutes=2)),
        "market_snapshot_hash": "abc",
        "market_snapshot_archive_path": "archive.jsonl",
    }
    row.update(extra)
    return row


def _quote(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "market_slug": row["market_slug"],
        "side": "long",
        "ask": row["test_ask"],
        "bid": row["test_ask"] - 0.02,
        "ask_size": 40.0,
        "observed_at_utc": iso_utc(utc_now()),
        "age_seconds": 3,
        "fresh": True,
        "market_state": "MARKET_STATE_OPEN",
        "event_start_utc": row["event_start_utc"],
    }


@pytest.fixture(autouse=True)
def _seams(monkeypatch, tmp_path):
    """The buyer's outside world, faked where it lives; capture records through whatever is installed."""
    buyer_capture.STATS.update(written=0, errors=0, over_budget=0, truncated=0, skipped_busy=0)
    # No credentials in the environment: with POLYMARKET_KEY_ID set a live pass reads the account's
    # positions for its dedup index, a real GET. And nothing here may open a connection at all.
    for name in CREDS:
        monkeypatch.delenv(name, raising=False)

    def no_http(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("tests must never reach the network")

    monkeypatch.setattr(httpx.Client, "send", no_http)
    monkeypatch.delenv(buyer_capture.ENV_FLAG, raising=False)
    monkeypatch.setattr(auto_executor, "AUTO_BUYER_STATE_FILE", tmp_path / "no_state.json")
    monkeypatch.setattr(
        auto_executor,
        "calibrate_for_serving",
        lambda _m, _k, probability, **_kw: ServingCalibration(
            probability, probability, False, "identity", "test_isolation"
        ),
    )
    monkeypatch.setattr(auto_executor, "_load_pick_input_flags", lambda *_a, **_k: {})
    monkeypatch.setattr(
        auto_executor, "_load_pick_margin_engines", lambda ids, *_a, **_k: {pid: ["v7"] for pid in ids}
    )
    monkeypatch.setattr(auto_buyer_ledger, "log_auto_buyer_event", lambda *a, **k: None)
    rows_by_pick: dict[str, dict[str, Any]] = {}

    def decorate(row: dict[str, Any], *a: Any, **k: Any) -> dict[str, Any]:
        full = rows_by_pick.get(str(row.get("pick_id")), row)
        return {"quote": _quote(full), "quote_refusal_reason": None}

    monkeypatch.setattr("model_prediction.dashboard.orders._decorate_pick", decorate)
    return rows_by_pick


def _enable(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv(buyer_capture.ENV_FLAG, "1")


def _config(**overrides: Any) -> auto_executor.AutoExecutionConfig:
    kwargs: dict[str, Any] = {
        "mode": "paper",
        "execute_live": False,
        "unit_value_usd": 5.0,
        "max_game_stake_usd": 25.0,
        "max_daily_spend_usd": 500.0,
        "whitelisted_models": (),
        "disabled_sport_markets": (("ncaab", "spread"),),
        "cohorts": (PAPER_COHORT,),
        "edge_scaled_sizing_enabled": False,
        "require_model_timestamp": True,
        "capture_missing_slates": False,
        "dedup_own_ledger_only": True,
    }
    kwargs.update(overrides)
    return auto_executor.AutoExecutionConfig(**kwargs)


def _live_config(**overrides: Any) -> auto_executor.AutoExecutionConfig:
    return _config(mode="live", execute_live=True, cohorts=(LIVE_COHORT,), **overrides)


def _buyer(tmp_path: Path, config: auto_executor.AutoExecutionConfig) -> auto_executor.AutoPolymarketBuyer:
    return auto_executor.AutoPolymarketBuyer(config=config, data_root=tmp_path)


def _paper_ledger_row(pick_id: str, event: str) -> dict[str, Any]:
    return {
        "pick_id": pick_id,
        "order_id": f"PAPER-{pick_id}",
        "order_ids": [f"PAPER-{pick_id}"],
        "event_id": event,
        "selection": "home",
        "market_type": "spread",
        "market_slug": f"asc-cbb-{event}-2026-11-25-neg-3pt5",
        "token_side": "long",
        "home_team": f"{event} home",
        "away_team": f"{event} away",
        "event_start_utc": iso_utc(utc_now() + timedelta(minutes=20)),
        "executed_at_utc": iso_utc(utc_now()),
        "status": "open",
        "result": "open",
        "order_state": "ORDER_STATE_FILLED",
        "shares": 10.0,
        "cost_usd": 5.1,
        "entry_price": 0.51,
    }


def _write_paper_ledger(tmp_path: Path, rows: list[dict[str, Any]]) -> None:
    path = tmp_path / "paper_auto_buyer" / "auto_buyer_ledger.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _pass_rows() -> list[dict[str, Any]]:
    """One candidate per interesting outcome, plus noise the capture counts but does not store."""
    return [
        _row("p-buy", "g1"),
        _row("p-low", "g2", ask=0.56),  # live edge 2%: below the cohort floor
        _row("p-high", "g3", ask=0.40),  # live edge 18%: above the cohort ceiling
        _row("p-dup", "g4"),  # already in the paper ledger
        _row("p-stale", "g5", created_at_utc=iso_utc(utc_now() - timedelta(days=3))),
        _row("p-far", "g6", start_minutes=3000.0),
        _row("p-settled", "g7", status="settled"),
    ]


def _capture_files(tmp_path: Path, role: str) -> list[Path]:
    return sorted((tmp_path / "logs" / "decision_capture" / "passes").glob(f"*.{role}.jsonl.gz"))


def _records(tmp_path: Path, role: str) -> list[dict[str, Any]]:
    return [r for f in _capture_files(tmp_path, role) for r in buyer_capture.iter_records(f)]


def _store(tmp_path: Path) -> buyer_capture.BlobStore:
    return buyer_capture.BlobStore(tmp_path / "logs" / "decision_capture")


def _signature(result: Any) -> dict[str, Any]:
    """What a pass produced, with the wall-clock fields left out."""
    skip = {"timestamp_utc", "submitted_at_utc", "quote_observed_at_utc"}

    def orders(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in o.items() if k not in skip} for o in items]

    counters = {k: v for k, v in vars(result).items() if isinstance(v, (int, float))}
    return {
        "counters": counters,
        "dry": orders(result.dry_run_orders),
        "submitted": orders(result.submitted_orders),
        "alarms": [a["alarm"] for a in result.alarms],
        "skips": [(s["pick_id"], s["reason"]) for s in result.cohort_skips],
    }


def _outcomes(record: dict[str, Any]) -> dict[str, tuple[str, list[str]]]:
    return {d["pick_id"]: (d["outcome"], d["reasons"]) for d in record["outputs"]["decisions"]}


# ------------------------------------------------------------------------------------ switches


def test_capture_is_off_unless_the_state_flag_is_boolean_true(tmp_path):
    assert buyer_capture.capture_enabled({"decision_capture": True}) is True
    for value in ("true", 1, "1", None, False, "yes"):
        assert buyer_capture.capture_enabled({"decision_capture": value}) is False
    assert buyer_capture.capture_enabled({}) is False


def test_capture_off_changes_nothing_and_leaves_no_trace(tmp_path):
    originals = {
        n: getattr(auto_executor, n) for n in ("_today_auto_buyer_totals", "calibrate_for_serving", "utc_now")
    }
    rows = _pass_rows()
    result = _buyer(tmp_path, _config()).evaluate_and_execute([dict(r) for r in rows])
    assert result.dry_run_orders and not (tmp_path / "logs" / "decision_capture").exists()
    assert {n: getattr(auto_executor, n) for n in originals} == originals
    assert buyer_capture.STATS["written"] == 0


def test_state_file_flag_turns_capture_on(monkeypatch, tmp_path):
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"decision_capture": True, "enabled": True}), encoding="utf-8")
    monkeypatch.setattr(auto_executor, "AUTO_BUYER_STATE_FILE", state)
    _buyer(tmp_path, _config()).evaluate_and_execute([_row("a", "g1")])
    assert len(_records(tmp_path, "paper")) == 1


# ------------------------------------------------------------------------ round trip: paper pass


def test_paper_pass_round_trips_to_identical_decisions(monkeypatch, tmp_path):
    rows = _pass_rows()
    _write_paper_ledger(tmp_path, [_paper_ledger_row("p-dup", "g4")])
    baseline = _buyer(tmp_path, _config()).evaluate_and_execute([dict(r) for r in rows])

    _enable(monkeypatch, tmp_path)
    captured = _buyer(tmp_path, _config()).evaluate_and_execute([dict(r) for r in rows])
    assert _signature(captured) == _signature(baseline), "capture must not change the pass"

    (record,) = _records(tmp_path, "paper")
    assert record["kind"] == "buyer_pass" and record["pass"] == "cohort_paper"
    assert record["inputs"]["picks"]["n_not_open"] == 1
    assert len(record["inputs"]["picks"]["open"]) == 6
    got = _outcomes(record)
    assert got["p-buy"][0] == "bought"
    assert got["p-low"] == ("rejected", ["rejected_low_edge"])
    assert got["p-high"] == ("rejected", ["rejected_unrealistic_edge"])
    assert got["p-dup"] == ("rejected", ["rejected_dedup"])
    assert got["p-stale"] == ("rejected", ["rejected_stale_model"])
    assert got["p-far"] == ("rejected", ["rejected_future_slate"])
    assert "p-settled" not in got

    replay = buyer_replay.replay_pass(record, _store(tmp_path))
    assert replay["misses"] == []
    assert buyer_replay.diff_outputs(record["outputs"], replay["outputs"]) == []
    # The replay did its own arithmetic: the order it priced is the one the pass sent.
    (bought,) = [d for d in replay["outputs"]["decisions"] if d["outcome"] == "bought"]
    assert bought["order"]["limit_price"] == 0.51 and bought["order"]["edge"] == pytest.approx(0.07)


def test_replay_computes_rather_than_echoes(monkeypatch, tmp_path):
    rows = _pass_rows()
    _write_paper_ledger(tmp_path, [_paper_ledger_row("p-dup", "g4")])
    _enable(monkeypatch, tmp_path)
    _buyer(tmp_path, _config()).evaluate_and_execute([dict(r) for r in rows])
    (record,) = _records(tmp_path, "paper")
    store = _store(tmp_path)

    # Outputs stripped: the replay still produces every decision.
    stripped = {**record, "outputs": {}}
    assert _outcomes({"outputs": buyer_replay.replay_pass(stripped, store)["outputs"]}) == _outcomes(record)

    # A recorded ask moved from 51 to 60 cents: the same code now sees no edge on that candidate.
    tampered = json.loads(json.dumps(record))
    for entry in tampered["inputs"]["seams"]["decorate"]:
        if entry["key"] == "p-buy":
            entry["quote"]["ask"] = 0.60
    replay = buyer_replay.replay_pass(tampered, store)
    assert _outcomes({"outputs": replay["outputs"]})["p-buy"] == ("rejected", ["rejected_low_edge"])
    diffs = buyer_replay.diff_outputs(record["outputs"], replay["outputs"])
    assert any(d["what"] == "decision" and d["pick_id"] == "p-buy" for d in diffs)


def test_unrecorded_input_is_reported_as_a_miss_not_invented(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    _buyer(tmp_path, _config()).evaluate_and_execute([_row("a", "g1")])
    (record,) = _records(tmp_path, "paper")
    del record["inputs"]["seams"]["decorate"]
    replay = buyer_replay.replay_pass(record, _store(tmp_path))
    assert any(m.startswith("decorate") for m in replay["misses"])
    assert _outcomes({"outputs": replay["outputs"]})["a"][0] == "rejected"


# -------------------------------------------------------------------------- round trip: live pass


class _Exchange:
    """Replaces ``execute_with_fill_log``: per pick id an outcome, a callable, or an exception."""

    def __init__(self, script: dict[str, Any]) -> None:
        self.script = script
        self.sent: list[str] = []

    def __call__(self, execute: Any, *, ticket: Any = None, **kw: Any) -> dict[str, Any]:
        self.sent.append(ticket.pick_id)
        outcome = self.script[ticket.pick_id]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _sub(ticket_pick: str, shares: float = 9.0) -> dict[str, Any]:
    return {
        "status": "submitted",
        "order_id": f"ioc-{ticket_pick}",
        "order_ids": [f"ioc-{ticket_pick}"],
        "order_state": "ORDER_STATE_FILLED",
        "filled_size_shares": shares,
        "estimated_filled_cost_usd": round(shares * 0.51, 2),
        "fill_known": True,
        "intent_id": f"intent-{ticket_pick}",
        "idempotency_key": f"mp-{ticket_pick}-p",
        # Everything a response could carry that must never reach the record:
        "headers": {"Authorization": "Bearer should-not-be-stored"},
        "signature": "sig-should-not-be-stored",
    }


def test_live_pass_round_trips_including_gate_refusal_and_halt(monkeypatch, tmp_path):
    rows = [_row("l1-ok", "g1"), _row("l2-gate", "g2"), _row("l3-unk", "g3"), _row("l4-after", "g4")]
    script = {
        "l1-ok": _sub("l1-ok"),
        "l2-gate": pe.ExecutionGateError("live ask moved", status_code=None),
        "l3-unk": pe.OrderSubmitUnknownError(
            "read timed out",
            idempotency_key="mp-l3-unk-p",
            market_slug=rows[2]["market_slug"],
            leg="primary",
            intent_id="i3",
        ),
    }
    exchange = _Exchange(script)
    monkeypatch.setattr(auto_executor, "execute_with_fill_log", exchange)
    _enable(monkeypatch, tmp_path)
    result = _buyer(tmp_path, _live_config()).evaluate_and_execute([dict(r) for r in rows])
    assert exchange.sent == ["l1-ok", "l2-gate", "l3-unk"]
    assert result.live_halt_reason == "submit_unknown"

    (record,) = _records(tmp_path, "live")
    got = _outcomes(record)
    assert got["l1-ok"][0] == "bought"
    assert got["l2-gate"] == ("rejected", ["gate_refused"])
    assert got["l3-unk"][0] == "unknown_outcome"  # the order may exist; the pass halts on it
    assert got["l4-after"] == ("not_reached", ["halted:submit_unknown"])

    # Replay with the exchange faked from the record: nothing in `exchange` is touched again.
    exchange.sent.clear()
    replay = buyer_replay.replay_pass(record, _store(tmp_path))
    assert exchange.sent == []
    assert replay["misses"] == []
    assert buyer_replay.diff_outputs(record["outputs"], replay["outputs"]) == []
    assert replay["outputs"]["live_halt_reason"] == "submit_unknown"


def test_kill_switch_reads_replay_in_order(monkeypatch, tmp_path):
    rows = [_row("k1", "g1"), _row("k2", "g2")]
    answers = iter([True, False])
    monkeypatch.setattr(auto_executor, "_live_buying_still_enabled", lambda: next(answers))
    exchange = _Exchange({"k1": _sub("k1"), "k2": _sub("k2")})
    monkeypatch.setattr(auto_executor, "execute_with_fill_log", exchange)
    _enable(monkeypatch, tmp_path)
    config = _live_config(recheck_enabled_before_submit=True)
    result = _buyer(tmp_path, config).evaluate_and_execute([dict(r) for r in rows])
    assert result.live_halt_reason == "kill_switch" and exchange.sent == ["k1"]
    (record,) = _records(tmp_path, "live")
    assert [e["ret"] for e in record["inputs"]["seams"]["kill_switch"]] == [True, False]
    replay = buyer_replay.replay_pass(record, _store(tmp_path))
    assert buyer_replay.diff_outputs(record["outputs"], replay["outputs"]) == []
    assert replay["outputs"]["live_halt_reason"] == "kill_switch"


def test_quote_refresh_429_then_answer_replays(monkeypatch, tmp_path):
    """A stale quote is refreshed through ``PolymarketUSClient.snapshot``: a 429 then a fresh ask."""
    row = _row("r1", "g1", ask=0.51)
    stale = {**_quote(row), "fresh": False, "age_seconds": 9000, "ask": 0.60}
    monkeypatch.setattr(
        "model_prediction.dashboard.orders._decorate_pick",
        lambda r, *a, **k: {"quote": dict(stale), "quote_refusal_reason": None},
    )
    calls: list[str] = []

    class _Client:
        def snapshot(self, slug: str, observed_at: Any = None) -> dict[str, Any]:
            calls.append(slug)
            if len(calls) == 1:
                request = httpx.Request("GET", "http://x.invalid/")
                raise httpx.HTTPStatusError(
                    "429", request=request, response=httpx.Response(429, request=request)
                )
            return {
                "observed_at_utc": iso_utc(utc_now()),
                "market_state": "MARKET_STATE_OPEN",
                "event_start_utc": row["event_start_utc"],
                "long": {"ask": 0.51, "bid": 0.49},
                "short": {"ask": 0.50},
                "headers": {"x-pm-signature": "nope"},
            }

    monkeypatch.setattr("model_prediction.data_sources.polymarket_us.PolymarketUSClient", _Client)
    monkeypatch.setattr(auto_executor.time, "sleep", lambda *_a: None)
    _enable(monkeypatch, tmp_path)
    result = _buyer(tmp_path, _config()).evaluate_and_execute([dict(row)])
    # First candidate eats the 429 (breaker trips), so it is stale-rejected; the record keeps both facts.
    (record,) = _records(tmp_path, "paper")
    assert len(record["inputs"]["seams"]["snapshot"]) >= 1
    replay = buyer_replay.replay_pass(record, _store(tmp_path))
    assert replay["misses"] == []
    assert buyer_replay.diff_outputs(record["outputs"], replay["outputs"]) == []
    assert (
        _signature(result)["counters"]["rejected_stale_quote"]
        == replay["outputs"]["counters"]["rejected_stale_quote"]
    )


# -------------------------------------------------------------------- the failing capture rule


@pytest.mark.parametrize(
    "target",
    [
        "append_record",
        "BlobStore.put_encoded",
        "encode",
        "PassRecorder.snapshot_picks",
        "PassRecorder._add",
        "_Patches.set",
        "PassRecorder.finish",
        "make_trace_factory",
        "_read_state",
        "PassRecorder.__init__",
        "_order_summary",  # inside the per-row trace
    ],
)
def test_a_failing_capture_never_changes_the_pass(monkeypatch, tmp_path, target):
    rows = _pass_rows()
    _write_paper_ledger(tmp_path, [_paper_ledger_row("p-dup", "g4")])
    baseline = _signature(_buyer(tmp_path, _config()).evaluate_and_execute([dict(r) for r in rows]))
    originals = {
        n: getattr(auto_executor, n) for n in ("_today_auto_buyer_totals", "utc_now", "CohortSkipRecorder")
    }

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("capture exploded")

    owner_name, _, attr = target.rpartition(".")
    owner = getattr(buyer_capture, owner_name) if owner_name else buyer_capture
    monkeypatch.setattr(owner, attr, boom)
    _enable(monkeypatch, tmp_path)
    result = _buyer(tmp_path, _config()).evaluate_and_execute([dict(r) for r in rows])

    assert _signature(result) == baseline
    assert buyer_capture.STATS["errors"] >= 1
    assert {n: getattr(auto_executor, n) for n in originals} == originals, "patches must be restored"


def test_capture_hook_failure_inside_a_seam_is_swallowed(monkeypatch, tmp_path):
    """A seam's own recording step raising (not the buyer's call) must not reach the buyer."""
    rows = _pass_rows()
    baseline = _signature(_buyer(tmp_path, _config()).evaluate_and_execute([dict(r) for r in rows]))
    monkeypatch.setattr(buyer_capture, "encode", lambda obj: (_ for _ in ()).throw(ValueError("no")))
    _enable(monkeypatch, tmp_path)
    assert _signature(_buyer(tmp_path, _config()).evaluate_and_execute([dict(r) for r in rows])) == baseline


def test_an_exception_in_the_pass_propagates_and_is_recorded(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)

    def broken(self: Any) -> Any:
        raise auto_executor.BoughtIndexUnavailableError("a dedup source could not be read")

    monkeypatch.setattr(auto_executor.AutoPolymarketBuyer, "_build_bought_index", broken)
    with pytest.raises(auto_executor.BoughtIndexUnavailableError):
        _buyer(tmp_path, _config()).evaluate_and_execute([_row("a", "g1")])
    (record,) = _records(tmp_path, "paper")
    assert record["outputs"]["raised"]["type"] == "BoughtIndexUnavailableError"
    replay = buyer_replay.replay_pass(record, _store(tmp_path))
    assert replay["outputs"]["raised"]["type"] == "BoughtIndexUnavailableError"


# ----------------------------------------------------------------------------- secrets, sealing


def test_no_secret_key_or_value_reaches_the_capture(monkeypatch, tmp_path):
    rows = [_row("s1", "g1")]
    monkeypatch.setattr(auto_executor, "execute_with_fill_log", _Exchange({"s1": _sub("s1")}))
    _enable(monkeypatch, tmp_path)
    _buyer(tmp_path, _live_config()).evaluate_and_execute([dict(r) for r in rows])
    for name, value in CREDS.items():
        monkeypatch.setenv(name, value)  # set after the pass: the scan below looks for them in the files
    (record,) = _records(tmp_path, "live")
    root = tmp_path / "logs" / "decision_capture"
    import gzip

    texts = [json.dumps(record)]
    texts += [gzip.decompress(p.read_bytes()).decode("utf-8") for p in root.rglob("*.json.gz")]
    blob = "\n".join(texts)
    assert "should-not-be-stored" not in blob
    for value in CREDS.values():
        assert value not in blob

    def keys(o: Any) -> Any:
        if isinstance(o, dict):
            for k, v in o.items():
                yield k
                yield from keys(v)
        elif isinstance(o, list):
            for x in o:
                yield from keys(x)

    leaked = [k for k in keys(json.loads(blob.split("\n", 1)[0])) if FORBIDDEN.search(str(k))]
    assert leaked == []
    assert not FORBIDDEN.search(" ".join(re.findall(r'"([A-Za-z_\-]+)":', blob)))


def test_replay_runs_sealed_and_restores_the_environment(monkeypatch):
    monkeypatch.setenv("POLYMARKET_KEY_ID", "k")
    with buyer_replay._sealed():
        import os

        assert "POLYMARKET_KEY_ID" not in os.environ
        with pytest.raises(buyer_replay.ReplayMissError):
            socket.create_connection(("127.0.0.1", 9), timeout=0.2)
        with pytest.raises(buyer_replay.ReplayMissError):
            httpx.get("http://127.0.0.1:9/")
    import os

    assert os.environ["POLYMARKET_KEY_ID"] == "k"


def test_replay_refuses_to_run_unsealed():
    ae = auto_executor
    with pytest.raises(RuntimeError, match="replay refused"):
        buyer_replay._assert_sealed(
            ae, __import__("model_prediction.dashboard.orders", fromlist=["x"]), auto_buyer_ledger
        )


def test_replay_writes_no_ledger_and_no_file_outside_a_temp_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(auto_executor, "execute_with_fill_log", _Exchange({"w1": _sub("w1")}))
    _enable(monkeypatch, tmp_path)
    _buyer(tmp_path, _live_config()).evaluate_and_execute([_row("w1", "g1")])
    (record,) = _records(tmp_path, "live")
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    ledger_before = (tmp_path / "auto_buyer_ledger.jsonl").read_text(encoding="utf-8")
    monkeypatch.delenv(buyer_capture.ENV_FLAG)
    buyer_replay.replay_pass(record, _store(tmp_path))
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before
    assert (tmp_path / "auto_buyer_ledger.jsonl").read_text(encoding="utf-8") == ledger_before


# --------------------------------------------------------------------- golden: hand-written record


def test_golden_synthetic_record_replays_to_known_decisions(tmp_path):
    """A recorded pass written by hand (the layout in the design note), replayed with no capture run."""
    store = buyer_capture.BlobStore(tmp_path)
    start = "2026-12-05T23:00:00+00:00"
    now = "2026-12-05T22:40:00+00:00"
    config = _config()
    cfg_ref = store.put("cfg", config)

    def row(pick_id: str, event: str, slug: str) -> dict[str, Any]:
        return {
            "pick_id": pick_id,
            "event_id": event,
            "model_version": SPREAD_V7,
            "league": "ncaab",
            "market_type": "spread",
            "selection": "home",
            "status": "open",
            "decision": "CALL",
            "line": -3.5,
            "model_probability": 0.58,
            "units": 2.0,
            "home_team": f"{event} home",
            "away_team": f"{event} away",
            "market_slug": slug,
            "created_at_utc": "2026-12-05T22:35:00+00:00",
            "event_start_utc": start,
            "edge": "0.07",
            "market_quote_provenance": "archived_two_sided_bbo",
            "market_quote_timestamp_valid": "True",
            "market_quote_observed_at_utc": "2026-12-05T22:34:00+00:00",
            "market_snapshot_hash": "abc",
            "market_snapshot_archive_path": "archive.jsonl",
        }

    rows = [row("g-a", "e1", "slug-a"), row("g-b", "e2", "slug-b"), row("g-c", "e3", "slug-c")]
    index = {
        "pick_ids": {"g-c"},
        "market_sides": set(),
        "event_selections": set(),
        "event_markets": set(),
        "matchup_markets": set(),
        "matchup_selections": set(),
        "held_slugs": set(),
        "held_events": set(),
        "partially_filled": {},
        "partial_contracts": {},
        "game_exposure": {},
        "unreadable_game_rows": {},
        "ledger_pick_ids": set(),
    }

    def quote(slug: str, ask: float) -> dict[str, Any]:
        return {
            "market_slug": slug,
            "side": "long",
            "ask": ask,
            "fresh": True,
            "age_seconds": 2,
            "market_state": "MARKET_STATE_OPEN",
            "observed_at_utc": now,
            "event_start_utc": start,
        }

    record = {
        "v": 1,
        "kind": "buyer_pass",
        "pass": "cohort_paper",
        "book": "paper",
        "buyer_class": "model_prediction.portfolio.auto_executor:AutoPolymarketBuyer",
        "config": cfg_ref,
        "inputs": {
            "picks": {"open": [store.put("row", r) for r in rows], "n_total": 4, "n_not_open": 1},
            "clock": [now, now, now, now, now, now],
            "seams": {
                "totals": [{"ret": [0.0, 0.0], "unreadable_rows": []}],
                "quarantine": [{"ret": {}}],
                "input_flags": [{"ret": {}}],
                "margin_engines": [{"ret": {"g-a": ["v7"], "g-b": ["v7"], "g-c": ["v7"]}}],
                "bought_index": [{"ret": store.put("idx", index)}],
                "decorate": [
                    {"key": "g-a", "quote": quote("slug-a", 0.51), "refusal": None},
                    {"key": "g-b", "quote": quote("slug-b", 0.57), "refusal": None},
                ],
                "calibrate": [
                    {
                        "key": f"{SPREAD_V7}|spread|0.58",
                        "ret": {
                            "probability": 0.58,
                            "raw_probability": 0.58,
                            "applied": False,
                            "method": "identity",
                            "reason": "none",
                        },
                    }
                ]
                * 2,  # one call per candidate that reached the probability gate
            },
        },
        "outputs": {},
    }
    replay = buyer_replay.replay_pass(record, store)
    got = {d["pick_id"]: (d["outcome"], d["reasons"]) for d in replay["outputs"]["decisions"]}
    assert got == {
        "g-a": ("bought", []),
        "g-b": ("rejected", ["rejected_low_edge"]),
        "g-c": ("rejected", ["rejected_dedup"]),
    }
    (order,) = replay["outputs"]["orders"]
    assert (order["limit_price"], order["shares"], order["cost_usd"]) == (0.51, 19.61, 10.0)
    assert replay["outputs"]["counters"]["rejected_not_open"] == 1
    assert replay["outputs"]["counters"]["total_evaluated"] == 4
    assert replay["misses"] == []


# ------------------------------------------------------------------------------ cancel pass


class _Strict:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def order_snapshots(self, order_ids: list[str]) -> dict[str, Any]:
        self.calls.append(("order_snapshots", list(order_ids)))
        return {
            "status": "live",
            "orders": [
                {"order_id": o, "order_state": "ORDER_STATE_NEW", "cum_quantity": 0.0} for o in order_ids
            ],
            "headers": {"Authorization": "x"},
        }

    def cancel(
        self, order_id: str, *, user_command: bool, market_slug: str | None = None, stop_before: Any = None
    ) -> dict[str, Any]:
        self.calls.append(("cancel", order_id))
        return {"status": "cancelled"}


def test_cancel_pass_round_trips(monkeypatch, tmp_path):
    root = tmp_path / "runtime"
    root.mkdir()
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(root))
    monkeypatch.setattr(worker, "enable_background_priority", lambda *a, **k: True)
    fake = _Strict()
    monkeypatch.setattr(auto_buyer_ledger, "_default_live_executor", lambda *_a, **_k: fake)

    def fallback_row(fid: str, seconds: float) -> dict[str, Any]:
        return {
            "order_id": f"ioc-{fid}",
            "order_ids": [f"ioc-{fid}"],
            "pick_id": f"pick-{fid}",
            "event_start_utc": iso_utc(utc_now() + timedelta(seconds=seconds)),
            "market_slug": f"asc-cbb-aaa-bbb-2026-11-25-pos-3pt5-{fid}",
            "fallback_order_id": fid,
            "fallback_resting_shares": 5.0,
            "fallback_reconciled": False,
            "status": "open",
            "result": "open",
            "shares": 2.0,
            "cost_usd": 1.0,
        }

    rows = [fallback_row("due", 10.0), fallback_row("later", 7200.0)]
    (root / "auto_buyer_ledger.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    (root / "auto_buyer_state.json").write_text(
        json.dumps({"enabled": True, "decision_capture": True}), encoding="utf-8"
    )
    assert worker.main() == 0
    assert [c for c in fake.calls if c[0] == "cancel"] == [("cancel", "due")]

    (record,) = _records(root, "cancel")
    assert record["kind"] == "cancel_pass"
    assert {r["fallback_order_id"] for r in record["inputs"]["rows"]} == {"due", "later"}
    assert "Authorization" not in json.dumps(record)
    assert record["outputs"]["summary"]["cancelled"] == ["due"]
    replay = buyer_replay.replay_pass(record, _store(root))
    assert replay["misses"] == []
    assert buyer_replay.diff_outputs(record["outputs"], replay["outputs"]) == []
    # Tamper: the same rows under the kill switch cancel both orders.
    record["params"]["cancel_all"] = True
    record["inputs"]["exchange"] += [{"op": "cancel", "order_id": "later", "market_slug": None, "ok": True}]
    again = buyer_replay.replay_pass(record, _store(root))
    assert sorted(again["outputs"]["summary"]["cancelled"]) == ["due", "later"]


def test_cancel_capture_off_passes_the_original_arguments(monkeypatch, tmp_path):
    null = buyer_capture.begin_cancel_pass(
        tmp_path,
        now=utc_now(),
        cancel_all=False,
        start_lead_seconds=30.0,
        skip_order_ids=frozenset(),
        reason="x",
        stop_before=lambda: False,
        state_path=tmp_path / "missing.json",
    )
    assert null.executor is None and null.stop_before is not None
    null.finish(None, None)
    assert not (tmp_path / "logs").exists()


# ---------------------------------------------------------------------------- CLI and the budget


def test_compare_cli_reports_match_then_divergence(monkeypatch, tmp_path, capsys):
    rows = _pass_rows()
    _write_paper_ledger(tmp_path, [_paper_ledger_row("p-dup", "g4")])
    _enable(monkeypatch, tmp_path)
    _buyer(tmp_path, _config()).evaluate_and_execute([dict(r) for r in rows])
    root = tmp_path / "logs" / "decision_capture"
    monkeypatch.delenv(buyer_capture.ENV_FLAG)

    assert buyer_replay.main(["compare", str(root)]) == 0
    out = capsys.readouterr().out
    assert "MATCH" in out and "cohort_paper" in out

    # Rewrite the pass file with one recorded decision changed: the diff names it, in cents and percent.
    (file,) = _capture_files(tmp_path, "paper")
    (record,) = list(buyer_capture.iter_records(file))
    for d in record["outputs"]["decisions"]:
        if d["pick_id"] == "p-buy":
            d["outcome"], d["reasons"], d["order"] = "rejected", ["rejected_low_edge"], None
    file.unlink()
    buyer_capture.append_record(root, "paper", record, record["started_at_utc"][:10])
    assert buyer_replay.main(["compare", str(root)]) == 1
    out = capsys.readouterr().out
    assert "DIVERGED" in out and "p-buy" in out and "51¢" in out and "7.0%" in out
    assert not re.search(r"(?<![\w.])[+-]\d{3}\b", out), "no American odds in the report"
    assert buyer_replay.main(["compare", str(root), "--since", "2999-01-01T00:00:00"]) == 0


def test_a_second_identical_pass_adds_almost_nothing(monkeypatch, tmp_path):
    rows = [_row(f"b{i}", f"g{i}", ask=0.51) for i in range(20)]
    _enable(monkeypatch, tmp_path)
    buyer = _buyer(tmp_path, _config(max_daily_spend_usd=5000.0, max_game_stake_usd=25.0))
    buyer.evaluate_and_execute([dict(r) for r in rows])
    root = tmp_path / "logs" / "decision_capture"
    blobs_after_first = {p.name for p in root.rglob("*.json.gz")}
    size_first = sum(f.stat().st_size for f in _capture_files(tmp_path, "paper"))
    _buyer(tmp_path, _config(max_daily_spend_usd=5000.0)).evaluate_and_execute([dict(r) for r in rows])
    size_both = sum(f.stat().st_size for f in _capture_files(tmp_path, "paper"))
    new_blobs = {p.name for p in root.rglob("*.json.gz")} - blobs_after_first
    assert len(_records(tmp_path, "paper")) == 2
    # Rows, config and state were stored once; the second pass is its small record plus the new index.
    assert len(new_blobs) <= 2
    assert size_both - size_first < 6_000, f"second pass cost {size_both - size_first} bytes"


def test_stub_records_only_when_enabled(monkeypatch, tmp_path):
    passes = {
        "live": {"mode": "LIVE_BLOCKED", "cohorts": ["x"], "skipped": "balance"},
        "paper": {"total_evaluated": 3},
    }
    now = utc_now
    buyer_capture.record_skipped_passes(
        tmp_path,
        cohort_passes=passes,
        state={"_state_version": 7},
        cash_check=None,
        live_blocked="b",
        role="live",
        preview=False,
        now_fn=now,
    )
    assert not (tmp_path / "logs").exists()
    _enable(monkeypatch, tmp_path)
    buyer_capture.record_skipped_passes(
        tmp_path,
        cohort_passes=passes,
        state={"_state_version": 7},
        cash_check={"status": "error"},
        live_blocked="b",
        role="live",
        preview=False,
        now_fn=now,
    )
    (stub,) = _records(tmp_path, "live")
    assert stub["kind"] == "stub_pass" and stub["outputs"]["live_blocked"] == "b"
    assert _records(tmp_path, "paper") == []
    buyer_capture.record_skipped_passes(
        tmp_path / "preview",
        cohort_passes=passes,
        state={"_state_version": 7},
        cash_check=None,
        live_blocked=None,
        role="live",
        preview=True,
        now_fn=now,
    )
    assert not (tmp_path / "preview").exists()


def test_encode_round_trips_sets_tuples_and_config():
    obj = {"a": {("x", "y"), ("z", "w")}, "b": (1, 2.5, None), "c": frozenset({"q"}), "n": float("nan")}
    back = buyer_capture.decode(json.loads(json.dumps(buyer_capture.encode(obj))))
    assert back["a"] == obj["a"] and back["b"] == obj["b"] and back["c"] == {"q"}
    assert back["n"] != back["n"]
    config = _live_config(available_cash_usd=61.25)
    decoded = buyer_capture.decode(json.loads(json.dumps(buyer_capture.encode(config))))
    assert decoded == config


def test_the_state_flag_survives_the_buyer_saving_its_own_keys(monkeypatch, tmp_path):
    """``decision_capture`` is an unknown key to the loader; the cycle's read-modify-write must keep it."""
    state = tmp_path / "auto_buyer_state.json"
    state.write_text(
        json.dumps({"enabled": True, "decision_capture": True, "_state_version": 3}), encoding="utf-8"
    )
    monkeypatch.setattr(auto_executor, "AUTO_BUYER_STATE_FILE", state)
    auto_executor._update_auto_buyer_state({"last_run": {"mode": "x"}})
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert saved["decision_capture"] is True and saved["last_run"] == {"mode": "x"}
    auto_executor.save_auto_buyer_state(auto_executor.load_auto_buyer_state())
    assert json.loads(state.read_text(encoding="utf-8"))["decision_capture"] is True


def test_prune_drops_old_files_and_unreferenced_blobs_and_stats_reports(monkeypatch, tmp_path, capsys):
    _enable(monkeypatch, tmp_path)
    _buyer(tmp_path, _config()).evaluate_and_execute([_row("a", "g1")])
    root = tmp_path / "logs" / "decision_capture"
    assert buyer_replay.main(["stats", str(root)]) == 0
    assert "records" in capsys.readouterr().out
    kept = buyer_replay.prune(root, days=30)
    assert kept == {"files": 0, "blobs": 0}
    (file,) = _capture_files(tmp_path, "paper")
    import os

    os.utime(file, (1, 1))  # an old file: its blobs become unreferenced too
    gone = buyer_replay.prune(root, days=30)
    assert gone["files"] == 1 and gone["blobs"] >= 3
    assert not list(root.rglob("*.json.gz"))


def test_nothing_is_written_to_disk_during_the_pass(monkeypatch, tmp_path):
    """Blobs and the record are written after the decision loop, never inside it (the loop sees the patched
    ``utc_now``, which carries ``__wrapped__`` only while the recorder is installed)."""
    inside: list[str] = []

    def spy(owner: Any, name: str) -> None:
        original = getattr(owner, name)

        def wrapper(*a: Any, **k: Any) -> Any:
            if hasattr(auto_executor.utc_now, "__wrapped__"):
                inside.append(name)
            return original(*a, **k)

        monkeypatch.setattr(owner, name, wrapper)

    spy(buyer_capture.BlobStore, "put_encoded")
    spy(buyer_capture, "append_record")
    _enable(monkeypatch, tmp_path)
    _buyer(tmp_path, _config()).evaluate_and_execute([dict(r) for r in _pass_rows()])
    assert inside == []
    assert buyer_capture.STATS["written"] == 1


def test_an_overlapping_pass_is_not_captured_and_does_not_disturb_the_first(monkeypatch, tmp_path):
    _enable(monkeypatch, tmp_path)
    inner: list[Any] = []
    real = auto_executor._today_auto_buyer_totals

    def totals_then_nested_pass(*a: Any, **k: Any) -> Any:
        # A second buyer starts inside the first one's pass (a thread, or a trial run from within a pass).
        inner.append(buyer_capture.begin_pass(_buyer(tmp_path, _config())))
        return real(*a, **k)

    monkeypatch.setattr(auto_executor, "_today_auto_buyer_totals", totals_then_nested_pass)
    result = _buyer(tmp_path, _config()).evaluate_and_execute([dict(r) for r in _pass_rows()])
    assert inner == [None] and buyer_capture.STATS["skipped_busy"] == 1
    assert result.dry_run_orders
    assert len(_records(tmp_path, "paper")) == 1
    # The lock is free again afterwards.
    again = buyer_capture.begin_pass(_buyer(tmp_path, _config()))
    assert again is not None
    again.release()


def test_the_decorator_is_invisible_when_capture_is_off():
    """Same signature and introspection, same return object, same exception object, same arguments."""
    import inspect

    method = auto_executor.AutoPolymarketBuyer.evaluate_and_execute
    inner = method.__wrapped__
    assert inspect.signature(method) == inspect.signature(inner)
    assert (
        str(inspect.signature(method))
        == "(self, picks: 'list[dict[str, Any]] | None' = None) -> 'AutoExecutionResult'"
    )
    assert method.__name__ == "evaluate_and_execute" and method.__qualname__ == inner.__qualname__
    assert method.__doc__ == inner.__doc__ and method.__module__ == inner.__module__

    seen: list[Any] = []
    sentinel = object()
    boom = RuntimeError("raised by the body")

    class Fake:
        raises = False

        @buyer_capture.capture_pass
        def evaluate_and_execute(self, picks: Any = None) -> Any:
            seen.append(picks)
            if self.raises:
                raise boom
            return sentinel

    fake = Fake()
    rows = [{"pick_id": "x"}]
    assert fake.evaluate_and_execute(rows) is sentinel
    assert fake.evaluate_and_execute() is sentinel
    assert fake.evaluate_and_execute(picks=rows) is sentinel
    assert seen[0] is rows and seen[1] is None and seen[2] is rows
    fake.raises = True
    with pytest.raises(RuntimeError) as caught:
        fake.evaluate_and_execute(rows)
    assert caught.value is boom
    assert buyer_capture.STATS == {
        "written": 0,
        "errors": 0,
        "over_budget": 0,
        "truncated": 0,
        "skipped_busy": 0,
    }
