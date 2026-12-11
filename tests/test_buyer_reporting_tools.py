"""Slate cash plan, nightly digest and not-bought check, on a synthetic runtime root.

The runtime is built from scratch in ``tmp_path`` (state file, ledgers.db, live ledger, skip log, cycle
history, fill log, runs.db), so the tests need no real data and prove the tools only read.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from model_prediction.portfolio.buyer_reporting import connect_readonly, read_flat_rows
from model_prediction.portfolio.nightly_digest import build_nightly_digest, format_nightly_digest
from model_prediction.portfolio.not_bought_check import check_not_bought, format_not_bought, history_row
from model_prediction.portfolio.slate_cash_plan import build_slate_cash_plan, format_slate_cash_plan

TIP_A = datetime(2026, 12, 6, 0, 30, tzinfo=UTC)  # 7:30 PM ET on 2026-12-05
TIP_B = datetime(2026, 12, 6, 3, 0, tzinfo=UTC)  # 10:00 PM ET on 2026-12-05
MODEL = "nba-anchor-v10"
DAY = date(2026, 12, 5)

_SCHEMA = """
CREATE TABLE ledger_records (
    pick_id TEXT NOT NULL, operation_id TEXT NOT NULL, ledger_tier TEXT NOT NULL, sport TEXT NOT NULL,
    event_id TEXT, canonical_event_id TEXT, event_start_utc TEXT, market_type TEXT, selection TEXT,
    line REAL, model_id TEXT, model_artifact_hash TEXT, market_snapshot_hash TEXT,
    market_snapshot_archive_path TEXT, market_snapshot_record_id TEXT, feature_schema_version TEXT,
    model_probability REAL, market_probability REAL, edge REAL, confidence REAL, units REAL,
    decision TEXT, reason_code TEXT, status TEXT NOT NULL DEFAULT 'open', result TEXT, pnl_units REAL,
    created_at_utc TEXT NOT NULL, settled_at_utc TEXT, decision_payload_json TEXT, feature_payload_json TEXT,
    PRIMARY KEY (pick_id, ledger_tier));
"""
_RUNS_SCHEMA = """
CREATE TABLE runs (run_id TEXT PRIMARY KEY, worker TEXT NOT NULL, command TEXT NOT NULL, status TEXT NOT NULL,
    started_at_utc TEXT NOT NULL, finished_at_utc TEXT, heartbeat_at_utc TEXT, pid INTEGER, exit_code INTEGER,
    git_sha TEXT, log_path TEXT, note TEXT, counters TEXT);
"""


def iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def state_file(**overrides: Any) -> dict[str, Any]:
    cohorts = [
        {
            "model_id": MODEL,
            "sport": "nba",
            "market": market,
            "min_saved_edge": -0.25,
            "max_saved_edge_exclusive": 0.25,
            "flat_units": 1,
            "enabled": True,
            "mode": "live",
        }
        for market in ("spread", "total")
    ]
    state: dict[str, Any] = {
        "enabled": True,
        "live_enabled": True,
        "unit_value_usd": 5.0,
        "max_daily_spend_usd": 500.0,
        "max_game_stake_usd": 25.0,
        "max_daily_loss_usd": 50.0,
        "max_event_lookahead_hours": 35 / 60,
        "cohorts": cohorts,
        "last_live_run": {
            "live_cash_check": {
                "status": "ok",
                "available_cash_usd": 50.0,
                "observed_at_utc": "2026-12-05T23:45:00Z",
            }
        },
    }
    state.update(overrides)
    return state


def pick(
    pick_id: str,
    event_id: str,
    market: str,
    side: str,
    line: float,
    tip: datetime,
    created: datetime,
    *,
    edge: float = 0.01,
    status: str = "superseded",
    model: str = MODEL,
    teams: tuple[str, str] = ("bos", "det"),
    result: str | None = None,
    ask: float | None = 0.5,
    market_probability: float | None = None,
) -> dict[str, Any]:
    payload = {
        "pick_id": pick_id,
        "league": "NBA",
        "market_type": market,
        "model_version": model,
        "status": status,
        "market_quote_provenance": "decision_time_executable_quote",
        "market_quote_timestamp_valid": "True",
        "market_quote_observed_at_utc": iso(created),
        "market_snapshot_hash": "h",
        "market_snapshot_archive_path": "p",
        "edge": str(edge),
        "line": str(line),
        "units": "1.0",
        "canonical_away_team_id": f"nba-{teams[0]}",
        "canonical_home_team_id": f"nba-{teams[1]}",
        "model_input_snapshot_json": json.dumps(
            {"market_slug": f"slug-{event_id}-{market}", **({} if ask is None else {"ask": ask})}
        ),
    }
    return {
        "pick_id": pick_id,
        "event_id": event_id,
        "tip": tip,
        "created": created,
        "market": market,
        "side": side,
        "line": line,
        "model": model,
        "status": status,
        "edge": edge,
        "payload": payload,
        "result": result,
        "market_probability": market_probability,
    }


def build_runtime(
    root: Path,
    *,
    picks: list[dict[str, Any]],
    live_rows: list[dict[str, Any]] | None = None,
    skips: list[dict[str, Any]] | None = None,
    cycles: list[dict[str, Any]] | None = None,
    fills: list[dict[str, Any]] | None = None,
    runs: list[dict[str, Any]] | None = None,
    state: dict[str, Any] | None = None,
) -> Path:
    (root / "ledgers").mkdir(parents=True, exist_ok=True)
    (root / "logs" / "auto_buyer_skip_reasons").mkdir(parents=True, exist_ok=True)
    (root / "auto_buyer_state.json").write_text(json.dumps(state or state_file()), encoding="utf-8")
    connection = sqlite3.connect(root / "ledgers" / "ledgers.db")
    connection.executescript(_SCHEMA)
    for p in picks:
        connection.execute(
            "INSERT INTO ledger_records (pick_id, operation_id, ledger_tier, sport, event_id, event_start_utc, "
            "market_type, selection, line, model_id, edge, units, status, result, created_at_utc, decision_payload_json, "
            "market_probability) VALUES (?, 'op', 'flat', 'nba', ?, ?, ?, ?, ?, ?, ?, 1.0, ?, ?, ?, ?, ?)",
            (
                p["pick_id"],
                p["event_id"],
                iso(p["tip"]),
                p["market"],
                p["side"],
                p["line"],
                p["model"],
                p["edge"],
                p["status"],
                p["result"],
                iso(p["created"]),
                json.dumps(p["payload"]),
                p["market_probability"],
            ),
        )
    connection.commit()
    connection.close()
    runs_db = sqlite3.connect(root / "runs.db")
    runs_db.executescript(_RUNS_SCHEMA)
    for i, r in enumerate(runs or []):
        runs_db.execute(
            "INSERT INTO runs (run_id, worker, command, status, started_at_utc, finished_at_utc, note) "
            "VALUES (?, ?, '[]', ?, ?, ?, ?)",
            (
                f"r{i}",
                r.get("worker", "auto-buyer-live"),
                r["status"],
                r["started"],
                r["finished"],
                r.get("note"),
            ),
        )
    runs_db.commit()
    runs_db.close()
    write_lines(root / "auto_buyer_ledger.jsonl", live_rows or [])
    write_lines(root / "logs" / "auto_buyer_cycle_history.jsonl", cycles or [])
    write_lines(root / "logs" / "auto_buyer_live_fills.jsonl", fills or [])
    by_day: dict[str, list[dict[str, Any]]] = {}
    for record in skips or []:
        by_day.setdefault(str(record.pop("_file_day", "2026-12-05")), []).append(record)
    for day, records in by_day.items():
        write_lines(root / "logs" / "auto_buyer_skip_reasons" / f"{day}.jsonl", records)
    return root


def write_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def live_row(
    pick_id: str,
    event_id: str,
    market: str,
    side: str,
    line: float,
    tip: datetime,
    executed: datetime,
    *,
    result: str = "open",
    pnl: float | None = None,
    model: str = MODEL,
) -> dict[str, Any]:
    return {
        "pick_id": pick_id,
        "event_id": event_id,
        "market_type": market,
        "selection": side,
        "line": line,
        "model_id": model,
        "event_start_utc": iso(tip),
        "executed_at_utc": iso(executed),
        "submitted_at_utc": iso(executed + timedelta(seconds=0.3)),
        "cost_usd": 5.0,
        "fee_usd": 0.17,
        "result": result,
        "status": "settled" if result != "open" else "open",
        "pnl_usd": pnl,
        "settled_at_utc": iso(tip + timedelta(hours=3)) if result != "open" else "",
        "cohort": f"{model}:{market}:[-0.25,0.25):live",
        "cohort_min_edge": -0.25,
        "cohort_max_edge": 0.25,
    }


def cycle(at: datetime, **extra: Any) -> dict[str, Any]:
    return {
        "executed_at_utc": iso(at),
        "pass": "cohort_live",
        "alarms": [],
        "live_halt_reason": None,
        **extra,
    }


# ------------------------------------------------------------------ slate cash plan


def slate_picks(created: datetime) -> list[dict[str, Any]]:
    return [
        pick("a-total", "EV-A", "total", "over", 205.5, TIP_A, created, status="open"),
        pick("a-spread", "EV-A", "spread", "away", -5.5, TIP_A, created, status="open"),
        pick("b-total", "EV-B", "total", "under", 222.5, TIP_B, created, status="open", teams=("mem", "por")),
    ]


def test_slate_plan_orders_by_tip_and_runs_out_of_cash(tmp_path: Path) -> None:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    root = build_runtime(tmp_path, picks=slate_picks(now - timedelta(hours=1)))
    plan = build_slate_cash_plan(root, now=now, cash_override_usd=12.0)
    assert [b["game"] for b in plan["bets"]] == ["BOS@DET", "BOS@DET", "MEM@POR"]  # tip order
    assert [b["verdict"] for b in plan["bets"]] == ["buy", "buy", "skip"]
    assert plan["bets"][2]["skip_reason"] == "insufficient_cash"
    assert plan["expected_bets"] == 2
    assert plan["not_bought"] == [
        {"game": "MEM@POR", "market": "total", "tip_et": "10:00 PM ET", "reason": "insufficient_cash"}
    ]
    assert plan["dollars_needed_usd"] == pytest.approx(15.53, abs=0.02)  # 3 x ($5.00 + $0.175 fee)
    assert plan["shortfall_usd"] == pytest.approx(plan["dollars_needed_usd"] - 12.0, abs=0.01)
    assert plan["caps"]["daily_spend_usd"] == 500.0 and plan["caps"]["daily_loss_stop_usd"] == 50.0
    text = format_slate_cash_plan(plan)
    assert "Would NOT be bought: MEM@POR total (insufficient_cash)" in text
    assert "ask  50.0%" in text and "american" not in text.lower()


def test_slate_plan_uses_saved_cash_check_and_reports_its_age(tmp_path: Path) -> None:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    state = state_file()
    state["last_run"] = {
        "live_cash_check": {
            "status": "ok",
            "available_cash_usd": 999.0,
            "observed_at_utc": "2026-12-05T18:00:00Z",
        }
    }
    root = build_runtime(tmp_path, picks=slate_picks(now), state=state)
    plan = build_slate_cash_plan(root, now=now)
    assert plan["cash"]["available_usd"] == 50.0  # the newer check wins over the larger older one
    assert plan["cash"]["observed_at_utc"] == "2026-12-05T23:45:00Z"
    assert plan["cash"]["age_minutes"] < 0  # saved after "now": flagged, not trusted silently
    assert plan["expected_bets"] == 3 and plan["not_bought"] == []


def test_slate_plan_skips_started_bought_disabled_and_stopped(tmp_path: Path) -> None:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    picks = slate_picks(now - timedelta(hours=1))
    picks.append(
        pick(
            "old",
            "EV-0",
            "total",
            "over",
            200.5,
            now - timedelta(hours=2),
            now - timedelta(hours=5),
            status="open",
        )
    )
    picks.append(
        pick("other", "EV-C", "total", "over", 200.5, TIP_B, now, status="open", model="nba-anchor-v9")
    )
    bought = live_row("a-total", "EV-A", "total", "over", 205.5, TIP_A, now - timedelta(minutes=5))
    root = build_runtime(tmp_path, picks=picks, live_rows=[bought])
    plan = build_slate_cash_plan(root, now=now)
    assert [b["pick_id"] for b in plan["bets"]] == ["a-spread", "b-total"]
    assert plan["already_bought"][0]["game"] == "BOS@DET"
    assert plan["already_started"] == 1 and plan["open_rows_outside_live_cohorts"] == 1
    assert plan["today"]["spent_all_in_usd"] == pytest.approx(5.17)

    lost = live_row(
        "x",
        "EV-X",
        "total",
        "over",
        200.5,
        now - timedelta(hours=3),
        now - timedelta(hours=4),
        result="loss",
        pnl=-51.0,
    )
    lost["settled_at_utc"] = iso(now - timedelta(minutes=30))
    root2 = build_runtime(tmp_path / "stopped", picks=slate_picks(now), live_rows=[lost])
    stopped = build_slate_cash_plan(root2, now=now)
    assert stopped["today"]["loss_stop_tripped"] is True
    assert {b["skip_reason"] for b in stopped["bets"]} == {"daily_loss_stop"} and stopped[
        "expected_bets"
    ] == 0


def test_slate_plan_per_game_cap_and_live_switch(tmp_path: Path) -> None:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    root = build_runtime(tmp_path, picks=slate_picks(now), state=state_file(max_game_stake_usd=5.2))
    plan = build_slate_cash_plan(root, now=now)
    assert [b["skip_reason"] for b in plan["bets"]] == ["", "game_cap", ""]  # the second bet on one game
    off = build_slate_cash_plan(
        build_runtime(tmp_path / "off", picks=slate_picks(now), state=state_file(live_enabled=False)), now=now
    )
    assert off["live_switch_on"] is False and off["bets"] == []


# ------------------------------------------------------------------ nightly digest


def digest_runtime(tmp_path: Path) -> Path:
    t = lambda minutes: TIP_A - timedelta(minutes=minutes)
    picks = [
        # EV-A spread: bought; the pick flipped after the buy.
        pick("s1", "EV-A", "spread", "away", -5.5, TIP_A, t(300)),
        pick("s2", "EV-A", "spread", "away", -5.5, TIP_A, t(70)),
        pick("s3", "EV-A", "spread", "home", 5.5, TIP_A, t(15), status="settled", result="loss"),
        # EV-B total: unbought; a meaningful skip precedes the post-tip "started" noise.
        pick("t1", "EV-B", "total", "over", 210.5, TIP_A, t(120), teams=("lal", "mem")),
        pick(
            "t2",
            "EV-B",
            "total",
            "over",
            210.5,
            TIP_A,
            t(45),
            teams=("lal", "mem"),
            status="settled",
            result="win",
        ),
        # EV-C total: unbought, a worker run was killed across the window and logged nothing.
        pick(
            "c1",
            "EV-C",
            "total",
            "under",
            220.5,
            TIP_A,
            t(60),
            teams=("phx", "uta"),
            status="settled",
            result="loss",
        ),
        # EV-D spread: unbought, final pick edge under the cohort floor.
        pick(
            "d1",
            "EV-D",
            "spread",
            "home",
            3.5,
            TIP_A,
            t(60),
            teams=("okc", "mil"),
            edge=-0.4,
            status="settled",
        ),
    ]
    bought = live_row("s2", "EV-A", "spread", "away", -5.5, TIP_A, t(34), result="win", pnl=4.83)
    base = {"book": "live", "record_type": "cohort_skip", "market_slug": "m"}
    skips = [
        {
            **base,
            "cycle_at_utc": iso(t(30)),
            "pick_id": "t2",
            "reason": "rejected_budget",
            "reasons": ["rejected_budget"],
            "detail": "game room under 0.50",
        },
        {
            **base,
            "cycle_at_utc": iso(TIP_A + timedelta(minutes=2)),
            "pick_id": "t2",
            "reason": "rejected_started",
            "reasons": ["rejected_stale_open", "rejected_started"],
        },
        {
            **base,
            "cycle_at_utc": iso(t(20)),
            "pick_id": "s2",
            "reason": "rejected_dedup",
            "reasons": ["rejected_dedup"],
        },
    ]
    cycles = [cycle(t(m)) for m in (30, 28, 26, 24, 22)]
    runs = [
        {
            "status": "failed",
            "started": iso(t(50)),
            "finished": iso(t(10)),
            "note": "worker exceeded timeout and was killed",
        }
    ]
    return build_runtime(tmp_path, picks=picks, live_rows=[bought], skips=skips, cycles=cycles, runs=runs)


def test_digest_bought_line_has_timing_age_flip_and_result(tmp_path: Path) -> None:
    lines = {(d.game, d.market): d for d in build_nightly_digest(digest_runtime(tmp_path), DAY, now=TIP_B)}
    spread = lines[("BOS@DET", "spread")]
    assert spread.bought and spread.side == "away" and spread.line == "-5.5"
    assert spread.minutes_before_tip == pytest.approx(34.0, abs=0.1)
    assert spread.pick_age_minutes == pytest.approx(36.0, abs=0.1) and spread.pick_age_basis == "at buy"
    assert spread.final_pick["side"] == "home" and spread.flipped_after_buy is True
    assert spread.side_flips == 1 and spread.picks_before_tip == 3
    assert spread.result == "win" and spread.pnl_usd == pytest.approx(4.83)


def test_digest_miss_reason_is_the_last_meaningful_one(tmp_path: Path) -> None:
    lines = {(d.game, d.market): d for d in build_nightly_digest(digest_runtime(tmp_path), DAY, now=TIP_B)}
    unbought = lines[("LAL@MEM", "total")]
    assert not unbought.bought
    assert unbought.miss_reason == "rejected_budget"  # not the later rejected_started
    assert unbought.result == "win" and unbought.result_basis == "model pick, not bought"
    killed = lines[("PHX@UTA", "total")]
    assert killed.miss_reason == "buyer_run_failed" and "killed" in killed.miss_detail
    floor = lines[("OKC@MIL", "spread")]
    assert floor.miss_reason == "edge_below_cohort_floor" and "-40.0%" in floor.miss_detail
    text = format_nightly_digest(DAY, list(lines.values()))
    assert text.splitlines()[0].endswith("1 of 4 game markets bought")
    assert "FLIPPED after buy" in text and "NOT BOUGHT: rejected_budget" in text


def test_digest_failed_order_attempt_beats_skip_reasons(tmp_path: Path) -> None:
    root = digest_runtime(tmp_path)
    fill = {
        "pick_id": "t2",
        "outcome": "error",
        "error": "ExecutionGateError: the live ask moved",
        "buyer_decision_utc": iso(TIP_A - timedelta(minutes=20)),
    }
    write_lines(root / "logs" / "auto_buyer_live_fills.jsonl", [fill])
    lines = {(d.game, d.market): d for d in build_nightly_digest(root, DAY, now=TIP_B)}
    assert lines[("LAL@MEM", "total")].miss_reason == "order_attempt_failed"


# ------------------------------------------------------------------ not-bought check


def not_bought_runtime(tmp_path: Path, *, bought: bool = False, **kwargs: Any) -> Path:
    created = TIP_A - timedelta(minutes=70)
    picks = [pick("n1", "EV-A", "total", "over", 205.5, TIP_A, created, status="open")]
    live = (
        [live_row("n1", "EV-A", "total", "over", 205.5, TIP_A, TIP_A - timedelta(minutes=30))]
        if bought
        else []
    )
    return build_runtime(tmp_path, picks=picks, live_rows=live, **kwargs)


def test_not_bought_alert_shape_and_stable_detail(tmp_path: Path) -> None:
    root = not_bought_runtime(tmp_path, cycles=[cycle(TIP_A - timedelta(minutes=11))])
    first = check_not_bought(root, now=TIP_A - timedelta(minutes=9, seconds=40))
    second = check_not_bought(root, now=TIP_A - timedelta(minutes=7, seconds=5))
    assert len(first["alerts"]) == 1
    alert = first["alerts"][0]
    assert set(alert) == {"alarm", "pick_id", "market_slug", "order_ids", "detail", "at_utc"}
    assert alert["alarm"] == "not_bought_near_tip" and alert["pick_id"] == "n1" and alert["order_ids"] == []
    assert alert["market_slug"] == "slug-EV-A-total"
    assert alert["detail"] == "BOS@DET total tips 7:30 PM ET: no live order yet for nba-anchor-v10"
    assert first["rows"][0]["reason"] == "no_decision_logged"  # the reason is reported, not in the alarm
    # The widget keys an alarm on everything but at_utc: two runs minutes apart must be the same alarm.
    strip = lambda a: {k: v for k, v in a.items() if k != "at_utc"}
    assert (
        strip(first["alerts"][0]) == strip(second["alerts"][0])
        and first["alerts"][0]["at_utc"] != second["alerts"][0]["at_utc"]
    )
    assert history_row(first["alerts"], TIP_A)["alarms"] == first["alerts"]


def test_not_bought_reason_comes_from_logs_and_cycle_recency(tmp_path: Path) -> None:
    now = TIP_A - timedelta(minutes=8)
    skip = {
        "book": "live",
        "cycle_at_utc": iso(now - timedelta(minutes=2)),
        "pick_id": "n1",
        "reason": "rejected_budget",
        "reasons": ["rejected_budget"],
    }
    root = not_bought_runtime(tmp_path / "skip", cycles=[cycle(now - timedelta(minutes=2))], skips=[skip])
    refused = check_not_bought(root, now=now)
    assert refused["intentional"][0]["reason"] == "rejected_budget"  # the buyer's own gate: listed, no alarm
    assert refused["rows"] == [] and refused["alerts"] == [] and refused["checked_game_markets"] == 1
    stale = not_bought_runtime(tmp_path / "stale", cycles=[cycle(now - timedelta(minutes=30))])
    assert check_not_bought(stale, now=now)["rows"][0]["reason"] == "no_recent_live_cycle"
    halted = not_bought_runtime(
        tmp_path / "halt", cycles=[cycle(now - timedelta(minutes=1), live_halt_reason="insufficient_cash")]
    )
    assert check_not_bought(halted, now=now)["intentional"][0]["reason"] == "halted:insufficient_cash"
    assert check_not_bought(halted, now=now)["alerts"] == []


def test_not_bought_quiet_cases(tmp_path: Path) -> None:
    now = TIP_A - timedelta(minutes=8)
    assert check_not_bought(not_bought_runtime(tmp_path / "bought", bought=True), now=now)["alerts"] == []
    assert (
        check_not_bought(not_bought_runtime(tmp_path / "far"), now=TIP_A - timedelta(minutes=20))["alerts"]
        == []
    )
    assert (
        check_not_bought(not_bought_runtime(tmp_path / "after"), now=TIP_A + timedelta(minutes=1))["alerts"]
        == []
    )
    off = build_runtime(
        tmp_path / "off",
        picks=[pick("n1", "EV-A", "total", "over", 205.5, TIP_A, TIP_A, status="open")],
        state=state_file(live_enabled=False),
    )
    report = check_not_bought(off, now=now)
    assert report["alerts"] == [] and "off" in report["note"]
    # A wider ask than the buyer's lookahead is clipped to what the buyer can buy.
    wide = check_not_bought(
        not_bought_runtime(tmp_path / "wide"), now=TIP_A - timedelta(minutes=50), within_minutes=60
    )
    assert wide["effective_window_minutes"] == 35.0 and wide["alerts"] == []


def narrow_window_state(minutes: float = 3) -> dict[str, Any]:
    state = state_file()
    for entry in state["cohorts"]:
        entry["buy_window_minutes"] = minutes
    return state


@pytest.mark.parametrize(
    ("minutes_before_tip", "alerts"),
    [
        (9, 0),  # the buyer is not due yet
        (4, 0),
        (1.5, 0),  # inside the window, but the 2-minute worker may not have passed
        (0.4, 1),
        (-1.2, 1),  # the 5-minute chores run just after the tip
        (-5.9, 1),
        (-11.2, 1),  # a second chores run, so one failed run cannot lose the miss
        (-13, 0),
    ],
)
def test_not_bought_waits_for_a_narrow_buy_window(
    tmp_path: Path, minutes_before_tip: float, alerts: int
) -> None:
    now = TIP_A - timedelta(minutes=minutes_before_tip)
    last_pass = min(now, TIP_A - timedelta(minutes=2))
    root = not_bought_runtime(tmp_path, state=narrow_window_state(), cycles=[cycle(last_pass)])
    assert len(check_not_bought(root, now=now)["alerts"]) == alerts


def test_not_bought_after_tip_is_judged_on_the_buy_pass(tmp_path: Path) -> None:
    buy_pass = TIP_A - timedelta(minutes=2)
    after_tip = TIP_A + timedelta(minutes=1, seconds=12)
    cycles = [cycle(buy_pass), cycle(TIP_A + timedelta(seconds=3))]
    skip = {
        "book": "live",
        "cycle_at_utc": iso(buy_pass),
        "pick_id": "n1",
        "reason": "rejected_budget",
        "reasons": ["rejected_budget"],
    }
    refused = not_bought_runtime(
        tmp_path / "refused", state=narrow_window_state(), cycles=cycles, skips=[skip]
    )
    report = check_not_bought(refused, now=after_tip)
    assert report["alerts"] == [] and report["intentional"][0]["reason"] == "rejected_budget"
    bought = not_bought_runtime(tmp_path / "bought", bought=True, state=narrow_window_state(), cycles=cycles)
    assert check_not_bought(bought, now=after_tip)["checked_game_markets"] == 0


def test_not_bought_reads_the_refusals_of_a_slow_buy_pass(tmp_path: Path) -> None:
    # A cycle is stamped when it ends, its skip records when it started.
    started = TIP_A - timedelta(minutes=2)
    skip = {
        "book": "live",
        "cycle_at_utc": iso(started),
        "pick_id": "n1",
        "reason": "rejected_budget",
        "reasons": ["rejected_budget"],
    }
    root = not_bought_runtime(
        tmp_path,
        state=narrow_window_state(),
        cycles=[cycle(started + timedelta(seconds=80))],
        skips=[skip],
    )
    report = check_not_bought(root, now=TIP_A + timedelta(minutes=1))
    assert report["alerts"] == [] and report["intentional"][0]["reason"] == "rejected_budget"


def test_not_bought_replay_ignores_the_future(tmp_path: Path) -> None:
    root = not_bought_runtime(tmp_path, bought=True)  # bought 30 min before tip
    before = check_not_bought(root, now=TIP_A - timedelta(minutes=31), as_of=True, within_minutes=35)
    after = check_not_bought(root, now=TIP_A - timedelta(minutes=29), as_of=True, within_minutes=35)
    assert len(before["alerts"]) == 1 and after["alerts"] == []


# ------------------------------------------------------------------ read-only guarantee


def test_tools_never_write_and_connections_are_read_only(tmp_path: Path) -> None:
    root = digest_runtime(tmp_path)
    watched = [p for p in root.rglob("*") if p.is_file()]
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in watched}
    build_nightly_digest(root, DAY, now=TIP_B)
    build_slate_cash_plan(root, now=TIP_A - timedelta(hours=2))
    check_not_bought(root, now=TIP_A - timedelta(minutes=8))
    assert {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in watched} == before
    assert sorted(p for p in root.rglob("*") if p.is_file()) == sorted(watched)  # no file created either
    connection = connect_readonly(root / "ledgers" / "ledgers.db")
    with pytest.raises(sqlite3.OperationalError):
        connection.execute("DELETE FROM ledger_records")
    connection.close()


def test_hook_rows_in_history_do_not_change_reasons_or_alerts(tmp_path: Path) -> None:
    """The not-bought hook appends ``cohort_live_alarms`` rows to the same history file the readers use."""
    now = TIP_A - timedelta(minutes=8)
    root = not_bought_runtime(tmp_path, cycles=[cycle(now - timedelta(minutes=30))])  # a stalled worker
    first = check_not_bought(root, now=now)
    assert first["rows"][0]["reason"] == "no_recent_live_cycle"
    history = root / "logs" / "auto_buyer_cycle_history.jsonl"
    with history.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(history_row(first["alerts"], now)) + chr(10))
    later = check_not_bought(root, now=now + timedelta(minutes=5))
    strip = lambda a: {k: v for k, v in a.items() if k != "at_utc"}
    assert strip(later["alerts"][0]) == strip(first["alerts"][0])

    # The digest must not read the alert as why the game went unbought either.
    root2 = digest_runtime(tmp_path / "digest")
    unbought = [p for p in ("t2",)]
    alert = {
        "alarm": "not_bought_near_tip",
        "pick_id": unbought[0],
        "market_slug": "m",
        "order_ids": [],
        "detail": "x",
    }
    with (root2 / "logs" / "auto_buyer_cycle_history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(history_row([alert], TIP_A - timedelta(minutes=15))) + chr(10))
    lines = {(d.game, d.market): d for d in build_nightly_digest(root2, DAY, now=TIP_B)}
    assert lines[("LAL@MEM", "total")].miss_reason == "rejected_budget"


# ------------------------------------------------------------------ dead ledger rows are not positions

DEAD_KINDS = (
    "zero_fill_void",
    "cancelled_status",
    "rejected_status",
    "canceled_order_state",
    "expired_order_state",
)


def dead_row(
    kind: str,
    pick_id: str = "n1",
    event_id: str = "EV-A",
    market: str = "total",
    side: str = "over",
    line: float = 205.5,
    tip: datetime = TIP_A,
    executed: datetime | None = None,
) -> dict[str, Any]:
    """A live-ledger row the buyer's bought index skips: nothing filled and nothing still resting."""
    row = live_row(pick_id, event_id, market, side, line, tip, executed or tip - timedelta(minutes=30))
    row.update({"cost_usd": 0.0, "fee_usd": 0.0, "shares": 0.0, "pnl_usd": 0.0})
    if kind == "zero_fill_void":
        # What auto_buyer_ledger._close writes for an IOC + fallback that never filled.
        row.update(
            status="settled",
            result="void",
            order_state="ORDER_STATE_CANCELED",
            settled_at_utc=iso(tip - timedelta(minutes=25)),
        )
    elif kind == "cancelled_status":
        row.update(status="cancelled", result="open")
    elif kind == "rejected_status":
        row.update(status="rejected", result="open")
    elif kind == "canceled_order_state":
        row.update(status="open", result="open", order_state="ORDER_STATE_CANCELED")
    elif kind == "expired_order_state":
        row.update(status="open", result="open", order_state="ORDER_STATE_EXPIRED")
    return row


def test_position_predicate_agrees_with_the_buyers_bought_index(tmp_path: Path, monkeypatch) -> None:
    """The one shared predicate replays the buyer's own dead-row test on the same ledger rows."""
    from model_prediction.audit import AuditLog
    from model_prediction.portfolio import auto_executor
    from model_prediction.portfolio.auto_executor import AutoExecutionConfig, AutoPolymarketBuyer, BuyCohort
    from model_prediction.portfolio.buyer_reporting import live_position_exists

    monkeypatch.delenv("POLYMARKET_KEY_ID", raising=False)
    monkeypatch.setattr(auto_executor, "_read_daily_run_history", lambda *_a, **_k: None, raising=False)

    def with_fields(row: dict[str, Any], **extra: Any) -> dict[str, Any]:
        base = {
            "order_id": f"oid-{row['pick_id']}",
            "market_slug": f"asc-nba-{row['pick_id']}-2026-12-05-neg-5pt5",
            "token_side": "long",
            "home_team": f"{row['event_id']}-home",
            "away_team": f"{row['event_id']}-away",
            "shares": 10.0,
            "entry_price": 0.5,
            "order_state": "ORDER_STATE_FILLED",
            "fill_known": True,
            "fallback_order_id": None,
            "fallback_reconciled": True,
        }
        return {**base, **row, **extra}

    filled = with_fields(live_row("filled", "EV-1", "spread", "home", -3.5, TIP_A, TIP_A))
    partial = with_fields(
        live_row("partial", "EV-2", "spread", "home", -3.5, TIP_A, TIP_A),
        order_state="ORDER_STATE_PARTIALLY_FILLED",
    )
    # A cancelled leg whose fallback still rests on the book is NOT dead: more may fill.
    resting = with_fields(
        dead_row("cancelled_status", "resting", "EV-3", "spread", "home", -3.5),
        shares=0.0,
        order_id="oid-resting",
        fallback_order_id="gtd-resting",
        fallback_reconciled=False,
        fallback_resting_shares=10.0,
    )
    # Voided / cancelled WITH shares is a position, not a miss.
    void_with_shares = with_fields(
        dead_row("zero_fill_void", "vws", "EV-4", "spread", "home", -3.5), shares=4.0
    )
    canceled_with_shares = with_fields(
        dead_row("canceled_order_state", "cws", "EV-5", "spread", "home", -3.5), shares=4.0
    )
    dead = [
        with_fields(dead_row(kind, f"dead-{kind}", f"EV-D{i}", "spread", "home", -3.5), shares=0.0)
        for i, kind in enumerate(DEAD_KINDS)
    ]
    rows = [filled, partial, resting, void_with_shares, canceled_with_shares, *dead]
    write_lines(tmp_path / "auto_buyer_ledger.jsonl", rows)
    buyer = AutoPolymarketBuyer(
        config=AutoExecutionConfig(
            mode="live",
            execute_live=True,
            unit_value_usd=5.0,
            max_game_stake_usd=25.0,
            max_daily_spend_usd=500.0,
            whitelisted_models=(),
            disabled_sport_markets=(),
            cohorts=(BuyCohort(MODEL, "nba", "spread", -0.25, 0.25, "live"),),
            edge_scaled_sizing_enabled=False,
            capture_missing_slates=False,
            dedup_own_ledger_only=True,
        ),
        audit=AuditLog(tmp_path / "audit.jsonl"),
        data_root=tmp_path,
    )
    index = buyer._build_bought_index()
    buyer_holds = set(index["ledger_pick_ids"]) | set(index["partially_filled"])
    ours = {r["pick_id"] for r in rows if live_position_exists(r)}
    assert ours == buyer_holds
    assert {"filled", "partial", "resting", "vws", "cws"} <= ours
    assert not any(r["pick_id"] in ours for r in dead)


@pytest.mark.parametrize("kind", DEAD_KINDS)
def test_not_bought_check_does_not_count_a_dead_row_as_bought(tmp_path: Path, kind: str) -> None:
    now = TIP_A - timedelta(minutes=8)
    root = not_bought_runtime(tmp_path, cycles=[cycle(now - timedelta(minutes=1))])
    write_lines(root / "auto_buyer_ledger.jsonl", [dead_row(kind)])
    report = check_not_bought(root, now=now)
    assert len(report["alerts"]) == 1 and report["rows"][0]["reason"] == "order_not_filled"
    # The alarm identity does not carry the reason, so it is the same alarm as without a dead row.
    assert (
        report["alerts"][0]["detail"] == "BOS@DET total tips 7:30 PM ET: no live order yet for nba-anchor-v10"
    )


def test_not_bought_check_still_trusts_a_row_that_holds_shares(tmp_path: Path) -> None:
    now = TIP_A - timedelta(minutes=8)
    root = not_bought_runtime(tmp_path, bought=True)
    row = dead_row("zero_fill_void")
    row["shares"] = 4.0  # voided but with fills: a position
    write_lines(root / "auto_buyer_ledger.jsonl", [row])
    assert check_not_bought(root, now=now)["alerts"] == []


@pytest.mark.parametrize("kind", DEAD_KINDS)
def test_slate_plan_plans_a_game_whose_only_row_is_dead(tmp_path: Path, kind: str) -> None:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    dead = dead_row(kind, "a-total", "EV-A", executed=now - timedelta(minutes=20))
    root = build_runtime(tmp_path, picks=slate_picks(now - timedelta(hours=1)), live_rows=[dead])
    plan = build_slate_cash_plan(root, now=now)
    assert plan["already_bought"] == []
    assert [b["pick_id"] for b in plan["bets"]] == ["a-spread", "a-total", "b-total"]
    assert plan["today"]["spent_all_in_usd"] == 0.0  # a dead row spent nothing


def test_slate_plan_keeps_a_filled_row_as_already_bought(tmp_path: Path) -> None:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    filled = live_row("a-total", "EV-A", "total", "over", 205.5, TIP_A, now - timedelta(minutes=5))
    root = build_runtime(tmp_path, picks=slate_picks(now), live_rows=[filled])
    plan = build_slate_cash_plan(root, now=now)
    assert [a["game"] for a in plan["already_bought"]] == ["BOS@DET"]


@pytest.mark.parametrize("kind", DEAD_KINDS)
def test_digest_reports_a_dead_row_as_not_bought(tmp_path: Path, kind: str) -> None:
    root = digest_runtime(tmp_path)
    write_lines(root / "auto_buyer_ledger.jsonl", [dead_row(kind, "s2", "EV-A", "spread", "away", -5.5)])
    lines = {(d.game, d.market): d for d in build_nightly_digest(root, DAY, now=TIP_B)}
    spread = lines[("BOS@DET", "spread")]
    assert spread.bought is False and spread.result != "open" or spread.result_basis != "live order"
    assert spread.miss_reason == "order_not_filled" and spread.result_basis == "model pick, not bought"
    text = format_nightly_digest(DAY, list(lines.values()))
    assert "NOT BOUGHT: order_not_filled" in text and text.splitlines()[0].endswith(
        "0 of 4 game markets bought"
    )


# ------------------------------------------------------------------ intentional refusals are not alarms


@pytest.mark.parametrize(
    "reason",
    [
        "rejected_daily_loss_breaker",
        "rejected_budget",
        "rejected_unrealistic_edge",
        "rejected_low_edge",
        "rejected_min_topup",
    ],
)
def test_a_deliberate_buyer_refusal_is_listed_but_raises_no_alarm(tmp_path: Path, reason: str) -> None:
    now = TIP_A - timedelta(minutes=8)
    skip = {
        "book": "live",
        "cycle_at_utc": iso(now - timedelta(minutes=2)),
        "pick_id": "n1",
        "reason": reason,
        "reasons": [reason],
    }
    root = not_bought_runtime(tmp_path, cycles=[cycle(now - timedelta(minutes=2))], skips=[skip])
    report = check_not_bought(root, now=now)
    assert report["alerts"] == [] and report["rows"] == []
    assert [r["reason"] for r in report["intentional"]] == [reason]
    assert "intentional" in format_not_bought(report)


@pytest.mark.parametrize("halt", ["insufficient_cash", "kill_switch"])
def test_a_deliberate_halt_is_not_an_alarm_but_a_fault_halt_is(tmp_path: Path, halt: str) -> None:
    now = TIP_A - timedelta(minutes=8)
    root = not_bought_runtime(tmp_path, cycles=[cycle(now - timedelta(minutes=1), live_halt_reason=halt)])
    report = check_not_bought(root, now=now)
    assert report["alerts"] == [] and report["intentional"][0]["reason"] == f"halted:{halt}"
    fault = not_bought_runtime(
        tmp_path / "fault", cycles=[cycle(now - timedelta(minutes=1), live_halt_reason="submit_unknown")]
    )
    assert check_not_bought(fault, now=now)["rows"][0]["reason"] == "halted:submit_unknown"


def test_causes_nobody_chose_stay_loud(tmp_path: Path) -> None:
    now = TIP_A - timedelta(minutes=8)
    fill = {
        "pick_id": "n1",
        "outcome": "error",
        "error": "ExecutionGateError: the live ask moved",
        "buyer_decision_utc": iso(now - timedelta(minutes=3)),
    }
    root = not_bought_runtime(tmp_path / "fill", cycles=[cycle(now - timedelta(minutes=1))], fills=[fill])
    assert check_not_bought(root, now=now)["rows"][0]["reason"] == "order_attempt_failed"
    stale_quote = {
        "book": "live",
        "cycle_at_utc": iso(now - timedelta(minutes=2)),
        "pick_id": "n1",
        "reason": "rejected_stale_quote",
        "reasons": ["rejected_stale_quote"],
    }
    root2 = not_bought_runtime(
        tmp_path / "quote", cycles=[cycle(now - timedelta(minutes=2))], skips=[stale_quote]
    )
    assert len(check_not_bought(root2, now=now)["alerts"]) == 1
    root3 = not_bought_runtime(tmp_path / "gap", cycles=[cycle(now - timedelta(minutes=30))])
    assert len(check_not_bought(root3, now=now)["alerts"]) == 1


def test_the_alarm_identity_does_not_move_when_the_reason_does(tmp_path: Path) -> None:
    """A game unbought across three runs is one alarm to the widget, whatever the evidence says each time."""
    strip = lambda a: {k: v for k, v in a.items() if k != "at_utc"}
    t0 = TIP_A - timedelta(minutes=9)
    root = not_bought_runtime(tmp_path, cycles=[cycle(t0 - timedelta(minutes=20))])
    first = check_not_bought(root, now=t0)  # no recent cycle
    history = root / "logs" / "auto_buyer_cycle_history.jsonl"
    with history.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(cycle(t0 + timedelta(minutes=1))) + chr(10))
    second = check_not_bought(root, now=t0 + timedelta(minutes=2))  # a cycle ran and logged nothing
    fill = {"pick_id": "n1", "outcome": "error", "buyer_decision_utc": iso(t0 + timedelta(minutes=2))}
    write_lines(root / "logs" / "auto_buyer_live_fills.jsonl", [fill])
    third = check_not_bought(root, now=t0 + timedelta(minutes=3))  # an order attempt failed
    reasons = [r["rows"][0]["reason"] for r in (first, second, third)]
    assert reasons == ["no_recent_live_cycle", "no_decision_logged", "order_attempt_failed"]
    assert strip(first["alerts"][0]) == strip(second["alerts"][0]) == strip(third["alerts"][0])


def test_skip_records_are_read_from_the_file_of_the_ticks_et_date(tmp_path: Path) -> None:
    """The buyer files a skip under the pick's tip ET date; a game tipping after midnight ET has its
    record in tomorrow's file while the cycle (and this check) still run on tonight's date."""
    tip = datetime(2026, 12, 6, 5, 5, tzinfo=UTC)  # 12:05 AM ET on 2026-12-06
    now = tip - timedelta(minutes=8)  # 11:57 PM ET on 2026-12-05
    skip = {
        "_file_day": "2026-12-06",
        "book": "live",
        "cycle_at_utc": iso(now - timedelta(minutes=2)),
        "pick_id": "late",
        "reason": "rejected_budget",
        "reasons": ["rejected_budget"],
    }
    picks = [pick("late", "EV-L", "total", "over", 205.5, tip, tip - timedelta(hours=2), status="open")]
    root = build_runtime(tmp_path, picks=picks, cycles=[cycle(now - timedelta(minutes=2))], skips=[skip])
    report = check_not_bought(root, now=now)
    assert [r["reason"] for r in report["intentional"]] == ["rejected_budget"]


# ------------------------------------------------------------------ pick pricing and the live-path read


def test_market_probability_column_fills_the_decision_probability_like_the_buyers_projection(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    # No ask in the pick's snapshot: only the ledger's market_probability column carries a price.
    picks = [
        pick(
            "a-total",
            "EV-A",
            "total",
            "over",
            205.5,
            TIP_A,
            now,
            status="open",
            ask=None,
            market_probability=0.42,
        )
    ]
    root = build_runtime(tmp_path, picks=picks)
    rows = read_flat_rows(root, tip_from=now, tip_to=now + timedelta(days=1), statuses={"open"})
    assert rows[0]["market_probability_at_decision"] == "0.42"
    plan = build_slate_cash_plan(root, now=now)
    assert plan["bets"][0]["ask"] == pytest.approx(0.42) and plan["bets"][0]["verdict"] == "buy"


def test_a_pick_with_no_recorded_ask_is_unpriced_not_sized_at_fifty_percent(tmp_path: Path) -> None:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    picks = slate_picks(now - timedelta(hours=1))
    picks[0] = pick("a-total", "EV-A", "total", "over", 205.5, TIP_A, now, status="open", ask=None)
    root = build_runtime(tmp_path, picks=picks)
    plan = build_slate_cash_plan(root, now=now)
    by_id = {b["pick_id"]: b for b in plan["bets"]}
    assert by_id["a-total"]["verdict"] == "unpriced" and by_id["a-total"]["cost_usd"] == 0.0
    assert plan["expected_bets"] == 2 and plan["unpriced_bets"] == 1
    assert plan["dollars_needed_usd"] == pytest.approx(10.35, abs=0.02)  # two priced bets only
    assert plan["unpriced"] == [{"game": "BOS@DET", "market": "total", "tip_et": "7:30 PM ET"}]
    text = format_slate_cash_plan(plan)
    assert "UNPRICED" in text and "Unpriced (no ask recorded, left out of the dollars): BOS@DET total" in text
    assert "ask  50.0%" in text  # the two priced bets still show their own 50% ask


def test_insufficient_cash_halts_the_pass_and_later_bets_are_not_reached(tmp_path: Path) -> None:
    """The buyer ends its whole live pass at the first bet it cannot afford; a later, cheaper bet that
    would have fit is not reached."""
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    picks = slate_picks(now - timedelta(hours=1))
    # EV-B already holds $22 on another market, so only $3 of game room is left for its total (cost $3.00).
    other = live_row("b-spread", "EV-B", "spread", "home", 3.5, TIP_B, now - timedelta(minutes=30))
    other["cost_usd"], other["fee_usd"] = 22.0, 0.0
    root = build_runtime(tmp_path, picks=picks, live_rows=[other])
    plan = build_slate_cash_plan(root, now=now, cash_override_usd=4.0)
    verdicts = [(b["pick_id"], b["verdict"], b["skip_reason"]) for b in plan["bets"]]
    assert verdicts == [
        ("a-spread", "skip", "insufficient_cash"),  # $5.17 all-in against $4.00: the halt
        ("a-total", "skip", "not_reached_cash"),
        ("b-total", "skip", "not_reached_cash"),  # $3.00 would have fit; the pass has already ended
    ]
    assert plan["expected_bets"] == 0 and plan["cash_halted"] is True
    assert plan["shortfall_usd"] > 0  # the dollars needed still count everything the caps allow
    text = format_slate_cash_plan(plan)
    assert "SKIP not reached (cash)" in text and "Not reached (cash): BOS@DET total, MEM@POR total" in text
    assert "Would NOT be bought: BOS@DET spread (insufficient_cash)" in text


def test_the_plan_names_the_loss_stop_it_does_not_model(tmp_path: Path) -> None:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    off = build_slate_cash_plan(build_runtime(tmp_path / "off", picks=slate_picks(now)), now=now)
    assert "Not modeled: loss_stop_counts_open_bets" in format_slate_cash_plan(off)
    on = build_slate_cash_plan(
        build_runtime(
            tmp_path / "on", picks=slate_picks(now), state=state_file(loss_stop_counts_open_bets=True)
        ),
        now=now,
    )
    assert on[
        "loss_stop_counts_open_bets_in_state"
    ] is True and "ON in the state file" in format_slate_cash_plan(on)


def test_the_telegram_text_keeps_the_summary_and_cuts_the_bet_detail(tmp_path: Path) -> None:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    picks = [
        pick(f"p{i}", f"EV-{i}", "total", "over", 200.5, TIP_A + timedelta(minutes=i), now, status="open")
        for i in range(30)
    ]
    root = build_runtime(tmp_path, picks=picks)
    plan = build_slate_cash_plan(root, now=now, cash_override_usd=20.0)
    text = format_slate_cash_plan(plan, max_chars=1800)
    assert len(text) <= 1800
    assert "Would NOT be bought:" in text and "Not reached (cash):" in text and "Not modeled:" in text
    assert "more bet line(s) not shown" in text
    assert text.index("Would NOT be bought") < text.index("In buy order")
    assert len(format_slate_cash_plan(plan)) > 1800  # the full text is still available


def test_the_live_path_reads_open_rows_through_the_buyers_literal_query(tmp_path: Path, monkeypatch) -> None:
    from model_prediction.portfolio import buyer_reporting

    seen: list[str] = []
    real = buyer_reporting.connect_readonly

    def traced(path: Path) -> sqlite3.Connection:
        connection = real(path)
        connection.set_trace_callback(seen.append)
        return connection

    monkeypatch.setattr(buyer_reporting, "connect_readonly", traced)
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    picks = slate_picks(now) + [pick("old", "EV-0", "total", "over", 1.5, TIP_A, now, status="superseded")]
    root = build_runtime(tmp_path, picks=picks)
    window = {"tip_from": now, "tip_to": now + timedelta(days=1), "statuses": {"open"}}
    live = read_flat_rows(root, open_rows_only=True, **window)
    sql = " ".join(seen)
    assert sql.count("status = 'open'") == 2 and "event_id IS NOT NULL" in sql and "event_id IS NULL" in sql
    assert "event_start_utc" not in sql  # the tip window is applied in Python, not on an unindexed column
    seen.clear()
    dated = read_flat_rows(root, **window)
    assert "event_start_utc" in " ".join(seen)  # the CLI / replay path keeps its SQL date filter
    assert (
        sorted(r["pick_id"] for r in live)
        == sorted(r["pick_id"] for r in dated)
        == [
            "a-spread",
            "a-total",
            "b-total",
        ]
    )


# ------------------------------------------------------------------ hand-placed, audit and dashboard positions


@pytest.fixture(autouse=True)
def _no_real_dashboard_orders(monkeypatch, tmp_path_factory) -> None:
    """The held test also reads dashboard/orders.json under the repo root; these tests never see the real one."""
    from model_prediction.portfolio import buyer_reporting

    empty = tmp_path_factory.mktemp("no_repo")
    monkeypatch.setattr(buyer_reporting, "_default_repo_root", lambda: empty)


def manual_row(
    slug: str = "slug-EV-A-total",
    event_id: str = "EV-A",
    market: str = "total",
    *,
    shares: float = 5.0,
    executed: datetime | None = None,
) -> dict[str, Any]:
    """A hand-placed position the buyer imported (auto_buyer_ledger._manual_position_rows)."""
    return {
        "order_id": f"MANUAL-{slug}",
        "pick_id": f"MANUAL-{slug}",
        "manual": True,
        "model_id": "manual",
        "event_id": event_id,
        "market_type": market,
        "market_slug": slug,
        "selection": "manual",
        "token_side": "long",
        "away_team": "",
        "home_team": "",
        "event_start_utc": iso(TIP_A),
        "shares": shares,
        "cost_usd": 5.0,
        "entry_price": 0.5,
        "executed_at_utc": iso(executed or TIP_A - timedelta(minutes=40)),
        "status": "open",
        "result": "open",
        "order_state": "ORDER_STATE_FILLED",
        "fill_known": True,
        "fallback_reconciled": True,
    }


def audit_fill(
    pick_id: str, filled: float, *, event_id: str = "EV-A", market: str = "total"
) -> dict[str, Any]:
    return {
        "event_type": "order_executed",
        "subject_id": pick_id,
        "occurred_at_utc": iso(TIP_A - timedelta(minutes=35)),
        "payload": {
            "action": "buy",
            "pick_id": pick_id,
            "event_id": event_id,
            "market_type": market,
            "market_slug": f"slug-{event_id}-{market}",
            "filled_size_shares": filled,
        },
    }


NB_NOW = TIP_A - timedelta(minutes=8)


def test_a_hand_placed_position_counts_as_held_in_the_not_bought_check(tmp_path: Path) -> None:
    root = not_bought_runtime(tmp_path, cycles=[cycle(NB_NOW - timedelta(minutes=1))])
    write_lines(root / "auto_buyer_ledger.jsonl", [manual_row()])
    assert check_not_bought(root, now=NB_NOW)["alerts"] == []
    # By the game's slug key alone, as the buyer's held_events does (the import often has no event id).
    write_lines(root / "auto_buyer_ledger.jsonl", [manual_row(event_id="")])
    assert check_not_bought(root, now=NB_NOW)["alerts"] == []
    # A MANUAL row with nothing left in it holds nothing.
    write_lines(root / "auto_buyer_ledger.jsonl", [{**manual_row(), "shares": 0.0, "status": "cancelled"}])
    assert len(check_not_bought(root, now=NB_NOW)["alerts"]) == 1


def test_a_filled_buy_on_the_audit_log_or_dashboard_counts_as_held(tmp_path: Path) -> None:
    root = not_bought_runtime(tmp_path, cycles=[cycle(NB_NOW - timedelta(minutes=1))])
    write_lines(root / "audit.jsonl", [audit_fill("n1", 5.0)])
    report = check_not_bought(root, now=NB_NOW)
    assert report["alerts"] == [] and report["rows"] == []
    # A zero-fill execution, or one for another game, is not a position.
    write_lines(root / "audit.jsonl", [audit_fill("n1", 0.0), audit_fill("x", 5.0, event_id="EV-Z")])
    assert len(check_not_bought(root, now=NB_NOW)["alerts"]) == 1
    # The dashboard orders file: a filled buy of this pick holds it, a cancelled one does not.
    repo = tmp_path / "repo"
    (repo / "dashboard").mkdir(parents=True)
    orders = repo / "dashboard" / "orders.json"
    orders.write_text(
        json.dumps({"orders": [{"pick_id": "n1", "action": "buy", "status": "filled"}]}), encoding="utf-8"
    )
    assert check_not_bought(root, now=NB_NOW, repo_root=repo)["alerts"] == []
    orders.write_text(
        json.dumps({"orders": [{"pick_id": "n1", "action": "buy", "status": "canceled"}]}), encoding="utf-8"
    )
    assert len(check_not_bought(root, now=NB_NOW, repo_root=repo)["alerts"]) == 1


def test_a_blank_event_id_never_becomes_a_held_key(tmp_path: Path) -> None:
    """The buyer indexes (event, market) only when both are set; a blank id must not hide other picks."""
    created = TIP_A - timedelta(minutes=70)
    picks = [
        pick("blank-a", "", "total", "over", 205.5, TIP_A, created, status="open"),
        pick("blank-b", "", "total", "under", 210.5, TIP_A, created, status="open", teams=("lal", "mem")),
    ]
    bought = live_row("blank-a", "", "total", "over", 205.5, TIP_A, TIP_A - timedelta(minutes=30))
    root = build_runtime(
        tmp_path, picks=picks, live_rows=[bought], cycles=[cycle(NB_NOW - timedelta(minutes=1))]
    )
    report = check_not_bought(root, now=NB_NOW)
    # blank-a is held by its pick id; blank-b shares only the blank key and must still alarm.
    assert [a["pick_id"] for a in report["alerts"]] == ["blank-b"]


def test_the_slate_plan_labels_hand_positions_and_keeps_them_out_of_buyer_spend(tmp_path: Path) -> None:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    hand = manual_row(executed=now - timedelta(minutes=30))
    root = build_runtime(tmp_path, picks=slate_picks(now), live_rows=[hand])
    plan = build_slate_cash_plan(root, now=now)
    assert [(a["game"], a["market"], a["held_by"]) for a in plan["already_bought"]] == [
        ("BOS@DET", "total", "hand")
    ]
    assert [b["pick_id"] for b in plan["bets"]] == ["a-spread", "b-total"]
    assert plan["today"]["spent_all_in_usd"] == 0.0  # the buyer's totals skip MANUAL rows
    assert "BOS@DET total, bought by hand" in format_slate_cash_plan(plan)


def test_the_digest_reports_a_hand_position_as_bought_by_hand_and_not_a_model_result(tmp_path: Path) -> None:
    root = digest_runtime(tmp_path)
    hand = {
        **manual_row("slug-EV-B-total", "EV-B", "total"),
        "event_start_utc": iso(TIP_A),
        "result": "win",
        "pnl_usd": 99.0,
    }
    write_lines(
        root / "auto_buyer_ledger.jsonl",
        [
            live_row(
                "s2",
                "EV-A",
                "spread",
                "away",
                -5.5,
                TIP_A,
                TIP_A - timedelta(minutes=34),
                result="win",
                pnl=4.83,
            ),
            hand,
        ],
    )
    lines = {(d.game, d.market): d for d in build_nightly_digest(root, DAY, now=TIP_B)}
    by_hand = lines[("LAL@MEM", "total")]
    assert by_hand.bought is False and by_hand.held_by == "hand" and by_hand.pnl_usd is None
    assert by_hand.miss_reason == "bought_by_hand" and by_hand.result_basis == "not a model result"
    text = format_nightly_digest(DAY, list(lines.values()))
    assert "BOUGHT BY HAND" in text and text.splitlines()[0].endswith(
        "1 of 4 game markets bought, 1 bought by hand"
    )
    assert "99.00" not in text  # the hand row's P&L feeds nothing


# ------------------------------------------------------------------ unreadable-ledger refusals, cycle recency


@pytest.mark.parametrize(
    ("code", "loud"),
    [
        ("rejected_budget", "budget_unreadable_ledger_row"),
        ("rejected_daily_loss_breaker", "loss_stop_unreadable_ledger_row"),
    ],
)
def test_a_refusal_caused_by_an_unreadable_ledger_value_is_loud(tmp_path: Path, code: str, loud: str) -> None:
    def run(detail: str | None, sub: str) -> dict[str, Any]:
        skip = {
            "book": "live",
            "cycle_at_utc": iso(NB_NOW - timedelta(minutes=2)),
            "pick_id": "n1",
            "reason": code,
            "reasons": [code],
            **({} if detail is None else {"detail": detail}),
        }
        root = not_bought_runtime(tmp_path / sub, cycles=[cycle(NB_NOW - timedelta(minutes=2))], skips=[skip])
        return check_not_bought(root, now=NB_NOW)

    real = run("daily spend 500 reached", "real")
    assert real["alerts"] == [] and real["intentional"][0]["reason"] == code
    corrupt = run("ledger rows counted for an unreadable field: p9 (cost_usd)", "corrupt")
    assert len(corrupt["alerts"]) == 1 and corrupt["rows"][0]["reason"] == loud
    assert corrupt["intentional"] == []


def test_a_stale_live_cycle_beats_every_older_skip_record(tmp_path: Path) -> None:
    skip = {
        "book": "live",
        "cycle_at_utc": iso(NB_NOW - timedelta(minutes=40)),
        "pick_id": "n1",
        "reason": "rejected_budget",
        "reasons": ["rejected_budget"],
    }
    root = not_bought_runtime(tmp_path, cycles=[cycle(NB_NOW - timedelta(minutes=40))], skips=[skip])
    report = check_not_bought(root, now=NB_NOW)
    assert report["rows"][0]["reason"] == "no_recent_live_cycle" and report["intentional"] == []
    nothing = not_bought_runtime(tmp_path / "none", skips=[skip])  # no live cycle at all
    assert check_not_bought(nothing, now=NB_NOW)["rows"][0]["reason"] == "no_recent_live_cycle"


def test_a_skip_record_older_than_the_newest_cycle_is_ignored(tmp_path: Path) -> None:
    old = {
        "book": "live",
        "cycle_at_utc": iso(NB_NOW - timedelta(minutes=5)),
        "pick_id": "n1",
        "reason": "rejected_budget",
        "reasons": ["rejected_budget"],
    }
    cycles = [cycle(NB_NOW - timedelta(minutes=5)), cycle(NB_NOW - timedelta(minutes=1))]
    report = check_not_bought(not_bought_runtime(tmp_path, cycles=cycles, skips=[old]), now=NB_NOW)
    assert report["rows"][0]["reason"] == "no_decision_logged"  # the newest cycle logged nothing for it
    fresh = {**old, "cycle_at_utc": iso(NB_NOW - timedelta(minutes=1, seconds=20))}
    again = check_not_bought(not_bought_runtime(tmp_path / "ok", cycles=cycles, skips=[fresh]), now=NB_NOW)
    assert again["intentional"][0]["reason"] == "rejected_budget"  # logged by the newest cycle's pass


@pytest.mark.parametrize(
    ("order_sent", "reason"), [(False, "no_decision_logged"), (True, "order_not_filled")]
)
def test_an_earlier_passes_refusal_does_not_hide_a_miss(
    tmp_path: Path, order_sent: bool, reason: str
) -> None:
    # Passes are 2 minutes apart: the first refused the pick, the second said nothing or sent an order
    # that filled nothing.
    refusal = {
        "book": "live",
        "cycle_at_utc": iso(NB_NOW - timedelta(minutes=3, seconds=5)),
        "pick_id": "n1",
        "reason": "rejected_low_edge",
        "reasons": ["rejected_low_edge"],
    }
    fill = {
        "pick_id": "n1",
        "outcome": "submitted",
        "buyer_decision_utc": iso(NB_NOW - timedelta(minutes=1, seconds=5)),
    }
    root = not_bought_runtime(
        tmp_path,
        cycles=[cycle(NB_NOW - timedelta(minutes=3)), cycle(NB_NOW - timedelta(minutes=1))],
        skips=[refusal],
        fills=[fill] if order_sent else [],
    )
    report = check_not_bought(root, now=NB_NOW)
    assert report["intentional"] == [] and report["rows"][0]["reason"] == reason


def test_slate_spend_counts_pending_exposure_and_unreadable_costs_like_the_buyer(tmp_path: Path) -> None:
    now = datetime(2026, 12, 5, 21, 0, tzinfo=UTC)
    resting = live_row("r1", "EV-R", "total", "over", 200.5, TIP_B, now - timedelta(minutes=30))
    resting.update(
        {
            "cost_usd": 0.0,
            "fee_usd": 0.0,
            "shares": 0.0,
            "entry_price": 0.5,
            "order_id": "o1",
            "fallback_order_id": "gtd-1",
            "fallback_reconciled": False,
            "fallback_resting_shares": 10.0,
            "order_state": "ORDER_STATE_CANCELED",
        }
    )
    plan = build_slate_cash_plan(
        build_runtime(tmp_path / "rest", picks=slate_picks(now), live_rows=[resting]), now=now
    )
    assert plan["today"]["spent_all_in_usd"] > 5.0  # $5.00 resting plus its modeled fee, not $0
    corrupt = {
        **live_row("c1", "EV-C", "total", "over", 200.5, TIP_B, now - timedelta(minutes=30)),
        "cost_usd": "garbage",
    }
    plan2 = build_slate_cash_plan(
        build_runtime(tmp_path / "bad", picks=slate_picks(now), live_rows=[corrupt]), now=now
    )
    assert plan2["today"]["spent_all_in_usd"] == 500.0  # counted at the daily cap, as the buyer does
    assert plan2["unreadable_ledger_rows"] == ["c1 (cost_usd)"]
    assert "counted at the cap for an unreadable amount" in format_slate_cash_plan(plan2)
