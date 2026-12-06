"""Daily-job reliability: no needless buyer-lock wait, logs kept, VACUUM only when it reclaims."""

from __future__ import annotations

import importlib
import sqlite3
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from model_prediction import log_maintenance
from model_prediction.cli import daily

# ``model_prediction.cli.main`` is shadowed by the function the package re-exports.
cli_main = importlib.import_module("model_prediction.cli.main")


@pytest.mark.parametrize(
    ("skip_settlement", "decoupled", "waits_for_buyer_lock"),
    [(True, True, False), (False, True, True), (True, False, True)],
)
def test_daily_only_waits_for_the_buyer_lock_when_it_needs_it(
    monkeypatch, tmp_path, skip_settlement, decoupled, waits_for_buyer_lock
) -> None:
    waits: list[float] = []
    reconciled: list[bool] = []

    @contextmanager
    def buyer_lock(seconds):
        waits.append(seconds)
        yield None  # held by the worker for the whole wait

    @contextmanager
    def live_lock(_seconds):
        yield True

    monkeypatch.setattr(daily, "hold_auto_buyer_lock", buyer_lock)
    monkeypatch.setattr(daily, "hold_live_book_lock", live_lock)
    monkeypatch.setattr(daily, "_skip_auto_buyer_for_verification", lambda: False)
    monkeypatch.setattr(daily, "_auto_buyer_is_decoupled", lambda: decoupled)
    monkeypatch.setattr(daily, "_auto_buyer_cycle_owns_live_reconcile", lambda: True)
    monkeypatch.setattr(daily, "_daily_cancels_all_resting", lambda: False)
    monkeypatch.setattr(daily, "_run_auto_buyer_step12", lambda _date: {"status": "ran"})
    from model_prediction.portfolio import auto_buyer_ledger

    monkeypatch.setattr(
        auto_buyer_ledger,
        "reconcile_pending_auto_buyer_fallbacks",
        lambda *_a, **_k: reconciled.append(True) or {},
    )
    laps: list[str] = []
    args = SimpleNamespace(skip_settlement=skip_settlement, date="2026-12-03")
    _, _, reconcile = daily._run_auto_buyer_steps(args, tmp_path, laps.append)
    assert bool(waits) is waits_for_buyer_lock
    assert (reconcile["status"] == "ok") is not waits_for_buyer_lock
    assert bool(reconciled) is not waits_for_buyer_lock
    assert laps[0] == "auto_buyer_settle_11b"


def test_daily_log_is_not_truncated_but_other_logs_are(tmp_path) -> None:
    text = "".join(f"line {i}\n" for i in range(6000))
    for name in ("daily_2026-12-03.log", "worker.log"):
        (tmp_path / name).write_text(text, encoding="utf-8")
    log_maintenance.prune_stale_logs(tmp_path, max_file_size_mb=0.02)
    assert len((tmp_path / "daily_2026-12-03.log").read_text().splitlines()) == 6000
    assert len((tmp_path / "worker.log").read_text().splitlines()) == 5000


def test_vacuum_only_when_there_is_space_to_reclaim(tmp_path) -> None:
    def build(name: str, delete: int) -> None:
        conn = sqlite3.connect(tmp_path / name)
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, body BLOB)")
        conn.executemany("INSERT INTO t (body) VALUES (?)", [(b"x" * 3000,) for _ in range(200)])
        conn.commit()
        conn.execute("DELETE FROM t WHERE id <= ?", (delete,))
        conn.commit()
        conn.close()

    build("tight.db", 3)
    build("loose.db", 180)
    assert sorted(log_maintenance.compact_sqlite_databases(tmp_path)) == ["loose.db", "tight.db"]

    def free_pages(name: str) -> int:
        conn = sqlite3.connect(tmp_path / name)
        try:
            return conn.execute("PRAGMA freelist_count;").fetchone()[0]
        finally:
            conn.close()

    assert free_pages("loose.db") == 0
    assert free_pages("tight.db") > 0  # left alone: rewriting it would reclaim almost nothing


@pytest.mark.parametrize(("value", "armed"), [("1500", [1500.0]), ("", []), ("soon", []), ("0", [])])
def test_hang_dump_is_armed_only_with_a_positive_time(monkeypatch, value, armed) -> None:
    calls: list[float] = []
    monkeypatch.setenv("MODEL_PREDICTION_HANG_DUMP_SECONDS", value)
    monkeypatch.setattr(cli_main.faulthandler, "dump_traceback_later", lambda s, repeat: calls.append(s))
    cli_main._arm_hang_dump()
    assert calls == armed
