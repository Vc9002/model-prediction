"""Small auto-buyer fixes from the 2026-12-05 review ("Smaller items").

Covers: strict on/off parsing of three state-file settings (the string "false" read as on), the
bounded ``git rev-parse`` in the supervisor, the retried state-file replace behind the dashboard kill
switch, disabled live cohorts staying in the drawdown report, and ROI over fee-inclusive cost.
Everything runs against tmp files; nothing reads the runtime root or reaches the exchange.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from model_prediction import run_supervisor
from model_prediction.portfolio import auto_executor, nba_ml_v6_paper_trial, ncaab_paper_trial
from model_prediction.portfolio.auto_buyer_drawdown import live_cohort_drawdown_report
from model_prediction.portfolio.auto_buyer_ledger import summarize_auto_buyer_performance
from model_prediction.portfolio.auto_buyer_report import _book_stats
from model_prediction.portfolio.auto_executor import (
    _base_auto_execution_kwargs_from_state,
    parse_state_switch,
)

# ------------------------------------------------------------------ 1. strict on/off parsing


@pytest.mark.parametrize("value", [False, "false", "False", " FALSE ", "0", "no", "off", "Off"])
def test_off_spellings_read_off(value):
    assert parse_state_switch(value, name="x", default=True) is False


def test_only_a_real_true_reads_on():
    assert parse_state_switch(True, name="x") is True


@pytest.mark.parametrize("value", ["true", "True", "1", "yes", "on"])
def test_on_spellings_are_not_a_real_boolean_and_read_off_with_a_warning(value, caplog):
    # The state file enables only with a real true (``enabled is True``), so text never turns buying on.
    with caplog.at_level(logging.WARNING, logger=auto_executor.logger.name):
        assert parse_state_switch(value, name="x") is False
    assert "treating it as OFF" in caplog.text


def test_missing_key_takes_the_default():
    assert parse_state_switch(None, name="x") is False
    assert parse_state_switch(None, name="x", default=True) is True


@pytest.mark.parametrize("value", ["maybe", "", "  ", 2, 1, 0.5, [], {}, ["false"]])
def test_unparseable_value_reads_off_and_warns(value, caplog):
    with caplog.at_level(logging.WARNING, logger=auto_executor.logger.name):
        assert parse_state_switch(value, name="edge_scaled_sizing_enabled", default=True) is False
    assert "edge_scaled_sizing_enabled" in caplog.text


@pytest.mark.parametrize("value", ["false", "0", "no", "off"])
def test_string_false_does_not_turn_edge_scaled_sizing_on(value):
    kwargs = _base_auto_execution_kwargs_from_state({"edge_scaled_sizing_enabled": value})
    assert kwargs["edge_scaled_sizing_enabled"] is False


@pytest.mark.parametrize("value", ["maybe", "true", 1, [], ""])
def test_unparseable_edge_scaled_sizing_stays_on_because_scaling_only_shrinks_stakes(value, caplog):
    with caplog.at_level(logging.WARNING, logger=auto_executor.logger.name):
        kwargs = _base_auto_execution_kwargs_from_state({"edge_scaled_sizing_enabled": value})
    assert kwargs["edge_scaled_sizing_enabled"] is True
    assert "treating it as ON" in caplog.text


def test_real_booleans_and_a_missing_key_keep_working_for_edge_scaled_sizing():
    assert _base_auto_execution_kwargs_from_state({"edge_scaled_sizing_enabled": True})[
        "edge_scaled_sizing_enabled"
    ]
    assert not _base_auto_execution_kwargs_from_state({"edge_scaled_sizing_enabled": False})[
        "edge_scaled_sizing_enabled"
    ]
    assert not _base_auto_execution_kwargs_from_state({})["edge_scaled_sizing_enabled"]


def _trial_runtime(monkeypatch, module, tmp_path, file_name: str, settings: dict[str, Any]) -> None:
    (tmp_path / file_name).write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr(
        module.RuntimePaths,
        "resolve",
        lambda *a, **k: SimpleNamespace(runtime_root=tmp_path, repo_root=tmp_path),
    )
    monkeypatch.setattr(module, "PAPER_AUTO_BUYER_DATA_ROOT", tmp_path / "paper")

    def _must_not_run(*_a, **_k):
        raise AssertionError("the paper trial ran although its enabled value reads off")

    # The first thing an enabled trial does after reading its settings.
    monkeypatch.setattr(module, "settle_paper_if_due", _must_not_run)


@pytest.mark.parametrize("value", ["false", "0", "no", "off", "maybe"])
def test_nba_ml_paper_trial_string_enabled_does_not_run(tmp_path, monkeypatch, value):
    _trial_runtime(
        monkeypatch,
        nba_ml_v6_paper_trial,
        tmp_path,
        nba_ml_v6_paper_trial.SETTINGS_FILE_NAME,
        {"enabled": value, "model_id": "nba-moneyline-v9", "market_type": "moneyline"},
    )
    assert nba_ml_v6_paper_trial.run_nba_ml_v6_paper_trial() == {"status": "disabled"}


@pytest.mark.parametrize("value", ["false", "0", "no", "off", "maybe"])
def test_ncaab_paper_trial_string_enabled_does_not_run(tmp_path, monkeypatch, value):
    _trial_runtime(
        monkeypatch,
        ncaab_paper_trial,
        tmp_path,
        "auto_buyer_ncaab_spread_paper_trial.json",
        {
            "enabled": value,
            "model_id": "ncaab-spread-v7",
            "market_type": "spread",
            "min_saved_edge": 0.05,
            "max_saved_edge_exclusive": 0.08,
        },
    )
    assert ncaab_paper_trial.run_ncaab_spread_paper_trial() == {"status": "disabled"}


# ------------------------------------------------------------------ 2. bounded git rev-parse


def test_git_sha_is_bounded_and_a_hung_git_reads_unknown(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path / "runtime"))
    seen: dict[str, Any] = {}

    def hung_git(cmd, **kwargs):
        seen.update(kwargs)
        # What subprocess.run does when the timeout passes: kill the child, raise.
        if kwargs.get("timeout") is None:
            raise AssertionError("git rev-parse was started without a timeout")
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(run_supervisor.subprocess, "run", hung_git)
    (tmp_path / "repo" / "data").mkdir(parents=True)
    sup = run_supervisor.RunSupervisor(
        repo_root=tmp_path / "repo", db_path=tmp_path / "runs.db", heartbeat_interval_seconds=0.05
    )
    try:
        assert sup._git_sha() == "unknown"
    finally:
        sup.close()
    assert 0 < seen["timeout"] <= 10


# ------------------------------------------------------------------ 3. state-file replace retry


@pytest.fixture
def state_file(tmp_path, monkeypatch):
    path = tmp_path / "auto_buyer_state.json"
    path.write_text(json.dumps({"enabled": True, "mode": "paper", "_state_version": 3}), encoding="utf-8")
    monkeypatch.setattr(auto_executor, "AUTO_BUYER_STATE_FILE", path)
    monkeypatch.setattr(auto_executor, "DATA", tmp_path)
    sleeps: list[float] = []
    monkeypatch.setattr(auto_executor.time, "sleep", sleeps.append)
    return SimpleNamespace(path=path, sleeps=sleeps)


def _flaky_replace(monkeypatch, fail_times: int, error: type[OSError] = PermissionError):
    real = Path.replace
    calls = {"state": 0}

    def replace(self, target):
        if str(self).endswith(".json.tmp"):
            calls["state"] += 1
            if calls["state"] <= fail_times:
                raise error(5, "Access is denied")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    return calls


def test_kill_switch_save_survives_a_brief_windows_replace_error(state_file, monkeypatch):
    calls = _flaky_replace(monkeypatch, fail_times=2)
    auto_executor._update_auto_buyer_state({"enabled": False})
    saved = json.loads(state_file.path.read_text(encoding="utf-8"))
    assert saved["enabled"] is False and saved["_state_version"] == 4
    assert calls["state"] == 3
    assert state_file.sleeps == [0.05, 0.1]  # short, bounded, growing


@pytest.mark.parametrize("error", [PermissionError, OSError])
def test_a_persistent_replace_error_still_raises_after_five_tries(state_file, monkeypatch, error):
    calls = _flaky_replace(monkeypatch, fail_times=99, error=error)
    with pytest.raises(OSError, match="Access is denied"):
        auto_executor._update_auto_buyer_state({"enabled": False})
    assert calls["state"] == 5 == auto_executor.STATE_REPLACE_ATTEMPTS
    assert len(state_file.sleeps) == 4 and sum(state_file.sleeps) < 1.0
    # The live file is untouched: the failed save did not clobber the switch.
    assert json.loads(state_file.path.read_text(encoding="utf-8"))["enabled"] is True


# ------------------------------------------------------------------ 4. disabled cohorts in drawdown

LIVE_SPREAD = {
    "model_id": "ncaab-spread-v7",
    "sport": "ncaab",
    "market": "spread",
    "min_saved_edge": 0.05,
    "max_saved_edge_exclusive": 0.12,
    "mode": "live",
    "enabled": True,
    "approved_by": "operator",
    "approved_at_utc": "2026-11-25",
}
RETIRED = {
    **LIVE_SPREAD,
    "model_id": "nba-anchor-v10",
    "sport": "nba",
    "min_saved_edge": -0.25,
    "max_saved_edge_exclusive": 0.25,
    "flat_units": 1,
    "enabled": False,
}
RETIRED_PAPER = {**RETIRED, "mode": "paper", "paper_twin": True}

_n = 0


def _row(result: str, pnl: float, *, model: str, sport: str, cost: float = 10.0, **extra: Any):
    global _n
    _n += 1
    settled = result in ("win", "loss", "push")
    return {
        "order_id": f"o-{_n}",
        "pick_id": f"p-{_n}",
        "model_id": model,
        "sport": sport.upper(),
        "market_type": "spread",
        "executed_at_utc": "2026-11-26T20:00:00Z",
        "result": result,
        "status": "settled" if settled else "open",
        "pnl_usd": pnl,
        "cost_usd": cost,
        "shares": 20.0,
        "unit_value_usd": 5.0,
        "settled_at_utc": f"2026-11-27T00:{_n % 60:02d}:00Z" if settled else "",
        **extra,
    }


def _drawdown(tmp_path: Path, rows: list[dict[str, Any]], cohorts: list[dict[str, Any]], **state: Any):
    (tmp_path / "auto_buyer_ledger.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    return live_cohort_drawdown_report({"enabled": True, "cohorts": cohorts, **state}, data_root=tmp_path)


def test_a_disabled_live_cohort_keeps_its_history_labeled_disabled(tmp_path):
    rows = [_row("win", 5.0, model="ncaab-spread-v7", sport="ncaab")]
    rows += [_row("loss", -10.0, model="nba-anchor-v10", sport="nba") for _ in range(3)]
    report = _drawdown(tmp_path, rows, [LIVE_SPREAD, RETIRED, RETIRED_PAPER])
    assert report["status"] == "ok"
    active, retired = report["cohorts"]  # the active cohort first, the retired one after it
    assert active["enabled"] is True and active["display_label"] == active["label"]
    assert retired["enabled"] is False
    assert retired["model_id"] == "nba-anchor-v10" and retired["market"] == "spread"
    assert retired["display_label"] == f"{retired['label']} (disabled)"
    assert retired["label"].endswith(":live")  # the paper twin is not a live cohort: not listed
    assert (retired["losses"], retired["settled"], retired["pnl_usd"]) == (3, 3, pytest.approx(-30.0))
    assert len(report["cohorts"]) == 2


def test_a_disabled_cohort_never_raises_a_warning_and_changes_nothing_else(tmp_path):
    rows = [_row("loss", -100.0, model="nba-anchor-v10", sport="nba", cost=100.0) for _ in range(20)]
    report = _drawdown(tmp_path, rows, [LIVE_SPREAD, RETIRED])
    retired = next(c for c in report["cohorts"] if not c["enabled"])
    assert retired["current_drawdown_usd"] == pytest.approx(2000.0)  # the history is all there
    assert retired["warnings"] == [] and report["warnings"] == []
    # The same rows under an enabled cohort do warn, so the silence above comes from the flag.
    on = _drawdown(tmp_path, rows, [LIVE_SPREAD, {**RETIRED, "enabled": True}])
    assert on["warnings"]


def test_a_switched_off_duplicate_of_an_active_cohort_is_not_listed_twice(tmp_path):
    report = _drawdown(tmp_path, [], [{**LIVE_SPREAD, "enabled": False}, LIVE_SPREAD])
    assert [c["enabled"] for c in report["cohorts"]] == [True]


def test_a_disabled_entry_with_a_bad_field_is_still_skipped(tmp_path):
    bad = {**RETIRED, "max_saved_edge_exclusive": None}  # a live cohort may not be open-ended
    report = _drawdown(tmp_path, [], [LIVE_SPREAD, bad])
    assert [c["enabled"] for c in report["cohorts"]] == [True]


# ------------------------------------------------------------------ 5. ROI on fee-inclusive cost


def test_drawdown_roi_divides_by_cost_including_the_fee(tmp_path):
    # One loss and one win, each cost 10 with a 0.5 fee: P&L -10.5 and +9.5 (20 shares less 10.5).
    rows = [
        _row("loss", -10.5, model="ncaab-spread-v7", sport="ncaab", fee_usd=0.5),
        _row("win", 9.5, model="ncaab-spread-v7", sport="ncaab", fee_usd=0.5),
    ]
    c = _drawdown(tmp_path, rows, [LIVE_SPREAD])["cohorts"][0]
    assert c["cost_usd"] == pytest.approx(20.0)  # the fee-free figure keeps its meaning
    assert c["cost_incl_fee_usd"] == pytest.approx(21.0)
    assert c["roi"] == pytest.approx(-1.0 / 21.0, abs=1e-6)
    assert c["last30_roi"] == pytest.approx(-1.0 / 21.0, abs=1e-6)


def test_drawdown_roi_of_legacy_rows_without_a_fee_is_unchanged(tmp_path):
    rows = [
        _row("loss", -10.0, model="ncaab-spread-v7", sport="ncaab"),
        _row("win", 5.0, model="ncaab-spread-v7", sport="ncaab"),
    ]
    c = _drawdown(tmp_path, rows, [LIVE_SPREAD])["cohorts"][0]
    assert c["roi"] == pytest.approx(-5.0 / 20.0)


def _report_row(result: str, pnl: float, cost: float, fee: float | None) -> dict[str, Any]:
    return {
        "status": "settled",
        "result": result,
        "record_result": result,
        "pnl_usd": pnl,
        "cost_usd": cost,
        "fee_usd": fee,
        "shares": 20.0,
        "requested_shares": None,
        "primary_filled_shares": None,
        "clv_cents": None,
        "clv_mid_cents": None,
        "close_independent_of_buy": False,
        "saved_edge": None,
        "live_edge": None,
    }


def test_report_roi_divides_net_pnl_by_cost_including_fees():
    rows = [_report_row("loss", -10.5, 10.0, 0.5), _report_row("win", 9.5, 10.0, 0.5)]
    stats = _book_stats(rows)
    assert stats["pnl_net_usd"] == pytest.approx(-1.0)
    assert stats["staked_usd"] == pytest.approx(20.0)
    assert stats["settled_cost_incl_fee_usd"] == pytest.approx(21.0)
    assert stats["roi"] == pytest.approx(-1.0 / 21.0, abs=1e-4)


def test_report_roi_of_legacy_rows_without_a_fee_is_unchanged():
    stats = _book_stats([_report_row("loss", -10.0, 10.0, None), _report_row("win", 5.0, 10.0, None)])
    assert stats["roi"] == pytest.approx(-0.25)


def test_ledger_summary_roi_uses_the_fee_inclusive_cost():
    records = [
        {
            "status": "settled",
            "result": "loss",
            "cost_usd": 10.0,
            "fee_usd": 0.5,
            "pnl_usd": -10.5,
            "shares": 20,
        },
        {
            "status": "settled",
            "result": "win",
            "cost_usd": 10.0,
            "fee_usd": 0.5,
            "pnl_usd": 9.5,
            "shares": 20,
        },
    ]
    summary = summarize_auto_buyer_performance(records)
    assert summary["settled_cost_usd"] == pytest.approx(20.0)
    assert summary["settled_cost_incl_fee_usd"] == pytest.approx(21.0)
    assert summary["realized_roi_pct"] == round(-1.0 / 21.0 * 100.0, 1)
