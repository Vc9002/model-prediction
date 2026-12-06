"""The pending-tests status command may only ever run counts modes (``scripts/pending_tests_status.py``)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("pending_tests_status", REPO / "scripts" / "pending_tests_status.py")
status = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = status
SPEC.loader.exec_module(status)


def test_the_commands_are_exactly_the_reviewed_counts_modes():
    got = {(c.script, c.args) for c in status.CHECKS}
    assert got == {
        ("scripts/nba_research/capture_health.py", ()),
        ("scripts/ncaab_research/spread_v7_afternoon/afternoon.py", ("counts",)),
        ("scripts/ncaab_research/challenger_261127/challenger.py", ("w3-coverage",)),
        ("scripts/ncaab_research/total_v6_1/forward_read.py", ("counts",)),
        ("scripts/ncaab_research/focus_261127/spread_reread.py", ("status",)),
        ("scripts/nba_research/ml_rule85/report.py", ("status",)),
        ("scripts/nba_research/ml_line_fwd/report.py", ("counts",)),
    }
    for check in status.CHECKS:
        assert (REPO / check.script).is_file(), check.script
        # nothing may be appended to the argv on its way out
        assert status.command(check) == [sys.executable, str(status.REPO / check.script), *check.args]


def test_no_read_stage_or_opt_in_flag_and_no_report_whose_run_is_the_read():
    for check in status.CHECKS:
        assert "read" not in check.args
        assert not any(a.startswith(("--allow", "--accept", "--window")) for a in check.args)
        assert "ml_logodds_fwd" not in check.script and "injury_side" not in check.script


def test_a_failing_command_is_shown_and_sets_the_exit_code(monkeypatch, capsys):
    def fake_run(argv, **kwargs):
        bad = argv[1].endswith("capture_health.py")
        return subprocess.CompletedProcess(argv, 1 if bad else 0, stdout="counts", stderr="why" if bad else "")

    monkeypatch.setattr(status.subprocess, "run", fake_run)
    monkeypatch.setattr(status, "has_data", lambda repo: True)
    assert status.main([]) == 1
    out = capsys.readouterr().out
    assert "needs a look: captures" in out and "why" in out
    assert status.main(["--only", "a3"]) == 0
    out = capsys.readouterr().out
    assert "A4:" not in out and "read each block" in out


def test_a_checkout_without_data_runs_nothing(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise AssertionError("nothing may run")

    monkeypatch.setattr(status.subprocess, "run", fail)
    monkeypatch.setattr(status, "REPO", tmp_path)
    assert status.main([]) == 2


def test_another_runtime_root_in_the_shell_is_overridden(monkeypatch):
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", "X:/elsewhere")
    assert status.environment()["MODEL_PREDICTION_RUNTIME_ROOT"] == status.DEFAULT_RUNTIME


def test_a_timeout_counts_as_needing_a_look(monkeypatch):
    def fake_run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(status.subprocess, "run", fake_run)
    code, output = status.run(status.CHECKS[0], {})
    assert code == 1 and "timed out" in output


def test_unknown_key_is_refused():
    with pytest.raises(SystemExit):
        status.main(["--only", "a1"])
