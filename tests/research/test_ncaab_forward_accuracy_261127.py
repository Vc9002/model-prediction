"""Tests for the NCAAB forward accuracy read (addendum-3): loss arithmetic, paired sign, calibration bins,
event dedupe, the one-read guard and the opt-in. Synthetic only; no 2026-27 outcome is read."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
FWD = REPO / "scripts" / "ncaab_research" / "forward_261127"
for _p in (REPO / "src", REPO / "scripts" / "ncaab_research" / "feature_lab_261127", FWD):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_spec = importlib.util.spec_from_file_location("ncaab_forward_accuracy_261127", FWD / "forward_accuracy.py")
fa = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fa
_spec.loader.exec_module(fa)


def test_per_row_losses_and_push():
    mu = np.array([5.0, -2.0, 0.0])
    p = np.array([0.7, 0.4, 0.5])
    actual = np.array([8.0, 1.0, 3.0])
    line = np.array([3.5, 0.5, 3.0])
    L = fa.per_row(mu, p, actual, line)
    assert list(L["ae"]) == [3.0, 3.0, 3.0]
    assert L["brier"][0] == pytest.approx(0.09)  # covered, p 0.7
    assert L["brier"][1] == pytest.approx(0.36)  # covered, p 0.4
    assert np.isnan(L["brier"][2]) and np.isnan(L["miss"][2])  # push excluded
    assert list(L["miss"][:2]) == [0.0, 1.0]
    assert L["logloss"][0] == pytest.approx(-np.log(0.7))


def test_paired_sign_positive_means_candidate_more_accurate():
    dates = np.array(["2026-11-20", "2026-11-21"] * 10)
    d = np.full(20, 0.5)  # served loss - candidate loss
    s = fa.paired_stat(dates, d)
    assert s["point"] == pytest.approx(0.5) and s["n"] == 20 and s["n_dates"] == 2


def test_calibration_bins():
    p = np.array([0.05, 0.15, 0.15, 0.95, 1.0])
    o = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    t = fa.calibration_table(p, o)
    assert [b["n"] for b in t] == [1, 2, 2]
    assert t[1]["observed_pct"] == pytest.approx(50.0)


def test_event_rows_dedupe_earliest_pre_tip_and_v7_scope():
    rows = [
        {"model_id": "ncaab-total-v6", "market_type": "total", "event_id": "1", "pick_id": "b",
         "created_at_utc": "2026-11-20T15:00:00Z", "event_start_utc": "2026-11-20T23:00:00Z"},
        {"model_id": "ncaab-total-v6", "market_type": "total", "event_id": "1", "pick_id": "a",
         "created_at_utc": "2026-11-20T12:00:00Z", "event_start_utc": "2026-11-20T23:00:00Z"},
        {"model_id": "ncaab-total-v6", "market_type": "total", "event_id": "2", "pick_id": "c",
         "created_at_utc": "2026-11-21T01:00:00Z", "event_start_utc": "2026-11-20T23:00:00Z"},  # after tip
        {"model_id": "ncaab-spread-v7", "market_type": "spread", "event_id": "3", "pick_id": "d",
         "created_at_utc": "2026-11-20T12:00:00Z", "event_start_utc": "2026-11-20T23:00:00Z"},  # before v7 scope
    ]  # fmt: skip
    out, _st = fa.event_rows(rows, set())
    assert [r["pick_id"] for r in out] == ["a"]


def test_one_read_guard(tmp_path):
    log = tmp_path / "read_log.jsonl"
    fa.append_read_line("x", log)
    with pytest.raises(SystemExit) as ei:
        fa.append_read_line("x", log)
    assert ei.value.code == 2
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1


def test_read_refuses_without_opt_in():
    with pytest.raises(SystemExit) as ei:
        fa.main(["read"])
    assert ei.value.code == 2


def test_addendum3_pin():
    import lab_common as lc

    add = json.loads(fa.ADD3_PATH.read_text(encoding="utf-8"))
    assert lc.canonical_sha256(add) == fa.ADD3_STAMP.read_text(encoding="utf-8").split()[0]
    assert add["family"]["K"] == fa.K == 6
    assert "no ask" in add["no_market_inputs"]
