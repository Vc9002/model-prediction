"""NCAAF addendum-3 accuracy read tests: loss arithmetic, verdict labels and the one-read guard. Synthetic only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research" / "forward_261127"))

import accuracy as acc
import forward_core as fc


def test_addendum3_pin():
    ok, _ = acc.rule_sha()
    assert ok
    rule = json.loads(acc.RULE_PATH.read_text(encoding="utf-8"))
    assert rule["family"]["K"] == 5
    assert fc.nc.file_sha256(acc.PROXY) == rule["proxy"]["sha256"]
    assert rule["extends"]["addendum_2_sha256"] == acc.pnl.rule_sha()[1]


def test_losses_arithmetic():
    ym = np.array([7.0, -3.0, 0.0])
    yt = np.array([50.0, 41.0, 60.0])
    hsl = np.array(
        [-3.5, -3.0, np.nan]
    )  # home -3.5 covers at +7; at -3 the home side loses by 3: away covers
    tcl = np.array([49.5, 41.0, np.nan])
    pred = {
        "mu": np.array([5.0, -1.0, 2.0]),
        "tot": np.array([48.0, 45.0, 55.0]),
        "p_home": np.array([0.7, 0.4, 0.6]),
        "p_cover": np.array([0.6, 0.5, np.nan]),
        "p_over": np.array([0.5, 0.5, np.nan]),
    }
    out = acc.losses(pred, ym, yt, hsl, tcl)
    assert out["margin_abs"].tolist() == [2.0, 2.0, 2.0]
    assert out["total_err"].tolist() == [2.0, -4.0, 5.0]
    assert out["ml_brier"][0] == pytest.approx(0.09) and np.isnan(out["ml_brier"][2])  # tie excluded
    assert out["ml_wrong"][:2].tolist() == [0.0, 0.0]
    assert out["cover_brier"][0] == pytest.approx(0.16)  # 7 - 3.5 > 0: home covered
    assert out["cover_brier"][1] == pytest.approx(0.25)
    assert np.isnan(out["over_brier"][1])  # 41 on 41: push excluded


def test_labels():
    assert acc.label(0.5, 0.01, 700, 0.1, 0.25) == "IMPROVES-ACCURACY"
    assert acc.label(-0.5, 0.01, 700, 0.1, 0.25) == "WORSE"
    assert acc.label(0.05, 0.4, 700, 0.1, 0.25) == "NO-DIFFERENCE"
    assert acc.label(0.05, 0.4, 700, 0.7, 0.25) == "INSUFFICIENT-N"
    assert acc.label(0.5, 0.01, 50, 0.1, 0.25) == "INSUFFICIENT-N"


def test_calibration_bins():
    bins = acc.calib_bins(np.array([0.05, 0.15, 0.95, 1.0]), np.array([0.0, 1.0, 1.0, 1.0]))
    assert [b["n"] for b in bins] == [1, 1, 2]
    assert bins[-1]["realised_pct"] == 100.0


def test_one_read_guard(tmp_path, monkeypatch):
    log = tmp_path / "read_log.jsonl"
    monkeypatch.setattr(acc.fw, "_git", lambda *a: "deadbeef")
    acc.claim_read("sha-acc", log)
    with pytest.raises(SystemExit):
        acc.claim_read("sha-acc", log)


def test_run_refuses_without_opt_in():
    with pytest.raises(fc.ForwardOptInError):
        acc.cmd_run(type("A", (), {"opt_in": None})())
