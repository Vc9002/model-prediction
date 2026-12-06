"""NCAAF addendum-2 PnL read tests: PnL arithmetic (fee, push, grading) and the one-read guard. Synthetic only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research" / "forward_261127"))

import forward_core as fc
import pnl


def test_addendum2_pin_and_frozen_heads():
    ok, _ = pnl.rule_sha()
    assert ok
    rule = json.loads(pnl.RULE_PATH.read_text(encoding="utf-8"))
    assert fc.nc.file_sha256(pnl.HEADS) == rule["frozen_heads"]["sha256"]
    assert rule["extends"]["addendum_sha256"] == pnl.fw.rule_sha()[1]
    heads = json.loads(pnl.HEADS.read_text(encoding="utf-8"))["heads"]
    assert all(h["abs_diff"] < 1e-9 for h in heads.values())


def test_fee_and_returns():
    assert fc.taker_fee(0.5) == pytest.approx(0.0175)
    cost = 0.51 + 0.07 * 0.51 * 0.49
    assert pnl.bet_return(True, 0.51) == pytest.approx(1 / cost - 1)
    assert pnl.bet_return(False, 0.51) == -1.0
    assert pnl.bet_return(None, 0.51) == 0.0  # push: stake back
    assert pnl.bet_return(True, 0.51, fee=False) == pytest.approx(1 / 0.51 - 1)


def test_summary_counts_and_units():
    bets = [
        {"key": "a", "event_id": "1", "week": "2026-W40", "ask": 0.5, "won": True},
        {"key": "b", "event_id": "2", "week": "2026-W40", "ask": 0.5, "won": False},
        {"key": "c", "event_id": "3", "week": "2026-W41", "ask": 0.5, "won": None},
    ]
    for b in bets:
        b["net"], b["gross"] = (
            pnl.bet_return(b["won"], b["ask"]),
            pnl.bet_return(b["won"], b["ask"], fee=False),
        )
    s = pnl.summary(bets)
    assert s["w_l_p"] == [1, 1, 1]
    assert s["units_gross"] == pytest.approx(0.0)
    assert s["units_net"] == pytest.approx(1 / 0.5175 - 2)
    assert s["cumulative_units_by_week"]["2026-W41"] == pytest.approx(round(1 / 0.5175 - 2, 3))


def test_grading_on_the_contract():
    sc = {"margin": -3.0, "total": 47.0}
    assert fc.grade_contract(("home", 3.5), "spread", sc) is True  # -3 + 3.5 > 0
    assert fc.grade_contract(("away", -3.0), "spread", sc) is None  # push
    assert fc.grade_contract(("under", 47.5), "total", sc) is True
    assert fc.grade_contract(("away", None), "moneyline", sc) is True


def test_paired_counts_only_one_arm_keys():
    def bet(k, net):
        return {"key": k, "net": net, "week": "w"}

    keys = [{"key": k, "week": w} for k, w in (("a", "w1"), ("b", "w1"), ("c", "w2"))]
    p = pnl.paired([bet("a", 1.0), bet("b", -1.0)], [bet("a", 1.0), bet("c", 0.9)], keys)
    assert p["both"]["n"] == 1 and p["both"]["units_B_minus_A"] == 0.0
    assert p["only_A"] == {"n": 1, "units": -1.0}
    assert p["only_B"] == {"n": 1, "units": 0.9}
    assert p["per_key_B_minus_A"]["units_total"] == pytest.approx(1.9)


def test_one_read_guard(tmp_path, monkeypatch):
    log = tmp_path / "read_log.jsonl"
    monkeypatch.setattr(pnl.fw, "_git", lambda *a: "deadbeef")
    pnl.claim_read("sha-x", log)
    with pytest.raises(SystemExit):
        pnl.claim_read("sha-x", log)
    pnl.claim_read("sha-y", log)  # a different addendum keeps its own single read
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2


def test_run_refuses_without_opt_in():
    with pytest.raises(fc.ForwardOptInError):
        pnl.cmd_run(type("A", (), {"opt_in": None})())


def test_v5_and_v7_feature_columns():
    mu = np.array([3.0, -2.0, 7.0])
    x = pnl.v5_cols(mu, np.array([2, 6, 11]))
    assert x.tolist() == [[3.0, 0, 0, 0], [0, -2.0, 0, 0], [0, 0, 7.0, 0]]
    assert pnl.v7_cols([]).shape == (0, 3)
