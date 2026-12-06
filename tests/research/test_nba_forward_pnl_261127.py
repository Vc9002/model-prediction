"""NBA forward PnL read (addendum-2): PnL arithmetic, grading, side rule, refit cutoff, one-read guard."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "nba_research" / "forward_261127"))

import forward as fw
import pnl


def test_addendum2_pin_does_not_touch_addendum1() -> None:
    pin = pnl.verify_addendum2()
    assert pin["rule_sha256"] == pnl.ADDENDUM2_SHA.read_text(encoding="utf-8").split()[0]
    fw.verify_addendum()  # addendum-1 still verifies unchanged


def test_fee_and_units_arithmetic() -> None:
    ask = 0.52
    fee = 0.07 * ask * (1 - ask)
    assert pnl.cost_of(ask) == pytest.approx(ask + fee)
    assert pnl.cost_of(ask, gross=True) == ask
    assert pnl.units(1, ask) == pytest.approx((1 - (ask + fee)) / (ask + fee))
    assert pnl.units(1, ask, gross=True) == pytest.approx((1 - ask) / ask)
    assert pnl.units(0, ask) == -1.0
    assert pnl.units(None, ask) == 0.0  # push: 0 U, still a bet


def test_summary_counts_pushes_as_bets() -> None:
    bets = [
        {"event_id": "a", "et_date": "2026-11-10", "ask": 0.5, "outcome": 1},
        {"event_id": "b", "et_date": "2026-11-10", "ask": 0.5, "outcome": 0},
        {"event_id": "c", "et_date": "2026-11-11", "ask": 0.5, "outcome": None},
    ]
    for b in bets:
        b["units"] = pnl.units(b["outcome"], b["ask"])
        b["units_gross"] = pnl.units(b["outcome"], b["ask"], gross=True)
    s = pnl.summarize(bets, draws=50)
    assert s["n"] == 3 and s["w_l_p"] == [1, 1, 1]
    assert s["units_gross"] == pytest.approx(0.0)
    assert s["roi_net"] == pytest.approx((pnl.units(1, 0.5) - 1.0) / 3)
    assert s["cumulative_units_by_date"][-1][2] == pytest.approx(s["units_net"], abs=1e-4)
    assert pnl.summarize([])["verdict"] == "NO BETS"


def test_grading_through_attach() -> None:
    scores = {"e": {"home_score": 105, "away_score": 102}}
    bets = [
        {"event_id": "e", "market_type": "spread", "selection": "home", "line": -3.0, "ask": 0.5},
        {"event_id": "e", "market_type": "spread", "selection": "away", "line": 2.5, "ask": 0.5},
        {"event_id": "e", "market_type": "total", "selection": "under", "line": 207.5, "ask": 0.5},
        {"event_id": "e", "market_type": "moneyline", "selection": "home", "line": None, "ask": 0.6},
    ]
    out = pnl.attach(bets, scores)
    assert [b["outcome"] for b in out] == [None, 0, 1, 1]
    assert out[0]["units"] == 0.0 and out[1]["units"] == -1.0
    with pytest.raises(fw.ForwardGuardError):
        pnl.attach([dict(bets[0], event_id="missing")], scores)


def test_side_rule_uses_real_ask_of_each_side() -> None:
    assert pnl.side_rule(0.494, 0.50, 0.51) is None
    assert pnl.side_rule(0.494, 0.49, 0.52) == "home"
    assert pnl.side_rule(0.48, 0.53, 0.50) == "away"


def test_arm_b_refit_uses_only_strictly_prior_games() -> None:
    start = datetime(2026, 11, 8, tzinfo=UTC)
    keys, scores = [], {}
    for i in range(20):
        tip = start + timedelta(days=i, hours=24)
        keys.append(
            {
                "key": f"g{i}|spread|home",
                "event_id": f"g{i}",
                "event_start_utc": tip.isoformat(),
                "created_at_utc": (tip - timedelta(hours=6)).isoformat(),
                "et_date": tip.date().isoformat(),
                "home_line": 2.5,
                "p_home_cover": 0.4 + 0.01 * i,
            }
        )
        scores[f"g{i}"] = {"home_score": 100 + (i % 7), "away_score": 100}
    prior = {"p": np.full(50, 0.5), "o": np.tile([0, 1], 25), "line": np.zeros(50), "margin": np.ones(50)}
    _, log = pnl.arm_b_probs(keys, scores, prior)
    for entry in log:
        cutoff = datetime.fromisoformat(entry["cutoff_utc"])
        allowed = sum(1 for k in keys if fw.parse_utc(k["event_start_utc"]) + fw.SETTLE_LAG < cutoff)
        assert entry["in_season_keys"] == allowed
    assert log[0]["in_season_keys"] == 0
    with pytest.raises(fw.ForwardGuardError):  # a cutoff that admits every game would train on scored games
        pnl.arm_b_probs(keys, scores, prior, settled=lambda _s, _c: True)


def test_one_read_guard(tmp_path: Path) -> None:
    log = tmp_path / "read_log.jsonl"
    pnl.assert_one_read(log)  # absent: allowed
    log.write_text("", encoding="utf-8")
    pnl.assert_one_read(log)  # empty: allowed
    log.write_text('{"mode": "real"}\n', encoding="utf-8")
    with pytest.raises(fw.ForwardGuardError):
        pnl.assert_one_read(log)


def test_read_cli_refuses_without_opt_in(capsys: pytest.CaptureFixture[str]) -> None:
    assert pnl.main(["read"]) == 2
    assert "REFUSED" in capsys.readouterr().out
