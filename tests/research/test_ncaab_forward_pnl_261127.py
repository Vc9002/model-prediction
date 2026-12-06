"""Tests for the NCAAB forward PnL read (addendum-2): fee, push and grading arithmetic, side selection, the
one-read guard and the opt-in. Synthetic only; no 2026-27 outcome is read."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
FWD = REPO / "scripts" / "ncaab_research" / "forward_261127"
for _p in (REPO / "src", REPO / "scripts" / "ncaab_research" / "feature_lab_261127", FWD):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_spec = importlib.util.spec_from_file_location("ncaab_forward_pnl_261127", FWD / "forward_pnl.py")
fp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fp
_spec.loader.exec_module(fp)


def test_fee_matches_auto_buyer_ledger():
    from model_prediction.portfolio.auto_buyer_ledger import taker_fee_per_share

    for p in (0.3, 0.5, 0.52, 0.8):
        assert fp.fee(p) == pytest.approx(taker_fee_per_share(p))
    assert fp.fee(0.5) == pytest.approx(0.0175)


def test_bet_pnl_win_loss_push_and_no_bet():
    won = np.array([1.0, 0.0, np.nan, 1.0])
    ask = np.array([0.5, 0.5, 0.5, np.nan])
    net = fp.bet_pnl(won, ask)
    assert net[0] == pytest.approx(1 / 0.5175 - 1)
    assert net[1] == -1.0 and net[2] == 0.0 and net[3] == 0.0
    gross = fp.bet_pnl(won, ask, net=False)
    assert gross[0] == pytest.approx(1.0)
    # break-even all-in price at 52c ask: 52c + 0.07 x 0.52 x 0.48 = 53.75c
    assert 0.52 + fp.fee(0.52) == pytest.approx(0.537472)


def test_side_won_grading_and_push():
    side = np.array([1.0, -1.0, 1.0, -1.0, 0.0, 1.0])
    actual = np.array([7.0, 7.0, 3.0, 3.0, 9.0, np.nan])
    line = np.array([6.5, 6.5, 3.0, 3.0, 0.0, 1.0])
    w = fp.side_won(side, actual, line)
    assert w[0] == 1.0 and w[1] == 0.0
    assert np.isnan(w[2]) and np.isnan(w[3])  # push at an integer line
    assert np.isnan(w[4]) and np.isnan(w[5])  # no bet / no outcome


def test_block_counts_and_roi():
    d = pd.DataFrame({"line_home": [0.5, 0.5, 3.0, 0.5], "game_day": ["2026-11-20"] * 2 + ["2026-11-21"] * 2})
    side = np.array([1.0, 1.0, 1.0, 0.0])
    ask = np.array([0.5, 0.5, 0.5, 0.5])
    actual = np.array([5.0, -5.0, 3.0, 5.0])
    b = fp.block(d, side, ask, actual)
    assert (b["bets"], b["graded"], b["wins"], b["losses"], b["pushes_or_no_outcome"]) == (3, 2, 1, 1, 1)
    assert b["units_net"] == pytest.approx(1 / 0.5175 - 2)
    assert b["roi_net_pct"] == pytest.approx(100 * (1 / 0.5175 - 2) / 2)
    assert b["units_gross"] == pytest.approx(0.0)


def test_edge_side_picks_best_nonnegative_side():
    p = np.array([0.60, 0.40, 0.52, 0.55])
    ah = np.array([0.52, 0.52, 0.52, np.nan])
    aa = np.array([0.50, 0.50, 0.50, 0.50])
    s = fp.edge_side(p, ah, aa)
    assert list(s) == [1.0, -1.0, 0.0, 0.0]  # 0.52 - 0.5375 < 0; away 0.48 - 0.5175 < 0; no home ask
    band = fp.edge_side(
        np.array([0.60, 0.70]), np.array([0.52, 0.52]), np.array([0.5, 0.5]), band=(0.05, 0.12)
    )
    assert list(band) == [1.0, 0.0]


def test_threshold_side():
    assert list(fp.threshold_side(np.array([0.4, -0.6, 2.1]), 0.5)) == [0.0, -1.0, 1.0]


def test_team_side_prefix_match():
    assert fp.team_side("Wright State", "Wright State Raiders", "St. Bonaventure Bonnies") == "home"
    assert fp.team_side("Kansas", "Kansas State Wildcats", "Kansas Jayhawks") == "away"
    assert fp.team_side("Duke", "Wright State Raiders", "St. Bonaventure Bonnies") is None


def test_one_read_guard(tmp_path):
    log = tmp_path / "read_log.jsonl"
    fp.append_read_line("abc", log)
    assert fp.read_logged("abc", log)
    with pytest.raises(SystemExit) as ei:
        fp.append_read_line("abc", log)
    assert ei.value.code == 2
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1
    fp.append_read_line("other", log)  # a different sha is a different read
    assert json.loads(log.read_text(encoding="utf-8").splitlines()[1])["addendum2_sha256"] == "other"


def test_read_refuses_without_opt_in():
    with pytest.raises(SystemExit) as ei:
        fp.main(["read"])
    assert ei.value.code == 2


def test_addendum2_pin():
    import lab_common as lc

    add = json.loads(fp.ADD2_PATH.read_text(encoding="utf-8"))
    assert lc.canonical_sha256(add) == fp.ADD2_STAMP.read_text(encoding="utf-8").split()[0]
    assert add["descriptive_only"] is True
    assert add["relation"]["addendum_1_sha256"].startswith("e2a2258e")


def test_block_skips_a_side_without_an_ask():
    d = pd.DataFrame({"line_home": [0.5, 0.5], "game_day": ["2026-11-20", "2026-11-21"]})
    b = fp.block(d, np.array([1.0, 1.0]), np.array([0.5, np.nan]), np.array([5.0, 5.0]))
    assert (b["bets"], b["graded"], b["wins"]) == (1, 1, 1)
    assert b["mean_ask_cents"] == pytest.approx(50.0)
