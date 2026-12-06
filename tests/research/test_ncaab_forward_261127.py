"""Tests for the NCAAB forward read of 2026-27 (quick 261127-fwd-ncaab-forward-read).

Synthetic fixtures only, except the pin checks, which read the committed addendum files. No 2026-27 outcome
is read here.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
FWD = REPO / "scripts" / "ncaab_research" / "forward_261127"
LAB = REPO / "scripts" / "ncaab_research" / "feature_lab_261127"
for _p in (REPO / "src", LAB, FWD):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_spec = importlib.util.spec_from_file_location("ncaab_forward_261127", FWD / "forward.py")
fw = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fw  # dataclasses resolve their module through sys.modules
_spec.loader.exec_module(fw)
import lab_common as lc


# ------------------------------------------------------------------------------------------- pins
def test_addendum_pin_matches_stamp_and_extends_phase1_rule():
    add = json.loads(fw.ADDENDUM_PATH.read_text(encoding="utf-8"))
    assert lc.canonical_sha256(add) == fw.STAMP_PATH.read_text(encoding="utf-8").split()[0]
    assert add["extends_rule"]["sha256"] == fw.PHASE1_RULE_SHA
    assert add["family"]["K"] == fw.K_FAMILY == 5
    assert "NO IM TELLING U TO TEST ON 26-27 SETTLED GAMES" == add["operator_go_ahead"]["quote"]


def test_amendment_a2_pin_amends_addendum_one():
    a2 = json.loads(fw.A2_PATH.read_text(encoding="utf-8"))
    assert lc.canonical_sha256(a2) == fw.A2_STAMP.read_text(encoding="utf-8").split()[0]
    assert a2["amends"]["sha256"] == fw.addendum_sha()
    assert fw.a2_sha() == lc.canonical_sha256(a2)


def test_phase1_lock_is_untouched_by_import():
    # forward.py must never disarm the phase-1 guard (it uses its own loaders instead)
    assert lc.is_locked(2027, "2026-11-20")
    assert lc.is_locked(None, "2026-07-01")
    assert not lc.is_locked(2026, "2026-03-01")


# ------------------------------------------------------------------------------------------- opt-in guards
def test_history_loader_refuses_without_opt_in():
    with pytest.raises(SystemExit) as ei:
        fw.load_2027_history(False, fw.LAST_GAME_DAY)
    assert ei.value.code == 2


def test_outcome_join_refuses_without_opt_in():
    df = pd.DataFrame([{"espn_event_id": "1", "home_team": "A Aces", "away_team": "B Bees"}])
    with pytest.raises(SystemExit) as ei:
        fw.join_outcomes(df, {"1": {"box": {"a aces": 70.0, "b bees": 60.0}}}, False)
    assert ei.value.code == 2


def test_read_refuses_without_opt_in():
    with pytest.raises(SystemExit) as ei:
        fw.main(["read"])
    assert ei.value.code == 2


# ------------------------------------------------------------------------------------------- join
def test_join_orients_by_team_name_and_drops_conflicts():
    df = pd.DataFrame(
        [
            # ledger home = ESPN away (neutral-floor reversal): oriented by name, not label
            {"espn_event_id": "1", "home_team": "B Bees", "away_team": "A Aces"},
            {"espn_event_id": "2", "home_team": "C Cats", "away_team": "D Dogs"},
            {"espn_event_id": "3", "home_team": "E Eels", "away_team": "F Foxes"},
            {"espn_event_id": None, "home_team": "G", "away_team": "H"},
        ]
    )
    finals = {
        "1": {"box": {"a aces": 70.0, "b bees": 60.0}, "pbox": {"a aces": 70.0, "b bees": 60.0}},
        "2": {"box": {"c cats": 80.0, "d dogs": 75.0}, "pbox": {"c cats": 81.0, "d dogs": 75.0}},
        "3": {"pbox": {"e eels": 66.0, "f foxes": 64.0}},
    }
    d, stats = fw.join_outcomes(df, finals, True)
    assert d.loc[0, "actual_margin"] == -10.0 and d.loc[0, "actual_total"] == 130.0
    assert np.isnan(d.loc[1, "actual_margin"])  # two sources disagree -> no outcome
    assert d.loc[2, "actual_margin"] == 2.0
    assert np.isnan(d.loc[3, "actual_margin"])
    assert stats["joined"] == 2 and stats["conflicting_sources"] == 1 and stats["no_local_final"] == 1


def test_home_line_and_outcome_vector_follow_selection_handicap():
    # away at -6.5 means away must win by 7+: home covers iff home margin > -6.5
    assert fw.home_line("away", -6.5) == -6.5
    assert fw.home_line("home", 3.5) == -3.5
    d = pd.DataFrame({"line_home": [-6.5, -6.5, 140.0], "actual_margin": [-7.0, -6.0, np.nan]})
    o = fw.outcome_vec(d.iloc[:2], "spread")
    assert list(o) == [0.0, 1.0]
    t = pd.DataFrame({"line_home": [140.0, 140.0], "actual_total": [140.0, 141.0]})
    o = fw.outcome_vec(t, "total")
    assert np.isnan(o[0]) and o[1] == 1.0


def test_grade_rows_selection_oriented():
    d = pd.DataFrame(
        {
            "selection": ["away", "home", "over", "under", "home"],
            "line": [-6.5, 2.0, 140.5, 140.5, None],
            "market_type": ["spread", "spread", "total", "total", "moneyline"],
            "actual_margin": [-7.0, -2.0, 0.0, 0.0, 3.0],
            "actual_total": [0.0, 0.0, 141.0, 141.0, 0.0],
        }
    )
    assert list(fw.grade_rows(d)) == [1.0, 0.0, 1.0, -1.0, 1.0]


# ------------------------------------------------------------------------------------------- ARM B cutoff
def _arm_b_fixture(n: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 11, 10, 15, tzinfo=UTC)
    tips = np.array([t0 + timedelta(hours=8 * i) for i in range(n)])
    decisions = np.array([t - timedelta(hours=2) for t in tips])
    o = rng.integers(0, 2, n).astype(float)
    return tips, decisions, o


def _mean_of_pool(o: np.ndarray):
    def fit_fn(pool: np.ndarray) -> float:
        return float(o[pool].mean()) if pool.any() else -1.0

    def pred_fn(fit: float, rows: np.ndarray) -> np.ndarray:
        return np.full(int(rows.sum()), fit)

    return fit_fn, pred_fn


def test_arm_b_pool_holds_only_games_ended_before_the_anchor():
    tips, decisions, _o = _arm_b_fixture()
    for dec in decisions:
        a = fw.anchor_of(dec)
        assert a <= dec and dec - a < timedelta(days=1)
        pool = fw.arm_b_pool_mask(tips, a)
        lag = timedelta(hours=fw.GAME_LENGTH_H + fw.ARM_B_BUFFER_H)
        assert all(t + lag <= a for t in tips[pool])
        assert all(t > dec for t in tips[tips >= dec])  # the scored game and later games stay out


def test_arm_b_predictions_ignore_own_and_future_outcomes():
    """Leak test: flipping the outcome of any game not ended by a row's anchor never moves that row's
    ARM B prediction. Removing the cutoff in ``arm_b_pool_mask`` makes this fail."""
    tips, decisions, o = _arm_b_fixture()
    base, _ = fw.arm_b_predict(decisions, tips, o, *_mean_of_pool(o))
    lag = timedelta(hours=fw.GAME_LENGTH_H + fw.ARM_B_BUFFER_H)
    for i, dec in enumerate(decisions):
        a = fw.anchor_of(dec)
        future = np.array([t + lag > a for t in tips])
        o2 = o.copy()
        o2[future] = 1.0 - o2[future]
        moved, _ = fw.arm_b_predict(decisions, tips, o2, *_mean_of_pool(o2))
        assert moved[i] == base[i]


def test_arm_b_refuses_a_row_inside_its_own_pool(monkeypatch):
    tips, decisions, o = _arm_b_fixture()
    monkeypatch.setattr(fw, "arm_b_pool_mask", lambda t, a: np.ones(len(t), bool))
    with pytest.raises(AssertionError):
        fw.arm_b_predict(decisions, tips, o, *_mean_of_pool(o))


# ------------------------------------------------------------------------------------------- PIT history cut
class _S:
    def __init__(self, games):
        self.games = games


def test_pit_cut_steps_back_when_last_evening_games_had_not_ended():
    games = [
        {"day": "2026-11-09", "start": "2026-11-10T03:00Z"},  # 22:00 ET tip, ends 01:00 ET 11-10
        {"day": "2026-11-08", "start": "2026-11-08T20:00Z"},
    ]
    early = datetime(2026, 11, 10, 5, 44, tzinfo=UTC)  # 00:44 ET run
    late = datetime(2026, 11, 10, 11, 0, tzinfo=UTC)
    assert fw.pit_cut("2026-11-10", early, _S(games)) == "2026-11-09"
    assert fw.pit_cut("2026-11-10", late, _S(games)) == "2026-11-10"


# ------------------------------------------------------------------------------------------- frozen maps
def test_beta_map_matches_phase1_estimator():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.1, 0.9, 4000)
    o = (rng.uniform(size=4000) < 0.5 + 0.5 * (p - 0.5)).astype(float)
    import evaluate as ev

    ref = ev.fit_v10(p, o, "beta")
    mine = fw.fit_beta(p, o)
    grid = np.linspace(0.05, 0.95, 19)
    assert np.allclose(mine(grid), ref(grid), atol=1e-9)


def test_player_box_record_matches_phase1_loader_shape():
    r = {
        "d1_vs_d1": True,
        "home": {
            "player_box_available": True,
            "team_id": "1",
            "players": [
                {
                    "has_stats": True,
                    "did_not_play": False,
                    "fga": 10,
                    "fta": 2,
                    "tov": 1,
                    "minutes": 30,
                    "athlete_id": 7,
                    "starter": True,
                },
                {"has_stats": True, "did_not_play": True, "fga": 5},
            ],
            "totals": {"fga": 10, "fta": 2, "points": 20, "oreb": 3, "tov": 1, "stl": 1, "blk": 0, "pf": 2},
        },
        "away": {"player_box_available": False},
    }
    rec = fw.player_box_record(r)
    assert rec["away"] is None
    h = rec["home"]
    assert h["complete"] and h["tot_pts"] == 20.0 and h["sums"]["fga"] == 10
    assert h["players"] == [("7", 30.0, True, 10 + lc.FT_WEIGHT * 2 + 1)]


def test_verdict_rules():
    assert fw.verdict_member(229, 5, 0.017, 0.007, 0.001, 0.02) == "INSUFFICIENT-N"
    assert fw.verdict_member(2000, 30, 0.005, 0.007, 0.01, 0.01) == "CONFIRMED-FORWARD"
    assert fw.verdict_member(2000, 30, 0.005, 0.007, 0.2, 0.01) == "NOT-CONFIRMED"
    assert fw.verdict_arm_b(205, 12, 0.002, 0.007, 0.01, -0.001) == "A-BETTER"
    assert fw.verdict_arm_b(205, 12, 0.002, 0.007, 0.3, -0.001) == "NO-DIFFERENCE"
    assert fw.verdict_arm_b(205, 9, 0.002, 0.007, 0.01, 0.001) == "INSUFFICIENT-N"
