"""Unit tests for NBA Total v13 research module & artifact."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from total_v13.models import (
    AdaptiveV13PlayerState,
    compute_pm_drift_from_quotes,
    pace_scaled_sigma,
    score_v13_steam_decision,
    structural_total_from_components,
)

from model_prediction.features.nba_player_ratings import BoxPrior, MinutesModel, RatingParams
from model_prediction.production_registry import compute_artifact_hash


def test_adaptive_v13_season_isolated_pace_resets_across_seasons() -> None:
    art = json.loads((REPO / "config/models/research/nba-player-v10.json").read_text(encoding="utf-8"))
    mm = MinutesModel.from_dict(art["minutes_model"])
    bp = BoxPrior.from_dict(art["box_prior"]["365"])
    st = AdaptiveV13PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        bp,
        mm,
        fringe_rates=bp.fringe_rates,
        pace_decay=0.82,
        isolate_pace_by_season=True,
    )
    st._season_pace[("BOS", 2026)] = [-6.0] * 20
    st._season_pace[("BOS", 2027)] = [4.0] * 10
    # At >= 8 current-season games, prior season is excluded completely
    dev_27 = st.pace_dev_for("BOS", 2027)
    assert dev_27 > 0.0
    assert st.pace_dev_for("BOS", 2026) < 0.0


def test_structural_total_and_pace_scaled_sigma() -> None:
    comp = {
        "pts_hl3": 220.0,
        "pts_hl10": 224.0,
        "pts_hl25": 226.0,
        "poss_hl3": 98.0,
        "poss_hl10": 100.0,
        "poss_hl25": 102.0,
        "league_pace": 100.0,
        "fatigue_total": -1.5,
        "ot_bump": 1.2,
        "playoff_offset": 0.0,
    }
    val_no_ot = structural_total_from_components(comp, w3=0.10, w10=0.45, w25=0.45, ot_scale=0.0)
    expected_pts = 0.10 * 220.0 + 0.45 * 224.0 + 0.45 * 226.0
    expected_poss = 0.10 * 98.0 + 0.45 * 100.0 + 0.45 * 102.0
    assert val_no_ot == pytest.approx(expected_pts + (expected_poss - 100.0) * 0.55 - 1.5, rel=1e-9)

    s_lo = pace_scaled_sigma(18.08, 94.0, 98.5, gamma=0.50)
    s_hi = pace_scaled_sigma(18.08, 104.0, 98.5, gamma=0.50)
    assert s_lo < 18.08 < s_hi


def test_nba_anchor_v13_total_artifact_hash_is_valid() -> None:
    p = REPO / "config/models/research/nba-anchor-v13-total.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["artifact_hash"] == compute_artifact_hash(doc)
    assert doc["markets"]["total"]["lambda"] == 0.0
    assert doc["markets"]["total"]["sigma"] == 18.08
    assert doc["markets"]["total"]["require_live_anchor"] is True


def test_nba_anchor_v13_steam_decision_and_artifact() -> None:
    p = REPO / "config/models/research/nba-anchor-v13-steam-total.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["artifact_hash"] == compute_artifact_hash(doc)
    assert doc["markets"]["total"]["all_games_coverage"] is True
    assert doc["markets"]["total"]["live_override_drift"] == 0.02

    # Pre-live orderbook drift drives decision across all games when non-zero
    drift, drift_pts = compute_pm_drift_from_quotes(0.50, 0.50, 0.54, 0.46, sigma=18.08)
    assert drift > 0.03
    assert drift_pts > 0.0
    dec_pre = score_v13_steam_decision(
        line=225.5,
        anchor=225.5,
        is_live_espn=False,
        sigma=18.08,
        pm_drift=drift,
        pm_drift_pts=drift_pts,
        hl_blend=220.0,
        ask_over=0.54,
        ask_under=0.47,
        ask_size_over=100.0,
        ask_size_under=100.0,
    )
    assert dec_pre["pick_over"] is True

    # Live ESPN keeps live anchor on weak noise (< 2%), but overrides on strong orderbook steam (>= 2%)
    dec_live_weak = score_v13_steam_decision(
        line=225.5,
        anchor=223.0,
        is_live_espn=True,
        sigma=18.08,
        pm_drift=0.01,
        pm_drift_pts=0.45,
        hl_blend=228.0,
        ask_over=0.51,
        ask_under=0.50,
        ask_size_over=100.0,
        ask_size_under=100.0,
    )
    assert dec_live_weak["pick_over"] is False

    dec_live_strong = score_v13_steam_decision(
        line=225.5,
        anchor=225.8,
        is_live_espn=True,
        sigma=18.08,
        pm_drift=-0.03,
        pm_drift_pts=-1.3,
        hl_blend=228.0,
        ask_over=0.50,
        ask_under=0.51,
        ask_size_over=100.0,
        ask_size_under=100.0,
    )
    assert dec_live_strong["pick_over"] is False

    # Exact 50% live ESPN anchor ties break via hl_blend
    dec_live_tie = score_v13_steam_decision(
        line=225.5,
        anchor=225.5,
        is_live_espn=True,
        sigma=18.08,
        pm_drift=0.0,
        pm_drift_pts=0.0,
        hl_blend=225.4,
        ask_over=0.52,
        ask_under=0.51,
        ask_size_over=100.0,
        ask_size_under=100.0,
    )
    assert dec_live_tie["pick_over"] is False
