"""Targeted unit tests for research C9 (role-aware minutes) & C10 helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from model_prediction.production_registry import compute_artifact_hash

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from spread_c9_c10.models import C9Params, _redistribute_minutes, select_majority_side


def test_c9_redistributes_starter_minutes_to_rotation_bench() -> None:
    mpg = {"s1": 34.0, "s2": 32.0, "s3": 30.0, "s4": 28.0, "s5": 26.0, "r1": 22.0, "r2": 18.0, "d1": 8.0}
    # Starter s1 is OUT (p_play ~ 0)
    p_play = {"s1": 0.0, "s2": 0.96, "s3": 0.96, "s4": 0.96, "s5": 0.96, "r1": 0.96, "r2": 0.96, "d1": 0.50}
    sr = {"s1": 1.0, "s2": 1.0, "s3": 1.0, "s4": 1.0, "s5": 1.0, "r1": 0.1, "r2": 0.0, "d1": 0.0}
    params = C9Params(
        rot_weight=2.0, starter_weight=1.0, deep_weight=0.3, max_upscale=1.5, max_player_min=39.0
    )

    mins, repl = _redistribute_minutes(mpg, p_play, sr, params)

    assert mins["s1"] == 0.0
    # Rotation bench r1 absorbs proportionally more upside than deep bench d1
    gain_r1 = (mins["r1"] - p_play["r1"] * mpg["r1"]) / mpg["r1"]
    gain_d1 = (mins["d1"] - p_play["d1"] * mpg["d1"]) / mpg["d1"]
    assert gain_r1 > gain_d1
    assert sum(mins.values()) + repl == pytest.approx(240.0, abs=1e-6)
    for val in mins.values():
        assert val <= params.max_player_min + 1e-6


def test_c9_scales_down_when_expected_exceeds_240() -> None:
    mpg = {f"p{i}": 35.0 for i in range(8)}  # 280 mpg total
    p_play = {f"p{i}": 1.0 for i in range(8)}
    sr = {f"p{i}": 0.8 for i in range(8)}
    mins, repl = _redistribute_minutes(mpg, p_play, sr, C9Params())
    assert repl == 0.0
    assert sum(mins.values()) == pytest.approx(240.0, abs=1e-6)


def test_nba_anchor_v11_research_artifacts_are_separated_and_hash_verified() -> None:
    player_art = json.loads((REPO / "config/models/research/nba-player-v10.json").read_text(encoding="utf-8"))
    spread_art = json.loads(
        (REPO / "config/models/research/nba-anchor-v11-spread.json").read_text(encoding="utf-8")
    )
    spread_v12_art = json.loads(
        (REPO / "config/models/research/nba-anchor-v12-spread.json").read_text(encoding="utf-8")
    )
    total_art = json.loads(
        (REPO / "config/models/research/nba-anchor-v11-total.json").read_text(encoding="utf-8")
    )

    assert spread_art["artifact_hash"] == compute_artifact_hash(spread_art)
    assert spread_v12_art["artifact_hash"] == compute_artifact_hash(spread_v12_art)
    assert total_art["artifact_hash"] == compute_artifact_hash(total_art)
    assert spread_art["model_version"] == "nba-anchor-v11-spread"
    assert spread_v12_art["model_version"] == "nba-anchor-v12-spread"
    assert total_art["model_version"] == "nba-anchor-v11-total"
    assert list(spread_art["markets"].keys()) == ["spread"]
    assert list(spread_v12_art["markets"].keys()) == ["spread"]
    assert list(total_art["markets"].keys()) == ["total"]
    assert spread_art["markets"]["spread"]["lambda"] == pytest.approx(0.2830723860159493)
    assert spread_v12_art["markets"]["spread"]["lambda"] == 0.0
    assert spread_v12_art["markets"]["spread"]["sigma"] == pytest.approx(13.792)
    assert total_art["markets"]["total"]["lambda"] == 0.0
    assert spread_art["underlying_artifact_hash"]["spread"] == player_art["artifact_hash"]
    assert spread_v12_art["underlying_artifact_hash"]["spread"] == player_art["artifact_hash"]
    assert total_art["underlying_artifact_hash"]["total"] == player_art["artifact_hash"]
    assert spread_art["status"] == "research"
    assert spread_v12_art["status"] == "research"
    assert total_art["status"] == "research"


def test_select_majority_side_picks_over_50_even_if_other_ask_is_cheaper() -> None:
    # 49.4% at 48c has higher edge (-0.14%) than 50.6% at 53c (-3.89%),
    # but the production rule picks the >50% side (50.6%).
    pick_long, p, ask_p, _, _ = select_majority_side(0.494, 0.48, 0.53)
    assert not pick_long
    assert p == pytest.approx(0.506)
    assert ask_p == pytest.approx(0.53)

    # Exact 50/50 tie breaks using tie_p_long
    pick_long_tb, p_tb, _, _, _ = select_majority_side(0.5, 0.49, 0.51, tie_p_long=0.45)
    assert not pick_long_tb
    assert p_tb == pytest.approx(0.5)
