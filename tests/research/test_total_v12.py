"""Unit tests for NBA Total v12 research module."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from total_v12.models import AdaptiveBaselinePlayerState, select_max_net_edge_side
from total_v12.run_study import FREEZE_CUTOFF_DATE, HOLDOUT_START, VAL_START

from model_prediction.features.nba_player_ratings import BoxPrior, MinutesModel, RatingParams


def _dummy_state(*, rolling_games: int = 300, prior_games: float = 30.0) -> AdaptiveBaselinePlayerState:
    artifact = json.loads((REPO / "config/models/research/nba-player-v10.json").read_text(encoding="utf-8"))
    mm = MinutesModel.from_dict(artifact["minutes_model"])
    bp = BoxPrior.from_dict(artifact["box_prior"]["365"])
    return AdaptiveBaselinePlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        bp,
        mm,
        fringe_rates=bp.fringe_rates,
        rolling_games=rolling_games,
        prior_games=prior_games,
    )


def test_adaptive_baseline_shrinks_current_toward_prior() -> None:
    st = _dummy_state(rolling_games=300, prior_games=30.0)
    # 10 prior-season games at pace=95, eff=110; 10 current-season games at pace=105, eff=120
    for _ in range(10):
        st.league.append((2026, 95.0, 110.0))
    for _ in range(10):
        st.league.append((2027, 105.0, 120.0))
    eff, pace = st._baselines("2026-11-10")
    w = 10.0 / (10.0 + 30.0)
    assert eff == pytest.approx(w * 120.0 + (1.0 - w) * 110.0, rel=1e-9)
    assert pace == pytest.approx(w * 105.0 + (1.0 - w) * 95.0, rel=1e-9)


def test_select_max_net_edge_side_tie_break_and_skew() -> None:
    # Equal asks on exact 50% -> tie_p_over breaks toward over (>= 0.5)
    po, p, a, fee, edge = select_max_net_edge_side(0.5, 0.52, 0.52, fee_coeff=0.06, tie_p_over=0.55)
    assert po is True
    assert p == 0.5
    assert a == 0.52
    assert fee == pytest.approx(0.06 * 0.52 * 0.48)
    assert edge == pytest.approx(0.5 - 0.52 - fee)

    # Skewed asks on 50% -> picks lower-cost side
    po2, _, a2, _, _ = select_max_net_edge_side(0.5, 0.49, 0.53, fee_coeff=0.06, tie_p_over=0.40)
    assert po2 is True
    assert a2 == 0.49


def test_split_boundaries_keep_sealed_a2_untouched() -> None:
    assert VAL_START == "2025-11-03"
    assert HOLDOUT_START == "2026-02-23"
    assert FREEZE_CUTOFF_DATE == "2026-12-04"
