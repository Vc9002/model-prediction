from pathlib import Path

import yaml

from model_prediction.production_registry import ProductionModelRegistry
from model_prediction.sports.tennis.moneyline import TENNIS_V6_VERSION
from model_prediction.sports.tennis.spread import TENNIS_GAMES_V4_VERSION as SPREAD_V4
from model_prediction.sports.tennis.spread import tennis_games_model as spread_games_model
from model_prediction.sports.tennis.total import TENNIS_GAMES_V4_VERSION as TOTAL_V4
from model_prediction.sports.tennis.total import tennis_games_model as total_games_model

REPO = Path(__file__).resolve().parents[3]


def test_tennis_serving_models_wired_end_to_end():
    registry = ProductionModelRegistry.load(REPO)

    # Tennis is out of scope (2026-11-13): nothing serves, and the entries to restore stay registered.
    for market in ("moneyline", "spread", "total"):
        assert registry.champion("TENNIS", market) is None
    assert TENNIS_V6_VERSION == "tennis-surface-elo-v6"
    assert registry.entries[TENNIS_V6_VERSION].rollback_model == "tennis-surface-elo-v5"
    assert SPREAD_V4 == TOTAL_V4 == "tennis-games-markov-v4"
    assert registry.entries[SPREAD_V4].rollback_model == "tennis-games-markov-v3"

    # 4. Model entry points instantiate cleanly
    m_spread = spread_games_model()
    assert m_spread.version == "tennis-games-markov-v4"

    m_total = total_games_model()
    assert m_total.version == "tennis-games-markov-v4"

    # 5. config/model.yaml has all 3 markets enabled for TENNIS
    model_yaml_path = REPO / "config" / "model.yaml"
    with open(model_yaml_path, encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)
    tennis_cfg = model_cfg["models"]["TENNIS"]
    assert set(tennis_cfg["markets"]) == {"moneyline", "spread", "total"}
