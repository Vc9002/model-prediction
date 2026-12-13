"""Export hash-verified production artifacts for ``nba-ml-v13``.

Produces two artifacts from strictly Train-only (< 2025-11-03) parameters:
  1. ``config/models/research/nba-ml-v13-engine.json``:
     Frozen ``minutes_model``, ``box_prior`` (``365``, ``c10``, ``90``),
     ``elo_settings``, ``player_settings``, and L2 logistic parameters
     extracted from ``config/models/research/nba-ml-v13.json`` +
     ``config/models/research/nba-player-v10.json``.
  2. ``config/models/nba-ml-v13.json``:
     Production serving contract registered in ``config/production.yaml``
     linking ``nba-ml-v13-engine`` via ``underlying_artifact_hash``.

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/ml_v13/export_production_artifact.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from spread_c9_c10.models import fit_box_prior

from model_prediction.features.nba_player_ratings import MinutesModel, load_box_games
from model_prediction.production_registry import compute_artifact_hash

RESEARCH_V13_PATH = REPO / "config" / "models" / "research" / "nba-ml-v13.json"
PLAYER_ARTIFACT_PATH = REPO / "config" / "models" / "research" / "nba-player-v10.json"
BOX_PATH = REPO / "data" / "research" / "nba_v10" / "player" / "box_games.jsonl"
ENGINE_OUT_PATH = REPO / "config" / "models" / "research" / "nba-ml-v13-engine.json"
PRODUCTION_OUT_PATH = REPO / "config" / "models" / "nba-ml-v13.json"

VAL_START = "2025-11-03"


def _write_hash_verified(path: Path, payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "artifact_hash"}
    digest = compute_artifact_hash(clean)
    clean["artifact_hash"] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return digest


def export_artifacts() -> tuple[str, str]:
    research = json.loads(RESEARCH_V13_PATH.read_text(encoding="utf-8"))
    if research.get("artifact_hash") != compute_artifact_hash(research):
        raise ValueError(f"artifact_hash mismatch in {RESEARCH_V13_PATH}")

    player_art = json.loads(PLAYER_ARTIFACT_PATH.read_text(encoding="utf-8"))
    if player_art.get("artifact_hash") != compute_artifact_hash(player_art):
        raise ValueError(f"artifact_hash mismatch in {PLAYER_ARTIFACT_PATH}")

    minutes_model = MinutesModel.from_dict(player_art["minutes_model"])
    prior_365_dict = dict(player_art["box_prior"]["365"])
    fringe_rates = [float(x) for x in prior_365_dict["fringe_rates"]]

    box_games = load_box_games(BOX_PATH)
    train_box_games = [g for g in box_games if g.date < VAL_START]
    prior_c10 = fit_box_prior(
        train_box_games,
        1095.0,
        minutes_model,
        fringe_rates,
        400.0,
        "2017-10-01",
        VAL_START,
    )
    prior_90 = fit_box_prior(
        train_box_games,
        90.0,
        minutes_model,
        fringe_rates,
        250.0,
        "2017-10-01",
        VAL_START,
    )

    engine_payload: dict[str, Any] = {
        "schema_version": "1",
        "sport": "nba",
        "market_type": "moneyline",
        "model_version": "nba-ml-v13-engine",
        "status": "frozen_research_engine",
        "training": dict(research["training"]),
        "elo_settings": dict(research["elo_settings"]),
        "player_settings": dict(research["player_settings"]),
        "minutes_model": dict(player_art["minutes_model"]),
        "box_prior": {
            "365": prior_365_dict,
            "c10": prior_c10.to_dict(),
            "90": prior_90.to_dict(),
        },
        "features": list(research["features"]),
        "parameters": dict(research["parameters"]),
    }
    engine_hash = _write_hash_verified(ENGINE_OUT_PATH, engine_payload)

    prod_payload: dict[str, Any] = {
        "schema_version": "1",
        "sport": "nba",
        "market_type": "moneyline",
        "model_version": "nba-ml-v13",
        "status": "production_operator_override",
        "engine": "model_prediction.models.nba_ml_v13",
        "method": str(research["method"]),
        "training": dict(research["training"]),
        "elo_settings": dict(research["elo_settings"]),
        "player_settings": dict(research["player_settings"]),
        "features": list(research["features"]),
        "parameters": dict(research["parameters"]),
        "evaluation_summary": dict(research["evaluation_summary"]),
        "unconditional_pm_summary": dict(research["unconditional_pm_summary"]),
        "underlying_model": {"moneyline": "nba-ml-v13-engine"},
        "underlying_artifact_hash": {"moneyline": engine_hash},
        "operator_override": {
            "basis": "operator_override",
            "decided_on": "2026-12-12",
            "evidence": (
                "Pure-basketball 6-feature L2 logistic (C=0.02, zero market inputs): "
                "Val n=762 WC 67.06% Brier 0.2159; Holdout26 Boxed n=391 WC 78.26% Brier 0.1665; "
                "Full S27 n=356 WC 66.01% Brier 0.2088; Unconditional 295/295 PM +17.33U (+5.87% net ROI) "
                "vs nba-elo-trend-lr-v5 -43.78U (-14.84% ROI)."
            ),
            "note": (
                "Explicit operator directive 2026-12-12: promotes nba-ml-v13 as NBA moneyline champion "
                "(demoting nba-elo-trend-lr-v5 to rollback) and switches NBA ML paper auto-buy cohort."
            ),
        },
        "serving": (
            "NBA moneyline champion by operator override 2026-12-12 (promotion_basis operator_override, "
            "evidence historical_only); served by cli/forecast.py -> models/nba_ml_v13.py. "
            "Derived from config/models/research/nba-ml-v13.json."
        ),
    }
    prod_hash = _write_hash_verified(PRODUCTION_OUT_PATH, prod_payload)
    return engine_hash, prod_hash


if __name__ == "__main__":
    eh, ph = export_artifacts()
    print(f"Exported {ENGINE_OUT_PATH} (hash={eh})")
    print(f"Exported {PRODUCTION_OUT_PATH} (hash={ph})")
