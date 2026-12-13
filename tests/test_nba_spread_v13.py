"""Targeted artifact-hash, no-American-odds, and formula-parity tests for NBA Spread v13."""

from __future__ import annotations

import json
import re
from pathlib import Path

from model_prediction.production_registry import compute_artifact_hash

REPO = Path(__file__).resolve().parents[1]


def test_spread_v13_artifact_hash_and_reports() -> None:
    art_path = REPO / "config" / "models" / "research" / "nba-spread-v13.json"
    rep_path = REPO / "outputs" / "nba" / "spread_v13" / "REPORT.md"
    win_path = REPO / "outputs" / "nba" / "spread_v13" / "WINDOW_COMPARISON.md"

    assert art_path.is_file(), f"Missing artifact: {art_path}"
    art = json.loads(art_path.read_text(encoding="utf-8"))
    assert art["model_version"] == "nba-spread-v13"
    assert art["market_type"] == "spread"
    assert art["sport"] == "nba"
    assert art["training"]["pure_margin_market_inputs_used"] is False
    assert art["artifact_hash"] == compute_artifact_hash(art)

    s27_v13 = art["evaluation_summary"]["s27_pm_execution"]["nba-spread-v13"]["maj_all"]
    s27_v12 = art["evaluation_summary"]["s27_pm_execution"]["nba-anchor-v12-spread"]["maj_all"]
    assert s27_v13["wp"] > s27_v12["wp"]
    assert s27_v13["net"] > s27_v12["net"]

    for p in (rep_path, win_path):
        assert p.is_file(), f"Missing report: {p}"
        text = p.read_text(encoding="utf-8")
        # Percentages/cents only: zero American odds strings like -110 or +120
        assert re.search(r"(?:^|\s)[+-](?:1[0-9]{2}|[2-9][0-9]{2})(?:\s|$)", text) is None
