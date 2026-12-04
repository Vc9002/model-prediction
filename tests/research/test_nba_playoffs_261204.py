"""Pure functions of the NBA postseason and availability study (scripts/nba_research/playoffs_261204)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from model_prediction.models.nba_player_v10 import PlayerV10Coefficients, predict

REPO = Path(__file__).resolve().parents[2]


def _load():
    path = REPO / "scripts/nba_research/playoffs_261204/po_core.py"
    spec = importlib.util.spec_from_file_location("nba_po_core_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


core = _load()


def test_reader_discards_rows_past_the_cutoff(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps({"date": d}) + chr(10) for d in ("2026-06-13", "2026-07-01")))
    assert core.read_jsonl(path, lambda r: r["date"] < core.CUTOFF) == [{"date": "2026-06-13"}]


def test_line_probability_is_half_at_pick_em_and_wider_is_less_sure():
    assert core.line_probability(np.array([0.0]))[0] == pytest.approx(0.5)
    narrow = core.line_probability(np.array([6.0]))[0]
    wide = core.line_probability(np.array([6.0]), 1.1)[0]
    assert 0.5 < wide < narrow


def test_fit_slope_recovers_a_bolder_truth():
    rng = np.random.default_rng(7)
    p = rng.uniform(0.2, 0.8, 40_000)
    truth = core.apply_slope(p, 1.4)
    y = (rng.uniform(size=p.size) < truth).astype(float)
    assert core.fit_slope(p, y) == pytest.approx(1.4, abs=0.06)


def test_width_ratio_uses_only_earlier_seasons():
    residual = np.array([10.0, -10.0, 12.0, -12.0, 10.0, -10.0, 90.0, -90.0])
    season = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    post = np.array([False, False, True, True, False, False, True, True])
    assert core.width_ratio(residual, season, post, 2) == pytest.approx(1.2)


def test_paired_difference_sign_and_supported_rule():
    y = np.array([1.0, 1.0, 0.0, 0.0] * 30)
    dates = [f"d{i // 4}" for i in range(y.size)]
    good, flat = np.where(y == 1, 0.8, 0.2), np.full(y.size, 0.5)
    result = core.paired(good, flat, y, dates, alphas=(0.05,), draws=200)
    assert result["brier"]["delta"] < 0 and result["brier"]["ci95.00"][1] < 0
    worse = core.paired(flat, good, y, dates, draws=200)
    assert core.supported(result, [result], "ci95.00")
    assert not core.supported(result, [worse], "ci95.00")


def test_injury_index_not_submitted_and_unchanged_reports():
    def row(observed, status, player="A B"):
        return {
            "game_date": "2026-03-01",
            "observed_at_utc": observed,
            "team": "Home",
            "team_tricode": "HOM",
            "away_tricode": "AWY",
            "home_tricode": "HOM",
            "player_name": player,
            "status": status,
        }

    entries = core.injury_index([row("t1", "NOT YET SUBMITTED"), row("t2", "Out"), row("t3", "Out")])
    assert entries[0]["teams"]["Home"] == [["t1", None], ["t2", [["A B", "Out"]]]]
    assert [r[0] for r in entries[0]["reports"]] == ["t1", "t2", "t3"]


def test_playoff_flag_moves_the_player_model_total_only():
    """What a season-type fix of the forward logger would change in a postseason record."""
    artifact = json.loads((REPO / "config/models/research/nba-player-v10.json").read_text(encoding="utf-8"))
    side = {"reason": None, "S_home": 1.0, "S_away": -1.0, "U_home": 0.5, "U_away": 0.5}
    row = {
        "playoff": False,
        "home_b2b": False,
        "away_b2b": False,
        "home_3in4": False,
        "away_3in4": False,
        "poss_hat": 99.0,
        "eff_base": 113.0,
        "total_const": 0.0,
        "variants": {"avail": side, "exavail": side},
    }
    shift = {}
    for variant in ("avail", "exavail"):
        coefficients = PlayerV10Coefficients.from_dict(artifact["coefficients"][variant])
        regular = predict(row, coefficients)
        playoff = predict({**row, "playoff": True}, coefficients)
        assert playoff[0] == regular[0]
        shift[variant] = playoff[1] - regular[1]
        assert shift[variant] == pytest.approx(coefficients.total[-1])
    assert shift["avail"] - shift["exavail"] == pytest.approx(-0.655, abs=0.001)
