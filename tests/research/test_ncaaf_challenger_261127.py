"""NCAAF research challenger (addendum-4) tests: pins, candidate arithmetic, PnL rule, one-read-per-window guard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research" / "challenger_261127"))

import challenger as ch


def test_addendum4_pin_and_research_only_name():
    ok, _ = ch.rule_sha()
    assert ok
    spec = json.loads(ch.SPEC.read_text(encoding="utf-8"))
    assert spec["id"] == ch.CANDIDATE_ID and "cfb-structural-v7.2" not in spec["id"]
    rule = json.loads(ch.RULE_PATH.read_text(encoding="utf-8"))
    assert rule["candidate"]["sha256"] == ch.nc.file_sha256(ch.SPEC)
    assert rule["w3_rows"]["sha256"] == ch.nc.file_sha256(ch.W3_ROWS)


def _row(strength: float) -> dict:
    base = {"exp": 0.08, "plays": 70.0, "ppd": 2.2, "pts": 28.0, "sr": 0.42, "to": 0.015, "ypp": 6.0}
    return {
        "event_id": "x",
        "home_e": {k: v * (1 + strength) for k, v in base.items()},
        "away_e": base,
        "home_games": 8,
        "away_games": 8,
        "is_fcs": False,
        "neutral": False,
        "week": 0,
    }


def test_candidate_contract_probabilities_are_complementary():
    spec = ch.candidate_spec()
    c = ch.candidate_preds([_row(0.1)], spec)
    for mt, a, b, line in (
        ("spread", "home", "away", -3.5),
        ("total", "over", "under", 55.5),
        ("moneyline", "home", "away", None),
    ):
        la = line
        lb = -line if mt == "spread" else line
        assert ch.cand_contract_prob(c, 0, mt, a, la) + ch.cand_contract_prob(
            c, 0, mt, b, lb
        ) == pytest.approx(1.0)
    raw = ch.fc.cover_prob(c["pr"]["pmf"][0], 3.5)
    cal = ch.cand_cover(c, 0, 3.5)
    assert abs(cal - 0.5) < abs(raw - 0.5)  # V6 pulls the cover probability toward 50%
    assert c["tot"][0] != c["pr"]["tot"][0]  # V7 moves the total


def test_one_read_per_window(tmp_path, monkeypatch):
    log = tmp_path / "read_log.jsonl"
    monkeypatch.setattr(ch.fw, "_git", lambda *a: "deadbeef")
    ch.claim("sha", "W3", log)
    with pytest.raises(SystemExit):
        ch.claim("sha", "W3", log)
    ch.claim("sha", "W1", log)  # another window keeps its own single read


def test_fresh_window_needs_opt_in():
    with pytest.raises(ch.fc.ForwardOptInError):
        ch.cmd_run(type("A", (), {"window": "W3", "opt_in": None})())


def test_mde_scales_with_n():
    p = {"sd": 5.0, "deff_week": 1.0}
    assert ch.mde(400, p, 3) == pytest.approx(ch.mde(100, p, 3) / 2)
    assert ch.mde(0, p, 3) == np.inf
