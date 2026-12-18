"""Tests for the NCAAB total bias-correction challenger (addendum-4): artifact pin and arithmetic, PnL rule
arithmetic, the per-window one-read guard and the W3 gate. Synthetic except the committed artifacts/pin."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
CH = REPO / "scripts" / "ncaab_research" / "challenger_261127"
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
    REPO / "scripts" / "ncaab_research" / "forward_261127",
    CH,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_spec = importlib.util.spec_from_file_location("ncaab_challenger_261127", CH / "challenger.py")
ch = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ch
_spec.loader.exec_module(ch)


def test_artifacts_hash_and_spec():
    import lab_common as lc

    for path in (ch.ART_TOTAL, ch.ART_SPREAD):
        art = json.loads(path.read_text(encoding="utf-8"))
        body = {k: v for k, v in art.items() if k != "artifact_sha256"}
        assert lc.canonical_sha256(body) == art["artifact_sha256"]
        assert art["not_served"] is True
    tot = json.loads(ch.ART_TOTAL.read_text(encoding="utf-8"))
    assert tot["id"] == "total-v6-bc-candidate" and tot["k0_shift_points"] == pytest.approx(-1.7865, abs=1e-3)


def test_addendum4_pin_and_relations():
    import lab_common as lc

    add = json.loads(ch.ADD4_PATH.read_text(encoding="utf-8"))
    assert lc.canonical_sha256(add) == ch.ADD4_STAMP.read_text(encoding="utf-8").split()[0]
    assert add["relation"]["addendum_3"].startswith("17b97780")
    for art in ("total-v6-bc-candidate", "spread-v7-bc-exploratory"):
        assert ch.fw.sha_file(REPO / add["artifacts"][art]["path"]) == add["artifacts"][art]["file_sha256"]


def test_shift_only_correction_is_constant():
    art = {"groups": [], "k0_shift_points": -1.79, "market": "total"}
    assert list(ch.correction(art, pd.DataFrame({"a": [1, 2]}), {})) == [-1.79, -1.79]


def test_pnl_rules_control_and_band():
    d = pd.DataFrame(
        {
            "selection": ["over", "under", "over"],
            "ask": [0.50, 0.50, 0.50],
            "edge": [0.06, 0.0, 0.2],
            "line_home": [140.5, 140.5, 140.5],
            "mu": [146.0, 140.5, 140.5],
            "scale": [17.0, 17.0, 17.0],
            "game_day": ["2026-11-20", "2026-11-21", "2026-11-22"],
        }
    )
    art = {"groups": [], "k0_shift_points": -1.79, "market": "total"}
    act = np.array([150.0, 130.0, 141.0])
    out = ch.pnl_rules(d, "total", art, {}, act)
    assert out["served_as_served"]["bets"] == 3
    assert out["served_edge_5_12"]["bets"] == 1  # only the 6% edge key
    # control: served p(over) at mu 146 vs 140.5 is about 63% > 51.75c all-in; the other two are 50%
    assert out["control_served_prob_rule"]["bets"] == 1
    # shift -1.79 makes the 140.5 under key about 54%: the S0 rule adds it
    assert out["S0_shift_rule"]["bets"] == 2
    assert out["S0_shift_rule"]["units_net"] == pytest.approx(2 * (1 / 0.5175 - 1))


def test_one_read_per_window(tmp_path):
    log = tmp_path / "rl.jsonl"
    ch.append_read_line("s", "W1", log)
    ch.append_read_line("s", "W2", log)  # a different window is allowed once
    with pytest.raises(SystemExit) as ei:
        ch.append_read_line("s", "W1", log)
    assert ei.value.code == 2
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2


def test_w3_gate():
    assert not ch.w3_allowed(date(2026, 12, 1), 900)
    assert not ch.w3_allowed(date(2026, 12, 25), 650)
    assert ch.w3_allowed(date(2026, 12, 20), 700)


@pytest.mark.needs_data("data/research/ncaab_market/forward_261127/challenger_key_features.parquet")
def test_w2_needs_opt_in_and_w3_refused():
    with pytest.raises(SystemExit) as ei:
        ch.main(["read", "--window", "W2"])
    assert ei.value.code == 2
    with pytest.raises(SystemExit) as ei:
        ch.main(["read", "--window", "W3"])
    assert ei.value.code == 2
