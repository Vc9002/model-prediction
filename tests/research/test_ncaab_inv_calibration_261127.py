"""Tests for the NCAAB calibration / selection investigation (quick 261127-inv-ncaab-calibration-selection): addendum
pin, the 2026-27 opt-in and one-read guards, the outcome join, and calibrator / staking arithmetic. Synthetic except
the committed pin and frozen artifacts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
INV = REPO / "scripts" / "ncaab_research" / "inv_calibration_261127"
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
    REPO / "scripts" / "ncaab_research" / "forward_261127",
    INV,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_spec = importlib.util.spec_from_file_location("ncaab_inv_calibration_261127", INV / "calib.py")
cb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cb
_spec.loader.exec_module(cb)


def test_addendum_pin_matches_stamp_and_cites_parents():
    assert cb.cmd_verify_pin(None) == 0
    add = json.loads(cb.ADD_PATH.read_text(encoding="utf-8"))
    assert add["family"]["K"] == cb.K_FAMILY == 3
    assert add["relation"]["phase1_rule"] == cb.fw.PHASE1_RULE_SHA
    assert add["relation"]["addendum_4_challenger"] == cb.CHALLENGER_ADD4_SHA
    assert add["frozen_fits"]["file_sha256"] == cb.fw.sha_file(cb.ARTIFACTS)
    assert add["cohort"]["sha256"] == cb.fw.sha_file(cb.COHORT)


def test_read_refuses_without_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr(cb, "guard", lambda: "sha")
    monkeypatch.setattr(cb, "READ_LOG", tmp_path / "rl.jsonl")

    def outcomes_reached(*_a, **_k):
        raise RuntimeError("2026-27 outcomes reached without the opt-in")

    monkeypatch.setattr(cb, "append_read_line", outcomes_reached)
    monkeypatch.setattr(cb.fw, "index_final_scores", outcomes_reached)
    with pytest.raises(SystemExit) as ei:
        cb.main(["read"])
    assert ei.value.code == 2
    assert not (tmp_path / "rl.jsonl").exists()


def test_one_read_only(tmp_path):
    log = tmp_path / "rl.jsonl"
    cb.append_read_line("s", log)
    with pytest.raises(SystemExit) as ei:
        cb.append_read_line("s", log)
    assert ei.value.code == 2
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1
    cb.append_read_line("other-sha", log)  # a new addendum sha is a new read
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2


def test_join_works_with_opt_in():
    df = pd.DataFrame(
        {"espn_event_id": ["1", "2"], "home_team": ["A Aces", "C Cats"], "away_team": ["B Bees", "D Dogs"],
         "L": [-3.5, 140.5]}
    )  # fmt: skip
    finals = {"1": {"box": {cb.fw.norm_name("A Aces"): 70.0, cb.fw.norm_name("B Bees"): 60.0}}}
    j = cb.join(df, finals, "spread")
    assert j.loc[0, "actual"] == 10.0 and j.loc[0, "o"] == 1.0
    assert np.isnan(j.loc[1, "actual"]) and np.isnan(j.loc[1, "o"])
    with pytest.raises(SystemExit):
        cb.fw.join_outcomes(df, finals, False)


def _rows(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    L = rng.normal(5, 8, n).round() + 0.5
    mu = L + rng.normal(0, 2.5, n)
    actual = L + 0.1 * (mu - L) + rng.normal(0, 11, n)
    d = pd.DataFrame({"mu": mu, "L": L, "actual": actual, "early": 0.0, "neutral": 0.0, "dso": 60.0,
                      "tier_pair": "LL"})  # fmt: skip
    d["p_served"] = cb.ev.p_above_line(d["mu"], np.full(n, 10.0), d["L"], np.full(n, "t8"))
    d["o"] = cb.outcome(d, "spread")
    return d


def test_line_anchored_fit_recovers_small_weight_and_shrinks():
    d = _rows(4000)
    spec = {s.sid: s for s in cb.spec_list("spread")}["C5b_line"]
    fit = cb.fit_spec(spec, d)
    c, w, logs = fit["theta"]
    assert abs(w - 0.1) < 0.15 and abs(np.exp(logs) - 11) < 0.6
    p, point = cb.predict_spec(spec, fit, d)
    assert np.all((p > 0.4) & (p < 0.6))  # a near-zero weight keeps the cover probability near 50%
    assert np.allclose(point, d["L"] + c + w * (d["mu"] - d["L"]))
    sh = cb.fit_spec({s.sid: s for s in cb.spec_list("spread")}["C4_shrink"], d)
    ps, _ = cb.predict_spec({s.sid: s for s in cb.spec_list("spread")}["C4_shrink"], sh, d)
    assert np.allclose(ps - 0.5, sh["lam"] * (d["p_served"] - 0.5))


def test_stakes_formulas():
    st = cb.stakes(np.array([0.60, 0.505, 0.70]), np.array([0.50, 0.50, 0.50]))
    assert st["flat"].tolist() == [1.0, 1.0, 1.0]
    assert st["edge_scaled"][0] == pytest.approx(1 + 0.10 / 0.08 if 0.10 / 0.08 < 1 else 2.0)
    assert st["edge_scaled"][1] == 1.0  # edge <= 1%: base unit
    price = 0.5 + 0.07 * 0.25
    assert st["quarter_kelly"][0] == pytest.approx(min(2.0, 0.25 * (0.60 - price) / (1 - price) * 100))
    assert st["quarter_kelly"][1] == 0.0  # Kelly fraction <= 0 after the fee: no stake


def test_within_date_cov_removes_date_base_rate():
    dates = np.array(["a"] * 4 + ["b"] * 4)
    u = np.array([0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1])
    v = np.array([1, 1, 1, 1, 0, 0, 0, 0], float)
    assert np.allclose(cb.within_date_cov(dates, u, v), 0.0)
