"""NCAAF line-plus-correction research (quick-261127-inv-ncaaf-line-correction): pins, control invariant,
feature arithmetic, the 2026 opt-in guard and the one-read guard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research" / "inv_linecorr_261127"))

import linecorr as lc


@pytest.mark.needs_data("data/research/ncaaf_inv_linecorr_261127/f2026_frame.parquet")
def test_discovery_and_addendum_pins_verify():
    ok, _ = lc._sha_ok(lc.RULE_DISC, lc.RULE_DISC_SHA)
    assert ok
    ok2, sha = lc.verify_pin()
    assert ok2
    rule = json.loads(lc.RULE_ADD.read_text(encoding="utf-8"))
    assert rule["extends"]["discovery_rule_sha256"] == lc._sha_ok(lc.RULE_DISC, lc.RULE_DISC_SHA)[1]
    assert rule["family"]["K"] == len(lc.FAMILY_2026) == 6
    assert len(sha) == 64


def test_control_with_zero_correction_is_fifty_percent_at_the_line():
    for line in (-14.5, -7.0, -3.0, 2.5, 10.0):
        p = lc.side_probs("margin", np.array([line]), np.array([16.0]), np.array([line]), 0.9)
        assert abs(float(p[0]) - 0.5) < 1e-3
    # totals: v7's discretised normal is truncated at 0 points, so the same builder sits within 0.2 points of 50%
    for line in (44.5, 51.0, 60.5):
        p = lc.side_probs("total", np.array([line]), np.array([16.0]), np.array([line]), 0.85)
        assert abs(float(p[0]) - 0.5) < 2e-3
    # a positive correction moves P(home cover) above 50%
    assert float(lc.side_probs("margin", np.array([5.0]), np.array([16.0]), np.array([3.5]), None)[0]) > 0.5


def _feats(**kw):
    n = 3
    base = dict(  # noqa: C408 - mirrors feature_table's keyword signature
        L=np.array([3.5, -7.0, 10.0]),
        Lt=np.array([50.5, 60.0, 44.0]),
        mu=np.array([5.5, -6.0, 9.0]),
        tot=np.array([52.0, 58.0, 47.0]),
        v7adj=np.zeros(n),
        pace_ppd=np.array([55.0, 61.0, 40.0]),
        g=np.array([0.0, 4.0, 9.0]),
        week=np.array([1, 7, 12]),
        post=np.array([False, False, False]),
        fcs=np.zeros(n),
        neutral=np.zeros(n),
        conf=np.ones(n),
        rest_h=np.array([np.nan, 7.0, 14.0]),
        rest_a=np.array([np.nan, 5.0, 30.0]),
    )
    base.update(kw)
    return lc.feature_table(**base)


def test_feature_arithmetic():
    f = _feats()
    assert np.allclose(f["d"], [2.0, 1.0, -1.0])
    assert np.allclose(f["d_w0_4"], [2.0, 0, 0]) and np.allclose(f["d_w10p"], [0, 0, -1.0])
    assert np.allclose(f["dt"], [1.5, -2.0, 3.0])
    assert f["early"].tolist() == [1.0, 0.0, 0.0]
    assert f["rest_a"][2] == lc.REST_CAP and f["bye_h"].tolist() == [0.0, 0.0, 1.0]
    assert f["short_a"].tolist() == [0.0, 1.0, 0.0]


def test_zero_shrink_spec_is_the_line():
    f = _feats()
    s = lc.Spec("S_ENS", "margin", "close", "ens", (), 0.0, w=[1.0, 1.0, 1.0, 1.0])
    assert np.allclose(s.predict(f), f["L"])
    s1 = lc.Spec("S_ENS", "margin", "close", "ens", (), 1.0, w=[1.0, 0.5, 0.25, 0.0])  # g = 0, 4, 9
    assert np.allclose(s1.predict(f), f["L"] + np.array([2.0, 0.25, 0.0]))


def test_run_refuses_without_opt_in(monkeypatch, tmp_path):
    """Fails if the opt-in check is removed from cmd_run: the run would then reach the ledger / outcome load."""
    monkeypatch.setattr(lc, "READ_LOG", tmp_path / "read_log.jsonl")

    def reached(*_a, **_k):
        raise RuntimeError("reached past the opt-in guard")

    monkeypatch.setattr(lc.fw, "Prep", reached)
    monkeypatch.setattr(lc, "claim", reached)
    with pytest.raises(lc.fc.ForwardOptInError):
        lc.cmd_run(argparse.Namespace(opt_in=None))
    with pytest.raises(lc.fc.ForwardOptInError):
        lc.cmd_run(argparse.Namespace(opt_in="wrong-token"))
    assert not (tmp_path / "read_log.jsonl").exists()


def test_second_read_is_refused(tmp_path):
    log = tmp_path / "read_log.jsonl"
    lc.claim(log, "a" * 64, "test read")
    with pytest.raises(SystemExit):
        lc.claim(log, "a" * 64, "test read")
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1


@pytest.mark.needs_data("data/research/ncaaf_inv_linecorr_261127/f2026_frame.parquet")
def test_forward_join_works_with_opt_in():
    import pandas as pd

    ids = pd.read_parquet(lc.F26_PARQUET)["event_id"].tolist()[:3]
    out, audit = lc.fc.forward_outcomes(ids, opt_in=lc.fc.OPT_IN_TOKEN)
    assert set(out) == set(ids) and audit["n_joined"] == 3
    with pytest.raises(lc.fc.ForwardOptInError):
        lc.fc.forward_outcomes(ids, opt_in=None)
