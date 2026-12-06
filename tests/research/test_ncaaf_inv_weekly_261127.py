"""NCAAF investigation (A) weekly-gap tests: addendum pin, expected-gap arithmetic, PI verdicts, w*, opt-in and the
one-read guard."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research" / "inv_weekly_261127"))

import read as rd
import weekly as wk


def test_addendum_pin_verifies_and_cites_discovery():
    ok, _ = rd.rule_sha()
    assert ok
    rule = json.loads(wk.RULE_PATH.read_text(encoding="utf-8"))
    assert rule["discovery"]["sha256"] == wk.nc.file_sha256(wk.DISCOVERY)
    assert rd.cmd_verify_pin(argparse.Namespace()) == 0
    disc = json.loads(wk.DISCOVERY.read_text(encoding="utf-8"))
    assert rule["pinned_from_prior_seasons"]["N_games_of_history"] == disc["n_history"]["N"]
    assert rule["pinned_from_prior_seasons"]["beta_v71"] == disc["chosen_beta_ref_2017_2025"]
    # the discovery block never holds a current-season game
    assert disc["prior_season_audit"]["outcome_join"]["n_current_season"] == 0
    assert disc["prior_season_audit"]["outcome_join"]["max_season"] <= 2025


def test_design_e5_and_predict():
    f = {
        "week": np.array([1, 8]),
        "post": np.array([False, False]),
        "gp": np.array([0.0, 6.0]),
        "fcs": np.array([True, False]),
        "conf": np.array([False, True]),
    }
    beta = [0.3, 0.1, 0.05, 0.25]
    got = wk.predict("E5", beta, f)
    assert got == pytest.approx([0.3 + 0.4 + 0.05 + 0.25, 0.3])


def test_ols_empty_dummy_gets_pooled_mean():
    x = np.column_stack([np.ones(4), np.zeros(4)])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    beta = wk.ols(x, y)
    assert beta[1] == pytest.approx(2.5)


def test_choose_n_rule():
    gp = np.array([0, 1, 2, 3, 8, 9, 10, 11], dtype=float)
    gap = np.array([3.0, 2.0, 1.0, 0.2, 0.1, 0.1, 0.1, 0.1])
    out = wk.choose_n(gap, gp, np.ones(8, bool))
    # tail mean at g = 3 is 0.12, within 0.10 of the 0.10 plateau; g = 2 is 0.28
    assert out["N"] == 3


def test_pi_check_verdicts():
    entry = {"n_seasons": 9, "sd_residual": 0.1, "mean_residual": 0.0}
    inside = rd.pi_check(0.05, entry, 0.95)
    assert inside["verdict"] == "WITHIN-PRIOR"
    hw = wk.t_quantile(0.975, 8) * 0.1 * math.sqrt(1 + 1 / 9)
    assert inside["half_width"] == pytest.approx(hw)
    assert rd.pi_check(hw + 1e-6, entry, 0.95)["verdict"] == "ABOVE-PRIOR"
    assert rd.pi_check(-hw - 1e-6, entry, 0.95)["verdict"] == "BELOW-PRIOR"
    assert (
        rd.pi_check(0.0, {"n_seasons": 2, "sd_residual": 0.1, "mean_residual": 0.0}, 0.95)["verdict"] == "n/a"
    )


def test_first_indistinguishable_week():
    assert rd.first_indistinguishable_week({1: False, 2: False, 3: True, 4: True}) == 3
    assert rd.first_indistinguishable_week({1: True, 2: False, 3: True}) == 3
    assert rd.first_indistinguishable_week({1: False, 2: False}) is None


def test_served_prob_opposite_contract():
    sp = {("spread", "away", -7.5): 0.4}
    assert rd.served_prob(sp, "spread", "home", 7.5) == pytest.approx(0.6)
    assert rd.served_prob({}, "spread", "home", 7.5) is None


def test_conf_components():
    rows = [
        {"event_id": "a", "home_id": "1", "away_id": "2"},
        {"event_id": "b", "home_id": "2", "away_id": "3"},
        {"event_id": "c", "home_id": "4", "away_id": "5"},
    ]
    meta = {"a": {"is_conf": True}, "b": {"is_conf": True}, "c": {"is_conf": False}}
    uf = rd.conf_components(rows, meta)
    assert uf.find("1") == uf.find("3")
    assert uf.find("4") != uf.find("5")


def test_run_refuses_without_opt_in():
    with pytest.raises(rd.fc.ForwardOptInError):
        rd.cmd_run(argparse.Namespace(opt_in=None))
    with pytest.raises(rd.fc.ForwardOptInError):
        rd.cmd_run(argparse.Namespace(opt_in="wrong"))


def test_claim_read_refuses_second(tmp_path):
    log = tmp_path / "read_log.jsonl"
    rd.claim_read("abc", log)
    with pytest.raises(SystemExit):
        rd.claim_read("abc", log)
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1


def test_dryrun_refuses_outputs_dir():
    assert rd.cmd_dryrun(argparse.Namespace(out=str(REPO / "outputs" / "x"), seed=7)) == 2
