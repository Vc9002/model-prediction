"""Tests for the NCAAB line-anchored ensemble investigation (quick 261127-inv-ncaab-line-ensemble): addendum pin,
the opt-in and one-read guards, the outcome join with the opt-in, the pmf / centre arithmetic, ledger-orientation
of the ESPN close and the date-preserving shuffle. Synthetic except the committed pin and frozen fits."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
EN = REPO / "scripts" / "ncaab_research" / "inv_ensemble_261127"
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
    REPO / "scripts" / "ncaab_research" / "forward_261127",
    REPO / "scripts" / "ncaab_research" / "challenger_261127",
    EN,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_spec = importlib.util.spec_from_file_location("ncaab_inv_ensemble_261127", EN / "ensemble.py")
en = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = en
_spec.loader.exec_module(en)


def test_addendum_pin_verifies_and_names_the_family():
    assert en.add_sha() == en.ADD_STAMP.read_text(encoding="utf-8").split()[0]
    add = json.loads(en.ADD_PATH.read_text(encoding="utf-8"))
    assert add["family"]["K"] == en.K == len(en.FAMILY)
    assert sorted(add["family"]["members"]) == sorted(en.FAMILY)
    assert add["frozen"]["no_refit_on_2026_27"] is True
    assert en.fw.sha_file(en.FITS_PATH) == add["frozen"]["frozen_fits_sha256"]


def test_frozen_fits_roundtrip_from_json():
    fits, objs = en.load_frozen()
    for market in en.MARKETS:
        for fam in ("L", "S"):
            assert fits["markets"][market][fam]["spec_id"] in objs[market]
        assert objs[market]["L0"].const == pytest.approx(fits["markets"][market]["L0_const"])


def test_read_refuses_without_opt_in(monkeypatch, capsys):
    # guard / read-log are replaced so that, if the opt-in check were removed, the test fails without a read
    monkeypatch.setattr(en, "guard", lambda *a, **k: pytest.fail("reached guard without the opt-in"))
    monkeypatch.setattr(en, "append_read_line", lambda *a, **k: pytest.fail("reached the read log"))
    with pytest.raises(SystemExit) as e:
        en.main(["read"])
    assert e.value.code == 2
    assert "opt-in" in capsys.readouterr().err


def test_one_read_guard(tmp_path):
    log = tmp_path / "read_log.jsonl"
    en.append_read_line("abc", log)
    assert en.read_logged("abc", log)
    with pytest.raises(SystemExit):
        en.append_read_line("abc", log)
    en.append_read_line("other", log)  # a different addendum sha is a different read


def test_outcome_join_needs_opt_in_and_works_with_it():
    df = pd.DataFrame({"espn_event_id": ["1"], "home_team": ["A Hawks"], "away_team": ["B Owls"]})
    finals = {"1": {"box": {"a hawks": 70.0, "b owls": 64.0}}}
    with pytest.raises(SystemExit):
        en.fw.join_outcomes(df, finals, False)
    d, st = en.fw.join_outcomes(df, finals, True)
    assert d["actual_margin"].iloc[0] == 6.0 and d["actual_total"].iloc[0] == 134.0
    assert st["joined"] == 1


def test_pmf_and_centre_arithmetic():
    n = en.Dist("normal", 11.0)
    mu = np.array([3.0, -2.5])
    assert n.p_above(mu, mu, mu, np.zeros(2)) == pytest.approx([0.5, 0.5])
    # integer line: pushes removed symmetrically around the mean
    assert n.p_above(np.array([4.0]), np.array([4.0]), np.zeros(1), np.zeros(1))[0] == pytest.approx(0.5)
    p = n.p_above(np.array([2.0]), np.array([-3.5]), np.zeros(1), np.zeros(1))
    c = en.implied_centre(p, np.array([-3.5]), n, np.zeros(1))
    assert c[0] == pytest.approx(2.0, abs=1e-6)
    r = np.random.default_rng(0).normal(0, 11.0, 200_000)
    emp = en.fit_dists(r, np.zeros(len(r)), np.zeros(len(r)), "spread")["empirical"]
    assert emp.p_above(np.array([0.0]), np.array([5.5]), np.zeros(1), np.zeros(1))[0] == pytest.approx(
        n.p_above(np.array([0.0]), np.array([5.5]), np.zeros(1), np.zeros(1))[0], abs=0.01
    )
    assert en.market_fair_home(np.array([0.52]), np.array([0.50]))[0] == pytest.approx(0.51)


def test_close_is_put_in_ledger_orientation():
    closes = {"9": {"close_margin": 6.5, "close_total": 141.5, "ml_close_fair_home": 0.7}}
    d = pd.DataFrame(
        {"espn_event_id": ["9", "9"], "espn_reversed": [False, True], "espn_neutral": [True, True]}
    )
    out = en.orient_close(d, closes)
    assert out["close_margin"].tolist() == [6.5, -6.5]
    assert out["close_total"].tolist() == [141.5, 141.5]
    assert out["ml_close_fair_home"].tolist() == pytest.approx([0.7, 0.3])


def test_shuffle_keeps_each_date_multiset():
    act = np.array([1.0, 2.0, 3.0, 10.0, 20.0, np.nan])
    dates = np.array(["a", "a", "a", "b", "b", "b"])
    s = en.shuffled(act, dates, 3)
    assert sorted(s[:3]) == [1.0, 2.0, 3.0]
    assert sorted(s[3:5]) == [10.0, 20.0] and np.isnan(s[5])
