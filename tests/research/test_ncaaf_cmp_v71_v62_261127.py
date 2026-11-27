"""NCAAF v7.1 vs v6.2 descriptive comparison: pin, v6.2 rebuild, timing rules, one-read guard and opt-in."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research" / "cmp_v71_v62_261127"))

import cmp as cv


def test_addendum_pin_verifies():
    ok, _ = cv.verify_pin()
    assert ok


def test_parse_params_reads_the_rationale_and_refuses_model_only_rows():
    r = "CFB v6.2 challenger (anchor-blended): fair margin -5.50, total 46.50, SD 15.66/15.54. Max-edge side away"
    assert cv.parse_params(r) == {"mu": -5.5, "tot": 46.5, "sdm": 15.66, "sdt": 15.54}
    with pytest.raises(ValueError):
        cv.parse_params(r.replace("anchor-blended", "model-only (no timestamped anchor)"))


def test_v62_rebuild_is_balanced_at_its_anchor_and_complementary():
    pr = cv.V62Pricer()
    prm = {"mu": -5.5, "tot": 46.5, "sdm": 15.66, "sdt": 15.54}
    # v6.2's mean is the line: the home side at the anchor line covers 50% (balanced pmf)
    assert pr.p_home_cover(prm, 5.5) == pytest.approx(0.5, abs=1e-6)
    for mt, a, b, la, lb in (("spread", "home", "away", 3.5, -3.5), ("total", "over", "under", 44.5, 44.5)):
        assert pr.contract(prm, mt, a, la) + pr.contract(prm, mt, b, lb) == pytest.approx(1.0)
    assert pr.contract(prm, "moneyline", "home", None) < 0.5


def test_v62_at_takes_the_latest_run_not_after_the_quote():
    rec = {
        "runs": [
            {"created": "2026-11-21T11:21:35Z", "mu": 1.0},
            {"created": "2026-11-21T17:00:00Z", "mu": 2.0},
        ]
    }
    assert cv.v62_at(rec, "2026-11-21T11:00:00Z") is None  # not priced yet -> NO_CALL
    assert cv.v62_at(rec, "2026-11-21T11:21:35Z")["mu"] == 1.0
    assert cv.v62_at(rec, "2026-11-21T16:59:59Z")["mu"] == 1.0
    assert cv.v62_at(rec, "2026-11-22T00:00:00Z")["mu"] == 2.0


def test_v71_known_at_quote_only_when_no_game_is_admitted_in_between():
    k = [cv.t("2026-11-21T01:00:00+00:00")]  # admitted 5 h later, 06:00Z
    assert cv.v71_known_at("2026-11-21T11:00:00Z", "2026-11-21T13:00:00+00:00", k)
    assert not cv.v71_known_at("2026-11-21T05:00:00Z", "2026-11-21T13:00:00+00:00", k)
    assert cv.v71_known_at("2026-11-21T14:00:00Z", "2026-11-21T13:00:00+00:00", k)  # decision before quote


def test_one_read_only(tmp_path, monkeypatch):
    log = tmp_path / "read_log.jsonl"
    monkeypatch.setattr(cv.fw, "_git", lambda *a: "deadbeef")
    cv.claim("sha", log)
    with pytest.raises(SystemExit):
        cv.claim("sha", log)


def test_read_needs_opt_in():
    with pytest.raises(cv.fc.ForwardOptInError):
        cv.cmd_run(type("A", (), {"opt_in": None})())


def test_roi_mde_scales_with_n():
    assert cv.roi_mde([0.5] * 400) == pytest.approx(cv.roi_mde([0.5] * 100) / 2)
    assert cv.roi_mde([0.5]) is None
