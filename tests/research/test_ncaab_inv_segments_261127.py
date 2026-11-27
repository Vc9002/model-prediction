"""Tests for the NCAAB segment-correction investigation (quick 261127-inv-ncaab-error-segments): segment parity
between prior and 2026-27 frame shapes, fail-closed inputs, ridge shrinkage, the stability rule, the addendum pin and
the one-read guard. Synthetic except the committed artifacts and pin."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
SEG = REPO / "scripts" / "ncaab_research" / "inv_segments_261127"
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
    REPO / "scripts" / "ncaab_research" / "forward_261127",
    REPO / "scripts" / "ncaab_research" / "challenger_261127",
    SEG,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_spec = importlib.util.spec_from_file_location("ncaab_inv_segments_261127", SEG / "segments.py")
sg = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = sg
_spec.loader.exec_module(sg)

CUTS = (130.0, 140.0, 3.0)


def _library_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2025, 2025],
            "game_date": ["2024-11-15", "2025-02-08"],
            "start_utc": ["2024-11-16T00:30Z", "2025-02-08T17:00Z"],
            "neutral": [True, False],
            "n10_conf_game": [0.0, 1.0],
            "tier_pair": ["HL", "HH"],
            "n_min": [3, 20],
            "rest_days_h": [np.nan, 1.0],
            "rest_days_a": [2.0, 4.0],
            "n15_ap_ranked_h": [1.0, 0.0],
            "n15_ap_ranked_a": [0.0, 0.0],
            "n5_tempo_absdiff": [4.0, 1.0],
            "n5_slow_share": [0.4857, 0.4965],
            "served_source": ["x", "x"],
            "home_conf_id": ["8", "2"],
            "served_mu_margin": [-13.0, 2.0],
            "served_scale_margin": [10.0, 10.0],
            "served_dist": ["t8", "t8"],
            "line_spread_home": [-14.5, 1.5],
            "y_a_spread": [3.0, -1.0],
            "served_p_home_ml_export": [0.9, 0.55],
        }
    )


def _ledger_rows() -> pd.DataFrame:
    lib = _library_rows()
    return pd.DataFrame(
        {
            "game_day": lib["game_date"],
            "event_start_utc": ["2024-11-16T00:30:00Z", "2025-02-08T17:00:00Z"],
            "espn_neutral": lib["neutral"],
            "n10_conf_game": lib["n10_conf_game"],
            "tier_pair": lib["tier_pair"],
            "n_min": lib["n_min"],
            "rest_days_h": lib["rest_days_h"],
            "rest_days_a": lib["rest_days_a"],
            "n15_ap_ranked_h": lib["n15_ap_ranked_h"],
            "n15_ap_ranked_a": lib["n15_ap_ranked_a"],
            "n5_tempo_absdiff": lib["n5_tempo_absdiff"],
            "n5_slow_share": lib["n5_slow_share"],
            "rated": [True, True],
            "mu": lib["served_mu_margin"],
            "scale": lib["served_scale_margin"],
            "dist": ["t8", "t8"],
            "line_home": lib["line_spread_home"],
        }
    )


def test_segment_levels_identical_on_prior_and_2027_frames():
    a = sg.levels(sg.canon_prior(_library_rows(), "spread"), "spread", CUTS)
    b = sg.levels(sg.canon_2027(_ledger_rows()), "spread", CUTS)
    assert a.keys() == b.keys()
    for k in a:
        assert list(a[k]) == list(b[k]), k
    assert list(a["games_played:lt8"]) == [True, False]
    assert list(a["month:nov"]) == [True, False]  # 00:30Z on 11-16 is 19:30 ET on 11-15
    assert list(a["rest_home:ge7"]) == [True, False]  # no prior game = 7
    assert list(a["spread_line:home_dog_7plus"]) == [True, False]  # home-margin line -14.5 = home dog


def test_total_market_has_no_spread_line_family():
    lv = sg.levels(sg.canon_2027(_ledger_rows()), "total", CUTS)
    assert not any(k.startswith("spread_line") for k in lv)
    assert any(k.startswith("total_line") for k in lv)


def test_inputs_fail_closed():
    d = _ledger_rows()
    d.loc[1, "n_min"] = np.nan
    d.loc[0, "rated"] = False
    c = sg.canon_2027(d)
    assert list(sg.inputs_ok(c, ["games_played:lt8"])) == [False, False]
    assert list(sg.inputs_ok(c, ["neutral:neutral_site"])) == [False, True]


def test_ridge_shrinks_and_segment_only_has_zero_mean():
    rng = np.random.default_rng(0)
    x = (rng.random((2000, 1)) < 0.3).astype(float)
    y = 2.0 + 1.5 * x[:, 0] + rng.normal(0, 10, 2000)
    small, big = sg.fit_ridge(x, y, 1.0), sg.fit_ridge(x, y, 1e6)
    assert abs(big["beta"][0]) < abs(small["beta"][0])
    assert abs(sg.predict(small, x, with_shift=False).mean()) < 1e-9
    assert sg.predict(small, x, with_shift=True).mean() == pytest.approx(y.mean())


def test_stable_rule_needs_sign_consistency_and_seasons():
    rows = [
        {"level": "a", "p_two_sided": 1e-6, "qualifying_seasons": 4, "sign_consistent": True, "rel_bias": 1.0,
         "ci95": [0.5, 1.5]},
        {"level": "b", "p_two_sided": 1e-6, "qualifying_seasons": 4, "sign_consistent": False, "rel_bias": 1.0,
         "ci95": [0.5, 1.5]},
        {"level": "c", "p_two_sided": 1e-6, "qualifying_seasons": 2, "sign_consistent": True, "rel_bias": 1.0,
         "ci95": [0.5, 1.5]},
        {"level": "d", "p_two_sided": 1e-6, "qualifying_seasons": 4, "sign_consistent": True, "rel_bias": 0.1,
         "ci95": [0.05, 0.15]},
    ]  # fmt: skip
    sg.mark_stable(rows, "spread", 3)
    assert [r["stable"] for r in rows] == [True, False, False, False]
    assert sg.stable_levels(rows) == ["a"]


def test_holm_monotone():
    assert sg.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_artifacts_hash_and_not_served():
    import lab_common as lc

    for path in sg.ART.values():
        art = json.loads(path.read_text(encoding="utf-8"))
        body = {k: v for k, v in art.items() if k != "artifact_sha256"}
        assert lc.canonical_sha256(body) == art["artifact_sha256"]
        assert art["not_served"] is True
        assert max(art["fit_seasons"]) <= 2026  # frozen on <= 2025-26


def test_addendum_pin_matches_stamp_and_inputs():
    import lab_common as lc

    add = json.loads(sg.ADD_PATH.read_text(encoding="utf-8"))
    assert lc.canonical_sha256(add) == sg.ADD_STAMP.read_text(encoding="utf-8").split()[0]
    for a in add["artifacts"].values():
        assert sg.fw.sha_file(REPO / a["path"]) == a["file_sha256"]
    assert add["confirmatory_family"]["K"] == sg.K_CONFIRM


def test_read_refuses_without_opt_in(monkeypatch):
    def reached(*_a, **_k):
        raise AssertionError("read path reached without the opt-in")

    # everything after the opt-in check is stubbed to fail loudly, so only the opt-in itself can pass this
    monkeypatch.setattr(sg, "guard", lambda *a, **k: "sha")
    monkeypatch.setattr(sg, "served_2027", reached)
    monkeypatch.setattr(sg, "append_read_line", reached)
    with pytest.raises(SystemExit):
        sg.main(["read"])


def test_one_read_guard(tmp_path):
    log = tmp_path / "read_log.jsonl"
    assert not sg.read_logged("abc", log)
    sg.append_read_line("abc", log)
    assert sg.read_logged("abc", log)
    with pytest.raises(SystemExit):
        sg.append_read_line("abc", log)
    sg.append_read_line("def", log)
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2
