"""Baseline (quick-261127-3kq Task 1) tests on synthetic fixtures only; no runtime or research data is read."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research" / "baseline_261127"))
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research"))
sys.path.insert(0, str(REPO / "src"))

import baseline as bl
import ncaaf_common_261127 as nc


def _walk_row(eid: str, strength: float) -> dict:
    base = {"exp": 0.08, "plays": 70.0, "ppd": 2.2, "pts": 28.0, "sr": 0.42, "to": 0.015, "ypp": 6.0}
    home = {k: v * (1 + strength) for k, v in base.items()}
    return {
        "event_id": eid,
        "home_e": home,
        "away_e": base,
        "home_games": 6,
        "away_games": 6,
        "is_fcs": False,
        "neutral": False,
        "date": "2019-10-05",
        "season": 2019,
    }


def test_v71_predictions_outcome_free_and_monotone():
    rows = [_walk_row("1", 0.0), _walk_row("2", 0.2), {"event_id": "3", "no_call": "NO_CALL_X"}]
    closes = {"1": {"hsl": -3.0, "total": 55.5}, "2": {"hsl": -3.0, "total": 55.5}}
    out = bl.v71_predictions(rows, closes)
    assert set(out) == {"1", "2"}  # no-calls never predicted
    assert out["2"]["v71_mu"] > out["1"]["v71_mu"]
    assert out["2"]["v71_p_home_cover"] > out["1"]["v71_p_home_cover"]
    for rec in out.values():
        bl.assert_outcome_free(rec)
        for k in ("v71_p_home_win", "v71_p_home_cover", "v71_p_over"):
            assert 0.0 < rec[k] < 1.0


def test_export_columns_outcome_free():
    bl.assert_outcome_free(["event_id", "v71_mu", "v5_tot", "close_total", "cfbd_open_margin"])
    for bad in (["margin"], ["total"], ["home_score"], ["actual_margin"], ["away_score"]):
        with pytest.raises(nc.PriorSeasonGuardError):
            bl.assert_outcome_free(bad)


def test_shrink_over():
    assert abs(bl.shrink_over(0.6, 0.4, 1.0) - 0.6) < 1e-12
    assert abs(bl.shrink_over(0.6, 0.4, 0.0) - 0.5) < 1e-12
    assert 0.5 < bl.shrink_over(0.7, 0.3, 0.0095) < 0.51


def test_side_record_matches_cell_stats():
    from model_prediction.ncaab_first_sighting_report import cell_stats

    rng = np.random.default_rng(3)
    n = 300
    close = rng.normal(0, 10, n).round() + 0.5
    model = close + rng.normal(0, 5, n)
    y = close + rng.normal(0, 14, n).round()
    dates = np.array([f"2019-10-{1 + i % 28:02d}" for i in range(n)])
    rec = bl.side_record(y, close, model, dates, 3.0)
    edge = model - close
    pick = (np.abs(edge) >= 3.0) & (y != close)
    won = np.where(edge > 0, y > close, y < close)[pick]
    st = cell_stats([(bool(w), 0.51) for w in won])
    assert rec["n"] == st["n"] and rec["wins"] == st["wins"]
    assert abs(rec["by_price"]["51c"]["roi_net_pct"] - round(100 * st["roi_net"], 2)) < 1e-9
    assert abs(rec["verdict_roi_net_pct"] - round(100 * st["roi_net"], 2)) < 1e-9
    lo, hi = rec["verdict_roi_net_ci95_pct"]
    assert lo <= rec["verdict_roi_net_pct"] <= hi


def test_ortho_slope_recovers_planted_signal():
    rng = np.random.default_rng(5)
    n = 2000
    close = rng.normal(0, 12, n)
    model = close + rng.normal(0, 4, n)
    y = close + 0.5 * (model - close) + rng.normal(0, 6, n)
    dates = np.array([f"d{i % 200}" for i in range(n)])
    o = bl.ortho_slope(y, close, model, dates)
    assert abs(o["slope"] - 0.5) < 0.08
    assert o["slope_ci95"][0] < 0.5 < o["slope_ci95"][1]


def _synthetic_frame(n: int = 240) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(11)
    recs, outcomes = [], {}
    for i in range(n):
        eid = str(1000 + i)
        mu = float(rng.normal(5, 12))
        tot = float(rng.normal(55, 8))
        close_m = mu + float(rng.normal(0, 3))
        recs.append(
            {
                "event_id": eid,
                "season": 2019 if i < n // 2 else 2020,
                "window": "train" if i < n // 2 else "validation",
                "eastern_date": f"20{19 if i < n // 2 else 20}-10-{1 + i % 25:02d}",
                "v71_mu": mu,
                "v71_tot": tot,
                "v5_mu": mu + 1.0,
                "v5_tot": tot - 1.0,
                "v71_p_home_win": 0.6,
                "v5_p_home_win": 0.55,
                "v71_p_home_cover": 0.52,
                "v5_p_home_cover_cond": 0.5,
                "v71_p_over": 0.51,
                "v52_p_over": 0.5,
                "close_home_margin": round(close_m * 2) / 2,
                "close_total": round(tot * 2) / 2 + 0.5,
                "cfbd_open_margin": close_m,
                "cfbd_open_total": tot,
                "cfbd_ml_novig_home": 0.58,
            }
        )
        outcomes[eid] = {
            "margin": float(round(mu + rng.normal(0, 14))),
            "total": float(round(tot + rng.normal(0, 13))),
        }
    return pd.DataFrame.from_records(recs), outcomes


def test_score_rows_and_card_render():
    df, outcomes = _synthetic_frame()
    s = bl.score_rows(df[df["window"] == "validation"], outcomes)
    assert s["n"] == 120 and set(s["arms"]) == {"v71", "v52"}
    assert s["market"]["spread"]["v71"]["sides"][0]["threshold"] == 3.0
    per = bl.per_season_table(df, outcomes)
    assert {r["window"] for r in per} == {"train", "validation"}
    audit = nc.prior_season_audit(
        {"x": {"max_season_kept": 2025, "max_kickoff_kept": "2026-01-20T00:30:00Z"}},
        {
            "n_joined": 240,
            "max_season": 2020,
            "max_kickoff_utc": "2020-12-01T00:00:00Z",
            "n_current_season": 0,
        },
    )
    card = {
        "rule_sha256": "ab" * 32,
        "status": "OK",
        "windows_scored": ["train", "validation"],
        "scores": {"train": bl.score_rows(df[df["window"] == "train"], outcomes), "validation": s},
        "per_season": per,
        "paragraph": bl.baseline_paragraph(s),
        "reproduction": {
            "v71": {"got": {"n": 5578}, "passed": True, "abs_diff": {"margin_mae": 0.0}},
            "v5": {"n_checked": 3, "passed": True, "mu_tot_mismatches": 0, "p_mismatches": 0, "missing": 0},
        },
        "caveats": ["c1"],
        "prior_season_audit": audit,
    }
    text = bl.render_card(card)
    nc.assert_no_american_odds(text)
    assert "52.75" in text and "cents" in text
    failed = {**card, "status": "REPRODUCTION_FAILED", "windows_scored": []}
    assert "REPRODUCTION_FAILED" in bl.render_card(failed)


def test_card_result_writer_refuses_current_season(tmp_path):
    bad = nc.prior_season_audit(
        {},
        {"n_joined": 1, "max_season": 2026, "max_kickoff_utc": "2026-09-05T00:00:00Z", "n_current_season": 0},
    )
    with pytest.raises(nc.PriorSeasonGuardError):
        nc.write_result_json(tmp_path / "card.json", {"prior_season_audit": bad})
    assert not (tmp_path / "card.json").exists()


def test_verify_pin(tmp_path, monkeypatch):
    rule = {"id": "ncaaf-baseline-rule-1", "x": [1, 2]}
    sha = nc.canonical_sha256(rule)
    rp, sp, mp = tmp_path / "rule.json", tmp_path / "rule.sha256", tmp_path / "manifest.json"
    rp.write_text(json.dumps(rule, indent=2), encoding="utf-8")
    sp.write_text(f"{sha}  rule.json\n", encoding="utf-8")
    mp.write_text(json.dumps({"rule_sha256": sha}), encoding="utf-8")
    monkeypatch.setattr(bl, "RULE_PATH", rp)
    monkeypatch.setattr(bl, "RULE_SHA_PATH", sp)
    monkeypatch.setattr(bl, "MANIFEST", mp)
    assert bl.cmd_verify_pin(None) == 0
    rp.write_text(json.dumps({**rule, "x": [1, 3]}), encoding="utf-8")
    assert bl.cmd_verify_pin(None) == 2
    with pytest.raises(SystemExit):
        bl.pin_guard()


def test_merge_join_audits():
    a = {
        "source": "s",
        "source_sha256": "h",
        "n_joined": 2,
        "max_season": 2022,
        "max_kickoff_utc": "2022-11-01",
        "n_current_season": 0,
    }
    b = {**a, "n_joined": 3, "max_season": 2024, "max_kickoff_utc": "2024-09-07"}
    m = bl.merge_join_audits(a, b)
    assert m["n_joined"] == 5 and m["max_season"] == 2024 and m["max_kickoff_utc"] == "2024-09-07"
