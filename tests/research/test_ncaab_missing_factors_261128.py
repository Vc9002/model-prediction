"""Tests for the NCAAB missing-factors study (scripts/ncaab_research/missing_factors_261128). Synthetic data only.

Run alone (module names collide with sibling phases):
    .venv/Scripts/python -m pytest tests/research/test_ncaab_missing_factors_261128.py -o addopts='' -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[2] / "scripts" / "ncaab_research" / "missing_factors_261128"
sys.path.insert(0, str(HERE))

import factors as fc
import mf_common as lc
import read as rd


def _frame(n: int = 600, seed: int = 1, market: str = "total") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mu = rng.normal(145, 8, n) if market == "total" else rng.normal(0, 8, n)
    d = pd.DataFrame(
        {
            "market_type": market,
            "model_id": "ncaab-total-v6" if market == "total" else "ncaab-spread-v7",
            "pick_id": [f"p{i:04d}" for i in range(n)],
            "game_day": [f"2026-11-{2 + (i % 20):02d}" for i in range(n)],
            "mu": mu,
            "scale": 17.0 if market == "total" else 9.0,
            "neutral": rng.random(n) < 0.3,
            "n_min": rng.integers(0, 8, n).astype(float),
            "rest_days_h": rng.integers(1, 8, n).astype(float),
            "rest_days_a": rng.integers(1, 8, n).astype(float),
            "tier_pair": rng.choice(["HH", "HL", "LL"], n),
        }
    )
    d["actual"] = np.round(mu + rng.normal(0, 17.0 if market == "total" else 9.0, n))
    d["err"] = d["actual"] - d["mu"]
    d["home_team"], d["away_team"] = "H", "A"
    d["pts_home"] = d["pts_away"] = np.nan
    return d


def test_big_miss_is_the_top_15_percent_of_abs_error() -> None:
    d = fc.mark_big_miss(_frame(1000))
    assert abs(d["big_miss"].mean() - 0.15) < 0.01
    assert d.loc[d["big_miss"], "abs_err"].min() >= d.loc[~d["big_miss"], "abs_err"].max()


def test_big_miss_is_per_market() -> None:
    a, b = _frame(400, market="total"), _frame(400, seed=2, market="spread")
    d = fc.mark_big_miss(pd.concat([a, b], ignore_index=True))
    assert d.groupby("market_type")["big_cut"].nunique().eq(1).all()
    assert d.groupby("market_type")["big_cut"].first().nunique() == 2


def test_flags_follow_the_pinned_definitions_and_missing_is_unavailable() -> None:
    d = _frame(10)
    d["n_min"] = [0, 1, 2, 3, 4, 5, 6, 7, np.nan, 2]
    fl = fc.compute_flags(d)
    assert fl["flag_early_rating"].tolist() == [
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    ]
    assert not fl.loc[8, "avail_early_rating"] and not fl.loc[8, "flag_early_rating"]
    d["rest_days_h"], d["rest_days_a"] = 1.0, 6.0
    assert fc.compute_flags(d)["flag_rest"].all()  # 0-1 days of rest


def test_enrichment_detects_a_flag_concentrated_in_big_misses_and_not_a_null() -> None:
    rng = np.random.default_rng(3)
    days = np.repeat([f"d{i}" for i in range(20)], 40)
    big = rng.random(len(days)) < 0.15
    null = fc.enrichment(days, rng.random(len(days)) < 0.3, big)
    real = fc.enrichment(days, np.where(big, rng.random(len(days)) < 0.7, rng.random(len(days)) < 0.3), big)
    assert null["ci95"][0] < 0 < null["ci95"][1]
    assert real["ci95"][0] > 0 and real["point"] > 0.2
    assert fc.enrichment(days[:80], rng.random(80) < 0.3, rng.random(80) < 0.15)["insufficient_n"] is True


def test_holm_monotone() -> None:
    adj = fc.holm([0.01, 0.04, 0.03, None, 0.5])
    assert adj[3] is None and adj[0] == pytest.approx(0.04) and adj[2] == pytest.approx(0.09)


def test_verdict_insufficient_n_with_few_dates() -> None:
    d = _frame(300, market="spread")
    d["game_day"] = [f"2026-11-{2 + (i % 5):02d}" for i in range(len(d))]
    ev = fc.evaluate_factors(fc.mark_big_miss(d))
    assert all(r["verdict"] in ("INSUFFICIENT-N", "NOT TESTABLE") for r in ev if r["market"] == "spread")


def test_null_world_is_centred_and_boost_is_recovered() -> None:
    j0 = pd.concat([_frame(700, market="total"), _frame(500, seed=2, market="spread")], ignore_index=True)
    j = rd.fabricate(j0, 5)
    assert abs(j.loc[j["market_type"].eq("total"), "err"].mean()) < 2.0
    boosted = rd.fabricate(j0, 7, {"total": "early_rating"})
    ev = fc.evaluate_factors(fc.mark_big_miss(boosted))
    r = next(x for x in ev if x["market"] == "total" and x["factor"] == "early_rating")
    assert rd._raw_explains(r)


def test_guard_refuses_without_matching_stamp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    add, stamp = tmp_path / "a.json", tmp_path / "a.sha256"
    add.write_text('{"a": 1}\n', encoding="utf-8")
    stamp.write_text("0" * 64 + "  a.json\n", encoding="utf-8")
    monkeypatch.setattr(lc, "ADDENDUM", add)
    monkeypatch.setattr(lc, "ADDENDUM_STAMP", stamp)
    with pytest.raises(SystemExit):
        rd.guard(git=None)


def test_second_read_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lc, "READ_LOG", tmp_path / "read_log.jsonl")
    rd.append_read_line("abc")
    assert rd.read_logged("abc")
    with pytest.raises(SystemExit):
        rd.append_read_line("abc")


def test_lf_sha_ignores_crlf() -> None:
    assert lc.lf_sha_bytes(b"a\r\nb\r\n") == lc.lf_sha_bytes(b"a\nb\n")


def test_describe_uses_only_pregame_fields() -> None:
    r = pd.Series({"n_min": 1, "rest_days_h": 1, "rest_days_a": 5, "mu": 150.0})
    assert "1 game" in fc.describe(r, "early_rating")
    assert "home 1" in fc.describe(r, "rest")
