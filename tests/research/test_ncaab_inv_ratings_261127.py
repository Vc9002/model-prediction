"""Tests for the NCAAB ratings / early-season priors / recency investigation (quick 261127-inv).

Synthetic engine tests (point-in-time cut, shrinkage, decay, blend arithmetic), the addendum pin, the opt-in
guards and the one-read guard."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
INV = REPO / "scripts" / "ncaab_research" / "inv_ratings_261127"
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
    REPO / "scripts" / "ncaab_research" / "forward_261127",
    REPO / "scripts" / "ncaab_research" / "challenger_261127",
    INV,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import engine as en

_spec = importlib.util.spec_from_file_location("ncaab_inv_ratings_261127", INV / "inv.py")
inv = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = inv
_spec.loader.exec_module(inv)


def _season(games: list[tuple[str, str, str, float, float]], conf: dict[str, str]):
    return [en.Game(d, h, a, 1.0, hp, ap) for d, h, a, hp, ap in games], conf


CONF = {"A": "c1", "B": "c1", "C": "c2", "D": "c2"}
G1 = [
    ("2020-11-10", "A", "B", 80, 70),
    ("2020-11-10", "C", "D", 60, 65),
    ("2020-11-12", "A", "C", 75, 70),
    ("2020-11-12", "B", "D", 70, 72),
]


@pytest.mark.parametrize("kind", ["ridge", "kalman", "points"])
def test_same_day_game_is_invisible(kind):
    """A query on day D must not change when a game ON day D changes score (strictly-before cut)."""
    q = {2021: [en.Query("q", "2020-11-12", "A", "D", 1.0)]}

    def run(score: float) -> float:
        g = list(G1)
        g[2] = ("2020-11-12", "A", "C", score, 70)
        seasons = {2021: _season(g, CONF)}
        if kind == "ridge":
            return en.ridge_margin_chain(seasons, q, en.RidgeSpec(2.0, (0.8,)))[0.8]["q"]
        if kind == "kalman":
            return en.kalman_margin_chain(seasons, q, en.KalmanSpec(16.0, 0.1))["q"]
        return en.points_chain(seasons, q, en.PointsSpec(2.0, (0.8,)))[0.8]["q"][0]

    assert run(75) == pytest.approx(run(120))


def test_prior_means_blend_own_rating_and_current_conference():
    prev = {"A": 10.0, "B": 0.0, "C": -4.0}
    conf = {"A": "c1", "B": "c2", "C": "c2", "N": "c2"}  # A alone in c1; B joined c2 this season
    m = en.prior_means(prev, conf, ["A", "B", "C", "N"], 0.5)
    c2 = (0.0 - 4.0) / 2
    assert m[0] == pytest.approx(10.0)
    assert m[1] == pytest.approx(0.5 * 0.0 + 0.5 * c2)
    assert m[3] == pytest.approx(c2)  # new team: its conference mean
    assert np.all(en.prior_means(None, conf, ["A"], 0.5) == 0)


def test_shrinkage_grows_with_games_played():
    """With a zero prior, one 10-point home win moves the rating less than three of them."""
    conf = {"A": "c", "B": "c"}

    def rating(n: int) -> float:
        from datetime import date, timedelta

        g = [((date(2020, 11, 1) + timedelta(days=i)).isoformat(), "A", "B", 80, 70) for i in range(n)]
        q = {2021: [en.Query("q", "2021-01-15", "A", "B", 0.0)]}
        return en.ridge_margin_chain({2021: _season(g, conf)}, q, en.RidgeSpec(5.0, (0.8,)))[0.8]["q"]

    assert 0 < rating(1) < rating(3) < rating(30) < 10.0 + 1e-9


def test_decay_halves_weight_per_half_life():
    st = en._DecayState(2, 10.0)
    st.decay_to("2020-11-01")
    st.G[:] = 4.0
    st.b[:] = 2.0
    st.decay_to("2020-11-11")
    assert st.G[0, 0] == pytest.approx(2.0) and st.b[0] == pytest.approx(1.0)


def test_bucket_betas_recover_and_clip():
    rng = np.random.default_rng(0)
    n = 4000
    served = rng.normal(0, 5, n)
    engine = served + rng.normal(0, 3, n)
    nmin = rng.integers(0, 30, n)
    true = np.where(nmin < 8, 0.6, 0.2)
    actual = served + true * (engine - served) + rng.normal(0, 1, n)
    b = en.fit_bucket_betas(served, engine, actual, nmin)
    assert b[0] == pytest.approx(0.6, abs=0.05) and b[3] == pytest.approx(0.2, abs=0.05)
    assert en.fit_bucket_betas(served, engine, served - 5 * (engine - served), nmin) == [0.0] * 4
    out = en.apply_bucket_betas(served, engine, nmin, b)
    assert np.allclose(out, served + np.asarray(b)[en.bucket_of(nmin)] * (engine - served))


def test_predict_falls_back_to_served_on_missing_input():
    import pandas as pd

    d = pd.DataFrame({"mu": [1.0, 2.0], "m_x": [np.nan, 4.0], "n_min": [0, 20]})
    out = inv.predict("blend:m_x", d, "spread", [0.5, 0.5, 0.5, 0.5], served_col="mu")
    assert out.tolist() == [1.0, 3.0]


def test_holm_and_verdict():
    assert inv.holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    ok = {"n": 500, "n_dates": 16, "point": 0.2}
    assert inv.verdict(ok, 0.01) == "IMPROVES-ACCURACY"
    assert inv.verdict({**ok, "point": -0.2}, 0.01) == "WORSE"
    assert inv.verdict(ok, 0.3) == "NO-DIFFERENCE"
    assert inv.verdict({**ok, "n_dates": 6}, 0.001) == "INSUFFICIENT-N"


def test_shuffle_within_date_keeps_each_dates_values():
    act = np.arange(10.0)
    dates = np.array(["a"] * 5 + ["b"] * 5)
    sh = inv.shuffle_within_date(act, dates, 3)
    assert sorted(sh[:5]) == list(range(5)) and sorted(sh[5:]) == list(range(5, 10))


def test_opt_in_required_for_2027_history_and_outcomes():
    with pytest.raises(SystemExit):
        inv.forward_inputs(False)
    with pytest.raises(SystemExit):
        inv.fw.require_opt_in(False, "2026-27 target-game outcomes (inv ratings read)")


def test_cmd_read_refuses_without_outcome_opt_in(monkeypatch):
    """The read stage itself must refuse before logging a read or touching any 2026-27 final."""
    import argparse

    calls: list[str] = []

    def no_finals(*_a, **_k):
        raise AssertionError("2026-27 finals were read without the outcome opt-in")

    monkeypatch.setattr(inv, "guard", lambda git=None: "sha")
    monkeypatch.setattr(inv, "append_read_line", lambda sha, path=None: calls.append(sha))
    monkeypatch.setattr(inv.fw, "index_final_scores", no_finals)
    with pytest.raises(SystemExit):
        inv.cmd_read(argparse.Namespace(allow_2027_outcomes=False))
    assert not calls


def test_one_read_guard(tmp_path):
    log = tmp_path / "read_log.jsonl"
    inv.append_read_line("abc", log)
    assert inv.read_logged("abc", log)
    with pytest.raises(SystemExit):
        inv.append_read_line("abc", log)
    inv.append_read_line("other", log)  # a different addendum sha is a different read


@pytest.mark.needs_data(
    "data/research/ncaab_market/inv_ratings_261127/features_2027_served.parquet",
    "data/research/ncaab_market/forward_261127/challenger_key_features.parquet",
)
@pytest.mark.skipif(not inv.ADD_PATH.exists(), reason="addendum not pinned yet")
def test_addendum_pin_and_artifact():
    import lab_common as lc

    assert inv.add_sha() == inv.ADD_STAMP.read_text(encoding="utf-8").split()[0]
    add = json.loads(inv.ADD_PATH.read_text(encoding="utf-8"))
    art = json.loads(inv.ARTIFACT.read_text(encoding="utf-8"))
    assert add["artifact"]["artifact_sha256"] == art["artifact_sha256"]
    body = {k: v for k, v in art.items() if k != "artifact_sha256"}
    assert lc.canonical_sha256(inv.ev._jsonable(body)) == art["artifact_sha256"]
    assert art["not_served"] is True
    assert add["read"]["family"]["K"] == 2
    assert inv.guard(git=None)  # stamp, artifact and feature shas agree (git check skipped here)
