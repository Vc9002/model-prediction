"""NCAAB-7 pure functions and the carry-over engine's point-in-time cut (synthetic data only)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RESEARCH = Path(__file__).resolve().parents[2] / "scripts" / "ncaab_research"
for _p in (RESEARCH, RESEARCH / "early_261204"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import early_core as core
import early_engine


def frame(seasons=(2016, 2017, 2018), n=40) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    parts = []
    for s in seasons:
        d = pd.DataFrame(
            {
                "season": s,
                "date": [f"{s - 1}-11-{1 + i % 9:02d}" for i in range(n)],
                "g": rng.integers(0, 20, n),
                "R": rng.normal(0, 14, n),
                "T": rng.normal(0, 2, n),
                "D_h": rng.normal(0, 5, n),
                "D_a": np.where(rng.random(n) < 0.2, np.nan, rng.normal(0, 5, n)),
                "cont_h": np.where(rng.random(n) < 0.3, np.nan, rng.random(n)),
                "cont_a": rng.random(n),
                "line": rng.normal(0, 12, n),
                "scale": 11.0,
            }
        )
        d["margin"] = d["R"] + rng.normal(0, 10, n)
        d["mu_v7"] = d["R"]
        for col in core.carry_grid():
            d[col] = d["R"] + rng.normal(0, 1, n)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def test_fade_and_hinge():
    assert core.fade(np.array([0, 4, 8, 30])).tolist() == [1.0, 0.5, 0.0, 0.0]
    assert core.hinge(np.array([-20.0, -12.0, 5.0, 15.0])).tolist() == [-8.0, 0.0, 0.0, 3.0]


def test_missing_continuity_counts_as_average():
    d = frame()
    d["cont_h"], d["cont_a"] = np.nan, np.nan
    x = core.design(d, "R", {"cbar": 0.4})
    assert np.all(x[:, 3] == 0.0)
    assert np.allclose(x[:, :3], core.design(d, "R0", {}))


def test_no_roster_term_at_or_after_the_early_span():
    d = frame()
    x = core.design(d, "R", {"cbar": 0.4})
    assert np.all(x[d["g"].to_numpy() >= 8, 2:] == 0.0)


@pytest.mark.parametrize("arm", ["F", "S1", "S2", "C"])
def test_fit_ignores_the_scored_and_later_seasons(arm):
    d = frame((2016, 2017, 2018, 2019))
    before = core.fit(d, arm, 2018)
    changed = d.copy()
    changed.loc[changed["season"] >= 2018, "margin"] += 500.0
    assert core.fit(changed, arm, 2018) == before
    assert before["fit_seasons"] == [2016, 2017]


def test_training_seasons_skip_2021_and_the_roster_arms_start_later():
    assert 2021 not in core.train_seasons("F", 2026)
    assert core.train_seasons("R", 2023) == [2019, 2020]
    with pytest.raises(ValueError):
        core.training_rows(frame(), "R", 2019)


def test_carry_selection_takes_the_lowest_training_error():
    d = frame()
    d["c010_l10_r040"] = d["margin"]
    assert core.fit(d, "C", 2019)["ridge_col"] == "c010_l10_r040"
    assert "off" in core.fit(d, "C_tier", 2019)["ridge_col"]


def test_paired_is_zero_for_identical_arms_and_negative_for_a_better_one():
    d = frame((2016,), n=200)
    y, mu = d["margin"].to_numpy(), d["R"].to_numpy()
    p = core.home_probability(mu, d["scale"].to_numpy())
    same = core.paired(d["date"], y, mu, mu, p, p, n_boot=200)
    assert same["rmse"]["delta"] == 0.0 and same["rmse"]["ci95"] == [0.0, 0.0]
    better = core.paired(d["date"], y, y, mu, p, p, n_boot=200)
    assert better["rmse"]["delta"] < 0 and better["rmse"]["ci95"][1] < 0


def test_line_group_bias_is_signed_toward_the_favourite():
    y, mu = np.array([25.0, -25.0]), np.array([20.0, -20.0])
    d = pd.DataFrame({"g": [0, 0], "line": [22.0, -22.0], "mu_v7": mu})
    mask, sign = core.groups(d)["line_20plus"]
    p = np.array([0.9, 0.1])
    assert core.level(y[mask], mu[mask], p, sign[mask])["bias"] == 5.0
    assert core.level(y, mu, p)["bias"] == 0.0


def _entry(delta, hi):
    return {"delta": delta, "ci95": [delta - 0.1, hi], "ci_family": [delta - 0.1, hi]}


def _groups(delta, hi):
    e = {k: _entry(delta, hi) for k in ("rmse", "mae", "logloss")}
    return {g: {"vs_v7": e, "vs_ref": e} for g in ("all", "games_lt8", "line_20plus")}


def test_verdict_labels():
    good = _groups(-0.05, -0.01)
    assert core.verdict("S1", good, good)["verdict"] == "supported, held interval too (exploratory)"
    assert core.verdict("S1", good, _groups(-0.05, 0.01))["verdict"] == "supported (exploratory)"
    assert core.verdict("S1", _groups(-0.05, 0.01), good)["verdict"] == "points only"
    assert core.verdict("S1", good, _groups(0.02, 0.1))["verdict"] == "not supported"


def _event(i, day, home, away, margin, season):
    e = {
        "event_id": str(i),
        "start_utc": f"{day}T20:00Z",
        "season_year": season,
        "home_team": home,
        "away_team": away,
        "home_conference_id": "2",
        "away_conference_id": "2",
        "home_score": 70 + margin,
        "away_score": 70,
        "neutral": False,
        "competition_type": "STD",
    }
    for side in ("home", "away"):
        e |= {f"{side}_{n}": 10 for n in early_engine.BOX_NAMES}
        e[f"{side}_ap_rank"] = None
    return e


def _history():
    teams = [f"T{i}" for i in range(6)]
    events, i = [], 0
    for season, month in ((2022, "2021-12"), (2023, "2022-12")):
        for day in range(1, 25):
            for k in range(3):
                home, away = teams[(day + k) % 6], teams[(day + k + 3) % 6]
                events.append(_event(i, f"{month}-{day:02d}", home, away, (i % 11) - 4, season))
                i += 1
    return events


def test_engine_never_uses_the_game_day_or_later():
    events = _history()
    day = "2022-12-10"
    base = early_engine.CarryEngine(events).components([2023])
    changed = [dict(e, home_score=e["home_score"] + 40) if e["start_utc"] >= day else e for e in events]
    other = early_engine.CarryEngine(changed).components([2023])
    before = [r for r in base if r["date"] <= day]
    assert before and before == [r for r in other if r["date"] <= day]
    assert base != other
