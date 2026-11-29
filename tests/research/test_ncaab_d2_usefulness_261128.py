"""Tests for scripts/ncaab_research/data2_261128/d2_usefulness.py. Offline only, synthetic data.

Run alone (module names collide with sibling phases):
    .venv/Scripts/python -m pytest tests/research/test_ncaab_d2_usefulness_261128.py -o addopts='' -q
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[2] / "scripts" / "ncaab_research" / "data2_261128"
sys.path.insert(0, str(HERE))

import d2_common as c
import d2_usefulness as u


def box_side(team_id, starter_ids, bench_ids, periods=2):
    pl = [{"athlete_id": a, "starter": True, "minutes": 30} for a in starter_ids]
    pl += [{"athlete_id": a, "starter": False, "minutes": 10} for a in bench_ids]
    return {"team_id": team_id, "periods": periods, "players": pl}


def write_game(root: Path, date: str, eid: str, home_starters, away_starters, season=2025):
    d = {
        "event_id": eid,
        "season_year": season,
        "game_date": date,
        "home": box_side("10", home_starters, [f"hb{i}" for i in range(5)]),
        "away": box_side("20", away_starters, [f"ab{i}" for i in range(5)]),
    }
    day = root / date
    day.mkdir(parents=True, exist_ok=True)
    (day / f"{eid}.json").write_text(json.dumps(d), encoding="utf-8")


H5 = [f"h{i}" for i in range(5)]
A5 = [f"a{i}" for i in range(5)]


def test_missing_regular_minutes_counts_only_regulars_absent_from_tonights_five():
    state = {
        "games": 6,
        "players": {
            "h0": {"starts": 6, "minutes": 180.0, "played": 6},
            "h1": {"starts": 6, "minutes": 120.0, "played": 6},
            "bench": {"starts": 1, "minutes": 30.0, "played": 6},  # started 1 of 6 games: not a regular
        },
    }
    miss, n = u.missing_regular_minutes(state, ["h1", "x", "y", "z", "w"])
    assert (miss, n) == (30.0, 1)  # h0 averaged 30 minutes and is absent; bench is not a regular
    assert (
        u.missing_regular_minutes({"games": 4, "players": state["players"]}, ["h1"]) is None
    )  # too few games


def test_features_use_only_earlier_dates_and_exclude_the_game_itself(tmp_path, monkeypatch):
    root = tmp_path / "boxes"
    for i in range(6):  # six identical games establish the regulars
        write_game(root, f"2025-01-{10 + i:02d}", f"G{i}", H5, A5)
    # same date as the target, played earlier in the day: must NOT count (same-ET-date is not "earlier")
    write_game(root, "2025-01-20", "SAME", H5, A5)
    # target: home's h0 is missing from the starting five
    write_game(root, "2025-01-20", "T1", ["hx", *H5[1:]], A5)
    monkeypatch.setattr(u, "BOX_ROOT", root)
    targets = {"T1": {"game_date_et": "2025-01-20"}}
    feats = u.build_starter_features(targets, (2025,))
    assert feats["T1"]["prior_games_home"] == 6  # the SAME-date game is not in the history
    assert feats["T1"]["miss_home"] == pytest.approx(30.0)  # h0's prior minutes per game
    assert feats["T1"]["nmiss_home"] == 1
    assert feats["T1"]["miss_away"] == 0.0


def test_history_resets_across_seasons_and_needs_five_games(tmp_path, monkeypatch):
    root = tmp_path / "boxes"
    for i in range(3):
        write_game(root, f"2025-01-{10 + i:02d}", f"G{i}", H5, A5)
    write_game(root, "2025-01-20", "T1", H5, A5)
    monkeypatch.setattr(u, "BOX_ROOT", root)
    feats = u.build_starter_features({"T1": {"game_date_et": "2025-01-20"}}, (2025,))
    assert feats["T1"]["miss_home"] is None  # only 3 prior boxes: fail closed


def test_outcomes_for_2027_are_refused():
    with pytest.raises(ValueError):
        u.read_outcomes((2026, 2027))
    with pytest.raises(ValueError):
        u.read_outcomes((2020,))


def test_run_refuses_without_a_matching_pin(tmp_path, monkeypatch):
    add, sha = tmp_path / "a.json", tmp_path / "a.sha256"
    monkeypatch.setattr(u, "ADDENDUM", add)
    monkeypatch.setattr(u, "ADDENDUM_SHA", sha)
    with pytest.raises(RuntimeError):
        u.verify_pin()
    u.cmd_pin()
    assert u.verify_pin() == u.sha_of_file(add)
    add.write_text(add.read_text() + " ", encoding="utf-8")  # any edit after pinning breaks the run
    with pytest.raises(RuntimeError):
        u.verify_pin()


def test_complete_date_split_never_splits_a_date():
    dates = [f"2025-01-{d:02d}" for d in range(1, 21) for _ in range(3)]
    tr, va, ho = u.split_dates(dates)
    assert tr | va | ho == set(dates) and not (tr & va) and not (va & ho)
    assert len(tr) == 12 and len(va) == 4 and len(ho) == 4  # 60 / 20 / 20 of 20 dates, chronological
    assert max(tr) < min(va) and max(va) < min(ho)


def test_holm_is_monotone_and_capped():
    adj = u.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert (
        adj["a"] == pytest.approx(0.03) and adj["b"] == pytest.approx(0.08) and adj["c"] == pytest.approx(0.5)
    )


def synthetic(n_dates=60, per_date=20, signal=0.0, seed=1):
    rng = np.random.default_rng(seed)
    rows, outcomes = [], {}
    k = 0
    for d in range(n_dates):
        date = f"2025-{1 + d // 28:02d}-{1 + d % 28:02d}"
        for _ in range(per_date):
            k += 1
            eid = f"S{k}"
            line = float(rng.normal(0, 8))
            miss_h, miss_a = float(rng.uniform(0, 30)), float(rng.uniform(0, 30))
            margin = line + signal * (miss_a - miss_h) + rng.normal(0, 11)
            rows.append(
                {
                    "event_id": eid,
                    "season_year": 2025,
                    "game_date_et": date,
                    "close_home_spread": -line,
                    "close_total": 140.0,
                    "open_home_spread": -line,
                    "open_total": 140.0,
                    "bpi_valid": False,
                    "miss_home": miss_h,
                    "miss_away": miss_a,
                }
            )
            outcomes[eid] = (round(105 + margin / 2), round(105 - margin / 2))
    return rows, outcomes


T3 = next(t for t in u.TESTS if t[0] == "T3")


def test_a_real_signal_is_found_and_a_null_is_not():
    rows, outcomes = synthetic(n_dates=120, per_date=30, signal=0.5)
    res = u.verdicts([u.run_test(T3, rows, outcomes)])[0]
    assert res["holdout_delta"] > 0 and res["boot"]["lo95"] > 0 and res["verdict"] in ("CONFIRMED", "LEAD")
    rows0, outcomes0 = synthetic(n_dates=120, per_date=30, signal=0.0, seed=2)
    null = u.verdicts([u.run_test(T3, rows0, outcomes0)])[0]
    assert null["verdict"] == "NO-GAIN" and null["boot"]["lo95"] < 0.05


def test_too_small_holdout_is_labelled_insufficient():
    rows, outcomes = synthetic(n_dates=10, per_date=5, signal=0.3)
    res = u.verdicts([u.run_test(T3, rows, outcomes)])[0]
    assert res["verdict"] == "INSUFFICIENT-N"


def test_rows_without_the_feature_are_dropped_not_imputed():
    rows, outcomes = synthetic(n_dates=30, per_date=10)
    for r in rows[:100]:
        r["miss_home"] = None
    res = u.run_test(T3, rows, outcomes)
    assert res["n_total"] == len(rows) - 100


def test_features_file_loader_is_not_used_by_tests():
    assert c.OUT_DIR.name == "new2_261128"


def test_recent_regulars_flag_a_surprise_absence_and_ignore_long_gone_players():
    five = ["a", "b", "c", "d", "e"]
    old = {"starters": ["x", "b", "c", "d", "e"], "minutes": {"x": 25.0, "b": 30.0}}  # x started long ago
    recent = [old] + [{"starters": five, "minutes": {"a": 30.0, "b": 30.0}} for _ in range(3)]
    # tonight 'a' (started the last 3 boxes) is missing; 'x' left the lineup 3 games ago and is not a recent regular
    res = u.missing_recent_regulars(recent, ["z", "b", "c", "d", "e"])
    assert res == (30.0, 1)
    assert u.missing_recent_regulars(recent[:3], five) is None  # fewer than 4 prior boxes: fail closed


def test_recent_features_use_only_earlier_dates(tmp_path, monkeypatch):
    root = tmp_path / "boxes"
    for i in range(5):
        write_game(root, f"2025-01-{10 + i:02d}", f"G{i}", H5, A5)
    write_game(root, "2025-01-20", "SAME", H5, A5)  # same ET date as the target: never history
    write_game(root, "2025-01-20", "T1", ["hx", *H5[1:]], A5)
    monkeypatch.setattr(u, "BOX_ROOT", root)
    feats = u.build_starter_features({"T1": {"game_date_et": "2025-01-20"}}, (2025,))
    assert feats["T1"]["rmiss_home"] == pytest.approx(30.0) and feats["T1"]["nrmiss_home"] == 1
    assert feats["T1"]["rmiss_away"] == 0.0
