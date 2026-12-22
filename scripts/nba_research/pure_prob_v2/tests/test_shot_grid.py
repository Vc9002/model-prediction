"""Idea 8, the wider shot-form grid: made-up games and v1's small made-up league only."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest

from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import fit, inputs, player_refit, shot_form
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v2 import common, compare
from scripts.nba_research.pure_prob_v2 import shot_grid as sg
from scripts.nba_research.pure_prob_v2.tests.test_pure_v2 import (
    FORM,
    HISTORY,
    TARGET,
    _away,
    _better,
    _inputs,
    _lock,
    _rows,
    _table,
    _v1_fold,
)

SEASONS = (2018, 2019, 2020)


@pytest.fixture(autouse=True)
def _alone(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """No real cache or output folder, small compare tables and a fresh run state."""
    away = tmp_path / "caches"
    for module, name in (
        (shot_form, "OUT"),
        (shot_form, "CACHE"),
        (shot_form, "SETTINGS"),
        (player_refit, "CACHE_DIR"),
        (inputs, "CACHE"),
        (common, "CACHE_DIR"),
        (sg, "CACHE_DIR"),
    ):
        monkeypatch.setattr(module, name, away / module.__name__.rsplit(".", 1)[-1] / name)
    monkeypatch.setattr(common, "OUT", tmp_path / "v2")
    monkeypatch.setattr(sg, "_PREPARED", {})
    monkeypatch.setattr(compare, "GAMES_PER_SEASON", dict.fromkeys(fit.CHOOSE_SEASONS, 200))


def _box(rng: np.random.Generator, team: str) -> shot_form.TeamBox:
    shooters = tuple(
        (f"{team}-{i}", 10.0, float(rng.binomial(10, 0.36)), 8.0, float(rng.binomial(8, 0.77)))
        for i in range(2)
    )
    return shot_form.TeamBox(88.0, float(rng.integers(24, 36)), 20.0, 10.0, 13.0, shooters)


def _games(seasons: tuple[int, ...] = SEASONS, seed: int = 3) -> list[shot_form.Game]:
    rng = np.random.default_rng(seed)
    games = []
    for season in seasons:
        for day in range(12):
            order = rng.permutation(8) + 1
            for k in range(4):
                home, away = str(order[2 * k]), str(order[2 * k + 1])
                scores = rng.integers(95, 130, 2).astype(float)
                games.append(
                    shot_form.Game(
                        f"{season}{day:02d}{k}",
                        f"{season - 1}-11-{1 + 2 * day:02d}",
                        season,
                        home,
                        away,
                        False,
                        float(scores[0]),
                        float(scores[1]),
                        48.0,
                        _box(rng, home),
                        _box(rng, away),
                    )
                )
    return games


def _key(s: shot_form.Settings) -> list[float]:
    return [s.shrink_three, s.shrink_ft, s.half_life, s.ridge]


def _scores(builder: sg.Builder, winner: shot_form.Settings | None, season: int = 0) -> None:
    """Every setting scores the same, except that `winner` is better in `season`."""

    def score(settings: shot_form.Settings) -> dict:
        by = {s: [100.0, 10] for s in sorted({g.season for g in builder.games})}
        if settings == winner:
            by[season] = [50.0, 10]
        return {"variant": "adj", "settings": _key(settings), "seasons": by}

    builder.score = score


# ---- the grid and the form table -------------------------------------------------------------------------


def test_the_grid_is_v1_first_then_the_new_points() -> None:
    wide, old = sg.wide_grid(), sg.v1_grid()
    assert old == shot_form.grid() and wide[: len(old)] == old
    assert (len(old), len(wide), len(set(wide))) == (18, 50, 50)
    assert {(s.shrink_three, s.shrink_ft) for s in wide} - {(s.shrink_three, s.shrink_ft) for s in old} == {
        (50.0, 10.0),
        (25.0, 5.0),
    }
    assert {s.half_life for s in wide} == {20.0, 30.0, 45.0, 90.0, 180.0}
    assert min(s.shrink_three for s in wide) > 0 and {s.ridge for s in wide} == {4.0, 12.0}


def test_scores_are_v1s_tuning_and_v1s_grid_gives_v1s_form() -> None:
    games = _games()
    builder = sg.Builder(games)
    theirs = json.loads(json.dumps(shot_form.tune(games)))  # as v1 stores it
    assert builder.tuning(sg.v1_grid())["grid"] == [r for r in theirs["grid"] if r["variant"] == "adj"]
    form, picked = builder.build(sg.v1_grid())
    selected = shot_form.select_form(games, theirs)
    sg.require_v1_form(form, selected)
    assert list(form.columns) == shot_form.COLUMNS and set(picked) == set(SEASONS)
    moved = selected.assign(adj_off_home=selected["adj_off_home"] + 1e-12)
    for wrong, message in ((moved, "adj_off_home"), (selected.iloc[1:], "v1's games")):
        with pytest.raises(ValueError, match=message):
            sg.require_v1_form(form, wrong)


def test_a_tie_goes_to_v1() -> None:
    builder = sg.Builder(_games())
    _scores(builder, None)
    off, wide = builder.build(sg.v1_grid()), builder.build(sg.wide_grid())
    assert off[1] == wide[1]
    pd.testing.assert_frame_equal(off[0], wide[0], check_exact=True)


def test_a_new_setting_changes_only_the_seasons_after_the_one_it_won() -> None:
    builder = sg.Builder(_games())
    new = sg.wide_grid()[-1]
    off = builder.build(sg.v1_grid())[0]
    _scores(builder, None)
    plain = builder.build(sg.v1_grid())[0]
    _scores(builder, new, 2019)
    form, picked = builder.build(sg.wide_grid())
    assert picked[2020] == _key(new) and picked[2019] != _key(new) and picked[2018] != _key(new)
    early = form["season"] < 2020
    pd.testing.assert_frame_equal(form[early], plain[early], check_exact=True)
    assert not np.allclose(
        form.loc[~early, "adj_off_home"], plain.loc[~early, "adj_off_home"], equal_nan=True
    )
    assert len(off) == len(form)


def test_later_seasons_change_no_earlier_choice_or_row() -> None:
    games = _games()
    changed = [
        replace(g, home_score=g.home_score + 30, away=_box(np.random.default_rng(1), g.away_id))
        if g.season == 2020
        else g
        for g in games
    ]
    grid = sg.wide_grid()[::7]
    a, b = sg.Builder(games).build(grid), sg.Builder(changed).build(grid)
    assert a[1] == b[1]  # 2020 is chosen on 2018 and 2019
    early = a[0]["season"] < 2020
    pd.testing.assert_frame_equal(a[0][early], b[0][early], check_exact=True)


def test_nothing_after_2024_25_is_used_and_v1s_grid_stays() -> None:
    before = (shot_form.SHRINKS, shot_form.HALF_LIVES, shot_form.RIDGES, shot_form.grid())
    later = sg.Builder([*_games(), *_games((2026,))])
    form, picked = later.build(sg.wide_grid()[-3:])
    assert form["season"].max() == 2020 and 2026 not in picked
    assert (shot_form.SHRINKS, shot_form.HALF_LIVES, shot_form.RIDGES, shot_form.grid()) == before
    assert not shot_form.SETTINGS.exists()


# ---- folds and the one run -------------------------------------------------------------------------------


class _Forms:
    """A builder that hands out the small league's form table, moved for the wide grid."""

    def build(self, grid):
        moved = 0.0 if len(grid) == len(sg.v1_grid()) else np.linspace(-3, 3, len(FORM))
        return FORM.assign(adj_off_home=FORM["adj_off_home"] + moved), {2019: [1.0], 2022: [2.0]}


def _locked() -> common.Locked:
    _, _, columns = _inputs("C4")
    v1, parts, d = _v1_fold("C4")
    settings = {TARGET: {name: part["settings"] for name, part in parts.items()}}
    return common.Locked("C4", HISTORY, d, columns, settings, _rows(v1, d))


def test_off_fold_is_v1_and_only_the_wide_grid_claims_the_run() -> None:
    locked = _locked()
    sg._PREPARED["builder"] = _Forms()
    rows, chosen = sg.fold(locked, TARGET, True)
    pd.testing.assert_frame_equal(rows.reset_index(drop=True), locked.rows, check_exact=True)
    assert not (common.OUT / sg.STARTED).exists()
    assert chosen["settings_by_season"] == {"2019": [1.0]}  # nothing after the target
    wide, _ = sg.fold(locked, TARGET, False)
    assert (common.OUT / sg.STARTED).exists()
    assert np.abs(wide["log_pmf"] - rows["log_pmf"]).max() > 1e-6
    sg.fold(locked, TARGET, False)  # the same run's next fold
    sg._PREPARED.pop("claimed")  # another process
    with pytest.raises(SystemExit, match="one run"):
        sg.fold(locked, TARGET, False)


def test_a_fold_needs_the_form_candidate() -> None:
    with pytest.raises(ValueError, match="C4"):
        sg.fold(common.Locked("C2", HISTORY, HISTORY, (), {}, HISTORY), TARGET, True)


def test_the_builder_is_checked_against_v1(monkeypatch: pytest.MonkeyPatch) -> None:
    locked = _locked()
    monkeypatch.setattr(shot_form, "load_games", list)
    monkeypatch.setattr(sg.Builder, "build", lambda self, grid: (FORM, {}))
    theirs = [FORM.assign(adj_off_home=FORM["adj_off_home"] + 1), FORM]
    monkeypatch.setattr(fit, "load_form", lambda *a: theirs[0])
    with pytest.raises(ValueError, match="does not reproduce"):
        sg._builder(locked)
    theirs.pop(0)
    other = locked.d.assign(shots_edge=locked.d["shots_edge"] + 1)
    with pytest.raises(AssertionError):
        sg._builder(replace(locked, d=other))
    assert "builder" not in sg._PREPARED
    assert isinstance(sg._builder(locked), sg.Builder)


def test_the_run_command_is_guarded_and_runs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    monkeypatch.setattr(sys, "argv", ["shot_grid", "--run"])
    monkeypatch.setattr(common, "be_polite", lambda: None)
    seen = []
    monkeypatch.setattr(common, "run_idea", lambda n, fold: seen.append((n, fold, common._WRITES["roots"])))
    sg.main()
    assert seen == [(8, sg.fold, (sg.CACHE_DIR.resolve(), common.OUT.resolve()))]
    assert common._WRITES["roots"] == ()
    common.OUT.mkdir(parents=True)
    for spent in (sg.STARTED, "rows_idea8.csv.gz"):
        (common.OUT / spent).write_text("x", encoding="utf-8")
        with pytest.raises(SystemExit, match="one run"):
            sg.main()
        (common.OUT / spent).unlink()
    assert len(seen) == 1


# ---- the pass rule ---------------------------------------------------------------------------------------


def test_the_same_model_is_not_adopted_and_a_better_one_passes() -> None:
    v1 = _table()
    same = sg.judge(v1, v1)
    assert same["verdict"] == "not adopted" and same["log_likelihood_gain_99"] == {"low": 0.0, "high": 0.0}
    good = sg.judge(_better(v1).sample(frac=1, random_state=3), v1)
    assert good["verdict"] == "PASS (candidate only)", good["checks"]
    assert "extra_bar" not in good["checks"]


def test_the_99_interval_holds_the_95_and_decides_nothing() -> None:
    v1 = _table()
    day = v1["date_et"].str[-2:].astype(int)
    new = _better(v1).assign(log_pmf=v1["log_pmf"] + 0.02 + np.where(day % 2 == 0, 0.03, -0.03))
    result = sg.judge(new, v1)
    narrow, wide = result["difference"]["log_likelihood"], result["log_likelihood_gain_99"]
    assert wide["low"] < narrow["low"] < narrow["high"] < wide["high"]
    days = new["date_et"].to_numpy()
    gain = (new["log_pmf"] - v1["log_pmf"]).to_numpy()
    assert sg.gain_interval(gain, days, 0.95) == pytest.approx((narrow["low"], narrow["high"]))


@pytest.mark.parametrize("case", range(6))
def test_each_rule_alone_stops_a_pass(case: int) -> None:
    v1 = _table()
    good = _better(v1)
    swing = np.where(v1["date_et"].str[-2:].astype(int) % 2 == 0, 1.0, -0.98)
    home = (v1["margin"] > 0).astype(float)
    rule, new = [
        ("log_likelihood_gain", good.assign(log_pmf=v1["log_pmf"] + 0.0003)),
        ("lower_bound_above_zero", good.assign(log_pmf=v1["log_pmf"] + swing)),
        ("seasons_up", good.assign(log_pmf=v1["log_pmf"] + np.where(v1["season"] == 2023, 0.05, -0.001))),
        ("margin_mae_not_worse", good.assign(margin_point=_away(v1["margin_point"], v1["margin"], 0.02))),
        ("total_mae_not_worse", good.assign(total_point=_away(v1["total_point"], v1["total"], 0.02))),
        ("brier_not_worse", good.assign(p_home=_away(v1["p_home"], home, 0.01))),
    ][case]
    result = sg.judge(new, v1)
    assert [k for k, ok in result["checks"].items() if not ok] == [rule]
    assert result["verdict"] == "not adopted"


def test_the_compare_command_refuses_other_v1_rows(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(fit, "OUT", tmp_path / "v1")
    monkeypatch.setattr(sys, "argv", ["shot_grid", "--compare"])
    fit.OUT.mkdir()
    (fit.OUT / "choose_rows_C4.csv.gz").write_bytes(b"x")
    with pytest.raises(SystemExit, match="frozen winner"):
        sg.main()
    assert not common.OUT.exists()


def test_the_systems_read_only_the_adjusted_columns() -> None:
    """Why raw_ columns may follow the adj choice."""
    noisy = FORM.copy()
    raw = [c for c in noisy.columns if c.startswith("raw_")]
    noisy[raw] = noisy[raw] + 5.0
    a = common.derived(HISTORY, FORM, md.FORM_MEASURES)
    b = common.derived(HISTORY, noisy, md.FORM_MEASURES)
    assert raw
    pd.testing.assert_frame_equal(a[list(ce.WIDTH_COLUMNS)], b[list(ce.WIDTH_COLUMNS)], check_exact=True)
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_a_whole_run_from_a_locked_v1(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """The real run harness, so the choice record and rows are written once before the one run."""
    _lock(monkeypatch, tmp_path, winner="C4")
    sg._PREPARED["builder"] = _Forms()
    common.run_idea(8, sg.fold)
    record = json.loads((common.OUT / "chosen_idea8.json").read_text(encoding="utf-8"))
    assert record["chosen"][str(TARGET)]["shape"] and "shot_grid.py" in record["sha256"]
    new = pd.read_csv(common.OUT / "rows_idea8.csv.gz", dtype={"event_id": str})
    old = pd.read_csv(tmp_path / "choose_rows_C4.csv.gz", dtype={"event_id": str})
    assert np.abs(new["log_pmf"] - old["log_pmf"]).max() > 1e-6
    monkeypatch.setattr(compare, "GAMES_PER_SEASON", {TARGET: len(old)})
    assert sg.judge(new, old)["games"] == len(old)
    with pytest.raises(SystemExit, match="one run"):
        common.run_idea(8, sg.fold)
    monkeypatch.setattr(sys, "argv", ["shot_grid", "--run"])
    with pytest.raises(SystemExit, match="one run"):
        sg.main()


@pytest.mark.parametrize("off", [True, False])
def test_a_fold_reads_no_season_after_its_target(off: bool) -> None:
    target = TARGET - 1
    _, parts, d = _v1_fold("C4")
    settings = {target: {name: part["settings"] for name, part in parts.items()}}
    later = HISTORY["season"] > target
    changed = HISTORY.copy()
    changed.loc[later, "home_score"] += 20
    moved = FORM.assign(adj_off_home=FORM["adj_off_home"].where(FORM["season"] <= target, 0.0))
    results = []
    for frame, form in ((HISTORY, FORM), (changed, moved)):

        class Given:
            def build(self, grid, form=form):
                return form, {}

        sg._PREPARED["builder"] = Given()
        locked = common.Locked("C4", frame, d, md.FORM_MEASURES, settings, pd.DataFrame())
        results.append(sg.fold(locked, target, off)[0])
    assert set(results[0]["season"]) == {target}
    pd.testing.assert_frame_equal(*results, check_exact=True)
