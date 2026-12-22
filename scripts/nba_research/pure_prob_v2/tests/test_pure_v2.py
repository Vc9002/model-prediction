"""Ideas 3 and 4 and the pass rule (idea 1's bar too), on v1's small made-up league."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from itertools import pairwise

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest

from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import fit, inputs, player_refit, shot_form
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v1.tests.test_model import form_of, league
from scripts.nba_research.pure_prob_v2 import common, compare, home, shape_link

HISTORY = league(days=200, seasons=4)  # 2018 warms up, 2019-2020 before the target 2021
TARGET = 2021
FORM = form_of(HISTORY)
SYSTEMS = (ce.C1_MARGIN, ce.C1_TOTAL, ce.C2, ce.with_form(md.FORM_MEASURES))


@pytest.fixture(autouse=True)
def _enough_memory() -> None:
    common.guard()


def _made_up_counts(monkeypatch: pytest.MonkeyPatch, counts: dict[int, int] | None = None) -> None:
    monkeypatch.setattr(compare, "GAMES_PER_SEASON", counts or dict.fromkeys(fit.CHOOSE_SEASONS, 200))


@pytest.fixture(autouse=True)
def _no_real_caches(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Every cache path a v1 loader or the write guard touches points into the test's own folder."""
    away = tmp_path / "caches"
    for module, name in (
        (shot_form, "OUT"),
        (shot_form, "CACHE"),
        (shot_form, "SETTINGS"),
        (player_refit, "CACHE_DIR"),
        (inputs, "CACHE"),
        (common, "CACHE_DIR"),
    ):
        monkeypatch.setattr(module, name, away / module.__name__.rsplit(".", 1)[-1] / name)


@pytest.fixture(autouse=True)
def _small_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    _made_up_counts(monkeypatch)


def _inputs(candidate: str, frame: pd.DataFrame = HISTORY):
    columns = md.FORM_MEASURES if candidate == "C4" else ()
    d = common.derived(frame, FORM[FORM["event_id"].isin(frame["event_id"])] if columns else None, columns)
    settings = {s.name: dict(s.start) for s in SYSTEMS}
    return settings, d, columns


def _v1_fold(candidate: str):
    settings, d, columns = _inputs(candidate)
    keep = (HISTORY["season"] <= TARGET).to_numpy()
    parts = {
        n: common.walk(n, settings[n], HISTORY[keep], d[keep], columns) for n in md.system_names(candidate)
    }
    return fit._finish(common.fold_job(candidate, TARGET, parts, HISTORY[keep], d[keep], columns)), parts, d


def _rows(out, d: pd.DataFrame) -> pd.DataFrame:
    return common.game_rows(HISTORY, out, d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float), TARGET)


@pytest.mark.parametrize("system", SYSTEMS, ids=lambda s: s.name)
def test_home_off_is_v1_filter(system: ce.System) -> None:
    columns = md.FORM_MEASURES if system.form else ()
    settings, d, _ = _inputs("C4" if system.form else "C2")
    mine = home.filter_home(system, settings[system.name], d, HISTORY, (0.0,), 0.0)
    v1 = common.walk(system.name, settings[system.name], HISTORY, d, columns)
    np.testing.assert_array_equal(mine[0][0], v1["mean"])
    np.testing.assert_array_equal(mine[1][0], v1["variance"])


def test_home_knobs_act_where_they_should() -> None:
    settings, d, _ = _inputs("C2")
    # One setting at a time: stacking settings changes the last bits of a float.
    off = home.filter_home(ce.C2, settings["C2"], d, HISTORY, (0.0,), 0.0)[0][0]
    drifted = home.filter_home(ce.C2, settings["C2"], d, HISTORY, (0.1,), 0.0)[0][0]
    assert np.abs(drifted - off).max() > 0.01  # drift moves forecasts
    stepped = home.filter_home(ce.C2, settings["C2"], d, HISTORY, (0.0,), 2.0)[0][0]
    early = (HISTORY["date_et"] < home.CROWDLESS[0]).to_numpy()
    np.testing.assert_array_equal(stepped[early], off[early])
    first = (HISTORY["date_et"] == HISTORY.loc[~early, "date_et"].min()).to_numpy()
    assert (stepped[first, 0] < off[first, 0]).all()  # a smaller home margin, before any such score
    np.testing.assert_array_equal(stepped[first, 1], off[first, 1])


@pytest.mark.parametrize("candidate", md.CANDIDATES)
def test_home_off_fold_is_v1(candidate: str) -> None:
    v1, _, d = _v1_fold(candidate)
    settings, _, columns = _inputs(candidate)
    mine, _ = home.fold(candidate, TARGET, settings, HISTORY, d, columns, off=True)
    assert mine["shape"] == v1["shape"]
    pd.testing.assert_frame_equal(_rows(mine, d), _rows(v1, d), check_exact=True)


def _later_changed(cut: str) -> pd.DataFrame:
    """Every score from `cut` on is different."""
    changed = HISTORY.copy()
    late = changed["date_et"] >= cut
    changed.loc[late, "home_score"] += 20
    return changed


def test_home_later_games_change_nothing_earlier() -> None:
    cut = sorted(HISTORY["date_et"].unique())[120]
    early = (HISTORY["date_et"] <= cut).to_numpy()  # the cut date itself is forecast before its scores
    settings, d, _ = _inputs("C2")
    full = home.filter_home(ce.C2, settings["C2"], d, HISTORY, (0.05,), 1.0)
    for frame in (_later_changed(cut), HISTORY[early]):
        _, other_d, _ = _inputs("C2", frame)
        other = home.filter_home(ce.C2, settings["C2"], other_d, frame, (0.05,), 1.0)
        for a, b in zip(full, other, strict=True):
            np.testing.assert_array_equal(a[0][early], b[0][: len(frame)][early[: len(frame)]])


def test_home_choice_reads_no_target_game(monkeypatch: pytest.MonkeyPatch) -> None:
    settings, d, columns = _inputs("C2")
    read = []
    real = home.filter_home

    def spy(system, chosen, derived, frame, drifts, step):
        read.append((int(frame["season"].max()), int(derived.shape[0]) - len(frame)))
        return real(system, chosen, derived, frame, drifts, step)

    monkeypatch.setattr(home, "filter_home", spy)
    home.choose_knobs("C2", settings["C2"], d, HISTORY, TARGET, columns)
    assert read and set(read) == {(TARGET - 1, 0)}


def test_home_tie_goes_to_off(monkeypatch: pytest.MonkeyPatch) -> None:
    settings, d, columns = _inputs("C2")
    monkeypatch.setattr(home, "_loss", lambda system, chosen, derived, frame, mean, *a: np.zeros(len(mean)))
    assert home.choose_knobs("C2", settings["C2"], d, HISTORY, TARGET, columns) == (0.0, 0.0)


def test_home_drift_is_within_a_season_only(monkeypatch: pytest.MonkeyPatch) -> None:
    settings, d, _ = _inputs("C2")
    slot = [t[0] for t in ce.C2.terms].index("home_court")
    real, calls = ce.run_filter, []

    def spy(system, chosen, rows, frame, usable, scores, state):
        start = (state.p[:, slot, slot].copy(), state.day, int(frame["season"].iat[0]), state.season)
        out = real(system, chosen, rows, frame, usable, scores, state)
        calls.append((start, str(frame["date_et"].iat[0]), out[2].p[:, slot, slot].copy()))
        return out

    monkeypatch.setattr(ce, "run_filter", spy)
    home.filter_home(ce.C2, settings["C2"], d, HISTORY, (0.1,), 0.0)
    boundaries = 0
    for (_, _, left), ((given, day, season, last), when, _) in pairwise(calls):
        within = season == last
        boundaries += not within
        elapsed = date.fromisoformat(when).toordinal() - day
        np.testing.assert_allclose(given - left, 0.1**2 * elapsed if within else 0.0, atol=1e-12)
    assert boundaries >= 2


@pytest.mark.parametrize("system", (ce.C2, ce.C1_MARGIN), ids=lambda s: s.name)
def test_home_step_dates_and_pace(system: ce.System) -> None:
    _, d, _ = _inputs("C2")
    frame = HISTORY.iloc[:4].assign(date_et=["2020-11-30", "2020-12-01", "2021-07-31", "2021-08-01"])
    d = d.iloc[:4].assign(pace=3.0, home_court=1.0)  # far from 1, so scaling by pace shows
    margin = system.markets.index("margin")
    moved = (
        home._rows(system, d, frame, 0.0).offset[:, margin]
        - home._rows(system, d, frame, 2.0).offset[:, margin]
    )
    each = 6.0 if system.per_possession else 2.0
    np.testing.assert_allclose(moved, [0.0, each, each, 0.0])
    assert ce.C2.per_possession and not ce.C1_MARGIN.per_possession


def test_home_chosen_knobs_reach_the_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    settings, d, columns = _inputs("C2")
    monkeypatch.setattr(home, "choose_knobs", lambda *a: (0.05, 1.0))
    seen = {}
    real = common.fold_job
    monkeypatch.setattr(
        common, "fold_job", lambda c, t, parts, *a: seen.update(parts) or real(c, t, parts, *a)
    )
    _, chosen = home.fold("C2", TARGET, settings, HISTORY, d, columns)
    mean, variance = home.filter_home(ce.C2, settings["C2"], d, HISTORY, (0.05,), 1.0)
    np.testing.assert_array_equal(seen["C2"]["mean"], mean[0])
    np.testing.assert_array_equal(seen["C2"]["variance"], variance[0])
    assert chosen == {"C2": {"q_home": 0.05, "step": 1.0}}


@pytest.mark.parametrize("candidate", md.CANDIDATES)
def test_shape_link_off_is_v1(candidate: str) -> None:
    v1, parts, d = _v1_fold(candidate)
    columns = md.FORM_MEASURES if candidate == "C4" else ()
    mine, knobs = shape_link.fold(candidate, TARGET, parts, HISTORY, d, columns, off=True)
    assert knobs == shape_link.OFF and mine["shape"] == v1["shape"]
    centres, facts = shape_link.linked(mine["centres"], d[list(ce.WIDTH_COLUMNS)].to_numpy(float), *knobs)
    pd.testing.assert_frame_equal(
        common.game_rows(HISTORY, mine | {"centres": centres}, facts, TARGET), _rows(v1, d), check_exact=True
    )


class _Scores:
    """A distribution whose mean joint log likelihood is exactly `value`."""

    def __init__(self, value: float) -> None:
        self.value = value

    def log_pmf(self, margin, total):
        return np.array([self.value])


def test_shape_link_chosen_pair_is_refitted_on_the_past_only(monkeypatch: pytest.MonkeyPatch) -> None:
    _, parts, d = _v1_fold("C2")
    monkeypatch.setattr(shape_link, "TILT", (0.0, 1.5))
    monkeypatch.setattr(shape_link, "distribution", lambda *a: _Scores(0.0))  # any pair beats off
    real, fits = shape_link.fit_shape, []

    def spy(margin, total, *args):
        fits.append((np.array(margin), np.array(total), args[-1], real(margin, total, *args)))
        return fits[-1][-1]

    monkeypatch.setattr(shape_link, "fit_shape", spy)
    changed = HISTORY.copy()
    changed.loc[changed["season"] == TARGET, "home_score"] += 25
    season = HISTORY["season"].to_numpy()
    past = d["usable"].to_numpy() & (season >= fit.FIRST_SCORED) & (season < TARGET)
    y = ce.score_matrix(ce.C2, HISTORY)
    for frame in (HISTORY, changed):
        fits.clear()
        out, knobs = shape_link.fold("C2", TARGET, parts, frame, d, ())
        assert knobs == (False, 1.5)  # the first pair of the equal ones
        margin, total, _, shape = fits[-1]
        np.testing.assert_array_equal(margin, y[past, 0])
        np.testing.assert_array_equal(total, y[past, 1])
        assert out["shape"] is shape
        for margin, *_ in fits[:-1]:
            np.testing.assert_array_equal(margin, y[past & (season < TARGET - 1), 0])


def test_shape_link_tie_goes_to_off(monkeypatch: pytest.MonkeyPatch) -> None:
    v1, parts, d = _v1_fold("C2")
    best = max(v1["width_trial"].values())
    monkeypatch.setattr(shape_link, "distribution", lambda *a: _Scores(best))
    out, knobs = shape_link.fold("C2", TARGET, parts, HISTORY, d, ())
    assert knobs == shape_link.OFF and out["shape"] == v1["shape"]


def test_shape_link_knobs_reach_the_target_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    v1, parts, d = _v1_fold("C2")
    monkeypatch.setattr(shape_link, "WIDTH", (True,))
    monkeypatch.setattr(shape_link, "TILT", (1.5,))
    monkeypatch.setattr(shape_link, "distribution", lambda *a: _Scores(0.0))
    seen = []
    real = common.game_rows
    monkeypatch.setattr(
        common, "game_rows", lambda f, out, facts, t: seen.append((out, facts)) or real(f, out, facts, t)
    )
    settings = {TARGET: {"C2": parts["C2"]["settings"]}}
    locked = common.Locked("C2", HISTORY, d, (), settings, pd.DataFrame())
    _, chosen = shape_link._locked_fold(locked, TARGET, False)
    out, facts = seen[-1]
    size = np.abs(v1["centres"].mean[:, 0]) / shape_link.SCALE
    assert chosen == {"width": True, "tilt": 1.5}
    np.testing.assert_allclose(out["centres"].mean[:, 1], v1["centres"].mean[:, 1] + 1.5 * size)
    np.testing.assert_allclose(facts[:, -1], size)
    assert facts.shape[1] == len(ce.WIDTH_COLUMNS) + 1


def test_shape_link_distribution_uses_its_knobs(monkeypatch: pytest.MonkeyPatch) -> None:
    centres = md.Centres(np.array([[-20.0, 220.0], [10.0, 230.0]]), np.ones((2, 2)))
    facts, rows = np.zeros((2, 4)), np.array([True, True])
    seen = {}
    monkeypatch.setattr(fit, "_distribution", lambda shape, c, f, r: seen.update(centres=c, facts=f))
    shape_link.distribution(None, centres, facts, (True, 0.75), rows)
    np.testing.assert_allclose(seen["centres"].mean, [[-20.0, 221.5], [10.0, 230.75]])
    np.testing.assert_allclose(seen["facts"][:, -1], [2.0, 1.0])
    assert seen["facts"].shape == (2, 5) and centres.mean[0, 1] == 220.0


@pytest.mark.parametrize(("module", "idea"), [(home, 3), (shape_link, 4)])
def test_the_run_command_is_guarded(module, idea: int, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    monkeypatch.setattr(common, "OUT", tmp_path / "v2")
    seen = []
    monkeypatch.setattr(common, "run_idea", lambda n, fold: seen.append((n, fold, common._WRITES["roots"])))
    module.main()
    roots = (common.CACHE_DIR.resolve(), common.OUT.resolve())
    assert seen == [(idea, module._locked_fold, roots)] and common._WRITES["roots"] == ()


def test_the_real_player_refit_takes_the_cache_folder() -> None:
    assert "cache_dir" in inspect.signature(player_refit.build_refit).parameters


def _table(games: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    margin = rng.choice([-9, -3, 4, 11], games).astype(float)
    total = rng.integers(200, 240, games).astype(float)
    return pd.DataFrame(
        {
            "event_id": [f"{i:04d}" for i in range(games)],
            "date_et": [f"2023-01-{1 + i % 28:02d}" for i in range(games)],
            "season": np.resize(np.array(fit.CHOOSE_SEASONS), games),
            "log_pmf": rng.normal(-8, 1, games),
            "margin_point": rng.normal(2, 5, games),
            "total_point": rng.normal(220, 5, games),
            "p_home": rng.uniform(0.2, 0.8, games),
            "margin": margin,
            "total": total,
            "total_in80%": np.arange(games) % 10 < 8,
        }
    )


def _better(v1: pd.DataFrame) -> pd.DataFrame:
    new = v1.copy()
    new["log_pmf"] += 0.01
    new["margin_point"] += 0.5 * (new["margin"] - new["margin_point"])
    new["total_point"] += 0.5 * (new["total"] - new["total_point"])
    return new


@pytest.mark.parametrize("idea", [2, 3, 4])
def test_the_same_model_is_not_adopted(idea: int) -> None:
    assert compare.compare(_table(), _table(), idea)["verdict"] == "not adopted"


@pytest.mark.parametrize("idea", [2, 3, 4])
def test_a_better_model_passes_and_a_worse_one_does_not(idea: int) -> None:
    v1 = _table()
    good = compare.compare(_better(v1).sample(frac=1, random_state=3), v1, idea)
    assert good["verdict"] == "PASS (candidate only)", good["checks"]
    worse = compare.compare(v1, _better(v1), idea)
    assert worse["verdict"] == "not adopted" and not worse["checks"]["log_likelihood_gain"]


@pytest.mark.parametrize("case", ["other rows", "v1 folder"])
def test_the_compare_command_stops_on_refused_paths(
    case: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    v1 = _table()
    for name in ("v1.csv", "new.csv"):
        v1.to_csv(tmp_path / name, index=False)
    out = tmp_path / "out.json"
    if case == "v1 folder":
        digest = hashlib.sha256((tmp_path / "v1.csv").read_bytes()).hexdigest()
        monkeypatch.setattr(compare, "V1_ROWS_SHA256", digest)
        monkeypatch.setattr(fit, "OUT", tmp_path)
    args = ["compare", "--v1", str(tmp_path / "v1.csv"), "--new", str(tmp_path / "new.csv")]
    monkeypatch.setattr(sys, "argv", [*args, "--idea", "2", "--out", str(out)])
    with pytest.raises(SystemExit):
        compare.main()
    assert not out.exists()


def _away(column: pd.Series, truth: pd.Series, by: float) -> pd.Series:
    return column + by * np.where(column >= truth, 1.0, -1.0)


def _one_rule_cases(v1: pd.DataFrame) -> list[tuple[int, str, pd.DataFrame]]:
    """(idea, the only rule that fails, new rows): each starts from `_better`, which passes."""
    good = _better(v1)
    day = v1["date_et"].str[-2:].astype(int)
    swing = np.where(day % 2 == 0, 1.0, -0.98)
    by_season = np.where(v1["season"] == 2023, 0.05, -0.001)
    home = (v1["margin"] > 0).astype(float)
    sides = v1["margin_point"].abs() <= v1["margin_point"].abs().median()
    uneven = np.where(sides, np.arange(len(v1)) % 10 < 6, v1["total_in80%"])  # one half only
    return [
        (2, "log_likelihood_gain", good.assign(log_pmf=v1["log_pmf"] + 0.0003)),
        (2, "lower_bound_above_zero", good.assign(log_pmf=v1["log_pmf"] + swing)),
        (2, "seasons_up", good.assign(log_pmf=v1["log_pmf"] + by_season)),
        (2, "margin_mae_not_worse", good.assign(margin_point=_away(v1["margin_point"], v1["margin"], 0.02))),
        (3, "total_mae_not_worse", good.assign(total_point=_away(v1["total_point"], v1["total"], 0.02))),
        (2, "brier_not_worse", good.assign(p_home=_away(v1["p_home"], home, 0.01))),
        (2, "extra_bar", good.assign(total_point=_away(v1["total_point"], v1["total"], 0.005))),
        (3, "extra_bar", good.assign(margin_point=v1["margin_point"])),
        (4, "extra_bar", good.assign(**{"total_in80%": True})),
        (4, "extra_bar", good.assign(**{"total_in80%": uneven})),
    ]


@pytest.mark.parametrize("case", range(10))
def test_each_rule_alone_stops_a_pass(case: int) -> None:
    v1 = _table()
    idea, rule, new = _one_rule_cases(v1)[case]
    result = compare.compare(new, v1, idea)
    assert [k for k, ok in result["checks"].items() if not ok] == [rule]
    assert result["verdict"] == "not adopted"


def test_compare_needs_every_game_and_every_interval() -> None:
    v1 = _table()
    short = v1.iloc[1:]
    with pytest.raises(ValueError, match="games by season"):
        compare.compare(short, short, 2)  # missing from both files
    blank = v1.astype({"total_in80%": object})
    blank.loc[3, "total_in80%"] = np.nan
    for new, old in ((blank, v1), (v1, blank)):
        with pytest.raises(ValueError, match="true or false"):
            compare.compare(new, old, 4)


def test_compare_command_refuses_other_v1_rows_and_v1_folders(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    rows = tmp_path / "rows.csv"
    rows.write_text("x\n", encoding="utf-8")
    assert "frozen winner" in compare.refuse_paths(rows, None)
    monkeypatch.setattr(compare, "V1_ROWS_SHA256", hashlib.sha256(rows.read_bytes()).hexdigest())
    assert compare.refuse_paths(rows, tmp_path / "out.json") is None
    for folder in (fit.OUT, fit.HERE, shot_form.OUT, inputs.CACHE):
        assert "v1 folder" in compare.refuse_paths(rows, folder / "x.json")


def test_compare_refuses_bad_files() -> None:
    v1 = _table()
    bad = {
        "different games": v1.assign(event_id=["9999", *v1["event_id"].iloc[1:]]),
        "twice": pd.concat([v1, v1.iloc[:1]]),
        "disagree on margin": v1.assign(margin=v1["margin"] + 1),
        "after": v1.assign(date_et="2025-11-03"),
        "seasons": v1.assign(season=2023),
        "finite": v1.assign(log_pmf=-np.inf),
        "missing columns": v1.drop(columns=["p_home"]),
    }
    for message, new in bad.items():
        with pytest.raises(ValueError, match=message):
            compare.compare(new, v1, 2)


def _listed(**changed: dict) -> dict:
    """v1's and the new Brier on listed players, the new one lower in every season unless changed."""
    return {str(s): {"n": 900, "v1": 0.12, "new": 0.11} for s in fit.CHOOSE_SEASONS} | changed


def test_idea_1_needs_a_lower_listed_brier_in_every_season() -> None:
    v1 = _table()
    good = compare.compare(_better(v1), v1, 1, _listed())
    assert good["verdict"] == "PASS (candidate only)", good["checks"]
    for new in (0.12, 0.13):  # a tie in one season is not lower
        result = compare.compare(_better(v1), v1, 1, _listed(**{"2024": {"n": 900, "v1": 0.12, "new": new}}))
        assert result["verdict"] == "not adopted"
        assert [k for k, ok in result["checks"].items() if not ok] == ["extra_bar"]
    assert compare.compare(v1, v1, 1, _listed())["verdict"] == "not adopted"  # the shared rule still applies


def test_idea_1_refuses_an_incomplete_listed_brier() -> None:
    v1 = _table()
    short = _listed()
    del short["2025"]
    bad = [None, short, _listed(**{"2026": {"n": 1, "v1": 0.2, "new": 0.1}})]
    for entry in (
        None,
        {"v1": 0.12, "new": 0.11},
        {"n": 900, "v1": 0.12},
        {"n": 0, "v1": 0.12, "new": 0.11},
        {"n": 900, "v1": float("nan"), "new": 0.11},
        {"n": 900, "v1": 0.12, "new": float("-inf")},
        {"n": 900, "v1": 0.12, "new": "0.11"},
        {"n": 900, "v1": 0.12, "new": None},
    ):
        bad.append(_listed(**{"2023": entry}))
    for listed in bad:
        with pytest.raises(ValueError, match="listed Brier"):
            compare.compare(_better(v1), v1, 1, listed)


def test_the_idea_1_command_takes_the_brier_file(monkeypatch: pytest.MonkeyPatch, tmp_path, capsys) -> None:
    v1 = _table()
    v1.to_csv(tmp_path / "v1.csv", index=False)
    _better(v1).drop(columns=["total_in80%"]).to_csv(tmp_path / "new.csv", index=False)
    (tmp_path / "brier.json").write_text(json.dumps(_listed()), encoding="utf-8")
    digest = hashlib.sha256((tmp_path / "v1.csv").read_bytes()).hexdigest()
    monkeypatch.setattr(compare, "V1_ROWS_SHA256", digest)
    base = ["compare", "--v1", str(tmp_path / "v1.csv"), "--new", str(tmp_path / "new.csv"), "--idea"]
    monkeypatch.setattr(sys, "argv", [*base, "1", "--listed-brier", str(tmp_path / "brier.json")])
    compare.main()
    assert json.loads(capsys.readouterr().out)["verdict"] == "PASS (candidate only)"
    for wrong in (["1"], ["2", "--listed-brier", str(tmp_path / "brier.json")]):
        monkeypatch.setattr(sys, "argv", [*base, *wrong])
        with pytest.raises(SystemExit):
            compare.main()
    monkeypatch.setattr(sys, "argv", [*base, "1", "--listed-brier", str(tmp_path / "absent.json")])
    with pytest.raises(FileNotFoundError):
        compare.main()


def test_guard_stops_below_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(common, "free_ram_gb", lambda: common.MIN_FREE_GB - 0.1)
    with pytest.raises(SystemExit):
        common.guard()


def test_a_run_needs_v1_locked(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(fit, "FROZEN", tmp_path / "frozen.json")
    with pytest.raises(SystemExit, match="not locked"):
        common.load_locked()


def _lock(monkeypatch: pytest.MonkeyPatch, tmp_path, winner: str = "C2", frame: pd.DataFrame = HISTORY):
    """v1's locked files for the small league; returns what `load_form` was asked for."""
    v1, _, d = _v1_fold(winner)
    asked: list[tuple[str, ...]] = []

    def load_form(through, columns):
        asked.append(tuple(columns))
        return FORM if columns else None

    monkeypatch.setattr(fit, "CHOOSE_SEASONS", (TARGET,))
    monkeypatch.setattr(fit, "OUT", tmp_path)
    monkeypatch.setattr(fit, "CHOICE", tmp_path / "choose.json")
    monkeypatch.setattr(fit, "FROZEN", tmp_path / "frozen.json")
    monkeypatch.setattr(fit, "load_rows", lambda through: frame)
    monkeypatch.setattr(fit, "load_form", load_form)
    monkeypatch.setattr(common, "OUT", tmp_path / "v2")
    candidates = ["C1", "C2", "C3", "C4"] if winner == "C4" else ["C1", "C2", "C3"]
    choice = {
        "winner": winner,
        "candidates": candidates,
        "table": dict.fromkeys(md.CANDIDATES),
        "rows_sha256": fit.rows_digest(frame, FORM if winner == "C4" else None),
        "code_sha256": fit.code_digest(),
        "folds": [{"candidate": winner, "target": TARGET, "spec": v1["spec"].to_dict()}],
    }
    fit.CHOICE.write_text(json.dumps(choice), encoding="utf-8")
    fit.FROZEN.write_text("{}", encoding="utf-8")
    _rows(v1, d).to_csv(tmp_path / f"choose_rows_{winner}.csv.gz", index=False)
    return asked


def test_locked_rows_and_code_must_be_unchanged(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _lock(monkeypatch, tmp_path)
    choice = json.loads(fit.CHOICE.read_text(encoding="utf-8"))
    for key, value in (("rows_sha256", "0"), ("code_sha256", {})):
        fit.CHOICE.write_text(json.dumps(choice | {key: value}), encoding="utf-8")
        with pytest.raises(ValueError, match="changed since"):
            common.load_locked()


def test_locked_rows_stop_before_the_comparison_window(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    late = HISTORY.copy()
    late.loc[late.index[-1], "date_et"] = "2025-11-03"
    _lock(monkeypatch, tmp_path, frame=late)  # its digest is right, so only the date can stop it
    with pytest.raises(ValueError, match="comparison window"):
        common.load_locked()


def test_locked_c4_carries_its_form_columns(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    asked = _lock(monkeypatch, tmp_path, winner="C4")
    locked = common.load_locked()
    assert asked == [md.FORM_MEASURES] and locked.columns == md.FORM_MEASURES
    pd.testing.assert_frame_equal(locked.d, _inputs("C4")[1])


def test_a_run_stops_when_off_is_not_v1(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _lock(monkeypatch, tmp_path)
    rows = pd.read_csv(tmp_path / "choose_rows_C2.csv.gz", dtype={"event_id": str})
    moved = rows.assign(log_pmf=rows["log_pmf"] + 1e-6)
    for wrong, message in ((moved, "does not reproduce"), (rows.iloc[1:], "v1's games")):
        wrong.to_csv(tmp_path / "choose_rows_C2.csv.gz", index=False)
        with pytest.raises(ValueError, match=message):
            common.run_idea(3, home._locked_fold)
        assert not common.OUT.exists()


def test_a_crash_while_saving_rows_keeps_the_choice_and_allows_a_rerun(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _lock(monkeypatch, tmp_path)
    monkeypatch.setattr(home, "choose_knobs", lambda *a: (0.05, 1.0))

    def crash(self, *args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_csv", crash)
        with pytest.raises(OSError, match="disk full"):
            common.run_idea(3, home._locked_fold)
    record = json.loads((common.OUT / "chosen_idea3.json").read_text(encoding="utf-8"))
    assert {"common.py", "home.py", "compare.py", "RULES_V2.md"} <= set(record["sha256"])
    common.run_idea(3, home._locked_fold)
    assert (common.OUT / "rows_idea3.csv.gz").exists()


def test_the_guard_turns_a_new_capture_away_from_v1(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    captures = v1 / "captures"
    captures.mkdir(parents=True)
    (captures / "made-up.json").write_text("{}", encoding="utf-8")
    cache = v1 / "shot_capture_cache.jsonl"
    cache.write_text("", encoding="utf-8")
    for name, value in (("OUT", v1), ("CAPTURES", captures), ("FETCHED", v1 / "none"), ("CACHE", cache)):
        monkeypatch.setattr(shot_form, name, value)
    monkeypatch.setattr(shot_form, "SETTINGS", v1 / "shot_settings.json")
    monkeypatch.setattr(player_refit, "CACHE_DIR", v1 / "player_refit")
    monkeypatch.setattr(shot_form, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(shot_form, "parse_capture", lambda path: {"event_id": path.stem})
    given = {}
    monkeypatch.setattr(player_refit, "build_refit", lambda *a, **k: given.update(k))
    with common.writes_only_under(v2) as written:
        assert list(shot_form.load_captures()) == ["made-up"]
        inputs._write_atomic(v1 / "cache.pkl", b"x")  # skipped, not refused
        player_refit.build_refit("2025-11-02")
        with pytest.raises(PermissionError):
            (v1 / "other.txt").write_text("x", encoding="utf-8")
    assert cache.read_text(encoding="utf-8") == "" and not (v1 / "cache.pkl").exists()
    copy = v2.resolve() / "v1_copies" / cache.name
    assert "made-up" in copy.read_text(encoding="utf-8") and copy in written
    assert given["cache_dir"] == v2.resolve() / "v1_copies" / "player_refit"
    assert shot_form.CACHE == cache
    (v1 / "other.txt").write_text("x", encoding="utf-8")  # the guard is off again


@pytest.mark.parametrize("idea", [3, 4])
def test_a_whole_run_from_a_locked_v1(idea: int, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """The run command's path, with v1's files written for the small league and the knobs forced on."""
    _lock(monkeypatch, tmp_path)
    monkeypatch.setattr(home, "choose_knobs", lambda *a: (0.05, 1.0))
    monkeypatch.setattr(shape_link, "WIDTH", (True,))
    monkeypatch.setattr(shape_link, "TILT", (1.5,))

    monkeypatch.setattr(shape_link, "distribution", lambda *a: _Scores(0.0))
    module = home if idea == 3 else shape_link
    common.run_idea(idea, module._locked_fold)
    new = pd.read_csv(common.OUT / f"rows_idea{idea}.csv.gz", dtype={"event_id": str})
    old = pd.read_csv(tmp_path / "choose_rows_C2.csv.gz", dtype={"event_id": str})
    assert np.abs(new["log_pmf"] - old["log_pmf"]).max() > 1e-6  # the knobs reached the rows
    _made_up_counts(monkeypatch, {TARGET: len(old)})
    assert compare.compare(new, old, idea)["games"] == len(old)
    with pytest.raises(SystemExit, match="one run"):
        common.run_idea(idea, module._locked_fold)
