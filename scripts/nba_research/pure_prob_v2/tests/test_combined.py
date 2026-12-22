"""The combined run: made-up games and v1's small made-up league only."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest

from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import fit, inputs, player_refit, shot_form
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v2 import combined as cb
from scripts.nba_research.pure_prob_v2 import common, compare, regulation
from scripts.nba_research.pure_prob_v2.tests.test_pure_v2 import (
    FORM,
    HISTORY,
    TARGET,
    _better,
    _table,
    _v1_fold,
)
from scripts.nba_research.pure_prob_v2.tests.test_shot_grid import _games

# some "overtime" games: the filter learns a level score of them
LEARNING = HISTORY.copy()
LEARNING.loc[LEARNING.index[::9], "away_score"] = LEARNING.loc[LEARNING.index[::9], "home_score"]
# another form table: every per-team column moved
WIDE = FORM.copy()
_MOVED = [c for c in md.FORM_ALLOWED[3:] if "lg" not in c and "hca" not in c]
WIDE[_MOVED] += np.random.default_rng(4).normal(0, 3, (len(WIDE), len(_MOVED)))


@pytest.fixture(autouse=True)
def _alone(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """No real cache or output folder, small compare tables and one target season."""
    away = tmp_path / "caches"
    for module, name in (
        (shot_form, "OUT"),
        (shot_form, "CACHE"),
        (shot_form, "SETTINGS"),
        (player_refit, "CACHE_DIR"),
        (inputs, "CACHE"),
        (common, "CACHE_DIR"),
        (cb, "CACHE_DIR"),
    ):
        monkeypatch.setattr(module, name, away / module.__name__.rsplit(".", 1)[-1] / name)
    monkeypatch.setattr(common, "OUT", tmp_path / "v2")
    (tmp_path / "v2").mkdir()
    monkeypatch.setattr(fit, "CHOOSE_SEASONS", (TARGET,))
    monkeypatch.setattr(compare, "GAMES_PER_SEASON", {TARGET: 200})


def _locked() -> common.Locked:
    columns = md.FORM_MEASURES
    d = common.derived(HISTORY, FORM, columns)
    systems = (ce.C1_MARGIN, ce.C1_TOTAL, ce.C2, ce.with_form(columns))
    settings = {TARGET: {s.name: dict(s.start) for s in systems}}
    return common.Locked("C4", HISTORY, d, columns, settings, pd.DataFrame())


def _world(saved: dict | None = None) -> cb.Inputs:
    world = cb.Inputs(_locked(), saved or {})
    world._players = {(False, False): (HISTORY, HISTORY), (True, False): (HISTORY, LEARNING)}
    world._forms = {False: FORM, True: WIDE}
    return world


def test_the_idea_list() -> None:
    assert cb.parse_ideas([8, 2, 2]) == (2, 8)
    assert cb.parse_ideas([7, 8, 2]) == (2, 7, 8)
    for wrong in ([2], [8, 7], [2, 8, 3], [2, 8, 5], [2, 8, 6]):
        with pytest.raises(ValueError):
            cb.parse_ideas(wrong)


def _rows(ideas: tuple[int, ...], world: cb.Inputs | None = None) -> pd.DataFrame:
    return cb.fold(world or _world(), ideas, TARGET)[0]


def test_every_idea_off_is_v1() -> None:
    v1, _, d = _v1_fold("C4")
    theirs = common.game_rows(HISTORY, v1, d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float), TARGET)
    pd.testing.assert_frame_equal(_rows(()), theirs, check_exact=True)


def test_ideas_2_and_8_act_where_they_should() -> None:
    locked = _locked()
    d = common.derived(HISTORY, WIDE, locked.columns)
    keep = (HISTORY["season"] <= TARGET).to_numpy()
    parts = {
        name: common.walk(name, locked.settings[TARGET][name], LEARNING[keep], d[keep], locked.columns)
        for name in md.system_names("C4")
    }
    done = fit._finish(common.fold_job("C4", TARGET, parts, HISTORY[keep], d[keep], locked.columns))
    by_hand = common.game_rows(HISTORY[keep], done, d[list(ce.WIDTH_COLUMNS)].to_numpy(float)[keep], TARGET)
    pd.testing.assert_frame_equal(_rows((2, 8)), by_hand, check_exact=True)
    for one in ((2,), (8,)):
        assert not np.allclose(_rows(one)["margin_point"], _rows(())["margin_point"])


def test_form_from_saved_settings() -> None:
    games = _games()
    seasons = sorted({g.season for g in games})
    first, second = (100, 20, 90, 4), (50, 10, 30, 4)
    chosen = {str(s): list(first if s == seasons[0] else second) for s in seasons}
    got = cb.saved_form(games, chosen)
    for season, values in ((seasons[0], first), (seasons[-1], second)):
        whole = shot_form.compute_form(games, shot_form.Settings(*values))
        pd.testing.assert_frame_equal(
            got[got["season"] == season].sort_values("event_id").reset_index(drop=True),
            whole[whole["season"] == season].sort_values("event_id").reset_index(drop=True),
        )


def test_saved_choices_of_the_targets_must_agree() -> None:
    chosen = {"2023": {"k": {"2017": [1]}}, "2024": {"k": {"2017": [1], "2018": [2]}}}
    assert cb.by_season(chosen, "k") == {"2017": [1], "2018": [2]}
    chosen["2024"]["k"]["2017"] = [3]
    with pytest.raises(ValueError, match="differ"):
        cb.by_season(chosen, "k")


# ---- the run and its guard ---------------------------------------------------------------------------------


@pytest.fixture
def ready(monkeypatch: pytest.MonkeyPatch):
    """Verdicts, saved rows and pins as ideas 2 and 8 left them; idea 7's modules cannot be imported."""
    for name in ("player_settings", "combined_player_settings"):
        monkeypatch.setitem(sys.modules, f"scripts.nba_research.pure_prob_v2.{name}", None)
    pins = {}
    for idea in (2, 8):
        (common.OUT / f"compare_idea{idea}.json").write_text('{"verdict": "PASS (candidate only)"}')
        (common.OUT / f"chosen_idea{idea}.json").write_text(json.dumps({"chosen": {}}))
        _rows((idea,)).to_csv(common.OUT / f"rows_idea{idea}.csv.gz", index=False)
        for name in (f"chosen_idea{idea}.json", f"rows_idea{idea}.csv.gz"):
            pins[name] = cb._sha(common.OUT / name)
    monkeypatch.setattr(cb, "PINS", pins)
    locked = _locked()
    locked.rows = _rows(())
    monkeypatch.setattr(common, "load_locked", lambda: locked)
    monkeypatch.setattr(
        cb.Inputs, "_build_players", lambda self, two, seven: (HISTORY, LEARNING if two else HISTORY)
    )
    monkeypatch.setattr(cb.Inputs, "form", lambda self, wide: WIDE if wide else FORM)
    monkeypatch.setattr(cb, "run_compare", lambda: None)


def test_a_run_writes_once_and_only_once(ready) -> None:
    cb.execute((2, 8), only_check=False)
    assert (common.OUT / cb.STARTED).exists()
    saved = pd.read_csv(common.OUT / cb.ROWS, dtype={"event_id": str})
    np.testing.assert_allclose(saved["margin_point"], _rows((2, 8))["margin_point"], atol=1e-9)
    assert json.loads((common.OUT / cb.CHOSEN).read_text())["ideas"] == [2, 8]
    with pytest.raises(SystemExit, match="one run"):
        cb.refuse_spent()
    with pytest.raises(SystemExit, match="one run"):
        cb.claim((2, 8))


def test_the_check_writes_nothing_and_never_joins_two_ideas(ready, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    real = cb.fold
    monkeypatch.setattr(cb, "fold", lambda w, ideas, t: seen.append(tuple(ideas)) or real(w, ideas, t))
    before = sorted(p.name for p in common.OUT.iterdir())
    cb.execute((2, 8), only_check=True)
    assert seen == [(), (2,), (8,)]
    assert sorted(p.name for p in common.OUT.iterdir()) == before


def test_a_crash_after_the_marker_spends_the_run(ready, monkeypatch: pytest.MonkeyPatch) -> None:
    real = cb.fold

    def fail(world, ideas, target):
        if len(ideas) > 1:
            raise MemoryError
        return real(world, ideas, target)

    monkeypatch.setattr(cb, "fold", fail)
    with pytest.raises(MemoryError):
        cb.execute((2, 8), only_check=False)
    with pytest.raises(SystemExit, match="one run"):
        cb.refuse_spent()


@pytest.mark.parametrize("broken", ["rows", "verdict", "pin"])
def test_a_failed_check_leaves_no_marker(ready, broken: str, monkeypatch: pytest.MonkeyPatch) -> None:
    path = common.OUT / "rows_idea8.csv.gz"
    if broken == "rows":
        rows = pd.read_csv(path, dtype={"event_id": str})
        rows["total_point"] += 1e-6
        rows.to_csv(path, index=False)
        monkeypatch.setitem(cb.PINS, path.name, cb._sha(path))
    elif broken == "verdict":
        (common.OUT / "compare_idea8.json").write_text('{"verdict": "not adopted"}')
    else:
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(SystemExit):
        cb.execute((2, 8), only_check=False)
    assert not (common.OUT / cb.STARTED).exists() and not (common.OUT / cb.ROWS).exists()


def test_the_candidate_needs_both_bars(monkeypatch: pytest.MonkeyPatch) -> None:
    seasons = (2023, 2024, 2025)
    monkeypatch.setattr(fit, "CHOOSE_SEASONS", seasons)
    v1 = _table()
    monkeypatch.setattr(compare, "GAMES_PER_SEASON", dict.fromkeys(seasons, len(v1) // 3))
    good = _better(v1)
    better = good.assign(log_pmf=good["log_pmf"] + 0.01)
    result = cb.judge(better, v1, good, (2, 8))
    assert result["candidate"] == "the combination" and result["verdict"].startswith("PASS")
    against = result["against_idea2"]
    assert against["log_likelihood_gain_99"]["low"] <= against["log_likelihood_gain_95"]["low"]
    worse = cb.judge(good, v1, better, (2, 8))  # passes against v1, loses to idea 2 alone
    assert worse["general_rule_against_v1"] and not worse["higher_than_idea2"]
    assert worse["candidate"] == "idea 2 alone" and worse["verdict"] == "not adopted"
    assert not cb.judge(v1, v1, v1, (2, 8))["verdict"].startswith("PASS")


def test_idea_7_rows_at_the_off_settings_are_v1s_table(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from scripts.nba_research.pure_prob_v2 import combined_player_settings as cps
    from scripts.nba_research.pure_prob_v2 import player_settings as ps
    from scripts.nba_research.pure_prob_v2.tests.test_player_settings import _league, _reports

    monkeypatch.setattr(player_refit.pf, "_blackout_guard", lambda: None)
    monkeypatch.setattr(player_refit.pf, "_injuries", lambda: None)
    games = _league()
    injuries = _reports(games)
    theirs, settings = ps.build(games, games, injuries, True, tmp_path / "theirs", guard=lambda: None)
    assert any(int(season) >= ps.FIRST_CHOSEN for season in settings)  # the refitted priors are used
    mine = cps.settings_rows(games, games, injuries, settings, tmp_path / "fits", tmp_path / "priors")
    pd.testing.assert_frame_equal(mine, theirs, check_exact=True)


def test_idea_7_joins_only_with_its_adopt_verdict(ready, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "scripts.nba_research.pure_prob_v2.player_settings")
    verdict = common.OUT / "comparison_idea7.json"
    for text in (None, "not adopted"):
        if text:
            verdict.write_text(json.dumps({"verdict": text}))
        with pytest.raises(SystemExit, match="idea 7"):
            cb.execute((2, 7, 8), only_check=True)
    verdict.write_text(json.dumps({"verdict": "adopt (research baseline)"}))
    (common.OUT / "chosen_idea7.json").write_text(json.dumps({"chosen": {}}))
    _rows((7,)).to_csv(common.OUT / "rows_idea7.csv.gz", index=False)
    seen = []
    real = cb.fold
    monkeypatch.setattr(cb, "fold", lambda w, ideas, t: seen.append(tuple(ideas)) or real(w, ideas, t))
    cb.execute((2, 7, 8), only_check=True)
    assert seen == [(), (2,), (7,), (8,)]
    assert not (common.OUT / cb.STARTED).exists()


@pytest.mark.parametrize("regulated", [False, True])
def test_idea_7_loaders_at_the_off_settings_match_the_rows_without_idea_7(
    monkeypatch: pytest.MonkeyPatch, tmp_path, regulated: bool
) -> None:
    from scripts.nba_research.pure_prob_v2 import combined_player_settings as cps
    from scripts.nba_research.pure_prob_v2 import player_settings as ps
    from scripts.nba_research.pure_prob_v2.tests.test_player_settings import _league, _reports

    games = _league()
    injuries = _reports(games)
    lines = {}
    for game in games[::5]:  # these went to overtime, ten points a side
        sides = []
        for score in (game.home_score, game.away_score):
            quarter = (score - 10) // 4
            sides.append([quarter, quarter, quarter, score - 10 - 3 * quarter, 10])
        lines[game.event_id] = (sides[0], sides[1])
    monkeypatch.setattr(player_refit.pf, "_blackout_guard", lambda: None)
    monkeypatch.setattr(player_refit.pf, "_injuries", lambda: None)
    monkeypatch.setattr(inputs, "load_games", lambda through: games)
    monkeypatch.setattr(inputs, "injury_reports", lambda: injuries)
    monkeypatch.setattr(inputs, "check", lambda frame: frame)
    for module in (cps, regulation):
        monkeypatch.setattr(module, "load_box_games", lambda *a, **k: games)
    monkeypatch.setattr(regulation, "load_linescores", lambda wanted: lines)
    rows = [g for g in games if player_refit.FIRST_TARGET <= g.season_year <= regulation.LAST_SEASON]
    frame = pd.DataFrame(
        {
            "event_id": [g.event_id for g in rows],
            "season": [g.season_year for g in rows],
            "home_score": [float(g.home_score) for g in rows],
            "away_score": [float(g.away_score) for g in rows],
        }
    )

    if regulated:
        monkeypatch.setattr(regulation, "refit_dir", lambda: tmp_path / "theirs")
        theirs = regulation.regulation_rows(frame)
        assert (theirs[1]["home_score"] != theirs[0]["home_score"]).any()
    else:
        refit = player_refit.build_refit(
            regulation.THROUGH,
            games=games,
            injuries=injuries,
            fit_source=games,
            cache_dir=tmp_path / "theirs",
            workers=1,
        )
        theirs = (fit.swap_strengths(frame, refit),) * 2
    at_off = {
        m: {"half_life": o.half_life, "ridge": o.ridge, "prior_minutes": o.prior_minutes}
        for m, o in ps.OFF.items()
    }
    off = {str(season): at_off for season in sorted({g.season_year for g in rows})}
    monkeypatch.setattr(regulation, "refit_dir", lambda: tmp_path / "mine")
    mine = cps.build_players(frame, regulated, off, tmp_path / "cache")
    for ours, reference in zip(mine, theirs, strict=True):
        pd.testing.assert_frame_equal(ours, reference, check_dtype=False, atol=1e-9, rtol=0)
