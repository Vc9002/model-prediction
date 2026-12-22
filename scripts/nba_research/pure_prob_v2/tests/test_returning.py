"""Idea 5 on v1's small made-up league, with made-up box scores and injury reports."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest

from model_prediction.features.nba_player_ratings import GameBox, PlayerLine
from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import evaluate, fit, inputs, player_refit, shot_form
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v1.tests.test_model import form_of, league
from scripts.nba_research.pure_prob_v2 import common, compare, home, returning

HISTORY = league(days=200, seasons=4)  # 2018 warms up; 2019 on has a last season
TARGET = 2021
FORM = form_of(HISTORY)
SYSTEMS = (ce.C1_MARGIN, ce.C1_TOTAL, ce.C2, ce.with_form(md.FORM_MEASURES))


@pytest.fixture(autouse=True)
def _enough_memory() -> None:
    common.guard()


@pytest.fixture(autouse=True)
def _no_real_caches(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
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


def _box(
    event_id: str,
    day: str,
    season: int,
    sides: tuple[dict[str, float], dict[str, float]],
    ids: tuple[str, str] = ("0", "1"),
) -> GameBox:
    """A box from {player id: minutes} for the home and the away side."""
    players = tuple(
        PlayerLine(pid, f"First {pid}", at_home, minutes, False, ())
        for at_home, side in zip((True, False), sides, strict=True)
        for pid, minutes in side.items()
    )
    home_id, away_id = ids
    return GameBox(
        event_id, day, f"{day}T23:30:00+00:00", season, "regular-season", home_id, away_id,
        f"T{home_id}", f"T{away_id}", 100, 90, players,
    )  # fmt: skip


def _frame_of(games: list[GameBox]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "event_id": g.event_id,
                "season": g.season_year,
                "date_et": g.date,
                "home_id": g.home_id,
                "away_id": g.away_id,
            }
            for g in games
        ]
    )


def _reports(listed: dict[str, dict[str, list[str]]], at: str = "20:00:00") -> inputs.Reports:
    """{date: {team: [player ids]}}, each published at `at` UTC (tip is 23:30)."""
    rows = []
    for day, teams in listed.items():
        seen = f"{day}T{at}+00:00"
        rows.append(
            {
                "game_date": day,
                "reports": [[seen, ["T1@T0"]]],
                "teams": {t: [[seen, [[f"{p}, First", "Out"] for p in who]]] for t, who in teams.items()},
            }
        )
    return inputs.Reports(rows)


LAST = _box("old", "2018-01-05", 2018, ({"a": 30.0, "b": 10.0, "gone": 60.0}, {"x": 50.0, "y": 50.0}))


def _season(n: int = 18, first: dict[str, float] | None = None) -> list[GameBox]:
    """`n` games of 2019 between teams 0 and 1: "a" and "x" play every one of them."""
    games = []
    for i in range(n):
        side = first if (i == 0 and first is not None) else {"a": 30.0, "new": 20.0}
        games.append(_box(f"g{i:02d}", f"2018-11-{i + 1:02d}", 2019, (side, {"x": 40.0})))
    return games


def _shares(games: list[GameBox], reports: inputs.Reports | None = None) -> pd.DataFrame:
    return returning.shares(_frame_of(games), [LAST, *games], reports or _reports({}))[0]


def test_share_counts_earlier_appearances_in_games_2_to_15() -> None:
    table = _shares(_season())
    home_share = table["home_share"].to_numpy()
    assert home_share[0] == 0  # opening night is unchanged
    np.testing.assert_allclose(home_share[1:15], 1 - 30 / 100)  # only "a" has played; "new" is nobody's
    np.testing.assert_allclose(table["away_share"].to_numpy()[1:15], 1 - 50 / 100)
    assert (home_share[15:] == 0).all() and (table["away_share"].to_numpy()[15:] == 0).all()
    assert table["first15"].tolist() == [True] * 15 + [False] * 3


def test_first_15_is_either_team() -> None:
    games = _season(16)
    late = _box("late", "2018-12-01", 2019, ({"a": 1.0}, {"q": 1.0}), ids=("0", "2"))
    table = _shares([*games, late])
    assert not table.loc["g15", "first15"]
    assert table.loc["late", "first15"]  # team 0 is in game 17, team 2 in its first
    assert table.loc["late", "home_share"] == 0
    # The same with the early team at home and the late one away.
    flipped = replace(late, home_id="2", away_id="0", home_name="T2", away_name="T0")
    assert _shares([*games, flipped]).loc["late", "first15"]


def test_a_listed_player_returns_only_if_the_report_was_public_60_minutes_before_tip() -> None:
    games = _season()
    day = games[1].date
    listed = {day: {"T0": ["b"]}}
    in_time = _shares(games, _reports(listed, "22:30:00"))
    np.testing.assert_allclose(in_time.loc["g01", "home_share"], 1 - 40 / 100)
    assert in_time.loc["g02", "home_share"] == pytest.approx(0.7)  # listed for that game only
    late = _shares(games, _reports(listed, "22:31:00"))
    assert late.loc["g01", "home_share"] == pytest.approx(0.7)


def test_listed_and_appeared_count_once() -> None:
    games = _season()
    table = _shares(games, _reports({games[1].date: {"T0": ["a", "b"]}}))
    assert table.loc["g01", "home_share"] == pytest.approx(0.6)


def test_the_game_itself_and_later_boxes_do_not_move_its_share() -> None:
    games = _season(first={"new": 1.0})  # "a" first appears in the second game
    before = _shares(games)
    assert before.loc["g01", "home_share"] == 1.0
    assert before.loc["g02", "home_share"] == pytest.approx(0.7)
    changed = [
        *games[:2],
        *(replace(g, players=_box("z", g.date, 2019, ({}, {})).players) for g in games[2:]),
    ]
    changed[2] = _box(games[2].event_id, games[2].date, 2019, ({"gone": 40.0}, {"y": 40.0}))
    pd.testing.assert_frame_equal(_shares(changed).iloc[:3], before.iloc[:3])


def test_another_teams_minutes_and_preseason_do_not_count() -> None:
    games = _season()
    elsewhere = _box("o", "2018-10-20", 2019, ({"b": 30.0}, {"q": 1.0}), ids=("2", "3"))
    preseason = replace(_box("p", "2018-10-10", 2019, ({"b": 9.0}, {"y": 9.0})), season_type="preseason")
    summer = _box("s", "2017-10-10", 2018, ({"new": 40.0}, {"y": 40.0}))  # last season's preseason
    summer = replace(summer, season_type="preseason")
    boxes = [LAST, summer, preseason, elsewhere, *games]
    table = returning.shares(_frame_of(games), boxes, _reports({}))[0]
    assert table.loc["g01", "home_share"] == pytest.approx(0.7)
    assert table.loc["g01", "away_share"] == pytest.approx(0.5)


def test_no_last_season_is_share_zero_and_counted() -> None:
    games = _season(3)
    table, counts = returning.shares(_frame_of(games), games, _reports({}))
    assert (table[returning.SHARE_COLUMNS].to_numpy() == 0).all()
    assert counts["no_last_season"] == 4 and counts["active_team_games"] == 0


def test_rows_must_match_their_boxes() -> None:
    games = _season(2)
    with pytest.raises(ValueError, match="disagree"):
        returning.shares(_frame_of(games).assign(season=2020), games, _reports({}))
    with pytest.raises(ValueError, match="no game"):
        returning.shares(_frame_of(games), games[:1], _reports({}))


# ---- the filter ---------------------------------------------------------------------------------------------


def _league_boxes(frame: pd.DataFrame = HISTORY) -> list[GameBox]:
    """Five players a team; each summer team t replaces the first t % 4 of them."""
    games = []
    for row in frame.itertuples():
        sides = tuple(
            {f"{t}-{k}-{row.season if k < int(t) % 4 else 0}": 48.0 for k in range(5)}
            for t in (row.home_id, row.away_id)
        )
        games.append(_box(row.event_id, row.date_et, row.season, sides, ids=(row.home_id, row.away_id)))
    return games


BOXES = _league_boxes()
TABLE = returning.shares(HISTORY, BOXES, inputs.Reports([]))[0]


def _inputs(candidate: str, frame: pd.DataFrame = HISTORY):
    columns = md.FORM_MEASURES if candidate == "C4" else ()
    d = common.derived(frame, FORM[FORM["event_id"].isin(frame["event_id"])] if columns else None, columns)
    settings = {s.name: dict(s.start) for s in SYSTEMS}
    return settings, d, columns


def test_made_up_turnover_reaches_the_shares() -> None:
    assert TABLE.loc[HISTORY["event_id"], "home_share"].between(0, 0.6).all()
    assert (TABLE[returning.SHARE_COLUMNS].to_numpy() > 0).sum() > 50


@pytest.mark.parametrize("system", SYSTEMS, ids=lambda s: s.name)
def test_off_is_v1_filter(system: ce.System) -> None:
    columns = md.FORM_MEASURES if system.form else ()
    settings, d, _ = _inputs("C4" if system.form else "C2")
    mine = returning.filter_returning(system, settings[system.name], d, HISTORY, TABLE, (0.0,))
    v1 = common.walk(system.name, settings[system.name], HISTORY, d, columns)
    np.testing.assert_array_equal(mine[0][0], v1["mean"])
    np.testing.assert_array_equal(mine[1][0], v1["variance"])


def test_off_is_v1_filter_across_unusable_rows_and_dates() -> None:
    settings, d, _ = _inputs("C2")
    d = d.copy()
    days = HISTORY["date_et"].to_numpy()
    first_of_season = days[np.flatnonzero((HISTORY["season"] == 2020).to_numpy())[0]]
    gone = (days == first_of_season) | (np.arange(len(d)) % 7 == 0)
    d.loc[gone, "usable"] = False
    mine = returning.filter_returning(ce.C2, settings["C2"], d, HISTORY, TABLE, (0.0,))
    v1 = common.walk("C2", settings["C2"], HISTORY, d, ())
    np.testing.assert_array_equal(mine[0][0], v1["mean"])
    np.testing.assert_array_equal(mine[1][0], v1["variance"])


def test_a_grid_run_equals_single_runs() -> None:
    settings, d, _ = _inputs("C2")
    both = returning.filter_returning(ce.C2, settings["C2"], d, HISTORY, TABLE, (0.0, 2.0))
    for at, k in enumerate((0.0, 2.0)):
        one = returning.filter_returning(ce.C2, settings["C2"], d, HISTORY, TABLE, (k,))
        np.testing.assert_allclose(both[0][at], one[0][0], rtol=0, atol=1e-10)
        np.testing.assert_allclose(both[1][at], one[1][0], rtol=0, atol=1e-10)
    assert np.nanmax(np.abs(both[0][1] - both[0][0])) > 1e-3


@pytest.mark.parametrize("season", [2019, 2020])
def test_added_variance_is_exactly_k_share_over_14_and_no_summer_shrinks_it(season: int) -> None:
    """One game's share alone, on the season's first date (the reset day) so that order would show."""
    settings, d, _ = _inputs("C2")
    at = int(np.flatnonzero((HISTORY["season"] == season).to_numpy())[0])
    only = TABLE.copy()
    only[returning.SHARE_COLUMNS] = 0.0
    only.loc[HISTORY["event_id"].iat[at], returning.SHARE_COLUMNS] = (0.5, 0.25)
    off = returning.filter_returning(ce.C2, settings["C2"], d, HISTORY, only, (0.0,))
    on = returning.filter_returning(ce.C2, settings["C2"], d, HISTORY, only, (2.0,))
    rows = ce.build_rows(ce.C2, d, HISTORY, {})
    k = len(ce.C2.terms)
    # reading = effects of home and away attack (k, k+1) and defence (k+2, k+3)
    add = 2.0 / 14 * np.array([0.5, 0.25, 0.5, 0.25])
    for j in range(2):
        expected = float((rows.value[at, j, k : k + 4] ** 2 * add).sum())
        assert on[1][0, at, j] - off[1][0, at, j] == pytest.approx(expected, rel=1e-9)
        np.testing.assert_array_equal(on[0][0, :at], off[0][0, :at])


def test_choice_ties_go_to_off_and_the_best_k_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    settings, d, columns = _inputs("C2")
    none = TABLE.copy()
    none[returning.SHARE_COLUMNS] = 0.0
    assert returning.choose_k("C2", settings["C2"], d, HISTORY, none, TARGET, columns) == 0.0
    monkeypatch.setattr(home, "_loss", lambda *a: np.array([5.0, 4.0, 3.0, 1.0, 2.0, 3.0, 4.0]))
    assert (
        returning.choose_k("C2", settings["C2"], d, HISTORY, TABLE, TARGET, columns) == 1.0
    )  # the grid's 4th value


def test_choice_reads_no_target_season_score() -> None:
    settings, d, columns = _inputs("C2")
    moved = HISTORY.copy()
    later = moved["season"] >= TARGET
    moved.loc[later, "home_score"] = moved.loc[later, "home_score"] + 40
    args = settings["C2"], d
    first = returning.choose_k("C2", *args, HISTORY, TABLE, TARGET, columns)
    assert returning.choose_k("C2", *args, moved, TABLE, TARGET, columns) == first


def test_off_fold_is_v1_fold() -> None:
    settings, d, columns = _inputs("C4")
    keep = (HISTORY["season"] <= TARGET).to_numpy()
    out, chosen = returning.fold("C4", TARGET, settings, HISTORY, d, columns, TABLE, off=True)
    parts = {"C4": common.walk("C4", settings["C4"], HISTORY[keep], d[keep], columns)}
    v1 = fit._finish(common.fold_job("C4", TARGET, parts, HISTORY[keep], d[keep], columns))
    facts = d[keep][list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    pd.testing.assert_frame_equal(
        common.game_rows(HISTORY[keep], out, facts, TARGET),
        common.game_rows(HISTORY[keep], v1, facts, TARGET),
    )
    assert chosen == {"C4": 0.0}


def test_a_fold_uses_each_systems_chosen_k(monkeypatch: pytest.MonkeyPatch) -> None:
    settings, d, columns = _inputs("C4")
    off, _ = returning.fold("C4", TARGET, settings, HISTORY, d, columns, TABLE, off=True)
    monkeypatch.setattr(returning, "choose_k", lambda *a: 4.0)
    on, chosen = returning.fold("C4", TARGET, settings, HISTORY, d, columns, TABLE)
    assert chosen == {"C4": 4.0}
    keep = (HISTORY["season"] <= TARGET).to_numpy()
    facts = d[keep][list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    rows = [common.game_rows(HISTORY[keep], out, facts, TARGET) for out in (off, on)]
    assert np.abs(rows[0]["margin_point"] - rows[1]["margin_point"]).max() > 1e-3


def test_the_run_may_write_only_under_its_two_folders(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(common, "OUT", tmp_path / "out")
    elsewhere = tmp_path / "elsewhere.txt"
    monkeypatch.setattr(common, "run_idea", lambda *a: elsewhere.write_text("x"))
    with pytest.raises(PermissionError, match="write outside"):
        returning.main([])
    assert not elsewhere.exists()


# ---- the comparison and the run -----------------------------------------------------------------------------


def test_interval_is_v1s_bootstrap_at_95_and_wider_at_99() -> None:
    rng = np.random.default_rng(1)
    values, days = rng.normal(0, 1, 300), np.repeat(np.arange(60), 5)
    assert returning.interval(values, days, 0.95) == pytest.approx(evaluate._day_bootstrap(values, days))
    low, high = returning.interval(values, days, 0.99)
    narrow = returning.interval(values, days, 0.95)
    assert low < narrow[0] and high > narrow[1]


def _table_rows(monkeypatch: pytest.MonkeyPatch, gain_early: float, gain_late: float):
    monkeypatch.setattr(compare, "GAMES_PER_SEASON", dict.fromkeys(fit.CHOOSE_SEASONS, 40))
    rows = []
    for season in fit.CHOOSE_SEASONS:
        for i in range(40):
            rows.append(
                {
                    "event_id": f"{season}-{i:02d}",
                    "date_et": f"{season - 1}-11-{i // 2 + 1:02d}",
                    "season": season,
                    "log_pmf": -8.0,
                    "margin_point": 3.0,
                    "total_point": 220.0,
                    "p_home": 0.6,
                    "margin": 5,
                    "total": 221,
                }
            )
    v1 = pd.DataFrame(rows)
    early = np.arange(len(v1)) % 40 < 10
    new = v1.assign(first15=early, log_pmf=v1["log_pmf"] + np.where(early, gain_early, gain_late))
    return new.iloc[::-1], v1


def test_extra_bar_is_the_gain_on_first_15_games_only(monkeypatch: pytest.MonkeyPatch) -> None:
    result = returning.compare_rows(*_table_rows(monkeypatch, -0.001, 0.01))
    assert result["extra_bar"]["games"] == 30
    assert result["extra_bar"]["gain"] == pytest.approx(-0.001)
    assert not result["checks"]["extra_bar"] and result["verdict"] == "not adopted"
    good = returning.compare_rows(*_table_rows(monkeypatch, 0.01, 0.001))
    assert good["idea"] == 5 and all(good["checks"].values())
    assert good["verdict"] == "PASS (candidate only)"
    low, high = good["log_likelihood_gain_99%"]
    assert 0 < low <= good["difference"]["log_likelihood"]["difference"] <= high


def test_compare_needs_the_first15_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    new, v1 = _table_rows(monkeypatch, 0.01, 0.01)
    with pytest.raises(ValueError, match="first15"):
        returning.compare_rows(new.drop(columns="first15"), v1)


def test_one_run_end_to_end_and_no_second(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    seasons = (2020, 2021)
    settings, d, columns = _inputs("C4")
    facts = d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    theirs = []
    for target in seasons:
        keep = (HISTORY["season"] <= target).to_numpy()
        parts = {"C4": common.walk("C4", settings["C4"], HISTORY[keep], d[keep], columns)}
        out = fit._finish(common.fold_job("C4", target, parts, HISTORY[keep], d[keep], columns))
        theirs.append(common.game_rows(HISTORY[keep], out, facts[keep], target))
    v1_rows = pd.concat(theirs, ignore_index=True)
    (tmp_path / "v1").mkdir()
    v1_path = tmp_path / "v1" / "choose_rows_C4.csv.gz"
    v1_rows.to_csv(v1_path, index=False)
    locked = common.Locked(
        "C4",
        HISTORY,
        d,
        columns,
        {t: settings for t in seasons},
        pd.read_csv(v1_path, dtype={"event_id": str}),
    )
    monkeypatch.setattr(fit, "OUT", v1_path.parent)
    monkeypatch.setattr(fit, "CHOOSE_SEASONS", seasons)
    monkeypatch.setattr(common, "OUT", tmp_path / "out")
    monkeypatch.setattr(compare, "V1_ROWS_SHA256", hashlib.sha256(v1_path.read_bytes()).hexdigest())
    monkeypatch.setattr(
        compare, "GAMES_PER_SEASON", {s: int((v1_rows["season"] == s).sum()) for s in seasons}
    )
    monkeypatch.setattr(common, "load_locked", lambda: locked)
    monkeypatch.setattr(inputs, "load_games", lambda through=None: BOXES)
    monkeypatch.setattr(inputs, "injury_reports", lambda as_of=None: inputs.Reports([]))

    returning.main([])

    written = tmp_path / "out"
    chosen = json.loads((written / "chosen_idea5.json").read_text(encoding="utf-8"))
    assert set(chosen["chosen"]) == {"2020", "2021"}
    assert "returning.py" in chosen["sha256"] and "RULES_V2_RETURNING.md" in chosen["sha256"]
    rows = pd.read_csv(written / "rows_idea5.csv.gz", dtype={"event_id": str})
    assert len(rows) == len(v1_rows) and rows["first15"].dtype == bool
    assert json.loads((written / "compare_idea5.json").read_text(encoding="utf-8"))["idea"] == 5
    with pytest.raises(SystemExit, match="one run"):
        returning.main([])
    with pytest.raises(SystemExit, match="has been compared"):
        returning.main(["compare"])
