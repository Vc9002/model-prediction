"""Idea 1 on a synthetic league: off is v1, nothing reads later games or late reports."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from model_prediction.features.nba_player_ratings import (
    N_STATS,
    BoxPrior,
    GameBox,
    InjuryReportIndex,
    MinutesModel,
    PlayerLine,
    fit_play_table,
)
from scripts.nba_research.pure_prob_v1 import inputs, player_refit, shot_form
from scripts.nba_research.pure_prob_v2 import availability as av
from scripts.nba_research.pure_prob_v2 import common, compare

TEAMS = ("Aces", "Bears", "Cubs", "Dogs")
FIRST_DAY = date(2022, 10, 20)
# the paths the real run uses, read before any test moves them
REAL_PATHS = (common.OUT, av.STARTED_PATH, av.BRIER_PATH)
MODEL = av.SeasonModel(
    listed=(0.3, -0.8, -0.4, 0.1, 1.0),
    unlisted=(0.1, -0.9, -0.3, 0.0),
    unknown=(0.1, -0.7, -0.2, 0.0),
    return_missed=3,
    return_factor=0.7,
)


@pytest.fixture(autouse=True)
def _no_blackout(monkeypatch, tmp_path):
    monkeypatch.setattr(player_refit.pf, "_blackout_guard", lambda: None)
    # no test may touch the files that record the one real run
    monkeypatch.setattr(common, "OUT", tmp_path / "out")
    monkeypatch.setattr(av, "BRIER_PATH", tmp_path / "out" / "brier.json")
    monkeypatch.setattr(av, "STARTED_PATH", tmp_path / "out" / "started")
    monkeypatch.setattr(av, "_claimed", False)
    # nor any real cache: the v1 read rebuilds from those folders
    for module in (av, player_refit, common):
        monkeypatch.setattr(module, "CACHE_DIR", tmp_path / "cache" / module.__name__.rsplit(".", 1)[-1])
    for name in ("CACHE", "SETTINGS"):
        monkeypatch.setattr(shot_form, name, tmp_path / "cache" / f"shot_{name}")
    monkeypatch.setattr(inputs, "CACHE", tmp_path / "cache" / "inputs")


def _name(team: str, i: int) -> str:
    return f"{team} Player{chr(65 + i)}"


def _league(seasons: tuple[int, ...] = (2023,), days: int = 40, seed: int = 7) -> list[GameBox]:
    rng = np.random.default_rng(seed)
    games: list[GameBox] = []
    for season in seasons:
        first = date(season - 1, 10, 20)
        for n in range(days):
            day = first + timedelta(days=n)
            pairs = ((0, 1), (2, 3)) if n % 2 == 0 else ((0, 2), (1, 3))
            for home, away in pairs:
                lines = []
                for side, team in ((True, TEAMS[home]), (False, TEAMS[away])):
                    for i in range(11):
                        # the last three sit out often, so returns and missed runs happen
                        out = rng.random() < (0.4 if i >= 8 else 0.08)
                        minutes = 0.0 if out else float(rng.uniform(10, 34))
                        stats = tuple(float(x) for x in rng.poisson(3.0, N_STATS))
                        lines.append(PlayerLine(f"{team}{i}", _name(team, i), side, minutes, i < 5, stats))
                score = (int(rng.integers(95, 130)), int(rng.integers(95, 130)))
                games.append(
                    GameBox(
                        f"{season}-{n:03d}-{home}{away}",
                        day.isoformat(),
                        f"{day.isoformat()}T23:00:00Z",
                        season,
                        "regular-season",
                        str(home),
                        str(away),
                        TEAMS[home],
                        TEAMS[away],
                        *score,
                        tuple(lines),
                    )
                )
    return games


def _reports(games: list[GameBox], published: str = "T20:00:00Z", status: str = "Questionable"):
    """Each team lists two of its often-absent players, one Questionable and one Out."""
    rows: dict[str, dict] = {}
    for game in games:
        row = rows.setdefault(game.date, {"game_date": game.date, "reports": [[None, []]], "teams": {}})
        stamp = f"{game.date}{published}"
        row["reports"][0][0] = stamp
        row["reports"][0][1].append(f"{game.away_name}@{game.home_name}")
        for team in (game.home_name, game.away_name):
            row["teams"][team] = [[stamp, [[_name(team, 9), status], [_name(team, 10), "Out"]]]]
    return InjuryReportIndex(rows.values())


def _fits() -> player_refit.Fits:
    table = {f"{s}|*": p for s, p in (("unknown", 0.8), ("unlisted", 0.9), ("out", 0.02))}
    table |= {f"{s}|*": p for s, p in (("questionable", 0.5), ("probable", 0.85), ("doubtful", 0.1))}
    rng = np.random.default_rng(1)
    prior = BoxPrior(
        tuple(rng.normal(0, 0.3, N_STATS)), tuple(rng.normal(0, 0.3, N_STATS)), 2.0, 0.0, (3.0,) * N_STATS
    )
    priors = {player_refit.MARGIN_H: prior, player_refit.TOTAL_H: prior}
    return player_refit.Fits(MinutesModel(-0.004, 0.006, table), priors)


def _rows(games, injuries, model) -> pd.DataFrame:
    return pd.DataFrame(av.walk_rows(games, {2023}, _fits(), injuries, model))


def _flip(game: GameBox, player_id: str) -> GameBox:
    players = tuple(
        replace(p, minutes=0.0 if p.minutes else 25.0) if p.player_id == player_id else p
        for p in game.players
    )
    return replace(game, players=players)


def test_off_is_v1_exactly():
    games = _league()
    injuries = _reports(games)
    ours = _rows(games, injuries, av.OFF)
    theirs = pd.DataFrame(player_refit.walk_seasons(games, {2023}, _fits(), injuries))
    assert ours["injury_known"].sum() > 20
    pd.testing.assert_frame_equal(ours, theirs, check_exact=True)


def test_model_moves_the_rows():
    games = _league()
    injuries = _reports(games)
    moved = _rows(games, injuries, MODEL)
    off = _rows(games, injuries, av.OFF)
    known = off["injury_known"]
    assert not np.allclose(moved.loc[known, "S_home"], off.loc[known, "S_home"])
    assert not np.allclose(moved.loc[known, "S_home_exavail"], off.loc[known, "S_home_exavail"])


def test_later_games_and_reports_change_nothing_earlier():
    games = _league()
    cut = games[50].date
    changed = [
        _flip(replace(g, home_score=g.home_score + 9), f"{g.home_name}9") if g.date > cut else g
        for g in games
    ]
    before = _rows(games, _reports(games), MODEL)
    later = _reports([g for g in games if g.date <= cut] + [g for g in changed if g.date > cut])
    after = _rows(changed, later, MODEL)
    keep = sum(g.date <= cut for g in games)
    pd.testing.assert_frame_equal(before.iloc[:keep], after.iloc[:keep], check_exact=True)
    seen = av.collect(games, _fits(), _reports(games), "2022-10-01")
    seen_after = av.collect(changed, _fits(), later, "2022-10-01")
    pd.testing.assert_frame_equal(
        seen[seen["date"] <= cut].drop(columns=["played", "actual"]).query("date < @cut"),
        seen_after[seen_after["date"] <= cut].drop(columns=["played", "actual"]).query("date < @cut"),
        check_exact=True,
    )


def test_who_played_counts_from_the_next_game_only():
    games = _league()
    at = 40
    player = f"{games[at].home_name}9"
    changed = [_flip(g, player) if i == at else g for i, g in enumerate(games)]
    injuries = _reports(games)
    before, after = _rows(games, injuries, MODEL), _rows(changed, injuries, MODEL)
    keep = sum(g.date <= games[at].date for g in games)
    pd.testing.assert_frame_equal(before.iloc[:keep], after.iloc[:keep], check_exact=True)
    assert not np.allclose(before.iloc[keep:]["S_home"], after.iloc[keep:]["S_home"], equal_nan=True)


def test_a_report_after_tip_minus_60_is_not_read():
    games = _league()
    late = _rows(games, _reports(games, published="T22:01:00Z"), MODEL)
    assert not late["injury_known"].any()
    assert _rows(games, _reports(games, published="T22:00:00Z"), MODEL)["injury_known"].any()


def test_collector_reproduces_the_v1_play_table(tmp_path, monkeypatch):
    games = _league(seasons=(2019, 2020))
    injuries = _reports(games)
    monkeypatch.setattr(player_refit.pf, "_injuries", lambda: injuries)
    fits = player_refit.fit_season(games, 2021, tmp_path)
    seen = av.collect(games, fits, injuries, player_refit.pf.MODEL_START)
    table = fit_play_table(seen[["status", "bucket", "played"]].itertuples(index=False, name=None))
    assert table == dict(fits.minutes.p_play)


def test_missed_counts_box_games_only():
    games = _league(days=12)
    state = av.AvailabilityState(av.RatingParams(365.0), None, _fits().minutes, fringe_rates=(1.0,) * N_STATS)
    target = "Aces0"
    for n, (day, day_games) in enumerate(av.by_date(games)):
        state.begin_day(day, solve=False)
        if n >= 9:
            day_games = [_flip(g, target) if _played(g, target) else g for g in day_games]
        if n == 10:
            day_games = [replace(g, players=None) for g in day_games]
        if n == 8:
            day_games = [_flip(g, target) if _played(g, target) is False else g for g in day_games]
        state.add_games(day_games)
    # played day 8, sat days 9 and 11; day 10 has no box and counts neither way
    assert av.games_missed(state, "0", target, 2023) == 2


def _played(game: GameBox, player_id: str) -> bool | None:
    return next((p.played for p in game.players or () if p.player_id == player_id), None)


def _observations(n: int, effect: float, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    b2b = rng.integers(0, 2, n).astype(float)
    played = rng.random(n) < np.clip(0.8 - effect * b2b, 0.01, 0.99)
    return pd.DataFrame(
        {
            "date": [(FIRST_DAY + timedelta(days=i // 100)).isoformat() for i in range(n)],
            "season": 2023,
            "status": "unknown",
            "bucket": "full",
            "played": played,
            "missed": 0,
            "b2b": b2b,
            "record": 0.0,
            "usual": 25.0,
            "actual": 25.0,
        }
    )


def test_the_grid_takes_a_real_effect_and_stays_off_without_data():
    minutes = _fits().minutes
    model, labels = av.choose(_observations(6000, 0.4), minutes)
    assert model.unknown is not None and model.unknown[2] < -1.0
    assert labels["listed"] == labels["unlisted"] == "off"
    assert model.return_missed is None
    assert av.choose(_observations(av.MIN_PLAY_OBS - 1, 0.4), minutes)[0] == av.OFF


def test_returns_get_fewer_minutes_only_when_earlier_returns_did():
    obs = _observations(1000, 0.0).assign(missed=4, played=True, actual=18.0)
    n, factor = av.choose_return(obs)
    assert n == 3 and factor == pytest.approx((18.0 * 1000 + 20) / (25.0 * 1000 + 20))
    assert av.choose_return(obs.assign(actual=30.0)) == (None, 1.0)
    # scored on later dates: a cut that held only in the fitted ones is off
    faded = obs.assign(actual=np.where(av._split(obs["date"].to_numpy(dtype=str)), 18.0, 30.0))
    assert av.choose_return(faded) == (None, 1.0)


def test_listed_brier_keeps_out_at_the_table_value():
    obs = _observations(10, 0.0).assign(status="out", played=False)
    found = av.listed_brier(obs, _fits().minutes, MODEL)
    assert found == {"n": 10, "v1": pytest.approx(0.0004), "new": pytest.approx(0.0004)}


def test_build_is_v1_when_off_and_picks_each_model_from_earlier_seasons(tmp_path, monkeypatch):
    source = _league(seasons=(2022, 2023, 2024))
    games = [g for g in source if g.season_year >= 2023]
    injuries = _reports(source)
    monkeypatch.setattr(player_refit.pf, "_injuries", lambda: injuries)
    monkeypatch.setattr(av, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(av, "MIN_PLAY_OBS", 100)
    monkeypatch.setattr(av, "MIN_RETURN_OBS", 20)

    def built(box, off=False):
        rows_of = [g for g in box if g.season_year >= 2023]
        return av.build(rows_of, box, injuries, off, guard=lambda: None)

    off = built(source, off=True)
    theirs = [
        row
        for season in (2023, 2024)
        for row in player_refit.walk_seasons(
            games, {season}, player_refit.fit_season(source, season, tmp_path), injuries
        )
    ]
    pd.testing.assert_frame_equal(off.rows, pd.DataFrame(theirs, columns=off.rows.columns), check_exact=True)
    assert off.brier == {}

    on = built(source)
    assert set(on.brier) == {"2023", "2024"}
    # each season's Brier counts that season's listed players only
    fits = player_refit.fit_season(source, 2024, tmp_path)
    seen = av.collect([g for g in source if g.season_year <= 2024], fits, injuries, "2021-10-01")
    listed = seen[~seen["status"].isin(("unknown", "unlisted"))]
    assert {s: v["n"] for s, v in on.brier.items()} == {
        str(s): int((listed["season"] == s).sum()) for s in (2023, 2024)
    }
    assert any(label != "off" for label in on.seasons["2024"]["chosen"].values())
    changed = built([_flip(g, f"{g.home_name}9") if g.season_year == 2024 else g for g in source])
    assert changed.seasons == on.seasons
    keep = sum(g.season_year == 2023 for g in games)
    pd.testing.assert_frame_equal(on.rows.iloc[:keep], changed.rows.iloc[:keep], check_exact=True)


@pytest.mark.parametrize(
    "model",
    [
        av.SeasonModel(return_missed=3, return_factor=0.7),
        av.SeasonModel(listed=(0.0, 0.0, -1.0, 0.0), unlisted=(0.0, 0.0, -1.0, 0.0)),
        av.SeasonModel(listed=(0.0, 0.0, 0.0, 0.0, 2.0)),
    ],
    ids=["return", "back-to-back", "own-record"],
)
def test_each_term_alone_moves_the_rows(model):
    games = _league()
    injuries = _reports(games)
    moved, off = _rows(games, injuries, model), _rows(games, injuries, av.OFF)
    known = off["injury_known"]
    assert not np.allclose(moved.loc[known, "S_home"], off.loc[known, "S_home"])


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def test_expected_minutes_use_each_term(monkeypatch):
    state = av.AvailabilityState(av.RatingParams(365.0), None, _fits().minutes, fringe_rates=(1.0,) * N_STATS)
    state.record = SimpleNamespace(term=lambda player_id: 0.5)
    state.model = MODEL
    missed = {"n": 0}
    monkeypatch.setattr(av, "games_missed", lambda *args: missed["n"])
    player = SimpleNamespace(player_id="p", bucket="full", mpg=30.0)

    def expected(status: str, b2b: bool, n: int) -> float:
        missed["n"] = n
        return state._expected("0", 2023, player, status, b2b)

    def by_hand(base: float, w: tuple[float, ...], b2b: int, n: int, record: float) -> float:
        gap = math.log1p(n)
        z = math.log(base / (1 - base)) + w[0] + w[1] * gap + w[2] * b2b + w[3] * gap * b2b + record
        return _sigmoid(z) * 30.0 * (0.7 if n >= 3 else 1.0)

    assert expected("questionable", False, 0) == pytest.approx(by_hand(0.5, MODEL.listed, 0, 0, 0.5))
    assert expected("questionable", True, 0) == pytest.approx(by_hand(0.5, MODEL.listed, 1, 0, 0.5))
    assert expected("questionable", True, 4) == pytest.approx(by_hand(0.5, MODEL.listed, 1, 4, 0.5))
    assert expected("probable", True, 4) == pytest.approx(by_hand(0.85, MODEL.listed, 1, 4, 0.0))
    assert expected("unlisted", True, 4) == pytest.approx(by_hand(0.9, MODEL.unlisted, 1, 4, 0.0))
    assert expected("out", True, 4) == pytest.approx(0.02 * 30.0 * 0.7)


def test_a_tie_stays_off_and_takes_the_first_ridge(monkeypatch):
    obs, minutes = _observations(6000, 0.4), _fits().minutes
    with monkeypatch.context() as patched:
        patched.setattr(av, "adjusted", lambda base, weights, x: base.copy())
        assert av.choose_play(obs, minutes, "unknown") == (None, "off")
    monkeypatch.setattr(av, "fit_weights", lambda x, base, played, ridge: (0.0, 0.0, -1.0, 0.0))
    assert av.choose_play(obs, minutes, "unknown")[1] == "ridge 1"


def _two_periods(late_effect: float) -> tuple[pd.DataFrame, np.ndarray]:
    """A back-to-back effect of 0.4 in the fitted dates and ``late_effect`` in the scored ones."""
    obs = _observations(6000, 0.4)
    early = av._split(obs["date"].to_numpy(dtype=str))
    other = _observations(6000, late_effect, seed=11)
    obs.loc[~early, ["played", "b2b"]] = other.loc[~early, ["played", "b2b"]]
    return obs, early


def test_a_setting_is_scored_on_later_dates_than_it_was_fitted_on():
    obs, _ = _two_periods(-0.15)
    assert av.choose_play(obs, _fits().minutes, "unknown") == (None, "off")


def test_the_chosen_setting_is_refitted_on_every_past_row():
    obs, early = _two_periods(0.2)
    minutes = _fits().minutes
    weights, label = av.choose_play(obs, minutes, "unknown")
    ridge = float(label.removeprefix("ridge "))
    base = av.base_rates(obs, minutes)
    x = av.features(*(obs[c].to_numpy(dtype=float) for c in ("missed", "b2b", "record")))[:, :4]
    played = obs["played"].to_numpy(dtype=float)
    assert weights == av.fit_weights(x, base, played, ridge)
    assert weights[2] != pytest.approx(
        av.fit_weights(x[early], base[early], played[early], ridge)[2], abs=0.01
    )


def test_listed_brier_scores_the_new_chance_on_listed_players_only():
    obs = _observations(5, 0.0).assign(
        status=["questionable", "out", "unknown", "unlisted", "probable"],
        played=[True, False, False, False, True],
        missed=[4, 2, 9, 9, 0],
        b2b=[1.0, 1.0, 1.0, 1.0, 0.0],
        record=[0.5, 0.0, 0.0, 0.0, 0.0],
    )
    w0, w1, w2, w3, w4 = MODEL.listed
    q = _sigmoid(w0 + w1 * math.log(5) + w2 + w3 * math.log(5) + w4 * 0.5)
    probable = _sigmoid(math.log(0.85 / 0.15) + w0)
    found = av.listed_brier(obs, _fits().minutes, MODEL)
    assert found["n"] == 3
    assert found["v1"] == pytest.approx((0.5**2 + 0.02**2 + 0.15**2) / 3)
    assert found["new"] == pytest.approx(((1 - q) ** 2 + 0.02**2 + (1 - probable) ** 2) / 3)


def _stub_fold(monkeypatch, on_prepare):
    """``fold`` with the data and filter replaced; ``on_prepare`` runs where the rows would be built."""
    refit = av.Refit(pd.DataFrame(), {}, {"2023": {"n": 3, "v1": 0.1, "new": 0.2}})
    frame = pd.DataFrame({"season": [2023]})
    d = pd.DataFrame({c: [0.0] for c in av.ce.WIDTH_COLUMNS})

    def prepared(locked, off):
        on_prepare(off)
        return frame, d, refit

    monkeypatch.setattr(av, "_prepared", prepared)
    monkeypatch.setattr(av.common, "guard", lambda: None)
    monkeypatch.setattr(av.md, "system_names", lambda candidate: ())
    monkeypatch.setattr(av.common, "fold_job", lambda *args: None)
    monkeypatch.setattr(av.fit, "_finish", lambda job: {"shape": pd.Series(dtype=float)})
    monkeypatch.setattr(av.common, "game_rows", lambda *args: pd.DataFrame())
    return SimpleNamespace(candidate="C1", settings={}, columns=None), refit


def test_the_run_is_marked_before_the_idea_is_computed_and_the_brier_file_written(monkeypatch):
    seen = []
    locked, refit = _stub_fold(
        monkeypatch, lambda off: seen.append((off, av.STARTED_PATH.exists(), av.BRIER_PATH.exists()))
    )
    av.fold(locked, 2023, True)
    assert not av.STARTED_PATH.exists() and not av.BRIER_PATH.exists()
    av.fold(locked, 2023, False)
    assert seen[-1] == (False, True, False)
    assert json.loads(av.BRIER_PATH.read_text(encoding="utf-8")) == refit.brier
    av.fold(locked, 2024, False)  # the same run's next fold


@pytest.mark.parametrize("left", ["STARTED_PATH", "BRIER_PATH"])
def test_a_second_run_is_refused_after_a_crash(monkeypatch, left):
    def crash(off):
        raise MemoryError

    ran = []
    locked, _ = _stub_fold(monkeypatch, crash)
    monkeypatch.setattr(av.common, "run_idea", lambda *args: ran.append(args))
    monkeypatch.setattr(av.common, "be_polite", lambda: None)
    monkeypatch.setattr("sys.argv", ["availability", "--run"])
    if left == "STARTED_PATH":
        with pytest.raises(MemoryError):
            av.fold(locked, 2023, False)  # the first run dies while building
        assert av.STARTED_PATH.exists()
    else:
        av.BRIER_PATH.parent.mkdir(parents=True)
        av.BRIER_PATH.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(av, "_claimed", False)  # a new process
    with pytest.raises(SystemExit):
        av.fold(locked, 2023, False)  # refused before the rows are built, or it would raise MemoryError
    with pytest.raises(SystemExit):
        av.main()
    assert not ran


def test_the_marker_and_brier_file_are_in_the_output_folder():
    out, marker, brier = REAL_PATHS
    assert marker.parent == brier.parent == out


def test_the_whole_run_writes_inside_the_guard_and_compare_reads_its_brier_file(monkeypatch, tmp_path):
    source = _league(seasons=(2022, 2023, 2024, 2025))
    games = [g for g in source if g.season_year >= 2023]
    injuries = _reports(source)
    monkeypatch.setattr(player_refit.pf, "_injuries", lambda: injuries)
    monkeypatch.setattr(av, "MIN_PLAY_OBS", 100)
    monkeypatch.setattr(av, "MIN_RETURN_OBS", 20)
    locked, _ = _stub_fold(monkeypatch, lambda off: None)
    stub, built = av._prepared, {}
    outside = tmp_path / "elsewhere"

    def prepared(locked, off):
        with pytest.raises(PermissionError):
            outside.write_text("x", encoding="utf-8")
        if off not in built:
            built[off] = av.build(games, source, injuries, off, guard=lambda: None)
        frame, d, _ = stub(locked, off)
        return frame, d, built[off]

    locked.settings = {target: {} for target in av.fit.CHOOSE_SEASONS}
    locked.rows = None
    monkeypatch.setattr(av, "_prepared", prepared)
    monkeypatch.setattr(av.common, "load_locked", lambda: locked)
    monkeypatch.setattr(av.common, "require_reproduced", lambda *args: None)
    monkeypatch.setattr(av.common, "game_rows", lambda *args: pd.DataFrame({"event_id": ["x"]}))
    monkeypatch.setattr(av.common, "be_polite", lambda: None)
    monkeypatch.setattr("sys.argv", ["availability", "--run"])
    av.main()  # the real run_idea, fold, build, season fits and marker

    assert not outside.exists()
    assert (av.CACHE_DIR / "fits_2023" / "key.txt").exists()
    assert av.STARTED_PATH.exists()
    assert (common.OUT / "rows_idea1.csv.gz").exists()
    listed = json.loads(av.BRIER_PATH.read_text(encoding="utf-8"))
    verdict = compare.listed_bar(listed)
    assert {s: verdict[s] for s in listed} == listed == built[False].brier
    assert all(listed[str(s)]["n"] > 0 for s in av.fit.CHOOSE_SEASONS)


def test_compare_refuses_a_season_without_listed_players():
    obs = _observations(10, 0.0).assign(status="unlisted")
    empty = av.listed_brier(obs, _fits().minutes, MODEL)
    assert empty["n"] == 0
    listed = {str(s): {"n": 3, "v1": 0.2, "new": 0.1} for s in av.fit.CHOOSE_SEASONS}
    listed["2024"] = empty
    with pytest.raises(ValueError, match="2024"):
        compare.listed_bar(json.loads(json.dumps(listed)))
