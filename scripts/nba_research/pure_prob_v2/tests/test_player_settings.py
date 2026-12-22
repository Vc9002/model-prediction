"""Idea 7 on a synthetic league: off is v1, the choice reads earlier seasons only, one run."""

from __future__ import annotations

import contextlib
import math
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from model_prediction.features.nba_player_ratings import (
    BoxPrior,
    GameBox,
    InjuryReportIndex,
    MinutesModel,
    PlayerLine,
)
from scripts.nba_research.pure_prob_v1 import inputs, player_refit, shot_form
from scripts.nba_research.pure_prob_v2 import common
from scripts.nba_research.pure_prob_v2 import player_settings as ps

TEAMS = ("Aces", "Bears", "Cubs", "Dogs")
SEASONS = (2017, 2018, 2019, 2020, 2021)
# pts fg3m fga fta ast tov oreb dreb stl blk pf: enough shots for a game to have over 50 possessions
MEANS = (9.0, 1.0, 8.0, 2.0, 2.0, 1.3, 1.0, 3.0, 0.7, 0.4, 1.8)
# the paths the real run uses, read before any test moves them
REAL_PATHS = (common.OUT, ps.STARTED_PATH, ps.ROWS_PATH)
REAL_CACHES = (ps.CACHE_DIR, common.CACHE_DIR, player_refit.CACHE_DIR)


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    monkeypatch.setattr(player_refit.pf, "_blackout_guard", lambda: None)
    monkeypatch.setattr(player_refit.pf, "_injuries", lambda: None)
    # no test may touch the files that record the one real run, or any real cache
    monkeypatch.setattr(common, "OUT", tmp_path / "out")
    for name, file in (("STARTED_PATH", "started"), ("ROWS_PATH", "rows.gz"), ("COMPARISON_PATH", "c.json")):
        monkeypatch.setattr(ps, name, tmp_path / "out" / file)
    monkeypatch.setattr(ps, "_claimed", False)
    monkeypatch.setattr(ps, "_waited", 0)
    monkeypatch.setattr(ps.time, "sleep", lambda _s: pytest.fail("a test may not really wait"))
    for module in (ps, player_refit, common):
        monkeypatch.setattr(module, "CACHE_DIR", tmp_path / "cache" / module.__name__.rsplit(".", 1)[-1])
    for name in ("CACHE", "SETTINGS"):
        monkeypatch.setattr(shot_form, name, tmp_path / "cache" / f"shot_{name}")
    monkeypatch.setattr(inputs, "CACHE", tmp_path / "cache" / "inputs")


def _name(team: str, i: int) -> str:
    return f"{team} Player{chr(65 + i)}"


def _league(seasons: tuple[int, ...] = SEASONS, days: int = 20, seed: int = 7) -> list[GameBox]:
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
                        out = rng.random() < (0.4 if i >= 8 else 0.08)
                        minutes = 0.0 if out else float(rng.uniform(10, 34))
                        stats = tuple(float(x) for x in rng.poisson(MEANS))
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


def _reports(games: list[GameBox]) -> InjuryReportIndex:
    rows: dict[str, dict] = {}
    for game in games:
        row = rows.setdefault(game.date, {"game_date": game.date, "reports": [[None, []]], "teams": {}})
        stamp = f"{game.date}T20:00:00Z"
        row["reports"][0][0] = stamp
        row["reports"][0][1].append(f"{game.away_name}@{game.home_name}")
        for team in (game.home_name, game.away_name):
            row["teams"][team] = [[stamp, [[_name(team, 9), "Questionable"], [_name(team, 10), "Out"]]]]
    return InjuryReportIndex(rows.values())


def _fits() -> player_refit.Fits:
    table = {f"{s}|*": p for s, p in (("unknown", 0.8), ("unlisted", 0.9), ("out", 0.02))}
    table |= {f"{s}|*": p for s, p in (("questionable", 0.5), ("probable", 0.85), ("doubtful", 0.1))}
    rng = np.random.default_rng(1)

    def prior() -> BoxPrior:
        gamma, delta = (tuple(rng.normal(0, 0.3, len(MEANS))) for _ in range(2))
        return BoxPrior(gamma, delta, 2.0, 0.0, (3.0,) * len(MEANS))

    priors = {player_refit.MARGIN_H: prior(), player_refit.TOTAL_H: prior()}
    return player_refit.Fits(MinutesModel(-0.004, 0.006, table), priors)


def _off(fits: player_refit.Fits) -> dict:
    return {m: (s, fits.priors[s.half_life]) for m, s in ps.OFF.items()}


def _walk(games, season, chosen, injuries) -> pd.DataFrame:
    return pd.DataFrame(ps.walk_season(games, season, _fits().minutes, chosen, injuries))


def _later_scores(games: list[GameBox], season: int) -> list[GameBox]:
    """Every result from `season` on is turned round."""
    return [
        replace(g, home_score=g.away_score + 30, away_score=g.home_score) if g.season_year >= season else g
        for g in games
    ]


def test_off_walk_is_v1_exactly():
    games = _league((2019,), days=40)
    injuries = _reports(games)
    ours = _walk(games, 2019, _off(_fits()), injuries)
    theirs = pd.DataFrame(player_refit.walk_seasons(games, {2019}, _fits(), injuries))
    assert ours["injury_known"].sum() > 20
    pd.testing.assert_frame_equal(ours, theirs, check_exact=True)


@pytest.mark.parametrize("change", [{"half_life": 120.0}, {"ridge": 3.0}, {"prior_minutes": 500.0}])
def test_each_setting_moves_the_rows(change):
    games = _league((2019,), days=40)
    off = _off(_fits())
    moved = {m: (s._replace(**change), prior) for m, (s, prior) in off.items()}
    before, after = _walk(games, 2019, off, None), _walk(games, 2019, moved, None)
    for column in ("S_home", "U_home"):
        assert not np.allclose(before[column].dropna(), after[column].dropna())


def test_off_table_is_v1s_refit(tmp_path):
    games = _league()
    injuries = _reports(games)
    ours, settings = ps.build(games, games, injuries, True, tmp_path / "mine", guard=lambda: None)
    theirs = player_refit.build_refit(
        games[-1].date, games=games, injuries=injuries, fit_source=games, cache_dir=tmp_path / "v1"
    )
    pd.testing.assert_frame_equal(ours, theirs, check_exact=True)
    assert settings["2021"]["total"] == {"half_life": 365.0, "ridge": "30.0", "prior_minutes": 250.0}


def test_grid_fit_at_250_is_v1s_prior_and_other_minutes_are_not(tmp_path):
    games = _league()
    fits = player_refit.fit_season(games, 2020, tmp_path / "v1")
    past = player_refit.fit_games(games, 2020)
    minutes = tmp_path / "v1" / "fits_2020" / "minutes.json"
    with common.writes_only_under(tmp_path / "a") as written:  # the run's write stop must let the grid by
        table, priors = ps.score_grid(past, minutes, tmp_path / "a", 250.0)
    assert written
    for h in (player_refit.MARGIN_H, player_refit.TOTAL_H):
        assert priors[h] == fits.priors[h]
    other_table, other = ps.score_grid(past, minutes, tmp_path / "b", 500.0)
    assert other[365.0].gamma != priors[365.0].gamma
    assert [r["rmse_margin"] for r in other_table] != [r["rmse_margin"] for r in table]
    assert len(table) == len(ps.pf.HALF_LIVES) * len(ps.pf.RIDGES)
    assert ps.pf.RatingParams is player_refit.RatingParams  # the redirect is undone


def _table(scores: dict[ps.Setting, float]) -> list[dict]:
    return [
        {
            "half_life_days": s.half_life,
            "ridge": str(s.ridge),
            "prior_minutes": s.prior_minutes,
            "rmse_margin": v,
            "rmse_efficiency": v,
        }
        for s, v in scores.items()
    ]


def test_pick_ties_go_to_off_then_to_the_larger_ridge():
    off = ps.OFF["margin"]
    low, high, inf = (ps.Setting(120.0, r, 250.0) for r in (3.0, 100.0, math.inf))
    assert ps.pick(_table({low: 5.0, off: 5.0 + 4e-7}), "margin") == off
    assert ps.pick(_table({off: 5.1, low: 5.0, high: 5.0}), "margin") == high
    assert ps.pick(_table({off: 5.1, high: 5.0, inf: 5.0}), "margin") == inf
    assert ps.pick(_table({off: 5.1, low: 5.0}), "margin") == low
    with pytest.raises(ValueError):
        ps.pick(_table({off: math.nan}), "margin")


def test_seasons_without_a_scored_past_stay_off(monkeypatch, tmp_path):
    monkeypatch.setattr(ps, "score_grid", lambda *_a: pytest.fail("nothing may be scored"))
    fits = _fits()
    for season in (2018, 2019):
        assert ps.choose_season(_league(), season, fits, tmp_path, tmp_path) == _off(fits)


def test_a_moved_pick_reaches_the_season_with_its_own_prior(monkeypatch, tmp_path):
    want = {"margin": ps.Setting(120.0, 3.0, 500.0), "total": ps.Setting(730.0, 100.0, 125.0)}
    sentinel: dict[tuple[float, float], BoxPrior] = {}

    def fake(_past, _minutes, _folder, prior_minutes):
        priors = {h: replace(_fits().priors[365.0], hca=prior_minutes + h) for h in ps.pf.HALF_LIVES}
        sentinel.update({(prior_minutes, h): p for h, p in priors.items()})
        rows = _table({s: 9.0 for s in ps.OFF.values() if s.prior_minutes == prior_minutes})
        for market, s in want.items():
            if s.prior_minutes == prior_minutes:
                row = _table({s: 9.0})[0]
                row[ps.RMSE[market]] = 1.0
                rows.append(row)
        return rows, priors

    monkeypatch.setattr(ps, "score_grid", fake)
    fits = _fits()
    chosen = ps.choose_season(_league(), 2020, fits, tmp_path, tmp_path)
    for market, setting in want.items():
        assert chosen[market] == (setting, sentinel[setting.prior_minutes, setting.half_life])


def test_moved_picks_are_counted():
    off = {m: s.record() for m, s in ps.OFF.items()}
    moved = {**off, "total": ps.Setting(120.0, math.inf, 250.0).record()}
    assert ps.moved_from_off({"chosen": {"2025": {"settings": {"2020": off, "2021": moved}}}}) == 1


def test_no_start_that_would_meet_the_blackout():
    late = {(21, 59): False, (22, 0): True, (0, 20): True, (1, 20): True, (1, 21): False}
    for (hour, minute), expected in late.items():
        # December: ET is UTC-5
        assert ps.too_late(datetime(2026, 12, 22, (hour + 5) % 24, minute, tzinfo=UTC)) is expected


def test_the_choice_reads_earlier_seasons_only(tmp_path):
    games = _league()
    fits = player_refit.fit_season(games, 2020, tmp_path / "v1")
    before = ps.choose_season(games, 2020, fits, tmp_path / "v1", tmp_path / "w1")
    after = ps.choose_season(_later_scores(games, 2020), 2020, fits, tmp_path / "v1", tmp_path / "w2")
    assert before == after
    tables = [
        sorted(p.read_text(encoding="utf-8") for p in (tmp_path / w).rglob("cv.json")) for w in ("w1", "w2")
    ]
    assert tables[0] == tables[1] and len(tables[0]) == len(ps.PRIOR_MINUTES)


def test_the_choice_applies_to_its_season_and_later_results_change_no_earlier_row(tmp_path):
    games = _league()
    ours, settings = ps.build(games, games, None, False, tmp_path / "a", guard=lambda: None)
    changed = _later_scores(games, 2021)
    after, after_settings = ps.build(changed, changed, None, False, tmp_path / "b", guard=lambda: None)
    assert settings == after_settings
    off_record = {m: s.record() for m, s in ps.OFF.items()}
    assert settings["2021"] != off_record  # the synthetic league must move a pick, or this proves nothing
    # a game's own result and every later one are unseen by its row
    first = next(i for i, g in enumerate(games) if g.season_year == 2021 and g.date > f"{2020}-10-20")
    keep = sum(g.season_year >= 2018 for g in games[: first - 1])
    pd.testing.assert_frame_equal(ours.iloc[:keep], after.iloc[:keep], check_exact=True)
    off, _ = ps.build(games, games, None, True, tmp_path / "c", guard=lambda: None)
    before_choice = sum(g.season_year in (2018, 2019) for g in games)
    pd.testing.assert_frame_equal(ours.iloc[:before_choice], off.iloc[:before_choice], check_exact=True)
    moved = ours.iloc[-sum(g.season_year == 2021 for g in games) :]
    assert not moved.equals(off.iloc[-len(moved) :])


def test_one_run(monkeypatch):
    def crash(*_a):
        raise MemoryError

    monkeypatch.setattr(ps, "_prepared", crash)
    with pytest.raises(MemoryError):
        ps.fold(None, 2023, False)
    assert ps.STARTED_PATH.exists()
    monkeypatch.setattr(ps, "_claimed", False)  # a new process
    for again in (lambda: ps.fold(None, 2023, False), ps.run):
        with pytest.raises(SystemExit, match="idea 7 has started its one run"):
            again()


def test_off_folds_do_not_spend_the_run(monkeypatch):
    monkeypatch.setattr(ps, "_prepared", lambda *_a: (_ for _ in ()).throw(KeyError("stop")))
    with pytest.raises(KeyError):
        ps.fold(None, 2023, True)
    assert not ps.STARTED_PATH.exists()


def test_real_paths():
    out, started, rows = REAL_PATHS
    assert started == out / "started_idea7"
    assert rows == out / "rows_idea7.csv.gz"  # what run_idea writes and refuses


def _game_rows(shift: float) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    games = {2023: 1320, 2024: 1319, 2025: 1321}  # compare.check asks for the real season sizes
    n = sum(games.values())
    return pd.DataFrame(
        {
            "event_id": [f"{i:04d}" for i in range(n)],
            "date_et": [(date(2023, 1, 1) + timedelta(days=i // 10)).isoformat() for i in range(n)],
            "season": np.repeat(list(games), list(games.values())),
            "log_pmf": -7.7 + rng.normal(0, 0.1, n) + shift,
            "margin_point": 2.0,
            "total_point": 220.0,
            "p_home": 0.55,
            "margin": rng.integers(-20, 20, n),
            "total": rng.integers(190, 250, n),
        }
    )


def test_the_test_adopts_down_to_a_drop_of_0_002():
    v1 = _game_rows(0.0)
    for shift, verdict in ((0.001, "adopt"), (0.0, "adopt"), (-0.0019, "adopt"), (-0.0021, "not adopted")):
        new = v1.assign(log_pmf=v1["log_pmf"] + shift)
        result = ps.judge(new, v1)
        assert result["verdict"].startswith(verdict)
        assert result["log_likelihood_difference"] == pytest.approx(shift)
        assert result["interval_99"] == pytest.approx([shift, shift])
    with pytest.raises(ValueError):
        ps.judge(v1.iloc[1:], v1)


class _Machine:
    """Free memory read by read, and a clock that the waits move. 17:00 UTC is 12:00 ET."""

    def __init__(
        self, monkeypatch, free: list[float], start: datetime = datetime(2026, 12, 22, 17, tzinfo=UTC)
    ):
        self.free, self.now, self.slept = list(free), start, 0
        machine = self

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return machine.now

        monkeypatch.setattr(ps, "datetime", Clock)
        monkeypatch.setattr(ps.time, "sleep", self.sleep)
        monkeypatch.setattr(common, "free_ram_gb", self.read)

    def read(self) -> float:
        return self.free.pop(0) if len(self.free) > 1 else self.free[0]

    def sleep(self, seconds: float) -> None:
        self.slept += seconds
        self.now += timedelta(seconds=seconds)


def test_before_the_marker_low_memory_still_exits(monkeypatch):
    machine = _Machine(monkeypatch, [4.9, 20.0])
    with pytest.raises(SystemExit, match="GB of memory free"):
        ps.guard()
    assert machine.slept == 0


def test_after_the_marker_it_waits_for_memory(monkeypatch):
    machine = _Machine(monkeypatch, [4.0, 4.9, 5.0])
    monkeypatch.setattr(ps, "_claimed", True)
    ps.guard()
    assert machine.slept == 2 * ps.POLL_SECONDS


def test_the_waits_of_a_run_add_up_to_30_minutes_at_most(monkeypatch):
    machine = _Machine(monkeypatch, [4.0] * 40 + [9.0, 4.0])
    monkeypatch.setattr(ps, "_claimed", True)
    ps.guard()
    assert machine.slept == 40 * ps.POLL_SECONDS
    with pytest.raises(SystemExit, match="after 30 min of waiting"):
        ps.guard()
    assert machine.slept == 30 * 60


def test_no_waiting_into_the_night_window(monkeypatch):
    # 21:59 ET
    machine = _Machine(monkeypatch, [4.0], datetime(2026, 12, 23, 2, 59, tzinfo=UTC))
    monkeypatch.setattr(ps, "_claimed", True)
    with pytest.raises(SystemExit, match="22:00 to 01:20"):
        ps.guard()
    assert machine.slept == ps.POLL_SECONDS
    assert not ps.too_late(machine.now)


def test_eight_gb_to_start(monkeypatch):
    _Machine(monkeypatch, [7.9])
    monkeypatch.setattr(common, "run_idea", lambda *_a: pytest.fail("must not start"))
    with pytest.raises(SystemExit, match="8 GB needed to start"):
        ps.run()
    assert not ps.STARTED_PATH.exists()


def test_run_idea_gets_the_waiting_guard_and_its_own_cache(monkeypatch):
    machine = _Machine(monkeypatch, [8.0])
    monkeypatch.setattr(common, "be_polite", lambda: None)
    before, folders = common.guard, []

    @contextlib.contextmanager
    def stop(*given):
        folders.extend(given)
        yield set()

    def run_idea(_number, fold):
        assert common.guard is ps.guard
        monkeypatch.setattr(ps, "_claimed", True)
        machine.free = [4.0, 9.0]
        common.guard()  # what run_idea itself calls between folds

    monkeypatch.setattr(common, "writes_only_under", stop)
    monkeypatch.setattr(common, "run_idea", run_idea)
    ps.run()
    assert machine.slept == ps.POLL_SECONDS
    assert folders == [ps.CACHE_DIR, common.OUT]
    assert common.guard is before


def test_the_build_of_a_run_waits_and_uses_its_own_cache(monkeypatch):
    given = {}

    def build(*args, **kwargs):
        given.update(cache_dir=args[4], **kwargs)
        raise KeyError("stop")

    monkeypatch.setattr(ps, "build", build)
    monkeypatch.setattr(ps, "load_box_games", lambda *_a, **_k: [])
    monkeypatch.setattr(inputs, "load_games", lambda *_a: [])
    monkeypatch.setattr(inputs, "injury_reports", lambda: None)
    monkeypatch.setattr(ps, "_PREPARED", {})
    with pytest.raises(KeyError):
        ps._prepared(SimpleNamespace(candidate="C4"), False)
    assert given == {"cache_dir": ps.CACHE_DIR, "guard": ps.guard}


def test_every_guard_call_inside_build_waits(monkeypatch, tmp_path):
    machine = _Machine(monkeypatch, [9.0])
    monkeypatch.setattr(ps, "_claimed", True)
    fits = _fits()

    def low_again(*_a):
        machine.free = [4.0, 9.0]

    def fit_season(_source, _season, _dir):
        low_again()  # the next guard call is the one inside choose_season
        return fits

    def score_grid(*_a):
        low_again()
        return _table({s: 5.0 for s in ps.OFF.values()}), {h: fits.priors[365.0] for h in ps.pf.HALF_LIVES}

    monkeypatch.setattr(player_refit, "fit_season", fit_season)
    monkeypatch.setattr(ps, "score_grid", score_grid)
    monkeypatch.setattr(ps, "walk_season", lambda *_a: [])
    games = _league((2020, 2021), days=2)
    ps.build(games, games, None, False, tmp_path)
    # in each season: before the second and third prior minutes, after the first fit; then the next season
    assert machine.slept >= 6 * ps.POLL_SECONDS


def test_build_keeps_v1s_fits_in_the_copy(monkeypatch, tmp_path):
    assert len(set(REAL_CACHES)) == 3 and REAL_CACHES[0].name == "player_settings"
    dirs, fits = [], _fits()
    monkeypatch.setattr(player_refit, "fit_season", lambda _g, _s, d: dirs.append(d) or fits)
    monkeypatch.setattr(
        ps, "choose_season", lambda _g, _s, f, refit, work: dirs.extend([refit, work]) or _off(f)
    )
    monkeypatch.setattr(ps, "walk_season", lambda *_a: [])
    games = _league((2020,), days=2)
    ps.build(games, games, None, False, tmp_path, guard=lambda: None)
    copy = tmp_path / "v1_copies" / "player_refit"
    assert dirs == [copy, copy, tmp_path / "grid"]


@pytest.mark.parametrize("ridge", [100.0, math.inf])
def test_off_wins_a_tie_against_a_larger_ridge(ridge):
    off = ps.OFF["margin"]
    other = off._replace(ridge=ridge)
    assert ps.pick(_table({other: 5.0, off: 5.0}), "margin") == off


def test_the_real_run_idea_waits_between_folds(monkeypatch):
    machine = _Machine(monkeypatch, [9.0])
    monkeypatch.setattr(common, "be_polite", lambda: None)
    monkeypatch.setattr(common, "load_locked", lambda: SimpleNamespace(candidate="C4", rows=None))
    monkeypatch.setattr(common, "require_reproduced", lambda *_a: None)
    waited = []

    def fold(_locked, target, off):
        waited.append(machine.slept)
        if not off:
            ps._claim()
            machine.free = [4.0, 9.0]  # the next look is run_idea's own, after this fold
        return pd.DataFrame({"season": [target]}), {}

    monkeypatch.setattr(ps, "fold", fold)
    ps.run()
    poll = ps.POLL_SECONDS
    assert waited == [0, 0, 0, 0, poll, 2 * poll]  # three off folds, then one wait after each on fold
    assert machine.slept == 3 * poll
    assert (common.OUT / "rows_idea7.csv.gz").exists()
