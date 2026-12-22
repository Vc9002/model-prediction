"""player_refit: no fit sees its target season or later, and only allowed columns come out."""

from __future__ import annotations

import dataclasses
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import player_refit as pr

from model_prediction.features import nba_player_ratings as ratings
from model_prediction.features.nba_player_ratings import (
    N_STATS,
    GameBox,
    InjuryReportIndex,
    PlayerLine,
    load_box_games,
    parse_utc,
)

EXPECTED_COLUMNS = [
    "event_id",
    "S_home",
    "S_away",
    "U_home",
    "U_away",
    "S_home_exavail",
    "S_away_exavail",
    "U_home_exavail",
    "U_away_exavail",
    "injury_known",
    "eff_base",
    "pace_base",
    "poss_hat",
    "total_const",
]


@pytest.fixture(autouse=True)
def _any_time_of_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fits here are tiny; the 00:20-01:20 ET guard on real fits must not decide the result."""
    monkeypatch.setattr(pr.pf, "_blackout_guard", lambda: None)


class NoReports:
    def covers(self, game_date: str) -> bool:
        return False


def league(seasons: range, games_per_season: int = 50) -> list[GameBox]:
    """Four teams of ten players; two games a day."""
    rng = random.Random(7)
    games = []
    for season in seasons:
        for i in range(games_per_season):
            day = date(season - 1, 11, 1) + timedelta(days=2 * (i // 2))
            home, away = ((0, 1), (2, 3)) if (i // 2) % 2 else ((0, 2), (1, 3))
            h, a = home if i % 2 == 0 else away
            players = []
            for team, is_home in ((h, True), (a, False)):
                for k in range(10):
                    stats = tuple(float(rng.randint(2, 12)) for _ in range(N_STATS))
                    minutes = 34.0 - 2.0 * k + rng.random()
                    players.append(PlayerLine(f"{team}-{k}", f"P{team} N{k}", is_home, minutes, k < 5, stats))
            games.append(
                GameBox(
                    f"{season}-{i:03d}",
                    day.isoformat(),
                    f"{day.isoformat()}T23:00:00Z",
                    season,
                    "regular-season",
                    str(h),
                    str(a),
                    f"Team {h}",
                    f"Team {a}",
                    rng.randint(90, 130),
                    rng.randint(90, 130),
                    tuple(players),
                )
            )
    return games


def scrambled(games: list[GameBox], from_season: int) -> list[GameBox]:
    """Different results and box stats from ``from_season`` on."""
    out = []
    for g in games:
        if g.season_year >= from_season:
            players = tuple(
                dataclasses.replace(p, stats=tuple(3.0 * s + 1.0 for s in p.stats)) for p in g.players or ()
            )
            g = dataclasses.replace(g, home_score=g.away_score + 25, players=players)
        out.append(g)
    return out


def build(games: list[GameBox], fit_source: list[GameBox], cache: Path, through: str = "2021-06-30"):
    return pr.build_refit(through, games=games, injuries=NoReports(), fit_source=fit_source, cache_dir=cache)


@pytest.mark.parametrize("target", [2018, 2019, 2022, 2023, 2025])
def test_fit_games_are_earlier_seasons_only(target: int) -> None:
    past = pr.fit_games(league(range(2017, 2027), 4), target)
    assert past and max(g.season_year for g in past) == target - 1


def test_late_targets_use_the_artifact_window() -> None:
    games = league(range(2024, 2028), 4)
    for target in (2026, 2027):
        past = pr.fit_games(games, target)
        assert past and max(g.date for g in past) < pr.pf.VAL_START


def test_fit_code_only_receives_earlier_games(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[set[int]] = []
    real = pr.pf.walk

    def spy(games, state, **kwargs):
        seen.append({g.season_year for g in games})
        real(games, state, **kwargs)

    monkeypatch.setattr(pr.pf, "walk", spy)
    before = (pr.pf.FITS, pr.pf.MODEL_START, pr.pf.HALF_LIVES, pr.pf.load_box_games)
    pr.fit_season(league(range(2017, 2024)), 2020, tmp_path)
    assert len(seen) == 3  # minutes model and one box prior per half-life
    assert all(max(seasons) == 2019 for seasons in seen)
    assert (pr.pf.FITS, pr.pf.MODEL_START, pr.pf.HALF_LIVES, pr.pf.load_box_games) == before


def test_target_season_results_do_not_change_earlier_rows(tmp_path: Path) -> None:
    games = league(range(2017, 2022))
    other = scrambled(games, 2020)
    a = build(games, games, tmp_path / "a")
    b = build(other, other, tmp_path / "b")
    assert sorted(a.event_id.str[:4].unique()) == ["2018", "2019", "2020", "2021"]
    first_day = min(g.date for g in games if g.season_year == 2020)
    ids = {g.event_id for g in games if g.season_year < 2020 or g.date == first_day}
    left, right = a[a.event_id.isin(ids)], b[b.event_id.isin(ids)]
    assert left.reset_index(drop=True).equals(right.reset_index(drop=True))
    assert not a.equals(b)  # the scramble does reach later rows
    assert (
        pr.fit_season(games, 2020, tmp_path / "a").priors == pr.fit_season(other, 2020, tmp_path / "b").priors
    )


def test_unplayed_games_get_rows_and_leave_state_alone(tmp_path: Path) -> None:
    games = league(range(2017, 2020))
    template = games[-1]
    slate = dataclasses.replace(
        template, event_id="slate", date="2019-03-01", home_score=0, away_score=0, players=None
    )
    later = dataclasses.replace(template, event_id="later", date="2019-03-02")
    with_slate = build([*games, slate, later], games, tmp_path, "2019-03-02")
    without = build([*games, later], games, tmp_path, "2019-03-02")
    assert "slate" in set(with_slate.event_id)
    rest = with_slate[with_slate.event_id != "slate"].reset_index(drop=True)
    # Not exact: an extra day changes the order of floating-point work, nothing else.
    pd.testing.assert_frame_equal(rest, without.reset_index(drop=True), rtol=1e-9)


def test_output_columns_are_the_allowed_ones(tmp_path: Path) -> None:
    games = league(range(2017, 2019))
    assert list(build(games, games, tmp_path).columns) == EXPECTED_COLUMNS


_OPENED: list[str] | None = None


def _record_opens(event: str, args: tuple) -> None:
    if _OPENED is not None and event in ("open", "sqlite3.connect") and isinstance(args[0], (str, Path)):
        _OPENED.append(str(args[0]))


sys.addaudithook(_record_opens)  # a hook cannot be removed; it records only while _OPENED is a list


def test_a_run_opens_no_data_file_but_the_injury_index(tmp_path: Path) -> None:
    """A source-text search would miss a line loaded by an imported module (``pf.cmd_g1`` reads closes)."""
    global _OPENED
    games = league(range(2017, 2020))
    _OPENED = []
    try:
        build(games, games, tmp_path)
        opened = [Path(p).resolve() for p in _OPENED]
    finally:
        _OPENED = None
    roots = [pr.DATA_ROOT.parent, pr.REPO / "data", pr.REPO / "config", Path("E:/model-prediction-runtime")]
    injuries = pr.pf.INJURIES.resolve()
    allowed = {injuries, injuries.with_suffix(".provenance.json")}
    data_files = {p for p in opened if any(p.is_relative_to(r.resolve()) for r in roots)}
    assert opened and data_files <= allowed, sorted(map(str, data_files - allowed))


@pytest.mark.skipif(not pr.pf.BOX.exists(), reason="research box file is untracked")
def test_real_history_fit_windows() -> None:
    games = load_box_games(pr.pf.BOX)
    for target in range(pr.FIRST_TARGET, pr.ARTIFACT_SEASON):
        assert max(g.season_year for g in pr.fit_games(games, target)) == target - 1
    assert max(g.date for g in pr.fit_games(games, pr.ARTIFACT_SEASON)) < "2025-11-03"


@pytest.mark.skipif(
    not (pr.pf.BOX.exists() and pr.pf.INJURIES.exists() and pr.pf.ARTIFACT.exists()),
    reason="research data is untracked",
)
def test_a_report_published_after_tip_minus_60_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real reports: Detroit's listing of Jalen Duren changed in the last hour before tip."""
    event_id, day = "401584846", "2023-11-20"
    history = [g for g in load_box_games(pr.pf.BOX) if g.season_year == 2024 and g.date <= day]
    game = next(g for g in history if g.event_id == event_id)
    artifact = pr._artifact_inputs()  # any fitted inputs do; this test is about the report cutoff
    fits = pr.Fits(
        pr.MinutesModel.from_dict(artifact["minutes_model"]),
        {h: pr.BoxPrior.from_dict(artifact["box_prior"][str(int(h))]) for h in (pr.MARGIN_H, pr.TOTAL_H)},
    )
    full = pr.pf._injuries()._dates[day]

    def published_by(cut) -> InjuryReportIndex:
        def keep(items: list) -> list:
            return [i for i in items if parse_utc(i[0]) <= cut]

        teams = {name: keep(items) for name, items in full["teams"].items()}
        return InjuryReportIndex([{"game_date": day, "reports": keep(full["reports"]), "teams": teams}])

    def row(reports: InjuryReportIndex) -> dict:
        rows = pr.walk_seasons(history, {2024}, fits, pr._Reports(reports, None))
        return next(r for r in rows if r["event_id"] == event_id)

    tip = parse_utc(game.start_utc)
    used = row(pr._Reports(pr.pf._injuries(), None))
    assert used["injury_known"]
    assert used == row(published_by(tip - timedelta(minutes=60)))
    # Not vacuous: the later reports would have changed this row.
    monkeypatch.setattr(ratings, "DECISION_LEAD", timedelta(0))
    assert used != row(pr._Reports(pr.pf._injuries(), None))
