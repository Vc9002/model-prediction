"""build_history, _build and forecast_game run through on made-up games, with v1's real GameBox."""

from __future__ import annotations

import contextlib
import json
import math
import shutil
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from model_prediction.features.nba_player_ratings import STAT_KEYS, GameBox, PlayerLine, parse_utc
from scripts.nba_research.pure_prob_forward import candidates as cd
from scripts.nba_research.pure_prob_v1 import fit, inputs, player_refit, shot_form, slate
from scripts.nba_research.pure_prob_v2 import player_settings as ps

ARTIFACT = cd.REPO / "config" / "models" / "research" / "nba-player-v10.json"
V1_FROZEN = cd.REPO / "outputs" / "nba" / "pure_prob_v1" / "frozen.json"
SLATE_DAY = "2026-11-25"  # after the research injury index ends, so the report passed in is used
TEAMS = [str(i) for i in range(1, 9)]
PLAYERS = 10


def box(team: str, home: bool, rng) -> list[PlayerLine]:
    out = []
    for i in range(PLAYERS):
        minutes = 30.0 - 2.0 * i + float(rng.uniform(-2, 2))
        fga = float(rng.integers(3, 18))
        stats = {
            "pts": fga * float(rng.uniform(0.8, 1.4)), "fg3m": float(rng.integers(0, 4)), "fga": fga,
            "fta": float(rng.integers(0, 7)), "ast": float(rng.integers(0, 7)),
            "tov": float(rng.integers(0, 4)), "oreb": float(rng.integers(0, 3)),
            "dreb": float(rng.integers(1, 8)), "stl": float(rng.integers(0, 3)),
            "blk": float(rng.integers(0, 2)), "pf": float(rng.integers(0, 5)),
        }  # fmt: skip
        out.append(
            PlayerLine(f"{team}0{i}", f"Player {team}-{i}", home, max(minutes, 4.0), i < 5,
                       tuple(stats[k] for k in STAT_KEYS))
        )  # fmt: skip
    return out


def make_game(event: int, day: str, season: int, home: str, away: str, rng, *, played=True) -> GameBox:
    return GameBox(
        event_id=str(event),
        date=day,
        start_utc=f"{day}T23:00:00+00:00",
        season_year=season,
        season_type="regular-season",
        home_id=home,
        away_id=away,
        home_name=f"Team {home}",
        away_name=f"Team {away}",
        home_score=int(rng.integers(95, 130)) if played else 0,
        away_score=int(rng.integers(95, 130)) if played else 0,
        players=tuple(box(home, True, rng) + box(away, False, rng)) if played else None,
    )


def season_games(season: int, first: str, days: int, start_id: int, rng) -> list[GameBox]:
    out = []
    for d in range(days):
        day = (date.fromisoformat(first) + timedelta(days=d)).isoformat()
        order = rng.permutation(TEAMS)
        for i in range(4):
            out.append(
                make_game(start_id + len(out), day, season, str(order[2 * i]), str(order[2 * i + 1]), rng)
            )
    return out


def shot_game(g: GameBox, rng) -> shot_form.Game:
    def team(home: bool) -> shot_form.TeamBox:
        shooters = tuple(
            (p.player_id, 4.0, float(rng.integers(0, 4)), 3.0, float(rng.integers(1, 4)))
            for p in g.side(home)
        )
        return shot_form.TeamBox(88.0, float(rng.integers(20, 35)), 22.0, 10.0, 13.0, shooters)

    return shot_form.Game(
        g.event_id, g.date, g.season_year, g.home_id, g.away_id, False,
        float(g.home_score), float(g.away_score), 48.0, team(True), team(False),
    )  # fmt: skip


@pytest.fixture(scope="module")
def world():
    """Made-up past seasons, later games and one slate of three games."""
    rng = np.random.default_rng(7)
    past = season_games(2025, "2024-11-01", 45, 1000, rng)
    later = season_games(2026, "2025-11-05", 45, 5000, rng)
    later += season_games(2027, "2026-11-01", 24, 7000, rng)
    slate_games = [
        make_game(9000 + i, SLATE_DAY, 2027, TEAMS[2 * i], TEAMS[2 * i + 1], rng, played=False)
        for i in range(3)
    ]
    games = past + later
    # A shot game of an earlier season, so that no game under test has an empty form row.
    warm = season_games(2017, "2016-11-01", 1, 100, rng)
    return {"games": games, "past": past, "later": later, "slate": slate_games,
            "shots": [shot_game(g, rng) for g in warm + games]}  # fmt: skip


EARLY_REPORT = f"{SLATE_DAY}T20:00:00+00:00"
LATE_REPORT = f"{SLATE_DAY}T21:45:00+00:00"  # after the moved tip's cutoff, before the scheduled one's


def report_for(slate_games) -> dict:
    """Two official reports of every slate game: one home player out, then two."""
    matchups = [f"{g.away_name}@{g.home_name}" for g in slate_games]
    teams = {
        g.home_name: [
            [EARLY_REPORT, [[f"Player {g.home_id}-1", "Out"]]],
            [LATE_REPORT, [[f"Player {g.home_id}-0", "Out"], [f"Player {g.home_id}-1", "Out"]]],
        ]
        for g in slate_games
    }
    reports = [[EARLY_REPORT, matchups], [LATE_REPORT, matchups]]
    return {"game_date": SLATE_DAY, "reports": reports, "teams": teams}


@pytest.fixture
def stubbed(world, monkeypatch, tmp_path):
    artifact = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    v1 = json.loads(V1_FROZEN.read_text(encoding="utf-8"))
    values = {"minutes": artifact["minutes_model"], "priors": artifact["box_prior"]}
    idea7 = {
        m: {"setting": s._asdict(), "prior": artifact["box_prior"][str(int(s.half_life))]}
        for m, s in ps.OFF.items()
    }
    frozen = {
        "version": cd.VERSION,
        "spec": v1["spec"],
        "shapes": {m: v1["shape"] for m in cd.MODELS},
        "fits": {"v1": values, "idea2": values, "combined": values | {"idea7": idea7}},
        "form": {"v1_tuning": {"grid": []}, "combined_settings": {"2025": list(shot_form.DEFAULT)}},
        "past_rows_sha256": {m: "same" for m in cd.MODELS},
    }
    reports = inputs.Reports([report_for(world["slate"])])
    neutral = {g.event_id: False for g in world["games"] + world["slate"]}

    def walked(games):
        return inputs._walk(games, inputs.Reports([]), neutral)

    past_rows = walked(world["past"])
    later_rows = walked(world["games"])
    frames = {m: (past_rows, past_rows) for m in cd.MODELS}
    for name, value in (
        ("load_freeze", lambda _path=None: frozen),
        ("stored_rows", lambda *_a: past_rows),
        ("past_frames", lambda *_a: frames),
        ("past_digest", lambda *_a: "same"),
        ("load_sources", lambda _through: cd.Sources(list(world["games"]), list(world["games"]), {})),
        ("_schedule", lambda _day: (list(world["slate"]), {g.event_id: False for g in world["slate"]})),
        ("guarded", lambda *_a: contextlib.nullcontext()),
        ("kept_caches", lambda: contextlib.nullcontext()),
    ):
        monkeypatch.setattr(cd, name, value, raising=False)
    monkeypatch.setattr(cd, "HISTORY", tmp_path)
    monkeypatch.setattr(cd.regulation, "learning_frame", lambda frame, _games: frame)
    monkeypatch.setattr(cd.regulation, "usable_lines", lambda *_a: True)
    monkeypatch.setattr(shot_form, "load_games", lambda: list(world["shots"]))
    monkeypatch.setattr(inputs, "injury_reports", lambda as_of=None: reports)
    monkeypatch.setattr(inputs, "build_history", lambda _through: later_rows.copy())
    monkeypatch.setattr(player_refit.pf, "_injuries", lambda: None)
    monkeypatch.setattr(slate, "missing_boxes", lambda *_a, **_k: {})
    fetched = {parse_utc(t): parse_utc(t) for t in (EARLY_REPORT, LATE_REPORT)}
    monkeypatch.setattr(slate, "fetched_times", lambda _day: fetched)
    freeze = tmp_path / "FROZEN.json"
    freeze.write_text("{}", encoding="utf-8")
    return freeze


def test_a_morning_build_and_every_games_forecast(stubbed, world):
    history = cd.build_history(SLATE_DAY, freeze=stubbed)
    assert history.game_ids() == ["9000", "9001", "9002"]
    assert [g["home_team"] for g in history.schedule] == ["Team 1", "Team 3", "Team 5"]
    for game_id in history.game_ids():
        one = cd.forecast_game(game_id, history)
        assert set(one.models) == set(cd.MODELS)
        assert one.report_published_utc and one.report_fetched_utc
        assert not [f for f in one.flags if "injury" in f or "strengths" in f]
        for made in one.models.values():
            assert math.isfinite(made.margin_centre) and math.isfinite(made.total_centre)
            assert made.joint.sum() == pytest.approx(1.0)


def test_the_morning_states_give_what_walking_everything_again_gives(stubbed, world):
    history = cd.build_history(SLATE_DAY, freeze=stubbed)
    early = (datetime(2026, 11, 25, 22, 30, tzinfo=UTC)).isoformat()  # a moved tip
    for game_id, tip in (("9002", None), ("9000", None), ("9001", early), ("9000", None)):
        fast = cd.forecast_game(game_id, history, tip_utc=tip)
        slow = cd.forecast_game(game_id, history, tip_utc=tip, walked=True)
        assert fast.report_published_utc == slow.report_published_utc
        assert parse_utc(fast.as_of_utc) == parse_utc(tip or fast.tip_utc) - cd.BEFORE_TIP
        assert parse_utc(fast.report_published_utc) == parse_utc(EARLY_REPORT if tip else LATE_REPORT)
        assert fast.flags == slow.flags
        for model in cd.MODELS:
            a, b = fast.models[model], slow.models[model]
            assert fit.rows_digest(a.row, None) == fit.rows_digest(b.row, None)
            assert fit.rows_digest(a.form, None) == fit.rows_digest(b.form, None)
            assert np.array_equal(a.joint, b.joint)


@pytest.mark.parametrize("walked", [False, True])
def test_a_tip_moved_to_another_eastern_date_is_refused(stubbed, walked):
    history = cd.build_history(SLATE_DAY, freeze=stubbed)
    next_day = datetime(2026, 11, 26, 5, 30, tzinfo=UTC).isoformat()  # 00:30 ET on the 26th
    with pytest.raises(cd.CannotForecast, match="2026-11-26"):
        cd.forecast_game("9000", history, tip_utc=next_day, walked=walked)


def test_results_on_the_slate_are_not_saved(stubbed, world, monkeypatch):
    played = [replace(g, home_score=101, away_score=99) for g in world["slate"]]
    monkeypatch.setattr(cd, "_schedule", lambda _day: (played, {g.event_id: False for g in played}))
    cd.build_history(SLATE_DAY, freeze=stubbed)
    saved = cd.build_history(SLATE_DAY, freeze=stubbed)  # read back from disk
    assert [(g.home_score, g.away_score, g.players) for g in saved._slate] == [(0, 0, None)] * 3


def test_a_cut_off_first_copy_is_made_again(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"whole")

    def cut_off(_source, part):
        part.write_bytes(b"wh")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        cd._copy_whole(source, target, cut_off)
    assert not target.exists()
    cd._copy_whole(source, target, shutil.copyfile)
    assert target.read_bytes() == b"whole"
