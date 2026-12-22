"""Point-in-time and allow-list tests for nba-pure-v1 inputs, on a small synthetic league."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from model_prediction.features.nba_player_ratings import N_STATS, GameBox, PlayerLine
from scripts.nba_research.pure_prob_v1 import inputs

TEAMS = {"1": "Atlanta Hawks", "2": "Boston Celtics", "3": "Denver Nuggets", "4": "Utah Jazz"}
FIRST_DAY = date(2024, 10, 22)
TARGET = (FIRST_DAY + timedelta(days=58)).isoformat()  # a day with two games, long after warm-up
SCORES = ["home_score", "away_score"]


def _players(team: str, home: bool, rng: random.Random) -> list[PlayerLine]:
    minutes = [36, 34, 32, 30, 28, 24, 20, 16, 12, 8]
    return [
        PlayerLine(
            player_id=f"{team}-{i}",
            name=f"Player {team} {i}",
            home=home,
            minutes=float(m),
            starter=i < 5,
            stats=tuple(float(rng.randint(1, 9)) for _ in range(N_STATS)),
        )
        for i, m in enumerate(minutes)
    ]


def _league(n_days: int = 62) -> list[GameBox]:
    rng = random.Random(7)
    games = []
    pairings = [(("1", "2"), ("3", "4")), (("3", "1"), ("4", "2")), (("1", "4"), ("2", "3"))]
    for d in range(0, n_days, 2):
        day = (FIRST_DAY + timedelta(days=d)).isoformat()
        for i, (home, away) in enumerate(pairings[(d // 2) % 3]):
            tip = datetime.fromisoformat(f"{day}T23:00:00+00:00") + timedelta(minutes=30 * i)
            games.append(
                GameBox(
                    f"{4000000 + d * 10 + i}",
                    day,
                    tip.isoformat(),
                    2025,
                    "regular-season",
                    home,
                    away,
                    TEAMS[home],
                    TEAMS[away],
                    rng.randint(95, 130),
                    rng.randint(95, 130),
                    tuple(_players(home, True, rng) + _players(away, False, rng)),
                )
            )
    return games


GAMES = _league()
ON_TARGET = [g for g in GAMES if g.date == TARGET]
NEUTRAL: dict[str, bool] = defaultdict(bool)


def _report_row(published: datetime, out_player: str, game: GameBox) -> list[dict]:
    """Both teams filed; ``out_player`` of the home team is out."""
    base = {
        "game_date": game.date,
        "home_tricode": game.home_id,
        "away_tricode": game.away_id,
        "published_at_utc": published.isoformat(),
    }
    return [
        base
        | {"team": game.home_name, "team_tricode": game.home_id, "player_name": out_player, "status": "Out"},
        base
        | {"team": game.away_name, "team_tricode": game.away_id, "player_name": "Nobody", "status": "Out"},
    ]


def _reports(rows: list[dict], as_of: datetime | None = None) -> inputs.Reports:
    index = inputs._aggregate(rows, "published_at_utc", clean_when_no_rows=True)
    return inputs.Reports(index, as_of)


GAME = ON_TARGET[0]
TIP = datetime.fromisoformat(GAME.start_utc)
EARLY = _report_row(TIP - timedelta(hours=3), f"Player {GAME.home_id} 0", GAME)
LATE = _report_row(TIP - timedelta(minutes=59), f"Player {GAME.home_id} 1", GAME)


def _history(games: list[GameBox], reports: inputs.Reports) -> pd.DataFrame:
    return inputs._walk(games, reports, NEUTRAL)


def _on_target(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["date_et"] == TARGET].drop(columns=SCORES).reset_index(drop=True)


def _slate(games: list[GameBox], reports: inputs.Reports, as_of: datetime | None = None) -> pd.DataFrame:
    return inputs.build_slate(
        TARGET,
        as_of or datetime(2030, 1, 1, tzinfo=UTC),
        games=games,
        schedule=ON_TARGET,
        neutral={},
        reports=reports,
    )


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    return _history(GAMES, _reports(EARLY))


def test_columns_are_the_allow_list_and_a_banned_column_raises(history: pd.DataFrame) -> None:
    assert tuple(history.columns) == inputs.ALLOWED
    for name in ("spread_line", "total_line", "home_moneyline", "consensus", "O2", "g1"):
        with pytest.raises(ValueError, match="allow-list"):
            inputs.check(history.assign(**{name: 1.0}))


def test_the_fixture_exercises_strengths_and_availability(history: pd.DataFrame) -> None:
    row = _on_target(history).set_index("event_id").loc[GAME.event_id]
    assert bool(row["injury_known"])
    assert math.isfinite(row["S_home"]) and row["S_home"] != row["S_home_exavail"]
    assert row["report_published_utc"] == pd.Timestamp(TIP - timedelta(hours=3))


def test_no_result_from_the_same_day_or_later_reaches_a_row(history: pd.DataFrame) -> None:
    changed = [
        replace(
            g,
            home_score=g.home_score + 40,
            players=tuple(replace(p, stats=tuple(x * 3 for x in p.stats)) for p in g.players),
        )
        if g.date >= TARGET
        else g
        for g in GAMES
    ]
    again = _history(changed, _reports(EARLY))
    pd.testing.assert_frame_equal(_on_target(history), _on_target(again))
    before = history["date_et"] < TARGET
    pd.testing.assert_frame_equal(history[before], again[again["date_et"] < TARGET])


def test_a_report_published_after_tip_minus_60_is_never_used(history: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(_on_target(history), _on_target(_history(GAMES, _reports(EARLY + LATE))))
    in_time = _report_row(TIP - timedelta(minutes=60), f"Player {GAME.home_id} 1", GAME)
    moved = _on_target(_history(GAMES, _reports(EARLY + in_time)))
    assert not moved.equals(_on_target(history))


def test_history_and_slate_give_the_same_inputs(history: pd.DataFrame) -> None:
    slate = _slate(GAMES, _reports(EARLY))
    assert slate[SCORES].isna().all().all()
    pd.testing.assert_frame_equal(
        _on_target(history), slate.drop(columns=SCORES), check_exact=False, atol=1e-7, rtol=0
    )


def test_a_final_from_the_slate_day_cannot_change_a_slate_row() -> None:
    finals = [replace(g, home_score=200, away_score=1) if g.date == TARGET else g for g in GAMES]
    without = [g for g in GAMES if g.date < TARGET]
    a, b = _slate(finals, _reports(EARLY)), _slate(without, _reports(EARLY))
    pd.testing.assert_frame_equal(a, b)
    assert a.attrs["results_through"] < TARGET


def test_as_of_hides_reports_published_after_it() -> None:
    slate = _slate(GAMES, _reports(EARLY), as_of=TIP - timedelta(hours=4))
    row = slate.set_index("event_id").loc[GAME.event_id]
    assert not row["injury_known"]
    assert row["S_home"] == row["S_home_exavail"]
    assert pd.isna(row["report_published_utc"])
    assert slate.attrs["why"][GAME.event_id]["injury"].startswith("NO_CALL_INJURY")


def test_live_store_rows_are_chosen_by_publish_time_and_first_fetch(tmp_path, monkeypatch) -> None:
    day = tmp_path / "2026-12-21"
    day.mkdir()
    report = {"filename": "a.pdf", "published_at_utc": "2026-12-21T20:00:00+00:00", "parse_error": None}
    broken = {"filename": "b.pdf", "published_at_utc": "2026-12-21T21:00:00+00:00", "parse_error": "bad"}
    row = {"game_date": "2026-12-21", "report_filename": "a.pdf", "player_name": "X", "status": "Out"}
    fetched = ["2026-12-21T20:05:00+00:00", "2026-12-21T23:59:00+00:00"]
    (day / "reports.jsonl").write_text(
        "".join(json.dumps(report | {"fetched_at_utc": f}) + "\n" for f in fetched)
        + json.dumps(broken | {"fetched_at_utc": fetched[0]})
        + "\n",
        encoding="utf-8",
    )
    rows = [row | {"fetched_at_utc": f} for f in fetched]
    rows.append(row | {"report_filename": "b.pdf", "fetched_at_utc": fetched[0]})
    (day / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert inputs._live_rows(day) == [{k: row[k] for k in ("game_date", "player_name", "status")}]


def test_espn_schedule_reads_no_odds_or_scores(monkeypatch) -> None:
    from model_prediction.data_sources import espn

    def competitor(side: str, team: str) -> dict:
        return {"homeAway": side, "score": "99", "team": {"id": team, "displayName": TEAMS[team]}}

    event = {
        "id": "401",
        "date": "2026-12-22T00:00Z",
        "season": {"year": 2027, "type": 2},
        "competitions": [
            {
                "neutralSite": True,
                "odds": [{"spread": -3.5}],
                "competitors": [competitor("home", "1"), competitor("away", "2")],
            }
        ],
    }
    monkeypatch.setattr(espn.ESPNClient, "scoreboard", lambda self, league, day: {"events": [event]})
    games, neutral = inputs.espn_schedule("2026-12-21")
    assert neutral == {"401": True}
    assert (games[0].home_name, games[0].home_score, games[0].players) == ("Atlanta Hawks", 0, None)


def test_a_slate_as_of_before_the_earlier_games_finished_raises() -> None:
    with pytest.raises(ValueError, match="had finished"):
        _slate(GAMES, _reports(EARLY), as_of=TIP - timedelta(days=2))


def _odds(line: float) -> dict:
    return {"spread": line, "overUnder": 200 + line, "homeTeamOdds": {"moneyLine": int(100 * line)}}


def _capture(line: float) -> dict:
    def side(team: str) -> dict:
        athletes = [
            {
                "athlete": {"id": f"{team}{i}", "displayName": f"P {team} {i}"},
                "stats": ["48"],
                "starter": True,
            }
            for i in range(5)
        ]
        return {
            "team": {"displayName": TEAMS[team]},
            "statistics": [{"keys": ["minutes"], "athletes": athletes}],
        }

    competition = {"status": {"type": {"completed": True}}, "neutralSite": True, "odds": [_odds(line)]}
    return {
        "header": {"competitions": [competition]},
        "boxscore": {"players": [side(GAME.home_id), side(GAME.away_id)]},
        "pickcenter": [_odds(line)],
        "againstTheSpread": [_odds(line)],
        "winprobability": [{"homeWinPercentage": line / 20}],
    }


def test_changing_every_odds_block_changes_no_row(tmp_path, monkeypatch) -> None:
    from model_prediction.data_sources import espn

    def scoreboard(line: float) -> dict:
        competitors = [
            {"homeAway": side, "team": {"id": team, "displayName": TEAMS[team]}, "odds": _odds(line)}
            for side, team in (("home", GAME.home_id), ("away", GAME.away_id))
        ]
        event = {
            "id": GAME.event_id,
            "date": GAME.start_utc,
            "season": {"year": 2025, "type": 2},
            "competitions": [{"competitors": competitors, "odds": [_odds(line)]}],
        }
        return {"events": [event]}

    seen = []
    for line in (-3.5, 11.0):
        folder = tmp_path / str(line)
        folder.mkdir()
        (folder / f"{GAME.event_id}.json").write_text(
            json.dumps({"payload": _capture(line)}), encoding="utf-8"
        )
        monkeypatch.setattr(inputs, "BOX_CAPTURES", folder)
        monkeypatch.setattr(inputs, "CACHE", folder / "cache")
        monkeypatch.setattr(espn.ESPNClient, "scoreboard", lambda self, league, day, x=line: scoreboard(x))
        schedule, _ = inputs.espn_schedule(TARGET)
        rows = inputs.build_slate(
            TARGET,
            datetime(2030, 1, 1, tzinfo=UTC),
            games=GAMES,
            schedule=schedule,
            neutral=inputs.neutral_flags(schedule),
            reports=_reports(EARLY),
        )
        players = inputs._capture_players(GAME.event_id, GAME.home_name, GAME.away_name)
        assert players and rows["neutral"].all()
        seen.append((rows, players))
    pd.testing.assert_frame_equal(seen[0][0], seen[1][0])
    assert seen[0][1] == seen[1][1]
