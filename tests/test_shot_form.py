"""Shot-luck form: point in time, the shrink arithmetic and the allowed columns (synthetic boxes only)."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "nba_research" / "pure_prob_v1"))

import shot_form as sf

SETTINGS = sf.Settings(100.0, 50.0, 90.0, 4.0)


def _box(team: str, made3: float, ftm: float = 15.0) -> sf.TeamBox:
    shooters = ((f"{team}-a", 20.0, made3, 12.0, ftm * 0.6), (f"{team}-b", 10.0, 3.0, 8.0, ftm * 0.4))
    return sf.TeamBox(fga=88.0, fg2m=30.0, fta=20.0, oreb=10.0, tov=13.0, shooters=shooters)


def _game(eid: str, day: str, home: str, away: str, made3=(7.0, 6.0), season: int = 2024) -> sf.Game:
    boxes = (_box(home, made3[0]), _box(away, made3[1]))
    score = [60.0 + 3 * (m + 3.0) + 15.0 for m in made3]
    return sf.Game(eid, day, season, home, away, False, score[0], score[1], 48.0, *boxes)


def _schedule() -> list[sf.Game]:
    return [
        _game("1", "2024-01-01", "1", "2"),
        _game("2", "2024-01-01", "3", "4", (9.0, 4.0)),
        _game("3", "2024-01-03", "1", "3", (8.0, 5.0)),
        _game("4", "2024-01-03", "2", "4", (6.0, 11.0)),
        _game("5", "2024-01-05", "4", "1"),
        _game("6", "2024-01-07", "2", "3", (12.0, 2.0)),
    ]


def test_hand_worked_shrink_example() -> None:
    # 40 of 100 threes, league 355/1000, 100 pseudo-attempts: (40 + 35.5) / 200
    assert sf.shrunk_rate(40, 100, 0.355, 100) == pytest.approx(0.3775)
    rates = sf._Rates()  # league starts at .355 from three and .770 at the line
    rates.players["p"] = [40.0, 100.0, 45.0, 50.0]
    box = sf.TeamBox(80.0, 30.0, 20.0, 10.0, 12.0, (("p", 10.0, 9.0, 20.0, 8.0), ("new", 4.0, 4.0, 0.0, 0.0)))
    # 2*30 + 3*10*.3775 + 20*(45 + 50*.77)/100 + 3*4*.355; tonight's 9 of 10 and 8 of 20 do not count
    assert rates.expected_points(box, 100.0, 50.0) == pytest.approx(60 + 11.325 + 16.7 + 4.26)


def test_no_row_uses_its_own_day_or_later() -> None:
    games = _schedule()
    base = sf.compute_form(games, SETTINGS)
    for day in sorted({g.date_et for g in games}):
        changed = [
            replace(
                g,
                home=_box(g.home_id, 18.0, 4.0),
                away=_box(g.away_id, 1.0, 19.0),
                home_score=150.0,
                minutes=58.0,
            )
            if g.date_et >= day
            else g
            for g in games
        ]
        other = sf.compute_form(changed, SETTINGS)
        upto = base["date_et"] <= day
        pd.testing.assert_frame_equal(base[upto], other[upto])
    changed = [replace(games[0], home=_box("1", 19.0), home_score=130.0), *games[1:]]
    later = sf.compute_form(changed, SETTINGS)
    assert not np.allclose(base["adj_off_home"].iloc[2:], later["adj_off_home"].iloc[2:])
    assert base["adj_off_home"].iloc[:2].isna().all()  # nothing known on the first day


def test_made_threes_move_raw_form_only() -> None:
    """One earlier day: the adjusted rating ignores how the shots fell, for offence and defence."""
    cold = [_game("1", "2024-01-01", "1", "2", (2.0, 6.0)), _game("2", "2024-01-03", "1", "2")]
    hot = [_game("1", "2024-01-01", "1", "2", (15.0, 6.0)), cold[1]]
    a, b = sf.compute_form(cold, SETTINGS).iloc[1], sf.compute_form(hot, SETTINGS).iloc[1]
    for col in ("adj_off_home", "adj_def_away"):
        assert a[col] == pytest.approx(b[col])
    assert b["raw_off_home"] > a["raw_off_home"]
    assert b["raw_def_away"] > a["raw_def_away"]


def test_a_game_without_a_box_gets_a_row_but_teaches_nothing() -> None:
    games = _schedule()
    hole = [replace(g, home=None, away=None) if g.event_id == "3" else g for g in games]
    without = [g for g in games if g.event_id != "3"]
    a, b = sf.compute_form(hole, SETTINGS), sf.compute_form(without, SETTINGS)
    assert "3" in set(a["event_id"])
    pd.testing.assert_frame_equal(a[a["event_id"] != "3"].reset_index(drop=True), b)
    assert sf.stale_form(hole, "1", "2024-01-07") == ["3"]
    assert sf.stale_form(hole, "1", "2024-01-03") == []


def test_columns_are_the_fixed_list_with_nothing_banned() -> None:
    form = sf.compute_form(_schedule(), SETTINGS)
    assert list(form.columns) == sf.COLUMNS
    banned = (
        "spread",
        "moneyline",
        "price",
        "odds",
        "close",
        "book",
        "consensus",
        "cover",
        "market",
        "past_",
    )
    assert not [c for c in form.columns if any(b in c for b in banned) or c.startswith(("L_", "x_"))]


def test_capture_parser_never_sees_betting_blocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def team(side: str, tid: str) -> dict:
        return {"homeAway": side, "score": "101", "team": {"id": tid}}

    comp = {
        "date": "2024-01-02T03:00Z",
        "status": {"type": {"completed": True}},
        "competitors": [team("home", "1"), team("away", "2")],
    }
    payload = {
        "header": {"season": {"type": 2, "year": 2024}, "competitions": [comp]},
        "boxscore": {"players": []},
        "pickcenter": [{"spread": -4.5}],
    }
    path = tmp_path / "9.json"
    path.write_text(json.dumps({"event_id": "9", "payload": payload}), encoding="utf-8")
    seen: list[set[str]] = []
    monkeypatch.setattr(sf, "parse_player_rows", lambda p, e: seen.append(set(p)) or [])
    game = sf.parse_capture(path)
    assert seen == [{"header", "boxscore"}]
    assert game is not None and game["date_et"] == "2024-01-01"  # 10 pm Eastern


def test_changing_a_captures_betting_blocks_changes_nothing(tmp_path: Path) -> None:
    keys = [
        "minutes",
        "fieldGoalsMade-fieldGoalsAttempted",
        "threePointFieldGoalsMade-threePointFieldGoalsAttempted",
        "freeThrowsMade-freeThrowsAttempted",
        "offensiveRebounds",
        "turnovers",
    ]

    def squad(tid: str, stats: list[str]) -> dict:
        athletes = [{"athlete": {"id": f"{tid}-a", "displayName": "A"}, "stats": stats}]
        return {"team": {"id": tid, "displayName": tid}, "statistics": [{"keys": keys, "athletes": athletes}]}

    def capture(line: float) -> dict:
        competitors = [
            {"homeAway": side, "score": "101", "team": {"id": tid}}
            for side, tid in (("home", "1"), ("away", "2"))
        ]
        comp = {
            "date": "2024-01-02T03:00Z",
            "status": {"type": {"completed": True}},
            "competitors": competitors,
        }
        return {
            "header": {"season": {"type": 2, "year": 2024}, "competitions": [comp]},
            "boxscore": {
                "players": [
                    squad("1", ["240", "40-88", "12-35", "9-12", "10", "13"]),
                    squad("2", ["240", "38-90", "8-30", "17-22", "9", "11"]),
                ]
            },
            "pickcenter": [{"spread": line, "overUnder": 200 + line}],
            "odds": [{"moneyline": line}],
            "againstTheSpread": [line],
        }

    forms = []
    for i, line in enumerate((-4.5, 17.5)):
        path = tmp_path / str(i) / "9.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"event_id": "9", "payload": capture(line)}), encoding="utf-8")
        parsed = sf.parse_capture(path)
        assert parsed is not None
        game = sf._game(parsed, parsed["players"])
        assert game.home is not None
        forms.append(sf.compute_form([game, _game("10", "2024-01-04", "1", "2")], SETTINGS))
    assert forms[0]["adj_off_home"].notna().iloc[1]
    pd.testing.assert_frame_equal(forms[0], forms[1])


def test_all_zero_box_is_no_box() -> None:
    row = dict.fromkeys(("fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "oreb", "turnovers"), 0.0)
    assert sf._team_box([{**row, "player_id": "1"}]) is None


def test_settings_come_from_earlier_fitting_seasons_only() -> None:
    def row(settings: list[float], seasons: dict[str, list[float]]) -> dict:
        return {"variant": "adj", "settings": settings, "seasons": seasons}

    tuning = {
        "grid": [
            row([100, 20, 45, 4], {"2017": [0, 10], "2018": [10, 10], "2019": [90, 10], "2026": [0, 10]}),
            row([300, 50, 90, 4], {"2017": [99, 10], "2018": [20, 10], "2019": [20, 10], "2026": [99, 10]}),
        ]
    }
    assert sf.chosen(tuning, "adj", 2018) == sf.Settings(*sf.DEFAULT)
    assert sf.chosen(tuning, "adj", 2019).half_life == 45
    assert sf.chosen(tuning, "adj", 2020).half_life == 90
    assert sf.chosen(tuning, "adj", 2027).half_life == 90  # 2017 and 2026 never count


def test_no_result_from_the_read_once_window_is_scored() -> None:
    games = [*_schedule(), _game("7", sf.NO_SCORING_FROM, "1", "2", season=2026)]
    assert "7" not in set(sf._actuals(games)["event_id"])
    assert "7" not in set(sf.scored_form(games, SETTINGS)["event_id"])


def test_a_schedule_row_with_team_names_only_is_still_a_game(tmp_path, monkeypatch):
    rows = [
        {
            "event_id": "1",
            "event_start_utc": "2026-01-05T00:30Z",
            "season_year": 2026,
            "home_team": "Boston Celtics",
            "home_team_id": "2",
            "away_team": "Miami Heat",
            "away_team_id": "14",
        },
        {
            "event_id": "2",
            "event_start_utc": "2026-05-05T00:30Z",
            "home_team": "Miami Heat",
            "away_team": "Boston Celtics",
        },
        {
            "event_id": "3",
            "event_start_utc": "2026-02-16T00:30Z",
            "home_team": "Team Stars",
            "away_team": "World",
        },
    ]
    schedule = tmp_path / "schedule.jsonl"
    schedule.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(sf, "SCHEDULE", schedule)
    monkeypatch.setattr(sf, "BOX_GAMES", tmp_path / "none.jsonl")
    monkeypatch.setattr(sf, "PLAYER_BOX", tmp_path / "none.jsonl")
    monkeypatch.setattr(sf, "load_captures", dict)
    games = {g.event_id: g for g in sf.load_games()}
    assert sorted(games) == ["1", "2"]
    assert (games["2"].home_id, games["2"].away_id, games["2"].season) == ("14", "2", 2026)


def test_a_slates_own_boxes_reach_none_of_its_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Through build_form: 12-21 boxes present, different or absent give the same 12-21 rows."""
    earlier = [
        _game("1", "2026-12-18", "1", "2", season=2027),
        _game("2", "2026-12-19", "3", "4", (9.0, 4.0), season=2027),
    ]
    slate = [
        _game("3", "2026-12-21", "1", "3", season=2027),
        _game("4", "2026-12-21", "2", "4", season=2027),
    ]
    other = [
        replace(g, home=_box(g.home_id, 18.0, 4.0), away=_box(g.away_id, 1.0, 19.0), home_score=150.0)
        for g in slate
    ]
    empty = [sf.Game(g.event_id, g.date_et, g.season, g.home_id, g.away_id, False) for g in slate]
    live = pd.DataFrame(
        [
            {
                "event_id": "5",
                "date_et": "2026-12-21",
                "season": 2027,
                "home_id": "4",
                "away_id": "1",
                "neutral": False,
            }
        ]
    )
    next_day = _game("6", "2026-12-22", "1", "4", season=2027)
    monkeypatch.setattr(sf, "load_tuning", lambda games: {"grid": []})

    def build(day_games: list[sf.Game]) -> pd.DataFrame:
        monkeypatch.setattr(sf, "load_games", lambda: [*earlier, *day_games, next_day])
        return sf.build_form("2026-12-22", games=live)

    forms = [build(day_games) for day_games in (slate, other, empty)]
    rows = [f[f["date_et"] == "2026-12-21"].reset_index(drop=True) for f in forms]
    assert sorted(rows[0]["event_id"]) == ["3", "4", "5"]
    assert rows[0]["adj_off_home"].notna().all()
    for same_day in rows[1:]:
        pd.testing.assert_frame_equal(rows[0], same_day)
    # the scores do count from the next day on (the adjusted rating ignores how that night's shots fell)
    assert not np.allclose(forms[0]["raw_off_home"].iloc[-1], forms[1]["raw_off_home"].iloc[-1])
