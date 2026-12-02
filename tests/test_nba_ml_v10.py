"""Synthetic tests for the nba-ml-v10 feature path (quick 261202-ijd)."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from model_prediction.domain import EASTERN
from model_prediction.features.base import GameRecord
from model_prediction.features.schedule_load import team_schedule_load
from model_prediction.models import nba_ml_v10 as m

TEAMS = [f"Team {i}" for i in range(6)]


def _record(
    event_id: str,
    day: date,
    home: str,
    away: str,
    hs: int,
    aws: int,
    season: int | None,
    season_type: str = "regular-season",
    hour: int = 23,
) -> GameRecord:
    start = datetime(day.year, day.month, day.day, hour, 30, tzinfo=UTC)
    return GameRecord(
        event_id=event_id,
        event_start_utc=start.strftime("%Y-%m-%dT%H:%MZ"),
        league="NBA",
        away_team=away,
        home_team=home,
        away_score=aws,
        home_score=hs,
        season_type=season_type,
        season_year=season,
    )


def make_history(
    seasons: list[int], days: int = 60, with_season_year: bool = True, postseason_days: int = 0
) -> list[GameRecord]:
    """Three games a day among six teams, deterministic scores."""
    out: list[GameRecord] = []
    n = 0
    for s in seasons:
        first = date(s - 1, 10, 20)
        for d in range(days + postseason_days):
            day = first + timedelta(days=d)
            stype = "regular-season" if d < days else "post-season"
            order = TEAMS[d % 6 :] + TEAMS[: d % 6]
            for k in range(3):
                home, away = order[2 * k], order[2 * k + 1]
                n += 1
                hs = 100 + (n * 7) % 21
                aws = 98 + (n * 11) % 19
                if stype == "post-season":
                    hs, aws = 150, 140  # a recognisable postseason total
                out.append(_record(f"e{n}", day, home, away, hs, aws, s if with_season_year else None, stype))
    return sorted(out, key=lambda g: g.start)


def _target(day: date, home: str = "Team 0", away: str = "Team 1", season: int | None = 2024) -> m.TargetGame:
    start = datetime(day.year, day.month, day.day, 23, 30, tzinfo=UTC)
    return m.TargetGame("t1", start.strftime("%Y-%m-%dT%H:%MZ"), home, away, "regular-season", season)


def _before(history: list[GameRecord], day: date) -> list[GameRecord]:
    cutoff = datetime.combine(day, datetime.min.time(), tzinfo=EASTERN)
    return [g for g in history if g.start < cutoff]


def test_feature_names_pinned() -> None:
    assert len(m.FEATURE_NAMES) == 31
    assert len(set(m.FEATURE_NAMES)) == 31
    assert m.FEATURE_NAMES[0] == "elo_diff"
    assert m.FEATURE_NAMES[-1] == "days_into_season"
    assert m.LINE_AWARE_FEATURE_NAMES == (*m.FEATURE_NAMES, "line_margin", "line_total_rel")


def test_pit_violation_at_and_after_the_cutoff() -> None:
    history = make_history([2022, 2023, 2024])
    target_day = date(2024, 1, 10)
    early = _before(history, target_day)
    m.day_features(early, [_target(target_day)], target_day.isoformat())  # no raise
    midnight = datetime.combine(target_day, datetime.min.time(), tzinfo=EASTERN)
    at_cutoff = GameRecord(
        "x1",
        midnight.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "NBA",
        "Team 1",
        "Team 0",
        100,
        101,
        "regular-season",
        2024,
    )
    with pytest.raises(m.PITViolationError):
        m.day_features([*early, at_cutoff], [_target(target_day)], target_day.isoformat())
    later = _record("x2", target_day + timedelta(days=1), "Team 0", "Team 1", 100, 90, 2024)
    with pytest.raises(m.PITViolationError):
        m.day_features([*early, later], [_target(target_day)], target_day.isoformat())
    just_before = datetime.combine(target_day, datetime.min.time(), tzinfo=EASTERN) - timedelta(minutes=1)
    ok = GameRecord(
        "x3",
        just_before.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "NBA",
        "Team 1",
        "Team 0",
        100,
        101,
        "regular-season",
        2024,
    )
    m.day_features([*early, ok], [_target(target_day)], target_day.isoformat())  # a minute before is allowed


def test_window_membership_and_season_rules() -> None:
    history = make_history([2021, 2022, 2023, 2024])
    day = date(2024, 1, 5)
    rows, calls = m.day_features(_before(history, day), [_target(day)], day.isoformat())
    assert not calls
    row = rows[0]
    in_window = [g for g in _before(history, day) if (g.season_year or 0) >= 2022]
    assert row.window_games == len(in_window)  # season 2021 (Y-3) excluded, 2022 (Y-2) included
    assert row.window_min_season == 2022
    # date rule when season_year is missing: ET month >= 8 gives year + 1
    assert m.season_of(datetime(2020, 10, 15, 23, tzinfo=UTC)) == 2021
    assert m.season_of(datetime(2021, 3, 15, 23, tzinfo=UTC)) == 2021
    # the bubble: an October-2020 game with season_year 2020 stays in season 2020
    assert m.season_of(datetime(2020, 10, 5, 23, tzinfo=UTC), 2020) == 2020
    no_year = make_history([2021, 2022, 2023, 2024], with_season_year=False)
    rows2, calls2 = m.day_features(_before(no_year, day), [_target(day, season=None)], day.isoformat())
    assert not calls2 and rows2[0].window_games == row.window_games


def test_no_call_reasons_and_precedence() -> None:
    day = date(2024, 1, 5)
    # incomplete: no game of season <= 2021 in history
    short = make_history([2023, 2024])
    _, calls = m.day_features(_before(short, day), [_target(day)], day.isoformat())
    assert [c.reason for c in calls] == [m.NO_CALL_WINDOW_INCOMPLETE]
    # thin: complete (a 2021 game exists) but fewer than 300 regular-season games in the window
    thin = [*make_history([2021], days=1), *make_history([2022, 2023, 2024], days=20)]
    thin.sort(key=lambda g: g.start)
    _, calls = m.day_features(_before(thin, day), [_target(day)], day.isoformat())
    assert [c.reason for c in calls] == [m.NO_CALL_THIN_HISTORY]
    # incomplete wins over thin
    both = make_history([2024], days=5)
    _, calls = m.day_features(_before(both, date(2024, 12, 1)), [_target(date(2024, 12, 1))], "2024-12-01")
    assert calls[0].reason == m.NO_CALL_WINDOW_INCOMPLETE
    # team unseen: a team with no game in the window
    full = make_history([2021, 2022, 2023, 2024])
    rows, calls = m.day_features(
        _before(full, day), [_target(day, home="Team 0", away="Nowhere")], day.isoformat()
    )
    assert not rows and [c.reason for c in calls] == [m.NO_CALL_TEAM_UNSEEN]
    assert set(m.NO_CALL_REASONS) == {
        m.NO_CALL_WINDOW_INCOMPLETE,
        m.NO_CALL_THIN_HISTORY,
        m.NO_CALL_TEAM_UNSEEN,
    }


def test_vector_length_and_order() -> None:
    history = make_history([2021, 2022, 2023, 2024])
    day = date(2024, 1, 5)
    rows, _ = m.day_features(_before(history, day), [_target(day)], day.isoformat())
    values = rows[0].values
    assert len(values) == len(m.FEATURE_NAMES)
    named = dict(zip(m.FEATURE_NAMES, values, strict=True))
    assert named["postseason"] == 0.0
    assert named["league_total_baseline"] == rows[0].league_total_baseline
    assert named["days_into_season"] == float((day - date(2023, 10, 20)).days)
    assert all(isinstance(v, float) for v in values)


def test_target_has_no_score_fields_and_scores_cannot_matter() -> None:
    assert not {"home_score", "away_score", "margin", "total"} & set(m.TargetGame.__dataclass_fields__)
    history = make_history([2021, 2022, 2023, 2024])
    day = date(2024, 1, 5)
    a = _record("g", day, "Team 0", "Team 1", 90, 120, 2024)
    b = _record("g", day, "Team 0", "Team 1", 140, 80, 2024)
    assert m.target_from_record(a) == m.target_from_record(b)
    ra, _ = m.day_features(_before(history, day), [m.target_from_record(a)], day.isoformat())
    rb, _ = m.day_features(_before(history, day), [m.target_from_record(b)], day.isoformat())
    assert ra[0].values == rb[0].values


def test_total_baseline_uses_last_300_regular_season_games() -> None:
    history = make_history([2021, 2022, 2023, 2024], postseason_days=3)
    # the dataset has postseason games with total 290 inside seasons 2022..2024
    day = date(2024, 6, 20)
    rows, _ = m.day_features(_before(history, day), [_target(day)], day.isoformat())
    window = [g for g in _before(history, day) if (g.season_year or 0) >= 2022]
    regular = [g for g in window if g.season_type == "regular-season"][-300:]
    assert rows[0].league_total_baseline == pytest.approx(sum(g.total for g in regular) / 300)
    assert rows[0].league_total_baseline < 250  # postseason totals of 290 are ignored


def test_rest_and_back_to_back_match_schedule_load() -> None:
    history = make_history([2021, 2022, 2023, 2024])
    day = date(2024, 1, 5)
    hist = _before(history, day)
    target = _target(day)
    rows, _ = m.day_features(hist, [target], day.isoformat())
    named = dict(zip(m.FEATURE_NAMES, rows[0].values, strict=True))
    window = [g for g in hist if (g.season_year or 0) >= 2022]
    h = team_schedule_load(window, "Team 0", target.start)
    a = team_schedule_load(window, "Team 1", target.start)
    assert named["home_rest_days"] == h.rest_days_capped
    assert named["away_rest_days"] == a.rest_days_capped
    assert named["home_b2b"] == float(h.back_to_back)
    assert named["away_b2b"] == float(a.back_to_back)
    assert named["home_games_last_7"] == h.games_last_7_days
    assert named["away_games_last_7"] == a.games_last_7_days


def test_postgame_elo_canary_differs_from_the_real_feature() -> None:
    history = make_history([2021, 2022, 2023, 2024])
    day = date(2024, 1, 5)
    rec = _record("g", day, "Team 0", "Team 1", 150, 80, 2024)
    hist = _before(history, day)
    rows, _ = m.day_features(hist, [m.target_from_record(rec)], day.isoformat())
    post = m.postgame_elo_diffs(hist, [rec], day.isoformat())["g"]
    assert post is not None and post > rows[0].values[0]  # a big home win raises the home rating


def test_no_other_module_imports_nba_ml_v10() -> None:
    src = Path(__file__).resolve().parents[1] / "src" / "model_prediction"
    me = src / "models" / "nba_ml_v10.py"
    offenders: list[str] = []
    for path in src.rglob("*.py"):
        if path == me:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or "", *[a.name for a in node.names]]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            if any("nba_ml_v10" in n for n in names):
                offenders.append(str(path.relative_to(src)))
    assert not offenders, offenders
