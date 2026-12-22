"""Changed quotes change no input row, on real captured records; a line let in on purpose does.

Real windows of every raw source are copied to a temp tree with a line, total, moneyline, consensus and
Polymarket block written into each record (the box captures' own odds blocks are overwritten). The real
loaders then run on the copy, twice with different quotes. Skipped where the untracked data is absent.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from model_prediction.data_sources import espn
from model_prediction.features.nba_player_ratings import GameBox
from scripts.nba_research.pure_prob_v1 import inputs

pytestmark = pytest.mark.skipif(
    not (inputs.PLAYER / "box_games.jsonl").exists() or not inputs.BOX_CACHE.exists(),
    reason="untracked research data not present",
)

# (first day, slate day, live report days copied). "holdout-edge" covers the research box file, the
# research injury index, the raw report months and both score files; "live" covers the box cache,
# the live report store and the current season.
WINDOWS = {
    "holdout-edge": ("2026-02-01", "2026-03-10", ()),
    "live": ("2026-10-20", "2026-12-18", ("2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18")),
}
GAME_FILES = ("research/nba_v10/games/scoreboard_index.jsonl", "historical/nba_games_all.jsonl")


def _quotes(line: float) -> dict:
    odds = {"spread": line, "overUnder": 220 + line, "homeTeamOdds": {"moneyLine": int(100 * line)}}
    return {
        "odds": [odds],
        "pickcenter": [odds],
        "againstTheSpread": [odds],
        "winprobability": [{"homeWinPercentage": 0.5 + line / 100}],
        "spread": line,
        "total_line": 220 + line,
        "home_moneyline": int(100 * line),
        "consensus": {"spread": line, "total": 220 + line},
        "polymarket": {"spread": line, "mid": 0.5 + line / 100},
    }


def _read(path: Path, keep) -> list[dict]:
    return [r for r in inputs._jsonl(path) if keep(r)]


def _write(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in records)


@pytest.fixture(scope="module", params=list(WINDOWS))
def window(request) -> dict:
    """The real records of one date window, read once."""
    first, slate_day, live_days = WINDOWS[request.param]
    after = inputs._shift(slate_day, 1)

    def in_days(key: str, chars: int = 10):
        # The UTC date of a tip can be one day after its ET date.
        return lambda r: first <= str(r.get(key) or "")[:chars] <= after

    files = {f"data/{name}": None for name in GAME_FILES}
    for name in GAME_FILES:
        key = "scoreboard_date" if "index" in name else "event_start_utc"
        files[f"data/{name}"] = _read(inputs.DATA / name, in_days(key))
    files["player/box_games.jsonl"] = _read(inputs.PLAYER / "box_games.jsonl", in_days("date"))
    files["player/injury_index.jsonl"] = _read(inputs.PLAYER / "injury_index.jsonl", in_days("game_date"))
    for month in sorted({first[:7], slate_day[:7], inputs._shift(first, 31)[:7]}):
        source = inputs.RAW_REPORTS / f"{month}.jsonl.gz"
        files[f"raw/{source.name}"] = _read(source, in_days("game_date"))
    ids = {str(r.get("event_id")) for rows in files.values() for r in rows}
    files["box_cache.jsonl"] = _read(inputs.BOX_CACHE, lambda r: str(r.get("event_id")) in ids)
    for day in live_days:
        for name in ("reports.jsonl", "rows.jsonl"):
            files[f"live/{day}/{name}"] = _read(inputs.LIVE_REPORTS / day / name, lambda r: True)
    captures = {}
    for event_id in sorted(ids):
        path = inputs.BOX_CAPTURES / f"{event_id}.json"
        if path.exists():
            captures[event_id] = json.loads(path.read_text(encoding="utf-8"))
    return {"files": files, "captures": captures, "slate_day": slate_day, "name": request.param}


def _scoreboard(games: list[GameBox], line: float) -> dict:
    types = {v: k for k, v in inputs._ESPN_SEASON_TYPES.items()}

    def side(where: str, team: str, name: str) -> dict:
        return {"homeAway": where, "team": {"id": team, "displayName": name}} | _quotes(line)

    events = [
        {
            "id": g.event_id,
            "date": g.start_utc,
            "season": {"year": g.season_year, "type": types[g.season_type]},
            "competitions": [
                {"competitors": [side("home", g.home_id, g.home_name), side("away", g.away_id, g.away_name)]}
                | _quotes(line)
            ],
        }
        | _quotes(line)
        for g in games
    ]
    return {"events": events}


def _build(window: dict, root: Path, line: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """History and slate rows from a copy of the window that quotes ``line`` everywhere."""
    for name, records in window["files"].items():
        _write(root / name, [r | _quotes(line) for r in records])
    for event_id, capture in window["captures"].items():
        payload = capture["payload"] | _quotes(line)
        competition = payload["header"]["competitions"][0] | _quotes(line)
        payload["header"] = payload["header"] | {"competitions": [competition]}
        path = root / "captures" / f"{event_id}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(capture | {"payload": payload} | _quotes(line)), encoding="utf-8")
    slate_day = window["slate_day"]
    with pytest.MonkeyPatch.context() as patch:
        for attr, value in {
            "DATA": root / "data",
            "PLAYER": root / "player",
            "RAW_REPORTS": root / "raw",
            "LIVE_REPORTS": root / "live",
            "BOX_CACHE": root / "box_cache.jsonl",
            "BOX_CAPTURES": root / "captures",
            "CACHE": root / "cache",
        }.items():
            patch.setattr(inputs, attr, value)
        inputs._research_games.cache_clear()
        inputs._report_rows.cache_clear()
        try:
            history = inputs.build_history(slate_day)
            games = [g for g in inputs.load_games(slate_day) if g.date == slate_day]
            patch.setattr(espn.ESPNClient, "scoreboard", lambda self, league, day: _scoreboard(games, line))
            schedule, _ = inputs.espn_schedule(slate_day)
            slate = inputs.build_slate(
                slate_day,
                datetime.fromisoformat(f"{slate_day}T00:00:00+00:00").astimezone(UTC) + timedelta(days=30),
                schedule=schedule,
                neutral=inputs.neutral_flags(schedule),
            )
        finally:
            inputs._research_games.cache_clear()
            inputs._report_rows.cache_clear()
    return history, slate


def test_changed_quotes_change_no_input_row(window: dict, tmp_path: Path) -> None:
    a_history, a_slate = _build(window, tmp_path / "a", -3.5)
    b_history, b_slate = _build(window, tmp_path / "b", 11.0)
    # Real rows, with the player and injury layers live, or the comparison would prove nothing.
    assert len(a_history) > 100 and len(a_slate) > 0
    assert a_history["S_home"].notna().any() and a_history["injury_known"].any()
    assert a_slate["S_home"].notna().any()
    pd.testing.assert_frame_equal(a_history, b_history)
    pd.testing.assert_frame_equal(a_slate, b_slate)


@pytest.mark.parametrize("leak", ["score", "player minutes"])
def test_a_line_let_in_on_purpose_is_caught(window: dict, tmp_path: Path, monkeypatch, leak: str) -> None:
    """The comparison above must fail for a loader that reads a quote."""

    def poisoned(build):
        def wrapped(row, *players):
            game = build(row, *players)
            line = float(row.get("spread", 0.0))
            if leak == "score":
                return replace(game, home_score=game.home_score + round(line))
            if game.players is None:
                return game
            moved = tuple(
                replace(p, minutes=p.minutes + abs(line) * (i % 3)) for i, p in enumerate(game.players)
            )
            return replace(game, players=moved)

        return wrapped

    schedule = inputs._schedule_after_holdout

    def quoted_schedule(data: Path, before: str) -> list[dict]:
        # The real loader keeps only named fields, so the leak has to start here, at the raw file.
        line = next(inputs._jsonl(data / GAME_FILES[1]))["spread"]
        return [r | {"spread": line} for r in schedule(data, before)]

    monkeypatch.setattr(inputs, "_schedule_after_holdout", quoted_schedule)
    monkeypatch.setattr(inputs, "_game_box", poisoned(inputs._game_box))
    monkeypatch.setattr(inputs, "game_from_row", poisoned(inputs.game_from_row))
    a_history, a_slate = _build(window, tmp_path / "a", -3.5)
    b_history, b_slate = _build(window, tmp_path / "b", 11.0)
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(a_history, b_history)
    if leak == "player minutes":  # slate rows carry no scores; the ratings behind them must move
        with pytest.raises(AssertionError):
            pd.testing.assert_frame_equal(a_slate, b_slate)
