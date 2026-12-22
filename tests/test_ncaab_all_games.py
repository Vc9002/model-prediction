"""The stored prediction for every NCAAB game (ROADMAP NCAAB-1): what is written, what is refused,
that it matches what the forecast serves, and that it can neither change nor break the daily run."""

from __future__ import annotations

import inspect
import json
import sqlite3
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
from test_ncaab_tier1_guardrails import START as GUARDRAIL_START
from test_ncaab_tier1_guardrails import _run_full

from model_prediction import ncaab_all_games as store
from model_prediction.cli import daily
from model_prediction.features.base import GameRecord
from model_prediction.models.ncaab_spread_v8 import LocalFeedCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ncaab_all_games_coverage import coverage, default_first, stored_pregame

NOW = datetime(2026, 12, 5, 15, 0, tzinfo=UTC)
TIP = (NOW + timedelta(hours=5)).isoformat()


def _history() -> list[GameRecord]:
    teams = ["Duke Blue Devils", "Kansas Jayhawks", "Purdue Boilermakers", "Houston Cougars"]
    return [
        GameRecord(
            str(i),
            (NOW - timedelta(days=3 + i)).isoformat(),
            "NCAAB",
            teams[i % 4],
            teams[(i + 1) % 4],
            68 + i % 7,
            72 + i % 5,
            season_type="regular-season",
            season_year=2027,
        )
        for i in range(24)
    ]


def _espn(event_id, away, home, *, start=TIP, state="pre", neutral=False):
    return {
        "id": event_id,
        "date": start,
        "season": {"slug": "regular-season"},
        "competitions": [
            {
                "neutralSite": neutral,
                "status": {"type": {"state": state}},
                "competitors": [
                    {"homeAway": "away", "team": {"displayName": away}},
                    {"homeAway": "home", "team": {"displayName": home}},
                ],
            }
        ],
    }


def _line(away, home, *, spread=None, total=None, start=TIP, neutral=False):
    return {
        "away": away,
        "home": home,
        "event_start_utc": start,
        "neutral_site": neutral,
        "spread_away_line": spread,
        "total_line": total,
    }


class _Spread:
    version = "ncaab-spread-v7"
    moneyline_version = "ncaab-moneyline-v7m"
    model_artifact_hash = "spread-hash"
    moneyline_artifact_hash = "moneyline-hash"
    team_priors: ClassVar[dict] = {"Duke Blue Devils": 1500.0, "Kansas Jayhawks": 1500.0}
    student_t_df = 8.0
    use_student_t_spreads = True
    last_margin_engine_summary: ClassVar[dict] = {"configured_engine": "v7", "games": 1}
    seen: ClassVar[list] = []

    def predict_games(self, history, upcoming):
        type(self).seen = list(upcoming)
        out = []
        for g in upcoming:
            out.append(
                SimpleNamespace(
                    event_id=g.event_id,
                    market_type="moneyline",
                    probabilities={"home": 0.6, "away": 0.4},
                    inference_inputs={"mean": 3.5, "sd": 11.0, "scale": 10.0},
                    feature_basis={"margin_engine": "v7", "current_season_sample": 6},
                )
            )
            if g.spread_away_line is not None:
                out.append(
                    SimpleNamespace(
                        event_id=g.event_id,
                        market_type="spread",
                        probabilities={"home": 0.45, "away": 0.55},
                        inference_inputs={"mean": 3.5},
                        feature_basis={},
                    )
                )
        return out


class _Total:
    version = "ncaab-total-v6"
    model_artifact_hash = "total-hash"

    def predict_games(self, history, upcoming):
        return [
            SimpleNamespace(
                event_id=g.event_id,
                market_type="total",
                probabilities={"over": 0.52, "under": 0.48},
                inference_inputs={
                    "mean": 141.0 if g.total_line else 138.0,
                    "sd": 15.0,
                    "raw_model_mean": 138.0,
                },
                feature_basis={},
            )
            for g in upcoming
        ]


def _registry(**ids):
    served = {
        "moneyline": "ncaab-moneyline-v7m",
        "spread": "ncaab-spread-v7",
        "total": "ncaab-total-v6",
        **ids,
    }
    return SimpleNamespace(
        champion=lambda sport, market: SimpleNamespace(available=True, model_id=served[market])
    )


def _capture(tmp_path, monkeypatch, events, lines=(), *, clock=lambda: NOW, registry=None, calibrators=None):
    monkeypatch.setattr(store.FeatureStore, "games_before", lambda *a: _history())
    monkeypatch.setattr(store, "_ncaab_serving_spread_model", lambda registry: _Spread())
    monkeypatch.setattr(store, "ncaab_total_model", _Total)
    return store.capture_ncaab_all_games(
        data_root=tmp_path,
        game_date="2026-12-05",
        served_lines=None if lines is None else list(lines),
        calibrators=calibrators,
        board={"events": events},
        registry=registry or _registry(),
        clock=clock,
    )


def _rows(tmp_path):
    connection = sqlite3.connect(store.store_path(tmp_path))
    connection.row_factory = sqlite3.Row
    try:
        return {r["event_id"]: dict(r) for r in connection.execute(f"SELECT * FROM {store.TABLE}")}
    finally:
        connection.close()


def test_every_pregame_board_game_is_stored_and_started_ones_are_not(tmp_path, monkeypatch):
    events = [
        _espn("1", "Duke Blue Devils", "Kansas Jayhawks"),
        _espn("2", "Purdue Boilermakers", "Nowhere State"),
        _espn("3", "Duke Blue Devils", "Houston Cougars", start=(NOW - timedelta(minutes=1)).isoformat()),
        _espn("4", "Kansas Jayhawks", "Houston Cougars", state="in"),
        {"id": "5"},
    ]
    result = _capture(tmp_path, monkeypatch, events)
    rows = _rows(tmp_path)
    assert sorted(rows) == ["1", "2"]
    assert (result["stored"], result["skipped_not_pregame"], result["skipped_unreadable"]) == (2, 2, 1)
    assert (rows["1"]["d1_matchup"], rows["2"]["d1_matchup"]) == (1, 0)
    assert rows["2"]["teams_in_history"] == 0
    assert rows["1"]["moneyline_model_id"] == "ncaab-moneyline-v7m"
    assert rows["1"]["spread_artifact_hash"] == "spread-hash"


def test_unlisted_game_gets_no_line_and_no_cover_or_over_probability(tmp_path, monkeypatch):
    _capture(tmp_path, monkeypatch, [_espn("1", "Duke Blue Devils", "Kansas Jayhawks")])
    row = _rows(tmp_path)["1"]
    assert row["line_status"] == store.LINE_NONE
    assert row["spread_away_line"] is None and row["total_line"] is None
    assert sorted(json.loads(row["markets_json"])) == ["moneyline"]
    assert row["total_mean"] == row["total_raw_mean"] == 138.0


def test_priced_lines_attach_only_to_the_same_pairing_in_the_same_orientation(tmp_path, monkeypatch):
    events = [
        _espn("1", "Duke Blue Devils", "Kansas Jayhawks"),
        _espn("2", "Purdue Boilermakers", "Houston Cougars"),
        _espn("3", "Duke Blue Devils", "Houston Cougars"),
    ]
    lines = [
        _line("Duke Blue Devils", "Kansas Jayhawks", spread=4.5, neutral=True),
        _line("Duke Blue Devils", "Kansas Jayhawks", total=145.5),
        _line("Houston Cougars", "Purdue Boilermakers", spread=-2.5, total=131.5),
        _line("Duke Blue Devils", "Houston Cougars", spread=1.5, start=(NOW + timedelta(days=2)).isoformat()),
    ]
    result = _capture(tmp_path, monkeypatch, events, lines)
    rows = _rows(tmp_path)
    assert (rows["1"]["spread_away_line"], rows["1"]["total_line"], rows["1"]["neutral_site"]) == (
        4.5,
        145.5,
        1,
    )
    assert sorted(json.loads(rows["1"]["markets_json"])) == ["moneyline", "spread", "total"]
    # Home and away swapped: a spread line would price the wrong side, so only the total is used.
    assert rows["2"]["line_status"] == store.LINE_FLIPPED
    assert (rows["2"]["spread_away_line"], rows["2"]["total_line"]) == (None, 131.5)
    # Same teams two days later is a different game.
    assert rows["3"]["line_status"] == store.LINE_NONE
    assert (result["line_polymarket_main"], result["line_orientation_flipped"], result["line_unlisted"]) == (
        1,
        1,
        1,
    )


def test_upcoming_games_do_not_carry_the_espn_id_into_the_models(tmp_path, monkeypatch):
    _capture(tmp_path, monkeypatch, [_espn("401", "Duke Blue Devils", "Kansas Jayhawks")])
    assert [g.event_id for g in _Spread.seen] == ["allgames:401"]


def test_a_repeat_adds_nothing_and_a_later_run_adds_a_second_observation(tmp_path, monkeypatch):
    events = [_espn("1", "Duke Blue Devils", "Kansas Jayhawks")]
    assert _capture(tmp_path, monkeypatch, events)["stored"] == 1
    assert _capture(tmp_path, monkeypatch, events)["stored"] == 0
    assert _capture(tmp_path, monkeypatch, events, clock=lambda: NOW + timedelta(hours=1))["stored"] == 1


def test_the_clock_is_read_after_the_board_so_a_game_tipping_in_between_is_excluded(tmp_path, monkeypatch):
    start = NOW + timedelta(seconds=1)
    calls: list[str] = []

    class _Board:
        def scoreboard(self, *args):
            calls.append("board")
            return {"events": [_espn("1", "Duke Blue Devils", "Kansas Jayhawks", start=start.isoformat())]}

    def clock():
        calls.append("clock")
        return NOW + timedelta(seconds=2 * calls.count("board"))

    monkeypatch.setattr(store, "ESPNClient", _Board)
    monkeypatch.setattr(store.FeatureStore, "games_before", lambda *a: _history())
    result = store.capture_ncaab_all_games(data_root=tmp_path, game_date="2026-12-05", clock=clock)
    assert calls == ["board", "clock"]
    assert (result["stored"], result["skipped_not_pregame"]) == (0, 1)


def test_a_champion_the_models_cannot_execute_stores_nothing(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="total champion"):
        _capture(
            tmp_path,
            monkeypatch,
            [_espn("1", "Duke Blue Devils", "Kansas Jayhawks")],
            registry=_registry(total="ncaab-total-v9"),
        )
    assert not store.store_path(tmp_path).exists()


def test_coverage_counts_the_last_pretip_row_and_never_a_row_from_after_the_tip(tmp_path, monkeypatch):
    events = [_espn("1", "Duke Blue Devils", "Kansas Jayhawks")]
    _capture(tmp_path, monkeypatch, events, [_line("Duke Blue Devils", "Kansas Jayhawks", spread=4.5)])
    _capture(tmp_path, monkeypatch, events, clock=lambda: NOW + timedelta(hours=1))
    connection = sqlite3.connect(store.store_path(tmp_path))
    with connection:
        connection.execute(
            f"UPDATE {store.TABLE} SET event_start_utc = ? WHERE observed_at_utc = ?",
            ((NOW - timedelta(days=1)).isoformat(), NOW.isoformat()),
        )
    connection.close()
    stored = stored_pregame(store.store_path(tmp_path))
    assert stored == {"1": False}  # the surviving pre-tip row is the later one, which had no line

    finals = [
        GameRecord("1", TIP, "NCAAB", "Duke Blue Devils", "Kansas Jayhawks", 1, 2),
        GameRecord("2", TIP, "NCAAB", "Kansas Jayhawks", "Duke Blue Devils", 1, 2),
        GameRecord("3", TIP, "NCAAB", "Duke Blue Devils", "Nowhere State", 1, 2),
    ]
    assert coverage(finals, stored, _Spread.team_priors, "2026-12-01", "9999-12-31") == [
        ("2026-12-05", 2, 1, 0)
    ]


def test_a_shared_database_without_the_table_reads_as_nothing_stored(tmp_path):
    path = store.store_path(tmp_path)
    assert stored_pregame(path) == {}
    path.parent.mkdir(parents=True)
    connection = sqlite3.connect(path)
    with connection:
        connection.execute("CREATE TABLE something_else (id INTEGER)")
    connection.close()
    assert stored_pregame(path) == {}


def test_the_forecast_reports_the_lines_it_priced_and_the_store_attaches_them(tmp_path, monkeypatch):
    lines = _run_full(tmp_path, monkeypatch)["served_main_lines"]
    assert sorted((e["spread_away_line"] or 0, e["total_line"] or 0) for e in lines) == [(0, 145.5), (5.5, 0)]
    assert {(e["away"], e["home"]) for e in lines} == {("Away", "Home")}
    matched = store.line_for({"away": "Away", "home": "Home", "start": GUARDRAIL_START}, lines)
    assert (matched["line_status"], matched["spread_away_line"], matched["total_line"]) == (
        store.LINE_PRICED,
        5.5,
        145.5,
    )


@pytest.mark.parametrize(
    ("forecast", "expected"),
    [
        ({"ncaab": {"status": "ok", "served_main_lines": [{"x": 1}]}}, [{"x": 1}]),
        # A ledger error after pricing: the lines were still priced.
        ({"ncaab": {"status": "error", "served_main_lines": [{"x": 1}]}}, [{"x": 1}]),
        ({"ncaab": {"status": "ok"}}, []),
        ({"ncaab": {"status": "error", "reason": "slate failed"}}, None),
        ({"ncaab": {"status": "data_unavailable"}}, None),
        ({}, None),
    ],
)
def test_daily_inputs_tell_a_failed_forecast_from_an_empty_listing(tmp_path, monkeypatch, forecast, expected):
    monkeypatch.setattr(store, "serving_calibrators", lambda root: {"moneyline": "as-served"})
    lines, calibrators = daily._ncaab_all_games_inputs({"models": {"NCAAB": {}}}, tmp_path, forecast)
    assert lines == expected
    assert calibrators == {"moneyline": "as-served"}
    assert "served_main_lines" not in forecast.get("ncaab", {})


def test_a_failed_forecast_is_not_recorded_as_polymarket_listing_nothing(tmp_path, monkeypatch):
    result = _capture(tmp_path, monkeypatch, [_espn("1", "Duke Blue Devils", "Kansas Jayhawks")], None)
    assert _rows(tmp_path)["1"]["line_status"] == store.LINE_UNKNOWN
    assert result["line_forecast_unavailable"] == 1


def test_served_probabilities_use_the_calibrators_handed_in_not_a_later_refit(tmp_path, monkeypatch):
    class _Halve:
        metadata = SimpleNamespace(calibration_method="beta", artifact_hash="as-served-hash")

        def transform(self, value):
            return value / 2

    def refit(*args, **kwargs):
        raise AssertionError("the calibrator files must not be read again")

    monkeypatch.setattr(store, "serving_calibrators", refit)
    identity = SimpleNamespace(transform=lambda value: value)
    _capture(
        tmp_path,
        monkeypatch,
        [_espn("1", "Duke Blue Devils", "Kansas Jayhawks")],
        calibrators={"moneyline": _Halve(), "spread": identity, "total": identity},
    )
    moneyline = json.loads(_rows(tmp_path)["1"]["markets_json"])["moneyline"]
    assert moneyline["served"] == {"home": 0.3, "away": 0.2}
    assert moneyline["raw"] == {"home": 0.6, "away": 0.4}
    assert moneyline["calibration_artifact_hash"] == "as-served-hash"


def test_the_daily_run_takes_the_inputs_before_calibration_and_stores_after_the_buyer():
    source = inspect.getsource(daily.run_daily)
    taken = source.index("_ncaab_all_games_inputs(config, data_directory, forecast_result)")
    refit = source.index("run_full_calibration_pipeline(")
    buyer = source.index("_run_auto_buyer_steps(")
    stored = source.index("_run_ncaab_all_games(")
    assert taken < refit < buyer < stored
    assert "ncaab_served_lines, ncaab_calibrators\n" in source[stored : stored + 200]
    assert '"step3c_ncaab_all_games": ncaab_all_games_result' in source


def test_coverage_starts_the_day_after_the_part_covered_first_day():
    assert default_first(["2026-12-05", "2026-12-04"]) == "2026-12-05"


def test_daily_step_never_raises_and_honours_the_sport_switch(tmp_path, monkeypatch):
    def boom(**kwargs):
        raise MemoryError("no memory")

    monkeypatch.setattr(store, "capture_ncaab_all_games", boom)
    enabled = {"models": {"NCAAB": {}}}
    assert daily._run_ncaab_all_games(enabled, tmp_path, "2026-12-05", []) == {"status": "error"}
    disabled = {"models": {"NCAAB": {"daily_forecast_enabled": False}}}
    assert daily._run_ncaab_all_games(disabled, tmp_path, "2026-12-05", [])["status"] == "skipped"
    assert "step3c_ncaab_all_games" not in daily._material_daily_errors(
        {"step3c_ncaab_all_games": {"status": "error"}}
    )


def test_real_champions_give_the_same_margin_alone_and_inside_a_batch(tmp_path, monkeypatch):
    """The store predicts a different batch from the forecast's, so a game's numbers must not depend on it."""
    monkeypatch.setattr(store.FeatureStore, "games_before", lambda *a: _history())
    pair = _espn("1", "Duke Blue Devils", "Kansas Jayhawks")
    other = _espn("2", "Purdue Boilermakers", "Houston Cougars")
    lines = [_line("Duke Blue Devils", "Kansas Jayhawks", spread=4.5, total=145.5)]

    def run(root, events):
        store.capture_ncaab_all_games(
            data_root=root,
            game_date="2026-12-05",
            served_lines=lines,
            board={"events": events},
            clock=lambda: NOW,
        )
        return _rows(root)["1"]

    alone = run(tmp_path / "alone", [pair])
    batched = run(tmp_path / "batched", [other, pair])
    assert alone["margin_engine"] == batched["margin_engine"] == "v11"
    for key in ("margin_mean", "margin_scale", "home_win_probability_raw", "total_mean", "total_raw_mean"):
        assert alone[key] == batched[key], key
    assert alone["moneyline_model_id"] == "ncaab-spread-v11"


def _feed_cache(tmp_path, *, boxes="boxes", players="players", arenas="arenas.json", root="root", stats=()):
    return LocalFeedCache(
        SimpleNamespace(stats=dict(stats)),
        stats_root=tmp_path / root,
        boxscores_roots=[tmp_path / boxes],
        player_boxes_roots=[tmp_path / players],
        arenas_path=tmp_path / arenas,
    )


@pytest.mark.parametrize(
    "differs",
    [{}, {"boxes": "b2"}, {"players": "p2"}, {"arenas": "a2"}, {"root": "r2"}, {"stats": {"1": None}}],
)
def test_the_total_champion_reads_the_spread_cache_only_when_both_read_the_same_files(tmp_path, differs):
    donor = _feed_cache(tmp_path)
    own = _feed_cache(tmp_path, **differs)
    total = SimpleNamespace(_core=SimpleNamespace(_feeds=own))

    store._share_feed_cache(SimpleNamespace(feeds=donor), total)

    assert total._core._feeds is (own if differs else donor)


def test_a_capture_shares_the_spread_champions_feed_cache(tmp_path, monkeypatch):
    donor = _feed_cache(tmp_path)
    core = SimpleNamespace(_feeds=_feed_cache(tmp_path))
    monkeypatch.setattr(_Spread, "feeds", donor, raising=False)
    monkeypatch.setattr(_Total, "_core", core, raising=False)

    _capture(tmp_path, monkeypatch, [_espn("1", "Duke Blue Devils", "Kansas Jayhawks")])

    assert core._feeds is donor
