import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from model_prediction.runtime_ledger_store import _SCHEMA

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location(
        "accuracy_scorecard", ROOT / "scripts" / "accuracy_scorecard.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def _payload(p, home, away, **features) -> str:
    return json.dumps(
        {
            "model_probability": str(p),
            "home_score": str(home),
            "away_score": str(away),
            "model_input_snapshot_json": json.dumps({"features": features}),
        }
    )


def _row(event, created, p=0.6, result="win", home=100, away=90, market="spread", **features):
    return (
        "nba",
        market,
        "m",
        event,
        created,
        "2026-11-10T00:00:00Z",
        result,
        _payload(p, home, away, **features),
    )


def test_only_the_last_decision_made_before_the_start_counts():
    card = _script()
    rows = [
        _row("e1", "2026-11-09T10:00:00Z", p=0.70),
        _row("e1", "2026-11-09T20:00:00Z", p=0.55),
        _row("e1", "2026-11-10T00:30:00Z", p=0.99),  # after the start
        _row("e2", "2026-11-10T00:00:00Z", p=0.99),  # at the start
    ]
    ((key, games),) = card.last_pregame_games(rows).items()
    assert key == ("nba", "spread", "m")
    assert [g.probability for g in games] == [0.55]


def test_scores_use_the_selected_side_and_the_models_own_number():
    card = _script()
    rows = [
        _row("e1", "2026-11-09T10:00:00Z", p=0.6, result="win", home=100, away=90, expected_margin=7.0),
        _row("e2", "2026-11-09T10:00:00Z", p=0.7, result="loss", home=80, away=90, expected_margin=-4.0),
        _row("e3", "2026-11-09T10:00:00Z", p=0.5, result="push", home=90, away=90, expected_margin=2.0),
    ]
    (games,) = card.last_pregame_games(rows).values()
    s = card.score(games)
    assert (s["games"], s["scored"], s["wins"], s["numbered"]) == (3, 2, 1, 3)
    assert s["hit"] == 0.5 and s["stated"] == pytest.approx(0.65) and s["gap"] == pytest.approx(0.15)
    assert s["brier"] == pytest.approx((0.16 + 0.49) / 2)
    assert s["mae"] == pytest.approx((3 + 6 + 2) / 3) and s["bias"] == pytest.approx((-3 + 6 + 2) / 3)
    assert s["interval"] is None  # one game day cannot give an interval


def test_a_total_row_is_scored_against_the_total():
    card = _script()
    rows = [_row("e1", "2026-11-09T10:00:00Z", market="total", home=110, away=100, expected_total=205.0)]
    (games,) = card.last_pregame_games(rows).values()
    assert (games[0].predicted, games[0].actual) == (205.0, 210.0)


def test_the_database_is_read_only_and_limited_to_the_serving_model(tmp_path):
    card = _script()
    db = tmp_path / "ledgers.db"
    conn = sqlite3.connect(db)
    conn.executescript(_SCHEMA)
    for i, model in enumerate(("serving", "other")):
        conn.execute(
            "INSERT INTO ledger_records (pick_id, operation_id, ledger_tier, sport, event_id, event_start_utc, "
            "market_type, model_id, status, result, created_at_utc, decision_payload_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                f"p{i}",
                f"o{i}",
                "flat",
                "nba",
                f"e{i}",
                "2026-11-10T00:00:00Z",
                "spread",
                model,
                "settled",
                "win",
                "2026-11-09T00:00:00Z",
                _payload(0.6, 1, 0),
            ),
        )
    conn.commit()
    conn.close()
    before = db.read_bytes()
    rows = card.read_rows(db, {("nba", "spread"): "serving"}, "2026-08-01")
    assert [r[2] for r in rows] == ["serving"]
    assert db.read_bytes() == before


@pytest.mark.parametrize(
    "market, snapshot, expected",
    [
        # NCAAF prices from the recalibrated team means, not the raw projection kept in features
        (
            "spread",
            {
                "inference_inputs": {"mu_home": 26.1, "mu_away": 13.3},
                "features": {"projected_margin_home": 10.0},
            },
            12.8,
        ),
        (
            "total",
            {"inference_inputs": {"mu_home": 26.1, "mu_away": 13.3}, "features": {"projected_total": 40.9}},
            39.4,
        ),
        ("total", {"inference_inputs": {"mean": 42.16, "line": 43.5}}, 42.16),
        ("moneyline", {"inference_inputs": {"mean": 99.0}, "features": {"expected_margin": -6.2}}, -6.2),
        ("spread", {"blended_mean": 9.13}, 9.13),
        ("spread", {"features": {"projected_margin_home": 10.0}}, None),
    ],
)
def test_the_predicted_number_is_the_one_the_row_was_priced_from(market, snapshot, expected):
    got = _script().predicted_number(market, snapshot)
    assert got == (None if expected is None else pytest.approx(expected))


def test_shrink_is_fitted_on_earlier_days_only_and_finds_a_useless_probability():
    card = _script()
    games = [
        card.Game(f"2026-11-{day:02d}", 0.7, i % 2 == 0, None, None)
        for day in range(1, 12)
        for i in range(40)
    ]
    result = card.walk_forward_shrink(games, before="2026-11-11")
    assert result["served"]["scored"] == 40 * 7  # days 1-3 only train; day 11 is left out
    assert result["shrunk"]["brier"] == pytest.approx(0.25, abs=1e-3)
    assert result["served"]["brier"] == pytest.approx(0.29)
    assert result["slope"] == pytest.approx(0.0, abs=0.02)
    assert card.walk_forward_shrink(games[:100]) is None
    # a scored day unlike the days before it: its own results must not reach its slope
    surprise = games[:120] + [card.Game("2026-11-04", 0.7, True, None, None) for _ in range(40)]
    assert card.walk_forward_shrink(surprise)["shrunk"]["brier"] == pytest.approx(0.25, abs=1e-3)


def test_a_champion_without_rows_is_named_in_the_report():
    card = _script()
    report = card.render({}, "2026-08-01", {("mlb", "total"): "served-total"})
    assert "MLB total (`served-total`)" in report and "NRFI is not scored" in report
