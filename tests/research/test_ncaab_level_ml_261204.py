"""NCAAB-5 / NCAAB-6 level and moneyline-map study: the sealed-season guard and the point-in-time rules.

Synthetic data only; no research archive is read."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "src", REPO / "scripts" / "ncaab_research" / "level_ml_261204"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import lm_data as data
import lm_level as level
import lm_ml as ml


@pytest.mark.parametrize(
    ("day", "season"),
    [("2026-07-01", None), ("2026-11-03", 2027), ("2027-03-15", 2026), ("2026-03-15", 2027), ("", None)],
)
def test_guard_raises_on_sealed_or_unreadable_games(day, season):
    with pytest.raises(data.SealedDataError):
        data.assert_unsealed(day, season)


def test_guard_passes_the_last_open_day():
    data.assert_unsealed("2026-06-30", 2026)
    data.assert_unsealed("2026-04-06T21:00Z", 2026)


def test_sealed_lines_are_dropped_before_they_are_parsed(tmp_path):
    path = tmp_path / "rows.jsonl"
    # The sealed line is deliberately not valid JSON: parsing it at all would raise.
    path.write_text(
        '{"date":"2026-03-01","season_year":2026}\n{"date":"2026-11-03",BROKEN\n', encoding="utf-8"
    )
    assert [r["date"] for r in data.iter_open_records(path, "date")] == ["2026-03-01"]


def test_a_line_without_a_date_fails_closed(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"season_year":2026}\n', encoding="utf-8")
    with pytest.raises(data.SealedDataError):
        list(data.iter_open_records(path, "date"))


def test_a_sealed_season_dated_before_the_seal_still_raises(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"date":"2026-03-01","season_year":2027}\n', encoding="utf-8")
    with pytest.raises(data.SealedDataError):
        list(data.iter_open_records(path, "date"))


def _row(event: str, day: str, season: int, y: int, *, r: float = 140.0, sample: int = 12, d1: bool = True):
    return {
        "event_id": event,
        "date": day,
        "season_year": season,
        "R": r,
        "E": r,
        "S": 18.0,
        "sample": sample,
        "close": 141.5,
        "y": y,
        "p_over": 0.47,
        "p_under": 0.53,
        "p_push": 0.0,
        "d1": d1,
    }


def _data_root(tmp_path: Path) -> Path:
    (tmp_path / "total_v6_1").mkdir()
    rows = [_row("1", "2026-03-01", 2026, 150), _row("2", "2026-11-03", 2027, 150)]
    (tmp_path / "total_v6_1" / "history_rows.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows), encoding="utf-8"
    )
    comps = [
        {"event_id": "1", "day": "2026-03-01", "season_year": 2026, "d1_home": True, "d1_away": True},
        {"event_id": "2", "day": "2026-11-03", "season_year": 2027, "d1_home": True, "d1_away": True},
    ]
    (tmp_path / "v7ms_components.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in comps), encoding="utf-8"
    )
    return tmp_path


def test_total_loader_returns_prior_seasons_only_and_refuses_sealed_requests(tmp_path):
    root = _data_root(tmp_path)
    assert [r["event_id"] for r in data.load_total_rows(root, max_season=2026)] == ["1"]
    assert "y" not in data.load_total_rows(root, max_season=2026, outcomes=False)[0]
    with pytest.raises(data.SealedDataError):
        data.load_total_rows(root, max_season=2027)
    with pytest.raises(data.SealedDataError):
        data.load_total_rows(root, max_season=2026, last_day="2026-11-01")


def test_score_loader_drops_the_sealed_season(tmp_path):
    def day(date: str, event: str, season: int) -> str:
        ev = {
            "event_id": event,
            "season_year": season,
            "completed": True,
            "home_score": 80,
            "away_score": 70,
            "home_team": "A",
            "away_team": "B",
            "neutral": False,
            "start_utc": f"{date}T23:00Z",
        }
        return json.dumps({"date": date, "http_status": 200, "events": [ev]}, separators=(",", ":"))

    path = tmp_path / "scoreboard.jsonl"
    path.write_text(
        day("2026-03-01", "1", 2026) + "\n" + day("2026-11-03", "2", 2027) + "\n", encoding="utf-8"
    )
    assert list(data.load_scores(path, max_season=2026)) == ["1"]
    assert data.load_scores(path, max_season=2025) == {}
    with pytest.raises(data.SealedDataError):
        data.load_scores(path, max_season=2027)
    with pytest.raises(data.SealedDataError):
        data.load_ml_predictions(max_season=2027)


def test_scoring_refuses_a_sealed_row_handed_to_it_directly():
    rows = [_row("1", "2026-11-03", 2027, 150), _row("2", "2026-11-04", 2027, 130)]
    arms = {"v6": {"mean": np.array([140.0, 140.0]), "ou_sd": np.array([18.0, 18.0]), "raw": np.zeros(2)}}
    with pytest.raises(data.SealedDataError):
        level.score_window(rows, arms, np.array([True, True]), ("v6",), ())
    a = {"day": np.array(["2026-11-03"]), "season": np.array([2027]), "y": np.array([1])}
    with pytest.raises(data.SealedDataError):
        ml.score_window(a, {"raw": np.array([0.6])}, np.array([True]))


def test_offset_uses_only_earlier_days_of_the_same_season():
    rows = [
        _row("a", "2025-03-01", 2025, 190),  # earlier season: never carried over
        _row("b", "2025-11-10", 2026, 150),
        _row("c", "2025-11-10", 2026, 154),
        _row("x", "2025-11-10", 2026, 200, d1=False),  # non-D1 never enters the pool
        _row("d", "2025-11-11", 2026, 120),
        _row("e", "2025-11-30", 2026, 140),
    ]
    got = level.trailing_offsets(rows, "std", 2.0)
    assert got[1] == got[2] == got[3] == 0.0  # same-day results are not "before"
    assert got[4] == pytest.approx((10 + 14) / (2 + 2.0))
    assert got[5] == pytest.approx((10 + 14 - 20) / (3 + 2.0))
    assert level.trailing_offsets(rows, "w14", 2.0)[5] == 0.0  # 19 and 20 days old
    half = level.trailing_offsets(rows, "h14", 2.0)[5]
    w20, w19 = 0.5 ** (20 / 14), 0.5 ** (19 / 14)
    assert half == pytest.approx((w20 * 24 - w19 * 20) / (2 * w20 + w19 + 2.0))
    changed = [dict(r) for r in rows]
    changed[5]["y"] = 999
    changed[4]["y"] = 999
    assert level.trailing_offsets(changed, "std", 2.0)[4] == got[4]


def test_walk_forward_map_never_sees_its_own_season():
    rng = np.random.default_rng(1)
    n = 600
    season = np.repeat([2023, 2024, 2025], n // 3)
    p = rng.uniform(0.1, 0.9, n)
    a = {
        "p": p,
        "y": (rng.uniform(size=n) < p).astype(int),
        "season": season,
        "neutral": rng.uniform(size=n) < 0.2,
    }
    flipped = {**a, "y": np.where(season == 2025, 1 - a["y"], a["y"])}
    for name in ml.MAPS:
        first, _ = ml.walk_forward(a, name, (2025,))
        second, _ = ml.walk_forward(flipped, name, (2025,))
        np.testing.assert_allclose(first[season == 2025], second[season == 2025])
        assert np.isnan(first[season != 2025]).all()


def test_selection_refuses_the_final_season():
    with pytest.raises(ValueError, match="2025"):
        level.select([_row("1", "2026-03-01", 2026, 150)])
    rows = [{"day": "2026-03-01", "season": 2026, "neutral": False, "games_played_min": 9, "p": 0.6, "y": 1}]
    with pytest.raises(ValueError, match="2025"):
        ml.select(rows)


def test_ties_go_to_the_simpler_choice():
    mae = {name: 13.0 for name in level.VARIANTS}
    mae["h14_k100"] = 12.999
    assert level.choose_variant(mae) == "std_k500"
    loss = {name: 0.5 for name in ml.MAPS}
    loss["isotonic"] = 0.49995
    assert ml.choose_map(loss) == "raw"
    loss["platt"] = 0.49
    assert ml.choose_map(loss) == "platt"


def test_symmetric_rule_splits_the_impossible_tie():
    mu = np.array([0.0, 7.0, -7.0])
    scale = np.full(3, 11.0)
    p = ml.symmetric_probability(mu, scale)
    assert p[0] == pytest.approx(0.5)
    assert p[1] + p[2] == pytest.approx(1.0)  # swapping the sides swaps the probability
    assert "symmetric" not in ml.MAPS
