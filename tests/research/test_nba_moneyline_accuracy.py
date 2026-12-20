"""Research-only checks for scripts/research/nba_moneyline_accuracy (not part of the core suite).

The study's conclusions rest on two properties: its incremental Elo equals the serving
``build_elo`` at default settings, and no candidate feature for a game can see that game's own
result or a same-date result.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

import pytest

from model_prediction.features.base import GameRecord
from model_prediction.features.elo_ratings import build_elo

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "research" / "nba_moneyline_accuracy"


def _load(name: str) -> ModuleType:
    """Load a study script under a unique module name.

    Other research tests put their own ``common`` and ``features`` on sys.path, so a bare import
    here would pick up whichever directory was inserted first when the suites run together.
    """
    unique = f"nba_moneyline_accuracy_{name}"
    spec = importlib.util.spec_from_file_location(unique, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique] = module
    spec.loader.exec_module(module)
    return module


common = _load("common")
ft = _load("features")


def _synthetic_games(seed: int = 7) -> list[dict]:
    """Two short seasons separated by an offseason gap, three games per date."""
    rng = random.Random(seed)
    teams = [str(i) for i in range(1, 11)]
    games = []
    day = datetime(2024, 1, 2, 23, 0, tzinfo=UTC)
    for index in range(120):
        if index == 60:
            day += timedelta(days=150)
        if index % 3 == 0:
            day += timedelta(days=1)
            slate = rng.sample(teams, 6)
        home, away = slate[(index % 3) * 2], slate[(index % 3) * 2 + 1]
        home_score = rng.randint(90, 130)
        away_score = home_score + rng.choice([-15, -7, -2, 3, 8, 21])
        start = day + timedelta(minutes=30 * (index % 3))
        games.append(
            {
                "event_id": str(1000 + index),
                "start": start,
                "date": start.astimezone(ft.EASTERN).date().isoformat(),
                "home": home,
                "away": away,
                "home_score": home_score,
                "away_score": away_score,
            }
        )
    return games


def _records(games: list[dict]) -> list[GameRecord]:
    return [
        GameRecord(
            event_id=g["event_id"],
            event_start_utc=g["start"].isoformat().replace("+00:00", "Z"),
            league="NBA",
            away_team=g["away"],
            home_team=g["home"],
            away_score=g["away_score"],
            home_score=g["home_score"],
        )
        for g in games
    ]


@pytest.mark.parametrize(
    ("k", "home_advantage", "regression"),
    [(None, None, None), (10.0, 90.0, 0.65), (4.0, 30.0, 1.0), (28.0, 130.0, 0.2)],
)
def test_incremental_elo_matches_build_elo_per_day_rebuild(
    k: float | None, home_advantage: float | None, regression: float | None
) -> None:
    """The twin must hold at the challenger's own frozen setting, not only at serving defaults."""
    games = _synthetic_games()
    walk = (
        ft.elo_walk(games)
        if k is None
        else ft.elo_walk(games, k=k, home_advantage=home_advantage, offseason_regression=regression)
    )
    records = _records(games)
    for game in games:
        prior = [r for r, g in zip(records, games, strict=True) if g["date"] < game["date"]]
        book = (
            build_elo(prior, "nba")
            if k is None
            else build_elo(prior, "nba", offseason_regression=regression, home_advantage=home_advantage, k=k)
        )
        assert walk[game["event_id"]]["p"] == pytest.approx(
            book.expected_home_win(game["home"], game["away"]), abs=1e-12
        )


def test_features_ignore_own_and_same_date_results() -> None:
    games = _synthetic_games()
    target = games[70]
    changed = [dict(g) for g in games]
    for game in changed:
        if game["date"] == target["date"]:
            game["home_score"], game["away_score"] = game["away_score"] + 40, game["home_score"]
    same_date = [g["event_id"] for g in games if g["date"] == target["date"]]
    assert len(same_date) == 3
    for build in (
        lambda rows: ft.elo_walk(
            rows, k=12.0, home_advantage=90.0, offseason_regression=0.5, split_shrink=20.0
        ),
        lambda rows: ft.margin_rating_walk(rows, alpha=0.05),
        ft.schedule_walk,
    ):
        before, after = build(games), build(changed)
        for event_id in same_date:
            assert before[event_id] == after[event_id]
        later = [g["event_id"] for g in games if g["date"] > target["date"]]
        if build is not ft.schedule_walk:
            assert any(before[e] != after[e] for e in later), "a changed result must reach later dates"


def test_schedule_walk_back_to_back_and_travel() -> None:
    base = datetime(2025, 1, 10, 0, 30, tzinfo=UTC)
    games = [
        {"event_id": "a", "start": base, "home": "2", "away": "9", "home_score": 100, "away_score": 90},
        {
            "event_id": "b",
            "start": base + timedelta(days=1),
            "home": "18",
            "away": "9",
            "home_score": 100,
            "away_score": 90,
        },
    ]
    for game in games:
        game["date"] = game["start"].astimezone(ft.EASTERN).date().isoformat()
    out = ft.schedule_walk(games)
    assert out["a"]["b2b_a"] == 0.0 and out["a"]["miles_a"] == 0.0
    assert out["b"]["b2b_a"] == 1.0 and out["b"]["b2b_h"] == 0.0
    # Boston to New York is roughly 190 miles; the feature is in thousands of miles.
    assert out["b"]["miles_a"] == pytest.approx(0.19, abs=0.03)


def test_paired_bootstrap_sign_and_metrics() -> None:
    rng = random.Random(3)
    dates, outcomes, good, bad = [], [], [], []
    for index in range(600):
        p = rng.uniform(0.2, 0.8)
        outcomes.append(int(rng.random() < p))
        good.append(p)
        bad.append(0.5)
        dates.append(f"2025-01-{1 + index % 28:02d}")
    result = common.paired_block_bootstrap(dates, outcomes, good, bad, draws=500)
    assert result["brier"]["delta"] < 0 and result["brier"]["ci95"][1] < 0
    assert result["log_loss"]["delta"] < 0
    same = common.paired_block_bootstrap(dates, outcomes, good, good, draws=200)
    assert same["brier"]["delta"] == 0.0
    scored = common.metrics(good, outcomes)
    assert 0.0 < scored["brier"] < 0.25 and scored["n"] == 600
    assert sum(row["n"] for row in common.reliability(good, outcomes)) == 600
    assert sum(row["n"] for row in common.favorite_reliability(good, outcomes)) == 600


def test_window_boundaries_are_v5_recorded_dates() -> None:
    assert common.window_of("2025-06-22") == "train"
    assert common.window_of("2025-10-21") == "validation"
    assert common.window_of("2026-02-22") == "validation"
    assert common.window_of("2026-02-23") == "holdout"
    assert common.nba_season("2026-02-23") == "2025-26" and common.nba_season("2026-10-20") == "2026-27"


# ---------------------------------------------------------------- challengers (quick 261129-mfu)

challengers = _load("challengers")


def _challenger_fixture(seed: int = 11) -> tuple[list[dict], list[dict]]:
    """Synthetic games and serving rows spanning train, validation and holdout, three games per date."""
    rng = random.Random(seed)
    teams = [str(i) for i in range(1, 9)]
    games, rows = [], []
    day = datetime(2024, 11, 1, 23, 0, tzinfo=UTC)
    for index in range(720):
        if index % 3 == 0:
            day += timedelta(days=3)
            slate = rng.sample(teams, 6)
        home, away = slate[(index % 3) * 2], slate[(index % 3) * 2 + 1]
        start = day + timedelta(minutes=30 * (index % 3))
        home_score = rng.randint(90, 130)
        away_score = home_score + rng.choice([-15, -7, -2, 3, 8, 21])
        date = start.astimezone(ft.EASTERN).date().isoformat()
        games.append(
            {
                "event_id": f"g{index}",
                "start": start,
                "date": date,
                "home": home,
                "away": away,
                "home_score": home_score,
                "away_score": away_score,
            }
        )
        p_v5 = rng.uniform(0.15, 0.92)
        rows.append(
            {
                "event_id": f"g{index}",
                "date": date,
                "outcome": int(rng.random() < p_v5),
                "p_v5": p_v5,
                "season_type": "regular-season",
            }
        )
    walk = ft.elo_walk(games)
    for row in rows:
        row["elo_probability"] = walk[row["event_id"]]["p"]
        row["logit_elo"] = common.logit(row["elo_probability"])
    return games, rows


SMALL_GRID = [(12.0, 90.0, 0.5), (20.0, 70.0, 0.35), (28.0, 70.0, 0.5), (8.0, 110.0, 0.8)]


def test_challenger_spec_pin_refuses_a_changed_spec(tmp_path: Path) -> None:
    assert challengers.check_spec() == challengers.spec_digest()
    spec = tmp_path / "spec.json"
    spec.write_text('{"a": 1}\n', encoding="utf-8")
    sha = tmp_path / "spec.sha256"
    sha.write_text(f"{challengers.spec_digest(spec)}  spec.json\n", encoding="utf-8")
    assert challengers.check_spec(spec, sha) == challengers.spec_digest(spec)
    spec.write_text('{"a": 2}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="sha256 mismatch"):
        challengers.check_spec(spec, sha)
    # A CRLF checkout of the same text must still match the pin.
    spec.write_bytes(b'{"a": 1}\r\n')
    assert challengers.check_spec(spec, sha)


def test_wide_elo_grid_is_a_strict_superset_of_the_study_grid() -> None:
    study = challengers.study
    assert len(challengers.WIDE_GRID) == 324
    assert set(study.ELO_GRID) < set(challengers.WIDE_GRID)


def test_freeze_cannot_see_holdout_or_later_outcomes() -> None:
    games, rows = _challenger_fixture()
    kwargs = {"grid": SMALL_GRID, "thresholds": (0.62, 0.66)}
    base = challengers.freeze(rows, games, **kwargs)
    scrambled = [dict(r) for r in rows]
    rng = random.Random(99)
    for row in scrambled:
        if row["date"] > common.VALIDATION_END:
            row["outcome"] = rng.randint(0, 1)
    after = challengers.freeze(scrambled, games, **kwargs)
    assert any(r["date"] > common.VALIDATION_END for r in rows)
    assert base["latest_outcome_date_read"] <= common.VALIDATION_END
    for key in ("params", "coefficient", "intercept", "validation_brier"):
        assert base["a"][key] == after["a"][key]
    for key in ("threshold", "stretch", "validation_brier"):
        assert base["b"][key] == after["b"][key]
    masked = challengers.mask_late_outcomes(scrambled)
    assert all(r["outcome"] is None for r in masked if r["date"] > common.VALIDATION_END)
    assert all(r["outcome"] is not None for r in masked if r["date"] <= common.VALIDATION_END)


def test_stretch_fit_uses_train_rows_only() -> None:
    import numpy as np

    _games, rows = _challenger_fixture()
    train, validation, holdout, _meta = challengers.split(rows)
    p = np.array([r["p_v5"] for r in rows])
    y = np.array([r["outcome"] for r in rows], dtype=float)
    fit = challengers.fit_stretch(p, y, train, 0.66)
    changed = y.copy()
    for i in [*validation, *holdout]:
        changed[i] = 1.0 - changed[i]
    assert challengers.fit_stretch(p, changed, train, 0.66)["stretch"] == fit["stretch"]
    flipped = y.copy()
    for i in train:
        flipped[i] = 1.0 - flipped[i]
    assert challengers.fit_stretch(p, flipped, train, 0.66)["stretch"] != fit["stretch"]
    assert fit["train_band_n"] >= challengers.MINIMUM_BAND_ROWS
    assert challengers.fit_stretch(p, y, train, 0.999)["skipped"] is True


def test_tune_a_reports_edges_and_the_interior_neighbour() -> None:
    assert challengers.is_edge((4.0, 70.0, 0.35))["k"] is True
    assert challengers.is_edge((12.0, 90.0, 0.5)) == {
        "k": False,
        "home_advantage": False,
        "offseason_regression": False,
    }
    assert challengers.is_edge((12.0, 90.0, 1.0))["offseason_regression"] is False
    neighbours = challengers.axis_neighbours((12.0, 90.0, 0.5))
    assert (10.0, 90.0, 0.5) in neighbours and (12.0, 110.0, 0.5) in neighbours
    assert len(neighbours) == 6


def test_holdout_refuses_a_second_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(challengers, "OUT", tmp_path)
    challengers.holdout_path().write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="refusing a second run"):
        challengers.run_holdout()


def test_holdout_runs_end_to_end_on_synthetic_rows_and_then_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guarded holdout command, exercised on synthetic data so the real one-shot read cannot hit a bug."""
    games, rows = _challenger_fixture()
    for row in rows:
        row["season_type"] = "regular-season" if row["event_id"] != "g700" else "post-season"
    monkeypatch.setattr(challengers, "OUT", tmp_path)
    monkeypatch.setattr(challengers, "load_games", lambda: games)
    monkeypatch.setattr(challengers, "load_rows", lambda _games=None: [dict(r) for r in rows])
    # run_holdout also reads the earlier study's recorded files, which live on the research machine.
    study_frozen, study_results = tmp_path / "frozen.json", tmp_path / "holdout_results.json"
    study_frozen.write_text(json.dumps({"elo_params": [0.0, 0.0, 0.0]}), encoding="utf-8")
    study_results.write_text(
        json.dumps({"holdout": {name: {} for name in ("C0_ELO", "C1_TUNED", "A1_PLATT")}}), encoding="utf-8"
    )
    monkeypatch.setattr(challengers.study, "FROZEN", study_frozen)
    monkeypatch.setattr(challengers.study, "HOLDOUT_RESULTS", study_results)
    frozen = challengers.freeze(rows, games, grid=SMALL_GRID, thresholds=(0.62, 0.66))
    a, b = frozen["a"], frozen["b"]
    challengers.frozen_path().write_text(
        json.dumps(
            {
                "spec_sha256": challengers.check_spec(),
                "a": {
                    "elo_k": 10.0,
                    "home_advantage": 90.0,
                    "offseason_regression": 0.65,
                    "coefficient": a["coefficient"],
                    "intercept": a["intercept"],
                },
                "b": {"threshold": b["threshold"], "stretch": b["stretch"]},
            }
        ),
        encoding="utf-8",
    )
    challengers.run_holdout()
    result = json.loads(challengers.holdout_path().read_text(encoding="utf-8"))
    assert result["read_kind"]["A"] == challengers.LATE_SPLIT
    assert result["read_kind"]["B"] == "first read for B"
    assert result["vs_v5"]["holm_set"] == ["A", "B"]
    for name in ("A", "B"):
        assert set(result["vs_v5"][name]["brier"]) >= {"delta", "ci95", "p_holm_over_newly_read"}
    held = common.load_jsonl(challengers.holdout_rows_path())
    assert held and all(r["date"] > common.VALIDATION_END for r in held)
    assert result["holdout_counts"]["all"] == len(held)
    with pytest.raises(SystemExit, match="refusing a second run"):
        challengers.run_holdout()
