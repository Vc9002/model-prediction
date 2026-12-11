"""NCAAB spread v9 (research): artifact hash, neutral-swap antisymmetry, batch/live parity, no-line path,
line sign, same-day exclusion, and the build/compare code on synthetic rows. No real 2026-27 outcome is read."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from model_prediction.features.base import GameRecord
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import load_verified_artifact
from model_prediction.models.ncaab_spread_v8 import V8_FEATURE_NAMES
from model_prediction.models.ncaab_spread_v9 import (
    SHAPE_FEATURE_NAMES,
    V9_SPREAD_ARTIFACT_PATH,
    NCAABSpreadModelV9,
    control_heads,
    shape_vector,
    v9_head,
)
from model_prediction.models.ncaab_v7_serving import V7Margin

REPO = Path(__file__).resolve().parents[1]
DUKE, UNC = "Duke Blue Devils", "North Carolina Tar Heels"
KANSAS, UK = "Kansas Jayhawks", "Kentucky Wildcats"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location(
        "_eval_spread_v9", REPO / "scripts" / "ncaab_research" / "eval_spread_v9.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def artifact() -> dict:
    return load_verified_artifact(V9_SPREAD_ARTIFACT_PATH)


@pytest.fixture(scope="module")
def model(artifact: dict, tmp_path_factory: pytest.TempPathFactory) -> NCAABSpreadModelV9:
    empty = tmp_path_factory.mktemp("empty_raw")
    return NCAABSpreadModelV9(artifact, stats_root=empty, boxscores_roots=[empty], player_boxes_roots=[empty])


def _game(eid: str, start: str, away: str, home: str, away_score: int, home_score: int) -> GameRecord:
    return GameRecord(
        event_id=eid,
        event_start_utc=start,
        league="NCAAB",
        away_team=away,
        home_team=home,
        away_score=away_score,
        home_score=home_score,
        season_year=2027,
    )


def _history() -> list[GameRecord]:
    return [
        _game("s1", "2026-11-05T20:00:00Z", DUKE, UNC, 82, 76),
        _game("s2", "2026-11-05T22:00:00Z", KANSAS, UK, 88, 84),
        _game("s3", "2026-11-08T20:00:00Z", UNC, KANSAS, 79, 85),
        _game("s4", "2026-11-08T22:00:00Z", UK, DUKE, 71, 80),
    ]


def _target(eid: str, away: str = DUKE, home: str = KANSAS, **kwargs: object) -> UpcomingGame:
    return UpcomingGame(
        event_id=eid,
        event_start_utc="2026-11-12T23:00:00Z",
        away_team=away,
        home_team=home,
        league="NCAAB",
        **kwargs,
    )


def _by_market(preds: list, eid: str) -> dict:
    return {p.market_type: p for p in preds if p.event_id == eid}


def test_artifact_hash_verified_and_tamper_rejected(artifact: dict, tmp_path: Path) -> None:
    assert artifact["model_version"] == "ncaab-spread-v9"
    assert artifact["not_served"] is True
    assert tuple(artifact["feature_names"]) == V8_FEATURE_NAMES
    assert set(artifact["controls"]) == {"v8", "v8R"}
    bad = tmp_path / "tampered.json"
    bad.write_text(json.dumps({**artifact, "ridge_alpha": 1.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        load_verified_artifact(bad)
    wrong = {
        **artifact,
        "controls": {**artifact["controls"], "v8": {**artifact["controls"]["v8"], "artifact_hash": "0"}},
    }
    with pytest.raises(ValueError, match="served v8"):
        control_heads(wrong)


def test_neutral_site_swap_antisymmetry(model: NCAABSpreadModelV9) -> None:
    preds = model.predict_spreads(
        _history(),
        [
            _target("ab", DUKE, KANSAS, neutral_site=True, spread_away_line=4.5),
            _target("ba", KANSAS, DUKE, neutral_site=True, spread_away_line=-4.5),
        ],
    )
    a, b = _by_market(preds, "ab"), _by_market(preds, "ba")
    for key in ("mean", "raw_model_mean"):
        assert a["spread"].inference_inputs[key] == pytest.approx(
            -b["spread"].inference_inputs[key], abs=2e-3
        )
    assert a["moneyline"].probabilities["home"] == pytest.approx(
        b["moneyline"].probabilities["away"], abs=1e-4
    )
    assert a["spread"].probabilities["home"] == pytest.approx(b["spread"].probabilities["away"], abs=1e-4)
    for v7 in (7.0, 15.0, 26.0):
        np.testing.assert_allclose(shape_vector(v7, True, 4.0), -shape_vector(-v7, True, 4.0))


def test_batch_head_matches_live_predict(model: NCAABSpreadModelV9) -> None:
    targets = [_target("p1", spread_away_line=-3.5), _target("p2", UNC, UK, spread_away_line=2.0)]
    preds = model.predict_spreads(_history(), targets)
    feats, v7 = model.extract_features(_history(), targets)
    for game in targets:
        f = model.head.forecast(feats[game.event_id], v7[game.event_id], False, game.spread_away_line)
        live = _by_market(preds, game.event_id)["spread"].inference_inputs
        assert live["mean"] == pytest.approx(f.mean, abs=6e-4)
        assert live["raw_model_mean"] == pytest.approx(f.raw_model_mean, abs=6e-4)
        assert live["scale"] == pytest.approx(f.scale, abs=6e-5)
        alone = _by_market(model.predict_spreads(_history(), [game]), game.event_id)["spread"]
        assert alone.inference_inputs == live


@pytest.mark.parametrize("shape", [False, True])
def test_fit_path_matches_head_math(script, artifact: dict, shape: bool) -> None:
    """The vectorised matrices the script fits and scores on give the head's numbers row by row."""
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        rng.normal(size=(6, len(V8_FEATURE_NAMES))), columns=[f"f_{n}" for n in V8_FEATURE_NAMES]
    )
    frame["v7_mean"] = [-24.0, -13.0, -2.0, 3.0, 14.0, 27.0]
    frame["neutral"] = [True, False, True, False, True, False]
    frame["n_min"] = [0.0, 2.0, 3.0, 7.0, 8.0, 20.0]
    x = script.matrix(frame, shape=shape)
    assert x.shape[1] == len(V8_FEATURE_NAMES) + (len(SHAPE_FEATURE_NAMES) if shape else 0)
    rms, w = rng.uniform(0.5, 2.0, x.shape[1]), rng.normal(size=x.shape[1])
    layer = {"form": "nmin_bucket", "w": [0.1, 0.2, 0.3]}
    scale = {"form": "nmin_bucket", "multipliers": [1.1, 1.05, 1.0], "df": 12.0}
    spec = {
        **artifact,
        "shape_features": list(SHAPE_FEATURE_NAMES) if shape else [],
        "feature_rms": rms.tolist(),
        "ridge_weights": w.tolist(),
        "line_layer": layer,
        "line_scale": scale,
    }
    head = v9_head(spec)
    raw = frame["v7_mean"].to_numpy() + (x / rms) @ w
    line = np.array([-5.0, 3.5, np.nan, 1.0, 12.0, 20.5])
    mean = script.apply_line(layer, raw, line, frame["n_min"].to_numpy())
    scales = script.apply_scale(scale, np.full(6, 11.0), frame["n_min"].to_numpy())
    base = frame[[f"f_{n}" for n in V8_FEATURE_NAMES]].to_numpy()
    for i in range(6):
        v7 = V7Margin(frame["v7_mean"][i], 11.0, 0.0, 0.0, int(frame["n_min"][i]))
        lt = None if np.isnan(line[i]) else float(line[i])
        f = head.forecast(base[i], v7, bool(frame["neutral"][i]), lt)
        assert f.raw_model_mean == pytest.approx(raw[i])
        assert f.mean == pytest.approx(mean[i])
        if lt is not None:
            assert f.scale == pytest.approx(scales[i])


def test_no_line_path(model: NCAABSpreadModelV9) -> None:
    free = model.predict_spreads(_history(), [_target("n")])
    assert [p.market_type for p in free] == ["moneyline"]
    inputs = free[0].inference_inputs
    assert inputs["mean"] == inputs["raw_model_mean"]
    assert sum(free[0].probabilities.values()) == pytest.approx(1.0, abs=2e-6)
    lined = _by_market(model.predict_spreads(_history(), [_target("l", spread_away_line=30.0)]), "l")
    assert lined["spread"].inference_inputs["raw_model_mean"] == inputs["raw_model_mean"]
    assert lined["moneyline"].inference_inputs["mean"] != inputs["mean"]


def test_line_sign_convention(model: NCAABSpreadModelV9, script) -> None:
    """``spread_away_line`` is the away team's handicap, which is the market's expected home margin."""
    home_fav = _by_market(model.predict_spreads(_history(), [_target("h", spread_away_line=30.0)]), "h")
    away_fav = _by_market(model.predict_spreads(_history(), [_target("a", spread_away_line=-30.0)]), "a")
    assert home_fav["spread"].inference_inputs["mean"] > away_fav["spread"].inference_inputs["mean"]
    assert home_fav["spread"].probabilities["home"] < 0.5 < away_fav["spread"].probabilities["home"]
    assert home_fav["spread"].probabilities["push"] > 0.0  # integer line
    assert home_fav["moneyline"].probabilities["home"] > away_fav["moneyline"].probabilities["home"]

    # ledger rows: the selected side's handicap, oriented by team name and never by the ledger's labels
    row = {"home": "Kansas Jayhawks", "away": "Duke Blue Devils", "selection": "home", "line": -6.5}
    assert script.home_line(row, "Kansas Jayhawks") == 6.5
    assert script.home_line(row, "Duke Blue Devils") == -6.5
    assert script.home_line({**row, "selection": "away", "line": 6.5}, "Kansas Jayhawks") == 6.5


def test_main_line_is_the_balanced_row_of_the_latest_run(script) -> None:
    def row(pick: str, created: str, line: float, prob: str, home: str = KANSAS) -> dict:
        return {
            "pick_id": pick,
            "created": created,
            "start": "2026-11-02T23:00:00Z",
            "home": home,
            "away": DUKE,
            "selection": "home",
            "line": line,
            "market_probability": prob,
        }

    rows = [
        row("a", "2026-11-02T12:00:00Z", -4.0, "0.50"),  # earlier run
        row("b", "2026-11-02T17:00:00Z", -8.5, "0.52"),
        row("c", "2026-11-02T17:00:05Z", -2.5, "0.33"),  # alternate line, newest row
        row("d", "2026-11-02T17:00:00Z", -2.5, "0.01", home=UNC),  # junk quote, no main line
    ]
    chosen, rejected = script.main_line_rows(rows)
    assert [r["pick_id"] for r in chosen.values()] == ["b"]
    assert rejected == 1


def test_same_day_games_excluded(model: NCAABSpreadModelV9) -> None:
    target = [_target("t", spread_away_line=2.5)]
    base = model.predict_spreads(_history(), target)
    same_day = [*_history(), _game("sd", "2026-11-12T16:00:00Z", KANSAS, DUKE, 40, 140)]
    after = model.predict_spreads(same_day, target)
    assert [p.inference_inputs for p in after] == [p.inference_inputs for p in base]
    earlier = [*_history(), _game("pd", "2026-11-11T16:00:00Z", KANSAS, DUKE, 40, 140)]
    moved = model.predict_spreads(earlier, target)
    assert moved[0].inference_inputs["raw_model_mean"] != base[0].inference_inputs["raw_model_mean"]


def test_n_min_dependent_forms_are_not_served(artifact: dict) -> None:
    spec = {**artifact, "line_layer": {"form": "nmin_bucket", "w": [0.1, 0.2, 0.3]}}
    with pytest.raises(ValueError, match="n_min"):
        NCAABSpreadModelV9(spec)


def test_history_n_min_counts_earlier_d1_games_only(script) -> None:
    target = _game("t", "2026-11-12T23:00:00Z", DUKE, KANSAS, 0, 0)
    games = [
        *_history(),
        _game("nd", "2026-11-09T20:00:00Z", "Nobody", DUKE, 60, 90),  # non-D1 opponent
        _game("sd", "2026-11-12T16:00:00Z", DUKE, UNC, 70, 80),  # same Eastern day
        target,
    ]
    assert script.history_n_min(games, [target], {DUKE, UNC, KANSAS, UK}) == {"t": 2}


def test_pre_lock_guard(script) -> None:
    with pytest.raises(AssertionError, match="sealed"):
        script.assert_pre_lock(["2026-04-06", "2026-11-02"])


# ------------------------------------------------------------------------------------- build / compare (synthetic)
def _synthetic(n: int = 120) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(7)
    y = np.round(rng.normal(2.0, 11.0, n))
    y[y == 0] = 1.0
    days = [f"2026-{m}-{d:02d}" for m in ("11", "12") for d in range(1, 8)]
    frame = pd.DataFrame(
        {
            "event_id": [str(i) for i in range(n)],
            "game_date": [days[i % len(days)] for i in range(n)],
            "n_min": rng.integers(0, 12, n),
            "neutral": rng.random(n) < 0.3,
            "line": np.where(np.arange(n) % 4 == 0, np.nan, y + rng.normal(0.0, 10.0, n)),
        }
    )
    for name in ("v9_raw", "v8_raw", "v8R_raw", "v9L", "v8L", "v8RL"):
        noise = 4.0 if name.startswith("v9") else 12.0  # v9 is made clearly better here
        frame[name] = y + rng.normal(0.0, noise, n)
        frame[f"{name}_sc"], frame[f"{name}_df"] = 11.0, 18.0
    for name in ("v9L", "v8L", "v8RL"):
        frame.loc[frame["line"].isna(), [name, f"{name}_sc", f"{name}_df"]] = np.nan
    stored = np.arange(n) % 6 == 0
    frame["s_v8"] = np.where(stored, y + 3.0, np.nan)
    frame["s_v8_sc"], frame["s_v8_df"] = np.where(stored, 11.0, np.nan), np.where(stored, 18.0, np.nan)
    return frame, y


def _keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | set().union(*(_keys(v) for v in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(_keys(v) for v in value)) if value else set()
    return set()


def test_compare_tables_allow_list_and_readings(script) -> None:
    frame, y = _synthetic()
    frame["y"] = y
    tables = script.compare_tables(frame)
    a = tables["a_market_free_R_primary"]
    assert a["n"] == len(frame)
    assert a["reading_candidate_over"] == {"v8_raw": "SUPPORTED", "v8R_raw": "SUPPORTED"}
    assert tables["b_line_aware_RL"]["n"] == int(frame["line"].notna().sum())
    assert "cover_logloss" in tables["b_line_aware_RL"]["all_games"]["v9L"]
    assert "cover_logloss" not in a["all_games"]["v9_raw"]
    for table in (a, tables["b_line_aware_RL"]):
        assert set(table["month_splits"]) == {"2026-11", "2026-12"}
        for month in table["month_splits"].values():
            assert set(month) == {"n", "paired_candidate_over"}
    assert set(tables["S_stored_rows_descriptive"]) == {"n", "candidate", "all_games"}  # levels only
    text = json.dumps(tables)
    assert "v7" not in text
    assert not {k for k in _keys(tables) if "mean" in k or "margin_nll" in k}


def test_reading_rule(script) -> None:
    def gains(r: tuple[float, float], m: tuple[float, float]) -> dict:
        return {"rmse_gain": {"ci95": list(r)}, "mae_gain": {"ci95": list(m)}}

    assert script.reading(gains((0.1, 0.3), (0.05, 0.2))) == "SUPPORTED"
    assert script.reading(gains((-0.1, 0.3), (-0.3, -0.01))) == "CONTRADICTED"
    assert script.reading(gains((0.1, 0.3), (-0.05, 0.2))) == "NOT DISTINGUISHABLE"
    assert script.reading(gains((0.0, 0.0), (0.0, 0.0))) == "NOT DISTINGUISHABLE"


def test_prediction_frame_has_no_outcome_and_orients_stored_rows(script, artifact: dict) -> None:
    games = [
        _game("1", "2026-11-12T23:00:00Z", DUKE, KANSAS, 1, 2),
        _game("2", "2026-11-12T23:00:00Z", UNC, UK, 3, 4),
        _game("3", "2026-11-12T23:00:00Z", "Nobody", UNC, 5, 6),
    ]
    x = np.zeros(len(V8_FEATURE_NAMES))
    v7 = V7Margin(4.0, 11.0, 0.0, 0.0, 5)
    state = {
        "games": games,
        "feats": {"1": x, "2": x},
        "v7": {"1": v7, "2": v7},
        "neutral": {"1": False, "2": True},
        "n_min": {"1": 4, "2": 9},
        "lines": {"1": {"line": 6.5}},
        "stored": {"2": {"home": UNC, "expected_margin": 5.0, "margin_scale": 11.0}},  # reversed row
    }
    frame = script.prediction_frame(state, artifact)
    script.check_predictions(frame)
    assert list(frame["event_id"]) == ["1", "2"]
    assert frame.loc[1, "s_v8"] == -5.0
    assert np.isnan(frame.loc[1, "v9L"])
    assert frame.loc[0, "v9L"] != frame.loc[0, "v9_raw"]
    with pytest.raises(AssertionError, match="outcome"):
        script.check_predictions(frame.assign(home_score=1))
    with pytest.raises(AssertionError, match="outcome"):
        script.check_predictions(frame.assign(y=1.0))


def test_freeze_refusals_ignore_the_dev_label(script, tmp_path: Path) -> None:
    hashes = {"artifact hash": "abc", "eval_spread_v9.py": "def"}
    assert "freeze first" in script.freeze_refusals(tmp_path, hashes)[0]
    (tmp_path / "PREREG.md").write_text("abc def", encoding="utf-8")
    (tmp_path / "dev_gate.json").write_text(
        json.dumps({"artifact_hash": "abc", "passed": False}), encoding="utf-8"
    )
    (tmp_path / "counts.json").write_text(
        json.dumps({"replay_gate_passed": True, "unresolved_line_mismatches": []}), encoding="utf-8"
    )
    assert any("addendum" in r for r in script.freeze_refusals(tmp_path, hashes))
    (tmp_path / "SEALED_LOOK_ADDENDUM_261208.md").write_text("spends", encoding="utf-8")
    assert script.freeze_refusals(tmp_path, hashes) == []
    assert script.freeze_refusals(tmp_path, {**hashes, "eval_spread_v9.py": "changed"})
    (tmp_path / "compare_result.json").write_text("{}", encoding="utf-8")
    assert any("read once" in r for r in script.freeze_refusals(tmp_path, hashes))


def test_compare_checks_everything_before_claiming_and_resumes_from_saved_finals(
    script, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    frame, y = _synthetic()
    for a, b in (("v9_raw", "v8R_raw"), ("v9L", "v8RL")):
        for suffix in ("", "_sc", "_df"):
            frame[a + suffix] = frame[b + suffix]
    paths = {
        "PREDICTIONS_PATH": tmp_path / "predictions.parquet",
        "BUILD_PATH": tmp_path / "build.json",
        "COMPARE_PATH": tmp_path / "compare_result.json",
        "COMPARE_FINALS_PATH": tmp_path / "compare_finals.json",
        "PREREG_PATH": tmp_path / "PREREG.md",
        "ADDENDUM_PATH": tmp_path / "ADDENDUM.md",
        "REPO": tmp_path,
    }
    for name, path in paths.items():
        monkeypatch.setattr(script, name, path)
    paths["PREREG_PATH"].write_text("frozen", encoding="utf-8")
    paths["ADDENDUM_PATH"].write_text("spends", encoding="utf-8")
    frame.to_parquet(paths["PREDICTIONS_PATH"], index=False)
    hashes = {"artifact hash": "abc"}
    finals = [
        SimpleNamespace(event_id=str(i), home_score=100 + int(m), away_score=100) for i, m in enumerate(y)
    ]
    digest = script.finals_digest(script.finals_scores(finals), list(frame["event_id"]))
    script.write_json(
        paths["BUILD_PATH"],
        {
            "frame_sha256": script.sha256_file(paths["PREDICTIONS_PATH"]),
            "hashes": hashes,
            "finals_sha256": digest,
        },
    )
    monkeypatch.setattr(script, "frozen_hashes", lambda: dict(hashes))
    monkeypatch.setattr(script, "freeze_refusals", lambda **_: [])
    monkeypatch.setattr(script, "season_2027", lambda: (finals, {}))
    marker = tmp_path / "marker.json"
    monkeypatch.setattr(script.sealed_guard, "marker_path", lambda *_: marker)
    monkeypatch.setattr(
        script.sealed_guard,
        "read_once_refusals",
        lambda *_: ["the shared marker x exists"] if marker.exists() else [],
    )
    claims = []

    def claim(_repo: Path, _name: str, record: dict) -> None:
        claims.append(record)
        marker.write_text(json.dumps(record), encoding="utf-8")

    monkeypatch.setattr(script.sealed_guard, "claim", claim)
    args = argparse.Namespace(deviation=None)

    # a changed final, or a table that would crash, stops the run with nothing claimed
    changed = [SimpleNamespace(**{**vars(finals[0]), "home_score": 1}), *finals[1:]]
    monkeypatch.setattr(script, "season_2027", lambda: (changed, {}))
    with pytest.raises(SystemExit):
        script.cmd_compare(args)
    monkeypatch.setattr(script, "season_2027", lambda: (finals, {}))
    real_tables = script.compare_tables

    def broken(_frame: pd.DataFrame) -> dict:
        raise RuntimeError("boom")

    monkeypatch.setattr(script, "compare_tables", broken)
    with pytest.raises(RuntimeError):
        script.cmd_compare(args)
    assert claims == [] and not paths["COMPARE_PATH"].exists()
    monkeypatch.setattr(script, "compare_tables", real_tables)

    assert script.cmd_compare(args) == 0
    assert len(claims) == 1 and claims[0]["frame_sha256"] and claims[0]["finals_sha256"] == digest
    first = script.read_json(paths["COMPARE_PATH"])
    assert first["deviations"] == [] and "v9 equals v8R by construction" in first["construction"]
    assert not list(tmp_path.glob("*.tmp"))

    # crash before the result: same hashes resume from the saved finals, without a second claim
    paths["COMPARE_PATH"].unlink()
    monkeypatch.setattr(script, "season_2027", lambda: (changed, {}))
    assert script.cmd_compare(args) == 0
    assert len(claims) == 1
    again = script.read_json(paths["COMPARE_PATH"])
    assert "resumed" in again["deviations"][0] and again["tables"] == first["tables"]

    paths["COMPARE_PATH"].unlink()
    paths["PREREG_PATH"].write_text("edited", encoding="utf-8")
    with pytest.raises(SystemExit):
        script.cmd_compare(args)
    assert not paths["COMPARE_PATH"].exists()


def test_build_and_preflight(script, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    x, v7 = np.zeros(len(V8_FEATURE_NAMES)), V7Margin(4.0, 11.0, 0.0, 0.0, 5)
    counts = {
        "finals_2026_27": 1,
        "population_R_d1_finals": 1,
        "population_RL_with_flat_line": 1,
        "population_S_stored_v8_games": 0,
        "extractor_fallbacks_dropped": 0,
    }
    state = {
        "games": [_game("1", "2026-11-12T23:00:00Z", DUKE, KANSAS, 1, 2)],
        "feats": {"1": x},
        "v7": {"1": v7},
        "neutral": {},
        "n_min": {"1": 4},
        "lines": {"1": {"line": 6.5}},
        "stored": {},
        "counts": counts,
        "history_source": "scoreboard",
        "unresolved_line_mismatches": [],
        "reproduction": {},
    }
    cache = tmp_path / "cache.pkl"
    cache.write_bytes(b"cache")
    for name, path in {
        "PREDICTIONS_PATH": tmp_path / "predictions.parquet",
        "BUILD_PATH": tmp_path / "build.json",
        "COUNTS_PATH": tmp_path / "counts.json",
        "PREREG_PATH": tmp_path / "PREREG.md",
        "PREFLIGHT_PATH": tmp_path / "preflight.json",
        "CACHE_2027": cache,
    }.items():
        monkeypatch.setattr(script, name, path)
    recorded = {"counts": counts, "history_source": "scoreboard", "cache_sha256": script.sha256_file(cache)}
    script.write_json(script.COUNTS_PATH, recorded)
    monkeypatch.setattr(script, "frozen_hashes", lambda: {"artifact hash": "abc"})
    monkeypatch.setattr(script, "assemble_2027", lambda *_: state)
    args = argparse.Namespace(ledger="unused", research="unused")

    def no_outcomes(*_: object) -> None:
        raise AssertionError("preflight read an outcome")

    with monkeypatch.context() as m:
        m.setattr(script, "finals_scores", no_outcomes)
        assert script.cmd_preflight(args) == 0
    assert not script.PREDICTIONS_PATH.exists() and not script.BUILD_PATH.exists()

    script.PREREG_PATH.write_text("frozen", encoding="utf-8")
    monkeypatch.setattr(script, "freeze_refusals", lambda **_: [])
    monkeypatch.setattr(script.sealed_guard, "marker_path", lambda *_: tmp_path / "marker.json")
    assert script.cmd_build(args) == 0
    built = pd.read_parquet(script.PREDICTIONS_PATH)
    assert len(built) == 1 and "y" not in built.columns
    assert not any("score" in c for c in built.columns)
    assert math.isfinite(built.loc[0, "v9L"])
    assert script.read_json(script.BUILD_PATH)["finals_sha256"] == script.finals_digest({"1": (2, 1)}, ["1"])

    script.write_json(script.COUNTS_PATH, {**recorded, "counts": {**counts, "population_R_d1_finals": 2}})
    with pytest.raises(SystemExit):
        script.cmd_build(args)


def test_flat_loader_drops_voids_late_rows_and_keeps_superseded(script, tmp_path: Path) -> None:
    db = tmp_path / "ledger.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE ledger_records (pick_id, ledger_tier, sport, event_id, event_start_utc, market_type,"
        " selection, line, model_id, status, result, created_at_utc, settled_at_utc, decision_payload_json,"
        " feature_payload_json)"
    )

    def add(
        pick: str, event: str, home: str, status: str, created: str, void: str = "", settled: str = ""
    ) -> None:
        payload = json.dumps({"home_team": home, "away_team": DUKE, "void_reason": void})
        conn.execute(
            "INSERT INTO ledger_records VALUES (?,'flat','ncaab',?,'2026-11-12T23:00:00Z','spread','home',-3.5,"
            "'m',?,NULL,?,?,?,'{}')",
            (pick, event, status, created, settled, payload),
        )

    add("kept_superseded", "e1", KANSAS, "superseded", "2026-11-12T10:00:00Z")
    add("after_real_tip", "e1", KANSAS, "settled", "2026-11-12T22:30:00Z")
    add("removed", "e1", KANSAS, "removed", "2026-11-12T11:00:00Z")
    add("before_void", "e2", UNC, "superseded", "2026-11-12T09:00:00Z")
    add("voided", "e2", UNC, "settled", "2026-11-12T10:00:00Z", "bad teams", "2026-11-13T05:00:00Z")
    add("old", "e3", UK, "superseded", "2026-11-12T08:00:00Z")
    add(
        "voided_then_replaced", "e3", UK, "settled", "2026-11-12T09:00:00Z", "reprice", "2026-11-12T09:30:00Z"
    )
    add("replacement", "e3", UK, "open", "2026-11-12T10:00:00Z")
    conn.commit()
    conn.close()
    early_tip = {script.pair_key("2026-11-12", KANSAS, DUKE): "2026-11-12T22:00:00Z"}
    rows, dropped = script.load_flat_rows(db, early_tip)
    assert sorted(r["pick_id"] for r in rows) == ["kept_superseded", "replacement"]
    assert {r["pick_id"]: r["tip"] for r in rows}["kept_superseded"] == "2026-11-12T22:00:00Z"
    assert dropped["voided_rows_excluded"] == 2
    assert dropped["rows_not_before_scoreboard_start_only"] == 1
    assert dropped["rows_older_than_a_void_of_their_slot"] == 2
    assert dropped["spread_game_slots_dropped_by_a_void"] == 1


def test_store_loader_filters_on_both_starts_before_taking_the_last_row(script, tmp_path: Path) -> None:
    db = tmp_path / "research.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE ncaab_game_predictions (event_id, observed_at_utc, event_start_utc, home_team, away_team,"
        " neutral_site, margin_mean, margin_scale, history_scores_sha256, spread_model_id, moneyline_model_id,"
        " margin_engine)"
    )
    for observed, mean in (("2026-12-06T10:00:00+00:00", 1.0), ("2026-12-06T22:30:00+00:00", 2.0)):
        conn.execute(
            "INSERT INTO ncaab_game_predictions VALUES ('7',?,'2026-12-06T23:00:00Z','A','B',0,?,11.0,'x',"
            "'ncaab-spread-v8','ncaab-spread-v8','v8')",
            (observed, mean),
        )
    conn.commit()
    conn.close()
    rows, dropped = script.load_store_rows(db, {"7": "2026-12-06T22:00:00Z"})
    assert [r["expected_margin"] for r in rows] == [1.0]
    assert dropped == {"rows_not_before_ledger_start": 0, "rows_not_before_scoreboard_start_only": 1}
