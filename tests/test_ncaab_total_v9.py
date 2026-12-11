"""NCAAB total v9 (research): artifact hash, symmetry, batch/live parity, tracker timing, no-line path,
and the compare stage's withholding list, input checks and read-once rules on synthetic rows and a scratch
git repository. No real 2026-27 outcome is read here and the real marker is never touched."""

from __future__ import annotations

import importlib.util
import json
import math
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as t_dist

from model_prediction.features.base import GameRecord
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import load_verified_artifact
from model_prediction.models.ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES
from model_prediction.models.ncaab_total_v9 import (
    V9_TOTAL_ARTIFACT_PATH,
    NCAABTotalModelV9,
    league_level,
)

REPO = Path(__file__).resolve().parents[1]
DUKE, UNC = "Duke Blue Devils", "North Carolina Tar Heels"
KANSAS, UK = "Kansas Jayhawks", "Kentucky Wildcats"


def _script():
    spec = importlib.util.spec_from_file_location(
        "_eval_total_v9", REPO / "scripts" / "ncaab_research" / "eval_total_v9.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(tmp_path: Path, **overrides: object) -> NCAABTotalModelV9:
    artifact = {**load_verified_artifact(V9_TOTAL_ARTIFACT_PATH), **overrides}
    empty = tmp_path / "empty_raw"
    empty.mkdir(parents=True, exist_ok=True)
    return NCAABTotalModelV9.from_artifact(
        artifact, stats_root=empty, boxscores_roots=[empty], player_boxes_roots=[empty]
    )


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


def test_artifact_hash_verified_and_tamper_rejected(tmp_path: Path) -> None:
    artifact = load_verified_artifact(V9_TOTAL_ARTIFACT_PATH)
    assert artifact["model_version"] == "ncaab-total-v9"
    assert artifact["not_served"] is True
    assert tuple(artifact["feature_names"]) == V7_TOTAL_FEATURE_NAMES
    bad = tmp_path / "tampered.json"
    bad.write_text(json.dumps({**artifact, "scale": artifact["scale"] + 1.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        load_verified_artifact(bad)


def test_neutral_site_swap_symmetry(tmp_path: Path) -> None:
    model = _model(tmp_path)
    a, b = model.predict_totals(
        _history(),
        [
            _target("ab", DUKE, KANSAS, neutral_site=True, total_line=152.5),
            _target("ba", KANSAS, DUKE, neutral_site=True, total_line=152.5),
        ],
    )
    for key in ("mean", "raw_model_mean", "scale"):
        assert math.isclose(a.inference_inputs[key], b.inference_inputs[key], abs_tol=1e-6)
    assert a.probabilities == b.probabilities


def test_batch_matches_live(tmp_path: Path) -> None:
    model = _model(tmp_path)
    targets = [_target("p1", total_line=150.5), _target("p2", UNC, UK, total_line=141.0)]
    packs = model.extract_features(_history(), targets)
    levels = model.season_levels(_history(), targets)
    for game, live in zip(targets, model.predict_totals(_history(), targets), strict=True):
        mean, raw = model.predict_from_pack(
            packs[game.event_id], game.total_line, levels.get(game.event_id, 0.0)
        )
        assert live.inference_inputs["mean"] == pytest.approx(mean, abs=0.006)
        assert live.inference_inputs["raw_model_mean"] == pytest.approx(raw, abs=0.006)
        alone = model.predict_totals(_history(), [game])[0]
        assert alone.inference_inputs["mean"] == live.inference_inputs["mean"]


def test_no_line_path_and_line_never_moves_raw_mean(tmp_path: Path) -> None:
    model = _model(tmp_path)
    free = model.predict_totals(_history(), [_target("n")])[0]
    assert free.inference_inputs["mean"] == free.inference_inputs["raw_model_mean"]
    assert free.probabilities["push"] == 0.0
    assert free.probabilities["over"] + free.probabilities["under"] == pytest.approx(1.0, abs=2e-6)
    lined = model.predict_totals(_history(), [_target("l", total_line=120.0)])[0]
    assert lined.inference_inputs["raw_model_mean"] == free.inference_inputs["raw_model_mean"]
    assert lined.inference_inputs["mean"] != free.inference_inputs["mean"]
    assert lined.probabilities["push"] > 0.0  # integer line


def test_tracker_excludes_same_day_games(tmp_path: Path) -> None:
    days = ["2026-11-05", "2026-11-12", "2026-11-12"]
    assert league_level("2026-11-12", days, [10.0, 90.0, 90.0], 1.0) == pytest.approx(5.0)
    assert league_level("2026-11-05", days, [10.0, 90.0, 90.0], 1.0) == 0.0

    model = _model(tmp_path, tracker_k=1.0)
    target = [_target("t")]
    base = model.season_levels(_history(), target)["t"]
    same_day = [*_history(), _game("sd", "2026-11-12T16:00:00Z", UNC, UK, 150, 150)]
    earlier = [*_history(), _game("ed", "2026-11-09T16:00:00Z", UNC, UK, 150, 150)]
    assert model.season_levels(same_day, target)["t"] == base
    assert model.season_levels(earlier, target)["t"] > base


def test_script_tracker_matches_model_function() -> None:
    ev9 = _script()
    season = np.array([2025, 2025, 2025, 2025, 2026, 2026])
    dates = np.array(["2024-11-05", "2024-11-05", "2024-11-06", "2024-11-09", "2025-11-04", "2025-11-05"])
    resid = np.array([4.0, -2.0, 7.0, 1.0, 30.0, -3.0])
    got = ev9.tracker_levels(season, dates, resid, 3.0)
    for i in range(len(resid)):
        same = season == season[i]
        assert got[i] == pytest.approx(league_level(dates[i], list(dates[same]), list(resid[same]), 3.0))


def _synthetic_frame(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "event_id": [f"g{i}" for i in range(n)],
            "game_date": rng.choice(["2000-11-10", "2000-11-28", "2000-12-05"], n),
            "n_min": rng.integers(0, 14, n),
            "line": rng.integers(130, 160, n) + 0.5,
        }
    )
    for name in ("v6", "v9", "v8", "v7", "v71"):
        frame[f"{name}_mu"] = rng.normal(145.0, 5.0, n)
        frame[f"{name}_sc"] = 17.0
    for name in ("v6", "v9", "v8"):
        frame[f"{name}_raw"] = rng.normal(145.0, 6.0, n)
    frame.loc[: n // 10, "v6_raw"] = np.nan  # early rows have no stored raw total
    return frame


def _keys(node: object) -> set[str]:
    if isinstance(node, dict):
        return set(node).union(*(_keys(v) for v in node.values()))
    if isinstance(node, list):
        return set().union(*(_keys(v) for v in node))
    return set()


def test_compare_reading_thresholds() -> None:
    ev9 = _script()

    def reading(rmse: tuple[float, float], mae: tuple[float, float]) -> str:
        return ev9.compare_reading(
            {
                k: {"point": p, "ci95": [low, p + 1.0]}
                for k, (p, low) in (("rmse_gain", rmse), ("mae_gain", mae))
            }
        )

    assert reading((0.2, 0.001), (0.2, 0.001)) == "SUPPORTED"
    assert reading((0.2, 0.001), (0.2, 0.0)) == "NOT CONTRADICTED"  # a lower bound of 0 is not above 0
    assert reading((0.2, -0.1), (0.2, 0.001)) == "NOT CONTRADICTED"
    assert reading((-0.05, -0.3), (-0.05, -0.3)) == "NOT CONTRADICTED"
    assert reading((-0.0501, -0.3), (0.2, 0.001)) == "CONTRADICTED"
    assert reading((0.2, 0.001), (-0.0501, -0.3)) == "CONTRADICTED"


def test_pair_key_matches_a_ledger_row_to_its_final() -> None:
    ev9 = _script()
    game = _game("f1", "2026-11-10T01:30:00Z", "St. John's Red Storm", KANSAS, 70, 80)  # 11-09 Eastern
    finals = ev9.finals_by_pair([game])
    assert finals[ev9.pair_key("2026-11-09", KANSAS, "St. John's Red Storm")] is game
    assert finals[ev9.pair_key("2026-11-09", "st john's  red storm", KANSAS.upper())] is game  # sides swapped
    assert ev9.pair_key("2026-11-10", KANSAS, "St. John's Red Storm") not in finals  # UTC day
    assert ev9.pair_key("2026-11-09", KANSAS, "Saint John's Red Storm") not in finals


def test_push_is_excluded_from_over_under_but_not_from_error() -> None:
    ev9 = _script()
    line = np.array([150.0, 150.0, 150.0])
    mu, scale = np.array([150.0, 150.0, 150.0]), np.array([16.0, 16.0, 16.0])
    # Integer line: the exact total belongs to neither side, so a centred mean is exactly even.
    assert ev9.ou_probs(mu, scale, line, 18.0) == pytest.approx([0.5, 0.5, 0.5])
    over = 1.0 - t_dist.cdf(150.5, df=18.0, loc=153.0, scale=16.0)
    under = t_dist.cdf(149.5, df=18.0, loc=153.0, scale=16.0)
    assert ev9.ou_probs(mu + 3, scale, line, 18.0)[0] == pytest.approx(over / (over + under))
    assert ev9.ou_probs(mu, scale, line + 0.5, 18.0)[0] < 0.5  # half line: no push mass
    out = ev9.accuracy_metrics(np.array([150.0, 160.0, 140.0]), mu, scale, 18.0, line)
    assert (out["n"], out["n_ou"]) == (3, 2)
    assert out["mae"] == pytest.approx(20.0 / 3.0)
    assert out["ou_brier"] == pytest.approx(0.25)


def test_compare_output_keeps_withheld_fields_out() -> None:
    ev9 = _script()
    frame = _synthetic_frame()
    frame["y"] = np.random.default_rng(2).integers(110, 180, len(frame)).astype(float)
    out = ev9.score_population(frame, line_aware=True)
    assert set(out["all_games"]) == {"v6", "v9", "v8", "v7", "v71"}
    assert set(out["all_games"]["v6"]) == set(ev9.V6_FIELDS)
    assert all(set(split) == {"v9", "v8", "v7", "v71"} for split in out["splits_without_v6"].values())
    assert set(out["ou_calibration_without_v6"]) == {"v9", "v8", "v7", "v71"}
    # Allow-list of every key the output may hold: a mean predicted total or mean difference would be new.
    allowed = {"n", "all_games", "splits_without_v6", "v9_over_v6", "reading", "ou_calibration_without_v6",
               "v6", "v9", "v8", "v7", "v71", "mae", "rmse", "bias", "nll", "n_ou", "ou_brier", "ou_logloss",
               "rmse_gain", "mae_gain", "point", "ci95", "bin", "predicted_over", "observed_over",
               "early_n_min_lt_8", "mature_n_min_ge_8", "month_2000-11", "month_2000-12"}  # fmt: skip
    assert _keys(out) <= allowed
    line_free = ev9.score_population(frame.drop(columns="line"), line_aware=False)
    assert "bias" not in line_free["all_games"]["v6"]
    assert "ou_calibration_without_v6" not in line_free

    # The reading is v9 against v6, in that direction.
    perfect_v9 = ev9.score_population(frame.assign(v9_mu=frame["y"]), line_aware=True)
    assert perfect_v9["reading"] == "SUPPORTED"
    assert ev9.score_population(frame.assign(v6_mu=frame["y"]), line_aware=True)["reading"] == "CONTRADICTED"


def test_line_free_table_is_error_only_and_keeps_v6_to_one_row() -> None:
    ev9 = _script()
    frame = _synthetic_frame()
    frame["y"] = np.random.default_rng(3).integers(110, 180, len(frame)).astype(float)
    out = ev9.score_line_free(frame)
    assert out["label"].startswith("DESCRIPTIVE")
    others = {"v9", "v8", "v7", "v71"}
    for table in (out["all_games"], *out["splits_without_v6"].values()):
        assert set(table["models"]) == others
        assert set(table["v9_gain_over"]) == others - {"v9"}
    assert set(out["splits_without_v6"]) == {"early_n_min_lt_8", "mature_n_min_ge_8"}
    subset = out["games_with_v6_raw_all"]
    have = frame["v6_raw"].notna()
    assert subset["n"] == have.sum() < out["all_games"]["n"] == len(frame)
    assert set(subset["models"]) == others | {"v6"}
    assert all(set(m) == {"mae", "rmse"} for m in subset["models"].values())  # no bias, no mean total
    # Every model is rescored on the same subset, and the line-free mean is what is scored.
    for name, column in (("v6", "v6_raw"), ("v9", "v9_raw"), ("v8", "v8_raw"), ("v7", "v7_mu")):
        assert subset["models"][name]["mae"] == pytest.approx((frame["y"] - frame[column])[have].abs().mean())
    gain = subset["v9_gain_over"]["v6"]["mae_gain"]["point"]
    assert gain == pytest.approx(subset["models"]["v6"]["mae"] - subset["models"]["v9"]["mae"])


def _inputs(frame: pd.DataFrame) -> dict[str, object]:
    games = [
        _game(eid, "2026-11-10T20:00:00Z", DUKE, KANSAS, 70, 70 + i % 20)
        for i, eid in enumerate(frame.event_id)
    ]
    return {"frame_a": frame, "frame_b": None, "dropped_a": 0, "finals": len(games), "games": games}


def _counts(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "finals_2026_27": len(frame),
        "population_a_games": len(frame),
        "population_a_extractor_fallbacks_dropped": 0,
        "population_a_with_v6_raw": int(frame["v6_raw"].notna().sum()),
        "replay_gate_passed": False,
    }


def test_compare_checks_inputs_before_anything_is_claimed(monkeypatch: pytest.MonkeyPatch) -> None:
    ev9 = _script()
    frame = _synthetic_frame(30)
    inputs, counts = _inputs(frame), _counts(frame)
    assert ev9.input_problems(inputs, counts) == []
    assert ev9.input_problems(inputs, {**counts, "population_a_games": 31})
    assert ev9.input_problems({**inputs, "frame_a": frame.assign(y=150.0)}, counts)
    assert ev9.input_problems({**inputs, "frame_a": frame.assign(v8_mu=np.nan)}, counts)
    assert ev9.input_problems({**inputs, "frame_a": frame.assign(v8_raw=np.nan)}, counts)
    assert ev9.input_problems({**inputs, "frame_a": frame.assign(v6_raw=150.0)}, counts)
    assert ev9.input_problems({**inputs, "frame_a": frame.assign(game_date="2026-12-08")}, counts)

    class Later(ev9.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 2, 1, 12, tzinfo=tz)

    monkeypatch.setattr(ev9, "datetime", Later)
    assert ev9.end_day_2027() == "2026-12-08"  # the cutoff holds however late the read runs


def test_failed_dev_gate_is_a_label() -> None:
    ev9 = _script()
    gate = {
        "passed": False,
        "rules": {
            "la_lower_nll": {"pass": True, "value": -0.02},
            "abs_bias_le_1_every_season_line_aware": {"pass": False, "value": 1.07},
        },
        "by_season": {"line_aware": {"2023": {"v9": {"bias": -1.0716}}, "2024": {"v9": {"bias": -0.61}}}},
    }
    assert ev9.dev_gate_label(gate) == "dev gate FAILED: line-aware 2023 bias -1.07, limit 1.0"
    assert ev9.dev_gate_label({"passed": True}) == "dev gate PASSED"


def test_final_pretip_row_holds_against_both_starts(tmp_path: Path) -> None:
    ev9 = _script()
    ledger = tmp_path / "ledgers.db"
    conn = sqlite3.connect(ledger)
    conn.execute(
        "CREATE TABLE ledger_records (pick_id, event_start_utc, line, created_at_utc, ledger_tier, sport,"
        " model_id, market_type, status, decision_payload_json, feature_payload_json)"
    )

    def row(
        pick_id: str, created: str, away: str, status: str = "settled", day: str = "10", **features: float
    ) -> None:
        teams = json.dumps({"home_team": KANSAS, "away_team": away})
        features = {"expected_total": 4.0, "effective_total_sd": 5.0, **features}
        conn.execute(
            "INSERT INTO ledger_records VALUES (?,?,150.5,?,'flat','ncaab','ncaab-total-v6','total',?,?,?)",
            (pick_id, f"2026-{day}T23:00:00+00:00" if "-" in day else f"2026-11-{day}T23:00:00+00:00",
             created, status, teams, json.dumps({"features": features})),
        )  # fmt: skip

    # Duke: the ledger says 23:00 but ESPN's tip was 21:00, so the 22:00 row is in-game.
    row("early", "2026-11-10T12:00:00+00:00", DUKE, "superseded", raw_model_total=1.0)
    row("kept", "2026-11-10T20:00:00+00:00", DUKE, "superseded")  # no raw total: still the final row
    row("ingame", "2026-11-10T22:00:00+00:00", DUKE)
    row("at-tip", "2026-11-10T21:00:00+00:00", DUKE)
    row("clamped", "2026-11-10T22:59:59+00:00", DUKE)
    row("archived", "2026-11-10T20:30:00+00:00", DUKE, "archived")
    row("removed", "2026-11-10T20:45:00+00:00", DUKE, "removed")
    row("only-late", "2026-11-10T21:30:00+00:00", UNC)  # no pre-tip row left at all
    row("after-cutoff", "2026-12-08T12:00:00+00:00", UK, day="12-08")
    conn.commit()
    conn.close()
    finals = ev9.finals_by_pair(
        [
            _game("d", "2026-11-10T21:00:00Z", DUKE, KANSAS, 1, 2),
            _game("u", "2026-11-10T21:00:00Z", UNC, KANSAS, 1, 2),
        ]
    )

    chosen, seen = ev9.load_pretip_rows(ledger, finals)
    (only,) = chosen.values()
    assert (only["pick_id"], only["raw"], only["status"]) == ("kept", None, "superseded")
    assert seen["rows_excluded_by_status"] == {"archived": 1, "removed": 1}
    assert seen["rows_one_second_before_tip"] == 1
    assert seen["rows_at_or_after_espn_start"] == 3
    assert seen["final_rows_replaced_by_an_earlier_row_for_espn_start"] == 1
    assert seen["games_dropped_for_espn_start"] == 1
    assert seen["chosen_rows_by_status"] == {"superseded": 1}


def _freeze(ev9, repo: Path, frame: pd.DataFrame) -> Path:
    """A scratch repository with the files the read requires. The real repository is never used."""
    out = repo / "out"
    out.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, env=ev9.sealed_guard.git_env(), check=True)
    hashes = ev9.pinned_hashes()
    (out / "PREREG.md").write_text(" ".join(hashes.values()), encoding="utf-8")
    gate = {"passed": True, "artifact_hash": hashes["v9_artifact_hash"]}
    (out / "dev_gate.json").write_text(json.dumps(gate), encoding="utf-8")
    (out / "counts.json").write_text(json.dumps(_counts(frame)), encoding="utf-8")
    return out


def test_bad_inputs_leave_the_read_unclaimed(tmp_path: Path) -> None:
    ev9 = _script()
    assert ev9.compare_refusals(repo=tmp_path, out_dir=tmp_path)  # no PREREG.md, so no read
    frame = _synthetic_frame(30)
    out = _freeze(ev9, tmp_path, frame)
    bad = _inputs(frame.assign(v9_mu=np.nan))
    with pytest.raises(SystemExit):
        ev9.run_read(tmp_path, out, lambda with_b: bad)
    assert ev9.read_marker(tmp_path) is None
    assert not (out / "compare_result.json").exists()


def test_resume_scores_the_saved_inputs_without_rebuilding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ev9 = _script()
    frame = _synthetic_frame(60)
    out = _freeze(ev9, tmp_path, frame)
    real_score = ev9.score_inputs
    calls = []

    def crash_after_claim(inputs, totals, *, with_b):
        calls.append(totals)
        if len(calls) == 2:  # 1 is the dry run on made-up totals, 2 is the read itself
            raise RuntimeError("power cut")
        return real_score(inputs, totals, with_b=with_b)

    monkeypatch.setattr(ev9, "score_inputs", crash_after_claim)
    with pytest.raises(RuntimeError):
        ev9.run_read(tmp_path, out, lambda with_b: _inputs(frame))
    assert ev9.read_marker(tmp_path) is not None
    assert calls[0] != calls[1]  # the dry run never saw the real totals
    monkeypatch.setattr(ev9, "score_inputs", real_score)

    def never(with_b: bool) -> dict[str, object]:
        raise AssertionError("a resume must not rebuild")

    # A saved file that changed refuses the resume.
    saved = out / ev9.SNAPSHOT_DIR_NAME / "finals.parquet"
    original = saved.read_bytes()
    pd.read_parquet(saved).assign(total=1.0).to_parquet(saved, index=False)
    with pytest.raises(SystemExit):
        ev9.run_read(tmp_path, out, never)
    saved.write_bytes(original)

    result = ev9.run_read(tmp_path, out, never)
    assert result["read"] == "resumed"
    truth = frame.assign(y=frame["event_id"].map(calls[1]))
    assert result["population_a"] == ev9.score_population(truth, line_aware=True)
    assert result["population_a_line_free"] == ev9.score_line_free(truth)
    with pytest.raises(SystemExit):  # the result exists: read once
        ev9.run_read(tmp_path, out, never)


def test_marker_with_other_hashes_refuses_resume(tmp_path: Path) -> None:
    ev9 = _script()
    out = _freeze(ev9, tmp_path, _synthetic_frame(30))
    assert ev9.compare_refusals(repo=tmp_path, out_dir=out) == []
    ev9.sealed_guard.claim(tmp_path, ev9.MARKER_NAME, {"eval_script_sha256": "something else"})
    assert "no resume" in ev9.compare_refusals(repo=tmp_path, out_dir=out)[0]
