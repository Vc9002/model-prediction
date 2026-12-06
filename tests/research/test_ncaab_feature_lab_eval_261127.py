"""Synthetic tests for the NCAAB feature-lab evaluator (quick 261127-2zu, Task 2). No real data is read."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
LAB = REPO / "scripts" / "ncaab_research" / "feature_lab_261127"
sys.path.insert(0, str(LAB))
import lab_common as lc

_spec = importlib.util.spec_from_file_location("fl_evaluate", LAB / "evaluate.py")
ev = importlib.util.module_from_spec(_spec)
sys.modules["fl_evaluate"] = ev
_spec.loader.exec_module(ev)

from model_prediction.ncaab_first_sighting_report import cell_stats

N_DAYS, PER_DAY = 300, 20


def synth_rule() -> dict:
    cols = ["f_h", "f_a", "miss_N1"]
    return {
        "id": "synthetic",
        "families": {},
        "groups": {"N1": {"paired": ["f"], "status": "NEW"}},
        "design_columns": {"N1": {"spread": cols, "total": cols}},
        "joint": {"prior_k_by_market": {"spread": 30, "total": 29, "moneyline": 14}},
        "cohort": {"seasons": [2024]},
        "coverage_restrictions": {},
        "screen_candidates": ["a:spread:N1", "b:spread:N1"],
        "estimators": {"ridge": {"alpha_grid": [1, 100]}, "gbm": {}},
        "holdout": {"k_holdout": 15, "bootstrap": {"resamples": 400, "seed": 17}},
        "betting": {"bet_threshold_grid_points": [0.5, 1.0, 1.5, 2.0]},
        "price": {
            "taker_price_cents": {"spread": 52.749, "total": 52.749, "moneyline": 52.749},
            "maker_reference_cents": {"spread": 49.0, "total": 49.0, "moneyline": 49.0},
            "ask_median_cents": {"spread": 51.0},
        },
        "shortlist": {
            "cells": {"a": ["spread", "total", "moneyline"], "b": ["spread", "total"]},
            "max": 15,
            "ranking": {"a_spread": "improvement divided by its bootstrap SE", "b_spread": "point"},
        },
        "split": {"validation_start": "2024-04-29", "holdout_start": "2024-06-28"},
        "caveats": [],
    }


def synth_library(
    signal: float, seed: int = 3, total_bias: float = 0.0
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    rng = np.random.default_rng(seed)
    n = N_DAYS * PER_DAY
    days = pd.date_range("2023-11-01", periods=N_DAYS, freq="D").strftime("%Y-%m-%d")
    df = pd.DataFrame(
        {
            "event_id": [str(i) for i in range(n)],
            "home_team_id": ["1"] * n,
            "season": 2024,
            "game_date": np.repeat(days, PER_DAY),
            "served_mu_margin": rng.normal(5, 8, n),
            "served_scale_margin": 10.0,
            "served_dist": "t8",
            "served_mu_total": rng.normal(145, 10, n),
            "served_scale_total": 18.0,
            "served_dist_total": "normal",
            "early28": False,
            "tier_pair": "LL",
            "f_h": rng.normal(0, 1, n),
            "f_a": rng.normal(0, 1, n),
            "miss_N1": 0.0,
        }
    )
    df["line_spread_home"] = np.round(df["served_mu_margin"] + rng.normal(0, 1, n)) + 0.5
    df["line_total"] = np.round(df["served_mu_total"]) + 0.5
    margin = np.round(df["served_mu_margin"] + signal * (df["f_h"] - df["f_a"]) + rng.normal(0, 10, n))
    total = np.round(df["served_mu_total"] + total_bias + rng.normal(0, 15, n))
    home = (total + margin) / 2
    scores = {e: (float(h), float(t - h)) for e, h, t in zip(df["event_id"], home, total, strict=True)}
    # second pure-noise group, drawn last so the earlier synthetic draws stay identical
    df["g_h"], df["g_a"], df["miss_N2"] = rng.normal(0, 1, n), rng.normal(0, 1, n), 0.0
    return ev.add_window(df, synth_rule()), scores


def run_pipeline(signal: float, tmp_path: Path) -> tuple[dict, dict]:
    rule = synth_rule()
    lib, scores = synth_library(signal)
    pre = ev.attach_outcomes(lib[lib["window"] != "holdout"].reset_index(drop=True), scores)
    screen = ev.run_screen(rule, pre, full=True)
    screen["rule_sha256"] = "sha-synthetic"

    def join(d: pd.DataFrame) -> pd.DataFrame:
        return ev.attach_outcomes(d[d["window"].isin(["train", "holdout"])].reset_index(drop=True), scores)

    hold = ev.run_holdout(rule, "sha-synthetic", lib, screen, tmp_path / "read_log.jsonl", {}, join)
    return screen, hold


# ----------------------------------------------------------------------------------------------- guard
def _guard_files(tmp_path: Path) -> dict[str, Path]:
    lib = tmp_path / "library.parquet"
    pd.DataFrame({"season": [2024], "game_date": ["2024-01-01"]}).to_parquet(lib)
    lib_sha = lc.sha256_file(lib)
    rule = {"id": "r", "library": {"path": str(lib), "sha256": lib_sha}}
    sha = lc.canonical_sha256(rule)
    paths = {
        "rule": tmp_path / "rule.json",
        "stamp": tmp_path / "rule.sha256",
        "manifest": tmp_path / "m.json",
    }
    paths["rule"].write_text(json.dumps(rule), encoding="utf-8")
    paths["stamp"].write_text(f"{sha}  rule.json\n", encoding="utf-8")
    paths["manifest"].write_text(
        json.dumps({"rule_sha256": sha, "library_sha256": lib_sha}), encoding="utf-8"
    )
    paths["lib"] = lib
    return paths


def _guard(p: dict[str, Path], git=lambda a: True):
    return ev.guard(p["rule"], p["stamp"], p["manifest"], p["lib"], git=git)


def test_guard_accepts_matching_files(tmp_path: Path) -> None:
    rule, sha = _guard(_guard_files(tmp_path))
    assert rule["id"] == "r" and len(sha) == 64


def test_guard_refuses_rule_hash_change(tmp_path: Path) -> None:
    p = _guard_files(tmp_path)
    rule = json.loads(p["rule"].read_text())
    rule["id"] = "edited"
    p["rule"].write_text(json.dumps(rule), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        _guard(p)
    assert e.value.code == 2


def test_guard_refuses_stamp_mismatch_alone(tmp_path: Path) -> None:
    p = _guard_files(tmp_path)
    p["stamp"].write_text("0" * 64 + "  rule.json\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        _guard(p)
    assert e.value.code == 2


def test_guard_refuses_dirty_committed_copy(tmp_path: Path) -> None:
    p = _guard_files(tmp_path)
    with pytest.raises(SystemExit) as e:
        _guard(p, git=lambda a: a[0] != "diff")
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        _guard(p, git=lambda a: a[0] != "merge-base")
    assert e.value.code == 2


def test_guard_refuses_library_sha_change(tmp_path: Path) -> None:
    p = _guard_files(tmp_path)
    pd.DataFrame({"season": [2024, 2025], "game_date": ["2024-01-01", "2025-01-01"]}).to_parquet(p["lib"])
    with pytest.raises(SystemExit) as e:
        _guard(p)
    assert e.value.code == 2


# ----------------------------------------------------------------------------------------------- lock
def test_library_with_2027_rows_refused(tmp_path: Path) -> None:
    lib = tmp_path / "lib.parquet"
    pd.DataFrame(
        {"event_id": ["1"], "home_team_id": ["9"], "season": [2027], "game_date": ["2026-11-10"]}
    ).to_parquet(lib)
    with pytest.raises(SystemExit) as e:
        ev.load_library(lib)
    assert e.value.code == 2


def test_outcome_loader_drops_locked_and_capped_records(tmp_path: Path) -> None:
    sb = tmp_path / "scoreboard.jsonl"
    recs = [
        {
            "date": "20250105",
            "http_status": 200,
            "events": [
                {
                    "event_id": "a",
                    "season_year": 2025,
                    "start_utc": "2025-01-05T20:00Z",
                    "completed": True,
                    "home_team_id": "9",
                    "home_score": 70,
                    "away_score": 60,
                }
            ],
        },
        {
            "date": "20250301",
            "http_status": 200,
            "events": [
                {
                    "event_id": "b",
                    "season_year": 2025,
                    "start_utc": "2025-03-01T20:00Z",
                    "completed": True,
                    "home_team_id": "9",
                    "home_score": 71,
                    "away_score": 61,
                }
            ],
        },
        {
            "date": "20261110",
            "http_status": 200,
            "events": [
                {
                    "event_id": "c",
                    "season_year": 2027,
                    "start_utc": "2026-11-10T20:00Z",
                    "completed": True,
                    "home_team_id": "9",
                    "home_score": 72,
                    "away_score": 62,
                }
            ],
        },
    ]
    sb.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    wanted = {"a": "9", "b": "9", "c": "9"}
    got, stats = ev.load_outcomes(wanted, [sb], date_cap="2025-02-09")
    assert set(got) == {"a"}
    assert stats["locked_records_skipped"] == 1
    got_all, _ = ev.load_outcomes(wanted, [sb])
    assert set(got_all) == {"a", "b"}


# ----------------------------------------------------------------------------------------------- read log
def test_second_holdout_read_refused(tmp_path: Path) -> None:
    log = tmp_path / "read_log.jsonl"
    ev.append_read_log(log, {"rule_sha256": "x", "shortlist": []})
    with pytest.raises(SystemExit) as e:
        ev.append_read_log(log, {"rule_sha256": "x", "shortlist": []})
    assert e.value.code == 2
    assert len(log.read_text().splitlines()) == 1


# ----------------------------------------------------------------------------------------------- fitting
def test_scaler_and_fit_ignore_non_train_rows() -> None:
    rule = synth_rule()
    lib, scores = synth_library(2.0)
    df = ev.attach_outcomes(lib, scores)
    c = ev.build_candidates(rule)[1]
    f1 = ev.fit_cand(c, df, "single", 10.0, rule)
    df2 = df.copy()
    later = df2["window"] != "train"
    df2.loc[later, ["f_h", "f_a"]] = 999.0
    df2.loc[later, "y_b_spread"] = -50.0
    f2 = ev.fit_cand(c, df2, "single", 10.0, rule)
    assert np.allclose(f1.scaler.mu, f2.scaler.mu) and np.allclose(f1.scaler.sd, f2.scaler.sd)
    assert np.allclose(f1.beta, f2.beta) and f1.ymean == f2.ymean


def test_paired_columns_follow_group_transform() -> None:
    c = ev.build_candidates(synth_rule())[1]
    df = pd.DataFrame(
        {"f_h": [3.0], "f_a": [1.0], "miss_N1": [0.0], "line_spread_home": [0.0], "line_total": [0.0]}
    )
    x, names = ev.design(df, ["f_h", "f_a", "miss_N1"], c, "spread")
    assert names == ["f_diff", "miss_N1"] and x[0, 0] == 2.0
    x, names = ev.design(df, ["f_h", "f_a", "miss_N1"], c, "total")
    assert names == ["f_sum", "miss_N1"] and x[0, 0] == 4.0


# ----------------------------------------------------------------------------------------------- end to end
def test_planted_signal_passes_screen_and_holdout(tmp_path: Path) -> None:
    screen, hold = run_pipeline(3.0, tmp_path)
    ids = {s["id"] for s in screen["shortlist"]}
    assert {"a:spread:N1", "b:spread:N1"} <= ids
    assert hold["verdicts"]["a"]["spread"]["verdict"] == "IMPROVES-MODEL"
    assert hold["verdicts"]["b"]["spread"]["verdict"] == "GO-PROVISIONAL"
    assert hold["verdicts"]["b"]["total"]["verdict"] == "NO-GO"
    assert len((tmp_path / "read_log.jsonl").read_text().splitlines()) == 1
    assert hold["rows_2027_reaching_outcome_join"] == 0


def test_pure_noise_is_no_go(tmp_path: Path) -> None:
    _, hold = run_pipeline(0.0, tmp_path)
    assert hold["verdicts"]["a"]["spread"]["verdict"] == "NO-IMPROVEMENT"
    assert hold["verdicts"]["b"]["spread"]["verdict"] == "NO-GO"


def test_empty_shortlist_still_logs_one_read(tmp_path: Path) -> None:
    rule = synth_rule()
    called = []
    hold = ev.run_holdout(
        rule,
        "s",
        pd.DataFrame(),
        {"rule_sha256": "s", "shortlist": []},
        tmp_path / "log.jsonl",
        {},
        lambda d: called.append(1),
    )
    assert not called and hold["shortlist"] == [] and hold["holdout_rows_loaded"] == 0
    assert all(
        v["reason"] == "empty shortlist: not scored" for t in hold["verdicts"].values() for v in t.values()
    )
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 1


# ----------------------------------------------------------------------------------------------- shortlist
def _entry(cid: str, point: float, lb: float, se: float = 1.0, ncols: int = 3) -> dict:
    return {
        "id": cid,
        "cell": "b:spread",
        "grid": "g",
        "alpha": 1.0,
        "threshold": 1.0,
        "n_design_cols": ncols,
        "primary_metric": "mse_delta",
        "primary": {"point": point, "ci95": [lb, 1.0], "se": se},
    }


def test_shortlist_caps_three_per_cell_ranked_by_point() -> None:
    entries = [
        _entry("c1", 0.1, 0.01),
        _entry("c2", 0.5, 0.02),
        _entry("c3", 0.3, 0.01),
        _entry("c4", 0.2, 0.03),
        _entry("c5", 0.9, -0.01),
    ]
    sl = ev.shortlist(entries, synth_rule())
    assert [s["id"] for s in sl] == ["c2", "c3", "c4"]


def test_shortlist_ranking_follows_the_pinned_rule_strings() -> None:
    """b cells rank by point improvement even though 'MSE delta' contains 'SE'; a_spread ranks by point/SE."""
    pinned = json.loads((LAB / "rule_feature_lab_261127.json").read_text(encoding="utf-8"))
    rule = {**synth_rule(), "shortlist": pinned["shortlist"]}
    b = [_entry("big", 0.9, 0.1, se=0.9), _entry("sharp", 0.5, 0.1, se=0.05)]
    assert [s["id"] for s in ev.shortlist(b, rule)] == ["big", "sharp"]
    a = [{**e, "cell": "a:spread"} for e in b]
    assert [s["id"] for s in ev.shortlist(a, rule)] == ["sharp", "big"]


# ----------------------------------------------------------------------------------------------- pricing
def test_fee_netted_roi_matches_cell_stats() -> None:
    ask = 0.51
    pred = np.array([2.0, 2.0, -2.0, 2.0, -3.0, 0.1])
    y = np.array([3.0, -1.0, -5.0, 4.0, 2.0, 1.0])
    bt = ev.Boot(["d"] * 6, 50, 17)
    rec = ev.side_record(bt, np.array(["d"] * 6), pred, y, 1.0, {"taker": ev.taker_all_in(ask)})
    graded = [(bool(np.sign(p) == np.sign(t)), ask) for p, t in zip(pred[:5], y[:5], strict=True)]
    assert rec["bets"] == 5
    assert rec["roi_taker"]["point"] == pytest.approx(cell_stats(graded)["roi_net"])
    assert ev.taker_all_in(ask) * 100 == pytest.approx(52.749, abs=1e-3)  # rule pins 3 dp


def test_card_has_no_american_odds_tokens(tmp_path: Path) -> None:
    screen, hold = run_pipeline(3.0, tmp_path)
    plumbing = {"verdict": "NO_LEAK", "seeds": [1], "share_lb_pos_by_seed": {"1": 0.0}}
    card = ev.render_card(synth_rule(), "sha-synthetic", plumbing, screen, hold)
    assert "GO-PROVISIONAL" in card and "c all-in" in card
    assert not re.search(ev.AMERICAN, card)
    with pytest.raises(AssertionError):
        ev.render_card({**synth_rule(), "id": "price -110"}, "s", plumbing, screen, hold)


def test_stop_card_reports_not_scored_without_price_tokens() -> None:
    rule = {**synth_rule(), "screen_candidates": ["a:total:N1", "a:spread:N1", "b:spread:N1"]}
    detail = {"1": {"n_tests": 3, "lb_pos": ["a:total:N1"]}, "2": {"n_tests": 3, "lb_pos": ["a:total:N1"]}}
    plumbing = {
        "verdict": "LEAK_SUSPECT",
        "share_lb_pos_by_seed": {"1": 0.33, "2": 0.33},
        "detail": detail,
        "outcome_join": {"joined": 10, "rows_2027_reaching_outcome_join": 0},
    }
    card = ev.render_stop_card(rule, "sha", plumbing, None)
    assert "NOT-SCORED" in card and "NO-GO" not in card.replace("not NO-GO", "")
    assert "| a:total | 1 | 1, 1 |" in card
    assert not re.search(ev.AMERICAN, card)


# ----------------------------------------------------------------------------------------------- amended baseline
def test_target_a_baseline_carries_the_train_intercept() -> None:
    """Amended rule: a served-total bias with zero feature signal must NOT pass the a:total screen; the same
    candidate does clear against the raw served number (so the test can see the intercept). Removing the
    baseline intercept from the target (a) metrics makes this test fail."""
    rule = {**synth_rule(), "screen_candidates": ["a:total:N1"]}
    lib, scores = synth_library(0.0, total_bias=-6.0)
    pre = ev.attach_outcomes(lib[lib["window"] != "holdout"].reset_index(drop=True), scores)
    screen = ev.run_screen(rule, pre, full=True)
    e = screen["entries"][0]
    assert e["base_const"] == pytest.approx(-6.0, abs=0.5)
    assert e["metrics"]["baseline_train_mean_residual"] == e["base_const"]
    assert e["primary"]["ci95"][0] <= 0 and screen["shortlist"] == []
    assert e["metrics"]["vs_raw_served"]["mae"]["ci95"][0] > 0
    assert e["metrics"]["intercept_vs_raw_served"]["mae"]["ci95"][0] > 0
    assert abs(e["metrics"]["over_brier"]["point"]) < abs(
        e["metrics"]["vs_raw_served"]["over_brier"]["point"]
    )


def test_served_prob_shift_moves_baseline_not_labels() -> None:
    lib, scores = synth_library(0.0)
    df = ev.attach_outcomes(lib, scores).iloc[:200]
    z = np.zeros(len(df))
    for m in ("spread", "total", "moneyline"):
        p0, _, o0 = ev.served_prob(df, m, z)
        p1, pc, o1 = ev.served_prob(df, m, z, 3.0)
        assert np.array_equal(np.nan_to_num(o0, nan=-1), np.nan_to_num(o1, nan=-1))
        assert np.allclose(pc, p0) and (p1 > p0).all()


def synth_full_rule() -> dict:
    rule = synth_rule()
    g2 = ["g_h", "g_a", "miss_N2"]
    rule["groups"] = {**rule["groups"], "N2": {"paired": ["g"], "status": "NEW"}}
    rule["design_columns"] = {**rule["design_columns"], "N2": {"spread": g2, "total": g2}}
    rule["families"] = {
        "V10": {
            "grid": {"beta": {}, "isotonic": {}},
            "prior_k_by_market": {"spread": 21, "total": 20, "moneyline": 14},
        }
    }
    rule["estimators"] = {
        **rule["estimators"],
        "gbm": {
            "max_iter": 20,
            "max_depth": 2,
            "min_samples_leaf": 50,
            "learning_rate": 0.1,
            "random_state": 17,
        },
    }
    rule["screen_candidates"] = [
        "a:spread:N1",
        "a:total:N1",
        "a:spread:V10",
        "a:total:V10",
        "a:moneyline:V10",
        "a:spread:J1",
        "a:spread:J2",
        "b:spread:N1",
        "b:total:N1",
        "b:spread:J1",
    ]
    return rule


def test_holdout_scores_every_candidate_kind(tmp_path: Path) -> None:
    """Every kind reaching the one-shot holdout (ridge, GBM, V10, total cell, moneyline @spread-fit, joint
    ablations) must score without error: a crash after the read-log line cannot be retried."""
    rule = synth_full_rule()
    lib, scores = synth_library(3.0, total_bias=-4.0)
    pre = ev.attach_outcomes(lib[lib["window"] != "holdout"].reset_index(drop=True), scores)
    screen = ev.run_screen(rule, pre, full=True)
    keys = ("id", "cell", "grid", "alpha", "threshold", "primary_metric")
    sl = [
        {**{k: e[k] for k in keys}, "source_id": e.get("source_id", e["id"]), "rank_value": 0.0}
        for e in screen["entries"]
    ]
    assert len(sl) <= 15 and any(s["id"].endswith("@spread-fit") for s in sl)
    screen = {**screen, "shortlist": sl, "rule_sha256": "s"}

    def join(d: pd.DataFrame) -> pd.DataFrame:
        return ev.attach_outcomes(d[d["window"].isin(["train", "holdout"])].reset_index(drop=True), scores)

    hold = ev.run_holdout(rule, "s", lib, screen, tmp_path / "log.jsonl", {}, join)
    assert set(hold["results"]) == {s["id"] for s in sl}
    joint = {
        "a:spread:J1",
        "a:spread:J2",
        "b:spread:J1",
        "a:moneyline:J1@spread-fit",
        "a:moneyline:J2@spread-fit",
    }
    assert set(hold["ablations"]) == joint
    assert all(set(ab) == {"N1", "N2"} for ab in hold["ablations"].values())
    for s in sl:
        r = hold["results"][s["id"]]
        assert r[s["primary_metric"]]["n"] > 0 and "lb_adj" in r[s["primary_metric"]]
        if s["cell"].startswith("a:"):
            assert "vs_raw_served" in r and "baseline_train_mean_residual" in r
    tot = hold["results"]["a:total:N1"]["baseline_train_mean_residual"]
    assert tot == pytest.approx(-4.0, abs=0.6)
    assert hold["verdicts"]["a"]["spread"]["verdict"] == "IMPROVES-MODEL"
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 1
    plumbing = {
        "verdict": "NO_LEAK",
        "seeds": [1],
        "share_lb_pos_by_seed": {"1": 0.0},
        "detail": {"1": {"n_tests": 10, "lb_pos": []}},
    }
    card = ev.render_card(rule, "s", plumbing, screen, hold)
    assert "POST-HOC" in card and "BIAS-CORRECTED" in card and "vs RAW served" in card
    assert "Per-candidate holdout verdicts" in card and "| a:spread:N1 | PASS |" in card
    assert not re.search(ev.AMERICAN, card)
    md = ev.render_screen_md("s", screen)
    assert "vs RAW served" in md
