"""Synthetic tests for the ncaab-total-v6.1 research CLI (quick 261202-3t9).

Run on demand: ``pytest tests/research/test_ncaab_total_v6_1_challenger.py -o addopts='' -q``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from model_prediction.features.base import GameRecord
from model_prediction.models.ncaab_total_v6_1 import TotalCorrectionParams, correct_total

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ncaab_research" / "total_v6_1" / "challenger.py"
MODULE_NAME = "ncaab_total_v6_1_challenger_under_test"
K = 4.0


def _load():
    if MODULE_NAME in sys.modules:
        return sys.modules[MODULE_NAME]
    spec = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


ch = _load()


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _raw_row(event_id: str, day: str, **over) -> dict:
    row = {
        "event_id": event_id,
        "date": day,
        "season_year": 2026,
        "R": 145.0,
        "E": 146.0,
        "S": 17.0,
        "sample": 6,
        "close": 146.5,
        "y": 150,
        "p_over": 0.5,
        "p_under": 0.5,
        "p_push": 0.0,
    }
    row.update(over)
    return row


# ------------------------------------------------------------------------------------------ guards
def test_row_on_eval_start_raises_and_names_the_date(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    _jsonl(path, [_raw_row("a", "2026-11-07"), _raw_row("b", "2026-11-08")])
    with pytest.raises(ValueError, match="2026-11-08"):
        ch.load_rows(path)


def _dated_rows(n_days: int = 50, per_day: int = 4) -> list[dict]:
    start = date(2025, 1, 1)
    out = []
    for d in range(n_days):
        day = (start + timedelta(days=d)).isoformat()
        for g in range(per_day):
            out.append(_raw_row(f"{day}-{g}", day, y=140 + d))
    return out


def test_holdout_outcomes_are_dropped_unless_allowed(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    _jsonl(path, _dated_rows())
    guarded = ch.load_rows(path)
    train, val, hold, _ = ch.split_rows(guarded)
    assert hold and all(r.y is None for r in hold)
    assert all(r.y is not None for r in train + val)
    opened = ch.load_rows(path, allow_holdout=True)
    assert all(r.y is not None for r in opened)


def test_split_equals_default_60_20_20_complete_dates(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    _jsonl(path, _dated_rows(50))
    train, val, hold, meta = ch.split_rows(ch.load_rows(path))
    dates = sorted({r.date for r in train + val + hold})
    assert len(dates) == 50
    assert train[-1].date == dates[29] and val[0].date == dates[30]
    assert val[-1].date == dates[39] and hold[0].date == dates[40]
    assert not ({r.date for r in train} & {r.date for r in val})
    assert meta["method"] == "complete_date_60_20_20"


def test_history_window_excludes_same_day_and_two_seasons_back() -> None:
    def game(eid: str, start: str, season: int) -> GameRecord:
        return GameRecord(eid, start, "NCAAB", "A", "B", 70, 70, "regular-season", season, "STD")

    games = [
        game("old", "2024-12-01T20:00Z", 2025),  # two seasons back from 2027
        game("prev", "2025-12-01T20:00Z", 2026),  # previous season: included
        game("cur", "2026-11-03T20:00Z", 2027),
        game("sameday", "2026-11-05T23:00Z", 2027),  # 18:00 ET on 2026-11-05: same ET day, excluded
        game("late", "2026-11-06T03:00Z", 2027),  # 22:00 ET on 2026-11-05: same ET day, excluded
    ]
    games.sort(key=lambda g: g.start)
    starts = [g.start for g in games]
    live = {g.event_id for g in ch.history_window(games, starts, "2026-11-05", 2027, "live")}
    assert live == {"prev", "cur"}
    all_hist = {g.event_id for g in ch.history_window(games, starts, "2026-11-05", 2027, "all")}
    assert all_hist == {"old", "prev", "cur"}


# ------------------------------------------------------------------------------------------ parity
def test_vector_forms_match_correct_total() -> None:
    rng = np.random.default_rng(3)
    params = TotalCorrectionParams(
        credibility_constant=K,
        bucket_edges=(5, 10, 20),
        a=(1.5, -0.5, 0.3, 2.0),
        k=(0.9, 0.95, 1.0, 1.1),
        w=(0.2, 0.4, 0.6, 0.8),
        k_ou=2.5,
    )
    E = rng.normal(147, 8, 400)
    S = rng.uniform(14, 22, 400)
    s = rng.integers(0, 30, 400).astype(float)
    C = np.where(rng.random(400) < 0.3, np.round(E), np.floor(E) + 0.5)
    mean, dsd, ou = ch.vec_mean_sd(E, S, s, params)
    over, under = ch.vec_over_under(C, mean, ou)
    for i in range(400):
        ref = correct_total(E[i], S[i], s[i], C[i], params)
        assert mean[i] == pytest.approx(ref.mean)
        assert dsd[i] == pytest.approx(ref.density_sd)
        assert ou[i] == pytest.approx(ref.ou_sd)
        assert over[i] == pytest.approx(ref.p_over, abs=1e-12)
        assert under[i] == pytest.approx(ref.p_under, abs=1e-12)


# ------------------------------------------------------------------------------------------ fitting
def _synthetic_rows(
    n: int,
    *,
    a_by_bucket=(0.0, 0.0, 0.0, 0.0),
    k_true: float = 1.0,
    w_true: float = 0.40,
    seed: int = 1,
    start: str = "2024-01-01",
    gap_noise: float = 0.0,
    ou_truth_sd: float | None = None,
    s_base: float = 16.5,
) -> list:
    """Rows whose outcome is R + a_b + noise with the planted density parameters."""
    rng = np.random.default_rng(seed)
    d0 = date.fromisoformat(start)
    rows = []
    for i in range(n):
        s = int(rng.integers(0, 40))
        b = sum(1 for e in (5, 10, 20) if s >= e)
        drag = K / (s + K)
        z = s / (s + K)
        R = float(rng.normal(147, 6))
        sd_v6 = s_base * (1.0 + 0.40 * drag)
        true_sd = s_base * k_true * (1.0 + w_true * drag) if ou_truth_sd is None else ou_truth_sd
        y = R + a_by_bucket[b] + rng.normal(0, true_sd)
        close = float(np.floor(R + rng.normal(0, gap_noise)) + 0.5)
        E = z * R + (1 - z) * close
        rows.append(
            ch.Row(
                event_id=f"e{i}",
                date=(d0 + timedelta(days=i // 60)).isoformat(),
                season_year=2025,
                R=R,
                E=E,
                S=sd_v6,
                sample=s,
                close=close,
                y=int(np.rint(y)),
                p_over=0.5,
                p_under=0.5,
                p_push=0.0,
            )
        )
    return rows


def test_level_fits_recover_planted_offsets() -> None:
    planted = (3.0, -2.0, 1.0, 0.5)
    rows = _synthetic_rows(60_000, a_by_bucket=planted, s_base=1.5)
    edges = (5, 10, 20)
    lv = ch.fit_levels(rows, edges)
    assert lv["L0"] == (0.0,) * 4
    assert lv["L1"][0] == pytest.approx(float(np.mean(planted_weighted(rows, planted))), abs=0.05)
    for got, want in zip(lv["L2"], planted, strict=True):
        assert got == pytest.approx(want, abs=0.05)


def planted_weighted(rows, planted):
    return [planted[sum(1 for e in (5, 10, 20) if r.sample >= e)] for r in rows]


def test_density_fits_recover_planted_scale_and_widening() -> None:
    edges = (5, 10, 20)
    rows = _synthetic_rows(60_000, k_true=0.88, w_true=0.40, seed=2)
    f1 = ch.fit_density("D1F", rows, (0.0,) * 4, edges, K)
    assert f1["k"] == pytest.approx(0.88, abs=0.03)
    rows2 = _synthetic_rows(80_000, k_true=0.92, w_true=0.9, seed=4)
    for opt in ("D2F", "D2B"):
        f2 = ch.fit_density(opt, rows2, (0.0,) * 4, edges, K)
        assert f2["k"] == pytest.approx(0.92, abs=0.03)
        assert f2["w"] == pytest.approx(0.9, abs=0.03) or opt == "D2B"
    assert ch.fit_density("D0", rows, (0.0,) * 4, edges, K)["k"] == 1.0


def test_ou_scale_widens_when_the_gap_is_noise_and_stays_near_one_when_calibrated() -> None:
    edges = (5, 10, 20)
    # model mean sits far from the close but the outcome follows the close: over-confident -> k_ou > 1
    rng = np.random.default_rng(5)
    rows = []
    for i in range(30_000):
        close = 145.5 + float(rng.integers(-8, 9))
        R = close + float(rng.normal(0, 9))
        y = int(np.rint(close + rng.normal(0, 16.5)))
        rows.append(
            ch.Row(f"n{i}", f"2024-02-{i % 27 + 1:02d}", 2025, R, R, 16.5, 12, close, y, 0.5, 0.5, 0.0)
        )
    noisy = ch.fit_ou_scale(rows, ch.make_params(K, edges))
    assert noisy["k_ou"] > 1.4
    # calibrated: the outcome follows the model and the close sits on the model
    calibrated = []
    for i in range(30_000):
        R = float(rng.normal(147, 6))
        close = float(np.floor(R + rng.normal(0, 8)) + 0.5)
        y = int(np.rint(R + rng.normal(0, 16.5)))
        calibrated.append(
            ch.Row(f"c{i}", f"2024-03-{i % 27 + 1:02d}", 2025, R, R, 16.5, 12, close, y, 0.5, 0.5, 0.0)
        )
    cal = ch.fit_ou_scale(calibrated, ch.make_params(K, edges))
    assert cal["k_ou"] == pytest.approx(1.0, abs=0.12)


def test_bucket_merge_fires_below_500_rows() -> None:
    rows = _synthetic_rows(60_000, seed=6)
    edges, merges = ch.merged_bucket_edges(rows)
    assert edges == (5, 10, 20) and merges == []
    few = [r for r in rows if not (5 <= r.sample < 10)][:30_000] + [r for r in rows if 5 <= r.sample < 10][
        :100
    ]
    edges2, merges2 = ch.merged_bucket_edges(few)
    assert 10 in edges2 and 5 in edges2 or merges2  # the sparse 5-9 bucket is merged upward
    assert merges2 and merges2[0]["bucket"] == 1 and merges2[0]["dropped_edge"] == 10


# ------------------------------------------------------------------------------------------ selection
def test_ties_go_to_the_earlier_option_and_none_can_win() -> None:
    order = ("L0", "L1", "L2")
    assert ch.pick_option(order, {"L0": 10.000, "L1": 9.995, "L2": 10.2}, 0.01) == "L0"
    assert ch.pick_option(order, {"L0": 10.0, "L1": 9.5, "L2": 9.501}, 0.01) == "L1"
    assert ch.pick_option(order, {"L0": 10.0, "L1": 9.99, "L2": 9.4}, 0.01) == "L2"


def _patch_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rows: list[dict]) -> None:
    rows_path = tmp_path / "history_rows.jsonl"
    _jsonl(rows_path, rows)
    monkeypatch.setattr(ch, "ROWS_PATH", rows_path)
    monkeypatch.setattr(ch, "OUT", tmp_path / "out")
    monkeypatch.setattr(ch, "FIT_PATH", tmp_path / "out" / "fit_selection.json")
    monkeypatch.setattr(ch, "ARTIFACT_OUT", tmp_path / "cfg" / "ncaab-total-v6.1.json")
    (tmp_path / "out").mkdir()


def _rows_as_dicts(rows: list) -> list[dict]:
    return [
        {
            "event_id": r.event_id,
            "date": r.date,
            "season_year": r.season_year,
            "R": r.R,
            "E": r.E,
            "S": r.S,
            "sample": r.sample,
            "close": r.close,
            "y": r.y,
            "p_over": 0.5,
            "p_under": 0.5,
            "p_push": 0.0,
        }
        for r in rows
    ]


def test_fit_end_to_end_selects_planted_level_and_never_reads_the_holdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from model_prediction.models.ncaab_spread_v6 import load_verified_artifact

    rows = _synthetic_rows(30_000, a_by_bucket=(4.0, 4.0, 4.0, 4.0), seed=11)
    _patch_paths(monkeypatch, tmp_path, _rows_as_dicts(rows))
    assert ch.cmd_fit(ch.build_parser().parse_args(["fit"])) == 0
    fit = json.loads((tmp_path / "out" / "fit_selection.json").read_text(encoding="utf-8"))
    assert fit["holdout_outcomes_read"] == 0
    assert fit["verdict"] == "SELECTED" and fit["selected"]["level"] in ("L1", "L2")
    assert fit["windows"]["holdout_end"] < "2026-11-08"
    art = load_verified_artifact(tmp_path / "cfg" / "ncaab-total-v6.1.json")
    assert art["base_model"] == "ncaab-total-v6" and art["not_served"] is True
    assert art["status"] == "research_shadow"
    assert art["params"]["a"][0] == pytest.approx(4.0, abs=0.5)
    with pytest.raises(SystemExit):  # a second fit refuses without --force
        ch.cmd_fit(ch.build_parser().parse_args(["fit"]))


def test_fit_all_none_freezes_the_non_none_diagnostic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = _synthetic_rows(24_000, seed=12)
    _patch_paths(monkeypatch, tmp_path, _rows_as_dicts(rows))
    monkeypatch.setattr(ch, "pick_option", lambda order, losses, band: order[0])
    assert ch.cmd_fit(ch.build_parser().parse_args(["fit"])) == 0
    fit = json.loads((tmp_path / "out" / "fit_selection.json").read_text(encoding="utf-8"))
    assert fit["verdict"] == "NO CORRECTION SELECTED"
    assert fit["selected"] == {"level": "L0", "density": "D0", "ou": "P0"}
    assert fit["frozen_status"] == "diagnostic_not_selected"
    assert fit["frozen_selected"] == {"level": "L1", "density": "D1F", "ou": "P1"}
    art = json.loads((tmp_path / "cfg" / "ncaab-total-v6.1.json").read_text(encoding="utf-8"))
    assert art["status"] == "diagnostic_not_selected"


# ------------------------------------------------------------------------------------------ bootstrap
def test_bootstrap_is_deterministic_and_matches_the_reference_draw() -> None:
    dates = [f"2025-01-{d:02d}" for d in range(1, 13) for _ in range(3)]
    values = np.arange(len(dates), dtype=float) ** 1.1
    boot = ch.ClusterBootstrap(dates, n_boot=500, seed=20261202)
    again = ch.ClusterBootstrap(dates, n_boot=500, seed=20261202)
    assert np.array_equal(boot.means(values), again.means(values))
    n = 12
    draws = np.random.default_rng(20261202).integers(0, n, size=(500, n))
    day_idx = np.repeat(np.arange(n), 3)
    ref = []
    for d in draws:
        w = np.bincount(d, minlength=n)
        ref.append(float((w[day_idx] * values).sum() / w[day_idx].sum()))
    assert np.allclose(boot.means(values), ref)


def test_label_rules_at_the_interval_boundaries() -> None:
    lo = {"mean": -0.1, "lo": -0.3, "hi": -0.0001}
    assert ch.diff_label(lo, lower_is_better=True) == "IMPROVES"
    assert ch.diff_label(lo, lower_is_better=False) == "WORSE"
    straddle = {"mean": 0.0, "lo": -0.1, "hi": 0.0}
    assert ch.diff_label(straddle, lower_is_better=True) == "NO-DIFFERENCE"
    up = {"mean": 0.2, "lo": 0.0001, "hi": 0.4}
    assert ch.diff_label(up, lower_is_better=True) == "WORSE"
    assert ch.diff_label(up, lower_is_better=False) == "IMPROVES"
