"""Synthetic tests for the nba-ml-v10 fit harness (quick 261202-ijd), plus one real-data parity test.

The script is loaded under a unique module name. Every test passes explicit tmp paths; none calls a
command that resolves the real feature rows, the real artifact or the ledger.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "nba_research" / "ml_v10" / "challenger.py"


def _load() -> object:
    spec = importlib.util.spec_from_file_location("nba_ml_v10_challenger_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["nba_ml_v10_challenger_under_test"] = module
    spec.loader.exec_module(module)
    return module


ch = _load()


def make_rows(n: int = 600, d: int = 5, seed: int = 0, step: bool = False) -> list:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    base = 220.0
    signal = 8.0 * (x[:, 0] > 0) if step else 3.0 * x[:, 0] - 2.0 * x[:, 1]
    margin = signal + rng.normal(scale=1.0, size=n)
    total_rel = 0.5 * x[:, 2] + rng.normal(scale=1.0, size=n)
    win = (margin + rng.normal(scale=1.0, size=n) > 0).astype(int)
    rows = []
    for i in range(n):
        day = f"2015-01-{1 + i // 20:02d}" if i < 580 else "2015-03-01"
        rows.append(
            ch.Row(
                event_id=f"e{i}",
                date=day,
                season_year=2015,
                season_type="regular-season",
                features=x[i].copy(),
                no_call=None,
                baseline=base,
                line_margin=float(signal[i]),
                line_total=base + float(total_rel[i]) * 0.5,
                y_margin=float(margin[i]),
                y_total=base + float(total_rel[i]),
                y_home_win=int(win[i]),
                elo_diff_post=float(margin[i] * 3),
            )
        )
    return rows


def test_loader_masks_holdout_outcomes_and_counts(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    lines = []
    for day in ("2020-01-01", "2023-06-01"):
        lines.append(
            {
                "event_id": day,
                "date": day,
                "season_year": 2020,
                "season_type": "regular-season",
                "features": [1.0, 2.0],
                "no_call": None,
                "league_total_baseline": 220.0,
                "line_margin": 1.0,
                "line_total": 221.0,
                "y_margin": 5,
                "y_total": 230,
                "y_home_win": 1,
                "elo_diff_post": 3.0,
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")
    masked = ch.load_rows(path, "2023-05-08")
    assert masked.holdout_outcomes_read == 0
    early, late = masked.rows
    assert early.y_margin == 5 and early.elo_diff_post == 3.0
    assert (
        late.y_margin is None
        and late.y_total is None
        and late.y_home_win is None
        and late.elo_diff_post is None
    )
    with pytest.raises(ValueError):
        ch.targets([late])
    opened = ch.load_rows(path, "2023-05-08", allow_holdout=True)
    assert opened.holdout_outcomes_read == 1 and opened.rows[1].y_margin == 5


def test_fit_rejects_rows_on_or_after_row_end() -> None:
    rows = make_rows(5)
    rows[2].date = "2026-07-01"
    with pytest.raises(ValueError, match="2026-07-01"):
        ch.check_fit_rows(rows)
    rows[2].date = "2026-06-30"
    ch.check_fit_rows(rows)


def test_split_boundaries_are_the_60_20_20_complete_date_rule() -> None:
    rows = []
    for i in range(100):
        for k in range(3):
            rows.append(
                ch.Row(
                    f"{i}-{k}",
                    f"2015-{1 + i // 28:02d}-{1 + i % 28:02d}",
                    2015,
                    "r",
                    None,
                    "x",
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            )
    train, val, hold, meta = ch.split_rows(rows)
    dates = sorted({r.date for r in rows})
    assert train[-1].date == dates[59] and val[0].date == dates[60]
    assert val[-1].date == dates[79] and hold[0].date == dates[80]
    assert len(train) + len(val) + len(hold) == 300 and meta["method"] == "complete_date_60_20_20"


def test_grids_are_the_pinned_sets() -> None:
    assert set(ch.R_ALPHAS) == {0.01, 0.1, 1.0, 10.0, 100.0, 1000.0}
    assert ch.R_ALPHAS == tuple(sorted(ch.R_ALPHAS, reverse=True))  # alpha 1000 down to 0.01
    assert ch.x_grid() == [(2, 100), (2, 20), (3, 100), (3, 20), (4, 100), (4, 20)]
    assert len(ch.D_S_GRID) == 25 and ch.D_S_GRID[0] == 10.0 and ch.D_S_GRID[-1] == 16.0
    assert ch.D_S_GRID[1] - ch.D_S_GRID[0] == 0.25
    assert ch.X_FIXED["n_jobs"] == 1 and ch.X_FIXED["random_state"] == ch.SEED == 20261202
    assert ch.X_FIXED["learning_rate"] == 0.03 and ch.X_MAX_TREES == 3000 and ch.X_EARLY_STOPPING == 100


def test_x_fit_is_deterministic_and_restores_identically() -> None:
    from model_prediction.models.nba_ml_v10 import head_predict

    rows = make_rows(500)
    x = ch.design(rows)
    y = ch.targets(rows)["margin"]
    a = ch.fit_x_head("reg", x[:400], y[:400], x[400:], y[400:], 3, 20, None, 60)
    b = ch.fit_x_head("reg", x[:400], y[:400], x[400:], y[400:], 3, 20, None, 60)
    assert a["booster"]["b64"] == b["booster"]["b64"]
    assert np.array_equal(head_predict(a, x), head_predict(b, x))
    fixed = ch.fit_x_head("reg", x[:400], y[:400], None, None, 3, 20, a["params"]["n_trees"])
    assert np.allclose(head_predict(fixed, x), head_predict(a, x), atol=1e-9)  # the sliced early-stopped fit


def test_pick_by_band_and_tie_order() -> None:
    assert ch.pick_by_band([1.0, 1.005, 0.99], 0.01) == 0  # earliest within the band of the best
    assert ch.pick_by_band([1.0, 1.02, 0.98], 0.01) == 2  # the best is outside the earlier ones' band
    cands = {
        "margin": [
            ch.fit_x_head(
                "reg", np.zeros((8, 2)) + np.arange(8).reshape(-1, 1), np.arange(8.0), None, None, 2, 100, 2
            )
        ]
        + [
            ch.fit_r_head("reg", np.random.default_rng(0).normal(size=(30, 2)), np.arange(30.0), a)
            for a in ch.R_ALPHAS
        ],
        "win_d": [ch.fit_d_head(s) for s in ch.D_S_GRID[:3]],
        "win": [
            ch.fit_r_head(
                "prob", np.random.default_rng(0).normal(size=(30, 2)), (np.arange(30) % 2).astype(float), a
            )
            for a in ch.R_ALPHAS
        ],
    }
    order = ch.selection_order("margin", cands)
    assert [h["family"] for h in order] == ["R"] * 6 + ["X"]
    assert [h["params"]["alpha"] for h in order[:6]] == list(ch.R_ALPHAS)
    win_order = ch.selection_order("win", cands)
    assert [h["family"] for h in win_order] == ["R"] * 6 + ["D"] * 3


def test_selection_picks_the_best_family_on_planted_data() -> None:
    for step, expected in ((False, "R"), (True, "X")):
        rows = make_rows(900, step=step)
        tr, va = rows[:600], rows[600:]
        data = {
            "x_tr": ch.design(tr),
            "y_tr": ch.targets(tr),
            "x_val": ch.design(va),
            "y_val": ch.targets(va),
        }
        cands = ch.fit_all_candidates(data, 1, 80)
        hco = np.full(len(va), data["y_tr"]["margin"].mean())
        hco_loss = (hco - data["y_val"]["margin"]) ** 2
        picked, table = ch.select_head(
            "margin",
            ch.selection_order("margin", cands),
            data["x_val"],
            data["y_val"]["margin"],
            hco_loss,
            None,
        )
        assert picked["family"] == expected, (step, picked["params"])
        assert sum(e["selected"] for e in table) == 1


def test_d_win_head_uses_the_selected_margin_head() -> None:
    from scipy.special import ndtr

    rows = make_rows(300)
    x, y = ch.design(rows), ch.targets(rows)
    margin = ch.fit_r_head("reg", x, y["margin"], 1.0)
    d = ch.fit_d_head(12.0)
    loss = ch.head_loss_rows("win", d, x, y["win"], margin)
    from model_prediction.models.nba_ml_v10 import head_predict

    expected = ch.logloss_rows(ndtr(head_predict(margin, x) / 12.0), y["win"])
    assert np.allclose(loss, expected)
    with pytest.raises(ValueError):
        ch.head_loss_rows("win", d, x, y["win"], None)


def test_baselines_recover_planted_parameters() -> None:
    rng = np.random.default_rng(1)
    n = 4000
    elo = rng.normal(scale=100.0, size=n)
    margin = 2.0 + 0.04 * elo + rng.normal(scale=10.0, size=n)
    win = (rng.random(n) < 1 / (1 + np.exp(-(0.1 + 0.01 * elo)))).astype(int)
    rows = []
    for i in range(n):
        feats = np.zeros(4)
        feats[0] = elo[i]
        rows.append(
            ch.Row(
                str(i),
                "2015-01-01",
                2015,
                "r",
                feats,
                None,
                220.0,
                None,
                None,
                float(margin[i]),
                230.0,
                int(win[i]),
                None,
            )
        )
    hco, e = ch.fit_hco(rows), ch.fit_elo(rows)
    assert abs(hco.margin - margin.mean()) < 1e-9 and abs(hco.win_rate - win.mean()) < 1e-9
    assert abs(e.a - 2.0) < 0.6 and abs(e.b - 0.04) < 0.05 * 0.04 + 0.002
    assert abs(e.d - 0.01) < 0.002 and abs(e.c - 0.1) < 0.1


def test_c_shuf_logic() -> None:
    ok = ch.shuffled_check_verdict(170.0, 170.0, 300.0, 300.0, 0.69, 0.69)
    assert ok["ok"]
    leaked = ch.shuffled_check_verdict(100.0, 170.0, 300.0, 300.0, 0.69, 0.69)
    assert not leaked["ok"] and not leaked["checks"]["margin"] and leaked["checks"]["total"]
    assert not ch.shuffled_check_verdict(170.0, 170.0, 300.0, 300.0, 0.60, 0.69)["ok"]
    rows = make_rows(900)
    tr, va = rows[:600], rows[600:]
    x, y = ch.design(tr), ch.targets(tr)
    xv, yv = ch.design(va), ch.targets(va)
    hco_mse = float(((y["margin"].mean() - yv["margin"]) ** 2).mean())
    perm = np.random.default_rng(ch.SEED).permutation(len(tr))
    shuffled = ch.fit_r_head("reg", x, y["margin"][perm], 10.0)
    true_fit = ch.fit_r_head("reg", x, y["margin"], 10.0)
    assert ch.head_loss_rows("margin", shuffled, xv, yv["margin"]).mean() >= 0.995 * hco_mse
    assert ch.head_loss_rows("margin", true_fit, xv, yv["margin"]).mean() < 0.995 * hco_mse


def test_permutation_importance_ranks_the_planted_feature_first_and_is_deterministic() -> None:
    rows = make_rows(800)
    x, y = ch.design(rows), ch.targets(rows)
    head = ch.fit_r_head("reg", x, y["margin"], 1.0)

    def score(m: np.ndarray) -> float:
        from model_prediction.models.nba_ml_v10 import head_predict

        return float(((head_predict(head, m) - y["margin"]) ** 2).mean())

    names = [f"f{i}" for i in range(x.shape[1])]
    a = ch.permutation_importance(score, x, names, seed=ch.SEED, repeats=3)
    b = ch.permutation_importance(score, x, names, seed=ch.SEED, repeats=3)
    assert a[0]["feature"] == "f0" and a == b


def test_walk_forward_refits_use_only_rows_before_the_segment_start() -> None:
    rows = make_rows(100)
    for i, r in enumerate(rows):
        r.date = f"2015-{1 + i // 28:02d}-{1 + i % 28:02d}"
        r.season_year = 2015 if i < 60 else 2016
    starts = ch.segment_starts(rows, "2015-02-01")
    assert starts[0] == "2015-02-01" and len(starts) == 2
    seen = []

    def fitter(before: list) -> int:
        seen.append((max(r.date for r in before), len(before)))
        return len(before)

    out = ch.walk_forward(rows, starts, fitter)
    for (start, _), (latest, n) in zip(out, seen, strict=True):
        assert latest < start and n > 0


def test_lambda_refit_recovers_planted_lambda_and_clips_at_zero() -> None:
    rng = np.random.default_rng(3)
    n = 3000
    close = rng.normal(scale=6.0, size=n)
    ml = close + rng.normal(scale=3.0, size=n)
    dates = [f"2015-01-{1 + i % 28:02d}" for i in range(n)]
    boot = ch.ClusterBootstrap(dates, n_boot=300)
    actual = close + 0.4 * (ml - close) + rng.normal(scale=10.0, size=n)
    lam = ch.lambda_refit(ml, close, actual, boot)
    assert (
        abs(lam["lambda_raw"] - 0.4) < 0.15 and lam["lambda_ci"][0] < lam["lambda_raw"] < lam["lambda_ci"][1]
    )
    neg = ch.lambda_refit(ml, close, close - 0.5 * (ml - close) + rng.normal(scale=10.0, size=n), boot)
    assert neg["lambda_raw"] < 0 and neg["lambda_served"] == 0.0
    assert neg["sigma"] > 0


def test_cluster_bootstrap_labels() -> None:
    assert ch.diff_label({"mean": -0.1, "lo": -0.2, "hi": -0.01}, lower_is_better=True) == "IMPROVES"
    assert ch.diff_label({"mean": 0.1, "lo": 0.01, "hi": 0.2}, lower_is_better=True) == "WORSE"
    assert ch.diff_label({"mean": 0.0, "lo": -0.1, "hi": 0.1}, lower_is_better=True) == "NO-DIFFERENCE"
    assert ch.diff_label({"mean": 0.1, "lo": 0.01, "hi": 0.2}, lower_is_better=False) == "IMPROVES"


def test_real_data_parity_serving_vs_frozen_features() -> None:
    """On live-store history the factory model equals the artifact heads applied to the frozen-store rows."""
    from model_prediction.features.base import FeatureStore
    from model_prediction.models.nba_ml_v10 import et_date_of, nba_ml_v10_model, target_from_record

    day = "2026-11-29"
    live = REPO / "data" / "processed" / "nba" / "games.jsonl"
    frozen = REPO / "data" / "research" / "nba_ml_v10" / "live_feature_rows.jsonl"
    if not live.exists() or not frozen.exists():
        pytest.skip("live store or frozen live feature rows absent")
    store = FeatureStore(REPO / "data")
    games = [g for g in store.load_games("nba") if et_date_of(g.start) == day]
    history = store.games_before("nba", day)
    model = nba_ml_v10_model()
    preds, no_calls = model.predict(history, [target_from_record(g) for g in games], day)
    frozen_rows = {
        r["event_id"]: r
        for r in (
            json.loads(line) for line in frozen.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    }
    if no_calls or any(
        frozen_rows[g.event_id]["features"] is None for g in games if g.event_id in frozen_rows
    ):
        pytest.skip("a NoCall on this date (the live store rolled)")
    assert preds and day < "2026-11-30"
    for p in preds:
        ref = frozen_rows[p.event_id]
        assert max(abs(a - b) for a, b in zip(p.features, ref["features"], strict=True)) <= 1e-9
        want = model.outputs_from_vector(ref["features"])
        assert abs(p.margin - want["margin"]) <= 1e-9 and abs(p.p_home - want["p_home"]) <= 1e-9
    for g in games:
        assert (
            g.start.isoformat() < "2026-11-30T05:00:00+00:00"
        )  # every game starts before ET midnight of day + 1
