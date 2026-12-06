"""Synthetic tests for the nba-ml-v10 fit harness (quick 261202-ijd), plus one real-data parity test.

The script is loaded under a unique module name. Every test passes explicit tmp paths; none calls a
command that resolves the real feature rows, the real artifact or the ledger.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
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
    # every history record starts before the target day's ET midnight (2026-11-29T05:00Z)
    assert preds and history
    assert max(g.start for g in history).isoformat() < "2026-11-29T05:00:00+00:00"
    for p in preds:
        ref = frozen_rows[p.event_id]
        assert max(abs(a - b) for a, b in zip(p.features, ref["features"], strict=True)) <= 1e-9
        want = model.outputs_from_vector(ref["features"])
        assert abs(p.margin - want["margin"]) <= 1e-9 and abs(p.p_home - want["p_home"]) <= 1e-9


# ------------------------------------------------------------------------------------------ Task 3: read code
def _ledger(tmp_path: Path, rows: list[tuple]) -> sqlite3.Connection:
    db = tmp_path / "ledger.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "create table ledger_records (ledger_tier text, sport text, model_id text, event_id text, "
        "market_type text, event_start_utc text, created_at_utc text, status text, feature_payload_json text, "
        "selection text, model_probability real, decision_payload_json text)"
    )
    conn.executemany("insert into ledger_records values (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()
    return ch.open_ledger_ro(str(db))


def test_final_pretip_selection_uses_instants_and_excludes_tip_time(tmp_path: Path) -> None:
    def row(created: str, tag: str, status: str = "superseded") -> tuple:
        payload = json.dumps({"model_input_snapshot": {"side": tag}})
        start = "2026-11-22T19:00:00-0500"  # the instant 2026-11-23T00:00Z
        return ("flat", "nba", "m", "e1", "moneyline", start, created, status, payload, tag, 0.6, "{}")

    conn = _ledger(
        tmp_path,
        [
            row("2026-11-22T10:00:00Z", "early"),
            row("2026-11-22T23:59:00Z", "latest", "settled"),
            row("2026-11-23T00:00:00Z", "at_tip"),
            row("2026-11-23T00:01:00Z", "after_tip"),
            row("2026-11-22T23:59:30Z", "open_row", "open"),
        ],
    )
    got = ch.final_pretip_rows(conn, "m", ("moneyline",))
    conn.close()
    assert got[("e1", "moneyline")]["selection"] == "latest"
    assert got[("e1", "moneyline")]["model_probability"] == 0.6


def test_settled_scores_come_from_settled_rows_and_must_agree(tmp_path: Path) -> None:
    def row(status: str, home: object) -> tuple:
        payload = json.dumps({"home_score": home, "away_score": "99"})
        return ("flat", "nba", ch.V10_MODEL_ID, "e1", "spread", "x", "y", status, "{}", "home", 0.5, payload)

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    conn = _ledger(tmp_path / "a", [row("settled", "101"), row("superseded", "5")])
    assert ch.settled_scores(conn) == {"e1": (101, 99)}
    conn.close()
    conn = _ledger(tmp_path / "b", [row("settled", "101"), row("settled", "102")])
    with pytest.raises(ValueError, match="disagree"):
        ch.settled_scores(conn)
    conn.close()


def test_picked_sides_and_winner_credit() -> None:
    assert ch.side_of(4.6, 4.5, "home", "away") == "home"
    assert ch.side_of(4.4, 4.5, "home", "away") == "away"
    assert ch.side_of(4.5, 4.5, "home", "away") is None
    assert ch.side_ml(0.5) is None
    assert ch.side_ml(0.51) == "home"
    assert ch.side_ml(None) is None
    home_win = np.array([1.0, 0.0, 1.0, 0.0])
    margin = ch.Series(margin=np.array([0.0, -2.0, -1.0, np.nan]), p_home=np.array([0.9, 0.9, 0.9, 0.9]))
    got = ch.winner_credit(margin, home_win)
    assert got[:3].tolist() == [0.5, 1.0, 0.0]
    assert np.isnan(got[3])
    from_prob = ch.winner_credit(ch.Series(p_home=np.array([0.5, 0.4, 0.6, 0.6])), home_win)
    assert from_prob.tolist() == [0.5, 1.0, 1.0, 0.0]


def test_labels_at_the_boundaries_and_the_few_clusters_flag() -> None:
    assert ch.diff_label({"lo": -1.0, "hi": 0.0}, lower_is_better=True) == "NO-DIFFERENCE"
    assert ch.diff_label({"lo": 0.0, "hi": 1.0}, lower_is_better=True) == "NO-DIFFERENCE"
    assert ch.diff_label({"lo": 0.1, "hi": 1.0}, lower_is_better=False) == "IMPROVES"
    dates = [f"2026-11-{21 + i % 10:02d}" for i in range(40)]
    act = ch.Actuals(dates, np.arange(40.0) - 20.5, np.full(40, 220.0))
    boot = ch.ClusterBootstrap(dates, n_boot=500)
    mask = np.ones(40, dtype=bool)
    entry = ch.paired_entry("margin_mae", np.full(40, 1.0), np.full(40, 3.0), act, mask, boot)
    assert entry["label"] == "IMPROVES"
    assert entry["few_clusters"]
    assert entry["iid"]["label"] == "IMPROVES"
    one = np.array([d == "2026-11-21" for d in dates])
    single = ch.paired_entry("margin_mae", np.full(40, 1.0), np.full(40, 3.0), act, one, boot)
    assert single["label"] is None
    assert single["lo"] is None
    assert single["one_cluster"]
    squared = ch.paired_entry("margin_mse", np.full(40, 1.0), np.full(40, 3.0), act, mask, boot)
    assert "label" not in squared
    many = [f"2026-01-{1 + i:02d}" for i in range(25)]
    act = ch.Actuals(many, np.ones(25), np.full(25, 220.0))
    boot = ch.ClusterBootstrap(many, n_boot=500)
    entry = ch.paired_entry("winner_correct", np.ones(25), np.zeros(25), act, np.ones(25, dtype=bool), boot)
    assert entry["label"] == "IMPROVES"
    assert "few_clusters" not in entry


def test_wilson_interval_and_bootstrap_reference_draw() -> None:
    lo, hi = ch.wilson(5, 10)
    assert lo == pytest.approx(0.23659, abs=1e-4)
    assert hi == pytest.approx(0.76341, abs=1e-4)
    assert ch.wilson(0, 0) is None
    boot = ch.ClusterBootstrap(["a", "b", "b", "c"], n_boot=50)
    draws = np.random.default_rng(ch.SEED).integers(0, 3, size=(50, 3))
    assert np.array_equal(boot.weights, np.stack([np.bincount(d, minlength=3) for d in draws]))


def _refusal_tree(tmp_path: Path):
    paths = ch.Paths(tmp_path)
    for path, text in (
        (paths.history_games, "h"),
        (paths.feature_rows, "f"),
        (paths.v91_rows, "v"),
        (paths.live_feature_rows, "l"),
        (paths.root / ch.DEFAULT_ARTIFACT_REL, "{}"),
    ):
        ch.write_text(path, text)
    ch.write_json(
        paths.out / "fit_selection.json",
        {"artifact_sha256": ch.sha256_file(paths.root / ch.DEFAULT_ARTIFACT_REL)},
    )
    keys = {
        "history_store": paths.history_games,
        "feature_rows": paths.feature_rows,
        "v91_rows": paths.v91_rows,
        "live_feature_rows": paths.live_feature_rows,
    }
    ch.write_json(paths.manifest, {"sha256": {k: ch.sha256_file(p) for k, p in keys.items()}})
    return paths


def test_read_once_refusals(tmp_path: Path) -> None:
    paths = _refusal_tree(tmp_path)

    def ok(*_args: str) -> bool:
        return True

    assert ch.read_refusals("holdout", paths, ok) == []
    assert any("second" in r for r in ch.read_refusals("live", paths, ok))
    dirty = ch.read_refusals("holdout", paths, lambda *a: a[0] != "diff")
    assert any("differs from HEAD" in r for r in dirty)
    uncommitted = ch.read_refusals("holdout", paths, lambda *a: a[0] != "cat-file")
    assert any("not committed" in r for r in uncommitted)
    ch.write_text(paths.v91_rows, "changed")
    assert any("v91_rows" in r for r in ch.read_refusals("holdout", paths, ok))
    ch.write_text(paths.v91_rows, "v")
    ch.write_text(paths.out / "read_log.jsonl", json.dumps({"cmd": "holdout"}))
    assert any("already records" in r for r in ch.read_refusals("holdout", paths, ok))
    ch.write_text(paths.out / "holdout_result.json", "{}")
    assert any("read once" in r for r in ch.read_refusals("holdout", paths, ok))
    assert ch.read_refusals("live", paths, ok) == []
    ch.write_text(paths.out / "result.json", "{}")
    assert any("read once" in r for r in ch.read_refusals("live", paths, ok))
    ch.write_text(paths.root / ch.DEFAULT_ARTIFACT_REL, "{ }")
    assert any("artifact sha256" in r for r in ch.read_refusals("live", paths, ok))


def test_check_report_failures() -> None:
    good = "\n".join([*ch.REPORT_SECTIONS, "Inclusion: x", "", "| a |", "|---|", "| 1 |", ""])
    assert ch.check_report(good) == []
    assert any("missing section" in f for f in ch.check_report(good.replace("## 15. Reading", "")))
    assert any("Inclusion" in f for f in ch.check_report(good.replace("Inclusion: x", "x")))
    for bad in ("the CLV was", "closing-line value", "it beats the market", "an edge", "we out-predict"):
        assert any("banned" in f for f in ch.check_report(good + "\n" + bad)), bad
    assert ch.check_report(good + "\nedges of the window, 2026-11-21, +12.5 and -105.5") == []
    assert any("odds-style" in f for f in ch.check_report(good + "\nprice -110"))
    assert any("placeholder" in f for f in ch.check_report(good + "\nTO BE WRITTEN"))


def test_forward_test_sizing() -> None:
    rng = np.random.default_rng(1)
    dates = [f"d{i // 10:03d}" for i in range(2000)]
    boot = ch.ClusterBootstrap(dates, n_boot=1000)
    ref = np.abs(rng.normal(10, 3, 2000))
    worse = ch.forward_test_inputs(ref + 0.5, ref, dates, boot, "2026-12-02")
    assert worse["status"] == "not powerable"
    assert "n_min" not in worse
    assert worse["delta"] < 0
    better = ch.forward_test_inputs(ref - 0.5 + rng.normal(0, 2, 2000), ref, dates, boot, "2026-12-02")
    assert better["status"] == "powerable"
    assert better["n_min"] >= 500
    assert better["earliest_date"] > "2026-12-02"


def _synthetic_model():
    from model_prediction.models.nba_ml_v10 import FEATURE_NAMES, NBAMLV10Model

    rng = np.random.default_rng(3)
    x = rng.normal(size=(400, len(FEATURE_NAMES) + 2))
    margin = 3 * x[:, 0] + rng.normal(size=400)
    total = x[:, 1] + rng.normal(size=400)
    heads = {
        group: {
            "margin": ch.fit_r_head("reg", x[:, :width], margin, 1.0),
            "total": ch.fit_r_head("reg", x[:, :width], total, 1.0),
            "win": ch.fit_d_head(13.0),
        }
        for group, width in (("headline", len(FEATURE_NAMES)), ("line_aware", len(FEATURE_NAMES) + 2))
    }
    lam = {"lambda_served": 0.1, "sigma": 12.0}
    return NBAMLV10Model(
        {
            "model_version": "nba-ml-v10",
            "status": "research_shadow",
            "not_served": True,
            "feature_spec": {"feature_names": list(FEATURE_NAMES)},
            "heads": heads,
            "anchored": {"spread": lam, "total": lam},
            "baselines": {
                "HCO": {"margin": 2.8, "total_rel": -0.1, "win_rate": 0.58},
                "ELO": {"a": 2.8, "b": 0.03, "c": 0.4, "d": 0.0045},
            },
        }
    )


def _synthetic_rows() -> list:
    from model_prediction.models.nba_ml_v10 import FEATURE_NAMES

    rng = np.random.default_rng(4)
    days = [
        (f"{prefix}-{1 + i:02d}", season)
        for prefix, season in (("2022-01", 2022), ("2024-01", 2024), ("2026-03", 2026))
        for i in range(20)
    ]
    rows = []
    for n, (day, season) in enumerate(days):
        for g in range(4):
            feats = rng.normal(size=len(FEATURE_NAMES))
            feats[list(FEATURE_NAMES).index("league_total_baseline")] = 220.0
            margin = float(rng.integers(1, 20)) * (1 if rng.random() > 0.45 else -1)
            rows.append(
                ch.Row(
                    event_id=f"g{n}-{g}",
                    date=day,
                    season_year=season,
                    season_type="post-season" if g == 3 else "regular-season",
                    features=feats,
                    no_call=None,
                    baseline=220.0,
                    line_margin=float(rng.normal(0, 5)),
                    line_total=220.0 + float(rng.normal(0, 3)),
                    y_margin=margin,
                    y_total=220.0 + float(rng.normal(0, 15)),
                    y_home_win=int(margin > 0),
                    elo_diff_post=0.0,
                )
            )
    return rows


class _Game:
    def __init__(self, home: int, away: int) -> None:
        self.home_team, self.away_team = "Portland Trail Blazers", "New York Knicks"
        self.home_score, self.away_score = home, away


def _synthetic_live() -> tuple[dict, dict, dict]:
    rng = np.random.default_rng(5)
    v10: dict = {}
    lr: dict = {}
    games: dict = {}
    for i in range(30):
        event, start = f"L{i}", f"2026-11-{21 + i % 10:02d}T23:00Z"
        for market, mean, line, side in (("spread", 3.0, 2.5, "home"), ("total", 228.0, 229.5, "under")):
            v10[(event, market)] = {
                "event_start_utc": start,
                "snapshot": {
                    "model_mean": mean + float(rng.normal()),
                    "model_source": "nba-spread-margin-v9" if i % 10 < 4 else "nba-spread-margin-v9-1",
                    "anchor_mean": mean,
                    "anchor_source": "polymarket_mid",
                    "blended_mean": mean,
                    "contract_line": line,
                    "sigma": 13.792,
                    "side": side,
                },
            }
        lr[(event, "moneyline")] = {"selection": "away", "model_probability": 0.7}
        games[event] = _Game(100 + int(rng.integers(0, 30)), 99 - int(rng.integers(0, 20)))
    # a later unscored date: it must fall outside the window
    for market in ("spread", "total"):
        v10[("U", market)] = {
            "event_start_utc": "2026-12-05T23:00Z",
            "snapshot": v10[("L0", market)]["snapshot"],
        }
    return v10, lr, games


def _synthetic_live_outputs(model, cohort: list, rows: list) -> dict:
    selected = {
        "margin": {"family": "R", "params": {"alpha": 1.0}},
        "total": {"family": "R", "params": {"alpha": 1000.0}},
        "win": {"family": "D", "params": {"s": 13.0}},
    }
    heads = ch.fit_heads_from_selection(selected, rows)
    out = {}
    for i, e in enumerate(cohort):
        feats = rows[i].features
        out[e["event_id"]] = {
            **ch.model_outputs(model, feats, e["spread"]["anchor_mean"], e["total"]["anchor_mean"]),
            **ch.head_outputs(heads, feats[None, :], np.array([220.0]))[0],
            "v91_replay_margin": None,
            "v91_replay_total": None,
            "v91_replay_p_home": None,
        }
    return out


def test_live_cohort_window_lr_orientation_and_identity() -> None:
    v10, lr, games = _synthetic_live()
    cohort, meta = ch.build_live_cohort(v10, lr, {}, [("store", games)])
    assert len(cohort) == 30
    assert meta["end"] == "2026-11-30"
    assert meta["events_after_window"] == 1
    assert meta["score_sources"] == {"store": 30}
    assert not meta["cap_binds"]
    ml = _synthetic_live_outputs(_synthetic_model(), cohort, _synthetic_rows())
    records = ch.live_records(cohort, ml)
    assert records[0]["lr_p_home"] == pytest.approx(0.3)
    assert records[0]["v10_side_spread"] == "home"
    identity = ch.compute_live(ch.live_records(cohort, {}, identity=True))
    assert set(identity["labels"]["vs_v10"].values()) == {"NO-DIFFERENCE"}
    assert all(identity["paired"]["vs_v10"][m]["mean"] == 0.0 for m in ch.LABELLED)


def test_read_code_end_to_end_on_synthetic_data_renders_a_clean_report() -> None:
    model = _synthetic_model()
    rows = _synthetic_rows()
    window = [r for r in rows if r.date >= "2022-01-11"]
    selected = {
        "margin": {"family": "R", "params": {"alpha": 1.0}},
        "total": {"family": "R", "params": {"alpha": 1000.0}},
        "win": {"family": "D", "params": {"s": 13.0}},
    }
    wf, segments = ch.holdout_wf(rows, window, selected)
    assert [s["fit_rows"] for s in segments] == [40, 80, 160]
    teams = {r.event_id: ("Boston Celtics", "Miami Heat") for r in rows}
    v91 = {r.event_id: {"v91s_margin": 1.0, "v91s_p_home_ml": 0.52, "v91t_total": 221.0} for r in rows}
    records = ch.holdout_records(window, teams, v91, model, wf)
    hold = ch.compute_holdout(records, segments, "2026-12-02")
    hold["reads"] = 1
    ch.strict_json(hold)
    assert ch.csv_text(records).splitlines()[0].startswith("event_id,date,season")
    assert set(hold["labels"]["vs_v10"]) == set(ch.LABELLED)

    v10, lr, games = _synthetic_live()
    cohort, meta = ch.build_live_cohort(v10, lr, {}, [("store", games)])
    live_games = ch.live_records(cohort, _synthetic_live_outputs(model, cohort, rows))
    live = ch.compute_live(live_games)
    planning = dict.fromkeys(
        (
            "anchor_margin_mae",
            "anchor_total_mae",
            "anchor_total_bias",
            "corr_anchor_margin_actual",
            "mean_actual_margin",
        ),
        1.0,
    ) | {"n": 30, "n_dates": 10}
    live.update(
        {
            "reads": 1,
            "cohort": meta,
            "window": {"start": ch.LIVE_START, "end": meta["end"]},
            "planning_check": planning,
            "games": live_games,
        }
    )
    committed = REPO / "outputs" / "nba" / "ml_v10_challenger"
    fit, repro, manifest = (
        json.loads((committed / name).read_text(encoding="utf-8"))
        for name in ("fit_selection.json", "reproduction.json", "manifest.json")
    )
    result = {
        "holdout": hold,
        "live": live,
        "forward_test": hold["forward_test"],
        "artifact_hash": "a" * 64,
        "protected_dirty_hashes_end": repro["protected_dirty_hashes"],
        "protected_dirty_changed": [],
    }
    text = ch.render_report(json.loads(ch.strict_json(result)), fit, repro, manifest)
    failures = ch.check_report(text)
    assert [f for f in failures if "placeholder" not in f] == []
    assert sum("placeholder" in f for f in failures) == 3
