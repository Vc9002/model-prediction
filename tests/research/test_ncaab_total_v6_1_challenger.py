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
    per_day: int = 60,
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
                date=(d0 + timedelta(days=i // per_day)).isoformat(),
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


# ------------------------------------------------------------------------------------------ report check
GOOD_REPORT = "\n".join(
    [f"## {i}. {t}\n\nbody\n" for i, t in enumerate(ch.SECTION_TITLES, start=1)]
    + ["Inclusion: window and n", "", "| a | b |", "|---|---|", "| 1 | 2 |", ""]
)


def test_check_passes_a_clean_report_and_flags_every_rule() -> None:
    assert ch.check_report_text(GOOD_REPORT) == []
    swapped = GOOD_REPORT.replace("## 3. Reproduction", "## 3. Other")
    assert any("missing section 3" in p for p in ch.check_report_text(swapped))
    no_inclusion = GOOD_REPORT.replace("Inclusion: window and n\n\n", "")
    assert any("Inclusion" in p for p in ch.check_report_text(no_inclusion))
    for bad in (
        "the CLV was fine",
        "closing line value",
        "it will beat the market",
        "beating the line",
        "a real edge here",
        "we out-predict it",
        "priced at -110 today",
        "priced at +150 today",
        "TO BE WRITTEN",
    ):
        assert ch.check_report_text(GOOD_REPORT + "\n" + bad + "\n"), bad
    # near misses that must pass
    for ok in (
        "bucket edges move",
        "the date 2026-11-08",
        "a diff of -1.79 and +0.0123",
        "n = 4,816 and -150.2",
    ):
        assert ch.check_report_text(GOOD_REPORT + "\n" + ok + "\n") == [], ok


def test_wilson_interval_and_bucket_names() -> None:
    w = ch.wilson(50, 100)
    assert w["rate"] == 0.5
    assert w["lo"] == pytest.approx(0.4038, abs=1e-3)
    assert w["hi"] == pytest.approx(0.5962, abs=1e-3)
    assert ch.bucket_names([5, 10, 20]) == ["0-4", "5-9", "10-19", "20+"]
    assert ch.bucket_names([10, 20]) == ["0-9", "10-19", "20+"]


# ------------------------------------------------------------------------------------------ end to end
LEDGER_DDL = """CREATE TABLE ledger_records (
    pick_id TEXT NOT NULL, operation_id TEXT, ledger_tier TEXT NOT NULL, sport TEXT NOT NULL,
    event_id TEXT, event_start_utc TEXT, market_type TEXT, selection TEXT, line REAL, model_id TEXT,
    model_probability REAL, status TEXT, result TEXT, units REAL, created_at_utc TEXT NOT NULL,
    decision_payload_json TEXT, feature_payload_json TEXT, PRIMARY KEY (pick_id, ledger_tier))"""


def _ledger_fixture(path: Path) -> list[dict]:
    """Flat ledger rows in the real payload shape (string numbers, scores only on settled rows).

    Returns the history-file lines for the events that have no settled row.
    """
    import sqlite3

    rng = np.random.default_rng(21)
    conn = sqlite3.connect(path)
    conn.execute(LEDGER_DDL)
    n_pick = 0
    teams = [f"Team {i}" for i in range(40)]
    history_lines: list[dict] = []
    for d in range(30):
        day = date(2026, 11, 8) + timedelta(days=d)
        for g in range(6):
            eid = f"{d}-{g}"
            home, away = teams[(2 * g + d) % 40], teams[(2 * g + d + 1) % 40]
            start = f"{day.isoformat()}T23:00:00Z"
            push_event = d == 1 and g == 1
            line = 146.0 if push_event else 145.5 + g
            E = line + float(rng.normal(0, 3))
            S = 18.0
            sample = int(rng.integers(1, 10))
            y = 146 if push_event else int(rng.normal(E - 1.0, 16))
            pm = "polymarket_us" if g % 2 == 0 else "model_opinion"
            final_settled = g % 3 != 0
            for version in range(3):  # two superseded rows, then the final pre-tip row
                created = f"{day.isoformat()}T{10 + version}:00:00.123456Z"
                status = "settled" if (version == 2 and final_settled) else "superseded"
                sel = "over" if version % 2 == 0 else "under"
                dec = {"home_team": home, "away_team": away, "market_quote_source": pm}
                feat: dict = {
                    "expected_total": f"{E:.2f}",
                    "effective_total_sd": f"{S:.2f}",
                    "current_season_sample": str(sample),
                    "neutral_site": "False",
                }
                if d > 0:
                    feat["raw_model_total"] = f"{E + 1.0:.2f}"
                if status == "settled" and not push_event:
                    dec.update({"home_score": str(y // 2), "away_score": str(y - y // 2)})
                n_pick += 1
                conn.execute(
                    "INSERT INTO ledger_records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        f"p{n_pick}",
                        f"op{n_pick}",
                        "flat",
                        "ncaab",
                        eid,
                        start,
                        "total",
                        sel,
                        line,
                        "ncaab-total-v6",
                        0.52,
                        status,
                        ("push" if push_event else "win") if status == "settled" else None,
                        1.0,
                        created,
                        json.dumps(dec),
                        json.dumps({"features": feat}),
                    ),
                )
            if not final_settled:  # no settled row: the actual comes from the history file
                history_lines.append(
                    {
                        "event_start_utc": start,
                        "home_team": home,
                        "away_team": away,
                        "home_score": y // 2,
                        "away_score": y - y // 2,
                    }
                )
    conn.commit()
    conn.close()
    return history_lines


def _wire(monkeypatch: pytest.MonkeyPatch, tmp: Path) -> Path:
    out = tmp / "out"
    out.mkdir()
    monkeypatch.setattr(ch, "OUT", out)
    for name, rel in (
        ("FIT_PATH", "fit_selection.json"),
        ("HOLDOUT_PATH", "holdout_result.json"),
        ("SETTLED_CSV", "settled_rows.csv"),
        ("RESULT_PATH", "result.json"),
        ("READ_LOG", "read_log.jsonl"),
        ("REPORT_PATH", "REPORT.md"),
        ("MANIFEST_PATH", "replay_manifest.json"),
        ("REPRO_PATH", "reproduction.json"),
    ):
        monkeypatch.setattr(ch, name, out / rel)
    monkeypatch.setattr(ch, "ARTIFACT_OUT", tmp / "cfg" / "ncaab-total-v6.1.json")
    monkeypatch.setattr(ch, "ROWS_PATH", tmp / "history_rows.jsonl")
    return out


REPRO_FIXTURE = {
    "G_A": {"ok": True, "max_abs_diff": 0.0, "compared": 5},
    "G_B": {
        "matched": 10,
        "exact": 5,
        "raw_mismatched": 5,
        "signed_mean": -1.0,
        "signed_median": 0.0,
        "sd_signed_mean": -1.5,
        "field_mismatch_counts": {"history_games": 5},
        "field_stored_counts_on_mismatched": {"history_games": 5},
        "mismatched_games_with_replay_neutral_flag_true": 1,
        "sample_keyed_differently": False,
        "reproduces_planning": True,
    },
    "G_C": {"ok": True, "max_abs_diff": 0.0001, "n": 99},
}
LOOSE_PLANNING = {
    "n": (1, 10**6),
    "served_bias": (0.0, 1e9),
    "raw_bias": (0.0, 1e9),
    "implied_sd": (0.0, 1e9),
    "realized_sd": (0.0, 1e9),
    "polymarket_min": 0,
    "chosen_row_settled": (0, 10**6),
    "picks_min": 0,
}


def test_full_pipeline_on_synthetic_data_reads_each_window_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = _wire(monkeypatch, tmp_path)
    rows = _synthetic_rows(24_000, a_by_bucket=(2.0, 2.0, 2.0, 2.0), seed=31, start="2025-03-18", per_day=40)
    _jsonl(tmp_path / "history_rows.jsonl", _rows_as_dicts(rows))
    assert ch.cmd_fit(ch.build_parser().parse_args(["fit"])) == 0
    manifest = {"sha256": {"scoreboard": "a" * 64, "espn_lines": "b" * 64}}
    (out / "replay_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (out / "reproduction.json").write_text(json.dumps(REPRO_FIXTURE), encoding="utf-8")
    # pin refusals: a dirty pin and a missing prerequisite refuse, and a refused read leaves no log line
    monkeypatch.setattr(ch, "git_clean", lambda paths=ch.PIN_PATHS: False)
    monkeypatch.setattr(ch, "git_tracked", lambda path=ch.PIN_PATHS[2]: True)
    assert any("differs from HEAD" in r for r in ch.pin_refusals("holdout"))
    with pytest.raises(SystemExit):
        ch.cmd_holdout(ch.build_parser().parse_args(["holdout"]))
    assert not (out / "read_log.jsonl").exists()
    monkeypatch.setattr(ch, "git_clean", lambda paths=ch.PIN_PATHS: True)
    assert any("holdout_result.json is absent" in r for r in ch.pin_refusals("settled"))
    # holdout: one read, one log line, and a second run refuses
    assert ch.cmd_holdout(ch.build_parser().parse_args(["holdout"])) == 0
    ho = json.loads((out / "holdout_result.json").read_text(encoding="utf-8"))
    assert ho["reads"] == 1
    early = [v for k, v in ho["slices"].items() if k.startswith("2026-11-03..2026-11-07")]
    assert (
        early
        and early[0]["n"] > 0
        and early[0]["paired"]["mae"]["label"] in {"IMPROVES", "NO-DIFFERENCE", "WORSE"}
    )
    assert set(ho["labels"]) == {"ou_log_loss", "mae", "density_log_score"}
    assert ho["paired"]["mae"]["label"] in {"IMPROVES", "NO-DIFFERENCE", "WORSE"}
    assert any("already records a holdout read" in r for r in ch.pin_refusals("holdout"))
    with pytest.raises(SystemExit):
        ch.cmd_holdout(ch.build_parser().parse_args(["holdout"]))
    # settled: a planning-check failure stops before any log line
    ledger = tmp_path / "ledgers.db"
    _jsonl(tmp_path / "hist.jsonl", _ledger_fixture(ledger))
    monkeypatch.setattr(ch, "HISTORY_FILE", tmp_path / "hist.jsonl")
    args = ch.build_parser().parse_args(["settled", "--ledger", str(ledger)])
    with pytest.raises(SystemExit, match="planning values"):
        ch.cmd_settled(args)
    assert len(ch.read_log_entries()) == 1
    monkeypatch.setattr(ch, "PLANNING_CHECKS", LOOSE_PLANNING)
    assert ch.cmd_settled(args) == 0
    assert len(ch.read_log_entries()) == 2
    res = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert res["holdout"]["reads"] == 1 and res["settled"]["reads"] == 1
    st = res["settled"]
    assert st["all"]["n"] == st["scored_games"] == 180 - st["unmatched_games"]
    assert st["picks"]["n"] > 0 and st["polymarket_listed"]["n"] == 90
    assert st["actual_from_history_file"] > 0
    assert st["actual_sources"]["push_result"] == 1 and st["pick_actual_sources"]["push_result"] == 1
    assert st["unmatched_picks"] == 0
    rec = st["picks"]["v6_selection_record"]
    assert rec["w"] + rec["l"] + rec["p"] == st["picks"]["n"] and rec["p"] == 1
    assert (out / "settled_rows.csv").read_text(encoding="utf-8").count("\n") == st["scored_games"] + 1
    assert "n_min" in res["forward_test"] or res["forward_test"].get("status") == "not powerable"
    with pytest.raises(SystemExit):
        ch.cmd_settled(args)
    # report: placeholders fail the check, hand-written sections pass it and survive a re-render
    assert ch.cmd_report(ch.build_parser().parse_args(["report"])) == 0
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    problems = ch.check_report_text(report)
    assert any("placeholder" in p for p in problems)
    assert [p for p in problems if "placeholder" not in p] == []
    edited = report.replace(ch.PLACEHOLDER, "Written by hand.")
    (out / "REPORT.md").write_text(edited, encoding="utf-8")
    assert ch.check_report_text(edited) == []
    assert ch.cmd_report(ch.build_parser().parse_args(["report"])) == 0
    assert "Written by hand." in (out / "REPORT.md").read_text(encoding="utf-8")
    assert ch.cmd_check(ch.build_parser().parse_args(["check"])) == 0
