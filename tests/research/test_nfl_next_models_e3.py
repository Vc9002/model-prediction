"""E3 NFL paired forward scorer: row selection, grading, pairing and the once-only forward read."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts/nfl_research/next_models_261218/e3_forward_scorer.py"
_spec = importlib.util.spec_from_file_location("nfl_e3_forward_scorer", _PATH)
assert _spec and _spec.loader
e3 = importlib.util.module_from_spec(_spec)
sys.modules["nfl_e3_forward_scorer"] = e3
_spec.loader.exec_module(e3)

_COLS = (
    "ledger_tier, status, event_id, model_id, market_type, selection, line, model_probability, "
    "created_at_utc, event_start_utc, sport, result"
)


def _ledger(tmp_path: Path, rows: list[tuple]) -> Path:
    path = tmp_path / "ledgers.db"
    con = sqlite3.connect(path)
    con.execute(f"create table ledger_records ({_COLS})")
    con.executemany(f"insert into ledger_records ({_COLS}) values ({','.join('?' * 12)})", rows)
    con.commit()
    con.close()
    return path


def _row(ev, model, market, sel, line, p, created, start, status="settled", tier="flat", result="win"):
    return (tier, status, ev, model, market, sel, line, p, created, start, "nfl", result)


def _games(tmp_path: Path, scores: dict[str, tuple[int, int]]) -> Path:
    path = tmp_path / "games.jsonl"
    lines = [
        json.dumps({"event_id": ev, "home_score": h, "away_score": a, "status": "completed"})
        for ev, (h, a) in scores.items()
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


KICK = "2026-12-21T18:00:00Z"


def test_post_kickoff_reprice_falls_back_to_last_pre_kickoff_row(tmp_path: Path) -> None:
    ledger = _ledger(
        tmp_path,
        [
            _row("1", "m", "moneyline", "home", None, 0.6, "2026-12-21T10:00:00Z", KICK, status="superseded"),
            _row("1", "m", "moneyline", "away", None, 0.7, "2026-12-21T19:00:00Z", KICK),
            _row("1", "m", "moneyline", "home", None, 0.55, "2026-12-21T09:00:00Z", KICK, tier="main"),
        ],
    )
    rows, counts = e3.load_predictions(ledger)
    assert counts["created_after_kickoff"] == 1
    assert len(rows) == 1  # flat and main collapse to one row per model and game
    assert rows[("m", "moneyline", "1")]["p"] == pytest.approx(0.6)


def test_empty_kickoff_time_is_counted_not_crashed(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, [_row("1", "m", "total", "over", 44.5, 0.5, "2026-12-21T10:00:00Z", "")])
    rows, counts = e3.load_predictions(ledger)
    assert rows == {} and counts["no_kickoff_time"] == 1


def test_grade_orientation_and_push() -> None:
    assert e3.home_line("spread", "away", 3.5) == -3.5
    assert e3.grade("spread", -3.5, (24, 20)) == 1  # home -3.5 wins by 4: covers
    assert e3.grade("spread", -4.0, (24, 20)) is None  # push
    assert e3.grade("total", 44.0, (24, 20)) is None
    assert e3.grade("total", 43.5, (24, 20)) == 1
    assert e3.grade("moneyline", None, (17, 20)) == 0


def test_pairs_need_the_same_line_and_spread_gets_a_coin_reference(tmp_path: Path) -> None:
    rows = {
        ("a", "moneyline", "1"): {
            "model": "a",
            "market": "moneyline",
            "event_id": "1",
            "line": None,
            "p": 0.6,
            "kickoff": "2026-12-21T18:00:00+00:00",
        },
        ("b", "moneyline", "1"): {
            "model": "b",
            "market": "moneyline",
            "event_id": "1",
            "line": None,
            "p": 0.5,
            "kickoff": "2026-12-21T18:00:00+00:00",
        },
        ("s", "spread", "1"): {
            "model": "s",
            "market": "spread",
            "event_id": "1",
            "line": -3.0,
            "p": 0.55,
            "kickoff": "2026-12-21T18:00:00+00:00",
        },
        ("s", "spread", "2"): {
            "model": "s",
            "market": "spread",
            "event_id": "2",
            "line": -3.0,
            "p": 0.55,
            "kickoff": "2026-12-21T18:00:00+00:00",
        },
        ("t", "total", "1"): {
            "model": "t",
            "market": "total",
            "event_id": "1",
            "line": 40.0,
            "p": 0.5,
            "kickoff": "2026-12-14T18:00:00+00:00",
        },  # seen window, not forward
    }
    pairs = e3.build_pairs(rows, {"1": (24, 17), "2": (20, 17)}, forward=True)
    assert [(p["a"], p["b"], p["n_paired"]) for p in pairs["moneyline"]] == [("a", "b", 1)]
    (sp,) = pairs["spread"]
    assert (sp["a"], sp["b"]) == ("s", e3.COIN)
    assert sp["n_paired"] == 1 and sp["n_push"] == 1  # game 2: 20 - 3 = 17, a push
    assert pairs["total"] == []

    rows[("b", "moneyline", "1")]["line"] = 1.0  # different lines: not a pair
    pairs = e3.build_pairs(rows, {"1": (20, 17)}, forward=True)
    assert pairs["moneyline"][0]["n_line_mismatch"] == 1 and pairs["moneyline"][0]["n_paired"] == 0


def test_snapshot_keeps_rows_the_ledger_drops(tmp_path: Path) -> None:
    path = tmp_path / "snap.csv"
    row = {
        "model": "m",
        "market": "total",
        "event_id": "1",
        "tier": "flat",
        "status": "settled",
        "line": 44.5,
        "p": 0.52,
        "kickoff": "2026-12-21T18:00:00+00:00",
        "created": "2026-12-21T10:00:00+00:00",
    }
    e3.merge_snapshot({("m", "total", "1"): row}, path)
    kept = e3.merge_snapshot({}, path)
    assert kept[("m", "total", "1")]["p"] == pytest.approx(0.52)
    assert kept[("m", "total", "1")]["line"] == pytest.approx(44.5)


def test_holm() -> None:
    assert e3.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def _games_list(n: int, seed: int) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        pa = float(rng.uniform(0.2, 0.8))
        y = int(rng.random() < pa)
        out.append(
            {
                "week": f"w{i // 14}",
                "kickoff": f"2027-01-{1 + i // 14:02d}T{i % 14:02d}:00:00",
                "pa": pa,
                "pb": 0.5,
                "y": y,
            }
        )
    return out


def test_bootstrap_is_deterministic_and_slope_near_one() -> None:
    games = _games_list(300, 1)
    s1 = e3.pair_stats(games, np.random.default_rng(e3.SEED))
    s2 = e3.pair_stats(games, np.random.default_rng(e3.SEED))
    assert s1 == s2
    assert s1["weeks"] == 22 and s1["slope_b"] is None
    assert 0.6 < s1["slope_a"] < 1.4


def test_coin_reference_uses_each_models_own_line() -> None:
    kick = "2026-12-21T18:00:00+00:00"
    rows = {
        ("s1", "spread", "1"): {
            "model": "s1",
            "market": "spread",
            "event_id": "1",
            "line": -3.0,
            "p": 0.6,
            "kickoff": kick,
        },
        ("s2", "spread", "1"): {
            "model": "s2",
            "market": "spread",
            "event_id": "1",
            "line": -4.5,
            "p": 0.4,
            "kickoff": kick,
        },
    }
    pairs = {(p["a"], p["b"]): p for p in e3.build_pairs(rows, {"1": (24, 20)}, forward=True)["spread"]}
    assert pairs[("s1", "s2")]["n_line_mismatch"] == 1
    assert pairs[("s1", e3.COIN)]["n_paired"] == 1 and pairs[("s1", e3.COIN)]["games"][0]["y"] == 1
    assert pairs[("s2", e3.COIN)]["n_paired"] == 1 and pairs[("s2", e3.COIN)]["games"][0]["y"] == 0


def _stats(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "ci95": [-0.02, -0.005],
        "p_holm": 0.01,
        "brier_diff": -0.003,
        "halves_log_loss_diff": [-0.01, -0.01],
        "slope_a": 1.0,
        "slope_b": None,
    }
    return base | kw


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, "A_BETTER"),
        ({"ci95": [-0.02, 0.001]}, "INCONCLUSIVE"),
        ({"p_holm": 0.06}, "INCONCLUSIVE"),
        ({"brier_diff": 0.001}, "INCONCLUSIVE"),
        ({"halves_log_loss_diff": [-0.02, 0.001]}, "INCONCLUSIVE"),
        ({"slope_a": 1.25}, "INCONCLUSIVE"),
        ({"slope_a": 0.79}, "INCONCLUSIVE"),
        ({"slope_a": None}, "INCONCLUSIVE"),
        ({"ci95": [0.005, 0.02], "brier_diff": 0.003, "halves_log_loss_diff": [0.01, 0.01]}, "B_BETTER"),
        (
            {
                "ci95": [0.005, 0.02],
                "brier_diff": 0.003,
                "halves_log_loss_diff": [0.01, 0.01],
                "slope_b": 1.3,
            },
            "INCONCLUSIVE",
        ),
    ],
)
def test_verdict_needs_every_condition(change: dict[str, object], expected: str) -> None:
    assert e3.verdict(_stats(**change)) == expected


def _family(n_ml: int, n_sp: int, n_to: int) -> dict[str, list[dict[str, object]]]:
    out: dict[str, list[dict[str, object]]] = {}
    for (market, a, b), n, seed in zip(e3.FAMILY, (n_ml, n_sp, n_to), (3, 4, 5), strict=True):
        games = _games_list(n, seed)
        out[market] = [{"a": a, "b": b, "n_paired": n, "games": games}]
    return out


def test_read_refused_until_all_three_family_pairs_are_ready(tmp_path: Path) -> None:
    reads = tmp_path / "reads.json"
    with pytest.raises(e3.ReadRefusedError, match="short"):
        e3.run_read(_family(400, 400, 249), reads)
    missing = _family(400, 400, 400)
    missing["total"] = []
    with pytest.raises(e3.ReadRefusedError, match="short"):
        e3.run_read(missing, reads)
    assert not reads.exists()


def test_family_read_uses_first_250_holm_over_three_and_runs_once(tmp_path: Path) -> None:
    reads = tmp_path / "reads.json"
    pairs = _family(300, 260, 250)
    results = e3.run_read(pairs, reads)
    assert [r["n"] for r in results] == [250, 250, 250]
    raw = [r["p_boot"] for r in results]
    assert [r["p_holm"] for r in results] == pytest.approx(e3.holm(raw))
    # The first 250 in kickoff order, whatever extra games had arrived by read time.
    first = e3.pair_stats(pairs["moneyline"][0]["games"][:250], np.random.default_rng([e3.SEED, 0]))
    assert results[0]["log_loss_diff"] == pytest.approx(first["log_loss_diff"])
    assert results[0]["ci95"] == pytest.approx(first["ci95"])
    with pytest.raises(e3.ReadRefusedError, match="already read"):
        e3.run_read(_family(400, 400, 400), reads)
    assert len(json.loads(reads.read_text())) == 3


def test_default_run_is_counts_only_and_out_cannot_bypass_read_once(tmp_path: Path, monkeypatch) -> None:
    canon = tmp_path / "canonical"
    monkeypatch.setattr(e3, "READS_PATH", canon / "e3_reads.json")
    monkeypatch.setattr(e3, "SNAPSHOT_PATH", canon / "e3_prediction_rows.csv")
    ledger = _ledger(tmp_path, [_row("9", "m", "moneyline", "home", None, 0.6, "2026-12-21T10:00:00Z", KICK)])
    games = str(_games(tmp_path, {"9": (21, 7)}))
    out = tmp_path / "out"
    e3.main(["--ledger", str(ledger), "--games", games, "--out", str(out)])
    report = json.loads((out / "e3_forward_scorer.json").read_text())
    assert "reads" not in report and [f["ready"] for f in report["family"]] == [False, False, False]
    assert (canon / "e3_prediction_rows.csv").exists() and not (out / "e3_prediction_rows.csv").exists()

    (canon / "e3_reads.json").write_text("[]", encoding="utf-8")  # a read already happened
    other = tmp_path / "other"
    e3.main(["--ledger", str(ledger), "--games", games, "--out", str(other), "--read"])
    assert "reads" not in json.loads((other / "e3_forward_scorer.json").read_text())
    assert not (other / "e3_reads.json").exists()
    assert (canon / "e3_reads.json").read_text(encoding="utf-8") == "[]"


def test_counts_only_run_carries_recorded_read_forward(tmp_path: Path, monkeypatch) -> None:
    canon = tmp_path / "canonical"
    canon.mkdir()
    monkeypatch.setattr(e3, "READS_PATH", canon / "e3_reads.json")
    monkeypatch.setattr(e3, "SNAPSHOT_PATH", canon / "e3_prediction_rows.csv")
    recorded = [
        {
            "market": "moneyline",
            "a": "nfl-moneyline-line-lr-v5",
            "b": "nfl-moneyline-margin-v1",
            "n": 250,
            "weeks": 14,
            "log_loss_diff": -0.0123,
            "ci95": [-0.02, -0.004],
            "p_holm": 0.012,
            "brier_diff": -0.003,
            "halves_log_loss_diff": [-0.01, -0.014],
            "slope_a": 1.02,
            "slope_b": None,
            "verdict": "A better",
            "read_at_utc": "2027-01-10T00:00:00+00:00",
        }
    ]
    text = json.dumps(recorded, indent=2)
    (canon / "e3_reads.json").write_text(text, encoding="utf-8")
    ledger = _ledger(tmp_path, [_row("9", "m", "moneyline", "home", None, 0.6, "2026-12-21T10:00:00Z", KICK)])
    games = str(_games(tmp_path, {"9": (21, 7)}))
    for argv_extra in ([], ["--read"]):  # the daily run, and a refused second read
        out = tmp_path / f"out{len(argv_extra)}"
        e3.main(["--ledger", str(ledger), "--games", games, "--out", str(out), *argv_extra])
        report = json.loads((out / "e3_forward_scorer.json").read_text())
        assert report["reads"] == recorded
        md = (out / "e3_forward_scorer.md").read_text(encoding="utf-8")
        assert "Recorded forward read" in md and "A better" in md and "-0.0123" in md
    assert (canon / "e3_reads.json").read_text(encoding="utf-8") == text
