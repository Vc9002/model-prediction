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
    assert (sp["a"], sp["b"]) == (e3.COIN, "s")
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


def test_read_runs_once_per_pair_and_counts_only_by_default(tmp_path: Path, monkeypatch) -> None:
    games = _games_list(260, 2)
    pairs = {
        "moneyline": [{"a": "a", "b": "b", "n_paired": 260, "games": games}],
        "spread": [{"a": e3.COIN, "b": "s", "n_paired": 10, "games": games[:10]}],
        "total": [],
    }
    reads = tmp_path / "reads.json"
    first = e3.run_read(pairs, reads)
    assert len(first) == 1 and first[0]["verdict"] in {"A_BETTER", "B_BETTER", "INCONCLUSIVE"}
    assert e3.run_read(pairs, reads) == []  # a second read of the same pair is refused
    assert len(json.loads(reads.read_text())) == 1

    ledger = _ledger(tmp_path, [_row("9", "m", "moneyline", "home", None, 0.6, "2026-12-21T10:00:00Z", KICK)])
    out = tmp_path / "out"
    e3.main(["--ledger", str(ledger), "--games", str(_games(tmp_path, {"9": (21, 7)})), "--out", str(out)])
    report = json.loads((out / "e3_forward_scorer.json").read_text())
    assert "reads" not in report
    assert not (out / "e3_reads.json").exists()
    assert (out / "e3_prediction_rows.csv").exists()
