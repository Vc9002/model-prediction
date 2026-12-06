"""nba-total-v14 pre-tip Polymarket drift: the snapshot root and the per-game slug filter."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from model_prediction.config import PROJECT_ROOT
from model_prediction.models.nba_total_v14 import compute_pm_drift

DAY = "2026-12-06"
SLUG = "tsc-nba-was-ny-2026-12-06-218pt5"
OTHER = "tsc-nba-lal-okc-2026-12-06-224pt5"


def _quote(slug: str, line: float, observed: str, over_ask: float, under_ask: float) -> dict:
    return {
        "observed_at_utc": observed,
        "market_type": "total",
        "line": line,
        "market_slug": slug,
        "event_slug": slug.split("-total-")[0],
        "long": {"ask": over_ask},
        "short": {"ask": under_ask},
    }


def _write(root: Path, rows: list[dict]) -> None:
    path = root / "odds" / "nba" / DAY / "polymarket_snapshots.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_drift_is_last_minus_first_devigged_over_probability_for_that_game_only(tmp_path):
    _write(
        tmp_path,
        [
            _quote(SLUG, 218.5, "2026-12-06T12:00:00+00:00", 0.50, 0.50),
            _quote(OTHER, 224.5, "2026-12-06T12:01:00+00:00", 0.10, 0.90),
            _quote(SLUG, 218.5, "2026-12-06T18:00:00+00:00", 0.54, 0.50),
            _quote(OTHER, 224.5, "2026-12-06T18:01:00+00:00", 0.90, 0.10),
        ],
    )
    drift, meta = compute_pm_drift(
        tmp_path,
        [DAY],
        market_slug=SLUG,
        contract_line=218.5,
        decision_time=datetime(2026, 12, 6, 19, 0, tzinfo=UTC),
    )
    assert meta["n_quotes"] == 2
    assert abs(drift - (0.54 / 1.04 - 0.5)) < 1e-9


def test_quotes_after_the_decision_time_never_count(tmp_path):
    _write(
        tmp_path,
        [
            _quote(SLUG, 218.5, "2026-12-06T12:00:00+00:00", 0.50, 0.50),
            _quote(SLUG, 218.5, "2026-12-06T20:00:00+00:00", 0.70, 0.30),
        ],
    )
    drift, meta = compute_pm_drift(
        tmp_path,
        [DAY],
        market_slug=SLUG,
        contract_line=218.5,
        decision_time=datetime(2026, 12, 6, 19, 0, tzinfo=UTC),
    )
    assert (drift, meta["n_quotes"]) == (0.0, 1)


def test_the_checkouts_legacy_data_root_reads_the_runtime_root(tmp_path, monkeypatch):
    # The daily hands the forecast the repo-local data/ root; live snapshots sit under the runtime root.
    # Reading the legacy root gave every game drift 0.0, so the drift override never fired.
    runtime = tmp_path / "runtime"
    _write(
        runtime,
        [
            _quote(SLUG, 218.5, "2026-12-06T12:00:00+00:00", 0.50, 0.50),
            _quote(SLUG, 218.5, "2026-12-06T18:00:00+00:00", 0.56, 0.50),
        ],
    )
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(runtime))
    drift, meta = compute_pm_drift(
        PROJECT_ROOT / "data",
        [DAY],
        market_slug=SLUG,
        contract_line=218.5,
        decision_time=datetime(2026, 12, 6, 19, 0, tzinfo=UTC),
    )
    assert meta["n_quotes"] == 2
    assert drift > 0.0
