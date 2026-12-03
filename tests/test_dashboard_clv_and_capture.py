"""Unit tests for Dashboard CLV and BBO Capture Health endpoints."""

from __future__ import annotations

import importlib

from model_prediction.dashboard.status import _capture_health_summary, _clv_summary


def test_clv_summary_empty_defaults() -> None:
    res = _clv_summary()
    assert "count" in res
    assert "mean_clv_pct" in res
    assert "beat_close_rate" in res
    assert "series" in res


def test_capture_health_summary() -> None:
    health = _capture_health_summary()
    assert "generated_at" in health
    assert "sports" in health


def test_capture_health_reads_where_capture_writes(monkeypatch, tmp_path) -> None:
    day = tmp_path / "odds" / "nba" / "2026-12-03"
    day.mkdir(parents=True)
    (day / "polymarket_snapshots.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    # the package re-exports a function named ``status`` over its submodule of the same name
    module = importlib.import_module("model_prediction.dashboard.status")
    monkeypatch.setattr(module, "rerouted_data_root", lambda _data: tmp_path)

    nba = _capture_health_summary()["sports"]["nba"]

    assert (nba["latest_date"], nba["7day_snapshot_count"], nba["status"]) == ("2026-12-03", 2, "healthy")
