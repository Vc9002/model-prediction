"""nba-total-v14 pre-tip Polymarket drift: the snapshot root and the per-game slug filter."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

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


def _ladder_quote(line: float, observed: str, over: float, game: str = "tor-mil") -> dict:
    """One line of a game's total ladder, with the live slug shapes: one market per line, one event per game."""
    event = f"nba-{game}-{DAY}"
    return {
        "observed_at_utc": observed,
        "market_type": "total",
        "line": line,
        "market_slug": f"tsc-{event}-{str(line).replace('.', 'pt')}",
        "event_slug": event,
        "long": {"ask": over},
        "short": {"ask": round(1.0 - over, 4)},
    }


def _drift_at(root: Path, line: float):
    return compute_pm_drift(
        root,
        [DAY],
        market_slug=_ladder_quote(line, "", 0.5)["market_slug"],
        contract_line=line,
        decision_time=datetime(2026, 12, 6, 19, 0, tzinfo=UTC),
    )


def test_a_line_listed_after_the_open_is_measured_from_its_neighbours_opening_prices(tmp_path):
    # 2026-12-10 TOR@MIL: the total moved to 229.5, first listed minutes before tip, so drift read 0.0
    # while the lines either side of it had moved 6 cents toward over.
    _write(
        tmp_path,
        [
            _ladder_quote(228.5, "2026-12-06T05:30:51+00:00", 0.46),
            _ladder_quote(230.5, "2026-12-06T05:30:55+00:00", 0.42),
            # Another game's lines never stand in for this one's.
            _ladder_quote(229.5, "2026-12-06T05:30:51+00:00", 0.90, game="uta-lal"),
            _ladder_quote(229.5, "2026-12-06T18:37:00+00:00", 0.49),
            _ladder_quote(229.5, "2026-12-06T18:38:00+00:00", 0.49),
        ],
    )
    drift, meta = _drift_at(tmp_path, 229.5)
    assert abs(drift - (0.49 - 0.44)) < 1e-9
    assert meta["open_interpolated"] is True


def test_a_line_quoted_at_the_open_keeps_its_own_opening_price(tmp_path):
    _write(
        tmp_path,
        [
            _ladder_quote(228.5, "2026-12-06T05:30:51+00:00", 0.60),
            _ladder_quote(229.5, "2026-12-06T05:30:55+00:00", 0.50),
            _ladder_quote(230.5, "2026-12-06T05:30:55+00:00", 0.40),
            _ladder_quote(229.5, "2026-12-06T18:00:00+00:00", 0.53),
        ],
    )
    drift, meta = _drift_at(tmp_path, 229.5)
    assert abs(drift - 0.03) < 1e-9
    assert "open_interpolated" not in meta


@pytest.mark.parametrize("opening_lines", [(220.5, 228.5), (224.5, 232.5)], ids=["one-side", "wide-hole"])
def test_a_late_line_without_close_neighbours_on_both_sides_uses_its_own_history(tmp_path, opening_lines):
    _write(
        tmp_path,
        [
            _ladder_quote(opening_lines[0], "2026-12-06T05:30:51+00:00", 0.60),
            _ladder_quote(opening_lines[1], "2026-12-06T05:30:51+00:00", 0.46),
            _ladder_quote(229.5, "2026-12-06T18:00:00+00:00", 0.49),
            _ladder_quote(229.5, "2026-12-06T18:30:00+00:00", 0.52),
        ],
    )
    drift, meta = _drift_at(tmp_path, 229.5)
    assert abs(drift - 0.03) < 1e-9
    assert "open_interpolated" not in meta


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
