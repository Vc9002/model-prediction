"""Core logic of the NBA anchor-line moneyline study (roadmap NBA-2)."""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

CORE = Path(__file__).resolve().parents[2] / "scripts/nba_research/ml_line_261204/core.py"
_spec = importlib.util.spec_from_file_location("nba_ml_line_261204_core_under_test", CORE)
assert _spec is not None and _spec.loader is not None
core = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = core
_spec.loader.exec_module(core)

TIP = datetime(2022, 1, 10, 0, 0, tzinfo=UTC)


def _item(minutes_before: float, line: float, home: float = 0.5238, away: float = 0.5238) -> dict:
    stamp = (TIP - timedelta(minutes=minutes_before)).strftime("%Y-%m-%dT%H:%MZ")
    return {"line_date_utc": stamp, "line": line, "home_implied": home, "away_implied": away}


def test_movement_line_is_home_margin_and_the_price_pair_moves_the_mean() -> None:
    quotes, raw, rejected = core.movement_quotes("e", [_item(120, 6.0)], 13.792)
    assert quotes[0].line == pytest.approx(6.0)  # even prices: the mean is the quoted line
    assert raw[quotes[0].observed_at_utc] == 6.0
    assert sum(rejected.values()) == 0
    # Home covering priced above away covering: the expected home margin sits above the line.
    tilted, _, _ = core.movement_quotes("e", [_item(120, 6.0, home=0.56, away=0.49)], 13.792)
    assert tilted[0].line > 6.0
    assert float(core.normal_probability(np.array([quotes[0].line]), 12.0)[0]) > 0.5


def test_movement_entries_without_stamp_or_price_pair_are_declined() -> None:
    bad = [
        {"line_date_utc": None, "line_date_raw": "2022-01-09T20:00Z", "line": 3.0},
        _item(90, 3.0, home=None),  # type: ignore[arg-type]
    ]
    quotes, _, rejected = core.movement_quotes("e", bad, 13.792)
    assert quotes == []
    assert rejected == {"no_stamp": 1, "no_line": 0, "no_price_pair": 1}


def test_decision_line_never_comes_from_after_the_decision_time() -> None:
    quotes, _, _ = core.movement_quotes("e", [_item(30, 9.0), _item(200, 4.0), _item(60, 5.0)], 13.792)
    assert core.line_at(quotes, "e", TIP, 60).line == pytest.approx(5.0)  # stamped exactly at T counts
    assert core.line_at(quotes, "e", TIP, 61).line == pytest.approx(4.0)
    assert core.line_at(quotes, "e", TIP, 0).line == pytest.approx(9.0)
    assert core.line_at(quotes, "e", TIP, 300) is None
    assert core.line_at(quotes, "e", TIP, 60, max_age=timedelta(minutes=90)) is not None
    assert core.line_at(quotes[1:2], "e", TIP, 60, max_age=timedelta(minutes=90)) is None
    # A quote stamped at the tip is not a pre-tip quote.
    at_tip, _, _ = core.movement_quotes("e", [_item(0, 7.0)], 13.792)
    assert core.line_at(at_tip, "e", TIP, 0) is None


def test_scope_stops_before_the_injury_test_cohort() -> None:
    assert core.in_scope("2026-12-03", datetime(2026, 12, 3, 23, 30, tzinfo=UTC))
    assert not core.in_scope("2026-12-03", datetime(2026, 12, 4, 0, 0, tzinfo=UTC))
    assert not core.in_scope("2026-12-04", datetime(2026, 12, 3, 23, 0, tzinfo=UTC))


def test_sigma_fit_recovers_the_generating_width_and_phase_fit_falls_back() -> None:
    rng = np.random.default_rng(1)
    mean = rng.uniform(-12, 12, 40000)
    y = (mean + rng.normal(0, 13.0, 40000) > 0).astype(float)
    assert core.fit_sigma(mean, y) == pytest.approx(13.0, abs=0.6)
    phases = ["early"] * 39950 + ["playoffs"] * 50
    params = core.fit_form("phase_sigma", mean, y, phases)
    assert params["phase_sigmas"]["playoffs"] == params["sigma"]


def test_choice_rule_keeps_the_baseline_unless_gain_and_interval_both_clear() -> None:
    small = {"raw/normal": {"delta": -0.0009, "upper": -0.0001}}
    noisy = {"raw/normal": {"delta": -0.004, "upper": 0.0002}}
    both = {
        "raw/normal": {"delta": -0.002, "upper": -0.0001},
        "anchor/logistic": {"delta": -0.003, "upper": -0.001},
    }
    assert core.choose_candidate(small) == core.BASELINE
    assert core.choose_candidate(noisy) == core.BASELINE
    assert core.choose_candidate(both) == "anchor/logistic"


def test_phase_labels() -> None:
    assert core.phase_of("2021-12-25", "regular-season") == "early"
    assert core.phase_of("2022-02-01", "regular-season") == "mid"
    assert core.phase_of("2020-08-01", "regular-season") == "late"
    assert core.phase_of("2022-05-20", "post-season") == "playoffs"
    assert core.phase_of("2022-04-12", "play-in-season") == "playoffs"
