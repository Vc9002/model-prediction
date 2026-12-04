"""Pure functions of the NCAAB-3 re-judge and its counts-only forward status (synthetic data only)."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (
    ROOT / "scripts/ncaab_research/candidates_261204",
    ROOT / "scripts/ncaab_research/feature_lab_261127",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import forward_status as fs
import metrics as m


def _games(n: int = 600) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    truth = rng.normal(3, 9, n)
    margin = np.round(truth + rng.normal(0, 8, n))
    margin[margin == 0] = 1
    return {"dates": np.repeat(np.arange(n // 10), 10), "margin": margin, "truth": truth}


def test_identical_arms_have_zero_delta_and_zero_interval() -> None:
    g = _games()
    p = 1 / (1 + np.exp(-g["truth"] / 6))
    r = m.paired(g["dates"], g["margin"], g["truth"], g["truth"], p, p, n_boot=200)
    for key in m.DELTA_KEYS:
        assert r[key]["delta"] == 0 and r[key]["ci98"] == [0, 0]


def test_delta_is_candidate_minus_comparator() -> None:
    g = _games()
    bad = g["truth"] + np.random.default_rng(4).normal(0, 10, len(g["truth"]))
    p_good, p_bad = (1 / (1 + np.exp(-mu / 6)) for mu in (g["truth"], bad))
    r = m.paired(g["dates"], g["margin"], bad, g["truth"], p_bad, p_good, n_boot=400)
    for key in ("mae", "rmse", "logloss", "brier"):
        assert r[key]["delta"] < 0 and r[key]["ci95"][1] < 0
        assert r[key]["ci98"][0] <= r[key]["ci95"][0] and r[key]["ci98"][1] >= r[key]["ci95"][1]
    assert r["winner_rate"]["delta"] > 0
    assert r["n"] == 600 and r["n_dates"] == 60
    assert r["mae"]["delta"] == pytest.approx(
        np.abs(g["margin"] - g["truth"]).mean() - np.abs(g["margin"] - bad).mean()
    )


def test_paired_refuses_missing_values() -> None:
    nan = np.array([np.nan])
    with pytest.raises(ValueError):
        m.paired(np.array([0]), np.array([1.0]), np.array([1.0]), nan, np.array([0.5]), np.array([0.5]))


def test_verdict_needs_every_window_and_every_condition() -> None:
    full = {"margin": True, "winner": True, "every_season": True, "margin_points": True}
    assert m.verdict([full, full]) == "SUPPORTED_PROVISIONAL"
    assert m.verdict([full, full | {"every_season": False}]) == "PARTLY_SUPPORTED"
    assert m.verdict([full, full | {"winner": False, "margin_points": False}]) == "NOT_SUPPORTED"
    with pytest.raises(ValueError):
        m.verdict([])


def test_window_checks_use_the_wide_interval() -> None:
    entry = {"delta": -0.1, "ci95": [-0.2, -0.01], "ci98": [-0.25, 0.01]}
    pooled = {k: entry for k in m.DELTA_KEYS}
    checks = m.window_checks(pooled, {2026: pooled})
    assert not checks["margin"] and not checks["winner"]
    assert checks["margin_points"] and checks["every_season"]


def test_games_needed() -> None:
    n = m.games_needed(1000, se=0.02, effect=-0.1)
    assert n == int(np.ceil(1000 * (0.02 / (0.75 * 0.1 / m.Z_POWER)) ** 2))
    assert m.games_needed(1000, 0.02, 0.1) is None


class _IdentityOnly(Mapping[str, Any]):
    """An event that fails the test if anything beyond identity and status is read."""

    ALLOWED: ClassVar[set[str]] = {
        "event_id",
        "season_year",
        "start_utc",
        "completed",
        "home_team_id",
        "away_team_id",
    }

    def __init__(self, **kw: Any) -> None:
        self.kw = kw

    def __getitem__(self, key: str) -> Any:
        assert key in self.ALLOWED, f"status read {key}"
        return self.kw[key]

    def __iter__(self) -> Iterator[str]:
        raise AssertionError("status iterated an event")

    def __len__(self) -> int:
        return len(self.kw)


def _event(eid: str, start: str, done: bool = True, away: str = "2", season: int = 2027) -> _IdentityOnly:
    return _IdentityOnly(
        event_id=eid, season_year=season, start_utc=start, completed=done, home_team_id="1", away_team_id=away
    )


def test_count_is_strictly_after_the_eastern_day_and_never_reads_a_score() -> None:
    events = [
        _event("a", "2026-12-10T01:00Z"),  # 12-09 Eastern: not after 12-09
        _event("b", "2026-12-10T23:00Z"),
        _event("b", "2026-12-10T23:00Z"),
        _event("c", "2026-12-12T23:00Z", done=False),
        _event("d", "2026-12-12T23:00Z", away="999"),
        _event("e", "2025-12-12T23:00Z", season=2026),
    ]
    out = fs.count_eligible(events, {"1", "2"}, 2027, "2026-12-09")
    assert out["completed_games"] == 1 and out["game_dates"] == 1
    assert out["listed_not_completed"] == 1 and out["minimum_reached"] is False


def test_status_refuses_without_registration_and_on_a_2027_rehearsal(tmp_path: Path, monkeypatch) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps({"registered_after_date": None, "season": 2027, "d1_team_ids": [], "files_sha256": {}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(fs, "SPEC", spec)
    missing = str(tmp_path / "never_opened.jsonl")
    assert fs.main(["status", "--events", missing]) == 2
    assert fs.main(["status", "--events", missing, "--after", "2026-12-09"]) == 2
    assert fs.main(["status", "--events", missing, "--rehearse-season", "2027", "--after", "2026-12-09"]) == 2


def test_window_starts_at_the_later_of_registration_and_capture() -> None:
    spec = {"registered_after_date": "2026-12-09", "capture_complete_after_date": None}
    assert fs.window_start(spec) is None
    assert fs.window_start(spec | {"capture_complete_after_date": "2026-12-20"}) == "2026-12-20"
    assert fs.window_start(spec | {"capture_complete_after_date": "2026-12-01"}) == "2026-12-09"


def test_finals_come_from_file_names_only(tmp_path: Path) -> None:
    for name in ("2026-03-01/a.json", "2026-03-01/.b.json.tmp", "2026-11-20/c.json"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"not json: never opened")
    assert fs.final_ids(tmp_path, allow_locked=False) == {"a"}
    assert fs.final_ids(tmp_path, allow_locked=True) == {"a", "c"}
    schedule = [
        {
            "event_id": "a",
            "season_year": 2027,
            "start_utc": "2026-12-12T23:00Z",
            "home_team_id": "1",
            "away_team_id": "2",
        }
    ]
    assert fs.count_eligible(schedule, {"1", "2"}, 2027, "2026-12-09", {"a"})["completed_games"] == 1
    assert fs.count_eligible(schedule, {"1", "2"}, 2027, "2026-12-09", set())["listed_not_completed"] == 1


def test_forward_power_and_frozen_adjustment() -> None:
    n = m.games_needed(1000, 0.02, -0.1)
    assert n is not None and m.power(n, 1000, 0.02, -0.1) == pytest.approx(0.8, abs=0.01)
    frozen = {"mu": [1.0, 0.0], "sd": [2.0, 1.0], "ymean": 0.5, "beta": [1.0, 3.0]}
    got = m.frozen_adjustment(np.array([[3.0, np.nan], [1.0, 2.0]]), frozen)
    assert got.tolist() == [1.5, 6.5]


def test_drift_check_ignores_line_endings_and_sees_edits(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_bytes(b"x = 1\r\n")
    want = {"a.py": fs.sha_file(tmp_path / "a.py")}
    (tmp_path / "a.py").write_bytes(b"x = 1\n")
    assert fs.drifted(want, tmp_path) == []
    (tmp_path / "a.py").write_bytes(b"x = 2\n")
    assert fs.drifted(want, tmp_path) == ["a.py"]
