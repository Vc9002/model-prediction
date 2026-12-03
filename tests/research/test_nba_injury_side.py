"""NBA injury side test: decision-record selection, fail-closed exclusions, no figures before the read."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "nba_research" / "injury_side"))

import report as side

TIP = datetime(2026, 12, 5, 0, 30, tzinfo=UTC)


@dataclass
class _Game:
    event_id: str
    start: datetime
    home_score: int | None
    away_score: int | None


def _record(lead, *, event="e1", tip=TIP, line=3.0, adj=2.0, **extra):
    return {
        "event_id": event,
        "event_start_utc": tip.isoformat(),
        "observed_at_utc": (tip - timedelta(minutes=lead)).isoformat(),
        "artifact_hash": side.ARTIFACT_HASH,
        "reason": None,
        "consensus": {"spread": {"mean": line}, "total": {"mean": 220.0}},
        "variants": {
            "avail": {"margin": 1.0 + adj, "total": 221.0, "reason": None},
            "exavail": {"margin": 1.0, "total": 223.0, "reason": None},
        },
        **extra,
    }


def test_primary_is_latest_usable_record_thirty_to_120_minutes_out() -> None:
    log = [
        _record(35, line=4.0),  # ingest order is not event order
        _record(90, line=1.0),
        _record(12, line=9.0),  # too close for the primary record
        _record(130, line=8.0),  # too early for either
        _record(-5, line=7.0),  # after tip: never used
    ]
    got = side.decisions(log)["e1"]
    assert got["primary"]["line_margin"] == 4.0
    assert got["nearest"]["line_margin"] == 9.0
    assert got["primary"]["adj_margin"] == 2.0 and got["primary"]["adj_total"] == -2.0


@pytest.mark.parametrize(
    ("extra", "why"),
    [
        ({"artifact_hash": "other"}, "ARTIFACT_HASH_MISMATCH"),
        ({"reason": "NO_CALL_BOX_FEED_STALE"}, "NO_CALL_BOX_FEED_STALE"),
        ({"consensus": {"spread": {"mean": 3.0}}}, "NO_CONSENSUS"),
    ],
)
def test_unusable_records_fail_closed_with_their_reason(extra, why) -> None:
    got = side.decisions([_record(40, **extra)])["e1"]
    assert got["primary"] is None and got["excluded"] == why


def test_cohort_counts_and_no_figure_before_the_read() -> None:
    early = side.COHORT_START - timedelta(hours=2)
    log = [_record(40), _record(40, event="old", tip=early), _record(40, event="tonight")]
    games = [
        _Game("e1", TIP, 110, 100),
        _Game("old", early, 90, 80),
        _Game("tonight", TIP, 0, 0),
        _Game("unlogged", TIP, 99, 98),
    ]
    out = side.build(log, games, TIP + timedelta(days=1))
    assert out["status"] == "COLLECTING"
    assert (out["games_scored"], out["games_unscored"]) == (1, 1)
    assert out["excluded"] == {"NO_LOG_RECORD": 1}
    assert not {"primary", "nearest", "verdict_margin", "sample_games"} & set(out)


def test_read_uses_the_first_n_games_and_half_the_adjustment(monkeypatch) -> None:
    monkeypatch.setattr(side, "N_GAMES", 6)
    monkeypatch.setattr(side, "MIN_GAMES_AT_END", 6)
    monkeypatch.setattr(side, "DRAWS", 200)
    log, games = [], []
    for i in range(8):
        tip = TIP + timedelta(days=i)
        adj = float(i - 3)
        log.append(_record(40, event=f"g{i}", tip=tip, line=2.0, adj=adj))
        # The line misses by exactly the adjustment, so H = line + adj / 2 is always closer.
        games.append(_Game(f"g{i}", tip, int(102 + adj), 100))
    out = side.build(log, games, TIP + timedelta(days=30))
    margin = out["primary"]["margin"]
    assert out["status"] == "READ" and out["sample_games"] == 6 and margin["n"] == 6
    assert margin["slope"] == pytest.approx(1.0)
    assert margin["mae_half"] == pytest.approx(margin["mae_line"] / 2)
    assert out["verdict_margin"] == "PASS"


def test_read_waits_for_a_recent_unscored_earlier_game(monkeypatch) -> None:
    monkeypatch.setattr(side, "N_GAMES", 1)
    scored = [{"tip": TIP}]
    assert side.sample_for_read(scored, [TIP - timedelta(hours=1)], TIP + timedelta(hours=5)) is None
    assert side.sample_for_read(scored, [TIP - timedelta(hours=1)], TIP + timedelta(days=4)) == scored
    assert side.sample_for_read([], [], side.LAST_TIP - timedelta(days=1)) is None
