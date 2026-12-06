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
            "avail": {"margin": 1.0 + adj, "total": 220.0 + adj / 2, "reason": None},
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


def _season(count=8):
    log, games = [], []
    for i in range(count):
        tip = TIP + timedelta(days=i)
        adj = float(i - 3)
        log.append(_record(40, event=f"g{i}", tip=tip, line=2.0, adj=adj))
        # The first six lines miss by exactly the adjustment; later games miss the other way, so a
        # sample that took anything but the first six could not give a slope of 1.
        miss = adj if i < 6 else -3 * adj
        games.append(_Game(f"g{i}", tip, int(102 + miss), 100))
    return log, games


def test_read_uses_the_first_n_games_and_half_the_adjustment(monkeypatch) -> None:
    monkeypatch.setattr(side, "N_GAMES", 6)
    monkeypatch.setattr(side, "MIN_GAMES_AT_END", 6)
    monkeypatch.setattr(side, "DRAWS", 200)
    out = side.build(*_season(), TIP + timedelta(days=30))
    margin = out["primary"]["margin"]
    assert out["status"] == "READ" and out["sample_games"] == 6 and margin["n"] == 6
    assert margin["slope"] == pytest.approx(1.0)
    assert margin["mae_half"] == pytest.approx(margin["mae_line"] / 2)
    assert out["verdict_margin"] == "PASS"


def test_window_bounds_and_a_tip_that_moved_earlier() -> None:
    assert side.decisions([_record(120, line=6.0)])["e1"]["primary"]["line_margin"] == 6.0
    assert side.decisions([_record(121)])["e1"]["primary"] is None
    got = side.decisions([_record(120, line=1.0), _record(30, line=2.0), _record(29, line=3.0)])["e1"]
    assert got["primary"]["line_margin"] == 2.0 and got["nearest"]["line_margin"] == 3.0
    # The history says the game began an hour before the logged start: the 40-minute record is in-game.
    moved = side.decisions([_record(100, line=1.0), _record(40, line=2.0)], {"e1": TIP - timedelta(hours=1)})
    assert moved["e1"]["primary"]["line_margin"] == 1.0


def test_postponed_game_never_relogged_is_excluded() -> None:
    replay = TIP + timedelta(days=20)
    got = side.decisions([_record(40)], {"e1": replay})["e1"]
    assert (got["primary"], got["nearest"], got["excluded"], got["tip"]) == (
        None,
        None,
        "RESCHEDULED",
        replay,
    )
    assert side.decisions([_record(40)], {"e1": TIP + timedelta(hours=2)})["e1"]["primary"] is not None


def test_end_date_read_with_too_few_games_is_insufficient() -> None:
    out = side.build(*_season(), side.LAST_TIP + timedelta(days=4))
    assert (out["status"], out["sample_games"], out["verdict_margin"]) == ("READ", 8, "INSUFFICIENT")
    assert "primary" not in out


def test_missing_scores_are_listed_and_block_the_read(monkeypatch) -> None:
    monkeypatch.setattr(side, "N_GAMES", 2)
    monkeypatch.setattr(side, "MAX_OVERDUE_UNSCORED", 1)
    log, games = _season()
    out = side.build(log, games[2:], TIP + timedelta(days=30))
    assert out["status"] == "BLOCKED_MISSING_SCORES"
    assert out["games_unscored_overdue"] == 2 and out["overdue_dates"] == ["2026-12-04", "2026-12-05"]
    assert not {"primary", "verdict_margin"} & set(out)


@pytest.mark.parametrize(
    ("low", "p5", "diff", "n", "expected"),
    [
        (0.01, 0.2, 0.05, 900, "WORSE"),
        (-0.1, 0.2, -0.01, 900, "PASS"),
        (-0.1, 0.2, 0.01, 900, "DIRECTION_ONLY"),
        (-0.1, -0.2, -0.01, 900, "NO_EVIDENCE"),
        (-0.1, 0.2, -0.01, 199, "INSUFFICIENT"),
    ],
)
def test_verdict_order(low, p5, diff, n, expected) -> None:
    assert side.verdict({"mae_diff_low": low, "slope_p5": p5, "mae_diff": diff, "n": n}) == expected


def test_main_needs_clean_commits_and_writes_the_read_once(monkeypatch, tmp_path, capsys) -> None:
    log, games = _season()
    monkeypatch.setattr(side, "RESULT", tmp_path / "result.json")
    monkeypatch.setattr(side, "N_GAMES", 6)
    monkeypatch.setattr(side, "MIN_GAMES_AT_END", 6)
    monkeypatch.setattr(side, "DRAWS", 200)
    monkeypatch.setattr(side, "utc_now", lambda: TIP + timedelta(days=30))
    monkeypatch.setattr(side, "_read_log", lambda _path: log)
    monkeypatch.setattr(
        side.RuntimePaths, "resolve", lambda **_kw: type("P", (), {"research_root": tmp_path})()
    )
    monkeypatch.setattr(side.FeatureStore, "load_games", lambda _self, _sport: games)
    monkeypatch.setattr(side.FeatureStore, "load_games", lambda _self, _sport: [])
    monkeypatch.setattr(side, "_commit_of", lambda _path: "abc")
    with pytest.raises(SystemExit, match="no NBA game history"):
        side.main()
    assert not side.RESULT.exists()
    monkeypatch.setattr(side.FeatureStore, "load_games", lambda _self, _sport: games)
    monkeypatch.setattr(side, "_commit_of", lambda path: None if path == side.PREREG else "abc")
    with pytest.raises(SystemExit):
        side.main()
    assert not side.RESULT.exists()
    monkeypatch.setattr(side, "_commit_of", lambda _path: "abc")
    assert side.main() == 0
    first = side.RESULT.read_text(encoding="utf-8")
    assert '"scorer_commit": "abc"' in first and list(tmp_path.glob("*.tmp")) == []
    monkeypatch.setattr(side, "_read_log", lambda _path: [])
    assert side.main() == 0 and side.RESULT.read_text(encoding="utf-8") == first
    with pytest.raises(FileExistsError):
        side._write_once(side.RESULT, "other")


def test_read_waits_for_a_recent_unscored_earlier_game(monkeypatch) -> None:
    monkeypatch.setattr(side, "N_GAMES", 1)
    scored = [{"tip": TIP}]
    assert side.sample_for_read(scored, [TIP - timedelta(hours=1)], TIP + timedelta(hours=5)) is None
    assert side.sample_for_read(scored, [TIP - timedelta(hours=1)], TIP + timedelta(days=4)) == scored
    assert side.sample_for_read([], [], side.LAST_TIP - timedelta(days=1)) is None
