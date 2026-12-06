"""NBA log-odds Elo forward test: frozen spec, point-in-time replay, no figure before the single read."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
# A unique module name: other research scorers are also called report.py.
_SPEC = importlib.util.spec_from_file_location(
    "nba_ml_logodds_fwd_report", REPO / "scripts" / "nba_research" / "ml_logodds_fwd" / "report.py"
)
fwd = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = fwd
_SPEC.loader.exec_module(fwd)

FIRST_TIP = datetime(2026, 12, 5, 0, 30, tzinfo=UTC)
PRE_READ_KEYS = {
    "as_of",
    "status",
    "spec_hash",
    "games_scored",
    "games_needed",
    "games_unscored",
    "games_unscored_overdue",
    "history_games_missing_overdue",
    "overdue_dates",
    "missing_scoreboard_dates",
    "empty_scoreboard_dates",
    "excluded",
    "history_games_at_freeze",
}


def _game(event_id: str, start: datetime, home: int, away: int, score=(110, 100), **extra):
    fields = {"season_type": "regular-season", "season_year": 2027, **extra}
    return fwd.GameRecord(
        event_id=event_id,
        event_start_utc=start.isoformat(),
        league="NBA",
        home_team=f"T{home}",
        away_team=f"T{away}",
        home_score=score[0],
        away_score=score[1],
        **fields,
    )


def _warmup() -> list:
    """Sixty earlier games, so the row builder has its minimum history before the cohort."""
    start = datetime(2026, 10, 21, 23, tzinfo=UTC)
    return [
        _game(
            f"w{i:02d}",
            start + timedelta(days=i // 2),
            (i * 3) % 8,
            (i * 3 + 1 + i % 5) % 8,
            (140 + i % 7, 150 + i % 5) if i % 2 else (130 + i % 9, 100 + i % 11),
        )
        for i in range(60)
    ]


def _cohort_games(count: int = 20) -> list:
    return [
        _game(
            f"c{i:02d}",
            FIRST_TIP + timedelta(days=i),
            i % 8,
            (i + 3) % 8,
            (120, 101) if i % 3 else (99, 117),
        )
        for i in range(count)
    ]


def _listing(game, **extra):
    fields = {
        "event_id": game.event_id,
        "start": game.start,
        "season_type": game.season_type,
        "season_year": game.season_year,
        "competition_type": "STD",
        "off": False,
        **extra,
    }
    return fwd.Listed(**fields)


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(fwd, "N_GAMES", 16)
    monkeypatch.setattr(fwd, "MIN_GAMES_AT_END", 5)
    monkeypatch.setattr(fwd, "MIN_DATES", 5)
    monkeypatch.setattr(fwd, "DRAWS", 200)
    monkeypatch.setattr(fwd, "MIN_HISTORY_AT_FREEZE", 50)


def _build(games, as_of, *, listed=None, missing: Sequence[str] = ()):
    listed = [_listing(g) for g in games] if listed is None else listed
    return fwd.build(games, listed, missing, [], as_of)


def _forbid_scoring(monkeypatch) -> None:
    def boom(*_a, **_k):
        raise AssertionError("a probability or error figure was computed before the read")

    for name in ("build_walk_forward_rows", "predictions", "statistics", "canary_ok", "holdout_reproduces"):
        monkeypatch.setattr(fwd, name, boom)


def _assert_counts_only(out) -> None:
    assert set(out) <= PRE_READ_KEYS
    for key, value in out.items():
        if key in {"as_of", "status", "spec_hash"}:
            assert isinstance(value, str)
        elif key == "excluded":
            assert all(isinstance(v, int) for v in value.values())
        elif key.endswith("dates"):
            assert all(re.fullmatch(r"\d{4}-\d\d-\d\d", d) for d in value)
        else:
            assert isinstance(value, int)


def test_frozen_constants_match_the_spec_and_the_champion_artifact() -> None:
    text = fwd.PREREG.read_text(encoding="utf-8")
    assert fwd.spec_hash() in text and len(fwd.spec_hash()) == 64
    assert f"z = {fwd.CANDIDATE['intercept']} + {fwd.CANDIDATE['coefficients'][0]} * elo_logit" in text
    c = fwd.CHAMPION["coefficients"]
    assert f"z = {fwd.CHAMPION['intercept']} + {c[0]} * elo_probability" in text
    assert f"- {-c[1]:.10f} * trend_gap - {-c[2]:.10f} * defensive_trend_gap" in text
    assert fwd.CHAMPION["artifact_hash"] in text
    assert (fwd.N_GAMES, fwd.MIN_GAMES_AT_END, fwd.MIN_DATES, fwd.SEED) == (820, 600, 15, 20261203)
    assert fwd.COHORT_START == datetime(2026, 12, 4, 12, tzinfo=UTC)
    artifact = json.loads((REPO / "config/models/nba-elo-trend-lr-v5.json").read_text(encoding="utf-8"))
    model = artifact["market_models"]["moneyline"]
    assert artifact["artifact_hash"] == fwd.CHAMPION["artifact_hash"]
    assert model["intercept"] == fwd.CHAMPION["intercept"]
    assert tuple(model["coefficients"]) == c
    assert tuple(model["feature_names"]) == fwd.CHAMPION["feature_names"]


def test_canary_matches_the_frozen_code(monkeypatch) -> None:
    assert fwd.canary_ok()
    monkeypatch.setattr(fwd, "ELO_SETTINGS", {**fwd.ELO_SETTINGS, "elo_k": 21.0})
    assert not fwd.canary_ok()


def test_a_game_sees_only_earlier_dates() -> None:
    games = _warmup() + _cohort_games(6)
    # A second game on c03's ET date, tipping earlier, between two of its teams.
    games.append(_game("early", games[63].start - timedelta(hours=3), 3, 7, (130, 90)))
    last = "2026-12-20"
    base = fwd.predictions(games, last)

    def rescored(event_id: str):
        changed = [replace(g, home_score=70, away_score=140) if g.event_id == event_id else g for g in games]
        return fwd.predictions(changed, last)["c03"]

    for event_id in ("c03", "early", "c04", "c05"):  # itself, same date earlier tip, later dates
        got = rescored(event_id)
        assert (got["v5"], got["c0"]) == (base["c03"]["v5"], base["c03"]["c0"]), event_id
    moved = rescored("c00")  # an earlier date with the same home or away team feeds the ratings
    assert moved["c0"] != base["c03"]["c0"] and moved["v5"] != base["c03"]["v5"]


def test_history_before_the_cold_start_is_ignored() -> None:
    games = _warmup() + _cohort_games(2)
    old = [_game(f"o{i}", datetime(2023, 11, 1, 23, tzinfo=UTC) + timedelta(days=i), 0, 1) for i in range(5)]
    assert fwd.predictions(old + games, "2026-12-20") == fwd.predictions(games, "2026-12-20")


def test_population_and_exclusion_reasons(small) -> None:
    tonight = _game("tonight", datetime(2026, 12, 4, 3, tzinfo=UTC), 0, 1)
    day = FIRST_TIP
    games = [
        *_warmup(),
        tonight,
        _game("ok", day, 0, 1),
        _game("playin", day, 2, 3, season_type="play-in-season"),
        _game("oldyear", day, 4, 5, season_year=2026),
        _game("nolabel", day, 6, 7, season_type="unknown"),
        _game("zero", day, 0, 2, (0, 0)),
    ]
    gone = _game("postponed", day, 1, 3)
    star = _game("star", day, 4, 6, season_type="all-star")
    # The shape the feed actually stores: a regular-season slug with competition type ALLSTAR.
    typed = _listing(_game("star2", day, 5, 7), competition_type="ALLSTAR")
    listed = [_listing(g) for g in games] + [_listing(gone, off=True), _listing(star), typed]
    out = _build(games, day + timedelta(days=1), listed=listed)
    assert (out["games_scored"], out["games_unscored"]) == (1, 1)
    assert out["history_games_missing_overdue"] == 0
    assert out["excluded"] == {
        "ALL_STAR_OR_EXHIBITION": 2,
        "NOT_REGULAR_SEASON": 1,
        "OTHER_SEASON_YEAR": 1,
        "POSTPONED_OR_CANCELED": 1,
        "UNKNOWN_SEASON_LABEL": 1,
    }
    # Listed twice: postponed on the old date, played on the new one.
    replay = _game("moved", day + timedelta(days=2), 1, 3)
    listed = [_listing(g) for g in _warmup()] + [_listing(replay, start=day, off=True), _listing(replay)]
    scored, unscored, holes, excluded = fwd.cohort([*_warmup(), replay], listed, day + timedelta(days=5))
    assert scored == [(replay.start, "moved")] and not unscored and not holes and not excluded


def test_nothing_is_scored_before_the_read(small, monkeypatch) -> None:
    _forbid_scoring(monkeypatch)
    games = _warmup() + _cohort_games(15)  # one short of N_GAMES
    out = _build(games, FIRST_TIP + timedelta(days=40))
    assert out["status"] == "COLLECTING" and out["games_scored"] == 15
    _assert_counts_only(out)


def test_missing_games_wait_then_block_without_scoring(small, monkeypatch) -> None:
    _forbid_scoring(monkeypatch)
    games = _warmup() + _cohort_games(20)
    listed = [_listing(g) for g in games]
    # A game of the freeze-night slate is outside the sample but still feeds the ratings.
    lost = _game("lost", datetime(2026, 12, 4, 1, tzinfo=UTC), 0, 1)
    listed.append(_listing(lost))
    # With the trigger reached, a gap younger than 72 hours still only waits.
    with monkeypatch.context() as patch:
        patch.setattr(fwd, "N_GAMES", 2)
        soon = _build(games, lost.start + timedelta(hours=71), listed=listed)
        assert soon["status"] == "COLLECTING" and soon["games_scored"] >= 2
        recent = _build(games, lost.start + timedelta(hours=71), missing=["2026-12-05"])
        assert recent["status"] == "COLLECTING"
        due = _build(games, lost.start + timedelta(hours=72), listed=listed)
        assert due["status"] == "BLOCKED_MISSING_GAMES"
    late = _build(games, FIRST_TIP + timedelta(days=40), listed=listed)
    assert late["status"] == "BLOCKED_MISSING_GAMES" and late["overdue_dates"] == ["2026-12-03"]
    gone = _build(games, FIRST_TIP + timedelta(days=40), missing=["2026-12-06"])
    assert gone["status"] == "BLOCKED_MISSING_GAMES"
    assert gone["missing_scoreboard_dates"] == ["2026-12-06"]
    for out in (soon, late, gone):
        _assert_counts_only(out)


def test_truncated_history_blocks(small, monkeypatch) -> None:
    _forbid_scoring(monkeypatch)
    monkeypatch.setattr(fwd, "MIN_HISTORY_AT_FREEZE", 61)
    out = _build(_warmup() + _cohort_games(), FIRST_TIP + timedelta(days=40))
    assert out["status"] == "BLOCKED_HISTORY_TRUNCATED"
    _assert_counts_only(out)


def test_code_drift_blocks_without_figures(small, monkeypatch) -> None:
    monkeypatch.setattr(fwd, "canary_ok", lambda: False)
    out = _build(_warmup() + _cohort_games(), FIRST_TIP + timedelta(days=40))
    assert out["status"] == "BLOCKED_CODE_DRIFT"
    _assert_counts_only(out)


def test_read_takes_the_first_n_games(small) -> None:
    games = _warmup() + _cohort_games(20)
    as_of = FIRST_TIP + timedelta(days=40)
    out = _build(games, as_of)
    assert out["status"] == "READ" and out["sample_games"] == 16 and out["statistics"]["n"] == 16
    assert (out["sample_first_date"], out["sample_last_date"]) == ("2026-12-04", "2026-12-19")
    assert out["history_reproduces_study_holdout"] is False
    # Results after the sample, and a hole after it, change nothing.
    after = {f"c{i:02d}" for i in range(16, 20)}
    later = [replace(g, home_score=70, away_score=140) if g.event_id in after else g for g in games]
    hole = _listing(_game("after", FIRST_TIP + timedelta(days=25), 0, 1))
    again = _build(later, as_of, listed=[*(_listing(g) for g in later), hole])
    assert again["statistics"] == out["statistics"]
    everything = fwd.predictions(games, "2026-12-19")
    rows = [everything[f"c{i:02d}"] for i in range(16)]
    assert out["statistics"] == fwd.statistics(rows)
    assert out["verdict"] == fwd.verdict(out["statistics"])


def test_statistics_are_candidate_minus_champion(monkeypatch) -> None:
    monkeypatch.setattr(fwd, "DRAWS", 200)
    rows = [{"date": f"d{i}", "outcome": 1, "v5": 0.4, "c0": 0.8} for i in range(6)]
    got = fwd.statistics(rows)
    assert got["log_loss"]["diff"] == pytest.approx(-0.693147, abs=1e-6)
    assert got["log_loss"]["diff_high"] == pytest.approx(got["log_loss"]["diff"])
    assert got["brier"]["diff"] == pytest.approx(0.04 - 0.36)
    assert (got["winner_correct"]["v5"], got["winner_correct"]["c0"]) == (0.0, 1.0)
    assert fwd.verdict(got) == "C0_BETTER"


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [(-0.02, -0.001, "C0_BETTER"), (0.001, 0.02, "C0_WORSE"), (-0.01, 0.0, "NOT_CONFIRMED")],
)
def test_verdict(low, high, expected) -> None:
    assert fwd.verdict({"log_loss": {"diff_low": low, "diff_high": high}}) == expected


def test_end_date_read_and_its_minimum(small, monkeypatch) -> None:
    monkeypatch.setattr(fwd, "N_GAMES", 100)
    games = _warmup() + _cohort_games(8)
    before = _build(games, fwd.LAST_TIP + timedelta(hours=71))
    assert before["status"] == "COLLECTING"
    read = _build(games, fwd.LAST_TIP + fwd.SCORE_WAIT)
    assert read["status"] == "READ" and read["sample_games"] == 8 and "statistics" in read
    monkeypatch.setattr(fwd, "MIN_GAMES_AT_END", 9)
    monkeypatch.setattr(fwd, "predictions", lambda *_a: pytest.fail("scored an insufficient sample"))
    thin = _build(games, fwd.LAST_TIP + fwd.SCORE_WAIT)
    assert (thin["status"], thin["verdict"]) == ("READ", "INSUFFICIENT") and "statistics" not in thin


def test_scoreboard_reader(tmp_path) -> None:
    def write(day: str, events) -> None:
        (tmp_path / day).mkdir()
        (tmp_path / day / "scores_nba.json").write_text(json.dumps({"events": events}), encoding="utf-8")

    status = {"type": {"state": "post", "completed": False, "name": "STATUS_POSTPONED"}}
    write(
        "2026-12-04",
        [
            {
                "id": "1",
                "date": "2026-12-05T00:30Z",
                "season": {"slug": "regular-season", "year": 2027},
                "competitions": [{"type": {"abbreviation": "STD"}, "status": status}],
            }
        ],
    )
    write("2026-12-05", [])
    (tmp_path / "2026-12-06").mkdir()
    (tmp_path / "2026-12-06" / "scores_nba.json").write_text("{", encoding="utf-8")
    days = fwd._days(date(2026, 12, 4), date(2026, 12, 7))
    listed, missing, empty = fwd.read_scoreboards(tmp_path, days)
    assert [(e.event_id, e.off, e.season_year) for e in listed] == [("1", True, 2027)]
    assert missing == ["2026-12-06", "2026-12-07"] and empty == ["2026-12-05"]


def _live_tree(root: Path, games) -> None:
    store = root / "data" / "processed" / "nba"
    store.mkdir(parents=True, exist_ok=True)
    keys = (
        "event_id",
        "event_start_utc",
        "league",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "season_type",
        "season_year",
    )
    (store / "games.jsonl").write_text(
        "".join(json.dumps({k: getattr(g, k) for k in keys}) + "\n" for g in games), encoding="utf-8"
    )
    by_day: dict[str, list] = {d: [] for d in fwd._days(fwd.GAP_CHECK_FROM, date(2027, 1, 31))}
    for g in games:
        by_day[fwd._day(g.start)].append(
            {
                "id": g.event_id,
                "date": g.event_start_utc,
                "season": {"slug": g.season_type, "year": g.season_year},
                "competitions": [{"status": {"type": {"state": "post", "completed": True}}}],
            }
        )
    for day, events in by_day.items():
        target = root / "data" / "raw" / "nba" / day
        target.mkdir(parents=True, exist_ok=True)
        (target / "scores_nba.json").write_text(json.dumps({"events": events}), encoding="utf-8")


def test_main_needs_clean_commits_prints_counts_only_and_reads_once(
    small, monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setattr(fwd, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fwd, "RESULT", tmp_path / "result.json")
    monkeypatch.setattr(fwd, "PREREG", tmp_path / "PREREG.md")
    fwd.PREREG.write_text(fwd.spec_hash(), encoding="utf-8")
    monkeypatch.setattr(fwd, "_ever_committed", lambda _path: False)
    monkeypatch.setattr(fwd, "utc_now", lambda: datetime(2027, 1, 20, tzinfo=UTC))
    monkeypatch.setattr(fwd, "_commit_of", lambda _path: "abc")
    with pytest.raises(SystemExit, match="no NBA game history"):
        fwd.main()
    _live_tree(tmp_path, _warmup() + _cohort_games(15))
    monkeypatch.setattr(fwd, "_commit_of", lambda path: None if path == fwd.PREREG else "abc")
    with pytest.raises(SystemExit, match="nothing is scored"):
        fwd.main()
    assert capsys.readouterr().out == "" and not fwd.RESULT.exists()

    monkeypatch.setattr(fwd, "_commit_of", lambda _path: "abc")
    with monkeypatch.context() as patch:
        patch.setattr(fwd, "N_GAMES", 17)  # a constant changed after the freeze
        with pytest.raises(SystemExit, match="no longer match"):
            fwd.main()
        patch.setattr(fwd, "N_GAMES", 16)
        patch.setattr(fwd, "_ever_committed", lambda _path: True)  # read taken on another branch
        with pytest.raises(SystemExit, match="already taken"):
            fwd.main()
    assert capsys.readouterr().out == "" and not fwd.RESULT.exists()
    with monkeypatch.context() as patch:
        _forbid_scoring(patch)
        assert fwd.main() == 0
    printed = capsys.readouterr().out
    report = json.loads(printed)
    assert report["status"] == "COLLECTING" and report["games_scored"] == 15
    _assert_counts_only({k: v for k, v in report.items() if not k.endswith("_commit")})
    assert not re.search(r":\s*-?\d+\.\d", printed) and not fwd.RESULT.exists()

    _live_tree(tmp_path, _warmup() + _cohort_games(20))
    assert fwd.main() == 0
    first = fwd.RESULT.read_text(encoding="utf-8")
    assert json.loads(first)["status"] == "READ" and '"scorer_commit": "abc"' in first
    assert list(tmp_path.glob("*.tmp")) == []
    capsys.readouterr()
    _live_tree(tmp_path, _warmup() + _cohort_games(25))
    _forbid_scoring(monkeypatch)
    assert fwd.main() == 0 and capsys.readouterr().out == first
    assert fwd.RESULT.read_text(encoding="utf-8") == first
    with pytest.raises(FileExistsError):
        fwd._write_once(fwd.RESULT, "other")
