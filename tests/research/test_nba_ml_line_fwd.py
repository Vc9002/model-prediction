"""Scorer of the draft NBA line-moneyline forward test: capture window, reference row, counts, one read.

Every game, capture and ledger row here is synthetic, and every guard runs on a temporary git repository.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
import sealed_repo_261204 as sr

from model_prediction.features.base import GameRecord

REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "nba_ml_line_fwd_report", REPO / "scripts" / "nba_research" / "ml_line_fwd" / "report.py"
)
rep = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = rep
_SPEC.loader.exec_module(rep)

TIP = datetime(2026, 12, 10, 0, tzinfo=UTC)
AFTER = datetime(2027, 5, 3, 12, tzinfo=UTC)


def _game(event_id: str = "g1", tip: datetime = TIP) -> rep.Game:
    return rep.Game(tip, event_id, rep.fwd._day(tip), True)


def _capture(minutes: float, line: float = 3.0, *, event_id: str = "g1", tip: datetime = TIP, start=None):
    return rep.ConsensusCapture(
        event_id, "spread", tip - timedelta(minutes=minutes), start or tip, line, 0.5, 3
    )


@pytest.mark.parametrize(("minutes", "used"), [(151, False), (150, True), (60, True), (59, False)])
def test_decision_window_is_inclusive_at_both_ends(minutes, used):
    mean, reason = rep.decision_mean({("g1", "spread"): [_capture(minutes)]}, _game())
    assert (mean == pytest.approx(3.0)) if used else (mean is None and reason == "NO_CAPTURE_IN_WINDOW")


def test_latest_capture_in_window_wins_whatever_the_file_order():
    found = [_capture(70, 5.0), _capture(10, 9.0), _capture(120, 1.0)]
    assert rep.decision_mean({("g1", "spread"): found}, _game())[0] == pytest.approx(5.0)
    other = [_capture(70, start=TIP + timedelta(days=2))]
    assert rep.decision_mean({("g1", "spread"): other}, _game())[1] == "CAPTURES_FOR_ANOTHER_START"


def _row(pick_id: str, created: str, **over):
    return {
        "pick_id": pick_id,
        "event_id": "g1",
        "model_artifact_hash": rep.CHAMPION_HASH,
        "event_start_utc": TIP.isoformat(),
        "created_at_utc": created,
        "selection": "away",
        "of_record": 1,
        "flagged_backfill": 0,
        "has_probability": 1,
        "model_probability": 0.4,
        **over,
    }


def test_reference_is_the_last_row_before_tip_on_parsed_times():
    rows = [
        _row("early", "2026-12-09T10:00:00Z"),
        _row("final", "2026-12-09T18:30:00-0500"),  # 23:30Z, though it sorts first as text
        _row("late", "2026-12-10T00:00:00Z"),
    ]
    row, reason = rep.reference_rows(rows, [_game()])["g1"]
    assert reason is None and row["pick_id"] == "final"
    assert rep.home_probability(row) == pytest.approx(0.6)
    other = rows + [_row("newest", "2026-12-09T23:59:00Z", model_artifact_hash="x")]
    assert rep.reference_rows(other, [_game()])["g1"] == (None, "ROW_FROM_ANOTHER_ARTIFACT")


@pytest.mark.parametrize(
    ("created", "over", "reason"),
    [
        ("2026-12-09T23:59:59Z", {}, "ROW_FROM_BACKFILL"),  # forecast --force: one second before the start
        ("2026-12-09T23:59:59.400000Z", {}, "ROW_FROM_BACKFILL"),
        ("2026-12-09T23:00:00Z", {"flagged_backfill": 1}, "ROW_FROM_BACKFILL"),
        ("2026-12-09T23:00:00Z", {"of_record": 0}, "ROW_WITHDRAWN"),
        ("2026-12-09T23:59:58Z", {}, None),
    ],
)
def test_an_unusable_latest_row_is_replayed_not_replaced_by_an_earlier_one(created, over, reason):
    rows = [_row("genuine", "2026-12-09T10:00:00Z"), _row("latest", created, **over)]
    row, why = rep.reference_rows(rows, [_game()])["g1"]
    assert why == reason and (row is None if reason else row["pick_id"] == "latest")


@pytest.mark.parametrize(
    ("brier", "log_loss", "want"),
    [
        ((-0.01, -0.001), (-0.02, -0.001), "PASS"),
        ((-0.01, 0.001), (-0.02, -0.001), "NOT_CONFIRMED"),
        ((0.0, 0.01), (-0.02, -0.001), "FAIL"),
        ((-0.01, -0.001), (0.001, 0.02), "FAIL"),
    ],
)
def test_verdict(brier, log_loss, want):
    difference = {
        name: {"delta": delta, "ci95": [delta - 0.01, upper]}
        for name, (delta, upper) in (("brier", brier), ("log_loss", log_loss))
    }
    assert rep.verdict(difference) == want


def test_canary_holds():
    assert rep.canary_ok()


# --------------------------------------------------------------------------- synthetic world
def _games() -> list[GameRecord]:
    """Two games a day: forty warm-up days, the rehearsal window and ten cohort days."""
    out = []
    days = [date(2026, 3, 1) + timedelta(days=i) for i in range(40)]  # the replay needs history
    days += [date(2026, 11, 21) + timedelta(days=i) for i in range(3)]
    days += [date(2026, 12, 6) + timedelta(days=i) for i in range(10)]
    for n, day in enumerate(days):
        for k in range(2):
            home_wins = (n + k) % 3 != 0
            out.append(
                GameRecord(
                    event_id=f"s{n:02d}{k}",
                    event_start_utc=datetime(day.year, day.month, day.day, 23, tzinfo=UTC).isoformat(),
                    league="NBA",
                    away_team=f"T{2 * k}",
                    home_team=f"T{2 * k + 1}",
                    away_score=100 if home_wins else 110,
                    home_score=110 if home_wins else 100,
                    season_type="regular-season",
                    season_year=2027 if day.month >= 11 else 2026,
                )
            )
    return out


def _world(
    root: Path, games: list[GameRecord], *, captures: bool = True, served: list[GameRecord] | None = None
) -> tuple[Path, Path]:
    data, runtime = root / "data", root / "runtime"
    by_day: dict[str, list[GameRecord]] = {}
    for game in games:
        by_day.setdefault(rep.fwd._day(game.start), []).append(game)
    for day in rep.fwd._days(rep.fwd.GAP_CHECK_FROM, date(2027, 4, 12)):
        events = [
            {
                "id": g.event_id,
                "date": g.event_start_utc,
                "season": {"slug": "regular-season", "year": 2027},
                "competitions": [{"type": {"abbreviation": "STD"}}],
            }
            for g in by_day.get(day, [])
        ]
        sr.write(data, f"raw/nba/{day}/scores_nba.json", json.dumps({"events": events}))
    for day, found in by_day.items():
        records = [
            {
                "event_id": g.event_id,
                "observed_at_utc": (g.start - timedelta(minutes=75)).isoformat(),
                "event_start_utc": g.event_start_utc,
                "consensus": {"spread": {"home_line": 4.5 - 3.0 * i - int(day[-1]), "away": 0.5, "home": 0.5}},
            }
            for i, g in enumerate(found)
        ]
        if captures:
            sr.write(runtime, f"odds/nba/{day}/espn_odds.jsonl", "".join(json.dumps(r) + "\n" for r in records))
    if not captures:
        sr.write(runtime, "odds/nba/2026-12-04/espn_odds.jsonl", "")
    (runtime / "ledgers").mkdir(parents=True)
    connection = sqlite3.connect(runtime / "ledgers" / "ledgers.db")
    connection.execute(
        "create table ledger_records (pick_id, ledger_tier, event_id, model_id, market_type, model_artifact_hash,"
        " event_start_utc, created_at_utc, selection, model_probability, status, decision_payload_json)"
    )
    connection.executemany(
        "insert into ledger_records values (?, 'flat', ?, ?, 'moneyline', ?, ?, ?, 'home', 0.55, 'settled', '{}')",
        [
            (f"p{g.event_id}", g.event_id, rep.CHAMPION, rep.CHAMPION_HASH, g.event_start_utc,
             (g.start - timedelta(hours=5)).isoformat())
            for g in (games[::2] if served is None else served)
        ],
    )  # fmt: skip
    connection.commit()
    connection.close()
    return data, runtime


@contextmanager
def _on(day: str):
    """Date the commits made inside the block at noon ET of ``day``."""
    with pytest.MonkeyPatch.context() as env:
        env.setenv("GIT_COMMITTER_DATE", f"{day}T12:00:00-05:00")
        yield


def _approval(repo: Path, approved_on: str) -> str:
    payload = {
        "status": "APPROVED",
        "approved_by": "test",
        "approved_on": approved_on,
        "spec_hash": rep.spec_hash(),
        "spec_sha256": rep.file_digest(repo / rep.SPEC_REL),
    }
    return json.dumps(payload)


def _approve(repo: Path, approved_on: str, *, committed_on: str | None = None) -> None:
    with _on(committed_on or approved_on):
        sr.commit(repo, rep.APPROVAL_REL, _approval(repo, approved_on))


def _repo(
    root: Path, *, approve: bool = True, prerequisites: bool = True, approved_on: str = "2026-12-04"
) -> Path:
    repo = sr.make_repo(root, [rep.SCRIPT_REL, rep.GUARD_REL])
    sr.commit(repo, rep.SPEC_REL, f"draft {rep.spec_hash()}\n")
    if approve:
        _approve(repo, approved_on)
    if prerequisites:
        for rel in rep.PREREQUISITES.values():
            sr.commit(repo, rel, '{"status": "READ"}')
    return repo


@pytest.fixture
def small(monkeypatch):
    """Gates and history sized to the synthetic world. Patched before the spec is written and hashed."""
    monkeypatch.setattr(rep, "MIN_GAMES", 10)
    monkeypatch.setattr(rep, "MIN_DATES", 5)
    monkeypatch.setattr(rep.fwd, "MIN_HISTORY_AT_FREEZE", 0)
    games = _games()
    monkeypatch.setattr(rep, "load_games", lambda _root: games)
    return games


def _must_not_run(*_args, **_kwargs):
    raise AssertionError("counts mode reached a probability or a final")


def test_counts_never_loads_finals_or_prices_anything(tmp_path, monkeypatch):
    data, runtime = _world(tmp_path, _games())
    repo = _repo(tmp_path / "repo", approve=False, prerequisites=False)
    for name in ("load_games", "candidate_probability", "home_probability", "home_wins", "replay_v5", "score"):
        monkeypatch.setattr(rep, name, _must_not_run)
    out = rep.counts(repo, data, runtime, AFTER)
    assert out["population_games"] == 20 and out["games_with_decision_capture"] == 20
    assert out["reference_from_served_row"] + out["reference_needs_replay"]["NO_PRE_TIP_ROW"] == 20
    assert out["approval"].startswith("no approval file") and not out["read_taken"]
    assert sr.markers(repo) == []


@pytest.mark.parametrize(
    ("repo_args", "allow", "now", "message"),
    [
        ({}, False, AFTER, "--allow-outcomes"),
        ({"approve": False}, True, AFTER, "not approved"),
        ({}, True, datetime(2027, 5, 2, 3, 59, tzinfo=UTC), "the read opens"),
        ({"prerequisites": False}, True, AFTER, "log_odds_test"),
    ],
)
def test_read_refuses(tmp_path, small, repo_args, allow, now, message):
    data, runtime = _world(tmp_path, small)
    repo = _repo(tmp_path / "repo", **repo_args)
    with pytest.raises(SystemExit, match=message):
        rep.read(repo, data, runtime, now, allow_outcomes=allow)
    assert sr.markers(repo) == [] and not (repo / rep.READ_LOG_REL).exists()


def test_read_refuses_a_changed_spec_a_linked_worktree_and_a_side_branch_result(tmp_path, small):
    data, runtime = _world(tmp_path, small)
    repo = _repo(tmp_path / "repo")
    linked = sr.linked_worktree(repo, tmp_path / "linked")
    with pytest.raises(SystemExit, match="linked worktree"):
        rep.read(linked, data, runtime, AFTER, allow_outcomes=True)
    sr.commit(repo, rep.SPEC_REL, f"edited {rep.spec_hash()}\n")
    with pytest.raises(SystemExit, match="does not approve this spec"):
        rep.read(repo, data, runtime, AFTER, allow_outcomes=True)
    sr.commit_on_side_branch(repo, rep.RESULT_REL, "{}")
    with pytest.raises(SystemExit, match="already committed"):
        rep.read(repo, data, runtime, AFTER, allow_outcomes=True)
    assert sr.markers(repo) == []


def test_read_once(tmp_path, small):
    data, runtime = _world(tmp_path, small)
    repo = _repo(tmp_path / "repo")
    out = rep.read(repo, data, runtime, AFTER, allow_outcomes=True)
    assert out["verdict"] in {"PASS", "FAIL", "NOT_CONFIRMED"}
    assert out["statistics"]["n"] == 20 and out["rehearsal"] == {"games": 6, "reproduces_study_window": False}
    assert out["descriptive"]["served_reference_only"]["n"] + out["descriptive"]["replayed_reference_only"]["n"] == 20
    assert sr.markers(repo) == [f"{rep.NAME}.json"]
    (repo / rep.RESULT_REL).unlink()
    (repo / rep.READ_LOG_REL).unlink()
    with pytest.raises(SystemExit, match="read once"):
        rep.read(repo, data, runtime, AFTER, allow_outcomes=True)


def test_insufficient_spends_the_read_without_using_a_cohort_outcome(tmp_path, small, monkeypatch):
    data, runtime = _world(tmp_path, small)
    monkeypatch.setattr(rep, "MIN_GAMES", 21)
    repo = _repo(tmp_path / "repo")
    scored: list[str] = []
    real = rep.home_wins
    monkeypatch.setattr(rep, "home_wins", lambda g, s: scored.extend(x.day for x in s) or real(g, s))
    out = rep.read(repo, data, runtime, AFTER, allow_outcomes=True)
    assert out["verdict"] == "INSUFFICIENT" and "statistics" not in out
    assert max(scored) <= rep.REHEARSAL_DAYS[1]
    assert sr.markers(repo) == [f"{rep.NAME}.json"]


def test_a_missing_final_refuses_before_the_marker(tmp_path, small, monkeypatch):
    data, runtime = _world(tmp_path, small)
    monkeypatch.setattr(rep, "load_games", lambda _root: small[:-1])
    repo = _repo(tmp_path / "repo")
    with pytest.raises(SystemExit, match="missing_final_dates"):
        rep.read(repo, data, runtime, AFTER, allow_outcomes=True)
    assert sr.markers(repo) == []


def test_a_one_game_replayed_part_is_scored(tmp_path, small):
    data, runtime = _world(tmp_path, small, served=small[:-1])
    out = rep.read(_repo(tmp_path / "repo"), data, runtime, AFTER, allow_outcomes=True)
    assert out["descriptive"]["replayed_reference_only"]["n"] == 1
    assert out["descriptive"]["served_reference_only"]["n"] == 19


def test_the_last_population_date_needs_its_scoreboard(tmp_path, small):
    data, runtime = _world(tmp_path, small)
    (data / "raw" / "nba" / "2027-04-12" / "scores_nba.json").unlink()
    repo = _repo(tmp_path / "repo")
    with pytest.raises(SystemExit, match="2027-04-12"):
        rep.read(repo, data, runtime, AFTER, allow_outcomes=True)
    assert sr.markers(repo) == []


def test_backfilled_and_withdrawn_ledger_rows_are_counted_apart(tmp_path, small):
    data, runtime = _world(tmp_path, small)
    served = [g for g in small[::2] if rep.fwd._day(g.start) >= rep.FIRST_DAY_FLOOR]
    forced = (served[0].start - timedelta(seconds=1)).isoformat()
    changes = [
        ("created_at_utc", forced),
        ("decision_payload_json", '{"is_backfill": "True"}'),
        ("decision_payload_json", '{"is_backfill": true}'),
        ("decision_payload_json", '{"record_source": "manual_backfill"}'),
        ("status", "removed"),
        ("status", "archived"),
        ("status", "superseded"),
        ("decision_payload_json", '{"is_backfill": "False", "record_source": "live_forecast"}'),
    ]
    connection = sqlite3.connect(runtime / "ledgers" / "ledgers.db")
    for game, (column, value) in zip(served, changes, strict=False):
        connection.execute(f"update ledger_records set {column} = ? where event_id = ?", (value, game.event_id))
    connection.commit()
    connection.close()
    want = {"NO_PRE_TIP_ROW": 10, "ROW_FROM_BACKFILL": 4, "ROW_WITHDRAWN": 2}
    repo = _repo(tmp_path / "repo")
    assert rep.counts(repo, data, runtime, AFTER)["reference_needs_replay"] == want
    out = rep.read(repo, data, runtime, AFTER, allow_outcomes=True)
    assert out["counts"]["reference_needs_replay"] == want
    assert out["descriptive"]["replayed_reference_only"]["n"] == 16
    assert out["warnings"][0].startswith("CHECK BY HAND") and "2027-04-12" in out["warnings"][0]


def test_re_approval_moves_the_cohort_start(tmp_path):
    repo = _repo(tmp_path / "repo", prerequisites=False, approved_on="2026-12-10")
    assert rep.approval(repo) == ("2026-12-11", "approved")
    sr.commit(repo, rep.SPEC_REL, f"amended {rep.spec_hash()}\n")
    assert rep.approval(repo)[0] is None  # the old approval does not cover the amended rules
    _approve(repo, "2027-01-15")
    assert rep.approval(repo) == ("2027-01-16", "approved")


def test_the_same_approval_committed_later_elsewhere_does_not_move_the_start(tmp_path):
    repo = _repo(tmp_path / "repo", prerequisites=False, approved_on="2026-12-10")
    text = (repo / rep.APPROVAL_REL).read_text(encoding="utf-8")
    home = sr.git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    sr.git(repo, "checkout", "-q", "-b", "side", "HEAD~1")
    with _on("2027-01-15"):  # what a cherry-pick, rebase or squash elsewhere leaves behind
        sr.commit(repo, rep.APPROVAL_REL, text)
    sr.git(repo, "checkout", "-q", home)
    assert rep.approval(repo) == ("2026-12-11", "approved")


def test_approved_on_must_match_the_first_commit_git_can_reach(tmp_path):
    repo = _repo(tmp_path / "repo", approve=False, prerequisites=False)
    _approve(repo, "2026-12-09", committed_on="2026-12-10")
    first, note = rep.approval(repo)
    assert first is None and "approved_on is 2026-12-09" in note
    _approve(repo, "2026-12-12")
    assert rep.approval(repo) == ("2026-12-13", "approved")
    with _on("2027-01-15"):  # rewriting the approval commit leaves only the later date reachable
        sr.git(repo, "commit", "-q", "--amend", "--no-edit", "--no-verify")
    first, note = rep.approval(repo)
    assert first is None and "dated 2027-01-15" in note


def test_an_approval_made_in_a_merge_resolution_is_dated_by_the_merge(tmp_path):
    repo = _repo(tmp_path / "repo", approve=False, prerequisites=False)
    sr.commit_on_side_branch(repo, "side.txt", "side\n")
    sr.commit(repo, "home.txt", "home\n")
    sr.git(repo, "merge", "--no-ff", "--no-commit", "side")
    sr.write(repo, rep.APPROVAL_REL, _approval(repo, "2026-12-10"))
    sr.git(repo, "add", "--", rep.APPROVAL_REL)
    with _on("2026-12-10"):
        sr.git(repo, "commit", "-q", "--no-verify", "-m", "merge")
    assert rep.approval(repo) == ("2026-12-11", "approved")


@pytest.mark.parametrize("approved_on", ["2026-12-02", "2026-12-04"])
def test_the_cohort_never_starts_before_the_floor(tmp_path, approved_on):
    repo = _repo(tmp_path / "repo", prerequisites=False, approved_on=approved_on)
    assert rep.approval(repo) == (rep.FIRST_DAY_FLOOR, "approved")


@pytest.mark.parametrize("start", ["", None])
def test_a_latest_row_without_a_start_refuses_with_a_message(start):
    rows = [_row("bad", "2026-12-09T10:00:00Z", event_start_utc=start)]
    with pytest.raises(SystemExit, match="ledger row bad has no usable event_start_utc"):
        rep.reference_rows(rows, [_game()])


def test_main_refuses_chosen_paths_for_the_read():
    with pytest.raises(SystemExit, match="no path or date"):
        rep.main(["read", "--allow-outcomes", "--since", "2026-11-21"])


def test_draft_spec_carries_the_scorer_hash_and_is_marked_pending():
    text = (REPO / rep.SPEC_REL).read_text(encoding="utf-8")
    assert rep.spec_hash() in text and "PENDING OPERATOR APPROVAL" in text
