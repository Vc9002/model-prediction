"""The one NCAAB spread re-read: it refuses early, twice, unpinned or incomplete, and logs before scoring.

Run alone (module names are local to scripts/ncaab_research/focus_261127):
    pytest tests/research/test_ncaab_spread_reread_261204.py -o addopts='' -q
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
F = REPO / "scripts" / "ncaab_research" / "focus_261127"
if str(F) not in sys.path:
    sys.path.insert(0, str(F))

import spread_reread as sr


def clean_git(args: list[str]) -> str | None:
    if args[0] == "rev-parse":
        return "abc123"
    if args[0] == "ls-files":
        return "tracked"
    return ""


@pytest.fixture
def out(monkeypatch, tmp_path):
    # the paths are named to git relative to the repo, so they stay inside it, in a directory that never exists
    base = sr.c.REPO / "outputs" / "ncaab" / "no_such_dir_spread_reread"
    monkeypatch.setattr(sr, "OUT", base)
    monkeypatch.setattr(sr, "READ_LOG", base / "read_log.jsonl")
    monkeypatch.setattr(sr, "RESULT", base / "result.json")
    return tmp_path


def refused(**kwargs) -> bool:
    try:
        sr.guard(**kwargs)
    except SystemExit:
        return True
    return False


def test_git_calls_drop_inherited_location_variables(monkeypatch) -> None:
    seen: list = []

    def run(cmd, **kwargs):
        seen.append(kwargs.get("env"))
        return subprocess.CompletedProcess(cmd, 0, "abc123\n", "")

    monkeypatch.setenv("GIT_DIR", "elsewhere")
    monkeypatch.setenv("GIT_INDEX_FILE", "elsewhere-index")
    monkeypatch.setattr(subprocess, "run", run)  # no git is run
    assert sr._git(["rev-parse", "HEAD"]) == "abc123"
    assert len(seen) == 1 and seen[0] is not None
    assert not {"GIT_DIR", "GIT_INDEX_FILE"} & set(seen[0])


def test_refuses_before_the_read_date_and_opens_on_it(out) -> None:
    assert refused(today="2026-12-07", git=clean_git)
    assert sr.guard(today="2026-12-08", git=clean_git) == "abc123"


def test_refuses_a_second_read(out, monkeypatch) -> None:
    log = out / "read_log.jsonl"
    log.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(sr, "READ_LOG", log)
    assert refused(today="2026-12-09", git=clean_git)


@pytest.mark.parametrize("name", ["read_log.jsonl", "result.json"])
def test_refuses_a_read_committed_on_another_branch(out, name) -> None:
    def git(args):
        return "abc" if args[0] == "log" and args[-1].endswith(name) else clean_git(args)

    assert refused(today="2026-12-09", git=git)


@pytest.mark.parametrize("failing", ["log", "ls-files", "status", "rev-parse"])
def test_refuses_when_git_cannot_answer(out, failing) -> None:
    assert refused(today="2026-12-09", git=lambda a: None if a[0] == failing else clean_git(a))


def test_refuses_any_uncommitted_pinned_path(out) -> None:
    seen: list[list[str]] = []

    def git(args):
        seen.append(args)
        return " M src/model_prediction/x.py" if args[0] == "status" else clean_git(args)

    assert refused(today="2026-12-09", git=git)
    status = next(a for a in seen if a[0] == "status")
    assert {"scripts/ncaab_research", "src/model_prediction", sr.DOC_REL} <= set(status)


def test_the_committed_spec_and_ridge_artifact_pass_their_pins() -> None:
    assert sr.check_model() == sr.model.spec_sha()


def acc(days=10, low=0.01, high=0.2, brier=0.001):
    return {
        "same_games": {"d_mae": {"n_days": days, "ci95": [low, high]}, "d_brier": {"n": 9, "point": brier}}
    }


def test_verdict_follows_the_registered_rule() -> None:
    assert sr.verdict(acc(days=9)) == "INSUFFICIENT"
    assert sr.verdict({}) == "INSUFFICIENT"
    assert sr.verdict(acc()) == "RESEARCH_MORE_ACCURATE"
    assert sr.verdict(acc(brier=-0.001)) == "NOT_DISTINGUISHABLE"
    assert sr.verdict(acc(low=-0.01)) == "NOT_DISTINGUISHABLE"
    assert sr.verdict(acc(low=-0.3, high=-0.1)) == "SERVED_MORE_ACCURATE"


LATER = datetime(2026, 12, 8, 18, tzinfo=UTC)


def served(per_day: int, days=("2026-11-28", "2026-11-29")) -> pd.DataFrame:
    rows = [
        {
            "game_day": day,
            "espn_event_id": f"{day}-{i}",
            "pick_id": f"{day}-{i}",
            "event_start_utc": f"{day}T23:00:00+00:00",
        }
        for day in days
        for i in range(per_day)
    ]
    return pd.DataFrame(rows)


def boxes(rows: pd.DataFrame, skip=(), not_d1=()):
    return {e: {"d1": e not in not_d1} for e in rows["espn_event_id"] if e not in skip}


def test_non_division_one_games_are_left_out_and_counted() -> None:
    rows = served(50)
    d, counts = sr.cohort(rows, boxes(rows, skip=["2026-11-28-0"], not_d1=["2026-11-29-0"]), LATER)
    assert (counts["served"], counts["lost"], counts["not_d1"], len(d)) == (100, 1, 1, 98)
    assert not {"2026-11-28-0", "2026-11-29-0"} & set(d["pick_id"])
    sr.check_complete(counts)


@pytest.mark.parametrize(
    "per_day, lost",
    [
        (50, [f"2026-11-29-{i}" for i in range(50)]),  # a whole date not downloaded
        (8, [f"2026-11-29-{i}" for i in range(3)]),  # a date partly downloaded
        (50, [f"2026-11-{d}-{i}" for d in (28, 29) for i in range(2)]),  # a steady loss over 3%
        (1, ["2026-11-29-0"]),  # a one-game date with nothing
    ],
)
def test_missing_boxes_refuse_before_anything_is_spent(per_day, lost) -> None:
    rows = served(per_day)
    _, counts = sr.cohort(rows, boxes(rows, skip=lost), LATER)
    with pytest.raises(SystemExit):
        sr.check_complete(counts)


def test_a_lost_game_that_tipped_recently_means_wait() -> None:
    rows = served(50)
    tip = datetime(2026, 11, 29, 23, tzinfo=UTC)
    _, soon = sr.cohort(rows, boxes(rows, skip=["2026-11-29-0"]), tip + timedelta(hours=6))
    with pytest.raises(SystemExit):
        sr.check_complete(soon)
    _, later = sr.cohort(rows, boxes(rows, skip=["2026-11-29-0"]), tip + timedelta(hours=20))
    sr.check_complete(later)


def ids(team: int, player: int):
    return ({str(i) for i in range(team)}, {str(i) for i in range(player)})


def test_a_history_with_missing_player_boxes_refuses() -> None:
    assert sr.check_player_boxes({"a": ids(200, 200), "b": ids(100, 99)}) == 1
    for broken in ({"a": ids(200, 200), "b": ids(8, 5)}, {"a": ids(100, 98)}, {}):
        with pytest.raises(SystemExit):
            sr.check_player_boxes(broken)


@pytest.mark.parametrize("column", ["p_r", "actual_margin"])
def test_a_window_date_that_cannot_be_paired_refuses(column) -> None:
    d = fabricated_rows()
    sr.check_dates(d)
    d.loc[d["game_day"] == "2026-12-02", column] = np.nan
    with pytest.raises(SystemExit):
        sr.check_dates(d)


def ledger_row(pick, event, day, created_hour=15, margin=3.0):
    return {
        "pick_id": pick, "event_id": event, "model_id": "ncaab-spread-v7", "market_type": "spread",
        "selection": "home", "line": -2.5, "f_expected_margin": margin, "f_margin_scale": 11.0,
        "home_team": "H", "away_team": "A", "event_start_utc": f"{day}T23:00:00+00:00",
        "created_at_utc": f"{day}T{created_hour}:00:00+00:00",
    }  # fmt: skip


def test_the_population_is_one_earliest_row_per_game_inside_the_window(monkeypatch) -> None:
    rows = [
        ledger_row("early_day", "e0", "2026-11-27"),  # already compared: outside the window
        ledger_row("first", "e1", "2026-11-28", 15),
        ledger_row("later", "e1", "2026-11-28", 18),
        ledger_row("same_game_new_id", "e1b", "2026-11-28", 17),
        ledger_row("other", "e2", "2026-11-29"),
    ]
    espn = {"e1": "900", "e1b": "900", "e2": "901", "e0": "899"}

    def map_espn(keys, _schedule):
        for k in keys:
            k.update(espn_event_id=espn[k["event_id"]], espn_neutral=False)

    monkeypatch.setattr(sr.fullcohort, "load_rows", lambda db: (rows, set()))
    monkeypatch.setattr(sr.frame, "schedule_for", lambda days: {d: [] for d in days})
    monkeypatch.setattr(sr.c.fw, "map_espn", map_espn)
    monkeypatch.setattr(sr.frame, "features", lambda g, day: g[["pick_id"]].assign(rated=True))
    monkeypatch.setattr(sr.model, "predict_frame", lambda d: pd.DataFrame({"mu_r": d["mu"] + 1, "p_r": 0.6}))
    got, set_aside = sr.served_rows(sr.FIRST_DAY, sr.LAST_DAY)
    assert sorted(got["pick_id"]) == ["first", "other"]
    assert got["p_r"].notna().all() and got["p_served"].between(0, 1).all()
    assert set_aside["earliest_rows"] == 4


def test_no_rows_at_all_refuses() -> None:
    with pytest.raises(SystemExit):
        sr.check_complete({"served": 0, "lost": 0, "by_date": {}})
    with pytest.raises(SystemExit):
        sr.check_finals(pd.DataFrame({"game_day": [], "actual_margin": []}))


def test_a_zero_score_source_is_not_a_final() -> None:
    empty = {"a": 0.0, "b": 0.0}
    finals = {"1": {"pbox": empty, "box": {"a": 70.0, "b": 60.0}}, "2": {"pbox": empty}}
    assert sr.real_finals(finals) == {"1": {"box": {"a": 70.0, "b": 60.0}}, "2": {}}


def scored(n=100):
    return pd.DataFrame({"game_day": ["2026-11-28", "2026-11-29"] * (n // 2), "actual_margin": 3.0})


def test_a_few_unscored_games_are_counted_but_a_missed_backfill_refuses() -> None:
    d = scored()
    d.loc[:2, "actual_margin"] = np.nan
    assert sr.check_finals(d) == 3
    d.loc[:3, "actual_margin"] = np.nan
    with pytest.raises(SystemExit):
        sr.check_finals(d)
    whole_day = scored(200)
    whole_day.loc[whole_day["game_day"] == "2026-11-29", "actual_margin"] = np.nan
    with pytest.raises(SystemExit):
        sr.check_finals(whole_day)


def fabricated_rows() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for day in sr.frame.day_list(sr.FIRST_DAY, sr.LAST_DAY):
        for _ in range(8):
            actual = float(rng.normal(0, 11))
            rows.append(
                {"market_type": "spread", "game_day": day, "mu": actual + 6.0, "mu_r": actual + 0.5,
                 "p_served": 0.5, "p_r": 0.9 if actual > 0 else 0.1, "line_home": 0.0, "actual_margin": actual}
            )  # fmt: skip
    return pd.DataFrame(rows)


@pytest.fixture
def wired(monkeypatch, tmp_path):
    """``read`` with everything before scoring stubbed, writing under a temp directory."""
    monkeypatch.setattr(sr, "guard", lambda today: "abc123")
    monkeypatch.setattr(sr, "check_model", lambda: "sha")
    monkeypatch.setattr(sr, "prepare", lambda first, last: (fabricated_rows(), {"served": 80}))
    monkeypatch.setattr(sr, "joined", lambda rows: rows)
    monkeypatch.setattr(sr, "OUT", tmp_path / "read")
    monkeypatch.setattr(sr, "READ_LOG", tmp_path / "read" / "read_log.jsonl")
    monkeypatch.setattr(sr, "RESULT", tmp_path / "read" / "result.json")


def test_a_full_read_scores_only_served_against_research_and_writes_once(wired) -> None:
    result = sr.read()
    assert result["verdict"] == "RESEARCH_MORE_ACCURATE"
    text = sr.RESULT.read_text(encoding="utf-8")
    assert set(json.loads(text)["accuracy"]) == {"games_with_final", "dates", "served_all", "same_games"}
    assert "v10" not in text
    with pytest.raises(FileExistsError):
        sr.read()


def test_a_crash_while_scoring_still_spends_the_read(wired, monkeypatch) -> None:
    def boom(*_args):
        raise RuntimeError("scoring failed")

    monkeypatch.setattr(sr.fullcohort, "acc_block", boom)
    with pytest.raises(RuntimeError):
        sr.read()
    assert sr.READ_LOG.exists()


def test_an_incomplete_download_leaves_no_read_log(wired, monkeypatch) -> None:
    def incomplete(*_args):
        raise SystemExit("boxes missing")

    monkeypatch.setattr(sr, "prepare", incomplete)
    with pytest.raises(SystemExit):
        sr.read()
    assert not sr.READ_LOG.exists()


def player_box(event, fga=60, detail="Final"):
    totals = {
        "points": 70 if fga else 0,
        "fga": fga,
        "fgm": 0,
        "fg3m": 0,
        "fg3a": 0,
        "ftm": 0,
        "fta": 0,
        "reb": 0,
    }
    side = {"team_id": "1", "team_name": "T", "totals": totals}
    return {
        "event_id": event, "status_detail": detail, "home": side, "away": side, "season_year": 2027,
        "event_start_utc": "2026-11-28T23:00:00+00:00",
    }  # fmt: skip


def test_an_empty_player_box_is_neither_present_nor_part_of_the_history(monkeypatch, tmp_path) -> None:
    for base, records in {
        "team": [{"event_id": e, "status": "completed"} for e in ("1", "2")],
        "player": [player_box("1"), player_box("2", fga=0)],
    }.items():
        folder = tmp_path / base / "2026-11-28"
        folder.mkdir(parents=True)
        for record in records:
            (folder / f"{record['event_id']}.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(sr.c.fw, "SERVING_BOXES", tmp_path / "team")
    monkeypatch.setattr(sr.c.fw, "SERVING_PBOXES", tmp_path / "player")
    assert sr.box_ids("2026-11-28") == {"2026-11-28": ({"1", "2"}, {"1"})}

    loader = sr.c.fw.event_from_player_box
    with sr.empty_boxes_left_out():
        assert sr.c.fw.event_from_player_box(player_box("1"), {})["eid"] == "1"
        assert sr.c.fw.event_from_player_box(player_box("2", fga=0), {}) is None
    assert sr.c.fw.event_from_player_box is loader
    assert loader(player_box("2", fga=0), {}) is not None  # the shared loader itself is unchanged
