"""The sealed read, on made-up forecasts and results only. No test loads a real game."""

from __future__ import annotations

import io
import itertools
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from scripts.nba_research.pure_prob_forward import chainlog
from scripts.nba_research.pure_prob_forward import read_forward as rf
from scripts.nba_research.pure_prob_forward import run_forward as run
from scripts.nba_research.pure_prob_v1.shape import MARGINS, TOTALS, ScoreDistribution, Shape

STRAYS = rf.guard.strays
NOW = datetime(2028, 7, 1, tzinfo=UTC)
TIP = datetime(2027, 1, 5, 0, 0, tzinfo=UTC)


def _shape() -> Shape:
    return Shape(2.4, (0.0,), 0.1, 1.6, (0.0,) * 15, 2.9, (0.0,), -1.0, -2.0, -0.3, 20.0)


def _joint(margin: float, total: float) -> np.ndarray:
    one = np.ones(1)
    return ScoreDistribution(_shape(), margin * one, total * one, 4 * one, 9 * one, np.zeros((1, 1))).table(0)


# idea 2 puts its centre on the made-up results, so it beats v1; the combination is v1 again.
JOINTS = {"v1": _joint(-6.0, 205.0), "idea2": _joint(5.0, 221.0), "combined": _joint(-6.0, 205.0)}


def _game(
    event_id: str, start: datetime, season: int, kind: str, home: str, away: str, score: tuple[int, int]
) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "date": (start - timedelta(hours=5)).date().isoformat(),
        "start_utc": start.isoformat(),
        "season_year": season,
        "season_type": kind,
        "home_id": home,
        "away_id": away,
        "home_score": score[0],
        "away_score": score[1],
    }


def playoffs(season: int = 2028) -> list[dict[str, Any]]:
    """Sixteen made-up teams, fifteen series, the lower number winning each 4-0."""
    games, teams, day = [], [str(n) for n in range(1, 17)], datetime(season, 4, 20, tzinfo=UTC)
    while len(teams) > 1:
        for pair in range(len(teams) // 2):
            home, away = teams[2 * pair], teams[2 * pair + 1]
            for n in range(4):
                event = f"p{season}-{home}-{away}-{n}"
                start = day + timedelta(days=2 * n)
                games.append(_game(event, start, season, "post-season", home, away, (110, 100)))
        teams, day = teams[::2], day + timedelta(days=12)
    return games


def regular(n: int = 6) -> list[dict[str, Any]]:
    return [
        _game(f"g{i}", TIP + timedelta(days=i), 2027, "regular-season", "1", "2", (113, 108))
        for i in range(n)
    ]


class World:
    """A frozen repo, a log with saved games and the results to read them against."""

    def __init__(self, tmp: Path) -> None:
        self.root, self.data, self.copy = tmp / "root", tmp / "data", tmp / "other_drive"
        self.heads = tmp / "chain_heads.csv"
        self.repo = self.root / "snapshot"
        files = {}
        for name in rf.REQUIRED:
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
            files[name] = {"sha256": chainlog.sha256_file(path)}
        self.manifest = tmp / "FREEZE_MANIFEST.json"
        self.manifest.write_text(json.dumps({"files": files}))
        self.frozen = chainlog.sha256_file(self.manifest)
        self.results = regular() + playoffs()
        start = {"freeze_manifest_sha256": self.frozen, "in_test": True}
        chainlog.append(self.root, "start", None, start, now=TIP - timedelta(days=2))

    def save(
        self,
        game: dict[str, Any],
        *,
        lead: timedelta = timedelta(minutes=30),
        tip: datetime | None = None,
        joints: dict[str, np.ndarray] | None = None,
        blob: bytes | None = None,
    ) -> None:
        event = game["event_id"]
        tip = tip or datetime.fromisoformat(game["start_utc"])
        joints = joints or JOINTS
        folder = self.root / chainlog.GAMES / event
        folder.mkdir(parents=True)
        np.savez_compressed(
            folder / "distribution.npz",
            event_id=np.array([event]),
            model=np.array(list(joints)),
            margins=MARGINS,
            totals=TOTALS,
            joint=np.stack(list(joints.values())),
        )
        if blob is not None:
            (folder / "distribution.npz").write_bytes(blob)  # hashed as it is, so the hash is right
        meta = {"event_id": event, "freeze_manifest_sha256": self.frozen}
        (folder / "meta.json").write_text(json.dumps(meta))
        at = tip - lead
        data = {
            "tip_utc": tip.isoformat(),
            "saved_utc": at.isoformat(),
            "files_sha256": chainlog.write_sums(folder),
            "flags": ["form stale: 1 earlier games"] if event == "g1" else [],
        }
        chainlog.append(self.root, "saved", event, data, now=at)

    def note(self, kind: str, event: str, data: dict[str, Any]) -> None:
        chainlog.append(self.root, kind, event, data, now=TIP)

    def second_copy(self) -> Path:
        shutil.copytree(self.root / chainlog.GAMES, self.copy / chainlog.GAMES)
        shutil.copy(self.root / chainlog.CHAIN, self.copy / chainlog.CHAIN)
        return self.copy

    def args(self) -> dict[str, Any]:
        return {
            "manifest_sha256": self.frozen,
            "root": self.root,
            "copy": self.copy,
            "heads": self.heads,
            "data": self.data,
            "results": lambda data: self.results,
            "manifest": self.manifest,
            "repo": self.repo,
        }

    def read(self, **change: Any) -> dict[str, Any]:
        return rf.read(**self.args() | {"now": NOW} | change)


@pytest.fixture(autouse=True)
def as_snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The tests run from the working tree: stand in for the snapshot's Python and its stray check."""
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "root" / "venv"))
    monkeypatch.setattr(rf.guard, "strays", lambda modules, repo, listed: [])
    monkeypatch.setattr(rf.guard, "env_differences", lambda freeze_list: [])


@pytest.fixture
def world(tmp_path: Path) -> World:
    w = World(tmp_path)
    for game in w.results[:6]:
        w.save(game)
    return w


def _refuses(world: World, match: str | None, error: type[Exception] = rf.Refused, **change: Any) -> None:
    with pytest.raises(error, match=match):
        world.read(**change)
    assert not (world.root / rf.MARKER).exists()


def test_read_reports_and_runs_once(world: World) -> None:
    report = world.read()
    assert report["games_scored"] == 6
    assert report["flags_on_scored_games"] == {"form stale: 1 earlier games": 1}
    assert report["excluded_by_reason"] == {"NOT_IN_LOG": 60}  # the made-up playoffs were never logged
    assert [(c["ours"], c["other"]) for c in report["comparisons"]] == list(rf.COMPARISONS)
    assert [c["above_zero"] for c in report["comparisons"]] == [True, False, False]
    assert report["verdict"] == rf.CHOICE[True, False, False]
    measures = report["comparisons"][0]["measures"]
    assert {"log_likelihood", "total_mae", "margin_mae", "brier", "winner_right"} <= set(measures)
    assert measures["log_likelihood"]["games"] == 6
    saved = json.loads((world.root / rf.RESULT).read_text())
    assert saved["verdict"] == report["verdict"]
    with pytest.raises(rf.Refused, match="already made"):
        world.read()


def test_saved_lookup_matches_v1_log_pmf() -> None:
    dist = ScoreDistribution(
        _shape(), np.array([3.0]), np.array([220.0]), np.array([4.0]), np.array([9.0]), np.zeros((1, 1))
    )
    table = dist.table(0)
    # An ordinary result, a tie, a wrong parity and a margin of the right parity with no mass.
    for margin, total in ((5, 221), (-12, 198), (0, 220), (5, 220)):
        cell = table[margin + 80, total - 90]
        saved = rf.Saved(table.sum(axis=1)[None], table.sum(axis=0)[None], np.array([cell]))
        ours = saved.log_pmf(margin, total)[0]
        theirs = dist.log_pmf(np.array([margin]), np.array([total]))[0]
        assert ours == pytest.approx(theirs) if np.isfinite(theirs) else np.isneginf(ours)


def test_impossible_result_never_passes(world: World) -> None:
    broken = JOINTS["idea2"].copy()
    broken[5 + 80, 221 - 90] = 0.0
    broken /= broken.sum()
    game = _game("g9", TIP + timedelta(days=9), 2027, "regular-season", "1", "2", (113, 108))
    world.results.append(game)
    world.save(game, joints=JOINTS | {"idea2": broken})
    report = world.read()
    first = report["comparisons"][0]
    assert first["above_zero"] is False
    assert first["measures"]["impossible_results"] == {"ours": 1, "other": 0}


def test_every_pass_fail_combination_has_its_outcome() -> None:
    assert set(rf.CHOICE) == set(itertools.product((False, True), repeat=3))
    stays = "Not shown: v1 stays."
    both = "Not shown for idea 2; combination passed; the person chooses."
    # (idea 2 - v1, combination - v1, combination - idea 2)
    table = [
        ((False, False, False), stays),
        ((False, False, True), stays),
        ((False, True, False), both),
        ((False, True, True), both),
        ((True, False, False), "Take idea 2"),
        ((True, True, False), "Take idea 2"),
        ((True, False, True), "Idea 2 passed and the combination beat it but not v1: the person chooses."),
        ((True, True, True), "Prefer the combination"),
    ]
    for key, start in table:
        assert rf.CHOICE[key].startswith(start), key


@pytest.mark.parametrize("key", itertools.product((False, True), repeat=3))
def test_score_takes_the_outcome_of_its_three_tests(
    key: tuple[bool, bool, bool], monkeypatch: pytest.MonkeyPatch, world: World
) -> None:
    lows = iter(0.1 if passed else -0.1 for passed in key)
    monkeypatch.setattr(rf.evaluate, "game_rows", lambda frame, distribution: None)
    monkeypatch.setattr(rf.evaluate, "difference", lambda a, b: {"log_likelihood": {"low": next(lows)}})
    assert rf.score(None, dict.fromkeys(rf.MODELS))["verdict"] == rf.CHOICE[key]


def test_refuses_before_the_date_without_touching_anything(world: World) -> None:
    def never(data: Path) -> list[dict[str, Any]]:
        raise AssertionError("results were loaded")

    shutil.rmtree(world.root)
    _refuses(world, "sealed until", now=datetime(2028, 5, 31, tzinfo=UTC), results=never)


def test_refuses_until_the_playoffs_are_over(world: World) -> None:
    whole = world.results
    finals = whole[-1]
    # Last season's playoffs are complete; this one's Finals stop one win short.
    world.results = regular() + playoffs(2027) + [g for g in playoffs() if g != finals]
    _refuses(world, "not established as over")
    world.results = regular()
    _refuses(world, "not established as over")
    world.results = []
    _refuses(world, "not established as over")


def _change_manifest(world: World) -> None:
    world.manifest.write_text(world.manifest.read_text() + " ")


def _change_frozen_file(world: World) -> None:
    (world.repo / rf.REQUIRED[0]).write_text("edited")


def _change_log(world: World) -> None:
    log = world.root / chainlog.CHAIN
    log.write_text(log.read_text().replace('"flags":[]', '"flags":["x"]', 1))


@pytest.mark.parametrize("tamper", [_change_manifest, _change_frozen_file, _change_log])
def test_any_changed_file_stops_before_results(world: World, tamper: Any) -> None:
    def never(data: Path) -> list[dict[str, Any]]:
        raise AssertionError("results were loaded")

    tamper(world)
    _refuses(world, None, (rf.Refused, chainlog.ChainError), results=never)


def test_unscorable_games_cost_themselves_not_the_read(world: World) -> None:
    # A result past the lattice, a distribution that does not sum to 1, another lattice.
    world.results[0] |= {"home_score": 190, "away_score": 100}
    late = [
        _game(f"x{i}", TIP + timedelta(days=10 + i), 2027, "regular-season", "1", "2", (113, 108))
        for i in range(1)
    ]
    world.results += late
    world.save(late[0], joints=JOINTS | {"combined": JOINTS["combined"] * 1.001})
    report = world.read()
    assert report["games_scored"] == 5
    assert report["excluded_by_reason"] == {"BAD_DISTRIBUTION": 1, "NOT_IN_LOG": 60, "OFF_LATTICE": 1}


def test_a_baseline_that_called_the_result_impossible_is_reported(world: World) -> None:
    broken = JOINTS["v1"].copy()
    broken[5 + 80, 221 - 90] = 0.0
    broken /= broken.sum()
    game = _game("g9", TIP + timedelta(days=9), 2027, "regular-season", "1", "2", (113, 108))
    world.results.append(game)
    world.save(game, joints=JOINTS | {"v1": broken})
    first = world.read()["comparisons"][0]
    # v1's rule: its impossible game leaves the difference, and is named.
    assert first["measures"]["impossible_results"] == {"ours": 0, "other": 1}
    assert first["measures"]["log_likelihood"]["games"] == 6


def _schedule(data: Path) -> dict[str, Any]:
    """A made-up results folder for the real loader; no real game is read."""
    index = data / "research" / "nba_v10" / "games" / "scoreboard_index.jsonl"
    index.parent.mkdir(parents=True)
    row = {
        "event_id": "1", "scoreboard_date": "2028-05-01", "event_start_utc": "2028-05-02T00:00:00+00:00",
        "status": "completed", "season_type": "post-season", "season_year": 2028, "home_team_id": "1",
        "away_team_id": "2", "home_team": "A", "away_team": "B", "home_score": 101, "away_score": 99,
    }  # fmt: skip
    index.write_text(json.dumps(row) + "\n")
    (data / "historical").mkdir()
    (data / "historical" / "nba_games_all.jsonl").write_text("{}\n")
    return row


def test_real_results_and_root_are_the_ones_the_runner_uses(tmp_path: Path) -> None:
    row = _schedule(tmp_path)
    (game,) = rf.load_results(tmp_path)
    used = ("event_id", "date", "start_utc", "season_year", "season_type", "home_id", "away_id")
    assert [game[k] for k in used] == [
        "1",
        "2028-05-01",
        row["event_start_utc"],
        2028,
        "post-season",
        "1",
        "2",
    ]
    assert (game["home_score"], game["away_score"]) == (101, 99)
    assert (game["home_name"], game["away_name"]) == ("A", "B")  # what a dropped game is named by
    assert rf.default_root is run.default_root


@pytest.mark.parametrize("name", rf.RESULT_FILES)
@pytest.mark.parametrize("state", ["absent", "empty"])
def test_missing_results_data_has_its_own_refusal(world: World, name: str, state: str) -> None:
    _schedule(world.data)
    (world.data / name).unlink() if state == "absent" else (world.data / name).write_text("")
    _refuses(world, "results data is missing or empty", results=rf.load_results)


def test_exclusions_are_counted_by_reason(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.results = regular(8) + playoffs()
    g = w.results
    w.save(g[0])
    w.save(g[1])
    # Saved after the recorded start: the earlier of the saved tip and the final start counts.
    w.save(g[2], tip=datetime.fromisoformat(g[2]["start_utc"]) + timedelta(hours=1))
    g[2]["start_utc"] = (datetime.fromisoformat(g[2]["start_utc"]) - timedelta(hours=1)).isoformat()
    w.save(g[3], tip=datetime.fromisoformat(g[3]["start_utc"]) - timedelta(hours=7))
    w.note("excluded", "g4", {"reason": "MISSED_WINDOW"})
    w.note("seen", "g5", {"tip_utc": g[5]["start_utc"], "date_et": g[5]["date"]})
    w.save(g[6], joints={k: v for k, v in JOINTS.items() if k != "combined"})
    w.note("seen", "cancelled", {"tip_utc": (TIP + timedelta(days=3)).isoformat()})
    report = w.read()
    assert report["games_scored"] == 2
    assert report["excluded_by_reason"] == {
        "MISSED_WINDOW": 1,
        "MODEL_MISSING": 1,
        "NOT_IN_LOG": 61,
        "NO_FINAL_RESULT": 1,
        "SAVED_AFTER_TIP": 1,
        "SEEN_NEVER_SAVED": 1,
        "TIP_MOVED": 1,
    }


def test_games_before_the_first_sealed_forecast_are_not_test_games(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.save(w.results[2])
    report = w.read()
    assert report["games_scored"] == 1
    assert report["excluded_by_reason"] == {"NOT_IN_LOG": 63}  # g3..g5 and the playoffs, not g0 or g1


def test_command_line_has_no_override() -> None:
    options = {s for a in rf.parser()._actions for s in a.option_strings}
    assert options == {
        "-h", "--help", "--manifest-sha256", "--results-data", "--missing", "--list-missing", "--copy", "--heads",
    }  # fmt: skip
    assert rf.NOT_BEFORE == datetime(2028, 6, 1, tzinfo=UTC)


def test_two_final_lines_for_one_game_stop_the_read(world: World) -> None:
    world.note("excluded", "g0", {"reason": "CANCELLED"})
    _refuses(world, "more than one final line")


def test_manifest_must_list_the_scoring_code(world: World) -> None:
    listed = json.loads(world.manifest.read_text())["files"]
    del listed[rf.REQUIRED[-1]]
    world.manifest.write_text(json.dumps({"files": listed}))
    _refuses(world, "does not list", manifest_sha256=chainlog.sha256_file(world.manifest))


def test_halted_or_dry_run_logs_are_not_read(world: World, tmp_path: Path) -> None:
    (world.root / "HALT.txt").write_text("changed")
    _refuses(world, "halted")
    (world.root / "HALT.txt").unlink()
    (world.root / chainlog.CHAIN).unlink()
    start = {"freeze_manifest_sha256": world.frozen, "in_test": False}
    chainlog.append(world.root, "start", None, start, now=TIP)
    _refuses(world, "dry run")


class _Forecaster:
    """Stands for candidates.py: writes INTERFACE.md's joint file."""

    def build(self, date_et: str) -> dict[str, Any]:
        return {"history_sha256": {}}

    def load(self, date_et: str, built: Any) -> None:
        return None

    def forecast(self, game: run.Game, history: None) -> run.Made:
        each = pd.DataFrame({"model": list(rf.MODELS)})

        def write_joint(path: Path) -> dict[str, str]:
            np.savez_compressed(
                path,
                event_id=np.array([game.event_id]),
                model=np.array(rf.MODELS),
                margins=MARGINS,
                totals=TOTALS,
                joint=np.stack([JOINTS[name] for name in rf.MODELS]),
            )
            return {}

        return run.Made(each, each, each, write_joint, flags=["form stale: 1 earlier games"])


def test_reads_what_the_runner_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tmp_path)
    (w.root / chainlog.CHAIN).unlink()
    monkeypatch.setattr(run, "REPO", w.repo)
    frozen = tmp_path / "FROZEN.json"
    frozen.write_text("{}")
    now = [TIP - timedelta(days=1)]

    def clock() -> datetime:
        now[0] += timedelta(seconds=1)
        return now[0]

    run.start(w.root, frozen, w.manifest, approved_by="test", in_test=True, copy=w.copy, clock=clock)
    game = w.results[0]
    slate = [run.Game(game["event_id"], game["date"], datetime.fromisoformat(game["start_utc"]))]
    args = (w.root, frozen, w.manifest, _Forecaster(), lambda d: [g for g in slate if g.date_et == d])
    now[0] = TIP - timedelta(hours=9)
    run.morning_pass(*args, clock=clock)
    now[0] = TIP - timedelta(minutes=40)
    run.tip_pass(*args, clock=clock)
    run.record_pass(w.root, "tip", now[0], 0, w.heads)
    _damage(w.root, game["event_id"])  # only the runner's own second copy can supply it now
    assert rf.logged_copy(w.root) == w.copy
    report = w.read(copy=rf.logged_copy(w.root))
    assert report["games_scored"] == 1
    assert report["chain_heads"] == {
        "file_found": True,
        "log_lines_after_last_head": 0,
        "rows_before_log_start": 0,
        "unreadable_rows": 0,
    }
    assert report["flags_on_scored_games"] == {"form stale: 1 earlier games": 1}
    assert report["comparisons"][0]["above_zero"] is True


def _stops_after_marker(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    def crash(*args: Any) -> None:
        raise MemoryError

    with monkeypatch.context() as patch:
        patch.setattr(rf, "score", crash)
        with pytest.raises(MemoryError):
            world.read()
    assert (world.root / rf.MARKER).exists()
    assert not (world.root / rf.RESULT).exists()


def test_a_read_that_stopped_after_its_marker_resumes(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    _stops_after_marker(world, monkeypatch)
    later = NOW + timedelta(days=1)
    report = world.read(now=later)
    assert (report["utc"], report["resumed_utc"]) == (NOW.isoformat(), later.isoformat())
    assert report["games_scored"] == 6


def test_an_unwritten_result_file_leaves_nothing_and_resumes(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = rf.os.link

    def full(source: Path, target: Path) -> None:
        if Path(target).name == rf.RESULT:
            raise OSError("disk full")
        link(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(rf.os, "link", full)
        with pytest.raises(OSError, match="disk full"):
            world.read()
    assert not (world.root / rf.RESULT).exists()
    assert world.read()["games_scored"] == 6


def _other_result(world: World) -> None:
    world.results[0] |= {"home_score": 120}


def _longer_log(world: World) -> None:
    world.note("versions", "", {"python": "x"})


def _listed_game(world: World) -> None:
    world.results.pop(0)


@pytest.mark.parametrize("change", [_other_result, _longer_log, _listed_game])
def test_no_resume_on_other_inputs(world: World, monkeypatch: pytest.MonkeyPatch, change: Any) -> None:
    _stops_after_marker(world, monkeypatch)
    change(world)
    extra = {"missing": _missing(world, {"g0": "lost"})} if change is _listed_game else {}
    with pytest.raises(rf.Refused, match="cannot resume"):
        world.read(**extra)


def test_a_resume_reports_changes_in_never_saved_games(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.note("excluded", "x1", {"reason": "MODEL_NO_CALL"})
    _stops_after_marker(world, monkeypatch)
    for event in ("x1", "x2"):  # the feed gains a result for one logged game and one the log never saw
        start = TIP + timedelta(days=8)
        world.results.append(_game(event, start, 2027, "regular-season", "1", "2", (101, 99)))
    report = world.read()
    assert report["games_scored"] == 6
    assert report["unsaved_drops_changed"] == {
        "x1": {"marker": "NO_FINAL_RESULT", "now": "MODEL_NO_CALL"},
        "x2": {"marker": None, "now": "NOT_IN_LOG"},
    }
    assert report["dropped_games"]["x2"] == "NOT_IN_LOG"


def test_no_resume_when_a_saved_game_is_now_dropped(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    _stops_after_marker(world, monkeypatch)
    moved = datetime.fromisoformat(world.results[0]["start_utc"]) + timedelta(hours=7)
    world.results[0] |= {"start_utc": moved.isoformat()}
    with pytest.raises(rf.Refused, match="cannot resume.*'dropped_games'"):
        world.read()


def test_an_unreadable_marker_is_not_resumed(world: World) -> None:
    (world.root / rf.MARKER).write_text("")
    with pytest.raises(rf.Refused, match="marker is unreadable"):
        world.read()


def _without_key() -> bytes:
    out = io.BytesIO()
    np.savez(out, model=np.array(rf.MODELS))
    return out.getvalue()


@pytest.mark.parametrize("blob", [b"", b"PK\x03\x04 cut short", _without_key()], ids=["eof", "zip", "key"])
def test_an_unreadable_distribution_costs_only_its_game(world: World, blob: bytes) -> None:
    game = _game("g9", TIP + timedelta(days=9), 2027, "regular-season", "1", "2", (113, 108))
    world.results.append(game)
    world.save(game, blob=blob)
    report = world.read()
    assert report["games_scored"] == 6
    assert report["excluded_by_reason"]["BAD_DISTRIBUTION"] == 1


def _has_git(world: World, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    (world.repo / ".git").mkdir()
    return {}


def _outside_root(world: World, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    elsewhere = world.data.parent / "elsewhere"
    shutil.copytree(world.repo, elsewhere)
    return {"repo": elsewhere}


def _other_python(world: World, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    return {}


def _other_packages(world: World, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(rf.guard, "env_differences", lambda freeze_list: ["numpy"])
    return {}


def _no_package_list(world: World, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    def unreadable(freeze_list: Path) -> list[str]:
        raise FileNotFoundError(freeze_list)

    monkeypatch.setattr(rf.guard, "env_differences", unreadable)
    return {}


def _stray_code(world: World, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(rf.guard, "strays", STRAYS)  # the real one: this process runs the working tree
    return {}


@pytest.mark.parametrize(
    ("break_it", "match"),
    [
        (_has_git, "frozen snapshot"),
        (_outside_root, "frozen snapshot"),
        (_other_python, "own Python"),
        (_stray_code, "outside the frozen copy"),
        (_other_packages, "packages differ"),
        (_no_package_list, "package list is unreadable"),
    ],
)
def test_only_the_snapshot_may_read(
    world: World, monkeypatch: pytest.MonkeyPatch, break_it: Any, match: str
) -> None:
    _refuses(world, match, **break_it(world, monkeypatch))


def test_reading_loads_no_project_code_the_freeze_did_not_see(tmp_path: Path) -> None:
    """The freeze lists what importing the reader loads; a later import would fail the stray check."""
    _schedule(tmp_path)
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from scripts.nba_research.pure_prob_forward import read_forward as rf\n"
        "seen = set(sys.modules)\n"
        "rf.load_results(Path(sys.argv[1]))\n"
        "rf.default_root()\n"
        "print([m for m in set(sys.modules) - seen if m.split('.')[0] in ('scripts', 'model_prediction')])\n"
    )
    env = os.environ | {"MODEL_PREDICTION_RUNTIME_ROOT": str(tmp_path)}
    done = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        cwd=rf.REPO, env=env, capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert done.stdout.strip() == "[]"


def _damage(base: Path, event: str) -> None:
    (base / chainlog.GAMES / event / "distribution.npz").write_bytes(b"flipped")


def test_a_damaged_save_is_read_from_its_second_copy(world: World) -> None:
    world.second_copy()
    _damage(world.root, "g0")
    shutil.rmtree(world.root / chainlog.GAMES / "g1")
    report = world.read()
    assert report["games_scored"] == 6
    assert report["damaged_saves"] == []


def test_a_game_with_both_copies_damaged_is_dropped_and_named(world: World) -> None:
    copies = world.second_copy()
    _damage(world.root, "g0")
    _damage(copies, "g0")
    world.results[0] |= {"home_name": "A", "away_name": "B"}
    report = world.read()
    assert report["games_scored"] == 5
    assert all(c["measures"]["log_likelihood"]["games"] == 5 for c in report["comparisons"])
    assert report["excluded_by_reason"]["DAMAGED_SAVE"] == 1
    tip = world.results[0]["start_utc"]
    assert report["damaged_saves"] == [{"event_id": "g0", "tip_utc": tip, "home_name": "A", "away_name": "B"}]


@pytest.mark.parametrize("damage", ["broken", "cut", "gone"])
def test_the_second_copy_of_the_log_is_used(world: World, damage: str) -> None:
    world.second_copy()
    log = world.root / chainlog.CHAIN
    if damage == "broken":
        _change_log(world)
    elif damage == "cut":
        log.write_bytes(b"".join(log.read_bytes().splitlines(keepends=True)[:-1]))
    else:
        log.unlink()
    assert world.read()["games_scored"] == 6


def test_both_copies_of_the_log_broken_refuses(world: World) -> None:
    copies = world.second_copy()
    _change_log(world)
    (copies / chainlog.CHAIN).write_text("{}\n")
    _refuses(world, "both copies of the log")


def _missing(world: World, listed: dict[str, str]) -> Path:
    path = world.data.parent / "missing.json"
    path.write_text(json.dumps(listed))
    return path


@pytest.mark.parametrize("gap", ["absent", "tie"])
def test_a_results_gap_refuses_before_the_marker(world: World, gap: str) -> None:
    if gap == "absent":
        world.results.pop(0)
    else:
        world.results[0] |= {"home_score": 100, "away_score": 100}
    _refuses(world, "1 saved games have no final result.*g0")
    path = _missing(world, {"g0": "never played"})
    report = world.read(missing=path)
    assert report["games_scored"] == 5
    assert report["listed_without_result"] == {"g0": "never played"}
    assert report["missing_list_sha256"] == chainlog.sha256_file(path)


@pytest.mark.parametrize(
    ("listed", "match"),
    [
        ({"g0": "x", "g1": "it went badly"}, "not a saved game without a result"),
        ({"g0": " "}, "not a readable list"),
        (["g0"], "not a readable list"),
    ],
)
def test_the_missing_list_cannot_drop_a_game_with_a_result(world: World, listed: Any, match: str) -> None:
    world.results.pop(0)
    _refuses(world, match, missing=_missing(world, listed))


def test_list_missing_shows_ids_and_no_figure(world: World) -> None:
    gone = world.results.pop(0)
    report = rf.list_missing(**world.args())
    assert report == {
        "saved_games": 6,
        "without_result": [{"event_id": "g0", "tip_utc": gone["start_utc"]}],
        "damaged_saves": [],
        "chain_heads": {
            "file_found": False,
            "log_lines_after_last_head": 7,
            "rows_before_log_start": 0,
            "unreadable_rows": 0,
        },
        "log_copy": {"used": "root", "lines": {"root": 7, "copy": None}, "problems": ["copy: no log"]},
    }
    assert not (world.root / rf.MARKER).exists()


def test_backward_clock_steps_are_reported_and_exclude_nothing(world: World) -> None:
    chainlog.append(world.root, "versions", None, {}, now=TIP - timedelta(days=1))
    report = world.read()
    assert report["games_scored"] == 6
    (step,) = report["clock_steps_back"]
    assert step["log_line"] == 7
    assert step["seconds"] > 0


def _row(length: int, head: str, at: datetime = TIP) -> str:
    return f"{at.isoformat()},tip,0,{head},{length},0\n"


def _record_heads(world: World, *lines: int, extra: str = "") -> None:
    records = chainlog.verify(world.root)
    text = "utc,pass,exit,chain_head,chain_length,saved_rows\n"
    for n in lines:
        text += _row(n, records[n - 1]["hash"])
    world.heads.write_text(text + extra)


def _cut_last_line(base: Path) -> None:
    log = base / chainlog.CHAIN
    log.write_bytes(b"".join(log.read_bytes().splitlines(keepends=True)[:-1]))


def test_lines_cut_from_the_end_of_the_log_refuse(world: World) -> None:
    _record_heads(world, 3, 7)
    _cut_last_line(world.root)
    _refuses(world, "heads file is ahead of the log")


def test_the_second_copy_supplies_cut_lines(world: World) -> None:
    _record_heads(world, 7)
    world.second_copy()
    _cut_last_line(world.root)
    assert world.read()["games_scored"] == 6


def test_a_rewritten_line_refuses(world: World) -> None:
    _record_heads(world, extra=_row(3, "0" * 64))
    _refuses(world, "heads file is ahead of the log")


@pytest.mark.parametrize(("lines", "behind"), [(None, 7), ((3,), 4), ((3, 7), 0)])
def test_a_missing_or_lagging_heads_file_is_only_reported(
    world: World, lines: tuple[int, ...] | None, behind: int
) -> None:
    if lines:
        # The runner's mark for a broken log, a spoiled and an unfinished row.
        extra = f"{TIP.isoformat()},tip,1,broken,,\nspoiled\n"
        _record_heads(world, *lines, extra=extra + f"{TIP.isoformat()},tip,0,abc,9")
    report = world.read()
    assert report["games_scored"] == 6
    assert report["chain_heads"] == {
        "file_found": lines is not None,
        "log_lines_after_last_head": behind,
        "rows_before_log_start": 0,
        "unreadable_rows": 1 if lines else 0,
    }


def test_a_broken_log_leaves_the_usual_place_for_the_copy(world: World) -> None:
    _change_log(world)
    assert rf.logged_copy(world.root) == chainlog.copy_root(world.root, world.root) == chainlog.COPY_ROOT


@pytest.mark.parametrize("when", ["damaged", "restored"])
def test_no_resume_when_the_games_read_would_differ(
    world: World, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    copies = world.second_copy()
    _damage(copies, "g0")
    kept = (world.root / chainlog.GAMES / "g0" / "distribution.npz").read_bytes()
    if when == "restored":
        _damage(world.root, "g0")
    _stops_after_marker(world, monkeypatch)
    if when == "restored":
        (world.root / chainlog.GAMES / "g0" / "distribution.npz").write_bytes(kept)
    else:
        _damage(world.root, "g0")
    with pytest.raises(rf.Refused, match="cannot resume"):
        world.read()


def _locked(monkeypatch: pytest.MonkeyPatch, *paths: Path) -> None:
    """Those files, or any file under those folders, are held by something else."""
    real_bytes, real_text = Path.read_bytes, Path.read_text

    def held(path: Path) -> None:
        if any(path == p or p in path.parents for p in paths):
            raise PermissionError(f"held: {path}")

    def read_bytes(self: Path) -> bytes:
        held(self)
        return real_bytes(self)

    def read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        held(self)
        return real_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(Path, "read_text", read_text)


@pytest.mark.parametrize("name", ["distribution.npz", "SHA256SUMS", "meta.json"])
def test_a_save_that_cannot_be_opened_refuses(
    world: World, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    _locked(monkeypatch, world.root / chainlog.GAMES / "g0" / name)
    _refuses(world, "g0 cannot be opened")


def test_a_held_save_with_a_sound_second_copy_is_read(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.second_copy()
    _locked(monkeypatch, world.root / chainlog.GAMES / "g0")
    assert world.read()["games_scored"] == 6


def test_a_damaged_save_with_no_copy_folder_refuses(world: World) -> None:
    _damage(world.root, "g0")
    _refuses(world, "second copy's folder is absent", copy=world.copy.parent / "not_there")


@pytest.mark.parametrize("base", ["root", "copy"])
def test_a_log_that_cannot_be_opened_refuses(
    world: World, monkeypatch: pytest.MonkeyPatch, base: str
) -> None:
    world.second_copy()
    _locked(monkeypatch, getattr(world, base) / chainlog.CHAIN)
    _refuses(world, "cannot be opened")


def test_two_sound_logs_that_disagree_refuse(world: World) -> None:
    copies = world.second_copy()
    chainlog.append(world.root, "versions", None, {"a": 1}, now=TIP)
    chainlog.append(copies, "versions", None, {"a": 2}, now=TIP)
    _refuses(world, "disagree")


@pytest.mark.parametrize(
    ("damage", "used", "problem"),
    [("cut", "copy", "root: 1 lines short"), ("broken", "copy", "root: log chain broken")],
)
def test_the_report_names_the_log_copy_used(world: World, damage: str, used: str, problem: str) -> None:
    world.second_copy()
    _cut_last_line(world.root) if damage == "cut" else _change_log(world)
    report = world.read()
    assert report["log_copy"]["used"] == used
    assert report["log_copy"]["lines"] == {"root": 6 if damage == "cut" else None, "copy": 7}
    assert report["log_copy"]["problems"][0].startswith(problem)


def test_an_older_head_of_this_log_is_counted(world: World) -> None:
    head = chainlog.verify(world.root)[2]["hash"]  # a clock that stepped back, not another log
    _record_heads(world, 7, extra=_row(3, head, TIP - timedelta(days=9)))
    assert world.read()["chain_heads"]["rows_before_log_start"] == 1


@pytest.mark.parametrize("length", [1, 40])
def test_heads_of_an_earlier_log_refuse(world: World, length: int) -> None:
    _record_heads(world, 7, extra=_row(length, "0" * 64, TIP - timedelta(days=9)))
    _refuses(world, "another log before")


def test_the_marker_records_what_was_read(world: World) -> None:
    world.second_copy()
    _damage(world.root, "g0")
    _damage(world.copy, "g0")
    report = world.read()
    marker = json.loads((world.root / rf.MARKER).read_text())
    assert marker["scored_games"] == ["g1", "g2", "g3", "g4", "g5"]
    assert marker["dropped_games"]["g0"] == "DAMAGED_SAVE"
    assert len(marker["dropped_games"]) == report["games_excluded"]
    assert len(marker["scored_files_sha256"]) == 64


@pytest.mark.parametrize(
    "row",
    ["2027-01-05T00:00:00,tip,0," + "0" * 64 + ",3,0", "2027-01-05T00:00:00+00:00,tip,0,abc,9"],
    ids=["no-zone", "cut-length"],
)
def test_a_heads_row_the_runner_would_skip_is_skipped(world: World, row: str) -> None:
    _record_heads(world, 7, extra=row + "\n")
    assert world.read()["chain_heads"]["unreadable_rows"] == 1


@pytest.mark.parametrize("error", [NotImplementedError, OSError, RuntimeError])
def test_any_parse_failure_costs_only_its_game(
    world: World, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    real = np.load
    loads = []

    def load(*args: Any, **kwargs: Any) -> Any:
        loads.append(1)
        if len(loads) == 1:
            raise error("corrupt header")
        return real(*args, **kwargs)

    monkeypatch.setattr(rf.np, "load", load)
    report = world.read()
    assert report["excluded_by_reason"]["BAD_DISTRIBUTION"] == 1
    assert report["games_scored"] == 5
