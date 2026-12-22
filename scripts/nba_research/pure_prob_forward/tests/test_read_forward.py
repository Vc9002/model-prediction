"""The sealed read, on made-up forecasts and results only. No test loads a real game."""

from __future__ import annotations

import itertools
import json
import shutil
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
        self.repo, self.root, self.out = tmp / "repo", tmp / "root", tmp / "out"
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

    def read(self, **change: Any) -> dict[str, Any]:
        args: dict[str, Any] = {
            "manifest_sha256": self.frozen,
            "now": NOW,
            "root": self.root,
            "results": lambda: self.results,
            "manifest": self.manifest,
            "repo": self.repo,
            "out": self.out,
        }
        return rf.read(**args | change)


@pytest.fixture
def world(tmp_path: Path) -> World:
    w = World(tmp_path)
    for game in w.results[:6]:
        w.save(game)
    return w


def _refuses(world: World, match: str | None, error: type[Exception] = rf.Refused, **change: Any) -> None:
    with pytest.raises(error, match=match):
        world.read(**change)
    assert not (world.out / rf.MARKER).exists()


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
    saved = json.loads((world.out / rf.RESULT).read_text())
    assert saved["verdict"] == report["verdict"]
    with pytest.raises(rf.Refused, match="already started"):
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
    def never() -> list[dict[str, Any]]:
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


def _change_saved_file(world: World) -> None:
    (world.root / chainlog.GAMES / "g0" / "meta.json").write_text("{}")


@pytest.mark.parametrize("tamper", [_change_manifest, _change_frozen_file, _change_log, _change_saved_file])
def test_any_changed_file_stops_before_results(world: World, tamper: Any) -> None:
    def never() -> list[dict[str, Any]]:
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


def test_real_results_and_root_are_the_ones_the_runner_uses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A made-up schedule file through the real loader; no real game is read."""
    from scripts.nba_research.pure_prob_v1 import inputs

    index = tmp_path / "research" / "nba_v10" / "games" / "scoreboard_index.jsonl"
    index.parent.mkdir(parents=True)
    row = {
        "event_id": "1", "scoreboard_date": "2028-05-01", "event_start_utc": "2028-05-02T00:00:00+00:00",
        "status": "completed", "season_type": "post-season", "season_year": 2028, "home_team_id": "1",
        "away_team_id": "2", "home_team": "A", "away_team": "B", "home_score": 101, "away_score": 99,
    }  # fmt: skip
    index.write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(inputs, "DATA", tmp_path)
    (game,) = rf.load_results()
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
    assert rf.default_root is run.default_root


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
    assert options == {"-h", "--help", "--manifest-sha256"}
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
    dry = tmp_path / "dry"
    start = {"freeze_manifest_sha256": world.frozen, "in_test": False}
    chainlog.append(dry, "start", None, start, now=TIP)
    _refuses(world, "dry run", root=dry)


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
    shutil.rmtree(w.root)
    monkeypatch.setattr(run, "REPO", w.repo)
    frozen = tmp_path / "FROZEN.json"
    frozen.write_text("{}")
    now = [TIP - timedelta(days=1)]

    def clock() -> datetime:
        now[0] += timedelta(seconds=1)
        return now[0]

    run.start(w.root, frozen, w.manifest, approved_by="test", in_test=True, clock=clock)
    game = w.results[0]
    slate = [run.Game(game["event_id"], game["date"], datetime.fromisoformat(game["start_utc"]))]
    args = (w.root, frozen, w.manifest, _Forecaster(), lambda d: [g for g in slate if g.date_et == d])
    now[0] = TIP - timedelta(hours=9)
    run.morning_pass(*args, clock=clock)
    now[0] = TIP - timedelta(minutes=40)
    run.tip_pass(*args, clock=clock)
    report = w.read()
    assert report["games_scored"] == 1
    assert report["flags_on_scored_games"] == {"form stale: 1 earlier games": 1}
    assert report["comparisons"][0]["above_zero"] is True
