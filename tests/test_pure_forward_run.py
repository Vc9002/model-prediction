"""Save, timing and log rules of the pure-model forward runner, on made-up games and a stub model."""

from __future__ import annotations

import importlib
import json
import sys
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.nba_research.pure_prob_forward import chainlog, guard
from scripts.nba_research.pure_prob_forward import run_forward as rf

TIP = datetime(2027, 1, 5, 0, 30, tzinfo=UTC)  # 19:30 ET on the 4th


@pytest.fixture
def lock_module(monkeypatch):
    """The model's code is hash-locked and imports the Windows file lock, which CI's Linux lacks. An empty
    stand-in lets it import there; anything that really tried to take a lock would still fail."""
    try:
        importlib.import_module("msvcrt")
    except ModuleNotFoundError:
        monkeypatch.setitem(sys.modules, "msvcrt", ModuleType("msvcrt"))


class Clock:
    """Advances on every read, as a real one does between two captures."""

    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        self.now += timedelta(milliseconds=10)
        return self.now


class Stub:
    def __init__(self, clock: Clock, takes: timedelta = timedelta(seconds=5)) -> None:
        self.clock, self.takes, self.calls = clock, takes, 0
        self.flags = ["no injury report: made up"]

    def build(self, date_et: str) -> dict[str, str]:
        return {"history_sha256": date_et}

    def load(self, date_et: str, built: dict[str, str]) -> dict[str, str]:
        return built

    def forecast(self, game: rf.Game, history: dict[str, str]) -> rf.Made:
        self.calls += 1
        self.clock.now += self.takes

        def table(**columns) -> pd.DataFrame:
            return pd.DataFrame([{"model": m, **columns} for m in rf.MODELS])

        def write_joint(path) -> dict[str, str]:
            np.savez_compressed(path, joint=np.full((3, 3, 2), 1 / 6))
            return {"joint": "made-up"}

        return rf.Made(
            rows=table(event_id=game.event_id, home_score=0, away_score=0),
            forms=table(games=1),
            forecasts=table(margin_centre=1.0, total_centre=220.0),
            write_joint=write_joint,
            flags=list(self.flags),
        )


def games(tip: datetime = TIP, **kwargs: str) -> list[rf.Game]:
    return [rf.Game("401", "2027-01-04", tip, **kwargs)]


class Test:
    def __init__(self, tmp_path, start_at: datetime) -> None:
        self.root = tmp_path / "root"
        self.copy = tmp_path / "root_copy"
        self.freeze = tmp_path / "FROZEN.json"
        self.freeze.write_text("{}")
        self.frozen = tmp_path / "scorer.py"
        self.frozen.write_text("v1")
        self.manifest = tmp_path / "FREEZE_MANIFEST.json"
        facts = {"sha256": chainlog.sha256_file(self.frozen)}
        self.manifest.write_text(json.dumps({"files": {self.frozen.as_posix(): facts}}))
        self.clock = Clock(start_at)
        self.stub = Stub(self.clock)
        self.slate = games()
        rf.GUARDED = (self.frozen.as_posix(),)
        rf.start(self.root, self.freeze, self.manifest, approved_by="test", in_test=False, clock=self.clock)

    def schedule(self, date_et: str) -> list[rf.Game]:
        return [g for g in self.slate if g.date_et == date_et]

    def morning(self) -> None:
        rf.morning_pass(self.root, self.freeze, self.manifest, self.stub, self.schedule, clock=self.clock)

    def tip(self, at: datetime) -> None:
        self.clock.now = at
        rf.tip_pass(self.root, self.freeze, self.manifest, self.stub, self.schedule, clock=self.clock)

    def kinds(self) -> list[str]:
        return [r["kind"] for r in chainlog.verify(self.root)]


Test.__test__ = False  # a fixture class, not a test class


@pytest.fixture(autouse=True)
def guarded(monkeypatch):
    monkeypatch.setattr(rf, "GUARDED", rf.GUARDED)  # restored after each test


@pytest.fixture
def run(tmp_path) -> Test:
    test = Test(tmp_path, TIP - timedelta(hours=9))
    test.morning()
    return test


def test_saved_once_without_scores(run):
    run.tip(TIP - timedelta(minutes=40))
    run.tip(TIP - timedelta(minutes=30))
    assert run.stub.calls == 1
    assert run.kinds().count("saved") == 1
    saved = rf.read_state(chainlog.verify(run.root)).saved["401"]
    folder = chainlog.verify_game(run.root, saved)
    assert list(pd.read_csv(folder / "rows.csv").columns) == ["model", "event_id"]  # no score columns
    counts = rf.status(run.root)
    assert counts["games_saved"] == 1 and counts["flags"] == {"no injury report": 1}


def test_second_save_refused(run):
    run.tip(TIP - timedelta(minutes=40))
    before = (run.root / "games" / "401" / "meta.json").read_bytes()
    made = run.stub.forecast(run.slate[0], {})
    with pytest.raises(rf.AlreadySaved):
        rf.save_game(run.root, run.copy, run.slate[0], made, freeze_sha256="x", clock=run.clock)
    assert (run.root / "games" / "401" / "meta.json").read_bytes() == before


def test_late_save_refused(run):
    run.stub.takes = timedelta(minutes=10)  # the forecast finishes after tip
    run.tip(TIP - timedelta(minutes=6))
    assert not list((run.root / "games").iterdir())
    assert rf.status(run.root)["games_excluded"] == {"TIP_PASSED_AT_SAVE": 1}
    run.slate = games(TIP + timedelta(hours=1))  # a new window, without turning the clock back
    run.tip(TIP + timedelta(minutes=10))  # an excluded game is never tried again
    assert run.stub.calls == 1


@pytest.mark.parametrize("lead", [timedelta(minutes=61), timedelta(minutes=4), timedelta(minutes=-1)])
def test_outside_the_window_nothing_is_saved_then_the_game_is_missed(run, lead):
    run.tip(TIP - lead)
    assert run.stub.calls == 0
    run.tip(TIP + rf.FINAL_AFTER + timedelta(minutes=1))
    assert rf.status(run.root)["games_excluded"] == {"MISSED_WINDOW": 1}


def test_tip_moved_before_the_save(run):
    run.slate = games(TIP + timedelta(hours=1))
    run.tip(TIP - timedelta(minutes=30))  # 90 minutes from the new tip
    assert run.stub.calls == 0
    run.tip(TIP + timedelta(minutes=30))
    assert "tip_changed" in run.kinds()
    saved = rf.read_state(chainlog.verify(run.root)).saved["401"]
    assert saved["data"]["tip_utc"] == (TIP + timedelta(hours=1)).isoformat()


def test_tip_moved_after_the_save_keeps_the_first_save(run):
    run.tip(TIP - timedelta(minutes=40))
    run.slate = games(TIP + timedelta(hours=2))
    run.tip(TIP + timedelta(hours=1, minutes=30))
    assert run.stub.calls == 1
    assert run.kinds().count("saved") == 1 and "tip_changed" in run.kinds()


def test_postponed_game_is_not_forecast(run):
    run.slate = games(state="post", status="STATUS_POSTPONED")
    run.tip(TIP - timedelta(minutes=30))
    run.tip(TIP + rf.FINAL_AFTER + timedelta(minutes=1))
    assert run.stub.calls == 0
    assert rf.status(run.root)["games_excluded"] == {"CANCELLED": 1}


def test_a_failed_forecast_is_retried_inside_the_window(run, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(run.stub, "forecast", lambda game, history: 1 / 0)
        run.tip(TIP - timedelta(minutes=50))
    run.tip(TIP - timedelta(minutes=40))
    counts = rf.status(run.root)
    assert counts["games_saved"] == 1 and counts["failed_attempts"] == {"ERROR_ZeroDivisionError": 1}


def test_no_morning_state_never_builds_in_the_window(tmp_path):
    run = Test(tmp_path, TIP - timedelta(hours=9))
    run.tip(TIP - timedelta(minutes=30))
    assert run.stub.calls == 0
    assert rf.status(run.root)["failed_attempts"] == {"NO_MORNING_STATE": 1}


def test_crash_between_rename_and_log_excludes_the_game(run, monkeypatch):
    real = chainlog.append

    def crash(root, kind, event_id, data, *, now):
        if kind == "saved":
            raise KeyboardInterrupt
        return real(root, kind, event_id, data, now=now)

    with monkeypatch.context() as patch:
        patch.setattr(chainlog, "append", crash)
        with pytest.raises(KeyboardInterrupt):
            run.tip(TIP - timedelta(minutes=40))
    run.tip(TIP - timedelta(minutes=30))
    assert run.stub.calls == 1
    assert rf.status(run.root)["games_excluded"] == {"INTERRUPTED_SAVE": 1}


def test_a_cut_off_last_line_is_dropped_not_a_break(run):
    with open(run.root / chainlog.CHAIN, "ab") as handle:
        handle.write(b'{"seq": 99, "ki')
    run.tip(TIP - timedelta(minutes=40))
    assert run.kinds()[-1] == "saved"


@pytest.mark.parametrize("damage", ["edit", "remove"])
def test_broken_chain_found(run, damage):
    run.tip(TIP - timedelta(minutes=40))
    path = run.root / chainlog.CHAIN
    lines = path.read_bytes().splitlines(keepends=True)
    if damage == "edit":
        lines[1] = lines[1].replace(b"2027-01-05T00:30", b"2027-01-05T00:35")
    else:
        del lines[1]
    path.write_bytes(b"".join(lines))
    with pytest.raises(chainlog.ChainError):
        run.tip(TIP - timedelta(minutes=30))


def test_changed_saved_file_is_found_by_the_morning_pass(run):
    run.tip(TIP - timedelta(minutes=40))
    (run.root / "games" / "401" / "forecasts.csv").write_text("edited")
    with pytest.raises(chainlog.ChainError):
        run.morning()


def test_changed_frozen_file_halts_and_stays_halted(run, monkeypatch):
    run.frozen.write_text("v2")
    with pytest.raises(rf.Halt):
        run.tip(TIP - timedelta(minutes=40))
    monkeypatch.setattr(rf, "default_root", lambda: run.root.with_name("real"))
    monkeypatch.setattr(rf, "Candidates", lambda freeze, listed, history: run.stub)
    monkeypatch.setattr(rf, "espn_games", run.schedule)
    monkeypatch.setattr("model_prediction.stealth_runtime.enable_background_priority", lambda: True)
    argv = ["tip", "--working-tree", "--root", str(run.root)]
    argv += ["--freeze", str(run.freeze), "--manifest", str(run.manifest)]
    assert rf.main(argv) == rf.EXIT_HALTED
    run.frozen.write_text("v1")  # putting it back does not lift the halt
    assert rf.main(argv) == rf.EXIT_HALTED
    assert rf.status(run.root)["halted"]
    assert run.stub.calls == 0


def test_a_running_pass_blocks_the_next(run):
    with rf.pass_lock(run.root), pytest.raises(rf.Locked), rf.pass_lock(run.root):
        pass
    with rf.pass_lock(run.root):
        pass


def fake_candidates(tmp_path, monkeypatch):
    """A stand-in for candidates.py, shaped as INTERFACE.md says."""

    class ForwardError(Exception):
        pass

    names = ("NotFrozen", "PastRowsChanged", "FrozenMismatch", "NotReady")
    cd = SimpleNamespace(HISTORY=tmp_path / "history", raises=None, tips=[], late=timedelta(0))
    for name in names:
        setattr(cd, name, type(name, (ForwardError,), {}))

    def build_history(date_et, *, freeze):
        if cd.raises:
            raise getattr(cd, cd.raises)("made up")
        return SimpleNamespace(sha256={"past_rows_v1": "a"}, flags=[], results_through="2027-01-03")

    def forecast_game(game_id, history, report, tip_utc=None):
        if cd.raises:
            raise getattr(cd, cd.raises)("made up")
        cd.tips.append(tip_utc)
        frame = pd.DataFrame([{"games": 1}])
        keys = (
            "margin_centre",
            "total_centre",
            "margin_var",
            "total_var",
            "p_home",
            "margin_mean",
            "total_mean",
            "margin_sd",
            "total_sd",
        )
        model = SimpleNamespace(row=frame, form=frame, facts=[1.0], **dict.fromkeys(keys, 1.0))
        times = dict.fromkeys(("as_of_utc", "made_utc", "report_published_utc", "report_fetched_utc"))
        times["as_of_utc"] = (tip_utc - rf.WINDOW_MAX + cd.late).isoformat()
        return SimpleNamespace(models=dict.fromkeys(rf.MODELS, model), flags=[], input_sha256={}, **times)

    cd.build_history, cd.forecast_game = build_history, forecast_game
    cd.write_joint = lambda path, one: {"joint": "made-up"}
    adapter = object.__new__(rf.Candidates)
    adapter.cd, adapter.freeze, adapter._report = cd, tmp_path / "FROZEN.json", "report"
    adapter.listed = None
    adapter.freeze.write_text("{}")
    return cd, adapter


def test_adapter_frames_and_live_tip(tmp_path, monkeypatch):
    cd, adapter = fake_candidates(tmp_path, monkeypatch)
    made = adapter.forecast(games()[0], None)
    assert cd.tips == [TIP]
    for table in (made.rows, made.forms, made.forecasts):
        assert list(table["model"]) == list(rf.MODELS)


def test_adapter_never_rebuilds_and_checks_the_logged_hash(tmp_path, monkeypatch):
    cd, adapter = fake_candidates(tmp_path, monkeypatch)
    built = adapter.build("2027-01-04")
    with pytest.raises(FileNotFoundError):
        adapter.load("2027-01-04", built)
    folder = cd.HISTORY / f"2027-01-04_{chainlog.sha256_file(adapter.freeze)[:12]}"
    folder.mkdir(parents=True)
    (folder / "history.pkl").write_bytes(b"x")
    (folder / "history.sha256").write_text("x")
    adapter.load("2027-01-04", built)
    with pytest.raises(rf.Halt):
        adapter.load("2027-01-04", {"history_sha256": {"past_rows_v1": "b"}})


@pytest.mark.parametrize("raised", ["NotFrozen", "PastRowsChanged", "FrozenMismatch"])
def test_adapter_stop_errors_halt(tmp_path, monkeypatch, raised):
    cd, adapter = fake_candidates(tmp_path, monkeypatch)
    cd.raises = raised
    with pytest.raises(rf.Halt):
        adapter.build("2027-01-04")
    with pytest.raises(rf.Halt):
        adapter.forecast(games()[0], None)


def test_adapter_not_ready_is_retried(tmp_path, monkeypatch):
    cd, adapter = fake_candidates(tmp_path, monkeypatch)
    cd.raises = "NotReady"
    with pytest.raises(rf.NotReady):
        adapter.build("2027-01-04")


def test_a_slow_pass_starts_no_new_game(run):
    run.slate = games() + [rf.Game("402", "2027-01-04", TIP)]
    run.stub.takes = rf.TIP_BUDGET + timedelta(minutes=1)
    run.tip(TIP - timedelta(minutes=50))
    assert run.stub.calls == 1


def test_crash_and_halt_leave_a_record_without_messages(tmp_path):
    def crash() -> None:
        raise KeyError("margin secretvalue")

    assert rf.run_logged(tmp_path, "tip", crash) == 1
    assert (
        "KeyError" in (tmp_path / "run.log").read_text()
        and "secretvalue" not in (tmp_path / "run.log").read_text()
    )

    def halt() -> None:
        raise rf.Halt("a frozen file changed")

    assert rf.run_logged(tmp_path, "tip", halt) == rf.EXIT_HALTED
    assert (tmp_path / rf.HALT).exists()
    shown = rf.status(tmp_path)
    assert shown["halted"] and shown["last_passes"]["tip"]["exit"] == rf.EXIT_HALTED


def test_code_outside_the_frozen_copy_is_found(tmp_path):
    inside = tmp_path / "scripts" / "a.py"
    modules = {
        "scripts.a": SimpleNamespace(__file__=str(inside)),
        "scripts.unlisted": SimpleNamespace(__file__=str(tmp_path / "scripts" / "b.py")),
        "model_prediction.live": SimpleNamespace(__file__=str(tmp_path.parent / "live.py")),
        "numpy": SimpleNamespace(__file__=np.__file__),  # an installed library
    }
    assert guard.strays(modules, tmp_path, {"scripts/a.py"}) == ["model_prediction.live", "scripts.unlisted"]


def test_any_environment_difference_is_named(tmp_path):
    listed = tmp_path / "pip_freeze.txt"
    listed.write_text("# python==3.12.10\nPyYAML==6.0.3\nnumpy==2.5.2\n")
    same = {"python": "3.12.10", "pyyaml": "6.0.3", "numpy": "2.5.2"}
    assert guard.env_differences(listed, same) == []
    other = {"python": "3.12.11", "numpy": "2.5.3", "extra": "1"}
    assert guard.env_differences(listed, other) == ["extra", "numpy", "python", "pyyaml"]


@pytest.mark.parametrize("right_python", [True, False])
def test_a_guarded_pass_needs_its_own_python_and_packages(run, monkeypatch, right_python):
    argv = main_argv(run, monkeypatch, "morning")
    argv.remove("--working-tree")
    monkeypatch.setattr(guard, "on_test_venv", lambda folder: right_python)
    monkeypatch.setattr(guard, "env_differences", lambda listed: ["numpy"])
    if right_python:  # the right python with a changed package halts a started test
        assert rf.main(argv) == rf.EXIT_HALTED
        assert "numpy" in (run.root / rf.HALT).read_text()
    else:  # the wrong python is refused and halts nothing
        refused_by_parser(argv)
        assert not (run.root / rf.HALT).exists()


def refused_by_parser(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        rf.main(argv)


def test_a_changed_package_at_start_refuses_without_a_halt(run, monkeypatch, tmp_path):
    argv = main_argv(run, monkeypatch, "start", "--approved-by", "x")
    argv.remove("--working-tree")
    argv[argv.index("--root") + 1] = str(tmp_path / "new")
    monkeypatch.setattr(guard, "on_test_venv", lambda folder: True)
    monkeypatch.setattr(guard, "env_differences", lambda listed: ["numpy"])
    refused(argv)
    assert not (tmp_path / "new" / rf.HALT).exists() and not (tmp_path / "new" / chainlog.CHAIN).exists()


def saved_line(run) -> dict:
    return rf.read_state(chainlog.verify(run.root)).saved["401"]


def test_save_and_log_are_written_twice(run):
    run.tip(TIP - timedelta(minutes=40))
    chainlog.verify_game(run.copy, saved_line(run))
    assert (run.copy / chainlog.CHAIN).read_bytes() == (run.root / chainlog.CHAIN).read_bytes()


def test_a_failed_second_copy_keeps_the_save_and_is_reported_then_repaired(tmp_path, monkeypatch):
    run = Test(tmp_path, TIP - timedelta(hours=9))
    run.morning()

    def full(*args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(chainlog, "copy_game", full)
        ran(run, TIP - timedelta(minutes=30))
    assert rf.status(run.root)["games_saved"] == 1
    assert "second copy of 1 saved game(s)" in check(run, TIP + timedelta(minutes=30))
    run.morning()
    chainlog.verify_game(run.copy, saved_line(run))


def test_lines_lost_from_the_log_halt_and_the_copy_is_not_overwritten(run):
    run.tip(TIP - timedelta(minutes=40))
    path = run.root / chainlog.CHAIN
    path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))
    before = (run.copy / chainlog.CHAIN).read_bytes()
    with pytest.raises(chainlog.CopyAhead):
        run.tip(TIP - timedelta(minutes=30))
    assert (run.copy / chainlog.CHAIN).read_bytes() == before


def test_a_clock_behind_the_log_saves_and_logs_nothing(run):
    run.tip(TIP - timedelta(minutes=70))  # outside the window: only "seen"
    before = (run.root / chainlog.CHAIN).read_bytes()
    chainlog.append(run.root, "seen", "x", {"tip_utc": TIP.isoformat()}, now=TIP - timedelta(minutes=10))
    after = (run.root / chainlog.CHAIN).read_bytes()
    assert before != after
    with pytest.raises(rf.ClockBehind):
        run.tip(TIP - timedelta(minutes=30))
    assert run.stub.calls == 0 and (run.root / chainlog.CHAIN).read_bytes() == after
    assert "minutes behind the latest recorded time" in check(run, TIP - timedelta(minutes=30))
    assert rf.run_logged(run.root, "tip", lambda: run.tip(TIP - timedelta(minutes=30))) == rf.EXIT_CLOCK
    assert not (run.root / rf.HALT).exists()


def test_nothing_is_logged_once_the_read_has_started(run):
    (run.root / chainlog.READ_STARTED).write_text("{}")
    before = (run.root / chainlog.CHAIN).read_bytes()
    assert rf.run_logged(run.root, "tip", lambda: run.tip(TIP - timedelta(minutes=30))) == 0
    assert run.stub.calls == 0 and (run.root / chainlog.CHAIN).read_bytes() == before
    assert check(run, TIP + timedelta(days=1)) is None


def test_adapter_refuses_inputs_later_than_tip_minus_60(tmp_path, monkeypatch):
    cd, adapter = fake_candidates(tmp_path, monkeypatch)
    cd.late = timedelta(minutes=1)
    with pytest.raises(ValueError, match="tip minus 60"):
        adapter.forecast(games()[0], None)


@pytest.mark.parametrize("command", ["start", "morning", "tip"])
def test_working_tree_code_cannot_write_the_real_folder(tmp_path, monkeypatch, command):
    monkeypatch.setattr(rf, "default_root", lambda: tmp_path)
    monkeypatch.setattr("model_prediction.stealth_runtime.enable_background_priority", lambda: True)
    with pytest.raises(SystemExit):
        rf.main([command, "--approved-by", "x"])
    assert not list(tmp_path.iterdir())


def test_each_pass_appends_a_chain_head_and_a_failed_write_is_not_fatal(run, tmp_path):
    heads = tmp_path / "out" / "chain_heads.csv"
    assert rf.run_logged(run.root, "tip", lambda: None, heads) == 0
    assert rf.run_logged(run.root, "tip", lambda: None, heads) == 0
    lines = heads.read_text().splitlines()
    assert len(lines) == 3 and chainlog.verify(run.root)[-1]["hash"] in lines[1]
    assert rf.run_logged(run.root, "tip", lambda: None, tmp_path) == 0  # a folder: the write fails
    assert not (run.root / rf.HALT).exists()


def check(run, at: datetime) -> str | None:
    run.clock.now = at
    return rf.health(run.root, run.schedule, clock=run.clock)


def ran(run, at: datetime) -> None:
    run.tip(at)
    rf.record_pass(run.root, "tip", at, 0, None)


def test_health(tmp_path):
    run = Test(tmp_path, TIP - timedelta(hours=12))
    run.stub.flags = []  # a save with missing inputs is a finding of its own
    assert check(run, TIP - timedelta(hours=11)) is None  # before the morning is due
    assert "no completed morning pass" in check(run, TIP - timedelta(minutes=30))
    run.clock.now = TIP - timedelta(hours=9)
    run.morning()
    found = check(run, TIP - timedelta(minutes=2))
    assert "no tip pass inside the window of 1 game(s) on 2027-01-04" in found
    ran(run, TIP - timedelta(minutes=30))
    assert check(run, TIP + timedelta(minutes=30)) is None
    run.slate = games() + [rf.Game("402", "2027-01-04", TIP)]
    assert "were not saved" in check(run, TIP + timedelta(minutes=30))
    run.slate = []
    assert check(run, TIP + timedelta(minutes=30)) is None
    (run.root / rf.HALT).write_text("made up")
    assert check(run, TIP + timedelta(minutes=30)) == "HALT: made up"


@pytest.fixture
def past(tmp_path) -> Test:
    """``main`` reads the real clock, so its log has to start behind it."""
    return Test(tmp_path, datetime.now(UTC) - timedelta(days=1))


def main_argv(run, monkeypatch, command: str, *extra: str) -> list[str]:
    monkeypatch.setattr(rf, "default_root", lambda: run.root.with_name("real"))
    monkeypatch.setattr(rf, "Candidates", lambda freeze, listed, history: run.stub)
    monkeypatch.setattr(rf, "espn_games", run.schedule)
    monkeypatch.setattr("model_prediction.stealth_runtime.enable_background_priority", lambda: True)
    paths = ["--freeze", str(run.freeze), "--manifest", str(run.manifest)]
    return [command, "--working-tree", "--root", str(run.root), *paths, *extra]


def refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        rf.main(argv)
    assert isinstance(stop.value.code, str)  # the runner's own refusal, not argparse


def test_a_second_start_is_refused_without_a_halt(run, monkeypatch):
    refused(main_argv(run, monkeypatch, "start", "--approved-by", "x"))
    assert not (run.root / rf.HALT).exists() and run.kinds().count("start") == 1


@pytest.mark.parametrize("option", ["--manifest", "--freeze"])
def test_another_path_than_the_one_started_with_is_refused_without_a_halt(run, monkeypatch, option):
    other = run.root.with_name("other.json")
    other.write_text("{}")
    refused(main_argv(run, monkeypatch, "tip", option, str(other)))
    assert not (run.root / rf.HALT).exists()


def test_a_copy_of_another_log_is_refused_without_a_halt(past, monkeypatch, tmp_path):
    chainlog.append(tmp_path / "other", "start", None, {"n": 1}, now=TIP)
    refused(main_argv(past, monkeypatch, "tip", "--copy", str(tmp_path / "other")))
    assert not (past.root / rf.HALT).exists()


@pytest.mark.parametrize("payload", [{}, {"events": None}, {"code": 500, "message": "made up"}, []])
def test_a_scoreboard_without_events_is_an_error(monkeypatch, payload):
    from model_prediction.data_sources.espn import ESPNClient

    monkeypatch.setattr(ESPNClient, "scoreboard", lambda *args: payload)
    with pytest.raises(rf.ScheduleError):
        rf.espn_games("2027-01-04")


def test_an_unknown_season_type_is_reported(monkeypatch):
    from model_prediction.data_sources.espn import ESPNClient

    event = {"id": "1", "season": {"type": 9, "year": 2027}, "date": "2027-01-05T00:30Z"}
    monkeypatch.setattr(ESPNClient, "scoreboard", lambda *args: {"events": [event]})
    unknown: set[str] = set()
    assert rf.espn_games("2027-01-04", unknown) == []
    assert unknown == {"9 on 2027-01-04"}


def test_check_reports_a_logged_game_the_schedule_no_longer_shows(run):
    ran(run, TIP - timedelta(minutes=70))  # seen, never saved
    run.slate = []
    assert "were not saved" in check(run, TIP + timedelta(minutes=30))


HEADER = "utc,pass,exit,chain_head,chain_length,saved_rows\n"


def saved_run(run) -> Test:
    ran(run, TIP - timedelta(minutes=40))
    return run


def heads_of(run, length: int, head: str | None = None) -> object:
    records = chainlog.verify(run.root)
    path = run.root.with_name("heads.csv")
    utc = (datetime.fromisoformat(records[0]["utc"]) + timedelta(seconds=1)).isoformat()
    path.write_text(f"{HEADER}{utc},tip,0,{head or records[length - 1]['hash']},{length},0\n")
    return path


def test_check_names_every_problem_not_only_the_first(run):
    saved_run(run).frozen.write_text("v2")
    (run.root / "games" / "401" / "rows.csv").write_text("edited")
    found = check(run, TIP)
    assert "changed after the freeze" in found and "saved game(s) in the log folder" in found
    assert "missing inputs" in found  # the stub's flag
    assert not (run.root / rf.HALT).exists()  # check writes nothing


def test_check_looks_back_a_week(run):
    ran(run, TIP - timedelta(minutes=70))  # seen, never saved
    assert "were not saved" in check(run, TIP + timedelta(days=6))


def test_check_reports_a_failed_chain_head_write(run, tmp_path):
    saved_run(run)
    (tmp_path / "a_file").write_text("")
    rf.record_pass(run.root, "tip", run.clock.now, 0, tmp_path / "a_file" / "heads.csv")
    assert "chain head could not be written" in check(run, run.clock.now)


def test_heads_ahead_of_the_log_halt_a_pass(run):
    path = heads_of(run, 1, head="f" * 64)
    run.clock.now = TIP - timedelta(minutes=40)
    with pytest.raises(rf.Halt):
        rf.tip_pass(run.root, run.freeze, run.manifest, run.stub, run.schedule, heads=path, clock=run.clock)


def test_lagging_heads_are_only_reported(run):
    saved_run(run)
    path = heads_of(run, 1)
    run.clock.now = TIP - timedelta(minutes=10)
    rf.tip_pass(run.root, run.freeze, run.manifest, run.stub, run.schedule, heads=path, clock=run.clock)
    run.clock.now = TIP
    assert "chain-head file is" in rf.health(run.root, run.schedule, heads=path, clock=run.clock)


def test_no_save_for_a_tip_already_passed_in_the_log(run):
    chainlog.append(run.root, "note", None, {}, now=TIP + timedelta(minutes=1))
    chainlog.append(run.root, "note", None, {}, now=TIP - timedelta(hours=1))
    run.tip(TIP - timedelta(minutes=40))
    assert run.stub.calls == 0 and "saved" not in run.kinds()
    assert rf.status(run.root)["games_excluded"] == {"TIP_BEFORE_LOG_TIME": 1}


def test_a_module_outside_the_copy_is_a_stray_whatever_its_name(tmp_path):
    outside = tmp_path / "elsewhere" / "player_fit.py"
    outside.parent.mkdir()
    outside.write_text("")
    modules = {"player_fit": SimpleNamespace(__file__=str(outside))}
    assert guard.strays(modules, tmp_path / "copy", set()) == ["player_fit"]


def test_the_guards_are_on_without_the_working_tree_flag(run, monkeypatch):
    argv = main_argv(run, monkeypatch, "tip")
    argv.remove("--working-tree")
    with pytest.raises(SystemExit):
        rf.main(argv)


def test_a_dry_run_writes_no_chain_heads(past, monkeypatch):
    path = past.root.with_name("heads.csv")
    assert rf.main(main_argv(past, monkeypatch, "morning", "--heads", str(path))) == 0
    assert not path.exists()


@pytest.mark.usefixtures("lock_module")
def test_a_dry_run_keeps_its_history_under_its_own_root(tmp_path, monkeypatch):
    from scripts.nba_research.pure_prob_forward import candidates

    monkeypatch.setattr(candidates, "HISTORY", candidates.HISTORY)
    rf.Candidates(tmp_path / "FROZEN.json", None, tmp_path / "history")
    assert candidates.HISTORY == tmp_path / "history"


def test_an_unwritable_pass_history_does_not_fail_the_pass(tmp_path):
    (tmp_path / "root" / rf.PASSES).mkdir(parents=True)
    assert rf.run_logged(tmp_path / "root", "tip", lambda: None) == 0


def test_a_pass_on_the_real_folder_writes_chain_heads(past, monkeypatch):
    path = past.root.with_name("heads.csv")
    argv = main_argv(past, monkeypatch, "morning", "--heads", str(path))
    argv.remove("--working-tree")
    monkeypatch.setattr(rf, "default_root", lambda: past.root)
    monkeypatch.setattr(rf, "REPO", past.root / "snapshot")  # the listed names here are absolute
    monkeypatch.setattr(guard, "on_test_venv", lambda folder: True)
    monkeypatch.setattr(guard, "env_differences", lambda listed: [])
    assert rf.main(argv) == 0
    assert chainlog.verify(past.root)[-1]["hash"] in path.read_text()


def test_the_working_tree_flag_is_refused_for_the_real_folder(past, monkeypatch):
    """Everything else that could refuse the real folder is satisfied, so only the flag can."""
    argv = main_argv(past, monkeypatch, "tip")
    monkeypatch.setattr(rf, "default_root", lambda: past.root)
    monkeypatch.setattr(rf, "REPO", past.root / "snapshot")
    monkeypatch.setattr(guard, "on_test_venv", lambda folder: True)
    monkeypatch.setattr(guard, "env_differences", lambda listed: [])
    refused_by_parser(argv)


def test_heads_longer_than_the_log_halt_a_pass(run):
    path = heads_of(run, len(chainlog.verify(run.root)) + 1, head="f" * 64)
    run.clock.now = TIP - timedelta(minutes=40)
    with pytest.raises(rf.Halt):
        rf.tip_pass(run.root, run.freeze, run.manifest, run.stub, run.schedule, heads=path, clock=run.clock)


def test_an_earlier_pass_time_past_the_tip_stops_the_game(run, monkeypatch):
    """A pass that may run still knows the game's tip has already been seen."""
    monkeypatch.setattr(rf, "CLOCK_SLACK", timedelta(hours=1))  # so only the tip check can refuse
    rf.record_pass(run.root, "tip", TIP, 0, None)
    run.tip(TIP - timedelta(minutes=30))
    assert "saved" not in run.kinds() and "excluded" in run.kinds() and run.stub.calls == 0


def test_the_last_look_before_saving_reads_the_recorded_time(run):
    run.clock.now = TIP - timedelta(minutes=40)
    made = run.stub.forecast(run.slate[0], {})
    with pytest.raises(rf.TooLate):
        rf.save_game(run.root, run.copy, run.slate[0], made, freeze_sha256="x", clock=run.clock, recorded=TIP)
    assert not (run.root / "games" / "401").exists()


def test_an_unreadable_outside_record_does_not_stop_the_clock_check(run, tmp_path):
    assert rf.recorded_time(run.root, tmp_path) is None  # a folder where the heads file should be


def test_a_scoreboard_of_another_day_is_an_empty_slate(monkeypatch):
    from model_prediction.data_sources.espn import ESPNClient

    stale = {"id": "7", "season": {"type": 2, "year": 2027}, "date": "2027-01-02T00:30Z"}
    stale["competitions"] = [{"competitors": []}]
    monkeypatch.setattr(ESPNClient, "scoreboard", lambda *args: {"events": [stale]})
    empty: set = set()
    assert rf.espn_games("2027-01-04", empty=empty) == [] and empty == {"2027-01-04"}


def test_a_confirmed_day_without_games_is_not_reported_again(tmp_path):
    run = Test(tmp_path, datetime.fromisoformat("2026-12-01T12:00:00+00:00"))
    at = datetime.fromisoformat("2027-01-04T20:00:00+00:00")
    assert rf.CONFIRMED_NO_GAMES in empty_check(run, at, "2027-01-04")
    (run.root / rf.CONFIRMED_NO_GAMES).write_text("2027-01-04 All-Star break\n\n", encoding="utf-8")
    assert "no games listed" not in empty_check(run, at, "2027-01-04")


def test_a_bad_second_scoreboard_is_not_an_empty_slate(monkeypatch):
    """The slate comes from a second request of its own."""
    from model_prediction.data_sources.espn import ESPNClient

    team = [{"homeAway": "home", "team": {"id": "1"}}, {"homeAway": "away", "team": {"id": "2"}}]
    event = {"id": "7", "season": {"type": 2, "year": 2027}, "date": "2027-01-05T00:30Z"}
    event["competitions"] = [{"competitors": team}]
    answers = iter([{"events": [event]}, {"code": 500}])
    monkeypatch.setattr(ESPNClient, "scoreboard", lambda *args: next(answers))
    with pytest.raises(rf.ScheduleError):
        rf.espn_games("2027-01-04")


@pytest.mark.parametrize("row", ["2027-01-04T12:00:00,tip,0,abc,3,0", "2027-01-04T12:00:00+00:00,tip,0,,0,0"])
def test_a_row_without_a_zone_or_a_line_is_ignored(run, row):
    path = run.root.parent / "heads.csv"
    path.write_text(f"{HEADER}\n{row}\n", encoding="utf-8")
    assert rf.head_rows(path, chainlog.verify(run.root)) == []


def test_start_refuses_heads_left_by_an_earlier_log(run, tmp_path):
    path = tmp_path / "old_heads.csv"
    path.write_text(f"{HEADER}\n2026-01-01T00:00:00+00:00,tip,0,{'a' * 64},3,0\n", encoding="utf-8")
    fresh = tmp_path / "fresh"
    with pytest.raises(SystemExit, match="earlier log"):
        rf.start(fresh, run.freeze, run.manifest, approved_by="t", in_test=False, heads=path, clock=run.clock)
    assert not (fresh / rf.HALT).exists() and not chainlog.verify(fresh)


@pytest.mark.parametrize("record", ["passes", "heads"])
def test_a_clock_set_back_behind_an_earlier_pass_saves_nothing(run, record):
    """A pass that wrote no log line is still evidence of the time."""
    later, heads = TIP + timedelta(hours=1), None
    if record == "passes":
        rf.record_pass(run.root, "tip", later, 0, None)
    else:
        heads = run.root.with_name("heads.csv")
        rf.record_pass(run.root, "tip", later, 0, heads)
        (run.root / rf.PASSES).unlink()
    run.clock.now = TIP - timedelta(minutes=30)
    with pytest.raises(rf.ClockBehind):
        rf.tip_pass(run.root, run.freeze, run.manifest, run.stub, run.schedule, heads=heads, clock=run.clock)
    assert "saved" not in run.kinds()
    found = rf.health(run.root, run.schedule, heads=heads, clock=run.clock)
    assert "minutes behind" in found


def empty_check(run, at: datetime, day: str) -> str:
    def schedule(date_et: str, empty: set) -> list:
        if date_et == day:
            empty.add(date_et)
        return []

    run.clock.now, empty = at, set()
    return rf.health(run.root, partial(schedule, empty=empty), empty=empty, clock=run.clock) or ""


@pytest.mark.parametrize(
    ("day", "expected"),
    [("2027-01-04", True), ("2027-04-20", True), ("2027-08-10", False), ("2026-12-24", False)],
)
def test_an_empty_scoreboard_in_season_is_to_be_confirmed(tmp_path, day, expected):
    run = Test(tmp_path, datetime.fromisoformat("2026-12-01T12:00:00+00:00"))
    found = empty_check(run, datetime.fromisoformat(f"{day}T20:00:00+00:00"), day)
    assert (f"no games listed, confirm: {day}" in found) is expected


def test_the_real_schedule_names_an_empty_day(monkeypatch):
    from model_prediction.data_sources.espn import ESPNClient

    monkeypatch.setattr(ESPNClient, "scoreboard", lambda *args: {"events": []})
    empty: set = set()
    assert rf.espn_games("2027-01-04", empty=empty) == [] and empty == {"2027-01-04"}


@pytest.mark.parametrize("name", ["head_rows", "read_bytes"])
def test_a_pass_finishing_during_a_check_is_not_a_cut_log(run, monkeypatch, name):
    ran(run, TIP - timedelta(minutes=30))
    heads = run.root.with_name("heads.csv")
    rf.record_pass(run.root, "tip", run.clock.now, 0, heads)
    owner = rf if name == "head_rows" else Path
    real, done = getattr(owner, name), []

    def finishing(*args):
        copy_read = name == "read_bytes" and args[0] != run.copy / chainlog.CHAIN
        early = real(*args) if name == "read_bytes" else None
        if not done and not copy_read:
            done.append(1)
            chainlog.append(run.root, "tip_changed", "999", {"tip_utc": TIP.isoformat()}, now=run.clock.now)
            rf.mirror(run.root, run.copy)
            rf.record_pass(run.root, "tip", run.clock.now, 0, heads)
        return early if name == "read_bytes" else real(*args)

    monkeypatch.setattr(owner, name, finishing)
    run.clock.now = TIP + timedelta(minutes=30)
    found = rf.health(run.root, run.schedule, copy=run.copy, heads=heads, clock=run.clock) or ""
    assert done and "chain-head file" not in found and "second copy" not in found


def test_the_start_line_is_covered_by_its_own_row(tmp_path):
    run = Test(tmp_path, TIP - timedelta(hours=9))
    start = chainlog.verify(run.root)[0]
    utc = (datetime.fromisoformat(start["utc"]) - timedelta(seconds=2)).isoformat()
    heads = run.root.with_name("heads.csv")
    heads.write_text(f"{HEADER}{utc},start,0,{start['hash']},1,0\n")
    run.clock.now = TIP - timedelta(hours=7)
    assert "behind" not in (rf.health(run.root, run.schedule, heads=heads, clock=run.clock) or "")


@pytest.mark.usefixtures("lock_module")
def test_the_morning_log_says_what_the_history_lacked(tmp_path):
    history = SimpleNamespace(sha256={"a": "b"}, flags=["no box score"], results_through="2027-01-03")
    candidates = rf.Candidates(tmp_path / "FROZEN.json", None, tmp_path / "history")
    candidates._history = lambda date_et: history
    built = candidates.build("2027-01-04")
    assert built["history_flags"] == ["no box score"] and built["results_through"] == "2027-01-03"
