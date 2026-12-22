"""Save, timing and log rules of the pure-model forward runner, on made-up games and a stub model."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.nba_research.pure_prob_forward import chainlog, guard
from scripts.nba_research.pure_prob_forward import run_forward as rf

TIP = datetime(2027, 1, 5, 0, 30, tzinfo=UTC)  # 19:30 ET on the 4th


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
            flags=["no injury report: made up"],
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
    monkeypatch.setattr(rf, "Candidates", lambda freeze, listed: run.stub)
    monkeypatch.setattr(rf, "espn_games", run.schedule)
    monkeypatch.setattr("model_prediction.stealth_runtime.enable_background_priority", lambda: True)
    argv = ["tip", "--root", str(run.root), "--freeze", str(run.freeze), "--manifest", str(run.manifest)]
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
        return SimpleNamespace(sha256={"past_rows_v1": "a"})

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
        "numpy": SimpleNamespace(__file__=str(tmp_path.parent / "numpy.py")),
    }
    assert guard.strays(modules, tmp_path, {"scripts/a.py"}) == ["model_prediction.live", "scripts.unlisted"]


def test_any_environment_difference_is_named(tmp_path):
    listed = tmp_path / "pip_freeze.txt"
    listed.write_text("# python==3.12.10\nPyYAML==6.0.3\nnumpy==2.5.2\n")
    same = {"python": "3.12.10", "pyyaml": "6.0.3", "numpy": "2.5.2"}
    assert guard.env_differences(listed, same) == []
    other = {"python": "3.12.11", "numpy": "2.5.3", "extra": "1"}
    assert guard.env_differences(listed, other) == ["extra", "numpy", "python", "pyyaml"]


@pytest.mark.parametrize("differs", [True, False])
def test_a_snapshot_pass_needs_its_own_python_and_packages(tmp_path, monkeypatch, differs):
    real = tmp_path / "real"
    root = tmp_path / "dry"
    monkeypatch.setattr(rf, "default_root", lambda: real)
    monkeypatch.setattr("model_prediction.stealth_runtime.enable_background_priority", lambda: True)
    monkeypatch.setattr(guard, "in_snapshot", lambda repo: True)
    monkeypatch.setattr(guard, "on_test_venv", lambda folder: differs)
    monkeypatch.setattr(guard, "env_differences", lambda listed: ["numpy"])
    argv = ["start", "--root", str(root), "--approved-by", "x"]
    if differs:  # the right python with a changed package halts
        assert rf.main(argv) == rf.EXIT_HALTED
        assert "numpy" in (root / rf.HALT).read_text()
    else:  # the wrong python is refused and leaves nothing
        with pytest.raises(SystemExit):
            rf.main(argv)
        assert not root.exists()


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
    assert "behind the last log line" in check(run, TIP - timedelta(minutes=30))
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
    assert check(run, TIP - timedelta(hours=11)) is None  # before the morning is due
    assert "no completed morning pass" in check(run, TIP - timedelta(minutes=30))
    run.clock.now = TIP - timedelta(hours=9)
    run.morning()
    assert (
        check(run, TIP - timedelta(minutes=2)) == "no tip pass inside the window of 1 game(s) on 2027-01-04"
    )
    ran(run, TIP - timedelta(minutes=30))
    assert check(run, TIP + timedelta(minutes=30)) is None
    run.slate = games() + [rf.Game("402", "2027-01-04", TIP)]
    assert "were not saved" in check(run, TIP + timedelta(minutes=30))
    run.slate = []
    assert check(run, TIP + timedelta(minutes=30)) is None
    (run.root / rf.HALT).write_text("made up")
    assert check(run, TIP + timedelta(minutes=30)) == "HALT: made up"
