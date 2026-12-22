"""Forward runner of the line-free NBA test: saves three models' forecasts before tip, once, and no results.

``python run_forward.py start --approved-by NAME``  opens the test (writes the first log line)
``python run_forward.py morning``                    builds the day's history and records the slate
``python run_forward.py tip``                        forecasts games 5 to 60 minutes from tip
``python run_forward.py status``                     counts and reasons only
``python run_forward.py check``                      read-only: exit 0 healthy, 1 with a one-line reason

``--heads FILE`` gets one line a pass with the chain's head hash, so the nightly git sync records it off this
folder. It is a .csv because the sync leaves new .jsonl and .log files untracked.

The real test runs from its frozen copy of the code (a snapshot under the runtime root with this file's repo
layout) on its own venv, ``<root>/venv``, as ``python -I -B``: every pass checks the manifest's hashes and
halts if project code loaded from anywhere else or Python or any package differs from ``pip_freeze.txt``.

Every save and the log are written a second time on another drive (``chainlog.COPY_ROOT``). A failed copy
never costs the first save: ``check`` reports it and the morning pass writes a missing game copy again.
A clock more than 5 minutes behind the last log line saves and logs nothing (exit 3).

Each pass appends to ``run.log`` under the root and leaves ``last_<pass>.json`` (time, exit code, seconds,
peak memory), which ``status`` shows.

``--root DIR`` runs against a separate folder (a dry run): its lines are marked as not part of the test.
A hash mismatch writes ``HALT.txt`` and every later pass refuses; only the person removes it.
Exit 75 is a skip because another pass holds the lock. Touches no ledger, config or schedule.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo

# Before numpy: the project runs its workers on one BLAS thread.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    # Ahead of the editable install, which would load model_prediction from the live tree.
    sys.path[:0] = [str(REPO), str(REPO / "src")]

from scripts.nba_research.pure_prob_forward import chainlog, guard

_logger = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")
MODELS = ("v1", "idea2", "combined")
WINDOW_MIN = timedelta(minutes=5)
WINDOW_MAX = timedelta(minutes=60)
TIP_BUDGET = timedelta(minutes=8)  # start no new game after this: the next pass takes it, inside its window
FINAL_AFTER = timedelta(hours=6)  # long enough that a delayed game is not written off while it can still tip
FREEZE = REPO / "outputs" / "nba" / "pure_prob_forward" / "FROZEN.json"
MANIFEST = FREEZE.with_name("FREEZE_MANIFEST.json")
# The manifest must list these, so neither the runner nor the scorer can change during the test.
GUARDED = tuple(
    f"scripts/nba_research/{name}.py"
    for name in (
        "pure_prob_forward/chainlog",
        "pure_prob_forward/guard",
        "pure_prob_forward/run_forward",
        "pure_prob_forward/read_forward",
        "pure_prob_v1/evaluate",
    )
) + (guard.PIP_FREEZE,)
CLOCK_SLACK = timedelta(minutes=5)
COPY_LAG = timedelta(minutes=15)  # a pass still running may not have copied its newest lines yet
HALT = "HALT.txt"
PASSES = "passes.jsonl"
MORNING_DUE_HOUR = 13  # ET; earlier if the first game's window opens first
CANCELLED_STATUS = ("STATUS_POSTPONED", "STATUS_CANCELED")
EXIT_HALTED = 2
EXIT_CLOCK = 3
EXIT_LOCKED = 75

Clock = Callable[[], datetime]


class Halt(Exception):
    """A frozen file, a past row or the log changed: stop and tell the person."""


class Locked(Exception):
    pass


class TooLate(Exception):
    pass


class AlreadySaved(Exception):
    pass


class ClockBehind(Exception):
    """The clock cannot be trusted. Nothing is logged: a bad time must not be written into the chain."""


class ReadStarted(Exception):
    """The sealed read began: a new log line would change the head it recorded."""


@dataclass(frozen=True)
class Game:
    event_id: str
    date_et: str
    tip_utc: datetime
    state: str = "pre"
    status: str = "STATUS_SCHEDULED"


@dataclass(frozen=True)
class Made:
    """One game's forecasts from all three models, on inputs as at tip minus 60 minutes."""

    rows: pd.DataFrame  # the input rows, one per model
    forms: pd.DataFrame  # the form rows, one per model
    forecasts: pd.DataFrame  # one row per model
    write_joint: Callable[[Path], Mapping[str, str]]  # writes the distributions, returns their hashes
    flags: Sequence[str] = ()
    meta: Mapping[str, Any] = field(default_factory=dict)  # report times and input hashes, never results


class Forecaster(Protocol):
    def build(self, date_et: str) -> Mapping[str, Any]:
        """Build and keep the day's history; return what the log needs to recognise it."""

    def load(self, date_et: str, built: Mapping[str, Any]) -> Any:
        """The history ``build`` kept, never a rebuild."""

    def forecast(self, game: Game, history: Any) -> Made: ...


class NotReady(Exception):
    """Earlier games have not finished: try the morning pass again later."""


def utc_now() -> datetime:
    return datetime.now(UTC)


# ------------------------------------------------------------------ lock, halt and freeze


@contextmanager
def pass_lock(root: Path) -> Iterator[None]:
    """An operating-system lock, so a pass that dies cannot block the next one."""
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "lock", "a+b") as handle:
        handle.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise Locked("another pass is running") from error
        try:
            yield
        finally:
            if sys.platform == "win32":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def check_frozen(freeze: Path, manifest: Path, first: Mapping[str, Any]) -> None:
    """The freeze, the manifest and every file it lists are those the test started with."""
    for path, key in ((freeze, "freeze_sha256"), (manifest, "freeze_manifest_sha256")):
        if not path.is_file() or chainlog.sha256_file(path) != first[key]:
            raise Halt(f"{path.name} is missing or is not the one the test started with")
    for name, facts in json.loads(manifest.read_text(encoding="utf-8"))["files"].items():
        listed = REPO / name  # an absolute name stays as it is
        if not listed.is_file() or chainlog.sha256_file(listed) != facts["sha256"]:
            raise Halt(f"{name} changed after the freeze")


def behind(records: Sequence[Mapping[str, Any]], now: datetime) -> timedelta | None:
    """How far the clock is behind the last log line, once that is more than the slack."""
    lag = datetime.fromisoformat(records[-1]["utc"]) - now
    return lag if lag > CLOCK_SLACK else None


def mirror(root: Path, copy: Path) -> None:
    """Copy the log. A copy that cannot be written is logged; one with more lines than the log halts."""
    try:
        chainlog.mirror_log(root, copy)
    except OSError as error:
        _logger.warning("second copy of the log not written: %s", type(error).__name__)


def mirror_save(root: Path, copy: Path, event_id: str, files_sha256: str) -> None:
    try:
        chainlog.copy_game(root, copy, event_id, files_sha256)
    except (OSError, chainlog.ChainError) as error:  # the first save is kept either way
        _logger.warning("second copy of game %s not written: %s", event_id, type(error).__name__)


def open_log(root: Path, freeze: Path, manifest: Path, clock: Clock) -> list[dict[str, Any]]:
    """The checked log of a started, unhalted, unread test whose frozen files are unchanged."""
    if (root / HALT).exists():
        raise Halt(f"halted earlier: {(root / HALT).read_text(encoding='utf-8').strip()}")
    records = chainlog.verify(root)
    if not records:
        raise SystemExit(f"{root} is not started: run `start` first")
    check_frozen(freeze, manifest, records[0]["data"])
    if (root / chainlog.READ_STARTED).exists():
        raise ReadStarted
    if behind(records, clock()):
        raise ClockBehind
    return records


def start(
    root: Path,
    freeze: Path,
    manifest: Path,
    *,
    approved_by: str,
    in_test: bool,
    copy: Path | None = None,
    clock: Clock = utc_now,
) -> dict[str, Any]:
    copy = copy or root.with_name(f"{root.name}_copy")
    with pass_lock(root):
        listed = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        if absent := sorted(set(GUARDED) - set(listed)):
            raise SystemExit(f"the manifest does not list {absent}")
        data = {
            "freeze_sha256": chainlog.sha256_file(freeze),
            "freeze_manifest_sha256": chainlog.sha256_file(manifest),
            "approved_by": approved_by,
            "in_test": in_test,
            "copy_root": str(copy),
        }
        check_frozen(freeze, manifest, data)
        line = chainlog.append(root, "start", None, data, now=clock())
        mirror(root, copy)
        return line


# ------------------------------------------------------------------ what the log says


@dataclass
class State:
    saved: dict[str, dict[str, Any]] = field(default_factory=dict)
    excluded: dict[str, str] = field(default_factory=dict)
    tips: dict[str, datetime] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)  # the latest failed attempt's reason
    morning: dict[str, dict[str, Any]] = field(default_factory=dict)


def read_state(records: Sequence[Mapping[str, Any]]) -> State:
    state = State()
    for line in records:
        kind, event_id, data = line["kind"], line["event_id"], line["data"]
        if kind == "saved":
            state.saved[event_id] = dict(line)
        elif kind == "excluded":
            state.excluded[event_id] = data["reason"]
        elif kind in ("seen", "tip_changed"):
            state.tips[event_id] = datetime.fromisoformat(data["tip_utc"])
        elif kind == "failed":
            state.failed[event_id] = data["reason"]
        elif kind == "morning":
            state.morning[data["date_et"]] = data
    return state


def observe(root: Path, games: Sequence[Game], clock: Clock) -> None:
    """Record each game on first sight, each change of tip time, and a postponement."""
    state = read_state(chainlog.verify(root))
    for game in games:
        data = {"tip_utc": game.tip_utc.isoformat(), "date_et": game.date_et}
        old = state.tips.get(game.event_id)
        if old is None:
            chainlog.append(root, "seen", game.event_id, data, now=clock())
        elif old != game.tip_utc:
            data["old_tip_utc"] = old.isoformat()
            chainlog.append(root, "tip_changed", game.event_id, data, now=clock())
        cancelled = game.status in CANCELLED_STATUS
        if cancelled and game.event_id not in state.saved and state.failed.get(game.event_id) != "CANCELLED":
            chainlog.append(root, "failed", game.event_id, {"reason": "CANCELLED"}, now=clock())


def finalize(root: Path, clock: Clock) -> None:
    """Close the games that can no longer be saved. Nothing is ever backfilled."""
    state = read_state(chainlog.verify(root))
    games = root / chainlog.GAMES
    if games.is_dir():
        for folder in games.iterdir():
            name = folder.name
            # A pass died between renaming the folder and logging it. Not an edit: leave the game out.
            if not name.startswith(".") and name not in state.saved and name not in state.excluded:
                chainlog.append(root, "excluded", name, {"reason": "INTERRUPTED_SAVE"}, now=clock())
                state.excluded[name] = "INTERRUPTED_SAVE"
    for event_id, tip in state.tips.items():
        if event_id in state.saved or event_id in state.excluded or clock() <= tip + FINAL_AFTER:
            continue
        last = state.failed.get(event_id)
        reason = "MISSED_WINDOW" if last is None else last if last == "CANCELLED" else "FORECAST_FAILED"
        chainlog.append(root, "excluded", event_id, {"reason": reason}, now=clock())


# ------------------------------------------------------------------ saving


def _csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode()


def save_game(root: Path, copy: Path, game: Game, made: Made, *, freeze_sha256: str, clock: Clock) -> None:
    """Write one game's folder twice and its ``saved`` line, once and only while the clock is before tip."""
    final = root / chainlog.GAMES / game.event_id
    records = chainlog.verify(root)
    if final.exists() or game.event_id in read_state(records).saved:
        raise AlreadySaved(game.event_id)
    if any(sorted(t["model"]) != sorted(MODELS) for t in (made.rows, made.forms, made.forecasts)):
        raise ValueError("a save needs all three models")
    temp = final.with_name(f".tmp-{game.event_id}")
    shutil.rmtree(temp, ignore_errors=True)  # never renamed, so never saved
    temp.mkdir(parents=True)
    try:
        rows = made.rows.drop(columns=["home_score", "away_score"], errors="ignore")
        chainlog._write(temp / "rows.csv", _csv(rows))
        chainlog._write(temp / "form.csv", _csv(made.forms))
        chainlog._write(temp / "forecasts.csv", _csv(made.forecasts))
        joint_hashes = dict(made.write_joint(temp / "distribution.npz"))
        with open(temp / "distribution.npz", "r+b") as handle:
            os.fsync(handle.fileno())
        saved = clock()
        meta = {
            **made.meta,
            "event_id": game.event_id,
            "date_et": game.date_et,
            "tip_utc": game.tip_utc.isoformat(),
            "saved_utc": saved.isoformat(),
            "flags": list(made.flags),
            "distribution_sha256": joint_hashes,
            "freeze_manifest_sha256": freeze_sha256,
        }
        blob = json.dumps(meta, indent=1, sort_keys=True, allow_nan=False).encode()
        chainlog._write(temp / "meta.json", blob)
        sums = chainlog.write_sums(temp)
        if clock() >= game.tip_utc:  # the last look at the clock before the forecast becomes real
            raise TooLate(game.event_id)
        if behind(records, clock()):
            raise ClockBehind
        os.rename(temp, final)  # not os.replace: an existing save must never be overwritten
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    data = {
        "tip_utc": game.tip_utc.isoformat(),
        "saved_utc": saved.isoformat(),
        "files_sha256": sums,
        "flags": list(made.flags),
    }
    chainlog.verify_game(root, {"event_id": game.event_id, "data": data})  # read back
    mirror_save(root, copy, game.event_id, sums)
    chainlog.append(root, "saved", game.event_id, data, now=clock())
    mirror(root, copy)


# ------------------------------------------------------------------ passes


def _et(moment: datetime) -> str:
    return moment.astimezone(EASTERN).date().isoformat()


def morning_pass(
    root: Path,
    freeze: Path,
    manifest: Path,
    forecaster: Forecaster,
    schedule: Callable[[str], list[Game]],
    *,
    copy: Path | None = None,
    clock: Clock = utc_now,
) -> None:
    """Check every past save, record today's slate, and build the history the tip passes read."""
    with pass_lock(root):
        records = open_log(root, freeze, manifest, clock)
        copy = copy or Path(records[0]["data"]["copy_root"])
        mirror(root, copy)  # before any new line: a longer copy means lines were lost
        for line in read_state(records).saved.values():
            chainlog.verify_game(root, line)
            mirror_save(root, copy, line["event_id"], line["data"]["files_sha256"])
        date_et = _et(clock())
        games = schedule(date_et)
        observe(root, games, clock)
        finalize(root, clock)
        if not games or date_et in read_state(chainlog.verify(root)).morning:
            mirror(root, copy)
            return
        began = time.monotonic()
        try:
            built = forecaster.build(date_et)
        except NotReady:
            _logger.warning("earlier games have not finished: run the morning pass again later")
            mirror(root, copy)
            return
        data = {**built, "date_et": date_et, "seconds": round(time.monotonic() - began, 1)}
        chainlog.append(root, "morning", None, data, now=clock())
        mirror(root, copy)


def tip_pass(
    root: Path,
    freeze: Path,
    manifest: Path,
    forecaster: Forecaster,
    schedule: Callable[[str], list[Game]],
    *,
    copy: Path | None = None,
    clock: Clock = utc_now,
) -> None:
    with pass_lock(root):
        records = open_log(root, freeze, manifest, clock)
        freeze_sha256 = records[0]["data"]["freeze_manifest_sha256"]
        copy = copy or Path(records[0]["data"]["copy_root"])
        mirror(root, copy)
        now = clock()
        games = [g for d in sorted({_et(now), _et(now + WINDOW_MAX)}) for g in schedule(d)]
        observe(root, games, clock)
        finalize(root, clock)
        histories: dict[str, Any] = {}
        for game in sorted(games, key=lambda g: g.tip_utc):
            if clock() - now > TIP_BUDGET:
                break
            state = read_state(chainlog.verify(root))
            if game.event_id in state.saved or game.event_id in state.excluded:
                continue
            lead = game.tip_utc - clock()
            if not WINDOW_MIN <= lead <= WINDOW_MAX:
                continue
            if game.state != "pre" or game.status in CANCELLED_STATUS:
                continue
            built = state.morning.get(game.date_et)
            if built is None:  # never build inside the window: it takes longer than a pass has
                chainlog.append(root, "failed", game.event_id, {"reason": "NO_MORNING_STATE"}, now=clock())
                continue
            try:
                if game.date_et not in histories:
                    histories[game.date_et] = forecaster.load(game.date_et, built)
                made = forecaster.forecast(game, histories[game.date_et])
                save_game(root, copy, game, made, freeze_sha256=freeze_sha256, clock=clock)
            except (Halt, ClockBehind, chainlog.ChainError):
                raise
            except TooLate:
                chainlog.append(
                    root, "excluded", game.event_id, {"reason": "TIP_PASSED_AT_SAVE"}, now=clock()
                )
            except Exception as error:  # noqa: BLE001 - one game must not cost the others theirs
                # The type only: a message could carry a forecast or a result.
                reason = f"ERROR_{type(error).__name__}"
                _logger.warning("game %s not saved: %s", game.event_id, reason)
                chainlog.append(root, "failed", game.event_id, {"reason": reason}, now=clock())
        mirror(root, copy)


def peak_memory_mb() -> dict[str, float] | None:
    """Peak working set and peak commit: this host runs out of commit first."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (f"size{i}", ctypes.c_size_t) for i in range(8)
        ]

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    counters = Counters(cb=ctypes.sizeof(Counters))
    if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return {"working_set": round(counters.size0 / 2**20, 1), "commit": round(counters.size7 / 2**20, 1)}


def status(root: Path) -> dict[str, Any]:
    """Counts and reasons only: no forecast, result or error."""
    records = chainlog.verify(root)
    state = read_state(records)
    closed = state.saved.keys() | state.excluded.keys()
    passes = {p.stem[5:]: json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("last_*.json"))}
    return {
        "last_passes": passes,
        "started_utc": records[0]["utc"] if records else None,
        "in_test": records[0]["data"]["in_test"] if records else None,
        "halted": (root / HALT).exists(),
        "games_saved": len(state.saved),
        "games_excluded": dict(Counter(state.excluded.values())),
        "games_open": len(state.tips.keys() - closed),
        "failed_attempts": dict(Counter(r["data"]["reason"] for r in records if r["kind"] == "failed")),
        # The part before the colon: what follows names games and reasons, one key per game.
        "flags": dict(
            Counter(f.split(":")[0] for line in state.saved.values() for f in line["data"]["flags"])
        ),
    }


# ------------------------------------------------------------------ heads and health


def record_pass(root: Path, command: str, began_utc: datetime, code: int, heads: Path | None) -> None:
    """One line a pass: time, type, exit, chain head, length and saved count. Never a forecast."""
    try:
        records = chainlog.verify(root)
        head, length = (records[-1]["hash"], len(records)) if records else ("", 0)
        saved = sum(r["kind"] == "saved" for r in records)
    except chainlog.ChainError:
        head, length, saved = "broken", "", ""
    line = {"utc": began_utc.isoformat(), "pass": command, "exit": code}
    with open(root / PASSES, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(line) + "\n")
    if heads is None:
        return
    try:
        heads.parent.mkdir(parents=True, exist_ok=True)
        new = not heads.exists()
        with open(heads, "a", encoding="utf-8", newline="\n") as handle:
            if new:
                handle.write("utc,pass,exit,chain_head,chain_length,saved_rows\n")
            handle.write(f"{line['utc']},{command},{code},{head},{length},{saved}\n")
    except OSError as error:  # an outside record only: never a reason to stop the test
        _logger.warning("chain head not written: %s", type(error).__name__)


def _ran(root: Path) -> list[datetime]:
    """Start times of the tip passes that finished cleanly."""
    path, found = root / PASSES, []
    for text in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        try:
            line = json.loads(text)
        except json.JSONDecodeError:
            continue  # cut off by a crash
        if line["pass"] == "tip" and line["exit"] == 0:
            found.append(datetime.fromisoformat(line["utc"]))
    return found


def copy_problem(root: Path, copy: Path, records: Sequence[Mapping[str, Any]], now: datetime) -> str | None:
    try:
        first, second = (root / chainlog.CHAIN).read_bytes(), (copy / chainlog.CHAIN).read_bytes()
        whole = first[: first.rfind(b"\n") + 1]
        have = second.count(b"\n")
        if not whole.startswith(second) or (second and not second.endswith(b"\n")):
            return "the second copy of the log differs from the log"
        if have < len(records) and now - datetime.fromisoformat(records[have]["utc"]) > COPY_LAG:
            return f"the second copy of the log is {len(records) - have} line(s) behind"
        bad = 0
        for line in read_state(records).saved.values():
            try:
                chainlog.verify_game(copy, line)
            except chainlog.ChainError:
                bad += 1
    except OSError as error:
        return f"the second copy cannot be read: {type(error).__name__}"
    return f"the second copy of {bad} saved game(s) is missing or changed" if bad else None


def health(
    root: Path, schedule: Callable[[str], list[Game]], *, copy: Path | None = None, clock: Clock = utc_now
) -> str | None:
    """None when healthy, else one line. Looks at yesterday and today (ET). Writes nothing."""
    if (root / HALT).exists():
        return f"HALT: {(root / HALT).read_text(encoding='utf-8').strip()}"
    try:
        records = chainlog.verify(root)
    except chainlog.ChainError as error:
        return f"the log is broken: {error}"
    if not records:
        return f"the test is not started under {root}"
    if (root / chainlog.READ_STARTED).exists():
        return None  # the test is over: there is nothing left to watch
    state, started = read_state(records), datetime.fromisoformat(records[0]["utc"])
    now, ran = clock(), _ran(root)
    if lag := behind(records, now):
        return f"the clock is {int(lag.total_seconds() // 60)} minutes behind the last log line"
    if problem := copy_problem(root, copy or Path(records[0]["data"]["copy_root"]), records, now):
        return problem
    today = now.astimezone(EASTERN)
    for day in (today.date() - timedelta(days=1), today.date()):
        date_et = day.isoformat()
        try:
            games = schedule(date_et)
        except Exception as error:  # noqa: BLE001 - an unreadable schedule is the finding
            return f"cannot read the schedule of {date_et}: {type(error).__name__}"
        games = [g for g in games if g.status not in CANCELLED_STATUS and g.tip_utc - WINDOW_MAX >= started]
        if not games:
            continue
        noon = datetime(day.year, day.month, day.day, MORNING_DUE_HOUR, tzinfo=EASTERN)
        if date_et not in state.morning and now >= min(noon, min(g.tip_utc for g in games) - WINDOW_MAX):
            return f"no completed morning pass for {date_et}"
        closed = [g for g in games if now > g.tip_utc - WINDOW_MIN]
        unseen = [g for g in closed if not any(g.tip_utc - WINDOW_MAX <= t <= g.tip_utc for t in ran)]
        if unseen:
            return f"no tip pass inside the window of {len(unseen)} game(s) on {date_et}"
        if unsaved := [g for g in closed if g.event_id not in state.saved]:
            return f"{len(unsaved)} game(s) on {date_et} were not saved"
    return None


# ------------------------------------------------------------------ the real sources


def espn_games(date_et: str) -> list[Game]:
    """Identity, tip time and status only: the same payload carries odds and scores."""
    from model_prediction.data_sources.espn import ESPNClient
    from scripts.nba_research.pure_prob_v1 import inputs

    scheduled, _ = inputs.espn_schedule(date_et)
    states = {}
    for event in ESPNClient().scoreboard("NBA", date_et).get("events") or []:
        kind = (event.get("status") or {}).get("type") or {}
        states[str(event.get("id"))] = (str(kind.get("state")), str(kind.get("name")))
    return [
        Game(g.event_id, date_et, inputs.tip_of(g), *states.get(g.event_id, ("unknown", "unknown")))
        for g in scheduled
    ]


class Candidates:
    """The one place that knows the candidates module (INTERFACE.md)."""

    def __init__(self, freeze: Path, listed: set[str] | None = None) -> None:
        from scripts.nba_research.pure_prob_forward import candidates

        self.cd, self.freeze, self._report = candidates, freeze, None
        self.listed = listed  # the manifest's files; None for a dry run from the working tree

    def _check_code(self) -> None:
        if self.listed is not None and (outside := guard.strays(sys.modules, REPO, self.listed)):
            raise Halt(f"code outside the frozen copy was loaded: {', '.join(outside[:5])}")

    def _history_file(self, date_et: str) -> Path:
        return self.cd.HISTORY / f"{date_et}_{chainlog.sha256_file(self.freeze)[:12]}" / "history.pkl"

    def _history(self, date_et: str) -> Any:
        try:
            return self.cd.build_history(date_et, freeze=self.freeze)
        except (self.cd.NotFrozen, self.cd.PastRowsChanged, self.cd.FrozenMismatch) as error:
            raise Halt(f"{type(error).__name__}: {error}") from None
        except self.cd.NotReady:
            raise NotReady from None

    def build(self, date_et: str) -> Mapping[str, Any]:
        history = self._history(date_et)
        self._check_code()
        return {"history_sha256": dict(history.sha256)}

    def load(self, date_et: str, built: Mapping[str, Any]) -> Any:
        saved = self._history_file(date_et)
        if not (
            saved.is_file() and saved.with_name("history.sha256").is_file()
        ):  # it would rebuild in the window
            raise FileNotFoundError("the morning history is gone")
        history = self._history(date_et)
        if dict(history.sha256) != built["history_sha256"]:
            raise Halt(f"the history of {date_et} is not the one the morning pass logged")
        return history

    def forecast(self, game: Game, history: Any) -> Made:
        if self._report is None:
            from scripts.nba_research.pure_prob_v1 import inputs

            self._report = inputs.injury_reports()
        try:
            # The live tip: a moved game gets its inputs as at the new tip minus 60 minutes.
            one = self.cd.forecast_game(game.event_id, history, self._report, tip_utc=game.tip_utc)
        except (self.cd.NotFrozen, self.cd.PastRowsChanged, self.cd.FrozenMismatch) as error:
            raise Halt(f"{type(error).__name__}: {error}") from None
        self._check_code()  # imports made while forecasting count too, so before anything is saved
        if datetime.fromisoformat(one.as_of_utc) != game.tip_utc - WINDOW_MAX:
            raise ValueError("the inputs are not as at tip minus 60 minutes")
        each = [(name, one.models[name]) for name in MODELS]
        scalars = (
            "margin_centre", "total_centre", "margin_var", "total_var", "p_home",
            "margin_mean", "total_mean", "margin_sd", "total_sd",
        )  # fmt: skip
        forecasts = pd.DataFrame(
            [
                {"model": name, "event_id": game.event_id}
                | {key: getattr(model, key) for key in scalars}
                | {"facts": json.dumps(list(model.facts))}
                for name, model in each
            ]
        )
        return Made(
            rows=pd.concat([m.row.assign(model=n) for n, m in each], ignore_index=True),
            forms=pd.concat([m.form.assign(model=n) for n, m in each], ignore_index=True),
            forecasts=forecasts,
            write_joint=lambda path: self.cd.write_joint(path, one),
            flags=list(one.flags),
            meta={
                "as_of_utc": one.as_of_utc,
                "made_utc": one.made_utc,
                "report_published_utc": one.report_published_utc,
                "report_fetched_utc": one.report_fetched_utc,
                "input_sha256": dict(one.input_sha256),
            },
        )


def default_root() -> Path:
    from model_prediction.runtime_paths import RuntimePaths

    return RuntimePaths.resolve(require_external_runtime=True).runtime_root / "research" / "nba_pure_forward"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("start", "morning", "tip", "status", "check"))
    parser.add_argument("--heads", type=Path, help="the chain-head file in the working tree (.csv)")
    parser.add_argument("--root", type=Path, help="a separate folder, outside the test (dry run)")
    parser.add_argument("--copy", type=Path, help="the second copy, if its drive moved since the start")
    parser.add_argument("--freeze", type=Path, default=FREEZE, help="a trial freeze for a dry run")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--approved-by", help="required by start")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from model_prediction.stealth_runtime import enable_background_priority

    if args.command == "check":
        logging.getLogger().setLevel(logging.ERROR)  # one line out
        try:
            reason = environment_problem() or health(args.root or default_root(), espn_games, copy=args.copy)
        except Exception as error:  # noqa: BLE001 - a check that cannot run is not healthy
            reason = f"the check failed: {type(error).__name__}"
        print(reason or "healthy")
        return 1 if reason else 0
    enable_background_priority()
    real = default_root()
    root = args.root or real
    if args.command == "status":
        try:
            print(json.dumps(status(root), indent=1))
        except chainlog.ChainError as error:
            print(f"the log is broken, tell the person: {error}")
            return EXIT_HALTED
        return 0
    if args.command == "start" and not args.approved_by:
        parser.error("start needs --approved-by")

    # Both resolved: a junction must not turn the check off. A working-tree pass on the real folder would
    # halt the test for good after the first edit of a live file, so only the frozen copy may write there.
    if root.resolve() == real.resolve() and not REPO.is_relative_to(real.resolve()):
        parser.error(f"the real test runs only from the frozen copy under {real}")
    # Refused, not halted: a pass started with the wrong python says nothing about the test itself.
    if guard.in_snapshot(REPO) and not guard.on_test_venv(real):
        parser.error(f"run this with the test's own python under {real / 'venv'}")

    def work() -> None:
        freeze, manifest = args.freeze.resolve(), args.manifest.resolve()
        if guard.in_snapshot(REPO) and (differs := guard.env_differences(REPO / guard.PIP_FREEZE)):
            raise Halt(f"the environment is not the frozen one: {', '.join(differs[:5])}")
        if args.command == "start":
            in_test = root.resolve() == real.resolve()
            copy = args.copy or chainlog.copy_root(root, real)
            start(root, freeze, manifest, approved_by=args.approved_by, in_test=in_test, copy=copy)
        else:
            run = morning_pass if args.command == "morning" else tip_pass
            # Any copy that is not a git working tree is a frozen copy, a trial one included.
            listed = None
            if guard.in_snapshot(REPO):
                listed = set(json.loads(manifest.read_text(encoding="utf-8"))["files"])
            run(root, freeze, manifest, Candidates(freeze, listed), espn_games, copy=args.copy)

    return run_logged(root, args.command, work, args.heads.resolve() if args.heads else None)


def environment_problem() -> str | None:
    """For ``check``: the frozen copy's python and packages, read without writing anything."""
    if not guard.in_snapshot(REPO):
        return None
    if not guard.on_test_venv(default_root()):
        return "not running on the test's own python"
    differs = guard.env_differences(REPO / guard.PIP_FREEZE)
    return f"the environment is not the frozen one: {', '.join(differs[:5])}" if differs else None


def run_logged(root: Path, command: str, work: Callable[[], None], heads: Path | None = None) -> int:
    """A scheduled task has no console: every pass leaves its outcome under the root."""
    root.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(root / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(process)d %(message)s"))
    _logger.addHandler(handler)
    _logger.setLevel(logging.INFO)
    began, began_utc, code = time.monotonic(), utc_now(), 1
    _logger.info("%s pass started", command)
    try:
        work()
        code = 0
    except Locked:
        code = EXIT_LOCKED
    except ReadStarted:
        code = 0
        _logger.info("the sealed read has started: nothing more is saved or logged")
    except ClockBehind:
        code = EXIT_CLOCK
        _logger.error("the clock is behind the last log line: nothing saved, tell the person")
    except (Halt, chainlog.ChainError) as error:
        code = EXIT_HALTED
        if not (root / HALT).exists():
            (root / HALT).write_text(f"{utc_now().isoformat()} {error}\n", encoding="utf-8")
        _logger.error("HALTED, tell the person: %s", error)
    except SystemExit as error:
        _logger.error("%s", error)
        raise
    except Exception as error:  # noqa: BLE001 - recorded, and the pass still exits 1
        # The type and the places only: a message could carry a forecast or a result.
        places = " < ".join(
            f"{Path(f.filename).name}:{f.lineno}" for f in reversed(traceback.extract_tb(error.__traceback__))
        )
        _logger.error("%s pass crashed: %s at %s", command, type(error).__name__, places)
    finally:
        seconds, peak = round(time.monotonic() - began, 1), peak_memory_mb()
        _logger.info("%s pass ended: exit %s, %ss, peak MB %s", command, code, seconds, peak)
        if code != EXIT_LOCKED:  # a skipped pass must not hide the last one that ran
            last = {"utc": utc_now().isoformat(), "exit": code, "seconds": seconds, "peak_mb": peak}
            (root / f"last_{command}.json").write_text(json.dumps(last), encoding="utf-8")
            record_pass(root, command, began_utc, code, heads)
        _logger.removeHandler(handler)
        handler.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
