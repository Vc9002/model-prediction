"""Forward runner of the line-free NBA test: saves three models' forecasts before tip, once, and no results.

``python run_forward.py start --approved-by NAME``  opens the test (writes the first log line)
``python run_forward.py morning``                    builds the day's history and records the slate
``python run_forward.py tip``                        forecasts games 5 to 60 minutes from tip
``python run_forward.py status``                     counts and reasons only
``python run_forward.py check``                      read-only: exit 0 healthy, 1 with a one-line reason

``--heads FILE`` gets one line a pass on the real folder with the chain's head hash, so the nightly git sync
records it off this folder. It is a .csv because the sync leaves new .jsonl and .log files untracked. A pass
halts when the file names a line the log no longer has.

The real test runs from its frozen copy of the code (a snapshot under the runtime root with this file's repo
layout) on its own venv, ``<root>/venv``, as ``python -I -B``: every pass checks the manifest's hashes and
halts if code loaded from anywhere but the listed files and the interpreter's own folders, or Python or any
package differs from ``pip_freeze.txt``. ``--working-tree`` turns these guards off for a dry run from the
repo, and is refused for the real folder. A second ``start``, another ``--freeze``/``--manifest`` path and a
``--copy`` holding another log are refused without a halt.

Every save and the log are written a second time on another drive (``chainlog.COPY_ROOT``). A failed copy
never costs the first save: ``check`` reports it and the morning pass writes a missing game copy again.
A clock more than 5 minutes behind the last log line or pass saves and logs nothing (exit 3).

Each pass appends to ``run.log`` under the root and leaves ``last_<pass>.json`` (time, exit code, seconds,
peak memory), which ``status`` shows.

``--root DIR`` runs against a separate folder (a dry run): its lines are marked as not part of the test, and
its history is built under it.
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
from functools import partial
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
LOOKBACK = timedelta(days=7)  # how far back ``check`` looks
HEADS_FAILED = "heads_failed"  # when a chain head was last not written
KNOWN_SEASON_TYPES = (1, 2, 3, 4, 5)  # ESPN's: preseason, regular, post, off and play-in
SCHEDULED_SEASON_TYPES = (2, 3, 5)  # the ones inputs.espn_schedule keeps
SEASON_DAYS = ((10, 19), (6, 22))  # month and day: opening night to the last possible Finals game
NO_GAME_DATES = frozenset({"2026-11-26", "2026-12-24", "2027-11-25", "2027-12-24"})  # Thanksgiving, Dec 24
# In the test folder, one date a line: days a person confirmed had no games. It only quiets ``check``.
CONFIRMED_NO_GAMES = "confirmed_no_games.txt"
EXIT_HALTED = 2
EXIT_CLOCK = 3
EXIT_LOCKED = 75

Clock = Callable[[], datetime]


class Halt(Exception):
    """A frozen file, a past row or the log changed: stop and tell the person."""


class Locked(Exception):
    pass


class ScheduleError(Exception):
    """The scoreboard payload is not one."""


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


def recorded_time(root: Path, heads: Path | None) -> datetime | None:
    """The latest pass time outside the log: a pass that wrote no log line still saw that time."""
    texts = []
    for path in (root / PASSES, heads):
        try:
            if path is not None:
                lines = path.read_text(encoding="utf-8", errors="replace").split("\n")[:-1]
                texts += [(path == heads, line) for line in lines]
        except OSError:  # missing or held open: the log's own time still guards the pass
            continue
    found = []
    for is_head, line in texts:
        try:
            moment = datetime.fromisoformat(line.split(",")[0] if is_head else json.loads(line)["utc"])
        except (ValueError, KeyError, TypeError):
            continue
        if moment.tzinfo is not None:
            found.append(moment)
    return max(found, default=None)


def behind(
    records: Sequence[Mapping[str, Any]], now: datetime, recorded: datetime | None = None
) -> timedelta | None:
    """How far the clock is behind the latest recorded time, once that is more than the slack."""
    latest = datetime.fromisoformat(records[-1]["utc"])
    lag = max(latest, recorded or latest) - now
    return lag if lag > CLOCK_SLACK else None


def _first_line(folder: Path) -> bytes:
    try:
        with open(folder / chainlog.CHAIN, "rb") as handle:
            line = handle.readline()
    except OSError:
        return b""
    return line if line.endswith(b"\n") else b""


def another_log(root: Path, copy: Path) -> bool:
    """The copy folder holds some other test's log: its first line is not this one's."""
    theirs = _first_line(copy)
    return bool(theirs) and theirs != _first_line(root)


def choose_copy(root: Path, records: Sequence[Mapping[str, Any]], override: Path | None) -> Path:
    if override is None:
        return Path(records[0]["data"]["copy_root"])
    if another_log(root, override):
        raise SystemExit(f"--copy {override} holds another log")
    return override


def mirror(root: Path, copy: Path) -> None:
    """Copy the log. A copy that cannot be written is logged.

    One with more lines of this log than the log itself has means lines were lost, and halts.
    """
    try:
        chainlog.mirror_log(root, copy)
    except chainlog.CopyAhead:
        if not another_log(root, copy):
            raise
        _logger.warning("the second copy folder holds another log: not written")
    except OSError as error:
        _logger.warning("second copy of the log not written: %s", type(error).__name__)


def mirror_save(root: Path, copy: Path, event_id: str, files_sha256: str) -> None:
    try:
        chainlog.copy_game(root, copy, event_id, files_sha256)
    except (OSError, chainlog.ChainError) as error:  # the first save is kept either way
        _logger.warning("second copy of game %s not written: %s", event_id, type(error).__name__)


def _head_fields(heads: Path) -> Iterator[tuple[str, str, int]]:
    """``(utc, chain_head, chain_length)`` of every chain-head row that names a line of a log."""
    text = heads.read_bytes().decode("utf-8", errors="replace")
    for line in text[: text.rfind("\n") + 1].splitlines()[1:]:  # a row cut off by a crash is dropped
        fields = line.split(",")
        if len(fields) != 6 or fields[3] == "broken":
            continue
        try:
            if (length := int(fields[4])) > 0:  # zero: a pass before any start
                yield fields[0], fields[3], length
        except ValueError:
            continue


def head_rows(heads: Path, records: Sequence[Mapping[str, Any]]) -> list[tuple[str, int]]:
    """``(chain_head, chain_length)`` of every chain-head row written since the log started."""
    started, found = datetime.fromisoformat(records[0]["utc"]), []
    for utc, head, length in _head_fields(heads):
        try:
            # The start row carries its pass's start time, which is before the start line's.
            if head == records[0]["hash"] or datetime.fromisoformat(utc) >= started:
                found.append((head, length))
        except (ValueError, TypeError):  # TypeError: a time without a zone
            continue
    return found


def cut_log(records: Sequence[Mapping[str, Any]], rows: Sequence[tuple[str, int]]) -> bool:
    """A chain-head row names a line the log does not have: lines were removed or rewritten."""
    return any(not 0 < n <= len(records) or records[n - 1]["hash"] != head for head, n in rows)


def open_log(
    root: Path, freeze: Path, manifest: Path, clock: Clock, heads: Path | None = None
) -> list[dict[str, Any]]:
    """The checked log of a started, unhalted, unread test whose frozen files are unchanged."""
    if (root / HALT).exists():
        raise Halt(f"halted earlier: {(root / HALT).read_text(encoding='utf-8').strip()}")
    records = chainlog.verify(root)
    if not records:
        raise SystemExit(f"{root} is not started: run `start` first")
    first = records[0]["data"]
    # A mistyped path says nothing about the test, so it is refused. A changed file at the same path halts.
    for path, key in ((freeze, "freeze_path"), (manifest, "manifest_path")):
        if path.resolve() != Path(first[key]):
            raise SystemExit(f"the test was started with {first[key]}, not {path}")
    check_frozen(freeze, manifest, first)
    if (root / chainlog.READ_STARTED).exists():
        raise ReadStarted
    if behind(records, clock(), recorded_time(root, heads)):
        raise ClockBehind
    if heads is not None:
        try:
            rows = head_rows(heads, records)
        except OSError:  # a missing outside record is for ``check`` to report
            rows = []
        if cut_log(records, rows):
            raise Halt(f"{heads.name} has a line the log does not have: the log was cut or rewritten")
    return records


def start(
    root: Path,
    freeze: Path,
    manifest: Path,
    *,
    approved_by: str,
    in_test: bool,
    copy: Path | None = None,
    heads: Path | None = None,
    clock: Clock = utc_now,
) -> dict[str, Any]:
    """Every refusal here is without a halt: nothing that goes wrong before the start line ends the test."""
    copy = copy or root.with_name(f"{root.name}_copy")
    with pass_lock(root):
        if (root / HALT).exists():
            raise SystemExit(f"{root} is halted")
        if chainlog.verify(root):
            raise SystemExit(f"{root} is already started")
        if _first_line(copy):
            raise SystemExit(f"the second copy folder {copy} already holds a log")
        # The sealed read refuses rows of an earlier log, and there is no removing them once it has.
        if heads is not None and heads.is_file() and next(_head_fields(heads), None):
            raise SystemExit(f"{heads} holds the rows of an earlier log: move it aside before the start")
        listed = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        if absent := sorted(set(GUARDED) - set(listed)):
            raise SystemExit(f"the manifest does not list {absent}")
        data = {
            "freeze_sha256": chainlog.sha256_file(freeze),
            "freeze_manifest_sha256": chainlog.sha256_file(manifest),
            "freeze_path": str(freeze.resolve()),
            "manifest_path": str(manifest.resolve()),
            "approved_by": approved_by,
            "in_test": in_test,
            "copy_root": str(copy),
        }
        try:
            check_frozen(freeze, manifest, data)
        except Halt as error:
            raise SystemExit(str(error)) from None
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


def tip_passed_in_log(
    game: Game, records: Sequence[Mapping[str, Any]], recorded: datetime | None = None
) -> bool:
    """A line or a pass already saw a time at or after this tip, whatever the clock says now."""
    latest = max(datetime.fromisoformat(r["utc"]) for r in records)
    return game.tip_utc <= max(latest, recorded or latest)


def save_game(
    root: Path,
    copy: Path,
    game: Game,
    made: Made,
    *,
    freeze_sha256: str,
    clock: Clock,
    recorded: datetime | None = None,
) -> None:
    """Write one game's folder twice and its ``saved`` line, once and only while the clock is before tip."""
    final = root / chainlog.GAMES / game.event_id
    records = chainlog.verify(root)
    if final.exists() or game.event_id in read_state(records).saved:
        raise AlreadySaved(game.event_id)
    if tip_passed_in_log(game, records, recorded):
        raise TooLate(game.event_id)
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
    heads: Path | None = None,
    clock: Clock = utc_now,
) -> None:
    """Check every past save, record today's slate, and build the history the tip passes read."""
    with pass_lock(root):
        records = open_log(root, freeze, manifest, clock, heads)
        copy = choose_copy(root, records, copy)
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
    heads: Path | None = None,
    clock: Clock = utc_now,
) -> None:
    with pass_lock(root):
        records = open_log(root, freeze, manifest, clock, heads)
        freeze_sha256 = records[0]["data"]["freeze_manifest_sha256"]
        recorded = recorded_time(root, heads)
        copy = choose_copy(root, records, copy)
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
            if tip_passed_in_log(game, chainlog.verify(root), recorded):
                chainlog.append(
                    root, "excluded", game.event_id, {"reason": "TIP_BEFORE_LOG_TIME"}, now=clock()
                )
                continue
            built = state.morning.get(game.date_et)
            if built is None:  # never build inside the window: it takes longer than a pass has
                chainlog.append(root, "failed", game.event_id, {"reason": "NO_MORNING_STATE"}, now=clock())
                continue
            try:
                if game.date_et not in histories:
                    histories[game.date_et] = forecaster.load(game.date_et, built)
                made = forecaster.forecast(game, histories[game.date_et])
                save_game(root, copy, game, made, freeze_sha256=freeze_sha256, clock=clock, recorded=recorded)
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
    try:
        with open(root / PASSES, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(line) + "\n")
    except OSError as error:
        _logger.warning("pass history not written: %s", type(error).__name__)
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
        try:
            (root / HEADS_FAILED).write_text(line["utc"], encoding="utf-8")
        except OSError:
            _logger.warning("nor could that failure be recorded")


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
        # The copy first: a pass running now only appends, so the log read after holds all of it.
        second, first = (copy / chainlog.CHAIN).read_bytes(), (root / chainlog.CHAIN).read_bytes()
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


def heads_problem(
    root: Path, heads: Path | None, records: Sequence[Mapping[str, Any]], now: datetime
) -> list[str]:
    found = []
    try:
        failed = datetime.fromisoformat((root / HEADS_FAILED).read_text(encoding="utf-8").strip())
        if now - failed <= LOOKBACK:
            found.append(f"a chain head could not be written on {failed.date()}")
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        found.append("the record of a failed chain-head write cannot be read")
    if heads is None:
        if records[0]["data"]["in_test"]:
            found.append("no chain-head file was given (--heads)")
        return found
    try:
        rows = head_rows(heads, records)
    except OSError as error:
        return [*found, f"the chain-head file cannot be read: {type(error).__name__}"]
    records = chainlog.verify(root)  # after the rows: a pass that just finished is not a cut log
    if cut_log(records, rows):
        return [*found, "the chain-head file has a line the log does not have: the log was cut or rewritten"]
    covered = max((n for _, n in rows), default=0)
    if covered < len(records) and now - datetime.fromisoformat(records[covered]["utc"]) > COPY_LAG:
        found.append(f"the chain-head file is {len(records) - covered} line(s) behind")
    return found


def saved_problem(root: Path, state: State, now: datetime) -> list[str]:
    changed, flagged, kinds = 0, 0, Counter()
    for line in state.saved.values():
        try:
            chainlog.verify_game(root, line)
        except (OSError, chainlog.ChainError):
            changed += 1
        data = line["data"]
        if data["flags"] and now - datetime.fromisoformat(data["saved_utc"]) <= LOOKBACK:
            flagged += 1
            kinds.update(f.split(":")[0] for f in data["flags"])
    found = [f"{changed} saved game(s) in the log folder are missing or changed"] if changed else []
    if flagged:
        named = ", ".join(f"{kind} x{n}" for kind, n in sorted(kinds.items()))
        found.append(f"{flagged} save(s) of the last {LOOKBACK.days} days have missing inputs: {named}")
    return found


def slate_problems(
    root: Path,
    state: State,
    schedule: Callable[[str], list[Game]],
    started: datetime,
    now: datetime,
) -> list[str]:
    """Every game the schedule or the log knows of, over the lookback: the log's games are checked even
    when the schedule no longer shows them."""
    found, ran = [], _ran(root)
    today = now.astimezone(EASTERN).date()
    days = [today - timedelta(days=back) for back in range(LOOKBACK.days, -1, -1)]
    slate = {event_id: (tip, False) for event_id, tip in state.tips.items()}
    for day in days:
        try:
            for game in schedule(day.isoformat()):
                slate[game.event_id] = (game.tip_utc, game.status in CANCELLED_STATUS)
        except Exception as error:  # noqa: BLE001 - an unreadable schedule is the finding
            found.append(f"cannot read the schedule of {day}: {type(error).__name__}")
    for day in days:
        date_et = day.isoformat()
        games = {
            event_id: tip
            for event_id, (tip, cancelled) in slate.items()
            if _et(tip) == date_et
            and tip - WINDOW_MAX >= started
            and not cancelled
            and "CANCELLED" not in (state.failed.get(event_id), state.excluded.get(event_id))
        }
        if not games:
            continue
        noon = datetime(day.year, day.month, day.day, MORNING_DUE_HOUR, tzinfo=EASTERN)
        if date_et not in state.morning and now >= min(noon, min(games.values()) - WINDOW_MAX):
            found.append(f"no completed morning pass for {date_et}")
        closed = {i: tip for i, tip in games.items() if now > tip - WINDOW_MIN}
        unseen = sum(not any(tip - WINDOW_MAX <= t <= tip for t in ran) for tip in closed.values())
        if unseen:
            found.append(f"no tip pass inside the window of {unseen} game(s) on {date_et}")
        if unsaved := len(closed.keys() - state.saved.keys()):
            found.append(f"{unsaved} game(s) on {date_et} were not saved")
    return found


def _confirmed_no_games(root: Path) -> set[str]:
    try:
        text = (root / CONFIRMED_NO_GAMES).read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return set()
    return {line.split()[0] for line in text.splitlines() if line.split()}


def _expects_games(date_et: str) -> bool:
    """A date in the season or playoffs that is not a known day off."""
    day = datetime.fromisoformat(date_et)
    opening, end = SEASON_DAYS
    in_season = (day.month, day.day) >= opening or (day.month, day.day) <= end
    return in_season and date_et not in NO_GAME_DATES


def health(
    root: Path,
    schedule: Callable[[str], list[Game]],
    *,
    copy: Path | None = None,
    heads: Path | None = None,
    unknown: set[str] | None = None,
    empty: set[str] | None = None,
    clock: Clock = utc_now,
) -> str | None:
    """None when healthy, else one line naming every problem found. Writes nothing.

    ``unknown`` is the set the schedule fills with season types it does not know, ``empty`` the one it
    fills with the dates ESPN lists no game on.
    """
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
    first = records[0]["data"]
    state, started = read_state(records), datetime.fromisoformat(records[0]["utc"])
    now, found = clock(), []
    if lag := behind(records, now, recorded_time(root, heads)):
        found.append(f"the clock is {int(lag.total_seconds() // 60)} minutes behind the latest recorded time")
    try:
        check_frozen(Path(first["freeze_path"]), Path(first["manifest_path"]), first)
    except (Halt, OSError, ValueError) as error:
        found.append(f"frozen files: {error}")
    found += saved_problem(root, state, now)
    if problem := copy_problem(root, copy or Path(first["copy_root"]), records, now):
        found.append(problem)
    found += heads_problem(root, heads, records, now)
    found += slate_problems(root, state, schedule, started, now)
    days = set(empty or ()) - _confirmed_no_games(root)
    if days := sorted(d for d in days if d >= _et(started) and _expects_games(d)):
        found.append(f"no games listed, confirm: {', '.join(days)} (then add to {root / CONFIRMED_NO_GAMES})")
    if unknown:
        found.append(f"unknown season type: {', '.join(sorted(unknown))}")
    return "; ".join(found) or None


# ------------------------------------------------------------------ the real sources


def _eligible(events: Sequence[dict], date_et: str) -> set[str]:
    """The ids espn_schedule must return for this scoreboard: its season types, ET date and 30 teams."""
    found = set()
    for event in events:
        competitors = (event.get("competitions") or [{}])[0].get("competitors") or []
        teams = [str((c.get("team") or {}).get("id")) for c in competitors]
        if (
            (event.get("season") or {}).get("type") in SCHEDULED_SEASON_TYPES
            and len(teams) == 2
            and all(t.isdigit() and int(t) <= 30 for t in teams)
            and _et(datetime.fromisoformat(str(event["date"]))) == date_et
        ):
            found.add(str(event["id"]))
    return found


def espn_games(date_et: str, unknown: set[str] | None = None, empty: set[str] | None = None) -> list[Game]:
    """Identity, tip time and status only: the same payload carries odds and scores.

    A payload without an events list is an error, never an empty slate.
    """
    from model_prediction.data_sources.espn import ESPNClient
    from scripts.nba_research.pure_prob_v1 import inputs

    payload = ESPNClient().scoreboard("NBA", date_et)
    events = payload.get("events") if isinstance(payload, dict) else None
    if not isinstance(events, list):
        raise ScheduleError(f"no events list in the scoreboard of {date_et}")
    states = {}
    for event in events:
        kind = (event.get("status") or {}).get("type") or {}
        states[str(event.get("id"))] = (str(kind.get("state")), str(kind.get("name")))
        season = (event.get("season") or {}).get("type")
        if season not in KNOWN_SEASON_TYPES:
            _logger.warning("unknown season type %s on %s", season, date_et)
            if unknown is not None:
                unknown.add(f"{season} on {date_et}")
    # espn_schedule asks ESPN again, and reads a bad second answer as a day without games.
    scheduled, _ = inputs.espn_schedule(date_et)
    if missing := _eligible(events, date_et) - {g.event_id for g in scheduled}:
        raise ScheduleError(f"{len(missing)} game(s) of {date_et} missing from the second scoreboard")
    if not scheduled and empty is not None:  # no events, or none of them this day's games
        empty.add(date_et)
    return [
        Game(g.event_id, date_et, inputs.tip_of(g), *states.get(g.event_id, ("unknown", "unknown")))
        for g in scheduled
    ]


class Candidates:
    """The one place that knows the candidates module (INTERFACE.md)."""

    def __init__(self, freeze: Path, listed: set[str] | None, history: Path) -> None:
        from scripts.nba_research.pure_prob_forward import candidates

        self.cd, self.freeze, self._report = candidates, freeze, None
        self.listed = listed  # the manifest's files; None for a dry run from the working tree
        candidates.HISTORY = history  # under this run's root, so a dry run never touches the test's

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
        return {
            "history_sha256": dict(history.sha256),
            "history_flags": list(history.flags),
            "results_through": history.results_through,
        }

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
    parser.add_argument(
        "--working-tree", action="store_true", help="dry run from the repo: no copy or environment guards"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from model_prediction.stealth_runtime import enable_background_priority

    guarded = not args.working_tree
    if args.command == "check":
        logging.getLogger().setLevel(logging.ERROR)  # one line out
        unknown: set[str] = set()
        empty: set[str] = set()
        try:
            root = args.root or default_root()
            if not guarded and root.resolve() == default_root().resolve():
                reason = "--working-tree cannot check the real test"
            else:
                reason = (environment_problem() if guarded else None) or health(
                    root,
                    partial(espn_games, unknown=unknown, empty=empty),
                    copy=args.copy,
                    heads=args.heads,
                    unknown=unknown,
                    empty=empty,
                )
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
    is_real = root.resolve() == real.resolve()
    if is_real and (not guarded or not REPO.is_relative_to(real.resolve())):
        parser.error(f"the real test runs only from the frozen copy under {real}")
    # Refused, not halted: a pass started with the wrong python says nothing about the test itself.
    if guarded and not guard.on_test_venv(real):
        parser.error(f"run this with the test's own python under {real / 'venv'}")
    # A dry run's chain heads would be read as lines the real log had lost.
    heads = args.heads.resolve() if args.heads and is_real else None

    def work() -> None:
        freeze, manifest = args.freeze.resolve(), args.manifest.resolve()
        if guarded and (differs := guard.env_differences(REPO / guard.PIP_FREEZE)):
            reason = f"the environment is not the frozen one: {', '.join(differs[:5])}"
            if args.command == "start" or not chainlog.verify(root):
                raise SystemExit(reason)  # nothing is started, so there is nothing to halt
            raise Halt(reason)
        if args.command == "start":
            copy = args.copy or chainlog.copy_root(root, real)
            start(
                root, freeze, manifest, approved_by=args.approved_by, in_test=is_real, copy=copy, heads=heads
            )
        else:
            run = morning_pass if args.command == "morning" else tip_pass
            listed = None
            if guarded:
                listed = set(json.loads(manifest.read_text(encoding="utf-8")).get("files", {}))
            forecaster = Candidates(freeze, listed, root / "history")
            run(root, freeze, manifest, forecaster, espn_games, copy=args.copy, heads=heads)

    return run_logged(root, args.command, work, heads)


def environment_problem() -> str | None:
    """For ``check``: the frozen copy's python and packages, read without writing anything."""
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
        _logger.error("the clock is behind a time already recorded: nothing saved, tell the person")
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
            try:  # bookkeeping must not fail a pass that has finished
                (root / f"last_{command}.json").write_text(json.dumps(last), encoding="utf-8")
                record_pass(root, command, began_utc, code, heads)
            except OSError as error:
                _logger.warning("the pass outcome was not recorded: %s", type(error).__name__)
        _logger.removeHandler(handler)
        handler.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
