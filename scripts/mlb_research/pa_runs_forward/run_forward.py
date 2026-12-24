"""The MLB new-games test's command line (plan sections 3 and 7). Every command prints counts only.

    python -I -B run_forward.py [--root DIR] COMMAND

The root is --root, else MODEL_PREDICTION_RUNTIME_ROOT/research/mlb_pa_runs_forward. Only that second folder
is the real test: any other gets its second copy beside it and writes no tracked file.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # -I leaves the script's own folder off the path

import hashes
import health
import mlb_log as log
import read_forward
import runner

DATA = HERE.parents[2] / "data" / "mlb_statsapi" / "game_snapshots.jsonl"
UNLOCKED = ("counts", "health")  # they change nothing the runs read
COMPUTING = ("start", "morning", "read")  # held to the pinned versions


def quiet() -> None:
    """One thread and below-normal priority; the capture and forecast processes inherit both."""
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x4000)


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    top.add_argument("--root", help="a folder for a dry run")
    commands = top.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="freeze the pre-2027 box scores and write the first line")
    start.add_argument("--data", default=str(DATA))
    morning = commands.add_parser("morning", help="the 09:00 ET run")
    morning.add_argument("--heads", type=Path, help="the tracked file that takes the chain heads")
    commands.add_parser("counts", help="what has been saved, as counts")
    window = commands.add_parser("set-window", help="fix the first counted date, once")
    window.add_argument("first", type=date.fromisoformat)
    window.add_argument("season_end", type=date.fromisoformat)
    longer = commands.add_parser("extend", help="record the 2028 season's last day")
    longer.add_argument("season_end", type=date.fromisoformat)
    code = commands.add_parser("accept-code", help="record an approved change to the runner or capture files")
    void = commands.add_parser("void", help="count one morning's forecasts as misses")
    void.add_argument("date", type=date.fromisoformat)
    for added in (longer, code, void):
        added.add_argument("--approver", required=True, help="who approved this")
        added.add_argument("--reason", required=True)
    commands.add_parser("read", help="the one sealed read")
    commands.add_parser("health", help="alert when something needs a person")
    return top


def _run(args: argparse.Namespace, root: Path, copy: Path, real: bool) -> int:
    if args.command in COMPUTING:
        runner.check_versions()
    if args.command == "morning":
        return runner.morning(
            root, copy, sleep=time.sleep, heads=(args.heads or runner.HEADS) if real else None
        )
    if args.command == "read":
        return read_forward.read(root, copy)
    if args.command == "health":
        return health.run(root, copy)
    if args.command == "counts":
        result = runner.counts(root)
    elif args.command == "start":
        result = runner.start(root, Path(args.data), copy)
    elif args.command == "set-window":
        result = runner.set_window(root, args.first, args.season_end)
    elif args.command == "extend":
        result = runner.extend(root, args.season_end, approver=args.approver, reason=args.reason)
    elif args.command == "accept-code":
        result = runner.accept_code(root, approver=args.approver, reason=args.reason)
    else:
        runner.void(root, args.date, approver=args.approver, reason=args.reason)
        result = {"voided": str(args.date)}
    print(json.dumps(result, indent=2, sort_keys=True))
    return runner.EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    runtime = os.environ.get("MODEL_PREDICTION_RUNTIME_ROOT")
    real_root = Path(runtime) / runner.TEST_FOLDER if runtime else None
    root = Path(args.root) if args.root else real_root
    if root is None:
        print("refused: give --root, or set MODEL_PREDICTION_RUNTIME_ROOT", file=sys.stderr)
        return runner.EXIT_FAILED
    copy = log.copy_root(root, real_root)
    quiet()
    try:
        if args.command in UNLOCKED:
            return _run(args, root, copy, copy == log.COPY_ROOT)
        with runner.run_lock(root):
            if args.command not in ("start", "morning"):  # start refuses any copy; morning checks itself
                log.check_not_ahead(root, copy)
            return _run(args, root, copy, copy == log.COPY_ROOT)
    except (runner.Halt, log.ChainError, hashes.HashMismatch) as error:
        # HALT.txt stops every later morning, so a command that only looks reports and leaves it unwritten.
        if args.command not in UNLOCKED and not (root / runner.HALT).exists():
            runner.halt(root, f"{type(error).__name__}: {error}")
        print(f"halted: {error}", file=sys.stderr)
        return runner.EXIT_HALTED
    except runner.Refused as error:
        print(f"refused: {error}", file=sys.stderr)
        return runner.EXIT_FAILED
    except BlockingIOError:
        print("another pass is running", file=sys.stderr)
        return runner.EXIT_LOCKED
    except Exception as error:  # noqa: BLE001 - a traceback or a library's message could show scores
        frame = error.__traceback__
        while frame and frame.tb_next:
            frame = frame.tb_next
        where = f"{Path(frame.tb_frame.f_code.co_filename).name}:{frame.tb_lineno}" if frame else "?"
        detail = f": {error}" if isinstance(error, runner.ChildFailed) else ""
        print(f"failed: {type(error).__name__} at {where}{detail}", file=sys.stderr)
        return runner.EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
