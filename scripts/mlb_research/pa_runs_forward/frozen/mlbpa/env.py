"""Process setup and paths of the frozen model copy.

The design run's env.py with paths only changed: every input is beside this copy, nothing points into a live
checkout. Import this before numpy or the served package: it pins the library thread counts.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "unused"  # the loader's defaults name these two; the forward test passes its own paths
DESIGN_SOURCE = OUT / "game_snapshots.jsonl"
SERVED_SRC = ROOT
SPEC_PATH = ROOT / "mlb-analyst-poisson-trend-v0.3.yaml"

if str(SERVED_SRC) not in sys.path:
    sys.path.insert(0, str(SERVED_SRC))

TIME_LIMIT_SECONDS = 20 * 60


def lower_priority() -> None:
    if os.name != "nt":
        return
    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)  # below normal


def peak_memory_mb() -> float:
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ("peak", "ws", "q1", "q2", "q3", "q4", "page", "peak_page")
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD]
    ctypes.windll.psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    return counters.peak / 2**20


class TimeLimit(RuntimeError):
    pass


class Deadline:
    """The plan's self-stop: every long loop calls check()."""

    def __init__(self, seconds: float = TIME_LIMIT_SECONDS) -> None:
        self.end = time.monotonic() + seconds

    def check(self) -> None:
        if time.monotonic() > self.end:
            raise TimeLimit("stopped at the 20 minute limit; no score had been printed by this check")
