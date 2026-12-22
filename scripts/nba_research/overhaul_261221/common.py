"""Shared run rules for the `nba-joint-v1` study: low priority, few threads, at most two heavy jobs.

The PC also runs the scheduled production jobs and has run out of memory before, so every script that
takes more than about 20 seconds or 1 GB does its work inside `heavy_slot()`. The slots are operating
system file locks, so a crashed script frees its slot by itself.
"""

from __future__ import annotations

import ctypes
import logging
import msvcrt
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager

from scripts.nba_research.overhaul_261221.data import SCRATCH

_logger = logging.getLogger(__name__)

TWO_JOBS_FREE_GB = 6.0  # a second heavy job may only start with this much RAM free
ONE_JOB_FREE_GB = 3.0
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def free_ram_gb() -> float:
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("could not read free memory")
    return status.ullAvailPhys / 1024**3


def be_polite() -> None:
    """Below-normal priority for this process; refuses to run without the thread limit set."""
    if os.environ.get("OPENBLAS_NUM_THREADS") not in {"1", "2"}:
        raise RuntimeError("set OPENBLAS_NUM_THREADS=2 (and OMP_NUM_THREADS=2) before starting Python")
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), _BELOW_NORMAL_PRIORITY_CLASS):
        _logger.warning("could not lower the process priority")


@contextmanager
def heavy_slot(name: str, poll_seconds: float = 5.0) -> Iterator[None]:
    """Wait for one of two machine-wide slots, then hold it until the block ends."""
    be_polite()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    handles = [(SCRATCH / f"heavy_{i}.lock").open("a+b") for i in (1, 2)]
    held = None
    try:
        while held is None:
            for handle, needed in zip(handles, (ONE_JOB_FREE_GB, TWO_JOBS_FREE_GB), strict=True):
                if free_ram_gb() < needed:
                    continue
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    continue
                held = handle
                break
            else:
                _logger.info("%s is waiting for a heavy-job slot", name)
                time.sleep(poll_seconds)
        yield
    finally:
        if held is not None:
            held.seek(0)
            msvcrt.locking(held.fileno(), msvcrt.LK_UNLCK, 1)
        for handle in handles:
            handle.close()
