"""Micro-test for Two-Stage Decoupled Engine and Stealth Runtime."""

from __future__ import annotations

import ctypes
import sys

import pytest

from model_prediction.stealth_runtime import enable_background_priority


def test_stealth_runtime_priority_activation():
    # Should safely succeed on Windows or POSIX without raising errors
    res = enable_background_priority()
    assert isinstance(res, bool)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows memory priority API")
def test_low_memory_priority_reads_back_low_on_windows():
    from model_prediction import stealth_runtime

    class _MemoryPriorityInformation(ctypes.Structure):
        _fields_ = [("MemoryPriority", ctypes.c_ulong)]

    assert stealth_runtime._set_low_memory_priority() is True

    # Read back through a private WinDLL so argtypes changes stay local.
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.GetProcessInformation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_ulong,
    ]
    kernel32.GetProcessInformation.restype = ctypes.c_int
    info = _MemoryPriorityInformation()
    ok = kernel32.GetProcessInformation(
        kernel32.GetCurrentProcess(), 0, ctypes.byref(info), ctypes.sizeof(info)
    )
    assert ok
    assert info.MemoryPriority == 2


def test_low_memory_priority_failure_is_soft(monkeypatch):
    from model_prediction import stealth_runtime

    def _boom(*args, **kwargs):
        raise OSError("no kernel32")

    monkeypatch.setattr(ctypes, "WinDLL", _boom, raising=False)

    assert stealth_runtime._set_low_memory_priority() is False
    assert isinstance(enable_background_priority(), bool)


def test_posix_nice_is_raised_to_the_target_not_stacked(monkeypatch):
    # run_supervisor main() demotes the supervisor and the auto-buyer worker demotes itself again;
    # os.nice adds to the current value, so a naive second call would push 10 to 19.
    from model_prediction import stealth_runtime

    state = {"nice": 0}

    def _fake_nice(increment: int) -> int:
        state["nice"] = min(19, state["nice"] + increment)
        return state["nice"]

    monkeypatch.setattr(stealth_runtime.sys, "platform", "linux")
    monkeypatch.setattr(stealth_runtime.os, "nice", _fake_nice, raising=False)

    assert enable_background_priority() is True
    assert enable_background_priority() is True
    assert state["nice"] == 10
    assert enable_background_priority(idle_only=True) is True
    assert state["nice"] == 19
