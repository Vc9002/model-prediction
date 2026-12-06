"""Paths and process setup shared by the two study scripts. Import first."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
OUT = REPO / "outputs/nba/playoffs_261204"
LIVE = Path("E:/MP/data")
RUNTIME = Path("E:/model-prediction-runtime/research")

if os.name == "nt":
    _kernel = ctypes.windll.kernel32
    _kernel.GetCurrentProcess.restype = ctypes.c_void_p
    _kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _kernel.SetPriorityClass(_kernel.GetCurrentProcess(), 0x4000)  # below normal


def load_module(name: str, relative: str) -> Any:
    """A script of this checkout, by path, under a name that cannot collide with another study's."""
    path = REPO / relative
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
