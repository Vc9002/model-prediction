"""Late-bound forwarding callables for split modules.

A function moved out of a module keeps reading its globals from its NEW home. Tests (and
scripts) replace names on the ORIGINAL module with `monkeypatch.setattr(original, "x", fake)`,
which only affects code that looks `x` up in the original's namespace. `late_bound` gives the
moved code a same-named callable that resolves `original.x` on every call, so those
replacements keep working without touching the moved function bodies.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


def late_bound(module: str, name: str) -> Callable[..., Any]:
    """Return a callable that forwards to `module.name`, looked up again on every call."""

    def forward(*args: Any, **kwargs: Any) -> Any:
        return getattr(importlib.import_module(module), name)(*args, **kwargs)

    forward.__name__ = name
    forward.__qualname__ = name
    return forward
