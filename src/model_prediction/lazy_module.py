"""Deferred import of a heavy third-party package, for process start-up speed.

Importing polars costs about 0.3 s, and nearly every scheduled process (settle, the parallel
ingest jobs, calibrate, the health monitor) imports ``model_prediction.cli`` without ever reading
a parquet file. A module that uses the package in many functions binds a ``LazyModule`` instead,
so the real import happens on the first attribute access (``pl.read_parquet``, ``pl.col``) and
the result is the same module object, not a copy::

    if TYPE_CHECKING:
        import polars as pl
    else:
        pl = LazyModule("polars")

Type checkers see the real package; runtime code is unchanged. ``tests/test_lazy_heavy_imports.py``
pins which packages the lightweight entry points must not load.

Attribute reads and writes are forwarded to the real module, so ``monkeypatch.setattr(mod.pl, "x", y)``
patches the package exactly as before. Dunder lookups (``__deepcopy__``, ``__wrapped__``, ...) raise
``AttributeError`` without importing anything, so ``copy``, ``pickle`` and introspection tools neither
trigger the import nor recurse; a copy or a pickle round trip is a fresh, not-yet-loaded proxy.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

_SLOTS = ("_module", "_name")


class LazyModule:
    """Stand-in for a module that imports it on first attribute access."""

    __slots__ = _SLOTS

    def __init__(self, name: str) -> None:
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_module", None)

    def _load(self) -> ModuleType:
        module: ModuleType | None = object.__getattribute__(self, "_module")
        if module is None:
            module = importlib.import_module(object.__getattribute__(self, "_name"))
            object.__setattr__(self, "_module", module)
        return module

    def __getattr__(self, attribute: str) -> Any:
        # Only reached for names that are not the slots. The slots and every dunder are refused so an
        # object built without __init__ (copy, pickle) cannot recurse here or import the package.
        if attribute in _SLOTS or (attribute.startswith("__") and attribute.endswith("__")):
            raise AttributeError(attribute)
        return getattr(self._load(), attribute)

    def __setattr__(self, attribute: str, value: Any) -> None:
        if attribute in _SLOTS:
            object.__setattr__(self, attribute, value)
        else:
            setattr(self._load(), attribute, value)

    def __delattr__(self, attribute: str) -> None:
        if attribute in _SLOTS:
            object.__delattr__(self, attribute)
        else:
            delattr(self._load(), attribute)

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (LazyModule, (object.__getattribute__(self, "_name"),))

    def __repr__(self) -> str:
        name = object.__getattribute__(self, "_name")
        state = "not loaded" if object.__getattribute__(self, "_module") is None else "loaded"
        return f"<LazyModule {name!r} ({state})>"
