"""Keep each research test module's script imports to itself.

The study folders under ``scripts/`` reuse module names (``forward``, ``pnl``, ``accuracy``,
``challenger``), and the tests import them bare through ``sys.path``. In one process the first folder
loaded won every later ``import forward``, so collection failed in a full ``pytest tests/research``.
Each test module now imports from a clean slate and gets its own set back while its tests run.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
_IMPORTS: dict[Path, tuple[dict[str, ModuleType], list[str]]] = {}
_REPO = Path(__file__).resolve().parents[2]


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "needs_data(*paths): skip when an untracked research data file is absent from the checkout"
    )


def pytest_runtest_setup(item):
    paths = [path for mark in item.iter_markers("needs_data") for path in mark.args]
    missing = [path for path in paths if not (_REPO / path).is_file()]
    if missing:
        pytest.skip(f"untracked research data absent: {', '.join(missing)}")


def _script_modules() -> dict[str, ModuleType]:
    return {
        name: module
        for name, module in list(sys.modules.items())
        if str(getattr(module, "__file__", None) or "").startswith(_SCRIPTS)
    }


def _swap_in(modules: dict[str, ModuleType], paths: list[str]) -> None:
    for name in _script_modules():
        del sys.modules[name]
    sys.modules.update(modules)
    sys.path[:] = paths + [entry for entry in sys.path if not entry.startswith(_SCRIPTS)]


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    if not isinstance(collector, pytest.Module):
        return (yield)
    _swap_in({}, [])
    report = yield
    _IMPORTS[collector.path] = (_script_modules(), [p for p in sys.path if p.startswith(_SCRIPTS)])
    return report


@pytest.fixture(autouse=True, scope="module")
def _own_script_imports(request):
    _swap_in(*_IMPORTS.get(request.path, ({}, [])))
