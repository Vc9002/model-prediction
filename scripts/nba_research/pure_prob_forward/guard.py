"""What must hold for code running from the frozen copy: shared by the runner and the sealed read.

The frozen copy (snapshot) mirrors the repo layout and is not a git working tree. It runs on the test's own
venv, ``ROOT/venv``, whose packages are listed in ``PIP_FREEZE`` (a ``# python==X`` line, then
``name==version`` lines). The manifest hashes that list, so a difference from it is a changed environment.
"""

from __future__ import annotations

import importlib.metadata
import platform
import re
import sys
import sysconfig
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PIP_FREEZE = "outputs/nba/pure_prob_forward/pip_freeze.txt"


def in_snapshot(repo: Path) -> bool:
    return not (repo / ".git").exists()


def on_test_venv(root: Path, prefix: str | None = None) -> bool:
    """``root`` is the real test's folder; both sides resolved so a junction cannot turn the check off."""
    return Path(prefix or sys.prefix).resolve() == (root / "venv").resolve()


def strays(
    modules: Mapping[str, Any], repo: Path, listed: set[str], libraries: Sequence[Path] | None = None
) -> list[str]:
    """Loaded code that is neither an installed library's nor a listed file of the frozen copy.

    Judged by where the file is, not by the module's name: a top-level ``player_fit`` from another folder is
    as much stray code as anything under ``scripts``. ``libraries`` defaults to the interpreter's own folders.
    """
    repo = repo.resolve()
    libraries = [Path(p).resolve() for p in libraries or (sys.prefix, sys.base_prefix)]
    found = []
    for name, module in list(modules.items()):
        file = getattr(module, "__file__", None)
        if file is None:  # built in, or a namespace package: no file of its own
            continue
        path = Path(file).resolve()
        if any(path.is_relative_to(library) for library in libraries):
            continue
        if not path.is_relative_to(repo) or path.relative_to(repo).as_posix() not in listed:
            found.append(name)
    return sorted(found)


def _plain(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def installed() -> dict[str, str]:
    """This interpreter's own site-packages only: the project folders on ``sys.path`` are not packages."""
    paths = sorted({sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]})
    found = {_plain(d.metadata["Name"]): d.version for d in importlib.metadata.distributions(path=paths)}
    return {"python": platform.python_version(), **found}


def env_differences(freeze_list: Path, found: Mapping[str, str] | None = None) -> list[str]:
    """Names whose version is not the listed one, including missing and extra packages."""
    wanted = {}
    for line in freeze_list.read_text(encoding="utf-8").splitlines():
        name, separator, version = line.removeprefix("#").strip().partition("==")
        if separator:
            wanted[_plain(name)] = version
    have = installed() if found is None else found
    return sorted(name for name in wanted.keys() | have.keys() if wanted.get(name) != have.get(name))
