"""Guards shared by the one-time NCAAB reads (A3 afternoon cut, A4 W3, A5 total v6.1 forward).

A read log in the working tree is only seen by the checkout that holds it, so another worktree or another branch
could read again. Each read therefore also runs only from the repository's main checkout, leaves an exclusive
marker under the git common directory (shared by every worktree and branch of the repository), and refuses when
its log or result was ever committed on any ref. Anything git cannot answer refuses.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

SCRIPT_REL = "scripts/ncaab_research/sealed_guard.py"
MARKER_DIR = "sealed_reads"
# inherited from a hook or a parent git, these point git somewhere other than ``cwd``
# (``git rev-parse --local-env-vars``, plus the namespace)
GIT_LOCATION_VARS = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_CONFIG", "GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS",
    "GIT_DIR", "GIT_GRAFT_FILE", "GIT_IMPLICIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_NAMESPACE",
    "GIT_NO_REPLACE_OBJECTS", "GIT_OBJECT_DIRECTORY", "GIT_PREFIX", "GIT_REPLACE_REF_BASE", "GIT_SHALLOW_FILE",
    "GIT_WORK_TREE",
)  # fmt: skip


def git_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k.upper() not in GIT_LOCATION_VARS}


def git_out(repo: Path, args: list[str]) -> str | None:
    """Stripped stdout, or None when git failed."""
    done = subprocess.run(
        ["git", *args], cwd=repo, env=git_env(), capture_output=True, text=True, encoding="utf-8",
        errors="replace", check=False,
    )  # fmt: skip
    return done.stdout.strip() if done.returncode == 0 else None


def git_dirs(repo: Path) -> tuple[Path, Path] | None:
    """(this checkout's git dir, the common git dir); they differ in a linked worktree."""
    out = git_out(repo, ["rev-parse", "--git-dir", "--git-common-dir"])
    lines = out.splitlines() if out else []
    if len(lines) != 2:
        return None
    own, common = ((Path(repo) / line).resolve() for line in lines)
    return own, common


def marker_path(repo: Path, name: str) -> Path | None:
    dirs = git_dirs(repo)
    return None if dirs is None else dirs[1] / MARKER_DIR / f"{name}.json"


def read_once_refusals(repo: Path, name: str, committed: Iterable[tuple[str, str | None]]) -> list[str]:
    """``committed``: (path, pattern) pairs. A pattern limits the history search to commits whose change to the
    path matches it (for logs that also hold other reads); None means any commit of the path."""
    dirs = git_dirs(repo)
    if dirs is None:
        return ["git could not be asked about this checkout"]
    own, common = dirs
    reasons = []
    if own != common:
        reasons.append("this is a linked worktree: the read runs only from the main checkout")
    marker = common / MARKER_DIR / f"{name}.json"
    if marker.exists():
        reasons.append(f"the shared marker {marker} exists: this test is read once")
    for rel, pattern in committed:
        search = [f"-G{pattern}"] if pattern else []
        # --full-history: a merge that dropped the file must not hide the branch commit that held it
        found = git_out(repo, ["log", "--all", "--full-history", "-1", "--format=%H", *search, "--", rel])
        if found is None:
            reasons.append(f"git could not search the history of {rel}")
        elif found:
            reasons.append(f"a read in {rel} is already committed ({found[:8]}): this test is read once")
    return reasons


def unclean(repo: Path, tracked: Iterable[str], paths: Iterable[str]) -> list[str]:
    """Reasons the code that scores is not exactly what is committed."""
    reasons = [f"{rel} is not committed" for rel in tracked if git_out(repo, ["ls-files", "--error-unmatch", rel]) is None]
    paths = list(paths)
    status = git_out(repo, ["status", "--porcelain", "--", *paths])
    if status is None:
        reasons.append("git status could not be read")
    elif status:
        reasons.append(f"uncommitted changes under {', '.join(paths)}: {'; '.join(status.splitlines()[:5])}")
    return reasons


def claim(repo: Path, name: str, record: dict[str, Any]) -> Path:
    """Create the shared marker, or refuse if it is already there. Call it immediately before the read log."""
    marker = marker_path(repo, name)
    if marker is None:
        print("REFUSED: git could not name the shared directory for the read marker", file=sys.stderr)
        raise SystemExit(2)
    marker.parent.mkdir(parents=True, exist_ok=True)
    try:
        with marker.open("x", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")
    except FileExistsError:
        print(f"REFUSED: the shared marker {marker} exists: this test is read once", file=sys.stderr)
        raise SystemExit(2) from None
    return marker
