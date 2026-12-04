"""Temporary git repositories for the one-time read guards. Synthetic: the read tests point each scorer's
``GUARD_REPO`` here, so no test can ever leave a marker under the real repository's git directory."""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def commit(repo: Path, rel: str, text: str) -> None:
    write(repo, rel, text)
    git(repo, "add", "--", rel)
    git(repo, "commit", "-q", "--no-verify", "-m", rel)


def make_repo(root: Path, tracked: Iterable[str]) -> Path:
    root.mkdir(parents=True)
    git(root, "init", "-q")
    git(root, "config", "core.autocrlf", "false")
    for rel in tracked:
        write(root, rel, "x\n")
    write(root, "README", "synthetic\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "--no-verify", "-m", "init")
    return root


def commit_on_side_branch(repo: Path, rel: str, text: str) -> None:
    """Commit ``rel`` on another branch only: the checked-out tree does not hold it afterwards."""
    home = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    git(repo, "checkout", "-q", "-b", "side")
    commit(repo, rel, text)
    git(repo, "checkout", "-q", home)


def linked_worktree(repo: Path, dest: Path) -> Path:
    git(repo, "worktree", "add", "-q", "-b", "linked", str(dest))
    return dest


def markers(repo: Path) -> list[str]:
    folder = repo / ".git" / "sealed_reads"
    return sorted(p.name for p in folder.glob("*")) if folder.is_dir() else []
