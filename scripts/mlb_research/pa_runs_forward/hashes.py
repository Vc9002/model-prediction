"""Hash lists of the test's own files, checked before they are used."""

from __future__ import annotations

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_FILES = HERE / "model_files.sha256"


class HashMismatch(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def listed(manifest: Path) -> dict[str, str]:
    """relative path -> hash, from lines of `hash  path`."""
    lines = Path(manifest).read_text(encoding="utf-8").splitlines()
    return {name: digest for digest, name in (line.split("  ", 1) for line in lines if line)}


def check(manifest: Path, root: Path, folder: str) -> None:
    """Every listed file unchanged, and no unlisted file in `folder` beside them."""
    wanted = listed(manifest)
    wrong = [n for n, digest in wanted.items() if not (root / n).is_file() or sha256(root / n) != digest]
    present = {
        p.relative_to(root).as_posix()
        for p in (root / folder).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    wrong += sorted(present - set(wanted))
    if wrong:
        raise HashMismatch("changed, missing or extra files: " + ", ".join(wrong))
