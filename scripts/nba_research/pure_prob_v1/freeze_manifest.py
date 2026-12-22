"""Seal the frozen model: the SHA-256 of every file the comparison read and the slate depend on.

  python -m scripts.nba_research.pure_prob_v1.freeze_manifest --also <slate rows.csv>

Run it after `fit freeze`; it prints the hash. The read and the slate start only if the freeze is committed and clean, or if the caller gives the hash of
this manifest and every file listed in it is still the same. The hash is kept by someone other than its maker.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import subprocess
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from scripts.nba_research.pure_prob_v1 import evaluate, fit

NAME = "FROZEN_MANIFEST.json"
COMMITTED = "committed"  # given instead of a hash when git holds the freeze
MODULES = (
    "inputs", "slate", "player_refit", "shot_form", "centres", "shape", "model", "fit", "evaluate",
    "forecast_slate", "grade_slate", "freeze_manifest",
)  # fmt: skip
_logger = logging.getLogger(__name__)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _name(path: Path) -> str:
    path = path.resolve()
    return path.relative_to(fit.REPO).as_posix() if path.is_relative_to(fit.REPO) else path.as_posix()


def required() -> list[Path]:
    """What a manifest must list whatever else it holds."""
    out = [fit.OUT / "DESIGN.md", fit.OUT / "RULES.md", fit.FROZEN, fit.CHOICE, fit.OUT / fit.FROZEN_ROWS]
    out += [evaluate.BASELINE, fit.REPO / "scripts" / "nba_research" / "overhaul_261221" / "common.py"]
    return [*out, *(fit.HERE / f"{m}.py" for m in MODULES), *fit.SHARED_FILES]


def imported() -> list[Path]:
    """Every file of this repository that the modules above load."""
    for name in MODULES[:-1]:
        importlib.import_module(f"scripts.nba_research.pure_prob_v1.{name}")
    files = [Path(f).resolve() for m in list(sys.modules.values()) if (f := getattr(m, "__file__", None))]
    return [p for p in files if any(p.is_relative_to(fit.REPO / d) for d in ("scripts", "src"))]


def write(paths: Iterable[Path]) -> str:
    """Write the manifest once and return its hash. A missing file raises."""
    files = {
        _name(p): {"sha256": _sha(p), "bytes": p.stat().st_size} for p in sorted({p.resolve() for p in paths})
    }
    text = json.dumps({"made_utc": datetime.now(UTC).isoformat(), "files": files}, indent=1) + "\n"
    with (fit.OUT / NAME).open("x", encoding="utf-8", newline="\n") as out:
        out.write(text)
    return _sha(fit.OUT / NAME)


def _committed(paths: list[Path]) -> bool:
    names = [str(p) for p in paths]
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--", *names],
        cwd=fit.REPO, capture_output=True, text=True, check=True,
    )  # fmt: skip
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", *names], cwd=fit.REPO, capture_output=True, check=False
    )
    return not changed.stdout.strip() and tracked.returncode == 0


def approve(manifest_sha256: str, also: Iterable[Path] = ()) -> dict[str, str]:
    """The route by which the freeze is proven unchanged, for the record. Raises if there is none.

    `also` names files outside the repository, such as a slate's rows, that the manifest must list too.
    """
    also = list(also)
    if manifest_sha256 == COMMITTED:
        if also:
            raise RuntimeError(f"git does not hold {[_name(p) for p in also]}: give the manifest's hash")
        if not _committed(required()):
            raise RuntimeError("the freeze is not committed and clean, and no manifest hash was given")
        return {"route": "committed and clean"}
    path = fit.OUT / NAME
    if not path.exists() or _sha(path) != manifest_sha256.lower():
        raise RuntimeError(f"{NAME} is missing or is not the one with the given hash")
    files = json.loads(path.read_text(encoding="utf-8"))["files"]
    if absent := sorted({_name(p) for p in [*required(), *also]} - set(files)):
        raise RuntimeError(f"{NAME} does not list {absent}")
    for name, facts in files.items():
        listed = fit.REPO / name  # an absolute name stays as it is
        if not listed.exists():
            raise RuntimeError(f"{name} is listed in {NAME} but missing")
        if _sha(listed) != facts["sha256"]:
            raise RuntimeError(f"{name} changed after {NAME} was written")
    return {"route": "manifest", "manifest_sha256": manifest_sha256.lower()}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--also", type=Path, nargs="+", default=[], help="other files to seal: a slate's rows"
    )
    also = parser.parse_args().also
    sha = write([*required(), *imported(), *also])
    approve(sha, also)
    _logger.info("%s\nSHA-256 %s", fit.OUT / NAME, sha)


if __name__ == "__main__":
    main()
