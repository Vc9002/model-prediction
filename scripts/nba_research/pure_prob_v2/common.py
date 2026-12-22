"""What home.py and shape_link.py share: the memory stop, v1's locked choice and one v1 fold.

Grids and rules: outputs/nba/pure_prob_v2/RULES_V2.md. A run is wrapped in `writes_only_under`, which keeps
v1's loaders from writing into v1's folders and caches.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import contextlib
import hashlib
import json
import shutil
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.nba_research.overhaul_261221.common import be_polite, free_ram_gb
from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import evaluate, fit, inputs, player_refit, shot_form
from scripts.nba_research.pure_prob_v1 import model as md

OUT = fit.REPO / "outputs" / "nba" / "pure_prob_v2"
MIN_FREE_GB = 5.0
CACHE_DIR = inputs.RUNTIME / "research" / "nba_pure_v2" / "shared_cache"


def guard() -> None:
    """Stop this process before it crowds the machine."""
    free = free_ram_gb()
    if free < MIN_FREE_GB:
        raise SystemExit(f"stopping: {free:.1f} GB of memory free, {MIN_FREE_GB:.0f} GB needed")


# ---- write guard -------------------------------------------------------------------------------------------

_WRITES: dict[str, Any] = {"roots": (), "seen": set(), "hooked": False}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def _inside(path: Path, roots: tuple[Path, ...]) -> bool:
    return any(path.resolve().is_relative_to(root) for root in roots)


def _audit(event: str, args: tuple[Any, ...]) -> None:
    roots = _WRITES["roots"]
    if not roots:
        return
    if event == "open":
        paths = [args[0]] if isinstance(args[2], int) and args[2] & _WRITE_FLAGS else []
    elif event == "os.mkdir":
        # mkdir(exist_ok=True) on a folder that is there, or on a parent of a root, changes no file.
        made = Path(os.fsdecode(args[0])).resolve()
        there = os.path.isdir(args[0]) or any(root.is_relative_to(made) for root in roots)
        paths = [] if there else [args[0]]
    elif event == "os.rename":
        paths = [args[0], args[1]]
    elif event in ("os.remove", "os.rmdir", "os.truncate"):
        paths = [args[0]]
    else:
        return
    for path in paths:
        if isinstance(path, int) or os.fsdecode(path).lower() in (os.devnull, "nul"):
            continue
        target = Path(os.fsdecode(path)).resolve()
        if not _inside(target, roots):
            raise PermissionError(f"write outside {', '.join(map(str, roots))}: {target}")
        _WRITES["seen"].add(target)


@contextlib.contextmanager
def writes_only_under(*folders: Path) -> Iterator[set[Path]]:
    """Refuse every write of this process outside `folders`; yields the paths written.

    v1's loaders refresh their caches when a new capture has arrived, so those are turned away from v1 rather
    than refused: `inputs` pickles are not saved (the value is built either way), and the shot-form and
    player-refit caches, which are read back, are copied into ``folders[0] / "v1_copies"`` and used there.
    Not to be nested.
    """
    allowed = tuple(folder.resolve() for folder in folders)
    copies = allowed[0] / "v1_copies"
    copies.mkdir(parents=True, exist_ok=True)
    moved = {"CACHE": shot_form.CACHE, "SETTINGS": shot_form.SETTINGS}
    for path in moved.values():
        if path.exists():
            shutil.copyfile(path, copies / path.name)
    refit_copy = copies / "player_refit"
    if player_refit.CACHE_DIR.exists():
        shutil.copytree(player_refit.CACHE_DIR, refit_copy, dirs_exist_ok=True)
    save, build = inputs._write_atomic, player_refit.build_refit

    def save_inside(path: Path, blob: bytes) -> None:
        if _inside(path, allowed):
            save(path, blob)

    def build_inside(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("cache_dir", refit_copy)
        return build(*args, **kwargs)

    if not _WRITES["hooked"]:
        sys.addaudithook(_audit)  # cannot be removed; idle while there are no roots
        _WRITES["hooked"] = True
    inputs._write_atomic, player_refit.build_refit = save_inside, build_inside
    for name, path in moved.items():
        setattr(shot_form, name, copies / path.name)
    _WRITES.update(roots=allowed, seen=set())
    try:
        yield _WRITES["seen"]
    finally:
        _WRITES["roots"] = ()
        inputs._write_atomic, player_refit.build_refit = save, build
        for name, path in moved.items():
            setattr(shot_form, name, path)


def derived(frame: pd.DataFrame, form: pd.DataFrame | None, columns: tuple[str, ...]) -> pd.DataFrame:
    return md.with_form(ce.derive(frame, ce.Memory()), frame, form, columns)


def walk(
    name: str,
    settings: dict[str, float],
    frame: pd.DataFrame,
    d: pd.DataFrame,
    columns: tuple[str, ...],
) -> dict[str, Any]:
    """One v1 filter with v1's tuned settings: the same numbers as `fit._walk_system`, without its cache."""
    system = fit._system(name, columns)
    mean, variance, _ = ce.run_filter(
        system,
        [settings],
        ce.build_rows(system, d, frame, {}),
        frame,
        d["usable"].to_numpy(),
        ce.score_matrix(system, frame),
    )
    return {"settings": settings, "mean": mean[0], "variance": variance[0]}


def fold_job(
    candidate: str,
    target: int,
    parts: dict[str, dict[str, Any]],
    frame: pd.DataFrame,
    d: pd.DataFrame,
    columns: tuple[str, ...],
) -> tuple:
    """The argument of v1's `fit._finish`, built as `fit.fit_targets` builds it."""
    season = frame["season"].to_numpy(dtype=int)
    y = ce.score_matrix(ce.C2, frame)
    facts = d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    return candidate, target, parts, y, season, d["usable"].to_numpy(), facts, columns


def game_rows(frame: pd.DataFrame, fold: dict[str, Any], facts: np.ndarray, target: int) -> pd.DataFrame:
    """The target season's rows in v1's choose_rows format."""
    at = np.flatnonzero(frame["season"].to_numpy(dtype=int) == target)
    distribution = fit._distribution(fold["shape"], fold["centres"], facts, at)
    return evaluate.game_rows(frame.iloc[at], distribution).assign(season=target)


@dataclass
class Locked:
    """v1's choice and the rows it was made on."""

    candidate: str
    frame: pd.DataFrame
    d: pd.DataFrame
    columns: tuple[str, ...]
    settings: dict[int, dict[str, dict[str, float]]]  # target season -> system -> settings
    rows: pd.DataFrame  # v1's own per-game rows


def load_locked() -> Locked:
    """Refuses unless v1 is frozen and its rows and code are still the ones it chose with."""
    for path in (fit.FROZEN, fit.CHOICE):
        if not path.exists():
            raise SystemExit(f"v1 is not locked: {path.name} is missing")
    guard()
    be_polite()
    choice = json.loads(fit.CHOICE.read_text(encoding="utf-8"))
    winner = choice["winner"]
    frame = fit.load_rows(fit.LAST_DATE)
    if (frame["date_et"].astype(str) > fit.LAST_DATE).any():
        raise ValueError("rows reach into the comparison window")
    # The digest of the choice covers the form table whenever C4 was among the candidates.
    all_columns = md.FORM_MEASURES if "C4" in choice["candidates"] else ()
    form = fit.load_form(fit.LAST_DATE, all_columns)
    fit.check_choice(choice, frame, form)
    columns = md.FORM_MEASURES if winner == "C4" else ()
    settings = {int(f["target"]): f["spec"]["settings"] for f in choice["folds"] if f["candidate"] == winner}
    rows = pd.read_csv(fit.OUT / f"choose_rows_{winner}.csv.gz", dtype={"event_id": str})
    guard()
    return Locked(winner, frame, derived(frame, form, columns), columns, settings, rows)


def require_reproduced(ours: pd.DataFrame, v1: pd.DataFrame, target: int) -> None:
    """With the idea off, the target season must come out as v1 wrote it (to the CSV's precision)."""
    theirs = v1[v1["season"] == target].set_index("event_id")
    if sorted(ours["event_id"]) != sorted(theirs.index):
        raise ValueError(f"with the idea off, {target} does not hold v1's games")
    theirs = theirs.loc[ours["event_id"]]
    for name in ("log_pmf", "margin_point", "total_point", "p_home"):
        if not np.allclose(ours[name].to_numpy(), theirs[name].to_numpy(), rtol=0, atol=1e-9):
            raise ValueError(f"with the idea off, {target} does not reproduce v1 ({name})")


def v2_hashes() -> dict[str, str]:
    """SHA-256 of the v2 code and rules a run used."""
    rules = fit.REPO / "outputs" / "nba" / "pure_prob_v2"
    files = [*Path(__file__).parent.glob("*.py"), *rules.glob("RULES_V2*.md")]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def run_idea(number: int, fold: Callable[[Locked, int, bool], tuple[pd.DataFrame, dict[str, Any]]]) -> None:
    """Check that off reproduces v1, then the idea's one run over the three folds, then compare.

    `fold(locked, target, off)` returns the target season's rows and what it chose.
    """
    rows_path = OUT / f"rows_idea{number}.csv.gz"
    if rows_path.exists():
        raise SystemExit(f"{rows_path} exists: idea {number} has had its one run")
    hashes = v2_hashes()  # as the run started
    locked = load_locked()
    for target in fit.CHOOSE_SEASONS:
        require_reproduced(fold(locked, target, True)[0], locked.rows, target)
        guard()
    done, chosen = [], {}
    for target in fit.CHOOSE_SEASONS:
        rows, chosen[str(target)] = fold(locked, target, False)
        done.append(rows)
        guard()
    OUT.mkdir(parents=True, exist_ok=True)
    # The choice goes first and the rows, which block a rerun, last and whole.
    record = {"candidate": locked.candidate, "chosen": chosen, "sha256": hashes}
    (OUT / f"chosen_idea{number}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    spare = OUT / f"rows_idea{number}.tmp.csv.gz"
    pd.concat(done, ignore_index=True).to_csv(spare, index=False)
    spare.replace(rows_path)
    print(f"wrote {rows_path}; v1 rows are {fit.OUT / f'choose_rows_{locked.candidate}.csv.gz'}")
