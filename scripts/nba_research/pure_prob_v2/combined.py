"""The one combined run of the ideas that passed alone: 2 and 8, plus 7 if it met its own test.

Rules: outputs/nba/pure_prob_v2/RULES_V2_COMBINED.md. Every setting is read from each idea's
chosen_idea*.json; nothing is searched. Idea 7's code is imported only when it is listed.

  python -m scripts.nba_research.pure_prob_v2.combined run --ideas 2 8       # the one run
  python -m scripts.nba_research.pure_prob_v2.combined check --ideas 2 8     # reproductions only, no marker
  python -m scripts.nba_research.pure_prob_v2.combined compare               # only if a run was not compared
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import contextlib
import ctypes
import hashlib
import importlib
import json
import shutil
import sys
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from ctypes import wintypes
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import evaluate, fit, inputs, shot_form
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v2 import common, compare, regulation, shot_grid

REQUIRED = (2, 8)
OPTIONAL = (7,)
LAST_SEASON = 2025  # 2024-25; no later season enters
CACHE_DIR = inputs.RUNTIME / "research" / "nba_pure_v2" / "combined"
STARTED = "started_combined"  # one marker and one rows file, whatever ideas are listed
ROWS = "rows_combined.csv.gz"
CHOSEN = "chosen_combined.json"
COMPARISON = "compare_combined.json"
# comparison file and the start of the verdict that lets an idea in
VERDICTS = {
    2: ("compare_idea2.json", "PASS"),
    7: ("comparison_idea7.json", "adopt"),
    8: ("compare_idea8.json", "PASS"),
}
PINS = {
    "rows_idea2.csv.gz": "58ac784656c9a285763884541a60d748be4090dfe82c4623f24a0cdcf1ef1bf3",
    "chosen_idea2.json": "ebf81dc6994b78a7c31c918bfbabbe95d33bc66fe94ce8f92751cec83ddd3978",
    "rows_idea8.csv.gz": "f07e5aa4af7c048a9d171163520297092af80d0ef1241ff17f83429e2be49066",
    "chosen_idea8.json": "c17418f460b2284671c0340aa054d98fbff2bc831ce391e611556bd3cb9da7ce",
}


def _module(name: str) -> Any:
    """A v2 idea module, imported only when its idea is listed."""
    return importlib.import_module(f"scripts.nba_research.pure_prob_v2.{name}")


def parse_ideas(ideas: Collection[int]) -> tuple[int, ...]:
    found = tuple(sorted(set(ideas)))
    if unknown := [i for i in found if i not in (*REQUIRED, *OPTIONAL)]:
        raise ValueError(f"ideas {unknown} cannot be combined")
    if missing := [i for i in REQUIRED if i not in found]:
        raise ValueError(f"ideas {missing} are required")
    return found


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_passed(ideas: Sequence[int]) -> None:
    for idea in ideas:
        name, start = VERDICTS[idea]
        path = common.OUT / name
        if not path.exists():
            raise SystemExit(f"idea {idea} has no {name}: it has not passed its own test")
        verdict = str(json.loads(path.read_text(encoding="utf-8")).get("verdict", ""))
        if not verdict.startswith(start):
            raise SystemExit(f"idea {idea} did not pass its own test ({verdict!r})")


def require_pins() -> None:
    for name, digest in PINS.items():
        if _sha(common.OUT / name) != digest:
            raise SystemExit(f"{name} is not the file that idea's run wrote")


def by_season(chosen: Mapping[str, Any], key: str) -> dict[str, Any]:
    """One season -> setting table from the per-target choices, which must agree where they overlap."""
    out: dict[str, Any] = {}
    for target in sorted(chosen):
        for season, value in chosen[target][key].items():
            if out.setdefault(season, value) != value:
                raise ValueError(f"the saved {key} of season {season} differ between target seasons")
    return out


def saved_form(games: Sequence[shot_form.Game], settings: Mapping[str, Sequence[float]]) -> pd.DataFrame:
    """Idea 8's form table from the settings it chose: `shot_grid.Builder.build` without its search."""
    games = [g for g in games if g.season <= LAST_SEASON]
    made: dict[tuple[float, ...], pd.DataFrame] = {}
    parts = []
    for season in sorted({g.season for g in games}):
        values = tuple(settings[str(season)])
        if values not in made:
            made[values] = shot_form.compute_form(games, shot_form.Settings(*values))
        parts.append(made[values][made[values]["season"] == season])
    return pd.concat(parts).sort_values(["date_et", "event_id"]).reset_index(drop=True)


# ---- inputs ------------------------------------------------------------------------------------------------


class Inputs:
    """What the folds read, each built once. `saved` maps an idea to its chosen_idea's ``chosen``."""

    def __init__(self, locked: common.Locked, saved: Mapping[int, Mapping[str, Any]]) -> None:
        self.locked, self.saved = locked, saved
        self._players: dict[tuple[bool, bool], tuple[pd.DataFrame, pd.DataFrame]] = {}
        self._forms: dict[bool, pd.DataFrame | None] = {}

    def players(self, ideas: Collection[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(final-score rows, the same rows with the scores the filter learns from)."""
        key = (2 in ideas, 7 in ideas)
        if key not in self._players:
            common.guard()
            self._players[key] = self._build_players(*key)
        return self._players[key]

    def _build_players(self, regulated: bool, chosen: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
        frame = self.locked.frame
        if chosen:
            settings = by_season(self.saved[7], "settings")
            return _module("combined_player_settings").build_players(frame, regulated, settings, CACHE_DIR)
        return regulation.regulation_rows(frame) if regulated else (frame, frame)

    def form(self, wide: bool) -> pd.DataFrame | None:
        if wide not in self._forms:
            if wide:
                settings = by_season(self.saved[8], "settings_by_season")
                self._forms[wide] = saved_form(shot_form.load_games(), settings)
            else:
                self._forms[wide] = fit.load_form(fit.LAST_DATE, self.locked.columns)
        return self._forms[wide]

    def prepare(self, ideas: Collection[int]) -> None:
        """Load or build everything the ideas need. Fits no forecast."""
        self.players(ideas)
        self.form(8 in ideas)


# ---- one fold ----------------------------------------------------------------------------------------------


def fold(world: Inputs, ideas: Collection[int], target: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One target season with the listed ideas on; no idea is v1. Searches nothing and never stops itself."""
    locked = world.locked
    final, learning = world.players(ideas)
    keep = (final["season"] <= target).to_numpy()
    final, learning = final[keep], learning[keep]
    form = world.form(8 in ideas)
    d = common.derived(final, form, locked.columns)
    parts = {
        name: common.walk(name, locked.settings[target][name], learning, d, locked.columns)
        for name in md.system_names(locked.candidate)
    }
    # `final`: the shape and the grading see final scores.
    done = fit._finish(common.fold_job(locked.candidate, target, parts, final, d, locked.columns))
    facts = d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    chosen = {"shape": done["shape"].to_dict()}
    return common.game_rows(final, done, facts, target), chosen


def require_same(ours: pd.DataFrame, theirs: pd.DataFrame, target: int, what: str) -> None:
    try:
        common.require_reproduced(ours, theirs, target)
    except ValueError as error:
        raise SystemExit(f"{what} is not reproduced, {target}: {error}") from None


def reproduce(world: Inputs, ideas: Sequence[int]) -> None:
    """Off gives v1's rows, and each listed idea alone gives its own saved rows."""
    for on, path in [((), None), *(((i,), common.OUT / f"rows_idea{i}.csv.gz") for i in ideas)]:
        theirs = world.locked.rows if path is None else pd.read_csv(path, dtype={"event_id": str})
        what = f"idea {on[0]} alone" if on else "v1 with every idea off"
        for target in fit.CHOOSE_SEASONS:
            common.guard()
            require_same(fold(world, on, target)[0], theirs, target, what)
        print(f"reproduced: {what}", flush=True)


# ---- the pass rule -----------------------------------------------------------------------------------------


def judge(new: pd.DataFrame, v1: pd.DataFrame, second: pd.DataFrame, ideas: Sequence[int]) -> dict[str, Any]:
    """The general rule against v1, and a higher joint log likelihood than idea 2 alone."""
    result = shot_grid.judge(new, v1)
    result["idea"] = "combined"
    result["ideas"] = list(ideas)
    new, second = compare.check(new, "new", 8), compare.check(second, "idea 2", 8)
    if len(new) != len(second) or (new["event_id"] != second["event_id"]).any():
        raise ValueError("the combination and idea 2 hold different games")
    for name in ("date_et", "season", "margin", "total"):
        if (new[name] != second[name]).any():
            raise ValueError(f"the combination and idea 2 disagree on {name}")
    gap = (evaluate.losses(new)["log_likelihood"] - evaluate.losses(second)["log_likelihood"]).to_numpy()
    ok = np.isfinite(gap)
    days = new["date_et"].to_numpy()[ok]
    mean = float(gap[ok].mean())
    against = {"log_likelihood_gain": mean, "difference": evaluate.difference(new, second)}
    for level in (0.95, 0.99):
        low, high = shot_grid.gain_interval(gap[ok], days, level)
        against[f"log_likelihood_gain_{int(level * 100)}"] = {"low": low, "high": high}
    result["against_idea2"] = against
    general = result["verdict"].startswith("PASS")
    result["general_rule_against_v1"] = general
    result["higher_than_idea2"] = mean > 0
    both = general and mean > 0
    result["candidate"] = "the combination" if both else "idea 2 alone"
    result["verdict"] = "PASS (candidate only)" if both else "not adopted"
    if 7 in ideas:
        result["note"] = "idea 7 is a baseline correction under its own test, not a gain"
    return result


def run_compare() -> None:
    v1 = fit.OUT / "choose_rows_C4.csv.gz"
    out = common.OUT / COMPARISON
    if out.exists():
        raise SystemExit(f"{out} exists: the combination has been compared")
    if reason := compare.refuse_paths(v1, out):
        raise SystemExit(reason)
    rows = common.OUT / ROWS
    new, old, second = (
        pd.read_csv(p, dtype={"event_id": str}) for p in (rows, v1, common.OUT / "rows_idea2.csv.gz")
    )
    ideas = json.loads((common.OUT / CHOSEN).read_text(encoding="utf-8"))["ideas"]
    result = judge(new, old, second, ideas)
    result["rows_sha256"] = _sha(rows)
    text = json.dumps(result, indent=1)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)


# ---- the run -----------------------------------------------------------------------------------------------


def peak_gb() -> str:
    """This process's largest working set so far (Windows)."""
    if sys.platform != "win32":
        return "not measured"

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in ("peak", "now", "qpp", "qp", "qpnp", "qnp", "pagefile", "peak_pagefile")
        ]

    counters = Counters(cb=ctypes.sizeof(Counters))
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    read = kernel.K32GetProcessMemoryInfo
    read.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
    if not read(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return "not measured"
    return f"{counters.peak / 2**30:.2f} GB"


def refuse_spent() -> None:
    for name in (STARTED, ROWS):
        if (common.OUT / name).exists():
            raise SystemExit(f"{common.OUT / name} exists: the combination has had its one run")


def claim(ideas: Sequence[int]) -> None:
    """Spend the one run before the combination forecasts anything: a crash must not allow a second."""
    path = common.OUT / STARTED
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(f"{datetime.now(UTC).isoformat()} ideas {list(ideas)}\n")
    except FileExistsError:
        raise SystemExit(f"{path} exists: the combination has had its one run") from None


def saved_choices(ideas: Sequence[int]) -> tuple[dict[int, Any], dict[str, str]]:
    saved, hashes = {}, {}
    for idea in ideas:
        for name in (f"chosen_idea{idea}.json", f"rows_idea{idea}.csv.gz"):
            hashes[name] = _sha(common.OUT / name)
        record = json.loads((common.OUT / f"chosen_idea{idea}.json").read_text(encoding="utf-8"))
        saved[idea] = record["chosen"]
    return saved, hashes


def execute(ideas: Sequence[int], only_check: bool) -> None:
    started = time.monotonic()
    require_passed(ideas)
    require_pins()
    code = common.v2_hashes()  # as the run started
    saved, files = saved_choices(ideas)
    world = Inputs(common.load_locked(), saved)
    if world.locked.columns != md.FORM_MEASURES:
        raise SystemExit("the combination needs v1's winner to use the form table (C4)")
    reproduce(world, ideas)
    if only_check:  # stops here: no input of two ideas together is built and no fold has two on
        print(f"check done after {time.monotonic() - started:.0f} s, peak memory {peak_gb()}")
        return
    world.prepare(ideas)
    print(f"checks and inputs done after {time.monotonic() - started:.0f} s", flush=True)
    common.guard()
    claim(ideas)
    # Nothing below may stop the run for memory: the marker is written.
    done, chosen = [], {}
    for target in fit.CHOOSE_SEASONS:
        rows, chosen[str(target)] = fold(world, ideas, target)
        done.append(rows)
    record = {
        "candidate": world.locked.candidate,
        "ideas": list(ideas),
        "chosen": chosen,
        "inputs_sha256": files,
        "sha256": code,
    }
    # The choice goes first and the rows, which block a rerun, last and whole.
    (common.OUT / CHOSEN).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    spare = common.OUT / "rows_combined.tmp.csv.gz"
    pd.concat(done, ignore_index=True).to_csv(spare, index=False)
    spare.replace(common.OUT / ROWS)
    run_compare()
    print(f"total {time.monotonic() - started:.0f} s")


@contextlib.contextmanager
def guarded() -> Iterator[None]:
    """Writes only under this run's cache and the output folder; idea 2's refit cache is used from a copy."""
    sys.dont_write_bytecode = True
    theirs = regulation.CACHE_DIR
    with common.writes_only_under(CACHE_DIR, common.OUT):
        mine = CACHE_DIR / "regulation_refit"
        if theirs.exists():
            shutil.copytree(theirs, mine, dirs_exist_ok=True)
        regulation.CACHE_DIR = mine
        try:
            yield
        finally:
            regulation.CACHE_DIR = theirs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "check", "compare"))
    parser.add_argument("--ideas", type=int, nargs="+", help="for run and check; 2 and 8 are required")
    args = parser.parse_args(argv)
    if args.command == "compare":
        run_compare()
        return
    if not args.ideas:
        raise SystemExit("--ideas is required")
    ideas = parse_ideas(args.ideas)
    if args.command == "run":
        refuse_spent()
    # idea 7 reruns v1's box fit, which refuses from 00:20 ET
    if 7 in ideas and _module("player_settings").too_late(datetime.now(UTC)):
        raise SystemExit("start between 01:21 and 21:59 ET with idea 7")
    common.guard()
    common.be_polite()
    with guarded():
        execute(ideas, args.command == "check")


if __name__ == "__main__":
    main()
