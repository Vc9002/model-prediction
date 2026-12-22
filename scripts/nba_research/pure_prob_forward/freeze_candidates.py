"""Freeze idea 2 and the combination for 2025-26 next to v1. Reproduces the saved 2024-25 rows first.

  python -m scripts.nba_research.pure_prob_forward.freeze_candidates --check       # reproductions only
  python -m scripts.nba_research.pure_prob_forward.freeze_candidates --trial       # check, then a trial freeze
  python -m scripts.nba_research.pure_prob_forward.freeze_candidates --remanifest  # new trial snapshot and manifest only
  python -m scripts.nba_research.pure_prob_forward.freeze_candidates --final       # only after review and go

No forecast error or model comparison is computed. Every difference printed is between two computations of
the same numbers.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import _winapi
import argparse
import hashlib
import importlib
import io
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import astuple
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model_prediction.features.nba_player_ratings import load_box_games
from scripts.nba_research.pure_prob_forward import candidates as cd
from scripts.nba_research.pure_prob_v1 import fit, inputs, player_refit, shot_form
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v2 import (
    combined,
    combined_player_settings,
    common,
    regulation,
    shot_grid,
)
from scripts.nba_research.pure_prob_v2 import player_settings as ps

TARGET = player_refit.ARTIFACT_SEASON  # 2025-26
ARTIFACT = cd.REPO / "config" / "models" / "research" / "nba-player-v10.json"
SAVED_ROWS = {  # model -> (ideas, the file that run wrote, its sha256)
    "idea2": ((2,), "rows_idea2.csv.gz", "58ac784656c9a285763884541a60d748be4090dfe82c4623f24a0cdcf1ef1bf3"),
    "combined": (
        (2, 7, 8),
        "rows_combined.csv.gz",
        "155b9c4277b21f8b6c784a43b708cd0381cb101e573a33ad21bcc539a04ff9d3",
    ),
}
# The test runs from a copy of these trees, so later work on the live models cannot reach it: folder ->
# suffixes to copy (empty: every file). `data/` is not copied; the snapshot holds a junction to the live one.
TREES = {
    "src": (),
    "config": (),
    "scripts": (".py", ".ps1", ".vbs"),
    "outputs/nba/pure_prob_v1": (),
    "outputs/nba/pure_prob_v2": (),
    "outputs/nba/overhaul_261221": (),
}
# The interpreter's packages, written by the venv's owner; listed with the code so a pass can check them.
PIP_FREEZE = "outputs/nba/pure_prob_forward/pip_freeze.txt"
# Must be in the snapshot; importing them also shows whether the trees cover what they import.
FILES = (
    "scripts/nba_research/pure_prob_forward/candidates.py",
    "scripts/nba_research/pure_prob_forward/freeze_candidates.py",
    "scripts/nba_research/pure_prob_forward/chainlog.py",
    "scripts/nba_research/pure_prob_forward/guard.py",
    "scripts/nba_research/pure_prob_forward/run_forward.py",
    "scripts/nba_research/pure_prob_forward/read_forward.py",
    "scripts/nba_research/pure_prob_v1/evaluate.py",
)
FROZEN_IN_REPO = "outputs/nba/pure_prob_forward"
TRIAL = cd.WORK / "trial"
NOTES = [
    "Clarifications made before any test forecast.",
    (
        "The plan said the only new fit is the shape. That was incomplete: the 2025-26 player minute and box "
        "fits of idea 2 and the combination, and idea 7's 2025-26 setting, are fitted too."
    ),
    (
        "The plan's 'fit on seasons through 2024-25, as v1 was' is wrong for the player fits: v1's include "
        "games through 2025-11-02, and so do all three here (2017-10-01 up to but not including 2025-11-03). "
        "Those games are on the plan's never-counted list."
    ),
    (
        "Idea 7's 2025-26 setting is picked from games through 2025-06-30 and held from then on. Idea 8's is "
        "its own rule for 2025-26, held from then on. The shapes use seasons through 2024-25."
    ),
    "There is no evidence that the combination beats idea 2 alone.",
]


class Stop(SystemExit):
    pass


def worst(a: Any, b: Any) -> float:
    """Largest absolute difference of two nested structures; infinity if their form differs."""
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)) or set(a) != set(b):
            return float("inf")
        return max((worst(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list | tuple) or isinstance(b, list | tuple):
        if not (isinstance(a, list | tuple) and isinstance(b, list | tuple)) or len(a) != len(b):
            return float("inf")
        return max((worst(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    if isinstance(a, int | float) and isinstance(b, int | float):
        return 0.0 if a == b or (math.isnan(a) and math.isnan(b)) else abs(float(a) - float(b))
    return 0.0 if a == b else float("inf")


def say(text: str) -> None:
    print(text, flush=True)


# ---- player fits -------------------------------------------------------------------------------------------


def fit_values(games: Sequence[Any], folder: Path) -> dict[str, Any]:
    """v1's `fit_season` for 2025-26, read back as the values it wrote."""
    common.guard()
    player_refit.fit_season(games, TARGET, folder)
    out = folder / f"fits_{TARGET}"
    read = lambda name, key: json.loads((out / name).read_text(encoding="utf-8"))[key]
    return {
        "minutes": read("minutes.json", "minutes_model"),
        "priors": {
            str(int(h)): read(f"box_h{int(h)}.json", "prior")
            for h in (player_refit.MARGIN_H, player_refit.TOTAL_H)
        },
    }


def v1_fits() -> dict[str, Any]:
    """v1's own 2025-26 fits, which must be the artifact's exactly."""
    ours = fit_values(
        load_box_games(player_refit.pf.BOX, end_date=player_refit.pf.VAL_START), cd.CACHE / "fits_v1"
    )
    artifact = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    gaps = {"minutes": worst(ours["minutes"], artifact["minutes_model"])} | {
        f"box_prior {h}d": worst(ours["priors"][h], artifact["box_prior"][h]) for h in ours["priors"]
    }
    say(f"v1 fits against {ARTIFACT.name}, largest difference: {gaps}")
    if max(gaps.values()) != 0.0:
        raise Stop("v1's own fits are not reproduced: stop and report")
    return ours


def regulated_source(end: str) -> list[Any]:
    games = load_box_games(player_refit.pf.BOX, end_date=end)
    lines = regulation.load_linescores(games)
    cut = [g for g in games if not regulation.usable_lines(g, lines.get(g.event_id))]
    say(f"box games to {end}: {len(games)}, without usable linescore {len(cut)}")
    return regulation.regulate_all(games, lines)


def idea7_setting(source: list[Any]) -> dict[str, Any]:
    """Idea 7's rule for 2025-26 on games through 2025-06-30; its box prior on v1's fit window."""
    common.guard()
    earlier = regulated_source(cd.THROUGH)
    fits = player_refit.fit_season(earlier, TARGET, cd.CACHE / "fits_select")
    chosen = ps.choose_season(earlier, TARGET, fits, cd.CACHE / "fits_select", cd.CACHE / "idea7_select")
    out = {}
    for market, (setting, _) in chosen.items():
        priors = combined_player_settings.box_priors(
            player_refit.fit_games(source, TARGET),
            cd.CACHE / "fits_idea2" / f"fits_{TARGET}" / "minutes.json",
            cd.CACHE / "idea7_held" / f"prior_{int(setting.prior_minutes)}",
            setting.prior_minutes,
        )
        out[market] = {"setting": setting._asdict(), "prior": priors[setting.half_life].to_dict()}
        say(f"idea 7 setting for 2025-26, {market}: {setting._asdict()}")
    return out


# ---- reproduction ------------------------------------------------------------------------------------------


def same_as_saved(world: combined.Inputs, model: str) -> None:
    """The 2024-25 fold rows, value for value against the file that run wrote."""
    ideas, name, digest = SAVED_ROWS[model]
    path = common.OUT / name
    if cd.sha(path) != digest:
        raise Stop(f"{name} is not the file that run wrote")
    theirs = pd.read_csv(path, dtype={"event_id": str}, float_precision="round_trip")
    theirs = theirs[theirs["season"] == cd.LAST_PAST_SEASON].reset_index(drop=True)
    common.guard()
    rows = combined.fold(world, ideas, cd.LAST_PAST_SEASON)[0]
    ours = pd.read_csv(
        io.StringIO(rows.to_csv(index=False)), dtype={"event_id": str}, float_precision="round_trip"
    )
    if list(ours.columns) != list(theirs.columns) or len(ours) != len(theirs):
        raise Stop(f"{model}: {len(ours)} rows, {name} has {len(theirs)}, or other columns")
    gaps, unequal = [0.0], []
    for column in ours.columns:
        a, b = ours[column], theirs[column]
        if a.equals(b):
            continue
        unequal.append(column)
        numeric = pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)
        gap = np.abs(a.to_numpy(float) - b.to_numpy(float)) if numeric else np.array([np.inf])
        gaps.append(float(np.nanmax(gap)) if np.isfinite(gap).any() else float("inf"))
    say(
        f"{model}: {len(ours)} rows of 2024-25 against {name}: "
        f"{'exact' if not unequal else f'DIFFERENT in {unequal}'}, largest difference {max(gaps)}"
    )
    if unequal:
        raise Stop(f"{model} is not reproduced exactly: stop and report")


def reproduce() -> tuple[common.Locked, dict[int, Any], combined.Inputs]:
    locked = common.load_locked()
    saved, _ = combined.saved_choices((2, 7, 8))
    world = combined.Inputs(locked, saved)
    for model in SAVED_ROWS:
        same_as_saved(world, model)
    return locked, saved, world


# ---- form and shapes ---------------------------------------------------------------------------------------


def form_settings(saved: dict[int, Any]) -> dict[str, Any]:
    games = shot_form.load_games()
    earlier = [g for g in games if g.season <= cd.LAST_PAST_SEASON]
    tuning = shot_grid.Builder(games).tuning(shot_grid.wide_grid())
    by_season = dict(combined.by_season(saved[8], "settings_by_season"))
    by_season[str(TARGET)] = list(astuple(shot_form.chosen(tuning, "adj", TARGET)))
    say(f"idea 8 setting for 2025-26: {by_season[str(TARGET)]}")
    return {"v1_tuning": shot_form.load_tuning(earlier), "combined_settings": by_season}


def shape_of(
    spec: dict[str, Any],
    final: pd.DataFrame,
    learning: pd.DataFrame,
    form: pd.DataFrame,
    columns: tuple[str, ...],
) -> dict[str, Any]:
    """The shape for target 2025-26, as `fit.freeze` makes v1's."""
    common.guard()
    aligned = cd.form_for(form, final)
    d = common.derived(final, aligned, columns)
    parts = {"C4": common.walk("C4", spec["settings"]["C4"], learning, d, columns)}
    done = fit._finish(common.fold_job("C4", TARGET, parts, final, d, columns))
    return done["shape"].to_dict()


# ---- the freeze --------------------------------------------------------------------------------------------


def build(out: Path) -> None:
    """Everything, then the freeze file, its stored rows and its manifest into `out`."""
    frozen_v1 = json.loads(fit.FROZEN.read_text(encoding="utf-8"))
    fits = {"v1": v1_fits()}
    _, saved, world = reproduce()

    source = regulated_source(player_refit.pf.VAL_START)
    fits["idea2"] = fit_values(source, cd.CACHE / "fits_idea2")
    idea7 = idea7_setting(source)
    fits["combined"] = fits["idea2"] | {"idea7": idea7}

    form = form_settings(saved)
    games = inputs.load_games(cd.THROUGH)
    regulated = regulation.regulate_all(games, regulation.load_linescores(games))
    combined_final = world.players((2, 7))[0]
    past = cd.past_frames(combined_final, regulated)
    for model, ideas in (("idea2", (2,)), ("combined", (2, 7))):
        for ours, theirs in zip(past[model], world.players(ideas), strict=True):
            if fit.rows_digest(ours, None) != fit.rows_digest(
                theirs[theirs["season"] <= cd.LAST_PAST_SEASON].reset_index(drop=True), None
            ):
                raise Stop(f"{model}: the forward route builds other past rows than the fold route")
    say("forward route builds the fold route's past rows")

    shot_games = [g for g in shot_form.load_games() if g.season <= cd.LAST_PAST_SEASON]
    held = {"form": form}
    shapes, digests = {}, {}
    for model in cd.MODELS:
        table = cd.form_table(model, shot_games, held)
        final, learning = past[model]
        digests[model] = cd.past_digest(final, learning, table)
        shapes[model] = shape_of(frozen_v1["spec"], final, learning, table, md.FORM_MEASURES)
    gap = worst(shapes["v1"], frozen_v1["shape"])
    same_rows = digests["v1"] == frozen_v1["rows_sha256"]
    say(
        f"v1 by this route: rows_sha256 {'matches' if same_rows else 'DIFFERS'}, shape largest difference {gap}"
    )
    if not same_rows or gap != 0.0:
        raise Stop("v1's frozen shape and rows are not reproduced by this route: stop and report")

    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "idea7_past_rows.pkl"
    past["combined"][0].to_pickle(rows_path)
    content = {
        "version": cd.VERSION,
        "made_utc": datetime.now(UTC).isoformat(),
        "fitted_through_season": cd.LAST_PAST_SEASON,
        "windows": {
            "player_fits": f"{player_refit.pf.MODEL_START} .. < {player_refit.pf.VAL_START}",
            "idea7_setting_choice": f"games through {cd.THROUGH}",
            "shapes": f"seasons through {cd.LAST_PAST_SEASON}",
        },
        "notes": NOTES,
        "spec": frozen_v1["spec"],
        "shapes": shapes,
        "form": form,
        "fits": fits,
        "idea7_past_settings": combined.by_season(saved[7], "settings"),
        "idea7_past_rows": {"file": rows_path.name, "sha256": cd.sha(rows_path)},
        "past_rows_sha256": digests,
        "sources_sha256": {
            "v1_frozen": cd.sha(fit.FROZEN),
            "artifact": cd.sha(ARTIFACT),
            **{name: digest for _, name, digest in SAVED_ROWS.values()},
            **{f"chosen_idea{i}.json": cd.sha(common.OUT / f"chosen_idea{i}.json") for i in (2, 7, 8)},
        },
    }
    with (out / cd.FREEZE.name).open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(content, handle, indent=1)


# ---- the snapshot ------------------------------------------------------------------------------------------


def snapshot_sources(out: Path) -> dict[str, Path]:
    """Repo-relative name in the snapshot -> the working-tree file its bytes come from."""
    found = {}
    for tree, suffixes in TREES.items():
        for path in (cd.REPO / tree).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            if not suffixes or path.suffix in suffixes:
                found[path.relative_to(cd.REPO).as_posix()] = path
    for name in (cd.FREEZE.name, "idea7_past_rows.pkl"):
        found[f"{FROZEN_IN_REPO}/{name}"] = out / name
    found[PIP_FREEZE] = cd.REPO / PIP_FREEZE
    found["pyproject.toml"] = cd.REPO / "pyproject.toml"
    for name in FILES:
        importlib.import_module(name.removesuffix(".py").replace("/", "."))
    loaded = {
        Path(where).resolve()
        for key, module in list(sys.modules.items())
        if key.split(".")[0] in ("scripts", "model_prediction")
        and (where := getattr(module, "__file__", None))
    }
    outside = loaded - {p.resolve() for p in found.values()}
    missing = [name for name in FILES if name not in found] + sorted(map(str, outside))
    missing += [name for name, path in found.items() if not path.is_file()]
    if missing:
        raise Stop(f"the snapshot would lack: {missing}")
    return dict(sorted(found.items()))


def write_snapshot(out: Path, root: Path) -> None:
    """Copy every source's exact bytes into a new folder `root` and write the manifest there and in `out`."""
    if root.exists():
        raise Stop(f"{root} exists: a snapshot is never rewritten")
    files = {}
    for name, source in snapshot_sources(out).items():
        blob = source.read_bytes()
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
        files[name] = {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)}
        if cd.sha(target) != files[name]["sha256"]:
            raise Stop(f"{target} does not hold the source's bytes")
    _winapi.CreateJunction(str(cd.REPO / "data"), str(root / "data"))
    content = json.dumps({"made_utc": datetime.now(UTC).isoformat(), "files": files}, indent=1)
    for folder in (root / FROZEN_IN_REPO, out):
        (folder / cd.MANIFEST_NAME).write_text(content, encoding="utf-8", newline="\n")
    manifest = out / cd.MANIFEST_NAME
    say(f"snapshot {root}: {len(files)} files, manifest sha256 {cd.sha(manifest)}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("check", "trial", "remanifest", "final"):
        mode.add_argument(f"--{name}", action="store_true")
    args = parser.parse_args(argv)
    out = cd.OUT if args.final else TRIAL
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    root = cd.WORK / ("snapshot" if args.final else f"trial_snapshot_{stamp}")
    if args.final and (cd.OUT / cd.FREEZE.name).exists():
        raise Stop(f"{cd.OUT / cd.FREEZE.name} exists: the candidates are already frozen")
    if not args.check and not (cd.REPO / PIP_FREEZE).is_file():
        raise Stop(f"{PIP_FREEZE} is not there yet")
    common.guard()
    common.be_polite()
    started = time.monotonic()
    theirs = combined.CACHE_DIR
    with cd.guarded(TRIAL, root, *([cd.OUT] if args.final else [])):
        combined.CACHE_DIR = cd.CACHE  # v2's run cache is left alone
        try:
            if args.check:
                v1_fits()
                reproduce()
            elif not args.remanifest:
                build(out)
        finally:
            combined.CACHE_DIR = theirs
    if not args.check:
        write_snapshot(out, root)  # outside the guard, which does not know junctions
    say(f"done after {time.monotonic() - started:.0f} s, peak memory {combined.peak_gb()}")


if __name__ == "__main__":
    main()
