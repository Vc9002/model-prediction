"""The frozen model copy of the 2027 MLB new-games test and its forecast process. Made-up games only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import mlb_pa_forward_synth as synth
import pytest

FORWARD = Path(__file__).resolve().parents[1] / "scripts" / "mlb_research" / "pa_runs_forward"
# The hash of the design run's whole frozen list, recorded in the approved plan before this copy was made.
DESIGN_LIST_HASH = "2713e9e7f654cf96df0ecc087cdbfe45bd14917c83f2760713a5b1272f63796c"
VERSIONS = ["P", "P_hit_avg", "P_pit_avg", "S", "S_hit_avg", "S_pit_avg", "comparison_P", "comparison_S"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_every_copied_file_is_the_design_runs_file() -> None:
    lines = (FORWARD / "design_frozen_files.txt").read_text(encoding="utf-8").splitlines()
    design = [tuple(line.split("  ", 1))[::-1] for line in lines if line[64:66] == "  "]
    whole = hashlib.sha256()
    for label, digest in design:
        whole.update(f"{label}\0{digest}\n".encode())
    assert whole.hexdigest() == DESIGN_LIST_HASH

    places = {"spec": "frozen/mlb-analyst-poisson-trend-v0.3.yaml"}
    places["frozen_settings"] = "frozen/frozen_settings.json"
    for label, _ in design:
        if label.startswith("served/"):
            places[label] = "frozen/model_prediction/" + label.removeprefix("served/")
        # env.py has its paths changed; run.py and stages.py are replaced by the forward runner.
        elif label.startswith("mlbpa/") and label not in ("mlbpa/env.py", "mlbpa/stages.py"):
            places[label] = "frozen/" + label
    copied = {label: digest for label, digest in design if label in places}
    assert len(copied) == 27
    assert {label: _sha(FORWARD / places[label]) for label in copied} == copied

    manifest = (FORWARD / "model_files.sha256").read_text(encoding="utf-8").splitlines()
    assert sorted(line.split("  ")[1] for line in manifest) == sorted(
        [*places.values(), "frozen/mlbpa/env.py"]
    )
    assert all(_sha(FORWARD / name) == digest for digest, name in (line.split("  ") for line in manifest))


def _run(folder: Path, history: list, slate: list, forward: Path = FORWARD, setup: str = "") -> tuple:
    """The forecast process as the runner starts it; `setup` runs inside it before the worker's main."""
    folder.mkdir()
    (folder / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history), encoding="utf-8")
    request = {
        "history": str(folder / "history.jsonl"),
        "slate": slate,
        "work": str(folder / "work"),
        "out": str(folder / "out.json"),
    }
    (folder / "request.json").write_text(json.dumps(request), encoding="utf-8")
    code = (
        "import sys; sys.path.append(sys.argv[1]); import forecast_worker as worker\n"
        f"{setup}\n"
        "sys.exit(worker.main([sys.argv[2]]))"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(forward), str(folder / "request.json")],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={k: v for k, v in os.environ.items() if not k.startswith("MODEL_PREDICTION_")},
    )
    out = folder / "out.json"
    return done, json.loads(out.read_text(encoding="utf-8")) if out.exists() else None


@pytest.fixture(scope="module")
def named(tmp_path_factory: pytest.TempPathFactory) -> dict:
    done, result = _run(tmp_path_factory.mktemp("named") / "run", synth.rows(), synth.slate())
    assert done.returncode == 0, done.stderr
    assert done.stdout == "" and done.stderr == ""
    return result


def test_copy_alone_gives_all_eight_versions(named: dict) -> None:
    # The process loads only the frozen folder and fails on any served or model module from elsewhere.
    assert sorted(named["games"]) == ["900001", "900002", "900003", "900004"]
    assert all(sorted(game) == VERSIONS for game in named["games"].values())
    assert named["reasons"] == {}


@pytest.mark.parametrize("missing", [("home_starter",), ("away_starter",), ("home_starter", "away_starter")])
def test_unnamed_starter_drops_p_and_changes_nothing_else(
    tmp_path: Path, named: dict, missing: tuple
) -> None:
    slate = synth.slate()
    for key in missing:
        slate[1][key] = None
    results = []
    for number, base in enumerate((10**12, 7 * 10**12)):
        setup = f"worker.PLACEHOLDER = {{'home': -{base}, 'away': -{base + 1}}}"
        done, result = _run(tmp_path / str(number), synth.rows(), slate, setup=setup)
        assert done.returncode == 0, done.stderr
        written = (tmp_path / str(number) / "work" / "history_copy.jsonl").read_text(encoding="utf-8")
        assert str(base) not in written and str(base) not in json.dumps(result)
        results.append(result)
    first, second = results

    assert first == second  # S is bit-identical under either placeholder id
    assert first["reasons"] == {"900002": "STARTER_NOT_NAMED"}
    without_p = {k: v for k, v in named["games"]["900002"].items() if k.removeprefix("comparison_")[0] == "S"}
    assert first["games"] == {**named["games"], "900002": without_p}


def test_changed_model_file_stops_the_forecast(tmp_path: Path) -> None:
    forward = shutil.copytree(FORWARD, tmp_path / "forward", ignore=shutil.ignore_patterns("__pycache__"))
    with (forward / "frozen" / "mlbpa" / "model.py").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    done, result = _run(tmp_path / "run", synth.rows(), synth.slate(), forward=forward)
    assert done.returncode == 1 and result is None
    assert done.stderr.startswith("HashMismatch: changed, missing or extra files: frozen/mlbpa/model.py")


# Takes one game out of one version's fit and gives another a value that is not a number.
BROKEN_GAMES = """
import dataclasses
from mlbpa import env
import mlbpa.forecast as made_by
real, calls = made_by.run_model, []
def run_model(*args):
    found, first_fit = real(*args)
    calls.append(1)
    if len(calls) == 2:
        found.pop(900002)
        found[900003] = dataclasses.replace(found[900003], margin=float("nan"))
    return found, first_fit
made_by.run_model = run_model
"""


def test_a_game_that_cannot_be_forecast_is_left_out_and_named(tmp_path: Path, named: dict) -> None:
    already = synth.rows()[0]["game_pk"]
    unread = {**synth.slate()[0], "game_pk": 900005, "game_start_utc": "made up"}
    slate = [*synth.slate(), {**synth.slate()[0], "game_pk": already}, unread]
    done, result = _run(tmp_path / "run", synth.rows(), slate, setup=BROKEN_GAMES)

    assert done.returncode == 0, done.stderr
    assert {pk: cause for pk, (cause, _) in result["failed"].items()} == {
        "900002": "NO_FITTED_FORECAST",
        "900003": "GAME_ERROR",
        "900005": "GAME_ERROR",
        str(already): "ALREADY_IN_HISTORY",
    }
    assert "not a finite number" in result["failed"]["900003"][1]
    assert result["failed"]["900005"][1].startswith("ValueError at ")
    # Every version of a failed game is gone, and the games beside it are as they were.
    assert result["games"] == {pk: named["games"][pk] for pk in ("900001", "900004")}


def test_a_slate_with_no_forecast_at_all_is_a_failed_process(tmp_path: Path) -> None:
    slate = [{**synth.slate()[0], "game_pk": synth.rows()[0]["game_pk"]}]
    done, result = _run(tmp_path / "run", synth.rows(), slate)
    assert done.returncode == 1 and result is None
    assert done.stderr.startswith("NoForecast: no game has a forecast (ALREADY_IN_HISTORY)")


@pytest.mark.parametrize("name", ["filelock", "data_sources.mlb_statsapi"])
def test_a_module_from_outside_the_copy_stops_the_forecast(tmp_path: Path, name: str) -> None:
    setup = (
        "import types; module = types.ModuleType('model_prediction." + name + "')\n"
        "module.__file__ = 'E:/MP/src/model_prediction/filelock.py'\n"
        "sys.modules[module.__name__] = module"
    )
    done, result = _run(tmp_path / "run", synth.rows(), synth.slate(), setup=setup)
    assert done.returncode == 1 and result is None
    assert done.stderr.startswith(f"OutsideCopy: model_prediction.{name} was not loaded from the frozen copy")
