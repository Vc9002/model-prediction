"""The 2027 MLB test's child processes: the capture copy's checks, one whole morning and the scoring.

Made-up games only, and no request leaves the machine.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import mlb_pa_forward_synth as synth
import mlb_pa_forward_world as made
import pytest

TESTS = Path(__file__).resolve().parent
DAY = made.OPENING + timedelta(days=1)


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MODEL_PREDICTION_")}
    return {**env, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def _python(code: str, *args: object) -> subprocess.CompletedProcess:
    command = [sys.executable, "-I", "-B", "-c", code, *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True, timeout=240, env=_env(), check=False)


# The capture worker with the Stats API answered from a file.
CAPTURE = """
import json, re, sys
from pathlib import Path
sys.path.append(sys.argv[1])
import capture_worker as worker
from model_prediction.data_sources import mlb_statsapi as api
world = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))

def answer(url, params=None, *, timeout):
    found = re.search(r"/game/(\\d+)/feed/live", url)
    if found:
        return world["feeds"][found.group(1)]
    games = [g for g in world["games"] if params["startDate"] <= g["officialDate"] <= params["endDate"]]
    return {"dates": [{"games": games}]}

api.curl_get_json = answer
sys.exit(worker.main([sys.argv[2]]))
"""


def _capture(folder: Path, world: dict):
    """A `capture` for the runner that starts the real worker."""

    def call(request: dict) -> dict:
        folder.mkdir(exist_ok=True)
        files = folder / "request.json", folder / "world.json"
        files[0].write_text(json.dumps({**request, "out": str(folder / "out.json")}), encoding="utf-8")
        files[1].write_text(json.dumps(world), encoding="utf-8")
        done = _python(CAPTURE, made.FORWARD, *files)
        assert done.returncode == 0, done.stderr
        return json.loads((folder / "out.json").read_text(encoding="utf-8"))

    return call


@pytest.mark.parametrize("op", ["boxscores", "schedule", "season"])
@pytest.mark.parametrize("change", ["edited", "extra"])
def test_capture_copy_is_hashed_before_every_step(tmp_path: Path, op: str, change: str) -> None:
    copy = tmp_path / "forward"
    shutil.copytree(made.FORWARD, copy, ignore=shutil.ignore_patterns("__pycache__"))
    package = copy / "capture" / "model_prediction"
    if change == "edited":
        path = package / "data_sources" / "mlb_statsapi.py"
        path.write_bytes(path.read_bytes() + b"\nraise SystemExit('the changed copy was imported')\n")
    else:
        (package / "extra.py").write_text("", encoding="utf-8")
    request = tmp_path / "request.json"
    day = DAY.isoformat()
    request.write_text(
        json.dumps(
            {
                "op": op,
                "start_date": day,
                "end_date": day,
                "store": str(tmp_path / "store.jsonl"),
                "again": [],
                "out": str(tmp_path / "out.json"),
            }
        ),
        encoding="utf-8",
    )

    command = [sys.executable, "-I", "-B", str(copy / "capture_worker.py"), str(request)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60, env=_env(), check=False)

    assert done.returncode == 1
    assert done.stderr.strip().splitlines()[-1] == "HashMismatch"
    assert not (tmp_path / "out.json").exists() and not (tmp_path / "store.jsonl").exists()


def test_capture_refuses_code_from_outside_its_copy(tmp_path: Path) -> None:
    outside = """
import sys, types
sys.path.append(sys.argv[1])
import capture_worker as worker
import model_prediction.data_sources.mlb_statsapi
sys.modules["model_prediction.elsewhere"] = types.ModuleType("model_prediction.elsewhere")
sys.modules["model_prediction.elsewhere"].__file__ = sys.argv[2]
try:
    worker.run({"op": "season", "start_date": "2027-04-01", "end_date": "2027-04-01"})
except worker.OutsideCopy as error:
    print(error)
"""
    done = _python(outside, made.FORWARD, tmp_path / "elsewhere.py")
    assert done.stdout.strip() == "model_prediction.elsewhere was not loaded from the capture copy"


def test_one_morning_through_the_real_processes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    forward = made.load(monkeypatch)
    try:
        yesterday = DAY - timedelta(days=1)
        row = made.box_row(800000, yesterday)
        world = {
            "games": [
                made.game(800000, yesterday, 101, 102, state="Final", score=(3, 2)),
                made.game(800001, DAY, 101, 102),
                made.game(800002, DAY, 103, 104, starters=(True, False)),
            ],
            "feeds": {"800000": made.feed(row)},
        }
        root, data = tmp_path / "test", tmp_path / "design.jsonl"
        data.write_text("".join(json.dumps(r) + "\n" for r in synth.rows()), encoding="utf-8")
        clock = made.Clock(made.at(DAY - timedelta(days=3), 12))
        forward.runner.start(root, data, tmp_path / "test_copy", clock=clock)
        printed: list[str] = []

        # The fake clock is in 2027 and the worker stamps real time, so its stamps are never ahead.
        clock.now = made.at(DAY)
        code = forward.runner.morning(
            root,
            tmp_path / "test_copy",
            clock=clock,
            sleep=clock.sleep,
            capture=_capture(tmp_path / "capture_call", world),
            forecaster=forward.runner.forecast_process,
            out=printed.append,
        )

        assert code == 0, printed
        run = forward.mlb_log.runs(forward.mlb_log.verify(root))[-1]["data"]
        assert run["forecast"] == [800001, 800002] and run["pairs_p"] == 1
        assert run["missing_box"] == [] and run["unusable_rows"] == [] and run["capture_errors"] == []
        saved = json.loads((root / "days" / DAY.isoformat() / "forecasts.json").read_bytes())
        assert set(saved["games"]["800001"]) == set(made.VERSIONS)
        # The read builds its records from these keys, and the fake forecaster must save the same ones.
        for values in saved["games"]["800001"].values():
            assert set(values) == set(made.forecast_values(0))
        assert set(saved["games"]["800002"]) == {
            n for n in made.VERSIONS if n.startswith(("S", "comparison_S"))
        }
        stored = forward.mlb_log.read_rows(root / forward.runner.CAPTURE_STORE)
        assert [r["game_pk"] for r in stored] == [800000]
        forward.mlb_log.check_saved(root, forward.mlb_log.verify(root))
        forward.mlb_log.check_copy(root, tmp_path / "test_copy")
    finally:
        made.unload()


# Scoring and the read, on made-up pairs, with the frozen scoring code.
READ = """
import json, sys, types
from pathlib import Path
sys.path.append(sys.argv[1])
sys.path.append(sys.argv[2])
try:
    import msvcrt
except ImportError:
    sys.modules["msvcrt"] = types.ModuleType("msvcrt")
import mlb_pa_forward_world as made
import mlb_log as log, read_forward, runner
root, copy = Path(sys.argv[3]), Path(sys.argv[4])

def rows(count, p_count):
    found = []
    for i in range(count):
        day = made.OPENING.replace(month=4 + i % 5, day=1 + i % 28)
        score = (i % 7, (i // 3) % 5)
        # S is closer to the result than the comparison by a little in every game.
        margin = score[0] - score[1]
        versions = {}
        for name in made.VERSIONS:
            if i >= p_count and name.removeprefix("comparison_").startswith("P"):
                continue
            values = made.forecast_values(i)
            values["margin"] = margin + (1.5 if name.startswith("comparison") else 1.0) + (i % 4) / 10
            values["win"] = 0.3 + (i % 5) / 10
            values["logit_win"] = 0.35 + (i % 3) / 10
            versions[name] = values
        found.append({"pk": i, "date": day, "score": score, "versions": versions})
    return found

read_forward._frozen()
read_forward.MIN_P_PAIRS, read_forward.MIN_P_DESCRIBED = 150, 100
judged = {}
for p_count in (0, 99, 120, 200):
    result = read_forward.judge(rows(200, p_count))
    log.canonical(result)
    judged[p_count] = result

# One whole read: seven real made-up mornings are not needed for what comes after the pairing.
read_forward.MIN_PAIRS = 100
records = [{"kind": "window", "data": {"first_counted_date": "2027-04-01",
            "season_end": "2027-09-26", "seasons": [2027]}}]
log.write_file(root / log.HISTORY, b"{}")
history = {"history_sha256": log.sha256_bytes(b"{}")}
log.append(root, "start", "start", history, now=made.at(made.OPENING))
log.append(root, "window", "window", records[0]["data"], now=made.at(made.OPENING))
runner.checked_records = log.verify
counts = {"seasons": {2027: {"played": 200, "pairs": 200, "scored": True}}, "pairs": 200,
          "pairs_p": 200, "cancelled_or_postponed": 0}
read_forward.sample = lambda *a: (rows(200, 200), counts)
clock = made.Clock(made.at(made.OPENING.replace(month=10, day=11), 12))
# The first pass dies after the mark, once the real scoring is done; the second finishes it.
scoring_of = read_forward.judge
expected = log.canonical({"counts": read_forward._text_keys(counts), **scoring_of(rows(200, 200))})
def dies(found):
    scoring_of(found)
    read_forward.judge = scoring_of
    raise MemoryError("made up")
read_forward.judge = dies
asked, printed, outcomes = [], [], []
def capture(request):
    asked.append(request)
    return {"observed_at_utc": "x", "games": []}
for attempt in range(3):
    try:
        outcomes.append(read_forward.read(root, copy, clock=clock, out=printed.append, capture=capture))
    except (MemoryError, runner.Refused) as error:
        outcomes.append(str(error))
    asked.append(attempt)
log.check_copy(root, copy)
print(json.dumps({"judged": judged, "outcomes": outcomes, "printed": printed,
                  "asked_after_the_first_pass": asked[asked.index(0) + 1:],
                  "same_bytes": (root / "read" / "result.json").read_bytes() == expected,
                  "kinds": [r["kind"] for r in log.verify(root)]}))
"""


def test_scoring_and_the_one_read(tmp_path: Path) -> None:
    root, copy = tmp_path / "test", tmp_path / "test_copy"
    root.mkdir()
    done = _python(READ, made.FORWARD, TESTS, root, copy)
    assert done.returncode == 0, done.stderr
    found = json.loads(done.stdout)

    judged = found["judged"]
    for count in judged:
        margin = judged[count]["S"]["margin"]
        assert margin["passes"] and margin["gain"] == pytest.approx(0.5) and not margin["fragile"]
    # P: only counted under the floor, described under its minimum, judged only at it.
    assert judged["0"]["P"] == {"games": 0} and judged["99"]["P"] == {"games": 99}
    assert judged["120"]["P"]["judged"] is False and "passes" not in judged["120"]["P"]["margin"]
    assert judged["200"]["P"]["judged"] is True and judged["200"]["P"]["margin"]["passes"]
    assert found["outcomes"] == ["made up", 0, "the read has already been run; it runs once"]
    assert found["asked_after_the_first_pass"] == [1, 2] and found["same_bytes"]
    assert found["kinds"] == ["start", "window", "read", "result"]
    assert (root / "forward_read_started.json").exists() and (root / "read" / "result.json").exists()
    assert found["printed"][0].startswith("counts: ")
