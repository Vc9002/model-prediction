"""The reproduction check's script (plan section 9): what it calls a difference, what it prints, how it resumes.

Made-up games only. The last test runs the real forecast process against a made-up reference built the way the
design run built its own: one pass over the whole era, every game both history and slate.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import mlb_pa_forward_synth as synth
import mlb_pa_forward_world as made
import pytest

SCRIPT = made.FORWARD / "design_check" / "compare_design.py"
VERSIONS = ("S", "P")
VALUES = ("margin", "win")
DAYS = ("2024-04-02", "2024-04-03")
# Values that must never reach the screen or the progress folder.
ERROR_MARK, RUNS_MARK, VALUE_MARK = 71717.0, 93939, 0.123456789


@pytest.fixture
def check(monkeypatch: pytest.MonkeyPatch):
    made.load(monkeypatch)
    spec = importlib.util.spec_from_file_location("forward_compare_design", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    made.unload()


def _value(pk: int, version: str, field: str) -> float:
    return VALUE_MARK + pk % 97 + len(version) + VALUES.index(field) / 10


def _forecasts(pk: int) -> dict:
    return {v: {f: _value(pk, v, f) for f in VALUES} for v in VERSIONS}


class Fake:
    """Answers as the forecast process would, and keeps what it was asked."""

    def __init__(self, edit=None) -> None:
        self.asked, self.edit = [], edit

    def __call__(self, request: dict) -> dict:
        history = [json.loads(line) for line in Path(request["history"]).read_text("utf-8").splitlines()]
        self.asked.append({"history": history, "slate": request["slate"], "path": request["history"]})
        # Keys come back as text, as they do through the process's JSON file.
        answer = {
            "games": {str(g["game_pk"]): _forecasts(g["game_pk"]) for g in request["slate"]},
            "unusable": [],
        }
        if self.edit:
            self.edit(answer)
        return answer


class Files:
    """Three made-up dates of four games; the reference covers the last two."""

    def __init__(self, folder: Path) -> None:
        self.rows = [r for r in synth.rows() if r["game_start_utc"][:10] <= DAYS[-1]]
        self.games = [
            {
                "pk": r["game_pk"],
                "date": r["game_start_utc"][:10],
                "home_runs": RUNS_MARK,
                "away_runs": RUNS_MARK,
                "models": {
                    v: {"errors": ERROR_MARK, "forecast": f} for v, f in _forecasts(r["game_pk"]).items()
                },
            }
            for r in self.rows
            if r["game_start_utc"][:10] in DAYS
        ]
        self.reference, self.data = folder / "reference.json", folder / "data.jsonl"
        self.progress = folder / "progress"
        self.printed: list[str] = []
        self.write()

    def write(self) -> None:
        self.reference.write_text(json.dumps({"games": self.games}), encoding="utf-8")
        self.data.write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")

    def pin(self) -> dict:
        """What the design pin would be if these made-up files were the design run's."""
        return {
            "reference_sha256": hashlib.sha256(self.reference.read_bytes()).hexdigest(),
            "data_sha256": hashlib.sha256(self.data.read_bytes()).hexdigest(),
            "dates": len(DAYS),
            "games": 8,
        }

    def compare(self, check, forecaster, **given) -> int:
        given.setdefault("expected", self.pin())
        return check.compare(
            self.reference, self.data, self.progress, forecaster, out=self.printed.append, **given
        )

    def diffs(self) -> list[str]:
        return [line for line in self.printed if line.startswith("DIFF")]


def test_a_clean_run_passes_and_each_date_sees_only_earlier_games(check, tmp_path: Path) -> None:
    files, fake = Files(tmp_path), Fake()
    assert files.compare(check, fake) == check.PASSED
    assert files.printed[-1].startswith("PASS: 2 of 2 dates, 8 games")
    for day, asked in zip(DAYS, fake.asked, strict=True):
        assert asked["history"] == [r for r in files.rows if r["game_start_utc"][:10] < day]
        by_pk = {r["game_pk"]: r for r in files.rows if r["game_start_utc"][:10] == day}
        assert [g["game_pk"] for g in asked["slate"]] == sorted(by_pk)
        for game in asked["slate"]:
            row = by_pk[game["game_pk"]]
            assert game["home_starter"] == row["home"]["pitcher_order"][0]
            assert game["away_team_id"] == row["away"]["team_id"]
        assert not Path(asked["path"]).exists()


def test_the_pin_is_the_design_run(check) -> None:
    assert check.DESIGN == {
        "reference_sha256": "133a977beeb73b8a40fcb931e532d365e0317d0a9ab8be280c98ec15e63cbfd7",
        "data_sha256": "5b3ce8c81e984429421bd730f296f02ead7b0e1796b3589afe5005baeb92b968",
        "dates": 304,
        "games": 3999,
    }


@pytest.mark.parametrize("name", ["reference_sha256", "data_sha256", "dates", "games"])
def test_a_clean_run_that_is_not_the_design_run_does_not_pass(check, tmp_path: Path, name: str) -> None:
    files = Files(tmp_path)
    pin = files.pin()
    pin[name] = "0" * 64 if name.endswith("sha256") else pin[name] + 1
    assert files.compare(check, Fake(), expected=pin) == check.FAILED
    assert files.printed[-1] == f"FAIL: not the design run ({name} differ); 2 of 2 dates, 8 games compared"
    assert not any(line.startswith("PASS") for line in files.printed)
    warned = "these are not the design run's files: this comparison cannot print PASS"
    assert (warned in files.printed) == name.endswith("sha256")


def test_without_a_pin_of_its_own_a_run_is_held_to_the_design_run(check, tmp_path: Path) -> None:
    files = Files(tmp_path)
    assert files.compare(check, Fake(), expected=None) == check.FAILED
    assert files.printed[-1].startswith("FAIL: not the design run (reference_sha256, data_sha256, ")


@pytest.mark.parametrize(
    ("change", "passes"), [(2e-9, False), (-2e-9, False), (5e-10, True), (float("nan"), False)]
)
def test_one_changed_value_fails(check, tmp_path: Path, change: float, passes: bool) -> None:
    files = Files(tmp_path)
    pk = files.games[5]["pk"]

    def edit(answer: dict) -> None:
        if str(pk) in answer["games"]:
            answer["games"][str(pk)]["P"]["win"] += change

    assert files.compare(check, Fake(edit)) == (check.PASSED if passes else check.DIFFERED)
    if not passes:
        shown = "+nan" if math.isnan(change) else f"{change:+.3e}"
        assert files.diffs() == [f"DIFF {DAYS[1]} {pk} P win: {shown}"]
        assert files.printed[-1].startswith("FAIL: 1 differences")


@pytest.mark.parametrize("where", ["new forecasts", "data", "reference", "a version", "a whole date"])
def test_a_missing_game_fails(check, tmp_path: Path, where: str) -> None:
    files, edit = Files(tmp_path), None
    pk = files.games[5]["pk"]
    expected = [f"DIFF {DAYS[1]} {pk}: missing from the new forecasts"]
    if where == "new forecasts":

        def edit(answer: dict) -> None:
            answer["games"].pop(str(pk), None)

    elif where == "data":
        files.rows = [r for r in files.rows if r["game_pk"] != pk]
        expected = [f"DIFF {DAYS[1]} {pk}: the data has no played game with both starters on this date"]
    elif where == "reference":
        files.games = [g for g in files.games if g["pk"] != pk]
        expected = [f"DIFF {DAYS[1]} {pk}: not in the reference"]
    elif where == "a version":

        def edit(answer: dict) -> None:
            if str(pk) in answer["games"]:
                del answer["games"][str(pk)]["S"]

        expected = [f"DIFF {DAYS[1]} {pk} S: missing from the new forecasts"]
    else:
        # A date between the reference's first and last with games in the data only.
        later = [
            dict(r, game_pk=r["game_pk"] + 5000, game_start_utc="2024-04-04T23:05:00Z")
            for r in files.rows[:1]
        ]
        files.rows += later
        files.games.append(dict(files.games[-1], pk=800001, date="2024-04-05"))
        files.rows.append(dict(files.rows[0], game_pk=800001, game_start_utc="2024-04-05T23:05:00Z"))
        for game in files.games[-1:]:
            game["models"] = {v: {"forecast": f} for v, f in _forecasts(800001).items()}
        expected = [f"DIFF 2024-04-04 {later[0]['game_pk']}: not in the reference"]
    files.write()
    assert files.compare(check, Fake(edit)) == check.DIFFERED
    assert files.diffs() == expected


def test_only_differences_are_printed_or_saved(check, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    files = Files(tmp_path)

    def edit(answer: dict) -> None:
        for found in answer["games"].values():
            found["S"]["margin"] += 0.5

    fake = Fake(edit)
    assert files.compare(check, fake) == check.DIFFERED
    assert len(files.diffs()) == 8
    said = "\n".join(files.printed) + "".join(capsys.readouterr())
    assert sorted(p.name for p in files.progress.iterdir()) == [
        f"{DAYS[0]}.json",
        f"{DAYS[1]}.json",
        "meta.json",
    ]
    said += "".join(p.read_text("utf-8") for p in files.progress.iterdir() if p.name != "meta.json")
    for mark in ("71717", "93939", "123456"):
        assert mark not in said
    assert not any(Path(asked["path"]).exists() for asked in fake.asked)


def test_a_stopped_run_resumes_at_the_date_that_did_not_finish(check, tmp_path: Path) -> None:
    files = Files(tmp_path)

    class Dies(Fake):
        def __call__(self, request: dict) -> dict:
            if self.asked:
                raise RuntimeError("stopped")
            return super().__call__(request)

    with pytest.raises(RuntimeError):
        files.compare(check, Dies())
    assert not (files.progress / f"{DAYS[1]}.json").exists()
    again = Fake()
    assert files.compare(check, again) == check.PASSED
    assert [g["game_start_utc"][:10] for g in again.asked[0]["slate"]] == [DAYS[1]] * 4
    assert len(again.asked) == 1


def test_a_saved_difference_still_fails_after_a_resume(check, tmp_path: Path) -> None:
    files = Files(tmp_path)

    def edit(answer: dict) -> None:
        next(iter(answer["games"].values()))["S"]["win"] += 1.0

    assert files.compare(check, Fake(edit), dates=[DAYS[0]]) == check.DIFFERED
    assert files.compare(check, Fake()) == check.DIFFERED


def test_some_dates_alone_are_only_partial(check, tmp_path: Path) -> None:
    files, fake = Files(tmp_path), Fake()
    assert files.compare(check, fake, dates=[DAYS[1]]) == check.PARTIAL
    assert files.printed[-1] == "partial: 1 of 2 dates, 4 games compared, no difference so far"
    assert len(fake.asked) == 1
    with pytest.raises(check.Refused, match="not dates of the reference"):
        files.compare(check, fake, dates=["2024-04-01"])


@pytest.mark.parametrize("changed", ["data", "reference", "script"])
def test_other_files_cannot_continue_a_saved_comparison(
    check, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    files = Files(tmp_path)
    assert files.compare(check, Fake(), dates=[DAYS[0]]) == check.PARTIAL
    if changed == "script":
        other = tmp_path / "other.py"
        other.write_text("# another comparison script\n", encoding="utf-8")
        monkeypatch.setattr(check, "__file__", str(other))
    elif changed == "data":
        files.rows.append(dict(files.rows[0], game_pk=1, game_start_utc="2024-05-01T23:05:00Z"))
    else:
        files.games[0]["home_runs"] = 1
    files.write()
    with pytest.raises(check.Refused, match="other files"):
        files.compare(check, Fake())


def test_a_game_listed_twice_in_the_data_is_refused(check, tmp_path: Path) -> None:
    files = Files(tmp_path)
    files.rows.append(files.rows[-1])
    files.write()
    with pytest.raises(check.Refused, match="twice"):
        files.compare(check, Fake())


# The reference as the design run made it (mlbpa/stages.py, Era): one pass over every game.
ERA = """
import json, sys
from dataclasses import asdict
from pathlib import Path
forward, data, out, work = map(Path, sys.argv[1:5])
sys.path.insert(0, str(forward / "frozen"))
from mlbpa import env
env.lower_priority()
from mlbpa.comparison import build_materials, comparison_rows
from mlbpa.context import build_days, slate_of
from mlbpa.forecast import quiet_fits, run_model, targets_of
from mlbpa.loader import load_design, write_copy
from mlbpa.model import Settings, new_model_rows
quiet_fits()
deadline = env.Deadline()
frozen = json.loads((forward / "frozen" / "frozen_settings.json").read_text(encoding="utf-8"))
games = load_design(data)[0]
days = build_days(games, [slate_of(g) for g in games])
materials = build_materials(days, write_copy(games, work / "copy.jsonl"), deadline)
targets, results = targets_of(days), {g.pk: (g.home.runs, g.away.runs, g.known) for g in games}
comparison = comparison_rows(materials, frozen["comparison_half_life"], deadline)
new = new_model_rows(days, Settings(**frozen["settings"]), deadline)
inputs = {name: (rows, None) for name, rows in new.items()}
inputs |= {"comparison_" + v: (comparison.rows[v], comparison.v8[v]) for v in ("S", "P")}
models = {name: run_model(targets, rows, results, deadline, v8)[0] for name, (rows, v8) in inputs.items()}
fields = ("home_mean", "away_mean", "margin", "total", "win", "logit_win")
listed = [
    {"pk": g.pk, "date": g.date.isoformat(),
     "models": {n: {"forecast": {f: float(asdict(m[g.pk])[f]) for f in fields}} for n, m in models.items()}}
    for g in games if g.season > 2024
]
out.write_text(json.dumps({"games": listed}), encoding="utf-8")
"""


def test_one_date_at_a_time_reproduces_a_pass_over_the_whole_era(check, tmp_path: Path) -> None:
    import runner

    data, reference, work = tmp_path / "data.jsonl", tmp_path / "reference.json", tmp_path / "work"
    data.write_text("".join(json.dumps(r) + "\n" for r in synth.rows()), encoding="utf-8")
    work.mkdir()
    command = [sys.executable, "-I", "-B", "-c", ERA, *map(str, (made.FORWARD, data, reference, work))]
    built = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
    assert built.returncode == 0, built.stderr[-2000:]
    # Both seasons' first dates (a fit) and the last date, whose month has earlier days of its own.
    dates = ["2025-04-01", "2026-04-01", "2026-04-10"]
    printed: list[str] = []
    found = check.compare(
        reference, data, tmp_path / "progress", runner.forecast_process, dates=dates, out=printed.append
    )
    assert (found, [line for line in printed if line.startswith("DIFF")]) == (check.PARTIAL, [])
    assert printed[-1].startswith("partial: 3 of ")
    assert ", 12 games compared" in printed[-1]


@pytest.mark.skipif(sys.platform != "win32", reason="the runner's lock and priority calls are Windows")
def test_the_command_line_runs_the_real_process_in_isolation(tmp_path: Path) -> None:
    rows = synth.rows()
    reference = [
        {"pk": r["game_pk"], "date": "2025-04-01", "models": {"S": {"forecast": {"win": 2.0}}}}
        for r in rows
        if r["game_start_utc"].startswith("2025-04-01")
    ]
    files = {"--reference": tmp_path / "reference.json", "--data": tmp_path / "data.jsonl"}
    files["--reference"].write_text(json.dumps({"games": reference}), encoding="utf-8")
    files["--data"].write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    files["--progress"] = tmp_path / "progress"
    command = [sys.executable, "-I", "-B", str(SCRIPT), "--dates", "2025-04-01"]
    command += [str(part) for pair in files.items() for part in pair]
    done = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
    assert done.returncode == 1, done.stderr
    lines = done.stdout.splitlines()
    pk = min(game["pk"] for game in reference)
    assert f"DIFF 2025-04-01 {pk} P: not in the reference" in lines
    assert any(line.startswith(f"DIFF 2025-04-01 {pk} S win: -1.") for line in lines)
    assert lines[-1].startswith("FAIL: ")
