"""Step 6 of the 2027 test (plan section 9): the forward forecast process against the design run.

    python -I -B design_check/compare_design.py --reference design_per_game.json --data design.jsonl
        --progress FOLDER [--dates 2025-05-01 ...]

For each reference date the frozen forecast process gets the box rows dated before it and that date's
games, with the starters who did start, as the design run had them. Only differences (new minus reference)
are printed or saved: never a forecast value, an error or a score. A finished date is not run again.

Exit 0: the design run's own two files, all its dates and games compared and clean. 1: a difference.
2: clean so far, not every date compared. 3: refused or failed, or clean but not the design run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
FORWARD = HERE.parent
sys.path.insert(0, str(FORWARD))  # -I leaves the script's folders off the path

import hashes

EASTERN = ZoneInfo("America/New_York")
TOLERANCE = 1e-9
PLAYED_PREFIXES = ("Final", "Game Over", "Completed")  # as the frozen loader has them
PASSED, DIFFERED, PARTIAL, FAILED = 0, 1, 2, 3
# The design run's two files and what they hold. Nothing else can pass, and the command line cannot
# change this: a shorter or edited reference would otherwise compare cleanly against less.
DESIGN = {
    "reference_sha256": "133a977beeb73b8a40fcb931e532d365e0317d0a9ab8be280c98ec15e63cbfd7",
    "data_sha256": "5b3ce8c81e984429421bd730f296f02ead7b0e1796b3589afe5005baeb92b968",
    "dates": 304,
    "games": 3999,
}


class Refused(RuntimeError):
    pass


def eastern_date(start_utc: str) -> str:
    moment = datetime.fromisoformat(start_utc)
    return moment.astimezone(EASTERN).date().isoformat()


def read_reference(path: Path) -> dict[str, dict[int, dict]]:
    """date -> pk -> version -> forecast. The design run's errors and final scores are dropped here."""
    out: dict[str, dict[int, dict]] = {}
    seen: set[int] = set()
    for game in json.loads(path.read_text(encoding="utf-8"))["games"]:
        pk = int(game["pk"])
        if pk in seen:
            raise Refused(f"game {pk} is in the reference twice")
        seen.add(pk)
        out.setdefault(game["date"], {})[pk] = {
            version: model["forecast"] for version, model in game["models"].items()
        }
    if not out:
        raise Refused("the reference lists no game")
    return out


def slate_item(row: dict) -> dict | None:
    """The game as the design run had it: the starters are the pitchers who did start."""
    item = {
        "game_pk": int(row["game_pk"]),
        "game_start_utc": row["game_start_utc"],
        "venue_id": row["venue_id"],
    }
    for side in ("home", "away"):
        pitchers = row[side].get("pitcher_order")
        if not pitchers:
            return None
        item[f"{side}_team_id"] = row[side]["team_id"]
        item[f"{side}_starter"] = pitchers[0]
    return item


def read_data(path: Path) -> tuple[dict[str, list[bytes]], dict[str, dict[int, dict | None]]]:
    """By Eastern date: every row's own bytes, and the played games as slate items."""
    lines: dict[str, list[bytes]] = {}
    games: dict[str, dict[int, dict | None]] = {}
    seen: set[int] = set()
    with path.open("rb") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            pk = int(row["game_pk"])
            if pk in seen:
                # Picking a version is the frozen loader's job; this script does not repeat it.
                raise Refused(f"game {pk} is in the data twice; one row per game is needed")
            seen.add(pk)
            day = eastern_date(row["game_start_utc"])
            lines.setdefault(day, []).append(line.rstrip(b"\r\n") + b"\n")
            if str(row["status"]).startswith(PLAYED_PREFIXES):
                games.setdefault(day, {})[pk] = slate_item(row)
    return lines, games


def differences(reference: dict[int, dict], new: dict[int, dict]) -> list[list]:
    """[pk, version, field, what] wherever the two disagree; a number in `what` is new minus reference."""
    lost, extra = "missing from the new forecasts", "not in the reference"
    found = []
    for pk in sorted(set(reference) | set(new)):
        if pk not in new or pk not in reference:
            found.append([pk, None, None, lost if pk not in new else extra])
            continue
        for version in sorted(set(reference[pk]) | set(new[pk])):
            old, now = reference[pk].get(version), new[pk].get(version)
            if old is None or now is None:
                found.append([pk, version, None, lost if now is None else extra])
                continue
            for field in sorted(set(old) | set(now)):
                if field not in old or field not in now:
                    found.append([pk, version, field, lost if field not in now else extra])
                    continue
                delta = now[field] - old[field]
                if not abs(delta) <= TOLERANCE:  # written this way round so that NaN is a difference
                    found.append([pk, version, field, f"{delta:+.3e}"])
    return found


def one_date(
    expected: dict[int, dict],
    played: dict[int, dict | None],
    history: list[bytes],
    forecaster: Callable[[dict], dict],
) -> dict:
    usable = {pk: expected[pk] for pk in expected if played.get(pk)}
    rows = [
        [pk, None, None, "the data has no played game with both starters on this date"]
        for pk in sorted(set(expected) - set(usable))
    ]
    rows += [[pk, None, None, "not in the reference"] for pk in sorted(set(played) - set(expected))]
    if usable:
        with tempfile.TemporaryDirectory(prefix="mlbpa-compare-") as temp:
            path = Path(temp) / "history.jsonl"
            with path.open("wb") as handle:
                handle.writelines(history)
            slate = [played[pk] for pk in sorted(usable)]
            result = forecaster({"history": str(path), "slate": slate, "work": temp})
        rows += [[int(pk), None, None, "its data row did not load"] for pk in result["unusable"]]
        rows += differences(usable, {int(pk): found for pk, found in result["games"].items()})
    return {"games": len(expected), "differences": rows}


def identity(reference: Path, data: Path) -> dict[str, str]:
    """What a saved date depends on. A change to the runner outside the forecast path does not void it."""
    return {
        "reference_sha256": hashes.sha256(reference),
        "data_sha256": hashes.sha256(data),
        "model_list_sha256": hashes.sha256(hashes.MODEL_FILES),
        "forecast_worker_sha256": hashes.sha256(FORWARD / "forecast_worker.py"),
        "hashes_sha256": hashes.sha256(FORWARD / "hashes.py"),
        "script_sha256": hashes.sha256(Path(__file__)),
    }


def _write(path: Path, value: dict) -> None:
    part = path.with_suffix(".part")
    part.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    os.replace(part, path)


def compare(
    reference_path: Path,
    data_path: Path,
    progress: Path,
    forecaster: Callable[[dict], dict],
    *,
    dates: list[str] | None = None,
    out: Callable[[str], None] = print,
    expected: dict | None = None,
) -> int:
    expected = DESIGN if expected is None else expected
    reference = read_reference(reference_path)
    lines, games = read_data(data_path)
    # A date inside the design span with games in the data and none in the reference is compared too.
    span = min(reference), max(reference)
    every = sorted(set(reference) | {day for day in games if span[0] <= day <= span[1]})
    wanted = every if dates is None else list(dict.fromkeys(dates))
    if set(wanted) - set(every):
        raise Refused("not dates of the reference: " + ", ".join(sorted(set(wanted) - set(every))))

    progress.mkdir(parents=True, exist_ok=True)
    gated = identity(reference_path, data_path)
    meta = progress / "meta.json"
    if not meta.exists():
        _write(meta, {"gated": gated})
    elif json.loads(meta.read_text(encoding="utf-8"))["gated"] != gated:
        raise Refused("this folder holds a comparison of other files; give a new --progress folder")
    if any(gated[key] != expected[key] for key in ("reference_sha256", "data_sha256")):
        out("these are not the design run's files: this comparison cannot print PASS")

    for day in wanted:
        saved = progress / f"{day}.json"
        if saved.exists():
            continue
        began = time.monotonic()
        history = [line for earlier in sorted(lines) if earlier < day for line in lines[earlier]]
        result = one_date(reference.get(day, {}), games.get(day, {}), history, forecaster)
        _write(saved, result)
        for pk, version, field, what in result["differences"]:
            where = " ".join(str(part) for part in (day, pk, version, field) if part is not None)
            out(f"DIFF {where}: {what}")
        out(
            f"{day}: {result['games']} games, {len(result['differences'])} differences, "
            f"{time.monotonic() - began:.0f} s"
        )

    done = [
        json.loads((progress / f"{day}.json").read_text(encoding="utf-8"))
        for day in every
        if (progress / f"{day}.json").exists()
    ]
    rows = sum(len(found["differences"]) for found in done)
    total = sum(found["games"] for found in done)
    compared = f"{len(done)} of {len(every)} dates, {total} games compared"
    if rows:
        out(f"FAIL: {rows} differences; {compared}")
        return DIFFERED
    if len(done) < len(every):
        out(f"partial: {compared}, no difference so far")
        return PARTIAL
    held = {**gated, "dates": len(every), "games": total}
    wrong = [name for name, value in expected.items() if held[name] != value]
    if wrong:
        out(f"FAIL: not the design run ({', '.join(wrong)} differ); {compared}")
        return FAILED
    out(f"PASS: {compared}, no difference above {TOLERANCE:g}")
    return PASSED


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--dates", nargs="+", type=lambda text: date.fromisoformat(text).isoformat())
    args = parser.parse_args(argv)
    try:
        import runner
        from run_forward import quiet

        runner.check_versions()
        quiet()
        hashes.check(hashes.MODEL_FILES, FORWARD, "frozen")
        hashes.check(runner.RUNNER_FILES, FORWARD, "capture")
        return compare(args.reference, args.data, args.progress, runner.forecast_process, dates=args.dates)
    except Exception as error:  # noqa: BLE001 - a traceback or a library's message could show values
        if type(error).__name__ in ("Refused", "HashMismatch", "ChildFailed"):
            print(f"failed: {error}", file=sys.stderr)
        else:
            frame = error.__traceback__
            while frame and frame.tb_next:
                frame = frame.tb_next
            where = f"{Path(frame.tb_frame.f_code.co_filename).name}:{frame.tb_lineno}" if frame else "?"
            print(f"failed: {type(error).__name__} at {where}", file=sys.stderr)
        return FAILED


if __name__ == "__main__":
    sys.exit(main())
