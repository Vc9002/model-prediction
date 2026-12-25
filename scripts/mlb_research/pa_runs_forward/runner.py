"""The morning run of the MLB new-games test (plan section 3), and the lines that set it up.

Everything printed is a count, a time, a hash or a cause. Forecast values are written to files only.
"""

from __future__ import annotations

import json
import msvcrt
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import contextmanager, suppress
from datetime import UTC, date, datetime, time, timedelta
from importlib.metadata import version
from itertools import chain
from pathlib import Path
from zoneinfo import ZoneInfo

import hashes
import mlb_log as log

HERE = Path(__file__).resolve().parent
RUNNER_FILES = HERE / "runner_files.sha256"
HEADS = HERE.parents[2] / "outputs" / "mlb" / "pa_runs_forward" / "heads.csv"
EASTERN = ZoneInfo("America/New_York")
TEST_FOLDER = Path("research") / "mlb_pa_runs_forward"
CAPTURE_STORE = "capture/boxscores.jsonl"
ALERTS = "ALERT.txt"  # in the root; the health check adds to it too
HALT = "HALT.txt"

RUN_AT = time(9, 0)
RETRY_AT = (time(9, 15), time(9, 30), time(9, 45))
LATE_AFTER = time(9, 5)
EARLIEST_START = time(10, 0)  # Eastern; a game listed before this is outside the test
LEAD = timedelta(minutes=10)
DOUBLEHEADER = ("Y", "S")  # the schedule's marks: the two games follow each other, or are sold apart
FULL_DAY_GAMES = 10  # games listed: Opening Night and an overseas series have one or two
CLOCK_SLACK = timedelta(minutes=5)
SCHEDULE_DAYS_BACK = 7
SEASON_OPENS = (3, 1)  # earlier than any regular-season game
# The design run starts on 2024-03-20; rows from 2027 on come from the test's own log.
HISTORY_FROM, HISTORY_BEFORE = date(2024, 3, 20), date(2027, 1, 1)
PLAYED_PREFIXES = ("Final", "Game Over", "Completed")  # as the frozen loader has them
NOT_PLAYED = ("Postponed", "Cancelled")
PINNED = {  # requirements.txt says the same; a test holds them together
    "numpy": "2.5.2",
    "scipy": "1.18.0",
    "scikit-learn": "1.9.0",
    "joblib": "1.5.3",
    "threadpoolctl": "3.6.0",
    "narwhals": "2.24.0",
    "PyYAML": "6.0.3",
    "tzdata": "2026.3",
}
PINNED_PYTHON = (3, 12, 10)

EXIT_OK, EXIT_FAILED, EXIT_HALTED, EXIT_CLOCK, EXIT_LOCKED = 0, 1, 2, 3, 75

Clock = Callable[[], datetime]


class Halt(RuntimeError):
    """Something that only the operator may clear."""


class Refused(RuntimeError):
    """The command does not apply now; nothing was written."""


def eastern(moment: datetime) -> datetime:
    return moment.astimezone(EASTERN)


def instant(text: str) -> datetime:
    return datetime.fromisoformat(text)


def is_played(status: object) -> bool:
    return str(status).startswith(PLAYED_PREFIXES)


def utc_now() -> datetime:
    return datetime.now(UTC)


def check_versions() -> None:
    found = {name: version(name) for name in PINNED}
    if found != PINNED or sys.version_info[:3] != PINNED_PYTHON:
        raise Refused(f"wrong versions: python {sys.version.split()[0]}, {found}")


def capture_process(request: dict) -> dict:
    """One capture step in its own process, from the test's own copy of the code."""
    return _child("capture_worker.py", request, timeout=600)


def forecast_process(request: dict) -> dict:
    return _child("forecast_worker.py", request, timeout=1200)


def _child(worker: str, request: dict, *, timeout: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="mlbpa-") as temp:
        out, asked = Path(temp) / "out.json", Path(temp) / "request.json"
        asked.write_text(json.dumps({**request, "out": str(out)}), encoding="utf-8")
        done = subprocess.run(
            [sys.executable, "-I", "-B", str(HERE / worker), str(asked)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if done.returncode:
            # The worker's last line is its own filtered message.
            lines = done.stderr.strip().splitlines()
            raise ChildFailed(lines[-1] if lines else f"exit {done.returncode}")
        return json.loads(out.read_text(encoding="utf-8"))


class ChildFailed(RuntimeError):
    pass


@contextmanager
def run_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "lock", "a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise BlockingIOError("another pass holds the lock") from error
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def halt(root: Path, reason: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with open(root / HALT, "a", encoding="utf-8") as handle:
        handle.write(f"{utc_now().isoformat()} {reason}\n")


def check_code(records: list[dict]) -> None:
    """The files are those on their lists, and the lists are those the log was started with."""
    hashes.check(hashes.MODEL_FILES, HERE, "frozen")
    hashes.check(RUNNER_FILES, HERE, "capture")
    model = records[0]["data"]["model_list_sha256"]
    if hashes.sha256(hashes.MODEL_FILES) != model:
        raise Halt("the model-file list is not the one the test was started with")
    accepted = [r["data"]["runner_list_sha256"] for r in records if r["kind"] in ("start", "code")]
    if hashes.sha256(RUNNER_FILES) != accepted[-1]:
        raise Halt("the runner and capture list is not the accepted one")


def checked_records(root: Path) -> list[dict]:
    """The log, after every check that must hold before anything is added to it."""
    if (root / HALT).exists():
        raise Halt("HALT.txt is there; only the operator clears it")
    records = log.verify(root)
    if not records:
        raise Refused("the test has not been started in this folder")
    log.check_saved(root, records)
    check_code(records)
    return records


def start(root: Path, data_file: Path, copy: Path, *, clock: Clock = utc_now) -> dict:
    """Freeze the pre-2027 box scores and write the first line."""
    if log.verify(root):
        raise Refused("the log already has a start line")
    if (copy / log.CHAIN).exists():
        raise Refused("there is already a second copy of a log; a new start would write over its test")
    hashes.check(hashes.MODEL_FILES, HERE, "frozen")
    hashes.check(RUNNER_FILES, HERE, "capture")
    kept, played = [], Counter()
    for row in log.read_rows(data_file):
        day = eastern(instant(str(row["game_start_utc"]))).date()
        if HISTORY_FROM <= day < HISTORY_BEFORE:
            kept.append(log.canonical(row) + b"\n")
            if is_played(row["status"]):
                played[day.year] += 1
    if not kept:
        raise Refused("the data file has no rows from before 2027")
    blob = b"".join(kept)
    log.write_file(root / log.HISTORY, blob)
    data = {
        "history_sha256": log.sha256_bytes(blob),
        "history_rows": len(kept),
        "played_by_season": {str(year): count for year, count in sorted(played.items())},
        "model_list_sha256": hashes.sha256(hashes.MODEL_FILES),
        "runner_list_sha256": hashes.sha256(RUNNER_FILES),
    }
    log.append(root, "start", None, data, now=clock())
    return data


# --- the slate ----------------------------------------------------------------------------------


def schedule_games(reply: dict) -> list[dict]:
    return [game for day in reply.get("dates", []) for game in day.get("games", [])]


def _state(game: dict) -> str:
    return str(game.get("status", {}).get("detailedState") or "")


def _finished(game: dict) -> bool:
    return game.get("status", {}).get("abstractGameState") == "Final" and not _state(game).startswith(
        NOT_PLAYED
    )


def with_box_score(rows: Iterable[dict]) -> set[int]:
    return {int(row["game_pk"]) for row in rows if log.has_box_score(row) and is_played(row["status"])}


def missing_box_scores(reply: dict, saved: set[int]) -> list[int]:
    """Regular-season games listed as finished for which no box score is saved."""
    finished = {int(g["gamePk"]) for g in schedule_games(reply) if g.get("gameType") == "R" and _finished(g)}
    return sorted(finished - saved)


def still_missing(reply: dict, saved: set[int], before: list[int]) -> list[int]:
    """What this reply shows as missing, and what was asked for before and has left its date range.

    Without the second part a game whose feed keeps failing would be forgotten after a week.
    """
    listed = {int(g["gamePk"]) for g in schedule_games(reply)}
    return sorted((set(missing_box_scores(reply, saved)) | (set(before) - listed)) - saved)


def _time_unset(game: dict, today: date) -> bool:
    if game.get("status", {}).get("startTimeTBD") or not game.get("gameDate"):
        return True
    listed = eastern(instant(game["gameDate"]))
    # A second game listed before 10:00 ET carries a placeholder, not a start of its own.
    second = game.get("gameNumber") == 2 and game.get("doubleHeader") in DOUBLEHEADER
    return listed.date() != today or (second and listed.time() < EARLIEST_START)


def _clubs(game: dict) -> frozenset:
    return frozenset(
        game.get("teams", {}).get(side, {}).get("team", {}).get("id") for side in ("home", "away")
    )


def _first_of_doubleheader(game: dict, listed: dict[int, dict], today: date) -> int | None:
    """If `game` is the second of a doubleheader, the first one, provided its own start is set."""
    if game.get("gameNumber") != 2 or game.get("doubleHeader") not in DOUBLEHEADER or None in _clubs(game):
        return None
    firsts = [
        pk
        for pk, other in listed.items()
        if other.get("gameNumber") == 1
        and other.get("doubleHeader") in DOUBLEHEADER
        and _clubs(other) == _clubs(game)
        and not _state(other).startswith(NOT_PLAYED)
        and not _time_unset(other, today)
    ]
    return firsts[0] if len(firsts) == 1 else None


def slate_of(reply: dict, today: date, cutoff: datetime) -> tuple[list[dict], dict[int, str], list[int]]:
    """Today's games to forecast, today's games not forecast with the cause, and all listed ids."""
    listed: dict[int, dict] = {}
    for game in schedule_games(reply):
        if game.get("gameType") == "R" and game.get("officialDate") == today.isoformat():
            listed[int(game["gamePk"])] = game
    eligible, causes = [], {}
    for pk, game in sorted(listed.items()):
        sides = {side: game.get("teams", {}).get(side, {}) for side in ("home", "away")}
        ids = {
            "venue_id": game.get("venue", {}).get("id"),
            **{f"{side}_team_id": s.get("team", {}).get("id") for side, s in sides.items()},
        }
        # A doubleheader's second game often has no time of its own. It is still forecast, against the
        # first game's start: the forecast must be saved before that. The 10:00 rule is about a game's
        # own listed time, which this one does not have, so it never applies to a second game.
        start, first = game.get("gameDate"), None
        if _time_unset(game, today):
            first = _first_of_doubleheader(game, listed, today)
            start = None if first is None else listed[first]["gameDate"]
        if _state(game).startswith(NOT_PLAYED):
            causes[pk] = "POSTPONED_OR_CANCELLED"
        elif start is None:
            causes[pk] = "START_TIME_UNSET"
        elif first is None and eastern(instant(start)).time() < EARLIEST_START:
            causes[pk] = "BEFORE_10_ET"
        elif instant(start) < cutoff + LEAD:
            causes[pk] = "STARTS_TOO_SOON"
        elif None in ids.values():
            causes[pk] = "BAD_SLATE_ROW"
        else:
            eligible.append(
                {
                    "game_pk": pk,
                    "game_start_utc": start,
                    **({} if first is None else {"start_is_game_one": first}),
                    **ids,
                    **{
                        f"{side}_starter": s.get("probablePitcher", {}).get("id") for side, s in sides.items()
                    },
                }
            )
    return eligible, causes, sorted(listed)


# --- the morning run ----------------------------------------------------------------------------


def _why(error: Exception) -> str:
    """The worker's own filtered message; a timeout's text would only repeat the command."""
    return str(error)[:80] if isinstance(error, ChildFailed) else type(error).__name__


def _collect(
    root: Path,
    today: date,
    *,
    clock: Clock,
    sleep: Callable,
    capture: Callable,
    logged: set[int],
    missing: list[int],
    days_back: int,
):
    """Box scores then schedule, again at 09:15, 09:30 and 09:45 while anything is missing."""
    waits = [at for at in RETRY_AT if at > eastern(clock()).time()]
    store = root / CAPTURE_STORE
    replies: list[dict] = []
    errors: list[str] = []
    attempts = 0
    while True:
        attempts += 1
        failed = False
        try:
            capture({"op": "boxscores", "end_date": today.isoformat(), "store": str(store), "again": missing})
        except (ChildFailed, subprocess.TimeoutExpired) as error:
            errors.append(f"boxscores: {_why(error)}")
            failed = True
        try:
            reply = capture(
                {
                    "op": "schedule",
                    "start_date": (today - timedelta(days=days_back)).isoformat(),
                    "end_date": today.isoformat(),
                }
            )
            replies.append({**reply, "attempt": attempts})
        except (ChildFailed, subprocess.TimeoutExpired) as error:
            errors.append(f"schedule: {_why(error)}")
            failed = True
        if replies:
            saved = logged | with_box_score(log.read_rows(store))
            missing = still_missing(replies[-1]["reply"], saved, missing)
        if (replies and not missing and not failed) or not waits:
            return replies, missing, errors, attempts
        moment = eastern(clock())
        wake = datetime.combine(today, waits.pop(0), EASTERN)
        sleep(max(0.0, (wake - moment).total_seconds()))


def new_versions(latest: dict[int, str], fetched: Iterable[dict]) -> list[dict]:
    """The fetched box scores that say something the log does not."""
    return [row for row in fetched if latest.get(int(row["game_pk"])) != log.version_of(row)]


def _write_history(path: Path, rows: Iterable[dict], today: date) -> None:
    """What the forecast process sees: games that began before today, every version, oldest first."""
    with open(path, "wb") as handle:
        for row in rows:
            if eastern(instant(str(row["game_start_utc"]))).date() < today:
                handle.write(log.canonical(row) + b"\n")


def _failed(
    root: Path,
    copy: Path,
    today: date,
    cause: str,
    detail: str,
    *,
    clock: Clock,
    out: Callable[[str], None],
) -> None:
    """A morning that saved nothing still leaves its cause in the log, where the read counts its misses."""
    log.append(root, "failed", today.isoformat(), {"cause": cause, "detail": detail[:200]}, now=clock())
    _second_copy(root, copy, out)


def morning(
    root: Path,
    copy: Path,
    *,
    clock: Clock = utc_now,
    sleep: Callable[[float], None],
    capture: Callable[[dict], dict] = capture_process,
    forecaster: Callable[[dict], dict] = forecast_process,
    heads: Path | None = None,
    out: Callable[[str], None] = print,
) -> int:
    log.check_not_ahead(root, copy)  # before anything is collected or saved
    records = checked_records(root)
    started = clock()
    today = eastern(started).date()
    alert_if_copy_lost(root, copy, records, at=started, out=out)
    if (root / log.READ_STARTED).exists():
        raise Refused("the sealed read has begun; nothing more is added")
    # The newest stamp, not the last line's: a failed morning's line may itself carry a slow clock.
    newest = max(instant(r["utc"]) for r in records)
    if started < newest - CLOCK_SLACK:
        out("the clock is behind the last log line")
        if today >= eastern(newest).date():  # an earlier date than that is not to be trusted at all
            _failed(root, copy, today, "CLOCK_BEHIND", "", clock=clock, out=out)
        return EXIT_CLOCK
    if eastern(started).time() < RUN_AT:
        raise Refused("the morning run starts at 09:00 ET")
    if any(r["event_id"] == today.isoformat() for r in log.runs(records)):
        _second_copy(root, copy, out)
        if heads is not None:
            _add_heads(heads, records, out)
        out(f"{today} is already saved")
        return EXIT_OK

    try:
        return _save_morning(
            root,
            copy,
            records,
            started,
            clock=clock,
            sleep=sleep,
            capture=capture,
            forecaster=forecaster,
            heads=heads,
            out=out,
        )
    except (Halt, log.ChainError):  # the log itself is in doubt
        raise
    except Exception as error:
        with suppress(OSError, log.ChainError):  # the first error is the one to report
            if all(r["event_id"] != today.isoformat() for r in log.runs(log.verify(root))):
                _failed(root, copy, today, "ERROR", type(error).__name__, clock=clock, out=out)
        raise


def _save_morning(
    root: Path,
    copy: Path,
    records: list[dict],
    started: datetime,
    *,
    clock: Clock,
    sleep: Callable[[float], None],
    capture: Callable[[dict], dict],
    forecaster: Callable[[dict], dict],
    heads: Path | None,
    out: Callable[[str], None],
) -> int:
    """Collect, forecast and save one morning that is not saved yet."""
    today = eastern(started).date()
    latest, logged = {}, set()
    for row in log.logged_rows(root, records):
        latest[int(row["game_pk"])] = log.version_of(row)
        logged |= with_box_score([row])
    before = log.runs(records)
    days_back = SCHEDULE_DAYS_BACK
    if not before:  # an empty capture file starts only three days back: ask about the whole season
        days_back = max(days_back, (today - date(today.year, *SEASON_OPENS)).days)
    replies, missing, errors, attempts = _collect(
        root,
        today,
        clock=clock,
        sleep=sleep,
        capture=capture,
        logged=logged,
        missing=before[-1]["data"]["missing_box"] if before else [],  # asked for again at once
        days_back=days_back,
    )
    if not replies:
        why = "; ".join(sorted(set(errors)))
        out(f"no schedule after {attempts} attempts; nothing saved ({why})")
        _failed(root, copy, today, "NO_SCHEDULE", why, clock=clock, out=out)
        return EXIT_FAILED

    cutoff = clock()
    added = new_versions(latest, log.read_rows(root / CAPTURE_STORE))
    stamps = [r["observed_at_utc"] for r in replies] + [r["observed_at_utc"] for r in added]
    if any(instant(stamp) > cutoff for stamp in stamps):
        out("an input is stamped later than the cut-off; nothing saved")
        _failed(root, copy, today, "INPUT_STAMPED_LATE", "", clock=clock, out=out)
        return EXIT_CLOCK

    used = replies[-1]  # an earlier attempt's, when a later request failed
    eligible, causes, listed = slate_of(used["reply"], today, cutoff)
    schedule_used = {
        "attempt": used["attempt"],
        "attempts": attempts,
        "observed_at_utc": used["observed_at_utc"],
        "sha256": used["sha256"],
        "age_seconds": round((cutoff - instant(used["observed_at_utc"])).total_seconds(), 1),
    }
    forecasts, reasons, unusable, errored = {}, {}, [], {}
    if eligible:
        with tempfile.TemporaryDirectory(prefix="mlbpa-") as temp:
            history_file, work = Path(temp) / "history.jsonl", Path(temp) / "work"
            work.mkdir()
            _write_history(history_file, chain(log.logged_rows(root, records), added), today)
            try:
                result = forecaster({"history": str(history_file), "slate": eligible, "work": str(work)})
            except (ChildFailed, subprocess.TimeoutExpired) as error:
                out(f"the forecast failed; nothing saved ({_why(error)})")
                _failed(root, copy, today, "FORECAST_FAILED", _why(error), clock=clock, out=out)
                return EXIT_FAILED
        forecasts, reasons = result["games"], result["reasons"]
        unusable = result.get("unusable", [])
        errored = result.get("failed", {})  # games it could not forecast, each with why
    for pk, (cause, _) in errored.items():
        causes[int(pk)] = cause

    saved_at = clock()
    begun = {g["game_pk"] for g in eligible if instant(g["game_start_utc"]) <= saved_at}
    for pk in sorted(begun):
        causes[pk] = "STARTED_BEFORE_SAVE"
        forecasts.pop(str(pk), None)
    starters = Counter(
        "saved" if g[f"{side}_starter"] is not None else "not_named"
        for g in eligible
        if g["game_pk"] not in causes
        for side in ("home", "away")
    )
    # Games first seen after the morning that follows them. The first run has no morning before it.
    late_box = sorted(
        int(r["game_pk"])
        for r in added
        if before
        and int(r["game_pk"]) not in latest
        and eastern(instant(str(r["game_start_utc"]))).date() < today - timedelta(days=1)
    )
    late = eastern(started).time() > LATE_AFTER
    run = {
        "started_utc": started.isoformat(),
        "cutoff_utc": cutoff.isoformat(),
        "saved_utc": saved_at.isoformat(),
        "late": late,
        "attempts": attempts,
        "listed": listed,
        "forecast": sorted(int(pk) for pk in forecasts),
        "pairs_p": sum("P" in versions for versions in forecasts.values()),
        "causes": {str(pk): cause for pk, cause in sorted(causes.items())},
        "starters_saved": starters["saved"],
        "starters_not_named": starters["not_named"],
        "missing_box": missing,
        "late_box": late_box,
        "new_box_versions": len(added),
        "unusable_rows": unusable,
        "game_errors": {pk: detail for pk, (_, detail) in sorted(errored.items()) if detail},
        "capture_errors": errors,
    }
    files = {
        "schedule.json": log.canonical(replies),
        log.BOXSCORES: b"".join(log.canonical(r) + b"\n" for r in added),
        "slate.json": log.canonical(
            {"games": eligible, "causes": run["causes"], "schedule_reply": schedule_used}
        ),
        "forecasts.json": log.canonical({"games": forecasts, "reasons": reasons}),
    }
    digest = log.write_day(root, today.isoformat(), files)
    record = log.append(root, "run", today.isoformat(), {**run, "files_sha256": digest}, now=clock())
    _second_copy(root, copy, out)
    if heads is not None:
        _add_heads(heads, [*records, record], out)

    out(
        f"{today}: listed {len(listed)}, forecast {len(forecasts)}, pairs with P {run['pairs_p']}, "
        f"not forecast {dict(sorted(Counter(causes.values()).items()))}"
    )
    out(
        f"starters saved {starters['saved']}, not named {starters['not_named']}; box scores added "
        f"{len(added)}, late {len(late_box)}, still missing {len(missing)}, unusable {len(unusable)}; "
        f"attempts {attempts}{', late run' if late else ''}; log line {record['seq']} {record['hash'][:16]}"
    )
    if errors:
        out("capture errors: " + "; ".join(sorted(set(errors))))
    return EXIT_OK


def alert_if_copy_lost(
    root: Path, copy: Path, records: list[dict], *, at: datetime, out: Callable[[str], None]
) -> None:
    """The first morning writes the second copy. Not there after that, it was lost or is out of reach.

    Call it before the next write, which puts the copy back and hides that it was gone.
    """
    if not any(r["kind"] in ("run", "failed") for r in records):
        return
    try:
        if log.verify(copy):
            return
    except (OSError, log.ChainError):
        return  # unreadable or damaged: writing the copy reports that
    words = "the second copy of the log was missing"
    with open(root / ALERTS, "a", encoding="utf-8") as handle:
        handle.write(f"{at.isoformat()} {words}\n")
    out(f"ALERT: {words}")


def _second_copy(root: Path, copy: Path, out: Callable[[str], None]) -> None:
    """A copy that fails is reported; the next pass and the health check try again."""
    try:
        log.mirror(root, copy)
    except (OSError, log.ChainError) as error:
        out(f"second copy failed: {type(error).__name__}: {error}")


def _add_heads(path: Path, records: list[dict], out: Callable[[str], None]) -> None:
    """One line per saved morning in the tracked file. A line a failed write lost is added next time."""
    try:
        written = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        have = set(written.splitlines())
        lines = [f"{r['event_id']},{r['seq']},{r['hash']}" for r in log.runs(records)]
        new = [line for line in lines if line not in have]
        if not new:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        # A write cut off part way leaves no newline; the next line must not run into it.
        lead = "date,seq,hash\n" if not written else "" if written.endswith("\n") else "\n"
        with open(path, "a", encoding="utf-8", newline="") as handle:
            handle.write(lead + "".join(f"{line}\n" for line in new))
    except OSError as error:
        out(f"chain heads not written: {type(error).__name__}: {error}")


# --- counts, window, code -----------------------------------------------------------------------


def clean(run: dict) -> bool:
    """On time, at least one forecast saved, every game it could cover forecast, no box score missing."""
    d = run["data"]
    faults = {c for c in d["causes"].values()} - {"POSTPONED_OR_CANCELLED", "BEFORE_10_ET"}
    return bool(d["forecast"]) and not (d["late"] or faults or d["missing_box"] or d["unusable_rows"])


def clean_in_a_row(records: list[dict]) -> int:
    """Clean mornings on consecutive dates, up to the latest saved one.

    None before the first full day counts: the seven start there, not with Opening Night. Light days
    after it count like any other.
    """
    bad = voided(records)
    runs = log.runs(records)
    full = (i for i, run in enumerate(runs) if len(run["data"]["listed"]) >= FULL_DAY_GAMES)
    count, after = 0, None
    for run in reversed(runs[next(full, len(runs)) :]):
        day = date.fromisoformat(run["event_id"])
        if (
            not clean(run)
            or run["event_id"] in bad
            or (after is not None and after - day != timedelta(days=1))
        ):
            break
        count, after = count + 1, day
    return count


def voided(records: list[dict]) -> set[str]:
    return {r["event_id"] for r in records if r["kind"] == "void"}


def failed_mornings(records: list[dict]) -> dict[str, str]:
    """For each date with a morning that saved nothing, the cause its last try logged."""
    return {r["event_id"]: r["data"]["cause"] for r in records if r["kind"] == "failed"}


def _signed(approver: str, reason: str) -> dict:
    """Who approved an added command and why. Both go into its log line."""
    data = {"approver": approver.strip(), "reason": reason.strip()}
    if not all(data.values()):
        raise Refused("an approver's name and a reason are both needed")
    return data


def void(root: Path, day: date, *, approver: str, reason: str, clock: Clock = utc_now) -> None:
    """A morning that used wrong inputs counts as misses for both models. Nothing saved is touched."""
    signed = _signed(approver, reason)
    records = checked_records(root)
    name = day.isoformat()
    if (root / log.READ_STARTED).exists():
        raise Refused("the sealed read has begun")
    if name in voided(records) or all(r["event_id"] != name for r in log.runs(records)):
        raise Refused(f"there is no saved morning to void for {name}")
    log.append(root, "void", name, signed, now=clock())


def starter_changes(records: list[dict], root: Path) -> int:
    """Saved starters that were not the first pitcher in the box score seen later."""
    first: dict[tuple[int, str], int] = {}
    for row in log.logged_rows(root, records):
        for side in ("home", "away"):
            order = (row.get(side) or {}).get("pitcher_order")
            if order:
                first[int(row["game_pk"]), side] = int(order[0])
    changed = 0
    for run in log.runs(records):
        slate = json.loads((root / log.DAYS / run["event_id"] / "slate.json").read_bytes())
        forecast = set(run["data"]["forecast"])
        for game in slate["games"]:
            if game["game_pk"] not in forecast:
                continue
            for side in ("home", "away"):
                saved, seen = game[f"{side}_starter"], first.get((game["game_pk"], side))
                changed += saved is not None and seen is not None and saved != seen
    return changed


def counts(root: Path) -> dict:
    records = log.verify(root)
    if not records:
        raise Refused("the test has not been started in this folder")
    log.check_saved(root, records)
    check_code(records)
    made = log.runs(records)
    days = [date.fromisoformat(r["event_id"]) for r in made]
    causes = Counter(c for r in made for c in r["data"]["causes"].values())
    saved = {r["event_id"] for r in made}
    failed = {day: cause for day, cause in failed_mornings(records).items() if day not in saved}
    total = lambda key: sum(r["data"][key] for r in made)
    size = lambda key: sum(len(r["data"][key]) for r in made)
    return {
        "history_games_by_season": records[0]["data"]["played_by_season"],
        "runs": len(made),
        "voided_mornings": sorted(voided(records)),
        "failed_mornings": dict(sorted(Counter(failed.values()).items())),
        "first_run": str(min(days)) if days else None,
        "last_run": str(max(days)) if days else None,
        "dates_without_a_run": (max(days) - min(days)).days + 1 - len(days) if days else 0,
        "late_runs": sum(r["data"]["late"] for r in made),
        "games_listed": size("listed"),
        "games_forecast": size("forecast"),
        "games_with_p": total("pairs_p"),
        "not_forecast": dict(sorted(causes.items())),
        "starters_saved": total("starters_saved"),
        "starters_not_named": total("starters_not_named"),
        "starters_changed": starter_changes(records, root),
        "box_versions_added": total("new_box_versions"),
        "late_box_scores": size("late_box"),
        "runs_with_missing_box": sum(bool(r["data"]["missing_box"]) for r in made),
        "runs_with_capture_errors": sum(bool(r["data"]["capture_errors"]) for r in made),
        "run_minutes_longest": max(
            (
                round((instant(r["data"]["saved_utc"]) - instant(r["data"]["started_utc"])).seconds / 60, 1)
                for r in made
            ),
            default=0,
        ),
        "clean_mornings_in_a_row": clean_in_a_row(records),
        "window": next((r["data"] for r in records if r["kind"] == "window"), None),
        "hash_checks": "files, lists and saved folders match",
        "halted": (root / HALT).exists(),
    }


def set_window(
    root: Path,
    first: date,
    season_end: date,
    *,
    clock: Clock = utc_now,
    capture: Callable[[dict], dict] = capture_process,
) -> dict:
    """Fix the first counted date, once, after seven clean mornings and before that day."""
    records = checked_records(root)
    today = eastern(clock()).date()
    if any(r["kind"] == "window" for r in records):
        raise Refused("the window is already set; it never moves")
    if first != today + timedelta(days=1):
        raise Refused("the first counted date must be the next date after today")
    if clean_in_a_row(records) < 7:
        raise Refused(
            f"seven clean mornings up to now are needed; there are {clean_in_a_row(records)} "
            "up to the last saved one"
        )
    if log.runs(records)[-1]["event_id"] != today.isoformat():  # a failed or skipped morning ends nothing
        raise Refused("this morning has no saved run: the seven clean mornings have to end today")
    games = capture({"op": "season", "start_date": first.isoformat(), "end_date": season_end.isoformat()})
    scheduled = {
        int(g["gamePk"])
        for g in games["games"]
        if g.get("gameType") == "R" and not _state(g).startswith("Cancelled")
    }
    data = {
        "first_counted_date": first.isoformat(),
        "season_end": season_end.isoformat(),
        "games_scheduled": len(scheduled),
        "seasons": [2027] if len(scheduled) >= 2112 else [2027, 2028],
    }
    log.append(root, "window", None, data, now=clock())
    return data


def _refuse_unless_2027_fell_short(
    root: Path, records: list[dict], window: dict, capture: Callable, today: date
) -> None:
    """A window of 2027 alone runs on only when 2027 is over and short (plan section 1). Counts only."""
    import read_forward  # it imports this module, so it cannot be imported at the top

    first = date.fromisoformat(window["first_counted_date"])
    last = date.fromisoformat(window["season_end"])
    if today <= last:
        raise Refused(f"2027's last day, {last}, has not passed: the window does not run on yet")
    games, _ = read_forward._season_games(first, {first.year: last}, capture)
    _, found = read_forward.sample(root, records, games, refuse_open=False)
    if found["forecasts_waiting"]:
        raise Refused(
            f"saved 2027 forecasts still waiting for a final: {found['forecasts_waiting']}. "
            "The window does not run on yet"
        )
    if found["pairs"] >= read_forward.MIN_PAIRS:
        raise Refused(
            f"2027 has {found['pairs']} pairs and the read needs {read_forward.MIN_PAIRS}: "
            "the window does not run on"
        )


def extend(
    root: Path,
    season_end_2028: date,
    *,
    approver: str,
    reason: str,
    clock: Clock = utc_now,
    capture: Callable[[dict], dict] = capture_process,
) -> dict:
    """Record the 2028 season's last day when the window runs on."""
    signed = _signed(approver, reason)
    records = checked_records(root)
    window = next((r["data"] for r in records if r["kind"] == "window"), None)
    if window is None or any(r["kind"] == "extend" for r in records):
        raise Refused("there is no window to extend, or it is already extended")
    if (root / log.READ_STARTED).exists() or season_end_2028.year != 2028:
        raise Refused("not after the read, and only to a date in 2028")
    if 2028 not in window["seasons"]:
        _refuse_unless_2027_fell_short(root, records, window, capture, eastern(clock()).date())
    data = {"season_end": season_end_2028.isoformat(), **signed}
    log.append(root, "extend", None, data, now=clock())
    return data


def accept_code(root: Path, *, approver: str, reason: str, clock: Clock = utc_now) -> dict:
    """Record a changed runner or capture list after its approval. The model list cannot change."""
    signed = _signed(approver, reason)
    if (root / HALT).exists():
        raise Halt("HALT.txt is there; only the operator clears it")
    records = log.verify(root)
    if not records:
        raise Refused("the test has not been started in this folder")
    if (root / log.READ_STARTED).exists():
        raise Refused("the sealed read has begun; it finishes with the code it started with")
    hashes.check(hashes.MODEL_FILES, HERE, "frozen")
    hashes.check(RUNNER_FILES, HERE, "capture")
    if hashes.sha256(hashes.MODEL_FILES) != records[0]["data"]["model_list_sha256"]:
        raise Halt("the model-file list is not the one the test was started with")
    data = {"runner_list_sha256": hashes.sha256(RUNNER_FILES), **signed}
    log.append(root, "code", None, data, now=clock())
    return data
