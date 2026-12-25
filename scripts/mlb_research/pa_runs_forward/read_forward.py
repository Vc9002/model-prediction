"""The one sealed read of the MLB new-games test (plan sections 1 and 7).

It refuses before its date, while a counted game lacks a final, and a second time. With too few games it
prints counts and scores nothing, so the read is not used up. The pass rule and every measure come from the
frozen scoring code.

The finals are saved, then the read is marked spent. A read that dies after the mark is finished by running
it again: from the saved finals and with the same code only. Nothing is fetched again.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import hashes
import mlb_log as log
import runner

# The published 2027 schedule gives this date; no data can make the read come sooner.
READ_FLOOR = date(2027, 10, 11)
SEASON_COVERAGE = 0.90
MIN_PAIRS = 1900
MIN_P_PAIRS = 1500
MIN_P_DESCRIBED = 100  # fewer pairs with P are only counted
MINIMUM_GAIN = 0.010
INTERVAL = (2.5, 97.5)
AFTER_END = timedelta(days=14)  # also asked for: a game moved past the recorded last day
AVERAGED = ("S_hit_avg", "S_pit_avg", "P_hit_avg", "P_pit_avg")
RESULT = "read/result.json"
SUSPENDED = "Suspended"  # how a game stopped part way is listed until it is finished
SCORES = "read/season.json"


def read_date(season_end: date) -> date:
    """The first Monday at least 14 days after the last regular-season game, never before the floor."""
    day = season_end + timedelta(days=14)
    day += timedelta(days=(7 - day.weekday()) % 7)
    return max(day, READ_FLOOR)


def _window(records: list[dict]) -> tuple[date, dict[int, date]]:
    """The first counted date and each window season's recorded last day."""
    window = next((r["data"] for r in records if r["kind"] == "window"), None)
    if window is None:
        raise runner.Refused("the window has not been set")
    first = date.fromisoformat(window["first_counted_date"])
    ends = {first.year: date.fromisoformat(window["season_end"])}
    for record in records:
        if record["kind"] == "extend":
            ends[2028] = date.fromisoformat(record["data"]["season_end"])
    if 2028 in window["seasons"] and 2028 not in ends:
        raise runner.Refused("the window runs through 2028: record that season's last day with `extend`")
    return first, ends


def _season_games(first: date, ends: dict[int, date], capture: Callable) -> tuple[dict[int, dict], list]:
    games, stamps = {}, []
    for season, end in sorted(ends.items()):
        start = first if season == first.year else date(season, *runner.SEASON_OPENS)
        reply = capture(
            {"op": "season", "start_date": start.isoformat(), "end_date": (end + AFTER_END).isoformat()}
        )
        stamps.append(reply["observed_at_utc"])
        for game in reply["games"]:
            day = str(game.get("officialDate") or "")
            if game.get("gameType") == "R" and day >= first.isoformat() and day.startswith(f"{season}-"):
                games[int(game["gamePk"])] = game
    return games, stamps


def _saved(root: Path, records: list[dict], days: set[str]) -> dict[str, tuple[dict, dict]]:
    """For each wanted date with a morning that counts: its causes and its forecasts."""
    void = runner.voided(records)
    found = {}
    for run in log.runs(records):
        day = run["event_id"]
        if day not in days or day in void:
            continue
        saved = json.loads((root / log.DAYS / day / "forecasts.json").read_bytes())
        found[day] = (run["data"]["causes"], saved["games"])
    return found


def _listed_early(game: dict, causes: dict, forecasts: dict) -> bool:
    """Left out by the schedule, never by the result. A game with a saved forecast was not left out."""
    pk = str(game["gamePk"])
    if pk in forecasts:
        return False
    # Game two has no 10:00 rule, whatever the morning recorded: unsaved, it is a miss.
    if game.get("gameNumber") == 2 and game.get("doubleHeader") in runner.DOUBLEHEADER:
        return False
    cause = causes.get(pk)
    if cause is not None:
        return cause == "BEFORE_10_ET"
    # As the morning run has it: an unset time is only a placeholder.
    if game.get("status", {}).get("startTimeTBD"):
        return False
    listed = game.get("gameDate")
    return bool(listed) and runner.eastern(runner.instant(listed)).time() < runner.EARLIEST_START


def _miss(pk: int, day: str, saved: dict, void: set[str], failed: dict[str, str]) -> str:
    """Why a game that was played has no S pair."""
    if day in void:
        return "VOIDED_MORNING"
    if day not in saved:
        return failed.get(day, "NO_MORNING_RUN")
    causes, forecasts = saved[day]
    return causes.get(str(pk)) or ("NO_S_FORECAST" if str(pk) in forecasts else "NOT_ON_SLATE")


def sample(
    root: Path, records: list[dict], games: dict[int, dict], *, refuse_open: bool = True
) -> tuple[list[dict], dict]:
    """The games with an S pair and a final, and the counts that decide whether anything is scored.

    `extend` does not wait: it leaves out games without a final and is told how many of them have a
    saved forecast.
    """
    saved = _saved(root, records, {g["officialDate"] for g in games.values()})
    void, failed = runner.voided(records), runner.failed_mornings(records)
    played: dict[int, list] = {}
    misses: Counter = Counter()
    open_games, rows, left_out, never_finished = [], [], 0, 0
    for pk, game in sorted(games.items()):
        if str(game.get("status", {}).get("detailedState") or "").startswith(runner.NOT_PLAYED):
            left_out += 1
            continue
        causes, forecasts = saved.get(game["officialDate"], ({}, {}))
        if _listed_early(game, causes, forecasts):
            continue
        # The read comes after the season: a game still suspended then has no result (plan section 3).
        if runner._state(game).startswith(SUSPENDED):
            never_finished += 1
            continue
        scores = [game.get("teams", {}).get(side, {}).get("score") for side in ("home", "away")]
        if not runner._finished(game) or None in scores:
            open_games.append(pk)
            continue
        day = date.fromisoformat(game["officialDate"])
        versions = forecasts.get(str(pk), {})
        pair = "S" in versions and "comparison_S" in versions
        played.setdefault(day.year, []).append(pair)
        if pair:
            rows.append({"pk": pk, "date": day, "score": tuple(scores), "versions": versions})
        else:
            misses[_miss(pk, game["officialDate"], saved, void, failed)] += 1
    if open_games and refuse_open:
        raise runner.Refused(f"{len(open_games)} games lack a final; the read waits for them")
    seasons = {
        season: {
            "played": len(pairs),
            "pairs": sum(pairs),
            "scored": sum(pairs) >= SEASON_COVERAGE * len(pairs),
        }
        for season, pairs in sorted(played.items())
    }
    rows = [row for row in rows if seasons[row["date"].year]["scored"]]
    with_p = sum("P" in r["versions"] and "comparison_P" in r["versions"] for r in rows)
    counts = {
        "seasons": seasons,
        "pairs": len(rows),
        "pairs_p": with_p,
        "cancelled_or_postponed": left_out,
        "suspended_never_finished": never_finished,
        "misses": dict(sorted(misses.items())),
    }
    if not refuse_open:
        counts["forecasts_waiting"] = sum(
            str(pk) in saved.get(games[pk]["officialDate"], ({}, {}))[1] for pk in open_games
        )
    return rows, counts


def _frozen():
    """The frozen scoring code and forecast record, from the frozen copy only."""
    from forecast_worker import check_imports  # puts the frozen copy first on the path
    from mlbpa import scoring
    from mlbpa.forecast import Forecast

    check_imports()
    return scoring, Forecast


def judge(rows: list[dict]) -> dict:
    """S, then P only if S passes; everything else is described."""
    scoring, Forecast = _frozen()

    def forecasts(picked: list[dict], name: str) -> list:
        return [
            Forecast(pk=r["pk"], season=r["date"].year, date=r["date"], **r["versions"][name]) for r in picked
        ]

    def compared(gain, days: list) -> dict:
        low, high = scoring.interval(gain, days, INTERVAL)
        week = scoring.interval(gain, [scoring.week_of(d) for d in days], INTERVAL)
        return {"gain": float(gain.mean()), "interval_95": [low, high], "week_interval_95": list(week)}

    def one(version: str) -> dict:
        picked = [r for r in rows if version in r["versions"] and f"comparison_{version}" in r["versions"]]
        new, base = forecasts(picked, version), forecasts(picked, f"comparison_{version}")
        results = {r["pk"]: r["score"] for r in picked}
        days = [r["date"] for r in picked]
        # The comparison's moneyline is the form its inputs give; the new model's is its own grid.
        ours = scoring.errors(new, results, "win")
        theirs = scoring.errors(base, results, "logit_win")
        margin = compared(theirs["margin"] - ours["margin"], days)
        squared = float((theirs["margin_squared"] - ours["margin_squared"]).mean())
        passed = margin["interval_95"][0] > 0 and margin["gain"] >= MINIMUM_GAIN and squared > 0
        rescaled = compared(_rescaled_gain(new, base, results), days)
        if rescaled["interval_95"][0] > 0:
            label = "not only bolder numbers"
        elif rescaled["gain"] > 0:
            label = "not settled"
        else:
            label = "may be bolder numbers only"
        return {
            "games": len(picked),
            "margin": {
                **margin,
                "squared_error_gain": squared,
                "passes": bool(passed),
                "fragile": bool(passed and margin["week_interval_95"][0] <= 0),
            },
            "rescaled_margin": {**rescaled, "label": label},
            "total": compared(theirs["total"] - ours["total"], days),
            "moneyline": compared(theirs["moneyline"] - ours["moneyline"], days),
            "new": scoring.describe(new, results, "win"),
            "comparison": scoring.describe(base, results, "logit_win"),
        }

    out = {"S": one("S")}
    with_p = sum("P" in r["versions"] and "comparison_P" in r["versions"] for r in rows)
    # A handful of games cannot be calibrated, and a failure here would come after the read is spent.
    described = with_p >= MIN_P_DESCRIBED
    out["P"] = {**one("P"), "role": "second"} if described else {"games": with_p}
    judged = out["S"]["margin"]["passes"] and with_p >= MIN_P_PAIRS
    if described:
        out["P"]["judged"] = judged
        if not judged:
            del out["P"]["margin"]["passes"], out["P"]["margin"]["fragile"]
    results = {r["pk"]: r["score"] for r in rows}
    out["averaged"] = {}
    for name in AVERAGED:
        picked = [r for r in rows if name in r["versions"]]
        if picked:
            errors = scoring.errors(forecasts(picked, name), results, "win")
            out["averaged"][name] = {"games": len(picked), "margin_mae": float(errors["margin"].mean())}
    return out


def _rescaled_gain(new: list, base: list, results: dict):
    """Per game, the margin gain once the new model has the comparison's average and spread."""
    import numpy as np

    ours = np.array([f.margin for f in new])
    theirs = np.array([f.margin for f in base])
    truth = np.array([results[f.pk][0] - results[f.pk][1] for f in new], dtype=float)
    scale = theirs.std() / ours.std() if ours.std() > 0 else 0.0
    moved = theirs.mean() + (ours - ours.mean()) * scale
    return np.abs(theirs - truth) - np.abs(moved - truth)


def read(
    root: Path,
    copy: Path,
    *,
    clock: runner.Clock = runner.utc_now,
    capture: Callable[[dict], dict] = runner.capture_process,
    out: Callable[[str], None] = print,
) -> int:
    records = runner.checked_records(root)
    spent = (root / log.READ_STARTED).exists()
    if any(r["kind"] == "result" for r in records) or (
        not spent and any(r["kind"] == "read" for r in records)
    ):
        raise runner.Refused("the read has already been run; it runs once")
    runner.alert_if_copy_lost(root, copy, records, at=clock(), out=out)
    if spent:
        out("the read is spent and unfinished: finishing it from the saved finals")
        return _finish(root, copy, records, clock, out)
    first, ends = _window(records)
    today = runner.eastern(clock()).date()
    due = read_date(max(ends.values()))
    if today < due:
        raise runner.Refused(f"the read date is {due}")
    log.mirror(root, copy)
    log.check_copy(root, copy)

    games, stamps = _season_games(first, ends, capture)
    last = max((date.fromisoformat(g["officialDate"]) for g in games.values()), default=max(ends.values()))
    if today < read_date(last):
        raise runner.Refused(f"the read date is {read_date(last)}")
    rows, counts = sample(root, records, games)
    out("counts: " + json.dumps(counts, sort_keys=True))
    if counts["pairs"] < MIN_PAIRS:
        out(
            f"too few games: {counts['pairs']} of {MIN_PAIRS} pairs. Nothing is scored and the read is not used."
        )
        return runner.EXIT_OK

    _frozen()  # an import that fails must fail while the read is still unused
    saved = [{**row, "date": row["date"].isoformat(), "score": list(row["score"])} for row in rows]
    _write_whole(
        root / SCORES,
        log.canonical({"observed_at_utc": stamps, "counts": _text_keys(counts), "rows": saved}),
    )
    # From here the read is spent. A failure below is finished by `_finish`, never by a second fetch.
    mark = {"started_utc": clock().isoformat(), "scores_sha256": _sha(root / SCORES), **_code_hashes()}
    _write_whole(root / log.READ_STARTED, log.canonical(mark))
    return _finish(root, copy, records, clock, out)


def _finish(
    root: Path, copy: Path, records: list[dict], clock: runner.Clock, out: Callable[[str], None]
) -> int:
    """Score the saved finals. The first pass and a resumed one both come through here."""
    mark = json.loads((root / log.READ_STARTED).read_bytes())
    if {name: mark.get(name) for name in _code_hashes()} != _code_hashes():
        raise runner.Refused("the read was started with other code; it is not scored again with this code")
    logged = next((r["data"] for r in records if r["kind"] == "read"), None)
    wanted = {mark.get("scores_sha256"), (logged or mark).get("scores_sha256")}
    if not (root / SCORES).is_file() or wanted != {_sha(root / SCORES)}:
        raise runner.Refused("the saved finals are not the ones the read was spent on; nothing is fetched")
    saved = json.loads((root / SCORES).read_bytes())
    rows = [
        {**row, "date": date.fromisoformat(row["date"]), "score": tuple(row["score"])}
        for row in saved["rows"]
    ]
    if logged is None:
        data = {**saved["counts"], "scores_sha256": mark["scores_sha256"]}
        log.append(root, "read", None, data, now=clock())
    result = {"counts": saved["counts"], **judge(rows)}
    blob = log.canonical(result)
    if not (root / RESULT).exists():
        _write_whole(root / RESULT, blob)
    elif (root / RESULT).read_bytes() != blob:
        raise runner.Refused("a saved result differs from this scoring; it is not overwritten")
    log.append(root, "result", None, {"result_sha256": _sha(root / RESULT)}, now=clock())
    log.mirror(root, copy)
    out(json.dumps(result, indent=2, sort_keys=True))
    return runner.EXIT_OK


def _code_hashes() -> dict:
    return {
        "model_list_sha256": hashes.sha256(hashes.MODEL_FILES),
        "runner_list_sha256": hashes.sha256(runner.RUNNER_FILES),
    }


def _write_whole(path: Path, blob: bytes) -> None:
    """The file is whole or it is not there, whenever the process dies."""
    part = path.with_name(path.name + ".part")
    log.write_file(part, blob)
    os.replace(part, path)


def _text_keys(counts: dict) -> dict:
    return {**counts, "seasons": {str(season): value for season, value in counts["seasons"].items()}}


def _sha(path: Path) -> str:
    return log.sha256_bytes(path.read_bytes())


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_forward

    sys.exit(run_forward.main(["read", *sys.argv[1:]]))
