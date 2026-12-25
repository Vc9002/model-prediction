"""The forecast process: the frozen model on a history file and one slate.

Run as `python -I -B forecast_worker.py request.json`, one forecast per process. The request names
`history` (box rows in the design file's layout, one per game), `slate`, `work` (an empty folder off E:)
and `out`. Forecasts go to `out` only; nothing about them is printed.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen"
sys.path.insert(0, str(FROZEN))
sys.path.append(str(HERE))

# A starter not named yet. The frozen comparison needs some id; this one has no history, and its digits
# (the served starter index keys on them alone) are far beyond any MLB player id.
PLACEHOLDER = {"home": -(10**12), "away": -(10**12) - 1}
NOT_NAMED = "STARTER_NOT_NAMED"
VALUES = ("home_mean", "away_mean", "margin", "total", "win", "logit_win")


class OutsideCopy(RuntimeError):
    pass


class NoForecast(RuntimeError):
    """Not one game of the slate has a forecast: the morning failed, whatever the reason per game."""


def check_imports() -> None:
    """The model and the served code must all come from the copy, never from a live checkout."""
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] not in ("model_prediction", "mlbpa"):
            continue
        found = getattr(module, "__file__", None)
        if found is None or FROZEN not in Path(found).resolve().parents:
            raise OutsideCopy(f"{name} was not loaded from the frozen copy")


def forecast(request: dict) -> dict:
    import hashes

    hashes.check(hashes.MODEL_FILES, HERE, "frozen")

    from mlbpa import env  # first: it pins the thread counts before numpy loads

    env.lower_priority()

    from mlbpa.comparison import build_materials, comparison_rows
    from mlbpa.context import SlateGame, build_days, slate_of
    from mlbpa.forecast import quiet_fits, run_model, targets_of
    from mlbpa.loader import LoaderError, _design_game, _finish, _rows, eastern_date, is_played, write_copy
    from mlbpa.model import Settings, new_model_rows, self_test

    check_imports()
    self_test()
    quiet_fits()
    deadline = env.Deadline()
    frozen = json.loads((FROZEN / "frozen_settings.json").read_text(encoding="utf-8"))

    # A game may have several versions, oldest first: the newest one that loads is used.
    games_known, bad = {}, set()
    for row in _rows(Path(request["history"])):
        if not is_played(row["status"]):
            continue
        try:
            games_known[int(row["game_pk"])] = _design_game(row)
        except (LoaderError, AttributeError, KeyError, TypeError, ValueError):
            bad.add(int(row["game_pk"]))
    unusable = sorted(bad - set(games_known))
    history = _finish(list(games_known.values()), None)[0]
    pks = [game["game_pk"] for game in request["slate"]]
    if len(set(pks)) != len(pks):
        raise ValueError("a slate game is listed twice")
    # One game that cannot be forecast is a miss with its cause; the others are still saved. A failure
    # inside the frozen model's own build or fit names no game, so it still fails the whole morning.
    failed: dict[int, tuple[str, str]] = {}
    played = {game.pk for game in history}
    slate, not_named = [], set()
    for game in request["slate"]:
        pk = game["game_pk"]
        if pk in played:
            failed[pk] = ("ALREADY_IN_HISTORY", "")
            continue
        try:
            day = eastern_date(game["game_start_utc"])
            starters = {side: game[f"{side}_starter"] for side in ("home", "away")}
            if None in starters.values():
                not_named.add(pk)
                starters = {s: PLACEHOLDER[s] if pid is None else pid for s, pid in starters.items()}
            slate.append(
                SlateGame(
                    pk,
                    day.year,
                    day,
                    str(game["venue_id"]),
                    9,
                    game["home_team_id"],
                    game["away_team_id"],
                    starters["home"],
                    starters["away"],
                )
            )
        except Exception as error:  # noqa: BLE001 - recorded against its game
            failed[pk] = ("GAME_ERROR", safe_message(error))

    days = build_days(history, [slate_of(g) for g in history] + slate)
    copy = write_copy(history, Path(request["work"]) / "history_copy.jsonl")
    materials = build_materials(days, copy, deadline)
    targets = targets_of(days)
    results = {g.pk: (g.home.runs, g.away.runs, g.known) for g in history}

    comparison = comparison_rows(materials, frozen["comparison_half_life"], deadline)
    new = new_model_rows(days, Settings(**frozen["settings"]), deadline)
    inputs = {name: (rows, None) for name, rows in new.items()}
    inputs.update({"comparison_" + v: (comparison.rows[v], comparison.v8[v]) for v in ("S", "P")})

    games: dict[int, dict] = {game.pk: {} for game in slate}
    for name, (rows, v8) in inputs.items():
        found, first_fit = run_model(targets, rows, results, deadline, v8)
        uses_starter = name.removeprefix("comparison_").startswith("P")
        for game in slate:
            if game.pk in failed or (uses_starter and game.pk in not_named):
                continue
            try:
                if first_fit is None or game.date < first_fit or game.pk not in found:
                    failed[game.pk] = ("NO_FITTED_FORECAST", name)
                    continue
                values = asdict(found[game.pk])
                numbers = {key: float(values[key]) for key in VALUES}
                if all(map(math.isfinite, numbers.values())):
                    games[game.pk][name] = numbers
                else:
                    failed[game.pk] = ("GAME_ERROR", f"{name}: a value is not a finite number")
            except Exception as error:  # noqa: BLE001 - recorded against its game
                failed[game.pk] = ("GAME_ERROR", safe_message(error))
    for pk in failed:
        games.pop(pk, None)  # no version of a failed game is kept
    if request["slate"] and not games:
        raise NoForecast(f"no game has a forecast ({', '.join(sorted({c for c, _ in failed.values()}))})")
    check_imports()
    reasons = {pk: NOT_NAMED for pk in sorted(not_named - set(failed))}
    return {"games": games, "reasons": reasons, "unusable": unusable, "failed": failed}


def safe_message(error: BaseException) -> str:
    """Only messages written by this test's own checks are shown: a library's message can quote data."""
    if type(error).__name__ in (
        "LoaderError",
        "ChanceRange",
        "TimeLimit",
        "HashMismatch",
        "OutsideCopy",
        "NoForecast",
    ):
        return f"{type(error).__name__}: {error}"
    frame = error.__traceback__
    while frame and frame.tb_next:
        frame = frame.tb_next
    where = f"{Path(frame.tb_frame.f_code.co_filename).name}:{frame.tb_lineno}" if frame else "?"
    return f"{type(error).__name__} at {where}"


def main(argv: list[str]) -> int:
    try:
        request = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
        result = forecast(request)
        Path(request["out"]).write_text(json.dumps(result, sort_keys=True), encoding="utf-8")
    except Exception as error:  # noqa: BLE001 - the message is filtered; a traceback could show forecast values
        print(safe_message(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
