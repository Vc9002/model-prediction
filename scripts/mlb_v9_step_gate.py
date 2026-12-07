"""Run-or-skip gate for the two MLB v9 benchmark steps of scripts/run_daily.ps1.

    python scripts/mlb_v9_step_gate.py forecast|settle

Exit 20 means "skip the step". Every other outcome, a crash or an unreadable config included, means run it,
so a broken gate can only cost the time it was meant to save and never skips a real MLB game.

Each benchmark step starts a Python process that imports polars, sklearn and the whole package (7 to 15 s),
and the 2026-11-30 to 12-06 daily logs put the two steps at 48 s (forecast) and 53 s (settle) a run, 11 runs
a day, with MLB out of season and no game to record. "In season" is the test the daily forecast itself uses
(``config.is_sport_daily_enabled``: ``season_active`` / ``daily_forecast_enabled`` in config/model.yaml and
``off_season_sports`` in config/production.yaml), not a date, so switching MLB back on in the spring also
switches these steps back on with no second edit.

Off season, settle still runs once per Eastern day so an open benchmark pick (two postponed or cancelled
games from September and October are open as of 2026-12-06) is looked at daily instead of 11 times a day.
The day's mark is written before the step runs: nothing new can settle in the off season, and a failed
step still shows in the log and the final exit code.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from datetime import datetime, time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

SKIP_EXIT_CODE = 20
OFFSEASON_SETTLE_CHORE = "mlb_v9_offseason_settle"
MODES = ("forecast", "settle")


def mlb_in_season(config: dict[str, Any]) -> bool:
    from model_prediction.config import is_sport_daily_enabled

    return is_sport_daily_enabled(config, "MLB")


def decide(
    mode: str,
    data_root: Path,
    *,
    now: datetime | None = None,
    load_config: Callable[[], dict[str, Any]] | None = None,
    in_season: Callable[[dict[str, Any]], bool] = mlb_in_season,
) -> tuple[bool, str]:
    """(run_the_step, reason). Any failure to read the season returns (True, ...)."""
    from model_prediction.auto_buyer_chores import chore_done_since, mark_chore_done
    from model_prediction.domain import EASTERN, utc_now

    try:
        if load_config is None:
            from model_prediction.config import load_config as _load_config

            load_config = _load_config
        season_on = in_season(load_config())
    except Exception as error:  # noqa: BLE001 -- fail open: never skip because the season could not be read
        return True, f"season unreadable ({type(error).__name__}: {error}); running"
    if season_on:
        return True, "MLB in season"
    if mode == "forecast":
        return False, "MLB off season, no game to forecast"
    moment = now if now is not None else utc_now()
    et_midnight = datetime.combine(moment.astimezone(EASTERN).date(), time(0, 0), tzinfo=EASTERN)
    if chore_done_since(data_root, OFFSEASON_SETTLE_CHORE, et_midnight, now=moment):
        return False, "MLB off season, settle already ran today"
    mark_chore_done(data_root, OFFSEASON_SETTLE_CHORE, now=moment)
    return True, "MLB off season, first settle today"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0] not in MODES:
        print(f"[v9-gate] usage: mlb_v9_step_gate.py {'|'.join(MODES)}; running the step")
        return 0
    try:
        from model_prediction.runtime_paths import RuntimePaths

        run, reason = decide(args[0], RuntimePaths.resolve(require_external_runtime=True).runtime_root)
    except Exception as error:  # noqa: BLE001 -- fail open: a broken gate runs the step
        print(f"[v9-gate] {args[0]}: gate failed ({type(error).__name__}: {error}); running the step")
        return 0
    print(f"[v9-gate] {args[0]}: {'run' if run else 'skip'} ({reason})")
    return 0 if run else SKIP_EXIT_CODE


if __name__ == "__main__":
    raise SystemExit(main())
