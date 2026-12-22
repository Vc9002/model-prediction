"""Idea 7: v1's C4 with the player-layer settings of each season picked from earlier seasons only.

  python -m scripts.nba_research.pure_prob_v2.player_settings run       # the one run; prints no score
  python -m scripts.nba_research.pure_prob_v2.player_settings compare   # its test, after the run

Rules: outputs/nba/pure_prob_v2/RULES_V2_PLAYER_SETTINGS.md.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import contextlib
import functools
import io
import json
import math
import shutil
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from model_prediction.features.nba_player_ratings import (
    BoxPrior,
    GameBox,
    MinutesModel,
    PlayerLayerState,
    RatingParams,
    by_date,
    game_features,
    load_box_games,
)
from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import evaluate, fit, inputs, player_refit
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v2 import common, compare

pf = player_refit.pf

IDEA = 7
THROUGH = "2025-06-30"  # the last day of 2024-25; no later outcome is read
LAST_SEASON = 2025
FIRST_CHOSEN = 2020  # the choice is scored from 2018-19, so 2018 and 2019 have nothing before them
PRIOR_MINUTES = (125.0, 250.0, 500.0)
CACHE_DIR = inputs.RUNTIME / "research" / "nba_pure_v2" / "player_settings"
STARTED_PATH = common.OUT / "started_idea7"  # written before anything with the idea on is computed
ROWS_PATH = common.OUT / "rows_idea7.csv.gz"
COMPARISON_PATH = common.OUT / "comparison_idea7.json"
MAX_DROP = 0.002
DRAWS = 20000
START_FREE_GB = 8.0
MAX_WAIT_SECONDS = 30 * 60  # all waits of one run together
POLL_SECONDS = 30


class Setting(NamedTuple):
    half_life: float
    ridge: float
    prior_minutes: float

    def record(self) -> dict[str, Any]:
        return {**self._asdict(), "ridge": str(self.ridge)}  # "inf" is not JSON


OFF = {
    "margin": Setting(player_refit.MARGIN_H, player_refit.RIDGE, 250.0),
    "total": Setting(player_refit.TOTAL_H, player_refit.RIDGE, 250.0),
}
RMSE = {"margin": "rmse_margin", "total": "rmse_efficiency"}


def pick(table: Sequence[dict[str, Any]], market: str) -> Setting:
    """Lowest RMSE of `cmd_cv`'s table; off wins a tie, then the larger ridge, then the earlier row."""
    scores: dict[Setting, float] = {}
    for row in table:
        setting = Setting(float(row["half_life_days"]), float(row["ridge"]), float(row["prior_minutes"]))
        score = float(row[RMSE[market]])
        if not math.isfinite(score):
            raise ValueError(f"no {market} RMSE for {setting}")
        scores[setting] = round(score, 6)
    off = OFF[market]
    best = min(scores.values())
    if scores[off] == best:
        return off
    return max((s for s, v in scores.items() if v == best), key=lambda s: s.ridge)


_claimed = False  # this process wrote the marker, so its later folds pass
_waited = 0  # seconds spent waiting for memory
_exit_guard = common.guard  # taken now: `run` puts `guard` in common's place


def too_late(now: datetime) -> bool:
    """A run takes over an hour and the v1 fit code exits from 00:20 ET, which would spend the one run."""
    local = now.astimezone(pf.EASTERN)
    minute = local.hour * 60 + local.minute
    return minute >= 22 * 60 or minute <= 80


def guard() -> None:
    """v1's memory stop until the marker is written; after it, wait, because a stop would spend the run."""
    global _waited
    if not _claimed:
        _exit_guard()
        return
    while (free := common.free_ram_gb()) < common.MIN_FREE_GB:
        if _waited >= MAX_WAIT_SECONDS or too_late(datetime.now(UTC) + timedelta(seconds=POLL_SECONDS)):
            raise SystemExit(
                f"stopping: {free:.1f} GB of memory free after {_waited // 60} min of waiting "
                f"(limit {MAX_WAIT_SECONDS // 60} min, and no waiting from 22:00 to 01:20 ET)"
            )
        time.sleep(POLL_SECONDS)
        _waited += POLL_SECONDS


def score_grid(
    past: Sequence[GameBox], minutes_file: Path, folder: Path, prior_minutes: float
) -> tuple[list[dict[str, Any]], dict[float, BoxPrior]]:
    """v1's own box fit and selection (`cmd_fit_box`, `cmd_cv`) on `past` alone, at one prior minutes."""
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(minutes_file, folder / "minutes.json")
    with (
        player_refit._redirected(
            FITS=folder,
            HALF_LIVES=pf.HALF_LIVES,
            RIDGES=pf.RIDGES,
            MODEL_START=pf.MODEL_START,
            load_box_games=lambda *_a, **_k: list(past),
            # `cmd_fit_box` and `cmd_cv` name no prior minutes, so it has to come in with the params
            RatingParams=functools.partial(RatingParams, prior_minutes=prior_minutes),
        ),
        contextlib.redirect_stdout(io.StringIO()),  # they print RMSE tables
    ):
        pf.cmd_fit_box()
        pf.cmd_cv()
    table = json.loads((folder / "cv.json").read_text(encoding="utf-8"))["table"]
    priors = {
        h: BoxPrior.from_dict(
            json.loads((folder / f"box_h{int(h)}.json").read_text(encoding="utf-8"))["prior"]
        )
        for h in pf.HALF_LIVES
    }
    return [{**row, "prior_minutes": prior_minutes} for row in table], priors


def choose_season(
    source: Sequence[GameBox], season: int, fits: player_refit.Fits, refit_dir: Path, work: Path
) -> dict[str, tuple[Setting, BoxPrior]]:
    """Each market's setting and box prior for `season`, from the games before it."""
    if season < FIRST_CHOSEN:
        return {m: (s, fits.priors[s.half_life]) for m, s in OFF.items()}
    past = player_refit.fit_games(source, season)
    table, priors = [], {}
    for prior_minutes in PRIOR_MINUTES:
        guard()
        rows, priors[prior_minutes] = score_grid(
            past,
            refit_dir / f"fits_{season}" / "minutes.json",
            work / f"season_{season}" / f"prior_{int(prior_minutes)}",
            prior_minutes,
        )
        table += rows
    out = {}
    for market in OFF:
        setting = pick(table, market)
        out[market] = (setting, priors[setting.prior_minutes][setting.half_life])
    return out


def walk_season(
    games: Sequence[GameBox],
    season: int,
    minutes: MinutesModel,
    chosen: dict[str, tuple[Setting, BoxPrior]],
    reports: Any,
) -> list[dict[str, Any]]:
    """`player_refit.walk_seasons` for one season with the settings passed in, not fixed in the module."""
    days = list(by_date(games))
    wanted = [day for day, day_games in days if any(g.season_year == season for g in day_games)]
    if not wanted:
        return []
    (margin_set, margin_prior), (total_set, total_prior) = chosen["margin"], chosen["total"]
    states = {
        "m": PlayerLayerState(
            RatingParams(
                margin_set.half_life,
                (margin_set.ridge,),
                (math.inf,),
                prior_minutes=margin_set.prior_minutes,
            ),
            margin_prior,
            minutes,
        ),
        "t": PlayerLayerState(
            RatingParams(
                total_set.half_life,
                (math.inf,),
                (total_set.ridge,),
                prior_minutes=total_set.prior_minutes,
            ),
            total_prior,
            minutes,
        ),
    }
    use_reports = reports if player_refit.Fits(minutes, {}).has_report_table else None
    out: list[dict[str, Any]] = []
    for day, day_games in days:
        if day > wanted[-1]:
            break
        live = any(g.season_year == season for g in day_games)
        for state in states.values():
            state.begin_day(day, solve=live)
        for game in day_games:
            if game.season_year == season:
                margin = game_features(states["m"], game, use_reports)
                total = game_features(states["t"], game, use_reports)
                out.append(player_refit._row(margin, total))
        played = [g for g in day_games if not player_refit.unplayed(g)]
        for state in states.values():
            state.add_games(played)
    return out


def build(
    games: Sequence[GameBox],
    source: Sequence[GameBox],
    reports: Any,
    off: bool,
    cache_dir: Path,
    guard: Callable[[], None] = guard,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """(`player_refit.COLUMNS` rows of every season, each season's settings)."""
    refit_dir = cache_dir / "v1_copies" / "player_refit"  # v1's fits, from the copy only
    rows: list[dict[str, Any]] = []
    settings: dict[str, dict[str, Any]] = {}
    seasons = sorted(
        {g.season_year for g in games if player_refit.FIRST_TARGET <= g.season_year <= LAST_SEASON}
    )
    for season in seasons:
        guard()
        fits = player_refit.fit_season(source, season, refit_dir)
        if off:
            chosen = {m: (s, fits.priors[s.half_life]) for m, s in OFF.items()}
        else:
            chosen = choose_season(source, season, fits, refit_dir, cache_dir / "grid")
        settings[str(season)] = {m: s.record() for m, (s, _) in chosen.items()}
        rows += walk_season(games, season, fits.minutes, chosen, reports)
    return pd.DataFrame(rows, columns=list(player_refit.COLUMNS)), settings


_PREPARED: dict[tuple[str, bool], tuple[pd.DataFrame, pd.DataFrame, dict]] = {}


def _prepared(locked: common.Locked, off: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(rows with this run's strengths, derived, settings), built once per process."""
    key = (locked.candidate, off)
    if key not in _PREPARED:
        guard()
        rows, settings = build(
            inputs.load_games(THROUGH),
            load_box_games(pf.BOX, end_date=THROUGH),
            player_refit._Reports(pf._injuries(), inputs.injury_reports()),
            off,
            CACHE_DIR,
            guard=guard,
        )
        kept = locked.frame[locked.frame["season"] <= LAST_SEASON].reset_index(drop=True)
        frame = fit.swap_strengths(kept, rows)
        form = fit.load_form(fit.LAST_DATE, locked.columns)
        if form is not None:
            lookup = form.set_index(form["event_id"].astype(str))
            form = lookup.loc[frame["event_id"].astype(str)].reset_index(drop=True)
        guard()
        _PREPARED[key] = frame, common.derived(frame, form, locked.columns), settings
    return _PREPARED[key]


def _refuse_if_spent() -> None:
    for path in (STARTED_PATH, ROWS_PATH):
        if path.exists():
            raise SystemExit(f"{path} exists: idea 7 has started its one run")


def _claim() -> None:
    """Spend the one run before anything with the idea on is computed: a crash must not allow a second."""
    global _claimed
    if _claimed:
        return
    _refuse_if_spent()
    STARTED_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with STARTED_PATH.open("x", encoding="utf-8") as handle:
            handle.write(f"{datetime.now(UTC).isoformat()}\n")
    except FileExistsError:
        raise SystemExit(f"{STARTED_PATH} exists: idea 7 has started its one run") from None
    _claimed = True


def fold(locked: common.Locked, target: int, off: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One target season with v1's tuned filter settings on this run's strengths."""
    if not off:
        _claim()
    frame, d, settings = _prepared(locked, off)
    keep = frame["season"].to_numpy() <= target
    frame, d = frame[keep], d[keep]
    parts = {}
    for name in md.system_names(locked.candidate):
        guard()
        parts[name] = common.walk(name, locked.settings[target][name], frame, d, locked.columns)
    guard()
    done = fit._finish(common.fold_job(locked.candidate, target, parts, frame, d, locked.columns))
    facts = d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    chosen = {
        "settings": {s: v for s, v in settings.items() if int(s) <= target},
        "shape": done["shape"].to_dict(),
    }
    return common.game_rows(frame, done, facts, target), chosen


def interval99(values: np.ndarray, days: np.ndarray, draws: int = DRAWS) -> tuple[float, float]:
    """99% interval of a mean when whole days are drawn (`evaluate._day_bootstrap` at another level)."""
    _, at = np.unique(days, return_inverse=True)
    sums, counts = np.bincount(at, weights=values), np.bincount(at)
    drawn = np.random.default_rng(20261221).integers(0, len(sums), size=(draws, len(sums)))
    low, high = np.quantile(sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1), [0.005, 0.995])
    return float(low), float(high)


def judge(new: pd.DataFrame, v1: pd.DataFrame) -> dict[str, Any]:
    """The idea's own test. Both tables in choose_rows format."""
    new, v1 = compare.check(new, "new", 1), compare.check(v1, "v1", 1)  # idea 1 asks for no extra column
    if len(new) != len(v1) or (new["event_id"] != v1["event_id"]).any():
        raise ValueError("the two files hold different games")
    for name in ("date_et", "season", "margin", "total"):
        if (new[name] != v1[name]).any():
            raise ValueError(f"the two files disagree on {name}")
    difference = evaluate.difference(new, v1)
    gain = difference["log_likelihood"]
    a, b = evaluate.losses(new), evaluate.losses(v1)
    gap = (a["log_likelihood"] - b["log_likelihood"]).to_numpy()
    seasons = pd.Series(gap, index=new.index).groupby(new["season"]).mean()
    ok = np.isfinite(gap)
    low99, high99 = interval99(gap[ok], new["date_et"].to_numpy()[ok])
    general = {
        "log_likelihood_gain": gain["difference"] >= compare.MIN_LOG_LIKELIHOOD_GAIN,
        "lower_bound_above_zero": gain["low"] > 0,
        "seasons_up": int((seasons > 0).sum()) >= compare.MIN_SEASONS_UP,
        **{f"{k}_not_worse": difference[k]["difference"] <= v for k, v in compare.MAX_WORSE.items()},
    }
    return {
        "idea": IDEA,
        "verdict": "adopt (research baseline)" if gain["difference"] >= -MAX_DROP else "not adopted",
        "test": f"log likelihood not worse than v1 by more than {MAX_DROP}",
        "games": len(new),
        "log_likelihood_difference": gain["difference"],
        "interval_99": [low99, high99],
        "difference": difference,
        "log_likelihood_gain_by_season": {str(k): float(v) for k, v in seasons.items()},
        "general_rule_information_only": {k: bool(v) for k, v in general.items()},
    }


def run() -> None:
    _refuse_if_spent()
    if too_late(datetime.now(UTC)):
        raise SystemExit("start between 01:21 and 21:59 ET: the run must not meet the 00:20 blackout")
    if (free := common.free_ram_gb()) < START_FREE_GB:
        raise SystemExit(
            f"not starting: {free:.1f} GB of memory free, {START_FREE_GB:.0f} GB needed to start"
        )
    common.be_polite()
    common.guard = guard  # `run_idea` looks it up there
    try:
        # the grid fits and v1's copied caches go to CACHE_DIR; the marker and rows to OUT
        with common.writes_only_under(CACHE_DIR, common.OUT):
            common.run_idea(IDEA, fold)
    finally:
        common.guard = _exit_guard


def moved_from_off(chosen: dict[str, Any]) -> int:
    """How many (season, market) picks of chosen_idea7.json are not v1's setting; 0 makes the test empty."""
    seasons = chosen["chosen"][str(LAST_SEASON)]["settings"]
    return sum(picked[m] != OFF[m].record() for picked in seasons.values() for m in OFF)


def report() -> None:
    v1_path = fit.OUT / "choose_rows_C4.csv.gz"
    if reason := compare.refuse_paths(v1_path, COMPARISON_PATH):
        raise SystemExit(reason)
    new, v1 = (pd.read_csv(p, dtype={"event_id": str}) for p in (ROWS_PATH, v1_path))
    chosen = json.loads((common.OUT / f"chosen_idea{IDEA}.json").read_text(encoding="utf-8"))
    result = {**judge(new, v1), "season_market_picks_moved_from_off": moved_from_off(chosen)}
    text = json.dumps(result, indent=1)
    COMPARISON_PATH.write_text(text + "\n", encoding="utf-8")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["run", "compare"])
    {"run": run, "compare": report}[parser.parse_args().command]()


if __name__ == "__main__":
    main()
