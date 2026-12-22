"""Idea 6: decided ("garbage") time down-weighted in the scores the team filter learns from.

  python -m scripts.nba_research.pure_prob_v2.garbage --counts | --run | --compare

The cut-off, the grid and the pass rule are in outputs/nba/pure_prob_v2/RULES_V2_GARBAGE.md. Only the
filter's readings change: forecasts are still fitted on and graded against final scores.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import gzip
import json
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import evaluate, fit, inputs
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v2 import common, compare

IDEA = 6
WEIGHTS = (1.0, 0.75, 0.5, 0.25, 0.0)  # off first, so that a tie stays there
LEAD = 20
# Clock times are whole tenths of a second, so the 9:00 line is exact.
CUT = 9 * 600
QUARTER, REGULATION, OVERTIME = 12 * 600, 48 * 600, 5 * 600
MIN_COVERAGE = 0.85
USED = "plays"
PLAYS = inputs.DATA / "research" / "nba_v10" / "games" / "espn_plays"
CACHE_DIR = inputs.RUNTIME / "research" / "nba_pure_v2" / "garbage"


class Split(NamedTuple):
    """One game's points, competitive and decided, and its times in tenths of a second."""

    home: int
    away: int
    home_decided: int
    away_decided: int
    decided: int
    length: int

    def reading(self, weight: float) -> tuple[float, float]:
        scale = self.length / (self.length - (1.0 - weight) * self.decided)
        return (
            (self.home + weight * self.home_decided) * scale,
            (self.away + weight * self.away_decided) * scale,
        )


class Game(NamedTuple):
    event_id: str
    season: int
    home_score: float
    away_score: float


# ---- one game's plays --------------------------------------------------------------------------------------


def clock_tenths(text: str) -> int:
    """'9:00' or, under a minute, '29.1'."""
    if ":" in text:
        minutes, seconds = text.split(":")
        return int(minutes) * 600 + round(float(seconds) * 10)
    return round(float(text) * 10)


def split_plays(plays: Iterable[Mapping[str, Any]], home: float, away: float) -> tuple[str, Split | None]:
    """(`USED`, the split) or (why the game keeps its full score, None)."""
    last_home = last_away = 0
    left = QUARTER  # on the 4th-quarter clock
    fourth, overtimes, points_home, points_away, time = False, 0, 0, 0, 0
    for play in plays:
        period = int(play["period"]["number"])
        # Some rows (timeouts, substitutions) are logged with an earlier score: a score only goes up.
        now_home = max(last_home, int(play["homeScore"]))
        now_away = max(last_away, int(play["awayScore"]))
        ahead = abs(last_home - last_away) >= LEAD
        if period == 4:
            fourth = True
            at = min(clock_tenths(play["clock"]["displayValue"]), left)  # a late-logged play
            if ahead:
                time += max(0, min(left, CUT) - at)
                if at <= CUT:
                    points_home += now_home - last_home
                    points_away += now_away - last_away
            left = at
        overtimes = max(overtimes, period - 4)
        last_home, last_away = now_home, now_away
    if not fourth:
        return "no 4th quarter", None
    if (last_home, last_away) != (home, away):
        return "highest score is not the final score", None
    return USED, Split(
        last_home - points_home,
        last_away - points_away,
        points_home,
        points_away,
        time,
        REGULATION + overtimes * OVERTIME,
    )


def plays_of(event_id: str) -> tuple[str, list[Mapping[str, Any]]]:
    """The play list of one game, from the two sources of RULES_V2_GARBAGE.md."""
    packed = PLAYS / f"{event_id}.json.gz"
    path = packed if packed.exists() else inputs.BOX_CAPTURES / f"{event_id}.json"
    if not path.exists():
        return "no file", []
    opener: Any = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8") as handle:
            raw = json.load(handle)
        payload = raw.get("payload") or raw
        plays = payload.get("plays") or []
    except (OSError, EOFError, ValueError, AttributeError):
        return "unreadable", []
    return (USED, plays) if plays else ("no plays", [])


def read_split(game: Game) -> tuple[str, Split | None]:
    reason, plays = plays_of(game.event_id)
    if reason != USED:
        return reason, None
    try:
        return split_plays(plays, game.home_score, game.away_score)
    except (KeyError, TypeError, ValueError):
        return "unreadable", None


def read_all(games: Iterable[Game]) -> tuple[dict[str, Split], dict[int, dict[str, int]]]:
    """Splits of the games with decided time, and per season what became of every game."""
    splits: dict[str, Split] = {}
    counts: dict[int, Counter[str]] = {}
    for number, game in enumerate(games):
        if number % 500 == 0:
            common.guard()
        reason, split = read_split(game)
        season = counts.setdefault(game.season, Counter())
        season["games"] += 1
        season[reason] += 1
        if split is not None and split.decided:
            season["with decided time"] += 1
            splits[game.event_id] = split
    return splits, {s: dict(c) for s, c in sorted(counts.items())}


def require_coverage(counts: Mapping[int, Mapping[str, int]]) -> None:
    seasons = range(ce.FIRST_SEASON, max(fit.CHOOSE_SEASONS) + 1)
    thin = {
        s: f"{counts.get(s, {}).get(USED, 0)}/{counts.get(s, {}).get('games', 0)}"
        for s in seasons
        if counts.get(s, {}).get(USED, 0) < MIN_COVERAGE * counts.get(s, {}).get("games", 0)
        or not counts.get(s, {}).get("games", 0)
    }
    if thin:
        raise SystemExit(f"stopping: usable plays under {MIN_COVERAGE:.0%} in {thin}")


def games_of(frame: pd.DataFrame) -> list[Game]:
    """The frame's games of the seasons the folds use. Later ids are never opened."""
    use = frame[frame["season"].between(ce.FIRST_SEASON, max(fit.CHOOSE_SEASONS))]
    return [
        Game(str(e), int(s), float(h), float(a))
        for e, s, h, a in zip(
            use["event_id"], use["season"], use["home_score"], use["away_score"], strict=True
        )
    ]


# ---- the filter and one fold -------------------------------------------------------------------------------


def learning_scores(
    system: ce.System, frame: pd.DataFrame, splits: Mapping[str, Split], weight: float
) -> np.ndarray:
    """The filter's readings with decided time at `weight`; `frame` itself keeps the final scores."""
    scores = frame[["home_score", "away_score"]].astype(float)
    for row, event_id in enumerate(frame["event_id"].astype(str)):
        if split := splits.get(event_id):
            scores.iloc[row] = split.reading(weight)
    return ce.score_matrix(system, scores)


def walk(
    name: str,
    settings: dict[str, float],
    frame: pd.DataFrame,
    d: pd.DataFrame,
    columns: tuple[str, ...],
    splits: Mapping[str, Split],
    weight: float,
) -> dict[str, Any]:
    """`common.walk` with the readings at `weight`. At 1 it is v1's own walk."""
    if weight == 1.0:
        return common.walk(name, settings, frame, d, columns)
    system = fit._system(name, columns)
    mean, variance, _ = ce.run_filter(
        system,
        [settings],
        ce.build_rows(system, d, frame, {}),
        frame,
        d["usable"].to_numpy(),
        learning_scores(system, frame, splits, weight),
    )
    return {"settings": settings, "mean": mean[0], "variance": variance[0]}


def loss(
    system: ce.System,
    settings: dict[str, float],
    frame: pd.DataFrame,
    d: pd.DataFrame,
    part: Mapping[str, Any],
) -> float:
    """`ce.tune`'s objective without its pull toward the start, against the final scores."""
    noise = ce.build_rows(system, d, frame, {}).noise_scale
    scores = ce.score_matrix(system, frame)
    season = frame["season"].to_numpy(dtype=int)
    counted = d["usable"].to_numpy() & (season >= fit.FIRST_SCORED) & np.isfinite(scores).all(axis=1)
    value = 0.0
    for j, market in enumerate(system.markets):
        spread = part["variance"][counted, j] + settings[f"r_{market}"] ** 2 * noise[counted] ** 2
        error = scores[counted, j] - part["mean"][counted, j]
        value += float(0.5 * (np.log(2 * np.pi * spread) + error**2 / spread).sum())
    return value


def choose_weight(
    name: str,
    settings: dict[str, float],
    frame: pd.DataFrame,
    d: pd.DataFrame,
    target: int,
    columns: tuple[str, ...],
    splits: Mapping[str, Split],
) -> float:
    """The weight with the best one-day-ahead likelihood on seasons before `target`; ties go to off."""
    before = (frame["season"] < target).to_numpy()
    frame, d = frame[before], d[before]
    system = fit._system(name, columns)
    best, chosen = np.inf, WEIGHTS[0]
    for weight in WEIGHTS:
        common.guard()
        part = walk(name, settings, frame, d, columns, splits, weight)
        value = loss(system, settings, frame, d, part)
        if value < best - 1e-9:
            best, chosen = value, weight
    return chosen


def fold(
    candidate: str,
    target: int,
    settings: dict[str, dict[str, float]],
    frame: pd.DataFrame,
    d: pd.DataFrame,
    columns: tuple[str, ...],
    splits: Mapping[str, Split] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """v1's `_finish` with each filter at its chosen weight; no `splits` is off. Returns it and the weights."""
    keep = (frame["season"] <= target).to_numpy()
    frame, d = frame[keep], d[keep]
    parts, chosen = {}, {}
    for name in md.system_names(candidate):
        weight = 1.0
        if splits is not None:
            weight = choose_weight(name, settings[name], frame, d, target, columns, splits)
        parts[name] = walk(name, settings[name], frame, d, columns, splits or {}, weight)
        chosen[name] = {"weight": weight}
    return fit._finish(common.fold_job(candidate, target, parts, frame, d, columns)), chosen


class LockedFold:
    """The fold `common.run_idea` calls. Plays are read once, at the first forecast with the idea on."""

    def __init__(self) -> None:
        self.splits: dict[str, Split] | None = None
        self.counts: dict[int, dict[str, int]] = {}

    def __call__(self, locked: common.Locked, target: int, off: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
        if not off and self.splits is None:
            splits, self.counts = read_all(games_of(locked.frame))
            require_coverage(self.counts)
            self.splits = splits
        out, chosen = fold(
            locked.candidate,
            target,
            locked.settings[target],
            locked.frame,
            locked.d,
            locked.columns,
            None if off else self.splits,
        )
        if not off:
            chosen["plays"] = {str(s): c for s, c in self.counts.items() if s <= target}
        keep = (locked.frame["season"] <= target).to_numpy()
        facts = locked.d[keep][list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
        return common.game_rows(locked.frame[keep], out, facts, target), chosen


# ---- the verdict -------------------------------------------------------------------------------------------


def wide_interval(new: pd.DataFrame, v1: pd.DataFrame, level: float = 0.99) -> tuple[float, float]:
    """The `level` interval of the log likelihood gain: `evaluate._day_bootstrap`'s recipe at other quantiles."""
    gap = (evaluate.losses(new)["log_likelihood"] - evaluate.losses(v1)["log_likelihood"]).to_numpy(float)
    ok = np.isfinite(gap)
    _, at = np.unique(new["date_et"].to_numpy()[ok], return_inverse=True)
    sums, counts = np.bincount(at, weights=gap[ok]), np.bincount(at)
    drawn = np.random.default_rng(20261221).integers(0, len(sums), size=(evaluate.DRAWS, len(sums)))
    low, high = np.quantile(
        sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1), [(1 - level) / 2, (1 + level) / 2]
    )
    return float(low), float(high)


def verdict(new: pd.DataFrame, v1: pd.DataFrame) -> dict[str, Any]:
    """`compare.compare` for idea 6, which that module does not take."""
    new, v1 = compare.check(new, "new", IDEA), compare.check(v1, "v1", IDEA)
    if len(new) != len(v1) or (new["event_id"] != v1["event_id"]).any():
        raise ValueError("the two files hold different games")
    for name in ("date_et", "season", "margin", "total"):
        if (new[name] != v1[name]).any():
            raise ValueError(f"the two files disagree on {name}")
    difference = evaluate.difference(new, v1)
    gain = difference["log_likelihood"]
    a, b = evaluate.losses(new), evaluate.losses(v1)
    seasons = (a["log_likelihood"] - b["log_likelihood"]).groupby(new["season"]).mean()
    rise = difference["margin_mae"]["difference"]
    checks = {
        "log_likelihood_gain": gain["difference"] >= compare.MIN_LOG_LIKELIHOOD_GAIN,
        "lower_bound_above_zero": gain["low"] > 0,
        "seasons_up": int((seasons > 0).sum()) >= compare.MIN_SEASONS_UP,
        **{f"{k}_not_worse": difference[k]["difference"] <= limit for k, limit in compare.MAX_WORSE.items()},
        "extra_bar": rise <= 0,
    }
    checks = {k: bool(v) for k, v in checks.items()}
    low, high = wide_interval(new, v1)
    return {
        "idea": IDEA,
        "verdict": "PASS (candidate only)" if all(checks.values()) else "not adopted",
        "checks": checks,
        "games": len(new),
        "difference": difference,
        "log_likelihood_gain_by_season": {str(k): float(v) for k, v in seasons.items()},
        "log_likelihood_gain_99": {"low": low, "high": high},
        "extra_bar": {"name": "margin MAE does not rise", "new_minus_v1": rise, "passed": bool(rise <= 0)},
    }


# ---- commands ----------------------------------------------------------------------------------------------


def count() -> None:
    """Coverage of the plays per season. No model is run."""
    games = [
        Game(g.event_id, g.season_year, g.home_score, g.away_score)
        for g in inputs.load_games(f"{max(fit.CHOOSE_SEASONS)}-06-30")
        if ce.FIRST_SEASON <= g.season_year <= max(fit.CHOOSE_SEASONS)
    ]
    counts = read_all(games)[1]
    print(json.dumps(counts, indent=1))
    require_coverage(counts)


def compare_run() -> None:
    v1_path, out = fit.OUT / "choose_rows_C4.csv.gz", common.OUT / f"compare_idea{IDEA}.json"
    if reason := compare.refuse_paths(v1_path, out):
        raise SystemExit(reason)
    new, v1 = (
        pd.read_csv(p, dtype={"event_id": str}) for p in (common.OUT / f"rows_idea{IDEA}.csv.gz", v1_path)
    )
    text = json.dumps(verdict(new, v1), indent=1)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    step = parser.add_mutually_exclusive_group(required=True)
    for name in ("counts", "run", "compare"):
        step.add_argument(f"--{name}", action="store_true")
    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True
    with common.writes_only_under(CACHE_DIR, common.OUT):
        if args.counts:
            count()
        elif args.run:
            common.run_idea(IDEA, LockedFold())
        else:
            compare_run()


if __name__ == "__main__":
    main()
