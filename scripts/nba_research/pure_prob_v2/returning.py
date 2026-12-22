"""Idea 5: a team whose minutes did not come back gets a looser rating over its first 15 games.

  python -m scripts.nba_research.pure_prob_v2.returning            # the one run, then the comparison
  python -m scripts.nba_research.pure_prob_v2.returning compare    # only if a finished run was not compared

The grid is over v1's tuned settings and K = 0 is v1 bit for bit (RULES_V2_RETURNING.md). v1's filter is not
copied: it is driven one ET date at a time, and the two teams' variances are raised between calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from model_prediction.features.nba_player_ratings import DECISION_LEAD, match_report
from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import evaluate, fit, inputs
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v2 import common, compare, home

IDEA = 5
GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)  # variance added over the active games at share 1; first is off
LAST_ACTIVE = 15  # a team's games 2..15; also the extra bar's games
LEVEL = 0.99  # the reported interval of the log-likelihood gain
SHARE_COLUMNS = ["home_share", "away_share"]


# ---- the share ---------------------------------------------------------------------------------------------


def shares(frame: pd.DataFrame, games: Sequence[Any], reports: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Per frame game: each side's share of last season's minutes not returning, and whether either team
    is in its first 15 games. Returns that table (index event_id) and counts of what it rests on.

    Appearances come from earlier ET dates only and the report is the one public at tip - 60 minutes.
    """
    boxes = {g.event_id: g for g in games if g.season_type in inputs.GAME_TYPES}
    last: dict[tuple[int, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    names: dict[str, str] = {}
    for g in boxes.values():
        for p in g.players or ():
            if p.played:
                team = g.home_id if p.home else g.away_id
                last[g.season_year + 1, team][p.player_id] += p.minutes
                names[p.player_id] = p.name

    seen: dict[tuple[int, str], set[str]] = defaultdict(set)  # who has appeared, by (season, team)
    played: dict[tuple[int, str], int] = defaultdict(int)  # games so far, by (season, team)
    out: dict[str, tuple[float, float, bool]] = {}
    counts = {"active_team_games": 0, "no_last_season": 0, "report_used": 0, "listed_only": 0, "no_box": 0}
    total = 0.0
    for block in ce.date_blocks(frame):
        todays: list[Any] = []
        for i in block:
            event_id = str(frame["event_id"].iat[i])
            game = boxes.get(event_id)
            if game is None:
                raise ValueError(f"row {event_id} has no game among the box scores")
            row_key = (
                int(frame["season"].iat[i]),
                str(frame["home_id"].iat[i]),
                str(frame["away_id"].iat[i]),
            )
            if row_key != (game.season_year, game.home_id, game.away_id):
                raise ValueError(f"row {event_id} and its box disagree on season or teams")
            values, early = [], False
            for team, team_name in ((game.home_id, game.home_name), (game.away_id, game.away_name)):
                key = (game.season_year, team)
                number = played[key] + 1
                early = early or number <= LAST_ACTIVE
                share = 0.0
                if 1 < number <= LAST_ACTIVE:
                    minutes = last.get(key, {})
                    if not minutes:
                        counts["no_last_season"] += 1
                    else:
                        report = reports.team_report(
                            game.date,
                            game.away_name,
                            game.home_name,
                            team_name,
                            inputs.tip_of(game) - DECISION_LEAD,
                        )
                        listed: set[str] = set()
                        if report.players is not None:
                            matched, _ = match_report({p: names[p] for p in minutes}, report.players)
                            listed = set(matched or ())
                            counts["report_used"] += 1
                        back = sum(m for p, m in minutes.items() if p in seen[key] or p in listed)
                        counts["listed_only"] += len(listed - seen[key])
                        share = 1.0 - back / sum(minutes.values())
                        counts["active_team_games"] += 1
                        total += share
                values.append(share)
            out[event_id] = (values[0], values[1], early)
            todays.append(game)
        # The date's own boxes count only from the next date on.
        for game in todays:
            counts["no_box"] += not game.players
            seen[game.season_year, game.home_id] |= {p.player_id for p in game.side(True) if p.played}
            seen[game.season_year, game.away_id] |= {p.player_id for p in game.side(False) if p.played}
            for team in (game.home_id, game.away_id):
                played[game.season_year, team] += 1
    table = pd.DataFrame.from_dict(out, orient="index", columns=[*SHARE_COLUMNS, "first15"])
    counts["mean_share"] = total / max(counts["active_team_games"], 1)
    return table, counts


# ---- the filter --------------------------------------------------------------------------------------------


def filter_returning(
    system: ce.System,
    settings: dict[str, float],
    d: pd.DataFrame,
    frame: pd.DataFrame,
    table: pd.DataFrame,
    grid: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """v1's `run_filter` with one setting per K in `grid`; means and variances (K, games, markets)."""
    rows = ce.build_rows(system, d, frame, {})
    usable, scores = d["usable"].to_numpy(), ce.score_matrix(system, frame)
    share = table.loc[frame["event_id"].astype(str), SHARE_COLUMNS].to_numpy(dtype=float)
    per_game = np.array(grid, dtype=float) / (LAST_ACTIVE - 1)
    stacked = [settings] * len(grid)
    terms = len(system.terms)
    state = ce.first_state(system, stacked)
    mean = np.full((len(grid), len(frame), len(system.markets)), np.nan)
    variance = mean.copy()
    days, seasons = frame["date_et"].astype(str).to_numpy(), frame["season"].to_numpy(dtype=int)
    for block in ce.date_blocks(frame):
        live = block[usable[block]]
        if not len(live):
            continue
        if per_game.any() and share[live].any():
            # Carry the state to this date first: a new season's reset would shrink what is added before it.
            # run_filter's own advance to the same date then adds nothing.
            day = date.fromisoformat(days[live[0]]).toordinal()
            ce.advance(system, stacked, state, day, int(seasons[live[0]]))
            for i in live:
                for side in (0, 1):
                    for b in range(len(system.blocks)):
                        slot = rows.index[i, 0, terms + 2 * b + side]
                        state.p[:, slot, slot] += per_game * share[i, side]
        day_rows = ce.Rows(rows.index[block], rows.value[block], rows.offset[block], rows.noise_scale[block])
        mean[:, block], variance[:, block], state = ce.run_filter(
            system, stacked, day_rows, frame.iloc[block], usable[block], scores[block], state
        )
    return mean, variance


def choose_k(
    name: str,
    settings: dict[str, float],
    d: pd.DataFrame,
    frame: pd.DataFrame,
    table: pd.DataFrame,
    target: int,
    columns: tuple[str, ...],
) -> float:
    """The K with the best one-day-ahead likelihood on seasons before `target`; ties go to off."""
    before = (frame["season"] < target).to_numpy()
    frame, d = frame[before], d[before]
    system = fit._system(name, columns)
    common.guard()
    mean, variance = filter_returning(system, settings, d, frame, table, GRID)
    best, chosen = np.inf, 0.0
    for k, value in zip(GRID, home._loss(system, settings, d, frame, mean, variance, 0.0), strict=True):
        if value < best - 1e-9:
            best, chosen = float(value), k
    return chosen


def fold(
    candidate: str,
    target: int,
    settings: dict[str, dict[str, float]],
    frame: pd.DataFrame,
    d: pd.DataFrame,
    columns: tuple[str, ...],
    table: pd.DataFrame,
    off: bool = False,
) -> tuple[dict[str, Any], dict[str, float]]:
    """v1's `_finish` on the centres with each filter's chosen K. Returns it and the choices."""
    keep = (frame["season"] <= target).to_numpy()
    frame, d = frame[keep], d[keep]
    parts, chosen = {}, {}
    for name in md.system_names(candidate):
        k = 0.0 if off else choose_k(name, settings[name], d, frame, table, target, columns)
        system = fit._system(name, columns)
        mean, variance = filter_returning(system, settings[name], d, frame, table, (k,))
        parts[name] = {"settings": settings[name], "mean": mean[0], "variance": variance[0]}
        chosen[name] = k
    return fit._finish(common.fold_job(candidate, target, parts, frame, d, columns)), chosen


# ---- the run and the comparison ----------------------------------------------------------------------------


def interval(values: np.ndarray, days: np.ndarray, level: float) -> tuple[float, float]:
    """`evaluate._day_bootstrap` at any level: the same days, draws and seed."""
    _, at = np.unique(days, return_inverse=True)
    sums, counts = np.bincount(at, weights=values), np.bincount(at)
    drawn = np.random.default_rng(20261221).integers(0, len(sums), size=(evaluate.DRAWS, len(sums)))
    means = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def compare_rows(new: pd.DataFrame, v1: pd.DataFrame) -> dict[str, Any]:
    """The shared pass rule with idea 5's extra bar."""
    if "first15" not in new.columns or not new["first15"].isin([True, False]).all():
        raise ValueError("new: first15 must be true or false in every row")
    early = dict(zip(new["event_id"].astype(str), new["first15"].astype(bool), strict=True))
    # Idea 3's path supplies every shared check; its own extra bar is then replaced.
    result = compare.compare(new, v1, 3)
    new, v1 = compare.check(new, "new", IDEA), compare.check(v1, "v1", IDEA)
    a, b = evaluate.losses(new), evaluate.losses(v1)
    gap = (a["log_likelihood"] - b["log_likelihood"]).to_numpy(dtype=float)
    days = new["date_et"].to_numpy()
    at = new["event_id"].map(early).to_numpy(dtype=bool)
    gain = float(gap[at].mean())
    result["idea"] = IDEA
    result["extra_bar"] = {
        "name": "log-likelihood gain on games with a team in its first 15",
        "games": int(at.sum()),
        "gain": gain,
        "passed": bool(gain > 0),
    }
    result["checks"]["extra_bar"] = result["extra_bar"]["passed"]
    result["verdict"] = "PASS (candidate only)" if all(result["checks"].values()) else "not adopted"
    result["log_likelihood_gain_99%"] = list(interval(gap, days, LEVEL))
    return result


def compare_files() -> None:
    out = common.OUT / f"compare_idea{IDEA}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: idea {IDEA} has been compared")
    v1_path = fit.OUT / "choose_rows_C4.csv.gz"
    if reason := compare.refuse_paths(v1_path, out):
        raise SystemExit(reason)
    new_path = common.OUT / f"rows_idea{IDEA}.csv.gz"
    new, v1 = (pd.read_csv(p, dtype={"event_id": str}) for p in (new_path, v1_path))
    text = json.dumps(compare_rows(new, v1), indent=1)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)


def _runner() -> Any:
    """The fold `common.run_idea` calls. The shares are built once, on its first call."""
    built: dict[str, Any] = {}

    def run(locked: common.Locked, target: int, off: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
        frame = locked.frame
        if not built:
            games = inputs.load_games(fit.LAST_DATE)
            if any(g.date > fit.LAST_DATE for g in games):
                raise ValueError("box scores reach into the comparison window")
            known = frame[frame["season"] <= max(fit.CHOOSE_SEASONS)]
            built["shares"] = shares(known, games, inputs.injury_reports())
        table, counts = built["shares"]
        out, chosen = fold(
            locked.candidate, target, locked.settings[target], frame, locked.d, locked.columns, table, off
        )
        keep = (frame["season"] <= target).to_numpy()
        facts = locked.d[keep][list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
        rows = common.game_rows(frame[keep], out, facts, target)
        rows["first15"] = table.loc[rows["event_id"].astype(str), "first15"].to_numpy(dtype=bool)
        return rows, {"K": chosen, "shares": counts}

    return run


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", nargs="?", choices=("run", "compare"), default="run")
    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True
    with common.writes_only_under(common.CACHE_DIR, common.OUT):
        if args.command == "run":
            common.run_idea(IDEA, _runner())
        compare_files()


if __name__ == "__main__":
    main()
