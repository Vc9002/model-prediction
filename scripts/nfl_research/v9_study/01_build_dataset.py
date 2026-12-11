# ruff: noqa -- exploratory script from the closed NFL v9 study, kept as run (docs/research/nfl_v9_study_2026-12-06.md)
"""Build unified, strictly point-in-time NFL research dataset (2015-2026) and benchmark baselines.

Reads read-only from E:\\MP\\data and caches derived research tables in
outputs/nfl_research/v9_study/ (never touches data/ or config/).
"""

from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

OUT = REPO / "outputs" / "nfl_research" / "v9_study"
OUT.mkdir(parents=True, exist_ok=True)


def latest_snapshot_dir() -> Path:
    snaps = sorted(glob.glob(str(REPO / "data/processed/nfl/efficiency_snapshots/*/manifest.json")))
    if not snaps:
        raise SystemExit("No NFL efficiency snapshot found")
    return Path(snaps[-1]).parent


TEAM_NORM = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}


def _norm_team_expr(col: str) -> pl.Expr:
    return pl.col(col).replace(TEAM_NORM)


def build_unified_frames() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Assemble unified schedule (2014-2026), team game logs (2015-2026), and QB logs (2015-2026)."""
    snap_dir = latest_snapshot_dir()
    schedule = pl.read_parquet(snap_dir / "schedule.parquet").with_columns(
        _norm_team_expr("home_team").alias("home_team"),
        _norm_team_expr("away_team").alias("away_team"),
    )

    # 1. Player-level frames for 2015-2020 and 2026
    hist_players = []
    for yr in range(2015, 2021):
        p = REPO / "data/research/nfl_history" / f"stats_player_week_{yr}.parquet"
        hist_players.append(pl.read_parquet(p))
    p26 = pl.read_parquet(snap_dir / "players.parquet")
    all_players_raw = pl.concat([*hist_players, p26], how="vertical_relaxed").with_columns(
        _norm_team_expr("team").alias("team"),
    )

    # Join schedule metadata (gameday, home_team, away_team) onto player rows strictly for completed games
    sched_meta = schedule.filter(
        pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null()
    ).select("game_id", "gameday", "home_team", "away_team")

    p_joined = (
        all_players_raw.join(sched_meta, on="game_id", how="inner")
        .with_columns(
            pl.when(pl.col("team") == pl.col("home_team"))
            .then(pl.col("away_team"))
            .otherwise(pl.col("home_team"))
            .alias("opponent_team")
        )
        .drop(["home_team", "away_team"])
    )

    # Numeric stat columns available across all 150-col player parquets
    id_cols = {
        "player_id",
        "player_name",
        "player_display_name",
        "position",
        "position_group",
        "headshot_url",
        "season",
        "week",
        "season_type",
        "game_id",
        "team",
        "opponent_team",
        "gameday",
        "fg_made_list",
        "fg_missed_list",
        "fg_blocked_list",
    }
    team_legacy = (
        pl.read_parquet(REPO / "data/processed/nfl/team_weekly_efficiency.parquet")
        .filter((pl.col("season") >= 2021) & (pl.col("season") <= 2025))
        .with_columns(
            _norm_team_expr("team").alias("team"), _norm_team_expr("opponent_team").alias("opponent_team")
        )
    )
    qb_legacy = (
        pl.read_parquet(REPO / "data/processed/nfl/qb_weekly_efficiency.parquet")
        .filter((pl.col("season") >= 2021) & (pl.col("season") <= 2025))
        .with_columns(
            _norm_team_expr("team").alias("team"), _norm_team_expr("opponent_team").alias("opponent_team")
        )
    )

    common_numeric = sorted(
        c
        for c in team_legacy.columns
        if c not in id_cols
        and c in p_joined.columns
        and c
        not in (
            "season_right",
            "week_right",
            "home_team",
            "away_team",
            "spread_line",
            "total_line",
            "home_moneyline",
            "away_moneyline",
            "timeouts",
        )
        and p_joined.schema[c]
        in (
            pl.Int8,
            pl.Int16,
            pl.Int32,
            pl.Int64,
            pl.UInt8,
            pl.UInt16,
            pl.UInt32,
            pl.UInt64,
            pl.Float32,
            pl.Float64,
        )
    )

    team_from_players = p_joined.group_by(
        ["game_id", "gameday", "season", "week", "season_type", "team", "opponent_team"]
    ).agg([pl.col(c).cast(pl.Float64).fill_null(0.0).sum().alias(c) for c in common_numeric])
    team_21_25 = team_legacy.select(
        ["game_id", "gameday", "season", "week", "season_type", "team", "opponent_team"]
        + [pl.col(c).cast(pl.Float64).fill_null(0.0) for c in common_numeric]
    )
    team_all = pl.concat([team_from_players, team_21_25], how="vertical").sort(["gameday", "game_id", "team"])

    # QB rows: keep position == 'QB' or attempts > 0
    qb_cols = [
        "game_id",
        "gameday",
        "season",
        "week",
        "season_type",
        "team",
        "opponent_team",
        "player_id",
        "player_name",
        "player_display_name",
        "position",
        "completions",
        "attempts",
        "passing_yards",
        "passing_tds",
        "passing_interceptions",
        "sacks_suffered",
        "sack_yards_lost",
        "passing_air_yards",
        "passing_yards_after_catch",
        "passing_first_downs",
        "passing_epa",
        "passing_cpoe",
        "passing_20",
        "carries",
        "rushing_yards",
        "rushing_tds",
        "rushing_first_downs",
        "rushing_epa",
        "rushing_12",
    ]
    qb_from_players = p_joined.filter(
        (pl.col("position") == "QB") | (pl.col("attempts").fill_null(0) >= 1)
    ).select([pl.col(c).cast(pl.Float64) if c in common_numeric else pl.col(c) for c in qb_cols])
    qb_21_25 = qb_legacy.filter((pl.col("position") == "QB") | (pl.col("attempts").fill_null(0) >= 1)).select(
        [pl.col(c).cast(pl.Float64) if c in common_numeric else pl.col(c) for c in qb_cols]
    )
    qb_all = pl.concat([qb_from_players, qb_21_25], how="vertical").sort(
        ["gameday", "game_id", "team", "attempts"], descending=[False, False, False, True]
    )

    return schedule, team_all, qb_all


def main() -> None:
    schedule, team_all, qb_all = build_unified_frames()
    print(
        "Unified team rows:",
        team_all.height,
        "seasons:",
        team_all.group_by("season").len().sort("season").to_dicts(),
    )
    print(
        "Unified qb rows:",
        qb_all.height,
        "seasons:",
        qb_all.group_by("season").len().sort("season").to_dicts(),
    )

    # Check completed schedule games 2015-2026
    comp = schedule.filter(
        (pl.col("season") >= 2015)
        & pl.col("home_score").is_not_null()
        & pl.col("away_score").is_not_null()
        & pl.col("spread_line").is_not_null()
        & pl.col("total_line").is_not_null()
    ).sort(["gameday", "game_id"])
    print("Completed lined games 2015-2026:", comp.height)
    print("By season:", comp.group_by("season").len().sort("season").to_dicts())

    # Check team code alignment between schedule and team_all
    sched_teams = set(comp["home_team"].unique().to_list()) | set(comp["away_team"].unique().to_list())
    team_codes = set(team_all["team"].unique().to_list())
    print("Teams in schedule not in team_all:", sorted(sched_teams - team_codes))
    print("Teams in team_all not in schedule:", sorted(team_codes - sched_teams))

    # Check how many schedule games have both teams in team_all
    t_game_keys = set(zip(team_all["game_id"].to_list(), team_all["team"].to_list()))
    matched = sum(
        1
        for r in comp.iter_rows(named=True)
        if (r["game_id"], r["home_team"]) in t_game_keys and (r["game_id"], r["away_team"]) in t_game_keys
    )
    print(f"Games with both teams in team_all: {matched} / {comp.height}")

    # Save parquet caches for fast iterative research
    comp.write_parquet(OUT / "schedule_2015_2026.parquet")
    team_all.write_parquet(OUT / "team_games_2015_2026.parquet")
    qb_all.write_parquet(OUT / "qb_games_2015_2026.parquet")
    print("Saved research parquets to", OUT)


if __name__ == "__main__":
    main()
