"""NBA-4: postseason accuracy of v5 and of the line anchor, and what the forward logger does in April.

    PYTHONPATH=src python scripts/nba_research/playoffs_261204/postseason.py

Pin: ``outputs/nba/playoffs_261204/PIN.md``. Completed seasons only; inputs are read, never written.
"""

from __future__ import annotations

import json
from typing import Any

import setup_paths as paths  # first: puts this checkout's src on the import path

# isort: split
import numpy as np
import po_core as core

import model_prediction
from model_prediction.models.nba_player_v10 import PlayerV10Coefficients

ALPHA = 0.05 / 3
KEY = f"ci{100 * (1 - ALPHA):.2f}"
V5_FIT_END = "2025-06-22"


def load_v5(name: str) -> dict[str, dict[str, Any]]:
    rows = core.read_jsonl(paths.RUNTIME / "nba_moneyline_accuracy" / name, lambda r: r["date"] < core.CUTOFF)
    return {str(r["event_id"]): r for r in rows if int(r["season_year"]) >= 2019}


def load_lines() -> list[dict[str, Any]]:
    dist = paths.load_module("nba_po_dist_study", "scripts/nba_research/dist_261204/study.py")
    games, _ = dist.load_games(include_held=True, fake_held=False)
    dist.add_espn(games)
    board = dist.scoreboard()
    for game in games:
        game["season_type"] = board[game["event_id"]]["season_type"]
        teams = sorted(
            (str(board[game["event_id"]]["home_team_id"]), str(board[game["event_id"]]["away_team_id"]))
        )
        game["series"] = f"{game['season']}-{teams[0]}-{teams[1]}"
    return [g for g in games if g["date"] < core.CUTOFF]


def frame(
    v5: dict[str, dict[str, Any]], lines: dict[str, dict[str, Any]], source: str
) -> dict[str, np.ndarray]:
    """Games with a v5 row, and (for ``closing`` / ``stamped``) the anchor margin from that source."""
    out: dict[str, list[Any]] = {
        k: [] for k in ("date", "season", "post", "play_in", "series", "y", "p_v5", "mean")
    }
    for event_id, row in v5.items():
        game = lines.get(event_id)
        mean = np.nan
        if source != "v5":
            if game is None:
                continue
            if source == "closing":
                mean = game["margin_line"]
            else:
                stamped = game.get("margin_stamped")
                mean = None if stamped is None else stamped[1]
            if mean is None:
                continue
            if int(game["margin_y"] > 0) != int(row["outcome"]):
                raise ValueError(f"{event_id}: the two sources disagree on the winner")
        out["date"].append(row["date"])
        out["season"].append(int(row["season_year"]))
        out["post"].append(row["season_type"] in core.POSTSEASON_TYPES)
        out["play_in"].append(row["season_type"] == "play-in-season")
        out["series"].append(game["series"] if game else f"{row['season_year']}-{event_id}")
        out["y"].append(int(row["outcome"]))
        out["p_v5"].append(float(row["p_v5"]))
        out["mean"].append(float(mean))
    return {k: np.array(v) for k, v in out.items()}


def take(table: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[mask] for k, v in table.items()}


def describe(p: np.ndarray, table: dict[str, np.ndarray]) -> dict[str, Any]:
    if len(p) == 0:
        return {"n": 0}
    columns = core.game_columns(p, table["y"])
    out: dict[str, Any] = {"n": len(p), **{k: float(v.mean()) for k, v in columns.items()}}
    if len(p) >= 100:
        out["slope"], out["intercept"] = core.calibration_slope(p, table["y"])
    return out


def phase_comparison(p: np.ndarray, table: dict[str, np.ndarray]) -> dict[str, Any]:
    """Regular season, postseason, play-in and playoffs apart, and postseason minus regular."""
    regular, post = ~table["post"], table["post"]
    groups = {
        "regular": regular,
        "postseason": post,
        "play_in": table["play_in"],
        "playoffs": post & ~table["play_in"],
    }
    out: dict[str, Any] = {k: describe(p[m], take(table, m)) for k, m in groups.items()}
    if post.sum() and regular.sum():
        out["post_minus_regular"] = core.group_difference(
            core.game_columns(p[regular], table["y"][regular]),
            table["date"][regular],
            core.game_columns(p[post], table["y"][post]),
            table["date"][post],
        )
    return out


def moneyline_tables(long: dict, served: dict, closing: dict, stamped: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    every = np.ones(len(long["y"]), bool)
    out["v5_long_formula_2019_2026"] = phase_comparison(long["p_v5"], take(long, every))
    inside = served["date"] <= V5_FIT_END
    for name, mask in (("v5_served_inside_fit", inside), ("v5_served_after_fit", ~inside)):
        out[name] = phase_comparison(served["p_v5"][mask], take(served, mask))
    out["v5_served_2026"] = phase_comparison(
        served["p_v5"][served["season"] == 2026], take(served, served["season"] == 2026)
    )
    for name, table in (("line_closing_2019_2026", closing), ("line_stamped_2019_2023", stamped)):
        out[name] = phase_comparison(core.line_probability(table["mean"]), table)
        out[name.replace("line", "v5_long_same_games_as_line")] = phase_comparison(table["p_v5"], table)
    return out


def point_tables(games: list[dict[str, Any]], source: str, seasons: range) -> dict[str, Any]:
    """Anchor margin and total error. Bias is predicted minus actual."""
    out: dict[str, Any] = {}
    for market in ("margin", "total"):
        picked = []
        for game in games:
            if game["season"] not in seasons:
                continue
            if source == "closing":
                value = game[f"{market}_line"]
            else:
                entry = game.get(f"{market}_stamped")
                value = None if entry is None else entry[1]
            if value is None:
                continue
            picked.append(
                (game["date"], game["season_type"] in core.POSTSEASON_TYPES, value, game[f"{market}_y"])
            )
        date = np.array([r[0] for r in picked])
        post = np.array([r[1] for r in picked])
        line = np.array([r[2] for r in picked], float)
        error = line - np.array([r[3] for r in picked], float)
        columns = {"mae": np.abs(error), "bias": error, "mean_abs_line": np.abs(line)}
        entry: dict[str, Any] = {}
        for name, mask in (("regular", ~post), ("postseason", post)):
            entry[name] = {
                "n": int(mask.sum()),
                "rmse": float(np.sqrt(np.mean(error[mask] ** 2))),
                **{k: float(v[mask].mean()) for k, v in columns.items()},
            }
        entry["post_minus_regular"] = core.group_difference(
            {k: v[~post] for k, v in columns.items()},
            date[~post],
            {k: v[post] for k, v in columns.items()},
            date[post],
        )
        entry["rmse_ratio"] = core.rms_ratio(error[~post], date[~post], error[post], date[post])
        out[market] = entry
    return out


# --------------------------------------------------------------------------- candidates
def width_for(games: list[dict[str, Any]], seasons: np.ndarray) -> tuple[np.ndarray, dict[int, float]]:
    rows = [g for g in games if g["margin_line"] is not None]
    residual = np.array([g["margin_y"] - g["margin_line"] for g in rows], float)
    season = np.array([g["season"] for g in rows])
    post = np.array([g["season_type"] in core.POSTSEASON_TYPES for g in rows])
    by_season = {int(s): core.width_ratio(residual, season, post, int(s)) for s in np.unique(seasons)}
    return np.array([by_season[int(s)] for s in seasons]), by_season


def slopes_for(long: dict[str, np.ndarray], seasons: np.ndarray) -> tuple[np.ndarray, dict[int, float]]:
    by_season = {}
    for s in np.unique(seasons):
        earlier = long["post"] & (long["season"] < s)
        by_season[int(s)] = core.fit_slope(long["p_v5"][earlier], long["y"][earlier])
    return np.array([by_season[int(s)] for s in seasons]), by_season


def compare(candidate: np.ndarray, reference: np.ndarray, table: dict[str, np.ndarray]) -> dict[str, Any]:
    out = core.paired(candidate, reference, table["y"], table["date"], alphas=(0.05, ALPHA))
    out["by_series"] = core.paired(candidate, reference, table["y"], table["series"], alphas=(0.05, ALPHA))
    out["candidate"] = describe(candidate, table)
    out["reference"] = describe(reference, table)
    out["by_season"] = {
        int(s): {
            "n": int((table["season"] == s).sum()),
            "brier_delta": float(
                np.mean(
                    (candidate[table["season"] == s] - table["y"][table["season"] == s]) ** 2
                    - (reference[table["season"] == s] - table["y"][table["season"] == s]) ** 2
                )
            ),
        }
        for s in np.unique(table["season"])
    }
    return out


def candidates(long: dict, served: dict, closing: dict, stamped: dict, games: list) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # A: slope on v5
    development = take(long, long["post"] & (long["season"] >= 2021) & (long["season"] <= 2025))
    held = take(served, served["post"] & (served["season"] == 2026))
    results = {}
    for name, table in (("development", development), ("held_2026", held)):
        slope, by_season = slopes_for(long, table["season"])
        results[name] = compare(core.apply_slope(table["p_v5"], slope), table["p_v5"], table)
        results[name]["slopes"] = by_season
    results["slope_for_2027"] = core.fit_slope(long["p_v5"][long["post"]], long["y"][long["post"]])
    results["supported"] = core.supported(results["development"], [results["held_2026"]], KEY)
    out["A_v5_postseason_slope"] = results

    windows = {
        "development": take(closing, closing["post"] & (closing["season"] <= 2025)),
        "stamped_2019_2023": take(stamped, stamped["post"]),
    }
    held_line = take(closing, closing["post"] & (closing["season"] == 2026))
    # v5 as served is the reference on 2026; the long formula (warmed Elo) differs from it.
    windows["held_2026"] = held_line
    b: dict[str, Any] = {}
    c: dict[str, Any] = {}
    for name, table in windows.items():
        reference = table["p_served"] if name == "held_2026" else table["p_v5"]
        line = core.line_probability(table["mean"])
        b[name] = compare(line, reference, table)
        width, by_season = width_for(games, table["season"])
        c[name] = compare(core.line_probability(table["mean"], width), line, table)
        c[name]["width"] = by_season
    held_long = compare(core.line_probability(held_line["mean"]), held_line["p_v5"], held_line)
    b["held_2026_against_long_formula"] = held_long
    _, c["width_for_2027"] = width_for(games, np.array([2027]))
    for results in (b, c):
        results["supported"] = core.supported(
            results["development"], [results["held_2026"], results["stamped_2019_2023"]], KEY
        )
    out["B_line_moneyline_vs_v5"] = b
    out["C_wider_postseason_line_moneyline"] = c
    return out


# --------------------------------------------------------------------------- forward logger
def logger_facts(v5_served: dict[str, dict[str, Any]]) -> dict[str, Any]:
    artifact = json.loads(
        (paths.REPO / "config/models/research/nba-player-v10.json").read_text(encoding="utf-8")
    )
    coefficients = {
        v: PlayerV10Coefficients.from_dict(artifact["coefficients"][v]) for v in ("avail", "exavail")
    }
    total = {v: c.total[-1] for v, c in coefficients.items()}
    bare = {
        str(r["event_id"])
        for r in core.read_jsonl(
            paths.LIVE / "historical/nba_games_all.jsonl",
            lambda r: "2026-04-13" <= str(r.get("event_start_utc"))[:10] <= "2026-06-15",
        )
        if not r.get("season_type") or not r.get("status")
    }
    board = {
        str(r["event_id"]): r
        for r in core.read_jsonl(
            paths.LIVE / "research/nba_v10/games/scoreboard_index.jsonl",
            lambda r: str(r.get("event_id")) in bare,
        )
    }
    captures = paths.LIVE / "availability/nba/espn_boxscores"
    window = core.read_jsonl(
        paths.LIVE / "research/nba_v10/games/scoreboard_index.jsonl",
        lambda r: (
            "2026-02-23" <= str(r.get("scoreboard_date")) < core.CUTOFF
            and r.get("season_type") != "preseason"
        ),
    )
    boxes: dict[str, list[int]] = {}
    for r in window:
        entry = boxes.setdefault(str(r.get("season_type")), [0, 0])
        entry[0] += 1
        entry[1] += int((captures / f"{r['event_id']}.json").exists())
    last = [r for r in v5_served.values() if int(r["season_year"]) == 2026]
    return {
        "playoff_total_coefficient": total,
        "x_total_change_per_postseason_game": total["avail"] - total["exavail"],
        "h_total_change_per_postseason_game": 0.5 * (total["avail"] - total["exavail"]),
        "margin_terms_without_playoff": True,
        "nba_games_all_2026_postseason_rows_without_season_type_or_status": len(bare),
        "of_those_in_scoreboard_index": len(board),
        "scoreboard_games_from_0223_and_box_captures_[games, with_capture]": boxes,
        "last_season_regular_games_from_dec_04": sum(
            r["season_type"] == "regular-season" and r["date"] >= "2025-12-04" for r in last
        ),
        "last_season_postseason_games_before_may_01": sum(
            r["season_type"] in core.POSTSEASON_TYPES and r["date"] < "2026-05-01" for r in last
        ),
    }


def main() -> None:
    if not model_prediction.__file__.startswith(str(paths.REPO)):
        raise ImportError(f"model_prediction resolved outside this checkout: {model_prediction.__file__}")
    long_rows, served_rows = load_v5("rows_long.jsonl"), load_v5("rows_serving.jsonl")
    games = load_lines()
    lines = {g["event_id"]: g for g in games}
    long = frame(long_rows, lines, "v5")
    served = frame(served_rows, lines, "v5")
    closing = frame(long_rows, lines, "closing")
    stamped = frame(long_rows, lines, "stamped")
    stamped = take(stamped, stamped["season"] <= 2023)
    # The 2026 reference is v5 as served: join by event, in the same order as ``closing``.
    ordered = [e for e in long_rows if e in lines and lines[e]["margin_line"] is not None]
    closing["p_served"] = np.array(
        [float(served_rows[e]["p_v5"]) if e in served_rows else np.nan for e in ordered]
    )
    held = closing["post"] & (closing["season"] == 2026)
    if np.isnan(closing["p_served"][held]).any():
        raise ValueError("a 2026 postseason game has no served v5 row")
    result = {
        "coverage": {
            "v5_long_games": len(long["y"]),
            "v5_long_postseason": int(long["post"].sum()),
            "with_closing_line": len(closing["y"]),
            "postseason_with_closing_line": int(closing["post"].sum()),
            "with_stamped_line": len(stamped["y"]),
            "postseason_with_stamped_line": int(stamped["post"].sum()),
            "latest_date": max(*long["date"].tolist(), *served["date"].tolist()),
        },
        "moneyline": moneyline_tables(long, served, closing, stamped),
        "anchor_points_closing_2019_2026": point_tables(games, "closing", range(2019, 2027)),
        "anchor_points_closing_2026": point_tables(games, "closing", range(2026, 2027)),
        "anchor_points_stamped_2019_2023": point_tables(games, "stamped", range(2019, 2024)),
        "candidates": candidates(long, served, closing, stamped, games),
        "forward_logger": logger_facts(served_rows),
    }
    paths.OUT.mkdir(parents=True, exist_ok=True)
    (paths.OUT / "postseason.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result["coverage"]))
    print(json.dumps(result["forward_logger"]))


if __name__ == "__main__":
    main()
