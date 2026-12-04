"""NBA-3: distribution around the closing line (pin: ``outputs/nba/dist_261204/PIN.md``). Research only.

    PYTHONPATH=src python scripts/nba_research/dist_261204/study.py dev
    PYTHONPATH=src python scripts/nba_research/dist_261204/study.py final --dry-run --out <scratch dir>
    PYTHONPATH=src python scripts/nba_research/dist_261204/study.py final

Inputs are read from the live checkout by absolute path and never written. Nothing on or after
2026-07-01 is loaded.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import ctypes
import hashlib
import json
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from scipy.special import ndtr

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core

from model_prediction.domain import parse_utc
from model_prediction.nba_v10_forward import anchor_mean

DATA = Path("E:/MP/data/research/nba_v10")
KAGGLE = DATA / "closing_lines/nba_closing_lines_2007_2026.jsonl"
SCOREBOARD = DATA / "games/scoreboard_index.jsonl"
ESPN = DATA / "espn_odds/espn_lines.jsonl"
OUT = REPO / "outputs/nba/dist_261204"
ARTIFACT = REPO / "config/models/nba-anchor-v10.json"

CUTOFF = "2026-07-01"
HELD = 2026
DEV = tuple(range(2013, 2026))
STAMPED = tuple(range(2017, 2024))
SERVED_OOS_FROM = "2025-11-03"
MARKETS = ("margin", "total")
OFFSETS = {"margin": (-8.0, -4.0, 4.0, 8.0), "total": (-12.0, -6.0, 6.0, 12.0)}
FLAG_GAP = {"margin": 3.0, "total": 5.0}
POSTSEASON_TYPES = ("post-season", "play-in-season")
METRICS = ("log_loss", "crps", "brier_line", "brier_offsets", "cover50", "cover80", "bias")
PAIRED = ("log_loss", "crps", "brier_line", "brier_offsets")


def lower_priority() -> None:
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)  # below normal


def served_sd() -> dict[str, float]:
    markets = json.loads(ARTIFACT.read_text(encoding="utf-8"))["markets"]
    return {"margin": float(markets["spread"]["sigma"]), "total": float(markets["total"]["sigma"])}


# --------------------------------------------------------------------------- loading
def scoreboard() -> dict[str, dict[str, Any]]:
    out = {}
    with SCOREBOARD.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["event_start_utc"] < CUTOFF:
                out[str(row["event_id"])] = row
    return out


def load_games(include_held: bool, fake_held: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    board = scoreboard()
    games: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    replaced = 0
    with KAGGLE.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["date_et"] >= CUTOFF:
                raise ValueError(f"row dated {row['date_et']} is past the cut-off")
            season = int(row["season"])
            if season == HELD and not include_held:
                continue
            entry = board.get(str(row["event_id"]))
            if entry is None or entry["season_type"] not in ("regular-season", *POSTSEASON_TYPES):
                dropped["no_season_type"] += 1
                continue
            # PIN deviation 1: final scores come from the scoreboard index.
            home, away = float(entry["home_score"]), float(entry["away_score"])
            if (home, away) != (float(row["home_score"]), float(row["away_score"])):
                replaced += 1
            if home == away:
                raise ValueError(f"{row['event_id']}: an NBA game cannot end level")
            games.append(
                {
                    "event_id": str(row["event_id"]),
                    "season": season,
                    "date": row["date_et"],
                    "tip": entry["event_start_utc"],
                    "post": entry["season_type"] in POSTSEASON_TYPES,
                    "margin_line": None if row["home_spread"] is None else -float(row["home_spread"]),
                    "total_line": None if row["total_line"] is None else float(row["total_line"]),
                    "margin_y": home - away,
                    "total_y": home + away,
                }
            )
    games.sort(key=lambda g: (g["date"], g["event_id"]))
    openers: dict[int, date] = {}
    for game in games:
        if not game["post"]:
            openers.setdefault(game["season"], date.fromisoformat(game["date"]))
    for game in games:
        days = (date.fromisoformat(game["date"]) - openers[game["season"]]).days
        game["phase"] = core.phase_of(days, game["post"])
    if fake_held:
        rng = np.random.default_rng(1)
        for game in games:
            if game["season"] == HELD:
                margin = float(np.rint((game["margin_line"] or 0.0) + rng.normal(0.0, 14.0)))
                total = float(np.rint((game["total_line"] or 225.0) + rng.normal(0.0, 18.0)))
                game["margin_y"], game["total_y"] = margin, total
    meta = {
        "games": len(games),
        "dropped": dict(dropped),
        "scores_replaced": replaced,
        "latest_date": games[-1]["date"],
    }
    if meta["latest_date"] >= CUTOFF:
        raise AssertionError("a game past the cut-off reached the table")
    return games, meta


def stamped_entry(
    movements: list[dict[str, Any]], market: str, tip_utc: str, sd: float
) -> tuple[float, float, float] | None:
    """(quoted line, anchor mean, age in hours) of the latest entry at or before tip minus 60 min."""
    decision = parse_utc(tip_utc) - timedelta(minutes=60)
    first, second = (
        ("away_implied", "home_implied") if market == "margin" else ("under_implied", "over_implied")
    )
    bounds = (-40.0, 40.0) if market == "margin" else (150.0, 300.0)
    best = None
    for item in movements:
        stamp, line = item.get("line_date_utc"), item.get("line")
        low, high = item.get(first), item.get(second)
        if not stamp or line is None or low is None or high is None:
            continue
        if not (bounds[0] <= float(line) <= bounds[1] and 0.0 < low < 1.0 and 0.0 < high < 1.0):
            continue
        observed = parse_utc(stamp)
        if observed <= decision and (best is None or observed >= best[0]):
            best = (observed, float(line), float(low) / (float(low) + float(high)))
    if best is None:
        return None
    age = (decision - best[0]).total_seconds() / 3600.0
    return best[1], float(anchor_mean(best[1], best[2], sd)), age


def add_espn(games: list[dict[str, Any]]) -> None:
    """Line-disagreement flags and stamped lines, only for games already loaded."""
    wanted = {g["event_id"]: g for g in games}
    sd = served_sd()
    with ESPN.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            game = wanted.get(str(record["event_id"]))
            if game is None:
                continue
            selected = record.get("selected") or {}
            spread, total = selected.get("close_home_spread"), selected.get("close_total")
            if spread is not None and game["margin_line"] is not None:
                game["margin_flag"] = abs(game["margin_line"] + float(spread)) > FLAG_GAP["margin"]
            if total is not None and game["total_line"] is not None:
                game["total_flag"] = abs(game["total_line"] - float(total)) > FLAG_GAP["total"]
            if game["season"] not in STAMPED:
                continue
            for market, key in (("margin", "tr_spread_movement"), ("total", "tr_total_movement")):
                entry = stamped_entry(record.get(key) or [], market, game["tip"], sd[market])
                if entry is not None:
                    game[f"{market}_stamped"] = entry


def market_table(games: list[dict[str, Any]], market: str) -> dict[str, np.ndarray]:
    rows = [g for g in games if g[f"{market}_line"] is not None and g["total_line"] is not None]
    stamped = [g.get(f"{market}_stamped", (np.nan, np.nan, np.nan)) for g in rows]
    return {
        "season": np.array([g["season"] for g in rows]),
        "date": np.array([g["date"] for g in rows]),
        "phase": np.array([g["phase"] for g in rows]),
        "post": np.array([g["post"] for g in rows]),
        "line": np.array([g[f"{market}_line"] for g in rows]),
        "total_line": np.array([g["total_line"] for g in rows]),
        "y": np.array([g[f"{market}_y"] for g in rows]),
        "flag": np.array([bool(g.get(f"{market}_flag", False)) for g in rows]),
        "stamped_line": np.array([s[0] for s in stamped]),
        "stamped_mean": np.array([s[1] for s in stamped]),
        "stamped_age": np.array([s[2] for s in stamped]),
    }


def subset(table: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {key: value[mask] for key, value in table.items()}


# --------------------------------------------------------------------------- walk-forward
def fit(table: dict[str, np.ndarray], season: int) -> dict[str, Any]:
    """Everything a candidate uses from seasons before ``season``."""
    residual = table["y"] - table["line"]
    recent = (table["season"] >= season - 3) & (table["season"] < season)
    earlier = sorted(int(s) for s in np.unique(table["season"]) if s < season)
    if len(earlier) < 3:
        raise ValueError(f"season {season}: fewer than three earlier seasons")
    z, x, phases, post_residual = [], [], [], []
    for past in earlier:
        mask = table["season"] == past
        z.append(residual[mask] / core.rms(residual[mask]))
        x.append(table["total_line"][mask] / table["total_line"][mask].mean() - 1.0)
        phases.append(table["phase"][mask])
        post_residual.append(residual[mask & table["post"]])
    z_all, x_all, phase_all = np.concatenate(z), np.concatenate(x), np.concatenate(phases)
    post = np.concatenate(post_residual)
    return {
        "latest_season_used": earlier[-1],
        "s3": core.rms(residual[recent]),
        "tbar3": float(table["total_line"][recent].mean()),
        "phase": core.phase_multipliers(z_all, phase_all),
        "total_line": core.fit_total_line_width(z_all, x_all),
        "post_shift": float(core.shrunk_shift(post.sum(), len(post))),
        "post_width": float(z_all[phase_all == "post"].std()),
        "student_t": core.fit_student_t(z_all),
        "z": z_all,
    }


def season_state(table: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per game of one season: sums of r^2 and r, and the game count, on strictly earlier dates."""
    residual = table["y"] - table["line"]
    squares, count = core.earlier_date_sums(table["date"], residual**2)
    plain, _ = core.earlier_date_sums(table["date"], residual)
    return squares, plain, count


def candidates(
    market: str,
    test: dict[str, np.ndarray],
    line: np.ndarray,
    params: dict[str, Any],
    state: tuple[np.ndarray, np.ndarray, np.ndarray],
    served: float,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(grid, mass) per candidate for the test games, centred on ``line``."""
    n = len(line)
    grid = core.integer_grid(line)
    s3 = np.full(n, params["s3"])
    squares, plain, count = state
    a, g = params["total_line"]
    df, scale = params["student_t"]
    multipliers = np.array([params["phase"][p] for p in test["phase"]])
    post = test["post"]

    def normal(mean: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return grid, core.mass_from_cdf(grid, mean, sd, ndtr)

    out = {
        "C0": normal(line, np.full(n, served)),
        "C1": normal(line, s3),
        "STD": normal(line, core.blended_sd(params["s3"], squares, count)),
        "PH": normal(line, s3 * multipliers),
        "TL": normal(line, s3 * np.exp(a + g * (test["total_line"] / params["tbar3"] - 1.0))),
        "PO": normal(
            line + np.where(post, params["post_shift"], 0.0),
            s3 * np.where(post, params["post_width"], 1.0),
        ),
        "TS": (grid, core.mass_from_cdf(grid, line, s3, lambda u: stats.t.cdf(u, df, 0.0, scale))),
        "EMP": (grid, core.mass_from_cdf(grid, line, s3, core.empirical_cdf(params["z"]))),
    }
    if market == "margin":
        out["NT"] = (grid, core.remove_zero(grid, out["C1"][1]))
    else:
        out["LV"] = normal(line + core.shrunk_shift(plain, count), s3)
    return out


def score(
    market: str, grid: np.ndarray, mass: np.ndarray, line: np.ndarray, y: np.ndarray
) -> dict[str, np.ndarray]:
    offsets = np.stack([core.threshold_brier(grid, mass, y, line + d) for d in OFFSETS[market]])
    seen = np.sum(~np.isnan(offsets), axis=0)
    return {
        "log_loss": core.log_loss(grid, mass, y),
        "crps": core.crps(grid, mass, y),
        "brier_line": core.threshold_brier(grid, mass, y, line),
        "brier_offsets": np.where(seen > 0, np.nansum(offsets, axis=0) / np.maximum(seen, 1), np.nan),
        "cover50": core.central_coverage(grid, mass, y, 0.5),
        "cover80": core.central_coverage(grid, mass, y, 0.8),
        "bias": core.distribution_mean(grid, mass) - y,
    }


def walk_forward(
    table: dict[str, np.ndarray], market: str, seasons: tuple[int, ...], stamped: bool
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]], dict[int, Any]]:
    served = served_sd()[market]
    games: list[dict[str, np.ndarray]] = []
    scores: dict[str, list[dict[str, np.ndarray]]] = {}
    fitted: dict[int, Any] = {}
    for season in seasons:
        params = fit(table, season)
        mask = table["season"] == season
        test = subset(table, mask)
        state = season_state(test)
        if stamped:
            have = ~np.isnan(test["stamped_line"])
            test = subset(test, have)
            state = tuple(value[have] for value in state)
            line = test["stamped_line"]
        else:
            line = test["line"]
        if not len(line):
            continue
        for name, (grid, mass) in candidates(market, test, line, params, state, served).items():
            scores.setdefault(name, []).append(score(market, grid, mass, line, test["y"]))
        games.append({**test, "used_line": line})
        fitted[season] = {k: v for k, v in params.items() if k != "z"}
    joined = {key: np.concatenate([g[key] for g in games]) for key in games[0]}
    stacked = {
        name: {metric: np.concatenate([part[metric] for part in parts]) for metric in METRICS}
        for name, parts in scores.items()
    }
    return joined, stacked, fitted


def summarize(
    games: dict[str, np.ndarray], scores: dict[str, dict[str, np.ndarray]], mask: np.ndarray
) -> dict[str, Any]:
    dates = games["date"][mask]
    out: dict[str, Any] = {}
    for name, values in scores.items():
        entry: dict[str, Any] = {"n": int(mask.sum())}
        for metric in METRICS:
            entry[metric] = float(np.nanmean(values[metric][mask]))
        if name != "C1":
            for metric in PAIRED:
                difference = values[metric][mask] - scores["C1"][metric][mask]
                entry[f"d_{metric}"] = core.date_bootstrap(difference, dates)
        out[name] = entry
    return out


# --------------------------------------------------------------------------- descriptive
def spread_row(table: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, float | int]:
    residual = table["y"][mask] - table["line"][mask]
    return {
        "n": int(mask.sum()),
        "dates": len(np.unique(table["date"][mask])),
        "rmse": core.rms(residual),
        "bias_line_minus_actual": float(-residual.mean()),
    }


def phase_tables(table: dict[str, np.ndarray], seasons: tuple[int, ...]) -> dict[str, Any]:
    inside = np.isin(table["season"], seasons)
    month = np.array([d[5:7] for d in table["date"]])
    residual = table["y"] - table["line"]
    z = np.full(len(residual), np.nan)
    for season in seasons:
        mask = table["season"] == season
        z[mask] = residual[mask] / core.rms(residual[mask])
    regular = inside & ~table["post"]
    out: dict[str, Any] = {
        "by_phase": {
            p: spread_row(table, inside & (table["phase"] == p)) for p in ("early", "mid", "late", "post")
        },
        "by_month_regular": {
            m: spread_row(table, regular & (month == m)) for m in sorted(set(month[regular]))
        },
    }
    pairs = {
        "late_over_early": (table["phase"] == "early", table["phase"] == "late"),
        "mid_over_early": (table["phase"] == "early", table["phase"] == "mid"),
        "february_over_november": (~table["post"] & (month == "11"), ~table["post"] & (month == "02")),
        "post_over_regular": (~table["post"], table["post"]),
    }
    for name, (first, second) in pairs.items():
        a, b = first & inside, second & inside
        out[name] = {
            "season_standardised": core.rms_ratio_bootstrap(z[a], z[b], table["date"][a], table["date"][b]),
            "raw": core.rms_ratio_bootstrap(residual[a], residual[b], table["date"][a], table["date"][b]),
        }
    ratios = {}
    for season in seasons:
        own = ~table["post"] & (table["season"] == season)
        november, february = own & (month == "11"), own & (month == "02")
        if november.sum() >= 50 and february.sum() >= 50:
            ratios[season] = core.rms(residual[february]) / core.rms(residual[november])
    out["february_over_november_by_season"] = ratios
    return out


def season_table(table: dict[str, np.ndarray], seasons: tuple[int, ...]) -> dict[int, Any]:
    out = {}
    for season in seasons:
        mask = table["season"] == season
        residual = table["y"][mask] - table["line"][mask]
        z = residual / core.rms(residual)
        out[season] = {
            **spread_row(table, mask),
            "skew": float(stats.skew(z)),
            "excess_kurtosis": float(stats.kurtosis(z)),
        }
    return out


def shape_summary(table: dict[str, np.ndarray], seasons: tuple[int, ...]) -> dict[str, float]:
    residual = table["y"] - table["line"]
    z = np.concatenate(
        [residual[table["season"] == s] / core.rms(residual[table["season"] == s]) for s in seasons]
    )
    return {
        "skew": float(stats.skew(z)),
        "excess_kurtosis": float(stats.kurtosis(z)),
        "share_abs_z_under_0.674": float(np.mean(np.abs(z) < 0.6745)),
        "share_abs_z_under_1.282": float(np.mean(np.abs(z) < 1.2816)),
        "outcomes_equal_zero": int(np.sum(table["y"][np.isin(table["season"], seasons)] == 0)),
    }


def early_level(table: dict[str, np.ndarray], seasons: tuple[int, ...], first: int = 85) -> dict[str, Any]:
    """Closing line minus actual over each season's first ``first`` regular games against the rest."""
    rows = {}
    for season in seasons:
        mask = (table["season"] == season) & ~table["post"]
        gap = (table["line"] - table["y"])[mask]  # tables are in date order
        rows[season] = {"first": float(gap[:first].mean()), "rest": float(gap[first:].mean())}
    a = np.array([r["first"] for r in rows.values()])
    b = np.array([r["rest"] for r in rows.values()])
    return {
        "by_season": rows,
        "sd_of_first": float(a.std(ddof=1)),
        "slope_rest_on_first": float(np.polyfit(a, b, 1)[0]),
        "corr": float(np.corrcoef(a, b)[0, 1]),
        "seasons_with_abs_first_at_least_3.86": int(np.sum(np.abs(a) >= 3.86)),
    }


def mapping_check(table: dict[str, np.ndarray]) -> dict[str, Any]:
    have = np.isin(table["season"], STAMPED) & ~np.isnan(table["stamped_line"])
    line, mean, y = table["stamped_line"][have], table["stamped_mean"][have], table["y"][have]
    dates, seasons = table["date"][have], table["season"][have]
    return {
        "n": int(have.sum()),
        "anchor_mean_minus_quoted_line": core.date_bootstrap(mean - line, dates),
        "abs_shift_mean": float(np.abs(mean - line).mean()),
        "quoted_line_minus_actual": core.date_bootstrap(line - y, dates),
        "anchor_mean_minus_actual": core.date_bootstrap(mean - y, dates),
        "squared_error_anchor_minus_quoted": core.date_bootstrap((mean - y) ** 2 - (line - y) ** 2, dates),
        "shift_by_season": {int(s): float((mean - line)[seasons == s].mean()) for s in np.unique(seasons)},
        "coverage_by_season": {int(s): int((seasons == s).sum()) for s in np.unique(seasons)},
        "age_hours_median": float(np.median(table["stamped_age"][have])),
        "age_hours_p95": float(np.quantile(table["stamped_age"][have], 0.95)),
        "corr_with_close": float(np.corrcoef(line, table["line"][have])[0, 1]),
        "mean_abs_gap_to_close": float(np.abs(line - table["line"][have]).mean()),
    }


# --------------------------------------------------------------------------- runs
def development(tables: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for market, table in tables.items():
        games, scores, fitted = walk_forward(table, market, DEV, stamped=False)
        everything = np.ones(len(games["y"]), bool)
        windows = {
            "dev": everything,
            "dev_postseason": games["post"],
            "dev_without_flagged": ~games["flag"],
            "dev_2023_2025": games["season"] >= 2023,
        }
        block: dict[str, Any] = {name: summarize(games, scores, mask) for name, mask in windows.items()}
        block["flagged_games"] = int(games["flag"].sum())
        block["log_loss_difference_by_season"] = {
            name: {
                int(s): float((v["log_loss"] - scores["C1"]["log_loss"])[games["season"] == s].mean())
                for s in DEV
            }
            for name, v in scores.items()
            if name != "C1"
        }
        stamped_games, stamped_scores, _ = walk_forward(table, market, STAMPED, stamped=True)
        block["stamped_2017_2023"] = summarize(
            stamped_games, stamped_scores, np.ones(len(stamped_games["y"]), bool)
        )
        close_games, close_scores, _ = walk_forward(table, market, STAMPED, stamped=False)
        both = ~np.isnan(close_games["stamped_line"])
        block["close_same_games_2017_2023"] = summarize(close_games, close_scores, both)
        block["fitted"] = fitted
        block["phase"] = phase_tables(table, DEV)
        block["seasons"] = season_table(table, DEV)
        block["shape"] = shape_summary(table, DEV)
        block["mapping_stamped"] = mapping_check(table)
        if market == "total":
            block["early_season_level"] = early_level(table, tuple(range(2008, 2026)))
        out[market] = block
    return out


def held(tables: dict[str, dict[str, np.ndarray]], dev: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for market, table in tables.items():
        games, scores, fitted = walk_forward(table, market, (HELD,), stamped=False)
        everything = np.ones(len(games["y"]), bool)
        recent = games["date"] >= SERVED_OOS_FROM
        windows = {
            "held": everything,
            "held_postseason": games["post"],
            "held_without_flagged": ~games["flag"],
            "held_from_2025_11_03": recent,
            "held_from_2025_11_03_without_flagged": recent & ~games["flag"],
        }
        block: dict[str, Any] = {name: summarize(games, scores, mask) for name, mask in windows.items()}
        block["flagged_games"] = int(games["flag"].sum())
        for label, mask in (
            ("served_minus_c1_from_2025_11_03", recent),
            ("served_minus_c1_from_2025_11_03_without_flagged", recent & ~games["flag"]),
        ):
            block[label] = {
                metric: core.date_bootstrap(
                    (scores["C0"][metric] - scores["C1"][metric])[mask], games["date"][mask]
                )
                for metric in PAIRED
            }
        block["against_served_from_2025_11_03"] = {
            name: core.date_bootstrap(
                (v["log_loss"] - scores["C0"]["log_loss"])[recent], games["date"][recent]
            )
            for name, v in scores.items()
            if name != "C0"
        }
        block["verdicts"] = {
            name: core.verdict(
                dev[market]["dev"][name]["d_log_loss"],
                block["held"][name]["d_log_loss"],
                dev[market]["dev"][name]["d_crps"]["mean"],
                block["held"][name]["d_crps"]["mean"],
            )
            for name in scores
            if name not in ("C0", "C1", "PO")
        }
        post = dev[market]["dev_postseason"]["PO"]["d_log_loss"]
        block["verdicts"]["PO"] = "development only" if post["hi95"] < 0.0 else "not supported"
        block["fitted"] = fitted
        block["phase"] = phase_tables(table, (HELD,))
        block["seasons"] = season_table(table, (HELD,))
        block["shape"] = shape_summary(table, (HELD,))
        month = np.array([d[:7] for d in table["date"]])
        block["reference_months"] = {
            "2025-11": spread_row(table, (month == "2025-11") & ~table["post"]),
            "2025-11_from_11-03": spread_row(
                table, (month == "2025-11") & (table["date"] >= SERVED_OOS_FROM) & ~table["post"]
            ),
            "2026-02_to_02-22": spread_row(table, (month == "2026-02") & (table["date"] <= "2026-02-22")),
            "2026-02": spread_row(table, (month == "2026-02") & ~table["post"]),
        }
        if market == "total":
            block["early_season_level"] = early_level(table, (HELD - 1, HELD))["by_season"][HELD]
        out[market] = block
    return out


def write_csv(path: Path, results: dict[str, Any]) -> None:
    header = ["market", "window", "candidate", "n", *METRICS]
    for metric in PAIRED:
        header += [f"d_{metric}", f"d_{metric}_lo95", f"d_{metric}_hi95"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for market, block in results.items():
            for window, entries in block.items():
                if not (isinstance(entries, dict) and "log_loss" in entries.get("C1", {})):
                    continue
                for name, entry in entries.items():
                    row = [market, window, name, entry["n"], *(round(entry[m], 6) for m in METRICS)]
                    for metric in PAIRED:
                        d = entry.get(f"d_{metric}")
                        row += (
                            ["", "", ""] if d is None else [round(d[k], 6) for k in ("mean", "lo95", "hi95")]
                        )
                    writer.writerow(row)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def dump(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")


def canonical(results: Any) -> str:
    """Order-free text of a results block after a JSON round trip."""
    return json.dumps(json.loads(json.dumps(results, default=float)), sort_keys=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dev", "final"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    lower_priority()
    final = args.stage == "final"
    log = OUT / "read_log.jsonl"
    if final and not args.dry_run and log.exists():
        raise SystemExit("the held season has been read; see read_log.jsonl")
    # resolved: a relative --out naming the results folder would overwrite them with fake outcomes
    if args.dry_run and args.out.resolve() == OUT.resolve():
        raise SystemExit("--dry-run needs --out outside the results folder")
    games, meta = load_games(include_held=final, fake_held=args.dry_run)
    add_espn(games)
    tables = {market: market_table(games, market) for market in MARKETS}
    meta["inputs"] = {p.name: digest(p) for p in (KAGGLE, SCOREBOARD, ESPN)}
    args.out.mkdir(parents=True, exist_ok=True)
    dev = development(tables)
    if not final:
        dump(args.out / "dev.json", {"meta": meta, "results": dev})
        write_csv(args.out / "dev_metrics.csv", dev)
        print("development written", meta["games"], "games to", meta["latest_date"])
        return
    committed = json.loads((OUT / "dev.json").read_text(encoding="utf-8"))["results"]
    if canonical(dev) != canonical(committed):
        raise SystemExit("development rerun differs from dev.json; the held season is not scored")
    print("development rerun equals dev.json")
    if not args.dry_run:
        entry = {"stage": "final", "pin_sha256": digest(OUT / "PIN.md"), "inputs": meta["inputs"]}
        entry["code_sha256"] = {n: digest(Path(__file__).with_name(n)) for n in ("core.py", "study.py")}
        with log.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry) + "\n")
    results = held(tables, dev)
    dump(args.out / "final.json", {"meta": meta, "results": results})
    write_csv(args.out / "final_metrics.csv", results)
    print("held season written", meta["games"], "games to", meta["latest_date"])


if __name__ == "__main__":
    main()
