"""Outcome-free base tables for the NBA improvement lab (quick-261127-3kr T1). RESEARCH ONLY.

Every subcommand writes under data/research/nba_lab_261127/ (gitignored) and is resumable; no table
written here carries a target-game score. Replays run with end_date 2026-07-01 over a replay root
that holds only season_year <= 2026 games (operator hard rule 2026-11-27).

    python build_base.py roots                    # replay/prod roots, cohort (lines, no scores), split
    python build_base.py wiring                   # prod-history replay of 3 cached dates vs harness cache
    python build_base.py parity --variant deep    # overlap replay (2024-01-29..2026-02-22) vs cache
    python build_base.py replay --season 2018 --variant deep
    python build_base.py lrv5 --root deep|prod
    python build_base.py parse --season 2018      # team-game / player-game aggregates (allowlisted keys)
    python build_base.py assemble                 # parquet tables + outputs/nba/lab_261127/base_manifest.json

Do not run heavy replays between 00:20 and 01:20 ET (scheduled-run blackout).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_common as lc

from model_prediction.domain import EASTERN

REPO = lc.REPO
DATA = REPO / "data"
V10 = DATA / "research" / "nba_v10"
LAB = DATA / "research" / "nba_lab_261127"
BASE = LAB / "base"
OUT = REPO / "outputs" / "nba" / "lab_261127"
SCOREBOARD = V10 / "games" / "scoreboard_index.jsonl"
ARCHIVE = V10 / "closing_lines" / "nba_closing_lines_2007_2026.jsonl"
ESPN_LINES = V10 / "espn_odds" / "espn_lines.jsonl"
HARNESS = V10 / "harness"
RESEARCH_BOX = V10 / "games" / "espn_boxscores"
RESEARCH_PLAYS = V10 / "games" / "espn_plays"
LIVE_BOX = DATA / "availability" / "nba" / "espn_boxscores"
PROD_GAMES = DATA / "processed" / "nba" / "games.jsonl"
V92_ARTIFACT = REPO / "config" / "models" / "nba-total-margin-v9.2.json"
LR5_ARTIFACT = REPO / "config" / "models" / "nba-elo-trend-lr-v5.json"

COHORT_SEASONS = range(2018, 2027)  # 2017-18 .. 2025-26
BURN_IN_SEASON = 2017
REPLAY_END = lc.OUTCOME_DATE_CUTOFF_ET
OVERLAP_START, OVERLAP_END = "2024-01-29", "2026-02-22"
ENGINES = ("v9", "v91_spread_final", "v91_total_final")
GAMES_KEYS = (
    "away_score",
    "away_team",
    "away_team_id",
    "competition_type",
    "event_id",
    "event_start_utc",
    "home_score",
    "home_team",
    "home_team_id",
    "league",
    "season_type",
    "season_year",
    "status",
)
ALLOWED_SUMMARY_KEYS = ("boxscore", "plays", "header", "gameInfo")

# Parity tolerances (pinned in rule_baseline before any outcome join).
PARITY_TOL = {
    "model_margin": (0.25, 1.0),
    "model_total": (0.5, 2.0),
    "p_away_cover": (0.01, 0.04),
    "p_over": (0.01, 0.04),
}
LR5_PARITY_TOL_MEDIAN = 0.01


def log(msg: str) -> None:
    LAB.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now(EASTERN):%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with (LAB / "build.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def blackout_guard() -> None:
    now = datetime.now(EASTERN)
    if 20 <= now.hour * 60 + now.minute <= 80:
        raise SystemExit(f"refusing heavy work at {now:%H:%M} ET (00:20-01:20 blackout)")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            n += 1
    tmp.replace(path)
    return n


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prior_season_ok(rec: Mapping[str, Any]) -> bool:
    try:
        lc.assert_prior_season(rec)
    except lc.CurrentSeasonOutcomeError:
        return False
    return True


# ------------------------------------------------------------------ roots, cohort, split


def scoreboard_prior() -> list[dict[str, Any]]:
    """Scoreboard records that pass the guard (season_year <= 2026 and ET date before the cutoff)."""
    return [r for r in lc.load_jsonl(SCOREBOARD) if r.get("status") == "completed" and prior_season_ok(r)]


def replay_root_rows(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Production games.jsonl row schema; every season_year >= 2027 row is dropped."""
    out = []
    for rec in records:
        season = rec.get("season_year")
        if season is None or int(season) >= lc.BANNED_SEASON_YEAR_MIN or not prior_season_ok(rec):
            continue
        out.append({k: rec[k] for k in GAMES_KEYS if k in rec})
    return out


def is_cohort_game(rec: Mapping[str, Any]) -> bool:
    return (
        rec.get("season_type") == "regular-season"
        and int(rec["season_year"]) in COHORT_SEASONS
        and int(rec["home_team_id"]) <= 30
        and int(rec["away_team_id"]) <= 30
    )


def load_archive_lines() -> dict[str, dict[str, Any]]:
    """Archive closing lines in the harness convention; scores are dropped at load."""
    out: dict[str, dict[str, Any]] = {}
    for row in lc.load_jsonl(ARCHIVE):
        if row.get("home_spread") is None or row.get("total_line") is None:
            continue
        out[str(row["event_id"])] = {
            "line_margin": lc.to_home_margin_line(row["home_spread"], "archive_home_spread"),
            "line_total": float(row["total_line"]),
            "ml_devig_home_archive": row.get("ml_devig_prob_home"),
        }
    return out


def load_espn_close() -> dict[str, dict[str, Any]]:
    """ESPN book-median close (prices as probabilities); fetch-time fields are not read."""
    out: dict[str, dict[str, Any]] = {}
    for row in lc.load_jsonl(ESPN_LINES):
        sel = row.get("selected") or {}
        out[str(row["event_id"])] = {
            "espn_line_margin": None
            if sel.get("close_home_spread") is None
            else lc.to_home_margin_line(sel["close_home_spread"], "espn_home_spread"),
            "espn_line_total": sel.get("close_total"),
            "ml_devig_home_espn": sel.get("close_ml_devig_home"),
            "espn_n_books": sel.get("n_books"),
        }
    return out


def cmd_roots() -> None:
    sb = scoreboard_prior()
    n = write_jsonl(LAB / "replay_root" / "processed" / "nba" / "games.jsonl", replay_root_rows(sb))
    log(f"replay root: {n} games (season_year <= 2026)")
    prod = replay_root_rows(lc.load_jsonl(PROD_GAMES))
    n = write_jsonl(LAB / "prod_root" / "processed" / "nba" / "games.jsonl", prod)
    log(f"prod root: {n} games (production games.jsonl filtered to season_year <= 2026)")
    lines, espn = load_archive_lines(), load_espn_close()
    cohort = []
    for rec in sb:
        if not is_cohort_game(rec):
            continue
        line = lines.get(str(rec["event_id"]))
        if line is None:
            continue
        e = espn.get(str(rec["event_id"]), {})
        ml = line["ml_devig_home_archive"]
        ml_src = "archive"
        if ml is None and e.get("ml_devig_home_espn") is not None:
            ml, ml_src = e["ml_devig_home_espn"], "espn_book_median"
        cohort.append(
            {
                "event_id": str(rec["event_id"]),
                "season_year": int(rec["season_year"]),
                "et_date": lc.et_date_of(rec["event_start_utc"]),
                "event_start_utc": rec["event_start_utc"],
                "competition_type": rec.get("competition_type"),
                "home": rec["home_team"],
                "away": rec["away_team"],
                "home_team_id": str(rec["home_team_id"]),
                "away_team_id": str(rec["away_team_id"]),
                "line_margin": line["line_margin"],
                "line_total": line["line_total"],
                "ml_close_devig_home": ml,
                "ml_close_source": ml_src if ml is not None else None,
                "espn_line_margin": e.get("espn_line_margin"),
                "espn_line_total": e.get("espn_line_total"),
            }
        )
    cohort.sort(key=lambda r: (r["et_date"], r["event_id"]))
    write_jsonl(BASE / "cohort.jsonl", cohort)
    from model_prediction.nba_replay_harness import split_boundaries

    val_start, holdout_start = split_boundaries([r["et_date"] for r in cohort], holdout_cap="9999-12-31")
    split = {
        "method": "validation.chronological_split semantics on complete ET dates (0.60 / 0.20 / 0.20)",
        "n_dates": len({r["et_date"] for r in cohort}),
        "validation_start": val_start,
        "holdout_start": holdout_start,
        "last_date": cohort[-1]["et_date"],
        "first_date": cohort[0]["et_date"],
    }
    write_json(BASE / "split.json", split)
    per = Counter(r["season_year"] for r in cohort)
    log(f"cohort {len(cohort)} games {dict(sorted(per.items()))}; split {split}")


def load_cohort() -> list[dict[str, Any]]:
    return lc.load_jsonl(BASE / "cohort.jsonl")


# ------------------------------------------------------------------ replays


def _engines() -> dict[str, Any]:
    from model_prediction.nba_v10_engines import engine_registry

    registry = engine_registry(REPO)
    return {name: registry[name] for name in ENGINES}


def v92_shrink(p_over: float | None, slope: float) -> float | None:
    if p_over is None:
        return None
    p = min(max(float(p_over), 1e-9), 1 - 1e-9)
    z = slope * math.log(p / (1 - p))
    return round(1.0 / (1.0 + math.exp(-z)), 6)


def v92_slope() -> float:
    return float(json.loads(V92_ARTIFACT.read_text(encoding="utf-8"))["probability_logit_slope"])


SERVED_FIELDS = (
    "model_margin",
    "margin_sd",
    "model_total",
    "total_sd",
    "p_away_cover",
    "p_over",
    "p_home_ml",
    "history_n",
)
PREFIX = {"v9": "v9", "v91_spread_final": "v91s", "v91_total_final": "v91t"}


def served_row(engine_rows: Mapping[str, Mapping[str, Any]], slope: float) -> dict[str, Any]:
    """Column whitelist from harness rows: never copies home_score / away_score."""
    first = next(iter(engine_rows.values()))
    out: dict[str, Any] = {
        "event_id": str(first["event_id"]),
        "season_year": int(first["season_year"]),
        "et_date": first["date"],
        "season_type": first["season_type"],
        "home": first["home"],
        "away": first["away"],
        "line_margin": first["line_margin"],
        "line_total": first["line_total"],
    }
    for name, row in engine_rows.items():
        for key in SERVED_FIELDS:
            out[f"{PREFIX[name]}_{key}"] = row.get(key)
        basis = row.get("basis") or {}
        out[f"{PREFIX[name]}_est_possessions"] = basis.get("est_possessions")
    out["v92_p_over"] = v92_shrink(out.get("v91t_p_over"), slope)
    return out


def run_replay(root: Path, lines: Mapping[str, Any], label: str) -> list[dict[str, Any]]:
    from model_prediction.features.base import FeatureStore
    from model_prediction.nba_replay_harness import replay

    store = FeatureStore(root)
    t0 = time.time()
    rows = replay(
        store, list(_engines().values()), lines, end_date=REPLAY_END, progress=lambda d: log(f"{label} {d}")
    )
    log(f"{label}: replayed {len(lines)} priced games in {time.time() - t0:.0f}s")
    slope = v92_slope()
    by_event: dict[str, dict[str, Any]] = defaultdict(dict)
    for name, engine_rows in rows.items():
        for row in engine_rows:
            by_event[str(row["event_id"])][name] = row
    out = [served_row(v, slope) for v in by_event.values() if len(v) == len(ENGINES)]
    for row in out:
        lc.assert_prior_season(row)
    return sorted(out, key=lambda r: (r["et_date"], r["event_id"]))


def lines_for(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    from model_prediction.nba_replay_harness import ClosingLine

    return {
        str(e["event_id"]): ClosingLine(str(e["event_id"]), float(e["line_margin"]), float(e["line_total"]))
        for e in events
    }


def window_root(season: int) -> Path:
    """Production-like history window: games with season_year in [season - 2, season]."""
    root = LAB / "replay_root_window" / f"S{season}"
    path = root / "processed" / "nba" / "games.jsonl"
    if not path.exists():
        rows = [
            r
            for r in lc.load_jsonl(LAB / "replay_root" / "processed" / "nba" / "games.jsonl")
            if season - 2 <= int(r["season_year"]) <= season
        ]
        write_jsonl(path, rows)
    return root


def overlap_events() -> list[dict[str, Any]]:
    """Cached harness overlap ids (incl. play-in / playoffs) with archive lines in harness convention."""
    archive = load_archive_lines()
    cached = lc.load_jsonl(HARNESS / "v9.jsonl")
    out = []
    for row in cached:
        line = archive.get(str(row["event_id"]))
        if line is None:
            continue
        out.append(
            {
                "event_id": str(row["event_id"]),
                "season_year": int(row["season_year"]),
                "line_margin": line["line_margin"],
                "line_total": line["line_total"],
            }
        )
    return out


def _abs_diffs(pairs: Sequence[tuple[float, float]]) -> dict[str, Any]:
    diffs = sorted(abs(a - b) for a, b in pairs if a is not None and b is not None)
    if not diffs:
        return {"n": 0}
    p95 = diffs[min(len(diffs) - 1, math.ceil(0.95 * len(diffs)) - 1)]
    return {"n": len(diffs), "median": statistics.median(diffs), "p95": p95, "max": diffs[-1]}


def compare_to_cache(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Model numbers only (no score field is read from the cache)."""
    v9 = {str(r["event_id"]): r for r in lc.load_jsonl(HARNESS / "v9.jsonl")}
    tot = {str(r["event_id"]): r for r in lc.load_jsonl(HARNESS / "v91_total_final.jsonl")}
    mine = {r["event_id"]: r for r in rows}
    common = sorted(set(mine) & set(v9) & set(tot))
    line_m = [e for e in common if mine[e]["line_margin"] != v9[e]["line_margin"]]
    line_t = [e for e in common if mine[e]["line_total"] != tot[e]["line_total"]]
    exact_m = [e for e in common if e not in line_m]
    exact_t = [e for e in common if e not in line_t]
    metrics = {
        "model_margin": _abs_diffs([(mine[e]["v9_model_margin"], v9[e]["model_margin"]) for e in common]),
        "p_away_cover": _abs_diffs([(mine[e]["v9_p_away_cover"], v9[e]["p_away_cover"]) for e in exact_m]),
        "model_total": _abs_diffs([(mine[e]["v91t_model_total"], tot[e]["model_total"]) for e in common]),
        "p_over": _abs_diffs([(mine[e]["v91t_p_over"], tot[e]["p_over"]) for e in exact_t]),
    }
    verdicts = {
        k: bool(m.get("n")) and m["median"] <= PARITY_TOL[k][0] and m["p95"] <= PARITY_TOL[k][1]
        for k, m in metrics.items()
    }
    return {
        "n_cache": len(v9),
        "n_compared": len(common),
        "line_margin_mismatch_ids": line_m,
        "line_total_mismatch_ids": line_t,
        "metrics": metrics,
        "tolerances": {k: {"median": v[0], "p95": v[1]} for k, v in PARITY_TOL.items()},
        "verdicts": verdicts,
        "pass": all(verdicts.values()),
    }


def cmd_wiring() -> None:
    """Prod-history replay of 3 cached dates must reproduce the cache (separates wiring from depth)."""
    blackout_guard()
    events = overlap_events()
    days = ("2024-02-05", "2025-01-15", "2026-02-10")
    cached = {str(r["event_id"]): r["date"] for r in lc.load_jsonl(HARNESS / "v9.jsonl")}
    pick = [e for e in events if cached.get(e["event_id"]) in days]
    rows = run_replay(LAB / "prod_root", lines_for(pick), "wiring")
    result = compare_to_cache(rows)
    # The served v9.2 engine must equal the manual logit shrink of the v9.1 total P(over).
    from model_prediction.features.base import FeatureStore
    from model_prediction.models.basketball import UpcomingGame
    from model_prediction.models.nba_v91 import NBATotalModelV92

    v92 = NBATotalModelV92.from_artifact(json.loads(V92_ARTIFACT.read_text(encoding="utf-8")))
    store = FeatureStore(LAB / "prod_root")
    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_day[r["et_date"]].append(r)
    games = {g.event_id: g for g in store.load_games("nba")}
    shrink_diffs = []
    for day, day_rows in by_day.items():
        up = [
            UpcomingGame(
                event_id=r["event_id"],
                event_start_utc=games[r["event_id"]].event_start_utc,
                away_team=r["away"],
                home_team=r["home"],
                spread_away_line=r["line_margin"],
                total_line=r["line_total"],
            )
            for r in day_rows
        ]
        preds = {
            p.event_id: p
            for p in v92.predict_totals(
                store.games_before("nba", day), up, {r["event_id"]: r["season_type"] for r in day_rows}
            )
        }
        for r in day_rows:
            shrink_diffs.append(abs(preds[r["event_id"]].probabilities["over"] - r["v92_p_over"]))
    result["v92_engine_vs_manual_shrink_max_abs"] = max(shrink_diffs) if shrink_diffs else None
    result["days"] = list(days)
    write_json(BASE / "wiring.json", result)
    log(
        f"wiring: {json.dumps({k: result[k] for k in ('n_compared', 'pass', 'verdicts')})} "
        f"v92 max diff {result['v92_engine_vs_manual_shrink_max_abs']}"
    )


def cmd_parity(variant: str) -> None:
    blackout_guard()
    events = overlap_events()
    if variant == "deep":
        rows = run_replay(LAB / "replay_root", lines_for(events), "parity-deep")
    else:
        rows = []
        for season in sorted({e["season_year"] for e in events}):
            sel = [e for e in events if e["season_year"] == season]
            rows += run_replay(window_root(season), lines_for(sel), f"parity-window-{season}")
    write_jsonl(BASE / f"parity_{variant}_rows.jsonl", rows)
    result = compare_to_cache(rows)
    result["variant"] = variant
    write_json(BASE / f"parity_{variant}.json", result)
    log(f"parity {variant}: pass={result['pass']} {json.dumps(result['metrics'])}")


def cmd_replay(season: int, variant: str) -> None:
    blackout_guard()
    events = [e for e in load_cohort() if e["season_year"] == season]
    root = LAB / "replay_root" if variant == "deep" else window_root(season)
    rows = run_replay(root, lines_for(events), f"replay-{variant}-{season}")
    n = write_jsonl(BASE / f"served_{variant}_{season}.jsonl", rows)
    log(f"served {variant} {season}: {n} rows of {len(events)} cohort games")


PROD_TAIL = ("2026-02-23", "2026-04-12")


def cmd_prod_table() -> None:
    """Fallback-branch served table: cached production-root rows + one prod-root replay of the 2026 tail.

    Cached rows keep their own lines (the probabilities were priced at them); the archive line is
    carried alongside. Scores are never copied (served_row whitelist).
    """
    blackout_guard()
    caches = {
        name: {str(r["event_id"]): r for r in lc.load_jsonl(HARNESS / f"{name}.jsonl")} for name in ENGINES
    }
    slope = v92_slope()
    rows = [
        served_row({n: caches[n][e] for n in ENGINES}, slope)
        for e in caches["v9"]
        if all(e in caches[n] for n in ENGINES)
    ]
    for r in rows:
        r["prod_source"] = "cached_harness"
    tail = [e for e in load_cohort() if PROD_TAIL[0] <= e["et_date"] <= PROD_TAIL[1]]
    extra = run_replay(LAB / "prod_root", lines_for(tail), "prod-tail")
    for r in extra:
        r["prod_source"] = "prod_root_replay_2026_tail"
    archive = load_archive_lines()
    lr5 = {r["event_id"]: r for r in lc.load_jsonl(BASE / "lrv5_prod.jsonl")}
    cohort = {c["event_id"]: c for c in load_cohort()}
    out = []
    for r in rows + extra:
        a = archive.get(r["event_id"], {})
        r["archive_line_margin"], r["archive_line_total"] = a.get("line_margin"), a.get("line_total")
        c = cohort.get(r["event_id"], {})
        r["in_cohort"] = r["event_id"] in cohort
        r["ml_close_devig_home"] = c.get("ml_close_devig_home")
        r["event_start_utc"] = c.get("event_start_utc")
        r["lr5_p_home"] = lr5.get(r["event_id"], {}).get("lr5_p_home")
        lc.assert_prior_season(r)
        out.append(r)
    out.sort(key=lambda r: (r["et_date"], r["event_id"]))
    n = write_jsonl(BASE / "served_prod_rows.jsonl", out)
    log(f"prod table: {n} rows ({len(rows)} cached + {len(extra)} tail replay)")


def cmd_lrv5(root_name: str) -> None:
    blackout_guard()
    from model_prediction.features.base import FeatureStore
    from model_prediction.validation import build_walk_forward_rows

    art = json.loads(LR5_ARTIFACT.read_text(encoding="utf-8"))["market_models"]["moneyline"]
    root = LAB / ("replay_root" if root_name == "deep" else "prod_root")
    t0 = time.time()
    rows = build_walk_forward_rows(FeatureStore(root), "nba", minimum_history_games=200, end_date=REPLAY_END)
    log(f"lrv5 {root_name}: {len(rows)} walk-forward rows in {time.time() - t0:.0f}s")
    out = []
    for r in rows:
        z = art["intercept"] + sum(
            c * float(getattr(r, f)) for c, f in zip(art["coefficients"], art["feature_names"], strict=True)
        )
        # Whitelist: ValidationRow.outcome (the home result) is never copied.
        out.append(
            {
                "event_id": str(r.event_id),
                "et_date": r.date,
                "lr5_p_home": 1.0 / (1.0 + math.exp(-z)),
                "lr5_elo_probability": float(r.elo_probability),
                "lr5_trend_gap": float(r.trend_gap),
                "lr5_defensive_trend_gap": float(r.defensive_trend_gap),
            }
        )
    for row in out:
        lc.assert_prior_season(row)
    write_jsonl(BASE / f"lrv5_{root_name}.jsonl", out)


# ------------------------------------------------------------------ box / play-by-play parsing


def allowlisted(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Only boxscore / plays / header / gameInfo survive; fetch-time keys (standings, odds...) are dropped."""
    return {k: payload[k] for k in ALLOWED_SUMMARY_KEYS if k in payload}


_DIST = re.compile(r"(\d+)-foot")
_RIM_WORDS = ("layup", "dunk", "tip shot", "tip-in", "alley oop", "putback", "finger roll")


def clock_seconds(display: Any) -> float:
    text = str(display or "0")
    if ":" in text:
        minutes, seconds = text.split(":", 1)
        return int(minutes) * 60 + float(seconds)
    try:
        return float(text)
    except ValueError:
        return 0.0


def shot_zone(play: Mapping[str, Any]) -> tuple[str, str]:
    """(zone, method): zone rim / mid / three; method text_distance / keyword / coordinate / unknown."""
    text = str(play.get("text") or "").lower()
    if play.get("pointsAttempted") == 3 or "three point" in text:
        return "three", "text"
    match = _DIST.search(text)
    if match:
        return ("rim" if int(match.group(1)) <= 4 else "mid"), "text_distance"
    if any(word in text for word in _RIM_WORDS):
        return "rim", "keyword"
    coord = play.get("coordinate") or {}
    x, y = coord.get("x"), coord.get("y")
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and 0 <= x <= 50 and 0 <= y <= 47:
        return ("rim" if math.hypot(x - 25, y) <= 4 else "mid"), "coordinate"
    return "mid", "unknown"


def _split_made(value: str) -> tuple[float, float]:
    made, att = str(value).split("-", 1)
    return float(made), float(att)


def team_box(team_entry: Mapping[str, Any]) -> dict[str, float]:
    stats = {s.get("name"): s.get("displayValue") for s in team_entry.get("statistics") or []}
    fgm, fga = _split_made(stats["fieldGoalsMade-fieldGoalsAttempted"])
    fg3m, fg3a = _split_made(stats["threePointFieldGoalsMade-threePointFieldGoalsAttempted"])
    ftm, fta = _split_made(stats["freeThrowsMade-freeThrowsAttempted"])

    def num(key: str, default: float = 0.0) -> float:
        try:
            return float(stats[key])
        except (KeyError, TypeError, ValueError):
            return default

    tov = num("totalTurnovers", num("turnovers") + num("teamTurnovers"))
    return {
        "fgm": fgm,
        "fga": fga,
        "fg3m": fg3m,
        "fg3a": fg3a,
        "ftm": ftm,
        "fta": fta,
        "orb": num("offensiveRebounds"),
        "drb": num("defensiveRebounds"),
        "ast": num("assists"),
        "stl": num("steals"),
        "blk": num("blocks"),
        "tov": tov,
        "pf": num("fouls"),
        "pts": 2 * fgm + fg3m + ftm,
    }


def pbp_aggregates(
    plays: Sequence[Mapping[str, Any]], home_id: str, away_id: str
) -> dict[str, dict[str, float]]:
    agg: dict[str, defaultdict[str, float]] = {home_id: defaultdict(float), away_id: defaultdict(float)}
    methods: Counter[str] = Counter()
    prev_home = prev_away = 0
    for play in plays:
        team = str((play.get("team") or {}).get("id") or "")
        period = int((play.get("period") or {}).get("number") or 0)
        secs = clock_seconds((play.get("clock") or {}).get("displayValue"))
        diff = prev_home - prev_away
        garbage = lc.is_garbage_time(period, secs, diff)
        clutch = lc.is_clutch(period, secs, diff)
        text = str(play.get("text") or "").lower()
        type_text = str((play.get("type") or {}).get("text") or "").lower()
        if team in agg:
            c = agg[team]
            value = float(play.get("scoreValue") or 0) if play.get("scoringPlay") else 0.0
            is_ft = "free throw" in text or "free throw" in type_text
            is_fga = bool(play.get("shootingPlay")) and not is_ft
            if is_fga:
                zone, method = shot_zone(play)
                methods[method] += 1
                c[f"{zone}_fga"] += 1
                if play.get("scoringPlay"):
                    c[f"{zone}_fgm"] += 1
            if not garbage:
                c["ng_pts"] += value
                c["ng_fga"] += int(is_fga)
                c["ng_fta"] += int(is_ft)
                c["ng_orb"] += int("offensive rebound" in type_text and "team" not in text)
                c["ng_tov"] += int("turnover" in type_text or "turnover" in text)
            else:
                c["garbage_plays"] += 1
            if clutch:
                c["clutch_pts"] += value
        try:
            prev_home = int(play.get("homeScore", prev_home))
            prev_away = int(play.get("awayScore", prev_away))
        except (TypeError, ValueError):
            pass
    out: dict[str, dict[str, float]] = {}
    for team, c in agg.items():
        out[team] = dict(c)
        out[team]["ng_poss"] = lc.possessions(c["ng_fga"], c["ng_orb"], c["ng_tov"], c["ng_fta"])
    out["_methods"] = {k: float(v) for k, v in methods.items()}
    return out


def _competitors(header: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    comp = (header.get("competitions") or [{}])[0]
    out = {}
    for c in comp.get("competitors") or []:
        team = c.get("team") or {}
        out[str(c.get("homeAway"))] = {"id": str(team.get("id")), "name": str(team.get("displayName"))}
    return out


def player_box_sums(event_ids: set[str]) -> dict[str, dict[str, dict[str, float]]]:
    """event -> team_id -> box summed from the research player_box.jsonl (fallback only)."""
    keys = {
        "fgm": "fgm",
        "fga": "fga",
        "fg3m": "fg3m",
        "fg3a": "fg3a",
        "ftm": "ftm",
        "fta": "fta",
        "oreb": "orb",
        "dreb": "drb",
        "assists": "ast",
        "steals": "stl",
        "blocks": "blk",
        "turnovers": "tov",
        "fouls": "pf",
    }
    out: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    path = V10 / "games" / "player_box.jsonl"
    for row in lc.load_jsonl(path):
        if str(row["event_id"]) not in event_ids:
            continue
        team = out[str(row["event_id"])][str(row["team_id"])]
        for src, dst in keys.items():
            team[dst] += float(row.get(src) or 0.0)
    result = {}
    for eid, teams in out.items():
        result[eid] = {}
        for tid, box in teams.items():
            box = dict(box)
            box["pts"] = 2 * box["fgm"] + box["fg3m"] + box["ftm"]
            result[eid][tid] = box
    return result


def parse_game(
    event: Mapping[str, Any],
    payload: Mapping[str, Any],
    plays: Sequence[Mapping[str, Any]],
    player_sums: Mapping[str, Mapping[str, float]] | None = None,
):
    from model_prediction.features.nba_player_logs import parse_nba_player_boxscore

    payload = allowlisted(payload)
    comp = _competitors(payload.get("header") or {})
    home_id, away_id = comp["home"]["id"], comp["away"]["id"]
    boxes = {}
    box_source = "team_box"
    try:
        for entry in (payload.get("boxscore") or {}).get("teams") or []:
            boxes[str((entry.get("team") or {}).get("id"))] = team_box(entry)
    except KeyError:
        boxes = {}
    if (home_id not in boxes or away_id not in boxes) and player_sums:
        # 173 research files carry an empty team statistics block; sum the research player box instead
        # (team turnovers / team rebounds are then missing, flagged by box_source).
        boxes, box_source = dict(player_sums), "player_sum"
    if home_id not in boxes or away_id not in boxes:
        return None, [], {}
    poss = lc.game_possessions(boxes[home_id], boxes[away_id])
    pbp = pbp_aggregates(plays, home_id, away_id) if plays else {}
    officials = "|".join(
        sorted(str(o.get("displayName")) for o in (payload.get("gameInfo") or {}).get("officials") or [])
    )
    base = {
        "event_id": str(event["event_id"]),
        "season_year": int(event["season_year"]),
        "et_date": event["et_date"],
    }
    team_rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        tid, oid = comp[side]["id"], comp[opp]["id"]
        row = {
            **base,
            "team_id": tid,
            "opp_team_id": oid,
            "home_away": side,
            "possessions": poss,
            **boxes[tid],
        }
        row.update({k: v for k, v in pbp.get(tid, {}).items()})
        row["has_pbp"] = bool(pbp)
        row["box_source"] = box_source
        row["officials"] = officials
        row["season_type"] = event["season_type"]
        team_rows.append(row)
    names = {comp[s]["name"]: comp[s]["id"] for s in ("home", "away")}
    player_rows = []
    for team_name, rows in parse_nba_player_boxscore(payload).items():
        for p in rows:
            player_rows.append(
                {
                    **base,
                    "team_id": names.get(team_name),
                    "player_id": p["player_id"],
                    "minutes": p["minutes"],
                    "starter": p["starter"],
                    "did_not_play": p["did_not_play"],
                    "active": p["active"],
                }
            )
    return team_rows, player_rows, pbp.get("_methods", {})


def _read_json(path: Path) -> Any:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def cmd_parse(season: int) -> None:
    blackout_guard()
    events = []
    for rec in scoreboard_prior():
        if int(rec["season_year"]) != season or rec.get("season_type") in ("preseason",):
            continue
        if rec.get("competition_type") in ("ALLSTAR", "EXH"):
            continue
        events.append({**rec, "et_date": lc.et_date_of(rec["event_start_utc"])})
    team_rows: list[dict[str, Any]] = []
    player_rows: list[dict[str, Any]] = []
    methods: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    sums = player_box_sums({str(e["event_id"]) for e in events}) if season <= 2024 else {}
    for event in events:
        eid = str(event["event_id"])
        research_box = RESEARCH_BOX / f"{eid}.json"
        live_box = LIVE_BOX / f"{eid}.json"
        try:
            if research_box.exists():
                payload = _read_json(research_box)["payload"]
                plays_path = RESEARCH_PLAYS / f"{eid}.json.gz"
                plays = _read_json(plays_path)["plays"] if plays_path.exists() else []
                source = "research"
            elif live_box.exists():
                payload = _read_json(live_box)["payload"]
                plays = payload.get("plays") or []
                source = "live_capture"
            else:
                sources["missing"] += 1
                continue
            teams, players, m = parse_game(event, payload, plays, sums.get(eid))
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
            sources["parse_error"] += 1
            continue
        if not teams:
            sources["no_box"] += 1
            continue
        sources[source] += 1
        team_rows += teams
        player_rows += players
        methods.update(m)
    write_jsonl(BASE / "parsed" / f"team_games_{season}.jsonl", team_rows)
    write_jsonl(BASE / "parsed" / f"player_games_{season}.jsonl", player_rows)
    write_json(
        BASE / "parsed" / f"parse_{season}.json",
        {
            "season": season,
            "events": len(events),
            "sources": dict(sources),
            "shot_zone_methods": dict(methods),
        },
    )
    log(f"parse {season}: {len(events)} events {dict(sources)} methods {dict(methods)}")


# ------------------------------------------------------------------ assemble + manifest


def _to_parquet(rows: Sequence[Mapping[str, Any]], path: Path) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    # from_pylist takes its columns from the first row only; use the union so no sparse key is lost.
    columns: dict[str, None] = {}
    for row in rows:
        columns.update(dict.fromkeys(row))
    table = pa.Table.from_pylist([{k: row.get(k) for k in columns} for row in rows])
    if set(table.column_names) != set(columns):
        raise RuntimeError(f"parquet columns lost: {set(columns) - set(table.column_names)}")
    pq.write_table(table, path)
    return lc.file_sha256(path)


PBP_COUNTERS = tuple(f"{zone}_{kind}" for zone in ("rim", "mid", "three") for kind in ("fga", "fgm")) + (
    "ng_pts",
    "ng_fga",
    "ng_fta",
    "ng_orb",
    "ng_tov",
    "garbage_plays",
    "clutch_pts",
)


def zero_fill_pbp(rows: list[dict[str, Any]]) -> None:
    """Counters are only created when incremented; a parsed play-by-play game has 0, not missing."""
    for row in rows:
        if row.get("has_pbp"):
            for key in PBP_COUNTERS:
                row.setdefault(key, 0.0)


def decide_branch() -> dict[str, Any]:
    order = ("deep", "window")
    tried = {}
    for variant in order:
        path = BASE / f"parity_{variant}.json"
        if path.exists():
            tried[variant] = json.loads(path.read_text(encoding="utf-8"))["pass"]
            if tried[variant]:
                return {"target_a_branch": "extended", "replay_variant": variant, "parity_tried": tried}
    return {
        "target_a_branch": "fallback" if tried else "undecided",
        "replay_variant": "deep",
        "parity_tried": tried,
    }


def cmd_assemble(stint_verdict: str, stint_note: str) -> None:
    branch = decide_branch()
    variant = branch["replay_variant"]
    cohort = load_cohort()
    cohort_by_id = {c["event_id"]: c for c in cohort}
    served: list[dict[str, Any]] = []
    for season in COHORT_SEASONS:
        path = BASE / f"served_{variant}_{season}.jsonl"
        if path.exists():
            served += lc.load_jsonl(path)
    lr5 = (
        {r["event_id"]: r for r in lc.load_jsonl(BASE / "lrv5_deep.jsonl")}
        if (BASE / "lrv5_deep.jsonl").exists()
        else {}
    )
    keep_cohort = (
        "ml_close_devig_home",
        "ml_close_source",
        "competition_type",
        "espn_line_margin",
        "espn_line_total",
    )
    for row in served:
        c = cohort_by_id.get(row["event_id"], {})
        row.update({k: c.get(k) for k in keep_cohort})
        row["event_start_utc"] = c.get("event_start_utc")
        lr = lr5.get(row["event_id"], {})
        for k in ("lr5_p_home", "lr5_elo_probability", "lr5_trend_gap", "lr5_defensive_trend_gap"):
            row[k] = lr.get(k)
        row["parity_label"] = "parity-PASS" if branch["target_a_branch"] == "extended" else "parity-FAIL"
        lc.assert_prior_season(row)
    shas = {}
    if served:
        shas["served_rows.parquet"] = _to_parquet(served, BASE / "served_rows.parquet")
    shas["cohort.parquet"] = _to_parquet(cohort, BASE / "cohort.parquet")
    prod_rows = (
        lc.load_jsonl(BASE / "served_prod_rows.jsonl") if (BASE / "served_prod_rows.jsonl").exists() else []
    )
    if prod_rows:
        shas["served_prod_rows.parquet"] = _to_parquet(prod_rows, BASE / "served_prod_rows.parquet")
    team, player, parse_meta = [], [], {}
    for season in range(BURN_IN_SEASON, 2027):
        tp = BASE / "parsed" / f"team_games_{season}.jsonl"
        if tp.exists():
            team += lc.load_jsonl(tp)
            player += lc.load_jsonl(BASE / "parsed" / f"player_games_{season}.jsonl")
            parse_meta[str(season)] = json.loads((BASE / "parsed" / f"parse_{season}.json").read_text())
    zero_fill_pbp(team)
    team_events = {r["event_id"] for r in team}
    pbp_events = {r["event_id"] for r in team if r.get("has_pbp")}
    coverage = {}
    for season in COHORT_SEASONS:
        ids = [c["event_id"] for c in cohort if c["season_year"] == season]
        if ids:
            coverage[str(season)] = {
                "cohort_games": len(ids),
                "share_with_team_rows": round(sum(i in team_events for i in ids) / len(ids), 4),
                "share_with_pbp": round(sum(i in pbp_events for i in ids) / len(ids), 4),
            }
    if team:
        shas["team_games.parquet"] = _to_parquet(team, BASE / "team_games.parquet")
        shas["player_games.parquet"] = _to_parquet(player, BASE / "player_games.parquet")
    split = json.loads((BASE / "split.json").read_text(encoding="utf-8"))
    inputs = {
        str(p.relative_to(REPO)).replace("\\", "/"): lc.file_sha256(p)
        for p in (
            SCOREBOARD,
            ARCHIVE,
            ESPN_LINES,
            HARNESS / "v9.jsonl",
            HARNESS / "v91_total_final.jsonl",
            LAB / "replay_root" / "processed" / "nba" / "games.jsonl",
            LAB / "prod_root" / "processed" / "nba" / "games.jsonl",
            REPO / "config" / "models" / "nba-spread-margin-v9.json",
            V92_ARTIFACT,
            LR5_ARTIFACT,
            REPO / "outputs" / "nba" / "v10_harness" / "v91_configs.json",
        )
        if p.exists()
    }
    external = LAB / "external"
    if external.is_dir():
        for p in sorted(external.rglob("*")):
            if p.is_file():
                inputs[str(p.relative_to(REPO)).replace("\\", "/")] = lc.file_sha256(p)
    code = {
        str(p.relative_to(REPO)).replace("\\", "/"): lc.file_sha256(p)
        for p in (Path(__file__).resolve(), Path(lc.__file__).resolve())
    }

    def per_season(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        return {str(k): v for k, v in sorted(Counter(int(r["season_year"]) for r in rows).items())}

    planning = {"cohort_games": 10752, "validation_start": "2023-01-11", "holdout_start": "2024-12-03"}
    measured = {
        "cohort_games": len(cohort),
        "validation_start": split["validation_start"],
        "holdout_start": split["holdout_start"],
    }
    manifest = {
        "task": "quick-261127-3kr T1",
        "generated_at_et": datetime.now(EASTERN).isoformat(timespec="seconds"),
        "current_season_rule": {
            "source": lc.GUARD_SOURCE,
            "banned_season_year_min": lc.BANNED_SEASON_YEAR_MIN,
            "outcome_date_cutoff_et": lc.OUTCOME_DATE_CUTOFF_ET,
            "replay_end_date": REPLAY_END,
            "replay_root_max_season": max(
                int(r["season_year"])
                for r in lc.load_jsonl(LAB / "replay_root" / "processed" / "nba" / "games.jsonl")
            ),
        },
        "cohort": {
            "definition": "regular-season, season_year 2018-2026, both team ids <= 30, archive closing line present",
            "per_season": per_season(cohort),
            "n": len(cohort),
            "ml_close_source": dict(Counter(str(c.get("ml_close_source")) for c in cohort)),
        },
        "split": split,
        "planning_vs_measured": {
            "planning": planning,
            "measured": measured,
            "mismatches": [k for k in planning if planning[k] != measured[k]],
        },
        "wiring": json.loads((BASE / "wiring.json").read_text()) if (BASE / "wiring.json").exists() else None,
        "parity": {
            v: json.loads((BASE / f"parity_{v}.json").read_text())
            for v in ("deep", "window")
            if (BASE / f"parity_{v}.json").exists()
        },
        "lr5_parity": json.loads((BASE / "lrv5_parity.json").read_text())
        if (BASE / "lrv5_parity.json").exists()
        else None,
        **branch,
        "served_rows": {
            "n": len(served),
            "per_season": per_season(served),
            "lr5_joined": sum(r["lr5_p_home"] is not None for r in served),
        },
        "served_prod_rows": {
            "n": len(prod_rows),
            "per_season": per_season(prod_rows),
            "sources": dict(Counter(str(r.get("prod_source")) for r in prod_rows)),
            "note": "fallback-branch table for target (a): cached production-root rows keep their own lines "
            "(probabilities priced at them); archive lines alongside",
        },
        "team_games": {"n": len(team), "per_season": per_season(team), "parse": parse_meta},
        "cohort_coverage_team_games": coverage,
        "player_games": {"n": len(player), "per_season": per_season(player)},
        "stints": {"verdict": stint_verdict, "note": stint_note},
        "table_sha256": shas,
        "input_sha256": inputs,
        "code_sha256": code,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "base_manifest.json", manifest)
    log(f"manifest: branch {branch} served {len(served)} team_games {len(team)}")


def cmd_lr5_parity() -> None:
    deep = {r["event_id"]: r for r in lc.load_jsonl(BASE / "lrv5_deep.jsonl")}
    prod = {r["event_id"]: r for r in lc.load_jsonl(BASE / "lrv5_prod.jsonl")}
    common = [e for e in prod if e in deep and OVERLAP_START <= prod[e]["et_date"] <= OVERLAP_END]
    diffs = _abs_diffs([(deep[e]["lr5_p_home"], prod[e]["lr5_p_home"]) for e in common])
    result = {
        "overlap": [OVERLAP_START, OVERLAP_END],
        "abs_dp": diffs,
        "tolerance_median": LR5_PARITY_TOL_MEDIAN,
    }
    result["pass"] = bool(diffs.get("n")) and diffs["median"] <= LR5_PARITY_TOL_MEDIAN
    write_json(BASE / "lrv5_parity.json", result)
    log(f"lr5 parity {result}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("roots")
    sub.add_parser("wiring")
    p = sub.add_parser("parity")
    p.add_argument("--variant", choices=("deep", "window"), required=True)
    p = sub.add_parser("replay")
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--variant", choices=("deep", "window"), required=True)
    p = sub.add_parser("lrv5")
    p.add_argument("--root", choices=("deep", "prod"), required=True)
    sub.add_parser("lrv5-parity")
    sub.add_parser("prod-table")
    p = sub.add_parser("parse")
    p.add_argument("--season", type=int, required=True)
    p = sub.add_parser("assemble")
    p.add_argument("--stint-verdict", choices=("PASS", "FAIL", "NOT-BUILT"), default="NOT-BUILT")
    p.add_argument("--stint-note", default="")
    args = ap.parse_args(argv)
    if args.cmd == "roots":
        cmd_roots()
    elif args.cmd == "wiring":
        cmd_wiring()
    elif args.cmd == "parity":
        cmd_parity(args.variant)
    elif args.cmd == "replay":
        cmd_replay(args.season, args.variant)
    elif args.cmd == "lrv5":
        cmd_lrv5(args.root)
    elif args.cmd == "prod-table":
        cmd_prod_table()
    elif args.cmd == "lrv5-parity":
        cmd_lr5_parity()
    elif args.cmd == "parse":
        cmd_parse(args.season)
    elif args.cmd == "assemble":
        cmd_assemble(args.stint_verdict, args.stint_note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
