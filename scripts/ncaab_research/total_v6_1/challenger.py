"""NCAAB total v6.1 shadow challenger: point-in-time replay, reproduction gates, fit, reads, report.

Quick 261202-3t9. Research only. Nothing here serves, registers or promotes a model, writes under the
runtime root, or edits a serving config. The ledger is opened read-only (SQLite URI mode=ro).

Subcommands (run from the repo root with the repo venv):
    replay    v6's point-in-time projections on ESPN scoreboard history dated before 2026-11-08
    gate      outcome-free reproduction gates G-A, G-B, G-C -> reproduction.json
    (later tasks add: fit, holdout, settled, report, check)

Accuracy is the only frame: MAE, bias, RMSE, realized vs implied SD, Brier, log loss, calibration.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import bisect
import hashlib
import importlib.util
import json
import sqlite3
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, datetime
from datetime import time as dtime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model_prediction.models.ncaab_total_v6_1 import (
    BASE_MODEL_ID,
    DEFAULT_BUCKET_EDGES,
    NCAAB_TOTAL_V6_1_VERSION,
    V6_WIDENING,
    TotalCorrectionParams,
    bucket_index,
)

DATA = REPO / "data" / "research" / "ncaab_market"
SCOREBOARD = DATA / "scoreboard.jsonl"
ESPN_LINES = DATA / "espn_lines.jsonl"
CACHE_PROJECTIONS = DATA / "v6_projections.jsonl"
ROWS_DIR = DATA / "total_v6_1"
ROWS_PATH = ROWS_DIR / "history_rows.jsonl"
OUT = REPO / "outputs" / "ncaab" / "total_v6_1_challenger"
MANIFEST_PATH = OUT / "replay_manifest.json"
REPRO_PATH = OUT / "reproduction.json"
V6_MODULE = REPO / "src" / "model_prediction" / "models" / "ncaab_total_v6.py"
V6_ARTIFACT = REPO / "config" / "models" / "ncaab-total-v6.json"
LEDGER_DEFAULT = Path("E:/model-prediction-runtime/ledgers/ledgers.db")

EVAL_START = "2026-11-08"  # nothing dated on or after this enters any fit or selection
MIN_ROW_SEASON = 2023
PINNED_SHA256 = {
    "scoreboard": "ee5394da02380ae9ca4780813ba9cfa851f450d87d94206031c7be81a5d8d1a7",
    "espn_lines": "3386b8d1f1f8d50fa59bbfb9af0f2c015afff3866ec1a668611147d839e8a4f4",
}
GATE_A_DAYS = (
    "2022-11-07",
    "2023-01-15",
    "2023-11-20",
    "2024-02-10",
    "2024-12-01",
    "2025-03-01",
    "2025-11-15",
    "2026-01-12",
)
GATE_B_DAYS = tuple(f"2026-11-{d:02d}" for d in range(9, 15))
GATE_B_PLANNING = {"matched": 211, "exact": 107, "signed_mean": -1.08, "sd_signed_mean": -1.67}
FEATURE_FIELDS_NUMERIC = (
    "away_points_hl10",
    "home_points_hl10",
    "expected_pace",
    "tempo_home",
    "tempo_away",
    "league_tempo",
    "league_baseline",
    "history_games",
    "current_season_sample",
)
FEATURE_FIELDS_EXACT = ("away_conference", "home_conference", "neutral_site")
NUMERIC_TOL = 0.011

_RESIDUAL: Any = None


# ------------------------------------------------------------------------------------------ small helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def residual() -> Any:
    """scripts/ncaab_residual.py under a unique module name; only its read-only loaders are used.

    Its cmd_* functions and build_stats_root (which writes) are never called from here.
    """
    global _RESIDUAL
    if _RESIDUAL is None:
        name = "_ncaab_residual_ref"
        if name in sys.modules:
            _RESIDUAL = sys.modules[name]
        else:
            spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "ncaab_residual.py")
            if spec is None or spec.loader is None:
                raise ImportError("cannot load scripts/ncaab_residual.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            _RESIDUAL = mod
    return _RESIDUAL


def et_date_of_utc(value: str) -> str:
    """ET calendar date of an ISO UTC timestamp (accepts Z, +00:00 and fractional seconds)."""
    from model_prediction.domain import EASTERN, parse_utc

    return parse_utc(value).astimezone(EASTERN).date().isoformat()


def norm_team(name: str) -> str:
    return " ".join(str(name).lower().replace(".", "").split())


def pair_key(day: str, home: str, away: str) -> tuple[str, frozenset[str]]:
    return day, frozenset((norm_team(home), norm_team(away)))


def to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def to_bool(value: Any) -> bool | None:
    """Ledger payload values are strings: "False" is truthy, so parse explicitly."""
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def load_espn_closes() -> dict[str, float]:
    """event_id -> ESPN closing total (rule ncaab-espn-lines-rule-1 selected.total_line)."""
    out: dict[str, float] = {}
    with ESPN_LINES.open(encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if rec.get("http_status") != 200:
                continue
            total = (rec.get("selected") or {}).get("total_line")
            if total is not None:
                out[str(rec["event_id"])] = float(total)
    return out


# ------------------------------------------------------------------------------------------ replay worker
def history_window(games: list[Any], starts: list[Any], day: str, season: int, mode: str) -> list[Any]:
    """Games a projection on ET ``day`` may see: strictly before that ET midnight, and (mode "live") from the
    game's own season or the one before it, which is what serving's history file holds."""
    from model_prediction.domain import EASTERN

    cutoff = datetime.combine(date.fromisoformat(day), dtime.min, tzinfo=EASTERN)
    pre = games[: bisect.bisect_left(starts, cutoff)]
    if mode == "all":
        return pre
    return [g for g in pre if int(g.season_year or 0) >= season - 1]


def _worker_total(args: tuple[list[str], str, bool, bool, bool, dict[str, float]]) -> list[dict[str, Any]]:
    """v6's own point-in-time total projection for a list of ET days (runs in a worker process).

    mode "live": history = scoreboard games before the game's ET midnight with season_year >= the game's
    season_year - 1 (what serving has, because the live history file starts in the previous season).
    mode "all": every earlier scoreboard game (how the v6_projections.jsonl cache was built).
    """
    from model_prediction.domain import EASTERN
    from model_prediction.features.ncaab_scoreboard_stats import NCAABScoreboardStats
    from model_prediction.models.basketball import UpcomingGame
    from model_prediction.models.ncaab_total_v6 import ncaab_total_v6_model

    days, mode, with_line, with_outcome, keep_fb, closes = args
    res = residual()
    events = res.load_scoreboard_events()
    by_id = {e["event_id"]: e for e in events}
    games = sorted(res.to_game_records(events), key=lambda g: g.start)
    starts = [g.start for g in games]
    by_day: dict[str, list[Any]] = defaultdict(list)
    for g in games:
        by_day[g.start.astimezone(EASTERN).date().isoformat()].append(g)
    model = ncaab_total_v6_model()
    if getattr(model, "_stats", None) is not None:
        model._stats = NCAABScoreboardStats(res.STATS_ROOT)
    rows: list[dict[str, Any]] = []
    for day in days:
        todays = [g for g in by_day.get(day, []) if int(g.season_year or 0) >= MIN_ROW_SEASON]
        by_season: dict[int, list[Any]] = defaultdict(list)
        for g in todays:
            by_season[int(g.season_year or 0)].append(g)
        for season, group in sorted(by_season.items()):
            hist = history_window(games, starts, day, season, mode)
            if len(hist) < 20:
                continue
            upcoming = [
                UpcomingGame(
                    g.event_id,
                    g.event_start_utc,
                    g.away_team,
                    g.home_team,
                    total_line=closes.get(g.event_id) if with_line else None,
                    league="NCAAB",
                    neutral_site=bool(by_id[g.event_id]["neutral"]),
                )
                for g in group
            ]
            preds = {p.event_id: p for p in model.predict_games(hist, upcoming) if p.market_type == "total"}
            for g in group:
                p = preds.get(g.event_id)
                if p is None:
                    continue
                fb = p.feature_basis
                inp = p.inference_inputs or {}
                row: dict[str, Any] = {
                    "event_id": g.event_id,
                    "date": day,
                    "season_year": season,
                    "away_team": g.away_team,
                    "home_team": g.home_team,
                    "neutral": bool(by_id[g.event_id]["neutral"]),
                    "close": closes.get(g.event_id),
                    "R": float(inp["raw_model_mean"]),
                    "E": float(inp["mean"]),
                    "S": float(inp["sd"]),
                    "sample": int(fb["current_season_sample"]),
                    "z_v6": float(inp["credibility_z"]),
                    "pace": float(fb["expected_pace"]),
                    "history_games": int(fb["history_games"]),
                    "p_over": float(p.probabilities["over"]),
                    "p_under": float(p.probabilities["under"]),
                    "p_push": float(p.probabilities["push"]),
                }
                if with_outcome:
                    row["y"] = int(g.home_score) + int(g.away_score)
                if keep_fb:
                    row["fb"] = dict(fb)
                rows.append(row)
    return rows


def run_replay_days(
    days: list[str],
    *,
    mode: str,
    with_line: bool,
    with_outcome: bool,
    keep_fb: bool = False,
    closes: dict[str, float] | None = None,
    workers: int = 6,
) -> list[dict[str, Any]]:
    closes = closes if closes is not None else (load_espn_closes() if with_line else {})
    if workers <= 1 or len(days) <= 2:
        out = _worker_total((days, mode, with_line, with_outcome, keep_fb, closes))
    else:
        chunks = [days[i::workers] for i in range(workers) if days[i::workers]]
        jobs = [(c, mode, with_line, with_outcome, keep_fb, closes) for c in chunks]
        with ProcessPoolExecutor(len(jobs)) as ex:
            out = [r for part in ex.map(_worker_total, jobs) for r in part]
    return sorted(out, key=lambda r: (r["date"], r["event_id"]))


def all_replay_days() -> list[str]:
    res = residual()
    events = res.load_scoreboard_events()
    return sorted({res.et_day(e["start_utc"]) for e in events if int(e["season_year"]) >= MIN_ROW_SEASON})


# ------------------------------------------------------------------------------------------ ledger (read only)
def open_ledger_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)


def load_ledger_rows(
    conn: sqlite3.Connection, statuses: tuple[str, ...] = ("settled", "superseded")
) -> list[dict[str, Any]]:
    """Flat-tier ncaab-total-v6 total rows with the stored v6 projection fields parsed."""
    marks = ",".join("?" for _ in statuses)
    cur = conn.execute(
        "SELECT pick_id, event_id, event_start_utc, selection, line, model_probability, status, result,"
        " created_at_utc, units, decision_payload_json, feature_payload_json FROM ledger_records"
        " WHERE ledger_tier='flat' AND sport='ncaab' AND model_id='ncaab-total-v6' AND market_type='total'"
        f" AND status IN ({marks})",
        statuses,
    )
    out: list[dict[str, Any]] = []
    for pid, eid, start, sel, line, prob, status, result, created, units, dec_json, feat_json in cur:
        dec = json.loads(dec_json) if dec_json else {}
        feat = (json.loads(feat_json) if feat_json else {}).get("features", {})
        raw_prob = to_float(dec.get("model_probability_raw"))
        if raw_prob is None:
            raw_prob = to_float(feat.get("model_probability_raw"))
        out.append(
            {
                "pick_id": pid,
                "event_id": eid,
                "start_utc": start,
                "selection": sel,
                "line": line,
                "stored_prob": raw_prob if raw_prob is not None else prob,
                "status": status,
                "result": result,
                "created": created,
                "units": units,
                "home_team": dec.get("home_team"),
                "away_team": dec.get("away_team"),
                "home_score": to_float(dec.get("home_score")),
                "away_score": to_float(dec.get("away_score")),
                "quote_source": dec.get("market_quote_source"),
                "E": to_float(feat.get("expected_total")),
                "S": to_float(feat.get("effective_total_sd")),
                "sample": to_float(feat.get("current_season_sample")),
                "raw": to_float(feat.get("raw_model_total")),
                "feat": feat,
            }
        )
    return out


def selection_probability(selection: str, p_over: float, p_under: float) -> float:
    return p_over if str(selection).lower() == "over" else p_under


def latest_row_per_game(rows: list[dict[str, Any]]) -> dict[tuple[str, frozenset[str]], dict[str, Any]]:
    """G-B selection: one ledger row per game, the latest created_at_utc."""
    chosen: dict[tuple[str, frozenset[str]], dict[str, Any]] = {}
    for r in rows:
        if not r["home_team"] or not r["away_team"] or not r["start_utc"]:
            continue
        key = pair_key(et_date_of_utc(r["start_utc"]), r["home_team"], r["away_team"])
        if key not in chosen or r["created"] > chosen[key]["created"]:
            chosen[key] = r
    return chosen


# ------------------------------------------------------------------------------------------ commands
def check_inputs() -> dict[str, str]:
    shas = {"scoreboard": sha256_file(SCOREBOARD), "espn_lines": sha256_file(ESPN_LINES)}
    for name, expected in PINNED_SHA256.items():
        if shas[name] != expected:
            raise SystemExit(f"input sha256 mismatch for {name}: {shas[name]} != {expected}")
    return shas


def cmd_replay(args: argparse.Namespace) -> int:
    shas = check_inputs()
    closes = load_espn_closes()
    days = [d for d in all_replay_days() if d < EVAL_START]
    assert days and days[-1] < EVAL_START, "replay days must stop before EVAL_START"
    t0 = time.time()
    rows = run_replay_days(
        days, mode="live", with_line=True, with_outcome=True, closes=closes, workers=args.workers
    )
    if any(r["date"] >= EVAL_START for r in rows):
        raise SystemExit("a replay row is dated on or after EVAL_START")
    ROWS_DIR.mkdir(parents=True, exist_ok=True)
    with ROWS_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    stats_dirs = [p for p in (residual().STATS_ROOT).iterdir() if p.is_dir()]
    manifest = {
        "rows": len(rows),
        "rows_with_close": sum(1 for r in rows if r["close"] is not None),
        "min_date": rows[0]["date"],
        "max_date": rows[-1]["date"],
        "dates": len({r["date"] for r in rows}),
        "mode": "live-like history window: season_year >= game season_year - 1, games before the ET midnight",
        "eval_start": EVAL_START,
        "seconds": round(time.time() - t0, 1),
        "raw_stats_date_folders": len(stats_dirs),
        "sha256": {
            **shas,
            "history_rows": sha256_file(ROWS_PATH),
            "ncaab_total_v6.py": sha256_file(V6_MODULE),
            "ncaab-total-v6.json": sha256_file(V6_ARTIFACT),
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}), flush=True)
    return 0


def gate_a() -> dict[str, Any]:
    """Cache mode (all-season history, no line) must reproduce the cached tp_mean / tp_sd."""
    cache: dict[str, dict[str, Any]] = {}
    with CACHE_PROJECTIONS.open(encoding="utf-8") as fh:
        for raw in fh:
            rec = json.loads(raw)
            cache.setdefault(rec["day"], {})[rec["event_id"]] = rec
    cached_days = sorted(cache)
    used: list[dict[str, str]] = []
    for day in GATE_A_DAYS:
        if day in cache:
            used.append({"pinned": day, "used": day})
        else:
            nearest = min(
                cached_days, key=lambda d: abs((date.fromisoformat(d) - date.fromisoformat(day)).days)
            )
            used.append({"pinned": day, "used": nearest})
    days = sorted({u["used"] for u in used})
    rows = run_replay_days(days, mode="all", with_line=False, with_outcome=False, workers=1)
    worst = 0.0
    compared = 0
    per_day: dict[str, dict[str, Any]] = {}
    for r in rows:
        ref = cache[r["date"]].get(r["event_id"])
        if ref is None or "tp_mean" not in ref:
            continue
        d = max(abs(r["E"] - ref["tp_mean"]), abs(r["S"] - ref["tp_sd"]))
        worst = max(worst, d)
        compared += 1
        slot = per_day.setdefault(r["date"], {"n": 0, "max_abs_diff": 0.0})
        slot["n"] += 1
        slot["max_abs_diff"] = max(slot["max_abs_diff"], d)
    return {
        "ok": bool(compared > 0 and worst <= 0.005),
        "max_abs_diff": worst,
        "compared": compared,
        "days": used,
        "per_day": per_day,
        "tolerance": 0.005,
    }


def _field_differs(field: str, stored: Any, replay: Any) -> bool:
    if field in FEATURE_FIELDS_NUMERIC:
        a, b = to_float(stored), to_float(replay)
        if a is None or b is None:
            return (a is None) != (b is None)
        return abs(a - b) > NUMERIC_TOL
    if field == "neutral_site":
        return to_bool(stored) != to_bool(replay)
    return str(stored) != str(replay)


def gate_b(ledger: Path) -> dict[str, Any]:
    """Replay-vs-served gap on 2026-11-09..14 (in memory, projection only, never used by a fit)."""
    conn = open_ledger_ro(ledger)
    try:
        ledger_rows = load_ledger_rows(conn)
    finally:
        conn.close()
    window = [
        r
        for r in ledger_rows
        if r["start_utc"] and GATE_B_DAYS[0] <= et_date_of_utc(r["start_utc"]) <= GATE_B_DAYS[-1]
    ]
    served = latest_row_per_game(window)
    replay = run_replay_days(
        list(GATE_B_DAYS), mode="live", with_line=False, with_outcome=False, keep_fb=True, workers=1
    )
    by_key = {pair_key(r["date"], r["home_team"], r["away_team"]): r for r in replay}
    raw_diffs: list[float] = []
    sd_diffs: list[float] = []
    exact = 0
    mismatched = 0
    field_counts: dict[str, int] = defaultdict(int)
    stored_counts: dict[str, int] = defaultdict(int)
    mismatched_replay_neutral = 0
    for key, srow in served.items():
        rrow = by_key.get(key)
        if rrow is None or srow["raw"] is None or srow["S"] is None:
            continue
        diff = srow["raw"] - rrow["R"]
        raw_diffs.append(diff)
        sd_diffs.append(srow["S"] - rrow["S"])
        if abs(diff) <= 0.01:
            exact += 1
            continue
        mismatched += 1
        mismatched_replay_neutral += int(bool(rrow["neutral"]))
        for field in (*FEATURE_FIELDS_NUMERIC, *FEATURE_FIELDS_EXACT):
            if field not in srow["feat"]:
                continue
            stored_counts[field] += 1
            if _field_differs(field, srow["feat"][field], rrow["fb"].get(field)):
                field_counts[field] += 1
    matched = len(raw_diffs)
    sample_mismatch = field_counts.get("current_season_sample", 0)
    result = {
        "window": [GATE_B_DAYS[0], GATE_B_DAYS[-1]],
        "ledger_games": len(served),
        "matched": matched,
        "exact": exact,
        "raw_mismatched": mismatched,
        "signed_mean": statistics.fmean(raw_diffs) if raw_diffs else None,
        "signed_median": statistics.median(raw_diffs) if raw_diffs else None,
        "sd_signed_mean": statistics.fmean(sd_diffs) if sd_diffs else None,
        "field_mismatch_counts": dict(sorted(field_counts.items())),
        "field_stored_counts_on_mismatched": dict(sorted(stored_counts.items())),
        "mismatched_games_with_replay_neutral_flag_true": mismatched_replay_neutral,
        "field_count_note": "a field is counted only where the served ledger row stores it; the served rows "
        "in this window omit neutral_site and the tempo fields on many games, so the planning count of 90 "
        "neutral-site disagreements cannot be re-derived from the ledger",
        "planning_values": GATE_B_PLANNING,
        "sample_keyed_differently": bool(mismatched and sample_mismatch / mismatched > 0.10),
        "definition": "stored raw_model_total (served) minus replayed raw total; SD likewise; latest created_at_utc per game",
    }
    result["reproduces_planning"] = bool(
        matched
        and abs(matched - GATE_B_PLANNING["matched"]) <= 2
        and abs(exact - GATE_B_PLANNING["exact"]) <= 2
        and abs(result["signed_mean"] - GATE_B_PLANNING["signed_mean"]) <= 0.02
        and abs(result["sd_signed_mean"] - GATE_B_PLANNING["sd_signed_mean"]) <= 0.02
    )
    return result


def gate_c(ledger: Path) -> dict[str, Any]:
    """correct_total with identity parameters must reproduce every stored selection probability."""
    from model_prediction.models.ncaab_total_v6_1 import TotalCorrectionParams, correct_total

    k = float(json.loads(V6_ARTIFACT.read_text(encoding="utf-8"))["credibility_constant"])
    params = TotalCorrectionParams.identity(k)
    conn = open_ledger_ro(ledger)
    try:
        rows = load_ledger_rows(conn)
    finally:
        conn.close()
    worst = 0.0
    n = 0
    for r in rows:
        if r["E"] is None or r["S"] is None or r["sample"] is None or r["stored_prob"] is None:
            continue
        out = correct_total(r["E"], r["S"], r["sample"], r["line"], params)
        d = abs(selection_probability(r["selection"], out.p_over, out.p_under) - float(r["stored_prob"]))
        worst = max(worst, d)
        n += 1
    return {"ok": bool(n >= 3280 and worst <= 0.0005), "max_abs_diff": worst, "n": n, "tolerance": 0.0005}


def cmd_gate(args: argparse.Namespace) -> int:
    check_inputs()
    ledger = Path(args.ledger)
    OUT.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"G_A": gate_a(), "G_B": gate_b(ledger), "G_C": gate_c(ledger)}
    REPRO_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "G_A": {k: result["G_A"][k] for k in ("ok", "max_abs_diff", "compared")},
                "G_B": {k: v for k, v in result["G_B"].items() if k != "field_mismatch_counts"},
                "G_B_fields": result["G_B"]["field_mismatch_counts"],
                "G_C": result["G_C"],
            },
            indent=1,
        ),
        flush=True,
    )
    return 0 if result["G_A"]["ok"] and result["G_C"]["ok"] else 1


# ------------------------------------------------------------------------------------------ rows, split, guards
FIT_PATH = OUT / "fit_selection.json"
ARTIFACT_OUT = REPO / "config" / "models" / "research" / "ncaab-total-v6.1.json"
V6_BASE_ARTIFACT_HASH = "fe0155c5db84600a42cfc1077e2c7d3377d3888a637c80a02e3350a57b2cca61"
MIN_BUCKET_TRAIN_ROWS = 500
BOOT_B = 10_000
BOOT_SEED = 20261202
MSE_BAND = 0.01  # points^2
LOG_BAND = 0.0001
K_BOUNDS = (0.5, 1.5)
W_BOUNDS = (0.0, 2.0)
KOU_BOUNDS = (0.5, 20.0)
LEVEL_OPTIONS = ("L0", "L1", "L2")
DENSITY_OPTIONS = ("D0", "D1F", "D2F", "D1B", "D2B")
OU_OPTIONS = ("P0", "P1")


@dataclass(frozen=True)
class Row:
    """One replayed v6 projection. ``y`` is None for holdout rows unless the loader was told otherwise."""

    event_id: str
    date: str
    season_year: int
    R: float
    E: float
    S: float
    sample: int
    close: float | None
    y: int | None
    p_over: float
    p_under: float
    p_push: float


def load_rows(
    path: Path | None = None, *, allow_holdout: bool = False, eval_start: str = EVAL_START
) -> list[Row]:
    """Replay rows sorted by (date, event_id). Refuses any row dated on or after ``eval_start``.

    Outcomes of rows in the locked holdout come back as None unless ``allow_holdout`` is True; only the
    ``holdout`` subcommand passes it.
    """
    rows: list[Row] = []
    with Path(path if path is not None else ROWS_PATH).open(encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            r = json.loads(raw)
            if r["date"] >= eval_start:
                raise ValueError(f"replay row {r['event_id']} is dated {r['date']}, on or after {eval_start}")
            rows.append(
                Row(
                    event_id=str(r["event_id"]),
                    date=r["date"],
                    season_year=int(r["season_year"]),
                    R=float(r["R"]),
                    E=float(r["E"]),
                    S=float(r["S"]),
                    sample=int(r["sample"]),
                    close=None if r.get("close") is None else float(r["close"]),
                    y=None if r.get("y") is None else int(r["y"]),
                    p_over=float(r["p_over"]),
                    p_under=float(r["p_under"]),
                    p_push=float(r["p_push"]),
                )
            )
    rows.sort(key=lambda x: (x.date, x.event_id))
    if allow_holdout:
        return rows
    holdout_start = split_rows(rows)[2][0].date
    return [replace(r, y=None) if r.date >= holdout_start else r for r in rows]


def split_rows(rows: list[Row]) -> tuple[list[Row], list[Row], list[Row], dict[str, Any]]:
    from model_prediction.validation import chronological_split

    ordered = sorted(rows, key=lambda x: (x.date, x.event_id))
    return chronological_split(ordered)  # type: ignore[arg-type,return-value]


def pinned_credibility_constant() -> float:
    return float(json.loads(V6_ARTIFACT.read_text(encoding="utf-8"))["credibility_constant"])


def merged_bucket_edges(train: list[Row]) -> tuple[tuple[int, ...], list[dict[str, Any]]]:
    """Merge any bucket with fewer than 500 train rows (with a close) into the next bucket up.

    The top bucket, which has no bucket above it, merges down. Every merge is recorded.
    """
    edges = list(DEFAULT_BUCKET_EDGES)
    merges: list[dict[str, Any]] = []
    while True:
        counts = [0] * (len(edges) + 1)
        for r in train:
            if r.close is not None:
                counts[bucket_index(r.sample, edges)] += 1
        small = [i for i, c in enumerate(counts) if c < MIN_BUCKET_TRAIN_ROWS]
        if not small or not edges:
            return tuple(edges), merges
        i = small[0]
        drop = i if i < len(edges) else len(edges) - 1  # edge between bucket i and i+1 (or i-1 and i)
        merges.append({"bucket": i, "train_rows_with_close": counts[i], "dropped_edge": edges[drop]})
        del edges[drop]


# ------------------------------------------------------------------------------------------ vector arithmetic
def arrays(rows: list[Row]) -> dict[str, np.ndarray]:
    return {
        "R": np.array([r.R for r in rows]),
        "E": np.array([r.E for r in rows]),
        "S": np.array([r.S for r in rows]),
        "s": np.array([r.sample for r in rows], dtype=float),
        "C": np.array([np.nan if r.close is None else r.close for r in rows]),
        "y": np.array([np.nan if r.y is None else r.y for r in rows]),
    }


def vec_mean_sd(
    E: np.ndarray, S: np.ndarray, s: np.ndarray, params: TotalCorrectionParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vector form of correct_total's mean and densities (parity-tested against it)."""
    K = params.credibility_constant
    z = s / (s + K)
    drag = K / (s + K)
    b = np.searchsorted(np.array(params.bucket_edges, dtype=float), s, side="right")
    a = np.array(params.a)[b]
    k = np.array(params.k)[b]
    w = np.array(params.w)[b]
    mean = E + z * a
    s_base = S / (1.0 + params.v6_widening * drag)
    dsd = s_base * k * (1.0 + w * drag)
    ou_sd = dsd if params.k_ou is None else S * params.k_ou
    return mean, dsd, ou_sd


def vec_over_under(C: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(p_over, p_under) with v6's push rule and clipping, for rows that have a line."""
    integer = np.isclose(C, np.round(C))
    t_over = np.where(integer, C + 0.5, C)
    t_under = np.where(integer, C - 0.5, C)
    over = 1.0 - np.clip(ndtr((t_over - mean) / sd), 0.0001, 0.9999)
    cdf_under = np.clip(ndtr((t_under - mean) / sd), 0.0001, 0.9999)
    under = np.where(integer, cdf_under, 1.0 - over)
    return np.clip(over, 0.0001, 0.9999), np.clip(under, 0.0001, 0.9999)


def ou_log_losses(a: dict[str, np.ndarray], params: TotalCorrectionParams) -> tuple[np.ndarray, np.ndarray]:
    """(per-row over-under log loss at the close, mask of rows that count). Non-push rows with a close."""
    C, y = a["C"], a["y"]
    mask = ~np.isnan(C) & ~np.isnan(y) & (y != C)
    mean, _, ou_sd = vec_mean_sd(a["E"], a["S"], a["s"], params)
    over, under = vec_over_under(np.where(mask, C, 0.0), mean, ou_sd)
    p = over / (over + under)
    loss = np.where(y > C, -np.log(p), -np.log(1.0 - p))
    return loss, mask


def density_log_scores(a: dict[str, np.ndarray], params: TotalCorrectionParams) -> np.ndarray:
    mean, dsd, _ = vec_mean_sd(a["E"], a["S"], a["s"], params)
    return -0.5 * np.log(2.0 * np.pi * dsd**2) - (a["y"] - mean) ** 2 / (2.0 * dsd**2)


# ------------------------------------------------------------------------------------------ bootstrap
class ClusterBootstrap:
    """Date-cluster bootstrap with one shared draw matrix per window (seed and shape pinned)."""

    def __init__(self, dates: list[str], n_boot: int = BOOT_B, seed: int = BOOT_SEED) -> None:
        self.unique = sorted(set(dates))
        index = {d: i for i, d in enumerate(self.unique)}
        self.idx = np.array([index[d] for d in dates], dtype=int)
        n = len(self.unique)
        draws = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
        self.weights = np.stack([np.bincount(d, minlength=n) for d in draws]).astype(float)
        self.counts = np.bincount(self.idx, minlength=n).astype(float)

    def means(self, values: np.ndarray) -> np.ndarray:
        sums = np.bincount(self.idx, weights=values, minlength=len(self.unique))
        return (self.weights @ sums) / (self.weights @ self.counts)

    def mean_ci(self, values: np.ndarray) -> dict[str, float]:
        boots = self.means(values)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {"mean": float(np.mean(values)), "lo": float(lo), "hi": float(hi)}


def diff_label(ci: dict[str, float], *, lower_is_better: bool) -> str:
    """IMPROVES / WORSE only when the whole interval sits on one side of zero."""
    if lower_is_better:
        if ci["hi"] < 0:
            return "IMPROVES"
        if ci["lo"] > 0:
            return "WORSE"
    else:
        if ci["lo"] > 0:
            return "IMPROVES"
        if ci["hi"] < 0:
            return "WORSE"
    return "NO-DIFFERENCE"


# ------------------------------------------------------------------------------------------ fitting
def make_params(
    K: float,
    edges: tuple[int, ...],
    a: tuple[float, ...] | None = None,
    k: float = 1.0,
    w: float = V6_WIDENING,
    k_ou: float | None = None,
) -> TotalCorrectionParams:
    n = len(edges) + 1
    return TotalCorrectionParams(
        credibility_constant=K,
        bucket_edges=edges,
        a=a if a is not None else (0.0,) * n,
        k=(k,) * n,
        w=(w,) * n,
        k_ou=k_ou,
    )


def _at_bound(x: float, bounds: tuple[float, float]) -> bool:
    span = bounds[1] - bounds[0]
    return bool(x - bounds[0] <= 0.01 * span or bounds[1] - x <= 0.01 * span)


def fit_levels(train: list[Row], edges: tuple[int, ...]) -> dict[str, tuple[float, ...]]:
    """L0 a = 0; L1 a = mean(y - R) over all train rows; L2 per-bucket mean(y - R)."""
    n = len(edges) + 1
    resid = np.array([r.y - r.R for r in train], dtype=float)
    buckets = np.array([bucket_index(r.sample, edges) for r in train])
    l1 = float(resid.mean())
    l2 = tuple(float(resid[buckets == b].mean()) for b in range(n))
    return {"L0": (0.0,) * n, "L1": (l1,) * n, "L2": l2}


def _density_nll(k: float, w: float, r: np.ndarray, s_base: np.ndarray, drag: np.ndarray) -> float:
    sd = s_base * k * (1.0 + w * drag)
    return float(np.mean(np.log(sd) + r**2 / (2.0 * sd**2)))


def fit_density(
    option: str, train: list[Row], level_a: tuple[float, ...], edges: tuple[int, ...], K: float
) -> dict[str, Any]:
    """D1/D2 by Gaussian MLE of y around R + a (F, line-free) or around mu' with E at the close (B)."""
    if option == "D0":
        return {"k": 1.0, "w": V6_WIDENING, "at_bound": [], "n": len(train)}
    rows = train if option.endswith("F") else [r for r in train if r.close is not None]
    a = arrays(rows)
    b = np.searchsorted(np.array(edges, dtype=float), a["s"], side="right")
    a_row = np.array(level_a)[b]
    z = a["s"] / (a["s"] + K)
    drag = K / (a["s"] + K)
    center = a["R"] + a_row if option.endswith("F") else a["E"] + z * a_row
    r = a["y"] - center
    s_base = a["S"] / (1.0 + V6_WIDENING * drag)
    if option.startswith("D1"):
        sd1 = s_base * (1.0 + V6_WIDENING * drag)
        k_raw = float(np.sqrt(np.mean(r**2 / sd1**2)))
        k = float(min(max(k_raw, K_BOUNDS[0]), K_BOUNDS[1]))
        return {
            "k": k,
            "w": V6_WIDENING,
            "k_unbounded": k_raw,
            "at_bound": ["k"] if _at_bound(k, K_BOUNDS) else [],
            "n": len(rows),
        }
    sol = minimize(
        lambda x: _density_nll(x[0], x[1], r, s_base, drag),
        x0=np.array([1.0, V6_WIDENING]),
        method="L-BFGS-B",
        bounds=[K_BOUNDS, W_BOUNDS],
    )
    k, w = float(sol.x[0]), float(sol.x[1])
    return {
        "k": k,
        "w": w,
        "at_bound": [n for n, v, bd in (("k", k, K_BOUNDS), ("w", w, W_BOUNDS)) if _at_bound(v, bd)],
        "converged": bool(sol.success),
        "n": len(rows),
    }


def fit_ou_scale(train: list[Row], params: TotalCorrectionParams) -> dict[str, Any]:
    """k_ou minimizing the train over-under log loss at the close, with mean mu' held at params."""
    a = arrays([r for r in train if r.close is not None])

    def loss(k_ou: float) -> float:
        vals, mask = ou_log_losses(a, replace(params, k_ou=float(k_ou)))
        return float(vals[mask].mean())

    sol = minimize_scalar(loss, bounds=KOU_BOUNDS, method="bounded", options={"xatol": 1e-6})
    k_ou = float(sol.x)
    return {"k_ou": k_ou, "at_bound": ["k_ou"] if _at_bound(k_ou, KOU_BOUNDS) else [], "n": len(a["C"])}


def pick_option(order: tuple[str, ...], losses: dict[str, float], band: float) -> str:
    """The best point estimate; options within ``band`` of it tie, and the earlier option wins."""
    best = min(losses[o] for o in order)
    return next(o for o in order if losses[o] <= best + band)


def _val_arrays(val: list[Row]) -> dict[str, np.ndarray]:
    """Validation rows that have an ESPN close, as arrays."""
    return arrays([r for r in val if r.close is not None])


def _validation_scores(va: dict[str, np.ndarray], params: TotalCorrectionParams) -> dict[str, Any]:
    mean, _, _ = vec_mean_sd(va["E"], va["S"], va["s"], params)
    err = va["y"] - mean
    ou_vals, mask = ou_log_losses(va, params)
    return {
        "mse": float(np.mean(err**2)),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(-err)),
        "density_log_score": float(np.mean(density_log_scores(va, params))),
        "ou_log_loss": float(ou_vals[mask].mean()),
        "n": len(err),
        "n_ou": int(mask.sum()),
    }


def _row_metrics(va: dict[str, np.ndarray], params: TotalCorrectionParams) -> dict[str, np.ndarray]:
    mean, _, _ = vec_mean_sd(va["E"], va["S"], va["s"], params)
    ou_vals, mask = ou_log_losses(va, params)
    return {
        "sq": (va["y"] - mean) ** 2,
        "ls": density_log_scores(va, params),
        "ou": ou_vals,
        "mask": mask,
    }


def _paired_ci(
    boot: ClusterBootstrap, metric: str, option: dict[str, np.ndarray], none: dict[str, np.ndarray]
) -> dict[str, float]:
    if metric == "ou":
        mask = option["mask"] & none["mask"]
        diff = np.where(mask, option["ou"] - none["ou"], 0.0)
        # mean over counted rows only: weight rows by the mask through a ratio of sums
        sums = np.bincount(boot.idx, weights=diff, minlength=len(boot.unique))
        cnt = np.bincount(boot.idx, weights=mask.astype(float), minlength=len(boot.unique))
        boots = (boot.weights @ sums) / (boot.weights @ cnt)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {"mean": float(diff.sum() / mask.sum()), "lo": float(lo), "hi": float(hi)}
    key = {"sq": "sq", "ls": "ls"}[metric]
    return boot.mean_ci(option[key] - none[key])


def select_forms(
    train: list[Row],
    val: list[Row],
    edges: tuple[int, ...],
    K: float,
    *,
    non_none_only: bool = False,
) -> dict[str, Any]:
    """The pinned sequential selection: level, then density given the level, then over-under scale."""
    va = _val_arrays(val)
    boot = ClusterBootstrap([r.date for r in val if r.close is not None])
    levels = fit_levels(train, edges)
    level_order = tuple(o for o in LEVEL_OPTIONS if not (non_none_only and o == "L0"))
    level_rows = {o: _row_metrics(va, make_params(K, edges, levels[o])) for o in LEVEL_OPTIONS}
    level_scores = {o: _validation_scores(va, make_params(K, edges, levels[o])) for o in LEVEL_OPTIONS}
    l_star = pick_option(level_order, {o: level_scores[o]["mse"] for o in level_order}, MSE_BAND)
    options: dict[str, Any] = {}
    for o in LEVEL_OPTIONS:
        options[o] = {
            "step": "level",
            "a": list(levels[o]),
            "val": level_scores[o],
            "paired_vs_L0_mse": None
            if o == "L0"
            else _paired_ci(boot, "sq", level_rows[o], level_rows["L0"]),
        }

    a_star = levels[l_star]
    density_params: dict[str, dict[str, Any]] = {}
    dens_rows: dict[str, dict[str, np.ndarray]] = {}
    dens_scores: dict[str, dict[str, Any]] = {}
    for o in DENSITY_OPTIONS:
        fit = fit_density(o, train, a_star, edges, K)
        density_params[o] = fit
        p = make_params(K, edges, a_star, fit["k"], fit["w"])
        dens_rows[o] = _row_metrics(va, p)
        dens_scores[o] = _validation_scores(va, p)
    dens_order = tuple(o for o in DENSITY_OPTIONS if not (non_none_only and o == "D0"))
    d_star = pick_option(dens_order, {o: -dens_scores[o]["density_log_score"] for o in dens_order}, LOG_BAND)
    for o in DENSITY_OPTIONS:
        options[o] = {
            "step": "density",
            "given_level": l_star,
            "fit": density_params[o],
            "val": dens_scores[o],
            "paired_vs_D0_density_log_score": None
            if o == "D0"
            else _paired_ci(boot, "ls", dens_rows[o], dens_rows["D0"]),
            "label_note": "the close is post-decision information, so a B-arm SD runs narrow"
            if o.endswith("B")
            else None,
        }

    d_fit = density_params[d_star]
    base_p = make_params(K, edges, a_star, d_fit["k"], d_fit["w"])
    ou_fit = fit_ou_scale(train, base_p)
    ou_params = {"P0": replace(base_p, k_ou=None), "P1": replace(base_p, k_ou=ou_fit["k_ou"])}
    ou_rows = {o: _row_metrics(va, ou_params[o]) for o in OU_OPTIONS}
    ou_scores = {o: _validation_scores(va, ou_params[o]) for o in OU_OPTIONS}
    ou_order = tuple(o for o in OU_OPTIONS if not (non_none_only and o == "P0"))
    p_star = pick_option(ou_order, {o: ou_scores[o]["ou_log_loss"] for o in ou_order}, LOG_BAND)
    for o in OU_OPTIONS:
        options[o] = {
            "step": "ou_scale",
            "given_level": l_star,
            "given_density": d_star,
            "fit": ou_fit if o == "P1" else {"k_ou": None, "at_bound": []},
            "val": ou_scores[o],
            "paired_vs_P0_ou_log_loss": None
            if o == "P0"
            else _paired_ci(boot, "ou", ou_rows[o], ou_rows["P0"]),
        }
    final = ou_params[p_star]
    return {
        "selected": {"level": l_star, "density": d_star, "ou": p_star},
        "options": options,
        "params": final,
    }


def git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def bucket_counts(rows: list[Row], edges: tuple[int, ...]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for r in rows:
        out[f"b{bucket_index(r.sample, edges)}"] += 1
    return dict(sorted(out.items()))


def cmd_fit(args: argparse.Namespace) -> int:
    from model_prediction.models.ncaab_spread_v6 import artifact_hash

    if FIT_PATH.exists() and not args.force:
        raise SystemExit(
            f"{FIT_PATH} exists; fit is a single mechanical run (keep a run1 copy if a bug forces a rerun)"
        )
    rows = load_rows()
    train, val, hold, meta = split_rows(rows)
    assert all(r.y is None for r in hold), "holdout outcomes must not be loaded for the fit"
    assert max(r.date for r in rows) < EVAL_START
    K = pinned_credibility_constant()
    edges, merges = merged_bucket_edges(train)
    primary = select_forms(train, val, edges, K)
    sel = primary["selected"]
    none_selected = (sel["level"], sel["density"], sel["ou"]) == ("L0", "D0", "P0")
    diagnostic = None
    if none_selected:
        diagnostic = select_forms(train, val, edges, K, non_none_only=True)
        frozen = diagnostic
        verdict = "NO CORRECTION SELECTED"
        status = "diagnostic_not_selected"
    else:
        frozen = primary
        verdict = "SELECTED"
        status = "research_shadow"
    params: TotalCorrectionParams = frozen["params"]
    rows_sha = sha256_file(ROWS_PATH)
    windows = {
        "train_start": train[0].date,
        "train_end": train[-1].date,
        "validation_start": val[0].date,
        "validation_end": val[-1].date,
        "holdout_start": hold[0].date,
        "holdout_end": hold[-1].date,
    }
    artifact = {
        "model_id": NCAAB_TOTAL_V6_1_VERSION,
        "model_version": NCAAB_TOTAL_V6_1_VERSION,
        "status": status,
        "not_served": True,
        "sport": "ncaab",
        "market": "total",
        "base_model": BASE_MODEL_ID,
        "base_artifact_hash": V6_BASE_ARTIFACT_HASH,
        "rollback_model": BASE_MODEL_ID,
        "credibility_constant": K,
        "v6_widening": V6_WIDENING,
        "params": params.to_dict(),
        "selected": frozen["selected"],
        "verdict": verdict,
        "windows": windows,
        "replay_rows_sha256": rows_sha,
        "fit_note": "fitted on the train split of a 60/20/20 chronological split of v6's replay; forms chosen on validation",
    }
    artifact["artifact_hash"] = artifact_hash(artifact)
    ARTIFACT_OUT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_OUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result = {
        "holdout_outcomes_read": 0,
        "verdict": verdict,
        "selected": primary["selected"],
        "frozen_selected": frozen["selected"],
        "frozen_status": status,
        "windows": windows,
        "split_meta": meta,
        "counts": {
            "train": len(train),
            "validation": len(val),
            "holdout": len(hold),
            "train_with_close": sum(1 for r in train if r.close is not None),
            "validation_with_close": sum(1 for r in val if r.close is not None),
            "train_by_bucket": bucket_counts(train, edges),
            "validation_by_bucket": bucket_counts(val, edges),
            "holdout_by_bucket": bucket_counts(hold, edges),
        },
        "bucket_edges": list(edges),
        "bucket_merges": merges,
        "options": primary["options"],
        "diagnostic": None
        if diagnostic is None
        else {"selected": diagnostic["selected"], "options": diagnostic["options"]},
        "frozen_params": params.to_dict(),
        "artifact_sha256": sha256_file(ARTIFACT_OUT),
        "artifact_hash": artifact["artifact_hash"],
        "replay_rows_sha256": rows_sha,
        "code_commit_at_fit": git_head(),
        "bootstrap": {"B": BOOT_B, "seed": BOOT_SEED},
        "params_at_bound": sorted(
            {n for o in primary["options"].values() for n in (o.get("fit") or {}).get("at_bound", [])}
        ),
    }
    FIT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: result[k] for k in ("verdict", "selected", "frozen_selected", "windows", "counts")}, indent=1
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("replay", help="v6 point-in-time replay on history before 2026-11-08")
    p.add_argument("--workers", type=int, default=6)
    p.set_defaults(func=cmd_replay)
    p = sub.add_parser(
        "fit", help="train fit, validation selection, frozen artifact (no holdout outcome read)"
    )
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_fit)
    p = sub.add_parser("gate", help="outcome-free reproduction gates G-A, G-B, G-C")
    p.add_argument("--ledger", default=str(LEDGER_DEFAULT))
    p.set_defaults(func=cmd_gate)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
