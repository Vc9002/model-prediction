"""NCAAB total v6.1 shadow challenger: point-in-time replay, reproduction gates, fit, reads, report.

Quick 261202-3t9. Research only. Nothing here serves, registers or promotes a model, writes under the
runtime root, or edits a serving config. The ledger is opened read-only (SQLite URI mode=ro).

Subcommands (run from the repo root with the repo venv):
    replay    v6's point-in-time projections on ESPN scoreboard history dated before 2026-11-08
    gate      outcome-free reproduction gates G-A, G-B, G-C -> reproduction.json
    fit       train fit, validation selection, frozen artifact (never reads a holdout outcome)
    holdout   the locked holdout, read once, after the pin commit
    settled   every settled 2026-27 game, read once, after the holdout
    report    render REPORT.md from result.json;  check  verify it against the pinned rules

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
from datetime import UTC, date, datetime, timedelta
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
    correct_total,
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
    absent_counts: dict[str, int] = defaultdict(int)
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
                absent_counts[field] += 1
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
        "field_absent_counts_on_mismatched": dict(sorted(absent_counts.items())),
        "field_absent_or_differs_counts": {
            f: field_counts.get(f, 0) + absent_counts.get(f, 0)
            for f in sorted({*field_counts, *absent_counts})
        },
        "field_count_note": "field_mismatch_counts counts a field only where the served row stores it and it "
        "differs from the replay; field_absent_counts counts games whose served row does not store the field. "
        "The planning counts (neutral_site 90, tempo about 91) are absent-or-differs counts: the served rows "
        "predate those fields being stored, and no stored neutral flag disagrees with the replay's",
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
    """Date-cluster bootstrap with one shared draw matrix per window (seed and shape pinned).

    ``dates`` is the universe of clusters for the window; rows of any subset (or of a second row set whose
    dates lie in the universe) are weighted by the same draws.
    """

    def __init__(self, dates: list[str], n_boot: int = BOOT_B, seed: int = BOOT_SEED) -> None:
        self.unique = sorted(set(dates))
        self._index = {d: i for i, d in enumerate(self.unique)}
        self.idx = self.row_idx(dates)
        n = len(self.unique)
        draws = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
        self.weights = np.stack([np.bincount(d, minlength=n) for d in draws]).astype(float)
        self.counts = np.bincount(self.idx, minlength=n).astype(float)

    def row_idx(self, dates: list[str]) -> np.ndarray:
        return np.array([self._index[d] for d in dates], dtype=int)

    def means(
        self, values: np.ndarray, valid: np.ndarray | None = None, idx: np.ndarray | None = None
    ) -> np.ndarray:
        """Per-draw ratio-of-sums mean of ``values`` over the valid rows (nan if a draw has none)."""
        rows = self.idx if idx is None else idx
        if valid is not None:
            values, rows = values[valid], rows[valid]
        n = len(self.unique)
        sums = np.bincount(rows, weights=values, minlength=n)
        counts = np.bincount(rows, minlength=n).astype(float)
        den = self.weights @ counts
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, (self.weights @ sums) / den, np.nan)

    def mean_ci(
        self, values: np.ndarray, valid: np.ndarray | None = None, idx: np.ndarray | None = None
    ) -> dict[str, float]:
        boots = self.means(values, valid, idx)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        used = values if valid is None else values[valid]
        return {"mean": float(np.mean(used)), "lo": float(lo), "hi": float(hi)}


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


# ------------------------------------------------------------------------------------------ read-side: metrics
HOLDOUT_PATH = OUT / "holdout_result.json"
SETTLED_CSV = OUT / "settled_rows.csv"
RESULT_PATH = OUT / "result.json"
READ_LOG = OUT / "read_log.jsonl"
REPORT_PATH = OUT / "REPORT.md"
HISTORY_FILE = REPO / "data" / "historical" / "ncaab_games_all.jsonl"
PIN_PATHS = (
    "scripts/ncaab_research/total_v6_1/challenger.py",
    "src/model_prediction/models/ncaab_total_v6_1.py",
    "config/models/research/ncaab-total-v6.1.json",
)
PLANNING_CHECK_LAST_DAY = "2026-12-01"
EARLY_SEASON_SLICE = ("2026-11-03", "2026-11-07")
SPLIT_DAY = "2026-11-27"
GAMES_PER_DAY = 30
Z_ALPHA = 1.959964
Z_BETA = 0.841621
PLANNING_CHECKS = {
    "n": (714, 717),
    "served_bias": (1.20, 0.3),
    "raw_bias": (2.55, 0.3),
    "implied_sd": (19.26, 0.3),
    "realized_sd": (16.46, 0.3),
    "polymarket_min": 638,
    "chosen_row_settled": (607, 613),
    "picks_min": 611,
}
MAX_SIDE_BINS = ((0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 1.0001))


def wilson(successes: int, n: int, z: float = Z_ALPHA) -> dict[str, float]:
    if n == 0:
        return {"rate": float("nan"), "lo": float("nan"), "hi": float("nan")}
    p = successes / n
    denom = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return {"rate": p, "lo": float(centre - half), "hi": float(centre + half)}


@dataclass
class Cohort:
    """Per-row stored v6 projection fields, line and outcome (arrays)."""

    dates: list[str]
    E: np.ndarray
    S: np.ndarray
    s: np.ndarray
    line: np.ndarray  # nan when absent
    y: np.ndarray
    raw: np.ndarray  # nan when absent
    selection: list[str | None]

    def __len__(self) -> int:
        return len(self.dates)


def cohort_from_rows(rows: list[Row]) -> Cohort:
    rs = [r for r in rows if r.close is not None and r.y is not None]
    a = arrays(rs)
    return Cohort(
        dates=[r.date for r in rs],
        E=a["E"],
        S=a["S"],
        s=a["s"],
        line=a["C"],
        y=a["y"],
        raw=a["R"],
        selection=[None] * len(rs),
    )


def apply_params(c: Cohort, params: TotalCorrectionParams) -> dict[str, np.ndarray]:
    """correct_total on every row (the single serving code path)."""
    n = len(c)
    out = {k: np.empty(n) for k in ("mean", "dsd", "ou_sd", "p_over", "p_under", "p_push")}
    for i in range(n):
        line = None if np.isnan(c.line[i]) else float(c.line[i])
        res = correct_total(float(c.E[i]), float(c.S[i]), float(c.s[i]), line, params)
        out["mean"][i], out["dsd"][i], out["ou_sd"][i] = res.mean, res.density_sd, res.ou_sd
        out["p_over"][i], out["p_under"][i], out["p_push"][i] = res.p_over, res.p_under, res.p_push
    return out


def per_row_scores(c: Cohort, out: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    has_line = ~np.isnan(c.line)
    push = has_line & (c.y == c.line)
    valid = has_line & ~push
    p = out["p_over"] / (out["p_over"] + out["p_under"])
    over = np.where(valid, (c.y > c.line).astype(float), np.nan)
    pc = np.clip(p, 1e-12, 1 - 1e-12)
    loss = np.where(valid, -(over * np.log(pc) + (1 - over) * np.log(1 - pc)), np.nan)
    err = out["mean"] - c.y
    ls = -0.5 * np.log(2.0 * np.pi * out["dsd"] ** 2) - (c.y - out["mean"]) ** 2 / (2.0 * out["dsd"] ** 2)
    side_over = out["p_over"] >= out["p_under"]
    pmax = np.where(side_over, p, 1.0 - p)
    side_hit = np.where(valid, np.where(side_over, over == 1.0, over == 0.0).astype(float), np.nan)
    return {
        "err": err,
        "abs": np.abs(err),
        "sq": err**2,
        "ls": ls,
        "ou_loss": loss,
        "brier": np.where(valid, (p - over) ** 2, np.nan),
        "p": p,
        "over": over,
        "valid": valid,
        "push": push,
        "pmax": pmax,
        "side_hit": side_hit,
        "side_over": side_over,
    }


def metric_block(
    c: Cohort, out: dict[str, np.ndarray], sc: dict[str, np.ndarray], mask: np.ndarray
) -> dict[str, Any]:
    n = int(mask.sum())
    v = mask & sc["valid"]
    n_ou = int(v.sum())
    if n == 0:
        return {"n": 0}
    realized = float(np.std((c.y - out["mean"])[mask], ddof=1)) if n > 1 else float("nan")
    has_line = ~np.isnan(c.line)
    lm = mask & has_line
    bins = []
    for lo in np.arange(0.0, 1.0, 0.1):
        hi = lo + 0.1
        inb = v & (sc["p"] >= lo) & ((sc["p"] < hi) | (hi >= 0.999))
        bins.append(
            {
                "lo": round(float(lo), 1),
                "hi": round(float(hi), 1),
                "n": int(inb.sum()),
                "mean_predicted": float(sc["p"][inb].mean()) if inb.any() else None,
                "observed_over_rate": float(sc["over"][inb].mean()) if inb.any() else None,
            }
        )
    side_bins = []
    for lo, hi in MAX_SIDE_BINS:
        inb = v & (sc["pmax"] >= lo) & (sc["pmax"] < hi)
        k = int(np.nansum(sc["side_hit"][inb]))
        w = wilson(k, int(inb.sum()))
        side_bins.append(
            {
                "lo": lo,
                "hi": min(hi, 1.0),
                "n": int(inb.sum()),
                "mean_predicted": float(sc["pmax"][inb].mean()) if inb.any() else None,
                "hit_rate": w["rate"] if inb.any() else None,
                "wilson_lo": w["lo"] if inb.any() else None,
                "wilson_hi": w["hi"] if inb.any() else None,
            }
        )
    wins = int(np.nansum(sc["side_hit"][v]))
    losses = n_ou - wins
    pushes = int((mask & sc["push"]).sum())
    wl = wilson(wins, n_ou)
    return {
        "n": n,
        "n_ou": n_ou,
        "mae": float(sc["abs"][mask].mean()),
        "bias_vs_actual": float(sc["err"][mask].mean()),
        "bias_vs_line": float((out["mean"] - c.line)[lm].mean()) if lm.any() else None,
        "line_bias_vs_actual": float((c.line - c.y)[lm].mean()) if lm.any() else None,
        "line_mae": float(np.abs(c.line - c.y)[lm].mean()) if lm.any() else None,
        "rmse": float(np.sqrt(sc["sq"][mask].mean())),
        "implied_sd": float(np.sqrt((out["dsd"][mask] ** 2).mean())),
        "realized_sd": realized,
        "implied_ou_sd": float(np.sqrt((out["ou_sd"][mask] ** 2).mean())),
        "density_log_score": float(sc["ls"][mask].mean()),
        "brier": float(sc["brier"][v].mean()) if n_ou else None,
        "log_loss": float(sc["ou_loss"][v].mean()) if n_ou else None,
        "calibration_in_the_large": float((sc["p"][v] - sc["over"][v]).mean()) if n_ou else None,
        "calibration_bins": bins,
        "max_side_bins": side_bins,
        "flat_wlp": {
            "w": wins,
            "l": losses,
            "p": pushes,
            "hit_rate": wl["rate"],
            "wilson_lo": wl["lo"],
            "wilson_hi": wl["hi"],
        },
    }


PAIRED_METRICS = (
    # (name, per-row key, lower is better, labelled)
    ("ou_log_loss", "ou_loss", True, True),
    ("mae", "abs", True, True),
    ("density_log_score", "ls", False, True),
    ("brier", "brier", True, False),
    ("mse", "sq", True, False),
)


def paired_block(
    sc_old: dict[str, np.ndarray],
    sc_new: dict[str, np.ndarray],
    boot: ClusterBootstrap,
    mask: np.ndarray,
    row_dates: list[str] | None = None,
) -> dict[str, Any]:
    """Per-game (new minus old) differences with date-cluster intervals and the pinned labels."""
    idx = None if row_dates is None else boot.row_idx(row_dates)
    out: dict[str, Any] = {}
    for name, key, lower, labelled in PAIRED_METRICS:
        diff = sc_new[key] - sc_old[key]
        valid = mask & ~np.isnan(diff)
        if valid.sum() < 2:
            out[name] = None
            continue
        ci = boot.mean_ci(diff, valid=valid, idx=idx)
        ci["n"] = int(valid.sum())
        ci["label"] = diff_label(ci, lower_is_better=lower) if labelled else None
        out[name] = ci
    return out


def compare_models(
    c: Cohort,
    old: TotalCorrectionParams,
    new: TotalCorrectionParams,
    boot: ClusterBootstrap,
    mask: np.ndarray,
) -> dict[str, Any]:
    out_old, out_new = apply_params(c, old), apply_params(c, new)
    sc_old, sc_new = per_row_scores(c, out_old), per_row_scores(c, out_new)
    return {
        "v6": metric_block(c, out_old, sc_old, mask),
        "v6_1": metric_block(c, out_new, sc_new, mask),
        "paired": paired_block(sc_old, sc_new, boot, mask, c.dates),
        "_scores": (sc_old, sc_new),
    }


def labels_of(block: dict[str, Any]) -> dict[str, str]:
    return {
        m: (block["paired"][m] or {}).get("label", "NO-DIFFERENCE")
        for m in ("ou_log_loss", "mae", "density_log_score")
    }


def strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def components(params: TotalCorrectionParams) -> dict[str, TotalCorrectionParams]:
    """Secondary arms: only the level, or only the density SD (no over-under scale)."""
    ident = TotalCorrectionParams.identity(
        params.credibility_constant, params.bucket_edges, params.v6_widening
    )
    return {
        "level_only": replace(ident, a=params.a),
        "density_only": replace(ident, k=params.k, w=params.w),
    }


# ------------------------------------------------------------------------------------------ pins and read log
def git_clean(paths: tuple[str, ...] = PIN_PATHS) -> bool:
    return (
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *paths], cwd=REPO, check=False).returncode
        == 0
    )


def git_tracked(path: str = PIN_PATHS[2]) -> bool:
    return (
        subprocess.run(
            ["git", "cat-file", "-e", f"HEAD:{path}"], cwd=REPO, capture_output=True, check=False
        ).returncode
        == 0
    )


def read_log_entries() -> list[dict[str, Any]]:
    if not READ_LOG.exists():
        return []
    return [json.loads(x) for x in READ_LOG.read_text(encoding="utf-8").splitlines() if x.strip()]


def pin_refusals(cmd: str) -> list[str]:
    """Every reason the ``holdout`` / ``settled`` read must refuse; empty means it may run."""
    reasons: list[str] = []
    if not git_clean():
        reasons.append(
            "the script, the module or the frozen artifact differs from HEAD (commit the pin first)"
        )
    if not git_tracked():
        reasons.append("the frozen artifact is not committed at HEAD")
    if any(e.get("cmd") == cmd for e in read_log_entries()):
        reasons.append(f"read_log.jsonl already records a {cmd} read; each window is read once")
    if cmd == "holdout" and HOLDOUT_PATH.exists():
        reasons.append("holdout_result.json exists")
    if cmd == "settled":
        if not HOLDOUT_PATH.exists():
            reasons.append("holdout_result.json is absent; the holdout is read first")
        if RESULT_PATH.exists() and json.loads(RESULT_PATH.read_text(encoding="utf-8")).get("settled"):
            reasons.append("result.json already holds the settled read")
    if FIT_PATH.exists() and ARTIFACT_OUT.exists():
        fit = json.loads(FIT_PATH.read_text(encoding="utf-8"))
        if sha256_file(ARTIFACT_OUT) != fit.get("artifact_sha256"):
            reasons.append("the artifact sha256 differs from fit_selection.json")
    else:
        reasons.append("fit_selection.json or the artifact is missing")
    return reasons


def append_read_log(cmd: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    entry = {
        "cmd": cmd,
        "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "head": git_head(),
        "artifact_sha256": sha256_file(ARTIFACT_OUT),
    }
    with READ_LOG.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


def frozen_params() -> TotalCorrectionParams:
    art = json.loads(ARTIFACT_OUT.read_text(encoding="utf-8"))
    return TotalCorrectionParams.from_dict(art["params"])


def identity_params() -> TotalCorrectionParams:
    p = frozen_params()
    return TotalCorrectionParams.identity(p.credibility_constant, p.bucket_edges, p.v6_widening)


# ------------------------------------------------------------------------------------------ forward-test sizing
def forward_test_spec(
    sc_old: dict[str, np.ndarray], sc_new: dict[str, np.ndarray], boot: ClusterBootstrap, today_et: str
) -> dict[str, Any]:
    """Pre-registered forward test: n_min from the holdout's paired over-under log-loss difference."""
    valid = sc_old["valid"] & sc_new["valid"]
    d = (sc_new["ou_loss"] - sc_old["ou_loss"])[valid]
    n = int(valid.sum())
    delta = float(-d.mean())  # improvement: positive when v6.1 has the lower loss
    s_d = float(d.std(ddof=1))
    boots = boot.means(np.where(valid, sc_new["ou_loss"] - sc_old["ou_loss"], 0.0), valid=valid)
    deff = float(np.nanvar(boots) / (s_d**2 / n))
    spec: dict[str, Any] = {
        "primary": "paired per-game over-under log loss difference (v6.1 minus v6) at the row line",
        "secondary": "total MAE",
        "cohort": "final pre-tip v6 Flat rows of games on ET dates after the ET date of the Task 3 commit, replayed read-only",
        "pass_rule": "mean difference < 0 and the 95% date-cluster upper bound < 0, read once at n_min; FAIL is final",
        "holdout_delta": delta,
        "holdout_s_d": s_d,
        "holdout_n": n,
        "deff": deff,
        "games_per_day": GAMES_PER_DAY,
        "commit_et_date": today_et,
    }
    if delta <= 0:
        spec["status"] = "not powerable"
        spec["note"] = "the holdout's paired improvement is not positive; no forward test is worth running"
        return spec
    n_min = max(700, int(np.ceil(deff * ((Z_ALPHA + Z_BETA) * s_d / delta) ** 2)))
    days = int(np.ceil(n_min / GAMES_PER_DAY))
    first = date.fromisoformat(today_et) + timedelta(days=1)
    spec.update(
        {
            "n_min": n_min,
            "days_needed": days,
            "earliest_read_date": (first + timedelta(days=days - 1)).isoformat(),
            "first_game_day": first.isoformat(),
        }
    )
    return spec


def today_et_date() -> str:
    from model_prediction.domain import EASTERN

    return datetime.now(UTC).astimezone(EASTERN).date().isoformat()


# ------------------------------------------------------------------------------------------ holdout
def compute_holdout_result(hold: list[Row], window_meta: dict[str, Any], today_et: str) -> dict[str, Any]:
    c = cohort_from_rows(hold)
    new = frozen_params()
    old = identity_params()
    boot = ClusterBootstrap(c.dates)
    everything = np.ones(len(c), dtype=bool)
    main = compare_models(c, old, new, boot, everything)
    sc_old, sc_new = main["_scores"]
    result: dict[str, Any] = {
        "window": {"start": hold[0].date, "end": hold[-1].date, "split": window_meta},
        "inclusion": f"locked walk-forward holdout, {hold[0].date}..{hold[-1].date}, replayed games with an ESPN close",
        "n_rows_total": len(hold),
        "n_with_close": len(c),
        "v6": main["v6"],
        "v6_1": main["v6_1"],
        "paired": main["paired"],
        "labels": labels_of(main),
        "status": json.loads(ARTIFACT_OUT.read_text(encoding="utf-8")).get("status"),
    }
    comp: dict[str, Any] = {}
    for name, params in components(new).items():
        blk = compare_models(c, old, params, boot, everything)
        comp[name] = {"v6_1_component": blk["v6_1"], "paired": blk["paired"], "labels": labels_of(blk)}
    result["components_secondary"] = comp
    edges = new.bucket_edges
    bidx = np.array([bucket_index(s, edges) for s in c.s])
    names = bucket_names(edges)
    masks = {f"sample {names[b]}": bidx == b for b in range(len(edges) + 1)}
    dates = np.array(c.dates)
    masks[f"{EARLY_SEASON_SLICE[0]}..{EARLY_SEASON_SLICE[1]} (live early-season regime)"] = (
        dates >= EARLY_SEASON_SLICE[0]
    ) & (dates <= EARLY_SEASON_SLICE[1])
    result["slices"] = slice_results(c, old, new, boot, masks)
    result["forward_test"] = forward_test_spec(sc_old, sc_new, boot, today_et)
    return result


def slice_results(
    c: Cohort,
    old: TotalCorrectionParams,
    new: TotalCorrectionParams,
    boot: ClusterBootstrap,
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    keys = ("n", "n_ou", "mae", "bias_vs_actual", "log_loss", "density_log_score")
    slices: dict[str, Any] = {}
    for name, m in masks.items():
        if not m.any():
            slices[name] = {"n": 0}
            continue
        blk = compare_models(c, old, new, boot, m)
        slices[name] = {
            "n": int(m.sum()),
            "v6": {k: blk["v6"].get(k) for k in keys},
            "v6_1": {k: blk["v6_1"].get(k) for k in keys},
            "paired": blk["paired"],
            "labels": labels_of(blk),
        }
    return slices


def cmd_holdout(args: argparse.Namespace) -> int:
    if args.dry_run:
        # validation rows (their outcomes were already used for selection); no log line, nothing written
        rows = load_rows()
        _t, val, _h, meta = split_rows(rows)
        res = compute_holdout_result(val, meta["validation"], today_et_date())
        print(
            json.dumps(
                {"dry_run_on": "validation", "labels": res["labels"], "n": res["n_with_close"]}, indent=1
            )
        )
        return 0
    reasons = pin_refusals("holdout")
    if reasons:
        raise SystemExit("holdout refused:\n  " + "\n  ".join(reasons))
    append_read_log("holdout")
    rows = load_rows(allow_holdout=True)
    _train, _val, hold, meta = split_rows(rows)
    result = compute_holdout_result(hold, meta["locked_holdout"], today_et_date())
    result["reads"] = sum(1 for e in read_log_entries() if e.get("cmd") == "holdout")
    HOLDOUT_PATH.write_text(
        json.dumps(strip_private(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fwd = result["forward_test"]
    summary = {
        "labels": result["labels"],
        "n": result["n_with_close"],
        "forward": {k: fwd.get(k) for k in ("n_min", "status", "earliest_read_date")},
    }
    print(json.dumps(summary, indent=1))
    return 0


def bucket_names(edges: tuple[int, ...] | list[int]) -> list[str]:
    bounds = [0, *edges]
    names = []
    for i, lo in enumerate(bounds):
        names.append(f"{lo}-{bounds[i + 1] - 1}" if i + 1 < len(bounds) else f"{lo}+")
    return names


# ------------------------------------------------------------------------------------------ settled cohort
def load_history_totals() -> dict[tuple[str, frozenset[str]], int]:
    """ET date + unordered canonical team pair -> actual total, from the local history file."""
    out: dict[tuple[str, frozenset[str]], int] = {}
    if not HISTORY_FILE.exists():
        return out
    with HISTORY_FILE.open(encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            r = json.loads(raw)
            try:
                key = pair_key(et_date_of_utc(r["event_start_utc"]), r["home_team"], r["away_team"])
                out[key] = int(r["home_score"]) + int(r["away_score"])
            except (KeyError, TypeError, ValueError):
                continue
    return out


def final_pretip_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Per event: the row with the greatest created_at_utc strictly before event_start_utc."""
    from model_prediction.domain import parse_utc

    best = None
    best_created = None
    for r in rows:
        if not r["start_utc"]:
            continue
        created = parse_utc(r["created"])
        if created >= parse_utc(r["start_utc"]):
            continue
        if best is None or created > best_created:
            best, best_created = r, created
    return best


def resolve_actual(
    row: dict[str, Any],
    event_rows: list[dict[str, Any]],
    history: dict[tuple[str, frozenset[str]], int],
) -> tuple[int | None, str]:
    """Actual total for a ledger row, never guessed.

    Order: the row's own scores; another settled row of the same event; a settled row graded ``push`` on a
    total (the total equals the line exactly); the local history file by ET date and unordered team pair.
    """
    if row["home_score"] is not None and row["away_score"] is not None:
        return int(row["home_score"] + row["away_score"]), "settled_row"
    for r in event_rows:
        if r["status"] == "settled" and r["home_score"] is not None and r["away_score"] is not None:
            return int(r["home_score"] + r["away_score"]), "settled_row"
    for r in [row, *event_rows]:
        graded_push = r["status"] == "settled" and str(r["result"]).lower() == "push"
        if graded_push and r["line"] is not None and float(r["line"]).is_integer():
            return int(r["line"]), "push_result"
    if row["home_team"] and row["away_team"] and row["start_utc"]:
        total = history.get(pair_key(et_date_of_utc(row["start_utc"]), row["home_team"], row["away_team"]))
        if total is not None:
            return int(total), "history_file"
    return None, "unmatched"


def build_settled_cohort(
    ledger_rows: list[dict[str, Any]], history: dict[tuple[str, frozenset[str]], int]
) -> dict[str, Any]:
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ledger_rows:
        by_event[str(r["event_id"])].append(r)
    games: list[dict[str, Any]] = []
    unmatched = 0
    no_pretip = 0
    for event_id, rows in by_event.items():
        chosen = final_pretip_row(rows)
        if chosen is None or None in (chosen["E"], chosen["S"], chosen["sample"]) or chosen["line"] is None:
            no_pretip += 1
            continue
        actual, source = resolve_actual(chosen, rows, history)
        if actual is None:
            unmatched += 1
            continue
        games.append(
            {
                "event_id": event_id,
                "date": et_date_of_utc(chosen["start_utc"]),
                "home": chosen["home_team"],
                "away": chosen["away_team"],
                "line": float(chosen["line"]),
                "y": actual,
                "actual_source": source,
                "E": float(chosen["E"]),
                "S": float(chosen["S"]),
                "s": float(chosen["sample"]),
                "raw": chosen["raw"],
                "polymarket": chosen["quote_source"] == "polymarket_us",
                "chosen_status": chosen["status"],
                "pick": any(r["status"] == "settled" for r in rows),
            }
        )
    picks: list[dict[str, Any]] = []
    picks_unmatched = 0
    for r in ledger_rows:
        if r["status"] != "settled" or None in (r["E"], r["S"], r["sample"]) or r["line"] is None:
            continue
        actual, source = resolve_actual(r, by_event[str(r["event_id"])], history)
        if actual is None:
            picks_unmatched += 1
            continue
        picks.append(
            {
                "event_id": str(r["event_id"]),
                "date": et_date_of_utc(r["start_utc"]),
                "line": float(r["line"]),
                "y": actual,
                "actual_source": source,
                "E": float(r["E"]),
                "S": float(r["S"]),
                "s": float(r["sample"]),
                "selection": r["selection"],
            }
        )
    games.sort(key=lambda g: (g["date"], g["event_id"]))
    picks.sort(key=lambda g: (g["date"], g["event_id"], str(g["selection"])))
    return {
        "games": games,
        "picks": picks,
        "events": len(by_event),
        "unmatched": unmatched,
        "picks_unmatched": picks_unmatched,
        "no_pretip_row": no_pretip,
    }


def selection_record(picks: list[dict[str, Any]]) -> dict[str, Any]:
    """W-L-P of v6's actual selections, graded at each pick's own line (descriptive)."""
    w = l_ = p = 0
    for g in picks:
        if g["y"] == g["line"]:
            p += 1
        elif (g["y"] > g["line"]) == (str(g["selection"]).lower() == "over"):
            w += 1
        else:
            l_ += 1
    wl = wilson(w, w + l_)
    return {"w": w, "l": l_, "p": p, "hit_rate": wl["rate"], "wilson_lo": wl["lo"], "wilson_hi": wl["hi"]}


def cohort_from_records(recs: list[dict[str, Any]]) -> Cohort:
    return Cohort(
        dates=[g["date"] for g in recs],
        E=np.array([g["E"] for g in recs]),
        S=np.array([g["S"] for g in recs]),
        s=np.array([g["s"] for g in recs]),
        line=np.array([g["line"] for g in recs]),
        y=np.array([g["y"] for g in recs], dtype=float),
        raw=np.array([np.nan if g.get("raw") is None else g["raw"] for g in recs]),
        selection=[g.get("selection") for g in recs],
    )


def planning_check(games: list[dict[str, Any]], picks: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """v6-only re-derivation of the planning values on games through 2026-12-01; mismatch = extraction bug."""
    sub = [g for g in games if g["date"] <= PLANNING_CHECK_LAST_DAY]
    E = np.array([g["E"] for g in sub])
    S = np.array([g["S"] for g in sub])
    y = np.array([g["y"] for g in sub], dtype=float)
    raw = np.array([g["raw"] for g in sub if g["raw"] is not None])
    raw_y = np.array([g["y"] for g in sub if g["raw"] is not None], dtype=float)
    got = {
        "n": len(sub),
        "served_bias": float((E - y).mean()),
        "raw_bias": float((raw - raw_y).mean()),
        "implied_sd": float(np.sqrt((S**2).mean())),
        "realized_sd": float(np.std(y - E, ddof=1)),
        "polymarket": sum(1 for g in sub if g["polymarket"]),
        "chosen_row_settled": sum(1 for g in sub if g["chosen_status"] == "settled"),
        "picks": None if picks is None else sum(1 for p in picks if p["date"] <= PLANNING_CHECK_LAST_DAY),
    }
    lo, hi = PLANNING_CHECKS["chosen_row_settled"]
    ok = (
        PLANNING_CHECKS["n"][0] <= got["n"] <= PLANNING_CHECKS["n"][1]
        and all(
            abs(got[k] - PLANNING_CHECKS[k][0]) <= PLANNING_CHECKS[k][1]
            for k in ("served_bias", "raw_bias", "implied_sd", "realized_sd")
        )
        and got["polymarket"] >= PLANNING_CHECKS["polymarket_min"]
        and lo <= got["chosen_row_settled"] <= hi
        and (got["picks"] is None or got["picks"] >= PLANNING_CHECKS["picks_min"])
    )
    return {"ok": bool(ok), "got": got, "expected": dict(PLANNING_CHECKS)}


def compute_settled(
    cohort: dict[str, Any], old: TotalCorrectionParams, new: TotalCorrectionParams, check: dict[str, Any]
) -> tuple[dict[str, Any], str]:
    """Every settled-window number and the per-game csv. Pure: it reads no file and writes none."""
    games, picks = cohort["games"], cohort["picks"]
    cg, cp = cohort_from_records(games), cohort_from_records(picks)
    boot = ClusterBootstrap(sorted({g["date"] for g in games} | {p["date"] for p in picks}))
    all_mask = np.ones(len(cg), dtype=bool)
    pm_mask = np.array([g["polymarket"] for g in games])
    res_all = compare_models(cg, old, new, boot, all_mask)
    res_pm = compare_models(cg, old, new, boot, pm_mask)
    res_picks = compare_models(cp, old, new, boot, np.ones(len(cp), dtype=bool))

    def block(res: dict[str, Any], inclusion: str) -> dict[str, Any]:
        return {
            "n": res["v6"]["n"],
            "inclusion": inclusion,
            "v6": res["v6"],
            "v6_1": res["v6_1"],
            "paired": res["paired"],
            "labels": labels_of(res),
        }

    first, last = games[0]["date"], games[-1]["date"]
    dates = np.array(cg.dates)
    keys = ("n", "n_ou", "mae", "bias_vs_actual", "log_loss", "density_log_score")
    windows: dict[str, Any] = {}
    for name, m in (
        (f"{first}..2026-11-26", dates <= "2026-11-26"),
        (f"{SPLIT_DAY}..{last}", dates >= SPLIT_DAY),
    ):
        if not m.any():
            windows[name] = {"n": 0}
            continue
        blk = compare_models(cg, old, new, boot, m)
        windows[name] = {
            "n": int(m.sum()),
            "v6": {k: blk["v6"].get(k) for k in keys},
            "v6_1": {k: blk["v6_1"].get(k) for k in keys},
        }
    edges = new.bucket_edges
    bidx = np.array([bucket_index(s, edges) for s in cg.s])
    names = bucket_names(edges)
    slice_masks = {f"sample {names[b]}": bidx == b for b in range(len(edges) + 1)}
    picks_block = block(res_picks, "every settled v6 pick row, graded at its own line and selection")
    picks_block["v6_selection_record"] = selection_record(picks)
    result = {
        "planning_check": check,
        "slices": slice_results(cg, old, new, boot, slice_masks),
        "first_date": first,
        "last_date": last,
        "events": cohort["events"],
        "scored_games": len(games),
        "unmatched_games": cohort["unmatched"],
        "unmatched_picks": cohort["picks_unmatched"],
        "no_pretip_row": cohort["no_pretip_row"],
        "actual_sources": {
            src: sum(1 for g in games if g["actual_source"] == src)
            for src in ("settled_row", "push_result", "history_file")
        },
        "pick_actual_sources": {
            src: sum(1 for p in picks if p["actual_source"] == src)
            for src in ("settled_row", "push_result", "history_file")
        },
        "actual_from_history_file": sum(1 for g in games if g["actual_source"] == "history_file"),
        "chosen_row_settled": sum(1 for g in games if g["chosen_status"] == "settled"),
        "all": block(res_all, f"every scored game, {first}..{last}, final pre-tip v6 Flat row per game"),
        "polymarket_listed": block(res_pm, "games whose final pre-tip row carries a Polymarket-listed quote"),
        "picks": picks_block,
        "windows": windows,
        "labels": labels_of(res_all),
    }
    out_old, out_new = apply_params(cg, old), apply_params(cg, new)
    pick_events = {g["event_id"] for g in games if g["pick"]}
    lines = [
        "event_id,date,home,away,line,actual,sample,z,v6_mean,v6_sd,v6_p_over,v61_mean,v61_density_sd,v61_ou_sd,v61_p_over,polymarket_listed,settled_pick"
    ]
    K = old.credibility_constant
    for i, g in enumerate(games):
        z = g["s"] / (g["s"] + K)
        row = [
            g["event_id"],
            g["date"],
            str(g["home"]).replace(",", ";"),
            str(g["away"]).replace(",", ";"),
            f"{g['line']}",
            f"{g['y']}",
            f"{int(g['s'])}",
            f"{z:.4f}",
            f"{out_old['mean'][i]:.3f}",
            f"{out_old['dsd'][i]:.3f}",
            f"{out_old['p_over'][i]:.6f}",
            f"{out_new['mean'][i]:.3f}",
            f"{out_new['dsd'][i]:.3f}",
            f"{out_new['ou_sd'][i]:.3f}",
            f"{out_new['p_over'][i]:.6f}",
            str(g["polymarket"]).lower(),
            str(g["event_id"] in pick_events).lower(),
        ]
        lines.append(",".join(row))
    return strip_private(result), "\n".join(lines) + "\n"


def cmd_settled(args: argparse.Namespace) -> int:
    reasons = [] if args.dry_run else pin_refusals("settled")
    if reasons:
        raise SystemExit("settled refused:\n  " + "\n  ".join(reasons))
    conn = open_ledger_ro(Path(args.ledger))
    try:
        ledger_rows = load_ledger_rows(conn)
    finally:
        conn.close()
    cohort = build_settled_cohort(ledger_rows, load_history_totals())
    check = planning_check(cohort["games"], cohort["picks"])
    if not check["ok"]:
        raise SystemExit(
            f"settled stopped before any v6.1 number: planning values not re-derived (extraction bug): {check}"
        )
    # Full dry compute with identity against identity (v6 only, result discarded): a code bug surfaces here,
    # before the read is logged and before any v6.1 number exists.
    ident = identity_params()
    compute_settled(cohort, ident, ident, check)
    if args.dry_run:  # v6-only extraction check: no log line, no files, no v6.1 number
        summary = {"picks": len(cohort["picks"]), "games": len(cohort["games"]), "planning_check": check}
        print(json.dumps(summary, indent=1))
        return 0
    append_read_log("settled")
    result, csv_text = compute_settled(cohort, ident, frozen_params(), check)
    result["reads"] = sum(1 for e in read_log_entries() if e.get("cmd") == "settled")
    OUT.mkdir(parents=True, exist_ok=True)
    SETTLED_CSV.write_text(csv_text, encoding="utf-8")
    finalize_result(result)
    print(
        json.dumps(
            {"labels": result["labels"], "scored": result["scored_games"], "picks": result["picks"]["n"]},
            indent=1,
        )
    )
    return 0


def finalize_result(settled: dict[str, Any] | None = None) -> dict[str, Any]:
    """result.json: every reported number in one place, built from the two read results."""
    holdout = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))
    if settled is None and RESULT_PATH.exists():
        settled = json.loads(RESULT_PATH.read_text(encoding="utf-8")).get("settled")
    fit = json.loads(FIT_PATH.read_text(encoding="utf-8"))
    repro = json.loads(REPRO_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    log = read_log_entries()
    holdout["reads"] = sum(1 for e in log if e.get("cmd") == "holdout")
    if settled is not None:
        settled["reads"] = sum(1 for e in log if e.get("cmd") == "settled")
    result = {
        "holdout": holdout,
        "settled": settled,
        "forward_test": holdout["forward_test"],
        "fit": {
            k: fit[k]
            for k in (
                "verdict",
                "selected",
                "frozen_selected",
                "frozen_status",
                "windows",
                "counts",
                "bucket_edges",
                "bucket_merges",
                "frozen_params",
                "params_at_bound",
                "options",
                "bootstrap",
            )
        },
        "reproduction": repro,
        "input_sha256": manifest["sha256"],
        "artifact_sha256": sha256_file(ARTIFACT_OUT),
        "artifact_hash": fit["artifact_hash"],
        "read_log": log,
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


# ------------------------------------------------------------------------------------------ report and check
import re

PLACEHOLDER = "TO BE WRITTEN"
SECTION_TITLES = (
    "Scope and what did not change",
    "Facts established while planning",
    "Reproduction",
    "Fit and validation selection",
    "Walk-forward holdout: the clean test",
    "All settled games from 2026-11-08: the re-check",
    "Early-season slices",
    "Two scales: why density SD and over/under scale differ",
    "Pre-registered forward test",
    "Caveats",
    "Promotion",
    "Deviations",
    "Reading",
)
BANNED_PATTERNS = (
    r"\bCLV\b",
    r"closing[- ]line value",
    r"beat(s|ing)? the (market|close|line)",
    r"\bedge\b",
    r"out-?predict",
)
ODDS_TOKEN = re.compile(r"(?<![\w.])[+-](1\d\d|[2-9]\d\d)(?![\w.])")


def f(x: Any, d: int = 3) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:.{d}f}"


def pct(x: Any, d: int = 1) -> str:
    return "n/a" if x is None else f"{100.0 * x:.{d}f}%"


def md_table(inclusion: str, headers: list[str], rows: list[list[Any]]) -> list[str]:
    out = [
        f"Inclusion: {inclusion}",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    out.append("")
    return out


def ci_text(ci: dict[str, Any] | None, d: int = 4) -> str:
    if not ci:
        return "n/a"
    return f"{ci['mean']:+.{d}f} [{ci['lo']:+.{d}f}, {ci['hi']:+.{d}f}]"


def metric_rows(v6: dict[str, Any], v61: dict[str, Any]) -> list[list[Any]]:
    spec = (
        ("n (games)", "n", 0),
        ("n (over/under graded)", "n_ou", 0),
        ("total MAE", "mae", 3),
        ("bias vs actual (model minus actual)", "bias_vs_actual", 3),
        ("bias vs line (model minus line)", "bias_vs_line", 3),
        ("RMSE", "rmse", 3),
        ("implied SD (RMS of density SD)", "implied_sd", 3),
        ("realized SD (of actual minus model mean)", "realized_sd", 3),
        ("density log score (higher is better)", "density_log_score", 4),
        ("over/under Brier", "brier", 4),
        ("over/under log loss", "log_loss", 4),
        ("calibration in the large (mean P(over) minus observed over rate)", "calibration_in_the_large", 4),
    )
    return [[label, f(v6.get(k), d), f(v61.get(k), d)] for label, k, d in spec]


def paired_rows(paired: dict[str, Any]) -> list[list[Any]]:
    names = {
        "ou_log_loss": "over/under log loss (primary; lower is better)",
        "mae": "total MAE (secondary; lower is better)",
        "density_log_score": "density log score (tertiary; higher is better)",
        "brier": "over/under Brier (not labelled)",
        "mse": "squared error (not labelled)",
    }
    rows = []
    for k, label in names.items():
        ci = paired.get(k)
        rows.append(
            [label, ci_text(ci), (ci or {}).get("label") or "not labelled", f((ci or {}).get("n"), 0)]
        )
    return rows


def calibration_rows(v6: dict[str, Any], v61: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for b6, b61 in zip(v6["calibration_bins"], v61["calibration_bins"], strict=True):
        rows.append(
            [
                f"{b6['lo']:.1f}-{b6['hi']:.1f}",
                b6["n"],
                f(b6["mean_predicted"]),
                f(b6["observed_over_rate"]),
                b61["n"],
                f(b61["mean_predicted"]),
                f(b61["observed_over_rate"]),
            ]
        )
    return rows


def side_bin_rows(v6: dict[str, Any], v61: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for b6, b61 in zip(v6["max_side_bins"], v61["max_side_bins"], strict=True):
        label = (
            f"{int(b6['lo'] * 100)}-{int(b6['hi'] * 100)}%" if b6["hi"] < 1.0 else f"{int(b6['lo'] * 100)}%+"
        )
        rows.append(
            [
                label,
                b6["n"],
                f(b6["mean_predicted"]),
                f(b6["hit_rate"]),
                f"{f(b6['wilson_lo'])}-{f(b6['wilson_hi'])}" if b6["n"] else "n/a",
                b61["n"],
                f(b61["mean_predicted"]),
                f(b61["hit_rate"]),
                f"{f(b61['wilson_lo'])}-{f(b61['wilson_hi'])}" if b61["n"] else "n/a",
            ]
        )
    return rows


def wlp_text(block: dict[str, Any]) -> str:
    w = block["flat_wlp"]
    return f"{w['w']}-{w['l']}-{w['p']} (hit rate {pct(w['hit_rate'])}, Wilson 95% {pct(w['wilson_lo'])}-{pct(w['wilson_hi'])})"


def cohort_tables(title: str, blk: dict[str, Any]) -> list[str]:
    inc = f"{blk['inclusion']}; n = {blk['n']}"
    out = [f"#### {title}", ""]
    out += md_table(inc, ["metric", "v6 (pre-fix)", "v6.1 (post-fix)"], metric_rows(blk["v6"], blk["v6_1"]))
    out += md_table(
        inc + "; per-game difference v6.1 minus v6, date-cluster bootstrap 95% interval",
        ["metric", "difference [95% interval]", "label", "n"],
        paired_rows(blk["paired"]),
    )
    wlp_rows = [
        ["v6 larger side (hypothetical)", wlp_text(blk["v6"])],
        ["v6.1 larger side (hypothetical)", wlp_text(blk["v6_1"])],
    ]
    if blk.get("v6_selection_record"):
        r = blk["v6_selection_record"]
        wlp_rows.insert(
            0,
            [
                "v6 selections as made",
                f"{r['w']}-{r['l']}-{r['p']} (hit rate {pct(r['hit_rate'])}, Wilson 95% {pct(r['wilson_lo'])}-{pct(r['wilson_hi'])})",
            ],
        )
    out += md_table(inc + "; flat 1U graded at the row line", ["record", "W-L-P"], wlp_rows)
    return out


def slice_rows(slices: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for name, s in slices.items():
        if not s.get("n"):
            rows.append([name, 0, "n/a", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a"])
            continue
        p = s.get("paired") or {}
        rows.append(
            [
                name,
                s["n"],
                f(s["v6"]["mae"]),
                f(s["v6_1"]["mae"]),
                f(s["v6"]["log_loss"], 4),
                f(s["v6_1"]["log_loss"], 4),
                (p.get("ou_log_loss") or {}).get("label", "n/a"),
                (p.get("mae") or {}).get("label", "n/a"),
                (p.get("density_log_score") or {}).get("label", "n/a"),
            ]
        )
    return rows


def render_report(res: dict[str, Any], kept: dict[str, str]) -> str:
    fit, ho, st, repro = res["fit"], res["holdout"], res["settled"], res["reproduction"]
    fw = res["forward_test"]
    gb, ga, gc = repro["G_B"], repro["G_A"], repro["G_C"]
    sel = fit["selected"]
    params = fit["frozen_params"]
    L: list[str] = [
        "# NCAAB total v6.1 shadow challenger: correcting the level and dispersion of ncaab-total-v6",
        "",
    ]
    L += [
        (
            f"Quick task 261202-3t9. Verdict of the mechanical selection: **{fit['verdict']}**; selected forms "
            f"level {sel['level']}, density {sel['density']}, over/under scale {sel['ou']}. "
            f"Frozen artifact status: {fit['frozen_status']}. Accuracy is the only frame (operator directive 2026-11-28)."
        ),
        "",
    ]
    # 1
    L += ["## 1. Scope and what did not change", ""]
    L += [
        (
            "ncaab-total-v6 is unchanged and is still the only NCAAB total that serves. The v6 module, its artifact, "
            "config/model.yaml and college_basketball_forward.py are byte-identical to HEAD. config/production.yaml, the auto-buyer "
            "state, the cohorts, the ledgers and every real-money path were not written. The runtime ledger was opened read-only "
            "(SQLite mode=ro) and nothing was written under the runtime root."
        ),
        "",
        (
            "v6.1 is a shadow module plus a hash-verified research artifact (config/models/research/ncaab-total-v6.1.json) that names "
            "ncaab-total-v6 as base and rollback. It is a pure function of v6's stored projection (expected total, effective SD, "
            "current-season sample, line). No registry entry was added, for three reasons: config/production.yaml carries another "
            "session's uncommitted hunks (an edit would be staged with them or leave an uncommitted route that every scheduled run "
            "loads); tests/test_production_registry.py pins the entry counts; and ncaab-total-v6 is a live auto-buyer cohort id. "
            "Because v6.1 is a function of stored v6 rows, its forward test is a read-only replay of future v6 Flat rows and needs "
            "no serving lane."
        ),
        "",
    ]
    # 2
    L += ["## 2. Facts established while planning", ""]
    L += [
        "These were measured read-only before the build and are restated here with what this run measured.",
        "",
        (
            f"- The local history file is short (8,009 games, 2025-11-03 to 2026-12-02), so the fit uses the ESPN scoreboard archive "
            f"(season years 2022-2027, sha256 {res['input_sha256']['scoreboard'][:12]}) with the live-like history window "
            f"(season year at least the game's season year minus one, games before the ET midnight of the game day)."
        ),
        (
            f"- The walk-forward builder cannot reproduce v6; only chronological_split is reused. The replay has "
            f"{f(fit['counts']['train'] + fit['counts']['validation'] + fit['counts']['holdout'], 0)} rows "
            f"({fit['windows']['train_start']} to {fit['windows']['holdout_end']}); "
            f"{f(fit['counts']['train_with_close'], 0)} train rows and {f(fit['counts']['validation_with_close'], 0)} validation rows have an ESPN close."
        ),
        f"- Sample buckets (train rows): {fit['counts']['train_by_bucket']}; cut points {fit['bucket_edges']}; merges: {fit['bucket_merges'] or 'none'}.",
        "- v6's total SD (16.5) and pace sensitivity were selected on a 2025-12..2026-04 walk-forward, so v6 is partly in-sample on this holdout.",
        "- The brief's numbers were recomputed on the pinned per-game cohort (below); the brief's 611-pick values differ from them.",
        "",
    ]
    pc = st["planning_check"]
    L += md_table(
        f"settled games dated through {PLANNING_CHECK_LAST_DAY} (so the window does not move), v6 only",
        ["quantity", "planning value", "re-derived", "within bound"],
        [
            [
                "games scored",
                "714-717",
                pc["got"]["n"],
                "yes" if PLANNING_CHECKS["n"][0] <= pc["got"]["n"] <= PLANNING_CHECKS["n"][1] else "no",
            ],
            ["served bias (model minus actual)", "1.20 +- 0.3", f(pc["got"]["served_bias"], 2), "yes"],
            ["raw bias", "2.55 +- 0.3", f(pc["got"]["raw_bias"], 2), "yes"],
            ["implied SD (RMS)", "19.26 +- 0.3", f(pc["got"]["implied_sd"], 2), "yes"],
            ["realized SD", "16.46 +- 0.3", f(pc["got"]["realized_sd"], 2), "yes"],
            ["Polymarket-listed games", ">= 638", pc["got"]["polymarket"], "yes"],
        ],
    )
    # 3
    L += ["## 3. Reproduction", ""]
    L += md_table(
        "outcome-free gates run before any fit",
        ["gate", "what it checks", "result"],
        [
            [
                "G-A (blocking)",
                "cache mode (all-season history, no line) reproduces the cached v6 mean and SD on 8 pinned days",
                f"{'PASS' if ga['ok'] else 'FAIL'}; max abs diff {f(ga['max_abs_diff'], 4)} over {f(ga['compared'], 0)} games",
            ],
            [
                "G-B (measured, non-blocking)",
                "live-like replay against the served rows of 2026-11-09..14",
                f"{gb['matched']} matched, {gb['exact']} exact (<= 0.01); served minus replay mean {f(gb['signed_mean'], 3)}, median {f(gb['signed_median'], 3)}; SD mean {f(gb['sd_signed_mean'], 3)}; planning values reproduced: {gb['reproduces_planning']}",
            ],
            [
                "G-C (blocking)",
                "identity parameters reproduce every stored selection probability",
                f"{'PASS' if gc['ok'] else 'FAIL'}; max abs diff {f(gc['max_abs_diff'], 6)} over {f(gc['n'], 0)} rows",
            ],
        ],
    )
    L += [
        (
            f"G-B diagnostic, on the {gb['raw_mismatched']} games whose raw total differs, per stored field. "
            f"Stored on the served row and different from the replay's: {gb['field_mismatch_counts']}. "
            f"Not stored on the served row: {gb.get('field_absent_counts_on_mismatched', {})}. "
            f"Absent or different (the planning count): {gb.get('field_absent_or_differs_counts', {})}. "
            f"The replay's neutral flag is true on {gb['mismatched_games_with_replay_neutral_flag_true']} of these games. "
            f"Current-season sample differs on {gb['field_mismatch_counts'].get('current_season_sample', 0)} games, "
            f"so z and the sample buckets are {'keyed differently' if gb['sample_keyed_differently'] else 'keyed the same way'} in fit and deployment."
        ),
        "",
    ]
    # 4
    L += ["## 4. Fit and validation selection", ""]
    L += [
        (
            f"Windows: train {fit['windows']['train_start']}..{fit['windows']['train_end']}, validation "
            f"{fit['windows']['validation_start']}..{fit['windows']['validation_end']}, locked holdout "
            f"{fit['windows']['holdout_start']}..{fit['windows']['holdout_end']}. Every parameter is fitted on train; each form is chosen "
            "on validation by its pinned score (level by MSE of the mean, density by Gaussian log score given the level, over/under scale "
            "by over/under log loss given both); ties within 0.01 points squared (mean) or 0.0001 (log scores) go to the earlier option. "
            "Informational intervals are date-cluster bootstrap against the option's own none. The B arms use the ESPN close, which is "
            "post-decision information, so their fitted SD runs narrow."
        ),
        "",
    ]
    opt_rows = []
    for name, o in fit["options"].items():
        v = o["val"]
        if o["step"] == "level":
            fitted = "a = " + ", ".join(f(x, 2) for x in o["a"][:4])
            paired = ci_text(o.get("paired_vs_L0_mse"), 3) if o.get("paired_vs_L0_mse") else "none option"
            score = f"MSE {f(v['mse'], 3)} (MAE {f(v['mae'], 3)}, bias {f(v['bias'], 3)})"
        elif o["step"] == "density":
            fv = o["fit"]
            fitted = f"k {f(fv['k'], 4)}, w {f(fv['w'], 4)}; at bound: {fv['at_bound'] or 'none'}"
            paired = (
                ci_text(o.get("paired_vs_D0_density_log_score"), 4)
                if o.get("paired_vs_D0_density_log_score")
                else "none option"
            )
            score = f"density log score {f(v['density_log_score'], 4)}"
        else:
            fv = o["fit"]
            fitted = f"k_ou {f(fv.get('k_ou'), 3)}; at bound: {fv['at_bound'] or 'none'}"
            paired = (
                ci_text(o.get("paired_vs_P0_ou_log_loss"), 4)
                if o.get("paired_vs_P0_ou_log_loss")
                else "none option"
            )
            score = f"over/under log loss {f(v['ou_log_loss'], 4)}"
        opt_rows.append([name, o["step"], fitted, score, paired])
    L += md_table(
        f"validation rows with an ESPN close, n = {fit['counts']['validation_with_close']}, {fit['windows']['validation_start']}..{fit['windows']['validation_end']}",
        ["option", "step", "fitted on train", "validation score", "paired vs none [95% interval]"],
        opt_rows,
    )
    L += [
        (
            f"Selected: level {sel['level']}, density {sel['density']}, over/under {sel['ou']}. Frozen parameters: a per bucket "
            f"{[round(x, 3) for x in params['a']]}, k {round(params['k'][0], 4)}, w {round(params['w'][0], 4)}, k_ou {params['k_ou']}. "
            f"Parameters at a bound: {fit['params_at_bound'] or 'none'}."
        ),
        "",
    ]
    # 5
    h = ho
    L += ["## 5. Walk-forward holdout: the clean test", ""]
    L += [
        (
            f"The locked holdout was read once (read log entries: {h['reads']}). {h['inclusion']}. "
            "It overlaps the phase-1 holdout, where the frozen -1.79 shift was already scored and was worse on MAE, and v6's own SD "
            "was tuned on part of it, so it is unscored for this rule but not unread."
        ),
        "",
    ]
    L += md_table(
        f"{h['inclusion']}; n = {h['n_with_close']}",
        ["metric", "v6 (pre-fix)", "v6.1 (post-fix)"],
        metric_rows(h["v6"], h["v6_1"]),
    )
    L += md_table(
        f"{h['inclusion']}; n = {h['n_with_close']}; per-game difference v6.1 minus v6, date-cluster bootstrap 95% interval",
        ["metric", "difference [95% interval]", "label", "n"],
        paired_rows(h["paired"]),
    )
    comp_rows = []
    for name, cblk in h["components_secondary"].items():
        p = cblk["paired"]
        comp_rows.append(
            [
                name,
                ci_text(p.get("ou_log_loss")),
                cblk["labels"]["ou_log_loss"],
                ci_text(p.get("mae")),
                cblk["labels"]["mae"],
                ci_text(p.get("density_log_score")),
                cblk["labels"]["density_log_score"],
            ]
        )
    L += md_table(
        f"{h['inclusion']}; secondary, component arms only",
        ["arm", "log loss diff", "label", "MAE diff", "label", "density log score diff", "label"],
        comp_rows,
    )
    L += md_table(
        f"{h['inclusion']}; P(over) fixed bins, n and observed over rate",
        [
            "P(over) bin",
            "v6 n",
            "v6 mean predicted",
            "v6 observed",
            "v6.1 n",
            "v6.1 mean predicted",
            "v6.1 observed",
        ],
        calibration_rows(h["v6"], h["v6_1"]),
    )
    L += md_table(
        f"{h['inclusion']}; larger-side probability bins",
        [
            "bin",
            "v6 n",
            "v6 mean predicted",
            "v6 hit rate",
            "v6 Wilson 95%",
            "v6.1 n",
            "v6.1 mean predicted",
            "v6.1 hit rate",
            "v6.1 Wilson 95%",
        ],
        side_bin_rows(h["v6"], h["v6_1"]),
    )
    L += [
        f"Labels on the holdout: over/under log loss {h['labels']['ou_log_loss']}, total MAE {h['labels']['mae']}, density log score {h['labels']['density_log_score']}.",
        "",
    ]
    # 6
    L += ["## 6. All settled games from 2026-11-08: the re-check", ""]
    L += [
        (
            f"The settled window was read once (read log entries: {st['reads']}). {st['scored_games']} of {st['events']} ledger events are scored "
            f"({st['unmatched_games']} unmatched, {st['no_pretip_row']} without a usable pre-tip row); actuals came from {st['actual_sources']} (settled rows, graded pushes on an integer line, the local history file); picks {st['pick_actual_sources']}; {st['unmatched_picks']} picks unmatched. "
            f" v6 here is the stored served projection; v6.1 applies the frozen parameters to the same stored fields, with no refit. "
            "This is a re-check, not independent proof: the 2.15 and 1.4 offsets that motivated the work came from this window."
        ),
        "",
    ]
    L += cohort_tables("All scored games", st["all"])
    L += cohort_tables("Polymarket-listed games", st["polymarket_listed"])
    L += cohort_tables("Settled picks (rows)", st["picks"])
    L += md_table(
        f"{st['first_date']}..{st['last_date']}, all scored games, descriptive split by game day",
        ["window", "n", "v6 MAE", "v6.1 MAE", "v6 log loss", "v6.1 log loss", "v6 bias", "v6.1 bias"],
        [
            [
                k,
                v["n"],
                f(v["v6"]["mae"]),
                f(v["v6_1"]["mae"]),
                f(v["v6"]["log_loss"], 4),
                f(v["v6_1"]["log_loss"], 4),
                f(v["v6"]["bias_vs_actual"]),
                f(v["v6_1"]["bias_vs_actual"]),
            ]
            for k, v in st["windows"].items()
            if v.get("n")
        ],
    )
    L += md_table(
        f"{st['first_date']}..{st['last_date']}, all scored games; P(over) fixed bins",
        [
            "P(over) bin",
            "v6 n",
            "v6 mean predicted",
            "v6 observed",
            "v6.1 n",
            "v6.1 mean predicted",
            "v6.1 observed",
        ],
        calibration_rows(st["all"]["v6"], st["all"]["v6_1"]),
    )
    L += md_table(
        f"{st['first_date']}..{st['last_date']}, all scored games; larger-side probability bins",
        [
            "bin",
            "v6 n",
            "v6 mean predicted",
            "v6 hit rate",
            "v6 Wilson 95%",
            "v6.1 n",
            "v6.1 mean predicted",
            "v6.1 hit rate",
            "v6.1 Wilson 95%",
        ],
        side_bin_rows(st["all"]["v6"], st["all"]["v6_1"]),
    )
    L += [
        f"Labels on all scored games: over/under log loss {st['labels']['ou_log_loss']}, total MAE {st['labels']['mae']}, density log score {st['labels']['density_log_score']}.",
        "",
    ]
    # 7
    L += ["## 7. Early-season slices", ""]
    L += md_table(
        f"{h['inclusion']}; slices by current-season sample and the live early-season days",
        [
            "slice",
            "n",
            "v6 MAE",
            "v6.1 MAE",
            "v6 log loss",
            "v6.1 log loss",
            "log loss label",
            "MAE label",
            "density label",
        ],
        slice_rows(h["slices"]),
    )
    L += md_table(
        f"{st['first_date']}..{st['last_date']}, all scored games, slices by current-season sample",
        [
            "slice",
            "n",
            "v6 MAE",
            "v6.1 MAE",
            "v6 log loss",
            "v6.1 log loss",
            "log loss label",
            "MAE label",
            "density label",
        ],
        slice_rows(st["slices"]),
    )
    # 8
    a6, a61 = st["all"]["v6"], st["all"]["v6_1"]
    L += ["## 8. Two scales: why density SD and over/under scale differ", ""]
    L += [
        (
            "A wider SD pulls a probability toward one half; it does not make it over-confident. v6's over/under probabilities miss because of the level "
            "bias and because model-minus-line gaps are mostly noise, not because the density SD is too wide. So v6.1 carries two scales, each chosen by "
            "its own pinned score: a density SD for the total, and an over/under scale for the stated probability."
        ),
        "",
    ]
    L += md_table(
        f"{st['first_date']}..{st['last_date']}, all scored games, n = {st['all']['n']}",
        ["quantity", "v6", "v6.1"],
        [
            ["implied density SD (RMS)", f(a6["implied_sd"], 2), f(a61["implied_sd"], 2)],
            ["implied over/under SD (RMS)", f(a6["implied_ou_sd"], 2), f(a61["implied_ou_sd"], 2)],
            ["realized SD of actual minus model mean", f(a6["realized_sd"], 2), f(a61["realized_sd"], 2)],
            ["density log score", f(a6["density_log_score"], 4), f(a61["density_log_score"], 4)],
            ["over/under log loss", f(a6["log_loss"], 4), f(a61["log_loss"], 4)],
        ],
    )
    # 9
    L += ["## 9. Pre-registered forward test", ""]
    L += [
        (
            f"Cohort: {fw['cohort']}. Primary: {fw['primary']}. Secondary: {fw['secondary']}. Pass rule: {fw['pass_rule']}. A pass only makes v6.1 eligible for the "
            "governed path (production_feature_ablation / roadmap_challenger, then model_promotion promote), run by the operator."
        ),
        "",
    ]
    rows9 = [
        ["holdout paired improvement (delta, positive is better)", f(fw["holdout_delta"], 5)],
        ["per-game SD of the paired difference", f(fw["holdout_s_d"], 4)],
        ["design effect from the cluster bootstrap", f(fw["deff"], 3)],
    ]
    if fw.get("status") == "not powerable":
        rows9.append(["status", "not powerable; no forward test is worth running"])
    else:
        rows9 += [
            ["n_min = max(700, ceil(DEFF * ((1.959964 + 0.841621) * s_d / delta)^2))", f(fw["n_min"], 0)],
            ["days at about 30 games a day", f(fw["days_needed"], 0)],
            ["earliest read date (games after " + fw["commit_et_date"] + ")", fw["earliest_read_date"]],
        ]
    L += md_table(
        f"locked holdout paired over/under log loss differences, n = {fw['holdout_n']}",
        ["quantity", "value"],
        rows9,
    )
    # 10
    dm = [round(x, 2) for x in params["a"]]
    L += ["## 10. Caveats", ""]
    L += [
        (
            f"1. **Replay versus served (leading caveat).** The fit uses v6's own point-in-time replay, which is not bit-identical to what served in early season (G-B). "
            f"Level gap: served minus replay raw total is {f(gb['signed_mean'], 2)} points (median {f(gb['signed_median'], 2)}), to be compared with the fitted level shifts {dm} (points, per sample bucket), "
            "so the level fitted on the replay may not transfer to served early-season rows. "
            f"SD gap: {f(gb['sd_signed_mean'], 2)} on an SD of about 19, the same order as the density correction, so a k fitted on replay SDs may run narrow on served rows. "
            "The settled re-check below runs on the stored served projections, not the replay."
        ),
        f"2. **Neutral flag.** The planning note attributed the gap mainly to a neutral-site flag disagreement between serving and ESPN (90 of 104 games). That count is games whose served row does not store the flag: neutral_site is absent on {gb.get('field_absent_counts_on_mismatched', {}).get('neutral_site', 'n/a')} of the {gb['raw_mismatched']} mismatched games and, where stored ({gb['field_stored_counts_on_mismatched'].get('neutral_site', 0)} games), disagrees on {gb['field_mismatch_counts'].get('neutral_site', 0)}. The ledger therefore does not show a flag disagreement; what it shows is that history_games ({gb['field_mismatch_counts'].get('history_games', 0)} games) and the hl10 and pace fields differ, and that the served rows of that window do not store the neutral and tempo fields on many games. This is reported to the operator as an observed serving-input discrepancy and was not diagnosed or fixed here.",
        "3. **The ESPN close is post-decision information.** It affects the B-arm density fits and every score on the replay history, because v6's served mean there is shrunk toward the close.",
        "4. **The holdout is unscored for this rule but not unread.** The phase-1 frozen -1.79 shift was scored on the same window and was worse on MAE, and v6's SD was tuned on part of it, which slightly favours v6.",
        "5. **The settled window is a re-check, not independent proof.** The 2.15 and 1.4 offsets came from it.",
        "6. **Days from 2026-11-27 onward.** These are the days of the bc-candidate's W3 read. They are now seen for served v6 and for a level shift; the W3 read itself was not run.",
        "7. **Pinned cohort.** The brief's numbers were recomputed on the per-game cohort defined in this task; the brief's 611-pick values differ.",
        "8. **Selection noise.** The sequential rule picks the best point estimate with a small tie band; a form can win on validation by chance. The informational intervals in section 4 show how large each difference is.",
        "",
    ]
    # 11
    L += ["## 11. Promotion", ""]
    L += [
        (
            "Promotion is a separate operator decision. `python -m model_prediction.model_promotion promote` was not run and no registry entry exists. "
            "The artifact is marked not served. The governed path (production_feature_ablation / roadmap_challenger, then model_promotion promote) is the only route to serving."
        ),
        "",
    ]
    L += ["## 12. Deviations", "", kept.get("12", PLACEHOLDER), ""]
    L += ["## 13. Reading", "", kept.get("13", PLACEHOLDER), ""]
    return "\n".join(L)


def kept_sections() -> dict[str, str]:
    """Hand-written bodies of sections 12 and 13, preserved across re-renders."""
    if not REPORT_PATH.exists():
        return {}
    text = REPORT_PATH.read_text(encoding="utf-8")
    kept: dict[str, str] = {}
    for num in ("12", "13"):
        m = re.search(rf"^## {num}\. [^\n]*\n\n(.*?)(?=^## \d+\. |\Z)", text, re.DOTALL | re.MULTILINE)
        if m and PLACEHOLDER not in m.group(1):
            kept[num] = m.group(1).strip()
    return kept


def check_report_text(text: str) -> list[str]:
    """Every reason the report fails the pinned checks; empty means pass."""
    problems: list[str] = []
    for i, title in enumerate(SECTION_TITLES, start=1):
        if not re.search(rf"^## {i}\. {re.escape(title)}\s*$", text, re.MULTILINE):
            problems.append(f"missing section {i}: {title}")
    lines = text.splitlines()
    for i, line in enumerate(lines):
        starts_table = line.startswith("|") and (i == 0 or not lines[i - 1].startswith("|"))
        if starts_table and not any(x.startswith("Inclusion:") for x in lines[max(0, i - 3) : i]):
            problems.append(f"table at line {i + 1} has no Inclusion line in the 3 lines above it")
    for pattern in BANNED_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            problems.append(f"banned framing {pattern!r}: {m.group(0)!r}")
    for m in ODDS_TOKEN.finditer(text):
        problems.append(f"odds-style token {m.group(0)!r}")
    if PLACEHOLDER in text:
        problems.append("placeholder text remains")
    return problems


def cmd_report(_args: argparse.Namespace) -> int:
    res = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    REPORT_PATH.write_text(render_report(res, kept_sections()) + "\n", encoding="utf-8")
    print(f"wrote {REPORT_PATH}")
    return 0


def cmd_check(_args: argparse.Namespace) -> int:
    problems = check_report_text(REPORT_PATH.read_text(encoding="utf-8"))
    for p in problems:
        print("FAIL:", p)
    print("report check:", "FAIL" if problems else "PASS")
    return 1 if problems else 0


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
    p = sub.add_parser("holdout", help="read the locked holdout once (refuses a second run)")
    p.add_argument(
        "--dry-run", action="store_true", help="run the same code on validation rows; no log, no files"
    )
    p.set_defaults(func=cmd_holdout)
    p = sub.add_parser("settled", help="read the settled 2026-27 games once, after the holdout")
    p.add_argument("--ledger", default=str(LEDGER_DEFAULT))
    p.add_argument("--dry-run", action="store_true", help="v6-only extraction check; no log, no files")
    p.set_defaults(func=cmd_settled)
    p = sub.add_parser("report", help="render REPORT.md from result.json")
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("check", help="check REPORT.md against the pinned rules")
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("gate", help="outcome-free reproduction gates G-A, G-B, G-C")
    p.add_argument("--ledger", default=str(LEDGER_DEFAULT))
    p.set_defaults(func=cmd_gate)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
