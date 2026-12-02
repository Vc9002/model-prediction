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
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime
from datetime import time as dtime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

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
        cutoff = datetime.combine(date.fromisoformat(day), dtime.min, tzinfo=EASTERN)
        pre = games[: bisect.bisect_left(starts, cutoff)]
        todays = [g for g in by_day.get(day, []) if int(g.season_year or 0) >= MIN_ROW_SEASON]
        by_season: dict[int, list[Any]] = defaultdict(list)
        for g in todays:
            by_season[int(g.season_year or 0)].append(g)
        for season, group in sorted(by_season.items()):
            hist = pre if mode == "all" else [g for g in pre if int(g.season_year or 0) >= season - 1]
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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("replay", help="v6 point-in-time replay on history before 2026-11-08")
    p.add_argument("--workers", type=int, default=6)
    p.set_defaults(func=cmd_replay)
    p = sub.add_parser("gate", help="outcome-free reproduction gates G-A, G-B, G-C")
    p.add_argument("--ledger", default=str(LEDGER_DEFAULT))
    p.set_defaults(func=cmd_gate)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
