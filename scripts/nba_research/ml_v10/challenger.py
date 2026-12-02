"""nba-ml-v10 shadow challenger: frozen history store, point-in-time features, v9.1 replay, gates.

Quick 261202-ijd. Research only. Nothing here serves, registers or promotes a model, writes under the
runtime root, edits a serving config or touches the network. The ledger is opened read-only (SQLite URI
mode=ro). Accuracy is the only frame: margin and total error, winner-correct rate, Brier, log loss,
calibration.

Subcommands (run from the repo root with the repo venv):
    build-history   frozen union store (deep ESPN archive + live store), canonical team names by team id
    features        point-in-time feature rows for every ET date in [ROW_START, ROW_END) and the live era
    v91-replay      v9.1 reference projections (spread and total engines) on the windowed history
    fit             train fit, validation selection, frozen artifact (never reads a holdout outcome)
    gate            outcome-free gates G-W, G-P, G-H, G-L, C-FUT-a and the availability census
    holdout         the single locked-holdout read (--dry-run: same code on the last 30 validation dates)
    live            the single live-era read (--dry-run: planning check and v10 identity, no ML number)
    report, check   render REPORT.md from the result files and verify it
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import sqlite3
import statistics
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model_prediction.domain import EASTERN, parse_utc
from model_prediction.features.base import FeatureStore, GameRecord
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.nba_ml_v10 import (
    FEATURE_NAMES,
    NO_CALL_REASONS,
    WINDOW_PRIOR_SEASONS,
    FeatureRow,
    NoCall,
    PITViolationError,
    day_features,
    et_date_of,
    postgame_elo_diffs,
    season_of,
    target_from_record,
)
from model_prediction.nba_replay_harness import file_sha256, load_closing_lines
from model_prediction.validation import chronological_split

PLAN_BASE = "807aa0b91f69a8a05b08710e415730d1a74be2dc"
ROW_START = "2010-10-01"
ROW_END = "2026-07-01"  # exclusive: nothing dated on or after this enters any fit, selection or canary
LIVE_START = "2026-11-21"
LIVE_FEATURES_END = "2026-12-01"
SEED = 20261202
BOOT_B = 10_000
LEDGER_DEFAULT = "E:/model-prediction-runtime/ledgers/ledgers.db"
V10_MODEL_ID = "nba-anchor-v10"

SHA_SCOREBOARD = "d1f6852254a5b9e908d3abb1f1f94ba67b9b36f92a0a56a9695c75d97c1351fc"
SHA_CLOSES = "d183855f5a8af88c141a881df571c0eccd368edc094dbd232dc005567f5d6e1d"
SHA_LAB_STORE = "634c8a580978f7c88e96a60ea8f99983ce1b1e75eb4debed3d8a49b934d5473a"
LAB_PINNED_DATES = {
    "2018-12-01": ("served_deep_2019.jsonl", 7),
    "2020-12-22": ("served_deep_2021.jsonl", 2),
    "2022-12-01": ("served_deep_2023.jsonl", 1),
    "2023-12-01": ("served_deep_2024.jsonl", 6),
    "2024-12-01": ("served_deep_2025.jsonl", 10),
    "2025-12-01": ("served_deep_2026.jsonl", 9),
}
KEEP_KEYS = (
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
PROTECTED_DIRTY = (
    "config/production.yaml",
    "src/model_prediction/auto_buyer_worker.py",
    "src/model_prediction/portfolio/auto_executor.py",
    "src/model_prediction/portfolio/nba_ml_v6_paper_trial.py",
)
FEATURE_TOL = 1e-9
LAB_TOL = 0.005


@dataclass(frozen=True)
class Paths:
    """Every path the script reads or writes; resolved from a root so tests can use a temp tree."""

    root: Path

    @property
    def scoreboard(self) -> Path:
        return self.root / "data/research/nba_v10/games/scoreboard_index.jsonl"

    @property
    def closes(self) -> Path:
        return self.root / "data/research/nba_v10/closing_lines/nba_closing_lines_2007_2026.jsonl"

    @property
    def live_store(self) -> Path:
        return self.root / "data/processed/nba/games.jsonl"

    @property
    def work(self) -> Path:
        return self.root / "data/research/nba_ml_v10"

    @property
    def history_root(self) -> Path:
        return self.work / "history_root"

    @property
    def history_games(self) -> Path:
        return self.history_root / "processed/nba/games.jsonl"

    @property
    def build_meta(self) -> Path:
        return self.work / "build_history.json"

    @property
    def feature_rows(self) -> Path:
        return self.work / "feature_rows.jsonl"

    @property
    def features_meta(self) -> Path:
        return self.work / "features_meta.json"

    @property
    def live_feature_rows(self) -> Path:
        return self.work / "live_feature_rows.jsonl"

    @property
    def v91_rows(self) -> Path:
        return self.work / "v91_rows.jsonl"

    @property
    def v91_meta(self) -> Path:
        return self.work / "v91_meta.json"

    @property
    def out(self) -> Path:
        return self.root / "outputs/nba/ml_v10_challenger"

    @property
    def manifest(self) -> Path:
        return self.out / "manifest.json"

    @property
    def reproduction(self) -> Path:
        return self.out / "reproduction.json"

    @property
    def lab_root(self) -> Path:
        return self.root / "data/research/nba_lab_261127/replay_root"

    @property
    def lab_base(self) -> Path:
        return self.root / "data/research/nba_lab_261127/base"

    @property
    def spread_v91(self) -> Path:
        return self.root / "config/models/research/nba-spread-margin-v9-1.json"

    @property
    def total_v91(self) -> Path:
        return self.root / "config/models/research/nba-total-margin-v9-1.json"

    @property
    def spread_v9(self) -> Path:
        return self.root / "config/models/nba-spread-margin-v9.json"

    @property
    def module_file(self) -> Path:
        return self.root / "src/model_prediction/models/nba_ml_v10.py"


def default_paths() -> Paths:
    return Paths(REPO)


# ------------------------------------------------------------------------------------------ small helpers
def sha256_file(path: Path) -> str:
    return file_sha256(path)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def git_hash_object(rel: str) -> str | None:
    path = REPO / rel
    if not path.exists():
        return None
    return subprocess.run(
        ["git", "hash-object", str(path)], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def blackout_guard(now: datetime | None = None) -> None:
    """Heavy steps refuse between 00:20 and 01:20 ET, when scheduled runs hit memory pressure."""
    local = (now or datetime.now(UTC)).astimezone(EASTERN)
    minutes = local.hour * 60 + local.minute
    if 20 <= minutes < 80:
        raise SystemExit("refusing a heavy step between 00:20 and 01:20 ET (scheduled-run memory pressure)")


def check_pinned_inputs(paths: Paths) -> dict[str, str]:
    """sha256 of the pinned planning inputs; raises if any differs from the planning value."""
    expected = {
        "scoreboard_index": (paths.scoreboard, SHA_SCOREBOARD),
        "closing_lines": (paths.closes, SHA_CLOSES),
        "lab_replay_store": (paths.lab_root / "processed/nba/games.jsonl", SHA_LAB_STORE),
    }
    out: dict[str, str] = {}
    for name, (path, want) in expected.items():
        got = sha256_file(path)
        if got != want:
            raise SystemExit(f"{name} sha256 {got} differs from the planning value {want}")
        out[name] = got
    return out


def et_date(start_utc: str) -> str:
    return et_date_of(parse_utc(start_utc))


# ------------------------------------------------------------------------------------------ build-history
def is_modeled_row(r: dict[str, Any]) -> bool:
    """The FeatureStore NBA filters: no preseason, all-star or exhibition games."""
    return str(r.get("season_type")) not in {"preseason", "all-star", "exhibition"} and str(
        r.get("competition_type")
    ) not in {"ALLSTAR", "EXHIBITION"}


def build_union(
    deep_rows: Sequence[dict[str, Any]], live_rows: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Union keyed by event_id; on overlap the live record wins. Names canonicalised by ESPN team id."""
    deep = {str(r["event_id"]): r for r in deep_rows}
    live = {str(r["event_id"]): r for r in live_rows}
    if len(deep) != len(deep_rows) or len(live) != len(live_rows):
        raise ValueError("duplicate event_id inside one source")
    overlap = sorted(set(deep) & set(live))
    differing: list[dict[str, Any]] = []
    for event_id in overlap:
        for key in KEEP_KEYS:
            if deep[event_id].get(key) != live[event_id].get(key):
                differing.append(
                    {
                        "event_id": event_id,
                        "field": key,
                        "deep": deep[event_id].get(key),
                        "live": live[event_id].get(key),
                    }
                )
    merged = {**deep, **live}
    rows = [{k: r.get(k) for k in KEEP_KEYS} for r in merged.values()]
    rows.sort(key=lambda r: (parse_utc(str(r["event_start_utc"])), str(r["event_id"])))
    latest: dict[str, tuple[datetime, str]] = {}
    seen_names: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if not is_modeled_row(r):
            continue  # exhibition teams (other leagues) can reuse a name under another id; they are filtered out anyway
        start = parse_utc(str(r["event_start_utc"]))
        for id_key, name_key in (("home_team_id", "home_team"), ("away_team_id", "away_team")):
            tid, name = str(r[id_key]), str(r[name_key])
            seen_names[tid].add(name)
            if tid not in latest or start >= latest[tid][0]:
                latest[tid] = (start, name)
    canonical = {tid: v[1] for tid, v in latest.items()}
    owners: dict[str, set[str]] = defaultdict(set)
    for tid, name in canonical.items():
        owners[name].add(tid)
    clash = {n: sorted(t) for n, t in owners.items() if len(t) > 1}
    if clash:
        raise ValueError(f"two team ids share a canonical name: {clash}")
    renames = {
        tid: {"canonical": canonical[tid], "names": sorted(names)}
        for tid, names in sorted(seen_names.items())
        if len(names) > 1
    }
    for r in rows:
        r["home_team"] = canonical.get(str(r["home_team_id"]), r["home_team"])
        r["away_team"] = canonical.get(str(r["away_team_id"]), r["away_team"])
        r["home_score"] = int(r["home_score"])
        r["away_score"] = int(r["away_score"])
    name_map = {name: canonical[tid] for tid, names in seen_names.items() for name in names}
    statuses: dict[str, int] = defaultdict(int)
    for r in rows:
        statuses[str(r["status"])] += 1
    meta = {
        "deep_rows": len(deep),
        "live_rows": len(live),
        "union_rows": len(rows),
        "overlap": len(overlap),
        "live_only": len(set(live) - set(deep)),
        "deep_only": len(set(deep) - set(live)),
        "differing_fields": differing,
        "status_counts": dict(sorted(statuses.items())),
        "renames": renames,
        "name_map": dict(sorted(name_map.items())),
        "live_only_event_ids_tail": sorted(set(live) - set(deep))[-5:],
    }
    return rows, meta


def cmd_build_history(args: argparse.Namespace) -> int:
    paths = default_paths()
    pinned = check_pinned_inputs(paths)
    deep = read_jsonl(paths.scoreboard)
    live = read_jsonl(paths.live_store)
    rows, meta = build_union(deep, live)
    payload = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows).encode()
    new_sha = hashlib.sha256(payload).hexdigest()
    if paths.history_games.exists():
        old_sha = sha256_file(paths.history_games)
        if old_sha != new_sha and not args.rebuild:
            print(
                f"refusing to overwrite the frozen history store ({old_sha[:12]} != {new_sha[:12]}); --rebuild"
            )
            return 2
        if old_sha != new_sha:
            print("REBUILD: the frozen history store changes; disclose this in Deviations")
    paths.history_games.parent.mkdir(parents=True, exist_ok=True)
    paths.history_games.write_bytes(payload)
    meta.update(
        {
            "history_store_sha256": new_sha,
            "live_store_sha256_at_build": sha256_file(paths.live_store),
            "scoreboard_sha256": pinned["scoreboard_index"],
        }
    )
    write_json(paths.build_meta, meta)
    print(f"history store: {len(rows)} rows, sha256 {new_sha}")
    print(
        f"deep {meta['deep_rows']} live {meta['live_rows']} overlap {meta['overlap']} live-only "
        f"{meta['live_only']} deep-only {meta['deep_only']} differing {len(meta['differing_fields'])}"
    )
    return 0


# ------------------------------------------------------------------------------------------ rows and split
@dataclass(frozen=True)
class DatedRow:
    date: str
    event_id: str


def season_dates(store: FeatureStore) -> dict[str, list[GameRecord]]:
    """Filtered completed games by ET date in [ROW_START, ROW_END)."""
    by_date: dict[str, list[GameRecord]] = defaultdict(list)
    for game in store.load_games("nba"):
        d = et_date_of(game.start)
        if ROW_START <= d < ROW_END:
            by_date[d].append(game)
    for games in by_date.values():
        games.sort(key=lambda g: g.event_id)
    return dict(sorted(by_date.items()))


def compute_split(by_date: dict[str, list[GameRecord]]) -> dict[str, Any]:
    rows = [DatedRow(d, g.event_id) for d, games in by_date.items() for g in games]
    rows.sort(key=lambda r: (r.date, r.event_id))
    train, validation, holdout, meta = chronological_split(rows)  # type: ignore[type-var]
    dates = sorted(by_date)
    train_dates = sorted({r.date for r in train})
    val_dates = sorted({r.date for r in validation})
    hold_dates = sorted({r.date for r in holdout})
    return {
        "method": meta["method"],
        "train_start": train_dates[0],
        "validation_start": val_dates[0],
        "holdout_start": hold_dates[0],
        "last_date": dates[-1],
        "n_train": len(train),
        "n_validation": len(validation),
        "n_holdout": len(holdout),
        "dates_train": len(train_dates),
        "dates_validation": len(val_dates),
        "dates_holdout": len(hold_dates),
        "train_end": train_dates[-1],
        "validation_end": val_dates[-1],
    }


# ------------------------------------------------------------------------------------------ features
_STORE: FeatureStore | None = None
_BY_DATE: dict[str, list[GameRecord]] = {}


def _init_features_worker(root: str) -> None:
    global _STORE, _BY_DATE
    _STORE = FeatureStore(root)
    _BY_DATE = season_dates(_STORE)


def features_for_dates(
    store: FeatureStore, by_date: dict[str, list[GameRecord]], dates: Sequence[str], with_outcomes: bool
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for d in dates:
        games = by_date[d]
        history = store.games_before("nba", d)
        rows, no_calls = day_features(history, [target_from_record(g) for g in games], d)
        by_id: dict[str, FeatureRow] = {r.event_id: r for r in rows}
        nc: dict[str, NoCall] = {n.event_id: n for n in no_calls}
        post = postgame_elo_diffs(history, games, d) if with_outcomes else {}
        for g in games:
            row: dict[str, Any] = {
                "event_id": g.event_id,
                "date": d,
                "home": g.home_team,
                "away": g.away_team,
                "season_type": g.season_type,
                "season_year": season_of(g.start, g.season_year),
                "event_start_utc": g.event_start_utc,
            }
            feat = by_id.get(g.event_id)
            if feat is not None:
                row.update(
                    {
                        "features": list(feat.values),
                        "no_call": None,
                        "history_max_start_utc": feat.history_max_start_utc,
                        "history_games": feat.history_games,
                        "window_games": feat.window_games,
                        "window_min_season": feat.window_min_season,
                        "league_total_baseline": feat.league_total_baseline,
                    }
                )
            else:
                row.update({"features": None, "no_call": nc[g.event_id].reason})
            if with_outcomes:
                if g.margin == 0:
                    raise ValueError(f"tied game {g.event_id}")
                row.update(
                    {
                        "y_margin": g.margin,
                        "y_total": g.total,
                        "y_home_win": 1 if g.margin > 0 else 0,
                        "elo_diff_post": post.get(g.event_id),
                    }
                )
            out.append(row)
    return out


def _features_chunk(dates: list[str]) -> list[dict[str, Any]]:
    if _STORE is None:
        raise RuntimeError("worker store not initialised")
    return features_for_dates(_STORE, _BY_DATE, dates, with_outcomes=True)


def run_chunks(
    func: Callable[[list[str]], list[dict[str, Any]]],
    init: Callable[..., None],
    initargs: tuple[Any, ...],
    dates: Sequence[str],
    workers: int,
) -> list[dict[str, Any]]:
    chunks = [list(dates[i::48]) for i in range(48)]
    chunks = [c for c in chunks if c]
    if workers <= 1:
        init(*initargs)
        return [row for c in chunks for row in func(c)]
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=initargs) as pool:
        return [row for part in pool.map(func, chunks) for row in part]


def cmd_features(args: argparse.Namespace) -> int:
    blackout_guard()
    paths = default_paths()
    check_pinned_inputs(paths)
    build = read_json(paths.build_meta)
    if sha256_file(paths.history_games) != build["history_store_sha256"]:
        raise SystemExit("history store sha256 differs from build_history.json")
    store = FeatureStore(paths.history_root)
    by_date = season_dates(store)
    split = compute_split(by_date)
    dates = list(by_date)
    if dates[-1] >= ROW_END:
        raise AssertionError("a training row is dated on or after ROW_END")
    rows = run_chunks(_features_chunk, _init_features_worker, (str(paths.history_root),), dates, args.workers)
    closes = load_closing_lines(paths.closes)
    for row in rows:
        c = closes.get(row["event_id"])
        row["line_margin"] = c.home_margin_line if c else None
        row["line_total"] = c.total_line if c else None
    rows.sort(key=lambda r: (r["date"], r["event_id"]))
    n = write_jsonl(paths.feature_rows, rows)
    # live era: features only, no outcomes (the read happens in the live step)
    live_dates = [
        d
        for d in sorted({et_date_of(g.start) for g in store.load_games("nba")})
        if LIVE_START <= d <= args.live_end
    ]
    live_by_date: dict[str, list[GameRecord]] = defaultdict(list)
    for g in store.load_games("nba"):
        d = et_date_of(g.start)
        if LIVE_START <= d <= args.live_end:
            live_by_date[d].append(g)
    for games in live_by_date.values():
        games.sort(key=lambda g: g.event_id)
    live_rows = features_for_dates(store, dict(live_by_date), live_dates, with_outcomes=False)
    n_live = write_jsonl(paths.live_feature_rows, live_rows)
    no_call = defaultdict(int)
    for row in rows:
        if row["no_call"]:
            no_call[row["no_call"]] += 1
    in_split = {"train": 0, "validation": 0, "holdout": 0}
    with_close = {"train": 0, "validation": 0, "holdout": 0}
    for row in rows:
        key = (
            "train"
            if row["date"] < split["validation_start"]
            else "validation"
            if row["date"] < split["holdout_start"]
            else "holdout"
        )
        in_split[key] += 1
        with_close[key] += row["line_margin"] is not None
    meta = {
        "rows": n,
        "rows_no_call": sum(no_call.values()),
        "no_call_by_reason": dict(sorted(no_call.items())),
        "min_date": rows[0]["date"],
        "max_date": rows[-1]["date"],
        "split": split,
        "rows_by_split": in_split,
        "rows_with_close_by_split": with_close,
        "live_rows": n_live,
        "live_end": args.live_end,
        "feature_rows_sha256": sha256_file(paths.feature_rows),
        "live_feature_rows_sha256": sha256_file(paths.live_feature_rows),
        "history_store_sha256": build["history_store_sha256"],
    }
    write_json(paths.features_meta, meta)
    print(json.dumps({k: v for k, v in meta.items() if k != "split"}, indent=1))
    print("split", split)
    return 0


# ------------------------------------------------------------------------------------------ v9.1 replay
class V91Engines:
    """The v9.1 spread and total engines behind one adapter, so the holdout replay and G-H share code."""

    def __init__(self, spread: Any, total: Any, label: str) -> None:
        self.spread = spread
        self.total = total
        self.label = label

    @classmethod
    def from_artifacts(cls, paths: Paths) -> V91Engines:
        from model_prediction.models.nba_v91 import NBAStructuralV91Engine
        from model_prediction.models.ncaab_spread_v6 import load_verified_artifact

        spread = NBAStructuralV91Engine.from_artifact(load_verified_artifact(paths.spread_v91))
        total = NBAStructuralV91Engine.from_artifact(load_verified_artifact(paths.total_v91))
        for eng in (spread, total):
            if eng.market_blend_weight != 0.0:
                raise ValueError("market_blend_weight must be 0")
        return cls(spread, total, "research_artifacts")

    @classmethod
    def from_registry(cls, repo: Path) -> V91Engines:
        from model_prediction.nba_v10_engines import engine_registry

        reg = engine_registry(repo)
        return cls(reg["v91_spread_final"], reg["v91_total_final"], "harness_registry")

    def predict(
        self,
        which: str,
        history: Sequence[GameRecord],
        upcoming: Sequence[UpcomingGame],
        day_games: Sequence[GameRecord],
    ) -> dict[tuple[str, str], Any]:
        engine = self.spread if which == "spread" else self.total
        if hasattr(engine, "predict_games"):
            preds = engine.predict_games(
                history, upcoming, season_types={g.event_id: g.season_type for g in day_games}
            )
        else:
            preds = engine.predict(history, upcoming, list(day_games))
        return {(str(p.event_id), p.market_type): p for p in preds}


def window_history(history: Sequence[GameRecord], season: int) -> list[GameRecord]:
    return [g for g in history if season_of(g.start, g.season_year) >= season - WINDOW_PRIOR_SEASONS]


def v91_rows_for_day(
    engines: V91Engines,
    history: Sequence[GameRecord],
    day_games: Sequence[GameRecord],
    lines: dict[str, Any],
    windowed: bool,
) -> list[dict[str, Any]]:
    """v9.1 projections for one day. Lines are passed to the engine as UpcomingGame fields only."""
    out: list[dict[str, Any]] = []
    by_season: dict[int, list[GameRecord]] = defaultdict(list)
    for g in day_games:
        by_season[season_of(g.start, g.season_year)].append(g)
    for season, games in sorted(by_season.items()):
        hist = window_history(history, season) if windowed else history
        upcoming = [
            UpcomingGame(
                event_id=g.event_id,
                event_start_utc=g.event_start_utc,
                away_team=g.away_team,
                home_team=g.home_team,
                spread_away_line=lines[g.event_id].home_margin_line if g.event_id in lines else 0.0,
                total_line=lines[g.event_id].total_line if g.event_id in lines else 225.0,
            )
            for g in games
        ]
        sp = engines.predict("spread", hist, upcoming, games)
        tt = engines.predict("total", hist, upcoming, games)
        for g in games:
            s_spread = sp.get((g.event_id, "spread"))
            s_ml = sp.get((g.event_id, "moneyline"))
            t_total = tt.get((g.event_id, "total"))
            out.append(
                {
                    "event_id": g.event_id,
                    "date": et_date_of(g.start),
                    "season_year": season,
                    "window_games": len(hist),
                    "v91s_margin": _inf(s_spread, "mean"),
                    "v91s_margin_sd": _inf(s_spread, "sd"),
                    "v91s_p_home_ml": float(s_ml.probabilities["home"]) if s_ml is not None else None,
                    "v91t_total": _inf(t_total, "mean"),
                    "v91t_total_sd": _inf(t_total, "sd"),
                }
            )
    return out


def _inf(pred: Any, key: str) -> float | None:
    if pred is None or not pred.inference_inputs:
        return None
    return float(pred.inference_inputs[key])


_V91_STATE: dict[str, Any] = {}


def _init_v91_worker(root: str, repo: str) -> None:
    paths = Paths(Path(repo))
    store = FeatureStore(root)
    _V91_STATE["store"] = store
    _V91_STATE["by_date"] = season_dates(store)
    _V91_STATE["engines"] = V91Engines.from_artifacts(paths)
    _V91_STATE["lines"] = load_closing_lines(paths.closes)


def _v91_chunk(dates: list[str]) -> list[dict[str, Any]]:
    store: FeatureStore = _V91_STATE["store"]
    out: list[dict[str, Any]] = []
    for d in dates:
        history = store.games_before("nba", d)
        out.extend(
            v91_rows_for_day(
                _V91_STATE["engines"], history, _V91_STATE["by_date"][d], _V91_STATE["lines"], True
            )
        )
    return out


def cmd_v91_replay(args: argparse.Namespace) -> int:
    blackout_guard()
    paths = default_paths()
    check_pinned_inputs(paths)
    meta = read_json(paths.features_meta)
    split = meta["split"]
    store = FeatureStore(paths.history_root)
    by_date = season_dates(store)
    holdout_dates = [d for d in by_date if d >= split["holdout_start"]]
    val_dates = [d for d in by_date if split["validation_start"] <= d < split["holdout_start"]][-30:]
    dates = val_dates + holdout_dates
    rows = run_chunks(
        _v91_chunk, _init_v91_worker, (str(paths.history_root), str(paths.root)), dates, args.workers
    )
    rows.sort(key=lambda r: (r["date"], r["event_id"]))
    n = write_jsonl(paths.v91_rows, rows)
    n_hold = sum(r["date"] >= split["holdout_start"] for r in rows)
    out_meta = {
        "rows": n,
        "holdout_rows": n_hold,
        "dryrun_rows": n - n_hold,
        "holdout_dates": len(holdout_dates),
        "dryrun_dates": len(val_dates),
        "dryrun_first_date": val_dates[0],
        "v91_rows_sha256": sha256_file(paths.v91_rows),
        "spread_artifact_hash": read_json(paths.spread_v91)["artifact_hash"],
        "total_artifact_hash": read_json(paths.total_v91)["artifact_hash"],
        "market_blend_weight": 0.0,
    }
    write_json(paths.v91_meta, out_meta)
    print(out_meta)
    return 0


# ------------------------------------------------------------------------------------------ gates
def record_key(g: GameRecord, name_map: dict[str, str]) -> tuple[Any, ...]:
    return (
        g.event_id,
        g.event_start_utc,
        name_map.get(g.home_team, g.home_team),
        name_map.get(g.away_team, g.away_team),
        g.home_score,
        g.away_score,
        g.season_type,
        g.season_year,
    )


def window_keys(history: Sequence[GameRecord], season: int, name_map: dict[str, str]) -> set[tuple[Any, ...]]:
    return {record_key(g, name_map) for g in window_history(history, season)}


def gate_w(paths: Paths, meta: dict[str, Any]) -> dict[str, Any]:
    rows = read_jsonl(paths.feature_rows)
    bad_pit: list[str] = []
    bad_window: list[str] = []
    no_call_rows: list[dict[str, str]] = []
    after_end = 0
    from model_prediction.models.nba_ml_v10 import et_midnight

    for r in rows:
        if r["date"] >= ROW_END:
            after_end += 1
        if r["no_call"]:
            no_call_rows.append({"event_id": r["event_id"], "date": r["date"], "reason": r["no_call"]})
            continue
        cutoff = et_midnight(r["date"])
        if r["history_max_start_utc"] is None or parse_utc(r["history_max_start_utc"]) >= cutoff:
            bad_pit.append(r["event_id"])
        if r["window_min_season"] != r["season_year"] - WINDOW_PRIOR_SEASONS:
            bad_window.append(r["event_id"])
    by_reason: dict[str, int] = defaultdict(int)
    for n in no_call_rows:
        by_reason[n["reason"]] += 1
    return {
        "ok": not bad_pit and not bad_window and after_end == 0,
        "rows": len(rows),
        "rows_on_or_after_row_end": after_end,
        "history_after_cutoff": bad_pit[:20],
        "window_start_not_y_minus_2": bad_window[:20],
        "no_call_by_reason": dict(sorted(by_reason.items())),
        "no_call_rows": no_call_rows,
        "unknown_reasons": sorted(set(by_reason) - set(NO_CALL_REASONS)),
    }


def live_targets(store: FeatureStore, start: str, end: str) -> dict[str, list[GameRecord]]:
    by_date: dict[str, list[GameRecord]] = defaultdict(list)
    for g in store.load_games("nba"):
        d = et_date_of(g.start)
        if start <= d <= end:
            by_date[d].append(g)
    for games in by_date.values():
        games.sort(key=lambda g: g.event_id)
    return dict(sorted(by_date.items()))


def gate_p(paths: Paths, build: dict[str, Any]) -> dict[str, Any]:
    """Serving-path features (live store) equal training-path features (frozen store) on the live era."""
    name_map: dict[str, str] = build["name_map"]
    frozen = FeatureStore(paths.history_root)
    serving = FeatureStore(paths.root / "data")
    frozen_rows = {r["event_id"]: r for r in read_jsonl(paths.live_feature_rows)}
    by_date = live_targets(serving, LIVE_START, LIVE_FEATURES_END)
    max_diff = 0.0
    games = 0
    identical_dates = 0
    differing: list[dict[str, Any]] = []
    for d, recs in by_date.items():
        hist_live = serving.games_before("nba", d)
        hist_frozen = frozen.games_before("nba", d)
        seasons = {season_of(g.start, g.season_year) for g in recs}
        history_diff: list[str] = []
        for season in seasons:
            a, b = window_keys(hist_live, season, name_map), window_keys(hist_frozen, season, name_map)
            history_diff += sorted({str(k[0]) for k in a ^ b})
        identical = not history_diff
        identical_dates += identical
        rows, no_calls = day_features(hist_live, [target_from_record(g) for g in recs], d)
        got = {r.event_id: r for r in rows}
        nc = {n.event_id: n.reason for n in no_calls}
        for g in recs:
            games += 1
            ref = frozen_rows.get(g.event_id)
            row = got.get(g.event_id)
            if ref is None:
                differing.append({"event_id": g.event_id, "date": d, "issue": "missing in frozen rows"})
                continue
            if (row is None) != (ref["features"] is None) or (
                row is None and nc[g.event_id] != ref["no_call"]
            ):
                differing.append(
                    {
                        "event_id": g.event_id,
                        "date": d,
                        "issue": "no-call mismatch",
                        "history_diff": history_diff,
                    }
                )
                continue
            if row is None:
                continue
            diff = max(abs(x - y) for x, y in zip(row.values, ref["features"], strict=True))
            max_diff = max(max_diff, diff)
            if diff > FEATURE_TOL:
                differing.append(
                    {
                        "event_id": g.event_id,
                        "date": d,
                        "max_abs_diff": diff,
                        "history_record_identical": identical,
                        "history_diff": history_diff,
                    }
                )
    bug = [x for x in differing if x.get("history_record_identical", False) or "issue" in x]
    return {
        "ok": not bug and max_diff <= FEATURE_TOL,
        "games": games,
        "dates": len(by_date),
        "max_abs_diff": max_diff,
        "identical_history_dates": identical_dates,
        "differing": differing,
        "live_store_sha256_at_build": build["live_store_sha256_at_build"],
    }


def gate_h(paths: Paths) -> dict[str, Any]:
    """The replay plumbing reproduces the frozen lab 261127 rows on the 6 pinned dates (full history)."""
    store = FeatureStore(paths.lab_root)
    lines = load_closing_lines(paths.closes)
    lab: dict[str, dict[str, Any]] = {}
    for d, (fname, _n) in LAB_PINNED_DATES.items():
        for r in read_jsonl(paths.lab_base / fname):
            if r["et_date"] == d:
                lab[r["event_id"]] = r

    def run(engines: V91Engines) -> tuple[float, int, list[dict[str, Any]]]:
        worst = 0.0
        n = 0
        detail: list[dict[str, Any]] = []
        all_games = store.load_games("nba")
        for d in LAB_PINNED_DATES:
            day_games = [g for g in all_games if et_date_of(g.start) == d and g.event_id in lab]
            history = store.games_before("nba", d)
            for r in v91_rows_for_day(engines, history, day_games, lines, windowed=False):
                ref = lab[r["event_id"]]
                for mine, theirs in (
                    ("v91s_margin", "v91s_model_margin"),
                    ("v91s_p_home_ml", "v91s_p_home_ml"),
                    ("v91t_total", "v91t_model_total"),
                ):
                    diff = abs(float(r[mine]) - float(ref[theirs]))
                    worst = max(worst, diff)
                    detail.append({"event_id": r["event_id"], "field": mine, "abs_diff": diff})
                n += 1
        return worst, n, detail

    result: dict[str, Any] = {"replay_root_sha256": sha256_file(paths.lab_root / "processed/nba/games.jsonl")}
    engines = V91Engines.from_artifacts(paths)
    worst, n, detail = run(engines)
    result.update(
        {"engines_used": engines.label, "max_abs_diff": worst, "rows": n, "dates": len(LAB_PINNED_DATES)}
    )
    ok = worst <= LAB_TOL and n == sum(v[1] for v in LAB_PINNED_DATES.values())
    result["ok"] = ok
    if not ok:
        reg = V91Engines.from_registry(paths.root)
        w2, n2, _ = run(reg)
        result["registry_fallback"] = {"engines_used": reg.label, "max_abs_diff": w2, "rows": n2}
        result["worst_fields"] = sorted(detail, key=lambda x: -x["abs_diff"])[:10]
    return result


def open_ledger_ro(path: str) -> sqlite3.Connection:
    uri = "file:" + Path(path).as_posix() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def final_pretip_rows(
    conn: sqlite3.Connection, model_id: str, markets: Sequence[str]
) -> dict[tuple[str, str], dict[str, Any]]:
    """Final pre-tip Flat row per (event, market): max created_at strictly before the event start."""
    marks = ",".join("?" for _ in markets)
    query = (
        "select event_id, market_type, event_start_utc, created_at_utc, status, feature_payload_json, "
        "selection, model_probability "
        "from ledger_records where ledger_tier='flat' and sport='nba' and model_id=? "
        f"and market_type in ({marks}) and status in ('settled','superseded')"
    )
    best: dict[tuple[str, str], tuple[datetime, dict[str, Any]]] = {}
    for event_id, market, start, created, status, payload, selection, prob in conn.execute(
        query, (model_id, *markets)
    ):
        # parsed as instants: the lr-v5 rows carry a -0500 offset, the v10 rows a Z suffix
        created_dt, start_dt = parse_utc(created), parse_utc(start)
        if created_dt >= start_dt:
            continue
        key = (str(event_id), str(market))
        if key not in best or created_dt > best[key][0]:
            snap = (json.loads(payload) or {}).get("model_input_snapshot") or {}
            best[key] = (
                created_dt,
                {
                    "event_id": str(event_id),
                    "market": str(market),
                    "event_start_utc": str(start),
                    "created_at_utc": str(created),
                    "status": str(status),
                    "selection": selection,
                    "model_probability": prob,
                    "snapshot": {
                        k: snap.get(k)
                        for k in (
                            "model_mean",
                            "model_source",
                            "anchor_mean",
                            "anchor_source",
                            "blended_mean",
                            "contract_line",
                            "lambda",
                            "sigma",
                            "side",
                            "probability",
                            "decision_time_utc",
                        )
                    },
                },
            )
    return {k: v[1] for k, v in best.items()}


def live_event_dates(rows: dict[tuple[str, str], dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for (event_id, _m), r in rows.items():
        d = et_date(r["event_start_utc"])
        shifted = (parse_utc(r["event_start_utc"]) - timedelta(hours=5)).date().isoformat()
        if d != shifted:
            raise AssertionError(f"ET date rule differs for {event_id}: {d} vs {shifted}")
        out[event_id] = d
    return out


def gate_l(paths: Paths, build: dict[str, Any], ledger: str) -> dict[str, Any]:
    """Replay the underlying engines for the live-era games and compare with the stored model_mean."""
    from model_prediction.models.nba_v9 import NBAStructuralV9Engine

    conn = open_ledger_ro(ledger)
    try:
        rows = final_pretip_rows(conn, V10_MODEL_ID, ("spread", "total"))
    finally:
        conn.close()
    dates = live_event_dates(rows)
    live_events = sorted(e for e, d in dates.items() if LIVE_START <= d <= LIVE_FEATURES_END)
    frozen = FeatureStore(paths.history_root)
    serving = FeatureStore(paths.root / "data")
    engines = V91Engines.from_artifacts(paths)
    v9_payload = json.loads(paths.spread_v9.read_text(encoding="utf-8"))
    v9 = NBAStructuralV9Engine.from_artifact(v9_payload)
    serving_games = {g.event_id: g for g in serving.load_games("nba")}
    frozen_games = {g.event_id: g for g in frozen.load_games("nba")}
    acc: dict[str, dict[str, list[float]]] = {
        m: {"full_store": [], "window": []} for m in ("spread", "total")
    }
    unmatched: dict[str, dict[str, int]] = {m: {"full_store": 0, "window": 0} for m in ("spread", "total")}
    by_day: dict[str, list[str]] = defaultdict(list)
    for e in live_events:
        by_day[dates[e]].append(e)
    for d, events in sorted(by_day.items()):
        for rule, store, games in (("full_store", serving, serving_games), ("window", frozen, frozen_games)):
            history = store.games_before("nba", d)
            day = [games[e] for e in events if e in games]
            seasons = {season_of(g.start, g.season_year) for g in day}
            for season in seasons:
                hist = history if rule == "full_store" else window_history(history, season)
                games_s = [g for g in day if season_of(g.start, g.season_year) == season]
                upcoming = [
                    UpcomingGame(g.event_id, g.event_start_utc, g.away_team, g.home_team, 0.0, 225.0)
                    for g in games_s
                ]
                sp = engines.predict("spread", hist, upcoming, games_s)
                tt = engines.predict("total", hist, upcoming, games_s)
                v9p = {(str(p.event_id), p.market_type): p for p in v9.predict_games(hist, upcoming)}
                for g in games_s:
                    srow = rows[(g.event_id, "spread")]["snapshot"]
                    trow = rows[(g.event_id, "total")]["snapshot"]
                    use_v9 = srow["model_source"] == "nba-spread-margin-v9"
                    pred = (v9p if use_v9 else sp).get((g.event_id, "spread"))
                    mean = _inf(pred, "mean")
                    if mean is None:
                        unmatched["spread"][rule] += 1
                    else:
                        acc["spread"][rule].append(float(srow["model_mean"]) - mean)
                    tmean = _inf(tt.get((g.event_id, "total")), "mean")
                    if tmean is None:
                        unmatched["total"][rule] += 1
                    else:
                        acc["total"][rule].append(float(trow["model_mean"]) - tmean)
    out: dict[str, Any] = {"events": len(live_events), "dates": len(by_day)}
    for market in ("spread", "total"):
        out[market] = {}
        for rule in ("full_store", "window"):
            diffs = acc[market][rule]
            out[market][rule] = {
                "matched": len(diffs),
                "unmatched": unmatched[market][rule],
                "exact": sum(abs(x) <= 0.01 for x in diffs),
                "signed_mean": statistics.fmean(diffs) if diffs else None,
                "signed_median": statistics.median(diffs) if diffs else None,
            }
    out["spread_v9_rows"] = sum(
        rows[(e, "spread")]["snapshot"]["model_source"] == "nba-spread-margin-v9" for e in live_events
    )
    return out


def pinned_c_fut_rows(rows: list[dict[str, Any]], split: dict[str, Any]) -> list[dict[str, Any]]:
    """First validation-date game of each validation season plus the first holdout-date game."""
    val = [r for r in rows if split["validation_start"] <= r["date"] < split["holdout_start"]]
    hold = [r for r in rows if r["date"] >= split["holdout_start"]]
    picked: dict[int, dict[str, Any]] = {}
    for r in sorted(val, key=lambda x: (x["date"], x["event_id"])):
        picked.setdefault(r["season_year"], r)
    first_hold = min(hold, key=lambda x: (x["date"], x["event_id"]))
    return [*picked.values(), first_hold]


def c_fut_a(paths: Paths, split: dict[str, Any]) -> dict[str, Any]:
    """Injecting a row's own game into its history makes day_features raise PITViolationError."""
    rows = read_jsonl(paths.feature_rows)
    store = FeatureStore(paths.history_root)
    games = {g.event_id: g for g in store.load_games("nba")}
    tested: list[dict[str, Any]] = []
    for r in pinned_c_fut_rows(rows, split):
        rec = games[r["event_id"]]
        history = [*store.games_before("nba", r["date"]), rec]
        raised = False
        try:
            day_features(history, [target_from_record(rec)], r["date"])
        except PITViolationError:
            raised = True
        tested.append({"event_id": r["event_id"], "date": r["date"], "raised": raised})
    return {
        "ok": all(t["raised"] for t in tested) and len(tested) >= 5,
        "rows_tested": len(tested),
        "rows": tested,
    }


def availability_census(paths: Paths, rows: list[dict[str, Any]]) -> dict[str, Any]:
    inj = paths.root / "data/research/nba_v10/player/injury_index.jsonl"
    first = last = None
    with inj.open(encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)["game_date"]
            first = d if first is None or d < first else first
            last = d if last is None or d > last else last
    box_ids: set[str] = set()
    with (paths.root / "data/research/nba_v10/games/team_box.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            box_ids.add(str(json.loads(line)["event_id"]))
    live_rows = read_jsonl(paths.live_feature_rows)
    live_ids = {r["event_id"] for r in live_rows}
    live_with_box = len(live_ids & box_ids)
    in_span = sum(first <= r["date"] <= last for r in rows if r["date"] < ROW_END) if first and last else 0
    live_in_span = sum(first <= r["date"] <= last for r in live_rows) if first and last else 0
    return {
        "injury_index_first_game_date": first,
        "injury_index_last_game_date": last,
        "team_box_events": len(box_ids),
        "live_era_games": len(live_ids),
        "live_era_games_with_box_score": live_with_box,
        "live_era_games_inside_injury_index_span": live_in_span,
        "share_of_live_era_games_an_availability_feature_would_serve": (
            live_in_span / len(live_ids) if live_ids else None
        ),
        "training_rows": len(rows),
        "training_rows_inside_injury_index_span": in_span,
        "share_of_training_rows_inside_span": in_span / len(rows) if rows else None,
        "conclusion": "availability features fail closed on every live-era game and before 2021-10; the headline model is team-level",
    }


def cmd_gate(args: argparse.Namespace) -> int:
    paths = default_paths()
    protected_start = {p: git_hash_object(p) for p in PROTECTED_DIRTY}
    pinned = check_pinned_inputs(paths)
    build = read_json(paths.build_meta)
    meta = read_json(paths.features_meta)
    v91 = read_json(paths.v91_meta)
    for label, path, key, src in (
        ("history store", paths.history_games, "history_store_sha256", build),
        ("feature rows", paths.feature_rows, "feature_rows_sha256", meta),
        ("live feature rows", paths.live_feature_rows, "live_feature_rows_sha256", meta),
        ("v91 rows", paths.v91_rows, "v91_rows_sha256", v91),
    ):
        if sha256_file(path) != src[key]:
            raise SystemExit(f"{label} sha256 differs from its recorded value")
    rows = read_jsonl(paths.feature_rows)
    repro: dict[str, Any] = {
        "G_W": gate_w(paths, meta),
        "G_P": gate_p(paths, build),
        "G_H": gate_h(paths),
        "G_L": gate_l(paths, build, args.ledger),
        "C_FUT_A": c_fut_a(paths, meta["split"]),
        "protected_dirty_hashes": protected_start,
    }
    census = availability_census(paths, rows)
    manifest = {
        "plan_base": PLAN_BASE,
        "rows": meta["rows"],
        "rows_no_call": meta["rows_no_call"],
        "no_call_by_reason": meta["no_call_by_reason"],
        "min_date": meta["min_date"],
        "max_date": meta["max_date"],
        "split": meta["split"],
        "rows_by_split": meta["rows_by_split"],
        "rows_with_close_by_split": meta["rows_with_close_by_split"],
        "live_rows": meta["live_rows"],
        "live_end": meta["live_end"],
        "v91_holdout_rows": v91["holdout_rows"],
        "v91_dryrun_rows": v91["dryrun_rows"],
        "v91_dryrun_first_date": v91["dryrun_first_date"],
        "v91_artifact_hashes": {"spread": v91["spread_artifact_hash"], "total": v91["total_artifact_hash"]},
        "union": {k: v for k, v in build.items() if k not in ("renames", "name_map")},
        "renames": build["renames"],
        "availability_census": census,
        "sha256": {
            "scoreboard_index": pinned["scoreboard_index"],
            "closing_lines": pinned["closing_lines"],
            "live_store_at_build": build["live_store_sha256_at_build"],
            "history_store": build["history_store_sha256"],
            "feature_rows": meta["feature_rows_sha256"],
            "live_feature_rows": meta["live_feature_rows_sha256"],
            "v91_rows": v91["v91_rows_sha256"],
            "nba_ml_v10_py": sha256_file(paths.module_file),
        },
        "feature_names": list(FEATURE_NAMES),
    }
    write_json(paths.reproduction, repro)
    write_json(paths.manifest, manifest)
    blocking = {k: repro[k]["ok"] for k in ("G_W", "G_P", "G_H", "C_FUT_A")}
    print(json.dumps(blocking))
    print("G_L", json.dumps(repro["G_L"], indent=1))
    return 0 if all(blocking.values()) else 1


# ============================================================================================ Task 2: fit
FIT_BAND_MSE = 0.01  # points^2: a tie goes to the earlier candidate in the pinned order
FIT_BAND_LOG = 0.0002
R_ALPHAS = (1000.0, 100.0, 10.0, 1.0, 0.1, 0.01)
D_S_GRID = tuple(round(10.0 + 0.25 * i, 2) for i in range(25))  # 10.00 .. 16.00
X_DEPTHS = (2, 3, 4)
X_MCW = (100, 20)  # min_child_weight; 100 before 20 in the tie order
X_FIXED: dict[str, Any] = {
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "n_jobs": 1,
    "random_state": SEED,
}
X_MAX_TREES = 3000
X_EARLY_STOPPING = 100
G_S_MIN_CORR = 0.30
C_SHUF_MSE_FACTOR = 0.995
C_SHUF_LOGLOSS_MARGIN = 0.001
C_SHUF_V2_K = (
    20  # independent shuffled-label fits per head (seeds SEED+1..SEED+K); see the C-SHUF note in cmd_fit
)
C_FUT_B_MSE_FACTOR = 0.90
IMPORTANCE_REPEATS = 5
IMPORTANCE_KEEP = 15
ARTIFACT_MAX_BYTES = 20_000_000
HEADS = ("margin", "total", "win")
SPREAD_SIGMA_V10 = 13.792


def x_grid() -> list[tuple[int, int]]:
    """X candidates in tie order: shallower depth first, then min_child_weight 100 before 20."""
    return [(d, w) for d in X_DEPTHS for w in X_MCW]


@dataclass
class Row:
    event_id: str
    date: str
    season_year: int
    season_type: str
    features: np.ndarray | None
    no_call: str | None
    baseline: float | None  # league_total_baseline
    line_margin: float | None
    line_total: float | None
    y_margin: float | None
    y_total: float | None
    y_home_win: int | None
    elo_diff_post: float | None


@dataclass
class RowSet:
    rows: list[Row]
    holdout_start: str
    holdout_outcomes_read: int  # holdout-dated rows whose outcome was handed out (0 unless allow_holdout)


def load_rows(path: Path, holdout_start: str, allow_holdout: bool = False) -> RowSet:
    """Guarded loader: outcomes (and the post-game Elo canary) of holdout-dated rows are masked."""
    rows: list[Row] = []
    exposed = 0
    for raw in read_jsonl(path):
        masked = raw["date"] >= holdout_start and not allow_holdout
        if raw["date"] >= holdout_start and allow_holdout:
            exposed += 1
        feat = raw.get("features")
        rows.append(
            Row(
                event_id=raw["event_id"],
                date=raw["date"],
                season_year=int(raw["season_year"]),
                season_type=raw["season_type"],
                features=np.asarray(feat, dtype=float) if feat is not None else None,
                no_call=raw.get("no_call"),
                baseline=raw.get("league_total_baseline"),
                line_margin=raw.get("line_margin"),
                line_total=raw.get("line_total"),
                y_margin=None if masked else raw.get("y_margin"),
                y_total=None if masked else raw.get("y_total"),
                y_home_win=None if masked else raw.get("y_home_win"),
                elo_diff_post=None if masked else raw.get("elo_diff_post"),
            )
        )
    rows.sort(key=lambda r: (r.date, r.event_id))
    return RowSet(rows, holdout_start, exposed)


def check_fit_rows(rows: Sequence[Row]) -> None:
    """No fit, selection, canary, importance or walk-forward input is dated on or after ROW_END."""
    for r in rows:
        if r.date >= ROW_END:
            raise ValueError(f"row {r.event_id} dated {r.date} is on or after {ROW_END}")


def split_rows(rows: list[Row]) -> tuple[list[Row], list[Row], list[Row], dict[str, Any]]:
    return chronological_split(rows)  # type: ignore[type-var,return-value]


def usable(rows: Iterable[Row]) -> list[Row]:
    return [r for r in rows if r.features is not None]


def with_close(rows: Iterable[Row]) -> list[Row]:
    return [r for r in usable(rows) if r.line_margin is not None and r.line_total is not None]


def design(rows: Sequence[Row], line_aware: bool = False, leak: bool = False) -> np.ndarray:
    """Feature matrix. ``line_aware`` appends (line_margin, line_total - B); ``leak`` appends the canary."""
    cols = []
    for r in rows:
        if r.features is None:
            raise ValueError(f"row {r.event_id} has no features")
        vec = list(r.features)
        if line_aware:
            if r.line_margin is None or r.line_total is None or r.baseline is None:
                raise ValueError(f"row {r.event_id} has no close")
            vec += [float(r.line_margin), float(r.line_total) - float(r.baseline)]
        if leak:
            if r.elo_diff_post is None:
                raise ValueError(f"row {r.event_id} has no post-game Elo (masked or missing)")
            vec.append(float(r.elo_diff_post))
        cols.append(vec)
    return np.asarray(cols, dtype=float)


def targets(rows: Sequence[Row]) -> dict[str, np.ndarray]:
    for r in rows:
        if r.y_margin is None or r.y_total is None or r.y_home_win is None or r.baseline is None:
            raise ValueError(f"row {r.event_id} dated {r.date} has no outcome (masked)")
    return {
        "margin": np.asarray([r.y_margin for r in rows], dtype=float),
        "total_rel": np.asarray([float(r.y_total) - float(r.baseline) for r in rows], dtype=float),  # type: ignore[arg-type]
        "win": np.asarray([r.y_home_win for r in rows], dtype=float),
        "total": np.asarray([r.y_total for r in rows], dtype=float),
    }


# ------------------------------------------------------------------------------------------ bootstrap
class ClusterBootstrap:
    """Date-cluster bootstrap with one shared draw matrix per window (seed and shape pinned)."""

    def __init__(self, dates: Sequence[str], n_boot: int = BOOT_B, seed: int = SEED) -> None:
        self.unique = sorted(set(dates))
        self._index = {d: i for i, d in enumerate(self.unique)}
        self.idx = self.row_idx(dates)
        n = len(self.unique)
        draws = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
        self.weights = np.stack([np.bincount(d, minlength=n) for d in draws]).astype(float)

    def row_idx(self, dates: Sequence[str]) -> np.ndarray:
        return np.array([self._index[d] for d in dates], dtype=int)

    def sums(self, values: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        return np.bincount(self.idx if idx is None else idx, weights=values, minlength=len(self.unique))

    def means(self, values: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        rows = self.idx if idx is None else idx
        n = len(self.unique)
        counts = np.bincount(rows, minlength=n).astype(float)
        den = self.weights @ counts
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, (self.weights @ self.sums(values, rows)) / den, np.nan)

    def mean_ci(self, values: np.ndarray, idx: np.ndarray | None = None) -> dict[str, float]:
        boots = self.means(values, idx)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        return {"mean": float(np.mean(values)), "lo": float(lo), "hi": float(hi)}

    def ratio_ci(self, num: np.ndarray, den: np.ndarray) -> dict[str, float]:
        """CI of sum(num) / sum(den) (a through-origin OLS slope when num = x*y and den = x*x)."""
        sn, sd = self.weights @ self.sums(num), self.weights @ self.sums(den)
        with np.errstate(invalid="ignore", divide="ignore"):
            boots = np.where(sd > 0, sn / sd, np.nan)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        return {"mean": float(num.sum() / den.sum()), "lo": float(lo), "hi": float(hi)}

    def corr_ci(self, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        w = self.weights
        n = w @ np.bincount(self.idx, minlength=len(self.unique)).astype(float)
        sx, sy = w @ self.sums(x), w @ self.sums(y)
        sxx, syy, sxy = w @ self.sums(x * x), w @ self.sums(y * y), w @ self.sums(x * y)
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = sxy / n - (sx / n) * (sy / n)
            vx, vy = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
            boots = cov / np.sqrt(vx * vy)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        return {"mean": float(np.corrcoef(x, y)[0, 1]), "lo": float(lo), "hi": float(hi)}


def diff_label(ci: dict[str, float], *, lower_is_better: bool) -> str:
    """IMPROVES / WORSE only when the whole interval sits on one side of zero (difference = ML minus ref)."""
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
def fit_r_head(kind: str, x: np.ndarray, y: np.ndarray, alpha: float) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    if kind == "reg":
        model = Ridge(alpha=alpha).fit(z, y)
        coef, intercept = model.coef_, float(model.intercept_)
    else:
        model = LogisticRegression(C=1.0 / alpha, max_iter=5000).fit(z, y.astype(int))
        coef, intercept = model.coef_[0], float(model.intercept_[0])
    return {
        "family": "R",
        "kind": kind,
        "params": {"alpha": alpha},
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coef": coef.tolist(),
        "intercept": intercept,
    }


def fit_x_head(
    kind: str,
    x: np.ndarray,
    y: np.ndarray,
    x_val: np.ndarray | None,
    y_val: np.ndarray | None,
    depth: int,
    mcw: int,
    n_trees: int | None = None,
    max_trees: int = X_MAX_TREES,
) -> dict[str, Any]:
    """XGBoost head. With ``n_trees`` None: early stopping on the validation rows, booster sliced to
    best_iteration + 1. With ``n_trees``: exactly that many trees, no validation rows."""
    import xgboost as xgb

    from model_prediction.models.nba_ml_v10 import booster_b64

    common = {**X_FIXED, "max_depth": depth, "min_child_weight": mcw}
    reg = kind == "reg"
    if n_trees is None:
        if x_val is None or y_val is None:
            raise ValueError("early stopping needs validation rows")
        kwargs = {**common, "n_estimators": max_trees, "early_stopping_rounds": X_EARLY_STOPPING}
        model = (
            xgb.XGBRegressor(objective="reg:squarederror", **kwargs)
            if reg
            else xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **kwargs)
        )
        model.fit(
            x,
            y if reg else y.astype(int),
            eval_set=[(x_val, y_val if reg else y_val.astype(int))],
            verbose=False,
        )
        n = int(model.best_iteration) + 1
        booster = model.get_booster()[:n]
    else:
        kwargs = {**common, "n_estimators": int(n_trees)}
        model = (
            xgb.XGBRegressor(objective="reg:squarederror", **kwargs)
            if reg
            else xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **kwargs)
        )
        model.fit(x, y if reg else y.astype(int), verbose=False)
        n = int(n_trees)
        booster = model.get_booster()
    return {
        "family": "X",
        "kind": kind,
        "params": {"max_depth": depth, "min_child_weight": mcw, "n_trees": n},
        "booster": {"b64": booster_b64(booster)},
    }


def fit_d_head(s: float) -> dict[str, Any]:
    return {"family": "D", "kind": "prob", "params": {"s": s}, "s": s}


def _x_task(args: tuple[Any, ...]) -> dict[str, Any]:
    return fit_x_head(*args)


def run_x_tasks(tasks: list[tuple[Any, ...]], workers: int) -> list[dict[str, Any]]:
    if workers <= 1 or len(tasks) <= 1:
        return [_x_task(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_x_task, tasks))


def logloss_rows(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def head_loss_rows(
    which: str, head: dict[str, Any], x: np.ndarray, y: np.ndarray, margin_head: dict[str, Any] | None = None
) -> np.ndarray:
    """Per-row selection loss: squared error (margin, total_rel) or log loss (win)."""
    from model_prediction.models.nba_ml_v10 import evaluate_heads

    if which == "win":
        if head["family"] == "D":
            if margin_head is None:
                raise ValueError("a D win head needs the margin head")
            heads = {"margin": margin_head, "total": margin_head, "win": head}
        else:
            heads = {"margin": head, "total": head, "win": head}
        return logloss_rows(evaluate_heads(heads, x)[2], y)
    from model_prediction.models.nba_ml_v10 import head_predict

    return (head_predict(head, x) - y) ** 2


def pick_by_band(scores: Sequence[float], band: float) -> int:
    """Index of the earliest candidate (list order = tie order) within ``band`` of the best score."""
    best = min(scores)
    for i, s in enumerate(scores):
        if s <= best + band:
            return i
    raise AssertionError("unreachable")


@dataclass
class HCOBaseline:
    margin: float
    total_rel: float
    win_rate: float

    def to_dict(self) -> dict[str, float]:
        return {"margin": self.margin, "total_rel": self.total_rel, "win_rate": self.win_rate}


@dataclass
class ELOBaseline:
    a: float
    b: float
    c: float
    d: float

    def margin(self, elo_diff: np.ndarray) -> np.ndarray:
        return self.a + self.b * elo_diff

    def p_home(self, elo_diff: np.ndarray) -> np.ndarray:
        return np.clip(1.0 / (1.0 + np.exp(-(self.c + self.d * elo_diff))), 1e-6, 1.0 - 1e-6)

    def to_dict(self) -> dict[str, float]:
        return {"a": self.a, "b": self.b, "c": self.c, "d": self.d}


def fit_hco(rows: Sequence[Row]) -> HCOBaseline:
    t = targets(rows)
    return HCOBaseline(float(t["margin"].mean()), float(t["total_rel"].mean()), float(t["win"].mean()))


def fit_elo(rows: Sequence[Row]) -> ELOBaseline:
    from sklearn.linear_model import LogisticRegression

    t = targets(rows)
    elo = design(rows)[:, 0]
    b, a = np.polyfit(elo, t["margin"], 1)
    lr = LogisticRegression(C=1e12, max_iter=5000).fit(elo.reshape(-1, 1), t["win"].astype(int))
    return ELOBaseline(float(a), float(b), float(lr.intercept_[0]), float(lr.coef_[0][0]))


def baseline_loss_rows(
    hco: HCOBaseline, elo: ELOBaseline, rows: Sequence[Row]
) -> dict[str, dict[str, np.ndarray]]:
    """Per-row squared errors (margin, total_rel) and log loss (win) for HCO and ELO."""
    t = targets(rows)
    ed = design(rows)[:, 0]
    return {
        "HCO": {
            "margin": (hco.margin - t["margin"]) ** 2,
            "total": (hco.total_rel - t["total_rel"]) ** 2,
            "win": logloss_rows(np.full(len(rows), hco.win_rate), t["win"]),
        },
        "ELO": {
            "margin": (elo.margin(ed) - t["margin"]) ** 2,
            "total": (hco.total_rel - t["total_rel"]) ** 2,  # Elo carries no total information
            "win": logloss_rows(elo.p_home(ed), t["win"]),
        },
    }


def candidate_table(
    which: str,
    cands: list[dict[str, Any]],
    x_val: np.ndarray,
    y_val: np.ndarray,
    hco_loss: np.ndarray,
    boot: ClusterBootstrap | None,
    margin_head: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    out = []
    for order, head in enumerate(cands):
        loss = head_loss_rows(which, head, x_val, y_val, margin_head)
        entry: dict[str, Any] = {
            "order": order,
            "family": head["family"],
            "params": head["params"],
            "val_score": float(loss.mean()),
        }
        if boot is not None:
            entry["ci_vs_hco"] = boot.mean_ci(loss - hco_loss)
        out.append(entry)
    return out


def select_head(
    which: str,
    cands: list[dict[str, Any]],
    x_val: np.ndarray,
    y_val: np.ndarray,
    hco_loss: np.ndarray,
    boot: ClusterBootstrap | None,
    margin_head: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    table = candidate_table(which, cands, x_val, y_val, hco_loss, boot, margin_head)
    band = FIT_BAND_LOG if which == "win" else FIT_BAND_MSE
    pick = pick_by_band([e["val_score"] for e in table], band)
    for e in table:
        e["selected"] = e["order"] == pick
    return cands[pick], table


def r_candidates(kind: str, x: np.ndarray, y: np.ndarray) -> list[dict[str, Any]]:
    return [fit_r_head(kind, x, y, a) for a in R_ALPHAS]


def x_tasks(
    kind: str, x: np.ndarray, y: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, max_trees: int
) -> list[tuple[Any, ...]]:
    return [(kind, x, y, x_val, y_val, d, w, None, max_trees) for d, w in x_grid()]


def fit_all_candidates(data: dict[str, Any], workers: int, max_trees: int) -> dict[str, list[dict[str, Any]]]:
    """R and X candidates for the three heads (D is added after the margin head is chosen)."""
    out: dict[str, list[dict[str, Any]]] = {}
    tasks: list[tuple[Any, ...]] = []
    spans: dict[str, tuple[int, int]] = {}
    for which, kind, key in (
        ("margin", "reg", "margin"),
        ("total", "reg", "total_rel"),
        ("win", "prob", "win"),
    ):
        out[which] = r_candidates(kind, data["x_tr"], data["y_tr"][key])
        start = len(tasks)
        tasks += x_tasks(kind, data["x_tr"], data["y_tr"][key], data["x_val"], data["y_val"][key], max_trees)
        spans[which] = (start, len(tasks))
    fitted = run_x_tasks(tasks, workers)
    for which, (a, b) in spans.items():
        out[which] += fitted[a:b]
    return out


def selection_order(which: str, cands: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Tie order: R (alpha 1000 down), then D (s ascending), then X (depth, then mcw 100 before 20)."""
    r = [h for h in cands[which] if h["family"] == "R"]
    d = [h for h in cands.get(f"{which}_d", [])]
    x = [h for h in cands[which] if h["family"] == "X"]
    return r + d + x


def shuffled_check_verdict(
    margin_mse: float,
    hco_margin_mse: float,
    total_mse: float,
    hco_total_mse: float,
    win_ll: float,
    hco_ll: float,
) -> dict[str, Any]:
    checks = {
        "margin": margin_mse >= C_SHUF_MSE_FACTOR * hco_margin_mse,
        "total": total_mse >= C_SHUF_MSE_FACTOR * hco_total_mse,
        "win": win_ll >= hco_ll - C_SHUF_LOGLOSS_MARGIN,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "margin_mse": margin_mse,
        "hco_margin_mse": hco_margin_mse,
        "total_mse": total_mse,
        "hco_total_mse": hco_total_mse,
        "win_logloss": win_ll,
        "hco_win_logloss": hco_ll,
    }


def refit_like(
    head: dict[str, Any],
    which: str,
    x: np.ndarray,
    y: np.ndarray,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    margin_head: dict[str, Any] | None = None,
    early_stop: bool = False,
) -> dict[str, Any]:
    """A head with the same family and hyperparameters, refit on (x, y). X keeps its tree count unless
    ``early_stop`` (then early stopping on the validation rows)."""
    kind = "prob" if which == "win" else "reg"
    fam = head["family"]
    if fam == "R":
        return fit_r_head(kind, x, y, float(head["params"]["alpha"]))
    if fam == "X":
        p = head["params"]
        if early_stop:
            return fit_x_head(kind, x, y, x_val, y_val, int(p["max_depth"]), int(p["min_child_weight"]))
        return fit_x_head(
            kind, x, y, None, None, int(p["max_depth"]), int(p["min_child_weight"]), int(p["n_trees"])
        )
    if fam == "D":
        return fit_d_head(float(head["params"]["s"]))
    raise ValueError(fam)


def permutation_importance(
    score: Any, x: np.ndarray, names: Sequence[str], seed: int = SEED, repeats: int = IMPORTANCE_REPEATS
) -> list[dict[str, Any]]:
    """Mean increase of ``score(x)`` (lower is better) when one column is permuted; deterministic for the seed."""
    rng = np.random.default_rng(seed)
    base = float(score(x))
    out = []
    for j, name in enumerate(names):
        incs = []
        for _ in range(repeats):
            xp = x.copy()
            xp[:, j] = xp[rng.permutation(len(xp)), j]
            incs.append(float(score(xp)) - base)
        out.append({"feature": name, "mean_increase": float(np.mean(incs))})
    out.sort(key=lambda e: -e["mean_increase"])
    return out


def segment_starts(rows: Sequence[Row], first: str) -> list[str]:
    """First date of the window and the first date of each later season inside it."""
    seen: dict[int, str] = {}
    for r in sorted((r for r in rows if r.date >= first), key=lambda r: (r.date, r.event_id)):
        seen.setdefault(r.season_year, r.date)
    starts = sorted(set(seen.values()) | {first})
    return starts


def walk_forward(all_rows: Sequence[Row], starts: Sequence[str], fitter: Any) -> list[tuple[str, Any]]:
    """Refit with ``fitter(rows_before_start)`` once per segment, on rows dated strictly before its start."""
    out = []
    for s in starts:
        before = [r for r in all_rows if r.date < s]
        check_fit_rows(before)
        out.append((s, fitter(before)))
    return out


def fit_heads_from_selection(
    selected: dict[str, dict[str, Any]], rows: Sequence[Row], line_aware: bool = False
) -> dict[str, dict[str, Any]]:
    """Refit all three heads (frozen hyperparameters and tree counts) on the usable ``rows``."""
    pool = with_close(rows) if line_aware else usable(rows)
    x = design(pool, line_aware)
    t = targets(pool)
    margin = refit_like(selected["margin"], "margin", x, t["margin"])
    total = refit_like(selected["total"], "total", x, t["total_rel"])
    win = refit_like(selected["win"], "win", x, t["win"])
    return {"margin": margin, "total": total, "win": win}


def lambda_refit(
    ml_train: np.ndarray, close_train: np.ndarray, actual_train: np.ndarray, boot_train: ClusterBootstrap
) -> dict[str, Any]:
    """Through-origin OLS slope of (actual - close) on (ML mean - close), clipped at 0 for the served value."""
    x = ml_train - close_train
    y = actual_train - close_train
    ci = boot_train.ratio_ci(x * y, x * x)
    lam_raw = float(np.sum(x * y) / np.sum(x * x))
    served = max(0.0, lam_raw)
    anchored = close_train + served * x
    sigma = float(np.sqrt(np.mean((actual_train - anchored) ** 2)))
    return {
        "lambda_raw": lam_raw,
        "lambda_ci": [ci["lo"], ci["hi"]],
        "lambda_served": served,
        "sigma": sigma,
        "n_train": len(x),
    }


LAMBDA_CAVEAT = (
    "lambda is fitted on TRAIN rows, where the ML heads' outputs are in-sample fitted values, so lambda_raw "
    "leans positive even with no real signal (more so for a boosted head). The validation correlation and its "
    "interval are the honest reading; the lambda of record is not nudged."
)


# ------------------------------------------------------------------------------------------ fit command
def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def head_summary(head: dict[str, Any]) -> dict[str, Any]:
    return {"family": head["family"], "params": head["params"]}


def importance_block(
    heads: dict[str, dict[str, Any]], which: str, x: np.ndarray, y: np.ndarray, names: Sequence[str]
) -> dict[str, Any]:
    from model_prediction.models.nba_ml_v10 import evaluate_heads

    if which == "win":

        def score(m: np.ndarray) -> float:
            return float(logloss_rows(evaluate_heads(heads, m)[2], y).mean())

    else:
        idx = 0 if which == "margin" else 1

        def score(m: np.ndarray) -> float:
            return float(((evaluate_heads(heads, m)[idx] - y) ** 2).mean())

    perm = permutation_importance(score, x, names)
    head = heads[which]
    detail: dict[str, Any] = {}
    if head["family"] == "R":
        detail["standardized_coef"] = {n: float(c) for n, c in zip(names, head["coef"], strict=True)}
    elif head["family"] == "X":
        from model_prediction.models.nba_ml_v10 import _restore_booster

        gain = _restore_booster(head["booster"]["b64"]).get_score(importance_type="total_gain")
        detail["total_gain"] = {names[int(k[1:])]: float(v) for k, v in gain.items()}
    else:
        detail["note"] = "win head D is a function of the margin head; see the margin importance"
    return {"base_score": score(x), "permutation_top": perm[:IMPORTANCE_KEEP], **detail}


def stable_golden_rows(rows: Sequence[Row], split: dict[str, Any]) -> list[Row]:
    """Five validation rows with a close: the first of each validation season and the last validation game."""
    pool = [r for r in with_close(rows) if split["validation_start"] <= r.date < split["holdout_start"]]
    pool.sort(key=lambda r: (r.date, r.event_id))
    first: dict[int, Row] = {}
    for r in pool:
        first.setdefault(r.season_year, r)
    chosen = list(first.values())
    if pool[-1] not in chosen:
        chosen.append(pool[-1])
    return chosen[:5]


def build_artifact(
    meta: dict[str, Any],
    split: dict[str, Any],
    hashes: dict[str, str],
    headline: dict[str, dict[str, Any]],
    line_aware: dict[str, dict[str, Any]],
    baselines: dict[str, Any],
    anchored: dict[str, Any],
    code: dict[str, str],
    sidecar_dir: Path | None,
) -> dict[str, Any]:
    from model_prediction.models.nba_ml_v10 import (
        ELO_HOME_ADVANTAGE,
        ELO_K,
        ELO_OFFSEASON_GAP_DAYS,
        ELO_OFFSEASON_REGRESSION,
        FEATURE_NAMES,
        HOME_MARGIN_TRAILING_GAMES,
        LINE_AWARE_FEATURE_NAMES,
        MIN_WINDOW_REGULAR_GAMES,
        NO_CALL_REASONS,
        TOTAL_BASELINE_GAMES,
        TREND_OFFSEASON_GAP_DAYS,
        TREND_OFFSEASON_RETENTION,
        WINDOW_PRIOR_SEASONS,
    )

    def sidecarize(group: dict[str, dict[str, Any]], tag: str) -> dict[str, dict[str, Any]]:
        out = {}
        for name, head in group.items():
            head = json.loads(json.dumps(head))
            if sidecar_dir is not None and head["family"] == "X":
                raw = base64.b64decode(head["booster"]["b64"])
                rel = f"{tag}_{name}.ubj"
                sidecar_dir.mkdir(parents=True, exist_ok=True)
                (sidecar_dir / rel).write_bytes(raw)
                head["booster"] = {"sidecar": rel, "sha256": hashlib.sha256(raw).hexdigest()}
            out[name] = head
        return out

    return {
        "model_id": "nba-ml-v10",
        "model_version": "nba-ml-v10",
        "status": "research_shadow",
        "not_served": True,
        "reference_model": "nba-anchor-v10",
        "reference_engines": ["nba-spread-margin-v9-1", "nba-total-margin-v9-1"],
        "rollback_model": "none (never served)",
        "feature_spec": {
            "feature_names": list(FEATURE_NAMES),
            "line_aware_feature_names": list(LINE_AWARE_FEATURE_NAMES),
            "window_prior_seasons": WINDOW_PRIOR_SEASONS,
            "elo": {
                "k": ELO_K,
                "home_advantage": ELO_HOME_ADVANTAGE,
                "offseason_regression": ELO_OFFSEASON_REGRESSION,
                "offseason_gap_days": ELO_OFFSEASON_GAP_DAYS,
            },
            "trend": {
                "offseason_gap_days": TREND_OFFSEASON_GAP_DAYS,
                "offseason_retention": TREND_OFFSEASON_RETENTION,
                "isolate_postseason": True,
            },
            "baselines": {
                "total_baseline_games": TOTAL_BASELINE_GAMES,
                "home_margin_trailing_games": HOME_MARGIN_TRAILING_GAMES,
                "min_window_regular_games": MIN_WINDOW_REGULAR_GAMES,
            },
            "no_call_rules": list(NO_CALL_REASONS),
        },
        "windows": {
            "row_start": ROW_START,
            "row_end": ROW_END,
            "train_start": split["train_start"],
            "train_end": split["train_end"],
            "validation_start": split["validation_start"],
            "validation_end": split["validation_end"],
            "holdout_start": split["holdout_start"],
            "holdout_end": split["last_date"],
        },
        "data_hashes": hashes,
        "heads": {
            "headline": sidecarize(headline, "headline"),
            "line_aware": sidecarize(line_aware, "line_aware"),
        },
        "baselines": baselines,
        "anchored": anchored,
        "code": code,
        "plan": "261202-ijd",
        "golden": meta["golden"],
    }


def split_summary(split: dict[str, Any]) -> dict[str, Any]:
    return {k: split[k] for k in ("train_start", "validation_start", "holdout_start", "last_date")}


def cmd_fit(args: argparse.Namespace) -> int:
    blackout_guard()
    paths = default_paths()
    smoke = Path(args.smoke_dir) if args.smoke_dir else None
    fit_path = (smoke / "fit_selection.json") if smoke else paths.out / "fit_selection.json"
    artifact_path = (smoke / "nba-ml-v10.json") if smoke else paths.root / DEFAULT_ARTIFACT_REL
    if fit_path.exists() and not args.force:
        print(f"{fit_path} exists; the fit runs once (--force to rerun and disclose)")
        return 2
    manifest = read_json(paths.manifest)
    meta = read_json(paths.features_meta)
    if sha256_file(paths.feature_rows) != manifest["sha256"]["feature_rows"]:
        raise SystemExit("feature rows sha256 differs from the manifest")
    if sha256_file(paths.history_games) != manifest["sha256"]["history_store"]:
        raise SystemExit("history store sha256 differs from the manifest")
    split = meta["split"]
    rs = load_rows(paths.feature_rows, split["holdout_start"])
    train_all, val_all, _hold_masked, split_meta = split_rows(rs.rows)
    if (train_all[0].date, val_all[0].date) != (split["train_start"], split["validation_start"]):
        raise SystemExit("chronological_split boundaries differ from the manifest")
    tr, va = usable(train_all), usable(val_all)
    check_fit_rows(tr)
    check_fit_rows(va)
    max_trees = X_MAX_TREES
    if smoke:
        tr, va, max_trees = tr[::6], va[::6], 150
    from model_prediction.models.nba_ml_v10 import (
        FEATURE_NAMES,
        NBAMLV10Model,
        artifact_digest,
        evaluate_heads,
        head_predict,
    )

    # ---- G-S: the line has the right sign
    closed_tr = with_close(tr)
    cm = float(np.corrcoef([r.line_margin for r in closed_tr], [r.y_margin for r in closed_tr])[0, 1])
    ct = float(np.corrcoef([r.line_total for r in closed_tr], [r.y_total for r in closed_tr])[0, 1])
    line_sign = {
        "ok": cm >= G_S_MIN_CORR and ct >= G_S_MIN_CORR,
        "corr_margin": cm,
        "corr_total": ct,
        "n": len(closed_tr),
    }
    if not line_sign["ok"]:
        write_json(fit_path.with_name("fit_failure.json"), {"line_sign": line_sign})
        print("G-S FAILED: orientation bug; stop", line_sign)
        return 1

    data = {
        "x_tr": design(tr),
        "y_tr": targets(tr),
        "x_val": design(va),
        "y_val": targets(va),
    }
    hco, elo = fit_hco(tr), fit_elo(tr)
    base_val = baseline_loss_rows(hco, elo, va)
    boot_val = ClusterBootstrap([r.date for r in va])
    cands = fit_all_candidates(data, args.workers, max_trees)
    sel: dict[str, dict[str, Any]] = {}
    tables: dict[str, list[dict[str, Any]]] = {}
    for which, key in (("margin", "margin"), ("total", "total_rel")):
        sel[which], tables[which] = select_head(
            which,
            selection_order(which, cands),
            data["x_val"],
            data["y_val"][key],
            base_val["HCO"][which],
            boot_val,
        )
    cands["win_d"] = [fit_d_head(s) for s in D_S_GRID]
    sel["win"], tables["win"] = select_head(
        "win",
        selection_order("win", cands),
        data["x_val"],
        data["y_val"]["win"],
        base_val["HCO"]["win"],
        boot_val,
        margin_head=sel["margin"],
    )
    headline = {k: sel[k] for k in HEADS}

    # ---- line-aware variant (same families and hyperparameters; labelled, never the headline)
    pool_tr, pool_va = with_close(tr), with_close(va)
    xl_tr, xl_va = design(pool_tr, True), design(pool_va, True)
    yl_tr, yl_va = targets(pool_tr), targets(pool_va)
    la: dict[str, dict[str, Any]] = {
        "margin": refit_like(
            sel["margin"], "margin", xl_tr, yl_tr["margin"], xl_va, yl_va["margin"], early_stop=True
        ),
        "total": refit_like(
            sel["total"], "total", xl_tr, yl_tr["total_rel"], xl_va, yl_va["total_rel"], early_stop=True
        ),
    }
    if sel["win"]["family"] == "D":
        d_cands = [fit_d_head(s) for s in D_S_GRID]
        losses = [float(head_loss_rows("win", h, xl_va, yl_va["win"], la["margin"]).mean()) for h in d_cands]
        la["win"] = d_cands[pick_by_band(losses, FIT_BAND_LOG)]
    else:
        la["win"] = refit_like(sel["win"], "win", xl_tr, yl_tr["win"], xl_va, yl_va["win"], early_stop=True)

    # ---- P-frozen vs HCO and ELO on validation (attribution; informational intervals)
    m_pred, t_pred, p_pred = evaluate_heads(headline, data["x_val"])
    yv = data["y_val"]
    ed_val = data["x_val"][:, 0]
    pf = {
        "margin_ae": np.abs(m_pred - yv["margin"]),
        "total_ae": np.abs(t_pred - yv["total_rel"]),
        "win_ll": logloss_rows(p_pred, yv["win"]),
        "margin_se": (m_pred - yv["margin"]) ** 2,
        "total_se": (t_pred - yv["total_rel"]) ** 2,
    }
    ref = {
        "HCO": {
            "margin_ae": np.abs(hco.margin - yv["margin"]),
            "total_ae": np.abs(hco.total_rel - yv["total_rel"]),
            "win_ll": base_val["HCO"]["win"],
            "margin_se": base_val["HCO"]["margin"],
            "total_se": base_val["HCO"]["total"],
        },
        "ELO": {
            "margin_ae": np.abs(elo.margin(ed_val) - yv["margin"]),
            "total_ae": np.abs(hco.total_rel - yv["total_rel"]),
            "win_ll": base_val["ELO"]["win"],
            "margin_se": base_val["ELO"]["margin"],
            "total_se": base_val["ELO"]["total"],
        },
    }
    attribution: dict[str, Any] = {"n": len(va), "P_frozen": {k: float(v.mean()) for k, v in pf.items()}}
    for name, rr in ref.items():
        attribution[name] = {k: float(v.mean()) for k, v in rr.items()}
        attribution[f"P_minus_{name}"] = {k: boot_val.mean_ci(pf[k] - rr[k]) for k in pf}

    # ---- C-SHUF: shuffled-label refits.
    # The ORIGINAL pinned check (one shuffle, 0.995 x home-court-only MSE) FAILED on the first real fit
    # (outputs/nba/ml_v10_challenger/fit_failure.json). It is kept below as an informational number.
    # C-SHUF-v2 below was written AFTER observing that failure, on the operator's explicit approval
    # (2026-12-02): validation (2020-23) differs from train in home margin and league scoring level, so a fit
    # on pure noise can land about 1% under the baseline by chance and a single-shuffle threshold has no
    # power. v2 compares the real head with an empirical null of 20 independent shuffled-label fits.
    def _shuffled_scores(draw_seed: int) -> dict[str, float]:
        rng_k = np.random.default_rng(draw_seed)  # one independent permutation per head within a draw
        shuf_k: dict[str, dict[str, Any]] = {}
        for which, key in (("margin", "margin"), ("total", "total_rel")):
            y_perm = data["y_tr"][key][rng_k.permutation(len(tr))]
            shuf_k[which] = refit_like(sel[which], which, data["x_tr"], y_perm)
        y_perm_win = data["y_tr"]["win"][rng_k.permutation(len(tr))]
        shuf_k["win"] = (
            fit_d_head(float(sel["win"]["params"]["s"]))
            if sel["win"]["family"] == "D"
            else refit_like(sel["win"], "win", data["x_tr"], y_perm_win)
        )
        return {
            "margin": float(head_loss_rows("margin", shuf_k["margin"], data["x_val"], yv["margin"]).mean()),
            "total": float(head_loss_rows("total", shuf_k["total"], data["x_val"], yv["total_rel"]).mean()),
            "win": float(
                head_loss_rows("win", shuf_k["win"], data["x_val"], yv["win"], shuf_k["margin"]).mean()
            ),
        }

    # informational: the original pinned single-shuffle check (one stream, three sequential permutations)
    first = _shuffled_scores(SEED)
    c_shuf_pinned = shuffled_check_verdict(
        first["margin"],
        float(base_val["HCO"]["margin"].mean()),
        first["total"],
        float(base_val["HCO"]["total"].mean()),
        first["win"],
        float(base_val["HCO"]["win"].mean()),
    )
    null_runs = [_shuffled_scores(SEED + k) for k in range(1, C_SHUF_V2_K + 1)]
    real_scores = {
        "margin": float(pf["margin_se"].mean()),
        "total": float(pf["total_se"].mean()),
        "win": float(pf["win_ll"].mean()),
    }
    c_shuf_heads: dict[str, Any] = {}
    for head in HEADS:
        null = [run[head] for run in null_runs]
        passed = bool(real_scores[head] < min(null))
        c_shuf_heads[head] = {
            "real_validation_score": real_scores[head],
            "null_best": min(null),
            "null_mean": float(np.mean(null)),
            "null_worst": max(null),
            "passes": passed,
            "label": "signal beyond noise" if passed else "no detectable signal beyond noise",
        }
    c_shuf = {
        "ok": True,  # v2 is a labelling check: a head that does not pass is reported, never silently dropped
        "k": C_SHUF_V2_K,
        "seeds": [SEED + k for k in range(1, C_SHUF_V2_K + 1)],
        "heads": c_shuf_heads,
        "pinned_single_shuffle_informational": c_shuf_pinned,
        "written_after_observing_first_failure": True,
        "first_failure_record": "outputs/nba/ml_v10_challenger/fit_failure.json",
        "operator_approved": "2026-12-02",
    }
    print("C-SHUF-v2", {h: v["label"] for h, v in c_shuf_heads.items()})

    # ---- C-FUT-b: a leaked post-game Elo column must bite (sensitivity, non-blocking)
    xt_leak, xv_leak = design(tr, leak=True), design(va, leak=True)
    names_leak = [*FEATURE_NAMES, "elo_diff_post"]
    leak_margin = refit_like(
        sel["margin"], "margin", xt_leak, data["y_tr"]["margin"], xv_leak, yv["margin"], early_stop=True
    )
    leak_mse = float(head_loss_rows("margin", leak_margin, xv_leak, yv["margin"]).mean())
    real_mse = float(tables["margin"][[e["selected"] for e in tables["margin"]].index(True)]["val_score"])
    leak_heads = {"margin": leak_margin, "total": leak_margin, "win": leak_margin}
    leak_imp = importance_block(leak_heads, "margin", xv_leak, yv["margin"], names_leak)
    top = leak_imp["permutation_top"][0]["feature"]
    c_fut_b = {
        "bites": bool(leak_mse <= C_FUT_B_MSE_FACTOR * real_mse and top == "elo_diff_post"),
        "leaked_margin_mse": leak_mse,
        "real_margin_mse": real_mse,
        "mse_ratio": leak_mse / real_mse,
        "top_feature": top,
        "verdict": "bites"
        if (leak_mse <= C_FUT_B_MSE_FACTOR * real_mse and top == "elo_diff_post")
        else "canary insensitive",
    }

    # ---- importance (permutation on validation) and walk-forward on validation
    importance = {
        w: importance_block(
            headline,
            w,
            data["x_val"],
            yv[{"margin": "margin", "total": "total_rel", "win": "win"}[w]],
            FEATURE_NAMES,
        )
        for w in HEADS
    }
    starts = segment_starts(val_all, split["validation_start"])
    pre_holdout = [r for r in [*train_all, *val_all] if r.features is not None]
    if smoke:
        pre_holdout = pre_holdout[::6]
    refits = walk_forward(pre_holdout, starts, lambda before: fit_heads_from_selection(headline, before))
    bounds = [*starts, split["holdout_start"]]
    segments = []
    for (start, wf_heads), end in zip(refits, bounds[1:], strict=True):
        seg = [r for r in va if start <= r.date < end]
        if not seg:
            continue
        xs, ts = design(seg), targets(seg)
        out: dict[str, Any] = {"start": start, "end_exclusive": end, "n": len(seg)}
        for label, heads in (("P_frozen", headline), ("P_wf", wf_heads)):
            mm, tt, pp = evaluate_heads(heads, xs)
            out[label] = {
                "margin_mae": float(np.abs(mm - ts["margin"]).mean()),
                "total_mae": float(np.abs(tt - ts["total_rel"]).mean()),
                "win_logloss": float(logloss_rows(pp, ts["win"]).mean()),
            }
        out["HCO"] = {
            "margin_mae": float(np.abs(hco.margin - ts["margin"]).mean()),
            "total_mae": float(np.abs(hco.total_rel - ts["total_rel"]).mean()),
            "win_logloss": float(logloss_rows(np.full(len(seg), hco.win_rate), ts["win"]).mean()),
        }
        out["ELO"] = {
            "margin_mae": float(np.abs(elo.margin(xs[:, 0]) - ts["margin"]).mean()),
            "total_mae": out["HCO"]["total_mae"],
            "win_logloss": float(logloss_rows(elo.p_home(xs[:, 0]), ts["win"]).mean()),
        }
        segments.append(out)

    # ---- lambda refit with the ML heads as the underlying model (pinned before any holdout read)
    boot_tr_close = ClusterBootstrap([r.date for r in closed_tr])
    x_close_tr = design(closed_tr)
    t_close_tr = targets(closed_tr)
    lm = np.asarray([r.line_margin for r in closed_tr], dtype=float)
    lt_close = np.asarray([r.line_total for r in closed_tr], dtype=float)
    ml_m = head_predict(headline["margin"], x_close_tr)
    ml_t = np.asarray([r.baseline for r in closed_tr], dtype=float) + head_predict(
        headline["total"], x_close_tr
    )
    lam_sp = lambda_refit(ml_m, lm, t_close_tr["margin"], boot_tr_close)
    lam_tt = lambda_refit(ml_t, lt_close, t_close_tr["total"], boot_tr_close)
    closed_va = with_close(va)
    boot_va_close = ClusterBootstrap([r.date for r in closed_va])
    x_close_va, t_close_va = design(closed_va), targets(closed_va)
    lmv = np.asarray([r.line_margin for r in closed_va], dtype=float)
    ltv = np.asarray([r.line_total for r in closed_va], dtype=float)
    mlv_m = head_predict(headline["margin"], x_close_va)
    mlv_t = np.asarray([r.baseline for r in closed_va], dtype=float) + head_predict(
        headline["total"], x_close_va
    )
    anc_m = lmv + lam_sp["lambda_served"] * (mlv_m - lmv)
    anc_t = ltv + lam_tt["lambda_served"] * (mlv_t - ltv)
    from scipy.special import ndtr

    ll_anc = logloss_rows(ndtr(anc_m / lam_sp["sigma"]), t_close_va["win"])
    ll_v10 = logloss_rows(ndtr(lmv / SPREAD_SIGMA_V10), t_close_va["win"])
    lam_sp["val"] = {
        "n": len(closed_va),
        "corr": boot_va_close.corr_ci(mlv_m - lmv, t_close_va["margin"] - lmv),
        "mae_anchored": float(np.abs(anc_m - t_close_va["margin"]).mean()),
        "mae_close": float(np.abs(lmv - t_close_va["margin"]).mean()),
        "mae_diff_ci": boot_va_close.mean_ci(
            np.abs(anc_m - t_close_va["margin"]) - np.abs(lmv - t_close_va["margin"])
        ),
        "logloss_anchored": float(ll_anc.mean()),
        "logloss_v10_close": float(ll_v10.mean()),
        "logloss_diff_ci": boot_va_close.mean_ci(ll_anc - ll_v10),
    }
    lam_tt["val"] = {
        "n": len(closed_va),
        "corr": boot_va_close.corr_ci(mlv_t - ltv, t_close_va["total"] - ltv),
        "mae_anchored": float(np.abs(anc_t - t_close_va["total"]).mean()),
        "mae_close": float(np.abs(ltv - t_close_va["total"]).mean()),
        "mae_diff_ci": boot_va_close.mean_ci(
            np.abs(anc_t - t_close_va["total"]) - np.abs(ltv - t_close_va["total"])
        ),
    }
    lambda_ml = {
        "model_id": "nba-ml-anchor-v10",
        "status": "research_shadow_variant",
        "not_served": True,
        "spread": lam_sp,
        "total": lam_tt,
        "caveat": LAMBDA_CAVEAT,
    }
    anchored = {
        "model_id": "nba-ml-anchor-v10",
        "status": "research_shadow_variant",
        "not_served": True,
        "spread": {k: lam_sp[k] for k in ("lambda_raw", "lambda_ci", "lambda_served", "sigma")},
        "total": {k: lam_tt[k] for k in ("lambda_raw", "lambda_ci", "lambda_served", "sigma")},
    }

    # ---- freeze the artifact (golden predictions from the in-memory heads, verified on reload)
    code = {"base_commit": git_head(), "module_sha256": sha256_file(paths.module_file)}
    hashes = {
        "history_store_sha256": manifest["sha256"]["history_store"],
        "feature_rows_sha256": manifest["sha256"]["feature_rows"],
    }
    baselines = {"HCO": hco.to_dict(), "ELO": elo.to_dict()}

    def assemble(sidecar_dir: Path | None, golden: dict[str, Any]) -> dict[str, Any]:
        payload = build_artifact(
            {"golden": golden}, split, hashes, headline, la, baselines, anchored, code, sidecar_dir
        )
        payload["artifact_hash"] = artifact_digest(payload)
        return payload

    draft = assemble(None, {"rows": [], "expected": []})
    model = NBAMLV10Model(draft)
    g_rows = stable_golden_rows([*va], split)
    golden: dict[str, Any] = {"rows": [], "expected": []}
    for r in g_rows:
        assert r.features is not None
        values = [float(v) for v in r.features]
        golden["rows"].append(
            {
                "event_id": r.event_id,
                "date": r.date,
                "values": values,
                "line_margin": r.line_margin,
                "line_total": r.line_total,
            }
        )
        golden["expected"].append(model.outputs_from_vector(values, r.line_margin, r.line_total))
    payload = assemble(None, golden)
    text = json.dumps(payload, sort_keys=True, indent=1)
    sidecars = False
    if len(text) > ARTIFACT_MAX_BYTES:
        sidecars = True
        payload = assemble(artifact_path.parent / "nba-ml-v10", golden)
        text = json.dumps(payload, sort_keys=True, indent=1)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(text + "\n", encoding="utf-8", newline="\n")
    reloaded = nba_ml_v10_model_from(artifact_path)
    assert reloaded.version == "nba-ml-v10"
    result = {
        "holdout_outcomes_read": rs.holdout_outcomes_read,
        "selected": {w: head_summary(headline[w]) for w in HEADS},
        "line_aware_selected": {w: head_summary(la[w]) for w in HEADS},
        "windows": {**payload["windows"]},
        "split_counts": {
            "train": len(train_all),
            "validation": len(val_all),
            "usable_train": len(tr),
            "usable_validation": len(va),
            "meta": split_meta,
        },
        "line_sign": line_sign,
        "baselines": baselines,
        "candidates": tables,
        "attribution_validation": attribution,
        "canaries": {"C_SHUF": c_shuf, "C_SHUF_v2": c_shuf, "C_FUT_B": c_fut_b},
        "importance": importance,
        "walk_forward_validation": segments,
        "lambda_ml": lambda_ml,
        "sidecars": sidecars,
        "inputs": {**hashes, "manifest_sha256": sha256_file(paths.manifest)},
        "code": code,
        "artifact_sha256": sha256_file(artifact_path),
        "artifact_hash": payload["artifact_hash"],
        "smoke": bool(smoke),
        "x_early_stopping_note": "X is early-stopped on the same validation rows that rank the candidates, a small advantage over R inside the tie band.",
    }
    write_json(fit_path, jsonable(result))
    print(json.dumps({k: result[k] for k in ("selected", "line_sign", "artifact_sha256")}, indent=1))
    print("C_SHUF", c_shuf["ok"], "C_FUT_B", c_fut_b["verdict"])
    print("lambda spread", {k: lam_sp[k] for k in ("lambda_raw", "lambda_ci", "lambda_served", "sigma")})
    print("lambda total", {k: lam_tt[k] for k in ("lambda_raw", "lambda_ci", "lambda_served", "sigma")})
    return 0


DEFAULT_ARTIFACT_REL = Path("config/models/research/nba-ml-v10.json")


def nba_ml_v10_model_from(path: Path) -> Any:
    from model_prediction.models.nba_ml_v10 import nba_ml_v10_model

    return nba_ml_v10_model(path)


# ------------------------------------------------------------------------------------------ reads: constants
LR_MODEL_ID = "nba-elo-trend-lr-v5"
V9_SPREAD_SOURCE = "nba-spread-margin-v9"
HOLDOUT_RECENT_FROM = "2026-02-23"
FEW_CLUSTERS_BELOW = 20
Z_95 = 1.959964
Z_POWER_80 = 0.841621
FORWARD_MIN_N = 500
FORWARD_GAMES_PER_DAY = 7.5
FORWARD_DEADLINE = "2027-06-30"
HOLDOUT_TOP_DISAGREE = 15
LIVE_TOP_DISAGREE = 10
DRYRUN_DATES = 30
LIVE_PLAN = {
    "n": 75,
    "n_dates": 10,
    "anchor_margin_mae": 9.67,
    "anchor_total_mae": 14.83,
    "anchor_total_bias": 4.38,
}
LIVE_PLAN_TOL = 0.05
LABELLED = ("margin_mae", "total_mae", "win_log_loss", "win_brier", "winner_correct")
SQUARED = ("margin_mse", "total_mse")
ENGINE_METRICS = ("margin_mae", "total_mae", "winner_correct")
LR_METRICS = ("win_log_loss", "win_brier", "winner_correct")
ANCHORED_METRICS = ("margin_mae", "total_mae", "win_log_loss", "win_brier")
LOSS_OF = {
    "margin_mae": "margin_ae",
    "total_mae": "total_ae",
    "win_log_loss": "win_ll",
    "win_brier": "win_brier",
    "winner_correct": "winner",
    "margin_mse": "margin_se",
    "total_mse": "total_se",
}
HOLDOUT_SERIES = ("ml", "wf", "la", "anchored", "v10", "v91", "hco", "elo")
LIVE_SERIES = ("ml", "wf", "la", "anchored", "v10", "engine", "lr", "hco", "elo")


def pinned_paths(paths: Paths) -> tuple[str, ...]:
    """Files that must equal HEAD before a read: the read code, the module and the frozen artifact."""
    return tuple(
        p.relative_to(paths.root).as_posix()
        for p in (
            paths.root / "scripts/nba_research/ml_v10/challenger.py",
            paths.module_file,
            paths.root / DEFAULT_ARTIFACT_REL,
        )
    )


def git_ok(*args: str) -> bool:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=False).returncode == 0


def read_log_entries(paths: Paths) -> list[dict[str, Any]]:
    path = paths.out / "read_log.jsonl"
    return read_jsonl(path) if path.exists() else []


def append_read_log(paths: Paths, cmd: str) -> None:
    entry = {
        "cmd": cmd,
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "head": git_head(),
        "artifact_sha256": sha256_file(paths.root / DEFAULT_ARTIFACT_REL),
    }
    paths.out.mkdir(parents=True, exist_ok=True)
    with (paths.out / "read_log.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


def read_refusals(cmd: str, paths: Paths, git: Callable[..., bool] = git_ok) -> list[str]:
    """Every reason a read must not start. Evaluated before anything is logged or any outcome is loaded."""
    reasons: list[str] = []
    if cmd == "holdout" and (paths.out / "holdout_result.json").exists():
        reasons.append("holdout_result.json exists; the holdout is read once")
    if cmd == "live" and not (paths.out / "holdout_result.json").exists():
        reasons.append("holdout_result.json is missing; the live read comes second")
    if cmd == "live" and (paths.out / "result.json").exists():
        reasons.append("result.json exists; the live era is read once")
    if any(e.get("cmd") == cmd for e in read_log_entries(paths)):
        reasons.append(f"read_log.jsonl already records a {cmd} read")
    artifact = paths.root / DEFAULT_ARTIFACT_REL
    fit = read_json(paths.out / "fit_selection.json")
    if not artifact.exists() or sha256_file(artifact) != fit["artifact_sha256"]:
        reasons.append("artifact sha256 differs from fit_selection.json")
    if not git("cat-file", "-e", f"HEAD:{DEFAULT_ARTIFACT_REL.as_posix()}"):
        reasons.append("the artifact is not committed at HEAD")
    manifest = read_json(paths.manifest)
    checked = {"history_store": paths.history_games, "feature_rows": paths.feature_rows}
    if cmd == "holdout":
        checked["v91_rows"] = paths.v91_rows
    else:
        checked["live_feature_rows"] = paths.live_feature_rows
    for key, path in checked.items():
        if not path.exists() or sha256_file(path) != manifest["sha256"][key]:
            reasons.append(f"{key} sha256 differs from the manifest")
    pins = pinned_paths(paths)
    if not git("diff", "--quiet", "HEAD", "--", *pins):
        reasons.append("the script, module or artifact differs from HEAD")
    if not git("ls-files", "--error-unmatch", *pins):
        reasons.append("the script, module or artifact is not tracked")
    return reasons


# ------------------------------------------------------------------------------------------ reads: metrics
@dataclass
class Series:
    """One forecaster's outputs on a game list; NaN where it has none, None where it never forecasts that."""

    margin: np.ndarray | None = None
    total: np.ndarray | None = None
    p_home: np.ndarray | None = None


@dataclass
class Actuals:
    dates: list[str]
    margin: np.ndarray
    total: np.ndarray

    @property
    def home_win(self) -> np.ndarray:
        return (self.margin > 0).astype(float)


def series_from(records: Sequence[dict[str, Any]], prefix: str) -> Series:
    def column(key: str) -> np.ndarray | None:
        name = f"{prefix}_{key}"
        if not records or name not in records[0]:
            return None
        return np.array([np.nan if r[name] is None else float(r[name]) for r in records], dtype=float)

    return Series(column("margin"), column("total"), column("p_home"))


def actuals_from(records: Sequence[dict[str, Any]]) -> Actuals:
    return Actuals(
        [r["date"] for r in records],
        np.array([r["actual_margin"] for r in records], dtype=float),
        np.array([r["actual_total"] for r in records], dtype=float),
    )


def winner_credit(series: Series, home_win: np.ndarray, from_prob: bool = False) -> np.ndarray:
    """1 correct, 0 wrong, 0.5 when the forecaster picks neither side. NaN where it has no forecast."""
    use_prob = from_prob or series.margin is None
    if use_prob:
        if series.p_home is None:
            raise ValueError("no probability to pick a winner from")
        lean = series.p_home - 0.5
    else:
        assert series.margin is not None
        lean = series.margin
    credit = np.where(lean == 0, 0.5, ((lean > 0) == (home_win == 1)).astype(float))
    return np.where(np.isnan(lean), np.nan, credit)


def losses(series: Series, act: Actuals, from_prob: bool = False) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, pred, truth in (("margin", series.margin, act.margin), ("total", series.total, act.total)):
        if pred is not None:
            out[f"{name}_ae"] = np.abs(pred - truth)
            out[f"{name}_se"] = (pred - truth) ** 2
    if series.p_home is not None:
        y = act.home_win
        p = np.where(np.isnan(series.p_home), np.nan, np.clip(series.p_home, 1e-6, 1 - 1e-6))
        out["win_ll"] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        out["win_brier"] = (series.p_home - y) ** 2
    if series.margin is not None or series.p_home is not None:
        out["winner"] = winner_credit(series, act.home_win, from_prob)
    return out


def wilson(successes: float, n: int, z: float = Z_95) -> list[float] | None:
    if n <= 0:
        return None
    p = successes / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * float(np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den
    return [max(0.0, mid - half), min(1.0, mid + half)]


def metric_block(series: Series, act: Actuals, mask: np.ndarray, from_prob: bool = False) -> dict[str, Any]:
    """Every pinned accuracy metric of one forecaster on the masked games."""
    out: dict[str, Any] = {"n": int(mask.sum())}
    for name, pred, truth in (("margin", series.margin, act.margin), ("total", series.total, act.total)):
        if pred is None:
            continue
        ok = mask & ~np.isnan(pred)
        if ok.any():
            err = pred[ok] - truth[ok]
            out[name] = {
                "n": int(ok.sum()),
                "mae": float(np.abs(err).mean()),
                "rmse": float(np.sqrt((err**2).mean())),
                "bias": float(err.mean()),
            }
    if series.margin is not None or series.p_home is not None:
        credit = winner_credit(series, act.home_win, from_prob)
        ok = mask & ~np.isnan(credit)
        if ok.any():
            k, n = float(credit[ok].sum()), int(ok.sum())
            out["winner"] = {"n": n, "rate": k / n, "wilson": wilson(k, n)}
    if series.p_home is not None:
        ok = mask & ~np.isnan(series.p_home)
        if ok.any():
            p, y = series.p_home[ok], act.home_win[ok]
            bins = []
            which = np.minimum((p * 10).astype(int), 9)
            for b in range(10):
                sel = which == b
                m = int(sel.sum())
                bins.append(
                    {
                        "lo": b / 10,
                        "hi": (b + 1) / 10,
                        "n": m,
                        "mean_p": float(p[sel].mean()) if m else None,
                        "observed": float(y[sel].mean()) if m else None,
                        "observed_wilson": wilson(float(y[sel].sum()), m),
                    }
                )
            out["win"] = {
                "n": int(ok.sum()),
                "brier": float(((p - y) ** 2).mean()),
                "log_loss": float(logloss_rows(p, y).mean()),
                "mean_p": float(p.mean()),
                "observed_rate": float(y.mean()),
                "calibration_in_large": float(p.mean() - y.mean()),
                "bins": bins,
            }
    return out


def iid_ci(values: np.ndarray, n_boot: int = BOOT_B, seed: int = SEED) -> dict[str, float]:
    """Game-level bootstrap, printed beside the date-cluster interval when a window has few dates."""
    n = len(values)
    draws = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    lo, hi = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi)}


def paired_entry(
    metric: str, ml: np.ndarray, ref: np.ndarray, act: Actuals, mask: np.ndarray, boot: ClusterBootstrap
) -> dict[str, Any] | None:
    """Same-game difference (ML minus reference) with its date-cluster interval and label."""
    ok = mask & ~np.isnan(ml) & ~np.isnan(ref)
    if not ok.any():
        return None
    dates = [d for d, keep in zip(act.dates, ok, strict=True) if keep]
    diff = ml[ok] - ref[ok]
    ci = boot.mean_ci(diff, boot.row_idx(dates))
    n_dates = len(set(dates))
    out: dict[str, Any] = {
        "n": int(ok.sum()),
        "n_dates": n_dates,
        "ml": float(ml[ok].mean()),
        "ref": float(ref[ok].mean()),
        **ci,
    }
    labelled = metric not in SQUARED
    lower = metric != "winner_correct"
    if n_dates < 2:
        # with one date cluster every draw returns the same mean, so the pinned interval says nothing
        out.update({"lo": None, "hi": None, "one_cluster": True})
        out["label"] = None
    elif labelled:
        out["label"] = diff_label(ci, lower_is_better=lower)
    if n_dates < FEW_CLUSTERS_BELOW and labelled:
        iid = iid_ci(diff)
        out["few_clusters"] = True
        out["iid"] = {**iid, "label": diff_label(iid, lower_is_better=lower)}
    return out


def paired(
    ml: Series,
    ref: Series,
    act: Actuals,
    mask: np.ndarray,
    boot: ClusterBootstrap,
    metrics: Sequence[str] = LABELLED,
    from_prob: bool = False,
    squared: bool = True,
) -> dict[str, Any]:
    a, b = losses(ml, act, from_prob), losses(ref, act, from_prob)
    wanted = list(metrics)
    if squared:
        wanted += [s for s in SQUARED if s.replace("_mse", "_mae") in metrics]
    out: dict[str, Any] = {}
    for metric in wanted:
        key = LOSS_OF[metric]
        if key in a and key in b:
            entry = paired_entry(metric, a[key], b[key], act, mask, boot)
            if entry is not None:
                out[metric] = entry
    return out


def labels_of(block: dict[str, Any], metrics: Sequence[str]) -> dict[str, str]:
    return {m: block[m]["label"] for m in metrics}


def closer(
    a: float | None, b: float | None, truth: float, names: tuple[str, str] = ("ML", "v10")
) -> str | None:
    if a is None or b is None:
        return None
    ea, eb = abs(a - truth), abs(b - truth)
    if abs(ea - eb) <= 1e-9:
        return "tie"
    return names[0] if ea < eb else names[1]


def disagreement_table(
    records: Sequence[dict[str, Any]], market: str, top: int, engine: str
) -> list[dict[str, Any]]:
    """Largest |ML - v10| games of one market, with both errors and the closer forecaster."""
    key = "p_home" if market == "moneyline" else market
    out = []
    for r in records:
        ml, v10 = r.get(f"ml_{key}"), r.get(f"v10_{key}")
        if ml is None or v10 is None:
            continue
        truth = float(r["actual_margin"] > 0) if market == "moneyline" else float(r[f"actual_{market}"])
        eng_key = "lr_p_home" if (engine == "engine" and market == "moneyline") else f"{engine}_{key}"
        out.append(
            {
                "event_id": r["event_id"],
                "date": r["date"],
                "home": r["home"],
                "away": r["away"],
                "ml": ml,
                "v10": v10,
                "engine": r.get(eng_key),
                "actual": truth,
                "ml_abs_error": abs(ml - truth),
                "v10_abs_error": abs(v10 - truth),
                "gap": abs(ml - v10),
                "closer": closer(ml, v10, truth),
            }
        )
    out.sort(key=lambda e: (-e["gap"], e["date"], e["event_id"]))
    return out[:top]


def clip_p(p: float) -> float:
    return float(min(max(p, 1e-6), 1 - 1e-6))


def model_outputs(
    model: Any, features: Sequence[float], line_margin: float | None, line_total: float | None
) -> dict[str, Any]:
    """Every frozen forecast for one game: ML, line-aware, anchored (all via the factory model) and baselines."""
    raw = model.outputs_from_vector(features, line_margin, line_total)
    base = float(features[FEATURE_NAMES.index("league_total_baseline")])
    hco = model.artifact["baselines"]["HCO"]
    elo = ELOBaseline(**model.artifact["baselines"]["ELO"])
    diff = float(features[FEATURE_NAMES.index("elo_diff")])
    hco_total = base + float(hco["total_rel"])
    return {
        "ml_margin": raw["margin"],
        "ml_total": raw["total"],
        "ml_p_home": raw["p_home"],
        "la_margin": raw["la_margin"],
        "la_total": raw["la_total"],
        "la_p_home": raw["la_p_home"],
        "anchored_margin": raw["anchored_margin"],
        "anchored_total": raw["anchored_total"],
        "anchored_p_home": raw["anchored_p_home"],
        "hco_margin": float(hco["margin"]),
        "hco_total": hco_total,
        "hco_p_home": float(hco["win_rate"]),
        "elo_margin": float(elo.margin(np.array(diff))),
        "elo_total": hco_total,
        "elo_p_home": float(elo.p_home(np.array(diff))),
    }


def head_outputs(heads: dict[str, Any], features: np.ndarray, base: np.ndarray) -> list[dict[str, float]]:
    from model_prediction.models.nba_ml_v10 import evaluate_heads

    margin, total_rel, p = evaluate_heads(heads, features)
    return [
        {"wf_margin": float(m), "wf_total": float(b + t), "wf_p_home": float(q)}
        for m, t, q, b in zip(margin, total_rel, p, base, strict=True)
    ]


# ------------------------------------------------------------------------------------------ reads: holdout
def holdout_wf(
    rows: Sequence[Row], window: Sequence[Row], selected: dict[str, Any]
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]]]:
    """P-wf: refit at the window start and at each later season start, on all rows dated before it."""
    starts = segment_starts(window, min(r.date for r in window))
    refits = walk_forward(
        [r for r in rows if r.features is not None],
        starts,
        lambda before: fit_heads_from_selection(selected, before),
    )
    preds: dict[str, dict[str, float]] = {}
    segments = []
    bounds: list[str | None] = [*starts[1:], None]
    for (start, heads), end in zip(refits, bounds, strict=True):
        seg = [r for r in usable(window) if r.date >= start and (end is None or r.date < end)]
        if not seg:
            continue
        outs = head_outputs(heads, design(seg), np.array([r.baseline for r in seg], dtype=float))
        preds.update({r.event_id: o for r, o in zip(seg, outs, strict=True)})
        segments.append(
            {
                "start": start,
                "end_exclusive": end,
                "last_date": max(r.date for r in seg),
                "n": len(seg),
                "fit_rows": sum(r.features is not None and r.date < start for r in rows),
                "event_ids": [r.event_id for r in seg],
            }
        )
    return preds, segments


def holdout_records(
    window: Sequence[Row],
    teams: dict[str, tuple[str, str]],
    v91: dict[str, dict[str, Any]],
    model: Any,
    wf: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    """One record per game that has a close or a v9.1 projection: actuals and every forecaster."""
    from scipy.special import ndtr

    out = []
    for r in usable(window):
        assert r.features is not None
        has_close = r.line_margin is not None and r.line_total is not None
        v = v91.get(r.event_id) or {}
        has_v91 = all(v.get(k) is not None for k in ("v91s_margin", "v91s_p_home_ml", "v91t_total"))
        if not (has_close or has_v91):
            continue
        if r.y_margin is None or r.y_total is None:
            raise ValueError(f"row {r.event_id} dated {r.date} has no outcome (masked)")
        home, away = teams[r.event_id]
        line = (r.line_margin, r.line_total) if has_close else (None, None)
        rec: dict[str, Any] = {
            "event_id": r.event_id,
            "date": r.date,
            "season": r.season_year,
            "season_type": r.season_type,
            "home": home,
            "away": away,
            "actual_margin": float(r.y_margin),
            "actual_total": float(r.y_total),
            "actual_home_win": int(r.y_margin > 0),
            **model_outputs(model, [float(x) for x in r.features], *line),
            **wf[r.event_id],
            "v10_margin": line[0],
            "v10_total": line[1],
            "v10_p_home": None if line[0] is None else clip_p(float(ndtr(line[0] / SPREAD_SIGMA_V10))),
            "v91_margin": float(v["v91s_margin"]) if has_v91 else None,
            "v91_total": float(v["v91t_total"]) if has_v91 else None,
            "v91_p_home": float(v["v91s_p_home_ml"]) if has_v91 else None,
            "in_a_v10": int(has_close),
            "in_a_v91": int(has_v91),
            "in_a_3": int(has_close and has_v91),
        }
        rec["closer_margin_ml_v10"] = closer(rec["ml_margin"], rec["v10_margin"], rec["actual_margin"])
        rec["closer_total_ml_v10"] = closer(rec["ml_total"], rec["v10_total"], rec["actual_total"])
        out.append(rec)
    return out


def forward_test_inputs(
    ml_ae: np.ndarray, v10_ae: np.ndarray, dates: Sequence[str], boot: ClusterBootstrap, start: str
) -> dict[str, Any]:
    """Pinned forward-test sizing from the holdout paired margin error (positive delta = ML better)."""
    diff = ml_ae - v10_ae
    n = len(diff)
    delta = float(-diff.mean())
    s_d = float(diff.std(ddof=1))
    boots = boot.means(diff, boot.row_idx(list(dates)))
    deff = float(np.nanvar(boots, ddof=1) / (s_d**2 / n))
    out: dict[str, Any] = {
        "delta": delta,
        "s_d": s_d,
        "deff": deff,
        "n": n,
        "games_per_day": FORWARD_GAMES_PER_DAY,
        "deadline": FORWARD_DEADLINE,
        "cohort": "final pre-tip nba-anchor-v10 Flat rows (spread and total) of games on ET dates after the "
        "Task 3 commit date; nba-ml-v10 frozen heads applied read-only to features from a history built "
        "with the union rule (deep archive plus current live store)",
        "primary": "paired per-game margin absolute error, nba-ml-v10 minus nba-anchor-v10 stored blended mean",
        "secondary": "total absolute error against v10; win log loss against served lr-v5",
        "pass_rule": "mean difference below 0 and 95% date-cluster upper bound below 0, read once at n_min; "
        "FAIL is final",
        "meaning_of_pass": "only makes nba-ml-v10 eligible for the governed path (ablation or challenger "
        "harness, then operator-run promotion)",
    }
    if delta <= 0:
        out.update({"status": "not powerable", "note": "not powerable; no forward test is worth running"})
        return out
    n_min = max(FORWARD_MIN_N, int(np.ceil(deff * ((Z_95 + Z_POWER_80) * s_d / delta) ** 2)))
    first = datetime.fromisoformat(start).date()
    earliest = first + timedelta(days=int(np.ceil(n_min / FORWARD_GAMES_PER_DAY)))
    out.update(
        {
            "status": "powerable",
            "n_min": n_min,
            "start_after": start,
            "earliest_date": earliest.isoformat(),
            "fits_before_deadline": earliest.isoformat() <= FORWARD_DEADLINE,
        }
    )
    return out


def compute_holdout(
    records: list[dict[str, Any]], segments: list[dict[str, Any]], forward_start: str
) -> dict[str, Any]:
    from model_prediction.models.nba_ml_v10 import POSTSEASON_TYPES

    act = actuals_from(records)
    boot = ClusterBootstrap(act.dates)
    s = {name: series_from(records, name) for name in HOLDOUT_SERIES}
    flag = {k: np.array([bool(r[k]) for r in records]) for k in ("in_a_v10", "in_a_v91", "in_a_3")}
    a10, a91, a3 = flag["in_a_v10"], flag["in_a_v91"], flag["in_a_3"]
    sets = {
        key: {
            "n": int(mask.sum()),
            "dates": len({d for d, keep in zip(act.dates, mask, strict=True) if keep}),
            "metrics": {name: metric_block(s[name], act, mask) for name in HOLDOUT_SERIES},
        }
        for key, mask in (("A_v10", a10), ("A_v91", a91), ("A_3", a3))
    }
    comp = {
        "vs_v10": paired(s["ml"], s["v10"], act, a10, boot),
        "vs_v91": paired(s["ml"], s["v91"], act, a91, boot),
        "vs_hco": paired(s["ml"], s["hco"], act, a10, boot),
        "vs_elo": paired(s["ml"], s["elo"], act, a10, boot),
        "anchored_vs_v10": paired(s["anchored"], s["v10"], act, a10, boot, ANCHORED_METRICS),
        "la_vs_v10": paired(s["la"], s["v10"], act, a10, boot),
        "wf_vs_frozen": paired(s["wf"], s["ml"], act, a10, boot),
        "wf_vs_v10": paired(s["wf"], s["v10"], act, a10, boot),
        "wf_vs_v91": paired(s["wf"], s["v91"], act, a91, boot),
    }
    ids = np.array([r["event_id"] for r in records])
    for seg in segments:
        mask = np.isin(ids, seg.pop("event_ids"))
        seg["metrics"] = {
            name: metric_block(s[name], act, mask) for name in ("ml", "wf", "hco", "elo", "v10", "v91")
        }
    seasons = sorted({r["season"] for r in records})
    slice_masks: list[tuple[str, np.ndarray]] = [
        (f"season {y - 1}-{str(y)[2:]}", np.array([r["season"] == y for r in records])) for y in seasons
    ]
    slice_masks += [
        ("regular season", np.array([r["season_type"] == "regular-season" for r in records])),
        ("postseason and play-in", np.array([r["season_type"] in POSTSEASON_TYPES for r in records])),
        (f"ET {HOLDOUT_RECENT_FROM} onward", np.array([r["date"] >= HOLDOUT_RECENT_FROM for r in records])),
    ]
    slices = []
    for name, mask in slice_masks:
        slices.append(
            {
                "slice": name,
                "n": int((mask & a10).sum()),
                "dates": len({d for d, keep in zip(act.dates, mask & a10, strict=True) if keep}),
                "metrics": {k: metric_block(s[k], act, mask & a10) for k in ("ml", "v10", "v91")},
                "vs_v10": paired(s["ml"], s["v10"], act, mask & a10, boot, squared=False),
                "vs_v91": paired(s["ml"], s["v91"], act, mask & a91, boot, squared=False),
            }
        )
    in10 = [r for r in records if r["in_a_v10"]]
    forward = forward_test_inputs(
        losses(s["ml"], act)["margin_ae"][a10],
        losses(s["v10"], act)["margin_ae"][a10],
        [r["date"] for r in in10],
        boot,
        forward_start,
    )
    forward["delta_total"] = -comp["vs_v10"]["total_mae"]["mean"]
    return {
        "window": {
            "start": min(act.dates),
            "end": max(act.dates),
            "n": len(records),
            "dates": len(set(act.dates)),
        },
        "n_vs_v10": int(a10.sum()),
        "n_vs_v91": int(a91.sum()),
        "n_three_way": int(a3.sum()),
        "season_type_mix": {
            t: sum(r["season_type"] == t for r in records)
            for t in sorted({r["season_type"] for r in records})
        },
        "sets": sets,
        "paired": comp,
        "labels": {k: labels_of(comp[k], LABELLED) for k in ("vs_v10", "vs_v91")}
        | {"anchored_vs_v10": labels_of(comp["anchored_vs_v10"], ANCHORED_METRICS)},
        "segments": segments,
        "slices": slices,
        "disagreements": {
            m: disagreement_table(in10, m, HOLDOUT_TOP_DISAGREE, "v91")
            for m in ("margin", "total", "moneyline")
        },
        "closer_counts": closer_counts(in10),
        "forward_test": forward,
    }


def closer_counts(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out = {}
    for market, key, truth in (
        ("margin", "margin", "actual_margin"),
        ("total", "total", "actual_total"),
        ("moneyline", "p_home", "actual_home_win"),
    ):
        names = [closer(r.get(f"ml_{key}"), r.get(f"v10_{key}"), float(r[truth])) for r in records]
        out[market] = {k: names.count(k) for k in ("ML", "v10", "tie")}
    return out


def csv_text(records: Sequence[dict[str, Any]]) -> str:
    buf = io.StringIO()
    columns = list(records[0])
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for r in records:
        writer.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    return buf.getvalue()


def strict_json(payload: Any) -> str:
    """Serialise exactly as the result files are written; NaN is a bug, not a value."""
    return json.dumps(jsonable(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def team_names(paths: Paths, window_start: str) -> dict[str, tuple[str, str]]:
    return {
        r["event_id"]: (r["home"], r["away"])
        for r in read_jsonl(paths.feature_rows)
        if r["date"] >= window_start
    }


def run_holdout(paths: Paths, dry_run: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The holdout scoring path. The dry run feeds it the last 30 validation dates, whose outcomes are used."""
    from model_prediction.models.nba_ml_v10 import nba_ml_v10_model

    manifest = read_json(paths.manifest)
    fit = read_json(paths.out / "fit_selection.json")
    split = manifest["split"]
    hold_start = split["holdout_start"]
    model = nba_ml_v10_model(paths.root / DEFAULT_ARTIFACT_REL)
    if model.artifact["anchored"]["spread"]["lambda_served"] != fit["lambda_ml"]["spread"]["lambda_served"]:
        raise SystemExit("artifact lambda differs from fit_selection.json")
    masked = load_rows(paths.feature_rows, hold_start)
    v91 = {r["event_id"]: r for r in read_jsonl(paths.v91_rows)}
    hold_masked = [r for r in masked.rows if r.date >= hold_start]
    n_close = sum(r.features is not None and r.line_margin is not None for r in hold_masked)
    n_v91 = sum((v91.get(r.event_id) or {}).get("v91s_margin") is not None for r in hold_masked)
    meta = read_json(paths.features_meta)
    extraction = {
        "n_holdout": len(hold_masked),
        "n_a_v10": n_close,
        "n_v91": n_v91,
        "no_call": [r.event_id for r in hold_masked if r.features is None],
    }
    expected = (split["n_holdout"], meta["rows_with_close_by_split"]["holdout"], manifest["v91_holdout_rows"])
    if (extraction["n_holdout"], extraction["n_a_v10"], extraction["n_v91"]) != expected:
        raise SystemExit(f"holdout extraction check failed: {extraction} against {expected}")
    if dry_run:
        val_dates = sorted({r.date for r in masked.rows if split["validation_start"] <= r.date < hold_start})
        first = val_dates[-DRYRUN_DATES]
        rows = [r for r in masked.rows if r.date < hold_start]
        window = [r for r in rows if r.date >= first]
    else:
        append_read_log(paths, "holdout")
        rows = load_rows(paths.feature_rows, hold_start, allow_holdout=True).rows
        window = [r for r in rows if r.date >= hold_start]
        first = hold_start
    check_fit_rows(rows)
    wf, segments = holdout_wf(rows, window, fit["selected"])
    records = holdout_records(window, team_names(paths, first), v91, model, wf)
    result = compute_holdout(records, segments, et_date_of(datetime.now(UTC)))
    result["extraction"] = extraction
    result["no_call_games"] = [
        {"event_id": r.event_id, "date": r.date, "reason": r.no_call} for r in window if r.features is None
    ]
    return result, records


def cmd_holdout(args: argparse.Namespace) -> int:
    blackout_guard()
    paths = default_paths()
    if args.dry_run:
        result, records = run_holdout(paths, dry_run=True)
        strict_json(result)
        csv_text(records)
        print("DRY RUN on the last 30 validation dates; nothing written or logged")
        print(
            json.dumps(
                {k: result[k] for k in ("window", "n_vs_v10", "n_vs_v91", "labels", "extraction")}, indent=1
            )
        )
        return 0
    reasons = read_refusals("holdout", paths)
    if reasons:
        print("REFUSED:", *reasons, sep="\n  ")
        return 2
    result, records = run_holdout(paths, dry_run=False)
    result["reads"] = sum(e.get("cmd") == "holdout" for e in read_log_entries(paths))
    result["artifact_sha256"] = sha256_file(paths.root / DEFAULT_ARTIFACT_REL)
    result["code_head"] = git_head()
    text = strict_json(result)
    write_text(paths.out / "same_game_holdout.csv", csv_text(records))
    write_text(paths.out / "holdout_result.json", text)
    print(
        json.dumps(
            {k: result[k] for k in ("window", "n_vs_v10", "n_vs_v91", "labels", "forward_test")}, indent=1
        )
    )
    return 0


# ------------------------------------------------------------------------------------------ reads: live era
def side_of(mean: float | None, line: float, above: str, below: str) -> str | None:
    """The side a projection picks against a contract line (home-margin convention); None when equal."""
    if mean is None or mean == line:
        return None
    return above if mean > line else below


def side_ml(p_home: float | None) -> str | None:
    return side_of(p_home, 0.5, "home", "away")


def settled_scores(conn: sqlite3.Connection) -> dict[str, tuple[int, int]]:
    """(home, away) final score per event from the settled v10 Flat rows' decision payload."""
    out: dict[str, tuple[int, int]] = {}
    query = (
        "select event_id, decision_payload_json from ledger_records where ledger_tier='flat' and sport='nba' "
        "and model_id=? and status='settled'"
    )
    for event_id, payload in conn.execute(query, (V10_MODEL_ID,)):
        data = json.loads(payload or "{}") or {}
        home, away = data.get("home_score"), data.get("away_score")
        if home is None or away is None or "" in (home, away):
            continue
        score = (int(float(home)), int(float(away)))
        if out.setdefault(str(event_id), score) != score:
            raise ValueError(f"settled rows disagree on the score of {event_id}")
    return out


def build_live_cohort(
    v10_rows: dict[tuple[str, str], dict[str, Any]],
    lr_rows: dict[tuple[str, str], dict[str, Any]],
    settled: dict[str, tuple[int, int]],
    stores: Sequence[tuple[str, dict[str, Any]]],
    cap: str = LIVE_FEATURES_END,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Games with a final pre-tip v10 spread and total row, up to the latest fully scored ET date (capped).

    ``stores`` are (name, {event_id: GameRecord}) in score-source order after the settled ledger row."""
    dates = live_event_dates(v10_rows)
    events: dict[str, dict[str, Any]] = {}
    incomplete: list[str] = []
    mismatches: list[str] = []
    for event_id, day in dates.items():
        if day < LIVE_START:
            continue
        spread, total = v10_rows.get((event_id, "spread")), v10_rows.get((event_id, "total"))
        if spread is None or total is None:
            incomplete.append(event_id)
            continue
        score, source = settled.get(event_id), "settled_ledger_row"
        teams: tuple[str, str] | None = None
        for name, games in stores:
            g = games.get(event_id)
            if g is None:
                continue
            teams = teams or (g.home_team, g.away_team)
            if score is None:
                score, source = (g.home_score, g.away_score), name
            elif (g.home_score, g.away_score) != score:
                mismatches.append(f"{event_id}:{name}")
        lr = lr_rows.get((event_id, "moneyline"))
        events[event_id] = {
            "event_id": event_id,
            "date": day,
            "score": score,
            "score_source": source if score is not None else None,
            "teams": teams,
            "spread": spread["snapshot"],
            "total": total["snapshot"],
            "lr": None
            if lr is None
            else {"selection": lr["selection"], "model_probability": lr["model_probability"]},
        }
    all_dates = sorted({e["date"] for e in events.values()})
    full = [d for d in all_dates if all(e["score"] is not None for e in events.values() if e["date"] == d)]
    latest = max(full) if full else None
    end = min(latest, cap) if latest else None
    inside = [e for e in events.values() if end is not None and e["date"] <= end]
    cohort = sorted((e for e in inside if e["score"] is not None), key=lambda e: (e["date"], e["event_id"]))
    sources: dict[str, int] = defaultdict(int)
    for e in cohort:
        sources[e["score_source"]] += 1
    meta = {
        "start": LIVE_START,
        "end": end,
        "latest_fully_scored_date": latest,
        "cap": cap,
        "cap_binds": bool(latest and latest > cap),
        "events_with_v10_rows": len(events),
        "events_after_window": sum(e["date"] > (end or "") for e in events.values()),
        "events_missing_a_market": sorted(incomplete),
        "unscored_in_window": sorted(e["event_id"] for e in inside if e["score"] is None),
        "score_sources": dict(sources),
        "score_mismatches": sorted(mismatches),
        "without_lr_v5_row": sorted(e["event_id"] for e in cohort if e["lr"] is None),
    }
    return cohort, meta


def live_planning_check(cohort: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """v10-only numbers on ET dates through 2026-12-01 must equal the planning values; no ML number."""
    games = [e for e in cohort if e["date"] <= LIVE_FEATURES_END]
    if not games:
        raise SystemExit("planning check: no live-era games")
    # Serving stores anchor_mean unrounded and blended_mean as round(..., 4)
    # (cli/forecast_nba_anchor_v10.py), so at lambda 0 they agree only after rounding. The first pinned
    # form (equality within 1e-9) failed on 130 of 150 rows, largest gap 4.988e-05; amended 2026-12-02
    # before any logged read, with operator approval.
    worst = max(
        abs(float(e[m]["blended_mean"]) - round(float(e[m]["anchor_mean"]), 4))
        for e in games
        for m in ("spread", "total")
    )
    lambda_nonzero = sum(
        e[m].get("lambda") is None or float(e[m]["lambda"]) != 0.0 for e in games for m in ("spread", "total")
    )
    margin = np.array([e["score"][0] - e["score"][1] for e in games], dtype=float)
    total = np.array([e["score"][0] + e["score"][1] for e in games], dtype=float)
    am = np.array([float(e["spread"]["anchor_mean"]) for e in games])
    at = np.array([float(e["total"]["anchor_mean"]) for e in games])
    got = {
        "n": len(games),
        "n_dates": len({e["date"] for e in games}),
        "max_blended_minus_rounded_anchor": worst,
        "rows_with_nonzero_or_missing_lambda": lambda_nonzero,
        "anchor_margin_mae": float(np.abs(am - margin).mean()),
        "anchor_total_mae": float(np.abs(at - total).mean()),
        "anchor_total_bias": float((at - total).mean()),
        "corr_anchor_margin_actual": float(np.corrcoef(am, margin)[0, 1]),
        "mean_actual_margin": float(margin.mean()),
        "et_date_rule_holds": True,  # live_event_dates raises otherwise
    }
    bad = [k for k in ("n", "n_dates") if got[k] != LIVE_PLAN[k]]
    bad += [
        k
        for k in ("anchor_margin_mae", "anchor_total_mae", "anchor_total_bias")
        if abs(got[k] - LIVE_PLAN[k]) > LIVE_PLAN_TOL
    ]
    if worst > 1e-9:
        bad.append("max_blended_minus_rounded_anchor")
    if lambda_nonzero:
        bad.append("rows_with_nonzero_or_missing_lambda")
    if not got["corr_anchor_margin_actual"] > 0:
        bad.append("corr_anchor_margin_actual")
    if bad:
        raise SystemExit(f"live planning check failed on {bad}: {got}")
    return got


def live_records(
    cohort: Sequence[dict[str, Any]],
    ml: dict[str, dict[str, Any]],
    identity: bool = False,
) -> list[dict[str, Any]]:
    """One record per live game: actuals, references, ML outputs, picked sides and who was closer.

    ``ml`` holds the per-event model outputs. ``identity`` (dry run) replaces every other forecaster by
    v10, so the compute path runs without producing any number that was not read in planning."""
    from scipy.special import ndtr

    out = []
    for e in cohort:
        spread, total = e["spread"], e["total"]
        home_score, away_score = e["score"]
        margin, points = float(home_score - away_score), float(home_score + away_score)
        v10_margin, v10_total = float(spread["blended_mean"]), float(total["blended_mean"])
        v10_p = clip_p(float(ndtr(v10_margin / float(spread["sigma"]))))
        if identity:
            outputs: dict[str, Any] = {
                f"{p}_{k}": v
                for p in ("ml", "la", "anchored", "wf", "hco", "elo", "v91_replay")
                for k, v in (("margin", v10_margin), ("total", v10_total), ("p_home", v10_p))
            }
            engine_margin, engine_total, lr_p = v10_margin, v10_total, v10_p
        else:
            outputs = ml[e["event_id"]]
            engine_margin, engine_total = float(spread["model_mean"]), float(total["model_mean"])
            lr = e["lr"]
            lr_p = None
            if lr is not None and lr["model_probability"] is not None:
                if lr["selection"] not in ("home", "away"):
                    raise ValueError(f"unexpected lr-v5 selection {lr['selection']!r}")
                p = float(lr["model_probability"])
                lr_p = p if lr["selection"] == "home" else 1.0 - p
        home, away = e["teams"]
        spread_line, total_line = float(spread["contract_line"]), float(total["contract_line"])
        rec: dict[str, Any] = {
            "event_id": e["event_id"],
            "date": e["date"],
            "home": home,
            "away": away,
            "anchor_source_spread": spread["anchor_source"],
            "anchor_source_total": total["anchor_source"],
            "model_source_spread": spread["model_source"],
            "model_source_total": total["model_source"],
            "contract_line_spread": spread_line,
            "contract_line_total": total_line,
            "actual_margin": margin,
            "actual_total": points,
            "actual_home_win": int(margin > 0),
            "score_source": e["score_source"],
            **outputs,
            "v10_margin": v10_margin,
            "v10_total": v10_total,
            "v10_p_home": v10_p,
            "engine_margin": engine_margin,
            "engine_total": engine_total,
            "lr_p_home": lr_p,
        }
        rec["v10_side_spread"] = spread["side"]
        rec["v10_side_total"] = total["side"]
        for name in ("ml", "anchored", "engine"):
            rec[f"{name}_side_spread"] = side_of(rec[f"{name}_margin"], spread_line, "home", "away")
            rec[f"{name}_side_total"] = side_of(rec[f"{name}_total"], total_line, "over", "under")
        for name in ("ml", "anchored", "v10", "lr"):
            rec[f"{name}_side_ml"] = side_ml(rec[f"{name}_p_home"])
        rec["result_side_spread"] = side_of(margin, spread_line, "home", "away")
        rec["result_side_total"] = side_of(points, total_line, "over", "under")
        rec["result_side_ml"] = "home" if margin > 0 else "away"
        rec["closer_margin_ml_v10"] = closer(rec["ml_margin"], v10_margin, margin)
        rec["closer_total_ml_v10"] = closer(rec["ml_total"], v10_total, points)
        rec["closer_p_ml_v10"] = closer(rec["ml_p_home"], v10_p, float(margin > 0))
        rec["closer_p_ml_lr"] = closer(rec["ml_p_home"], lr_p, float(margin > 0), ("ML", "lr-v5"))
        rec["closer_margin_anchored_v10"] = closer(
            rec["anchored_margin"], v10_margin, margin, ("anchored", "v10")
        )
        rec["closer_total_anchored_v10"] = closer(
            rec["anchored_total"], v10_total, points, ("anchored", "v10")
        )
        out.append(rec)
    return out


def side_agreement(records: Sequence[dict[str, Any]], market: str, a: str, b: str) -> dict[str, Any]:
    """Agreement rate of two forecasters' picked sides and, where they differ, which side the result took."""
    suffix = {"spread": "spread", "total": "total", "moneyline": "ml"}[market]
    pairs = [(r[f"{a}_side_{suffix}"], r[f"{b}_side_{suffix}"], r[f"result_side_{suffix}"]) for r in records]
    both = [(x, y, z) for x, y, z in pairs if x is not None and y is not None]
    agree = sum(x == y for x, y, _ in both)
    differ = [(x, y, z) for x, y, z in both if x != y]
    return {
        "market": market,
        "first": a,
        "second": b,
        "n": len(both),
        "no_side": len(pairs) - len(both),
        "agree": agree,
        "rate": agree / len(both) if both else None,
        "wilson": wilson(agree, len(both)),
        "disagree": len(differ),
        "result_took_first": sum(z == x for x, _, z in differ),
        "result_took_second": sum(z == y for _, y, z in differ),
        "push": sum(z is None for _, _, z in differ),
    }


def what_changed(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for market, key in (("margin", "margin"), ("total", "total"), ("moneyline", "p_home")):
        gap = np.array([r[f"ml_{key}"] - r[f"v10_{key}"] for r in records], dtype=float)
        agap = np.array([r[f"anchored_{key}"] - r[f"v10_{key}"] for r in records], dtype=float)
        block: dict[str, float | None] = {
            "mean_abs_ml_minus_v10": float(np.abs(gap).mean()),
            "mean_ml_minus_v10": float(gap.mean()),
            "max_abs_ml_minus_v10": float(np.abs(gap).max()),
            "mean_abs_anchored_minus_v10": float(np.abs(agap).mean()),
            "max_abs_anchored_minus_v10": float(np.abs(agap).max()),
            "sd_ml": float(np.std([r[f"ml_{key}"] for r in records])),
            "sd_v10": float(np.std([r[f"v10_{key}"] for r in records])),
        }
        if market != "moneyline":
            block["sd_actual"] = float(np.std([r[f"actual_{market}"] for r in records]))
            block["corr_ml_actual"] = (
                float(
                    np.corrcoef([r[f"ml_{key}"] for r in records], [r[f"actual_{market}"] for r in records])[
                        0, 1
                    ]
                )
                if np.std([r[f"ml_{key}"] for r in records]) > 0
                else None
            )
            block["corr_v10_actual"] = (
                float(
                    np.corrcoef([r[f"v10_{key}"] for r in records], [r[f"actual_{market}"] for r in records])[
                        0, 1
                    ]
                )
                if np.std([r[f"v10_{key}"] for r in records]) > 0
                else None
            )
        out[market] = block
    out["closer"] = closer_counts(records)
    return out


def compute_live(records: list[dict[str, Any]]) -> dict[str, Any]:
    act = actuals_from(records)
    boot = ClusterBootstrap(act.dates)
    s = {name: series_from(records, name) for name in LIVE_SERIES}
    everything = np.ones(len(records), dtype=bool)

    def block(mask: np.ndarray, names: Sequence[str] = LIVE_SERIES) -> dict[str, Any]:
        return {n: metric_block(s[n], act, mask) for n in names}

    comp = {
        "vs_v10": paired(s["ml"], s["v10"], act, everything, boot),
        "vs_engine": paired(s["ml"], s["engine"], act, everything, boot, ENGINE_METRICS),
        "vs_lr_v5": paired(s["ml"], s["lr"], act, everything, boot, LR_METRICS, from_prob=True),
        "anchored_vs_v10": paired(s["anchored"], s["v10"], act, everything, boot, ANCHORED_METRICS),
        "la_vs_v10": paired(s["la"], s["v10"], act, everything, boot),
        "wf_vs_v10": paired(s["wf"], s["v10"], act, everything, boot),
        "vs_hco": paired(s["ml"], s["hco"], act, everything, boot),
        "vs_elo": paired(s["ml"], s["elo"], act, everything, boot),
    }
    by_day = []
    for day in boot.unique:
        mask = np.array([d == day for d in act.dates])
        by_day.append(
            {
                "date": day,
                "n": int(mask.sum()),
                "metrics": block(mask, ("ml", "anchored", "v10", "engine", "lr", "hco")),
                "vs_v10": paired(s["ml"], s["v10"], act, mask, boot, squared=False),
            }
        )
    by_source = []
    for source in sorted({r["model_source_spread"] for r in records}):
        mask = np.array([r["model_source_spread"] == source for r in records])
        by_source.append(
            {
                "model_source": source,
                "n": int(mask.sum()),
                "dates": [
                    min(d for d, k in zip(act.dates, mask, strict=True) if k),
                    max(d for d, k in zip(act.dates, mask, strict=True) if k),
                ],
                "metrics": block(mask, ("ml", "v10", "engine")),
                "vs_engine": paired(
                    s["ml"], s["engine"], act, mask, boot, ("margin_mae", "winner_correct"), squared=False
                ),
            }
        )
    agreement = [
        side_agreement(records, market, a, b)
        for market, a, b in (
            ("spread", "ml", "v10"),
            ("spread", "anchored", "v10"),
            ("spread", "ml", "engine"),
            ("total", "ml", "v10"),
            ("total", "anchored", "v10"),
            ("total", "ml", "engine"),
            ("moneyline", "ml", "v10"),
            ("moneyline", "anchored", "v10"),
            ("moneyline", "ml", "lr"),
        )
    ]
    return {
        "n": len(records),
        "n_dates": len(boot.unique),
        "metrics": block(everything),
        "metrics_lr_from_probability": metric_block(s["ml"], act, everything, from_prob=True),
        "paired": comp,
        "labels": {
            "vs_v10": labels_of(comp["vs_v10"], LABELLED),
            "vs_engine": labels_of(comp["vs_engine"], ENGINE_METRICS),
            "vs_lr_v5": labels_of(comp["vs_lr_v5"], LR_METRICS),
            "anchored_vs_v10": labels_of(comp["anchored_vs_v10"], ANCHORED_METRICS),
        },
        "by_day": by_day,
        "by_model_source": by_source,
        "agreement": agreement,
        "disagreements": {
            m: disagreement_table(records, m, LIVE_TOP_DISAGREE, "engine")
            for m in ("margin", "total", "moneyline")
        },
        "what_changed": what_changed(records),
    }


def load_live_cohort(paths: Paths, ledger: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    conn = open_ledger_ro(ledger)
    try:
        v10 = final_pretip_rows(conn, V10_MODEL_ID, ("spread", "total"))
        lr = final_pretip_rows(conn, LR_MODEL_ID, ("moneyline",))
        settled = settled_scores(conn)
    finally:
        conn.close()
    stores = [
        (name, {g.event_id: g for g in FeatureStore(root).load_games("nba")})
        for name, root in (("frozen_store", paths.history_root), ("live_store", paths.root / "data"))
    ]
    return build_live_cohort(v10, lr, settled, stores)


def live_model_outputs(
    paths: Paths, cohort: Sequence[dict[str, Any]], model: Any, wf_heads: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """ML, line-aware, anchored (decision-time anchor as line), P-wf2027, baselines and the v9.1 replay."""
    rows = {r["event_id"]: r for r in read_jsonl(paths.live_feature_rows)}
    out: dict[str, dict[str, Any]] = {}
    for e in cohort:
        features = rows[e["event_id"]]["features"]
        x = np.asarray([features], dtype=float)
        base = np.array([features[FEATURE_NAMES.index("league_total_baseline")]], dtype=float)
        out[e["event_id"]] = {
            **model_outputs(
                model, features, float(e["spread"]["anchor_mean"]), float(e["total"]["anchor_mean"])
            ),
            **head_outputs(wf_heads, x, base)[0],
        }
    # informational column only: the v9.1 replay under the holdout rule (three-season window), not scored
    engines = V91Engines.from_artifacts(paths)
    frozen = FeatureStore(paths.history_root)
    games = {g.event_id: g for g in frozen.load_games("nba")}
    for day in sorted({e["date"] for e in cohort}):
        todays = [games[e["event_id"]] for e in cohort if e["date"] == day and e["event_id"] in games]
        for row in v91_rows_for_day(engines, frozen.games_before("nba", day), todays, {}, True):
            out[row["event_id"]].update(
                {
                    "v91_replay_margin": row["v91s_margin"],
                    "v91_replay_total": row["v91t_total"],
                    "v91_replay_p_home": row["v91s_p_home_ml"],
                }
            )
    for values in out.values():
        for key in ("v91_replay_margin", "v91_replay_total", "v91_replay_p_home"):
            values.setdefault(key, None)
    return out


def live_coverage(paths: Paths, cohort: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = {r["event_id"]: r for r in read_jsonl(paths.live_feature_rows)}
    missing = [e["event_id"] for e in cohort if (rows.get(e["event_id"]) or {}).get("features") is None]
    mismatch = [
        e["event_id"]
        for e in cohort
        if e["event_id"] in rows
        and (rows[e["event_id"]]["home"], rows[e["event_id"]]["away"]) != tuple(e["teams"] or ())
    ]
    wrong_date = [
        e["event_id"] for e in cohort if e["event_id"] in rows and rows[e["event_id"]]["date"] != e["date"]
    ]
    return {
        "games": len(cohort),
        "without_features": missing,
        "team_mismatch": mismatch,
        "date_mismatch": wrong_date,
    }


def side_orientation(cohort: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """v10's serving side rule (models/nba_anchor_v10.price_market) must reproduce its stored side.

    At lambda 0 the side is the anchor's side of the contract line; only when the anchor sits exactly on
    the line does the raw engine direction decide. The first form of this check assumed the engine
    direction throughout and matched 40/75 spreads and 39/75 totals; amended 2026-12-02 before any logged
    read, with operator approval."""
    out = {}
    for market, above, below in (("spread", "home", "away"), ("total", "over", "under")):
        got = []
        for e in cohort:
            line = float(e[market]["contract_line"])
            mean = float(e[market]["anchor_mean"])
            if abs(mean - line) < 1e-9:
                side = below if float(e[market]["model_mean"]) < line else above
            else:
                side = side_of(mean, line, above, below)
            got.append(side == e[market]["side"])
        out[market] = {"n": len(got), "match": sum(got)}
    return out


def input_hashes(paths: Paths) -> dict[str, str]:
    files = {
        "history_store": paths.history_games,
        "feature_rows": paths.feature_rows,
        "live_feature_rows": paths.live_feature_rows,
        "v91_rows": paths.v91_rows,
        "scoreboard_index": paths.scoreboard,
        "closing_lines": paths.closes,
        "module": paths.module_file,
        "artifact": paths.root / DEFAULT_ARTIFACT_REL,
        "fit_selection": paths.out / "fit_selection.json",
        "manifest": paths.manifest,
        "reproduction": paths.reproduction,
        "holdout_result": paths.out / "holdout_result.json",
        "same_game_holdout": paths.out / "same_game_holdout.csv",
        "live_store_at_read": paths.live_store,
    }
    return {k: sha256_file(p) for k, p in files.items() if p.exists()}


def cmd_live(args: argparse.Namespace) -> int:
    from model_prediction.models.nba_ml_v10 import nba_ml_v10_model

    blackout_guard()
    paths = default_paths()
    if not args.dry_run:
        reasons = read_refusals("live", paths)
        if reasons:
            print("REFUSED:", *reasons, sep="\n  ")
            return 2
    cohort, meta = load_live_cohort(paths, args.ledger)
    planning = live_planning_check(cohort)
    coverage = live_coverage(paths, cohort)
    if coverage["without_features"] or coverage["team_mismatch"] or coverage["date_mismatch"]:
        raise SystemExit(f"live feature rows do not cover the cohort: {coverage}")
    model = nba_ml_v10_model(paths.root / DEFAULT_ARTIFACT_REL)
    orientation = side_orientation(cohort)
    if any(v["match"] < 0.95 * v["n"] for v in orientation.values()):
        raise SystemExit(f"side orientation check failed: {orientation}")
    if args.dry_run:
        records = live_records(cohort, {}, identity=True)
        result = compute_live(records)
        strict_json(result)
        csv_text(records)
        identity = {k: result["paired"]["vs_v10"][k]["mean"] for k in LABELLED}
        print("DRY RUN: v10-only planning check and v10-against-itself identity; nothing written or logged")
        print(
            json.dumps(
                {
                    "cohort": meta,
                    "planning_check": planning,
                    "coverage": coverage,
                    "side_orientation": orientation,
                    "identity_differences": identity,
                    "identity_labels": result["labels"]["vs_v10"],
                },
                indent=1,
            )
        )
        return 0
    # The 2027 refit and every ML projection run BEFORE the read is logged (amended 2026-12-02 with
    # operator approval): neither uses a live outcome, and a crash here must not use up the one live read.
    fit = read_json(paths.out / "fit_selection.json")
    split = read_json(paths.manifest)["split"]
    rows = load_rows(paths.feature_rows, split["holdout_start"], allow_holdout=True).rows
    check_fit_rows(rows)
    wf_heads = fit_heads_from_selection(fit["selected"], rows)
    wf_text = strict_json(
        {
            "model_id": "nba-ml-v10 walk-forward refit before 2026-27 (secondary, not served)",
            "fit_rows": len(usable(rows)),
            "fit_first_date": min(r.date for r in usable(rows)),
            "fit_last_date": max(r.date for r in usable(rows)),
            "selected": fit["selected"],
            "heads": wf_heads,
        }
    )
    ml_outputs = live_model_outputs(paths, cohort, model, wf_heads)
    append_read_log(paths, "live")
    records = live_records(cohort, ml_outputs)
    live = compute_live(records)
    live.update(
        {
            "reads": sum(e.get("cmd") == "live" for e in read_log_entries(paths)),
            "cohort": meta,
            "window": {"start": LIVE_START, "end": meta["end"]},
            "planning_check": planning,
            "coverage": coverage,
            "side_orientation": orientation,
            "games": records,
        }
    )
    write_text(paths.out / "wf2027_models.json", wf_text)
    live["wf2027_sha256"] = sha256_file(paths.out / "wf2027_models.json")
    write_text(paths.out / "same_game_live.csv", csv_text(records))
    holdout = read_json(paths.out / "holdout_result.json")
    protected_end = {rel: git_hash_object(rel) for rel in PROTECTED_DIRTY}
    protected_start = read_json(paths.reproduction)["protected_dirty_hashes"]
    result = {
        "holdout": holdout,
        "live": live,
        "forward_test": holdout["forward_test"],
        "input_sha256": input_hashes(paths),
        "artifact_sha256": sha256_file(paths.root / DEFAULT_ARTIFACT_REL),
        "artifact_hash": model.artifact["artifact_hash"],
        "protected_dirty_hashes_end": protected_end,
        "protected_dirty_changed": sorted(k for k, v in protected_end.items() if protected_start.get(k) != v),
        "read_log": read_log_entries(paths),
        "code_head": git_head(),
    }
    write_text(paths.out / "result.json", strict_json(result))
    print(
        json.dumps(
            {"n": live["n"], "n_dates": live["n_dates"], "labels": live["labels"], "cohort": meta}, indent=1
        )
    )
    return 0


# ------------------------------------------------------------------------------------------ report
PLACEHOLDER = "TO BE WRITTEN"
REPORT_SECTIONS = (
    "## What changed",
    "## 1. Scope and what did not change",
    "## 2. Facts established while planning",
    "## 3. Data, history window and gates",
    "## 4. Model family selection on validation and baselines",
    "## 5. What the model learned",
    "## 6. Leak checks and line sign",
    "## 7. Walk-forward",
    "## 8. Locked holdout: same-game comparison",
    "## 9. Live era from 2026-11-21: same-game comparison",
    "## 10. Line-aware and lambda-anchored variants",
    "## 11. Pre-registered forward test",
    "## 12. Caveats",
    "## 13. Promotion",
    "## 14. Deviations",
    "## 15. Reading",
)
BANNED_PATTERNS = (
    r"\bCLV\b",
    r"closing[- ]line value",
    r"beat(s|ing)? the (market|close|line)",
    r"\bedge\b",
    r"out-?predict",
)
ODDS_TOKEN = re.compile(r"(?<![\w.])[+-](1\d\d|[2-9]\d\d)(?![\w.])")
SERIES_NAMES = {
    "ml": "nba-ml-v10 (ML)",
    "wf": "ML walk-forward refit",
    "la": "ML line-aware",
    "anchored": "nba-ml-anchor-v10",
    "v10": "nba-anchor-v10",
    "v91": "v9.1 replay",
    "engine": "stored engine (v9 / v9.1)",
    "lr": "lr-v5 as served",
    "hco": "home court only",
    "elo": "Elo only",
}
METRIC_NAMES = {
    "margin_mae": "margin MAE",
    "total_mae": "total MAE",
    "win_log_loss": "win log loss",
    "win_brier": "win Brier",
    "winner_correct": "winner correct",
    "margin_mse": "margin MSE (not labelled)",
    "total_mse": "total MSE (not labelled)",
}


def num(x: Any, d: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{d}f}"


def signed(x: Any, d: int = 3) -> str:
    return "n/a" if x is None else f"{x:+.{d}f}"


def pct(x: Any, d: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def interval(e: dict[str, Any], d: int) -> str:
    if e.get("lo") is None:
        return f"{signed(e['mean'], d)} (no date-cluster interval)"
    return f"{signed(e['mean'], d)} [{signed(e['lo'], d)}, {signed(e['hi'], d)}]"


def md_table(inclusion: str, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    """Every table carries its inclusion rule (window, n, dates, filter) directly above it."""

    def line(cells: Sequence[Any]) -> str:
        return "| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |"

    return [f"Inclusion: {inclusion}", "", line(header), "|" + "---|" * len(header), *map(line, rows), ""]


def metrics_table(inclusion: str, blocks: dict[str, Any], names: dict[str, str] | None = None) -> list[str]:
    names = {**SERIES_NAMES, **(names or {})}
    rows = []
    for key, b in blocks.items():
        m, t, w, k = b.get("margin"), b.get("total"), b.get("win"), b.get("winner")
        rows.append(
            [
                names.get(key, key),
                b["n"],
                *([num(m["mae"]), num(m["rmse"]), signed(m["bias"], 2)] if m else ["n/a", "n/a", "n/a"]),
                *([num(t["mae"]), num(t["rmse"]), signed(t["bias"], 2)] if t else ["n/a", "n/a", "n/a"]),
                f"{pct(k['rate'])} [{pct(k['wilson'][0])}, {pct(k['wilson'][1])}]" if k else "n/a",
                num(w["brier"], 4) if w else "n/a",
                num(w["log_loss"], 4) if w else "n/a",
                signed(w["calibration_in_large"], 4) if w else "n/a",
            ]
        )
    header = [
        "forecaster",
        "n",
        "margin MAE",
        "margin RMSE",
        "margin bias",
        "total MAE",
        "total RMSE",
        "total bias",
        "winner correct [95%]",
        "win Brier",
        "win log loss",
        "mean P(home) minus observed",
    ]
    return md_table(inclusion, header, rows)


def value_cell(metric: str, x: float) -> str:
    if metric == "winner_correct":
        return pct(x)
    return num(x, 4 if metric.startswith("win") else (2 if metric.endswith("mse") else 3))


def diff_cell(metric: str, e: dict[str, Any]) -> str:
    return interval(e, 4 if metric.startswith("win") else (2 if metric.endswith("mse") else 3))


def label_cell(metric: str, e: dict[str, Any]) -> str:
    if metric in SQUARED:
        return "-"
    label = e.get("label") or "no label (one date)"
    return f"{label} FEW-CLUSTERS" if e.get("few_clusters") else label


def iid_cell(metric: str, e: dict[str, Any]) -> str:
    iid = e.get("iid")
    if not iid:
        return "-"
    d = 4 if metric.startswith("win") else 3
    return f"[{signed(iid['lo'], d)}, {signed(iid['hi'], d)}] {iid['label']}"


def paired_table(
    inclusion: str,
    comparisons: Sequence[tuple[str, dict[str, Any]]],
    metrics: Sequence[str] | None = None,
) -> list[str]:
    rows = []
    for title, block in comparisons:
        for metric, e in block.items():
            if metrics is not None and metric not in metrics:
                continue
            rows.append(
                [
                    title,
                    METRIC_NAMES[metric],
                    e["n"],
                    value_cell(metric, e["ml"]),
                    value_cell(metric, e["ref"]),
                    diff_cell(metric, e),
                    label_cell(metric, e),
                    iid_cell(metric, e),
                ]
            )
    header = [
        "comparison",
        "metric",
        "n",
        "first",
        "reference",
        "first minus reference [95% date-cluster]",
        "label",
        "iid game-level interval (few clusters)",
    ]
    return md_table(inclusion, header, rows)


def calibration_table(inclusion: str, blocks: dict[str, Any], keys: Sequence[str]) -> list[str]:
    rows = []
    for i in range(10):
        row: list[Any] = [f"{10 * i}% to {10 * (i + 1)}%"]
        for k in keys:
            b = blocks[k]["win"]["bins"][i]
            row += [b["n"], pct(b["mean_p"]), pct(b["observed"])]
        rows.append(row)
    header = ["P(home) bin"]
    for k in keys:
        header += [f"{SERIES_NAMES[k]} n", "mean P", "observed"]
    return md_table(inclusion, header, rows)


def nickname(team: str) -> str:
    return "Trail Blazers" if team.endswith("Trail Blazers") else team.split()[-1]


def matchup(r: dict[str, Any]) -> str:
    return f"{nickname(r['away'])} at {nickname(r['home'])}"


def disagreement_md(inclusion: str, market: str, entries: Sequence[dict[str, Any]], engine: str) -> list[str]:
    def fmt(x: Any) -> str:
        if x is None:
            return "n/a"
        if market == "moneyline":
            return pct(x)
        return signed(x, 1) if market == "margin" else num(x, 1)

    def err(x: float) -> str:
        return num(x, 3) if market == "moneyline" else num(x, 1)

    rows = []
    for e in entries:
        truth = ("home won" if e["actual"] else "away won") if market == "moneyline" else fmt(e["actual"])
        rows.append(
            [
                e["date"],
                f"{nickname(e['away'])} at {nickname(e['home'])}",
                fmt(e["ml"]),
                fmt(e["v10"]),
                fmt(e["engine"]),
                truth,
                err(e["ml_abs_error"]),
                err(e["v10_abs_error"]),
                e["closer"],
            ]
        )
    header = ["ET date", "game", "ML", "v10", engine, "actual", "ML abs error", "v10 abs error", "closer"]
    return md_table(inclusion, header, rows)


def pick_text(r: dict[str, Any], key: str) -> str:
    side = r.get(key)
    if side is None:
        return "push" if key.startswith("result") else "none"
    if side in ("home", "away"):
        return nickname(r[side])
    return str(side)


def game_tables(games: Sequence[dict[str, Any]], inclusion: str) -> list[str]:
    spread_rows = [
        [
            r["date"],
            matchup(r),
            signed(r["actual_margin"], 0),
            signed(r["v10_margin"], 1),
            signed(r["ml_margin"], 1),
            signed(r["anchored_margin"], 1),
            signed(r["engine_margin"], 1),
            signed(r["contract_line_spread"], 1),
            pick_text(r, "result_side_spread"),
            pick_text(r, "v10_side_spread"),
            pick_text(r, "ml_side_spread"),
            pick_text(r, "anchored_side_spread"),
            r["closer_margin_ml_v10"],
        ]
        for r in games
    ]
    total_rows = [
        [
            r["date"],
            matchup(r),
            num(r["actual_total"], 0),
            num(r["v10_total"], 1),
            num(r["ml_total"], 1),
            num(r["anchored_total"], 1),
            num(r["engine_total"], 1),
            num(r["contract_line_total"], 1),
            pick_text(r, "result_side_total"),
            pick_text(r, "v10_side_total"),
            pick_text(r, "ml_side_total"),
            pick_text(r, "anchored_side_total"),
            r["closer_total_ml_v10"],
        ]
        for r in games
    ]
    win_rows = [
        [
            r["date"],
            matchup(r),
            pick_text(r, "result_side_ml"),
            pct(r["v10_p_home"]),
            pct(r["ml_p_home"]),
            pct(r["anchored_p_home"]),
            pct(r["lr_p_home"]),
            pick_text(r, "v10_side_ml"),
            pick_text(r, "ml_side_ml"),
            pick_text(r, "anchored_side_ml"),
            pick_text(r, "lr_side_ml"),
            r["closer_p_ml_v10"],
        ]
        for r in games
    ]
    out = [
        "### Game by game: margin and spread side",
        "",
        (
            "Margins are home score minus away score (positive means the home team won, or is projected to). "
            "The spread contract is in the same convention: the home side means a margin above it. "
            '"v10 line" is the nba-anchor-v10 served projection; "closer" compares the ML and v10 margin errors.'
        ),
        "",
    ]
    out += md_table(
        inclusion,
        [
            "ET date",
            "game",
            "actual margin",
            "v10 line",
            "ML margin",
            "anchored margin",
            "engine margin",
            "spread contract",
            "result side",
            "v10 side",
            "ML side",
            "anchored side",
            "closer (ML or v10)",
        ],
        spread_rows,
    )
    out += ["### Game by game: total", ""]
    out += md_table(
        inclusion,
        [
            "ET date",
            "game",
            "actual total",
            "v10 line",
            "ML total",
            "anchored total",
            "engine total",
            "total contract",
            "result side",
            "v10 side",
            "ML side",
            "anchored side",
            "closer (ML or v10)",
        ],
        total_rows,
    )
    out += [
        "### Game by game: winner",
        "",
        (
            "P(home) is the probability that the home team wins. v10 serves no moneyline: its figure is derived "
            "from its margin and spread sigma."
        ),
        "",
    ]
    out += md_table(
        inclusion,
        [
            "ET date",
            "game",
            "winner",
            "v10 P(home)",
            "ML P(home)",
            "anchored P(home)",
            "lr-v5 P(home)",
            "v10 pick",
            "ML pick",
            "anchored pick",
            "lr-v5 pick",
            "closer (ML or v10)",
        ],
        win_rows,
    )
    return out


def what_changed_table(live: dict[str, Any]) -> list[str]:
    w = live["what_changed"]
    inclusion = (
        f"live era, ET {live['window']['start']}..{live['window']['end']}, n = {live['n']} games on "
        f"{live['n_dates']} dates, every scored game with a final pre-tip v10 spread and total row"
    )
    agreement = {(a["market"], a["first"], a["second"]): a for a in live["agreement"]}
    rows = []
    for market, title in (
        ("margin", "home margin (points)"),
        ("total", "total (points)"),
        ("moneyline", "P(home)"),
    ):
        b, c = w[market], w["closer"][market]
        side = agreement[("spread" if market == "margin" else market, "ml", "v10")]
        fmt = (lambda x: pct(x)) if market == "moneyline" else (lambda x: num(x, 2))
        rows.append(
            [
                title,
                fmt(b["mean_abs_ml_minus_v10"]),
                fmt(b["max_abs_ml_minus_v10"]),
                fmt(b["mean_abs_anchored_minus_v10"]),
                fmt(b["sd_ml"]),
                fmt(b["sd_v10"]),
                num(b.get("sd_actual"), 2) if market != "moneyline" else "n/a",
                f"{side['disagree']} of {side['n']}",
                f"{c['ML']} / {c['v10']} / {c['tie']}",
            ]
        )
    header = [
        "quantity",
        "mean absolute gap, ML to v10",
        "largest gap",
        "mean absolute gap, anchored to v10",
        "spread (SD) of ML forecasts",
        "SD of v10 forecasts",
        "SD of actual results",
        "games where ML picks the other side from v10",
        "games closer: ML / v10 / tie",
    ]
    return md_table(inclusion, header, rows)


def candidate_md(fit: dict[str, Any], head: str) -> list[str]:
    unit = "log loss" if head == "win" else "MSE (points squared)"
    rows = []
    for c in fit["candidates"][head]:
        ci = c.get("ci_vs_hco")
        rows.append(
            [
                c["family"],
                ", ".join(f"{k} {v}" for k, v in c["params"].items()),
                num(c["val_score"], 4 if head == "win" else 3),
                interval(ci, 4 if head == "win" else 2) if ci else "n/a",
                "selected" if c["selected"] else "",
            ]
        )
    s = fit["split_counts"]
    return [f"### {head} head candidates", ""] + md_table(
        f"validation rows without NoCall, n = {s['usable_validation']}, "
        f"ET {fit['windows']['validation_start']}..{fit['windows']['validation_end']}; fit on train only",
        ["family", "parameters", f"validation {unit}", "minus home-court-only [95% date-cluster]", ""],
        rows,
    )


def render_report(
    result: dict[str, Any], fit: dict[str, Any], repro: dict[str, Any], manifest: dict[str, Any]
) -> str:
    hold, live, fwd = result["holdout"], result["live"], result["forward_test"]
    split, windows = manifest["split"], fit["windows"]
    hw, lw = hold["window"], live["window"]
    hold_inc = f"locked holdout, ET {hw['start']}..{hw['end']}, {hw['dates']} dates, completed games without a NoCall"
    inc_a10 = f"{hold_inc}, with a closing line (set A-v10), n = {hold['n_vs_v10']}"
    inc_a91 = f"{hold_inc}, with a v9.1 replay projection (set A-v91), n = {hold['n_vs_v91']}"
    inc_a3 = f"{hold_inc}, with both a closing line and a v9.1 replay (set A-3), n = {hold['n_three_way']}"
    live_inc = (
        f"live era, ET {lw['start']}..{lw['end']}, n = {live['n']} games on {live['n_dates']} dates, every "
        "scored game with a final pre-tip v10 spread and total Flat row"
    )
    close_name = {"v10": "nba-anchor-v10 (the close)"}
    val_inc = (
        f"validation, ET {windows['validation_start']}..{windows['validation_end']}, n = "
        f"{fit['split_counts']['usable_validation']} rows without NoCall"
    )
    train_inc = (
        f"train, ET {windows['train_start']}..{windows['train_end']}, n = "
        f"{fit['split_counts']['usable_train']} rows without NoCall"
    )
    lam = fit["lambda_ml"]
    out: list[str] = [
        "# nba-ml-v10 shadow challenger: a trained, line-free NBA model compared game by game with nba-anchor-v10",
        "",
        (
            "Quick task 261202-ijd. Research shadow only: not served, not registered, not promoted. Accuracy is the "
            "only frame (operator directive 2026-11-28): margin and total error, winner-correct rate, Brier, log "
            "loss and calibration on identical games."
        ),
        "",
        "## What changed",
        "",
        PLACEHOLDER,
        "",
        *what_changed_table(live),
        "## 1. Scope and what did not change",
        "",
        (
            "nba-anchor-v10, the v9, v9.1 and player-v10 modules and artifacts, config/model.yaml, the v10 serving "
            "CLI, the replay harness and the features package are unchanged. config/production.yaml, the auto-buyer "
            "state, the cohorts, the ledgers and every real-money path were not written by this task. The runtime "
            "ledger was opened read-only (SQLite mode=ro) and nothing was written under the runtime root."
        ),
        "",
        (
            "No registry entry was added and no promotion command was run: config/production.yaml carries another "
            "session's uncommitted NBA route change, tests/test_production_registry.py pins the entry counts, and "
            "the forward test below is a read-only replay that needs no serving lane."
        ),
        "",
    ]
    start_hashes = repro["protected_dirty_hashes"]
    out += md_table(
        "the four protected paths that were already dirty when the task started, n = 4, git hash-object at "
        "Task 1 start and after the live read",
        ["path", "at start", "at end", "changed"],
        [
            [
                k,
                str(v)[:12],
                str(result["protected_dirty_hashes_end"].get(k))[:12],
                "yes" if k in result["protected_dirty_changed"] else "no",
            ]
            for k, v in start_hashes.items()
        ],
    )

    # ---- 2
    plan = live["planning_check"]
    out += [
        "## 2. Facts established while planning",
        "",
        (
            "- nba-anchor-v10 is not a trained model: its blend weight (lambda) is 0 in both markets, so the served "
            "projection is the anchor (devigged ESPN consensus, else the Polymarket mid), with sigma "
            f"{SPREAD_SIGMA_V10} for spreads. Its underlying engines are nba-spread-margin-v9-1 and "
            "nba-total-margin-v9-1 (v9 served the spread engine for part of the live era)."
        ),
        "- The holdout is unscored for nba-ml-v10 but not unread (section 12).",
        "- Availability features cannot be replayed point in time for the live era, so the model is team-level.",
        "",
    ]
    out += md_table(
        f"v10-only quantities on the planning cohort, ET dates through {LIVE_FEATURES_END}, re-derived inside "
        f"the live read before any ML number, n = {plan['n']} games",
        ["quantity", "planning value", "re-derived"],
        [
            ["games", LIVE_PLAN["n"], plan["n"]],
            ["ET dates", LIVE_PLAN["n_dates"], plan["n_dates"]],
            ["anchor margin MAE", LIVE_PLAN["anchor_margin_mae"], num(plan["anchor_margin_mae"])],
            ["anchor total MAE", LIVE_PLAN["anchor_total_mae"], num(plan["anchor_total_mae"])],
            ["anchor total minus actual", "+4.38", signed(plan["anchor_total_bias"])],
            ["correlation of anchor margin with actual", "+0.43", signed(plan["corr_anchor_margin_actual"])],
            ["mean actual home margin", "+1.55", signed(plan["mean_actual_margin"])],
        ],
    )

    # ---- 3
    union = manifest["union"]
    g_w, g_p, g_h, g_l, c_a = (repro[k] for k in ("G_W", "G_P", "G_H", "G_L", "C_FUT_A"))
    out += [
        "## 3. Data, history window and gates",
        "",
        f"The frozen history store is the ESPN deep archive ({union['deep_rows']} rows) united with the live "
        f"store ({union['live_rows']} rows) by event id: {union['union_rows']} rows, {union['overlap']} "
        f"overlapping, {union['live_only']} live-only. The live record wins on overlap; differing fields: "
        + "; ".join(
            f"event {d['event_id']} {d['field']} {d['deep']} (archive) against {d['live']} (live)"
            for d in union["differing_fields"]
        )
        + ". Four franchise renames are canonicalised by ESPN team id. A feature for a game on ET date D uses "
        "only games that started before ET midnight of D and only seasons Y-2..Y; missing or thin history "
        "returns a NoCall.",
        "",
    ]
    out += md_table(
        f"all feature rows, n = {manifest['rows']}, ET {manifest['min_date']}..{manifest['max_date']}, split on "
        "complete dates",
        ["window", "ET dates", "games"],
        [
            ["train", f"{split['train_start']}..{split['train_end']}", split["n_train"]],
            ["validation", f"{split['validation_start']}..{split['validation_end']}", split["n_validation"]],
            ["holdout", f"{split['holdout_start']}..{split['last_date']}", split["n_holdout"]],
        ],
    )
    out += md_table(
        "outcome-free gates run before any fit, n as stated per row",
        ["gate", "what it checks", "result"],
        [
            [
                "G-W (blocking)",
                "window and point-in-time audit of every row",
                (
                    f"{'PASS' if g_w['ok'] else 'FAIL'}; {g_w['rows']} rows, {g_w['rows_on_or_after_row_end']} on or "
                    f"after {ROW_END}, NoCall {g_w['no_call_by_reason']}"
                ),
            ],
            [
                "G-P (blocking)",
                "serving-path features equal training-path features on the live era",
                (
                    f"{'PASS' if g_p['ok'] else 'FAIL'}; {g_p['games']} games on {g_p['dates']} dates, max abs "
                    f"difference {g_p['max_abs_diff']}"
                ),
            ],
            [
                "G-H (blocking)",
                "v9.1 replay plumbing reproduces frozen lab rows",
                (
                    f"{'PASS' if g_h['ok'] else 'FAIL'}; {g_h['rows']} rows on {g_h['dates']} dates, max abs "
                    f"difference {g_h['max_abs_diff']}"
                ),
            ],
            [
                "C-FUT-a (blocking)",
                "injecting a game's own result into its history raises",
                f"{'PASS' if c_a['ok'] else 'FAIL'}; {c_a['rows_tested']} rows",
            ],
        ],
    )
    out += md_table(
        f"G-L (measured, not blocking): stored v10 engine mean minus our replay, final pre-tip rows, n = "
        f"{g_l['events']} live-era games on {g_l['dates']} dates; {g_l['spread_v9_rows']} spread rows used v9",
        ["market", "history rule", "matched", "exact (within 0.01)", "signed mean", "signed median"],
        [
            [
                market,
                rule,
                g_l[market][rule]["matched"],
                g_l[market][rule]["exact"],
                signed(g_l[market][rule]["signed_mean"]),
                signed(g_l[market][rule]["signed_median"], 4),
            ]
            for market in ("spread", "total")
            for rule in ("full_store", "window")
        ],
    )
    census = manifest["availability_census"]
    out += [
        (
            f"Availability census: the injury index covers game dates {census['injury_index_first_game_date']} to "
            f"{census['injury_index_last_game_date']}; of {census['live_era_games']} live-era games, "
            f"{census['live_era_games_inside_injury_index_span']} fall inside that span and "
            f"{census['live_era_games_with_box_score']} have a box score; "
            f"{pct(census['share_of_training_rows_inside_span'])} of training rows fall inside it."
        ),
        "",
    ]

    # ---- 4
    out += [
        "## 4. Model family selection on validation and baselines",
        "",
        "Fits use train only; each head is chosen on validation (margin and total by MSE, win by log loss), "
        "ties within 0.01 points squared or 0.0002 going to the earlier candidate (ridge, then the "
        "margin-derived Normal, then XGBoost). " + fit["x_early_stopping_note"],
        "",
    ]
    for head in HEADS:
        out += candidate_md(fit, head)
    b = fit["baselines"]
    out += md_table(
        f"baselines fitted on {train_inc}; never candidates",
        ["baseline", "margin", "total", "P(home)"],
        [
            [
                "home court only",
                f"constant {signed(b['HCO']['margin'])}",
                f"league total baseline {signed(b['HCO']['total_rel'])}",
                f"constant {pct(b['HCO']['win_rate'])}",
            ],
            [
                "Elo only",
                f"{signed(b['ELO']['a'])} {signed(b['ELO']['b'], 5)} x Elo difference",
                "the home-court-only total (Elo carries no total information)",
                f"logistic({signed(b['ELO']['c'], 4)} {signed(b['ELO']['d'], 6)} x Elo difference)",
            ],
        ],
    )
    selected = ", ".join(f"{h}: {fit['selected'][h]['family']} {fit['selected'][h]['params']}" for h in HEADS)
    out += [f"Selected heads: {selected}.", ""]

    # ---- 5
    out += ["## 5. What the model learned", ""]
    for head in HEADS:
        imp = fit["importance"][head]
        coef = imp.get("standardized_coef") or imp.get("total_gain") or {}
        extra = "standardized coefficient" if "standardized_coef" in imp else "total gain"
        out += [f"### {head} head", ""]
        if "note" in imp:
            out += [imp["note"] + ".", ""]
        out += md_table(
            f"top 15 features by permutation importance on {val_inc}; 5 repeats, increase of the head's "
            "selection score",
            ["feature", "permutation increase", extra if coef else "coefficient"],
            [
                [
                    e["feature"],
                    num(e["mean_increase"], 5 if head == "win" else 3),
                    signed(coef[e["feature"]]) if e["feature"] in coef else "n/a",
                ]
                for e in imp["permutation_top"]
            ],
        )
    att = fit["attribution_validation"]
    rows = []
    for key, title, d in (
        ("margin_ae", "margin MAE", 3),
        ("total_ae", "total MAE", 3),
        ("win_ll", "win log loss", 4),
    ):
        rows.append(
            [
                title,
                num(att["P_frozen"][key], d),
                num(att["HCO"][key], d),
                num(att["ELO"][key], d),
                interval(att["P_minus_HCO"][key], d),
                interval(att["P_minus_ELO"][key], d),
            ]
        )
    out += md_table(
        f"attribution on {val_inc}; informational (selection used these rows)",
        ["metric", "ML", "home court only", "Elo only", "ML minus home court only", "ML minus Elo only"],
        rows,
    )

    # ---- 6
    sign, canaries = fit["line_sign"], fit["canaries"]
    shuf, leak = canaries["C_SHUF"], canaries["C_FUT_B"]
    first = shuf["pinned_single_shuffle_informational"]
    out += [
        "## 6. Leak checks and line sign",
        "",
        (
            f"G-S line sign (blocking): on {sign['n']} train rows with a close, correlation of line margin with "
            f"actual margin {signed(sign['corr_margin'])} and of line total with actual total "
            f"{signed(sign['corr_total'])}; both clear 0.30."
        ),
        "",
        (
            "C-SHUF as originally pinned (one shuffled-label refit against 0.995 x home-court-only) FAILED on the "
            "first real fit for the margin and win heads. The record is kept in "
            "outputs/nba/ml_v10_challenger/fit_failure.json. It was amended afterwards, with the operator's "
            "approval, to C-SHUF-v2 below (section 14)."
        ),
        "",
    ]
    out += md_table(
        f"original pinned single-shuffle check, scored on {val_inc}; informational",
        ["head", "shuffled-label score", "home-court-only score", "passed as pinned"],
        [
            [
                "margin (MSE)",
                num(first["margin_mse"]),
                num(first["hco_margin_mse"]),
                first["checks"]["margin"],
            ],
            ["total (MSE)", num(first["total_mse"]), num(first["hco_total_mse"]), first["checks"]["total"]],
            [
                "win (log loss)",
                num(first["win_logloss"], 5),
                num(first["hco_win_logloss"], 5),
                first["checks"]["win"],
            ],
        ],
    )
    out += md_table(
        f"C-SHUF-v2: {shuf['k']} independent shuffled-label refits per head, scored on {val_inc}; a head passes "
        "only if the real head's score is strictly better than the best shuffled score",
        ["head", "real score", "best shuffled", "mean shuffled", "worst shuffled", "result"],
        [
            [
                h,
                num(v["real_validation_score"], 4),
                num(v["null_best"], 4),
                num(v["null_mean"], 4),
                num(v["null_worst"], 4),
                v["label"],
            ]
            for h, v in shuf["heads"].items()
        ],
    )
    out += [
        (
            f"C-FUT-a (blocking): a record at or after the cutoff raises PITViolationError on all "
            f"{c_a['rows_tested']} pinned rows."
        ),
        "",
        (
            f"C-FUT-b (sensitivity): adding the leaked post-game Elo difference moves validation margin MSE from "
            f"{num(leak['real_margin_mse'])} to {num(leak['leaked_margin_mse'])} (ratio {num(leak['mse_ratio'])}) "
            f"and its top feature is {leak['top_feature']}: the canary {leak['verdict']}."
        ),
        "",
    ]

    # ---- 7
    out += ["## 7. Walk-forward", ""]
    rows = []
    for s in fit["walk_forward_validation"]:
        for key, title in (
            ("P_frozen", "ML frozen"),
            ("P_wf", "ML walk-forward"),
            ("HCO", "home court only"),
            ("ELO", "Elo only"),
        ):
            m = s[key]
            rows.append(
                [
                    f"{s['start']} to before {s['end_exclusive']}",
                    s["n"],
                    title,
                    num(m["margin_mae"]),
                    num(m["total_mae"]),
                    num(m["win_logloss"], 4),
                ]
            )
    out += ["### Validation segments", ""]
    out += md_table(
        f"validation segments, each refit using only rows dated before the segment start; {val_inc}",
        ["segment (ET)", "n", "model", "margin MAE", "total MAE", "win log loss"],
        rows,
    )
    rows = []
    for s in hold["segments"]:
        for key in ("ml", "wf", "v10", "v91", "hco", "elo"):
            m = s["metrics"][key]
            rows.append(
                [
                    f"{s['start']} to {s['last_date']}",
                    s["n"],
                    {"ml": "ML frozen", "wf": "ML walk-forward", "v10": "v10 (the close)"}.get(
                        key, SERIES_NAMES[key]
                    ),
                    num(m["margin"]["mae"]),
                    num(m["total"]["mae"]),
                    num(m["win"]["log_loss"], 4),
                ]
            )
    out += ["### Holdout segments (inside the single holdout read)", ""]
    out += md_table(
        f"{hold_inc}; walk-forward refits at the holdout start and each later season start on all earlier rows",
        ["segment (ET)", "n", "model", "margin MAE", "total MAE", "win log loss"],
        rows,
    )
    out += paired_table(
        f"{inc_a10}; secondary: walk-forward refit against the frozen artifact",
        [("walk-forward minus frozen", hold["paired"]["wf_vs_frozen"])],
    )

    # ---- 8
    comp = hold["paired"]
    n_labels = sum(len(v) for v in hold["labels"].values()) + sum(len(v) for v in live["labels"].values())
    out += [
        "## 8. Locked holdout: same-game comparison",
        "",
        (
            f"Read once (read log entries for the holdout: {hold['reads']}). On the holdout, v10 is the close: its "
            "margin is the closing spread, its total the closing total and its P(home) is derived from the spread "
            f"with sigma {SPREAD_SIGMA_V10}. Season-type mix: {hold['season_type_mix']}. There are {n_labels} "
            "headline labels across the two windows and no family correction: about 1 in 20 comparisons with no "
            "real difference would still carry a label other than NO-DIFFERENCE."
        ),
        "",
        "### Headline three-way table",
        "",
    ]
    three = hold["sets"]["A_3"]["metrics"]
    out += metrics_table(inc_a3, {k: three[k] for k in ("ml", "v10", "v91")}, close_name)
    out += ["### Every forecaster", ""]
    out += metrics_table(inc_a10, hold["sets"]["A_v10"]["metrics"], close_name)
    out += ["### Paired differences", ""]
    out += paired_table(inc_a10, [("ML minus v10 (the close)", comp["vs_v10"])])
    out += paired_table(inc_a91, [("ML minus v9.1 replay", comp["vs_v91"])])
    out += paired_table(
        inc_a10, [("ML minus home court only", comp["vs_hco"]), ("ML minus Elo only", comp["vs_elo"])]
    )
    out += ["### Slices (descriptive)", ""]
    for ref, title in (("vs_v10", "ML minus v10 (the close)"), ("vs_v91", "ML minus v9.1 replay")):
        out += paired_table(
            f"{hold_inc}; slices of {'A-v10' if ref == 'vs_v10' else 'A-v91'}, n per row",
            [(f"{s['slice']}: {title}", s[ref]) for s in hold["slices"]],
        )
    out += ["### Calibration of P(home)", ""]
    out += calibration_table(inc_a10, hold["sets"]["A_v10"]["metrics"], ("ml", "v10", "v91"))
    out += ["### Largest disagreements with the close", ""]
    for market in ("margin", "total", "moneyline"):
        out += [f"Largest {market} disagreements:", ""]
        out += disagreement_md(
            f"{inc_a10}; top {HOLDOUT_TOP_DISAGREE} by absolute gap between ML and v10, {market}",
            market,
            hold["disagreements"][market],
            "v9.1",
        )
    out += md_table(
        f"{inc_a10}; games in which each forecaster had the smaller absolute error",
        ["market", "ML closer", "v10 closer", "tie"],
        [[m, c["ML"], c["v10"], c["tie"]] for m, c in hold["closer_counts"].items()],
    )

    # ---- 9
    cohort = live["cohort"]
    lcomp = live["paired"]
    out += [
        "## 9. Live era from 2026-11-21: same-game comparison",
        "",
        (
            f"Read once (read log entries for the live era: {live['reads']}). Descriptive only: {live['n']} games on "
            f"{live['n_dates']} ET dates, so every label carries FEW-CLUSTERS and an iid game-level interval. "
            f"References are the stored served values. Window end: {lw['end']} (latest fully scored ET date "
            f"{cohort['latest_fully_scored_date']}, cap {cohort['cap']}, cap binds: {cohort['cap_binds']}). Events "
            f"with v10 rows: {cohort['events_with_v10_rows']}, of which {cohort['events_after_window']} are dated "
            f"after the window; missing a market: {len(cohort['events_missing_a_market'])}; unscored inside the "
            f"window: {len(cohort['unscored_in_window'])}; score sources: {cohort['score_sources']}; score "
            f"mismatches between sources: {len(cohort['score_mismatches'])}; games without an lr-v5 row: "
            f"{len(cohort['without_lr_v5_row'])}."
        ),
        "",
        "### Overall",
        "",
    ]
    out += metrics_table(live_inc, live["metrics"])
    out += paired_table(
        live_inc,
        [
            ("ML minus v10", lcomp["vs_v10"]),
            ("ML minus stored engine", lcomp["vs_engine"]),
            ("ML minus lr-v5", lcomp["vs_lr_v5"]),
            ("ML minus home court only", lcomp["vs_hco"]),
            ("ML minus Elo only", lcomp["vs_elo"]),
        ],
    )
    for market, metrics, title in (
        ("moneyline", ("win_log_loss", "win_brier", "winner_correct"), "Moneyline"),
        ("spread", ("margin_mae", "winner_correct", "margin_mse"), "Spread (home margin)"),
        ("total", ("total_mae", "total_mse"), "Total"),
    ):
        refs = [("ML minus v10", lcomp["vs_v10"]), ("anchored minus v10", lcomp["anchored_vs_v10"])]
        refs += (
            [("ML minus lr-v5", lcomp["vs_lr_v5"])]
            if market == "moneyline"
            else [("ML minus stored engine", lcomp["vs_engine"])]
        )
        out += [f"### {title}", ""]
        out += paired_table(f"{live_inc}; {market} metrics only", refs, metrics)
    out += ["### Spread engine reference by stored model source", ""]
    for s in live["by_model_source"]:
        out += metrics_table(
            f"live-era games whose final spread row used {s['model_source']}, ET {s['dates'][0]}..{s['dates'][1]}, "
            f"n = {s['n']}",
            s["metrics"],
        )
        out += paired_table(
            f"live-era games with spread source {s['model_source']}, n = {s['n']}",
            [("ML minus stored engine", s["vs_engine"])],
        )
    out += ["### Per ET day", ""]
    rows = []
    for d in live["by_day"]:
        m = d["metrics"]
        rows.append(
            [
                d["date"],
                d["n"],
                *[num(m[k]["margin"]["mae"], 2) for k in ("ml", "anchored", "v10", "engine")],
                *[num(m[k]["total"]["mae"], 2) for k in ("ml", "anchored", "v10", "engine")],
                *[pct(m[k]["winner"]["rate"]) if "winner" in m[k] else "n/a" for k in ("ml", "v10", "lr")],
            ]
        )
    out += md_table(
        f"{live_inc}; one row per ET date",
        [
            "ET date",
            "n",
            "margin MAE ML",
            "anchored",
            "v10",
            "engine",
            "total MAE ML",
            "anchored",
            "v10",
            "engine",
            "winner correct ML",
            "v10",
            "lr-v5",
        ],
        rows,
    )
    rows = []
    for d in live["by_day"]:
        for metric in ("margin_mae", "total_mae"):
            e = d["vs_v10"][metric]
            rows.append([d["date"], METRIC_NAMES[metric], e["n"], signed(e["mean"], 2), iid_cell(metric, e)])
    out += [
        (
            "A single ET date is one cluster, so the pinned date-cluster interval is degenerate per day and no "
            "date-cluster label is given; the iid game-level interval is descriptive."
        ),
        "",
    ]
    out += md_table(
        f"{live_inc}; per ET date, ML minus v10",
        ["ET date", "metric", "n", "ML minus v10", "iid game-level interval"],
        rows,
    )
    out += ["### Picked-side agreement (descriptive, not a success test)", ""]
    out += [
        (
            "Caveat: at lambda 0 the stored v10 spread and total side is the side of its anchor against the "
            "contract line, and the raw engine direction only when the anchor sits exactly on the line. The "
            "contract line is on or next to the anchor, so ML versus v10 picked-side agreement says little "
            "about v10's view of a game."
        ),
        "",
    ]
    out += md_table(
        f"{live_inc}; spread and total sides against the stored v10 contract line, moneyline at P(home) 50%",
        [
            "market",
            "pair",
            "n with both sides",
            "agree",
            "agreement rate [95%]",
            "disagree",
            "result took first",
            "result took second",
            "push",
        ],
        [
            [
                a["market"],
                f"{SERIES_NAMES[a['first']]} / {SERIES_NAMES[a['second']]}",
                a["n"],
                a["agree"],
                f"{pct(a['rate'])} [{pct(a['wilson'][0])}, {pct(a['wilson'][1])}]" if a["wilson"] else "n/a",
                a["disagree"],
                a["result_took_first"],
                a["result_took_second"],
                a["push"],
            ]
            for a in live["agreement"]
        ],
    )
    out += ["### Largest disagreements with v10", ""]
    for market in ("margin", "total", "moneyline"):
        out += [f"Largest {market} disagreements:", ""]
        out += disagreement_md(
            f"{live_inc}; top {LIVE_TOP_DISAGREE} by absolute gap between ML and v10, {market}",
            market,
            live["disagreements"][market],
            "lr-v5" if market == "moneyline" else "stored engine",
        )
    out += ["### Calibration of P(home)", ""]
    out += calibration_table(live_inc, live["metrics"], ("ml", "v10", "lr", "anchored"))
    out += game_tables(live["games"], f"{live_inc}; one row per game")

    # ---- 10
    sp, tt = lam["spread"], lam["total"]
    out += [
        "## 10. Line-aware and lambda-anchored variants",
        "",
        (
            "Both are labelled shadow variants, never the headline. The line-aware heads add the line as two inputs "
            "(trained on closes). nba-ml-anchor-v10 is close + lambda x (ML mean minus close), with lambda refit on "
            "train using the anchor's own recipe; in the live era the anchor is the final v10 row's anchor mean."
        ),
        "",
    ]
    out += md_table(
        f"lambda refit with the ML heads as the underlying model: fit on train rows with a close (n = "
        f"{sp['n_train']}), checked on validation rows with a close (n = {sp['val']['n']})",
        [
            "market",
            "train lambda [95% date-cluster]",
            "served lambda",
            "sigma",
            "validation corr of (ML minus close) with (actual minus close)",
            "validation MAE anchored",
            "validation MAE close",
            "anchored minus close",
        ],
        [
            [
                name,
                f"{signed(x['lambda_raw'])} [{signed(x['lambda_ci'][0])}, {signed(x['lambda_ci'][1])}]",
                num(x["lambda_served"]),
                num(x["sigma"]),
                interval(x["val"]["corr"], 4),
                num(x["val"]["mae_anchored"], 4),
                num(x["val"]["mae_close"], 4),
                interval(x["val"]["mae_diff_ci"], 4),
            ]
            for name, x in (("spread", sp), ("total", tt))
        ],
    )

    def lambda_reading(name: str, x: dict[str, Any]) -> str:
        train_zero = x["lambda_ci"][0] <= 0 <= x["lambda_ci"][1]
        val_zero = x["val"]["corr"]["lo"] <= 0 <= x["val"]["corr"]["hi"]
        return (
            f"{name}: the train lambda interval {'includes' if train_zero else 'excludes'} 0; the validation "
            f"correlation interval {'includes' if val_zero else 'excludes'} 0."
        )

    out += [
        fit["lambda_ml"]["caveat"],
        "",
        lambda_reading("Spread", sp)
        + " "
        + lambda_reading("Total", tt)
        + " The validation correlation is the "
        "honest reading: where its interval includes 0 (or sits below it), the ML features show nothing beyond "
        "the line on that market.",
        "",
        (
            f"The anchored P(home) uses sigma {num(sp['sigma'])} while v10's derived P(home) uses "
            f"{SPREAD_SIGMA_V10}, so an anchored-minus-v10 difference in log loss or Brier mixes the effect of lambda "
            "with the effect of the narrower sigma."
        ),
        "",
        "### Holdout",
        "",
    ]
    a10m = hold["sets"]["A_v10"]["metrics"]
    out += metrics_table(inc_a10, {k: a10m[k] for k in ("la", "anchored", "ml", "v10")}, close_name)
    out += paired_table(
        inc_a10,
        [
            ("line-aware minus v10 (the close)", comp["la_vs_v10"]),
            ("anchored minus v10 (the close)", comp["anchored_vs_v10"]),
        ],
    )
    out += ["### Live era", ""]
    out += metrics_table(live_inc, {k: live["metrics"][k] for k in ("la", "anchored", "ml", "v10", "wf")})
    out += paired_table(
        live_inc,
        [
            ("line-aware minus v10", lcomp["la_vs_v10"]),
            ("anchored minus v10", lcomp["anchored_vs_v10"]),
            ("walk-forward refit minus v10", lcomp["wf_vs_v10"]),
        ],
    )

    # ---- 11
    out += ["## 11. Pre-registered forward test", ""]
    rows = [
        ["holdout paired margin improvement, delta (v10 MAE minus ML MAE)", signed(fwd["delta"], 4)],
        ["per-game SD of the paired difference, s_d", num(fwd["s_d"], 4)],
        ["design effect, DEFF", num(fwd["deff"], 3)],
        ["holdout games used", fwd["n"]],
        ["status", fwd["status"] if fwd["status"] != "not powerable" else fwd["note"]],
    ]
    if "n_min" in fwd:
        rows += [
            ["n_min (games)", fwd["n_min"]],
            [f"earliest date at {fwd['games_per_day']} games a day", fwd["earliest_date"]],
            [f"fits before {fwd['deadline']}", fwd["fits_before_deadline"]],
        ]
    out += md_table(f"sizing from {inc_a10}", ["quantity", "value"], rows)
    out += [
        (
            f"Rule, pinned before the holdout read. Cohort: {fwd['cohort']}. Primary metric: {fwd['primary']}. "
            f"Secondary: {fwd['secondary']}. Sizing: n_min = max(500, ceil(DEFF x ((1.959964 + 0.841621) x s_d / "
            f"delta) squared)); not powerable when delta is 0 or below. Pass rule: {fwd['pass_rule']}. A pass "
            f"{fwd['meaning_of_pass']}. The holdout delta is measured against the close, which is later "
            "information than the decision-time anchor, so the sizing is conservative for the ML model."
        ),
        "",
    ]

    # ---- 12
    out += [
        "## 12. Caveats",
        "",
        "- On the holdout, v10 is the close: information from after any decision time, which favours v10.",
        (
            "- The holdout is unscored for nba-ml-v10 but not unread: v9.1's B5/B6/B7 constants and the anchor lambda "
            "were fitted on 2024-01-29..2026-02-22 inside it, lr-v5 was fitted on 2024-01-08..2025-06-22, the "
            "harness validation and the registry holdout were read repeatedly, and lab 261127 read a deep holdout."
        ),
        (
            f"- The engine reference is a replay on the holdout. On the live era the replay under the same window "
            f"rule differs from the stored served engine by a signed mean of {signed(g_l['spread']['window']['signed_mean'])} "
            f"points on spreads (exact on {g_l['spread']['window']['exact']} of {g_l['spread']['window']['matched']}) and "
            f"{signed(g_l['total']['window']['signed_mean'])} on totals (exact on {g_l['total']['window']['exact']} of "
            f"{g_l['total']['window']['matched']}); section 3."
        ),
        (
            f"- The live era is {live['n']} games on {live['n_dates']} dates, descriptive only, and its v10-only numbers "
            "were seen during planning."
        ),
        (
            "- The spread engine reference is v9 on part of the dates through 2026-11-28 and v9.1 after; section 9 "
            "splits it by stored source."
        ),
        (
            "- The line-aware variant is trained on closes and given decision-time anchors in the live era: a "
            "train/serve skew."
        ),
        (
            f"- The frozen model is fit on seasons through 2019-20 (train ends {windows['train_end']}). The "
            "walk-forward rows in sections 7 and 10 show what refitting changes."
        ),
        (
            "- The live game store holds exactly 4,000 rows. If that is a rolling cap (unverified), the 2024 season "
            "rows run out after about 839 more appended rows and the window check would then fail closed for every "
            "2026-27 game on the serving path."
        ),
        (
            "- The existing v10 forward track (PREREG_FORWARD.md) scores line moves, not outcomes; its scripts were "
            "not run."
        ),
        (
            "- The same_game_live.csv columns starting v91_replay are an informational v9.1 replay under the holdout "
            "window rule; they are not scored and enter no label."
        ),
        "",
    ]

    # ---- 13
    out += [
        "## 13. Promotion",
        "",
        (
            "Promotion is a separate operator decision. `python -m model_prediction.model_promotion promote` was not "
            "run. No registry entry exists for nba-ml-v10 or nba-ml-anchor-v10. The artifact "
            f"config/models/research/nba-ml-v10.json (artifact_hash {result['artifact_hash'][:16]}) is "
            "research_shadow and not served; no module under src/ imports it into serving."
        ),
        "",
        "## 14. Deviations",
        "",
        PLACEHOLDER,
        "",
        "## 15. Reading",
        "",
        PLACEHOLDER,
        "",
    ]
    return "\n".join(out)


def check_report(text: str) -> list[str]:
    """Every reason the report is not acceptable."""
    failures: list[str] = []
    lines = text.splitlines()
    headings = {line.strip() for line in lines if line.startswith("## ")}
    for section in REPORT_SECTIONS:
        if not any(h == section or h.startswith(section) for h in headings):
            failures.append(f"missing section {section!r}")
    for i, line in enumerate(lines):
        starts_table = line.startswith("|") and (i == 0 or not lines[i - 1].startswith("|"))
        if starts_table and not any(x.startswith("Inclusion:") for x in lines[max(0, i - 3) : i]):
            failures.append(f"line {i + 1}: table without an Inclusion line within the 3 lines above")
    for i, line in enumerate(lines):
        for pattern in BANNED_PATTERNS:
            if re.search(pattern, line, flags=re.IGNORECASE):
                failures.append(f"line {i + 1}: banned framing /{pattern}/")
        token = ODDS_TOKEN.search(line)
        if token:
            failures.append(f"line {i + 1}: odds-style token {token.group(0)!r}")
        if PLACEHOLDER in line:
            failures.append(f"line {i + 1}: placeholder left in the report")
    return failures


def cmd_report(args: argparse.Namespace) -> int:
    paths = default_paths()
    report = paths.out / "REPORT.md"
    if report.exists() and PLACEHOLDER not in report.read_text(encoding="utf-8") and not args.force:
        print("REPORT.md has hand-written sections; refusing to overwrite without --force")
        return 2
    text = render_report(
        read_json(paths.out / "result.json"),
        read_json(paths.out / "fit_selection.json"),
        read_json(paths.reproduction),
        read_json(paths.manifest),
    )
    write_text(report, text)
    print(f"wrote {report}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    failures = check_report((default_paths().out / "REPORT.md").read_text(encoding="utf-8"))
    print("\n".join(failures) if failures else "check passed")
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build-history", help="frozen union store")
    p.add_argument("--rebuild", action="store_true")
    p.set_defaults(func=cmd_build_history)
    p = sub.add_parser("features", help="point-in-time feature rows")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--live-end", default=LIVE_FEATURES_END)
    p.set_defaults(func=cmd_features)
    p = sub.add_parser("v91-replay", help="v9.1 reference projections on the windowed history")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=cmd_v91_replay)
    p = sub.add_parser("fit", help="train fit, validation selection, frozen artifact (no holdout outcome)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true")
    p.add_argument("--smoke-dir", default=None, help="subsampled trial run writing only under this dir")
    p.set_defaults(func=cmd_fit)
    p = sub.add_parser("gate", help="outcome-free gates -> reproduction.json and manifest.json")
    p.add_argument("--ledger", default=LEDGER_DEFAULT)
    p.set_defaults(func=cmd_gate)
    p = sub.add_parser("holdout", help="the single locked-holdout read")
    p.add_argument(
        "--dry-run", action="store_true", help="same code on the last 30 validation dates; writes nothing"
    )
    p.set_defaults(func=cmd_holdout)
    p = sub.add_parser("live", help="the single live-era read")
    p.add_argument(
        "--dry-run", action="store_true", help="planning check and v10 identity only; writes nothing"
    )
    p.add_argument("--ledger", default=LEDGER_DEFAULT)
    p.set_defaults(func=cmd_live)
    p = sub.add_parser("report", help="render REPORT.md from the result files")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("check", help="verify REPORT.md")
    p.set_defaults(func=cmd_check)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
