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
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import base64
import hashlib
import json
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
        "select event_id, market_type, event_start_utc, created_at_utc, status, feature_payload_json "
        "from ledger_records where ledger_tier='flat' and sport='nba' and model_id=? "
        f"and market_type in ({marks}) and status in ('settled','superseded')"
    )
    best: dict[tuple[str, str], tuple[datetime, dict[str, Any]]] = {}
    for event_id, market, start, created, status, payload in conn.execute(query, (model_id, *markets)):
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
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
