"""nba-ml-v10 shadow challenger: frozen history store, point-in-time features, v9.1 replay, gates.

Quick 261202-ijd. Research only. Nothing here serves, registers or promotes a model, writes under the
runtime root, edits a serving config or touches the network. The ledger is opened read-only (SQLite URI
mode=ro). Accuracy is the only frame: margin and total error, winner-correct rate, Brier, log loss,
calibration.

Subcommands (run from the repo root with the repo venv):
    build-history   frozen union store (deep ESPN archive + live store), canonical team names by team id
    features        point-in-time feature rows for every ET date in [ROW_START, ROW_END) and the live era
    v91-replay      v9.1 reference projections (spread and total engines) on the windowed history
    gate            outcome-free gates G-W, G-P, G-H, G-L, C-FUT-a and the availability census
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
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
    p = sub.add_parser("gate", help="outcome-free gates -> reproduction.json and manifest.json")
    p.add_argument("--ledger", default=LEDGER_DEFAULT)
    p.set_defaults(func=cmd_gate)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
