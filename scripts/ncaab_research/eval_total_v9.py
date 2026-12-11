"""Quick 261208-ncv9: fit and evaluate ``ncaab-total-v9`` (research only; accuracy metrics only).

Stages:
    features  v7's 84 features for 2022 to 2025-26 plus a point-in-time v6 replay for 2023-2026.
    diag      Pre-fixed kill rules for the league tracker, the v7.1 extras and the line layer.
    fit       Walk-forward out-of-fold predictions and the hash-verified research artifact.
    dev       Development gate on pooled out-of-fold 2023-2026 (not a holdout).
    smoke     One 2026-27 date, point-in-time check; no outcome is joined to a prediction or line.
    counts    2026-27 counts and the v6 replay gate; no outcome is joined to a prediction or line.
    compare   The one-time 2026-27 same-game read. Run only by the top-level session after PREREG.md.

``features``, ``diag``, ``fit`` and ``dev`` never see a game dated on or after 2026-07-01.
``smoke``, ``counts`` and ``compare`` see 2026-27 games through 2026-12-07 Eastern and nothing later: the
paper challenger rows start after that day. The operator approved the compare on 2026-12-08 despite the
failed dev gate, so the gate result is printed in the output as a label and does not block the read.

Second-stage rule, fixed before ``diag``: nothing is scored on rows that fitted it. The core ridge for
season s is fit on seasons < s (2022, which has none, is cross-fitted by calendar month and is only ever
training data). The line layer, tracker k and the Student-t scale for season s are fit on the out-of-fold
rows of seasons < s.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from scipy.stats import t as t_dist
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

REPO = Path(__file__).resolve().parents[2]
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import evaluate as ev
import lab_common as lc
import sealed_guard

from model_prediction.features.base import FeatureStore, GameRecord
from model_prediction.features.ncaab_scoreboard_stats import GameStats, TeamGameStats, _parse_competitor
from model_prediction.models import ncaab_total_v7 as v7mod
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import artifact_hash, load_verified_artifact
from model_prediction.models.ncaab_spread_v8 import (
    DEFAULT_BOXSCORES_ROOT,
    DEFAULT_PLAYER_BOXES_ROOT,
    LocalFeedCache,
)
from model_prediction.models.ncaab_total_v6 import ARTIFACT_PATH as V6_ARTIFACT_PATH
from model_prediction.models.ncaab_total_v6 import NCAABTotalModelV6, ncaab_total_v6_model
from model_prediction.models.ncaab_total_v7 import (
    V7_1_TOTAL_ARTIFACT_PATH,
    V7_TOTAL_ARTIFACT_PATH,
    V7_TOTAL_FEATURE_NAMES,
    NCAABTotalModelV7,
    export_hgb_trees,
    predict_hgb_trees_batch,
)
from model_prediction.models.ncaab_total_v8 import (
    V8_STAGE2_FEATURE_NAMES,
    V8_TOTAL_ARTIFACT_PATH,
    NCAABTotalModelV8,
    build_stage2_vector,
)
from model_prediction.models.ncaab_total_v9 import (
    NCAAB_TOTAL_V9_VERSION,
    STUDENT_T_DF,
    V9_TOTAL_ARTIFACT_PATH,
    line_aware_mean,
    ncaab_total_v9_model,
)
from model_prediction.models.ncaab_v7_serving import load_archive

OUT = REPO / "outputs" / "ncaab" / "total_v9"
RAW_EMPTY = OUT / "_empty_raw"
FEATURES_PATH = OUT / "features_2022_2026.parquet"
V6_REPLAY_PATH = OUT / "v6_replay_2023_2026.parquet"
OOF_PATH = OUT / "oof_2023_2026.parquet"
DIAG_PATH = OUT / "diag.json"
FIT_REPORT_PATH = OUT / "fit_report.json"
DEV_PATH = OUT / "dev_gate.json"
SMOKE_PATH = OUT / "smoke.json"
COUNTS_PATH = OUT / "counts.json"
PREREG_PATH = OUT / "PREREG.md"
COMPARE_PATH = OUT / "compare_result.json"
CACHE_FIT = REPO / "outputs" / "ncaab" / "spread_v8" / "cache_feeds_2022_2025.pkl"
CACHE_EVAL = REPO / "outputs" / "ncaab" / "spread_v8" / "cache_feeds_2025_2026.pkl"
CACHE_2027 = OUT / "cache_feeds_2026_2027.pkl"
LIBRARY_PATH = REPO / "data" / "research" / "ncaab_market" / "feature_lab_261127" / "library.parquet"
LIVE_RAW_ROOT = REPO / "data" / "raw" / "ncaab"
LEDGER_DEFAULT = Path("E:/model-prediction-runtime/ledgers/ledgers.db")
SCRIPT_PATH = Path(__file__).resolve()
MODULE_PATH = REPO / "src" / "model_prediction" / "models" / "ncaab_total_v9.py"
MARKER_NAME = "ncaab_total_v9_same_game_261208"
# Last 2026-27 Eastern day any stage may see (inclusive). Paper challenger rows start after it.
LAST_GAME_DAY_2027 = "2026-12-07"
# Ledger rows that never count as served. Superseded rows do count: they were served before a later run.
EXCLUDED_STATUSES = ("archived", "removed", "void", "voided")
# Folder (beside the result) holding the inputs of the one read, so a resume scores exactly those.
SNAPSHOT_DIR_NAME = "compare_inputs"

SEASONS = (2022, 2023, 2024, 2025, 2026)
FOLDS = (2023, 2024, 2025, 2026)
# v7's core recipe, unchanged.
RIDGE_ALPHA = 250.0
SEASON_DECAY = 0.85
# v7.1's boosted residual, unchanged.
HGB_WEIGHT = 0.70
# Tracker: k for season s is the best on the folds before s; the first fold has none and uses the default.
TRACKER_K_GRID = (50.0, 100.0, 200.0, 400.0, 800.0, 1600.0)
TRACKER_K_DEFAULT = 200.0
TRACKER_MIN_POOLED_GAIN = 0.03
TRACKER_MAX_NEGATIVE_SEASONS = 1
# v7.1 extras: gain >= this in >= 3 folds, on n_min <= 3 games or on all games of the fold.
EXTRA_MIN_GAIN = 0.03
EXTRA_MIN_FOLDS = 3
EXTRA_EARLY_NMIN = 3
# Line layer: a richer form replaces the simpler one only by this margin in >= 3 folds.
LINE_MIN_GAIN = 0.02
LINE_MIN_FOLDS = 3
STAGE2_ALPHA = 1000.0
# Dev gate.
GATE_MF_GAIN = 0.10
GATE_MF_MIN_SEASONS = 3
GATE_EARLY_NMIN = 8
GATE_LA_GAIN = 0.05
GATE_OU_LL_SLACK = 0.0005
GATE_MAX_ABS_BIAS = 1.0
BOOT_RESAMPLES = 2000
BOOT_SEED = 20261208
REPLAY_GATE_MAD = 0.25


# ------------------------------------------------------------------------------------------------ helpers
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def assert_pre_lock(dates: Sequence[str]) -> None:
    latest = max(str(d) for d in dates)
    if latest >= lc.LOCK_DATE_MIN:
        raise AssertionError(
            f"a game dated {latest} is on or after {lc.LOCK_DATE_MIN}: 2026-27 is sealed here"
        )


def load_scoreboard(
    min_day: str, max_day: str, season_year: int
) -> tuple[list[GameRecord], dict[str, GameStats]]:
    """Completed games with Eastern day in ``[min_day, max_day)``; folders outside it are never opened."""
    games: dict[str, GameRecord] = {}
    stats: dict[str, GameStats] = {}
    for folder in sorted(LIVE_RAW_ROOT.iterdir()):
        if not folder.is_dir() or folder.name < min_day or folder.name >= max_day:
            continue
        path = folder / "scores_ncaab.json"
        if not path.exists():
            continue
        for raw in json.loads(path.read_text(encoding="utf-8")).get("events") or []:
            start = str(raw.get("date") or "")
            if not start or not min_day <= lc.et_day(start) < max_day:
                continue
            comp = (raw.get("competitions") or [{}])[0]
            if not ((comp.get("status") or {}).get("type") or {}).get("completed"):
                continue
            comps = comp.get("competitors") or []
            home = next((c for c in comps if c.get("homeAway") == "home"), None)
            away = next((c for c in comps if c.get("homeAway") == "away"), None)
            if home is None or away is None:
                continue
            try:
                home_score, away_score = int(float(str(home["score"]))), int(float(str(away["score"])))
            except (KeyError, TypeError, ValueError):
                continue
            eid = str(raw["id"])
            home_name = str((home.get("team") or {}).get("displayName") or "")
            away_name = str((away.get("team") or {}).get("displayName") or "")
            if not home_name or not away_name:
                continue
            sides: dict[str, TeamGameStats] = {}
            for c in comps:
                parsed = _parse_competitor(c)
                if parsed is not None and c.get("homeAway") in ("home", "away"):
                    sides[str(c["homeAway"])] = parsed
            if "home" in sides and "away" in sides:
                stats.setdefault(
                    eid,
                    GameStats(
                        event_id=eid,
                        home=sides["home"],
                        away=sides["away"],
                        conference_game=bool(comp.get("conferenceCompetition", False)),
                        neutral_site=bool(comp.get("neutralSite", False)),
                    ),
                )
            games.setdefault(
                eid,
                GameRecord(
                    event_id=eid,
                    event_start_utc=start,
                    league="NCAAB",
                    away_team=away_name,
                    home_team=home_name,
                    away_score=away_score,
                    home_score=home_score,
                    season_year=season_year,
                ),
            )
    return sorted(games.values(), key=lambda g: (g.start, g.event_id)), stats


def season_2026() -> tuple[list[GameRecord], dict[str, GameStats]]:
    games, stats = load_scoreboard("2025-07-01", lc.LOCK_DATE_MIN, 2026)
    assert_pre_lock([lc.et_day(g.event_start_utc) for g in games])
    return games, stats


def extractor_kwargs() -> dict[str, Any]:
    """Roots pointed at an empty folder: feeds come only from the pickled caches."""
    RAW_EMPTY.mkdir(parents=True, exist_ok=True)
    return {"stats_root": RAW_EMPTY, "boxscores_roots": [RAW_EMPTY], "player_boxes_roots": [RAW_EMPTY]}


def prime_feeds(feeds: Any, stats: dict[str, GameStats], *, with_2027: bool = False) -> None:
    for path in (CACHE_FIT, CACHE_EVAL, *((CACHE_2027,) if with_2027 else ())):
        if not feeds.load_cache(path):
            raise FileNotFoundError(f"missing feed cache {path}")
    feeds._stats_by_event.update(stats)
    feeds._stats_loaded = True


def build_2027_feed_cache() -> LocalFeedCache:
    """Box folders in ``[LOCK_DATE_MIN, end_day_2027())``, saved to ``CACHE_2027``."""
    builder = LocalFeedCache(
        archive=load_archive(),
        stats_root=RAW_EMPTY,
        boxscores_roots=[DEFAULT_BOXSCORES_ROOT],
        player_boxes_roots=[DEFAULT_PLAYER_BOXES_ROOT],
    )
    builder.ensure_day_boxes(lc.LOCK_DATE_MIN, end_day_2027())
    builder.save_cache(CACHE_2027)
    return builder


def upcoming_for(
    games: Sequence[GameRecord], stats: dict[str, GameStats], lines: dict[str, float] | None = None
) -> list[UpcomingGame]:
    """Pre-game fields only: no score ever reaches an ``UpcomingGame``."""
    out = []
    for g in games:
        line = (lines or {}).get(g.event_id)
        out.append(
            UpcomingGame(
                event_id=g.event_id,
                event_start_utc=g.event_start_utc,
                away_team=g.away_team,
                home_team=g.home_team,
                league="NCAAB",
                neutral_site=bool(stats[g.event_id].neutral_site) if g.event_id in stats else False,
                total_line=None if line is None or np.isnan(line) else float(line),
            )
        )
    return out


def load_library() -> pd.DataFrame:
    lib = pd.read_parquet(
        LIBRARY_PATH,
        columns=["event_id", "season", "game_date", "line_total", "open_total", "served_mu_total"],
    )
    lib = lib[lib["season"].isin(SEASONS)].copy()
    assert_pre_lock(lib["game_date"].astype(str))
    lib["event_id"] = lib["event_id"].astype(str)
    return lib


# ------------------------------------------------------------------------------------------------ features
def cmd_features(_: argparse.Namespace) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    arc = load_archive()
    games_26, stats_26 = season_2026()
    stats = {**arc.stats, **stats_26}
    by_season: dict[int, list[GameRecord]] = defaultdict(list)
    for g in arc.games:
        by_season[int(g.season_year or 0)].append(g)
    by_season[2026] = games_26

    model = NCAABTotalModelV7(**extractor_kwargs())
    prime_feeds(model._feeds, stats)

    # Second variant (v7.1 early prior anchor) from the same solved day state; only the vector is rebuilt.
    alt: dict[str, Any] = {}
    original = v7mod.SeasonTotalV7State.total_feature_vector

    def both(state: Any, upcoming: Any, day: str, st: Any, arenas: Any) -> Any:
        out = original(state, upcoming, day, st, arenas)
        if out is not None:
            previous = state.early_prior_anchor
            state.early_prior_anchor = True
            try:
                alt[str(upcoming.event_id)] = original(state, upcoming, day, st, arenas)
            finally:
                state.early_prior_anchor = previous
        return out

    parts = []
    v7mod.SeasonTotalV7State.total_feature_vector = both
    try:
        for season in SEASONS:
            t0 = time.time()
            games = by_season[season]
            packs = model.extract_features(games, upcoming_for(games, stats))
            rows = []
            for g in games:
                pack = packs.get(g.event_id)
                if pack is None:
                    continue
                anchor, x, early_w, par3, n_min = pack
                alt_anchor, alt_x = alt[g.event_id][0], alt[g.event_id][1]
                row: dict[str, Any] = {
                    "event_id": g.event_id,
                    "season": season,
                    "game_date": lc.et_day(g.event_start_utc),
                    "neutral": bool(stats[g.event_id].neutral_site) if g.event_id in stats else False,
                    "y": float(g.home_score + g.away_score),
                    "anchor": anchor,
                    "alt_anchor": alt_anchor,
                    "early_w": early_w,
                    "par3_sum": par3,
                    "n_min": n_min,
                }
                row.update({f"f_{n}": v for n, v in zip(V7_TOTAL_FEATURE_NAMES, x, strict=True)})
                row.update({f"alt_{n}": v for n, v in zip(V7_TOTAL_FEATURE_NAMES, alt_x, strict=True)})
                rows.append(row)
            part = pd.DataFrame(rows)
            assert_pre_lock(part["game_date"])
            part.to_parquet(OUT / f"features_{season}.parquet", index=False)
            parts.append(part)
            print(
                f"[features] {season}: {len(part)}/{len(games)} D1 rows in {time.time() - t0:.0f}s",
                flush=True,
            )
    finally:
        v7mod.SeasonTotalV7State.total_feature_vector = original
    pd.concat(parts, ignore_index=True).to_parquet(FEATURES_PATH, index=False)
    replay_v6(arc, games_26, stats)
    return 0


def replay_v6(arc: Any, games_26: list[GameRecord], stats: dict[str, GameStats]) -> None:
    """v6's own point-in-time replay, 2023-2026, all-season shot-attempt history, closing line passed in."""
    lib = load_library()
    lines = dict(zip(lib["event_id"], lib["line_total"].astype(float), strict=True))
    model = NCAABTotalModelV6.from_artifact(
        load_verified_artifact(V6_ARTIFACT_PATH), stats_root=RAW_EMPTY, boxscore_root=DEFAULT_BOXSCORES_ROOT
    )
    model._stats._by_event = stats
    everything = sorted(
        [*arc.games, *games_26], key=lambda g: (lc.et_day(g.event_start_utc), g.start, g.event_id)
    )
    by_day: dict[str, list[GameRecord]] = defaultdict(list)
    for g in everything:
        by_day[lc.et_day(g.event_start_utc)].append(g)
    history: list[GameRecord] = []
    rows = []
    t0 = time.time()
    for day in sorted(by_day):
        todays = [g for g in by_day[day] if int(g.season_year or 0) in FOLDS]
        if todays:
            for p in model.predict_totals(history, upcoming_for(todays, stats, lines)):
                inputs = p.inference_inputs
                rows.append(
                    {
                        "event_id": str(p.event_id),
                        "v6_raw": float(inputs["raw_model_mean"]),
                        "v6_mu": float(inputs["mean"]),
                        "v6_sd": float(inputs["sd"]),
                        "v6_z": float(inputs["credibility_z"]),
                        "v6_sample": int(p.feature_basis["current_season_sample"]),
                    }
                )
        history.extend(by_day[day])
    out = pd.DataFrame(rows)
    out.to_parquet(V6_REPLAY_PATH, index=False)
    print(f"[features] v6 replay: {len(out)} games in {time.time() - t0:.0f}s", flush=True)

    # Reproduction checks of the replay against the two existing records.
    m = out.merge(lib[["event_id", "season", "served_mu_total"]], on="event_id")
    m = m[m["served_mu_total"].notna()]
    for season, g in m.groupby("season"):
        d = (g["v6_raw"] - g["served_mu_total"]).abs()
        print(
            f"[features] v6 raw vs library {season}: n={len(g)} MAD={d.mean():.4f} within 0.01={np.mean(d <= 0.01):.3f}"
        )
    old = pd.read_parquet(REPO / "outputs" / "ncaab" / "total_v7_1" / "replay_2025_26.parquet")
    old["event_id"] = old["event_id"].astype(str)
    m = out.merge(old[["event_id", "v6_raw_mu", "v6_mu"]], on="event_id", suffixes=("", "_old"))
    print(
        f"[features] v6 vs total_v7_1 replay 2026: n={len(m)} raw MAD={(m['v6_raw'] - m['v6_raw_mu']).abs().mean():.4f} "
        f"served MAD={(m['v6_mu'] - m['v6_mu_old']).abs().mean():.4f}"
    )


def load_frame() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Features joined to lines and the v6 replay, in a fixed row order, with both feature matrices."""
    df = (
        pd.read_parquet(FEATURES_PATH).sort_values(["season", "game_date", "event_id"]).reset_index(drop=True)
    )
    df["event_id"] = df["event_id"].astype(str)
    assert_pre_lock(df["game_date"])
    lib = load_library()[["event_id", "line_total", "open_total"]]
    df = df.merge(lib, on="event_id", how="left", validate="one_to_one")
    df = df.merge(pd.read_parquet(V6_REPLAY_PATH), on="event_id", how="left", validate="one_to_one")
    X = df[[f"f_{n}" for n in V7_TOTAL_FEATURE_NAMES]].to_numpy(float)
    X_alt = df[[f"alt_{n}" for n in V7_TOTAL_FEATURE_NAMES]].to_numpy(float)
    return df, X, X_alt


# ------------------------------------------------------------------------------------------------ core model
def fit_ridge_imputer(
    X: np.ndarray, y: np.ndarray, weights: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Median imputer, scale about the median and weighted ridge (copied from eval_total_v7)."""
    all_nan = np.all(np.isnan(X), axis=0)
    medians = np.zeros(X.shape[1], dtype=float)
    medians[~all_nan] = np.nanmedian(X[:, ~all_nan], axis=0)
    Xi = np.where(np.isnan(X), medians[None, :], X)
    scales = np.sqrt(np.mean((Xi - medians[None, :]) ** 2, axis=0))
    scales = np.where(scales < 1e-8, 1.0, scales)
    reg = Ridge(alpha=alpha, fit_intercept=True).fit(
        (Xi - medians[None, :]) / scales, y, sample_weight=weights
    )
    return medians, scales, reg.coef_.astype(float), float(reg.intercept_)


def ridge_predict(X: np.ndarray, fit: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    medians, scales, coef, intercept = fit
    Xi = np.where(np.isnan(X), medians[None, :], X)
    return intercept + ((Xi - medians[None, :]) / scales) @ coef


def fit_hgb(X: np.ndarray, resid: np.ndarray, weights: np.ndarray) -> HistGradientBoostingRegressor:
    """v7.1's boosted residual (copied from eval_total_v7)."""
    clean = X.copy()
    for j in range(clean.shape[1]):
        valid = clean[:, j][~np.isnan(clean[:, j])]
        if len(valid) < 2 or float(valid.max() - valid.min()) <= 1e-12:
            clean[:, j] = 0.0
    return HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.03, max_iter=150, min_samples_leaf=100, l2_regularization=30.0,
        random_state=42,
    ).fit(clean, resid, sample_weight=weights)  # fmt: skip


def core_oof(df: pd.DataFrame, X: np.ndarray, anchor: np.ndarray, *, hgb: bool) -> np.ndarray:
    """Out-of-fold market-free means: walk-forward for 2023-2026, month cross-fit inside 2022."""
    season = df["season"].to_numpy()
    y = df["y"].to_numpy(float)
    out = np.full(len(df), np.nan)

    def run(train: np.ndarray, test: np.ndarray, weights: np.ndarray) -> None:
        resid = y[train] - anchor[train]
        fit = fit_ridge_imputer(X[train], resid, weights, RIDGE_ALPHA)
        pred = anchor[test] + ridge_predict(X[test], fit)
        if hgb:
            mu_train = anchor[train] + ridge_predict(X[train], fit)
            trees = export_hgb_trees(fit_hgb(X[train], y[train] - mu_train, weights))
            pred = pred + HGB_WEIGHT * predict_hgb_trees_batch(trees, X[test])
        out[test] = pred

    for s in FOLDS:
        train = season < s
        run(train, season == s, SEASON_DECAY ** ((s - 1) - season[train]))
    month = df["game_date"].str[5:7].replace({"04": "03"}).to_numpy()
    for m in sorted(set(month[season == SEASONS[0]])):
        test = (season == SEASONS[0]) & (month == m)
        train = (season == SEASONS[0]) & (month != m)
        run(train, test, np.ones(int(train.sum())))
    return out


def tracker_levels(season: np.ndarray, dates: np.ndarray, resid: np.ndarray, k: float) -> np.ndarray:
    """Vector form of the model's ``league_level`` (parity-tested): strictly earlier same-season days only."""
    out = np.zeros(len(resid))
    for s in np.unique(season):
        idx = np.flatnonzero((season == s) & ~np.isnan(resid))
        days = dates[season == s]
        order = idx[np.argsort(dates[idx], kind="stable")]
        sorted_days = dates[order]
        cum = np.concatenate([[0.0], np.cumsum(resid[order])])
        n = np.searchsorted(sorted_days, days, side="left")
        out[season == s] = np.where(n > 0, cum[n] / (n + k), 0.0)
    return out


def rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(e**2)))


# ------------------------------------------------------------------------------------------------ diag
def diag_tracker() -> dict[str, Any]:
    """In-season league level on raw library v6; walk-forward k."""
    lib = load_library()
    arc = load_archive()
    games_26, _ = season_2026()
    totals = {g.event_id: float(g.home_score + g.away_score) for g in [*arc.games, *games_26]}
    lib = lib[lib["season"].isin(FOLDS) & lib["served_mu_total"].notna()].copy()
    lib["y"] = lib["event_id"].map(totals)
    lib = lib[lib["y"].notna()].sort_values(["season", "game_date", "event_id"]).reset_index(drop=True)
    assert_pre_lock(lib["game_date"])
    season = lib["season"].to_numpy()
    dates = lib["game_date"].to_numpy(str)
    resid = lib["y"].to_numpy(float) - lib["served_mu_total"].to_numpy(float)
    adjusted = {k: resid - tracker_levels(season, dates, resid, k) for k in TRACKER_K_GRID}

    walk = resid.copy()
    chosen: dict[str, float] = {}
    for s in FOLDS:
        earlier = season < s
        k = (
            min(TRACKER_K_GRID, key=lambda c: rmse(adjusted[c][earlier]))
            if earlier.any()
            else TRACKER_K_DEFAULT
        )
        chosen[str(s)] = k
        walk[season == s] = adjusted[k][season == s]
    gains = {str(s): rmse(resid[season == s]) - rmse(walk[season == s]) for s in FOLDS}
    pooled = rmse(resid) - rmse(walk)
    negative = sum(g < 0 for g in gains.values())
    return {
        "n": len(lib),
        "walk_forward_k": chosen,
        "gain_by_season": gains,
        "pooled_gain": pooled,
        "negative_seasons": negative,
        "pooled_gain_by_k_sensitivity": {str(k): rmse(resid) - rmse(adjusted[k]) for k in TRACKER_K_GRID},
        "final_k": min(TRACKER_K_GRID, key=lambda c: rmse(adjusted[c])),
        "keep": bool(pooled >= TRACKER_MIN_POOLED_GAIN and negative <= TRACKER_MAX_NEGATIVE_SEASONS),
    }


def extra_verdict(df: pd.DataFrame, base: np.ndarray, cand: np.ndarray) -> dict[str, Any]:
    y = df["y"].to_numpy(float)
    season = df["season"].to_numpy()
    early = df["n_min"].to_numpy(float) <= EXTRA_EARLY_NMIN
    out: dict[str, Any] = {"gain_all": {}, "gain_early": {}, "n_early": {}}
    for s in FOLDS:
        m = season == s
        out["gain_all"][str(s)] = rmse(y[m] - base[m]) - rmse(y[m] - cand[m])
        me = m & early
        out["gain_early"][str(s)] = rmse(y[me] - base[me]) - rmse(y[me] - cand[me])
        out["n_early"][str(s)] = int(me.sum())
    folds_all = sum(g >= EXTRA_MIN_GAIN for g in out["gain_all"].values())
    folds_early = sum(g >= EXTRA_MIN_GAIN for g in out["gain_early"].values())
    out.update(
        folds_passing_all=folds_all,
        folds_passing_early=folds_early,
        keep=bool(folds_all >= EXTRA_MIN_FOLDS or folds_early >= EXTRA_MIN_FOLDS),
    )
    return out


def market_free(
    df: pd.DataFrame,
    X: np.ndarray,
    X_alt: np.ndarray,
    *,
    prior_anchor: bool,
    hgb: bool,
    k_by_season: dict[int, float] | None,
) -> np.ndarray:
    """Out-of-fold market-free mean: the core, plus the tracker level when the tracker is on."""
    anchor = df["alt_anchor" if prior_anchor else "anchor"].to_numpy(float)
    core = core_oof(df, X_alt if prior_anchor else X, anchor, hgb=hgb)
    if k_by_season is None:
        return core
    season = df["season"].to_numpy()
    dates = df["game_date"].to_numpy(str)
    resid = df["y"].to_numpy(float) - core
    mu = core.copy()
    for s, k in k_by_season.items():
        m = season == s
        mu[m] = core[m] + tracker_levels(season, dates, resid, k)[m]
    return mu


def tracker_k_by_season(tracker: dict[str, Any]) -> dict[int, float] | None:
    if not tracker["keep"]:
        return None
    return {SEASONS[0]: TRACKER_K_DEFAULT, **{int(s): float(k) for s, k in tracker["walk_forward_k"].items()}}


def stage2_matrix(anchor: np.ndarray, X: np.ndarray, mu: np.ndarray, line: np.ndarray) -> np.ndarray:
    return np.vstack(
        [build_stage2_vector(a, x, m, lt) for a, x, m, lt in zip(anchor, X, mu, line, strict=True)]
    )


def fit_line_layer(
    form: str,
    y: np.ndarray,
    mu: np.ndarray,
    line: np.ndarray,
    early_w: np.ndarray,
    anchor: np.ndarray,
    X: np.ndarray,
) -> dict[str, Any]:
    """Least-squares fit of one line form on rows that all have a line."""
    d, r = mu - line, y - line
    if form == "constant":
        return {"w": float(np.clip(np.dot(d, r) / np.dot(d, d), 0.0, 1.0))}
    if form == "early_linear":
        a, b = np.linalg.lstsq(np.column_stack([d, early_w * d]), r, rcond=None)[0]
        return {"a": float(a), "b": float(b)}
    medians, scales, coef, intercept = fit_ridge_imputer(
        stage2_matrix(anchor, X, mu, line), r, np.ones(len(r)), STAGE2_ALPHA
    )
    return {
        "feature_names": list(V8_STAGE2_FEATURE_NAMES),
        "feature_means": [float(v) for v in medians],
        "feature_scales": [float(v) for v in scales],
        "ridge_weights": [float(v) for v in coef],
        "intercept": intercept,
        "ridge_alpha": STAGE2_ALPHA,
    }


def walk_forward_line(
    df: pd.DataFrame,
    X: np.ndarray,
    anchor: np.ndarray,
    mu: np.ndarray,
    form: str,
    line_col: str = "line_total",
) -> tuple[np.ndarray, dict[int, dict[str, Any]]]:
    """Line-aware out-of-fold means for 2023-2026 (and the training-only 2022 rows, self-fitted).

    Rows without a line keep the market-free mean. A season with no earlier lined rows gets no parameters.
    """
    season = df["season"].to_numpy()
    line = df[line_col].to_numpy(float)
    y = df["y"].to_numpy(float)
    early_w = df["early_w"].to_numpy(float)
    has = ~np.isnan(line)
    out = mu.copy()
    params: dict[int, dict[str, Any]] = {}
    for s in SEASONS:
        train = has & ((season < s) if s != SEASONS[0] else (season == s))
        if not train.any():
            continue
        p = fit_line_layer(form, y[train], mu[train], line[train], early_w[train], anchor[train], X[train])
        params[s] = p
        for i in np.flatnonzero((season == s) & has):
            out[i] = line_aware_mean(
                form, p, float(mu[i]), float(line[i]), float(anchor[i]), X[i], float(early_w[i])
            )
    return out, params


def diag_line(df: pd.DataFrame, X: np.ndarray, anchor: np.ndarray, mu: np.ndarray) -> dict[str, Any]:
    season = df["season"].to_numpy()
    y = df["y"].to_numpy(float)
    has = df["line_total"].notna().to_numpy()
    by_form: dict[str, dict[str, float]] = {}
    weights: dict[str, Any] = {}
    for form in ("constant", "early_linear", "residual_ridge"):
        mean, params = walk_forward_line(df, X, anchor, mu, form)
        by_form[form] = {str(s): rmse(y[has & (season == s)] - mean[has & (season == s)]) for s in FOLDS}
        if form != "residual_ridge":
            weights[form] = {str(s): params[s] for s in FOLDS}
    kept = "constant"
    comparisons = {}
    for richer in ("early_linear", "residual_ridge"):
        gains = {s: by_form[kept][s] - by_form[richer][s] for s in by_form[kept]}
        wins = sum(g >= LINE_MIN_GAIN for g in gains.values())
        comparisons[f"{richer}_over_{kept}"] = {"gain_by_season": gains, "folds_passing": wins}
        if wins >= LINE_MIN_FOLDS:
            kept = richer
    return {"rmse_by_form": by_form, "weights": weights, "comparisons": comparisons, "kept": kept}


def cmd_diag(_: argparse.Namespace) -> int:
    df, X, X_alt = load_frame()
    tracker = diag_tracker()
    print("[diag] tracker " + json.dumps(tracker, indent=1), flush=True)

    base = core_oof(df, X, df["anchor"].to_numpy(float), hgb=False)
    prior = core_oof(df, X_alt, df["alt_anchor"].to_numpy(float), hgb=False)
    boosted = core_oof(df, X, df["anchor"].to_numpy(float), hgb=True)
    extras = {
        "prior_anchor": extra_verdict(df, base, prior),
        "boosted_residual": extra_verdict(df, base, boosted),
    }
    print("[diag] extras " + json.dumps(extras, indent=1), flush=True)

    prior_on = extras["prior_anchor"]["keep"]
    mu = market_free(
        df, X, X_alt, prior_anchor=prior_on, hgb=extras["boosted_residual"]["keep"],
        k_by_season=tracker_k_by_season(tracker),
    )  # fmt: skip
    line = diag_line(
        df, X_alt if prior_on else X, df["alt_anchor" if prior_on else "anchor"].to_numpy(float), mu
    )
    print("[diag] line " + json.dumps(line, indent=1), flush=True)
    write_json(DIAG_PATH, {"tracker": tracker, "extras": extras, "line": line})
    return 0


# ------------------------------------------------------------------------------------------------ fit
def fit_t_scale(resid: np.ndarray) -> float:
    """The single Student-t scale (df fixed), by negative log likelihood only."""
    res = minimize_scalar(
        lambda s: float(-np.mean(t_dist.logpdf(resid, df=STUDENT_T_DF, scale=s))),
        bounds=(8.0, 30.0),
        method="bounded",
        options={"xatol": 1e-6},
    )
    return float(res.x)


def cmd_fit(_: argparse.Namespace) -> int:
    diag = json.loads(DIAG_PATH.read_text(encoding="utf-8"))
    df, X, X_alt = load_frame()
    prior_on = bool(diag["extras"]["prior_anchor"]["keep"])
    hgb_on = bool(diag["extras"]["boosted_residual"]["keep"])
    form = diag["line"]["kept"]
    k_by_season = tracker_k_by_season(diag["tracker"])
    Xu = X_alt if prior_on else X
    anchor = df["alt_anchor" if prior_on else "anchor"].to_numpy(float)
    season = df["season"].to_numpy()
    y = df["y"].to_numpy(float)
    line = df["line_total"].to_numpy(float)
    early_w = df["early_w"].to_numpy(float)
    has = ~np.isnan(line)

    mu = market_free(df, X, X_alt, prior_anchor=prior_on, hgb=hgb_on, k_by_season=k_by_season)
    v9_mu, line_params = walk_forward_line(df, Xu, anchor, mu, form)

    scale_by_fold = {s: fit_t_scale((y - v9_mu)[has & (season < s)]) for s in FOLDS}
    v9_sc = np.array([scale_by_fold.get(s, np.nan) for s in season])

    # v7 comparator: v7's own recipe refit walk-forward, its frozen scale formula, and v9's line weights.
    v7_anchor = df["anchor"].to_numpy(float)
    v7_raw = core_oof(df, X, v7_anchor, hgb=False)
    v7_art = load_verified_artifact(V7_TOTAL_ARTIFACT_PATH)
    v7_model = NCAABTotalModelV7.from_artifact(v7_art, **extractor_kwargs())
    v7_sc = np.array(
        [
            v7_model._compute_scale(a, e, p)
            for a, e, p in zip(df["anchor"], df["early_w"], df["par3_sum"], strict=True)
        ]
    )
    v7_w = v7_raw.copy()
    for s in FOLDS:
        for i in np.flatnonzero((season == s) & has):
            v7_w[i] = line_aware_mean(
                form, line_params[s], v7_raw[i], line[i], v7_anchor[i], X[i], early_w[i]
            )

    # Opening-line sensitivity: closing-fitted layer applied to the open, and weights refit on opens.
    opens = df["open_total"].to_numpy(float)
    has_open = ~np.isnan(opens)
    v9_open = mu.copy()
    for s in FOLDS:
        for i in np.flatnonzero((season == s) & has_open):
            v9_open[i] = line_aware_mean(form, line_params[s], mu[i], opens[i], anchor[i], Xu[i], early_w[i])
    open_refit = {}
    for s in FOLDS:
        train = (season < s) & has_open
        if train.any():
            open_refit[str(s)] = fit_line_layer(
                "constant", y[train], mu[train], opens[train], early_w[train], anchor[train], Xu[train]
            )

    oof = df[
        [
            "event_id",
            "season",
            "game_date",
            "n_min",
            "y",
            "line_total",
            "open_total",
            "v6_raw",
            "v6_mu",
            "v6_sd",
            "v6_z",
        ]
    ].copy()
    oof["v7_raw"], oof["v7_mu"], oof["v7_sc"] = v7_raw, v7_w, v7_sc
    oof["v9_raw"], oof["v9_mu"], oof["v9_sc"], oof["v9_open_mu"] = mu, v9_mu, v9_sc, v9_open
    oof = oof[oof["season"].isin(FOLDS)].reset_index(drop=True)
    assert_pre_lock(oof["game_date"])
    oof.to_parquet(OOF_PATH, index=False)

    # Final fit on 2022 to 2025-26.
    weights = SEASON_DECAY ** (SEASONS[-1] - season)
    core = fit_ridge_imputer(Xu, y - anchor, weights, RIDGE_ALPHA)
    trees = None
    if hgb_on:
        trees = export_hgb_trees(fit_hgb(Xu, y - (anchor + ridge_predict(Xu, core)), weights))
    final_line = fit_line_layer(form, y[has], mu[has], line[has], early_w[has], anchor[has], Xu[has])
    final_open = fit_line_layer(
        "constant",
        y[has_open],
        mu[has_open],
        opens[has_open],
        early_w[has_open],
        anchor[has_open],
        Xu[has_open],
    )
    oof_lined = has & np.isin(season, FOLDS)
    medians, scales, coef, intercept = core
    payload: dict[str, Any] = {
        "model_version": NCAAB_TOTAL_V9_VERSION,
        "schema_version": 1,
        "status": "research_shadow",
        "not_served": True,
        "trained_seasons": list(SEASONS),
        "n_training_games": len(df),
        "ridge_alpha": RIDGE_ALPHA,
        "season_decay": SEASON_DECAY,
        "feature_names": list(V7_TOTAL_FEATURE_NAMES),
        "feature_means": [float(v) for v in medians],
        "feature_scales": [float(v) for v in scales],
        "ridge_weights": [float(v) for v in coef],
        "intercept": intercept,
        "early_prior_anchor": prior_on,
        "hgb_weight": HGB_WEIGHT if hgb_on else 0.0,
        "hgb_trees": trees,
        "tracker_k": float(diag["tracker"]["final_k"]) if diag["tracker"]["keep"] else None,
        "line_form": form,
        "line_params": final_line,
        "student_t_df": STUDENT_T_DF,
        "scale": fit_t_scale((y - v9_mu)[oof_lined]),
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }
    payload["artifact_hash"] = artifact_hash(payload)
    write_json(V9_TOTAL_ARTIFACT_PATH, payload)
    load_verified_artifact(V9_TOTAL_ARTIFACT_PATH)
    report = {
        "artifact_hash": payload["artifact_hash"],
        "line_form": form,
        "line_params_by_fold": {str(s): line_params[s] for s in FOLDS} if form != "residual_ridge" else None,
        "final_line_params": final_line if form != "residual_ridge" else None,
        "scale_by_fold": {str(s): v for s, v in scale_by_fold.items()},
        "final_scale": payload["scale"],
        "open_line_refit_constant_w_by_fold": open_refit,
        "open_line_final_constant_w": final_open,
    }
    write_json(FIT_REPORT_PATH, report)
    print("[fit] " + json.dumps(report, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ metrics
def ou_probs(mu: np.ndarray, scale: np.ndarray, line: np.ndarray, df_t: float | None) -> np.ndarray:
    """P(over | not a push) (copied from eval_total_v7); every row must have a line."""
    is_int = np.isclose(line, np.round(line))
    hi = np.where(is_int, line + 0.5, line)
    lo = np.where(is_int, line - 0.5, line)
    if df_t is None:
        over, under = 1.0 - norm.cdf(hi, loc=mu, scale=scale), norm.cdf(lo, loc=mu, scale=scale)
    else:
        over = 1.0 - t_dist.cdf(hi, df=df_t, loc=mu, scale=scale)
        under = t_dist.cdf(lo, df=df_t, loc=mu, scale=scale)
    return np.clip(over / np.clip(over + under, 1e-12, None), 1e-6, 1.0 - 1e-6)


def accuracy_metrics(
    y: np.ndarray, mu: np.ndarray, scale: np.ndarray, df_t: float | None, line: np.ndarray | None
) -> dict[str, float]:
    """MAE, RMSE, bias, density NLL and, with a line, over/under Brier and log loss. Nothing else."""
    err = y - mu
    nll = -norm.logpdf(err, scale=scale) if df_t is None else -t_dist.logpdf(err, df=df_t, scale=scale)
    out = {
        "n": len(y),
        "mae": float(np.mean(np.abs(err))),
        "rmse": rmse(err),
        "bias": float(np.mean(mu - y)),
        "nll": float(np.mean(nll)),
    }
    if line is not None:
        m = ~np.isnan(line) & (y != np.nan_to_num(line, nan=-1.0))
        over = (y[m] > line[m]).astype(float)
        p = ou_probs(mu[m], scale[m], line[m], df_t)
        out["n_ou"] = int(m.sum())
        out["ou_brier"] = float(np.mean((over - p) ** 2))
        out["ou_logloss"] = float(-np.mean(over * np.log(p) + (1.0 - over) * np.log(1.0 - p)))
    return out


def paired_gains(dates: np.ndarray, y: np.ndarray, base: np.ndarray, cand: np.ndarray) -> dict[str, Any]:
    """Date-cluster bootstrap of the RMSE and MAE gain of ``cand`` over ``base`` (positive is better)."""
    boot = ev.Boot(dates, resamples=BOOT_RESAMPLES, seed=BOOT_SEED)
    e_b, e_c = y - base, y - cand
    return {
        "rmse_gain": ev.rmse_stat(boot, dates, e_b, e_c),
        "mae_gain": ev.mean_stat(boot, dates, np.abs(e_b) - np.abs(e_c)),
    }


# ------------------------------------------------------------------------------------------------ dev gate
def cmd_dev(_: argparse.Namespace) -> int:
    oof = pd.read_parquet(OOF_PATH)
    assert_pre_lock(oof["game_date"])
    if oof[["v6_raw", "v6_mu", "v6_sd", "v7_raw", "v9_raw", "v9_mu", "v9_sc"]].isna().any().any():
        raise AssertionError("a prediction is missing from the out-of-fold frame")
    y = oof["y"].to_numpy(float)
    season = oof["season"].to_numpy()
    dates = oof["game_date"].to_numpy(str)
    line = oof["line_total"].to_numpy(float)
    lined = ~np.isnan(line)
    col = {c: oof[c].to_numpy(float) for c in oof.columns if c.startswith(("v6_", "v7_", "v9_"))}
    models = {
        "market_free": {
            "v6": (col["v6_raw"], col["v6_sd"], None),
            "v7": (col["v7_raw"], col["v7_sc"], STUDENT_T_DF),
            "v9": (col["v9_raw"], col["v9_sc"], STUDENT_T_DF),
        },
        "line_aware": {
            "v6": (col["v6_mu"], col["v6_sd"], None),
            "v7": (col["v7_mu"], col["v7_sc"], STUDENT_T_DF),
            "v9": (col["v9_mu"], col["v9_sc"], STUDENT_T_DF),
        },
    }

    def table(mode: str, mask: np.ndarray) -> dict[str, Any]:
        return {
            name: accuracy_metrics(
                y[mask], mu[mask], sc[mask], df_t, line[mask] if mode == "line_aware" else None
            )
            for name, (mu, sc, df_t) in models[mode].items()
        }

    masks = {"market_free": np.ones(len(oof), dtype=bool), "line_aware": lined}
    result: dict[str, Any] = {"pooled": {}, "by_season": {}, "early": {}, "paired_v9_over": {}}
    for mode, mask in masks.items():
        result["pooled"][mode] = table(mode, mask)
        result["by_season"][mode] = {str(s): table(mode, mask & (season == s)) for s in FOLDS}
        result["early"][mode] = table(mode, mask & (oof["n_min"].to_numpy(float) < GATE_EARLY_NMIN))
        result["paired_v9_over"][mode] = {
            base: paired_gains(dates[mask], y[mask], models[mode][base][0][mask], models[mode]["v9"][0][mask])
            for base in ("v6", "v7")
        }

    # Opening-line sensitivity (opens exist from 2024 only): v6 shrinks toward the same open.
    opens = oof["open_total"].to_numpy(float)
    m = ~np.isnan(opens)
    v6_open = col["v6_z"] * col["v6_raw"] + (1.0 - col["v6_z"]) * np.nan_to_num(opens)
    result["open_line_sensitivity"] = {
        "n": int(m.sum()),
        "v6_rmse": rmse(y[m] - v6_open[m]),
        "v9_rmse": rmse(y[m] - col["v9_open_mu"][m]),
    }

    pooled, early, seasons = result["pooled"], result["early"], result["by_season"]
    mf_gain = pooled["market_free"]["v6"]["rmse"] - pooled["market_free"]["v9"]["rmse"]
    mf_seasons = sum(
        seasons["market_free"][str(s)]["v9"]["rmse"] <= seasons["market_free"][str(s)]["v6"]["rmse"]
        for s in FOLDS
    )
    early_gain = early["market_free"]["v6"]["rmse"] - early["market_free"]["v9"]["rmse"]
    la_gain = result["paired_v9_over"]["line_aware"]["v6"]["rmse_gain"]
    nll_delta = pooled["line_aware"]["v9"]["nll"] - pooled["line_aware"]["v6"]["nll"]
    ll_delta = pooled["line_aware"]["v9"]["ou_logloss"] - pooled["line_aware"]["v6"]["ou_logloss"]
    worst_bias = {mode: max(abs(seasons[mode][str(s)]["v9"]["bias"]) for s in FOLDS) for mode in masks}
    rules = {
        "mf_rmse_gain_ge_0.10": {"value": mf_gain, "pass": bool(mf_gain >= GATE_MF_GAIN)},
        "mf_no_worse_in_3_of_4_seasons": {
            "value": mf_seasons,
            "pass": bool(mf_seasons >= GATE_MF_MIN_SEASONS),
        },
        "mf_no_worse_at_n_min_lt_8": {"value": early_gain, "pass": bool(early_gain >= 0.0)},
        "la_rmse_gain_ge_0.05": {"value": la_gain["point"], "pass": bool(la_gain["point"] >= GATE_LA_GAIN)},
        "la_rmse_gain_ci95_low_gt_0": {"value": la_gain["ci95"][0], "pass": bool(la_gain["ci95"][0] > 0.0)},
        "la_lower_nll": {"value": nll_delta, "pass": bool(nll_delta < 0.0)},
        "la_ou_logloss_delta_le_0.0005": {"value": ll_delta, "pass": bool(ll_delta <= GATE_OU_LL_SLACK)},
        "abs_bias_le_1_every_season_market_free": {
            "value": worst_bias["market_free"],
            "pass": bool(worst_bias["market_free"] <= GATE_MAX_ABS_BIAS),
        },
        "abs_bias_le_1_every_season_line_aware": {
            "value": worst_bias["line_aware"],
            "pass": bool(worst_bias["line_aware"] <= GATE_MAX_ABS_BIAS),
        },
    }
    result["rules"] = rules
    result["passed"] = all(r["pass"] for r in rules.values())
    result["artifact_hash"] = load_verified_artifact(V9_TOTAL_ARTIFACT_PATH)["artifact_hash"]
    result["note"] = "development evidence: 2025-26 was already read for v7 and v7.1"
    write_json(DEV_PATH, result)
    for mode in masks:
        print(f"\n[dev] {mode} pooled 2023-2026")
        for name, r in pooled[mode].items():
            print(
                "  " + name + "  " + "  ".join(f"{k}={v:.5f}" if k != "n" else f"n={v}" for k, v in r.items())
            )
        for s in FOLDS:
            row = seasons[mode][str(s)]
            print(
                f"  {s} rmse/bias: "
                + " | ".join(f"{n} {r['rmse']:.4f}/{r['bias']:+.2f}" for n, r in row.items())
            )
        print("  n_min<8 rmse: " + " | ".join(f"{n} {r['rmse']:.4f}" for n, r in early[mode].items()))
    print("\n[dev] rules " + json.dumps(rules, indent=1))
    print("[dev] paired " + json.dumps(result["paired_v9_over"]))
    print("[dev] open-line sensitivity " + json.dumps(result["open_line_sensitivity"]))
    print(f"[dev] GATE {'PASSED' if result['passed'] else 'FAILED'}")
    return 0


# ------------------------------------------------------------------------------------------------ 2026-27 inputs
def end_day_2027() -> str:
    """Exclusive end of the 2026-27 window: the day after the cutoff, or today if that comes first."""
    after_cutoff = (date.fromisoformat(LAST_GAME_DAY_2027) + timedelta(days=1)).isoformat()
    return min(datetime.now(lc.EASTERN).date().isoformat(), after_cutoff)


def pair_key(day: str, home: str, away: str) -> tuple[str, frozenset[str]]:
    return day, frozenset(" ".join(str(n).lower().replace(".", "").split()) for n in (home, away))


def finals_by_pair(games: Sequence[GameRecord]) -> dict[tuple[str, frozenset[str]], GameRecord]:
    """Finals keyed like ledger rows; ``counts`` and ``compare`` must match games the same way."""
    return {pair_key(lc.et_day(g.event_start_utc), g.home_team, g.away_team): g for g in games}


def load_pretip_rows(
    ledger: Path, finals: Mapping[tuple[str, frozenset[str]], GameRecord]
) -> tuple[dict[tuple[str, frozenset[str]], dict[str, Any]], dict[str, Any]]:
    """Final pre-tip served ``ncaab-total-v6`` Flat row per game.

    A row must precede both the start the ledger stored and, where the game has a final, ESPN's start: a
    ledger start later than the real tip would otherwise pass an in-game row off as pre-game. Superseded
    rows are kept (a later run replaced them, but they were served); archived, removed and void are not.
    Only the named prediction fields are selected: result and score columns never leave SQLite.
    """
    sql = (
        "SELECT pick_id, event_start_utc, line, created_at_utc, status,"
        " json_extract(decision_payload_json,'$.home_team'), json_extract(decision_payload_json,'$.away_team'),"
        " json_extract(feature_payload_json,'$.features.raw_model_total'),"
        " json_extract(feature_payload_json,'$.features.expected_total'),"
        " json_extract(feature_payload_json,'$.features.effective_total_sd')"
        " FROM ledger_records WHERE ledger_tier='flat' AND sport='ncaab' AND model_id='ncaab-total-v6'"
        " AND market_type='total' AND event_start_utc >= ?"
    )
    conn = sqlite3.connect(f"file:{ledger.as_posix()}?mode=ro", uri=True)
    try:
        fetched = conn.execute(sql, (lc.LOCK_DATE_MIN,)).fetchall()
    finally:
        conn.close()

    def stamp(value: str) -> datetime:
        dt = datetime.fromisoformat(value)
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)

    def newest(into: dict[tuple[str, frozenset[str]], dict[str, Any]], key: Any, row: dict[str, Any]) -> None:
        old = into.get(key)
        if old is None or (row["created"], row["pick_id"]) > (old["created"], old["pick_id"]):
            into[key] = row

    fetched = [r for r in fetched if r[1] and lc.et_day(r[1]) <= LAST_GAME_DAY_2027]
    excluded = [r for r in fetched if r[4] in EXCLUDED_STATUSES]
    fetched = [r for r in fetched if r[4] not in EXCLUDED_STATUSES]
    seen: dict[str, Any] = {
        "rows": len(fetched),
        "rows_excluded_by_status": dict(sorted(Counter(r[4] for r in excluded).items())),
        "rows_missing_fields": 0,
        "rows_one_second_before_tip": 0,
        "rows_at_or_after_tip": 0,
        "rows_at_or_after_espn_start": 0,
    }
    chosen: dict[tuple[str, frozenset[str]], dict[str, Any]] = {}
    ledger_start_only: dict[
        tuple[str, frozenset[str]], dict[str, Any]
    ] = {}  # only to count what ESPN changes
    games: set[tuple[str, frozenset[str]]] = set()
    for pick_id, start, line, created, status, home, away, raw, expected, sd in fetched:
        # Scoring v6 needs the served mean and sd. The raw total only feeds the replay check, and early
        # rows lack it: requiring it would drop games, or swap a game's final row for an earlier one.
        if not (start and created and home and away) or None in (line, expected, sd) or "" in (expected, sd):
            seen["rows_missing_fields"] += 1
            continue
        key = pair_key(lc.et_day(start), home, away)
        games.add(key)
        lead = stamp(start) - stamp(created)
        if lead <= timedelta(0):
            seen["rows_at_or_after_tip"] += 1
            continue
        # A row stamped exactly one second before tip is a clamped stamp, not a real pre-game time.
        if lead <= timedelta(seconds=1):
            seen["rows_one_second_before_tip"] += 1
            continue
        row = {
            "pick_id": str(pick_id),
            "start": stamp(start),
            "created": stamp(created),
            "status": status,
            "line": float(line),
            "raw": None if raw in (None, "") else float(raw),
            "expected": float(expected),
            "sd": float(sd),
            "home": home,
            "away": away,
        }
        newest(ledger_start_only, key, row)
        final = finals.get(key)
        if final is not None and row["created"] >= final.start:
            seen["rows_at_or_after_espn_start"] += 1
            continue
        newest(chosen, key, row)
    changed = [k for k, r in ledger_start_only.items() if chosen.get(k, {}).get("pick_id") != r["pick_id"]]
    seen["games_with_any_row"] = len(games)
    seen["games_with_final_pretip_row"] = len(chosen)
    seen["final_rows_replaced_by_an_earlier_row_for_espn_start"] = sum(k in chosen for k in changed)
    seen["games_dropped_for_espn_start"] = sum(k not in chosen for k in changed)
    seen["chosen_rows_by_status"] = dict(sorted(Counter(r["status"] for r in chosen.values()).items()))
    return chosen, seen


def season_2027() -> tuple[list[GameRecord], dict[str, GameStats]]:
    return load_scoreboard(lc.LOCK_DATE_MIN, end_day_2027(), 2027)


def replay_v6_raw(games: Sequence[GameRecord], stats: dict[str, GameStats]) -> dict[str, tuple[float, float]]:
    """Line-free ``(raw mean, sd)`` of the served v6 on serving's own history file, day by day."""
    model = ncaab_total_v6_model()
    store = FeatureStore(REPO / "data")
    by_day: dict[str, list[GameRecord]] = defaultdict(list)
    for g in games:
        by_day[lc.et_day(g.event_start_utc)].append(g)
    out: dict[str, tuple[float, float]] = {}
    for day in sorted(by_day):
        history = store.games_before("ncaab", day)
        for p in model.predict_totals(history, upcoming_for(by_day[day], stats)):
            out[str(p.event_id)] = (
                float(p.inference_inputs["raw_model_mean"]),
                float(p.inference_inputs["sd"]),
            )
    return out


def cmd_smoke(args: argparse.Namespace) -> int:
    """Predict one 2026-27 date twice (inputs cut before the date, and everything) and require equality."""
    builder = build_2027_feed_cache()

    games_26, stats_26 = season_2026()
    games_27, stats_27 = season_2027()
    day = args.date or max(lc.et_day(g.event_start_utc) for g in games_27)
    targets = [g for g in games_27 if lc.et_day(g.event_start_utc) == day]
    before = [g for g in games_27 if lc.et_day(g.event_start_utc) < day]
    upcoming = upcoming_for(targets, stats_27)

    def predict(history: list[GameRecord], *, cut: bool) -> dict[str, float]:
        model = ncaab_total_v9_model(**extractor_kwargs())
        known = {g.event_id for g in before}
        stats = {**stats_26, **{k: v for k, v in stats_27.items() if not cut or k in known}}
        prime_feeds(model.feeds, stats, with_2027=True)
        if cut:
            for eid in {g.event_id for g in games_27} - known:
                model.feeds._boxes.pop(eid, None)
                model.feeds._player_boxes.pop(eid, None)
            for teams in model.feeds._pb_by_season_team.values():
                for name, sides in teams.items():
                    teams[name] = [s for s in sides if s.season_year < 2027 or s.event_id in known]
        packs = model.extract_features(history, upcoming)
        levels = model.season_levels(history, upcoming)
        return {eid: model.predict_from_pack(p, None, levels.get(eid, 0.0))[1] for eid, p in packs.items()}

    cut = predict(games_26 + before, cut=True)
    full = predict(games_26 + games_27, cut=False)
    if cut.keys() != full.keys():
        raise AssertionError("point-in-time smoke: the two runs cover different games")
    max_diff = max((abs(cut[e] - full[e]) for e in cut), default=0.0)
    if max_diff > 1e-9:
        raise AssertionError(f"point-in-time smoke failed: max difference {max_diff}")
    boxed = sum(g.event_id in builder._boxes for g in before)
    player_boxed = sum(g.event_id in builder._player_boxes for g in before)
    result = {
        "date": day,
        "games_on_date": len(targets),
        "predicted": len(cut),
        "extractor_fallbacks": len(targets) - len(cut),
        "pit_max_abs_diff": max_diff,
        "prior_2027_finals": len(before),
        "prior_with_boxscore": boxed,
        "prior_with_player_box": player_boxed,
    }
    write_json(
        SMOKE_PATH,
        {**result, "predictions": {e: round(v, 2) for e, v in sorted(cut.items())}},
    )
    print("[smoke] " + json.dumps(result))
    return 0


def cmd_counts(args: argparse.Namespace) -> int:
    """Population sizes, fallbacks, pre-tip timing and the v6 replay gate. Never reads a result."""
    games_26, stats_26 = season_2026()
    games_27, stats_27 = season_2027()
    stats = {**stats_26, **stats_27}
    model = ncaab_total_v9_model(**extractor_kwargs())
    prime_feeds(model.feeds, stats, with_2027=True)
    packs = model.extract_features(games_26 + games_27, upcoming_for(games_27, stats))

    finals = finals_by_pair(games_27)
    rows, seen = load_pretip_rows(Path(args.ledger), finals)
    matched = {k: r for k, r in rows.items() if k in finals}
    in_a = {k: r for k, r in matched.items() if finals[k].event_id in packs}
    leads = np.array(
        [(min(r["start"], finals[k].start) - r["created"]).total_seconds() / 60.0 for k, r in matched.items()]
    )

    replay = replay_v6_raw([finals[k] for k in matched], stats)
    diffs = np.array(
        [
            abs(r["raw"] - replay[finals[k].event_id][0])
            for k, r in matched.items()
            if r["raw"] is not None and finals[k].event_id in replay
        ]
    )
    mad = float(diffs.mean()) if len(diffs) else float("nan")
    result = {
        "last_game_day_inclusive": LAST_GAME_DAY_2027,
        "finals_2026_27": len(games_27),
        "population_b_d1_finals": len(packs),
        "extractor_fallbacks_dropped": len(games_27) - len(packs),
        "ledger": seen,
        "rowed_games_matched_to_final": len(matched),
        "rowed_games_without_final": len(rows) - len(matched),
        "population_a_games": len(in_a),
        "population_a_extractor_fallbacks_dropped": len(matched) - len(in_a),
        "population_a_with_v6_raw": sum(r["raw"] is not None for r in in_a.values()),
        "population_a_by_status": dict(sorted(Counter(r["status"] for r in in_a.values()).items())),
        "minutes_to_tip_of_final_row": {
            q: float(np.quantile(leads, v))
            for q, v in (("min", 0.0), ("p10", 0.1), ("median", 0.5), ("p90", 0.9), ("max", 1.0))
        },
        "v6_replay": {
            "compared": len(diffs),
            "mad": mad,
            "share_within_0.01": float(np.mean(diffs <= 0.01)),
            "threshold": REPLAY_GATE_MAD,
        },
        "replay_gate_passed": bool(mad <= REPLAY_GATE_MAD),
    }
    write_json(COUNTS_PATH, result)
    print("[counts] " + json.dumps(result, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ compare
# Withholding (keeps open tests A4 and A5 unread). What is emitted is an allow-list:
#   v6          one all-games row per population: n, MAE, RMSE, NLL, O/U Brier and log loss. Nothing else.
#   v9, v7, v71 the same, plus signed bias, early/mature and month splits, and O/U calibration.
#   v9 over v6  paired RMSE and MAE gain on the all-games population only.
# No v6 split of any kind is emitted: a split, or its complement by subtraction from the all-games row,
# would isolate dates from 11-27 or after 12-02. No mean predicted total and no mean(v9 - v6) is emitted.
# v6.1 and the W3 candidate are not scored.
# The descriptive line-free table follows the same rules and emits no bias for any model: n, MAE, RMSE and
# paired gains of v9 raw only. Its v6 column (the stored raw total) is one all-games row on the games that
# have it.
LINE_FREE_COLUMNS = {"v9": "v9_raw", "v8": "v8_raw", "v7": "v7_mu", "v71": "v71_mu"}
LINE_FREE_LABEL = (
    "DESCRIPTIVE: line-free means on the Population A games; no reading is attached. The pre-registered "
    "reading is the line-aware table's."
)
COMPARE_MODELS = ("v6", "v9", "v8", "v7", "v71")
V6_FIELDS = ("n", "mae", "rmse", "nll", "n_ou", "ou_brier", "ou_logloss")
READING_RULE = (
    "v9 over v6, paired RMSE and MAE gain, 2,000 date-cluster resamples: SUPPORTED if both 95% lower bounds "
    "are > 0; NOT CONTRADICTED if both point gains are >= -0.05; else CONTRADICTED. Population A is primary."
)


def compare_reading(gains: dict[str, Any]) -> str:
    both = (gains["rmse_gain"], gains["mae_gain"])
    if all(g["ci95"][0] > 0.0 for g in both):
        return "SUPPORTED"
    if all(g["point"] >= -0.05 for g in both):
        return "NOT CONTRADICTED"
    return "CONTRADICTED"


def score_population(frame: pd.DataFrame, *, line_aware: bool) -> dict[str, Any]:
    """Aggregate accuracy for one population under the withholding allow-list.

    ``frame``: game_date, n_min, y, line (line-aware only) and ``<model>_mu`` / ``<model>_sc`` per model.
    """
    y = frame["y"].to_numpy(float)
    dates = frame["game_date"].to_numpy(str)
    line = frame["line"].to_numpy(float) if line_aware else None
    n_min = frame["n_min"].to_numpy(float)
    mu = {name: frame[f"{name}_mu"].to_numpy(float) for name in COMPARE_MODELS}
    sc = {name: frame[f"{name}_sc"].to_numpy(float) for name in COMPARE_MODELS}

    def metrics(name: str, mask: np.ndarray) -> dict[str, float]:
        return accuracy_metrics(
            y[mask],
            mu[name][mask],
            sc[name][mask],
            None if name == "v6" else STUDENT_T_DF,
            None if line is None else line[mask],
        )

    everything = np.ones(len(frame), dtype=bool)
    overall = {}
    for name in COMPARE_MODELS:
        row = metrics(name, everything)
        overall[name] = {k: v for k, v in row.items() if k in V6_FIELDS} if name == "v6" else row

    others = [m for m in COMPARE_MODELS if m != "v6"]
    splits = {"early_n_min_lt_8": n_min < 8, "mature_n_min_ge_8": n_min >= 8}
    months = np.array([d[:7] for d in dates])
    splits.update({f"month_{m}": months == m for m in sorted(set(months))})
    out: dict[str, Any] = {
        "n": len(frame),
        "all_games": overall,
        "splits_without_v6": {
            label: {name: metrics(name, mask) for name in others}
            for label, mask in splits.items()
            if mask.any()
        },
    }
    gains = paired_gains(dates, y, mu["v6"], mu["v9"])
    out["v9_over_v6"] = {k: {f: v[f] for f in ("n", "point", "ci95")} for k, v in gains.items()}
    out["reading"] = compare_reading(gains)
    if line is not None:
        calibration = {}
        m = y != line
        over = (y[m] > line[m]).astype(float)
        for name in others:
            p = ou_probs(mu[name][m], sc[name][m], line[m], STUDENT_T_DF)
            bins = np.clip(np.digitize(p, [0.35, 0.45, 0.55, 0.65]), 0, 4)
            calibration[name] = [
                {"bin": int(b), "n": int((bins == b).sum()), "predicted_over": float(p[bins == b].mean()),
                 "observed_over": float(over[bins == b].mean())}
                for b in range(5)
                if (bins == b).any()
            ]  # fmt: skip
        out["ou_calibration_without_v6"] = calibration
    return out


def score_line_free(frame: pd.DataFrame) -> dict[str, Any]:
    """Like-for-like error of the line-free means on the same games (descriptive, MAE and RMSE only).

    ``frame``: game_date, n_min, y, the ``LINE_FREE_COLUMNS`` and ``v6_raw`` (NaN where a row lacks it).
    """
    y = frame["y"].to_numpy(float)
    dates = frame["game_date"].to_numpy(str)
    n_min = frame["n_min"].to_numpy(float)
    mu = {name: frame[column].to_numpy(float) for name, column in LINE_FREE_COLUMNS.items()}

    def table(mask: np.ndarray, preds: dict[str, np.ndarray]) -> dict[str, Any]:
        gains = {}
        for base in preds:
            if base != "v9":
                stats = paired_gains(dates[mask], y[mask], preds[base][mask], preds["v9"][mask])
                gains[base] = {k: {f: v[f] for f in ("point", "ci95")} for k, v in stats.items()}
        return {
            "n": int(mask.sum()),
            "models": {
                name: {"mae": float(np.mean(np.abs(y[mask] - m[mask]))), "rmse": rmse(y[mask] - m[mask])}
                for name, m in preds.items()
            },
            "v9_gain_over": gains,
        }

    splits = {"early_n_min_lt_8": n_min < 8, "mature_n_min_ge_8": n_min >= 8}
    v6 = frame["v6_raw"].to_numpy(float)
    has_v6 = ~np.isnan(v6)
    return {
        "label": LINE_FREE_LABEL,
        "all_games": table(np.ones(len(frame), dtype=bool), mu),
        "splits_without_v6": {label: table(mask, mu) for label, mask in splits.items() if mask.any()},
        # Every model rescored on the games that have a stored v6 raw total. All-games only, never split.
        "games_with_v6_raw_all": table(has_v6, {**mu, "v6": v6}) if has_v6.any() else None,
    }


def pinned_hashes(artifact_path: Path = V9_TOTAL_ARTIFACT_PATH) -> dict[str, str]:
    """Everything PREREG.md must name: all five frozen artifacts and the two pieces of v9 code."""
    artifacts = {
        "v9_artifact_hash": artifact_path,
        "v8_artifact_hash": V8_TOTAL_ARTIFACT_PATH,
        "v7_artifact_hash": V7_TOTAL_ARTIFACT_PATH,
        "v71_artifact_hash": V7_1_TOTAL_ARTIFACT_PATH,
        "v6_artifact_hash": V6_ARTIFACT_PATH,
    }
    out = {name: str(load_verified_artifact(path)["artifact_hash"]) for name, path in artifacts.items()}
    out["eval_script_sha256"] = sha256_file(SCRIPT_PATH)
    out["model_module_sha256"] = sha256_file(MODULE_PATH)
    return out


def dev_gate_label(gate: dict[str, Any]) -> str:
    """The dev gate result as printed beside the read. A failed gate labels the result; it does not block it."""
    if gate["passed"]:
        return "dev gate PASSED"
    failed = []
    for name, rule in gate["rules"].items():
        if rule["pass"]:
            continue
        if not name.startswith("abs_bias"):
            failed.append(f"{name} {rule['value']:.4f}")
            continue
        mode = "line_aware" if name.endswith("line_aware") else "market_free"
        for season, row in gate["by_season"][mode].items():
            bias = row["v9"]["bias"]
            if abs(bias) > GATE_MAX_ABS_BIAS:
                failed.append(
                    f"{mode.replace('_', '-')} {season} bias {bias:+.2f}, limit {GATE_MAX_ABS_BIAS}"
                )
    return "dev gate FAILED: " + "; ".join(failed)


def read_marker(repo: Path) -> dict[str, Any] | None:
    """The shared read-once marker's record, ``{}`` if it cannot be parsed, ``None`` if it is not there."""
    marker = sealed_guard.marker_path(repo, MARKER_NAME)
    if marker is None or not marker.exists():
        return None
    try:
        return json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def compare_refusals(
    repo: Path = REPO, out_dir: Path = OUT, artifact_path: Path = V9_TOTAL_ARTIFACT_PATH
) -> list[str]:
    """Why the one-time read may not run. Reads no outcome and claims nothing.

    An existing marker with no result file is a crashed earlier attempt: it may resume, but only with the
    same artifacts, code and PREREG.md (``load_snapshot`` also requires the saved inputs unchanged).
    """
    prereg = out_dir / PREREG_PATH.name
    if not prereg.exists():
        return [f"{prereg} does not exist: freeze first"]
    text = prereg.read_text(encoding="utf-8")
    try:
        hashes = pinned_hashes(artifact_path)
    except (OSError, ValueError, KeyError) as exc:
        return [f"an artifact is not verifiable: {exc}"]
    reasons = [f"PREREG.md does not hold the current {k} {v}" for k, v in hashes.items() if v not in text]
    dev = out_dir / DEV_PATH.name
    gate = json.loads(dev.read_text(encoding="utf-8")) if dev.exists() else {}
    if gate.get("artifact_hash") != hashes["v9_artifact_hash"]:
        reasons.append("dev_gate.json is missing or is for another artifact")
    if not (out_dir / COUNTS_PATH.name).exists():
        reasons.append("counts.json is missing: run the outcome-free checks first")
    if (out_dir / COMPARE_PATH.name).exists():
        reasons.append("compare_result.json exists: this test is read once")
    if reasons:
        return reasons
    marker = read_marker(repo)
    if marker is not None:
        expected = {**hashes, "prereg_sha256": sha256_file(prereg)}
        changed = sorted(k for k, v in expected.items() if marker.get(k) != v)
        if changed:
            return [f"the read-once marker exists and {', '.join(changed)} differ: no resume"]
    rel = (out_dir / COMPARE_PATH.name).relative_to(repo).as_posix()
    refusals = sealed_guard.read_once_refusals(repo, MARKER_NAME, [(rel, None)])
    # The marker itself was just judged above; every other guard reason still refuses.
    return [r for r in refusals if not r.startswith("the shared marker ")]


def build_compare_inputs(ledger: Path, *, with_b: bool) -> dict[str, Any]:
    """Every prediction for both populations. The frames carry no outcome column.

    Finals are loaded because the models need earlier results as history (the extractor cuts strictly
    before each game's Eastern day); no frame returned here joins a game's own result to anything.
    """
    games_26, stats_26 = season_2026()
    games_27, stats_27 = season_2027()
    stats = {**stats_26, **stats_27}
    history = games_26 + games_27
    upcoming = upcoming_for(games_27, stats)
    build_2027_feed_cache()  # rebuilt so a final that landed after ``smoke`` has its box

    v9 = ncaab_total_v9_model(**extractor_kwargs())
    v8 = NCAABTotalModelV8.from_artifact(load_verified_artifact(V8_TOTAL_ARTIFACT_PATH), **extractor_kwargs())
    v7 = NCAABTotalModelV7.from_artifact(load_verified_artifact(V7_TOTAL_ARTIFACT_PATH), **extractor_kwargs())
    v71 = NCAABTotalModelV7.from_artifact(
        load_verified_artifact(V7_1_TOTAL_ARTIFACT_PATH), **extractor_kwargs()
    )
    if {v8.student_t_df, v7.student_t_df, v71.student_t_df, v9.student_t_df} != {STUDENT_T_DF}:
        raise AssertionError("a comparator's Student-t df differs from the one the metrics assume")
    # v8's stage 1 reads the same extractor setting as v7 (no early prior anchor), so they share packs.
    if v7.early_prior_anchor or v8._s1_engine.early_prior_anchor:
        raise AssertionError("v7 and v8 would not extract the same features")
    for feeds in (v9.feeds, v7._feeds, v71._feeds):
        prime_feeds(feeds, stats, with_2027=True)
    packs = {
        name: m.extract_features(history, upcoming) for name, m in (("v9", v9), ("v7", v7), ("v71", v71))
    }
    levels = v9.season_levels(history, upcoming)

    def predictions(eid: str, line: float | None) -> dict[str, float]:
        mean, raw = v9.predict_from_pack(packs["v9"][eid], line, levels.get(eid, 0.0))
        out = {"v9_mu": raw if line is None else mean, "v9_sc": v9.scale, "v9_raw": raw}
        anchor, x, early_w, _, _ = packs["v7"][eid]
        v8_mean, v8_raw, v8_scale = v8.predict_one_from_s1(anchor, x, early_w, line)
        out["v8_mu"], out["v8_sc"], out["v8_raw"] = v8_mean, v8_scale, v8_raw
        for name, model in (("v7", v7), ("v71", v71)):
            anchor, x, early_w, par3, _ = packs[name][eid]
            mu, _, scale = model.predict_mu_and_scale(anchor, x, early_w, par3)
            out[f"{name}_mu"], out[f"{name}_sc"] = mu, scale
        return out

    def covered(eid: str) -> bool:
        return all(eid in p for p in packs.values())

    finals = finals_by_pair(games_27)
    rows, _ = load_pretip_rows(ledger, finals)
    pop_a, dropped_a = [], 0
    for key, row in sorted(rows.items(), key=lambda item: (item[0][0], item[1]["pick_id"])):
        game = finals.get(key)
        if game is None:
            continue
        eid = game.event_id
        if not covered(eid):
            dropped_a += 1
            continue
        pop_a.append(
            {
                "event_id": eid,
                "game_date": key[0],
                "n_min": packs["v9"][eid][4],
                "line": row["line"],
                "v6_mu": row["expected"],
                "v6_sc": row["sd"],
                "v6_raw": np.nan if row["raw"] is None else row["raw"],
                **predictions(eid, row["line"]),
            }
        )
    frame_b = None
    if with_b:
        eligible = [g for g in games_27 if covered(g.event_id)]
        replay = replay_v6_raw(eligible, stats)
        frame_b = pd.DataFrame(
            [
                {
                    "event_id": g.event_id,
                    "game_date": lc.et_day(g.event_start_utc),
                    "n_min": packs["v9"][g.event_id][4],
                    "v6_mu": replay[g.event_id][0],
                    "v6_sc": replay[g.event_id][1],
                    **predictions(g.event_id, None),
                }
                for g in eligible
                if g.event_id in replay
            ]
        )
    return {
        "frame_a": pd.DataFrame(pop_a),
        "frame_b": frame_b,
        "dropped_a": dropped_a,
        "finals": len(games_27),
        "games": games_27,
    }


def input_problems(inputs: dict[str, Any], counts: dict[str, Any]) -> list[str]:
    """Why the built predictions may not be scored: outcome columns, counts that moved, missing values."""
    problems = []
    expected = [
        ("finals", inputs["finals"], counts["finals_2026_27"]),
        ("population A games", len(inputs["frame_a"]), counts["population_a_games"]),
        ("population A drops", inputs["dropped_a"], counts["population_a_extractor_fallbacks_dropped"]),
    ]
    frames = {"A": inputs["frame_a"]}
    if counts["replay_gate_passed"]:
        if inputs["frame_b"] is None:
            return ["population B was not built although the replay gate passed"]
        frames["B"] = inputs["frame_b"]
        expected.append(("population B games", len(inputs["frame_b"]), counts["population_b_d1_finals"]))
    problems += [
        f"{label}: built {got}, counts.json has {want}" for label, got, want in expected if got != want
    ]
    for label, frame in frames.items():
        numeric = ["n_min", *(f"{m}_{k}" for m in COMPARE_MODELS for k in ("mu", "sc"))]
        numeric += ["line", "v9_raw", "v8_raw"] if label == "A" else []
        optional = ["v6_raw"] if label == "A" else []  # early rows have no stored raw total
        absent = [c for c in ("event_id", "game_date", *numeric, *optional) if c not in frame.columns]
        if frame.empty or absent:
            problems.append(f"population {label} is empty or lacks columns {absent}")
            continue
        if "y" in frame.columns:
            problems.append(f"population {label} already carries an outcome column")
        lc.assert_outcome_free(frame.columns)
        if not np.isfinite(frame[numeric].to_numpy(float)).all():
            problems.append(f"population {label} has a missing value")
        elif (frame[[f"{m}_sc" for m in COMPARE_MODELS]].to_numpy(float) <= 0.0).any():
            problems.append(f"population {label} has a non-positive scale")
        if label == "A":
            raw = frame["v6_raw"].to_numpy(float)
            if int((~np.isnan(raw)).sum()) != counts["population_a_with_v6_raw"] or np.isinf(raw).any():
                problems.append("population A: games with a stored v6 raw total differ from counts.json")
        if frame["event_id"].duplicated().any():
            problems.append(f"population {label} repeats a game")
        if frame["game_date"].astype(str).max() > LAST_GAME_DAY_2027:
            problems.append(f"population {label} has a game after {LAST_GAME_DAY_2027}")
    return problems


def refuse(reasons: Sequence[str]) -> None:
    for reason in reasons:
        print(f"REFUSED: {reason}", file=sys.stderr)
    if reasons:
        raise SystemExit(2)


def save_snapshot(folder: Path, inputs: dict[str, Any], meta: dict[str, Any]) -> dict[str, str]:
    """Write the outcome-free prediction frames and the finals list; return their hashes for the marker.

    The finals list is kept apart from the predictions: nothing here joins the two.
    """
    folder.mkdir(parents=True, exist_ok=True)
    games = inputs["games"]
    frames = {
        "frame_a": inputs["frame_a"],
        "frame_b": inputs["frame_b"],
        "finals": pd.DataFrame(
            {
                "event_id": [g.event_id for g in games],
                "total": [float(g.home_score + g.away_score) for g in games],
            }
        ),
    }
    record = {}
    for name, frame in frames.items():
        if frame is not None:
            path = folder / f"{name}.parquet"
            frame.to_parquet(path, index=False)
            record[f"snapshot_{name}_sha256"] = sha256_file(path)
    write_json(folder / "meta.json", meta)
    record["snapshot_meta_sha256"] = sha256_file(folder / "meta.json")
    return record


def load_snapshot(
    folder: Path, record: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    """The saved frames, totals and meta, refused unless every file still has its recorded hash."""
    digests = {
        k.removeprefix("snapshot_").removesuffix("_sha256"): v
        for k, v in record.items()
        if k.startswith("snapshot_")
    }
    if not {"frame_a", "finals", "meta"} <= digests.keys():
        refuse(["the read-once marker records no saved inputs: no resume"])
    paths = {name: folder / (f"{name}.json" if name == "meta" else f"{name}.parquet") for name in digests}
    refuse(
        [
            f"saved input {path} is missing or differs from the marker: no resume"
            for name, path in paths.items()
            if not path.exists() or sha256_file(path) != digests[name]
        ]
    )
    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    inputs = {
        "frame_a": pd.read_parquet(paths["frame_a"]),
        "frame_b": pd.read_parquet(paths["frame_b"]) if "frame_b" in paths else None,
    }
    finals = pd.read_parquet(paths["finals"])
    totals = dict(zip(finals["event_id"].astype(str), finals["total"].astype(float), strict=True))
    return inputs, totals, meta


def score_inputs(inputs: dict[str, Any], totals: dict[str, float], *, with_b: bool) -> dict[str, Any]:
    """Join a total to every predicted game and score both populations."""
    out: dict[str, Any] = {"population_b": None}
    for key, name, line_aware in (("population_a", "frame_a", True), ("population_b", "frame_b", False)):
        if not line_aware and not with_b:
            continue
        frame = inputs[name].copy()
        frame["y"] = frame["event_id"].map(totals).astype(float)
        if frame["y"].isna().any():
            raise AssertionError(f"{key}: a predicted game has no total")
        out[key] = score_population(frame, line_aware=line_aware)
        if line_aware:
            out["population_a_line_free"] = score_line_free(frame)
    return out


def prepare_and_claim(
    repo: Path, out_dir: Path, hashes: dict[str, str], build: Callable[[bool], dict[str, Any]]
) -> None:
    """Build, verify and save every input, prove scoring runs, and only then claim the one read."""
    counts = json.loads((out_dir / COUNTS_PATH.name).read_text(encoding="utf-8"))
    gate = json.loads((out_dir / DEV_PATH.name).read_text(encoding="utf-8"))
    with_b = bool(counts["replay_gate_passed"])
    inputs = build(with_b)
    refuse(input_problems(inputs, counts))
    meta = {"label": dev_gate_label(gate), "with_b": with_b, "population_a_dropped": inputs["dropped_a"]}
    folder = out_dir / SNAPSHOT_DIR_NAME
    files = save_snapshot(folder, inputs, meta)
    # Dry run on the saved frames with made-up totals: a scoring crash must happen before the claim.
    saved, totals, _ = load_snapshot(folder, files)
    rng = np.random.default_rng(0)
    score_inputs(saved, {eid: float(rng.integers(110, 181)) for eid in totals}, with_b=with_b)
    now = {**pinned_hashes(), "prereg_sha256": sha256_file(out_dir / PREREG_PATH.name)}
    refuse([] if now == hashes else ["a hash moved while the inputs were being built"])
    sealed_guard.claim(
        repo, MARKER_NAME, {**hashes, **files, "claimed_at_utc": datetime.now(UTC).isoformat()}
    )


def run_read(repo: Path, out_dir: Path, build: Callable[[bool], dict[str, Any]]) -> dict[str, Any]:
    """The one-time read. A crashed attempt resumes from its saved inputs; ``build`` is not called again."""
    refuse(compare_refusals(repo, out_dir))
    hashes = {**pinned_hashes(), "prereg_sha256": sha256_file(out_dir / PREREG_PATH.name)}
    state = "resumed"
    if read_marker(repo) is None:
        prepare_and_claim(repo, out_dir, hashes, build)
        state = "claimed"
    inputs, totals, meta = load_snapshot(out_dir / SNAPSHOT_DIR_NAME, read_marker(repo) or {})

    # Only now is a game's own result joined to its predictions.
    result: dict[str, Any] = {
        "label": meta["label"],
        "read": state,
        "last_game_day_inclusive": LAST_GAME_DAY_2027,
        "reading_rule": READING_RULE,
        "hashes": hashes,
        "population_a_dropped": meta["population_a_dropped"],
        "replay_gate_passed": meta["with_b"],
        "withheld": "v6 signed bias and every v6 split or calibration; mean predicted totals; mean(v9 - v6)",
        **score_inputs(inputs, totals, with_b=meta["with_b"]),
    }
    final = out_dir / COMPARE_PATH.name
    partial = final.with_name(final.name + ".tmp")
    write_json(partial, result)
    partial.replace(final)  # a half-written result must not block a resume
    return result


def cmd_compare(args: argparse.Namespace) -> int:
    result = run_read(REPO, OUT, lambda with_b: build_compare_inputs(Path(args.ledger), with_b=with_b))
    print(result["label"])
    print(json.dumps(result, indent=1))
    return 0


STAGES = {
    "features": cmd_features,
    "diag": cmd_diag,
    "fit": cmd_fit,
    "dev": cmd_dev,
    "smoke": cmd_smoke,
    "counts": cmd_counts,
    "compare": cmd_compare,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=tuple(STAGES))
    ap.add_argument("--date", help="smoke: 2026-27 Eastern day (default: latest day with finals)")
    ap.add_argument(
        "--ledger", default=str(LEDGER_DEFAULT), help="counts/compare: ledger db, opened read-only"
    )
    args = ap.parse_args(argv)
    return STAGES[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
