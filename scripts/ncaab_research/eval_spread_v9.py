"""Quick 261208-nsv9: fit and evaluate ``ncaab-spread-v9`` (research only; accuracy metrics only).

Stages:
    pin       Gate: fresh 63-feature extraction must reproduce v8's fold RMSEs and 2025-26 replay.
    features  Assemble the pinned extraction with lines into ``features_2022_2026.parquet``.
    diag      Pre-fixed kill rules for ridge alpha, shape terms, scale form and line layer.
    fit       Walk-forward out-of-fold predictions and the hash-verified research artifact.
    dev       Development gate on pooled out-of-fold 2023-2026. Sets a label only.
    smoke     One 2026-27 date, point-in-time check. No outcome is joined to a prediction or line.
    counts    2026-27 populations, line-sign check and the v8 reproduction gate. Same rule.
    preflight ``build``'s whole path with no freeze, no predictions saved and no outcome.
    build     Top-level session only, after PREREG.md: outcome-free 2026-27 predictions.
    compare   Top-level session only: the one-time same-game read.

``pin`` to ``dev`` never see a game dated on or after 2026-07-01.

Second-stage rule, fixed before ``diag``: nothing is scored on rows that fitted it. The ridge for fold s is
fitted on seasons < s. 2022 has no earlier season, so it is cross-fitted by calendar month and used only as
training rows for the line layer and the scale of fold 2023. Alpha for fold 2023 is the v8 default (there
is no earlier fold to choose it on), so that fold's alpha gain is zero by construction.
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
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import t as t_dist
from sklearn.linear_model import Ridge

REPO = Path(__file__).resolve().parents[2]
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_spread_v8 as v8ev
import evaluate as ev
import lab_common as lc
import sealed_guard

from model_prediction.college_basketball_forward import history_scores_digest
from model_prediction.features.base import FeatureStore, GameRecord
from model_prediction.features.ncaab_scoreboard_stats import GameStats, TeamGameStats, _parse_competitor
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import artifact_hash, load_verified_artifact
from model_prediction.models.ncaab_spread_v8 import (
    DEFAULT_BOXSCORES_ROOT,
    DEFAULT_PLAYER_BOXES_ROOT,
    V8_ARTIFACT_PATH,
    V8_FEATURE_NAMES,
    LocalFeedCache,
    NCAABSpreadModelV8,
)
from model_prediction.models.ncaab_spread_v9 import (
    NCAAB_SPREAD_V9_VERSION,
    SHAPE_FEATURE_NAMES,
    V9_SPREAD_ARTIFACT_PATH,
    NCAABSpreadModelV9,
    control_heads,
    line_aware_mean,
    n_min_bucket,
    ncaab_spread_v9_model,
    scale_multiplier,
    shape_vector,
    v9_head,
)
from model_prediction.models.ncaab_v7_serving import V7Margin, load_archive

OUT = REPO / "outputs" / "ncaab" / "spread_v9"
RAW_EMPTY = OUT / "_empty_raw"
PIN_PATH = OUT / "pin_v8.json"
FEATURES_PATH = OUT / "features_2022_2026.parquet"
DIAG_PATH = OUT / "diag.json"
OOF_PATH = OUT / "oof_2023_2026.parquet"
FIT_REPORT_PATH = OUT / "fit_report.json"
DEV_PATH = OUT / "dev_gate.json"
DEV_REPORT_PATH = OUT / "DEV_REPORT.md"
SMOKE_PATH = OUT / "smoke.json"
COUNTS_PATH = OUT / "counts.json"
PREREG_PATH = OUT / "PREREG.md"
PREDICTIONS_PATH = OUT / "predictions_2026_27.parquet"
BUILD_PATH = OUT / "build.json"
COMPARE_PATH = OUT / "compare_result.json"
COMPARE_FINALS_PATH = OUT / "compare_finals.json"  # saved before the claim, reused on a resume
ADDENDUM_PATH = OUT / "SEALED_LOOK_ADDENDUM_261208.md"
PREFLIGHT_PATH = OUT / "preflight.json"
CACHE_FIT = REPO / "outputs" / "ncaab" / "spread_v8" / "cache_feeds_2022_2025.pkl"
CACHE_EVAL = REPO / "outputs" / "ncaab" / "spread_v8" / "cache_feeds_2025_2026.pkl"
CACHE_2027 = OUT / "cache_feeds_2026_2027.pkl"
REPLAY_V8_PATH = REPO / "outputs" / "ncaab" / "spread_v8" / "replay_2025_26.parquet"
LEDGER_DEFAULT = Path("E:/model-prediction-runtime/ledgers/ledgers.db")
RESEARCH_DEFAULT = Path("E:/model-prediction-runtime/research/research.db")
MARKER_NAME = "ncaab_spread_v9_same_game_261208"

FROZEN_FILES = {
    "eval_spread_v9.py": Path(__file__).resolve(),
    "ncaab_spread_v9.py": REPO / "src" / "model_prediction" / "models" / "ncaab_spread_v9.py",
    "v8 artifact file": V8_ARTIFACT_PATH,
    "ncaab_spread_v8.py": REPO / "src" / "model_prediction" / "models" / "ncaab_spread_v8.py",
    "ncaab_v7_serving.py": REPO / "src" / "model_prediction" / "models" / "ncaab_v7_serving.py",
    "eval_spread_v8.py": REPO / "scripts" / "ncaab_research" / "eval_spread_v8.py",
    "evaluate.py": REPO / "scripts" / "ncaab_research" / "feature_lab_261127" / "evaluate.py",
    "lab_common.py": REPO / "scripts" / "ncaab_research" / "feature_lab_261127" / "lab_common.py",
}

SEASONS = (2022, 2023, 2024, 2025, 2026)
FOLDS = (2023, 2024, 2025, 2026)
THROUGH_DAY_EXCLUSIVE = "2026-12-08"  # compare reads games through 2026-12-07 inclusive
PRIOR_BOX_START = "2025-07-01"  # serving's default box roots hold nothing older than this season

# pin
PIN_FOLD_RMSE = {2023: 11.2604, 2024: 11.2537, 2025: 11.3514, 2026: 11.4477}
PIN_RMSE_TOL = 0.0005
PIN_MU_TOL = 0.01
V8_ALPHA = 200.0
V8_DF = 18.0
V8_SCALE_START = 1.045

# diag kill rules, fixed before the first run
ALPHA_GRID = (50.0, 100.0, 200.0, 400.0, 800.0)
ALPHA_MIN_GAIN = 0.01
ALPHA_MIN_NONNEG_FOLDS = 3
SHAPE_MIN_GAIN = 0.01
SHAPE_MIN_POSITIVE_FOLDS = 3
SCALE_DF_GRID = (8.0, 12.0, 18.0, 30.0)
SCALE_MIN_NLL_GAIN = 0.001
SCALE_MIN_FOLDS = 3
LINE_MIN_GAIN = 0.01
LINE_MIN_FOLDS = 3
N_MIN_PROBE_DAYS = ("2025-11-12", "2025-12-06", "2026-02-07")

# dev gate
G1_MIN_GAIN = 0.02
G1_MIN_FOLDS = 3
G_EARLY_NMIN = 8
G4_BIAS_SLACK = 0.15
G4_LINE_POOLED = 0.10
G4_LINE_FOLD = 0.15
G5_RMSE_SLACK = 0.005
G5_COVER_LL = 0.6941
BOOT_RESAMPLES = 2000
BOOT_SEED = 20261208

# v8 replay reproduction gate
REPRO_MEDIAN = 0.05
REPRO_P95 = 0.50
# stored margin_scale is the replayed scale rounded to 4 decimals; a wrong sample bucket moves it far more
REPRO_SCALE_MEDIAN = 0.001
REPRO_SCALE_P95 = 0.01
CONSTRUCTION_NOTE = (
    "v9 equals v8R by construction (no candidate survived diag), so differences against v8R/v8RL are zero and "
    "any gain over served v8 measures only the refit through 2025-26 and the line layer."
)

# line choice: the balanced row of the latest run; an executable ask further than this from 50% is not a main line
SAME_RUN_WINDOW = timedelta(seconds=90)
MAIN_LINE_MAX_IMBALANCE = 0.10

# line sign check: games with |line| at least this whose line and v8 favourites differ need a resolution
LINE_CHECK_MIN = 6.0
# event_id -> (action, reason), action in {"confirm", "flip", "drop"}; evidence is market data only.
LINE_RESOLUTIONS_PATH = OUT / "line_resolutions.json"


# ------------------------------------------------------------------------------------------------ helpers
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_pre_lock(dates: Sequence[str]) -> None:
    latest = max(str(d) for d in dates)
    if latest >= lc.LOCK_DATE_MIN:
        raise AssertionError(
            f"a game dated {latest} is on or after {lc.LOCK_DATE_MIN}: 2026-27 is sealed here"
        )


def rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(e**2)))


def load_cache_strict(feeds: LocalFeedCache, path: Path) -> None:
    """A missing cache must stop the run: never fall through to re-indexing or overwriting."""
    if not feeds.load_cache(path):
        raise FileNotFoundError(f"missing feed cache {path}")


def inject_stats(feeds: LocalFeedCache, v7_serving: Any, stats: Mapping[str, GameStats]) -> None:
    """Pin both stats readers to ``stats`` plus the frozen archive, as ``eval_spread_v8`` does."""
    v7_serving._stats._by_event = dict(stats)
    v7_serving._stats._merged = False
    feeds._stats_by_event.update(stats)
    feeds._stats_loaded = True


def raw_empty() -> Path:
    RAW_EMPTY.mkdir(parents=True, exist_ok=True)
    return RAW_EMPTY


# ------------------------------------------------------------------------------------------------ extraction
def _season_rows(
    season: int,
    games: Sequence[GameRecord],
    feats: Mapping[str, np.ndarray],
    v7: Mapping[str, V7Margin],
    neutral: Mapping[str, bool],
    n_min: Mapping[str, float],
) -> pd.DataFrame:
    rows = []
    for g in games:
        x, vm = feats.get(g.event_id), v7.get(g.event_id)
        if x is None or vm is None:
            continue
        row: dict[str, Any] = {
            "event_id": g.event_id,
            "season": season,
            "game_date": lc.et_day(g.event_start_utc),
            "neutral": bool(neutral.get(g.event_id, False)),
            "n_min": float(n_min.get(g.event_id, vm.sample)),
            "y": float(g.home_score - g.away_score),
            "v7_mean": float(vm.mean),
            "v7_scale": float(vm.scale),
        }
        row.update({f"f_{name}": float(v) for name, v in zip(V8_FEATURE_NAMES, x, strict=True)})
        rows.append(row)
    frame = pd.DataFrame(rows)
    assert_pre_lock(frame["game_date"])
    return frame


def _upcoming(games: Sequence[GameRecord], neutral: Mapping[str, bool]) -> list[UpcomingGame]:
    """Pre-game fields only: no score ever reaches an ``UpcomingGame``."""
    return [
        UpcomingGame(
            event_id=g.event_id,
            event_start_utc=g.event_start_utc,
            away_team=g.away_team,
            home_team=g.home_team,
            league="NCAAB",
            neutral_site=bool(neutral.get(g.event_id, False)),
        )
        for g in games
    ]


def extract_pre_lock() -> None:
    """One fresh extraction per season, with each season's feed state exactly as ``eval_spread_v8`` had it."""
    OUT.mkdir(parents=True, exist_ok=True)
    arc = load_archive()
    fit_seasons = SEASONS[:-1]
    fit_games = [g for g in arc.games if int(g.season_year or 0) in fit_seasons]
    neutral = {eid: bool(s.neutral_site) for eid, s in arc.stats.items()}
    overrides = v8ev._build_v7_overrides_from_lib(fit_seasons)
    model = NCAABSpreadModelV8(
        stats_root=raw_empty(), boxscores_roots=[v8ev.EXT_BOXES], player_boxes_roots=[v8ev.EXT_PBOXES]
    )
    load_cache_strict(model._feeds, CACHE_FIT)
    for season in fit_seasons:
        t0 = time.time()
        games = [g for g in fit_games if int(g.season_year or 0) == season]
        feats, v7 = v8ev._extract_day_batched(
            model, fit_games, _upcoming(games, neutral), v7_overrides=overrides
        )
        n_min = {eid: float(v.sample) for eid, v in overrides.items()}
        frame = _season_rows(season, games, feats, v7, neutral, n_min)
        frame.to_parquet(OUT / f"features_{season}.parquet", index=False)
        print(f"[extract] {season}: {len(frame)}/{len(games)} rows in {time.time() - t0:.0f}s", flush=True)
    del model

    t0 = time.time()
    games_26, stats_26 = v8ev._load_season_2026_raw_games()
    assert_pre_lock([lc.et_day(g.event_start_utc) for g in games_26])
    model = NCAABSpreadModelV8.from_artifact(
        load_verified_artifact(V8_ARTIFACT_PATH),
        stats_root=raw_empty(),
        boxscores_roots=[DEFAULT_BOXSCORES_ROOT, v8ev.EXT_BOXES],
        player_boxes_roots=[DEFAULT_PLAYER_BOXES_ROOT, v8ev.EXT_PBOXES],
    )
    inject_stats(model._feeds, model._v7_serving, stats_26)
    load_cache_strict(model._feeds, CACHE_EVAL)
    overrides = v8ev._build_v7_overrides_from_lib((SEASONS[-1],))
    neutral_26 = {eid: bool(s.neutral_site) for eid, s in stats_26.items()}
    feats, v7 = model.extract_features(games_26, _upcoming(games_26, neutral_26), v7_overrides=overrides)
    n_min = {eid: float(v.sample) for eid, v in overrides.items()}
    frame = _season_rows(SEASONS[-1], games_26, feats, v7, neutral_26, n_min)
    frame.to_parquet(OUT / f"features_{SEASONS[-1]}.parquet", index=False)
    print(
        f"[extract] {SEASONS[-1]}: {len(frame)}/{len(games_26)} rows in {time.time() - t0:.0f}s", flush=True
    )


def load_seasons() -> pd.DataFrame:
    parts = [pd.read_parquet(OUT / f"features_{s}.parquet") for s in SEASONS]
    df = pd.concat(parts, ignore_index=True)
    df["event_id"] = df["event_id"].astype(str)
    df = df.sort_values(["season", "game_date", "event_id"]).reset_index(drop=True)
    assert_pre_lock(df["game_date"])
    return df


def matrix(df: pd.DataFrame, *, shape: bool = False) -> np.ndarray:
    x = df[[f"f_{n}" for n in V8_FEATURE_NAMES]].to_numpy(float)
    if not shape:
        return x
    extra = np.vstack(
        [
            shape_vector(m, bool(neu), n)
            for m, neu, n in zip(df["v7_mean"], df["neutral"], df["n_min"], strict=True)
        ]
    )
    return np.column_stack([x, extra])


# ------------------------------------------------------------------------------------------------ core fits
def fit_ridge(x: np.ndarray, resid: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """v8's recipe: RMS scaling, no intercept (an intercept would break neutral-swap antisymmetry)."""
    rms = np.sqrt(np.mean(x**2, axis=0))
    rms = np.where(rms < 1e-8, 1.0, rms)
    return rms, Ridge(alpha=alpha, fit_intercept=False).fit(x / rms, resid).coef_.astype(float)


def core_oof(df: pd.DataFrame, x: np.ndarray, alpha: Mapping[int, float]) -> np.ndarray:
    """Market-free out-of-fold means: walk-forward for 2023-2026, month cross-fit inside 2022."""
    season = df["season"].to_numpy()
    y, v7 = df["y"].to_numpy(float), df["v7_mean"].to_numpy(float)
    out = np.full(len(df), np.nan)

    def run(train: np.ndarray, test: np.ndarray, a: float) -> None:
        rms, w = fit_ridge(x[train], y[train] - v7[train], a)
        out[test] = v7[test] + (x[test] / rms) @ w

    for s in FOLDS:
        run(season < s, season == s, alpha[s])
    month = df["game_date"].str[5:7].replace({"04": "03"}).to_numpy()
    first = season == SEASONS[0]
    for m in sorted(set(month[first])):
        run(first & (month != m), first & (month == m), V8_ALPHA)
    return out


def constant_alpha(a: float = V8_ALPHA) -> dict[int, float]:
    return dict.fromkeys(FOLDS, a)


def walk_alpha(df: pd.DataFrame, oofs: Mapping[float, np.ndarray]) -> dict[int, float]:
    """Alpha for fold s: lowest squared error on the folds before s; the first fold has none."""
    season, y = df["season"].to_numpy(), df["y"].to_numpy(float)
    out = {}
    for s in FOLDS:
        earlier = np.isin(season, FOLDS) & (season < s)
        out[s] = (
            min(oofs, key=lambda a: float(np.sum((y[earlier] - oofs[a][earlier]) ** 2)))
            if earlier.any()
            else V8_ALPHA
        )
    return out


def fold_gains(df: pd.DataFrame, base: np.ndarray, cand: np.ndarray) -> tuple[float, dict[str, float]]:
    season, y = df["season"].to_numpy(), df["y"].to_numpy(float)
    pooled = np.isin(season, FOLDS)
    by_fold = {str(s): rmse((y - base)[season == s]) - rmse((y - cand)[season == s]) for s in FOLDS}
    return rmse((y - base)[pooled]) - rmse((y - cand)[pooled]), by_fold


# ------------------------------------------------------------------------------------------------ second stage
def fit_scale(
    form: str, dfs: Sequence[float], resid: np.ndarray, v7_sc: np.ndarray, n_min: np.ndarray
) -> dict:
    """Multiplier(s) on the v7 scale (one, or one per n_min bucket) and df, by margin NLL only."""
    buckets = np.array([n_min_bucket(n) for n in n_min])
    masks = [buckets == b for b in range(3)] if form == "nmin_bucket" else [np.ones(len(resid), dtype=bool)]
    best: dict[str, Any] = {}
    for df_t in dfs:
        mults, total = [], 0.0
        for m in masks:
            res = minimize_scalar(
                lambda k, m=m, d=df_t: float(-np.sum(t_dist.logpdf(resid[m], df=d, scale=v7_sc[m] * k))),
                bounds=(0.6, 1.6),
                method="bounded",
                options={"xatol": 1e-7},
            )
            mults.append(round(float(res.x), 6))
            total += float(res.fun)
        if not best or total < best["total"]:
            best = {"form": form, "multipliers": mults, "df": float(df_t), "total": total}
    best.pop("total")
    return best


def apply_scale(spec: Mapping[str, Any], v7_sc: np.ndarray, n_min: np.ndarray) -> np.ndarray:
    return v7_sc * np.array([scale_multiplier(spec, n) for n in n_min])


def fit_line(form: str, y: np.ndarray, raw: np.ndarray, line: np.ndarray, n_min: np.ndarray) -> dict:
    """Least-squares weight on (raw - line) for the residual (y - line), clipped to [0, 1]."""
    d, r = raw - line, y - line
    buckets = np.array([n_min_bucket(n) for n in n_min])
    masks = [buckets == b for b in range(3)] if form == "nmin_bucket" else [np.ones(len(y), dtype=bool)]
    return {
        "form": form,
        "w": [
            round(float(np.clip(np.dot(d[m], r[m]) / max(np.dot(d[m], d[m]), 1e-12), 0.0, 1.0)), 6)
            for m in masks
        ],
    }


def apply_line(layer: Mapping[str, Any], raw: np.ndarray, line: np.ndarray, n_min: np.ndarray) -> np.ndarray:
    """Rows without a line keep the market-free mean."""
    return np.array(
        [
            r if np.isnan(lt) else line_aware_mean(layer, r, lt, n)
            for r, lt, n in zip(raw, line, n_min, strict=True)
        ]
    )


def walk_line(
    df: pd.DataFrame, raw: np.ndarray, form: str, line_col: str = "line_spread_home"
) -> tuple[np.ndarray, dict[int, dict]]:
    """Fold s uses weights from seasons < s. The training-only 2022 rows are fitted on themselves."""
    season = df["season"].to_numpy()
    y, n_min, line = df["y"].to_numpy(float), df["n_min"].to_numpy(float), df[line_col].to_numpy(float)
    has = ~np.isnan(line)
    out, params = raw.copy(), {}
    for s in SEASONS:
        train = has & ((season < s) if s != SEASONS[0] else (season == s))
        if not train.any():
            continue
        params[s] = fit_line(form, y[train], raw[train], line[train], n_min[train])
        out[season == s] = apply_line(params[s], raw[season == s], line[season == s], n_min[season == s])
    return out, params


def walk_scale(
    df: pd.DataFrame, mean: np.ndarray, form: str, dfs: Sequence[float], fit_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[int, dict]]:
    season = df["season"].to_numpy()
    y, v7_sc, n_min = df["y"].to_numpy(float), df["v7_scale"].to_numpy(float), df["n_min"].to_numpy(float)
    scale, dof, params = np.full(len(df), np.nan), np.full(len(df), np.nan), {}
    for s in FOLDS:
        train = fit_mask & (season < s)
        params[s] = fit_scale(form, dfs, (y - mean)[train], v7_sc[train], n_min[train])
        test = season == s
        scale[test] = apply_scale(params[s], v7_sc[test], n_min[test])
        dof[test] = params[s]["df"]
    return scale, dof, params


# ------------------------------------------------------------------------------------------------ metrics
def win_prob(mu: np.ndarray, scale: np.ndarray, df_t: np.ndarray) -> np.ndarray:
    pp = 1.0 - t_dist.cdf(0.5, df=df_t, loc=mu, scale=scale)
    pn = t_dist.cdf(-0.5, df=df_t, loc=mu, scale=scale)
    return np.clip(pp / np.clip(pp + pn, 1e-12, None), 1e-6, 1.0 - 1e-6)


def cover_prob(mu: np.ndarray, scale: np.ndarray, df_t: np.ndarray, line: np.ndarray) -> np.ndarray:
    """P(home covers | not a push); every row must have a line."""
    is_int = np.isclose(line, np.round(line))
    hi = np.where(is_int, line + 0.5, line)
    lo = np.where(is_int, line - 0.5, line)
    cp = 1.0 - t_dist.cdf(hi, df=df_t, loc=mu, scale=scale)
    cn = t_dist.cdf(lo, df=df_t, loc=mu, scale=scale)
    return np.clip(cp / np.clip(cp + cn, 1e-12, None), 1e-6, 1.0 - 1e-6)


def _log_loss(p: np.ndarray, hit: np.ndarray) -> np.ndarray:
    return -(hit * np.log(p) + (1.0 - hit) * np.log(1.0 - p))


def accuracy(
    y: np.ndarray, mu: np.ndarray, scale: np.ndarray, df_t: np.ndarray, line: np.ndarray | None = None
) -> dict[str, float]:
    """Margin error, winner, win probability and, with a line, cover probability. Nothing else."""
    if len(y) == 0:
        return {"n": 0}
    err = mu - y
    won = (y > 0).astype(float)
    p = win_prob(mu, scale, df_t)
    out = {
        "n": len(y),
        "mae": float(np.mean(np.abs(err))),
        "rmse": rmse(err),
        "bias": float(np.mean(err)),
        "winner_correct": float(np.mean((mu > 0) == (y > 0))),
        "win_brier": float(np.mean((p - won) ** 2)),
        "win_logloss": float(np.mean(_log_loss(p, won))),
        "margin_nll": float(-np.mean(t_dist.logpdf(y - mu, df=df_t, scale=scale))),
    }
    if line is not None:
        m = ~np.isnan(line) & (y != np.nan_to_num(line, nan=1e9))
        if m.any():
            cover = (y[m] > line[m]).astype(float)
            pc = cover_prob(mu[m], scale[m], df_t[m], line[m])
            out["n_cover"] = int(m.sum())
            out["cover_brier"] = float(np.mean((pc - cover) ** 2))
            out["cover_logloss"] = float(np.mean(_log_loss(pc, cover)))
    return out


def paired_gains(dates: np.ndarray, y: np.ndarray, base: np.ndarray, cand: np.ndarray) -> dict[str, Any]:
    """Date-cluster bootstrap of the RMSE and MAE gain of ``cand`` over ``base`` (positive is better)."""
    boot = ev.Boot(dates, resamples=BOOT_RESAMPLES, seed=BOOT_SEED)
    e_b, e_c = y - base, y - cand
    both = {
        "rmse_gain": ev.rmse_stat(boot, dates, e_b, e_c),
        "mae_gain": ev.mean_stat(boot, dates, np.abs(e_b) - np.abs(e_c)),
    }
    return {k: {f: v[f] for f in ("n", "point", "ci95")} for k, v in both.items()}


# ------------------------------------------------------------------------------------------------ pin
def cmd_pin(args: argparse.Namespace) -> int:
    if not args.reuse:
        extract_pre_lock()
    df = load_seasons()
    x = matrix(df)
    season, y, v7 = df["season"].to_numpy(), df["y"].to_numpy(float), df["v7_mean"].to_numpy(float)
    served = load_verified_artifact(V8_ARTIFACT_PATH)
    coef = np.asarray(served["ridge_weights"], float) / np.asarray(served["feature_rms"], float)

    mu = np.full(len(df), np.nan)
    for s in FOLDS[:-1]:
        rms, w = fit_ridge(x[season < s], (y - v7)[season < s], V8_ALPHA)
        mu[season == s] = v7[season == s] + (x[season == s] / rms) @ w
    last = season == FOLDS[-1]
    mu[last] = v7[last] + x[last] @ coef
    folds = {}
    for s in FOLDS:
        value = rmse((y - mu)[season == s])
        folds[str(s)] = {"n": int((season == s).sum()), "rmse": value, "target": PIN_FOLD_RMSE[s]}

    old = pd.read_parquet(REPLAY_V8_PATH, columns=["event_id", "v8_mu"])
    old["event_id"] = old["event_id"].astype(str)
    new = pd.DataFrame({"event_id": df["event_id"][last], "mu": mu[last]})
    both = old.merge(new, on="event_id", how="inner")
    diff = (both["v8_mu"] - both["mu"]).abs()

    rms_fit, w_fit = fit_ridge(x[season < FOLDS[-1]], (y - v7)[season < FOLDS[-1]], V8_ALPHA)
    result = {
        "folds": folds,
        "replay_2025_26": {
            "replay_rows": len(old),
            "fresh_rows": len(new),
            "matched": len(both),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
        },
        "refit_2022_2025_max_coef_diff_vs_served": float(np.max(np.abs(w_fit / rms_fit - coef))),
        "served_v8_artifact_hash": served["artifact_hash"],
    }
    result["passed"] = bool(
        all(abs(f["rmse"] - f["target"]) <= PIN_RMSE_TOL for f in folds.values())
        and len(both) == len(old) == len(new)
        and diff.max() <= PIN_MU_TOL
    )
    write_json(PIN_PATH, result)
    print("[pin] " + json.dumps(result, indent=1))
    print(f"[pin] {'PASSED' if result['passed'] else 'MISSED: stop and report'}")
    return 0 if result["passed"] else 1


# ------------------------------------------------------------------------------------------------ features
def cmd_features(_: argparse.Namespace) -> int:
    if not read_json(PIN_PATH)["passed"]:
        raise SystemExit("pin did not pass")
    df = load_seasons()
    lib = pd.read_parquet(
        v8ev.LIBRARY_PATH, columns=["event_id", "season", "line_spread_home", "open_spread_home"]
    )
    lib = lib[lib["season"].isin(SEASONS)].drop(columns="season")
    lib["event_id"] = lib["event_id"].astype(str)
    df = df.merge(lib, on="event_id", how="left", validate="one_to_one")
    df.to_parquet(FEATURES_PATH, index=False)
    cover = df.groupby("season").agg(
        n=("y", "size"), line=("line_spread_home", "count"), open=("open_spread_home", "count")
    )
    print(f"[features] wrote {FEATURES_PATH.name}\n{cover}")
    return 0


def load_frame() -> pd.DataFrame:
    df = pd.read_parquet(FEATURES_PATH)
    assert_pre_lock(df["game_date"])
    return df


# ------------------------------------------------------------------------------------------------ diag
def history_n_min(games: Sequence[GameRecord], targets: Sequence[GameRecord], d1: set[str]) -> dict[str, int]:
    """The library's ``n_min``: D1-vs-D1 games the less-played team had before the target's Eastern day.

    The live v7 ``sample`` is a different count, so the 2026-27 early/mature split uses this one.
    """
    by_team: dict[str, list[str]] = defaultdict(list)
    for g in games:
        if g.home_team in d1 and g.away_team in d1:
            day = lc.et_day(g.event_start_utc)
            by_team[g.home_team].append(day)
            by_team[g.away_team].append(day)
    out = {}
    for g in targets:
        day = lc.et_day(g.event_start_utc)
        out[g.event_id] = min(sum(d < day for d in by_team[t]) for t in (g.home_team, g.away_team))
    return out


def d1_teams(model: NCAABSpreadModelV8, season: int) -> set[str]:
    """The extractor's own D1 universe for a season."""
    return set(model.team_priors) | set(model._v7_serving._model._conf_ids.get(season, {}))


def n_min_probe() -> dict[str, Any]:
    """Is library ``n_min`` (used in training) the same number as the live v7 ``sample`` (used in 2026-27)?"""
    games_26, stats_26 = v8ev._load_season_2026_raw_games()
    model = NCAABSpreadModelV8(
        stats_root=raw_empty(), boxscores_roots=[RAW_EMPTY], player_boxes_roots=[RAW_EMPTY]
    )
    inject_stats(model._feeds, model._v7_serving, stats_26)
    lib = v8ev._build_v7_overrides_from_lib((SEASONS[-1],))
    neutral = {eid: bool(s.neutral_site) for eid, s in stats_26.items()}
    pairs: dict[str, list[tuple[int, int]]] = {"live_v7_sample": [], "history_count": []}
    for day in N_MIN_PROBE_DAYS:
        targets = [g for g in games_26 if lc.et_day(g.event_start_utc) == day]
        live = model._v7_serving.margins(games_26, _upcoming(targets, neutral))
        counted = history_n_min(games_26, targets, d1_teams(model, SEASONS[-1]))
        for eid, vm in live.items():
            if eid in lib:
                pairs["live_v7_sample"].append((vm.sample, lib[eid].sample))
                pairs["history_count"].append((counted[eid], lib[eid].sample))
    out: dict[str, Any] = {"days": list(N_MIN_PROBE_DAYS)}
    for name, both in pairs.items():
        out[name] = {
            "games": len(both),
            "share_equal": float(np.mean([a == b for a, b in both])),
            "share_same_bucket": float(np.mean([n_min_bucket(a) == n_min_bucket(b) for a, b in both])),
            "share_same_early_flag": float(
                np.mean([(a < G_EARLY_NMIN) == (b < G_EARLY_NMIN) for a, b in both])
            ),
            "max_abs_diff": int(max(abs(a - b) for a, b in both)),
        }
    return out


def cmd_diag(_: argparse.Namespace) -> int:
    df = load_frame()
    season, y = df["season"].to_numpy(), df["y"].to_numpy(float)
    n_min, v7_sc = df["n_min"].to_numpy(float), df["v7_scale"].to_numpy(float)
    x = matrix(df)
    base = core_oof(df, x, constant_alpha())

    # alpha, judged against the pinned recipe
    oofs = {a: core_oof(df, x, constant_alpha(a)) for a in ALPHA_GRID}
    chosen = walk_alpha(df, oofs)
    walk = base.copy()
    for s, a in chosen.items():
        walk[season == s] = oofs[a][season == s]
    pooled, by_fold = fold_gains(df, base, walk)
    alpha = {
        "walk_forward_alpha": {str(s): a for s, a in chosen.items()},
        "pooled_gain": pooled,
        "gain_by_fold": by_fold,
        "nonneg_folds": sum(g >= 0 for g in by_fold.values()),
        "pooled_gain_by_alpha_sensitivity": {str(a): fold_gains(df, base, oofs[a])[0] for a in ALPHA_GRID},
    }
    alpha["keep"] = bool(pooled >= ALPHA_MIN_GAIN and alpha["nonneg_folds"] >= ALPHA_MIN_NONNEG_FOLDS)

    # shape block, judged against the pinned recipe
    xs = matrix(df, shape=True)
    pooled, by_fold = fold_gains(df, base, core_oof(df, xs, constant_alpha()))
    shape = {
        "terms": list(SHAPE_FEATURE_NAMES),
        "pooled_gain": pooled,
        "gain_by_fold": by_fold,
        "positive_folds": sum(g > 0 for g in by_fold.values()),
    }
    shape["keep"] = bool(pooled >= SHAPE_MIN_GAIN and shape["positive_folds"] >= SHAPE_MIN_POSITIVE_FOLDS)

    design = xs if shape["keep"] else x
    alpha_by_fold = constant_alpha()
    final_alpha = V8_ALPHA
    if alpha["keep"]:
        design_oofs = {a: core_oof(df, design, constant_alpha(a)) for a in ALPHA_GRID}
        alpha_by_fold = walk_alpha(df, design_oofs)
        folds_mask = np.isin(season, FOLDS)
        final_alpha = min(design_oofs, key=lambda a: rmse((y - design_oofs[a])[folds_mask]))
    mu = core_oof(df, design, alpha_by_fold)

    # scale form
    everything = np.ones(len(df), dtype=bool)
    single = walk_scale(df, mu, "single", (V8_DF,), everything)[2]
    bucket = walk_scale(df, mu, "nmin_bucket", SCALE_DF_GRID, everything)[2]

    def nll(spec: Mapping[str, Any], m: np.ndarray) -> float:
        sc = apply_scale(spec, v7_sc[m], n_min[m])
        return float(-np.mean(t_dist.logpdf((y - mu)[m], df=spec["df"], scale=sc)))

    gains = {str(s): nll(single[s], season == s) - nll(bucket[s], season == s) for s in FOLDS}
    scale = {
        "nll_gain_by_fold": gains,
        "folds_passing": sum(g >= SCALE_MIN_NLL_GAIN for g in gains.values()),
        "single_by_fold": {str(s): single[s] for s in FOLDS},
        "bucket_by_fold": {str(s): bucket[s] for s in FOLDS},
    }
    scale["keep_bucket"] = bool(scale["folds_passing"] >= SCALE_MIN_FOLDS)

    # line layer
    line = df["line_spread_home"].to_numpy(float)
    has = ~np.isnan(line)
    means, params = {}, {}
    for form in ("constant", "nmin_bucket"):
        means[form], params[form] = walk_line(df, mu, form)
    by_form = {f: {str(s): rmse((y - means[f])[has & (season == s)]) for s in FOLDS} for f in means}
    gains = {s: by_form["constant"][s] - by_form["nmin_bucket"][s] for s in by_form["constant"]}
    kept = "nmin_bucket" if sum(g >= LINE_MIN_GAIN for g in gains.values()) >= LINE_MIN_FOLDS else "constant"
    layer = {
        "rmse_by_form": by_form,
        "bucket_gain_by_fold": gains,
        "folds_passing": sum(g >= LINE_MIN_GAIN for g in gains.values()),
        "weights_by_fold": {f: {str(s): params[f][s]["w"] for s in FOLDS} for f in params},
        "kept": kept,
    }

    # opening-line sensitivity of the kept form (opens exist from 2024)
    opens = df["open_spread_home"].to_numpy(float)
    has_open = ~np.isnan(opens)
    sensitivity: dict[str, Any] = {}
    for s in FOLDS:
        test = has_open & (season == s)
        if not test.any():
            continue
        row: dict[str, Any] = {
            "n": int(test.sum()),
            "close_fitted_applied_to_open_rmse": rmse(
                y[test] - apply_line(params[kept][s], mu[test], opens[test], n_min[test])
            ),
        }
        train = has_open & (season < s)
        if train.any():
            refit = fit_line(kept, y[train], mu[train], opens[train], n_min[train])
            row["open_fitted_weights"] = refit["w"]
            row["open_fitted_rmse"] = rmse(y[test] - apply_line(refit, mu[test], opens[test], n_min[test]))
        sensitivity[str(s)] = row
    layer["opening_line_sensitivity"] = sensitivity

    result = {
        "alpha": alpha,
        "shape": shape,
        "scale": scale,
        "line": layer,
        "core": {
            "shape": shape["keep"],
            "alpha_by_fold": {str(s): a for s, a in alpha_by_fold.items()},
            "final_alpha": final_alpha,
            "scale_form": "nmin_bucket" if scale["keep_bucket"] else "single",
            "scale_dfs": list(SCALE_DF_GRID) if scale["keep_bucket"] else [V8_DF],
            "line_form": kept,
        },
        "n_min_probe": n_min_probe(),
    }
    write_json(DIAG_PATH, result)
    print("[diag] " + json.dumps(result, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ fit
def cmd_fit(_: argparse.Namespace) -> int:
    diag = read_json(DIAG_PATH)
    core = diag["core"]
    df = load_frame()
    season, y = df["season"].to_numpy(), df["y"].to_numpy(float)
    n_min, v7_sc = df["n_min"].to_numpy(float), df["v7_scale"].to_numpy(float)
    line = df["line_spread_home"].to_numpy(float)
    has = ~np.isnan(line)
    x, xv9 = matrix(df), matrix(df, shape=core["shape"])
    alpha_by_fold = {int(s): float(a) for s, a in core["alpha_by_fold"].items()}
    form, dfs, line_form = core["scale_form"], tuple(core["scale_dfs"]), core["line_form"]
    everything = np.ones(len(df), dtype=bool)

    raws = {"v8": core_oof(df, x, constant_alpha()), "v9": core_oof(df, xv9, alpha_by_fold)}
    oof = df[
        ["event_id", "season", "game_date", "neutral", "n_min", "y", "v7_mean", "v7_scale"]
        + ["line_spread_home", "open_spread_home"]
    ].copy()
    stages: dict[str, dict[str, Any]] = {}
    for name, raw in raws.items():
        # The control (v8 recipe) keeps one multiplier and df 18; v9 uses whatever diag kept. Both share
        # the line-layer form.
        f_form, f_dfs = (form, dfs) if name == "v9" else ("single", (V8_DF,))
        la, layer_by_fold = walk_line(df, raw, line_form)
        free_sc, free_df, free_params = walk_scale(df, raw, f_form, f_dfs, everything)
        la_sc, la_df, la_params = walk_scale(df, la, f_form, f_dfs, has)
        oof[f"{name}_raw"], oof[f"{name}_raw_sc"], oof[f"{name}_raw_df"] = raw, free_sc, free_df
        oof[f"{name}L"], oof[f"{name}L_sc"], oof[f"{name}L_df"] = la, la_sc, la_df
        folds_mask = np.isin(season, FOLDS)
        stages[name] = {
            "layer_by_fold": layer_by_fold,
            "free_scale_by_fold": free_params,
            "line_scale_by_fold": la_params,
            # final second stage: the layer on every out-of-fold row, the scales on the four folds (v8's rule)
            "line_layer": fit_line(line_form, y[has], raw[has], line[has], n_min[has]),
            "free_scale": fit_scale(
                f_form, f_dfs, (y - raw)[folds_mask], v7_sc[folds_mask], n_min[folds_mask]
            ),
            "line_scale": fit_scale(
                f_form, f_dfs, (y - la)[folds_mask & has], v7_sc[folds_mask & has], n_min[folds_mask & has]
            ),
        }
    oof = oof[oof["season"].isin(FOLDS)].reset_index(drop=True)
    assert_pre_lock(oof["game_date"])
    oof.to_parquet(OOF_PATH, index=False)

    rms9, w9 = fit_ridge(xv9, y - df["v7_mean"].to_numpy(float), float(core["final_alpha"]))
    rms8, w8 = fit_ridge(x, y - df["v7_mean"].to_numpy(float), V8_ALPHA)
    served = load_verified_artifact(V8_ARTIFACT_PATH)
    payload: dict[str, Any] = {
        "model_version": NCAAB_SPREAD_V9_VERSION,
        "schema_version": 1,
        "status": "research_shadow",
        "not_served": True,
        "trained_seasons": list(SEASONS),
        "n_training_games": len(df),
        "ridge_alpha": float(core["final_alpha"]),
        "feature_names": list(V8_FEATURE_NAMES),
        "shape_features": list(SHAPE_FEATURE_NAMES) if core["shape"] else [],
        "feature_rms": [float(v) for v in rms9],
        "ridge_weights": [float(v) for v in w9],
        "scale": stages["v9"]["free_scale"],
        "line_layer": stages["v9"]["line_layer"],
        "line_scale": stages["v9"]["line_scale"],
        "controls": {
            "v8": {
                "artifact_hash": served["artifact_hash"],
                "line_layer": stages["v8"]["line_layer"],
                "line_scale": stages["v8"]["line_scale"],
            },
            "v8R": {
                "trained_seasons": list(SEASONS),
                "ridge_alpha": V8_ALPHA,
                "feature_rms": [float(v) for v in rms8],
                "ridge_weights": [float(v) for v in w8],
                "scale": stages["v8"]["free_scale"],
                "line_layer": stages["v8"]["line_layer"],
                "line_scale": stages["v8"]["line_scale"],
            },
        },
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }
    payload["artifact_hash"] = artifact_hash(payload)
    write_json(V9_SPREAD_ARTIFACT_PATH, payload)
    load_verified_artifact(V9_SPREAD_ARTIFACT_PATH)
    report = {
        "artifact_hash": payload["artifact_hash"],
        "core": core,
        "stages": stages,
        "v9_equals_v8R_mean": bool(
            not core["shape"] and float(core["final_alpha"]) == V8_ALPHA and np.array_equal(w8, w9)
        ),
    }
    write_json(FIT_REPORT_PATH, report)
    print("[fit] " + json.dumps(report, indent=1, default=str))
    return 0


# ------------------------------------------------------------------------------------------------ dev gate
DEV_MARKET_FREE = ("v7", "v8", "v9")
DEV_LINE_AWARE = ("v8L", "v9L")
DEV_LABELS = {"v7": "v7", "v8": "v8 recipe", "v9": "v9 raw", "v8L": "v8L", "v9L": "v9L"}


def favourite_size(line: np.ndarray) -> dict[str, np.ndarray]:
    size = np.abs(line)
    return {
        "fav_lt_6": size < 6,
        "fav_6_to_12": (size >= 6) & (size < 12),
        "fav_12_to_18": (size >= 12) & (size < 18),
        "fav_ge_18": size >= 18,
        "no_line": np.isnan(line),
    }


def cmd_dev(_: argparse.Namespace) -> int:
    oof = pd.read_parquet(OOF_PATH)
    assert_pre_lock(oof["game_date"])
    need = [c for c in oof.columns if c.startswith(("v7_", "v8", "v9"))]
    if oof[need].isna().any().any():
        raise AssertionError("a prediction is missing from the out-of-fold frame")
    y, season = oof["y"].to_numpy(float), oof["season"].to_numpy()
    dates = oof["game_date"].to_numpy(str)
    line = oof["line_spread_home"].to_numpy(float)
    n_min, neutral = oof["n_min"].to_numpy(float), oof["neutral"].to_numpy(bool)
    lined = ~np.isnan(line)
    eights = np.full(len(oof), 8.0)
    cols = {
        "v7": (oof["v7_mean"], oof["v7_scale"], eights),
        "v8": (oof["v8_raw"], oof["v8_raw_sc"], oof["v8_raw_df"]),
        "v9": (oof["v9_raw"], oof["v9_raw_sc"], oof["v9_raw_df"]),
        "v8L": (oof["v8L"], oof["v8L_sc"], oof["v8L_df"]),
        "v9L": (oof["v9L"], oof["v9L_sc"], oof["v9L_df"]),
    }
    models = {name: tuple(np.asarray(a, float) for a in arrays) for name, arrays in cols.items()}

    splits: dict[str, np.ndarray] = {"all": np.ones(len(oof), dtype=bool)}
    splits.update({f"fold_{s}": season == s for s in FOLDS})
    splits["folds_2025_2026"] = season >= 2025
    splits.update({"early_n_min_lt_8": n_min < G_EARLY_NMIN, "mature_n_min_ge_8": n_min >= G_EARLY_NMIN})
    splits.update({"neutral": neutral, "non_neutral": ~neutral})
    splits.update({k: v for k, v in favourite_size(line).items() if v.any()})
    months = np.array([d[5:7] for d in dates])
    splits.update({f"month_{m}": months == m for m in sorted(set(months))})

    def table(names: Sequence[str], mask: np.ndarray, with_line: bool) -> dict[str, Any]:
        return {
            name: accuracy(y[mask], *(a[mask] for a in models[name]), line=line[mask] if with_line else None)
            for name in names
        }

    tables = {
        "market_free": {k: table(DEV_MARKET_FREE, m, False) for k, m in splits.items() if k != "no_line"},
        "line_aware": {
            k: table(DEV_LINE_AWARE, m & lined, True) for k, m in splits.items() if (m & lined).any()
        },
    }
    mf, la = tables["market_free"], tables["line_aware"]
    pairs = {
        "market_free_v9_over_v8": paired_gains(dates, y, models["v8"][0], models["v9"][0]),
        "line_aware_v9L_over_v8L": paired_gains(
            dates[lined], y[lined], models["v8L"][0][lined], models["v9L"][0][lined]
        ),
    }

    gain = pairs["market_free_v9_over_v8"]["rmse_gain"]
    fold_gain = {str(s): mf[f"fold_{s}"]["v8"]["rmse"] - mf[f"fold_{s}"]["v9"]["rmse"] for s in FOLDS}
    late_gain = mf["folds_2025_2026"]["v8"]["rmse"] - mf["folds_2025_2026"]["v9"]["rmse"]
    nonneg = sum(g >= 0 for g in fold_gain.values())
    early = mf["early_n_min_lt_8"]
    excess_bias = {
        str(s): abs(mf[f"fold_{s}"]["v9"]["bias"]) - abs(mf[f"fold_{s}"]["v8"]["bias"]) for s in FOLDS
    }
    drift = {"pooled": float(np.mean((models["v9L"][0] - line)[lined]))}
    drift.update({str(s): float(np.mean((models["v9L"][0] - line)[lined & (season == s)])) for s in FOLDS})
    rules = {
        "G1_rmse_gain": {
            "value": {
                "gain": gain["point"],
                "ci95": gain["ci95"],
                "by_fold": fold_gain,
                "2025_2026": late_gain,
            },
            "pass": bool(
                gain["point"] >= G1_MIN_GAIN
                and gain["ci95"][0] > 0
                and nonneg >= G1_MIN_FOLDS
                and late_gain >= 0
            ),
        },
        "G2_early_rmse": {
            "value": {"v8": early["v8"]["rmse"], "v9": early["v9"]["rmse"]},
            "pass": bool(early["v9"]["rmse"] <= early["v8"]["rmse"]),
        },
        "G3_win_logloss": {
            "value": {"v8": mf["all"]["v8"]["win_logloss"], "v9": mf["all"]["v9"]["win_logloss"]},
            "pass": bool(mf["all"]["v9"]["win_logloss"] <= mf["all"]["v8"]["win_logloss"]),
        },
        "G4_bias": {
            "value": {"excess_abs_bias_by_fold": excess_bias, "mean_v9L_minus_line": drift},
            "pass": bool(
                all(v <= G4_BIAS_SLACK for v in excess_bias.values())
                and abs(drift["pooled"]) <= G4_LINE_POOLED
                and all(abs(drift[str(s)]) <= G4_LINE_FOLD for s in FOLDS)
            ),
        },
        "G5_line_aware": {
            "value": {
                "v8L_rmse": la["all"]["v8L"]["rmse"],
                "v9L_rmse": la["all"]["v9L"]["rmse"],
                "v9L_cover_logloss": la["all"]["v9L"]["cover_logloss"],
            },
            "pass": bool(
                la["all"]["v9L"]["rmse"] <= la["all"]["v8L"]["rmse"] + G5_RMSE_SLACK
                and la["all"]["v9L"]["cover_logloss"] <= G5_COVER_LL
            ),
        },
    }
    passed = all(r["pass"] for r in rules.values())
    result = {
        "label": "PASS" if passed else "FAIL",
        "passed": passed,
        "rules": rules,
        "paired": pairs,
        "tables": tables,
        "artifact_hash": load_verified_artifact(V9_SPREAD_ARTIFACT_PATH)["artifact_hash"],
        "note": "development evidence only: 2025-26 was already read for v8. The label does not stop the plan.",
    }
    write_json(DEV_PATH, result)
    write_dev_report(result)
    print(DEV_REPORT_PATH.read_text(encoding="utf-8"))
    return 0


def _md_table(rows: Mapping[str, Mapping[str, Any]], names: Sequence[str], with_cover: bool) -> list[str]:
    fields = ["n", "mae", "rmse", "bias", "winner_correct", "win_brier", "win_logloss", "margin_nll"]
    if with_cover:
        fields += ["cover_brier", "cover_logloss"]
    out = ["| split | model | " + " | ".join(fields) + " |", "|---|---|" + "---:|" * len(fields)]
    for split, models in rows.items():
        for name in names:
            r = models[name]
            cells = []
            for f in fields:
                v = r.get(f)
                if v is None:
                    cells.append("")
                elif f == "n":
                    cells.append(str(v))
                elif f == "winner_correct":
                    cells.append(f"{v * 100:.2f}%")
                else:
                    cells.append(f"{v:+.3f}" if f == "bias" else f"{v:.4f}")
            out.append(f"| {split} | {DEV_LABELS[name]} | " + " | ".join(cells) + " |")
    return out


def write_dev_report(result: Mapping[str, Any]) -> None:
    md = [
        "# ncaab-spread-v9 development gate (out-of-fold 2023-2026)",
        "",
        f"Label: **{result['label']}**. Artifact `{result['artifact_hash']}`.",
        "",
        "Development evidence, not a holdout: 2025-26 was already read for v8. The walk-forward 'v8 recipe'",
        "folds are the same-training-data control (v8R): each is the v8 recipe fitted on the same seasons as v9.",
        "The label does not stop the plan.",
        "",
        "## Rules",
        "",
        "| rule | pass | values |",
        "|---|---|---|",
    ]
    for name, rule in result["rules"].items():
        md.append(
            f"| {name} | {'pass' if rule['pass'] else 'FAIL'} | `{json.dumps(_rounded(rule['value']))}` |"
        )
    md += ["", "## Paired gains (date-cluster bootstrap, 95%)", ""]
    md += [f"- {name}: `{json.dumps(_rounded(v))}`" for name, v in result["paired"].items()]
    md += ["", "## Market-free", ""] + _md_table(result["tables"]["market_free"], DEV_MARKET_FREE, False)
    md += ["", "## Line-aware (rows with a closing line)", ""]
    md += _md_table(result["tables"]["line_aware"], DEV_LINE_AWARE, True)
    DEV_REPORT_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")


def _rounded(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v) for v in value]
    return round(value, 5) if isinstance(value, float) else value


# ------------------------------------------------------------------------------------------------ 2026-27 inputs
def load_scoreboard(
    min_day: str, max_day: str, season_year: int
) -> tuple[list[GameRecord], dict[str, GameStats]]:
    """Completed games with Eastern day in ``[min_day, max_day)`` (copied from eval_total_v9)."""
    games: dict[str, GameRecord] = {}
    stats: dict[str, GameStats] = {}
    for folder in sorted(v8ev.LIVE_RAW_ROOT.iterdir()):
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


def season_2027() -> tuple[list[GameRecord], dict[str, GameStats]]:
    return load_scoreboard(lc.LOCK_DATE_MIN, THROUGH_DAY_EXCLUSIVE, 2027)


def build_2027_feed_cache() -> None:
    """Serving's own box roots only (no research backfill), prior season plus 2026-27 through 12-07."""
    builder = LocalFeedCache(
        archive=load_archive(),
        stats_root=raw_empty(),
        boxscores_roots=[DEFAULT_BOXSCORES_ROOT],
        player_boxes_roots=[DEFAULT_PLAYER_BOXES_ROOT],
    )
    builder.ensure_day_boxes(PRIOR_BOX_START, THROUGH_DAY_EXCLUSIVE)
    builder.save_cache(CACHE_2027)


def replay_model(stats: Mapping[str, GameStats]) -> NCAABSpreadModelV9:
    """The v9 wrapper around the v8 extractor, fed exactly serving's 2026-27 inputs."""
    model = ncaab_spread_v9_model(
        stats_root=raw_empty(), boxscores_roots=[RAW_EMPTY], player_boxes_roots=[RAW_EMPTY]
    )
    inject_stats(model.feeds, model.v7_serving, stats)
    load_cache_strict(model.feeds, CACHE_2027)
    return model


HISTORY_SOURCES = ("scoreboard", "feature_store")


def extract_2027(
    model: NCAABSpreadModelV9, history: Sequence[GameRecord], upcoming: Sequence[UpcomingGame], source: str
) -> tuple[dict[str, np.ndarray], dict[str, V7Margin]]:
    """``scoreboard``: one batched call (the extractor cuts before each Eastern day). ``feature_store``:
    serving's own ``FeatureStore.games_before`` history, one call per day."""
    if source == "scoreboard":
        return model.extract_features(history, upcoming)
    store = FeatureStore(REPO / "data")
    by_day: dict[str, list[UpcomingGame]] = defaultdict(list)
    for u in upcoming:
        by_day[lc.et_day(u.event_start_utc)].append(u)
    feats: dict[str, np.ndarray] = {}
    v7: dict[str, V7Margin] = {}
    for day in sorted(by_day):
        f, v = model.extract_features(store.games_before("ncaab", day), by_day[day])
        feats.update(f)
        v7.update(v)
    return feats, v7


def team_key(name: str) -> str:
    return " ".join(str(name).lower().replace(".", "").split())


def pair_key(day: str, home: str, away: str) -> tuple[str, frozenset[str]]:
    return day, frozenset((team_key(home), team_key(away)))


def stamp(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def is_pretip(created: str, start: str) -> bool:
    # A row stamped within one second of tip is a clamped stamp, not a real pre-game time.
    return stamp(start) - stamp(created) > timedelta(seconds=1)


def truthy(value: Any) -> bool:
    return str(value).strip().lower() in ("1", "true")


def effective_tip(ledger_start: str, scoreboard_start: str | None) -> str:
    """The earlier of the row's own start and the scoreboard's: a row must precede both."""
    if scoreboard_start is None or stamp(ledger_start) <= stamp(scoreboard_start):
        return ledger_start
    return scoreboard_start


def load_flat_rows(
    ledger: Path, scoreboard_starts: Mapping[tuple[str, frozenset[str]], str]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Pre-tip, never-voided NCAAB Flat spread and moneyline rows before 12-08, and what was dropped.

    ``PickLedger.void`` leaves ``status='settled'`` (a push) with ``void_reason`` in the payload, so the
    reason, not the status, marks a void. Superseded rows are kept: they were served before a later run.
    A row older than a void of its game/market slot is dropped too, so a voided row's predecessor never
    stands in for it. Only the named pre-game fields are selected: result and score columns never leave SQLite.
    """
    names = (
        "pick_id", "model_id", "market_type", "selection", "line", "created", "start", "home", "away",
        "market_probability", "expected_margin", "margin_scale", "v7_mean", "margin_engine", "neutral",
        "ledger_event_id",
    )  # fmt: skip
    scope = (
        " FROM ledger_records WHERE ledger_tier='flat' AND sport='ncaab' AND market_type IN ('spread','moneyline')"
        " AND event_start_utc >= ?"
    )
    voided = "(coalesce(json_extract(decision_payload_json,'$.void_reason'),'')<>'' OR status IN ('void','voided'))"
    sql = (
        "SELECT pick_id, model_id, market_type, selection, line, created_at_utc, event_start_utc,"
        " json_extract(decision_payload_json,'$.home_team'), json_extract(decision_payload_json,'$.away_team'),"
        " json_extract(decision_payload_json,'$.market_implied_probability'),"
        " json_extract(feature_payload_json,'$.features.expected_margin'),"
        " json_extract(feature_payload_json,'$.features.margin_scale'),"
        " json_extract(feature_payload_json,'$.features.v7_mean'),"
        " json_extract(feature_payload_json,'$.features.margin_engine'),"
        " json_extract(feature_payload_json,'$.features.neutral_site'), event_id"
        f"{scope} AND status NOT IN ('removed','archived') AND NOT {voided}"
    )
    void_sql = (
        "SELECT event_id, market_type, event_start_utc, created_at_utc, settled_at_utc,"
        " json_extract(decision_payload_json,'$.home_team'), json_extract(decision_payload_json,'$.away_team')"
        f"{scope} AND {voided}"
    )
    conn = sqlite3.connect(f"file:{ledger.as_posix()}?mode=ro", uri=True)
    try:
        fetched = conn.execute(sql, (lc.LOCK_DATE_MIN,)).fetchall()
        voids = conn.execute(void_sql, (lc.LOCK_DATE_MIN,)).fetchall()
    finally:
        conn.close()

    # slot -> latest time a row of that game/market was voided
    void_at: dict[tuple[str, Any], datetime] = {}
    for event_id, market, start, created, settled, home, away in voids:
        when = stamp(settled or created)
        slots: list[Any] = [str(event_id)] if event_id else []
        if start and home and away:
            slots.append(pair_key(lc.et_day(start), home, away))
        for slot in slots:
            key = (str(market), slot)
            void_at[key] = max(when, void_at.get(key, when))

    dropped = {
        "rows_after_status_and_void_filter": len(fetched),
        "voided_rows_excluded": len(voids),
        "rows_incomplete_or_outside_dates": 0,
        "rows_not_before_ledger_start": 0,
        "rows_not_before_scoreboard_start_only": 0,
        "rows_older_than_a_void_of_their_slot": 0,
    }
    out = []
    voided_slots: set[tuple[str, Any]] = set()
    kept_slots: set[tuple[str, Any]] = set()
    for values in fetched:
        row = dict(zip(names, values, strict=True))
        if not (row["start"] and row["created"] and row["home"] and row["away"]) or (
            lc.et_day(row["start"]) >= THROUGH_DAY_EXCLUSIVE
        ):
            dropped["rows_incomplete_or_outside_dates"] += 1
            continue
        key = pair_key(lc.et_day(row["start"]), row["home"], row["away"])
        if not is_pretip(row["created"], row["start"]):
            dropped["rows_not_before_ledger_start"] += 1
            continue
        row["tip"] = effective_tip(row["start"], scoreboard_starts.get(key))
        if not is_pretip(row["created"], row["tip"]):
            dropped["rows_not_before_scoreboard_start_only"] += 1
            continue
        slot = (str(row["market_type"]), key)
        times = [
            void_at[k] for k in (slot, (str(row["market_type"]), str(row["ledger_event_id"]))) if k in void_at
        ]
        if times and stamp(row["created"]) < max(times):
            dropped["rows_older_than_a_void_of_their_slot"] += 1
            voided_slots.add(slot)
            continue
        kept_slots.add(slot)
        out.append(row)
    lost = voided_slots - kept_slots
    dropped["spread_game_slots_dropped_by_a_void"] = sum(m == "spread" for m, _ in lost)
    dropped["moneyline_game_slots_dropped_by_a_void"] = sum(m == "moneyline" for m, _ in lost)
    return out, dropped


def load_store_rows(
    research: Path, scoreboard_starts: Mapping[str, str]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Last pre-tip all-games row per event, v8 margin rows only. The table holds no result."""
    sql = (
        "SELECT event_id, observed_at_utc, event_start_utc, home_team, away_team, neutral_site, margin_mean,"
        " margin_scale, history_scores_sha256 FROM ncaab_game_predictions WHERE spread_model_id='ncaab-spread-v8'"
        " AND moneyline_model_id='ncaab-spread-v8' AND margin_engine='v8'"
    )
    conn = sqlite3.connect(f"file:{research.as_posix()}?mode=ro", uri=True)
    try:
        fetched = conn.execute(sql).fetchall()
    finally:
        conn.close()
    dropped = {"rows_not_before_ledger_start": 0, "rows_not_before_scoreboard_start_only": 0}
    last: dict[str, dict[str, Any]] = {}
    for eid, observed, start, home, away, neutral, mean, scale, digest in fetched:
        if lc.et_day(start) >= THROUGH_DAY_EXCLUSIVE:
            continue
        if not is_pretip(observed, start):
            dropped["rows_not_before_ledger_start"] += 1
            continue
        tip = effective_tip(start, scoreboard_starts.get(str(eid)))
        if not is_pretip(observed, tip):
            dropped["rows_not_before_scoreboard_start_only"] += 1
            continue
        row = {
            "source": "all_games", "event_id": str(eid), "created": observed, "start": start, "tip": tip,
            "home": home, "away": away, "neutral": truthy(neutral), "expected_margin": float(mean),
            "margin_scale": float(scale), "history_digest": digest,
        }  # fmt: skip
        if row["event_id"] not in last or stamp(observed) > stamp(last[row["event_id"]]["created"]):
            last[row["event_id"]] = row
    return list(last.values()), dropped


def latest_by_game(rows: Sequence[dict[str, Any]]) -> dict[tuple[str, frozenset[str]], dict[str, Any]]:
    out: dict[tuple[str, frozenset[str]], dict[str, Any]] = {}
    for row in rows:
        key = pair_key(lc.et_day(row["start"]), row["home"], row["away"])
        old = out.get(key)
        if old is None or (stamp(row["created"]), str(row.get("pick_id"))) > (
            stamp(old["created"]),
            str(old.get("pick_id")),
        ):
            out[key] = row
    return out


def main_line_rows(
    spread: Sequence[dict[str, Any]],
) -> tuple[dict[tuple[str, frozenset[str]], dict[str, Any]], int]:
    """Per game, the balanced row of the latest pre-tip run, and how many games had no main line.

    The season's first Flat model logged every alternate line, so "latest row" alone can pick a line that
    is nowhere near the market's expected margin. Serving's main line is the most balanced one.
    """
    by_game: dict[tuple[str, frozenset[str]], list[dict[str, Any]]] = defaultdict(list)
    for row in spread:
        by_game[pair_key(lc.et_day(row["start"]), row["home"], row["away"])].append(row)

    def imbalance(row: Mapping[str, Any]) -> float:
        p = row["market_probability"]
        return 1.0 if p in (None, "") else abs(float(p) - 0.5)

    chosen: dict[tuple[str, frozenset[str]], dict[str, Any]] = {}
    rejected = 0
    for key, rows in by_game.items():
        newest = max(stamp(r["created"]) for r in rows)
        run = [r for r in rows if newest - stamp(r["created"]) <= SAME_RUN_WINDOW]
        row = min(run, key=lambda r: (imbalance(r), str(r["pick_id"])))
        if imbalance(row) <= MAIN_LINE_MAX_IMBALANCE:
            chosen[key] = row
        else:
            rejected += 1
    return chosen, rejected


def selected_team(row: Mapping[str, Any]) -> str:
    return row["home"] if row["selection"] == "home" else row["away"]


def home_line(row: Mapping[str, Any], scoreboard_home: str) -> float:
    """Expected home margin for the SCOREBOARD's home team, mapped by team name.

    The ledger line is the selected team's handicap, so that team's expected margin is ``-line``. The
    ledger's own home/away labels came from Polymarket and are never used to orient the number.
    """
    margin_of_selected = -float(row["line"])
    return (
        margin_of_selected
        if team_key(selected_team(row)) == team_key(scoreboard_home)
        else -margin_of_selected
    )


def stored_v8_rows(
    flat: Sequence[dict[str, Any]], store: Sequence[dict[str, Any]], finals: Mapping[Any, GameRecord]
) -> list[dict[str, Any]]:
    """Stored served-v8 rows (last pre-tip per game and source), keyed to the scoreboard event."""
    out = []
    by_id = {g.event_id: g for g in finals.values()}
    for row in store:
        if row["event_id"] in by_id:
            out.append(dict(row))
    flat_v8 = [
        r
        for r in flat
        if r["model_id"] == "ncaab-spread-v8"
        and r["margin_engine"] == "v8"
        and r["expected_margin"] not in (None, "")
    ]
    for key, row in latest_by_game(flat_v8).items():
        game = finals.get(key)
        if game is None:
            continue
        out.append(
            {
                "source": "flat",
                "event_id": game.event_id,
                "created": row["created"],
                "start": row["start"],
                "tip": row["tip"],
                "home": row["home"],
                "away": row["away"],
                "neutral": truthy(row["neutral"]),
                "expected_margin": float(row["expected_margin"]),
                "margin_scale": float(row["margin_scale"]),
                "history_digest": None,
            }
        )
    return out


def quantiles(values: Sequence[float]) -> dict[str, float]:
    return {
        q: float(np.quantile(values, v))
        for q, v in (("min", 0.0), ("p10", 0.1), ("median", 0.5), ("p90", 0.9), ("max", 1.0))
    }


def minutes_to_tip(row: Mapping[str, Any]) -> float:
    return (stamp(row["tip"]) - stamp(row["created"])).total_seconds() / 60.0


def reproduction(
    model: NCAABSpreadModelV9,
    stored: Sequence[dict[str, Any]],
    history: Sequence[GameRecord],
    scoreboard: Mapping[str, GameRecord],
    scoreboard_neutral: Mapping[str, bool],
    source: str,
) -> dict[str, Any]:
    """Replayed served-v8 margin against each stored row, in the row's own orientation and neutral flag."""
    served = control_heads(read_json(V9_SPREAD_ARTIFACT_PATH))["v8"]
    upcoming = [
        UpcomingGame(
            event_id=f"stored{i}",
            event_start_utc=r["start"],
            away_team=r["away"],
            home_team=r["home"],
            league="NCAAB",
            neutral_site=r["neutral"],
        )
        for i, r in enumerate(stored)
    ]
    feats, v7 = extract_2027(model, history, upcoming, source)
    diffs: dict[str, list[float]] = defaultdict(list)
    scale_diffs: list[float] = []
    missing = 0
    for i, row in enumerate(stored):
        key = f"stored{i}"
        if key not in feats:
            missing += 1
            continue
        f = served.forecast(feats[key], v7[key], row["neutral"], None)
        diffs[row["source"]].append(abs(f.raw_model_mean - row["expected_margin"]))
        diffs["all"].append(abs(f.raw_model_mean - row["expected_margin"]))
        scale_diffs.append(abs(f.scale - row["margin_scale"]))
    digests = [r for r in stored if r.get("history_digest")]
    store = FeatureStore(REPO / "data")
    matching = sum(
        history_scores_digest(store.games_before("ncaab", lc.et_day(r["start"]))) == r["history_digest"]
        for r in digests
    )
    summary = {
        name: {
            "n": len(d),
            "median": float(np.median(d)),
            "p95": float(np.quantile(d, 0.95)),
            "max": float(np.max(d)),
            "share_within_0.01": float(np.mean(np.asarray(d) <= 0.01)),
        }
        for name, d in diffs.items()
    }
    total = summary.get("all", {"median": float("inf"), "p95": float("inf")})
    scale = {
        "n": len(scale_diffs),
        "median": float(np.median(scale_diffs)) if scale_diffs else float("inf"),
        "p95": float(np.quantile(scale_diffs, 0.95)) if scale_diffs else float("inf"),
        "max": float(np.max(scale_diffs)) if scale_diffs else float("inf"),
    }
    scale["passed"] = bool(scale["median"] <= REPRO_SCALE_MEDIAN and scale["p95"] <= REPRO_SCALE_P95)
    reversed_rows = sum(team_key(r["home"]) != team_key(scoreboard[r["event_id"]].home_team) for r in stored)
    return {
        "by_source": summary,
        "stored_rows": len(stored),
        "stored_rows_without_replay": missing,
        "stored_rows_reversed_vs_scoreboard": int(reversed_rows),
        "stored_rows_neutral_flag_differs": int(
            sum(r["neutral"] != scoreboard_neutral.get(r["event_id"], False) for r in stored)
        ),
        "history_digest_matches_today": f"{matching}/{len(digests)}",
        "margin_scale": scale,
        "passed": bool(
            not missing and scale["passed"] and total["median"] <= REPRO_MEDIAN and total["p95"] <= REPRO_P95
        ),
    }


def line_evidence(key: Any, flat: Sequence[dict[str, Any]], row: Mapping[str, Any]) -> dict[str, Any]:
    """Market-only facts about one game's favourite: every pre-tip spread row and the moneyline prices."""
    mine = [r for r in flat if pair_key(lc.et_day(r["start"]), r["home"], r["away"]) == key]
    favourites: dict[str, list[float]] = defaultdict(list)
    for r in mine:
        if r["market_type"] == "spread" and r["line"] is not None:
            line = float(r["line"])
            sel = selected_team(r)
            other = r["away"] if r["selection"] == "home" else r["home"]
            favourites[sel if line < 0 else other].append(abs(line))
    moneyline: dict[str, dict[str, Any]] = {}
    for r in sorted((r for r in mine if r["market_type"] == "moneyline"), key=lambda r: stamp(r["created"])):
        moneyline[selected_team(r)] = {
            "market_probability": r["market_probability"],
            "model_id": r["model_id"],
        }
    return {
        "chosen_row": {
            "model_id": row["model_id"],
            "selected_team": selected_team(row),
            "handicap": row["line"],
            "ledger_home": row["home"],
            "created": row["created"],
        },
        "spread_rows_by_favourite": {
            t: {"rows": len(v), "min_abs": min(v), "max_abs": max(v)} for t, v in favourites.items()
        },
        "moneyline_latest_by_selected_team": moneyline,
    }


def load_resolutions() -> dict[str, dict[str, str]]:
    return read_json(LINE_RESOLUTIONS_PATH) if LINE_RESOLUTIONS_PATH.exists() else {}


def assemble_2027(ledger: Path, research: Path) -> dict[str, Any]:
    """Every outcome-free 2026-27 object shared by ``counts`` and ``build``. No score is joined to anything."""
    games_26, stats_26 = v8ev._load_season_2026_raw_games()
    games_27, stats_27 = season_2027()
    stats = {**stats_26, **stats_27}
    history = [*games_26, *games_27]
    neutral = {eid: bool(s.neutral_site) for eid, s in stats_27.items()}
    finals = {pair_key(lc.et_day(g.event_start_utc), g.home_team, g.away_team): g for g in games_27}
    if len(finals) != len(games_27):
        raise AssertionError("two finals share a day and a pairing")
    by_id = {g.event_id: g for g in games_27}

    flat, flat_dropped = load_flat_rows(ledger, {k: g.event_start_utc for k, g in finals.items()})
    store, store_dropped = load_store_rows(research, {e: g.event_start_utc for e, g in by_id.items()})
    stored = stored_v8_rows(flat, store, finals)
    repro = {}
    for source in HISTORY_SOURCES:
        t0 = time.time()
        # A fresh model per input: the extractor caches prior-season finals from the first history it sees.
        repro[source] = reproduction(replay_model(stats), stored, history, by_id, neutral, source)
        print(
            f"[2027] reproduction ({source}) in {time.time() - t0:.0f}s: {json.dumps(repro[source])}",
            flush=True,
        )
    # Of the inputs that pass, the one that reproduces the served rows best (an outcome-free choice).
    chosen = min(
        (s for s in HISTORY_SOURCES if repro[s]["passed"]),
        key=lambda s: repro[s]["by_source"]["all"]["median"],
        default=None,
    )

    t0 = time.time()
    upcoming = _upcoming(games_27, neutral)
    model = replay_model(stats)
    feats, v7 = extract_2027(model, history, upcoming, chosen or HISTORY_SOURCES[0])
    print(f"[2027] extracted {len(feats)}/{len(games_27)} finals in {time.time() - t0:.0f}s", flush=True)
    served = control_heads(read_json(V9_SPREAD_ARTIFACT_PATH))["v8"]

    spread = [r for r in flat if r["market_type"] == "spread" and r["line"] is not None]
    rows_by_game, without_main_line = main_line_rows(spread)
    resolutions = load_resolutions()
    lines: dict[str, dict[str, Any]] = {}
    mismatches = []
    reversed_line_rows = 0
    for key, row in rows_by_game.items():
        game = finals.get(key)
        if game is None or game.event_id not in feats:
            continue
        eid = game.event_id
        line = home_line(row, game.home_team)
        reversed_line_rows += team_key(row["home"]) != team_key(game.home_team)
        v8_mean = served.forecast(feats[eid], v7[eid], neutral.get(eid, False), None).raw_model_mean
        dropped = False
        if abs(line) >= LINE_CHECK_MIN and np.sign(line) != np.sign(v8_mean):
            resolution = resolutions.get(eid)
            mismatches.append(
                {
                    "event_id": eid,
                    "day": key[0],
                    "home": game.home_team,
                    "away": game.away_team,
                    "neutral": neutral.get(eid, False),
                    "line_home_margin": line,
                    "v8_home_margin": round(v8_mean, 2),
                    "resolution": resolution,
                    "evidence": line_evidence(key, flat, row),
                }
            )
            if resolution and resolution["action"] == "flip":
                line = -line
            dropped = bool(resolution and resolution["action"] == "drop")
        if not dropped:
            lines[eid] = {
                "line": line,
                "created": row["created"],
                "tip": row["tip"],
                "model_id": row["model_id"],
            }

    s_rows: dict[str, dict[str, Any]] = {}
    for row in stored:
        eid = row["event_id"]
        if eid in feats and (eid not in s_rows or stamp(row["created"]) > stamp(s_rows[eid]["created"])):
            s_rows[eid] = row

    counts = {
        "through_day_inclusive": "2026-12-07",
        "finals_2026_27": len(games_27),
        "population_R_d1_finals": len(feats),
        "extractor_fallbacks_dropped": len(games_27) - len(feats),
        "population_RL_with_flat_line": len(lines),
        "population_S_stored_v8_games": len(s_rows),
        "flat_spread_games_without_a_final": sum(key not in finals for key in rows_by_game),
        "flat_spread_games_without_a_main_line": without_main_line,
        "line_rows_reversed_vs_scoreboard": int(reversed_line_rows),
        "dropped_flat_rows": flat_dropped,
        "dropped_all_games_rows": store_dropped,
        "line_rows_by_model": dict(sorted(Counter(str(v["model_id"]) for v in lines.values()).items())),
        "minutes_to_tip_of_line_row": quantiles([minutes_to_tip(v) for v in lines.values()]),
        "minutes_to_tip_of_stored_v8_row": quantiles([minutes_to_tip(v) for v in s_rows.values()]),
    }
    return {
        "counts": counts,
        "reproduction": repro,
        "history_source": chosen,
        "line_mismatches": mismatches,
        "unresolved_line_mismatches": [m["event_id"] for m in mismatches if not m["resolution"]],
        "games": games_27,
        "neutral": neutral,
        "feats": feats,
        "v7": v7,
        "n_min": history_n_min(games_27, games_27, d1_teams(model._v8, 2027)),
        "lines": lines,
        "stored": s_rows,
    }


def frozen_hashes() -> dict[str, str]:
    out = {"artifact hash": str(load_verified_artifact(V9_SPREAD_ARTIFACT_PATH)["artifact_hash"])}
    out.update({name: sha256_file(path) for name, path in FROZEN_FILES.items()})
    if LINE_RESOLUTIONS_PATH.exists():  # they change the line population, so they are frozen too
        out["line_resolutions.json"] = sha256_file(LINE_RESOLUTIONS_PATH)
    return out


# ------------------------------------------------------------------------------------------------ smoke, counts
def cmd_smoke(args: argparse.Namespace) -> int:
    """Predict one 2026-27 date twice (inputs cut before the date, and everything) and require equality."""
    OUT.mkdir(parents=True, exist_ok=True)
    build_2027_feed_cache()
    games_26, stats_26 = v8ev._load_season_2026_raw_games()
    games_27, stats_27 = season_2027()
    day = args.date or max(lc.et_day(g.event_start_utc) for g in games_27)
    targets = [g for g in games_27 if lc.et_day(g.event_start_utc) == day]
    before = [g for g in games_27 if lc.et_day(g.event_start_utc) < day]
    neutral = {eid: bool(s.neutral_site) for eid, s in stats_27.items()}
    upcoming = _upcoming(targets, neutral)
    known = {g.event_id for g in before}

    def predict(history: list[GameRecord], *, cut: bool) -> dict[str, tuple[float, float]]:
        stats = {**stats_26, **{k: v for k, v in stats_27.items() if not cut or k in known}}
        model = replay_model(stats)
        if cut:
            for eid in {g.event_id for g in games_27} - known:
                model.feeds._boxes.pop(eid, None)
                model.feeds._player_boxes.pop(eid, None)
            for teams in model.feeds._pb_by_season_team.values():
                for name, sides in teams.items():
                    teams[name] = [s for s in sides if s.season_year < 2027 or s.event_id in known]
        feats, v7 = model.extract_features(history, upcoming)
        head = control_heads(read_json(V9_SPREAD_ARTIFACT_PATH))["v8"]
        return {
            eid: (
                model.head.forecast(x, v7[eid], neutral.get(eid, False), None).raw_model_mean,
                head.forecast(x, v7[eid], neutral.get(eid, False), None).raw_model_mean,
            )
            for eid, x in feats.items()
        }

    t0 = time.time()
    cut = predict([*games_26, *before], cut=True)
    seconds = time.time() - t0
    full = predict([*games_26, *games_27], cut=False)
    if cut.keys() != full.keys():
        raise AssertionError("point-in-time smoke: the two runs cover different games")
    max_diff = max((abs(a - b) for e in cut for a, b in zip(cut[e], full[e], strict=True)), default=0.0)
    if max_diff > 1e-9:
        raise AssertionError(f"point-in-time smoke failed: max difference {max_diff}")
    cache = LocalFeedCache(archive=load_archive(), stats_root=RAW_EMPTY)
    load_cache_strict(cache, CACHE_2027)
    result = {
        "date": day,
        "games_on_date": len(targets),
        "predicted": len(cut),
        "extractor_fallbacks": len(targets) - len(cut),
        "pit_max_abs_diff": max_diff,
        "seconds_for_one_day": round(seconds, 1),
        "prior_2027_finals": len(before),
        "prior_with_boxscore": sum(g.event_id in cache._boxes for g in before),
        "prior_with_player_box": sum(g.event_id in cache._player_boxes for g in before),
        "cache_sha256": sha256_file(CACHE_2027),
    }
    write_json(SMOKE_PATH, result)
    print("[smoke] " + json.dumps(result))
    return 0


def cmd_counts(args: argparse.Namespace) -> int:
    """Population sizes, fallbacks, timing, line signs and the v8 reproduction gate. Never reads a result."""
    state = assemble_2027(Path(args.ledger), Path(args.research))
    result = {
        k: state[k]
        for k in ("counts", "reproduction", "history_source", "line_mismatches", "unresolved_line_mismatches")
    }
    result["replay_gate_passed"] = state["history_source"] is not None
    result["frozen_hashes_now"] = frozen_hashes()
    result["cache_sha256"] = sha256_file(CACHE_2027)
    write_json(COUNTS_PATH, result)
    print("[counts] " + json.dumps(result["counts"], indent=1))
    print("[counts] line-sign mismatches " + json.dumps(state["line_mismatches"], indent=1))
    print(f"[counts] unresolved: {state['unresolved_line_mismatches']}")
    print(
        f"[counts] reproduction gate {'PASSED with ' + str(state['history_source']) if result['replay_gate_passed'] else 'FAILED'}"
    )
    return 0


# ------------------------------------------------------------------------------------------------ build
def freeze_refusals(out_dir: Path = OUT, hashes: Mapping[str, str] | None = None) -> list[str]:
    """Why neither ``build`` nor ``compare`` may run. The dev label is not a reason; a stale file is."""
    prereg = out_dir / PREREG_PATH.name
    if not prereg.exists():
        return [f"{prereg} does not exist: freeze first"]
    text = prereg.read_text(encoding="utf-8")
    hashes = dict(hashes or frozen_hashes())
    reasons = [f"PREREG.md does not hold the current {k} {v}" for k, v in hashes.items() if v not in text]
    dev = out_dir / DEV_PATH.name
    if not dev.exists() or read_json(dev).get("artifact_hash") != hashes["artifact hash"]:
        reasons.append("dev_gate.json is missing or is for another artifact")
    counts = out_dir / COUNTS_PATH.name
    if not counts.exists():
        reasons.append("counts.json is missing: run the outcome-free checks first")
    else:
        recorded = read_json(counts)
        if not recorded.get("replay_gate_passed"):
            reasons.append("the v8 reproduction gate did not pass")
        if recorded.get("unresolved_line_mismatches"):
            reasons.append("line-sign mismatches are unresolved")
    if not (out_dir / ADDENDUM_PATH.name).exists():
        reasons.append(f"{ADDENDUM_PATH.name} is missing: write the sealed-look addendum first")
    if (out_dir / COMPARE_PATH.name).exists():
        reasons.append("compare_result.json exists: this test is read once")
    return reasons


def refuse(reasons: Sequence[str]) -> None:
    if reasons:
        for reason in reasons:
            print(f"REFUSED: {reason}", file=sys.stderr)
        raise SystemExit(2)


PREDICTION_PATHS = {
    # column prefix -> (head, uses the line)
    "v9_raw": ("v9", False),
    "v8_raw": ("v8", False),
    "v8R_raw": ("v8R", False),
    "v9L": ("v9", True),
    "v8L": ("v8", True),
    "v8RL": ("v8R", True),
}


def prediction_frame(state: Mapping[str, Any], artifact: Mapping[str, Any]) -> pd.DataFrame:
    """One row per R game; line-aware columns only where there is a line. Holds no outcome."""
    heads = {"v9": v9_head(artifact), **control_heads(artifact)}
    rows = []
    for g in state["games"]:
        eid = g.event_id
        if eid not in state["feats"]:
            continue
        x, v7 = state["feats"][eid], state["v7"][eid]
        n_min = int(state["n_min"][eid])
        neutral = bool(state["neutral"].get(eid, False))
        line = state["lines"][eid]["line"] if eid in state["lines"] else None
        row: dict[str, Any] = {
            "event_id": eid,
            "game_date": lc.et_day(g.event_start_utc),
            "away_team": g.away_team,
            "home_team": g.home_team,
            "neutral": neutral,
            "n_min": n_min,
            "line": np.nan if line is None else float(line),
        }
        for prefix, (head, uses_line) in PREDICTION_PATHS.items():
            f = None
            if not (uses_line and line is None):
                f = heads[head].forecast(x, v7, neutral, line if uses_line else None, n_min=n_min)
            row[prefix] = np.nan if f is None else f.mean
            row[f"{prefix}_sc"] = np.nan if f is None else f.scale
            row[f"{prefix}_df"] = np.nan if f is None else f.df
        stored = state["stored"].get(eid)
        sign = 1.0
        if stored is not None and team_key(stored["home"]) != team_key(g.home_team):
            sign = -1.0
        row["s_v8"] = np.nan if stored is None else sign * stored["expected_margin"]
        row["s_v8_sc"] = np.nan if stored is None else stored["margin_scale"]
        row["s_v8_df"] = np.nan if stored is None else V8_DF
        rows.append(row)
    return pd.DataFrame(rows)


def check_predictions(frame: pd.DataFrame) -> None:
    banned = [c for c in frame.columns if c == "y" or any(t in c.lower() for t in lc.OUTCOME_TOKENS)]
    if banned:
        raise AssertionError(f"outcome columns in the prediction frame: {banned}")
    always = ["n_min"] + [
        f"{p}{s}" for p, (_, la) in PREDICTION_PATHS.items() if not la for s in ("", "_sc", "_df")
    ]
    lined = [f"{p}{s}" for p, (_, la) in PREDICTION_PATHS.items() if la for s in ("", "_sc", "_df")]
    if frame[always].isna().any().any() or frame.loc[frame["line"].notna(), lined].isna().any().any():
        raise AssertionError("a prediction is missing")
    if frame.loc[frame["s_v8"].notna(), ["s_v8_sc", "s_v8_df"]].isna().any().any():
        raise AssertionError("a stored v8 scale is missing")
    if frame["event_id"].duplicated().any():
        raise AssertionError("duplicate games")


def check_v9_is_v8r(frame: pd.DataFrame) -> None:
    """The statement the read is published with must be true of the frame."""
    for a, b in (("v9_raw", "v8R_raw"), ("v9L", "v8RL")):
        for suffix in ("", "_sc", "_df"):
            left, right = frame[a + suffix].to_numpy(float), frame[b + suffix].to_numpy(float)
            if not np.allclose(left, right, rtol=0.0, atol=1e-9, equal_nan=True):
                raise AssertionError(f"{a}{suffix} differs from {b}{suffix}: v9 no longer equals v8R")


def finals_scores(games: Sequence[GameRecord]) -> dict[str, tuple[int, int]]:
    return {g.event_id: (int(g.home_score), int(g.away_score)) for g in games}


def finals_digest(scores: Mapping[str, Sequence[int]], event_ids: Sequence[str]) -> str:
    """sha256 of the sorted (event_id, home_score, away_score) of the frame's games."""
    missing = [e for e in event_ids if e not in scores]
    if missing:
        raise AssertionError(f"{len(missing)} predicted games have no final")
    rows = sorted((str(e), int(scores[e][0]), int(scores[e][1])) for e in event_ids)
    return hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()


def assembled_frame(
    args: argparse.Namespace, recorded: Mapping[str, Any]
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, int]]:
    """Everything ``build`` computes and checks, short of writing. Shared with ``preflight``."""
    if sha256_file(CACHE_2027) != recorded["cache_sha256"]:
        refuse(["the 2026-27 feed cache changed since counts"])
    state = assemble_2027(Path(args.ledger), Path(args.research))
    if state["history_source"] != recorded["history_source"]:
        refuse(
            [f"reproduction gate: history source {state['history_source']} != {recorded['history_source']}"]
        )
    if state["unresolved_line_mismatches"]:
        refuse(["line-sign mismatches are unresolved"])
    keys = [k for k, v in recorded["counts"].items() if k.startswith(("finals", "population", "extractor"))]
    changed = {
        k: (recorded["counts"][k], state["counts"][k])
        for k in keys
        if recorded["counts"][k] != state["counts"][k]
    }
    if changed:
        refuse([f"counts differ from counts.json: {changed}"])
    frame = prediction_frame(state, read_json(V9_SPREAD_ARTIFACT_PATH))
    check_predictions(frame)
    check_v9_is_v8r(frame)
    observed = {
        "population_R_d1_finals": len(frame),
        "population_RL_with_flat_line": int(frame["line"].notna().sum()),
        "population_S_stored_v8_games": int(frame["s_v8"].notna().sum()),
    }
    if any(observed[k] != recorded["counts"][k] for k in observed):
        refuse([f"prediction frame sizes differ from counts.json: {observed}"])
    return state, frame, observed


def dry_run_tables(frame: pd.DataFrame) -> None:
    """Every compare table on made-up margins, so a crash cannot happen after the claim."""
    margins = (np.arange(len(frame)) % 41) - 20.0
    margins[margins == 0.0] = 21.0
    json.dumps(compare_tables(frame.assign(y=margins)))


def cmd_preflight(args: argparse.Namespace) -> int:
    """``build``'s path with no freeze requirement. Saves no prediction and touches no outcome."""
    recorded = read_json(COUNTS_PATH)
    _, frame, observed = assembled_frame(args, recorded)
    dry_run_tables(frame)
    result = {"ok": True, "sizes": observed, "frozen_hashes": frozen_hashes()}
    write_json(PREFLIGHT_PATH, result)
    print("[preflight] OK " + json.dumps(result))
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    hashes = frozen_hashes()
    reasons = freeze_refusals(hashes=hashes)
    marker = sealed_guard.marker_path(REPO, MARKER_NAME)
    if marker is None or marker.exists():
        reasons.append("the shared read marker exists (or git cannot name it): predictions are not rebuilt")
    refuse(reasons)
    state, frame, observed = assembled_frame(args, read_json(COUNTS_PATH))
    dry_run_tables(frame)
    digest = finals_digest(finals_scores(state["games"]), list(frame["event_id"]))
    frame.to_parquet(PREDICTIONS_PATH, index=False)
    write_json(
        BUILD_PATH,
        {
            "frame_sha256": sha256_file(PREDICTIONS_PATH),
            "finals_sha256": digest,
            "hashes": hashes,
            "prereg_sha256": sha256_file(PREREG_PATH),
            "sizes": observed,
            "history_source": state["history_source"],
            "reproduction": state["reproduction"],
        },
    )
    print(f"[build] wrote {PREDICTIONS_PATH} {observed}")
    return 0


# ------------------------------------------------------------------------------------------------ compare
LEVEL_FIELDS = (
    "n", "mae", "rmse", "bias", "winner_correct", "win_brier", "win_logloss",
    "n_cover", "cover_brier", "cover_logloss",
)  # fmt: skip


def reading(gains: Mapping[str, Any]) -> str:
    both = (gains["rmse_gain"], gains["mae_gain"])
    if all(g["ci95"][0] > 0.0 for g in both):
        return "SUPPORTED"
    if any(g["ci95"][1] < 0.0 for g in both):
        return "CONTRADICTED"
    return "NOT DISTINGUISHABLE"


def _calibration(p: np.ndarray, hit: np.ndarray) -> list[dict[str, float]]:
    bins = np.clip(np.digitize(p, [0.2, 0.35, 0.45, 0.55, 0.65, 0.8]), 0, 6)
    return [
        {"bin": int(b), "n": int((bins == b).sum()), "predicted": float(p[bins == b].mean()),
         "observed": float(hit[bins == b].mean())}
        for b in sorted(set(bins))
    ]  # fmt: skip


def paired_all(
    dates: np.ndarray,
    y: np.ndarray,
    base: tuple[np.ndarray, ...],
    cand: tuple[np.ndarray, ...],
    line: np.ndarray | None,
) -> dict[str, Any]:
    """Paired gains of ``cand`` over ``base``; each model is (mean, scale, df). Positive is better."""
    out = paired_gains(dates, y, base[0], cand[0])

    def stat(d: np.ndarray, diff: np.ndarray) -> dict[str, Any]:
        v = ev.mean_stat(ev.Boot(d, resamples=BOOT_RESAMPLES, seed=BOOT_SEED), d, diff)
        return {f: v[f] for f in ("n", "point", "ci95")}

    won = (y > 0).astype(float)
    pb, pc = win_prob(*base), win_prob(*cand)
    out["winner_correct_gain"] = stat(
        dates, ((cand[0] > 0) == (y > 0)).astype(float) - ((base[0] > 0) == (y > 0)).astype(float)
    )
    out["win_brier_gain"] = stat(dates, (pb - won) ** 2 - (pc - won) ** 2)
    out["win_logloss_gain"] = stat(dates, _log_loss(pb, won) - _log_loss(pc, won))
    if line is not None:
        m = ~np.isnan(line) & (y != np.nan_to_num(line, nan=1e9))
        if m.any():
            cover = (y[m] > line[m]).astype(float)
            cb = cover_prob(*(a[m] for a in base), line[m])
            cc = cover_prob(*(a[m] for a in cand), line[m])
            out["cover_brier_gain"] = stat(dates[m], (cb - cover) ** 2 - (cc - cover) ** 2)
            out["cover_logloss_gain"] = stat(dates[m], _log_loss(cb, cover) - _log_loss(cc, cover))
    return out


def score_table(
    frame: pd.DataFrame,
    cand: str,
    bases: Sequence[str],
    *,
    line_aware: bool,
    splits: bool = True,
    levels_only: bool = False,
) -> dict[str, Any]:
    """One table under the withholding allow-list.

    ``frame`` has y, game_date, n_min, neutral, line and ``<model>``/``_sc``/``_df`` columns. Month splits
    carry counts and paired differences only; absolute levels appear on all games and non-date splits.
    """
    y = frame["y"].to_numpy(float)
    dates = frame["game_date"].to_numpy(str)
    line = frame["line"].to_numpy(float)
    scored_line = line if line_aware else None
    names = (cand, *bases)
    models = {n: tuple(frame[c].to_numpy(float) for c in (n, f"{n}_sc", f"{n}_df")) for n in names}

    def levels(mask: np.ndarray) -> dict[str, Any]:
        out = {}
        for name in names:
            row = accuracy(
                y[mask], *(a[mask] for a in models[name]), line=scored_line[mask] if line_aware else None
            )
            out[name] = {k: v for k, v in row.items() if k in LEVEL_FIELDS}
        return out

    def pairs(mask: np.ndarray) -> dict[str, Any]:
        return {
            base: paired_all(
                dates[mask],
                y[mask],
                tuple(a[mask] for a in models[base]),
                tuple(a[mask] for a in models[cand]),
                scored_line[mask] if line_aware else None,
            )
            for base in bases
        }

    everything = np.ones(len(frame), dtype=bool)
    if levels_only:
        return {"n": len(frame), "candidate": cand, "all_games": levels(everything)}
    won = (y > 0).astype(float)
    calibration: dict[str, Any] = {}
    for name in names:
        calibration[name] = {"win": _calibration(win_prob(*models[name]), won)}
        if line_aware:
            m = y != line
            calibration[name]["cover"] = _calibration(
                cover_prob(*(a[m] for a in models[name]), line[m]), (y[m] > line[m]).astype(float)
            )
    out: dict[str, Any] = {
        "n": len(frame),
        "candidate": cand,
        "all_games": levels(everything),
        "calibration": calibration,
        "paired_candidate_over": pairs(everything),
    }
    out["reading_candidate_over"] = {b: reading(out["paired_candidate_over"][b]) for b in bases}
    if splits:
        n_min, neutral = frame["n_min"].to_numpy(float), frame["neutral"].to_numpy(bool)
        masks = {"early_n_min_lt_8": n_min < G_EARLY_NMIN, "mature_n_min_ge_8": n_min >= G_EARLY_NMIN}
        masks.update({"neutral": neutral, "non_neutral": ~neutral})
        masks.update(favourite_size(line))
        out["splits"] = {
            k: {"levels": levels(m), "paired_candidate_over": pairs(m)} for k, m in masks.items() if m.any()
        }
        months = np.array([d[:7] for d in dates])
        out["month_splits"] = {
            m: {"n": int((months == m).sum()), "paired_candidate_over": pairs(months == m)}
            for m in sorted(set(months))
        }
    return out


def compare_tables(frame: pd.DataFrame) -> dict[str, Any]:
    """(a) primary market-free, (b) line-aware like for like, (c) against v8 as served. Never merged."""
    lined = frame[frame["line"].notna()].reset_index(drop=True)
    stored = frame[frame["s_v8"].notna()].reset_index(drop=True)
    return {
        "a_market_free_R_primary": score_table(frame, "v9_raw", ("v8_raw", "v8R_raw"), line_aware=False),
        "b_line_aware_RL": score_table(lined, "v9L", ("v8L", "v8RL"), line_aware=True),
        "c_line_aware_RL_vs_v8_as_served_includes_deference_to_the_line": score_table(
            lined, "v9L", ("v8_raw",), line_aware=True
        ),
        "S_stored_rows_descriptive": score_table(
            stored, "v9_raw", ("s_v8",), line_aware=False, levels_only=True
        )
        if len(stored)
        else {"n": 0},
    }


def marker_state(marker: Path, record: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """``(resume, reasons)``. A marker is resumable only when every frozen hash in it still matches."""
    if not marker.exists():
        return False, []
    old = read_json(marker)
    changed = sorted(k for k, v in record.items() if k != "claimed_at_utc" and old.get(k) != v)
    return (True, []) if not changed else (False, [f"the read marker exists and these differ: {changed}"])


def write_json_atomic(path: Path, payload: Any) -> None:
    temp = path.with_name(path.name + ".tmp")
    write_json(temp, payload)
    os.replace(temp, path)


def cmd_compare(args: argparse.Namespace) -> int:
    """Everything that can fail runs before the claim; the score uses the finals that were checked."""
    hashes = frozen_hashes()
    reasons = freeze_refusals(hashes=hashes)
    if not (PREDICTIONS_PATH.exists() and BUILD_PATH.exists()):
        reasons.append("predictions are missing: run build first")
    refuse(reasons)
    built = read_json(BUILD_PATH)
    record = {
        **hashes,
        "prereg_sha256": sha256_file(PREREG_PATH),
        "addendum_sha256": sha256_file(ADDENDUM_PATH),
        "frame_sha256": sha256_file(PREDICTIONS_PATH),
        "finals_sha256": built["finals_sha256"],
        "claimed_at_utc": datetime.now(UTC).isoformat(),
    }
    if built["frame_sha256"] != record["frame_sha256"] or built["hashes"] != hashes:
        refuse(["the prediction frame or a frozen file changed since build"])
    frame = pd.read_parquet(PREDICTIONS_PATH)
    check_predictions(frame)
    check_v9_is_v8r(frame)
    marker = sealed_guard.marker_path(REPO, MARKER_NAME)
    if marker is None:
        refuse(["git could not name the shared directory for the read marker"])
    resume, marker_reasons = marker_state(marker, record)
    refuse(marker_reasons)
    rel = COMPARE_PATH.relative_to(REPO).as_posix()
    refuse(
        [
            r
            for r in sealed_guard.read_once_refusals(REPO, MARKER_NAME, [(rel, None)])
            if not (resume and r.startswith("the shared marker"))
        ]
    )

    saved = resume and COMPARE_FINALS_PATH.exists()
    scores = read_json(COMPARE_FINALS_PATH) if saved else finals_scores(season_2027()[0])
    event_ids = list(frame["event_id"])
    if finals_digest(scores, event_ids) != built["finals_sha256"]:
        refuse(["the finals differ from the ones build saw: rebuild before the claim"])
    dry_run_tables(frame)
    write_json_atomic(COMPARE_FINALS_PATH, {e: list(scores[e]) for e in event_ids})

    deviations = list(args.deviation or [])
    if resume:
        deviations.append(f"resumed after a crash; marker claimed at {read_json(marker)['claimed_at_utc']}")
    else:
        sealed_guard.claim(REPO, MARKER_NAME, record)

    frame["y"] = [float(scores[e][0] - scores[e][1]) for e in event_ids]
    result = {
        "hashes": record,
        "construction": CONSTRUCTION_NOTE,
        "deviations": deviations,
        "reading_rule": "SUPPORTED: 95% lower bound > 0 on RMSE and MAE gain; CONTRADICTED: upper bound < 0 on "
        "either; else NOT DISTINGUISHABLE. Table (a) is primary. Tables are never merged.",
        "tables": compare_tables(frame),
    }
    write_json_atomic(COMPARE_PATH, result)
    print(json.dumps(result, indent=1))
    return 0


STAGES = {
    "pin": cmd_pin,
    "features": cmd_features,
    "diag": cmd_diag,
    "fit": cmd_fit,
    "dev": cmd_dev,
    "smoke": cmd_smoke,
    "counts": cmd_counts,
    "preflight": cmd_preflight,
    "build": cmd_build,
    "compare": cmd_compare,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=tuple(STAGES))
    ap.add_argument("--reuse", action="store_true", help="pin: reuse the per-season feature files")
    ap.add_argument("--date", help="smoke: 2026-27 Eastern day (default: latest day with finals)")
    ap.add_argument("--ledger", default=str(LEDGER_DEFAULT), help="opened read-only")
    ap.add_argument("--research", default=str(RESEARCH_DEFAULT), help="opened read-only")
    ap.add_argument("--deviation", action="append", help="compare: note to list under deviations")
    args = ap.parse_args(argv)
    return STAGES[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
